#!/usr/bin/env bash
# ==============================================================================
# One-shot Cloud Runner:
#   1) Merge Lakonik/pi-H3 (4-step / 2-step) adapter into BF16 MiniMax-H3 FL2VA
#      and quantize with Asymmetric Block LDLQ (GPTAQ) FITQ -> upload to HF.
#   2) Reuse the SAME downloaded BF16 MiniMax-H3 source to quantize the original
#      MiniMax-H3 (fl2va, and optionally ref2va) with the `ultra` (t3p5+t2p5)
#      preset -> upload to HF.
#
# Prerequisites on a fresh cloud GPU (32 GB+ VRAM, e.g. RTX 5090 / RTX PRO 4500 / 48GB+,
# >= 120 GiB free disk for single-copy base + merged BF16 + output):
#   1. hf auth login   (or export HF_TOKEN=hf_...)
#   2. curl -fsSL https://raw.githubusercontent.com/IHaBiS02/ComfyUI-FITQ/main/scripts/cloud_quantize_minimax_h3_pi_and_ultra.sh \
#        | AUTO_STOP_POD=1 bash
#
# Customizable environment variables:
#   PI_ADAPTERS="pi_h3_1_5_4step_adapter"   # Space-separated Lakonik/pi-H3 adapters (non-DWD)
#                                           # e.g. "pi_h3_1_5_4step_adapter pi_h3_1_5_2step_adapter"
#   PI_PRESETS="compact"                    # FITQ presets for merged pi-H3 (e.g. "compact balanced ultra")
#   RUN_PI=1                                # 1 = run pi-H3 merge + FITQ quantize, 0 = skip
#   RUN_ULTRA=1                             # 1 = run original MiniMax-H3 ultra preset, 0 = skip
#   ULTRA_TARGETS="fl2va"                   # Space-separated: "fl2va" or "fl2va ref2va"
#   ULTRA_PRESETS="ultra"                   # Space-separated: "ultra" or "ultra extreme"
#   ALPHA=1.0                               # GPTAQ asymmetric shift strength
#   BEAM=32                                 # Trellis beam width (32 = fast & accurate)
#   PROMPTS=4                               # Calibration prompts (1..4; high-motion AV prompts)
#   PI_STEPS=4                              # Calibration steps for distilled pi-H3 adapters (4-step/2-step)
#   ULTRA_STEPS=8                           # Calibration steps for base MiniMax-H3 (res_multistep)
#   VID_W=512                               # Video calibration width
#   VID_H=320                               # Video calibration height
#   VID_FRAMES=124                          # Video calibration frames (17k+5 grid; 124 = 5.1s trained range)
#   VID_EDGE_START=3                        # Initial BF16 edge blocks (preserves motion velocity)
#   VID_EDGE_END=2                          # Final BF16 edge blocks
#   UPLOAD_HF=1                             # 1 = auto-upload finished safetensors + stats JSON to HF
#   HF_REPO_VIDEO=""                        # Default: "<hf_user>/MiniMax-H3-FITQ"
#   CLEANUP_OUT=1                           # 1 = delete local outputs after successful HF upload
#   AUTO_STOP_POD=0                         # 1 = stop RunPod / Vast.ai instance on exit (success or error)
# ==============================================================================
set -euo pipefail

PI_ADAPTERS="${PI_ADAPTERS:-pi_h3_1_5_4step_adapter}"
PI_PRESETS="${PI_PRESETS:-compact}"
RUN_PI="${RUN_PI:-1}"
RUN_ULTRA="${RUN_ULTRA:-1}"
ULTRA_TARGETS="${ULTRA_TARGETS:-fl2va}"
ULTRA_PRESETS="${ULTRA_PRESETS:-ultra}"
ALPHA="${ALPHA:-1.0}"
BEAM="${BEAM:-32}"
DAMP="${DAMP:-0.01}"
GPTAQ_DAMP="${GPTAQ_DAMP:-0.05}"
MAX_REL_SHIFT="${MAX_REL_SHIFT:-0.35}"
PROMPTS="${PROMPTS:-4}"
PI_STEPS="${PI_STEPS:-${STEPS:-4}}"
ULTRA_STEPS="${ULTRA_STEPS:-8}"
VID_W="${VID_W:-${VID_RES:-512}}"
VID_H="${VID_H:-${VID_RES:-320}}"
VID_FRAMES="${VID_FRAMES:-124}"
VID_EDGE_START="${VID_EDGE_START:-3}"
VID_EDGE_END="${VID_EDGE_END:-2}"
CLIP_REPO="${CLIP_REPO:-Comfy-Org/MiniMax-H3}"
CLIP_FILE="${CLIP_FILE:-text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors}"
UPLOAD_HF="${UPLOAD_HF:-1}"
HF_REPO_VIDEO="${HF_REPO_VIDEO:-}"
CLEANUP_OUT="${CLEANUP_OUT:-1}"
AUTO_STOP_POD="${AUTO_STOP_POD:-0}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

_autostop_cloud_instance() {
    local rc=$?
    if [[ "${AUTO_STOP_POD}" != "1" ]]; then
        return "${rc}"
    fi
    echo ""
    echo ">>> AUTO_STOP_POD=1 (exit=${rc}): stopping cloud instance to avoid idle billing..."
    if [[ -n "${RUNPOD_POD_ID:-}" ]] && command -v runpodctl >/dev/null 2>&1; then
        runpodctl stop pod "${RUNPOD_POD_ID}" || echo "WARNING: runpodctl stop pod failed." >&2
    elif [[ -n "${CONTAINER_ID:-}" ]]; then
        if command -v vastai >/dev/null 2>&1; then
            if [[ -n "${CONTAINER_API_KEY:-}" ]]; then
                vastai --api-key "${CONTAINER_API_KEY}" stop instance "${CONTAINER_ID}" || echo "WARNING: vastai stop instance failed." >&2
            else
                vastai stop instance "${CONTAINER_ID}" || echo "WARNING: vastai stop instance failed." >&2
            fi
        elif [[ -n "${CONTAINER_API_KEY:-}" ]]; then
            curl -fsSL -X PUT -H "Authorization: Bearer ${CONTAINER_API_KEY}" \
                -H "Content-Type: application/json" \
                "https://console.vast.ai/api/v1/instances/${CONTAINER_ID}/" \
                -d '{"state":"stopped"}' || echo "WARNING: Vast.ai REST stop failed." >&2
        fi
    fi
    return "${rc}"
}
trap _autostop_cloud_instance EXIT

# Pick fastest/largest local disk automatically when WORK_DIR is unset
if [[ -z "${WORK_DIR:-}" ]]; then
    ROOT_AVAIL_KB="$(df -Pk /root 2>/dev/null | awk 'NR==2 {print $4}' || echo 0)"
    WS_AVAIL_KB=0
    WS_FSTYPE=""
    if [[ -d /workspace && -w /workspace ]]; then
        WS_AVAIL_KB="$(df -Pk /workspace 2>/dev/null | awk 'NR==2 {print $4}' || echo 0)"
        WS_FSTYPE="$(df -T /workspace 2>/dev/null | awk 'NR==2 {print $2}' || true)"
    fi
    if [[ "${WS_AVAIL_KB:-0}" -gt "${ROOT_AVAIL_KB:-0}" && ! "${WS_FSTYPE}" =~ ^(nfs|nfs4|fuse|mfs|ceph|gluster|9p|cifs|smb) ]]; then
        WORK_DIR="/workspace/minimax_h3_pi_ultra"
    else
        WORK_DIR="/root/minimax_h3_pi_ultra"
    fi
fi

COMFY_DIR="${WORK_DIR}/ComfyUI"
FITQ_DIR="${COMFY_DIR}/custom_nodes/ComfyUI-FITQ"
SRC_DIR="${WORK_DIR}/sources"
SAMPLES_DIR="${WORK_DIR}/samples"
OUT_DIR="${WORK_DIR}/models_out"
STATS_DIR="${WORK_DIR}/stats"
mkdir -p "${WORK_DIR}" "${SRC_DIR}" "${SAMPLES_DIR}" "${OUT_DIR}" "${STATS_DIR}"

echo "=================================================================="
echo " MiniMax-H3 pi-H3 Merge + Ultra Preset GPTAQ Cloud Runner"
echo "=================================================================="
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader
free -h | awk '/Mem:/ {print "Host RAM:", $2, "(avail:", $7 ")"}'
df -Th "${WORK_DIR}" | awk 'NR==2 {print "Work dir:", "'"${WORK_DIR}"'", "(" $2 ",", $5 " free)"}'
echo "Phase A (pi-H3):  RUN_PI=${RUN_PI} | adapters=${PI_ADAPTERS} | presets=${PI_PRESETS}"
echo "Phase B (ultra):  RUN_ULTRA=${RUN_ULTRA} | targets=${ULTRA_TARGETS} | presets=${ULTRA_PRESETS}"
echo "GPTAQ:            alpha=${ALPHA}, beam=${BEAM}, prompts=${PROMPTS}, pi_steps=${PI_STEPS}, ultra_steps=${ULTRA_STEPS}, vid=${VID_W}x${VID_H}x${VID_FRAMES}, edges=${VID_EDGE_START}+${VID_EDGE_END}"
echo "Upload:           UPLOAD_HF=${UPLOAD_HF} | CLEANUP_OUT=${CLEANUP_OUT} | AUTO_STOP_POD=${AUTO_STOP_POD}"
echo "=================================================================="

echo "=== [1/5] Installing deps & verifying HuggingFace auth ==="
"${PYTHON_BIN}" -m pip install -q --upgrade "huggingface_hub" safetensors numpy pillow
export HF_XET_HIGH_PERFORMANCE=1
export HF_HUB_CACHE="${HF_HUB_CACHE:-${WORK_DIR}/.hf_cache/hub}"
export HF_XET_CACHE="${HF_XET_CACHE:-${WORK_DIR}/.hf_cache/xet}"
export TRITON_CACHE_DIR="${WORK_DIR}/.triton_cache"
mkdir -p "${HF_HUB_CACHE}" "${HF_XET_CACHE}" "${TRITON_CACHE_DIR}"

HF_USER="$("${PYTHON_BIN}" - <<'PY'
from huggingface_hub import HfApi
try:
    print(HfApi().whoami().get("name", ""))
except Exception:
    print("")
PY
)"
if [[ "${UPLOAD_HF}" == "1" && -z "${HF_USER}" ]]; then
    echo "ERROR: UPLOAD_HF=1 requires 'hf auth login' (or HF_TOKEN) first." >&2
    exit 1
fi
if [[ -z "${HF_REPO_VIDEO}" && -n "${HF_USER}" ]]; then
    HF_REPO_VIDEO="${HF_USER}/MiniMax-H3-FITQ"
fi
echo "Target HF repo: ${HF_REPO_VIDEO:-<local-only>}"

echo "=== [2/5] Bootstrapping ComfyUI + ComfyUI-FITQ ==="
if [[ ! -d "${COMFY_DIR}/.git" ]]; then
    if [[ -d "${COMFY_DIR}" ]]; then
        rm -rf "${COMFY_DIR}"
    fi
    git clone --depth 1 https://github.com/Comfy-Org/ComfyUI.git "${COMFY_DIR}"
else
    git -C "${COMFY_DIR}" pull --ff-only || true
fi
if [[ ! -d "${FITQ_DIR}/.git" ]]; then
    git clone --depth 1 https://github.com/IHaBiS02/ComfyUI-FITQ.git "${FITQ_DIR}"
else
    git -C "${FITQ_DIR}" pull --ff-only || true
fi

grep -Ev '^(torch|torchvision|torchaudio)([[:space:]=<>!~]|$)' "${COMFY_DIR}/requirements.txt" > "${WORK_DIR}/comfy_reqs_notorch.txt"
"${PYTHON_BIN}" -m pip install -q -r "${WORK_DIR}/comfy_reqs_notorch.txt"
if [[ -f "${FITQ_DIR}/requirements.txt" ]]; then
    grep -Ev '^(torch|torchvision|torchaudio)([[:space:]=<>!~]|$)' "${FITQ_DIR}/requirements.txt" > "${WORK_DIR}/fitq_reqs_notorch.txt"
    "${PYTHON_BIN}" -m pip install -q -r "${WORK_DIR}/fitq_reqs_notorch.txt"
fi

# Warm up FITQ CUDA JIT runtime once on cuda:0
PYTHONPATH="${FITQ_DIR}:${COMFY_DIR}" "${PYTHON_BIN}" -c \
    "import torch; from fitq_comfy import cuda_rt as rt; dev = torch.device('cuda:0') if torch.cuda.is_available() else None; print('FITQ CUDA JIT runtime available:', rt.is_runtime_available(dev))"

download_hf_file() {
    local repo="$1"
    local filename="$2"
    local dst="$3"
    if [[ -f "${dst}" || -L "${dst}" ]]; then
        echo "Cached: ${dst}"
        return 0
    fi
    mkdir -p "$(dirname "${dst}")"
    "${PYTHON_BIN}" - "${repo}" "${filename}" "${dst}" <<'PY'
import os, sys
from pathlib import Path
from huggingface_hub import hf_hub_download
repo, fn, dst = sys.argv[1], sys.argv[2], Path(sys.argv[3])
p = Path(hf_hub_download(repo_id=repo, filename=fn, repo_type="model"))
if dst.exists() or dst.is_symlink():
    dst.unlink()
os.symlink(p, dst)
print(f"Downloaded {repo}/{fn} -> {dst} ({p.stat().st_size / 2**30:.2f} GiB)")
PY
}

upload_to_hf() {
    local local_model="$1"
    local repo_model_path="$2"
    local local_stats="$3"
    local repo_stats_path="$4"
    local msg="$5"
    if [[ "${UPLOAD_HF}" != "1" ]]; then
        return 0
    fi
    echo ">>> Uploading ${repo_model_path} to ${HF_REPO_VIDEO}..."
    "${PYTHON_BIN}" - "${HF_REPO_VIDEO}" "${local_model}" "${repo_model_path}" "${local_stats}" "${repo_stats_path}" "${msg}" <<'PY'
import sys
from pathlib import Path
from huggingface_hub import CommitOperationAdd, HfApi
repo, lm, rm, ls, rs, msg = sys.argv[1:7]
ops = [CommitOperationAdd(path_in_repo=rm, path_or_fileobj=lm)]
if ls and Path(ls).is_file():
    ops.append(CommitOperationAdd(path_in_repo=rs, path_or_fileobj=ls))
HfApi().create_commit(repo_id=repo, repo_type="model", operations=ops, commit_message=msg)
print(f"Uploaded {rm} to {repo}")
PY
    if [[ "${CLEANUP_OUT}" == "1" ]]; then
        rm -f "${local_model}"
    fi
}

echo "=== [3/5] Downloading shared calibration Text Encoder & BF16 MiniMax-H3 FL2VA ==="
CLIP_DST="${COMFY_DIR}/models/text_encoders/$(basename "${CLIP_FILE}")"
download_hf_file "${CLIP_REPO}" "${CLIP_FILE}" "${CLIP_DST}"

FL2VA_BF16="${SRC_DIR}/minimax_h3_fl2va_pruned_bf16.safetensors"
if [[ "${RUN_PI}" == "1" || " ${ULTRA_TARGETS} " == *" fl2va "* ]]; then
    download_hf_file "Comfy-Org/MiniMax-H3" "diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors" "${FL2VA_BF16}"
fi

# ==============================================================================
# PHASE A: Merge Lakonik/pi-H3 adapter(s) into BF16 FL2VA & GPTAQ FITQ quantize
# ==============================================================================
if [[ "${RUN_PI}" == "1" ]]; then
    echo "=== [4/5] Phase A: pi-H3 merge + FITQ GPTAQ (${PI_ADAPTERS} | ${PI_PRESETS}) ==="
    for adapter in ${PI_ADAPTERS}; do
        AD_FILE="${SRC_DIR}/${adapter}.safetensors"
        download_hf_file "Lakonik/pi-H3" "${adapter}/diffusion_pytorch_model.safetensors" "${AD_FILE}"

        MERGED_BF16="${SRC_DIR}/minimax_h3_fl2va_pruned_${adapter}_bf16.safetensors"
        echo ">>> Merging ${adapter} into minimax_h3_fl2va_pruned_bf16..."
        "${PYTHON_BIN}" "${FITQ_DIR}/scripts/merge_pi_h3_adapter.py" \
            --base "${FL2VA_BF16}" \
            --adapter "${AD_FILE}" \
            --out "${MERGED_BF16}" \
            --strength 1.0

        PI_SAMPLES="${SAMPLES_DIR}/fl2va_${adapter}_${VID_W}x${VID_H}_f${VID_FRAMES}_s${PI_STEPS}_v2_samples.pt"
        if [[ ! -f "${PI_SAMPLES}" ]]; then
            echo ">>> Capturing blocks.0 calibration samples for merged ${adapter} (${VID_W}x${VID_H}x${VID_FRAMES}, ${PI_STEPS} steps)..."
            "${PYTHON_BIN}" "${FITQ_DIR}/scripts/quantize_minimax_h3_gptaq.py" \
                --comfy-dir "${COMFY_DIR}" \
                --source "${MERGED_BF16}" \
                --clip "${CLIP_DST}" \
                --prompts "${PROMPTS}" \
                --steps "${PI_STEPS}" \
                --width "${VID_W}" \
                --height "${VID_H}" \
                --frames "${VID_FRAMES}" \
                --sampler res_multistep \
                --save-samples "${PI_SAMPLES}" \
                --capture-only
        fi

        for preset in ${PI_PRESETS}; do
            OUT_NAME="minimax_h3_fl2va_pruned_${adapter}-fitq-${preset}-gptaq.safetensors"
            OUT_PATH="${OUT_DIR}/${OUT_NAME}"
            STATS_PATH="${STATS_DIR}/${OUT_NAME%.safetensors}.json"
            echo ">>> Quantizing ${OUT_NAME} (alpha=${ALPHA}, beam=${BEAM}, edges=${VID_EDGE_START}+${VID_EDGE_END})..."
            "${PYTHON_BIN}" "${FITQ_DIR}/scripts/quantize_minimax_h3_gptaq.py" \
                --comfy-dir "${COMFY_DIR}" \
                --source "${MERGED_BF16}" \
                --out "${OUT_PATH}" \
                --format fitq \
                --preset "${preset}" \
                --alpha "${ALPHA}" \
                --damp "${DAMP}" \
                --gptaq-damp "${GPTAQ_DAMP}" \
                --max-rel-shift "${MAX_REL_SHIFT}" \
                --beam "${BEAM}" \
                --edge-blocks-start "${VID_EDGE_START}" \
                --edge-blocks-end "${VID_EDGE_END}" \
                --load-samples "${PI_SAMPLES}" \
                --stats-json "${STATS_PATH}"

            upload_to_hf \
                "${OUT_PATH}" "${OUT_NAME}" \
                "${STATS_PATH}" "stats/${OUT_NAME%.safetensors}.json" \
                "Add ${OUT_NAME} (Lakonik/pi-H3 ${adapter} merged + FITQ ${preset} GPTAQ alpha=${ALPHA})"
        done

        # Free the 37.5 GiB temporary merged BF16 file immediately
        rm -f "${MERGED_BF16}" "${PI_SAMPLES}"
    done
fi

# ==============================================================================
# PHASE B: Reuse downloaded BF16 MiniMax-H3 for `ultra` (t3p5+t2p5) GPTAQ FITQ
# ==============================================================================
if [[ "${RUN_ULTRA}" == "1" ]]; then
    echo "=== [5/5] Phase B: Original MiniMax-H3 ultra FITQ GPTAQ (${ULTRA_TARGETS} | ${ULTRA_PRESETS}) ==="
    for target in ${ULTRA_TARGETS}; do
        case "${target}" in
            fl2va)
                STEM="minimax_h3_fl2va_pruned"
                SRC_FILE="${FL2VA_BF16}"
                ;;
            ref2va)
                STEM="minimax_h3_ref2va_pruned"
                SRC_FILE="${SRC_DIR}/minimax_h3_ref2va_pruned_bf16.safetensors"
                download_hf_file "Comfy-Org/MiniMax-H3" "diffusion_models/minimax_h3_ref2va_pruned_bf16.safetensors" "${SRC_FILE}"
                ;;
            *)
                echo "ERROR: Unknown ULTRA_TARGETS entry '${target}' (expected fl2va or ref2va)" >&2
                exit 1
                ;;
        esac

        TGT_SAMPLES="${SAMPLES_DIR}/${STEM}_${VID_W}x${VID_H}_f${VID_FRAMES}_s${ULTRA_STEPS}_v2_samples.pt"
        if [[ ! -f "${TGT_SAMPLES}" ]]; then
            echo ">>> Capturing blocks.0 calibration samples for ${STEM} (${VID_W}x${VID_H}x${VID_FRAMES}, ${ULTRA_STEPS} steps)..."
            "${PYTHON_BIN}" "${FITQ_DIR}/scripts/quantize_minimax_h3_gptaq.py" \
                --comfy-dir "${COMFY_DIR}" \
                --source "${SRC_FILE}" \
                --clip "${CLIP_DST}" \
                --prompts "${PROMPTS}" \
                --steps "${ULTRA_STEPS}" \
                --width "${VID_W}" \
                --height "${VID_H}" \
                --frames "${VID_FRAMES}" \
                --sampler res_multistep \
                --save-samples "${TGT_SAMPLES}" \
                --capture-only
        fi

        for preset in ${ULTRA_PRESETS}; do
            OUT_NAME="${STEM}-fitq-${preset}-gptaq.safetensors"
            OUT_PATH="${OUT_DIR}/${OUT_NAME}"
            STATS_PATH="${STATS_DIR}/${OUT_NAME%.safetensors}.json"
            echo ">>> Quantizing ${OUT_NAME} (alpha=${ALPHA}, beam=${BEAM}, edges=${VID_EDGE_START}+${VID_EDGE_END})..."
            "${PYTHON_BIN}" "${FITQ_DIR}/scripts/quantize_minimax_h3_gptaq.py" \
                --comfy-dir "${COMFY_DIR}" \
                --source "${SRC_FILE}" \
                --out "${OUT_PATH}" \
                --format fitq \
                --preset "${preset}" \
                --alpha "${ALPHA}" \
                --damp "${DAMP}" \
                --gptaq-damp "${GPTAQ_DAMP}" \
                --max-rel-shift "${MAX_REL_SHIFT}" \
                --beam "${BEAM}" \
                --edge-blocks-start "${VID_EDGE_START}" \
                --edge-blocks-end "${VID_EDGE_END}" \
                --load-samples "${TGT_SAMPLES}" \
                --stats-json "${STATS_PATH}"

            upload_to_hf \
                "${OUT_PATH}" "${OUT_NAME}" \
                "${STATS_PATH}" "stats/${OUT_NAME%.safetensors}.json" \
                "Add ${OUT_NAME} (FITQ ${preset} GPTAQ alpha=${ALPHA})"
        done

        rm -f "${TGT_SAMPLES}"
    done
fi

echo "=================================================================="
echo " ALL REQUESTED MINIMAX-H3 pi-H3 & ULTRA QUANTIZATIONS COMPLETE!"
echo "=================================================================="
