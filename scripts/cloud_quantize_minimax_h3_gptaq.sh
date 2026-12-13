#!/usr/bin/env bash
# ==============================================================================
# One-shot Cloud Bootstrap, Asymmetric Block LDLQ (GPTAQ) Quantizer & HF Uploader
# for Comfy-Org MiniMax-H3 (FL2VA / Ref2VA) & MiniMax-H3-Image.
#
# Quantizes each model into:
#   - INT8-ConvRot GPTAQ
#   - FITQ GPTAQ across ALL 4 presets: quality, balanced, compact, ultra
# and uploads each finished checkpoint immediately to HuggingFace.
#
# Prerequisites on a fresh cloud GPU (48 GB+ VRAM recommended, e.g. RTX 6000 Ada / L40 / A100):
#   1. Run: hf auth login   (or export HF_TOKEN=hf_...)
#   2. Run: curl -fsSL https://raw.githubusercontent.com/IHaBiS02/ComfyUI-FITQ/main/scripts/cloud_quantize_minimax_h3_gptaq.sh | bash
#
# Customizable environment variables (all optional):
#   MODELS="h3-image fl2va ref2va"          # Space-separated subset: h3-image, fl2va, ref2va
#   RUN_INT8=1                              # 1 = build INT8-ConvRot GPTAQ, 0 = skip
#   RUN_FITQ=1                              # 1 = build FITQ GPTAQ presets, 0 = skip
#   PRESETS="quality balanced compact ultra"# Space-separated FITQ presets to build & upload
#   BEAM=64                                 # Trellis beam width (64 = best on cloud GPU, 32 = faster)
#   ALPHA=1.0                               # GPTAQ asymmetric shift strength (1.0 = full asymmetric LDLQ)
#   DAMP=0.01                               # LDLQ Hessian relative damping
#   GPTAQ_DAMP=0.05                         # GPTAQ shift relative damping
#   MAX_REL_SHIFT=0.35                      # Per-row L2 cap on ||delta_W||/||W||
#   PROMPTS=4                               # Calibration prompts (1..4; high-motion AV prompts for video)
#   STEPS=4                                 # Image calibration denoising steps per prompt
#   VID_STEPS=8                             # Video calibration denoising steps per prompt (res_multistep)
#   IMG_RES=1536                            # H3-Image calibration resolution (~37k tokens for K=14336 ffn)
#   VID_W=512                               # H3-Video calibration width
#   VID_H=320                               # H3-Video calibration height
#   VID_FRAMES=124                          # H3-Video calibration frames (17k+5 grid; 124 = 5.1s trained range)
#   VID_EDGE_START=3                        # Initial BF16 edge blocks for video (preserves motion velocity)
#   VID_EDGE_END=2                          # Final BF16 edge blocks for video
#   FORCE_REQUANT=0                         # 1 = re-quantize & overwrite even if file already exists on HF
#   AUTO_STOP_POD=0                         # 1 = auto-stop RunPod / Vast.ai instance on script exit
#   CLIP_FILE="text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
#   WORK_DIR="/workspace/minimax_h3_gptaq"
#   UPLOAD_HF=1                             # 1 = auto-upload each checkpoint to HF (default ON)
#   ASYNC_UPLOAD=1                          # 1 = overlap HF upload in background while GPU quantizes next preset
#   RUN_EVAL=1                              # 1 = generate sample MP4(video+audio)/WebP + PSNR/WinSSIM vs BF16 & upload to HF
#   EVAL_IMG_RES=2048                       # Official MiniMax-H3-Image native resolution
#   EVAL_IMG_STEPS=6                        # Official MiniMax-H3-Image PDD steps (6 steps, CFG 1.0)
#   EVAL_IMG_CFG=1.0                        # Official MiniMax-H3-Image CFG
#   EVAL_VID_W=768                          # Sample video width for H3-Video eval
#   EVAL_VID_H=512                          # Sample video height for H3-Video eval
#   EVAL_VID_FRAMES=73                      # Sample video frames (17k+5 grid at 24fps; 73 ~= 3.0s)
#   EVAL_VID_STEPS=20                       # Official MiniMax-H3 base video steps
#   EVAL_VID_CFG=1.0                        # Official MiniMax-H3 BasicGuider (no-CFG)
#   EVAL_VID_SAMPLER=res_multistep          # Official MiniMax-H3 video sampler
#   HF_REPO_VIDEO=""                        # Default: "<hf_user>/MiniMax-H3-FITQ"
#   HF_REPO_IMAGE=""                        # Default: "<hf_user>/MiniMax-H3-Image-FITQ"
#   CLEANUP_SRC=0                           # 1 = delete 40GB BF16 source after each model finishes
#   CLEANUP_OUT=0                           # 1 = delete local quantized file AFTER HF upload succeeds
# ==============================================================================
set -euo pipefail

MODELS="${MODELS:-h3-image fl2va ref2va}"
RUN_INT8="${RUN_INT8:-1}"
RUN_FITQ="${RUN_FITQ:-1}"
PRESETS="${PRESETS:-quality balanced compact ultra}"
BEAM="${BEAM:-64}"
ALPHA="${ALPHA:-1.0}"
DAMP="${DAMP:-0.01}"
GPTAQ_DAMP="${GPTAQ_DAMP:-0.05}"
MAX_REL_SHIFT="${MAX_REL_SHIFT:-0.35}"
PROMPTS="${PROMPTS:-4}"
STEPS="${STEPS:-4}"
VID_STEPS="${VID_STEPS:-8}"
IMG_RES="${IMG_RES:-1536}"
VID_W="${VID_W:-${VID_RES:-512}}"
VID_H="${VID_H:-${VID_RES:-320}}"
VID_FRAMES="${VID_FRAMES:-124}"
VID_EDGE_START="${VID_EDGE_START:-3}"
VID_EDGE_END="${VID_EDGE_END:-2}"
FORCE_REQUANT="${FORCE_REQUANT:-0}"
AUTO_STOP_POD="${AUTO_STOP_POD:-0}"
CLIP_REPO="${CLIP_REPO:-Comfy-Org/MiniMax-H3}"
CLIP_FILE="${CLIP_FILE:-text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors}"
WORK_DIR="${WORK_DIR:-/workspace/minimax_h3_gptaq}"
UPLOAD_HF="${UPLOAD_HF:-1}"
ASYNC_UPLOAD="${ASYNC_UPLOAD:-1}"
RUN_EVAL="${RUN_EVAL:-1}"
EVAL_IMG_RES="${EVAL_IMG_RES:-2048}"
EVAL_IMG_STEPS="${EVAL_IMG_STEPS:-6}"
EVAL_IMG_CFG="${EVAL_IMG_CFG:-1.0}"
EVAL_VID_W="${EVAL_VID_W:-768}"
EVAL_VID_H="${EVAL_VID_H:-512}"
EVAL_VID_FRAMES="${EVAL_VID_FRAMES:-73}"
EVAL_VID_STEPS="${EVAL_VID_STEPS:-20}"
EVAL_VID_CFG="${EVAL_VID_CFG:-1.0}"
EVAL_VID_SAMPLER="${EVAL_VID_SAMPLER:-res_multistep}"
HF_REPO_VIDEO="${HF_REPO_VIDEO:-}"
HF_REPO_IMAGE="${HF_REPO_IMAGE:-}"
CLEANUP_SRC="${CLEANUP_SRC:-0}"
CLEANUP_OUT="${CLEANUP_OUT:-0}"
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

COMFY_DIR="${WORK_DIR}/ComfyUI"
FITQ_DIR="${COMFY_DIR}/custom_nodes/ComfyUI-FITQ"
SAMPLES_DIR="${WORK_DIR}/samples"
OUT_DIR="${WORK_DIR}/models_out"
STATS_DIR="${WORK_DIR}/stats"
EXAMPLES_DIR="${WORK_DIR}/examples"
mkdir -p "${WORK_DIR}" "${SAMPLES_DIR}" "${OUT_DIR}" "${STATS_DIR}" "${EXAMPLES_DIR}"
GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"

echo "=================================================================="
echo " MiniMax-H3 / H3-Image Asymmetric Block LDLQ (GPTAQ) Cloud Runner"
echo "=================================================================="
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader
free -h | awk '/Mem:/ {print "Host RAM:", $2, "(avail:", $7 ")"}'
df -h "${WORK_DIR}" | awk 'NR==2 {print "Disk free:", $4, "at", $6}'
echo "Models:  ${MODELS}"
echo "Formats: INT8=${RUN_INT8} | FITQ=${RUN_FITQ} (presets: ${PRESETS} | beam=${BEAM})"
echo "GPTAQ:   alpha=${ALPHA}, damp=${DAMP}, gptaq_damp=${GPTAQ_DAMP}, max_rel_shift=${MAX_REL_SHIFT}"
echo "Upload:  UPLOAD_HF=${UPLOAD_HF} (async=${ASYNC_UPLOAD}) | RUN_EVAL=${RUN_EVAL} | CLEANUP_SRC=${CLEANUP_SRC} | CLEANUP_OUT=${CLEANUP_OUT}"
echo "=================================================================="

echo "=== [1/5] Installing Python transfer/hub deps & checking HF auth ==="
"${PYTHON_BIN}" -m pip install -q --upgrade "huggingface_hub[hf_transfer]" safetensors numpy imageio-ffmpeg pillow
export HF_XET_HIGH_PERFORMANCE=1
# Redirect large HF model cache onto WORK_DIR (/workspace), and place Xet staging cache on local /tmp
# when /tmp has >= 15 GiB free to avoid competing with /workspace network I/O during async uploads.
export HF_HUB_CACHE="${HF_HUB_CACHE:-${WORK_DIR}/.hf_cache/hub}"
if [[ -z "${HF_XET_CACHE:-}" ]]; then
    TMP_AVAIL_KB="$(df -Pk /tmp 2>/dev/null | awk 'NR==2 {print $4}' || echo 0)"
    if [[ "${TMP_AVAIL_KB:-0}" -ge 15728640 ]]; then
        export HF_XET_CACHE="/tmp/minimax_h3_hf_xet_cache"
    else
        export HF_XET_CACHE="${WORK_DIR}/.hf_cache/xet"
    fi
fi
export TRITON_CACHE_DIR="${WORK_DIR}/.triton_cache"
mkdir -p "${HF_HUB_CACHE}" "${HF_XET_CACHE}" "${TRITON_CACHE_DIR}"

HF_USER="$("${PYTHON_BIN}" - <<'PY'
from huggingface_hub import HfApi
try:
    info = HfApi().whoami()
    print(info.get("name", ""))
except Exception:
    print("")
PY
)"
if [[ -n "${HF_USER}" ]]; then
    echo "HuggingFace authenticated as: ${HF_USER}"
else
    if [[ "${UPLOAD_HF}" == "1" ]]; then
        echo "ERROR: UPLOAD_HF=1 requires 'hf auth login' (or HF_TOKEN) before running." >&2
        exit 1
    fi
    echo "WARNING: HuggingFace is not authenticated (UPLOAD_HF=0, local-only mode)."
fi

echo "=== [2/5] Installing / updating ComfyUI + ComfyUI-FITQ ==="
if [[ ! -d "${COMFY_DIR}/.git" ]]; then
    git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git "${COMFY_DIR}"
else
    git -C "${COMFY_DIR}" pull --ff-only || true
fi

if [[ ! -d "${FITQ_DIR}/.git" ]]; then
    git clone --depth 1 https://github.com/IHaBiS02/ComfyUI-FITQ.git "${FITQ_DIR}"
else
    git -C "${FITQ_DIR}" pull --ff-only || true
fi

# Install ComfyUI requirements without overwriting the container's preinstalled CUDA PyTorch wheel.
grep -Ev '^(torch|torchvision|torchaudio)([[:space:]=<>!~]|$)' "${COMFY_DIR}/requirements.txt" > "${WORK_DIR}/comfy_reqs_notorch.txt"
"${PYTHON_BIN}" -m pip install -q -r "${WORK_DIR}/comfy_reqs_notorch.txt"
if [[ -f "${FITQ_DIR}/requirements.txt" ]]; then
    grep -Ev '^(torch|torchvision|torchaudio)([[:space:]=<>!~]|$)' "${FITQ_DIR}/requirements.txt" > "${WORK_DIR}/fitq_reqs_notorch.txt"
    "${PYTHON_BIN}" -m pip install -q -r "${WORK_DIR}/fitq_reqs_notorch.txt"
fi

if ! command -v g++ >/dev/null 2>&1; then
    echo "WARNING: g++ not found on PATH; FITQ CUDA JIT requires g++." >&2
fi
"${PYTHON_BIN}" - "${FITQ_DIR}" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
from fitq_comfy import cuda_rt
print("FITQ CUDA JIT runtime available:", cuda_rt.is_runtime_available())
PY

echo "=== [3/5] Downloading shared MiniMax-H3 Qwen3-VL 32B text encoder ==="
TE_DIR="${COMFY_DIR}/models/text_encoders"
DM_DIR="${COMFY_DIR}/models/diffusion_models"
VAE_DIR="${COMFY_DIR}/models/vae"
mkdir -p "${TE_DIR}" "${DM_DIR}" "${VAE_DIR}"

hf_fetch_link() {
    local repo="$1"
    local filename="$2"
    local dst_dir="$3"
    local dst="${dst_dir}/$(basename "${filename}")"
    if [[ ! -f "${dst}" ]]; then
        "${PYTHON_BIN}" - "${repo}" "${filename}" "${dst_dir}" <<'PY'
import os, sys
from huggingface_hub import hf_hub_download
repo, filename, dst_dir = sys.argv[1], sys.argv[2], sys.argv[3]
cached = hf_hub_download(repo_id=repo, filename=filename)
dst = os.path.join(dst_dir, os.path.basename(filename))
if os.path.lexists(dst):
    os.remove(dst)
os.symlink(cached, dst)
print("Ready:", dst, "->", cached)
PY
    else
        echo "Using existing: ${dst}"
    fi
}

CLIP_BASENAME="$(basename "${CLIP_FILE}")"
CLIP_LOCAL="${TE_DIR}/${CLIP_BASENAME}"
hf_fetch_link "${CLIP_REPO}" "${CLIP_FILE}" "${TE_DIR}"

IMG_VAE_LOCAL="${VAE_DIR}/minimax_h3_image_vae_fp16.safetensors"
VID_VAE_LOCAL="${VAE_DIR}/minimax_h3_video_vae_int8_convrot.safetensors"
AUD_VAE_LOCAL="${VAE_DIR}/minimax_h3_audio_vae_fp32.safetensors"
if [[ "${RUN_EVAL}" == "1" ]]; then
    echo "=== [3b/5] Downloading MiniMax-H3 VAEs for sample image/video evaluation ==="
    if [[ " ${MODELS} " == *" h3-image "* ]]; then
        hf_fetch_link "Comfy-Org/MiniMax-H3-Image" "vae/minimax_h3_image_vae_fp16.safetensors" "${VAE_DIR}"
    fi
    if [[ " ${MODELS} " == *" fl2va "* || " ${MODELS} " == *" ref2va "* ]]; then
        hf_fetch_link "Comfy-Org/MiniMax-H3" "vae/minimax_h3_video_vae_int8_convrot.safetensors" "${VAE_DIR}"
        hf_fetch_link "Comfy-Org/MiniMax-H3" "vae/minimax_h3_audio_vae_fp32.safetensors" "${VAE_DIR}"
    fi
fi

update_hf_readme() {
    local repo_id="$1"
    local kind="$2"
    local add_file="${3:-}"
    local add_stats="${4:-}"
    local model_stem="${5:-}"
    local add_eval="${6:-}"
    local manifest="${STATS_DIR}/manifest_${kind}.json"
    local extra=()
    if [[ -n "${add_file}" ]]; then
        extra+=(--add-file "${add_file}")
    fi
    if [[ -n "${add_stats}" && -f "${add_stats}" ]]; then
        extra+=(--add-stats "${add_stats}")
    fi
    if [[ -n "${add_eval}" && -f "${add_eval}" ]]; then
        extra+=(--add-eval "${add_eval}")
    fi
    if [[ -n "${model_stem}" ]]; then
        extra+=(--model-stem "${model_stem}")
    fi
    if [[ "${UPLOAD_HF}" == "1" ]]; then
        extra+=(--upload)
    fi
    "${PYTHON_BIN}" "${FITQ_DIR}/scripts/update_minimax_h3_hf_readme.py" \
        --repo-id "${repo_id}" \
        --kind "${kind}" \
        --manifest "${manifest}" \
        --gpu-name "${GPU_NAME}" \
        "${extra[@]}"
}

upload_example_file() {
    local local_file="$1"
    local repo_id="$2"
    if [[ "${UPLOAD_HF}" != "1" || -z "${local_file}" || ! -f "${local_file}" ]]; then
        return 0
    fi
    local fname
    fname="$(basename "${local_file}")"
    echo ">>> Uploading example examples/${fname} -> https://huggingface.co/${repo_id}"
    "${PYTHON_BIN}" - "${local_file}" "${repo_id}" "${fname}" <<'PY'
import sys
from huggingface_hub import HfApi
local_file, repo_id, fname = sys.argv[1], sys.argv[2], sys.argv[3]
api = HfApi()
api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
api.upload_file(
    path_or_fileobj=local_file,
    path_in_repo=f"examples/{fname}",
    repo_id=repo_id,
    repo_type="model",
    commit_message=f"Upload example {fname}",
)
print("Uploaded example:", f"{repo_id}/examples/{fname}")
PY
}

run_sample_eval() {
    local kind="$1"
    local model_path="$2"
    local out_media="$3"
    local eval_json="$4"
    local ref_npz="$5"
    local cond_cache="$6"
    local is_ref="$7"
    if [[ "${RUN_EVAL}" != "1" ]]; then
        return 0
    fi
    local extra=()
    if [[ "${kind}" == "image" ]]; then
        extra+=(--vae "${IMG_VAE_LOCAL}" --width "${EVAL_IMG_RES}" --height "${EVAL_IMG_RES}" --steps "${EVAL_IMG_STEPS}" --cfg "${EVAL_IMG_CFG}" --sampler euler)
    else
        extra+=(--vae "${VID_VAE_LOCAL}" --audio-vae "${AUD_VAE_LOCAL}" --width "${EVAL_VID_W}" --height "${EVAL_VID_H}" --frames "${EVAL_VID_FRAMES}" --steps "${EVAL_VID_STEPS}" --cfg "${EVAL_VID_CFG}" --sampler "${EVAL_VID_SAMPLER}")
    fi
    if [[ "${is_ref}" == "1" ]]; then
        extra+=(--save-ref-frames)
    fi
    echo ">>> [EVAL:${kind}] Generating sample $(basename "${out_media}") from $(basename "${model_path}")..."
    if ! "${PYTHON_BIN}" "${FITQ_DIR}/scripts/eval_minimax_h3_sample.py" \
        --kind "${kind}" \
        --comfy-dir "${COMFY_DIR}" \
        --model "${model_path}" \
        --clip "${CLIP_LOCAL}" \
        --out "${out_media}" \
        --ref-frames "${ref_npz}" \
        --cond-cache "${cond_cache}" \
        --stats-json "${eval_json}" \
        "${extra[@]}"; then
        echo "WARNING: Sample evaluation failed for $(basename "${model_path}"); continuing quantization pipeline." >&2
    fi
}

remote_file_exists() {
    local repo_id="$1"
    local fname="$2"
    if [[ "${UPLOAD_HF}" != "1" || "${FORCE_REQUANT}" == "1" ]]; then
        return 1
    fi
    "${PYTHON_BIN}" - "${repo_id}" "${fname}" <<'PY'
import sys
from huggingface_hub import HfApi
repo_id, fname = sys.argv[1], sys.argv[2]
sys.exit(0 if HfApi().file_exists(repo_id=repo_id, filename=fname, repo_type="model") else 1)
PY
}

upload_and_maybe_cleanup() {
    local local_file="$1"
    local repo_id="$2"
    if [[ "${UPLOAD_HF}" != "1" ]]; then
        return 0
    fi
    local fname
    fname="$(basename "${local_file}")"
    echo ">>> Uploading ${fname} -> https://huggingface.co/${repo_id}"
    "${PYTHON_BIN}" - "${local_file}" "${repo_id}" "${fname}" <<'PY'
import sys, time
from huggingface_hub import HfApi
local_file, repo_id, fname = sys.argv[1], sys.argv[2], sys.argv[3]
api = HfApi()
api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
for attempt in range(1, 4):
    try:
        api.upload_file(
            path_or_fileobj=local_file,
            path_in_repo=fname,
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Upload {fname}",
        )
        print("Uploaded:", f"{repo_id}/{fname}")
        break
    except Exception as exc:
        if attempt == 3:
            raise
        wait_s = 10 * attempt
        print(f"Upload attempt {attempt} failed ({exc}); retrying in {wait_s}s...", flush=True)
        time.sleep(wait_s)
PY
    if [[ "${CLEANUP_OUT}" == "1" ]]; then
        echo ">>> CLEANUP_OUT=1: removing uploaded local file ${local_file}"
        rm -f "${local_file}"
    fi
}

UPLOAD_PID=""
UPLOAD_LABEL=""
UPLOAD_LOG="${WORK_DIR}/upload_bg.log"

cleanup_on_exit() {
    if [[ -n "${UPLOAD_PID}" ]] && kill -0 "${UPLOAD_PID}" 2>/dev/null; then
        echo ">>> Cleaning up in-flight background upload pid=${UPLOAD_PID}..." >&2
        kill "${UPLOAD_PID}" 2>/dev/null || true
    fi
}
trap cleanup_on_exit INT TERM

wait_pending_upload() {
    if [[ -n "${UPLOAD_PID}" ]]; then
        echo ">>> Waiting for previous background upload (${UPLOAD_LABEL}, pid=${UPLOAD_PID})..."
        if ! wait "${UPLOAD_PID}"; then
            echo "ERROR: Background upload failed for ${UPLOAD_LABEL}. Recent log:" >&2
            tail -n 40 "${UPLOAD_LOG}" >&2 || true
            UPLOAD_PID=""
            return 1
        fi
        echo ">>> Background upload complete: ${UPLOAD_LABEL}"
        UPLOAD_PID=""
        UPLOAD_LABEL=""
    fi
}

enqueue_upload_and_readme() {
    local local_file="$1"
    local repo_id="$2"
    local kind="$3"
    local fname="$4"
    local stats_json="$5"
    local model_stem="$6"
    local sample_file="${7:-}"
    local eval_json="${8:-}"

    if [[ "${UPLOAD_HF}" != "1" ]]; then
        update_hf_readme "${repo_id}" "${kind}" "${fname}" "${stats_json}" "${model_stem}" "${eval_json}"
        return 0
    fi

    # Keep at most 1 upload in flight: prevents README/manifest commit races and caps disk overhead.
    wait_pending_upload

    if [[ "${ASYNC_UPLOAD}" == "1" ]]; then
        UPLOAD_LABEL="${repo_id}/${fname}"
        echo ">>> [BG] Queued async upload & README update: ${UPLOAD_LABEL} (log: ${UPLOAD_LOG})"
        (
            if [[ -n "${local_file}" && -f "${local_file}" ]]; then
                upload_and_maybe_cleanup "${local_file}" "${repo_id}"
            fi
            upload_example_file "${sample_file}" "${repo_id}"
            update_hf_readme "${repo_id}" "${kind}" "${fname}" "${stats_json}" "${model_stem}" "${eval_json}"
        ) >>"${UPLOAD_LOG}" 2>&1 &
        UPLOAD_PID=$!
    else
        if [[ -n "${local_file}" && -f "${local_file}" ]]; then
            upload_and_maybe_cleanup "${local_file}" "${repo_id}"
        fi
        upload_example_file "${sample_file}" "${repo_id}"
        update_hf_readme "${repo_id}" "${kind}" "${fname}" "${stats_json}" "${model_stem}" "${eval_json}"
    fi
}

echo "=== [4/5] Downloading models, quantizing (INT8 + 4 FITQ presets) & uploading ==="
for M in ${MODELS}; do
    case "${M}" in
        h3-image)
            SRC_REPO="Comfy-Org/MiniMax-H3-Image"
            SRC_FILE="diffusion_models/minimax_h3_image_pruned_bf16.safetensors"
            OUT_STEM="minimax_h3_image_pruned"
            CAP_W="${IMG_RES}"
            CAP_H="${IMG_RES}"
            CAP_STEPS="${STEPS}"
            CAP_FRAMES="1"
            CAP_SAMPLER="euler"
            EDGE_ARGS=(--edge-blocks-start 1 --edge-blocks-end 1)
            HF_KIND="image"
            TARGET_HF_REPO="${HF_REPO_IMAGE:-${HF_USER}/MiniMax-H3-Image-FITQ}"
            ;;
        fl2va)
            SRC_REPO="Comfy-Org/MiniMax-H3"
            SRC_FILE="diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors"
            OUT_STEM="minimax_h3_fl2va_pruned"
            CAP_W="${VID_W}"
            CAP_H="${VID_H}"
            CAP_STEPS="${VID_STEPS}"
            CAP_FRAMES="${VID_FRAMES}"
            CAP_SAMPLER="res_multistep"
            EDGE_ARGS=(--edge-blocks-start "${VID_EDGE_START}" --edge-blocks-end "${VID_EDGE_END}")
            HF_KIND="video"
            TARGET_HF_REPO="${HF_REPO_VIDEO:-${HF_USER}/MiniMax-H3-FITQ}"
            ;;
        ref2va)
            SRC_REPO="Comfy-Org/MiniMax-H3"
            SRC_FILE="diffusion_models/minimax_h3_ref2va_pruned_bf16.safetensors"
            OUT_STEM="minimax_h3_ref2va_pruned"
            CAP_W="${VID_W}"
            CAP_H="${VID_H}"
            CAP_STEPS="${VID_STEPS}"
            CAP_FRAMES="${VID_FRAMES}"
            CAP_SAMPLER="res_multistep"
            EDGE_ARGS=(--edge-blocks-start "${VID_EDGE_START}" --edge-blocks-end "${VID_EDGE_END}")
            HF_KIND="video"
            TARGET_HF_REPO="${HF_REPO_VIDEO:-${HF_USER}/MiniMax-H3-FITQ}"
            ;;
        *)
            echo "ERROR: Unknown model '${M}' (expected: h3-image, fl2va, ref2va)" >&2
            exit 1
            ;;
    esac

    wait_pending_upload
    update_hf_readme "${TARGET_HF_REPO}" "${HF_KIND}"

    SRC_LOCAL="${DM_DIR}/$(basename "${SRC_FILE}")"
    SAMPLE_FILE="${SAMPLES_DIR}/${OUT_STEM}_p${PROMPTS}_s${CAP_STEPS}_${CAP_W}x${CAP_H}_f${CAP_FRAMES}_v2_samples.pt"
    EVAL_EXT="webp"
    if [[ "${HF_KIND}" == "video" ]]; then
        EVAL_EXT="mp4"
    fi
    REF_FRAMES_NPZ="${SAMPLES_DIR}/${OUT_STEM}_bf16_ref_frames.npz"
    EVAL_COND_CACHE="${SAMPLES_DIR}/${OUT_STEM}_eval_cond.pt"

    echo ""
    echo "------------------------------------------------------------------"
    echo " Model: ${M} (${SRC_REPO} :: ${SRC_FILE})"
    echo " Target HF repo: ${TARGET_HF_REPO}"
    echo "------------------------------------------------------------------"
    hf_fetch_link "${SRC_REPO}" "${SRC_FILE}" "${DM_DIR}"

    if [[ "${RUN_EVAL}" == "1" && ! -f "${REF_FRAMES_NPZ}" ]]; then
        BF16_NAME="$(basename "${SRC_FILE}")"
        BF16_MEDIA="${EXAMPLES_DIR}/${OUT_STEM}_bf16.${EVAL_EXT}"
        BF16_EVAL="${STATS_DIR}/${BF16_NAME}.eval.json"
        run_sample_eval "${HF_KIND}" "${SRC_LOCAL}" "${BF16_MEDIA}" "${BF16_EVAL}" "${REF_FRAMES_NPZ}" "${EVAL_COND_CACHE}" "1"
        if [[ -f "${BF16_EVAL}" ]]; then
            enqueue_upload_and_readme "" "${TARGET_HF_REPO}" "${HF_KIND}" "${BF16_NAME}" "" "${OUT_STEM}" "${BF16_MEDIA}" "${BF16_EVAL}"
        fi
    fi

    if [[ ! -f "${SAMPLE_FILE}" ]]; then
        echo ">>> [${M}] Capturing blocks.0 calibration samples (${PROMPTS} prompts x ${CAP_STEPS} steps, ${CAP_W}x${CAP_H}x${CAP_FRAMES}, ${CAP_SAMPLER})..."
        "${PYTHON_BIN}" "${FITQ_DIR}/scripts/quantize_minimax_h3_gptaq.py" \
            --comfy-dir "${COMFY_DIR}" \
            --source "${SRC_LOCAL}" \
            --clip "${CLIP_LOCAL}" \
            --prompts "${PROMPTS}" \
            --steps "${CAP_STEPS}" \
            --width "${CAP_W}" \
            --height "${CAP_H}" \
            --frames "${CAP_FRAMES}" \
            --sampler "${CAP_SAMPLER}" \
            --save-samples "${SAMPLE_FILE}" \
            --capture-only
    else
        echo ">>> [${M}] Reusing cached calibration samples: ${SAMPLE_FILE}"
    fi

    if [[ "${RUN_INT8}" == "1" ]]; then
        INT8_NAME="${OUT_STEM}-int8convrot-gptaq.safetensors"
        OUT_INT8="${OUT_DIR}/${INT8_NAME}"
        STATS_INT8="${STATS_DIR}/${INT8_NAME}.json"
        if remote_file_exists "${TARGET_HF_REPO}" "${INT8_NAME}"; then
            echo ">>> [${M}] Already on HF (${TARGET_HF_REPO}/${INT8_NAME}), skipping."
        else
            if [[ ! -f "${OUT_INT8}" ]]; then
                echo ">>> [${M}] Quantizing INT8-ConvRot Asymmetric Block LDLQ -> ${OUT_INT8}"
                "${PYTHON_BIN}" "${FITQ_DIR}/scripts/quantize_minimax_h3_gptaq.py" \
                    --comfy-dir "${COMFY_DIR}" \
                    --source "${SRC_LOCAL}" \
                    --out "${OUT_INT8}" \
                    --stats-json "${STATS_INT8}" \
                    --format int8_convrot \
                    --load-samples "${SAMPLE_FILE}" \
                    --alpha "${ALPHA}" \
                    --damp "${DAMP}" \
                    --gptaq-damp "${GPTAQ_DAMP}" \
                    --max-rel-shift "${MAX_REL_SHIFT}" \
                    "${EDGE_ARGS[@]}"
            else
                echo ">>> [${M}] Found local file, uploading: ${OUT_INT8}"
            fi
            INT8_MEDIA="${EXAMPLES_DIR}/${OUT_STEM}-int8convrot-gptaq.${EVAL_EXT}"
            INT8_EVAL="${STATS_DIR}/${INT8_NAME}.eval.json"
            run_sample_eval "${HF_KIND}" "${OUT_INT8}" "${INT8_MEDIA}" "${INT8_EVAL}" "${REF_FRAMES_NPZ}" "${EVAL_COND_CACHE}" "0"
            enqueue_upload_and_readme "${OUT_INT8}" "${TARGET_HF_REPO}" "${HF_KIND}" "${INT8_NAME}" "${STATS_INT8}" "${OUT_STEM}" "${INT8_MEDIA}" "${INT8_EVAL}"
        fi
    fi

    if [[ "${RUN_FITQ}" == "1" ]]; then
        for PRESET in ${PRESETS}; do
            FITQ_NAME="${OUT_STEM}-fitq-${PRESET}-gptaq.safetensors"
            OUT_FITQ="${OUT_DIR}/${FITQ_NAME}"
            STATS_FITQ="${STATS_DIR}/${FITQ_NAME}.json"
            if remote_file_exists "${TARGET_HF_REPO}" "${FITQ_NAME}"; then
                echo ">>> [${M}/${PRESET}] Already on HF (${TARGET_HF_REPO}/${FITQ_NAME}), skipping."
                continue
            fi
            if [[ ! -f "${OUT_FITQ}" ]]; then
                echo ">>> [${M}/${PRESET}] Quantizing FITQ (${PRESET}, beam=${BEAM}) Asymmetric Block LDLQ -> ${OUT_FITQ}"
                "${PYTHON_BIN}" "${FITQ_DIR}/scripts/quantize_minimax_h3_gptaq.py" \
                    --comfy-dir "${COMFY_DIR}" \
                    --source "${SRC_LOCAL}" \
                    --out "${OUT_FITQ}" \
                    --stats-json "${STATS_FITQ}" \
                    --format fitq \
                    --preset "${PRESET}" \
                    --beam "${BEAM}" \
                    --load-samples "${SAMPLE_FILE}" \
                    --alpha "${ALPHA}" \
                    --damp "${DAMP}" \
                    --gptaq-damp "${GPTAQ_DAMP}" \
                    --max-rel-shift "${MAX_REL_SHIFT}" \
                    "${EDGE_ARGS[@]}"
            else
                echo ">>> [${M}/${PRESET}] Found local file, uploading: ${OUT_FITQ}"
            fi
            FITQ_MEDIA="${EXAMPLES_DIR}/${OUT_STEM}-fitq-${PRESET}-gptaq.${EVAL_EXT}"
            FITQ_EVAL="${STATS_DIR}/${FITQ_NAME}.eval.json"
            run_sample_eval "${HF_KIND}" "${OUT_FITQ}" "${FITQ_MEDIA}" "${FITQ_EVAL}" "${REF_FRAMES_NPZ}" "${EVAL_COND_CACHE}" "0"
            enqueue_upload_and_readme "${OUT_FITQ}" "${TARGET_HF_REPO}" "${HF_KIND}" "${FITQ_NAME}" "${STATS_FITQ}" "${OUT_STEM}" "${FITQ_MEDIA}" "${FITQ_EVAL}"
        done
    fi

    if [[ "${CLEANUP_SRC}" == "1" ]]; then
        echo ">>> [${M}] Cleaning up BF16 source symlink, snapshot link, blob & Xet cache..."
        SNAP_LINK="$(readlink "${SRC_LOCAL}" || true)"
        REAL_SRC="$(readlink -f "${SRC_LOCAL}" || true)"
        rm -f "${SRC_LOCAL}"
        if [[ -n "${SNAP_LINK}" && -L "${SNAP_LINK}" ]]; then
            rm -f "${SNAP_LINK}"
        fi
        if [[ -n "${REAL_SRC}" && -f "${REAL_SRC}" ]]; then
            rm -f "${REAL_SRC}"
        fi
        rm -rf "${HF_XET_CACHE:?}/"* 2>/dev/null || true
    fi
done

wait_pending_upload

echo ""
echo "=== [5/5] ALL DONE! Remaining local outputs ==="
ls -lh "${OUT_DIR}" || true
