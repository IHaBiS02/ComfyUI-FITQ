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
#   ALPHA=0.50                              # GPTAQ asymmetric shift strength
#   DAMP=0.01                               # LDLQ Hessian relative damping
#   GPTAQ_DAMP=0.05                         # GPTAQ shift relative damping
#   MAX_REL_SHIFT=0.35                      # Per-row L2 cap on ||delta_W||/||W||
#   PROMPTS=4                               # Calibration prompts (1..4)
#   STEPS=4                                 # Calibration denoising steps per prompt
#   IMG_RES=768                             # H3-Image calibration width & height (768 fits 48GB w/o offload)
#   VID_RES=512                             # H3-Video calibration width & height
#   VID_FRAMES=22                           # H3-Video calibration frames (17k+5 grid)
#   CLIP_FILE="text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
#   WORK_DIR="/workspace/minimax_h3_gptaq"
#   UPLOAD_HF=1                             # 1 = auto-upload each checkpoint to HF (default ON)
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
ALPHA="${ALPHA:-0.50}"
DAMP="${DAMP:-0.01}"
GPTAQ_DAMP="${GPTAQ_DAMP:-0.05}"
MAX_REL_SHIFT="${MAX_REL_SHIFT:-0.35}"
PROMPTS="${PROMPTS:-4}"
STEPS="${STEPS:-4}"
IMG_RES="${IMG_RES:-768}"
VID_RES="${VID_RES:-512}"
VID_FRAMES="${VID_FRAMES:-22}"
CLIP_REPO="${CLIP_REPO:-Comfy-Org/MiniMax-H3}"
CLIP_FILE="${CLIP_FILE:-text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors}"
WORK_DIR="${WORK_DIR:-/workspace/minimax_h3_gptaq}"
UPLOAD_HF="${UPLOAD_HF:-1}"
HF_REPO_VIDEO="${HF_REPO_VIDEO:-}"
HF_REPO_IMAGE="${HF_REPO_IMAGE:-}"
CLEANUP_SRC="${CLEANUP_SRC:-0}"
CLEANUP_OUT="${CLEANUP_OUT:-0}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

COMFY_DIR="${WORK_DIR}/ComfyUI"
FITQ_DIR="${COMFY_DIR}/custom_nodes/ComfyUI-FITQ"
SAMPLES_DIR="${WORK_DIR}/samples"
OUT_DIR="${WORK_DIR}/models_out"
mkdir -p "${WORK_DIR}" "${SAMPLES_DIR}" "${OUT_DIR}"

echo "=================================================================="
echo " MiniMax-H3 / H3-Image Asymmetric Block LDLQ (GPTAQ) Cloud Runner"
echo "=================================================================="
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader
free -h | awk '/Mem:/ {print "Host RAM:", $2, "(avail:", $7 ")"}'
df -h "${WORK_DIR}" | awk 'NR==2 {print "Disk free:", $4, "at", $6}'
echo "Models:  ${MODELS}"
echo "Formats: INT8=${RUN_INT8} | FITQ=${RUN_FITQ} (presets: ${PRESETS} | beam=${BEAM})"
echo "GPTAQ:   alpha=${ALPHA}, damp=${DAMP}, gptaq_damp=${GPTAQ_DAMP}, max_rel_shift=${MAX_REL_SHIFT}"
echo "Upload:  UPLOAD_HF=${UPLOAD_HF} | CLEANUP_SRC=${CLEANUP_SRC} | CLEANUP_OUT=${CLEANUP_OUT}"
echo "=================================================================="

echo "=== [1/5] Installing Python transfer/hub deps & checking HF auth ==="
"${PYTHON_BIN}" -m pip install -q --upgrade "huggingface_hub[hf_transfer]" safetensors numpy
export HF_HUB_ENABLE_HF_TRANSFER=1
# Redirect large model/xet caches onto WORK_DIR (/workspace) while keeping ~/.cache/huggingface/token from `hf auth login`
export HF_HUB_CACHE="${HF_HUB_CACHE:-${WORK_DIR}/.hf_cache/hub}"
export HF_XET_CACHE="${HF_XET_CACHE:-${WORK_DIR}/.hf_cache/xet}"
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

"${PYTHON_BIN}" -m pip install -q -r "${COMFY_DIR}/requirements.txt"
if [[ -f "${FITQ_DIR}/requirements.txt" ]]; then
    "${PYTHON_BIN}" -m pip install -q -r "${FITQ_DIR}/requirements.txt"
fi

echo "=== [3/5] Downloading shared MiniMax-H3 Qwen3-VL 32B text encoder ==="
TE_DIR="${COMFY_DIR}/models/text_encoders"
DM_DIR="${COMFY_DIR}/models/diffusion_models"
mkdir -p "${TE_DIR}" "${DM_DIR}"

CLIP_BASENAME="$(basename "${CLIP_FILE}")"
CLIP_LOCAL="${TE_DIR}/${CLIP_BASENAME}"
if [[ ! -f "${CLIP_LOCAL}" ]]; then
    "${PYTHON_BIN}" - "${CLIP_REPO}" "${CLIP_FILE}" "${TE_DIR}" <<'PY'
import os, sys
from huggingface_hub import hf_hub_download
repo, filename, dst_dir = sys.argv[1], sys.argv[2], sys.argv[3]
cached = hf_hub_download(repo_id=repo, filename=filename)
dst = os.path.join(dst_dir, os.path.basename(filename))
if os.path.lexists(dst):
    os.remove(dst)
os.symlink(cached, dst)
print("Ready text encoder:", dst, "->", cached)
PY
else
    echo "Using existing text encoder: ${CLIP_LOCAL}"
fi

ensure_hf_repo_readme() {
    local repo_id="$1"
    local kind="$2"
    if [[ "${UPLOAD_HF}" != "1" ]]; then
        return 0
    fi
    "${PYTHON_BIN}" - "${repo_id}" "${kind}" <<'PY'
import sys
from huggingface_hub import HfApi

repo_id, kind = sys.argv[1], sys.argv[2]
api = HfApi()
api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
if api.file_exists(repo_id=repo_id, filename="README.md", repo_type="model"):
    sys.exit(0)

if kind == "image":
    base_model = "MiniMaxAI/MiniMax-H3-Image"
    source_repo = "Comfy-Org/MiniMax-H3-Image"
    lic_name = "minimax-h3-image-community-license-agreement"
    lic_link = "https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE"
    title = "MiniMax-H3-Image FITQ & INT8-ConvRot (Asymmetric Block LDLQ / GPTAQ)"
else:
    base_model = "MiniMaxAI/MiniMax-H3"
    source_repo = "Comfy-Org/MiniMax-H3"
    lic_name = "minimax-h3-community-license-agreement"
    lic_link = "https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE"
    title = "MiniMax-H3 FITQ & INT8-ConvRot (Asymmetric Block LDLQ / GPTAQ)"

readme = f"""---
license: other
license_name: {lic_name}
license_link: {lic_link}
base_model:
  - {base_model}
tags:
  - comfyui
  - quantization
  - fitq
  - int8-convrot
  - ldlq
  - gptaq
---

# {title}

Quantized ComfyUI single-file checkpoints derived from [{source_repo}](https://huggingface.co/{source_repo}) (base model: [{base_model}](https://huggingface.co/{base_model})) using [ComfyUI-FITQ](https://github.com/IHaBiS02/ComfyUI-FITQ) sequential Asymmetric Block LDLQ (GPTAQ).

## Available Formats & Presets
- `*-int8convrot-gptaq.safetensors`: INT8-ConvRot (group=256) with Asymmetric Block LDLQ (native ComfyUI / `comfy-kitchen`)
- `*-fitq-quality-gptaq.safetensors`: FITQ `quality` (Attention `t6`, MLP `t5`, edge blocks BF16)
- `*-fitq-balanced-gptaq.safetensors`: FITQ `balanced` (Attention `t5`, MLP `t4`, edge blocks BF16)
- `*-fitq-compact-gptaq.safetensors`: FITQ `compact` (Attention `t4`, MLP `t3p5`, edge blocks BF16)
- `*-fitq-ultra-gptaq.safetensors`: FITQ `ultra` (Attention `t3p5`, MLP `t3`, edge blocks BF16)

FITQ checkpoints require [ComfyUI-FITQ](https://github.com/IHaBiS02/ComfyUI-FITQ) installed in `ComfyUI/custom_nodes/`.
"""
api.upload_file(
    path_or_fileobj=readme.encode("utf-8"),
    path_in_repo="README.md",
    repo_id=repo_id,
    repo_type="model",
    commit_message="Initialize model card",
)
print("Initialized HF README for:", repo_id)
PY
}

remote_file_exists() {
    local repo_id="$1"
    local fname="$2"
    if [[ "${UPLOAD_HF}" != "1" ]]; then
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
import sys
from huggingface_hub import HfApi
local_file, repo_id, fname = sys.argv[1], sys.argv[2], sys.argv[3]
api = HfApi()
api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
api.upload_file(
    path_or_fileobj=local_file,
    path_in_repo=fname,
    repo_id=repo_id,
    repo_type="model",
    commit_message=f"Upload {fname}",
)
print("Uploaded:", f"{repo_id}/{fname}")
PY
    if [[ "${CLEANUP_OUT}" == "1" ]]; then
        echo ">>> CLEANUP_OUT=1: removing uploaded local file ${local_file}"
        rm -f "${local_file}"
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
            HF_KIND="image"
            TARGET_HF_REPO="${HF_REPO_IMAGE:-${HF_USER}/MiniMax-H3-Image-FITQ}"
            ;;
        fl2va)
            SRC_REPO="Comfy-Org/MiniMax-H3"
            SRC_FILE="diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors"
            OUT_STEM="minimax_h3_fl2va_pruned"
            CAP_W="${VID_RES}"
            CAP_H="${VID_RES}"
            HF_KIND="video"
            TARGET_HF_REPO="${HF_REPO_VIDEO:-${HF_USER}/MiniMax-H3-FITQ}"
            ;;
        ref2va)
            SRC_REPO="Comfy-Org/MiniMax-H3"
            SRC_FILE="diffusion_models/minimax_h3_ref2va_pruned_bf16.safetensors"
            OUT_STEM="minimax_h3_ref2va_pruned"
            CAP_W="${VID_RES}"
            CAP_H="${VID_RES}"
            HF_KIND="video"
            TARGET_HF_REPO="${HF_REPO_VIDEO:-${HF_USER}/MiniMax-H3-FITQ}"
            ;;
        *)
            echo "ERROR: Unknown model '${M}' (expected: h3-image, fl2va, ref2va)" >&2
            exit 1
            ;;
    esac

    ensure_hf_repo_readme "${TARGET_HF_REPO}" "${HF_KIND}"

    SRC_LOCAL="${DM_DIR}/$(basename "${SRC_FILE}")"
    SAMPLE_FILE="${SAMPLES_DIR}/${OUT_STEM}_p${PROMPTS}_s${STEPS}_samples.pt"

    echo ""
    echo "------------------------------------------------------------------"
    echo " Model: ${M} (${SRC_REPO} :: ${SRC_FILE})"
    echo " Target HF repo: ${TARGET_HF_REPO}"
    echo "------------------------------------------------------------------"
    if [[ ! -f "${SRC_LOCAL}" ]]; then
        "${PYTHON_BIN}" - "${SRC_REPO}" "${SRC_FILE}" "${DM_DIR}" <<'PY'
import os, sys
from huggingface_hub import hf_hub_download
repo, filename, dst_dir = sys.argv[1], sys.argv[2], sys.argv[3]
cached = hf_hub_download(repo_id=repo, filename=filename)
dst = os.path.join(dst_dir, os.path.basename(filename))
if os.path.lexists(dst):
    os.remove(dst)
os.symlink(cached, dst)
print("Ready model:", dst, "->", cached)
PY
    else
        echo "Using existing model: ${SRC_LOCAL}"
    fi

    if [[ ! -f "${SAMPLE_FILE}" ]]; then
        echo ">>> [${M}] Capturing blocks.0 calibration samples (${PROMPTS} prompts x ${STEPS} steps)..."
        "${PYTHON_BIN}" "${FITQ_DIR}/scripts/quantize_minimax_h3_gptaq.py" \
            --comfy-dir "${COMFY_DIR}" \
            --source "${SRC_LOCAL}" \
            --clip "${CLIP_LOCAL}" \
            --prompts "${PROMPTS}" \
            --steps "${STEPS}" \
            --width "${CAP_W}" \
            --height "${CAP_H}" \
            --frames "${VID_FRAMES}" \
            --save-samples "${SAMPLE_FILE}" \
            --capture-only
    else
        echo ">>> [${M}] Reusing cached calibration samples: ${SAMPLE_FILE}"
    fi

    if [[ "${RUN_INT8}" == "1" ]]; then
        INT8_NAME="${OUT_STEM}-int8convrot-gptaq.safetensors"
        OUT_INT8="${OUT_DIR}/${INT8_NAME}"
        if remote_file_exists "${TARGET_HF_REPO}" "${INT8_NAME}"; then
            echo ">>> [${M}] Already on HF (${TARGET_HF_REPO}/${INT8_NAME}), skipping."
        else
            if [[ ! -f "${OUT_INT8}" ]]; then
                echo ">>> [${M}] Quantizing INT8-ConvRot Asymmetric Block LDLQ -> ${OUT_INT8}"
                "${PYTHON_BIN}" "${FITQ_DIR}/scripts/quantize_minimax_h3_gptaq.py" \
                    --comfy-dir "${COMFY_DIR}" \
                    --source "${SRC_LOCAL}" \
                    --out "${OUT_INT8}" \
                    --format int8_convrot \
                    --load-samples "${SAMPLE_FILE}" \
                    --alpha "${ALPHA}" \
                    --damp "${DAMP}" \
                    --gptaq-damp "${GPTAQ_DAMP}" \
                    --max-rel-shift "${MAX_REL_SHIFT}"
            else
                echo ">>> [${M}] Found local file, uploading: ${OUT_INT8}"
            fi
            upload_and_maybe_cleanup "${OUT_INT8}" "${TARGET_HF_REPO}"
        fi
    fi

    if [[ "${RUN_FITQ}" == "1" ]]; then
        for PRESET in ${PRESETS}; do
            FITQ_NAME="${OUT_STEM}-fitq-${PRESET}-gptaq.safetensors"
            OUT_FITQ="${OUT_DIR}/${FITQ_NAME}"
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
                    --format fitq \
                    --preset "${PRESET}" \
                    --beam "${BEAM}" \
                    --load-samples "${SAMPLE_FILE}" \
                    --alpha "${ALPHA}" \
                    --damp "${DAMP}" \
                    --gptaq-damp "${GPTAQ_DAMP}" \
                    --max-rel-shift "${MAX_REL_SHIFT}"
            else
                echo ">>> [${M}/${PRESET}] Found local file, uploading: ${OUT_FITQ}"
            fi
            upload_and_maybe_cleanup "${OUT_FITQ}" "${TARGET_HF_REPO}"
        done
    fi

    if [[ "${CLEANUP_SRC}" == "1" ]]; then
        echo ">>> [${M}] Cleaning up BF16 source symlink & HF cache blob to reclaim disk space..."
        REAL_SRC="$(readlink -f "${SRC_LOCAL}" || true)"
        rm -f "${SRC_LOCAL}"
        if [[ -n "${REAL_SRC}" && -f "${REAL_SRC}" ]]; then
            rm -f "${REAL_SRC}"
        fi
    fi
done

echo ""
echo "=== [5/5] ALL DONE! Remaining local outputs ==="
ls -lh "${OUT_DIR}" || true
