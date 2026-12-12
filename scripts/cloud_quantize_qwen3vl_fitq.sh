#!/usr/bin/env bash
# ==============================================================================
# One-shot Cloud Quantizer for MiniMax-H3 Qwen3-VL 32B Text Encoder (FITQ GPTAQ)
#
# Quick run on a fresh RunPod (RTX 4090 / RTX PRO 4500 / RTX 5090, 100GB Container Disk):
#   pip install -q --upgrade "huggingface_hub[hf_transfer]" safetensors && hf auth login
#   curl -fsSL https://raw.githubusercontent.com/IHaBiS02/ComfyUI-FITQ/main/scripts/cloud_quantize_qwen3vl_fitq.sh | bash
#
# Optional env vars:
#   PRESETS="compact balanced"       # FITQ presets to quantize & upload
#   ALPHA="1.0"                      # GPTAQ asymmetric compensation factor
#   BEAM="32"                        # Trellis Viterbi beam width
#   UPLOAD_HF="1"                    # 1 = upload to ${HF_REPO}/text_encoders/
#   CLEANUP_OUT="1"                  # 1 = remove local output after successful upload
#   WORK_DIR="/root/te_quant"        # Fast local container disk (auto-reuses /workspace if present)
#   AUTO_STOP_POD="0"                # 1 = run `runpodctl stop pod $RUNPOD_POD_ID` on completion
# ==============================================================================
set -euo pipefail

PRESETS="${PRESETS:-compact balanced}"
ALPHA="${ALPHA:-1.0}"
DAMP="${DAMP:-0.01}"
GPTAQ_DAMP="${GPTAQ_DAMP:-0.05}"
MAX_REL_SHIFT="${MAX_REL_SHIFT:-0.35}"
BEAM="${BEAM:-32}"
MODE="${MODE:-gptaq}"
RTN_DOWN_PROJ="${RTN_DOWN_PROJ:-0}"
UPLOAD_HF="${UPLOAD_HF:-1}"
CLEANUP_OUT="${CLEANUP_OUT:-1}"
AUTO_STOP_POD="${AUTO_STOP_POD:-0}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [[ -z "${WORK_DIR:-}" ]]; then
    if [[ -d "/root/te_quant/ComfyUI" ]]; then
        WORK_DIR="/root/te_quant"
    elif [[ -d "/workspace/minimax_h3_gptaq/ComfyUI" ]]; then
        WORK_DIR="/workspace/minimax_h3_gptaq"
    else
        WORK_DIR="/root/te_quant"
    fi
fi

COMFY_DIR="${WORK_DIR}/ComfyUI"
FITQ_DIR="${COMFY_DIR}/custom_nodes/ComfyUI-FITQ"
TE_DIR="${COMFY_DIR}/models/text_encoders"
SRC_PATH="${TE_DIR}/qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
OUT_DIR="${WORK_DIR}/models_out"

export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_CACHE="${HF_HUB_CACHE:-${WORK_DIR}/.hf_cache/hub}"
export HF_XET_CACHE="${HF_XET_CACHE:-${WORK_DIR}/.hf_cache/xet}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${WORK_DIR}/.triton_cache}"
mkdir -p "${OUT_DIR}" "${HF_HUB_CACHE}" "${HF_XET_CACHE}" "${TRITON_CACHE_DIR}"

echo "=================================================================="
echo " MiniMax-H3 Qwen3-VL 32B Text Encoder FITQ GPTAQ Cloud Runner"
echo "=================================================================="
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader
echo "Work dir: ${WORK_DIR} ($(df -PTh "${WORK_DIR}" 2>/dev/null | awk 'NR==2 {print $2 ", " $5 " free"}'))"
echo "Presets:  ${PRESETS} | mode=${MODE} alpha=${ALPHA} beam=${BEAM} rtn_down_proj=${RTN_DOWN_PROJ}"
echo "Upload:   UPLOAD_HF=${UPLOAD_HF} CLEANUP_OUT=${CLEANUP_OUT} AUTO_STOP_POD=${AUTO_STOP_POD}"
echo "=================================================================="

echo "=== [1/4] Checking deps & HuggingFace auth ==="
"${PYTHON_BIN}" -m pip install -q --upgrade "huggingface_hub[hf_transfer]" safetensors

HF_AUTH_USER="$("${PYTHON_BIN}" - <<'PY'
from huggingface_hub import HfApi
try:
    print(HfApi().whoami().get("name", ""))
except Exception:
    print("")
PY
)"
if [[ "${UPLOAD_HF}" == "1" && -z "${HF_AUTH_USER}" ]]; then
    echo "ERROR: UPLOAD_HF=1 requires HuggingFace login. Run 'hf auth login' first." >&2
    exit 1
fi
HF_USER="${HF_USER:-${HF_AUTH_USER:-IHaBiS}}"
HF_REPO="${HF_REPO:-${HF_USER}/MiniMax-H3-FITQ}"
echo "Target HF repo: ${HF_REPO}"

echo "=== [2/4] Bootstrapping ComfyUI + ComfyUI-FITQ ==="
if [[ ! -d "${COMFY_DIR}/.git" ]]; then
    if [[ -d "${COMFY_DIR}" && ! -f "${COMFY_DIR}/main.py" ]]; then
        rm -rf "${COMFY_DIR}"
    fi
    git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git "${COMFY_DIR}"
fi
grep -viE '^(torch|torchvision|torchaudio)([<>=!~ ]|$)' "${COMFY_DIR}/requirements.txt" > /tmp/te_reqs.txt
"${PYTHON_BIN}" -m pip install -q -r /tmp/te_reqs.txt

mkdir -p "${COMFY_DIR}/custom_nodes" "${TE_DIR}"
if [[ ! -d "${FITQ_DIR}/.git" ]]; then
    git clone --depth 1 https://github.com/IHaBiS02/ComfyUI-FITQ.git "${FITQ_DIR}"
else
    git -C "${FITQ_DIR}" pull --ff-only || true
fi
"${PYTHON_BIN}" -c "import sys; sys.path.insert(0, '${FITQ_DIR}'); import fitq_comfy.cuda_rt as rt; print('FITQ CUDA JIT runtime available:', rt.is_runtime_available())"

echo "=== [3/4] Downloading source Qwen3-VL 32B INT8-ConvRot TE ==="
if [[ ! -f "${SRC_PATH}" ]]; then
    "${PYTHON_BIN}" - "${SRC_PATH}" <<'PY'
import os, sys
from huggingface_hub import hf_hub_download
dst = sys.argv[1]
p = hf_hub_download("Comfy-Org/MiniMax-H3", "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors")
if os.path.lexists(dst):
    os.remove(dst)
os.symlink(p, dst)
print("Ready:", dst, "->", p)
PY
else
    echo "Using existing: ${SRC_PATH}"
fi

echo "=== [4/4] Quantizing Qwen3-VL 32B FITQ (${PRESETS}) & uploading ==="
for PRESET in ${PRESETS}; do
    OUT_FILE="${OUT_DIR}/qwen3vl_32b_minimax_h3-fitq-${PRESET}-gptaq.safetensors"
    STATS_FILE="${OUT_DIR}/qwen3vl_32b_minimax_h3-fitq-${PRESET}-gptaq.json"
    echo ""
    echo "------------------------------------------------------------------"
    echo " Quantizing Qwen3-VL 32B FITQ preset=${PRESET} (alpha=${ALPHA}, beam=${BEAM})"
    echo "------------------------------------------------------------------"
    EXTRA_Q_ARGS=()
    [[ "${RTN_DOWN_PROJ}" == "1" ]] && EXTRA_Q_ARGS+=(--rtn-down-proj)
    "${PYTHON_BIN}" "${FITQ_DIR}/scripts/quantize_qwen3vl_fitq.py" \
        --source "${SRC_PATH}" \
        --out "${OUT_FILE}" \
        --mode "${MODE}" \
        --preset "${PRESET}" \
        --beam "${BEAM}" \
        --alpha "${ALPHA}" \
        --damp "${DAMP}" \
        --gptaq-damp "${GPTAQ_DAMP}" \
        --max-rel-shift "${MAX_REL_SHIFT}" \
        --comfy-dir "${COMFY_DIR}" \
        --stats-json "${STATS_FILE}" \
        "${EXTRA_Q_ARGS[@]}"

    if [[ "${UPLOAD_HF}" == "1" ]]; then
        echo ">>> Uploading ${OUT_FILE} to ${HF_REPO}/text_encoders/..."
        "${PYTHON_BIN}" - "${HF_REPO}" "${OUT_FILE}" "${STATS_FILE}" <<'PY'
import os, sys
from huggingface_hub import HfApi, CommitOperationAdd
repo, out_file, stats_file = sys.argv[1], sys.argv[2], sys.argv[3]
ops = [
    CommitOperationAdd(
        path_in_repo=f"text_encoders/{os.path.basename(out_file)}",
        path_or_fileobj=out_file,
    ),
]
if os.path.isfile(stats_file):
    ops.append(CommitOperationAdd(
        path_in_repo=f"text_encoders/{os.path.basename(stats_file)}",
        path_or_fileobj=stats_file,
    ))
HfApi().create_commit(
    repo_id=repo,
    repo_type="model",
    operations=ops,
    commit_message=f"Add Qwen3-VL 32B MiniMax-H3 FITQ ({os.path.basename(out_file)})",
)
print(f"Uploaded {os.path.basename(out_file)} to {repo}/text_encoders/")
PY
        if [[ "${CLEANUP_OUT}" == "1" ]]; then
            rm -f "${OUT_FILE}"
        fi
    fi
done

echo ""
echo "=== ALL QWEN3-VL 32B TE QUANTIZATION & UPLOADS COMPLETE! ==="
if [[ "${AUTO_STOP_POD}" == "1" && -n "${RUNPOD_POD_ID:-}" ]]; then
    echo ">>> AUTO_STOP_POD=1: stopping pod ${RUNPOD_POD_ID}..."
    runpodctl stop pod "${RUNPOD_POD_ID}" || true
fi
