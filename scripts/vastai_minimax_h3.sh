#!/usr/bin/env bash
# Turnkey Vast.ai bootstrap & quantization runner for MiniMax-H3 / MiniMax-H3-Image (33B DiT).
# Usage examples:
#   MODEL=h3-image PRESET=compact bash scripts/vastai_minimax_h3.sh
#   MODEL=h3-video PRESET=balanced BEAM=64 bash scripts/vastai_minimax_h3.sh
#   MODEL=h3-image FORMAT=int8_convrot bash scripts/vastai_minimax_h3.sh
set -euo pipefail

MODEL="${MODEL:-h3-image}"           # h3-image | h3-video
FORMAT="${FORMAT:-fitq}"             # fitq | int8_convrot
PRESET="${PRESET:-compact}"          # quality (~22.5 GiB) | balanced (~18.5 GiB) | compact (~16 GiB) | ultra (~14 GiB)
BEAM="${BEAM:-32}"                   # 32 (fast) or 64 (max SQNR)
ROT_IN_MAX="${ROT_IN_MAX:-1024}"
SHARDED="${SHARDED:-0}"              # 0 = single ComfyUI .safetensors, 1 = HF sharded dir
WORK_DIR="${WORK_DIR:-/workspace/minimax_h3_work}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ "$MODEL" == "h3-image" ]]; then
    HF_REPO="${HF_REPO:-MiniMaxAI/MiniMax-H3-Image}"
    OUT_NAME="minimax-h3-image-${FORMAT}-${PRESET}"
elif [[ "$MODEL" == "h3-video" ]]; then
    HF_REPO="${HF_REPO:-MiniMaxAI/MiniMax-H3}"
    OUT_NAME="minimax-h3-${FORMAT}-${PRESET}"
else
    echo "Unknown MODEL=$MODEL (expected h3-image or h3-video)" >&2
    exit 1
fi

echo "=== [1/4] Checking GPU & installing lightweight deps ==="
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader
pip install -q --upgrade "huggingface_hub[hf_transfer]" safetensors numpy
export HF_HUB_ENABLE_HF_TRANSFER=1

SRC_DIR="${WORK_DIR}/src/${MODEL}"
OUT_DIR="${WORK_DIR}/out"
mkdir -p "${SRC_DIR}" "${OUT_DIR}"

echo "=== [2/4] Downloading transformer weights from ${HF_REPO} ==="
python3 - <<PY
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="${HF_REPO}",
    local_dir="${SRC_DIR}",
    allow_patterns=["transformer/*", "*.safetensors", "*.index.json", "config.json"],
)
PY

echo "=== [3/4] Dry-run layer audit & exact size estimate ==="
python3 "${REPO_DIR}/scripts/quantize_minimax_h3.py" "${SRC_DIR}" "${OUT_DIR}/${OUT_NAME}.safetensors" \
    --format "${FORMAT}" --preset "${PRESET}" --beam "${BEAM}" --rot-in-max "${ROT_IN_MAX}" --dry-run

echo "=== [4/4] Quantizing ${HF_REPO} -> ${OUT_DIR}/${OUT_NAME} ==="
EXTRA_ARGS=()
if [[ "${SHARDED}" == "1" ]]; then
    TARGET="${OUT_DIR}/${OUT_NAME}"
    EXTRA_ARGS+=(--sharded)
else
    TARGET="${OUT_DIR}/${OUT_NAME}.safetensors"
fi
if [[ -n "${HESSIANS_DIR:-}" ]]; then
    EXTRA_ARGS+=(--hessians "${HESSIANS_DIR}")
fi

python3 "${REPO_DIR}/scripts/quantize_minimax_h3.py" "${SRC_DIR}" "${TARGET}" \
    --format "${FORMAT}" --preset "${PRESET}" --beam "${BEAM}" --rot-in-max "${ROT_IN_MAX}" \
    "${EXTRA_ARGS[@]}"

echo "=== DONE ==="
ls -lh "${TARGET}"
