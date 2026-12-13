#!/usr/bin/env bash
# ==============================================================================
# One-shot Cloud Comparison Benchmark for MiniMax-H3 / H3-Image:
#   FITQ compact GPTAQ vs INT8-ConvRot GPTAQ vs GGUF (Q4_K_M / Q3_K_M) vs NVFP4
#
# Reuses existing `/workspace/minimax_h3_gptaq` ComfyUI, VAEs, cached prompt
# conditioning (`*_eval_cond.pt`), and BF16 reference frames (`*_bf16_ref_frames.npz`)
# from `cloud_quantize_minimax_h3_gptaq.sh`.
#
# Quick run (on your existing RunPod right after quantization finishes):
#   curl -fsSL https://raw.githubusercontent.com/IHaBiS02/ComfyUI-FITQ/main/scripts/cloud_benchmark_minimax_h3_compare.sh | bash
#
# Customizable env vars:
#   TARGETS="fl2va"                  # Space-separated: fl2va, ref2va, h3-image (or all 3)
#   HF_USER=""                       # Auto-detected via `hf auth login` (default: IHaBiS)
#   INCLUDE_INT8=1                   # Include our INT8-ConvRot GPTAQ
#   INCLUDE_FITQ=1                   # Include our FITQ compact GPTAQ
#   INCLUDE_GGUF=1                   # Include GGUF Q4_K_M & Q3_K_M
#   INCLUDE_NVFP4=1                  # Include sfumato-ai/MiniMax-H3-NVFP4
#   INSTALL_LPIPS=1                  # Install lpips for perceptual LPIPS metric
#   CLEANUP_BENCH_MODELS=1           # Delete downloaded comparison models after each model/target
#   PREFETCH_NEXT=1                  # 1 = pipeline next model download while benchmarking current model
#   UPLOAD_REPORT=0                  # 1 = upload benchmarks/{target}/ report + grid to HF repo
#   UPLOAD_SAMPLES=0                 # 1 = upload current-run per-model .webp/.mp4 to benchmarks/{target}/samples/
#   AUTO_STOP_POD=0                  # 1 = auto-stop RunPod / Vast.ai instance on script exit (success or error)
#   WORK_DIR="/workspace/minimax_h3_gptaq"
#   EXTRA_HF_MODELS=""               # Optional ';' separated 'Label|repo_id|filename' entries
# ==============================================================================
set -euo pipefail

TARGETS="${TARGETS:-fl2va}"
if [[ -z "${WORK_DIR:-}" ]]; then
    if [[ -d "/workspace/minimax_h3_gptaq/ComfyUI" ]]; then
        WORK_DIR="/workspace/minimax_h3_gptaq"
    else
        # Auto-select fast local container disk (/root or /tmp) when /workspace is absent,
        # smaller, or a slower network filesystem (nfs/fuse/mfs/ceph).
        WS_FSTYPE="$(df -PT /workspace 2>/dev/null | awk 'NR==2 {print $2}' || echo "")"
        WS_AVAIL_KB="$(df -Pk /workspace 2>/dev/null | awk 'NR==2 {print $4}' || echo 0)"
        ROOT_AVAIL_KB="$(df -Pk /root 2>/dev/null | awk 'NR==2 {print $4}' || echo 0)"
        if [[ -n "${WS_FSTYPE}" && ! "${WS_FSTYPE}" =~ ^(nfs|nfs4|fuse|mfs|ceph|glusterfs|cifs|smb) && "${WS_AVAIL_KB:-0}" -ge "${ROOT_AVAIL_KB:-0}" ]]; then
            WORK_DIR="/workspace/minimax_h3_gptaq"
        elif [[ "${ROOT_AVAIL_KB:-0}" -ge 83886080 ]]; then
            WORK_DIR="/root/minimax_h3_bench"
        elif [[ -d "/workspace" && "${WS_AVAIL_KB:-0}" -gt "${ROOT_AVAIL_KB:-0}" ]]; then
            WORK_DIR="/workspace/minimax_h3_gptaq"
        else
            WORK_DIR="/tmp/minimax_h3_bench"
        fi
    fi
fi
INCLUDE_INT8="${INCLUDE_INT8:-1}"
INCLUDE_FITQ="${INCLUDE_FITQ:-1}"
INCLUDE_GGUF="${INCLUDE_GGUF:-1}"
INCLUDE_NVFP4="${INCLUDE_NVFP4:-1}"
INSTALL_LPIPS="${INSTALL_LPIPS:-1}"
CLEANUP_BENCH_MODELS="${CLEANUP_BENCH_MODELS:-1}"
PREFETCH_NEXT="${PREFETCH_NEXT:-1}"
UPLOAD_REPORT="${UPLOAD_REPORT:-0}"
UPLOAD_SAMPLES="${UPLOAD_SAMPLES:-0}"
AUTO_STOP_POD="${AUTO_STOP_POD:-0}"
EXTRA_HF_MODELS="${EXTRA_HF_MODELS:-}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

_autostop_cloud_instance() {
    local rc=$?
    if [[ "${AUTO_STOP_POD}" != "1" ]]; then
        return "${rc}"
    fi
    echo ""
    echo ">>> AUTO_STOP_POD=1 (exit=${rc}): stopping cloud instance to avoid idle billing..."
    local stopped=0
    if [[ -n "${RUNPOD_POD_ID:-}" ]] && command -v runpodctl >/dev/null 2>&1; then
        if runpodctl stop pod "${RUNPOD_POD_ID}"; then
            stopped=1
        else
            echo "WARNING: runpodctl stop pod ${RUNPOD_POD_ID} failed." >&2
        fi
    elif [[ -n "${CONTAINER_ID:-}" ]]; then
        if command -v vastai >/dev/null 2>&1; then
            if [[ -n "${CONTAINER_API_KEY:-}" ]]; then
                vastai --api-key "${CONTAINER_API_KEY}" stop instance "${CONTAINER_ID}" && stopped=1 || echo "WARNING: vastai stop instance failed." >&2
            else
                vastai stop instance "${CONTAINER_ID}" && stopped=1 || echo "WARNING: vastai stop instance failed." >&2
            fi
        elif [[ -n "${CONTAINER_API_KEY:-}" ]]; then
            curl -fsSL -X PUT -H "Authorization: Bearer ${CONTAINER_API_KEY}" \
                -H "Content-Type: application/json" \
                "https://console.vast.ai/api/v1/instances/${CONTAINER_ID}/" \
                -d '{"state":"stopped"}' && stopped=1 || echo "WARNING: Vast.ai REST stop request failed." >&2
        else
            echo "WARNING: Vast.ai CONTAINER_ID=${CONTAINER_ID} detected but neither vastai CLI nor CONTAINER_API_KEY is available." >&2
        fi
    else
        echo "WARNING: Neither RUNPOD_POD_ID nor Vast.ai CONTAINER_ID detected; skipping auto-stop." >&2
    fi
    if [[ "${stopped}" == "1" ]]; then
        echo ">>> Cloud instance stop requested successfully."
    fi
    return "${rc}"
}
trap _autostop_cloud_instance EXIT

COMFY_DIR="${WORK_DIR}/ComfyUI"
FITQ_DIR="${COMFY_DIR}/custom_nodes/ComfyUI-FITQ"
GGUF_DIR="${COMFY_DIR}/custom_nodes/ComfyUI-GGUF"
SAMPLES_DIR="${WORK_DIR}/samples"
BENCH_MODELS_DIR="${WORK_DIR}/bench_models"
BENCH_OUT_ROOT="${WORK_DIR}/bench_compare"
VAE_DIR="${COMFY_DIR}/models/vae"
TE_DIR="${COMFY_DIR}/models/text_encoders"

mkdir -p "${BENCH_MODELS_DIR}" "${BENCH_OUT_ROOT}" "${SAMPLES_DIR}"

export HF_XET_HIGH_PERFORMANCE=1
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

echo "=================================================================="
echo " MiniMax-H3 Multi-Format Comparison Benchmark Runner"
echo "=================================================================="
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader
echo "Work dir: ${WORK_DIR} ($(df -PTh "${WORK_DIR}" 2>/dev/null | awk 'NR==2 {print $2 ", " $5 " free"}'))"
echo "Targets: ${TARGETS}"
echo "Include: INT8=${INCLUDE_INT8} FITQ=${INCLUDE_FITQ} GGUF=${INCLUDE_GGUF} NVFP4=${INCLUDE_NVFP4} LPIPS=${INSTALL_LPIPS}"
echo "=================================================================="

# 1. Bootstrap / update ComfyUI + ComfyUI-FITQ + ComfyUI-GGUF (works on a brand-new machine!)
echo "=== [1/3] Bootstrapping ComfyUI + ComfyUI-FITQ & installing benchmark deps ==="
"${PYTHON_BIN}" -m pip install -q --upgrade "huggingface_hub[hf_transfer]" safetensors numpy imageio-ffmpeg pillow

if [[ ! -d "${COMFY_DIR}/.git" ]]; then
    if [[ -d "${COMFY_DIR}" && ! -f "${COMFY_DIR}/main.py" ]]; then
        rm -rf "${COMFY_DIR}"
    fi
    git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git "${COMFY_DIR}"
    grep -viE '^(torch|torchvision|torchaudio)([<>=!~ ]|$)' "${COMFY_DIR}/requirements.txt" > /tmp/comfy_bench_reqs.txt
    "${PYTHON_BIN}" -m pip install -q -r /tmp/comfy_bench_reqs.txt
fi
mkdir -p "${COMFY_DIR}/custom_nodes" "${VAE_DIR}" "${TE_DIR}"

if [[ ! -d "${FITQ_DIR}/.git" ]]; then
    git clone --depth 1 https://github.com/IHaBiS02/ComfyUI-FITQ.git "${FITQ_DIR}"
else
    git -C "${FITQ_DIR}" pull --ff-only || true
fi
# Warm up FITQ CUDA JIT extension on cuda:0 before timing so one-time compile never inflates KSampler step 0
"${PYTHON_BIN}" -c "import sys, torch; sys.path.insert(0, '${FITQ_DIR}'); import fitq_comfy.cuda_rt as rt; dev = torch.device('cuda:0') if torch.cuda.is_available() else None; print('FITQ CUDA JIT warmed:', rt.is_runtime_available(dev))" || true

if [[ "${INCLUDE_GGUF}" == "1" ]]; then
    if [[ ! -d "${GGUF_DIR}/.git" ]]; then
        git clone --depth 1 https://github.com/city96/ComfyUI-GGUF.git "${GGUF_DIR}"
    else
        git -C "${GGUF_DIR}" pull --ff-only || true
    fi
    "${PYTHON_BIN}" -m pip install -q gguf
fi

if [[ "${INSTALL_LPIPS}" == "1" ]]; then
    "${PYTHON_BIN}" -m pip install -q --no-deps lpips || true
    # lpips needs torchvision/scipy/tqdm; install missing lightweight deps without touching torch
    "${PYTHON_BIN}" -c "import lpips" >/dev/null 2>&1 || "${PYTHON_BIN}" -m pip install -q scipy tqdm || true
fi

HF_AUTH_USER="$("${PYTHON_BIN}" - <<'PY'
from huggingface_hub import HfApi
try:
    print(HfApi().whoami().get("name", ""))
except Exception:
    print("")
PY
)"
if [[ ("${UPLOAD_REPORT}" == "1" || "${UPLOAD_SAMPLES}" == "1") && -z "${HF_AUTH_USER}" ]]; then
    echo "ERROR: UPLOAD_REPORT=1 / UPLOAD_SAMPLES=1 requires HuggingFace authentication. Run 'hf auth login' (or export HF_TOKEN=...) first." >&2
    exit 1
fi
HF_USER="${HF_USER:-${HF_AUTH_USER:-IHaBiS}}"
echo "Using HF user repo prefix: ${HF_USER}"

hf_get_file() {
    local repo="$1"
    local filename="$2"
    local dst_dir="$3"
    "${PYTHON_BIN}" - "${repo}" "${filename}" "${dst_dir}" <<'PY'
import os, sys
from huggingface_hub import hf_hub_download
repo, filename, dst_dir = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(dst_dir, exist_ok=True)
cached = hf_hub_download(repo_id=repo, filename=filename)
dst = os.path.join(dst_dir, os.path.basename(filename))
if os.path.lexists(dst):
    os.remove(dst)
os.symlink(cached, dst)
print(dst)
PY
}

cleanup_symlink_and_blob() {
    local link="$1"
    if [[ -L "${link}" ]]; then
        local snap real
        snap="$(readlink "${link}" || true)"
        real="$(readlink -f "${link}" || true)"
        rm -f "${link}"
        [[ -n "${snap}" && -L "${snap}" ]] && rm -f "${snap}"
        [[ -n "${real}" && -f "${real}" ]] && rm -f "${real}"
    fi
}

echo "=== [2/3] Running isolated per-format benchmarks ==="
for T in ${TARGETS}; do
    MODEL_ARGS=()
    DOWNLOADED_LINKS=()

    case "${T}" in
        fl2va)
            KIND="video"
            STEM="minimax_h3_fl2va_pruned"
            OUR_REPO="${HF_USER}/MiniMax-H3-FITQ"
            VAE_PATH="${VAE_DIR}/minimax_h3_video_vae_int8_convrot.safetensors"
            AUD_VAE_PATH="${VAE_DIR}/minimax_h3_audio_vae_fp32.safetensors"
            OFFICIAL_LIST=(
                "ComfyOrg-W6A8|Comfy-Org/MiniMax-H3|diffusion_models/minimax_h3_fl2va_pruned_w6a8.safetensors"
            )
            GGUF_REPO="unsloth/MiniMax-H3-GGUF"
            GGUF_LIST=(
                "Unsloth-Q4_K|minimax_h3_fl2va_pruned-Q4_K.gguf"
                "Unsloth-Q3_K|minimax_h3_fl2va_pruned-Q3_K.gguf"
                "Unsloth-Q2_K|minimax_h3_fl2va_pruned-Q2_K.gguf"
            )
            ;;
        ref2va)
            KIND="video"
            STEM="minimax_h3_ref2va_pruned"
            OUR_REPO="${HF_USER}/MiniMax-H3-FITQ"
            VAE_PATH="${VAE_DIR}/minimax_h3_video_vae_int8_convrot.safetensors"
            AUD_VAE_PATH="${VAE_DIR}/minimax_h3_audio_vae_fp32.safetensors"
            OFFICIAL_LIST=(
                "ComfyOrg-W6A8|Comfy-Org/MiniMax-H3|diffusion_models/minimax_h3_ref2va_pruned_w6a8.safetensors"
            )
            GGUF_REPO="unsloth/MiniMax-H3-GGUF"
            GGUF_LIST=(
                "Unsloth-Q4_K|minimax_h3_ref2va_pruned-Q4_K.gguf"
                "Unsloth-Q3_K|minimax_h3_ref2va_pruned-Q3_K.gguf"
                "Unsloth-Q2_K|minimax_h3_ref2va_pruned-Q2_K.gguf"
            )
            ;;
        h3-image)
            KIND="image"
            STEM="minimax_h3_image_pruned"
            OUR_REPO="${HF_USER}/MiniMax-H3-Image-FITQ"
            VAE_PATH="${VAE_DIR}/minimax_h3_image_vae_fp16.safetensors"
            AUD_VAE_PATH=""
            OFFICIAL_LIST=(
                "ComfyOrg-NVFP4|Comfy-Org/MiniMax-H3-Image|diffusion_models/minimax_h3_image_pruned_nvfp4.safetensors"
                "ComfyOrg-W4A8|Comfy-Org/MiniMax-H3-Image|diffusion_models/minimax_h3_image_pruned_w4a8.safetensors"
            )
            GGUF_REPO="unsloth/MiniMax-H3-Image-GGUF"
            GGUF_LIST=(
                "Unsloth-Q4_K_M|minimax_h3_image_pruned-Q4_K_M.gguf"
                "Unsloth-Q3_K_M|minimax_h3_image_pruned-Q3_K_M.gguf"
                "Unsloth-Q2_K|minimax_h3_image_pruned-Q2_K.gguf"
            )
            ;;
        *)
            echo "ERROR: Unknown target '${T}' (expected: fl2va, ref2va, h3-image)" >&2
            exit 1
            ;;
    esac

    echo ""
    echo "------------------------------------------------------------------"
    echo " Benchmarking target: ${T} (${KIND})"
    echo "------------------------------------------------------------------"

    T_MDIR="${BENCH_MODELS_DIR}/${T}"
    T_OUT="${BENCH_OUT_ROOT}/${T}"
    mkdir -p "${T_MDIR}" "${T_OUT}"

    if [[ "${PREFETCH_NEXT}" == "1" ]]; then
        if [[ "${INCLUDE_INT8}" == "1" ]]; then
            MODEL_ARGS+=(--hf-model "INT8-ConvRot=${OUR_REPO}|${STEM}-int8convrot-gptaq.safetensors")
        fi
        if [[ "${INCLUDE_FITQ}" == "1" ]]; then
            MODEL_ARGS+=(--hf-model "FITQ-compact=${OUR_REPO}|${STEM}-fitq-compact-gptaq.safetensors")
        fi
        if [[ "${INCLUDE_NVFP4}" == "1" ]]; then
            for oentry in "${OFFICIAL_LIST[@]}"; do
                IFS='|' read -r olabel orepo ofile <<< "${oentry}"
                MODEL_ARGS+=(--hf-model "${olabel}=${orepo}|${ofile}")
            done
        fi
        if [[ "${INCLUDE_GGUF}" == "1" ]]; then
            for gentry in "${GGUF_LIST[@]}"; do
                IFS='|' read -r glabel gfile <<< "${gentry}"
                MODEL_ARGS+=(--hf-model "${glabel}=${GGUF_REPO}|${gfile}")
            done
        fi
        if [[ -n "${EXTRA_HF_MODELS}" ]]; then
            IFS=';' read -ra EXTRAS <<< "${EXTRA_HF_MODELS}"
            for entry in "${EXTRAS[@]}"; do
                [[ -z "${entry}" ]] && continue
                IFS='|' read -r elabel erepo efile <<< "${entry}"
                MODEL_ARGS+=(--hf-model "${elabel}=${erepo}|${efile}")
            done
        fi
        MODEL_ARGS+=(--hf-model-dir "${T_MDIR}" --prefetch-next)
        if [[ "${CLEANUP_BENCH_MODELS}" == "1" ]]; then
            MODEL_ARGS+=(--cleanup-each-model)
        fi
    else
        if [[ "${INCLUDE_INT8}" == "1" ]]; then
            echo ">>> Fetching INT8-ConvRot GPTAQ from ${OUR_REPO}..."
            P="$(hf_get_file "${OUR_REPO}" "${STEM}-int8convrot-gptaq.safetensors" "${T_MDIR}")"
            MODEL_ARGS+=(--model "INT8-ConvRot=${P}")
            DOWNLOADED_LINKS+=("${P}")
        fi

        if [[ "${INCLUDE_FITQ}" == "1" ]]; then
            echo ">>> Fetching FITQ compact GPTAQ from ${OUR_REPO}..."
            P="$(hf_get_file "${OUR_REPO}" "${STEM}-fitq-compact-gptaq.safetensors" "${T_MDIR}")"
            MODEL_ARGS+=(--model "FITQ-compact=${P}")
            DOWNLOADED_LINKS+=("${P}")
        fi

        if [[ "${INCLUDE_NVFP4}" == "1" ]]; then
            for oentry in "${OFFICIAL_LIST[@]}"; do
                IFS='|' read -r olabel orepo ofile <<< "${oentry}"
                echo ">>> Fetching ${olabel} from ${orepo}/${ofile}..."
                if P="$(hf_get_file "${orepo}" "${ofile}" "${T_MDIR}")"; then
                    MODEL_ARGS+=(--model "${olabel}=${P}")
                    DOWNLOADED_LINKS+=("${P}")
                else
                    echo "WARNING: Failed to fetch ${orepo}/${ofile}, skipping ${olabel}." >&2
                fi
            done
        fi

        if [[ "${INCLUDE_GGUF}" == "1" ]]; then
            for gentry in "${GGUF_LIST[@]}"; do
                IFS='|' read -r glabel gfile <<< "${gentry}"
                echo ">>> Fetching ${glabel} from ${GGUF_REPO}/${gfile}..."
                P="$(hf_get_file "${GGUF_REPO}" "${gfile}" "${T_MDIR}")"
                MODEL_ARGS+=(--model "${glabel}=${P}")
                DOWNLOADED_LINKS+=("${P}")
            done
        fi

        if [[ -n "${EXTRA_HF_MODELS}" ]]; then
            IFS=';' read -ra EXTRAS <<< "${EXTRA_HF_MODELS}"
            for entry in "${EXTRAS[@]}"; do
                [[ -z "${entry}" ]] && continue
                IFS='|' read -r elabel erepo efile <<< "${entry}"
                echo ">>> Fetching extra model ${elabel} (${erepo}/${efile})..."
                P="$(hf_get_file "${erepo}" "${efile}" "${T_MDIR}")"
                MODEL_ARGS+=(--model "${elabel}=${P}")
                DOWNLOADED_LINKS+=("${P}")
            done
        fi
    fi

    # Ensure required VAEs exist (auto-download on a fresh machine)
    if [[ "${KIND}" == "video" ]]; then
        [[ -f "${VAE_PATH}" ]] || hf_get_file "Comfy-Org/MiniMax-H3" "vae/minimax_h3_video_vae_int8_convrot.safetensors" "${VAE_DIR}" >/dev/null
        [[ -f "${AUD_VAE_PATH}" ]] || hf_get_file "Comfy-Org/MiniMax-H3" "vae/minimax_h3_audio_vae_fp32.safetensors" "${VAE_DIR}" >/dev/null
    else
        [[ -f "${VAE_PATH}" ]] || hf_get_file "Comfy-Org/MiniMax-H3-Image" "vae/minimax_h3_image_vae_fp16.safetensors" "${VAE_DIR}" >/dev/null
    fi

    COND_CACHE="${SAMPLES_DIR}/${STEM}_eval_cond.pt"
    REF_FRAMES="${SAMPLES_DIR}/${STEM}_bf16_ref_frames.npz"
    # Try fetching cached cond/ref_frames from our HF repo if running on a brand-new machine
    if [[ ! -f "${COND_CACHE}" ]]; then
        hf_get_file "${OUR_REPO}" "benchmarks/cache/${STEM}_eval_cond.pt" "${SAMPLES_DIR}" >/dev/null 2>&1 || true
    fi
    if [[ ! -f "${REF_FRAMES}" ]]; then
        hf_get_file "${OUR_REPO}" "benchmarks/cache/${STEM}_bf16_ref_frames.npz" "${SAMPLES_DIR}" >/dev/null 2>&1 || true
    fi

    CLIP_PATH="${TE_DIR}/qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
    if [[ ! -f "${COND_CACHE}" && ! -f "${CLIP_PATH}" ]]; then
        CLIP_PATH="${TE_DIR}/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
        if [[ ! -f "${CLIP_PATH}" ]]; then
            echo ">>> No cached prompt conditioning found; downloading 14.6 GiB NVFP4 text encoder..."
            hf_get_file "Comfy-Org/MiniMax-H3" "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors" "${TE_DIR}" >/dev/null
        fi
    fi

    CMD=(
        "${PYTHON_BIN}" "${FITQ_DIR}/scripts/benchmark_minimax_h3_compare.py"
        --kind "${KIND}"
        --comfy-dir "${COMFY_DIR}"
        --vae "${VAE_PATH}"
        --cond-cache "${COND_CACHE}"
        --ref-frames "${REF_FRAMES}"
        --out-dir "${T_OUT}"
        --continue-on-error
    )
    [[ -f "${CLIP_PATH}" ]] && CMD+=(--clip "${CLIP_PATH}")
    [[ -n "${AUD_VAE_PATH}" && -f "${AUD_VAE_PATH}" ]] && CMD+=(--audio-vae "${AUD_VAE_PATH}")
    CMD+=("${MODEL_ARGS[@]}")

    "${CMD[@]}"

    if [[ "${UPLOAD_REPORT}" == "1" || "${UPLOAD_SAMPLES}" == "1" ]]; then
        GPU_SLUG="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 | tr '[:upper:]' '[:lower:]' | sed -E 's/nvidia //g; s/geforce //g; s/[^a-z0-9]+/-/g; s/^-+|-+$//g')"
        GPU_SLUG="${GPU_SLUG:-gpu}"
        echo ">>> Uploading benchmark artifacts (report=${UPLOAD_REPORT}, samples=${UPLOAD_SAMPLES}) to ${OUR_REPO}/benchmarks/${T}_${GPU_SLUG}..."
        "${PYTHON_BIN}" - "${OUR_REPO}" "${T_OUT}" "${T}_${GPU_SLUG}" "${UPLOAD_REPORT}" "${UPLOAD_SAMPLES}" <<'PY'
import json
import sys
from pathlib import Path
from huggingface_hub import HfApi, CommitOperationAdd
repo, out_dir, target = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
upload_report = sys.argv[4] == "1"
upload_samples = sys.argv[5] == "1"
ops = []
if upload_report:
    for name in ("benchmark_report.md", "benchmark_results.json", "compare_grid.webp"):
        p = out_dir / name
        if p.is_file():
            ops.append(CommitOperationAdd(path_in_repo=f"benchmarks/{target}/{name}", path_or_fileobj=str(p)))
if upload_samples:
    # Publish ONLY media files recorded by successful current-run benchmark_results.json entries
    # so stale outputs from previous or failed candidates are never uploaded.
    results_json = out_dir / "benchmark_results.json"
    if results_json.is_file():
        records = json.loads(results_json.read_text(encoding="utf-8"))
        seen = set()
        for rec in records:
            for field in ("media_file", "preview_file"):
                fname = rec.get(field)
                if not fname or fname in seen:
                    continue
                p = out_dir / fname
                if p.is_file():
                    seen.add(fname)
                    ops.append(CommitOperationAdd(path_in_repo=f"benchmarks/{target}/samples/{p.name}", path_or_fileobj=str(p)))
if ops:
    HfApi().create_commit(repo_id=repo, repo_type="model", operations=ops, commit_message=f"Add {target} multi-format comparison benchmark")
    print(f"Uploaded {len(ops)} benchmark files to {repo}/benchmarks/{target}/")
PY
    fi

    if [[ "${CLEANUP_BENCH_MODELS}" == "1" ]]; then
        echo ">>> Cleaning up downloaded benchmark models for ${T}..."
        for link in "${DOWNLOADED_LINKS[@]}"; do
            cleanup_symlink_and_blob "${link}"
        done
        rm -rf "${HF_XET_CACHE:?}/"* 2>/dev/null || true
    fi
done

echo ""
echo "=== [3/3] ALL BENCHMARKS COMPLETE! ==="
echo "Reports & comparison grids saved under: ${BENCH_OUT_ROOT}"
ls -lh "${BENCH_OUT_ROOT}"/*/*.md "${BENCH_OUT_ROOT}"/*/*.webp 2>/dev/null || true
