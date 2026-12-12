#!/usr/bin/env python3
"""Render & upload a HuggingFace README.md + quant_stats.json manifest for MiniMax-H3 / H3-Image FITQ repos.

Merges local per-checkpoint stats JSON with any existing remote `quant_stats.json` on HuggingFace
so runs across multiple cloud instances accumulate cleanly without overwriting previous entries.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

_PRESET_DESC = {
    "int8_convrot": ("INT8-ConvRot GPTAQ", "8-bit per-row (`convrot=256`, edges BF16)"),
    "quality": ("FITQ `quality` GPTAQ", "Attn `t6` / MLP `t5` (edges BF16)"),
    "balanced": ("FITQ `balanced` GPTAQ", "Attn `t5` / MLP `t4` (edges BF16)"),
    "compact": ("FITQ `compact` GPTAQ", "Attn `t4` / MLP `t3p5` (edges BF16)"),
    "ultra": ("FITQ `ultra` GPTAQ", "Attn `t3p5` / MLP `t3` (edges BF16)"),
}
_SORT_ORDER = {"int8_convrot": 0, "quality": 1, "balanced": 2, "compact": 3, "ultra": 4}


def _fmt_time(sec: float | None) -> str:
    if sec is None:
        return "-"
    s = int(round(sec))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m:02d}m {s:02d}s"
    return f"{m}m {s:02d}s"


def render_readme(kind: str, manifest: dict[str, dict]) -> str:
    if kind == "image":
        title = "MiniMax-H3-Image — FITQ & INT8-ConvRot (Asymmetric Block LDLQ / GPTAQ)"
        base_model = "MiniMaxAI/MiniMax-H3-Image"
        source_repo = "Comfy-Org/MiniMax-H3-Image"
        lic_name = "minimax-h3-image-community-license-agreement"
        lic_link = "https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE"
        pipeline_tag = "pipeline_tag: text-to-image\n"
        companion_block = """- **Text Encoder**: `qwen3vl_32b_minimax_h3_int8_convrot.safetensors` (or `nvfp4_awq` / `bf16`) from [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image)
- **VAE**: `minimax_h3_image_vae_fp16.safetensors`
- **Directory**: Place `.safetensors` files in `ComfyUI/models/diffusion_models/`"""
        bench_table = """| Model | File Size | KSampler Time | Peak VRAM | PSNR vs BF16 | WinSSIM vs BF16 | Notes |
|---|---:|---:|---:|---:|---:|---|
| BF16 (`pruned`) | TBD | TBD | TBD | ref | ref | Comfy-Org baseline |
| INT8-ConvRot GPTAQ | TBD | TBD | TBD | TBD | TBD | Native ComfyUI |
| FITQ `quality` GPTAQ | TBD | TBD | TBD | TBD | TBD | ComfyUI-FITQ |
| FITQ `balanced` GPTAQ | TBD | TBD | TBD | TBD | TBD | ComfyUI-FITQ |
| FITQ `compact` GPTAQ | TBD | TBD | TBD | TBD | TBD | ComfyUI-FITQ |
| FITQ `ultra` GPTAQ | TBD | TBD | TBD | TBD | TBD | ComfyUI-FITQ |"""
    else:
        title = "MiniMax-H3 (FL2VA / Ref2VA) — FITQ & INT8-ConvRot (Asymmetric Block LDLQ / GPTAQ)"
        base_model = "MiniMaxAI/MiniMax-H3"
        source_repo = "Comfy-Org/MiniMax-H3"
        lic_name = "minimax-h3-community-license-agreement"
        lic_link = "https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE"
        pipeline_tag = "pipeline_tag: text-to-video\n"
        companion_block = """- **Text Encoder**: `qwen3vl_32b_minimax_h3_int8_convrot.safetensors` (or `nvfp4_awq` / `bf16`) from [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3)
- **Video VAE**: `minimax_h3_video_vae_int8_convrot.safetensors` (or `minimax_h3_video_vae_fp16.safetensors`)
- **Audio VAE**: `minimax_h3_audio_vae_fp32.safetensors`
- **Directory**: Place `.safetensors` files in `ComfyUI/models/diffusion_models/`"""
        bench_table = """| Model | Variant | File Size | KSampler Time | Peak VRAM | PSNR vs BF16 | WinSSIM vs BF16 | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| BF16 (`pruned`) | FL2VA / Ref2VA | TBD | TBD | TBD | ref | ref | Comfy-Org baseline |
| INT8-ConvRot GPTAQ | FL2VA / Ref2VA | TBD | TBD | TBD | TBD | TBD | Native ComfyUI |
| FITQ `quality` GPTAQ | FL2VA / Ref2VA | TBD | TBD | TBD | TBD | TBD | ComfyUI-FITQ |
| FITQ `balanced` GPTAQ | FL2VA / Ref2VA | TBD | TBD | TBD | TBD | TBD | ComfyUI-FITQ |
| FITQ `compact` GPTAQ | FL2VA / Ref2VA | TBD | TBD | TBD | TBD | TBD | ComfyUI-FITQ |
| FITQ `ultra` GPTAQ | FL2VA / Ref2VA | TBD | TBD | TBD | TBD | TBD | ComfyUI-FITQ |"""

    rows = []
    def _sort_key(item: tuple[str, dict]):
        fname, st = item
        stem = st.get("model_stem", fname)
        key_id = "int8_convrot" if st.get("format") == "int8_convrot" else st.get("preset", "zzz")
        return (stem, _SORT_ORDER.get(key_id, 99), fname)

    for fname, st in sorted(manifest.items(), key=_sort_key):
        key_id = "int8_convrot" if st.get("format") == "int8_convrot" else st.get("preset", "balanced")
        fmt_label, bits_desc = _PRESET_DESC.get(key_id, (key_id, "-"))
        size_gib = st.get("total_gib")
        src_gib = st.get("source_gib")
        size_str = f"{size_gib:.2f} GiB" if isinstance(size_gib, (int, float)) else "-"
        if isinstance(size_gib, (int, float)) and isinstance(src_gib, (int, float)) and src_gib > 0:
            red_pct = (1.0 - size_gib / src_gib) * 100.0
            comp_str = f"-{red_pct:.1f}% ({src_gib:.2f} GiB)"
        else:
            comp_str = "-"
        sqnr = st.get("mean_sqnr_db")
        sqnr_str = f"{sqnr:.2f} dB" if isinstance(sqnr, (int, float)) else "-"
        drift = st.get("final_mean_drift")
        drift_str = f"{drift:.4f}" if isinstance(drift, (int, float)) else "-"
        t_str = _fmt_time(st.get("elapsed_s"))
        rows.append(
            f"| `{fname}` | {fmt_label} | {bits_desc} | {size_str} | {comp_str} | {sqnr_str} | {drift_str} | {t_str} |"
        )

    if not rows:
        rows.append("| *(Upload in progress...)* | - | - | - | - | - | - | - |")
    ckpt_table = "\n".join(rows)

    sample_entry = next(iter(manifest.values()), {})
    alpha = sample_entry.get("alpha", 0.50)
    damp = sample_entry.get("damp", 0.01)
    gdamp = sample_entry.get("gptaq_damp", 0.05)
    mshift = sample_entry.get("max_rel_shift", 0.35)
    beam = sample_entry.get("beam") or 64
    gpu_name = sample_entry.get("gpu_name", "Cloud GPU")

    return f"""---
license: other
license_name: {lic_name}
license_link: {lic_link}
{pipeline_tag}base_model:
  - {base_model}
tags:
  - comfyui
  - quantization
  - fitq
  - int8-convrot
  - ldlq
  - gptaq
  - minimax-h3
---

# {title}

High-fidelity single-file ComfyUI quantized checkpoints derived from [{source_repo}](https://huggingface.co/{source_repo}) (base model: [{base_model}](https://huggingface.co/{base_model})), converted with **[ComfyUI-FITQ](https://github.com/IHaBiS02/ComfyUI-FITQ)** using **sequential block-wise Asymmetric Block LDLQ (GPTAQ)**.

## Highlights
- **Asymmetric Block LDLQ (GPTAQ)**: Propagates paired BF16 reference (`X`) and quantized (`X_hat`) activation trajectories sequentially across all 50 transformer blocks, shifting target weights via $W^* = W + \\alpha W C (\\hat{{H}} + \\lambda I)^{{-1}}$ before rotated-basis LDLQ / Trellis Viterbi encoding to cancel accumulated upstream quantization error.
- **Pruned AdaLN Curve Base**: Built from Comfy-Org's `pruned` (`adaln_t_table`) BF16 checkpoints, preserving original FP32 islands (`video_patch_proj`, `audio_patch_proj`, `final_layer.*`, `adaln_t_table`, `rope.inv_freq`) and PDD header metadata (`config` / `pdd_steps`).
- **Edge Block Protection**: First (`blocks.0`) and last (`blocks.49`) transformer blocks stay in exact BF16 for both FITQ and INT8-ConvRot checkpoints.
- **Fast Ampere+ INT8 Tensor Core Inference**: FITQ decodes 16×16 Trellis tiles to INT8 chunks and executes via `comfy-kitchen`'s tuned CUTLASS INT8 Tensor Core GEMM; INT8-ConvRot runs natively in ComfyUI / `comfy-kitchen`.

## Available Checkpoints (Auto-Updated)

| File | Format / Preset | Bit Allocation | File Size | vs BF16 | Mean SQNR | Final Drift | Quant Time |
|---|---|---|---:|---:|---:|---:|---:|
{ckpt_table}

> **Quantization parameters**: `alpha={alpha}`, `damp={damp}`, `gptaq_damp={gdamp}`, `max_rel_shift={mshift}`, FITQ `beam={beam}`, `protect_edges=True`, quantized on `{gpu_name}`.

## Usage in ComfyUI

1. **For INT8-ConvRot (`*-int8convrot-gptaq.safetensors`)**:
   - Works natively in ComfyUI (`0.31.0+`) with `comfy-kitchen` — no extra custom node required.
2. **For FITQ (`*-fitq-*-gptaq.safetensors`)**:
   - Install [ComfyUI-FITQ](https://github.com/IHaBiS02/ComfyUI-FITQ) into `ComfyUI/custom_nodes/ComfyUI-FITQ` and restart ComfyUI.
   - Load with the standard **`Load Diffusion Model`** node (no workflow changes needed).
3. **Companion Files**:
{companion_block}

## End-to-End Benchmarks & Visual Comparison

> *Section reserved for E2E generation benchmarks and side-by-side comparison grids (to be filled in after visual evaluation).*

{bench_table}

<!-- Add visual comparison grids below once generated:
![Comparison Grid](images/compare_grid.webp)
-->

## License & Attribution
- **Model weights**: Subject to the original [{lic_name}]({lic_link}).
- **Upstream base model**: [{base_model}](https://huggingface.co/{base_model}) · Repackaged BF16 source: [{source_repo}](https://huggingface.co/{source_repo}).
- **Quantizer & CUDA runtime**: [ComfyUI-FITQ](https://github.com/IHaBiS02/ComfyUI-FITQ) (Apache-2.0).
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--kind", choices=["video", "image"], required=True)
    ap.add_argument("--manifest", type=Path, required=True, help="Local JSON manifest path to update")
    ap.add_argument("--add-file", default=None, help="Uploaded filename (basename) to register")
    ap.add_argument("--add-stats", type=Path, default=None, help="Per-file stats JSON produced by quantize_minimax_h3_gptaq.py")
    ap.add_argument("--model-stem", default=None)
    ap.add_argument("--gpu-name", default=None)
    ap.add_argument("--upload", action="store_true", help="Upload README.md and quant_stats.json to HuggingFace")
    args = ap.parse_args()

    api = HfApi()
    manifest: dict[str, dict] = {}

    # 1. Seed from remote quant_stats.json if uploading and present
    if args.upload:
        api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True)
        try:
            if api.file_exists(repo_id=args.repo_id, filename="quant_stats.json", repo_type="model"):
                remote_path = hf_hub_download(repo_id=args.repo_id, filename="quant_stats.json", repo_type="model")
                manifest.update(json.loads(Path(remote_path).read_text(encoding="utf-8")))
        except Exception:
            pass

    # 2. Merge local manifest if present
    if args.manifest.is_file():
        try:
            manifest.update(json.loads(args.manifest.read_text(encoding="utf-8")))
        except Exception:
            pass

    # 3. Register new checkpoint stats if supplied
    if args.add_file and args.add_stats and args.add_stats.is_file():
        st = json.loads(args.add_stats.read_text(encoding="utf-8"))
        if args.model_stem:
            st["model_stem"] = args.model_stem
        if args.gpu_name:
            st["gpu_name"] = args.gpu_name
        manifest[args.add_file] = st

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    readme_text = render_readme(args.kind, manifest)
    readme_path = args.manifest.parent / f"README_{args.kind}.md"
    readme_path.write_text(readme_text, encoding="utf-8")

    if args.upload:
        api.upload_file(
            path_or_fileobj=args.manifest,
            path_in_repo="quant_stats.json",
            repo_id=args.repo_id,
            repo_type="model",
            commit_message=f"Update quant_stats.json ({args.add_file or 'init'})",
        )
        api.upload_file(
            path_or_fileobj=readme_text.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=args.repo_id,
            repo_type="model",
            commit_message=f"Update README.md ({args.add_file or 'init'})",
        )
        print(f"Updated HF README.md & quant_stats.json on {args.repo_id} ({len(manifest)} entries)")


if __name__ == "__main__":
    main()
