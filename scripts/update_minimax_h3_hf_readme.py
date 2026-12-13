#!/usr/bin/env python3
"""Render & upload a HuggingFace README.md + quant_stats.json manifest for MiniMax-H3 / H3-Image FITQ repos.

Merges local per-checkpoint quantization stats and E2E sample-generation benchmark stats with
any existing remote `quant_stats.json` on HuggingFace so runs across multiple cloud instances
accumulate cleanly without overwriting previous entries.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

_PRESET_DESC = {
    "bf16": ("BF16 (`pruned` ref)", "Original BF16 (`adaln_t_table`)"),
    "int8_convrot": ("INT8-ConvRot GPTAQ", "8-bit per-row (`convrot=256`, edges BF16)"),
    "quality": ("FITQ `quality` GPTAQ", "Attn `t6` / MLP `t5` (edges BF16)"),
    "balanced": ("FITQ `balanced` GPTAQ", "Attn `t5` / MLP `t4` (edges BF16)"),
    "compact": ("FITQ `compact` GPTAQ", "Attn `t4` / MLP `t3p5` (edges BF16)"),
    "ultra": ("FITQ `ultra` GPTAQ", "Attn `t3p5` / MLP `t2p5` (edges BF16)"),
    "extreme": ("FITQ `extreme` GPTAQ", "Attn `t3p5` / MLP `t2` (edges BF16)"),
}
_SORT_ORDER = {"bf16": -1, "int8_convrot": 0, "quality": 1, "balanced": 2, "compact": 3, "ultra": 4, "extreme": 5}


def _fmt_time(sec: float | None) -> str:
    if sec is None:
        return "-"
    s = int(round(sec))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m:02d}m {s:02d}s"
    return f"{m}m {s:02d}s"


def _infer_key_id(fname: str, st: dict) -> str:
    if st.get("format") == "bf16" or fname.endswith("_bf16.safetensors"):
        return "bf16"
    if st.get("format") == "int8_convrot" or "int8convrot" in fname:
        return "int8_convrot"
    for p in ("quality", "balanced", "compact", "ultra", "extreme"):
        if st.get("preset") == p or f"-fitq-{p}-" in fname:
            return p
    return st.get("preset", "zzz")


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

    def _sort_key(item: tuple[str, dict]):
        fname, st = item
        stem = st.get("model_stem", fname)
        key_id = _infer_key_id(fname, st)
        return (stem, _SORT_ORDER.get(key_id, 99), fname)

    # 1. Quantized checkpoint table (exclude pure BF16 eval-only entries)
    q_rows = []
    for fname, st in sorted(manifest.items(), key=_sort_key):
        key_id = _infer_key_id(fname, st)
        if key_id == "bf16":
            continue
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
        q_rows.append(
            f"| `{fname}` | {fmt_label} | {bits_desc} | {size_str} | {comp_str} | {sqnr_str} | {drift_str} | {t_str} |"
        )
    if not q_rows:
        q_rows.append("| *(Upload in progress...)* | - | - | - | - | - | - | - |")
    ckpt_table = "\n".join(q_rows)

    # 2. E2E Benchmark & Sample Outputs table
    eval_rows = []
    media_blocks = []
    eval_meta_note = ""
    for fname, st in sorted(manifest.items(), key=_sort_key):
        ev = st.get("eval")
        if not isinstance(ev, dict):
            continue
        key_id = _infer_key_id(fname, st)
        fmt_label, _ = _PRESET_DESC.get(key_id, (key_id, "-"))
        sz = ev.get("file_gib")
        sz_str = f"{sz:.2f} GiB" if isinstance(sz, (int, float)) else "-"
        ks = ev.get("ksampler_s")
        spi = ev.get("s_per_it")
        ks_str = f"`{ks:.2f}s` (`{spi:.2f} s/it`)" if isinstance(ks, (int, float)) and isinstance(spi, (int, float)) else "-"
        vram = ev.get("peak_vram_gib")
        vram_str = f"{vram:.2f} GiB" if isinstance(vram, (int, float)) else "-"
        if key_id == "bf16":
            psnr_str, ssim_str = "ref", "ref"
        else:
            p = ev.get("psnr_db")
            s = ev.get("win_ssim")
            psnr_str = f"{p:.2f} dB" if isinstance(p, (int, float)) else "-"
            ssim_str = f"{s:.4f}" if isinstance(s, (int, float)) else "-"
        sfile = ev.get("sample_file")
        sample_link = f"[`{sfile}`](examples/{sfile})" if sfile else "-"
        eval_rows.append(
            f"| `{fname}` | {fmt_label} | {sz_str} | {ks_str} | {vram_str} | {psnr_str} | {ssim_str} | {sample_link} |"
        )
        if not eval_meta_note:
            w, h, nf, stp, sd = ev.get("width"), ev.get("height"), ev.get("num_frames"), ev.get("steps"), ev.get("seed")
            ev_cfg = ev.get("cfg", 1.0)
            ev_samp = ev.get("sampler", "res_multistep" if kind == "video" else "euler")
            if kind == "video":
                eval_meta_note = f"Benchmarked at `{w}×{h}`, `{nf}` frames (24 fps + 32 kHz stereo audio), `{stp}` steps, `{ev_samp}`/`simple`, CFG `{ev_cfg}`, seed `{sd}`."
            else:
                eval_meta_note = f"Benchmarked at `{w}×{h}`, `{stp}` steps, `{ev_samp}`/`simple`, CFG `{ev_cfg}`, seed `{sd}`."
        if sfile:
            if kind == "video" and sfile.endswith(".mp4"):
                media_blocks.append(
                    f"### {fmt_label} — `{fname}`\n\n"
                    f'<video controls muted loop playsinline width="512" src="examples/{sfile}"></video>\n'
                    f"*(Direct file: [`examples/{sfile}`](examples/{sfile}))*\n"
                )
            else:
                media_blocks.append(
                    f"### {fmt_label} — `{fname}`\n\n"
                    f"![{fname}](examples/{sfile})\n"
                )

    if eval_rows:
        bench_section = (
            f"_{eval_meta_note}_\n\n"
            "| Checkpoint | Format / Preset | File Size | KSampler Time | Peak VRAM | PSNR vs BF16 | WinSSIM vs BF16 | Sample |\n"
            "|---|---|---:|---:|---:|---:|---:|---|\n"
            + "\n".join(eval_rows)
            + "\n\n## Sample Outputs\n\n"
            + "\n".join(media_blocks)
        )
    else:
        bench_section = (
            "> *E2E generation benchmarks and sample outputs will be auto-populated as evaluation completes.*\n\n"
            "| Checkpoint | Format / Preset | File Size | KSampler Time | Peak VRAM | PSNR vs BF16 | WinSSIM vs BF16 | Sample |\n"
            "|---|---|---:|---:|---:|---:|---:|---|\n"
            "| *(TBD)* | - | - | - | - | - | - | - |\n"
        )

    q_entries = [st for fn, st in manifest.items() if _infer_key_id(fn, st) != "bf16"]
    fitq_entries = [st for st in q_entries if st.get("format") == "fitq" and st.get("beam")]
    sample_entry = fitq_entries[0] if fitq_entries else (q_entries[0] if q_entries else next(iter(manifest.values()), {}))
    alpha = sample_entry.get("alpha", 0.50)
    damp = sample_entry.get("damp", 0.01)
    gdamp = sample_entry.get("gptaq_damp", 0.05)
    mshift = sample_entry.get("max_rel_shift", 0.35)
    beam_val = fitq_entries[0]["beam"] if fitq_entries else None
    beam_str = f", FITQ `beam={beam_val}`" if beam_val is not None else ""
    gpu_name = sample_entry.get("gpu_name", "Cloud GPU")
    fp32_islands = (
        "`video_patch_proj`, `final_layer.video_out`, `adaln_t_table`, `rope.inv_freq`"
        if kind == "image"
        else "`video_patch_proj`, `audio_patch_proj`, `final_layer.*`, `adaln_t_table`, `rope.inv_freq`"
    )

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
- **Pruned AdaLN Curve Base**: Built from Comfy-Org's `pruned` (`adaln_t_table`) BF16 checkpoints, preserving original FP32 islands ({fp32_islands}) and PDD header metadata (`config` / `pdd_steps`).
- **Edge Block Protection**: First (`blocks.0`) and last (`blocks.49`) transformer blocks stay in exact BF16 for both FITQ and INT8-ConvRot checkpoints.
- **Fast Ampere+ INT8 Tensor Core Inference**: FITQ decodes 16×16 Trellis tiles to INT8 chunks and executes via `comfy-kitchen`'s tuned CUTLASS INT8 Tensor Core GEMM; INT8-ConvRot runs natively in ComfyUI / `comfy-kitchen`.

## Available Checkpoints (Auto-Updated)

| File | Format / Preset | Bit Allocation | File Size | vs BF16 | Mean SQNR | Final Drift | Quant Time |
|---|---|---|---:|---:|---:|---:|---:|
{ckpt_table}

> **Quantization parameters**: `alpha={alpha}`, `damp={damp}`, `gptaq_damp={gdamp}`, `max_rel_shift={mshift}`{beam_str}, `protect_edges=True`, quantized on `{gpu_name}`.

## Usage in ComfyUI

1. **For INT8-ConvRot (`*-int8convrot-gptaq.safetensors`)**:
   - Works natively in ComfyUI (`0.31.0+`) with `comfy-kitchen` — no extra custom node required.
2. **For FITQ (`*-fitq-*-gptaq.safetensors`)**:
   - Install [ComfyUI-FITQ](https://github.com/IHaBiS02/ComfyUI-FITQ) into `ComfyUI/custom_nodes/ComfyUI-FITQ` and restart ComfyUI.
   - Load with the standard **`Load Diffusion Model`** node (no workflow changes needed).
3. **Companion Files**:
{companion_block}

## End-to-End Benchmarks

{bench_section}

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
    ap.add_argument("--add-file", default=None, help="Checkpoint filename (basename) to register")
    ap.add_argument("--add-stats", type=Path, default=None, help="Per-file quantization stats JSON")
    ap.add_argument("--add-eval", type=Path, default=None, help="Per-file E2E sample-generation stats JSON")
    ap.add_argument("--model-stem", default=None)
    ap.add_argument("--gpu-name", default=None)
    ap.add_argument("--upload", action="store_true", help="Upload README.md and quant_stats.json to HuggingFace")
    args = ap.parse_args()

    api = HfApi()
    manifest: dict[str, dict] = {}

    def _deep_merge_manifest(base: dict[str, dict], incoming: dict[str, dict]) -> None:
        for k, v in incoming.items():
            if not isinstance(v, dict):
                continue
            cur = dict(base.get(k, {}))
            for fk, fv in v.items():
                if fk == "eval" and isinstance(fv, dict) and isinstance(cur.get("eval"), dict):
                    merged_ev = dict(cur["eval"])
                    merged_ev.update(fv)
                    cur["eval"] = merged_ev
                elif fv is not None or fk not in cur:
                    cur[fk] = fv
            base[k] = cur

    # Load local first, then overlay fresher remote manifest so concurrent runs never wipe remote evals.
    if args.manifest.is_file():
        try:
            _deep_merge_manifest(manifest, json.loads(args.manifest.read_text(encoding="utf-8")))
        except Exception:
            pass

    if args.upload:
        api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True)
        try:
            if api.file_exists(repo_id=args.repo_id, filename="quant_stats.json", repo_type="model"):
                remote_path = hf_hub_download(repo_id=args.repo_id, filename="quant_stats.json", repo_type="model")
                _deep_merge_manifest(manifest, json.loads(Path(remote_path).read_text(encoding="utf-8")))
        except Exception:
            pass

    if args.add_file:
        entry = dict(manifest.get(args.add_file, {}))
        if args.add_stats and args.add_stats.is_file():
            entry.update(json.loads(args.add_stats.read_text(encoding="utf-8")))
        if args.add_eval and args.add_eval.is_file():
            entry["eval"] = json.loads(args.add_eval.read_text(encoding="utf-8"))
        if args.model_stem:
            entry["model_stem"] = args.model_stem
        if args.gpu_name:
            entry["gpu_name"] = args.gpu_name
        manifest[args.add_file] = entry

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    readme_text = render_readme(args.kind, manifest)
    readme_path = args.manifest.parent / f"README_{args.kind}.md"
    readme_path.write_text(readme_text, encoding="utf-8")

    if args.upload:
        api.create_commit(
            repo_id=args.repo_id,
            repo_type="model",
            operations=[
                CommitOperationAdd(path_in_repo="quant_stats.json", path_or_fileobj=str(args.manifest)),
                CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=readme_text.encode("utf-8")),
            ],
            commit_message=f"Update README.md & quant_stats.json ({args.add_file or 'init'})",
        )
        print(f"Updated HF README.md & quant_stats.json on {args.repo_id} ({len(manifest)} entries)")


if __name__ == "__main__":
    main()
