#!/usr/bin/env python3
"""Collect per-layer activation Hessians (X^T X) with bounded host RAM (< 4 GiB) & 4GB VRAM.

Writes per-layer FP32 .pt files into an output directory (HessianDir format) in
block-chunked passes and skips redundant projections sharing an identical input
(e.g. k_proj/v_proj share q_proj; Krea2 wk/wv/gate share wq; mlp.up shares mlp.gate).
"""
from __future__ import annotations

import argparse
import gc
import os
import re
import sys
import time

FITQ_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, FITQ_DIR)


def _discover_comfy_dir(explicit: str | None = None) -> str:
    candidates = []
    if explicit:
        candidates.append(explicit)
    env_dir = os.environ.get("COMFYUI_DIR")
    if env_dir:
        candidates.append(env_dir)
    # Standard ComfyUI/custom_nodes/ComfyUI-FITQ layout
    parent = os.path.dirname(FITQ_DIR)
    grandparent = os.path.dirname(parent)
    if os.path.basename(parent) == "custom_nodes":
        candidates.append(grandparent)
    # Sibling ComfyUI checkout
    candidates.append(os.path.join(parent, "ComfyUI"))
    for cand in candidates:
        if cand and os.path.isfile(os.path.join(cand, "comfy", "sd.py")):
            return os.path.abspath(cand)
    raise FileNotFoundError(
        "Could not locate ComfyUI installation; pass --comfy-dir or set COMFYUI_DIR."
    )


import torch

from fitq_comfy.quantizer.calibrate import (
    collect_hessians,
    fingerprint_checkpoint,
    save_hessian_dir,
)
from fitq_comfy.quantizer.dit_profiles import select_code

CALIB_PROMPTS = [
    (
        "masterpiece, best quality, 1girl, silver hair, purple eyes, anime illustration, "
        "dark blue evening dress, moonlit cathedral, stained glass, rim lighting"
    ),
    (
        "masterpiece, detailed landscape painting, snowy mountain village at sunset, "
        "warm glowing windows, pine trees, dramatic clouds, crisp linework, vibrant colors"
    ),
]
NEG_PROMPT = "worst quality, low quality, blurry, bad anatomy, watermark"

_SHARED_SKIP_SUFFIXES = (
    ".self_attn.k_proj", ".self_attn.v_proj",
    ".cross_attn.v_proj",
    ".attn.wk", ".attn.wv", ".attn.gate",
    ".mlp.up",
)
_BLOCK_RE = re.compile(r"(?:^|\.)(?:blocks|layers|transformer_blocks)\.(\d+)\.")


def _block_idx(name: str) -> int:
    m = _BLOCK_RE.search(name)
    return int(m.group(1)) if m else -1


def _find_minimax_clip(models_te: str) -> str:
    if os.path.isdir(models_te):
        entries = sorted(os.listdir(models_te))
        for pattern in ("qwen3vl_32b", "minimax", "p_h3"):
            for fname in entries:
                if fname.endswith(".safetensors") and pattern in fname.lower():
                    return os.path.join(models_te, fname)
    raise FileNotFoundError(
        f"MiniMax-H3 text encoder not found in {models_te}. "
        "Pass --clip /path/to/qwen3vl_32b_text_encoder.safetensors (or p-h3-image text encoder)."
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["anima", "moss", "krea2", "minimax_h3", "minimax_h3_image"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, help="Output directory for per-layer Hessian .pt files")
    ap.add_argument("--comfy-dir", default=None, help="Optional explicit path to ComfyUI root directory")
    ap.add_argument("--clip", default=None, help="Optional explicit text encoder path")
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--prompts", type=int, default=2)
    ap.add_argument("--width", type=int, default=0, help="Calibration width override (0 = arch default)")
    ap.add_argument("--height", type=int, default=0, help="Calibration height override (0 = arch default)")
    ap.add_argument("--cfg", type=float, default=-1.0, help="CFG override (< 0 = arch default)")
    ap.add_argument("--frames", type=int, default=22,
                    help="Video frame count for minimax_h3 (snaps to 17k+5 grid at 24fps, default: 22)")
    ap.add_argument("--blocks-per-pass", type=int, default=0,
                    help="Max transformer blocks accumulated per pass (0 = auto safe default)")
    args = ap.parse_args()

    comfy_dir = _discover_comfy_dir(args.comfy_dir)
    if comfy_dir not in sys.path:
        sys.path.insert(0, comfy_dir)

    sys.argv = ["main.py", "--use-ck-attention"]
    import comfy.options
    comfy.options.enable_args_parsing()
    import comfy.model_management as mm
    import comfy.sample
    import comfy.sd

    t0 = time.perf_counter()
    models_te = os.path.join(comfy_dir, "models", "text_encoders")
    if args.arch == "anima":
        clip_path = args.clip or os.path.join(models_te, "qwen_3_06b_base.safetensors")
        clip_type = comfy.sd.CLIPType.STABLE_DIFFUSION
        w, h, cfg, sampler = 768, 1024, 4.0, "er_sde"
        bpp = args.blocks_per_pass or 7
    elif args.arch == "moss":
        clip_path = args.clip or os.path.join(models_te, "qwen3.5_9b_w4a8_gptq.safetensors")
        clip_type = comfy.sd.CLIPType.MOSS_IMAGE
        w, h, cfg, sampler = 768, 768, 2.5, "er_sde"
        bpp = args.blocks_per_pass or 7
    elif args.arch == "krea2":
        clip_path = args.clip or os.path.join(models_te, "qwen3vl_4b_int8_convrot.safetensors")
        clip_type = comfy.sd.CLIPType.KREA2
        w, h, cfg, sampler = 768, 768, 1.0, "euler"
        bpp = args.blocks_per_pass or 2
    elif args.arch == "minimax_h3_image":
        clip_path = args.clip or _find_minimax_clip(models_te)
        clip_type = comfy.sd.CLIPType.MINIMAX
        w, h, cfg, sampler = 512, 512, 1.0, "euler"
        bpp = args.blocks_per_pass or 1
    else:  # minimax_h3 (Audio + Video)
        clip_path = args.clip or _find_minimax_clip(models_te)
        clip_type = comfy.sd.CLIPType.MINIMAX
        w, h, cfg, sampler = 512, 512, 1.0, "euler"
        bpp = args.blocks_per_pass or 1

    if args.width > 0:
        w = args.width
    if args.height > 0:
        h = args.height
    if args.cfg >= 0.0:
        cfg = args.cfg

    clip = comfy.sd.load_clip(ckpt_paths=[clip_path], clip_type=clip_type)
    conds = []
    with torch.inference_mode():
        neg = clip.encode_from_tokens_scheduled(clip.tokenize(NEG_PROMPT))
        for p in CALIB_PROMPTS[: args.prompts]:
            pos = clip.encode_from_tokens_scheduled(clip.tokenize(p))
            conds.append((pos, neg))
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()

    model = comfy.sd.load_diffusion_model(args.model)
    dm = model.get_model_object("diffusion_model")

    # Identify all unique target modules grouped by transformer block index
    by_block: dict[int, set[str]] = {}
    for name, module in dm.named_modules():
        weight = getattr(module, "weight", None)
        if weight is None or weight.ndim != 2:
            continue
        if name.endswith(_SHARED_SKIP_SUFFIXES):
            continue
        full_key = f"model.diffusion_model.{name}.weight" if args.arch == "anima" else f"{name}.weight"
        if select_code(full_key, tuple(weight.shape), args.arch, preset="balanced") is not None:
            by_block.setdefault(_block_idx(name), set()).add(name)

    block_ids = sorted(by_block.keys())
    chunks = [block_ids[i : i + bpp] for i in range(0, len(block_ids), bpp)]
    print(f"[{args.arch}] {sum(len(v) for v in by_block.values())} unique Hessians across {len(block_ids)} blocks -> {len(chunks)} RAM-safe passes", flush=True)

    if args.arch == "moss":
        latent_img = torch.zeros([1, 128, h // 16, w // 16], device=mm.intermediate_device())
    elif args.arch == "minimax_h3_image":
        latent_img = torch.zeros([1, 24, 1, h // 16, w // 16], device=mm.intermediate_device())
    elif args.arch == "minimax_h3":
        from comfy_extras.nodes_minimax_h3 import EmptyMiniMaxH3LatentAV
        latent_img = EmptyMiniMaxH3LatentAV.execute(w, h, args.frames).result[0]["samples"]
    else:
        latent_img = torch.zeros([1, 4, h // 8, w // 8], device=mm.intermediate_device())
    if args.arch != "minimax_h3":
        latent_img = comfy.sample.fix_empty_latent_channels(model, latent_img)

    total_saved = 0
    ckpt_fp = fingerprint_checkpoint(args.model)
    for ci, cblocks in enumerate(chunks):
        wanted = set().union(*(by_block[b] for b in cblocks))
        with collect_hessians(dm, select=lambda n, _m, _w=wanted: n in _w, batch_rows=512, accum_dtype=torch.float32) as hessians:
            for i, (pos, neg) in enumerate(conds):
                noise = comfy.sample.prepare_noise(latent_img, 1000 + i, None)
                comfy.sample.sample(
                    model, noise, args.steps, cfg, sampler, "simple",
                    pos, neg, latent_img, denoise=1.0, disable_pbar=True, seed=1000 + i,
                )
            pass_meta = {
                "fingerprint": ckpt_fp,
                "architecture": args.arch,
                "prompts": int(args.prompts),
                "steps": int(args.steps),
                "complete": (ci + 1 == len(chunks)),
            }
            save_hessian_dir(hessians, args.out, save_dtype=torch.float32, metadata=pass_meta)
            total_saved += len(hessians)
            hessians.clear()
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  Pass {ci + 1}/{len(chunks)} (blocks {cblocks[0]}..{cblocks[-1]}): saved {total_saved} total Hessians", flush=True)

    print(f"Done: {total_saved} unique Hessians saved to {args.out} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
