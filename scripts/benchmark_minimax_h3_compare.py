#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 IHaBiS02 / comfyui-fitq contributors
# `_load_gguf_model` loader sequence adapted from city96/ComfyUI-GGUF (Apache-2.0).
"""Unified A/B benchmark for MiniMax-H3 / H3-Image across FITQ, INT8-ConvRot, BF16, GGUF, NF4, FP8, NVFP4.

Runs each candidate checkpoint in a fresh isolated subprocess inside real ComfyUI
`torch.inference_mode()`, reusing a shared prompt conditioning cache (`*_eval_cond.pt`)
and BF16 reference frames (`*_bf16_ref_frames.npz`) so every format is measured under
identical seed, sampler, steps, CFG, resolution, and cold-VRAM conditions.

Outputs:
  - Per-model `.webp` (image) or `.mp4` (video+audio) + keyframe `.webp`
  - Labeled side-by-side comparison grid (`compare_grid.webp`) with optional center zoom crop
  - Markdown benchmark table (`benchmark_report.md`) and raw JSON (`benchmark_results.json`)

Example (Video - fl2va, reusing BF16 ref frames & cond cache from cloud quantizer):
    python scripts/benchmark_minimax_h3_compare.py \\
      --kind video \\
      --comfy-dir /workspace/minimax_h3_gptaq/ComfyUI \\
      --clip /workspace/minimax_h3_gptaq/ComfyUI/models/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors \\
      --vae /workspace/minimax_h3_gptaq/ComfyUI/models/vae/minimax_h3_video_vae_int8_convrot.safetensors \\
      --audio-vae /workspace/minimax_h3_gptaq/ComfyUI/models/vae/minimax_h3_audio_vae_fp32.safetensors \\
      --cond-cache /workspace/minimax_h3_gptaq/samples/minimax_h3_fl2va_pruned_eval_cond.pt \\
      --ref-frames /workspace/minimax_h3_gptaq/samples/minimax_h3_fl2va_pruned_bf16_ref_frames.npz \\
      --out-dir /workspace/minimax_h3_gptaq/bench_compare_fl2va \\
      --model "INT8-ConvRot=/workspace/minimax_h3_gptaq/models_out/minimax_h3_fl2va_pruned-int8convrot-gptaq.safetensors" \\
      --model "FITQ-compact=/workspace/minimax_h3_gptaq/models_out/minimax_h3_fl2va_pruned-fitq-compact-gptaq.safetensors" \\
      --model "GGUF-Q4_K_M=/workspace/models/minimax_h3_fl2va-Q4_K_M.gguf" \\
      --model "GGUF-Q3_K_M=/workspace/models/minimax_h3_fl2va-Q3_K_M.gguf" \\
      --model "NF4=/workspace/models/minimax_h3_fl2va-nf4.safetensors"

If `--ref-frames` does not exist yet, pass `--bf16-ref /path/to/bf16.safetensors` to generate
and save the BF16 baseline automatically before evaluating all candidates.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

FITQ_DIR = Path(__file__).resolve().parents[1]
if str(FITQ_DIR) not in sys.path:
    sys.path.insert(0, str(FITQ_DIR))

from scripts.eval_minimax_h3_sample import (
    DEFAULT_IMAGE_PROMPT,
    DEFAULT_NEG,
    DEFAULT_VIDEO_PROMPT,
    _encode_mp4,
    _frame_metrics,
    _load_comfy_and_fitq,
    _resolve_comfy_dir,
    _write_wav,
)


def _slugify(label: str) -> str:
    out = []
    for ch in label.strip():
        if ch.isalnum() or ch in ("-", "_", "."):
            out.append(ch)
        else:
            out.append("_")
    return "".join(out).strip("_") or "model"


def _parse_model_spec(spec: str) -> tuple[str, str, Path]:
    """Parse '[LABEL=][loader:]PATH' -> (label, loader_hint, Path)."""
    if "=" in spec:
        label, rhs = spec.split("=", 1)
        label = label.strip()
    else:
        rhs = spec
        label = ""
    loader = "auto"
    for prefix in ("auto:", "native:", "gguf:", "nf4:"):
        if rhs.startswith(prefix):
            loader = prefix[:-1]
            rhs = rhs[len(prefix):]
            break
    path = Path(rhs).expanduser()
    if not label:
        label = path.stem
    return label, loader, path


def _detect_loader(path: Path, hint: str) -> str:
    if hint != "auto":
        return hint
    if path.suffix.lower() == ".gguf":
        return "gguf"
    if path.suffix.lower() == ".safetensors":
        try:
            from safetensors import safe_open
            with safe_open(str(path), framework="pt", device="cpu") as f:
                for k in f.keys():
                    if "bitsandbytes__nf4" in k or "bitsandbytes__fp4" in k:
                        return "nf4"
        except Exception:
            pass
    return "native"


def _import_custom_node_module(node_dir: Path, mod_name: str, rel_file: str):
    target = node_dir / rel_file
    if not target.is_file():
        return None
    if str(node_dir) not in sys.path:
        sys.path.insert(0, str(node_dir))
    spec = importlib.util.spec_from_file_location(mod_name, str(target))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_gguf_model(comfy_dir: Path, model_path: Path):
    """Load a `.gguf` diffusion checkpoint via ComfyUI-GGUF custom node."""
    import comfy.sd

    cn_root = comfy_dir / "custom_nodes"
    gguf_dir = None
    for cand in ("ComfyUI-GGUF", "comfyui-gguf", "ComfyUI_GGUF"):
        if (cn_root / cand).is_dir():
            gguf_dir = cn_root / cand
            break
    if gguf_dir is None:
        raise RuntimeError(
            "GGUF model requested but ComfyUI-GGUF is not installed. Install with:\n"
            f"  git clone --depth 1 https://github.com/city96/ComfyUI-GGUF.git {cn_root / 'ComfyUI-GGUF'}\n"
            "  pip install -q gguf"
        )
    # Import package properly so relative imports inside ComfyUI-GGUF work
    pkg_name = "comfyui_gguf_bench_pkg"
    init_file = gguf_dir / "__init__.py"
    spec = importlib.util.spec_from_file_location(
        pkg_name, str(init_file), submodule_search_locations=[str(gguf_dir)]
    )
    pkg = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = pkg
    spec.loader.exec_module(pkg)

    loader_mod = importlib.import_module(f"{pkg_name}.loader")
    ops_mod = importlib.import_module(f"{pkg_name}.ops")
    nodes_mod = importlib.import_module(f"{pkg_name}.nodes")

    import inspect
    import re
    import types
    ops = ops_mod.GGMLOps()
    ops.Linear.dequant_dtype = None
    ops.Linear.patch_dtype = None

    # city96/ComfyUI-GGUF does not yet list MiniMax-H3 in IMG_ARCH_LIST or tools/convert.py detect_arch,
    # even though ComfyUI's load_diffusion_model_state_dict natively detects MiniMaxH3 from tensor keys.
    if hasattr(loader_mod, "IMG_ARCH_LIST") and isinstance(loader_mod.IMG_ARCH_LIST, set):
        loader_mod.IMG_ARCH_LIST.update({"minimax_h3", "minimax", "minimax_h3_video", "minimax_h3_image"})
    try:
        convert_mod = importlib.import_module(f"{pkg_name}.tools.convert")
        orig_detect_arch = getattr(convert_mod, "detect_arch", None)
        if callable(orig_detect_arch):
            def _patched_detect_arch(state_dict_keys):
                try:
                    return orig_detect_arch(state_dict_keys)
                except Exception:
                    if any("video_patch_proj" in k or "adaln_proj" in k for k in state_dict_keys):
                        return types.SimpleNamespace(arch="minimax_h3")
                    raise
            convert_mod.detect_arch = _patched_detect_arch
    except Exception:
        pass

    try:
        loaded = loader_mod.gguf_sd_loader(str(model_path))
    except ValueError as exc:
        msg = str(exc)
        m_arch = re.search(r"Unexpected architecture type in GGUF file:\s*'([^']+)'", msg)
        if m_arch and hasattr(loader_mod, "IMG_ARCH_LIST") and isinstance(loader_mod.IMG_ARCH_LIST, set):
            loader_mod.IMG_ARCH_LIST.add(m_arch.group(1))
            loaded = loader_mod.gguf_sd_loader(str(model_path))
        else:
            raise
    if isinstance(loaded, tuple):
        sd, extra = loaded[0], (loaded[1] if len(loaded) > 1 and isinstance(loaded[1], dict) else {})
    else:
        sd, extra = loaded, {}

    meta = dict(extra.get("metadata", {}) or {})
    # Unsloth / ComfyUI-GGUF drops safetensors __metadata__["config"] on MiniMax-H3-Image,
    # which breaks MiniMaxH3ImageModel.__init__(pdd_sigmas=...) and latents_dim = 576 // (4 * pdd_steps).
    if (
        "config" not in meta
        and "video_patch_proj.weight" in sd
        and "condition_proj.weight" in sd
        and "audio_patch_proj.weight" not in sd
    ):
        vout = sd.get("final_layer.video_out.weight")
        if vout is not None and vout.shape[0] == 576:
            meta["config"] = json.dumps({
                "transformer": {
                    "pdd_steps": 6,
                    "pdd_sigmas": [
                        1.0,
                        0.9675236940383911,
                        0.8875485062599182,
                        0.75,
                        0.5327739119529724,
                        0.23200887441635132,
                        0.0,
                    ],
                }
            })

    kwargs = {}
    valid_params = inspect.signature(comfy.sd.load_diffusion_model_state_dict).parameters
    if "metadata" in valid_params:
        kwargs["metadata"] = meta

    model = comfy.sd.load_diffusion_model_state_dict(
        sd, model_options={"custom_operations": ops}, **kwargs,
    )
    if model is None:
        raise RuntimeError(f"ComfyUI-GGUF could not detect architecture for {model_path}")
    model = nodes_mod.GGUFModelPatcher.clone(model)
    model.patch_on_device = False
    return model


def _load_nf4_model(comfy_dir: Path, model_path: Path):
    """Load a bitsandbytes NF4 diffusion checkpoint via ComfyUI_bitsandbytes_NF4 (or fallback)."""
    import comfy.sd

    cn_root = comfy_dir / "custom_nodes"
    nf4_dir = None
    for cand in (
        "ComfyUI_bitsandbytes_NF4",
        "ComfyUI-bitsandbytes-nf4",
        "comfyui_bitsandbytes_nf4",
        "ComfyUI-BitsAndBytes",
    ):
        if (cn_root / cand).is_dir():
            nf4_dir = cn_root / cand
            break

    if nf4_dir is not None:
        pkg_name = "comfyui_nf4_bench_pkg"
        init_file = nf4_dir / "__init__.py"
        if init_file.is_file():
            spec = importlib.util.spec_from_file_location(
                pkg_name, str(init_file), submodule_search_locations=[str(nf4_dir)]
            )
            pkg = importlib.util.module_from_spec(spec)
            sys.modules[pkg_name] = pkg
            spec.loader.exec_module(pkg)
            for attr_name in ("OPS", "ModelNF4Ops", "BNB4bitOps"):
                ops_cls = getattr(pkg, attr_name, None)
                if ops_cls is not None:
                    return comfy.sd.load_diffusion_model(
                        str(model_path), model_options={"custom_operations": ops_cls}
                    )
            # Check nested module (e.g. ComfyUI_bitsandbytes_NF4/__init__.py defines OPS or UnetLoaderNF4)
            for sub in ("nodes", "ops", "nf4"):
                if (nf4_dir / f"{sub}.py").is_file():
                    sub_mod = importlib.import_module(f"{pkg_name}.{sub}")
                    for attr_name in ("OPS", "ModelNF4Ops", "BNB4bitOps"):
                        ops_cls = getattr(sub_mod, attr_name, None)
                        if ops_cls is not None:
                            return comfy.sd.load_diffusion_model(
                                str(model_path), model_options={"custom_operations": ops_cls}
                            )

    # Try native ComfyUI loader (handles newer built-in quantized formats); if it fails, guide user.
    try:
        model = comfy.sd.load_diffusion_model(str(model_path))
        if model is not None:
            return model
    except Exception as exc:
        raise RuntimeError(
            f"NF4 model load failed ({exc}). Install ComfyUI_bitsandbytes_NF4 + bitsandbytes:\n"
            f"  git clone --depth 1 https://github.com/comfyanonymous/ComfyUI_bitsandbytes_NF4.git "
            f"{cn_root / 'ComfyUI_bitsandbytes_NF4'}\n"
            "  pip install -q bitsandbytes"
        ) from exc
    raise RuntimeError(f"Failed to load NF4 model {model_path}")


def _load_any_diffusion_model(comfy_dir: Path, model_path: Path, loader: str):
    import comfy.sd

    resolved = _detect_loader(model_path, loader)
    if resolved == "gguf":
        return _load_gguf_model(comfy_dir, model_path), resolved
    if resolved == "nf4":
        return _load_nf4_model(comfy_dir, model_path), resolved
    return comfy.sd.load_diffusion_model(str(model_path)), resolved


def _compute_lpips(frames_a: np.ndarray, frames_b: np.ndarray) -> float | None:
    """Optional perceptual LPIPS (AlexNet) averaged over [T, H, W, 3] uint8 frames."""
    try:
        import lpips  # type: ignore
    except Exception:
        return None
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fn = lpips.LPIPS(net="alex").to(dev).eval()
    vals = []
    # Subsample up to 9 evenly spaced frames for long videos
    n = min(len(frames_a), len(frames_b))
    idxs = np.linspace(0, n - 1, min(n, 9), dtype=int)
    with torch.no_grad():
        for i in idxs:
            ta = torch.from_numpy(frames_a[i]).permute(2, 0, 1).unsqueeze(0).float().to(dev) / 127.5 - 1.0
            tb = torch.from_numpy(frames_b[i]).permute(2, 0, 1).unsqueeze(0).float().to(dev) / 127.5 - 1.0
            vals.append(float(fn(ta, tb).item()))
    del fn
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return float(np.mean(vals)) if vals else None


def _peak_ram_gib() -> float:
    """Return process peak resident set size (VmHWM / ru_maxrss) in GiB."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) / (1024.0 * 1024.0)
    except OSError:
        pass
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return rss / (1024.0 ** 3) if sys.platform == "darwin" else rss / (1024.0 * 1024.0)
    except Exception:
        return 0.0


def _is_valid_cond_list(cond) -> bool:
    if not isinstance(cond, list) or not cond:
        return False
    for item in cond:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            return False
        if not isinstance(item[0], torch.Tensor) or not isinstance(item[1], dict):
            return False
    return True


def _load_cond_cache_safe(path: Path, prompt: str):
    """Safely load a conditioning cache with weights_only=True and schema validation."""
    if path is None or not path.is_file():
        return None
    try:
        cond_obj = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        print(
            f"WARNING: Ignoring conditioning cache {path} (failed safe weights_only=True load: {exc}); will regenerate.",
            file=sys.stderr,
            flush=True,
        )
        return None
    if (
        not isinstance(cond_obj, dict)
        or cond_obj.get("prompt") != prompt
        or not _is_valid_cond_list(cond_obj.get("positive"))
        or not _is_valid_cond_list(cond_obj.get("negative"))
    ):
        return None
    return cond_obj["positive"], cond_obj["negative"]


def _prepare_cond_only(args: argparse.Namespace) -> None:
    """Encode and save prompt conditioning in an isolated process so worker #1 VmHWM stays clean."""
    comfy_dir = _resolve_comfy_dir(args.comfy_dir)
    _load_comfy_and_fitq(comfy_dir)

    import comfy.model_management as mm
    import comfy.sd

    prompt = args.prompt or (DEFAULT_VIDEO_PROMPT if args.kind == "video" else DEFAULT_IMAGE_PROMPT)
    if _load_cond_cache_safe(args.cond_cache, prompt) is not None:
        return
    if args.clip is None:
        raise ValueError("--clip is required when --cond-cache does not exist or prompt differs")
    clip = comfy.sd.load_clip(ckpt_paths=[str(args.clip)], clip_type=comfy.sd.CLIPType.MINIMAX)
    with torch.inference_mode():
        positive = clip.encode_from_tokens_scheduled(clip.tokenize(prompt))
        negative = clip.encode_from_tokens_scheduled(clip.tokenize(DEFAULT_NEG))
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    args.cond_cache.parent.mkdir(parents=True, exist_ok=True)
    tmp_c = args.cond_cache.parent / f".{args.cond_cache.name}.tmp"
    torch.save({"prompt": prompt, "positive": positive, "negative": negative}, tmp_c)
    os.replace(tmp_c, args.cond_cache)


def _run_worker(args: argparse.Namespace) -> None:
    comfy_dir = _resolve_comfy_dir(args.comfy_dir)
    _load_comfy_and_fitq(comfy_dir)

    import comfy.model_management as mm
    import comfy.sample
    import comfy.sd
    import comfy.utils

    # Warm up the FITQ CUDA runtime on the active GPU BEFORE timed KSampler measurement.
    if torch.cuda.is_available():
        try:
            import fitq_comfy.cuda_rt as fitq_rt
            fitq_rt.is_runtime_available(torch.device("cuda", torch.cuda.current_device()))
        except Exception:
            pass

    prompt = args.prompt or (DEFAULT_VIDEO_PROMPT if args.kind == "video" else DEFAULT_IMAGE_PROMPT)
    width = args.width or (768 if args.kind == "video" else 2048)
    height = args.height or (512 if args.kind == "video" else 2048)
    steps = args.steps or (20 if args.kind == "video" else 6)
    sampler = args.sampler or ("res_multistep" if args.kind == "video" else "euler")
    cfg = args.cfg if args.cfg > 0 else 1.0

    # 1. Shared prompt conditioning cache (safe weights_only=True load)
    cached = _load_cond_cache_safe(args.cond_cache, prompt)
    if cached is not None:
        positive, negative = cached
    else:
        if args.clip is None:
            raise ValueError("--clip is required when --cond-cache does not exist or prompt differs")
        clip = comfy.sd.load_clip(ckpt_paths=[str(args.clip)], clip_type=comfy.sd.CLIPType.MINIMAX)
        with torch.inference_mode():
            positive = clip.encode_from_tokens_scheduled(clip.tokenize(prompt))
            negative = clip.encode_from_tokens_scheduled(clip.tokenize(DEFAULT_NEG))
        del clip
        mm.unload_all_models()
        mm.soft_empty_cache()
        if args.cond_cache is not None:
            args.cond_cache.parent.mkdir(parents=True, exist_ok=True)
            tmp_c = args.cond_cache.parent / f".{args.cond_cache.name}.tmp"
            torch.save({"prompt": prompt, "positive": positive, "negative": negative}, tmp_c)
            os.replace(tmp_c, args.cond_cache)

    # 2. Load candidate diffusion model outside inference_mode()
    t_ml0 = time.perf_counter()
    model, used_loader = _load_any_diffusion_model(comfy_dir, args.worker_model, args.worker_loader)
    model_load_s = time.perf_counter() - t_ml0

    if args.kind == "image":
        latent_img = torch.zeros([1, 24, 1, height // 16, width // 16], device=mm.intermediate_device())
        latent_img = comfy.sample.fix_empty_latent_channels(model, latent_img)
    else:
        from comfy_extras.nodes_minimax_h3 import EmptyMiniMaxH3LatentAV
        latent_img = EmptyMiniMaxH3LatentAV.execute(width, height, args.frames).result[0]["samples"]

    noise = comfy.sample.prepare_noise(latent_img, args.seed, None)
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    ts0 = time.perf_counter()
    with torch.inference_mode():
        samples = comfy.sample.sample(
            model, noise, steps, cfg, sampler, "simple",
            positive, negative, latent_img,
            denoise=1.0, disable_noise=False, disable_pbar=True, seed=args.seed,
        )
    if use_cuda:
        torch.cuda.synchronize()
    ksampler_s = time.perf_counter() - ts0
    peak_vram_gib = (torch.cuda.max_memory_allocated() / 2**30) if use_cuda else 0.0
    peak_ram_gib = _peak_ram_gib()

    del model, noise, latent_img
    mm.unload_all_models()
    mm.soft_empty_cache()

    # 3. VAE decode (video + optional audio)
    tv0 = time.perf_counter()
    video_lat = samples
    audio_lat = None
    if args.kind == "video" and getattr(samples, "is_nested", False):
        parts = samples.unbind()
        video_lat = parts[0]
        audio_lat = parts[1] if len(parts) > 1 else None

    vae_sd, vae_meta = comfy.utils.load_torch_file(str(args.vae), return_metadata=True)
    vae_vid = comfy.sd.VAE(sd=vae_sd, metadata=vae_meta)
    with torch.inference_mode():
        dec = vae_vid.decode(video_lat)
    del vae_vid, vae_sd, vae_meta
    mm.unload_all_models()
    mm.soft_empty_cache()

    if dec.ndim == 5:
        dec = dec[0]
    frames_u8 = (dec.detach().float().cpu().clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)
    del dec

    audio_wav_path = None
    tmp_audio_dir = None
    if args.kind == "video" and audio_lat is not None and args.audio_vae is not None and args.audio_vae.is_file():
        aud_sd, aud_meta = comfy.utils.load_torch_file(str(args.audio_vae), return_metadata=True)
        vae_aud = comfy.sd.VAE(sd=aud_sd, metadata=aud_meta)
        with torch.inference_mode():
            audio_dec = vae_aud.decode(audio_lat).movedim(-1, 1)
        del vae_aud, aud_sd, aud_meta
        mm.unload_all_models()
        mm.soft_empty_cache()
        tmp_audio_dir = tempfile.TemporaryDirectory(prefix="h3bench_aud_")
        audio_wav_path = Path(tmp_audio_dir.name) / "audio.wav"
        _write_wav(audio_wav_path, audio_dec, sample_rate=32000)
        del audio_dec
    vae_s = time.perf_counter() - tv0

    # 4. Reference frame save or fidelity metrics vs BF16 (compute frame alignment first so preview matches BF16 tile)
    psnr_db = win_ssim = mae_255 = lpips_val = None
    preview_idx = len(frames_u8) // 2
    if args.ref_frames is not None:
        if args.worker_save_ref:
            args.ref_frames.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.ref_frames, frames=frames_u8)
        elif args.ref_frames.is_file():
            ref_u8 = np.load(args.ref_frames)["frames"]
            if len(ref_u8) == len(frames_u8):
                cmp_frames = frames_u8
                preview_idx = len(frames_u8) // 2
            else:
                # eval_minimax_h3_sample.py saves up to 8 evenly spaced frames via linspace(0, T-1, len(ref_u8))
                idx_sub = np.linspace(0, len(frames_u8) - 1, len(ref_u8)).round().astype(int)
                cmp_frames = frames_u8[idx_sub]
                preview_idx = int(idx_sub[len(idx_sub) // 2])
            psnrs, ssims, maes = [], [], []
            for i in range(len(ref_u8)):
                p, s, m = _frame_metrics(cmp_frames[i], ref_u8[i])
                psnrs.append(p)
                ssims.append(s)
                maes.append(m)
            psnr_db = round(float(np.mean(psnrs)), 2)
            win_ssim = round(float(np.mean(ssims)), 4)
            mae_255 = round(float(np.mean(maes)), 2)
            lp = _compute_lpips(cmp_frames, ref_u8)
            lpips_val = None if lp is None else round(lp, 4)

    # 5. Save media + keyframe aligned with BF16 reference tile
    args.worker_out.parent.mkdir(parents=True, exist_ok=True)
    preview_path = args.worker_preview
    if args.kind == "image":
        Image.fromarray(frames_u8[0]).save(args.worker_out, format="WEBP", quality=92)
        if preview_path is not None and preview_path != args.worker_out:
            Image.fromarray(frames_u8[0]).save(preview_path, format="WEBP", quality=92)
    else:
        _encode_mp4(frames_u8, args.worker_out, fps=24, audio_wav=audio_wav_path)
        if preview_path is not None:
            Image.fromarray(frames_u8[preview_idx]).save(preview_path, format="WEBP", quality=92)
    if tmp_audio_dir is not None:
        tmp_audio_dir.cleanup()

    result = {
        "label": args.worker_label,
        "loader": used_loader,
        "model": args.worker_model.name,
        "model_path": str(args.worker_model),
        "kind": args.kind,
        "file_gib": round(args.worker_model.stat().st_size / 2**30, 3),
        "width": int(frames_u8.shape[2]),
        "height": int(frames_u8.shape[1]),
        "num_frames": int(frames_u8.shape[0]),
        "steps": steps,
        "sampler": sampler,
        "cfg": cfg,
        "seed": args.seed,
        "model_load_s": round(model_load_s, 2),
        "ksampler_s": round(ksampler_s, 2),
        "s_per_it": round(ksampler_s / max(1, steps), 3),
        "vae_s": round(vae_s, 2),
        "peak_vram_gib": round(peak_vram_gib, 2),
        "peak_ram_gib": round(peak_ram_gib, 2),
        "peak_ram_e2e_gib": round(_peak_ram_gib(), 2),
        "psnr_db": psnr_db,
        "win_ssim": win_ssim,
        "mae_255": mae_255,
        "lpips": lpips_val,
        "is_ref": bool(args.worker_save_ref),
        "media_file": args.worker_out.name,
        "preview_file": preview_path.name if preview_path is not None else args.worker_out.name,
    }
    args.worker_stats.parent.mkdir(parents=True, exist_ok=True)
    args.worker_stats.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("BENCH_JSON:" + json.dumps(result), flush=True)


def _build_compare_grid(results: list[dict], out_dir: Path, ref_frames_path: Path | None) -> Path | None:
    """Build a side-by-side comparison WebP with full frame + 2x center zoom crop."""
    tiles: list[tuple[str, str, Image.Image]] = []

    # Include BF16 reference tile first if we have ref_frames and BF16 wasn't in results
    has_ref_in_results = any(r.get("is_ref") for r in results)
    if not has_ref_in_results and ref_frames_path is not None and ref_frames_path.is_file():
        ref_arr = np.load(ref_frames_path)["frames"]
        ref_img = Image.fromarray(ref_arr[len(ref_arr) // 2])
        tiles.append(("BF16 (ref)", "cached ref frames", ref_img))

    for r in results:
        img_p = out_dir / r["preview_file"]
        if not img_p.is_file():
            continue
        im = Image.open(img_p).convert("RGB")
        ram_txt = f" / {r['peak_ram_gib']:.1f}G RAM" if r.get("peak_ram_gib") is not None else ""
        sub = f"{r['file_gib']:.2f} GiB | {r['s_per_it']:.2f} s/it | {r['peak_vram_gib']:.1f}G VRAM{ram_txt}"
        if r.get("psnr_db") is not None:
            sub += f" | {r['psnr_db']:.2f} dB / SSIM {r['win_ssim']:.4f}"
        elif r.get("is_ref"):
            sub += " | BF16 baseline"
        tiles.append((r["label"], sub, im))

    if len(tiles) < 2:
        return None

    # Normalize panel width to 512px while keeping aspect ratio
    panel_w = 512
    w0, h0 = tiles[0][2].size
    panel_h = max(128, int(round(panel_w * h0 / w0)))
    crop_h = panel_w // 2  # bottom 2x zoom strip on center region
    header_h = 44
    pad = 8

    grid_w = len(tiles) * panel_w + (len(tiles) + 1) * pad
    grid_h = header_h + panel_h + pad + crop_h + pad
    canvas = Image.new("RGB", (grid_w, grid_h), (18, 18, 22))
    draw = ImageDraw.Draw(canvas)

    for idx, (title, subtitle, im) in enumerate(tiles):
        x0 = pad + idx * (panel_w + pad)
        draw.text((x0 + 4, 4), title, fill=(245, 245, 250))
        draw.text((x0 + 4, 22), subtitle, fill=(180, 210, 255))

        resized = im.resize((panel_w, panel_h), Image.Resampling.LANCZOS)
        canvas.paste(resized, (x0, header_h))

        # 2x center crop from native-res image
        iw, ih = im.size
        cw = min(iw, max(128, iw // 3))
        ch = min(ih, max(64, int(round(cw * crop_h / panel_w))))
        cx0 = (iw - cw) // 2
        cy0 = max(0, (ih - ch) // 2 - ih // 10)  # slightly upper-center (faces/subjects)
        crop = im.crop((cx0, cy0, cx0 + cw, cy0 + ch)).resize((panel_w, crop_h), Image.Resampling.LANCZOS)
        canvas.paste(crop, (x0, header_h + panel_h + pad))
        draw.rectangle([x0, header_h + panel_h + pad, x0 + panel_w - 1, header_h + panel_h + pad + crop_h - 1],
                       outline=(90, 95, 110), width=1)

    grid_path = out_dir / "compare_grid.webp"
    canvas.save(grid_path, format="WEBP", quality=92)
    return grid_path


def _write_markdown_report(results: list[dict], out_dir: Path, grid_path: Path | None) -> Path:
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    first = results[0]
    has_lpips = any(r.get("lpips") is not None for r in results)

    lines = [
        f"# MiniMax-H3 ({first['kind'].title()}) Quantization Benchmark Comparison",
        "",
        f"- **GPU**: `{gpu_name}`",
        f"- **Settings**: `{first['width']}×{first['height']}`"
        + (f", `{first['num_frames']}` frames (24 fps)" if first["kind"] == "video" else "")
        + f", `{first['steps']}` steps, `{first['sampler']}`/`simple`, CFG `{first['cfg']}`, seed `{first['seed']}`",
        "",
    ]

    has_ram = any(r.get("peak_ram_gib") is not None for r in results)
    header = "| Label | Loader | File Size | Load | KSampler (`s/it`) | Peak VRAM |"
    sep = "|---|---|---:|---:|---:|---:|"
    if has_ram:
        header += " Peak RAM |"
        sep += "---:|"
    header += " PSNR vs BF16 | WinSSIM | MAE/255 |"
    sep += "---:|---:|---:|"
    if has_lpips:
        header += " LPIPS ↓ |"
        sep += "---:|"
    lines.extend([header, sep])

    for r in results:
        psnr_s = "ref" if r.get("is_ref") else (f"{r['psnr_db']:.2f} dB" if r.get("psnr_db") is not None else "—")
        ssim_s = "ref" if r.get("is_ref") else (f"{r['win_ssim']:.4f}" if r.get("win_ssim") is not None else "—")
        mae_s = "ref" if r.get("is_ref") else (f"{r['mae_255']:.2f}" if r.get("mae_255") is not None else "—")
        row = (
            f"| **{r['label']}** | `{r['loader']}` | {r['file_gib']:.2f} GiB | {r['model_load_s']:.1f}s | "
            f"`{r['ksampler_s']:.2f}s` (`{r['s_per_it']:.2f} s/it`) | {r['peak_vram_gib']:.2f} GiB |"
        )
        if has_ram:
            ram_s = f"{r['peak_ram_gib']:.2f} GiB" if r.get("peak_ram_gib") is not None else "—"
            row += f" {ram_s} |"
        row += f" {psnr_s} | {ssim_s} | {mae_s} |"
        if has_lpips:
            lp_s = "ref" if r.get("is_ref") else (f"{r['lpips']:.4f}" if r.get("lpips") is not None else "—")
            row += f" {lp_s} |"
        lines.append(row)

    if grid_path is not None:
        lines.extend(["", "## Side-by-Side Comparison", "", f"![Comparison Grid]({grid_path.name})"])

    report_path = out_dir / "benchmark_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def _parse_hf_model_spec(spec: str) -> tuple[str, str, str, str]:
    """Parse 'LABEL=REPO|FILENAME' or 'LABEL=loader:REPO|FILENAME'."""
    if "=" not in spec:
        raise ValueError(f"Expected 'LABEL=REPO|FILENAME' for --hf-model, got: {spec!r}")
    label, rest = spec.split("=", 1)
    loader = "auto"
    for cand in ("native:", "gguf:", "nf4:", "auto:"):
        if rest.startswith(cand):
            loader = cand[:-1]
            rest = rest[len(cand):]
            break
    if "|" not in rest:
        raise ValueError(f"Expected 'REPO|FILENAME' in --hf-model spec, got: {spec!r}")
    repo, filename = rest.split("|", 1)
    return label.strip(), loader, repo.strip(), filename.strip()


def _download_hf_file_to_dir(repo: str, filename: str, dst_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    dst_dir.mkdir(parents=True, exist_ok=True)
    cached = Path(hf_hub_download(repo_id=repo, filename=filename))
    dst = dst_dir / Path(filename).name
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    os.symlink(cached, dst)
    return dst


def _cleanup_downloaded_model(link: Path) -> None:
    """Remove a downloaded model symlink and its resolved HF cache blob (never arbitrary files)."""
    try:
        if not link.is_symlink():
            return
        snap = Path(os.readlink(link))
        real = link.resolve()
        link.unlink(missing_ok=True)
        hub_cache = os.environ.get("HF_HUB_CACHE")
        hub_root = Path(hub_cache).resolve() if hub_cache else None
        if snap.is_symlink():
            if hub_root is None or hub_root in snap.parents:
                snap.unlink(missing_ok=True)
        if real.is_file():
            if hub_root is None or hub_root in real.parents:
                real.unlink(missing_ok=True)
    except OSError:
        pass


def _start_hf_prefetch(repo: str, filename: str, dst_dir: Path, out_path_file: Path) -> subprocess.Popen:
    cmd = [
        sys.executable, str(Path(__file__).resolve()),
        "--download-only", f"{repo}|{filename}",
        "--hf-model-dir", str(dst_dir),
        "--download-result-file", str(out_path_file),
    ]
    return subprocess.Popen(cmd)


def _await_hf_prefetch(proc: subprocess.Popen, out_path_file: Path, label: str) -> Path | None:
    rc = proc.wait()
    if rc != 0 or not out_path_file.is_file():
        print(f"WARNING: Prefetch failed for {label!r} (exit={rc})", file=sys.stderr, flush=True)
        return None
    p = Path(out_path_file.read_text(encoding="utf-8").strip())
    out_path_file.unlink(missing_ok=True)
    return p if p.is_file() else None


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Compare MiniMax-H3 / H3-Image checkpoints (FITQ, INT8-ConvRot, BF16, GGUF, NF4, FP8, NVFP4)."
    )
    ap.add_argument("--kind", choices=["video", "image"], default="image")
    ap.add_argument("--comfy-dir", type=Path, default=None)
    ap.add_argument("--clip", type=Path, default=None, help="Qwen3-VL 32B text encoder (optional if --cond-cache exists)")
    ap.add_argument("--vae", type=Path, default=None, help="Video VAE (video) or Image VAE (image)")
    ap.add_argument("--audio-vae", type=Path, default=None, help="Optional MiniMax-H3 Audio VAE")
    ap.add_argument("--cond-cache", type=Path, default=None, help="Shared .pt prompt conditioning cache")
    ap.add_argument("--ref-frames", type=Path, default=None, help="Shared BF16 reference frames .npz")
    ap.add_argument("--bf16-ref", type=Path, default=None,
                    help="Optional BF16 checkpoint to benchmark & save as --ref-frames if not cached yet")
    ap.add_argument("--model", action="append", default=[],
                    help="Candidate checkpoint as 'LABEL=PATH' or 'LABEL=loader:PATH' (loader: auto|native|gguf|nf4). Repeatable.")
    ap.add_argument("--hf-model", action="append", default=[],
                    help="Lazy HF candidate as 'LABEL=REPO|FILENAME' or 'LABEL=loader:REPO|FILENAME'. Repeatable.")
    ap.add_argument("--hf-model-dir", type=Path, default=None,
                    help="Directory for symlinked --hf-model downloads (defaults to out_dir/hf_models)")
    ap.add_argument("--prefetch-next", action="store_true",
                    help="Download candidate i+1 in a background subprocess while benchmarking candidate i")
    ap.add_argument("--cleanup-each-model", action="store_true",
                    help="Delete each --hf-model symlink/blob immediately after its worker completes")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--height", type=int, default=0)
    ap.add_argument("--frames", type=int, default=73)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--sampler", default=None)
    ap.add_argument("--cfg", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--continue-on-error", action="store_true",
                    help="Skip failed candidate checkpoints instead of aborting the whole benchmark")

    # Internal isolated worker flags
    ap.add_argument("--download-only", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--download-result-file", type=Path, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--prepare-cond-only", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--worker-label", default="", help=argparse.SUPPRESS)
    ap.add_argument("--worker-loader", default="auto", help=argparse.SUPPRESS)
    ap.add_argument("--worker-model", type=Path, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--worker-out", type=Path, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--worker-preview", type=Path, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--worker-stats", type=Path, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--worker-save-ref", action="store_true", help=argparse.SUPPRESS)

    args = ap.parse_args()

    if args.download_only:
        repo, filename = args.download_only.split("|", 1)
        dst = _download_hf_file_to_dir(repo, filename, args.hf_model_dir)
        if args.download_result_file is not None:
            args.download_result_file.write_text(str(dst), encoding="utf-8")
        return

    if args.vae is None or args.out_dir is None:
        ap.error("--vae and --out-dir are required.")

    if args.prepare_cond_only:
        _prepare_cond_only(args)
        return

    if args.worker:
        _run_worker(args)
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    hf_model_dir = args.hf_model_dir or (args.out_dir / "hf_models")
    cond_cache = args.cond_cache or (args.out_dir / "eval_cond.pt")
    ref_frames = args.ref_frames or (args.out_dir / "bf16_ref_frames.npz")

    # Pre-encode conditioning in its own isolated subprocess so worker #1 Peak RAM (VmHWM)
    # is never inflated by the 32B text encoder.
    prompt_eff = args.prompt or (DEFAULT_VIDEO_PROMPT if args.kind == "video" else DEFAULT_IMAGE_PROMPT)
    if _load_cond_cache_safe(cond_cache, prompt_eff) is None and args.clip is not None:
        prep_cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--prepare-cond-only",
            "--kind", args.kind,
            "--vae", str(args.vae),
            "--clip", str(args.clip),
            "--cond-cache", str(cond_cache),
            "--out-dir", str(args.out_dir),
        ]
        if args.comfy_dir is not None:
            prep_cmd.extend(["--comfy-dir", str(args.comfy_dir)])
        if args.prompt is not None:
            prep_cmd.extend(["--prompt", args.prompt])
        subprocess.run(prep_cmd, check=True)

    # Job tuple: (label, loader, local_path_or_None, hf_spec_or_None, save_ref)
    jobs: list[tuple[str, str, Path | None, tuple[str, str] | None, bool]] = []
    if args.bf16_ref is not None:
        jobs.append(("BF16 (ref)", "native", args.bf16_ref.expanduser(), None, True))
    for spec in args.model:
        label, loader, path = _parse_model_spec(spec)
        jobs.append((label, loader, path, None, False))
    for spec in args.hf_model:
        label, loader, repo, filename = _parse_hf_model_spec(spec)
        jobs.append((label, loader, None, (repo, filename), False))
    if not jobs:
        ap.error("Provide at least one --model 'LABEL=PATH' or --hf-model 'LABEL=REPO|FILENAME'.")

    for label, _, path, hf_spec, _ in jobs:
        if hf_spec is None and (path is None or not path.is_file()):
            raise FileNotFoundError(f"Model file for {label!r} not found: {path}")

    media_ext = "webp" if args.kind == "image" else "mp4"
    results: list[dict] = []
    pending_prefetch: tuple[int, subprocess.Popen, Path] | None = None

    def _begin_prefetch(j_idx: int) -> None:
        nonlocal pending_prefetch
        if pending_prefetch is not None or j_idx >= len(jobs):
            return
        j_label, _, _, j_hf, _ = jobs[j_idx]
        if j_hf is None:
            return
        repo, fname = j_hf
        res_file = args.out_dir / f".prefetch_{j_idx + 1:02d}.path"
        res_file.unlink(missing_ok=True)
        print(f">>> [prefetch] Downloading {j_label} ({repo}/{fname}) in background...", flush=True)
        pending_prefetch = (j_idx, _start_hf_prefetch(repo, fname, hf_model_dir, res_file), res_file)

    try:
        if jobs and jobs[0][3] is not None:
            _begin_prefetch(0)

        for idx0, (label, loader, path, hf_spec, save_ref) in enumerate(jobs):
            idx = idx0 + 1
            downloaded_this = False
            if hf_spec is not None:
                if pending_prefetch is not None and pending_prefetch[0] == idx0:
                    _, pf_proc, pf_file = pending_prefetch
                    pending_prefetch = None
                    path = _await_hf_prefetch(pf_proc, pf_file, label)
                else:
                    repo, fname = hf_spec
                    print(f">>> Fetching {label} from {repo}/{fname}...", flush=True)
                    try:
                        path = _download_hf_file_to_dir(repo, fname, hf_model_dir)
                    except Exception as exc:
                        print(f"WARNING: Failed to download {label!r}: {exc}", file=sys.stderr, flush=True)
                        path = None
                if path is None:
                    if args.continue_on_error and not save_ref:
                        if args.prefetch_next:
                            _begin_prefetch(idx0 + 1)
                        continue
                    raise RuntimeError(f"Failed to download model {label!r} ({hf_spec})")
                downloaded_this = True

            # Start downloading candidate i+1 in the background while worker i runs on GPU!
            if args.prefetch_next and (idx0 + 1) < len(jobs):
                _begin_prefetch(idx0 + 1)

            slug = _slugify(label)
            out_media = args.out_dir / f"{idx:02d}_{slug}.{media_ext}"
            preview_img = out_media if args.kind == "image" else (args.out_dir / f"{idx:02d}_{slug}_frame.webp")
            stats_json = args.out_dir / f"{idx:02d}_{slug}.json"

            cmd = [
                sys.executable, str(Path(__file__).resolve()),
                "--worker",
                "--kind", args.kind,
                "--vae", str(args.vae),
                "--cond-cache", str(cond_cache),
                "--ref-frames", str(ref_frames),
                "--out-dir", str(args.out_dir),
                "--frames", str(args.frames),
                "--seed", str(args.seed),
                "--worker-label", label,
                "--worker-loader", loader,
                "--worker-model", str(path),
                "--worker-out", str(out_media),
                "--worker-preview", str(preview_img),
                "--worker-stats", str(stats_json),
            ]
            if args.comfy_dir is not None:
                cmd.extend(["--comfy-dir", str(args.comfy_dir)])
            if args.clip is not None:
                cmd.extend(["--clip", str(args.clip)])
            if args.audio_vae is not None:
                cmd.extend(["--audio-vae", str(args.audio_vae)])
            if args.prompt is not None:
                cmd.extend(["--prompt", args.prompt])
            if args.width:
                cmd.extend(["--width", str(args.width)])
            if args.height:
                cmd.extend(["--height", str(args.height)])
            if args.steps:
                cmd.extend(["--steps", str(args.steps)])
            if args.sampler is not None:
                cmd.extend(["--sampler", args.sampler])
            if args.cfg > 0:
                cmd.extend(["--cfg", str(args.cfg)])
            if save_ref:
                cmd.append("--worker-save-ref")

            print(f"\n=== [{idx}/{len(jobs)}] Benchmarking: {label} ({path.name}) ===", flush=True)
            try:
                proc = subprocess.run(cmd)
            finally:
                if downloaded_this and args.cleanup_each_model:
                    _cleanup_downloaded_model(path)
            if proc.returncode != 0:
                if args.continue_on_error and not save_ref:
                    print(f"WARNING: Skipping {label!r} (worker exited with code {proc.returncode})", file=sys.stderr, flush=True)
                    continue
                raise RuntimeError(f"Worker failed for {label!r} (exit={proc.returncode})")
            res = json.loads(stats_json.read_text(encoding="utf-8"))
            results.append(res)
    finally:
        if pending_prefetch is not None:
            _, pf_proc, pf_file = pending_prefetch
            if pf_proc.poll() is None:
                pf_proc.terminate()
                try:
                    pf_proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pf_proc.kill()
                    pf_proc.wait()
            pf_file.unlink(missing_ok=True)

    if not results:
        raise RuntimeError("No candidate models completed successfully.")

    summary_json = args.out_dir / "benchmark_results.json"
    summary_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    grid_path = _build_compare_grid(results, args.out_dir, ref_frames)
    report_path = _write_markdown_report(results, args.out_dir, grid_path)

    print("\n" + "=" * 72)
    print(report_path.read_text(encoding="utf-8"))
    print("=" * 72)
    print(f"Saved report: {report_path}")
    print(f"Saved JSON:   {summary_json}")
    if grid_path is not None:
        print(f"Saved grid:   {grid_path}")


if __name__ == "__main__":
    main()
