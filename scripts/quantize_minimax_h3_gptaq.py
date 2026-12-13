#!/usr/bin/env python3
"""Block-wise sequential Asymmetric Block LDLQ (GPTAQ) quantizer for MiniMax-H3 & MiniMax-H3-Image.

Supports BOTH:
  - MiniMax-H3 (Video+Audio 33B DiT) & MiniMax-H3-Image (33B DiT), auto-detected
  - `--format fitq` (`--preset balanced|compact|quality|ultra`) AND `--format int8_convrot`
  - Single merged ComfyUI `.safetensors` (input & output) AND HuggingFace sharded dirs

Minimizes ||X_hat @ W_hat^T - X @ W^T||_F^2 sequentially across all transformer blocks
(both inter-block and intra-block error propagation), preserving FP32 islands and source
safetensors header metadata (including `"config"` / `pdd_steps`).

Recommended cloud workflow (capture samples ONCE, quantize BOTH formats):
  1. Capture blocks.0 calibration trajectories once:
     python scripts/quantize_minimax_h3_gptaq.py \\
       --source /path/to/minimax_h3_bf16.safetensors \\
       --clip /path/to/qwen3vl_32b.safetensors \\
       --save-samples h3_samples.pt --capture-only
  2. Quantize INT8-ConvRot + Asymmetric Block LDLQ:
     python scripts/quantize_minimax_h3_gptaq.py \\
       --source /path/to/minimax_h3_bf16.safetensors \\
       --out /path/to/minimax_h3-int8convrot-gptaq.safetensors \\
       --format int8_convrot --load-samples h3_samples.pt
  3. Quantize FITQ balanced + Asymmetric Block LDLQ:
     python scripts/quantize_minimax_h3_gptaq.py \\
       --source /path/to/minimax_h3_bf16.safetensors \\
       --out /path/to/minimax_h3-fitq-balanced-gptaq.safetensors \\
       --format fitq --preset balanced --beam 64 --load-samples h3_samples.pt
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import gc
import json
import logging
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

FITQ_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if FITQ_DIR not in sys.path:
    sys.path.insert(0, FITQ_DIR)


def _resolve_comfy_dir(explicit: Path | None = None) -> str:
    candidates = []
    if explicit is not None:
        candidates.append(explicit)
    if os.environ.get("COMFY_DIR"):
        candidates.append(Path(os.environ["COMFY_DIR"]))
    fitq_path = Path(FITQ_DIR).resolve()
    # Inside ComfyUI/custom_nodes/ComfyUI-FITQ
    if fitq_path.parent.name == "custom_nodes":
        candidates.append(fitq_path.parent.parent)
    # Sibling ComfyUI/ directory
    candidates.append(fitq_path.parent / "ComfyUI")
    for c in candidates:
        if (c / "comfy").is_dir():
            return str(c)
    return str(candidates[0] if candidates else fitq_path.parent / "ComfyUI")


COMFY_DIR = _resolve_comfy_dir()
if os.path.isdir(COMFY_DIR) and COMFY_DIR not in sys.path:
    sys.path.insert(0, COMFY_DIR)

import torch
import torch.nn.functional as F
from safetensors import safe_open

from fitq_comfy.encoder import FitqQuantizedMatrix, quantize_matrix
from fitq_comfy.ops import fitq_linear
from fitq_comfy.quantizer.convert import _StreamWriter, _json_tensor
from fitq_comfy.quantizer.dit_profiles import PRESETS, count_blocks, detect_architecture
from fitq_comfy.spec import CODE_SPECS
from scripts.quantize_int8_convrot_ldlq import dequantize_int8_convrot, quantize_int8_convrot_matrix
from scripts.quantize_minimax_h3 import _ShardedWriter, _discover_shards, _select_h3_code

_FLOAT_DTYPES = {torch.float32, torch.float16, torch.bfloat16}
_MLP_CHUNK_TOKENS = 8192

CALIB_PROMPTS = [
    (
        "Cinematic wide shot of a silver-haired woman in a dark blue coat standing in a sunlit "
        "European train station, gentle afternoon sunbeams, realistic fabric folds, crisp details, "
        "ambient crowd murmur and distant train bell."
    ),
    (
        "Detailed landscape of a snowy alpine village at golden hour sunset, warm glowing cabin "
        "windows, pine forest swaying in the breeze, dramatic clouds, vivid natural colors."
    ),
    (
        "Close-up portrait of a cheerful artisan painting intricate ceramic pottery in a cozy "
        "sunlit studio, shallow depth of field, soft rim lighting, natural skin texture."
    ),
    (
        "Futuristic neon-lit Tokyo alley in light rain at night, reflections on wet asphalt, "
        "steaming ramen stall, vibrant signage, atmospheric volumetric mist."
    ),
]
# High-motion audio-visual prompts for MiniMax-H3 Video (fl2va / ref2va) GPTAQ calibration so
# temporal attention and motion-velocity channels carry realistic energy instead of static bias.
VIDEO_CALIB_PROMPTS = [
    (
        "Dynamic tracking shot following a golden retriever sprinting fast along a sunlit beach, "
        "splashing through crashing ocean waves with spraying water droplets, brisk camera pan, "
        "crisp sound of surf, splashing water, and excited barking."
    ),
    (
        "Medium shot of an energetic street dancer spinning, leaping, and snapping rapid footwork "
        "in a sunlit urban plaza, billowing jacket and hair swirling in motion, rhythmic sneakers "
        "on pavement, lively hip-hop beat and clapping crowd."
    ),
    (
        "Close-up handheld shot of an expressive young woman walking through a bustling cafe while "
        "speaking enthusiastically to the camera with lively hand gestures and natural head turns, "
        "clear natural voice speaking quickly over soft espresso machine hiss and cafe chatter."
    ),
    (
        "Fast-paced kitchen shot of a chef vigorously tossing vegetables and noodles in a flaming "
        "carbon-steel wok over a roaring gas burner, rising sparks and steam, quick camera push-in, "
        "loud sizzling, metal spatula clangs, and bustling kitchen ambience."
    ),
]
NEG_PROMPT = "worst quality, low quality, blurry, distorted, bad anatomy, watermark, text"


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv).to(x.dtype) * weight.to(dtype=x.dtype)


def _swiglu(x: torch.Tensor) -> torch.Tensor:
    # Matches ComfyUI comfy/ops.py::_swiglu_eager (gate, up = x.chunk(2, dim=-1)) in FP32.
    gate, up = x.chunk(2, dim=-1)
    return (F.silu(gate.float()) * up.float()).to(x.dtype)


def _apply_split_half_rope(x: torch.Tensor, rope_freqs: torch.Tensor) -> torch.Tensor:
    """Apply MiniMax-H3 partial split-half RoPE to [S, heads, head_dim].

    rope_freqs has shape [1, S, 1, rot_dim // 2, 2, 2] where [..., 0, 0] = cos,
    [..., 0, 1] = -sin, [..., 1, 0] = sin, [..., 1, 1] = cos.
    """
    rot_dim = rope_freqs.shape[-3] * 2
    half = rot_dim // 2
    c = rope_freqs[0, :, :, :, 0, 0].float()  # [S, 1, half]
    s = rope_freqs[0, :, :, :, 1, 0].float()  # [S, 1, half]
    x_rot = x[..., :rot_dim].float()
    x0 = x_rot[..., :half]
    x1 = x_rot[..., half:]
    y0 = c * x0 - s * x1
    y1 = s * x0 + c * x1
    rotated = torch.cat((y0, y1), dim=-1).to(x.dtype)
    if rot_dim < x.shape[-1]:
        return torch.cat((rotated, x[..., rot_dim:]), dim=-1)
    return rotated


def _adaln_mod(t_emb: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None,
               *, apply_silu: bool, hidden: int) -> tuple[torch.Tensor, ...]:
    # Run AdaLN modulation in FP32 to match ComfyUI curve-form precision and handle
    # checkpoints where adaln_proj weight/bias mix FP16/BF16/FP32 dtypes.
    x = t_emb.float()
    if apply_silu:
        x = F.silu(x)
    y = F.linear(x, w.float(), None if b is None else b.float())
    y = y.view(y.shape[0] * 3, 6 * hidden)
    return y.chunk(6, dim=-1)


def _mod_row(vecs: torch.Tensor, row: int | torch.Tensor, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    if isinstance(row, torch.Tensor):
        return vecs[row.to(device=device)].to(dtype)
    return vecs[int(row)].to(dtype)


def _mod_scale_shift(h: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor,
                     mod_segments: list[tuple[int, int, int | torch.Tensor]]) -> torch.Tensor:
    out = h.clone()
    dev = out.device
    for a, b, row in mod_segments:
        out[a:b] = out[a:b] * (1.0 + _mod_row(scale, row, out.dtype, dev)) + _mod_row(shift, row, out.dtype, dev)
    return out


def _mod_gate(x: torch.Tensor, gate: torch.Tensor, other: torch.Tensor,
              mod_segments: list[tuple[int, int, int | torch.Tensor]]) -> torch.Tensor:
    out = x.clone()
    dev = out.device
    for a, b, row in mod_segments:
        out[a:b] = out[a:b] + other[a:b] * _mod_row(gate, row, out.dtype, dev)
    return out


def _attention_core(
    qkv: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    rope_freqs: torch.Tensor | None,
    *,
    heads: int,
    head_dim: int,
    qk_eps: float = 1e-5,
) -> torch.Tensor:
    seq = qkv.shape[0]
    inner = heads * head_dim
    q, k, v = qkv.split(inner, dim=-1)
    q = _rms_norm(q.view(seq, heads, head_dim), q_norm_w, eps=qk_eps)
    k = _rms_norm(k.view(seq, heads, head_dim), k_norm_w, eps=qk_eps)
    if rope_freqs is not None:
        q = _apply_split_half_rope(q, rope_freqs)
        k = _apply_split_half_rope(k, rope_freqs)
    v = v.view(seq, heads, head_dim)
    # SDPA expects [B, heads, S, head_dim]
    q_t = q.transpose(0, 1).unsqueeze(0)
    k_t = k.transpose(0, 1).unsqueeze(0)
    v_t = v.transpose(0, 1).unsqueeze(0)
    out = F.scaled_dot_product_attention(q_t, k_t, v_t)
    return out.squeeze(0).transpose(0, 1).reshape(seq, inner)


def _eval_quant_linear(x: torch.Tensor, q_obj, fmt: str, *, group_size: int = 256) -> torch.Tensor:
    if fmt == "fitq":
        qm: FitqQuantizedMatrix = q_obj
        return fitq_linear(
            x,
            qm.streams,
            qm.s_row,
            qm.code,
            qm.unit,
            qm.rot_in,
            qm.rot_out,
            qm.sign_in,
            qm.sign_out,
            out_dtype=x.dtype,
        )
    # INT8-ConvRot quantized weight trajectory (exact inverse-rotated INT8 weight)
    w_deq = q_obj.to(device=x.device, dtype=x.dtype)
    return F.linear(x, w_deq)


def _accum_hc(h_acc: torch.Tensor, c_acc: torch.Tensor,
              x_fp: torch.Tensor, x_q: torch.Tensor, batch_rows: int = 512) -> None:
    """Accumulate H_hat += X_q^T X_q and C += (X_fp - X_q)^T X_q in FP32."""
    k = x_q.shape[-1]
    xf = x_fp.reshape(-1, k)
    xq = x_q.reshape(-1, k)
    if h_acc.is_cuda:
        dev = h_acc.device
        for rf, rq in zip(xf.split(batch_rows), xq.split(batch_rows)):
            rq_f = rq.to(device=dev, dtype=torch.float32)
            diff_f = rf.to(device=dev, dtype=torch.float32) - rq_f
            h_acc.addmm_(rq_f.T, rq_f)
            c_acc.addmm_(diff_f.T, rq_f)
        return
    for rf, rq in zip(xf.split(batch_rows), xq.split(batch_rows)):
        rq_f = rq.to(device="cpu", dtype=torch.float32)
        diff_f = rf.to(device="cpu", dtype=torch.float32) - rq_f
        h_acc.addmm_(rq_f.T, rq_f)
        c_acc.addmm_(diff_f.T, rq_f)


def _alloc_hc(k: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        # Need 2 * K^2 * 4 bytes + 1.2 GiB headroom for block weights/activations
        if 2 * k * k * 4 + (1280 << 20) <= free:
            try:
                return (
                    torch.zeros((k, k), dtype=torch.float32, device=device),
                    torch.zeros((k, k), dtype=torch.float32, device=device),
                )
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
    return (
        torch.zeros((k, k), dtype=torch.float32, device="cpu"),
        torch.zeros((k, k), dtype=torch.float32, device="cpu"),
    )


def _accum_hc_safe(
    h_acc: torch.Tensor,
    c_acc: torch.Tensor,
    x_fp: torch.Tensor,
    x_q: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Transactional OOM-safe accumulation: falls back to CPU without double-counting H."""
    k = x_q.shape[-1]
    xf = x_fp.reshape(-1, k)
    xq = x_q.reshape(-1, k)
    batch_rows = 512
    if h_acc.is_cuda:
        free, _ = torch.cuda.mem_get_info(h_acc.device)
        if free >= (4 << 30):
            batch_rows = 8192
        elif free >= (1 << 30):
            batch_rows = 2048
    for rf, rq in zip(xf.split(batch_rows), xq.split(batch_rows)):
        rq_f = None
        if h_acc.is_cuda:
            prev_tf32 = torch.backends.cuda.matmul.allow_tf32
            try:
                dev = h_acc.device
                rq_f = rq.to(device=dev, dtype=torch.float32)
                # BF16 inputs (7 mantissa bits) are represented bit-exactly in TF32 (10 mantissa bits)
                # with FP32 accumulation, giving ~2x Tensor Core throughput with zero precision loss.
                if rq.dtype == torch.bfloat16:
                    torch.backends.cuda.matmul.allow_tf32 = True
                h_acc.addmm_(rq_f.T, rq_f)
            except torch.cuda.OutOfMemoryError:
                rq_f = None
                h_acc = h_acc.to("cpu")
                c_acc = c_acc.to("cpu")
                torch.cuda.empty_cache()
                rq_c = rq.to(device="cpu", dtype=torch.float32)
                h_acc.addmm_(rq_c.T, rq_c)
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        else:
            rq_c = rq.to(device="cpu", dtype=torch.float32)
            h_acc.addmm_(rq_c.T, rq_c)

        if c_acc.is_cuda:
            try:
                dev = c_acc.device
                if rq_f is None or rq_f.device != dev:
                    rq_f = rq.to(device=dev, dtype=torch.float32)
                diff_f = rf.to(device=dev, dtype=torch.float32) - rq_f
                c_acc.addmm_(diff_f.T, rq_f)
            except torch.cuda.OutOfMemoryError:
                c_acc = c_acc.to("cpu")
                torch.cuda.empty_cache()
                rq_c = rq.to(device="cpu", dtype=torch.float32)
                diff_c = rf.to(device="cpu", dtype=torch.float32) - rq_c
                c_acc.addmm_(diff_c.T, rq_c)
        else:
            rq_c = rq.to(device="cpu", dtype=torch.float32)
            diff_c = rf.to(device="cpu", dtype=torch.float32) - rq_c
            c_acc.addmm_(diff_c.T, rq_c)
        del rq_f
    return h_acc, c_acc


def _detect_key_prefix(keys: list[str]) -> str:
    for k in keys:
        if k.endswith("blocks.0.attn.qkv_proj.weight"):
            return k[: -len("blocks.0.attn.qkv_proj.weight")]
    return ""


def _inspect_h3_checkpoint(source: Path) -> dict:
    shards, weight_map = _discover_shards(source)
    all_keys = sorted(weight_map.keys())
    arch = detect_architecture(all_keys)
    if arch not in ("minimax_h3", "minimax_h3_image"):
        raise ValueError(f"Expected MiniMax-H3 or MiniMax-H3-Image checkpoint, detected {arch!r}")
    prefix = _detect_key_prefix(all_keys)
    num_blocks = count_blocks(all_keys, arch)
    if num_blocks <= 0:
        raise ValueError(f"Could not detect MiniMax-H3 transformer blocks in {source}")

    def _shape(suffix: str) -> tuple[int, ...]:
        full = prefix + suffix
        with safe_open(weight_map[full], framework="pt", device="cpu") as f:
            return tuple(f.get_slice(full).get_shape())

    qkv_shape = _shape("blocks.0.attn.qkv_proj.weight")
    q_norm_shape = _shape("blocks.0.attn.q_norm.weight")
    fc1_shape = _shape("blocks.0.mlp.fc1.weight")
    hidden = qkv_shape[1]
    head_dim = q_norm_shape[0]
    if qkv_shape[0] % (3 * head_dim) != 0:
        raise ValueError(f"Invalid qkv_proj shape {qkv_shape} for head_dim={head_dim}")
    heads = qkv_shape[0] // (3 * head_dim)
    ffn = fc1_shape[0] // 2
    use_adaln_curves = (prefix + "adaln_t_table") in weight_map
    has_gate_compress = (prefix + "blocks.0.attn.to_gate_compress.weight") in weight_map

    src_meta: dict[str, str] = {}
    for sp in shards:
        with safe_open(sp, framework="pt", device="cpu") as f:
            for mk, mv in (f.metadata() or {}).items():
                if mk != "_quantization_metadata" and mk not in src_meta:
                    src_meta[mk] = mv

    return {
        "shards": shards,
        "weight_map": weight_map,
        "all_keys": all_keys,
        "arch": arch,
        "prefix": prefix,
        "num_blocks": num_blocks,
        "hidden": hidden,
        "heads": heads,
        "head_dim": head_dim,
        "ffn": ffn,
        "use_adaln_curves": use_adaln_curves,
        "has_gate_compress": has_gate_compress,
        "src_meta": src_meta,
    }


def _block_forward_fp(
    x: torch.Tensor,
    t_emb: torch.Tensor,
    mod_segments: list[tuple[int, int, int | torch.Tensor]],
    rope_freqs: torch.Tensor | None,
    bw: dict[str, torch.Tensor],
    *,
    hidden: int,
    heads: int,
    head_dim: int,
    apply_silu: bool,
    norm_eps: float = 1e-5,
) -> torch.Tensor:
    """Exact BF16/FP32 block forward matching ComfyUI MiniMaxH3 DiTBlock.forward."""
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = _adaln_mod(
        t_emb, bw["adaln_w"], bw.get("adaln_b"), apply_silu=apply_silu, hidden=hidden,
    )
    h1 = _mod_scale_shift(_rms_norm(x, bw["norm1_w"], eps=norm_eps), shift_msa, scale_msa, mod_segments)
    qkv = F.linear(h1, bw["qkv_w"])
    attn_core = _attention_core(qkv, bw["q_norm_w"], bw["k_norm_w"], rope_freqs,
                                heads=heads, head_dim=head_dim, qk_eps=norm_eps)
    attn_out = F.linear(attn_core, bw["out_w"])
    x_mid = _mod_gate(x, gate_msa, attn_out, mod_segments)

    h2 = _mod_scale_shift(_rms_norm(x_mid, bw["norm2_w"], eps=norm_eps), shift_mlp, scale_mlp, mod_segments)
    if h2.shape[0] <= _MLP_CHUNK_TOKENS:
        mlp_out = F.linear(_swiglu(F.linear(h2, bw["fc1_w"])), bw["fc2_w"])
    else:
        chunks = [F.linear(_swiglu(F.linear(hs, bw["fc1_w"])), bw["fc2_w"]) for hs in h2.tensor_split(2)]
        mlp_out = torch.cat(chunks, dim=0)
    return _mod_gate(x_mid, gate_mlp, mlp_out, mod_segments)


def _find_minimax_clip(models_te: str) -> str:
    if os.path.isdir(models_te):
        entries = sorted(os.listdir(models_te))
        for pattern in ("qwen3vl_32b", "minimax", "p_h3"):
            for fname in entries:
                if fname.endswith(".safetensors") and pattern in fname.lower():
                    return os.path.join(models_te, fname)
    raise FileNotFoundError(
        f"MiniMax-H3 text encoder not found in {models_te}. "
        "Pass --clip /path/to/qwen3vl_32b_text_encoder.safetensors."
    )


def _clone_mod_segments(mod_segments) -> list[tuple[int, int, int | torch.Tensor]]:
    out = []
    for a, b, row in mod_segments:
        if isinstance(row, torch.Tensor):
            out.append((int(a), int(b), row.detach().cpu().clone()))
        else:
            out.append((int(a), int(b), int(row)))
    return out


def capture_blocks0_samples(
    source: Path,
    arch: str,
    *,
    clip_path: str | None = None,
    steps: int = 4,
    num_prompts: int = 2,
    width: int = 512,
    height: int = 512,
    frames: int = 22,
    cfg: float = 1.0,
    sampler: str | None = None,
) -> list[dict]:
    """Run ComfyUI forward passes to capture exact blocks.0 input trajectories."""
    sys.argv = ["main.py"]
    import comfy.options
    comfy.options.enable_args_parsing()
    import comfy.model_management as mm
    import comfy.model_prefetch
    import comfy.sample
    import comfy.sd

    models_te = os.path.join(COMFY_DIR, "models", "text_encoders")
    clip_file = clip_path or _find_minimax_clip(models_te)

    prompt_bank = VIDEO_CALIB_PROMPTS if arch == "minimax_h3" else CALIB_PROMPTS
    used_sampler = sampler or ("res_multistep" if arch == "minimax_h3" else "euler")

    logging.info("Loading MiniMax text encoder: %s", clip_file)
    clip = comfy.sd.load_clip(ckpt_paths=[clip_file], clip_type=comfy.sd.CLIPType.MINIMAX)
    conds = []
    with torch.inference_mode():
        neg = clip.encode_from_tokens_scheduled(clip.tokenize(NEG_PROMPT))
        for p in prompt_bank[:num_prompts]:
            pos = clip.encode_from_tokens_scheduled(clip.tokenize(p))
            conds.append((pos, neg))
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()

    logging.info("Loading %s model for blocks.0 sample capture (sampler=%s, frames=%d): %s", arch, used_sampler, frames, source)
    model = comfy.sd.load_diffusion_model(str(source))
    dm = model.get_model_object("diffusion_model")

    samples: list[dict] = []

    def _pre_hook(_module, args, kwargs):
        # DiTBlock.forward(self, x, t_emb, mod_segments, rope_freqs, ...)
        with comfy.model_prefetch.pause_malloc_graph():
            x = args[0] if len(args) > 0 else kwargs["x"]
            t_emb = args[1] if len(args) > 1 else kwargs["t_emb"]
            mod_segments = args[2] if len(args) > 2 else kwargs["mod_segments"]
            rope_freqs = args[3] if len(args) > 3 else kwargs.get("rope_freqs")
            samples.append({
                "h": x.detach().to(device="cpu", dtype=torch.bfloat16).clone(),
                "t_emb": t_emb.detach().cpu().clone(),
                "mod_segments": _clone_mod_segments(mod_segments),
                "rope_freqs": None if rope_freqs is None else rope_freqs.detach().to(device="cpu", dtype=torch.bfloat16).clone(),
            })

    handle = dm.blocks[0].register_forward_pre_hook(_pre_hook, with_kwargs=True)
    try:
        if arch == "minimax_h3_image":
            latent_img = torch.zeros([1, 24, 1, height // 16, width // 16], device=mm.intermediate_device())
            latent_img = comfy.sample.fix_empty_latent_channels(model, latent_img)
        else:
            from comfy_extras.nodes_minimax_h3 import EmptyMiniMaxH3LatentAV
            latent_img = EmptyMiniMaxH3LatentAV.execute(width, height, frames).result[0]["samples"]

        for i, (pos, neg) in enumerate(conds):
            noise = comfy.sample.prepare_noise(latent_img, 1000 + i, None)
            with torch.inference_mode():
                comfy.sample.sample(
                    model, noise, steps, cfg, used_sampler, "simple",
                    pos, neg, latent_img, denoise=1.0, disable_pbar=True, seed=1000 + i,
                )
    finally:
        handle.remove()
        del model
        mm.unload_all_models()
        mm.soft_empty_cache()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    total_tokens = sum(s["h"].shape[0] for s in samples)
    logging.info("Captured %d blocks.0 calibration samples (%d total tokens)", len(samples), total_tokens)
    return samples


def _validate_samples(
    samples: list[dict],
    *,
    hidden: int,
    head_dim: int,
    meta: dict | None = None,
    expected_arch: str | None = None,
    expected_num_blocks: int | None = None,
    expected_curves: bool | None = None,
) -> None:
    if meta is not None:
        if meta.get("version") != 1:
            raise ValueError(f"Unsupported sample cache version: {meta.get('version')!r}")
        if expected_arch is not None and meta.get("arch") != expected_arch:
            raise ValueError(f"Sample cache arch mismatch: cache={meta.get('arch')!r}, model={expected_arch!r}")
        if meta.get("hidden_dim") != hidden:
            raise ValueError(f"Sample cache hidden_dim mismatch: cache={meta.get('hidden_dim')}, model={hidden}")
        if expected_num_blocks is not None and meta.get("num_blocks") != expected_num_blocks:
            raise ValueError(f"Sample cache num_blocks mismatch: cache={meta.get('num_blocks')}, model={expected_num_blocks}")
        if expected_curves is not None and bool(meta.get("use_adaln_curves")) != bool(expected_curves):
            raise ValueError(
                f"Sample cache use_adaln_curves mismatch: cache={meta.get('use_adaln_curves')}, model={expected_curves}"
            )
    if not isinstance(samples, list) or len(samples) == 0:
        raise ValueError("Calibration samples must be a non-empty list")
    for i, s in enumerate(samples):
        if not isinstance(s, dict):
            raise ValueError(f"Sample {i} must be a dict")
        h = s.get("h")
        t_emb = s.get("t_emb")
        mod_segments = s.get("mod_segments")
        rope = s.get("rope_freqs")
        if not isinstance(h, torch.Tensor) or h.ndim != 2 or h.shape[1] != hidden or not h.is_floating_point():
            raise ValueError(f"Sample {i} invalid 'h' tensor: expected 2D float [S, {hidden}]")
        seq = h.shape[0]
        if seq <= 0 or not torch.isfinite(h).all():
            raise ValueError(f"Sample {i} 'h' must be non-empty and finite")
        if not isinstance(t_emb, torch.Tensor) or t_emb.ndim != 2 or t_emb.shape[0] <= 0 or not t_emb.is_floating_point():
            raise ValueError(f"Sample {i} invalid 't_emb' tensor")
        if not isinstance(mod_segments, list) or len(mod_segments) == 0:
            raise ValueError(f"Sample {i} invalid 'mod_segments'")
        max_row = t_emb.shape[0] * 3
        for seg in mod_segments:
            if not isinstance(seg, (tuple, list)) or len(seg) != 3:
                raise ValueError(f"Sample {i} invalid mod_segment entry {seg!r}")
            a, b, row = seg
            if not (0 <= a < b <= seq):
                raise ValueError(f"Sample {i} mod_segment bounds [{a}, {b}) out of range for seq={seq}")
            if isinstance(row, torch.Tensor):
                if row.ndim != 1 or row.shape[0] != (b - a) or row.dtype != torch.long:
                    raise ValueError(f"Sample {i} invalid per-token mod row tensor")
                if int(row.min()) < 0 or int(row.max()) >= max_row:
                    raise ValueError(f"Sample {i} per-token mod row index out of [0, {max_row})")
            elif not isinstance(row, int) or isinstance(row, bool) or not (0 <= row < max_row):
                raise ValueError(f"Sample {i} mod row index {row!r} out of [0, {max_row})")
        if rope is not None:
            if (
                not isinstance(rope, torch.Tensor)
                or rope.ndim != 6
                or rope.shape[0] != 1
                or rope.shape[1] != seq
                or rope.shape[2] != 1
                or rope.shape[4:] != (2, 2)
                or rope.shape[3] * 2 > head_dim
                or not rope.is_floating_point()
            ):
                raise ValueError(f"Sample {i} invalid 'rope_freqs' shape {getattr(rope, 'shape', None)}")


def _load_samples_file(
    path: Path,
    *,
    hidden: int,
    head_dim: int,
    expected_arch: str,
    expected_num_blocks: int,
    expected_curves: bool,
    allow_legacy: bool = False,
) -> list[dict]:
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(obj, dict) and "meta" in obj and "samples" in obj:
        _validate_samples(
            obj["samples"],
            hidden=hidden,
            head_dim=head_dim,
            meta=obj["meta"],
            expected_arch=expected_arch,
            expected_num_blocks=expected_num_blocks,
            expected_curves=expected_curves,
        )
        return obj["samples"]
    if allow_legacy and isinstance(obj, list):
        logging.warning("Loading legacy unversioned sample list from %s (--allow-legacy-samples)", path)
        _validate_samples(obj, hidden=hidden, head_dim=head_dim)
        return obj
    raise ValueError(
        f"Sample file {path} is missing required v1 metadata envelope. "
        "Re-capture with --save-samples or pass --allow-legacy-samples to load a raw sample list."
    )


def _paths_alias(a: Path, b: Path) -> bool:
    try:
        if a.exists() and b.exists():
            return os.path.samefile(a, b)
    except OSError:
        pass
    return a.resolve() == b.resolve()


@torch.no_grad()
def quantize_minimax_h3_gptaq(
    source: Path,
    destination: Path,
    samples: list[dict],
    *,
    fmt: str = "fitq",
    preset: str = "balanced",
    code: str | None = None,
    rot_in_max: int = 1024,
    rot_out: int = 1,
    beam: int = 32,
    group_size: int = 256,
    protect_edges: bool = True,
    edge_blocks_start: int | None = None,
    edge_blocks_end: int | None = None,
    alpha: float = 1.0,
    damp: float = 0.01,
    gptaq_damp: float = 0.05,
    max_rel_shift: float | None = 0.35,
    sharded: bool = False,
    max_shard_gb: float = 4.5,
    device: str | torch.device | None = None,
) -> dict:
    """Run sequential Asymmetric Block LDLQ (GPTAQ) across all MiniMax-H3 / H3-Image blocks."""
    info = _inspect_h3_checkpoint(source)
    arch = info["arch"]
    prefix = info["prefix"]
    num_blocks = info["num_blocks"]
    hidden = info["hidden"]
    heads = info["heads"]
    head_dim = info["head_dim"]
    apply_silu = not info["use_adaln_curves"]
    weight_map: dict[str, Path] = info["weight_map"]
    all_keys: list[str] = info["all_keys"]

    _validate_samples(samples, hidden=hidden, head_dim=head_dim)
    dev = torch.device(device) if device is not None else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    rot_cap = 1 << (rot_in_max.bit_length() - 1)

    t0 = time.perf_counter()
    meta = dict(info["src_meta"])
    meta.update({
        "quantizer": "comfyui-fitq-gptaq",
        "format": fmt,
        "preset": preset if fmt == "fitq" else "int8_convrot",
        "gptaq_alpha": str(alpha),
        "gptaq_damp": str(gptaq_damp),
    })

    if sharded:
        writer = _ShardedWriter(destination, int(max_shard_gb * (1024 ** 3)), meta)
        single_ctx = None
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        tmp_dir = Path(tempfile.mkdtemp(dir=destination.parent, prefix=".h3-gptaq-"))
        payload = (tmp_dir / "payload").open("w+b")
        writer = _StreamWriter(payload)
        single_ctx = (tmp_dir, payload)

    block_prefix = f"{prefix}blocks."
    block_keys: dict[int, list[str]] = {b: [] for b in range(num_blocks)}
    non_block_keys: list[str] = []
    for k in all_keys:
        if k.startswith(block_prefix):
            rest = k[len(block_prefix):]
            b_str = rest.split(".", 1)[0]
            if b_str.isdigit() and int(b_str) in block_keys:
                block_keys[int(b_str)].append(k)
                continue
        non_block_keys.append(k)

    # Persistent safe_open handles across all source shards avoid ~750 open/mmap/JSON-parse cycles.
    shard_stack = ExitStack()
    shard_handles: dict[Path, object] = {}
    for sp in info["shards"]:
        shard_handles[sp] = shard_stack.enter_context(safe_open(sp, framework="pt", device="cpu"))

    low_vram_gpu = dev.type == "cuda" and torch.cuda.get_device_properties(dev).total_memory < (12 << 30)

    def _maybe_free_vram() -> None:
        if dev.type != "cuda":
            return
        if low_vram_gpu:
            torch.cuda.empty_cache()
            return
        free, _ = torch.cuda.mem_get_info(dev)
        if free < (6 << 30):
            torch.cuda.empty_cache()

    def _load_tensor(k: str) -> torch.Tensor:
        return shard_handles[weight_map[k]].get_tensor(k)

    def _load_block(b_idx: int) -> dict[str, torch.Tensor]:
        return {k: shard_handles[weight_map[k]].get_tensor(k) for k in block_keys[b_idx]}

    def _write_passthrough(k: str, tensor: torch.Tensor) -> None:
        if tensor.dtype in _FLOAT_DTYPES:
            keep = tensor if tensor.dtype == torch.float32 else tensor.to(torch.bfloat16)
            writer.write(k, keep)
        else:
            raw_dtype = shard_handles[weight_map[k]].get_slice(k).get_dtype()
            writer.write(k, tensor, dtype=raw_dtype)

    def _write_quantized(k: str, w_cpu: torch.Tensor, sel: str,
                         h_mat: torch.Tensor, c_mat: torch.Tensor) -> tuple[object, float]:
        layer = k.removesuffix(".weight")
        meta_key = f"{layer}.comfy_quant"
        _, k_in = w_cpu.shape
        if fmt == "fitq":
            qm = quantize_matrix(
                w_cpu,
                sel,
                H=h_mat,
                C=c_mat,
                damp=damp,
                gptaq_alpha=alpha,
                gptaq_damp=gptaq_damp,
                gptaq_max_rel_shift=max_rel_shift,
                rot_in=min(k_in & -k_in, rot_cap),
                rot_out=rot_out,
                beam=beam,
            )
            writer.write(k, qm.streams)
            writer.write(f"{layer}.weight_scale", qm.s_row)
            if qm.sign_in is not None:
                writer.write(f"{layer}.weight_sign_in", qm.sign_in.view(torch.int32))
            if qm.sign_out is not None:
                writer.write(f"{layer}.weight_sign_out", qm.sign_out.view(torch.int32))
            writer.write(meta_key, _json_tensor({
                "format": "fitq",
                "code": qm.code,
                "unit": qm.unit,
                "rot_in": qm.rot_in,
                "rot_out": qm.rot_out,
            }))
            qm_dev = FitqQuantizedMatrix(
                streams=qm.streams.to(dev),
                s_row=qm.s_row.to(dev),
                sign_in=None if qm.sign_in is None else qm.sign_in.to(dev),
                sign_out=None if qm.sign_out is None else qm.sign_out.to(dev),
                code=qm.code,
                unit=qm.unit,
                rot_in=qm.rot_in,
                rot_out=qm.rot_out,
                sqnr_db=qm.sqnr_db,
                rel_err=qm.rel_err,
            )
            sqnr_values.append(float(qm.sqnr_db))
            return qm_dev, qm.sqnr_db
        q_i8, scale, sqnr = quantize_int8_convrot_matrix(
            w_cpu,
            hessian=h_mat,
            C=c_mat,
            group_size=group_size,
            damp=damp,
            gptaq_alpha=alpha,
            gptaq_damp=gptaq_damp,
            gptaq_max_rel_shift=max_rel_shift,
        )
        writer.write(k, q_i8, dtype="I8")
        writer.write(f"{layer}.weight_scale", scale, dtype="F32")
        writer.write(meta_key, _json_tensor({
            "format": "int8_tensorwise",
            "per_row": True,
            "convrot": True,
            "convrot_groupsize": group_size,
        }))
        w_deq = dequantize_int8_convrot(q_i8, scale, group_size=group_size, dtype=torch.bfloat16, device=dev)
        sqnr_values.append(float(sqnr))
        return w_deq, sqnr

    quantized_layers = 0
    sqnr_values: list[float] = []
    last_mean_drift: float | None = None
    try:
        # 1. Copy all non-block tensors (patch embeddings, condition_proj, token_refiner, time_embedder, final_layer, etc.)
        for k in non_block_keys:
            t = _load_tensor(k)
            _write_passthrough(k, t)
            del t

        # Keep paired trajectories on GPU on >=20 GB GPUs when compact (eliminates PCIe ping-pong);
        # <=16 GB GPUs keep trajectories on CPU to preserve Cholesky / LDLQ VRAM headroom.
        traj_bytes = sum(s["h"].numel() * 2 for s in samples) * 2  # BF16 paired FP + Q
        high_vram_gpu = dev.type == "cuda" and torch.cuda.get_device_properties(dev).total_memory >= (20 << 30)
        traj_dev = dev if (high_vram_gpu and traj_bytes <= (2 << 30)) else torch.device("cpu")
        xs_fp = [s["h"].to(device=traj_dev, dtype=torch.bfloat16, copy=True) for s in samples]
        xs_q = [x.clone() for x in xs_fp]

        prefetch_pool = shard_stack.enter_context(ThreadPoolExecutor(max_workers=1))
        next_future = prefetch_pool.submit(_load_block, 0) if num_blocks > 0 else None
        for b in range(num_blocks):
            tb0 = time.perf_counter()
            bp = f"{prefix}blocks.{b}."
            b_tensors = next_future.result() if next_future is not None else _load_block(b)
            next_future = prefetch_pool.submit(_load_block, b + 1) if (b + 1 < num_blocks) else None

            qkv_k = bp + "attn.qkv_proj.weight"
            out_k = bp + "attn.out_proj.weight"
            gate_k = bp + "attn.to_gate_compress.weight"
            fc1_k = bp + "mlp.fc1.weight"
            fc2_k = bp + "mlp.fc2.weight"
            target_keys = [qkv_k, out_k, fc1_k, fc2_k]
            if gate_k in b_tensors:
                target_keys.append(gate_k)

            # Decide which linear weights in this block are quantized
            n_edge_start = 0 if not protect_edges else (edge_blocks_start if edge_blocks_start is not None else (3 if arch == "minimax_h3" else 1))
            n_edge_end = 0 if not protect_edges else (edge_blocks_end if edge_blocks_end is not None else (2 if arch == "minimax_h3" else 1))
            is_protected_edge = (b < n_edge_start) or (b >= num_blocks - n_edge_end)
            sel_map: dict[str, str | None] = {}
            for tk in target_keys:
                if is_protected_edge:
                    sel_map[tk] = None
                    continue
                sh = tuple(b_tensors[tk].shape)
                sel = _select_h3_code(
                    tk, sh, architecture=arch, preset=preset, code=code,
                    num_blocks=num_blocks, protect_edges=False,
                )
                if fmt == "int8_convrot" and sel is not None and sh[1] % group_size != 0:
                    sel = None
                sel_map[tk] = sel

            # Write all non-target (and kept-BF16) tensors in this block immediately
            for k in sorted(b_tensors):
                if k not in sel_map or sel_map[k] is None:
                    _write_passthrough(k, b_tensors[k])

            # Prepare block weights on compute device
            bw = {
                "norm1_w": b_tensors[bp + "norm1.weight"].to(device=dev, dtype=torch.bfloat16),
                "norm2_w": b_tensors[bp + "norm2.weight"].to(device=dev, dtype=torch.bfloat16),
                "q_norm_w": b_tensors[bp + "attn.q_norm.weight"].to(device=dev, dtype=torch.bfloat16),
                "k_norm_w": b_tensors[bp + "attn.k_norm.weight"].to(device=dev, dtype=torch.bfloat16),
                "adaln_w": b_tensors[bp + "adaln_proj.linear.weight"].to(device=dev),
                "adaln_b": (
                    b_tensors[bp + "adaln_proj.linear.bias"].to(device=dev)
                    if (bp + "adaln_proj.linear.bias") in b_tensors else None
                ),
                "qkv_w": b_tensors[qkv_k].to(device=dev, dtype=torch.bfloat16),
                "out_w": b_tensors[out_k].to(device=dev, dtype=torch.bfloat16),
                "fc1_w": b_tensors[fc1_k].to(device=dev, dtype=torch.bfloat16),
                "fc2_w": b_tensors[fc2_k].to(device=dev, dtype=torch.bfloat16),
            }

            if all(sel_map[tk] is None for tk in target_keys):
                # Entire block kept in BF16 (e.g. edge block 0 or N-1): propagate both streams identically
                new_fp, new_q = [], []
                for idx, s in enumerate(samples):
                    t_emb_d = s["t_emb"].to(device=dev)
                    rope_d = None if s["rope_freqs"] is None else s["rope_freqs"].to(device=dev, dtype=torch.bfloat16)
                    xf = xs_fp[idx].to(device=dev, dtype=torch.bfloat16)
                    yf = _block_forward_fp(
                        xf, t_emb_d, s["mod_segments"], rope_d, bw,
                        hidden=hidden, heads=heads, head_dim=head_dim, apply_silu=apply_silu,
                    )
                    new_fp.append(yf.to(traj_dev))
                    if torch.equal(xs_fp[idx], xs_q[idx]):
                        new_q.append(new_fp[-1].clone())
                    else:
                        xq = xs_q[idx].to(device=dev, dtype=torch.bfloat16)
                        yq = _block_forward_fp(
                            xq, t_emb_d, s["mod_segments"], rope_d, bw,
                            hidden=hidden, heads=heads, head_dim=head_dim, apply_silu=apply_silu,
                        )
                        new_q.append(yq.to(traj_dev))
                xs_fp, xs_q = new_fp, new_q
                logging.info("Block %02d/%02d kept BF16 (edge protection) in %.1fs", b, num_blocks - 1, time.perf_counter() - tb0)
                del bw, b_tensors
                _maybe_free_vram()
                continue

            # Precompute AdaLN modulation tensors per sample (kept on CPU if large, moved per sample)
            mods = []
            for s in samples:
                t_emb_d = s["t_emb"].to(device=dev)
                mods.append(_adaln_mod(t_emb_d, bw["adaln_w"], bw["adaln_b"], apply_silu=apply_silu, hidden=hidden))

            # --- Stage 1: Attention qkv_proj (+ optional to_gate_compress sharing identical input h1) ---
            h1_fps, h1_qs = [], []
            H_qkv, C_qkv = _alloc_hc(hidden, dev)
            for idx, s in enumerate(samples):
                shift_msa, scale_msa = mods[idx][0], mods[idx][1]
                xf = xs_fp[idx].to(device=dev, dtype=torch.bfloat16)
                xq = xs_q[idx].to(device=dev, dtype=torch.bfloat16)
                h1_fp = _mod_scale_shift(_rms_norm(xf, bw["norm1_w"]), shift_msa, scale_msa, s["mod_segments"])
                h1_q = _mod_scale_shift(_rms_norm(xq, bw["norm1_w"]), shift_msa, scale_msa, s["mod_segments"])
                H_qkv, C_qkv = _accum_hc_safe(H_qkv, C_qkv, h1_fp, h1_q)
                h1_fps.append(h1_fp.to(traj_dev))
                h1_qs.append(h1_q.to(traj_dev))
                del xf, xq, h1_fp, h1_q

            q_qkv = None
            if sel_map[qkv_k] is not None:
                q_qkv, sqnr_qkv = _write_quantized(qkv_k, b_tensors[qkv_k], sel_map[qkv_k], H_qkv, C_qkv)
                quantized_layers += 1
                logging.info("  [%d] %s %s %.2f dB SQNR (GPTAQ)", quantized_layers, qkv_k[:-7],
                             sel_map[qkv_k] if fmt == "fitq" else "int8_convrot", sqnr_qkv)
            if gate_k in sel_map and sel_map[gate_k] is not None:
                _, sqnr_gate = _write_quantized(gate_k, b_tensors[gate_k], sel_map[gate_k], H_qkv, C_qkv)
                quantized_layers += 1
                logging.info("  [%d] %s %s %.2f dB SQNR (GPTAQ, shared H/C)", quantized_layers, gate_k[:-7],
                             sel_map[gate_k] if fmt == "fitq" else "int8_convrot", sqnr_gate)
            del H_qkv, C_qkv
            _maybe_free_vram()

            # --- Stage 2: Attention core + out_proj ---
            inner = heads * head_dim
            ac_fps, ac_qs = [], []
            H_out, C_out = _alloc_hc(inner, dev)
            for idx, s in enumerate(samples):
                rope_d = None if s["rope_freqs"] is None else s["rope_freqs"].to(device=dev, dtype=torch.bfloat16)
                h1_fp = h1_fps[idx].to(device=dev, dtype=torch.bfloat16)
                h1_q = h1_qs[idx].to(device=dev, dtype=torch.bfloat16)
                qkv_fp = F.linear(h1_fp, bw["qkv_w"])
                qkv_q = F.linear(h1_q, bw["qkv_w"]) if q_qkv is None else _eval_quant_linear(h1_q, q_qkv, fmt, group_size=group_size)
                ac_fp = _attention_core(qkv_fp, bw["q_norm_w"], bw["k_norm_w"], rope_d, heads=heads, head_dim=head_dim)
                ac_q = _attention_core(qkv_q, bw["q_norm_w"], bw["k_norm_w"], rope_d, heads=heads, head_dim=head_dim)
                H_out, C_out = _accum_hc_safe(H_out, C_out, ac_fp, ac_q)
                ac_fps.append(ac_fp.to(traj_dev))
                ac_qs.append(ac_q.to(traj_dev))
                del h1_fp, h1_q, qkv_fp, qkv_q, ac_fp, ac_q
            del h1_fps, h1_qs, q_qkv

            q_out = None
            if sel_map[out_k] is not None:
                q_out, sqnr_out = _write_quantized(out_k, b_tensors[out_k], sel_map[out_k], H_out, C_out)
                quantized_layers += 1
                logging.info("  [%d] %s %s %.2f dB SQNR (GPTAQ)", quantized_layers, out_k[:-7],
                             sel_map[out_k] if fmt == "fitq" else "int8_convrot", sqnr_out)
            del H_out, C_out
            _maybe_free_vram()

            # --- Stage 3: Residual 1 + norm2 + MLP fc1 ---
            xmid_fps, xmid_qs = [], []
            h2_fps, h2_qs = [], []
            H_fc1, C_fc1 = _alloc_hc(hidden, dev)
            for idx, s in enumerate(samples):
                gate_msa, shift_mlp, scale_mlp = mods[idx][2], mods[idx][3], mods[idx][4]
                xf = xs_fp[idx].to(device=dev, dtype=torch.bfloat16)
                xq = xs_q[idx].to(device=dev, dtype=torch.bfloat16)
                ac_fp = ac_fps[idx].to(device=dev, dtype=torch.bfloat16)
                ac_q = ac_qs[idx].to(device=dev, dtype=torch.bfloat16)
                out_fp = F.linear(ac_fp, bw["out_w"])
                out_q = F.linear(ac_q, bw["out_w"]) if q_out is None else _eval_quant_linear(ac_q, q_out, fmt, group_size=group_size)
                xmid_fp = _mod_gate(xf, gate_msa, out_fp, s["mod_segments"])
                xmid_q = _mod_gate(xq, gate_msa, out_q, s["mod_segments"])
                h2_fp = _mod_scale_shift(_rms_norm(xmid_fp, bw["norm2_w"]), shift_mlp, scale_mlp, s["mod_segments"])
                h2_q = _mod_scale_shift(_rms_norm(xmid_q, bw["norm2_w"]), shift_mlp, scale_mlp, s["mod_segments"])
                H_fc1, C_fc1 = _accum_hc_safe(H_fc1, C_fc1, h2_fp, h2_q)
                xmid_fps.append(xmid_fp.to(traj_dev))
                xmid_qs.append(xmid_q.to(traj_dev))
                h2_fps.append(h2_fp.to(traj_dev))
                h2_qs.append(h2_q.to(traj_dev))
                del xf, xq, ac_fp, ac_q, out_fp, out_q, xmid_fp, xmid_q, h2_fp, h2_q
            del ac_fps, ac_qs, q_out

            q_fc1 = None
            if sel_map[fc1_k] is not None:
                q_fc1, sqnr_fc1 = _write_quantized(fc1_k, b_tensors[fc1_k], sel_map[fc1_k], H_fc1, C_fc1)
                quantized_layers += 1
                logging.info("  [%d] %s %s %.2f dB SQNR (GPTAQ)", quantized_layers, fc1_k[:-7],
                             sel_map[fc1_k] if fmt == "fitq" else "int8_convrot", sqnr_fc1)
            del H_fc1, C_fc1
            _maybe_free_vram()

            # --- Stage 4: SwiGLU + MLP fc2 + Residual 2 ---
            ffn_dim = b_tensors[fc2_k].shape[1]
            act_fps, act_qs = [], []
            H_fc2, C_fc2 = _alloc_hc(ffn_dim, dev)
            for idx in range(len(samples)):
                h2_fp = h2_fps[idx].to(device=dev, dtype=torch.bfloat16)
                h2_q = h2_qs[idx].to(device=dev, dtype=torch.bfloat16)
                if h2_fp.shape[0] <= _MLP_CHUNK_TOKENS:
                    act_fp = _swiglu(F.linear(h2_fp, bw["fc1_w"]))
                    fc1_q_out = F.linear(h2_q, bw["fc1_w"]) if q_fc1 is None else _eval_quant_linear(h2_q, q_fc1, fmt, group_size=group_size)
                    act_q = _swiglu(fc1_q_out)
                else:
                    act_fp = torch.cat([_swiglu(F.linear(hs, bw["fc1_w"])) for hs in h2_fp.tensor_split(2)], dim=0)
                    act_q = torch.cat([
                        _swiglu(F.linear(hs, bw["fc1_w"]) if q_fc1 is None else _eval_quant_linear(hs, q_fc1, fmt, group_size=group_size))
                        for hs in h2_q.tensor_split(2)
                    ], dim=0)
                H_fc2, C_fc2 = _accum_hc_safe(H_fc2, C_fc2, act_fp, act_q)
                act_fps.append(act_fp.to(traj_dev))
                act_qs.append(act_q.to(traj_dev))
                del h2_fp, h2_q, act_fp, act_q
                if "fc1_q_out" in locals():
                    del fc1_q_out
            del h2_fps, h2_qs, q_fc1

            q_fc2 = None
            if sel_map[fc2_k] is not None:
                q_fc2, sqnr_fc2 = _write_quantized(fc2_k, b_tensors[fc2_k], sel_map[fc2_k], H_fc2, C_fc2)
                quantized_layers += 1
                logging.info("  [%d] %s %s %.2f dB SQNR (GPTAQ)", quantized_layers, fc2_k[:-7],
                             sel_map[fc2_k] if fmt == "fitq" else "int8_convrot", sqnr_fc2)
            del H_fc2, C_fc2
            _maybe_free_vram()

            # Propagate trajectories to next block
            new_fp, new_q = [], []
            rel_drifts = []
            for idx, s in enumerate(samples):
                gate_mlp = mods[idx][5]
                xm_fp = xmid_fps[idx].to(device=dev, dtype=torch.bfloat16)
                xm_q = xmid_qs[idx].to(device=dev, dtype=torch.bfloat16)
                af = act_fps[idx].to(device=dev, dtype=torch.bfloat16)
                aq = act_qs[idx].to(device=dev, dtype=torch.bfloat16)
                mlp_fp = F.linear(af, bw["fc2_w"])
                mlp_q = F.linear(aq, bw["fc2_w"]) if q_fc2 is None else _eval_quant_linear(aq, q_fc2, fmt, group_size=group_size)
                yf = _mod_gate(xm_fp, gate_mlp, mlp_fp, s["mod_segments"])
                yq = _mod_gate(xm_q, gate_mlp, mlp_q, s["mod_segments"])
                drift = float((yf.float() - yq.float()).norm() / yf.float().norm().clamp_min(1e-12))
                rel_drifts.append(drift)
                new_fp.append(yf.to(traj_dev))
                new_q.append(yq.to(traj_dev))
                del xm_fp, xm_q, af, aq, mlp_fp, mlp_q, yf, yq
            xs_fp, xs_q = new_fp, new_q
            mean_drift = sum(rel_drifts) / max(1, len(rel_drifts))
            last_mean_drift = mean_drift
            logging.info(
                "Block %02d/%02d done in %.1fs | mean trajectory rel-L2 drift=%.4f",
                b, num_blocks - 1, time.perf_counter() - tb0, mean_drift,
            )
            del xmid_fps, xmid_qs, act_fps, act_qs, q_fc2, mods, bw, b_tensors
            if low_vram_gpu:
                gc.collect()
            _maybe_free_vram()

        if sharded:
            total_bytes = writer.finish()
            src_root = source / "transformer" if (source / "transformer").is_dir() else source
            cfg_file = src_root / "config.json"
            if cfg_file.is_file():
                shutil.copy2(cfg_file, destination / "config.json")
        else:
            tmp_dir, payload = single_ctx
            out_tmp = tmp_dir / "checkpoint.safetensors"
            writer.finish(out_tmp, meta)
            payload.close()
            os.replace(out_tmp, destination)
            total_bytes = destination.stat().st_size
            shutil.rmtree(tmp_dir, ignore_errors=True)
    except Exception:
        if sharded:
            writer.abort()
        elif single_ctx is not None:
            single_ctx[1].close()
            shutil.rmtree(single_ctx[0], ignore_errors=True)
        raise
    finally:
        shard_stack.close()

    elapsed = time.perf_counter() - t0
    mean_sqnr = sum(sqnr_values) / max(1, len(sqnr_values))
    source_bytes = sum(sp.stat().st_size for sp in info["shards"])
    logging.info(
        "DONE (%s %s GPTAQ alpha=%.2f): %d quantized layers | mean SQNR=%.2f dB -> %s (%.2f GiB, %.1fs)",
        arch, fmt, alpha, quantized_layers, mean_sqnr, destination, total_bytes / 2**30, elapsed,
    )
    return {
        "arch": arch,
        "format": fmt,
        "preset": preset if fmt == "fitq" else None,
        "beam": beam if fmt == "fitq" else None,
        "alpha": alpha,
        "damp": damp,
        "gptaq_damp": gptaq_damp,
        "max_rel_shift": max_rel_shift,
        "protect_edges": protect_edges,
        "quantized_layers": quantized_layers,
        "mean_sqnr_db": round(mean_sqnr, 2),
        "final_mean_drift": None if last_mean_drift is None else round(last_mean_drift, 4),
        "source_gib": round(source_bytes / 2**30, 3),
        "total_gib": round(total_bytes / 2**30, 3),
        "elapsed_s": round(elapsed, 1),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(
        description="Sequential Asymmetric Block LDLQ (GPTAQ) quantizer for MiniMax-H3 & MiniMax-H3-Image."
    )
    ap.add_argument("--source", type=Path, required=True,
                    help="Merged ComfyUI .safetensors checkpoint or HF model/transformer directory")
    ap.add_argument("--out", type=Path, default=None,
                    help="Output .safetensors file (or directory if --sharded). Optional with --capture-only.")
    ap.add_argument("--format", choices=["fitq", "int8_convrot"], default="fitq")
    ap.add_argument("--preset", choices=PRESETS, default="balanced")
    ap.add_argument("--code", choices=sorted(CODE_SPECS), default=None)
    ap.add_argument("--beam", type=int, default=32, help="FITQ trellis beam width (32=fast, 64=best on cloud GPU)")
    ap.add_argument("--rot-in-max", type=int, default=1024)
    ap.add_argument("--rot-out", type=int, default=1)
    ap.add_argument("--group-size", type=int, default=256, help="ConvRot group size for int8_convrot")
    ap.add_argument("--no-protect-edges", action="store_true", help="Also quantize first & last transformer blocks")
    ap.add_argument("--edge-blocks-start", type=int, default=None,
                    help="Number of initial transformer blocks kept BF16 (default: 3 for video, 1 for image)")
    ap.add_argument("--edge-blocks-end", type=int, default=None,
                    help="Number of final transformer blocks kept BF16 (default: 2 for video, 1 for image)")
    ap.add_argument("--alpha", type=float, default=1.0, help="Asymmetric GPTAQ shift strength in [0, 1]")
    ap.add_argument("--damp", type=float, default=0.01, help="LDLQ Hessian relative damping")
    ap.add_argument("--gptaq-damp", type=float, default=0.05, help="Asymmetric shift relative damping")
    ap.add_argument("--max-rel-shift", type=float, default=0.35, help="Per-row L2 cap on ||delta_W||/||W|| (<=0 disables)")
    ap.add_argument("--sharded", action="store_true", help="Write HF sharded directory instead of single .safetensors")
    ap.add_argument("--max-shard-gb", type=float, default=4.5)
    ap.add_argument("--comfy-dir", type=Path, default=None,
                    help="Path to ComfyUI root directory (auto-detected if inside custom_nodes/ or sibling)")
    ap.add_argument("--clip", type=Path, default=None, help="MiniMax Qwen3VL-32B text encoder path for sample capture")
    ap.add_argument("--steps", type=int, default=None, help="Sampling steps per prompt during capture (default: 8 video, 4 image)")
    ap.add_argument("--prompts", type=int, default=4, help="Number of calibration prompts (1..4)")
    ap.add_argument("--width", type=int, default=512, help="Calibration width")
    ap.add_argument("--height", type=int, default=320, help="Calibration height")
    ap.add_argument("--frames", type=int, default=124, help="Calibration video frames for MiniMax-H3 Video (17k+5 grid; 124 = 5.1s)")
    ap.add_argument("--sampler", default=None, help="Sampler for capture (default: res_multistep for video, euler for image)")
    ap.add_argument("--cfg", type=float, default=1.0, help="Calibration CFG scale")
    ap.add_argument("--save-samples", type=Path, default=None, help="Save captured blocks.0 samples (v1 envelope)")
    ap.add_argument("--load-samples", type=Path, default=None, help="Load cached blocks.0 samples (skips capture)")
    ap.add_argument("--allow-legacy-samples", action="store_true", help="Allow loading raw unversioned sample list")
    ap.add_argument("--capture-only", action="store_true", help="Only capture and save samples, then exit")
    ap.add_argument("--stats-json", type=Path, default=None, help="Optional JSON path to write conversion summary stats")
    args = ap.parse_args()

    if args.capture_only:
        if args.save_samples is None:
            ap.error("--capture-only requires --save-samples")
    elif args.out is None:
        ap.error("--out is required unless --capture-only is set")

    if args.prompts < 1 or args.prompts > len(CALIB_PROMPTS):
        ap.error(f"--prompts must be between 1 and {len(CALIB_PROMPTS)}")

    # Guard against path aliasing across all input/output paths
    read_paths = [("source", args.source)]
    if args.clip is not None:
        read_paths.append(("clip", args.clip))
    if args.load_samples is not None:
        read_paths.append(("load_samples", args.load_samples))
    write_paths = []
    if args.out is not None:
        write_paths.append(("out", args.out))
    if args.save_samples is not None:
        write_paths.append(("save_samples", args.save_samples))
    for wn, wp in write_paths:
        for rn, rp in read_paths:
            if _paths_alias(wp, rp):
                ap.error(f"--{wn.replace('_', '-')} must not alias --{rn.replace('_', '-')} ({wp})")
    for i, (wn1, wp1) in enumerate(write_paths):
        for wn2, wp2 in write_paths[i + 1:]:
            if _paths_alias(wp1, wp2):
                ap.error(f"--{wn1.replace('_', '-')} must not alias --{wn2.replace('_', '-')} ({wp1})")

    if args.comfy_dir is not None:
        global COMFY_DIR
        COMFY_DIR = _resolve_comfy_dir(args.comfy_dir)
        if os.path.isdir(COMFY_DIR) and COMFY_DIR not in sys.path:
            sys.path.insert(0, COMFY_DIR)

    info = _inspect_h3_checkpoint(args.source)
    logging.info(
        "Model: %s (%d blocks, hidden=%d, heads=%d, head_dim=%d, ffn=%d, curves=%s, gate_compress=%s)",
        info["arch"], info["num_blocks"], info["hidden"], info["heads"], info["head_dim"],
        info["ffn"], info["use_adaln_curves"], info["has_gate_compress"],
    )

    if args.load_samples is not None:
        samples = _load_samples_file(
            args.load_samples,
            hidden=info["hidden"],
            head_dim=info["head_dim"],
            expected_arch=info["arch"],
            expected_num_blocks=info["num_blocks"],
            expected_curves=info["use_adaln_curves"],
            allow_legacy=args.allow_legacy_samples,
        )
        logging.info("Loaded %d cached samples from %s", len(samples), args.load_samples)
    else:
        eff_steps = args.steps if args.steps is not None else (8 if info["arch"] == "minimax_h3" else 4)
        samples = capture_blocks0_samples(
            args.source,
            info["arch"],
            clip_path=str(args.clip) if args.clip is not None else None,
            steps=eff_steps,
            num_prompts=args.prompts,
            width=args.width,
            height=args.height,
            frames=args.frames,
            cfg=args.cfg,
            sampler=args.sampler,
        )
        if args.save_samples is not None:
            args.save_samples.parent.mkdir(parents=True, exist_ok=True)
            envelope = {
                "meta": {
                    "version": 1,
                    "arch": info["arch"],
                    "source_name": args.source.name,
                    "hidden_dim": info["hidden"],
                    "num_blocks": info["num_blocks"],
                    "use_adaln_curves": info["use_adaln_curves"],
                },
                "samples": samples,
            }
            tmp_s = args.save_samples.parent / f".{args.save_samples.name}.tmp"
            torch.save(envelope, tmp_s)
            os.replace(tmp_s, args.save_samples)
            logging.info("Saved %d samples (v1 envelope) to %s", len(samples), args.save_samples)

    if args.capture_only:
        return

    max_rel = None if args.max_rel_shift is not None and args.max_rel_shift <= 0 else args.max_rel_shift
    res = quantize_minimax_h3_gptaq(
        args.source,
        args.out,
        samples,
        fmt=args.format,
        preset=args.preset,
        code=args.code,
        rot_in_max=args.rot_in_max,
        rot_out=args.rot_out,
        beam=args.beam,
        group_size=args.group_size,
        protect_edges=not args.no_protect_edges,
        edge_blocks_start=args.edge_blocks_start,
        edge_blocks_end=args.edge_blocks_end,
        alpha=args.alpha,
        damp=args.damp,
        gptaq_damp=args.gptaq_damp,
        max_rel_shift=max_rel,
        sharded=args.sharded,
        max_shard_gb=args.max_shard_gb,
    )
    if args.stats_json is not None:
        args.stats_json.parent.mkdir(parents=True, exist_ok=True)
        args.stats_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
