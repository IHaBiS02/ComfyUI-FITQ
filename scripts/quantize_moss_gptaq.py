#!/usr/bin/env python3
"""Block-wise sequential Asymmetric Block LDLQ (GPTAQ) quantizer for MOSS-Image DiT.

Minimizes ||X_hat @ W_hat^T - X @ W^T||_F^2 across all 42 MOSS-Image transformer blocks
sequentially (both inter-block and intra-block error propagation) using FITQ CUDA inference
for earlier quantized projections' trajectories X_hat. H and C are accumulated in the BF16
pre-FWHT/INT8 activation basis (with FP32 SiTU matching the CUDA epilogue), which is a
quantized-weight trajectory approximation suitable for 4 GB VRAM GPUs via CPU fallback on
large K=8192 accumulators and Cholesky solves.
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import os
from pathlib import Path
import sys
import tempfile
import time

FITQ_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT_DIR = os.path.dirname(FITQ_DIR)
COMFY_DIR = os.path.join(ROOT_DIR, "ComfyUI")
sys.path.insert(0, COMFY_DIR)
sys.path.insert(0, FITQ_DIR)

import torch
import torch.nn.functional as F
from safetensors import safe_open

from fitq_comfy.encoder import FitqQuantizedMatrix, quantize_matrix
from fitq_comfy.ops import fitq_linear
from fitq_comfy.quantizer.convert import _StreamWriter, _json_tensor
from fitq_comfy.quantizer.dit_profiles import PRESETS, count_blocks, detect_architecture, select_code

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


def _situ(hidden: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    # Evaluate SiTU in FP32 to match the fused CUDA fwht_quant_i8 activation kernel.
    hf = hidden.float()
    gf = gate.float()
    out = (4.0 * torch.tanh(gf / 4.0) * torch.sigmoid(gf)) * (25.0 * torch.tanh(hf / 25.0))
    return out.to(hidden.dtype)


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv).to(x.dtype) * weight


def _modulate(x: torch.Tensor, norm_w: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return _rms_norm(x, norm_w) * (1.0 + scale) + shift


def _rope_split_half(x: torch.Tensor, pe: torch.Tensor) -> torch.Tensor:
    half_a, half_b = x.to(dtype=pe.dtype).chunk(2, dim=-1)
    out_a = pe[..., 0, 0] * half_a + pe[..., 0, 1] * half_b
    out_b = pe[..., 1, 0] * half_a + pe[..., 1, 1] * half_b
    return torch.cat((out_a, out_b), dim=-1).to(dtype=x.dtype)


def _attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
               q_norm_w: torch.Tensor, k_norm_w: torch.Tensor,
               pe: torch.Tensor, heads: int, mask: torch.Tensor | None) -> torch.Tensor:
    b, seq, _ = q.shape
    q = _rope_split_half(_rms_norm(q.view(b, seq, heads, -1), q_norm_w), pe).transpose(1, 2)
    k = _rope_split_half(_rms_norm(k.view(b, seq, heads, -1), k_norm_w), pe).transpose(1, 2)
    v = v.view(b, seq, heads, -1).transpose(1, 2)
    attn_mask = None if mask is None else mask.to(dtype=q.dtype)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
    return out.transpose(1, 2).reshape(b, seq, -1)


def _fitq_call(x: torch.Tensor, qm: FitqQuantizedMatrix, *, input_act: str | None = None) -> torch.Tensor:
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
        input_act=input_act,
    )


def _accum_hc(h_acc: torch.Tensor, c_acc: torch.Tensor,
              x_fp: torch.Tensor, x_q: torch.Tensor, batch_rows: int = 512) -> None:
    """Accumulate H_hat += X_q^T X_q and C += (X_fp - X_q)^T X_q in FP32.

    Transactional under OOM: commits H and C independently so a CUDA OOM during C
    accumulation falls back ONLY C to CPU and never double-counts H.
    """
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

    h_done = False
    c_done = False
    gpu = x_q.device if x_q.is_cuda else (torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else None)
    if gpu is not None and gpu.type == "cuda":
        free, _ = torch.cuda.mem_get_info(gpu)
        if k * k * 4 + (384 << 20) <= free:
            tmp = None
            try:
                tmp = torch.zeros((k, k), dtype=torch.float32, device=gpu)
                for rq in xq.split(batch_rows):
                    rq_f = rq.to(device=gpu, dtype=torch.float32)
                    tmp.addmm_(rq_f.T, rq_f)
                h_acc.add_(tmp.cpu())
                h_done = True
                tmp.zero_()
                for rf, rq in zip(xf.split(batch_rows), xq.split(batch_rows)):
                    rq_f = rq.to(device=gpu, dtype=torch.float32)
                    diff_f = rf.to(device=gpu, dtype=torch.float32) - rq_f
                    tmp.addmm_(diff_f.T, rq_f)
                c_acc.add_(tmp.cpu())
                c_done = True
            except torch.cuda.OutOfMemoryError:
                pass
            finally:
                del tmp
                if not (h_done and c_done):
                    torch.cuda.empty_cache()

    if h_done and c_done:
        return
    for rf, rq in zip(xf.split(batch_rows), xq.split(batch_rows)):
        rq_f = rq.to(device="cpu", dtype=torch.float32)
        if not h_done:
            h_acc.addmm_(rq_f.T, rq_f)
        if not c_done:
            diff_f = rf.to(device="cpu", dtype=torch.float32) - rq_f
            c_acc.addmm_(diff_f.T, rq_f)


def _alloc_hc(k: int, gpu: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    free, _ = torch.cuda.mem_get_info(gpu)
    # Two [K, K] FP32 accumulators + generous headroom for co-resident workloads on 4GB VRAM.
    if (2 * k * k * 4 + (768 << 20)) <= free:
        try:
            return (
                torch.zeros((k, k), dtype=torch.float32, device=gpu),
                torch.zeros((k, k), dtype=torch.float32, device=gpu),
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
    return (
        torch.zeros((k, k), dtype=torch.float32, device="cpu"),
        torch.zeros((k, k), dtype=torch.float32, device="cpu"),
    )


def _capture_entry_samples(model_path: str, clip_path: str, *,
                           prompts: int, steps: int, width: int, height: int, cfg: float) -> list[dict]:
    """Run one calibration trajectory and capture exact inputs entering layers[0]."""
    sys.argv = ["main.py", "--use-ck-attention", "--lowvram"]
    import comfy.options
    comfy.options.enable_args_parsing()
    import comfy.model_management as mm
    import comfy.sample
    import comfy.sd

    clip = comfy.sd.load_clip(ckpt_paths=[clip_path], clip_type=comfy.sd.CLIPType.MOSS_IMAGE)
    conds = []
    with torch.inference_mode():
        neg = clip.encode_from_tokens_scheduled(clip.tokenize(NEG_PROMPT))
        for p in CALIB_PROMPTS[:prompts]:
            pos = clip.encode_from_tokens_scheduled(clip.tokenize(p))
            conds.append((pos, neg))
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()

    model = comfy.sd.load_diffusion_model(model_path)
    dm = model.get_model_object("diffusion_model")

    samples: list[dict] = []

    @torch.no_grad()
    def pre_hook(_mod, args, kwargs):
        x = args[0] if len(args) > 0 else kwargs["x"]
        mod = args[1] if len(args) > 1 else kwargs["mod"]
        pe = args[2] if len(args) > 2 else kwargs["pe"]
        mask = args[7] if len(args) > 7 else kwargs.get("mask", None)
        samples.append({
            "x_fp": x.detach().to(device="cpu", dtype=torch.bfloat16, copy=True),
            "x_q": x.detach().to(device="cpu", dtype=torch.bfloat16, copy=True),
            "mod": tuple(m.detach().to(device="cpu", dtype=torch.bfloat16, copy=True) for m in mod),
            "pe": pe.detach().to(device="cpu", copy=True),
            "mask": None if mask is None else mask.detach().to(device="cpu", copy=True),
        })

    handle = dm.layers[0].register_forward_pre_hook(pre_hook, with_kwargs=True)
    try:
        latent = torch.zeros([1, 128, height // 16, width // 16], device=mm.intermediate_device())
        latent = comfy.sample.fix_empty_latent_channels(model, latent)
        for i, (pos, neg) in enumerate(conds):
            noise = comfy.sample.prepare_noise(latent, 1000 + i, None)
            comfy.sample.sample(
                model, noise, steps, cfg, "er_sde", "simple",
                pos, neg, latent, denoise=1.0, disable_pbar=True, seed=1000 + i,
            )
    finally:
        handle.remove()

    del model, dm
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    torch.cuda.empty_cache()
    return samples


@torch.no_grad()
def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser(description="Sequential Asymmetric Block LDLQ (GPTAQ) for MOSS-Image")
    ap.add_argument("--source", required=True, help="Source BF16 MOSS-Image safetensors checkpoint")
    ap.add_argument("--out", required=True, help="Destination FITQ safetensors checkpoint")
    ap.add_argument("--calib-model", default=None,
                    help="Optional faster model (e.g. BF16 or INT8) used only to generate latent trajectory for layers[0] capture (defaults to --source)")
    ap.add_argument("--clip", default=os.path.join(COMFY_DIR, "models/text_encoders/qwen3.5_9b_w4a8_gptq.safetensors"))
    ap.add_argument("--preset", choices=PRESETS, default="balanced")
    ap.add_argument("--alpha", type=float, default=0.5, help="GPTAQ asymmetric shift strength (0.0 = symmetric sequential LDLQ, 1.0 = full GPTAQ)")
    ap.add_argument("--damp", type=float, default=0.01, help="LDLQ Hessian relative damping")
    ap.add_argument("--gptaq-damp", type=float, default=0.05, help="Asymmetric shift (C H^-1) relative damping")
    ap.add_argument("--max-rel-shift", type=float, default=0.35, help="Per-row ||delta_W|| / ||W|| cap (<=0 disables)")
    ap.add_argument("--rot-in-max", type=int, default=1024)
    ap.add_argument("--beam", type=int, default=None)
    ap.add_argument("--prompts", type=int, default=2)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--width", type=int, default=768)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--cfg", type=float, default=2.5)
    ap.add_argument("--max-blocks", type=int, default=0, help="If >0, stop after N blocks (diagnostic mode, does not write output)")
    ap.add_argument("--save-samples", default=None, help="Optional .pt cache path to save captured layers[0] samples")
    ap.add_argument("--load-samples", default=None, help="Optional .pt cache path to load previously captured layers[0] samples")
    ap.add_argument("--allow-legacy-samples", action="store_true",
                    help="Allow loading metadata-free legacy list sample caches (still validates tensor shapes)")
    args = ap.parse_args()

    def _paths_alias(a: Path, b: Path) -> bool:
        if a.resolve() == b.resolve():
            return True
        if a.exists() and b.exists():
            try:
                return a.samefile(b)
            except OSError:
                return False
        return False

    source = Path(args.source)
    dest = Path(args.out)
    if args.max_blocks < 0:
        raise ValueError(f"--max-blocks must be >= 0, got {args.max_blocks}")
    if args.prompts < 1 or args.steps < 1 or args.width < 16 or args.height < 16:
        raise ValueError("--prompts, --steps, --width, and --height must be positive")
    if args.rot_in_max < 1:
        raise ValueError(f"--rot-in-max must be >= 1, got {args.rot_in_max}")
    if not (0.0 <= args.alpha <= 1.0):
        raise ValueError(f"--alpha must be in [0, 1], got {args.alpha}")

    read_inputs: list[tuple[str, Path]] = [("--source", source)]
    if args.calib_model:
        read_inputs.append(("--calib-model", Path(args.calib_model)))
    if args.clip:
        read_inputs.append(("--clip", Path(args.clip)))
    if args.load_samples:
        read_inputs.append(("--load-samples", Path(args.load_samples)))
    write_targets: list[tuple[str, Path]] = [("--out", dest)]
    if args.save_samples:
        write_targets.append(("--save-samples", Path(args.save_samples)))
    for w_flag, w_path in write_targets:
        for r_flag, r_path in read_inputs:
            if _paths_alias(w_path, r_path):
                raise ValueError(f"{w_flag} ({w_path}) must not alias {r_flag} ({r_path})")
    if args.save_samples and _paths_alias(dest, Path(args.save_samples)):
        raise ValueError("--out and --save-samples must not alias each other")

    # Validate checkpoint architecture & layout BEFORE expensive calibration.
    with safe_open(source, framework="pt", device="cpu") as ckpt_check:
        check_keys = set(ckpt_check.keys())
        arch = detect_architecture(check_keys)
        if arch != "moss":
            raise ValueError(f"Expected MOSS-Image checkpoint, detected {arch!r}")
        num_blocks = count_blocks(check_keys, arch)
        if num_blocks < 1 or "layers.0.proj.qkv.weight" not in check_keys or "layers.0.proj.o.weight" not in check_keys:
            raise ValueError("Unsupported MOSS checkpoint layout (expected unprefixed layers.<i>.proj.{qkv,o}.weight)")
        qkv0_shape = tuple(ckpt_check.get_slice("layers.0.proj.qkv.weight").get_shape())
        o0_shape = tuple(ckpt_check.get_slice("layers.0.proj.o.weight").get_shape())
        hidden_dim = o0_shape[1]
        if qkv0_shape != (3 * hidden_dim, hidden_dim) or hidden_dim % 128 != 0:
            raise ValueError(f"Unsupported MOSS QKV/O shapes: qkv={qkv0_shape}, o={o0_shape}")
        heads = hidden_dim // 128

    t0 = time.perf_counter()
    if args.load_samples and os.path.isfile(args.load_samples):
        logging.info("Loading cached layers[0] samples from %s...", args.load_samples)
        loaded = torch.load(args.load_samples, map_location="cpu", weights_only=True)
        if isinstance(loaded, dict) and "samples" in loaded:
            meta_env = loaded.get("meta")
            if not isinstance(meta_env, dict):
                raise ValueError("Sample cache envelope missing metadata dict")
            if meta_env.get("version") != 1:
                raise ValueError(f"Unsupported sample cache version: {meta_env.get('version')!r} (expected 1)")
            if meta_env.get("source_name") != source.name:
                raise ValueError(
                    f"Sample cache source_name={meta_env.get('source_name')!r} != checkpoint {source.name!r}"
                )
            if meta_env.get("hidden_dim") != hidden_dim:
                raise ValueError(f"Sample cache hidden_dim={meta_env.get('hidden_dim')} != model hidden_dim={hidden_dim}")
            if meta_env.get("num_blocks") != num_blocks:
                raise ValueError(f"Sample cache num_blocks={meta_env.get('num_blocks')} != model num_blocks={num_blocks}")
            samples = loaded["samples"]
        elif args.allow_legacy_samples and isinstance(loaded, list):
            logging.warning("Loading legacy metadata-free sample cache (--allow-legacy-samples)")
            samples = loaded
        else:
            raise ValueError(
                "Sample cache must be a versioned metadata envelope dict (pass --allow-legacy-samples for legacy list caches)"
            )
    else:
        calib_path = args.calib_model or str(source)
        logging.info("Capturing layers[0] entry samples from %s (%d prompts x %d steps @ %dx%d)...",
                     Path(calib_path).name, args.prompts, args.steps, args.width, args.height)
        samples = _capture_entry_samples(
            calib_path, args.clip,
            prompts=args.prompts, steps=args.steps, width=args.width, height=args.height, cfg=args.cfg,
        )
        if args.save_samples:
            Path(args.save_samples).parent.mkdir(parents=True, exist_ok=True)
            envelope = {
                "meta": {
                    "version": 1,
                    "source_name": source.name,
                    "hidden_dim": hidden_dim,
                    "num_blocks": num_blocks,
                },
                "samples": samples,
            }
            torch.save(envelope, args.save_samples)
            logging.info("Saved captured samples to %s", args.save_samples)
    if not isinstance(samples, list) or not samples:
        raise ValueError("GPTAQ requires non-empty calibration samples")
    total_tokens = 0
    head_dim = hidden_dim // heads
    for idx_s, s in enumerate(samples):
        if not isinstance(s, dict) or not {"x_fp", "x_q", "mod", "pe", "mask"}.issubset(s):
            raise ValueError(f"Invalid calibration sample at index {idx_s} (missing required keys)")
        if not isinstance(s["x_fp"], torch.Tensor) or not isinstance(s["x_q"], torch.Tensor):
            raise ValueError(f"Calibration sample {idx_s} x_fp and x_q must be tensors")
        if s["x_fp"].ndim != 3 or s["x_fp"].shape != s["x_q"].shape or s["x_fp"].shape[-1] != hidden_dim:
            raise ValueError(
                f"Calibration sample {idx_s} shape {tuple(s['x_fp'].shape)} incompatible with hidden_dim={hidden_dim}"
            )
        bsz, seq_len, _ = s["x_fp"].shape
        if not isinstance(s["mod"], (tuple, list)) or len(s["mod"]) < 6:
            raise ValueError(f"Calibration sample {idx_s} has invalid mod tuple (expected >=6 tensors)")
        for mi, m in enumerate(s["mod"][:6]):
            if not isinstance(m, torch.Tensor) or m.ndim != 3 or m.shape[-1] != hidden_dim or m.shape[0] not in (1, bsz) or m.shape[1] not in (1, seq_len):
                raise ValueError(f"Calibration sample {idx_s} mod[{mi}] has incompatible shape/type")
        pe = s["pe"]
        if (
            not isinstance(pe, torch.Tensor)
            or pe.ndim != 6
            or pe.shape[0] not in (1, bsz)
            or pe.shape[1] != seq_len
            or pe.shape[2] not in (1, heads)
            or pe.shape[3] != head_dim // 2
            or tuple(pe.shape[4:]) != (2, 2)
        ):
            raise ValueError(f"Calibration sample {idx_s} pe has incompatible shape/type")
        mask = s["mask"]
        if mask is not None:
            if not isinstance(mask, torch.Tensor) or mask.ndim not in (2, 3, 4):
                raise ValueError(f"Calibration sample {idx_s} mask has incompatible shape/type")
            try:
                bcast = torch.broadcast_shapes(tuple(mask.shape), (bsz, heads, seq_len, seq_len))
            except RuntimeError as exc:
                raise ValueError(f"Calibration sample {idx_s} mask shape {tuple(mask.shape)} not broadcastable to {(bsz, heads, seq_len, seq_len)}") from exc
            if bcast != (bsz, heads, seq_len, seq_len):
                raise ValueError(f"Calibration sample {idx_s} mask shape {tuple(mask.shape)} exceeds attention shape {(bsz, heads, seq_len, seq_len)}")
        total_tokens += bsz * seq_len
    if total_tokens <= 0:
        raise ValueError("GPTAQ calibration samples contain zero tokens")
    logging.info("Captured %d forward samples (%d tokens) in %.1fs", len(samples), total_tokens, time.perf_counter() - t0)

    gpu = torch.device("cuda", torch.cuda.current_device())
    rot_cap = 1 << (args.rot_in_max.bit_length() - 1)
    max_rel = None if args.max_rel_shift <= 0 else args.max_rel_shift

    with safe_open(source, framework="pt", device="cpu") as ckpt:
        keys = set(ckpt.keys())
        blocks_to_run = min(num_blocks, args.max_blocks) if args.max_blocks > 0 else num_blocks
        metadata = dict(ckpt.metadata() or {})
        logging.info(
            "MOSS-Image GPTAQ: %d/%d blocks (dim=%d, heads=%d), preset=%s, alpha=%.2f, damp=%.3f, gptaq_damp=%.3f, max_rel_shift=%s",
            blocks_to_run, num_blocks, hidden_dim, heads, args.preset, args.alpha, args.damp, args.gptaq_damp, max_rel,
        )

        def quantize_one(prefix: str, sub: str, w_cpu: torch.Tensor, h_mat: torch.Tensor, c_mat: torch.Tensor) -> FitqQuantizedMatrix:
            key = f"{prefix}.proj.{sub}.weight"
            code = select_code(key, tuple(w_cpu.shape), arch, preset=args.preset, num_blocks=num_blocks)
            if code is None:
                raise RuntimeError(f"Expected quantized code for {key}")
            if float(h_mat.diagonal().sum().item()) <= 0.0:
                raise ValueError(f"Zero activation energy in Hessian for {key}")
            k = w_cpu.shape[1]
            rot_in = min(k & -k, rot_cap)
            # Keep W on CPU so asymmetric_target_shift & work buffers stay VRAM-safe for K=8192.
            qm = quantize_matrix(
                w_cpu.to(dtype=torch.float32),
                code,
                H=h_mat,
                C=c_mat if args.alpha > 0.0 else None,
                rot_in=rot_in,
                rot_out=1,
                beam=args.beam,
                damp=args.damp,
                gptaq_alpha=args.alpha,
                gptaq_damp=args.gptaq_damp,
                gptaq_max_rel_shift=max_rel,
            )
            return FitqQuantizedMatrix(
                streams=qm.streams.to(gpu),
                s_row=qm.s_row.to(gpu),
                sign_in=None if qm.sign_in is None else qm.sign_in.to(gpu),
                sign_out=None if qm.sign_out is None else qm.sign_out.to(gpu),
                code=qm.code, unit=qm.unit, rot_in=qm.rot_in, rot_out=qm.rot_out,
                sqnr_db=qm.sqnr_db, rel_err=qm.rel_err,
            )

        def run_blocks(writer: _StreamWriter | None):
            consumed: set[str] = set()
            fitq_bytes = 0
            weight_count = 0
            drift_history = []

            for bi in range(blocks_to_run):
                tb = time.perf_counter()
                prefix = f"layers.{bi}"
                norm1_w = ckpt.get_tensor(f"{prefix}.norm1.weight").to(device=gpu, dtype=torch.bfloat16)
                norm2_w = ckpt.get_tensor(f"{prefix}.norm2.weight").to(device=gpu, dtype=torch.bfloat16)
                q_norm_w = ckpt.get_tensor(f"{prefix}.q_norm.weight").to(device=gpu, dtype=torch.bfloat16)
                k_norm_w = ckpt.get_tensor(f"{prefix}.k_norm.weight").to(device=gpu, dtype=torch.bfloat16)

                w_qkv = ckpt.get_tensor(f"{prefix}.proj.qkv.weight")
                w_o = ckpt.get_tensor(f"{prefix}.proj.o.weight")
                w_up = ckpt.get_tensor(f"{prefix}.proj.ffn_up_gate.weight")
                w_dn = ckpt.get_tensor(f"{prefix}.proj.ffn_down.weight")
                dim = w_o.shape[1]
                ffn_dim = w_dn.shape[1]

                # --- Stage 1: proj.qkv ---
                h_qkv, c_qkv = _alloc_hc(dim, gpu)
                for s in samples:
                    mod0, mod1 = s["mod"][0].to(gpu), s["mod"][1].to(gpu)
                    y1_fp = _modulate(s["x_fp"].to(gpu), norm1_w, mod0, mod1)
                    y1_q = _modulate(s["x_q"].to(gpu), norm1_w, mod0, mod1)
                    _accum_hc(h_qkv, c_qkv, y1_fp, y1_q)
                    del y1_fp, y1_q
                q_qkv = quantize_one(prefix, "qkv", w_qkv, h_qkv, c_qkv)
                del h_qkv, c_qkv

                # --- Stage 2: proj.o (with true quantized qkv output!) ---
                w_qkv_gpu = w_qkv.to(device=gpu, dtype=torch.bfloat16)
                h_o, c_o = _alloc_hc(dim, gpu)
                attn_cache: list[tuple[torch.Tensor, torch.Tensor]] = []
                for s in samples:
                    mod0, mod1 = s["mod"][0].to(gpu), s["mod"][1].to(gpu)
                    pe = s["pe"].to(gpu)
                    mask = None if s["mask"] is None else s["mask"].to(gpu)

                    y1_fp = _modulate(s["x_fp"].to(gpu), norm1_w, mod0, mod1)
                    qf, kf, vf = F.linear(y1_fp, w_qkv_gpu).chunk(3, dim=-1)
                    del y1_fp
                    a_fp = _attention(qf, kf, vf, q_norm_w, k_norm_w, pe, heads, mask)
                    del qf, kf, vf

                    y1_q = _modulate(s["x_q"].to(gpu), norm1_w, mod0, mod1)
                    qq, kq, vq = _fitq_call(y1_q, q_qkv).chunk(3, dim=-1)
                    del y1_q
                    a_q = _attention(qq, kq, vq, q_norm_w, k_norm_w, pe, heads, mask)
                    del qq, kq, vq

                    _accum_hc(h_o, c_o, a_fp, a_q)
                    attn_cache.append((a_fp.cpu(), a_q.cpu()))
                    del a_fp, a_q, pe, mask
                del w_qkv_gpu
                q_o = quantize_one(prefix, "o", w_o, h_o, c_o)
                del h_o, c_o

                # --- Stage 3: proj.ffn_up_gate (after attention residual!) ---
                w_o_gpu = w_o.to(device=gpu, dtype=torch.bfloat16)
                h_up, c_up = _alloc_hc(dim, gpu)
                for idx, s in enumerate(samples):
                    a_fp, a_q = attn_cache[idx]
                    mod2 = s["mod"][2].to(gpu)
                    mod3, mod4 = s["mod"][3].to(gpu), s["mod"][4].to(gpu)

                    x_mid_fp = torch.addcmul(s["x_fp"].to(gpu), F.linear(a_fp.to(gpu), w_o_gpu), mod2)
                    x_mid_q = torch.addcmul(s["x_q"].to(gpu), _fitq_call(a_q.to(gpu), q_o), mod2)
                    s["x_fp"] = x_mid_fp.cpu()
                    s["x_q"] = x_mid_q.cpu()

                    y2_fp = _modulate(x_mid_fp, norm2_w, mod3, mod4)
                    y2_q = _modulate(x_mid_q, norm2_w, mod3, mod4)
                    _accum_hc(h_up, c_up, y2_fp, y2_q)
                    del a_fp, a_q, x_mid_fp, x_mid_q, y2_fp, y2_q
                attn_cache.clear()
                del w_o_gpu
                q_up = quantize_one(prefix, "ffn_up_gate", w_up, h_up, c_up)
                del h_up, c_up

                # --- Stage 4: proj.ffn_down (after situ(ffn_up_gate)!) ---
                w_up_gpu = w_up.to(device=gpu, dtype=torch.bfloat16)
                h_dn, c_dn = _alloc_hc(ffn_dim, gpu)
                for s in samples:
                    mod3, mod4 = s["mod"][3].to(gpu), s["mod"][4].to(gpu)
                    y2_fp = _modulate(s["x_fp"].to(gpu), norm2_w, mod3, mod4)
                    hf, gf = F.linear(y2_fp, w_up_gpu).chunk(2, dim=-1)
                    del y2_fp
                    u_fp = _situ(hf, gf)
                    del hf, gf

                    y2_q = _modulate(s["x_q"].to(gpu), norm2_w, mod3, mod4)
                    hq, gq = _fitq_call(y2_q, q_up).chunk(2, dim=-1)
                    del y2_q
                    u_q = _situ(hq, gq)
                    del hq, gq

                    _accum_hc(h_dn, c_dn, u_fp, u_q)
                    del u_fp, u_q
                q_dn = quantize_one(prefix, "ffn_down", w_dn, h_dn, c_dn)
                del h_dn, c_dn

                # --- Stage 5: Advance x_fp / x_q to block bi + 1 & measure drift ---
                w_dn_gpu = w_dn.to(device=gpu, dtype=torch.bfloat16)
                err_sq = sig_sq = 0.0
                for s in samples:
                    mod3, mod4, mod5 = s["mod"][3].to(gpu), s["mod"][4].to(gpu), s["mod"][5].to(gpu)
                    x_fp = s["x_fp"].to(gpu)
                    y2_fp = _modulate(x_fp, norm2_w, mod3, mod4)
                    hf, gf = F.linear(y2_fp, w_up_gpu).chunk(2, dim=-1)
                    del y2_fp
                    out_fp = F.linear(_situ(hf, gf), w_dn_gpu)
                    del hf, gf
                    x_fp_next = torch.addcmul(x_fp, out_fp, mod5)
                    del x_fp, out_fp

                    x_q = s["x_q"].to(gpu)
                    y2_q = _modulate(x_q, norm2_w, mod3, mod4)
                    up_q = _fitq_call(y2_q, q_up)
                    del y2_q
                    out_q = _fitq_call(up_q, q_dn, input_act="situ")
                    del up_q
                    x_q_next = torch.addcmul(x_q, out_q, mod5)
                    del x_q, out_q

                    diff = x_fp_next.float() - x_q_next.float()
                    err_sq += diff.square().sum().item()
                    sig_sq += x_fp_next.float().square().sum().item()
                    s["x_fp"] = x_fp_next.cpu()
                    s["x_q"] = x_q_next.cpu()
                    del x_fp_next, x_q_next, diff
                del w_up_gpu, w_dn_gpu, norm1_w, norm2_w, q_norm_w, k_norm_w

                rel_drift = (err_sq / max(sig_sq, 1e-12)) ** 0.5
                drift_history.append(rel_drift)
                logging.info(
                    "Block %2d/%d | drift=%.4f | SQNR: qkv=%.2f o=%.2f up=%.2f dn=%.2f dB | %.1fs",
                    bi, blocks_to_run - 1, rel_drift, q_qkv.sqnr_db, q_o.sqnr_db, q_up.sqnr_db, q_dn.sqnr_db,
                    time.perf_counter() - tb,
                )

                if writer is not None:
                    for sub, qm, w_orig in (
                        ("qkv", q_qkv, w_qkv),
                        ("o", q_o, w_o),
                        ("ffn_up_gate", q_up, w_up),
                        ("ffn_down", q_dn, w_dn),
                    ):
                        layer = f"{prefix}.proj.{sub}"
                        key = f"{layer}.weight"
                        consumed.add(key)
                        start_off = writer.offset
                        writer.write(key, qm.streams)
                        writer.write(f"{layer}.weight_scale", qm.s_row)
                        if qm.sign_in is not None:
                            writer.write(f"{layer}.weight_sign_in", qm.sign_in.view(torch.int32))
                        if qm.sign_out is not None:
                            writer.write(f"{layer}.weight_sign_out", qm.sign_out.view(torch.int32))
                        qconf = {
                            "format": "fitq", "code": qm.code, "unit": qm.unit,
                            "rot_in": qm.rot_in, "rot_out": qm.rot_out,
                        }
                        writer.write(f"{layer}.comfy_quant", _json_tensor(qconf))
                        fitq_bytes += writer.offset - start_off
                        weight_count += w_orig.numel()

                del q_qkv, q_o, q_up, q_dn, w_qkv, w_o, w_up, w_dn
                torch.cuda.empty_cache()

            return consumed, fitq_bytes, weight_count, drift_history

        if args.max_blocks > 0:
            _, _, _, drifts = run_blocks(None)
            logging.info("Diagnostic finished (%d blocks, alpha=%.2f): final_drift=%.4f, drifts=%s",
                         args.max_blocks, args.alpha, drifts[-1], [round(d, 4) for d in drifts])
            return

        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".fitq-gptaq-") as work:
            out_tmp = Path(work) / "checkpoint.safetensors"
            with (Path(work) / "payload").open("w+b") as payload:
                writer = _StreamWriter(payload)
                consumed, fitq_bytes, weight_count, drifts = run_blocks(writer)
                for key in sorted(keys - consumed):
                    tensor = ckpt.get_tensor(key)
                    if tensor.dtype in (torch.float32, torch.float16, torch.bfloat16) and key != "rope.bands":
                        writer.write(key, tensor.to(torch.bfloat16))
                    else:
                        writer.write(key, tensor, ckpt.get_slice(key).get_dtype())
                    del tensor
                writer.finish(out_tmp, metadata)
            os.replace(out_tmp, dest)

        logging.info(
            "Done: %s (%.2f MiB, %.3f bpw, final_block_drift=%.4f, %.1fs)",
            dest, dest.stat().st_size / 2**20, 8 * fitq_bytes / weight_count,
            drifts[-1], time.perf_counter() - t0,
        )


if __name__ == "__main__":
    main()
