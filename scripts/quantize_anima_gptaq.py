#!/usr/bin/env python3
"""Block-wise sequential Asymmetric Block LDLQ (GPTAQ) quantizer for Anima (Cosmos Predict2 MiniTrainDIT).

Supports BOTH:
  - `--format int8_convrot` (native ComfyUI Regular-Hadamard INT8-ConvRot + Asymmetric Block LDLQ)
  - `--format fitq`         (FITQ 1.0 trellis quantization + Asymmetric Block LDLQ)

Minimizes ||X_hat @ W_hat^T - X @ W^T||_F^2 sequentially across all 28 Anima transformer blocks
(both inter-block and intra-block error propagation across self-attention, cross-attention, and MLP),
using exact ComfyUI `Block.forward` replay (`rms_rope_split_half`, AdaLN-LoRA, FP32 residual stream).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time

FITQ_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT_DIR = os.path.dirname(FITQ_DIR)
COMFY_DIR = os.path.join(ROOT_DIR, "ComfyUI")
if COMFY_DIR not in sys.path:
    sys.path.insert(0, COMFY_DIR)
if FITQ_DIR not in sys.path:
    sys.path.insert(0, FITQ_DIR)

import torch
import torch.nn.functional as F
from safetensors import safe_open

from fitq_comfy.encoder import FitqQuantizedMatrix, quantize_matrix
from fitq_comfy.ops import fitq_linear
from fitq_comfy.quantizer.convert import _StreamWriter, _json_tensor
from fitq_comfy.quantizer.dit_profiles import PRESETS, select_code
from fitq_comfy.spec import is_v2_code
from scripts.quantize_int8_convrot_ldlq import (
    dequantize_int8_convrot,
    quantize_int8_convrot_matrix,
)

# Diverse anime/illustration calibration prompts (strictly disjoint from OOD eval & SnapRef prompts)
CALIB_PROMPTS = [
    (
        "masterpiece, best quality, score_7, 1girl, solo, silver hair, purple eyes, "
        "dark blue evening gown, moonlit gothic cathedral, stained glass windows, rim lighting"
    ),
    (
        "masterpiece, best quality, score_7, detailed scenery, snowy alpine village at sunset, "
        "warm glowing cabin windows, tall pine trees, dramatic orange clouds, crisp anime background"
    ),
    (
        "masterpiece, best quality, score_7, 1boy, mecha pilot uniform, standing in a sunlit hangar "
        "beside a weathered white humanoid robot, volumetric light shafts, mechanical details"
    ),
    (
        "masterpiece, best quality, score_7, cozy fantasy library interior, towering wooden bookshelves, "
        "floating brass astrolabe, glowing candles, warm amber dust motes, rich painterly textures"
    ),
]
NEG_PROMPT = "worst quality, low quality, blurry, bad anatomy, watermark, text"


def _layer_norm_no_affine(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.layer_norm(x, (x.shape[-1],), weight=None, bias=None, eps=eps)


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv).to(x.dtype) * weight.to(device=x.device, dtype=x.dtype)


def _adaln_mod(emb: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, adaln_lora: torch.Tensor | None):
    h = F.linear(F.silu(emb), w1.to(device=emb.device, dtype=emb.dtype))
    out = F.linear(h, w2.to(device=emb.device, dtype=emb.dtype))
    if adaln_lora is not None:
        out = out + adaln_lora.to(device=out.device, dtype=out.dtype)
    shift, scale, gate = out.chunk(3, dim=-1)
    # [B, T, D] -> [B, T, 1, 1, D]
    return shift[:, :, None, None, :], scale[:, :, None, None, :], gate[:, :, None, None, :]


def _apply_norm_mod(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, compute_dtype: torch.dtype) -> torch.Tensor:
    # Matches predict2.Block._fn: _norm_layer(x) * (1 + scale) + shift, then .to(compute_dtype)
    normed = _layer_norm_no_affine(x, eps=1e-6)
    s = scale.to(dtype=normed.dtype)
    sh = shift.to(dtype=normed.dtype)
    return (normed * (1.0 + s) + sh).to(compute_dtype)


def _self_attn_core(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    rope_emb: torch.Tensor | None,
    n_heads: int,
    head_dim: int,
) -> torch.Tensor:
    import comfy_kitchen as ck

    b, seq, _ = q.shape
    q = q.view(b, seq, n_heads, head_dim)
    k = k.view(b, seq, n_heads, head_dim)
    v = v.view(b, seq, n_heads, head_dim)
    if rope_emb is not None:
        qs = q_norm_w.to(device=q.device, dtype=q.dtype)
        ks = k_norm_w.to(device=k.device, dtype=k.dtype)
        re = rope_emb.to(device=q.device)
        q, k = ck.rms_rope_split_half(q, k, re, qs, ks, 1e-6)
    else:
        q = _rms_norm(q, q_norm_w, 1e-6)
        k = _rms_norm(k, k_norm_w, 1e-6)
    out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    return out.transpose(1, 2).reshape(b, seq, n_heads * head_dim)


def _cross_attn_core(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    n_heads: int,
    head_dim: int,
) -> torch.Tensor:
    b, sq, _ = q.shape
    sk = k.shape[1]
    q = _rms_norm(q.view(b, sq, n_heads, head_dim), q_norm_w, 1e-6).transpose(1, 2)
    k = _rms_norm(k.view(b, sk, n_heads, head_dim), k_norm_w, 1e-6).transpose(1, 2)
    v = v.view(b, sk, n_heads, head_dim).transpose(1, 2)
    out = F.scaled_dot_product_attention(q, k, v)
    return out.transpose(1, 2).reshape(b, sq, n_heads * head_dim)


def _quant_linear_eval(x: torch.Tensor, q_obj, fmt: str) -> torch.Tensor:
    """Evaluate a quantized linear layer (FITQ CUDA or INT8-ConvRot dequantized weight)."""
    if fmt in ("fitq", "fitq2"):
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
    # INT8-ConvRot: q_obj is (qweight_i8, w_scale_f32, block_size) or pre-dequantized weight tensor
    if isinstance(q_obj, torch.Tensor):
        return F.linear(x, q_obj.to(device=x.device, dtype=x.dtype))
    import comfy_kitchen as ck
    qw, ws, bs = q_obj
    w_deq = ck.dequantize_int8_convrot_weight(qw.to(x.device), ws.to(x.device), bs).to(dtype=x.dtype)
    return F.linear(x, w_deq)


def _accum_hc(
    h_acc: torch.Tensor,
    c_acc: torch.Tensor | None,
    x_fp: torch.Tensor,
    x_q: torch.Tensor,
    batch_rows: int = 2048,
) -> None:
    """Accumulate H += X_q^T X_q and C += (X_fp - X_q)^T X_q in FP32."""
    k = x_q.shape[-1]
    xf = x_fp.reshape(-1, k)
    xq = x_q.reshape(-1, k)
    dev = h_acc.device
    for rf, rq in zip(xf.split(batch_rows), xq.split(batch_rows)):
        rq_f = rq.to(device=dev, dtype=torch.float32)
        h_acc.addmm_(rq_f.T, rq_f)
        if c_acc is not None:
            diff_f = rf.to(device=dev, dtype=torch.float32) - rq_f
            c_acc.addmm_(diff_f.T, rq_f)


def capture_anima_block0_samples(
    model_path: Path,
    clip_path: Path,
    *,
    num_prompts: int = 4,
    steps: int = 4,
    width: int = 768,
    height: int = 1024,
    cfg: float = 4.0,
    seed: int = 20261212,
    save_path: Path | None = None,
) -> list[dict]:
    """Capture real inputs to `blocks[0]` during Anima diffusion sampling."""
    sys.argv = ["main.py", "--use-ck-attention"]
    import comfy.options
    comfy.options.enable_args_parsing()
    import comfy.model_management as mm
    import comfy.sample
    import comfy.sd

    prompts = CALIB_PROMPTS[:num_prompts]
    clip = comfy.sd.load_clip(ckpt_paths=[str(clip_path)], clip_type=comfy.sd.CLIPType.STABLE_DIFFUSION)
    conds = []
    with torch.inference_mode():
        neg = clip.encode_from_tokens_scheduled(clip.tokenize(NEG_PROMPT))
        for p in prompts:
            pos = clip.encode_from_tokens_scheduled(clip.tokenize(p))
            conds.append((pos, neg))
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()

    model = comfy.sd.load_diffusion_model(str(model_path))
    dm = model.get_model_object("diffusion_model")

    samples: list[dict] = []

    def pre_hook(_mod, args, kwargs):
        x_in = args[0]
        emb_in = args[1]
        ctx_in = args[2]
        rope_in = kwargs.get("rope_emb_L_1_1_D", args[3] if len(args) > 3 else None)
        adaln_in = kwargs.get("adaln_lora_B_T_3D", args[4] if len(args) > 4 else None)
        extra_pos = kwargs.get("extra_per_block_pos_emb", args[5] if len(args) > 5 else None)
        # Split batch items (cond / uncond) into individual B=1 samples so memory stays tiny
        bsz = x_in.shape[0]
        for bi in range(bsz):
            samples.append({
                "x": x_in[bi : bi + 1].detach().cpu().contiguous(),
                "emb": emb_in[bi : bi + 1].detach().cpu().contiguous(),
                "ctx": ctx_in[bi : bi + 1].detach().cpu().contiguous(),
                "rope": None if rope_in is None else rope_in.detach().cpu().contiguous(),
                "adaln_lora": None if adaln_in is None else adaln_in[bi : bi + 1].detach().cpu().contiguous(),
                "extra_pos": None if extra_pos is None else extra_pos[bi : bi + 1].detach().cpu().contiguous(),
            })

    handle = dm.blocks[0].register_forward_pre_hook(pre_hook, with_kwargs=True)
    try:
        for pi, (pos, neg) in enumerate(conds):
            latent = torch.zeros([1, 16, 1, height // 8, width // 8], device=mm.intermediate_device())
            latent = comfy.sample.fix_empty_latent_channels(model, latent)
            noise = comfy.sample.prepare_noise(latent, seed + pi, None)
            with torch.inference_mode():
                comfy.sample.sample(
                    model, noise, steps, cfg, "er_sde", "simple",
                    pos, neg, latent,
                    denoise=1.0, disable_noise=False, disable_pbar=True, seed=seed + pi,
                )
    finally:
        handle.remove()
        del model
        mm.unload_all_models()
        mm.soft_empty_cache()

    # Subsample evenly to at most 16 forward samples (fast & balanced across timesteps/prompts)
    if len(samples) > 16:
        idxs = [int(round(i * (len(samples) - 1) / 15)) for i in range(16)]
        samples = [samples[i] for i in idxs]

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = save_path.parent / f".{save_path.name}.tmp"
        torch.save({"version": 1, "samples": samples}, tmp)
        os.replace(tmp, save_path)
    return samples


def _write_layer_result(
    writer: _StreamWriter,
    key: str,
    fmt: str,
    q_obj,
    written: set[str],
    group_size: int = 256,
) -> float:
    base = key[:-len(".weight")]
    if fmt in ("fitq", "fitq2"):
        qm: FitqQuantizedMatrix = q_obj
        writer.write(key, qm.streams)
        writer.write(f"{base}.weight_scale", qm.s_row)
        if qm.sign_in is not None:
            writer.write(f"{base}.weight_sign_in", qm.sign_in.view(torch.int32))
        if qm.sign_out is not None:
            writer.write(f"{base}.weight_sign_out", qm.sign_out.view(torch.int32))
        qconf = {
            "format": "fitq",
            "code": qm.code,
            "unit": qm.unit,
            "rot_in": qm.rot_in,
            "rot_out": qm.rot_out,
        }
        if is_v2_code(qm.code):
            qconf["version"] = "2.0"
        writer.write(f"{base}.comfy_quant", _json_tensor(qconf))
        written.add(key)
        return float(qm.sqnr_db)
    else:
        qw, ws, sqnr_db = q_obj
        writer.write(key, qw, dtype="I8")
        writer.write(f"{base}.weight_scale", ws, dtype="F32")
        writer.write(f"{base}.comfy_quant", _json_tensor({
            "format": "int8_tensorwise",
            "per_row": True,
            "convrot": True,
            "convrot_groupsize": group_size,
        }))
        written.add(key)
        return float(sqnr_db)


@torch.no_grad()
def quantize_anima_gptaq(
    source_path: Path,
    out_path: Path,
    samples: list[dict],
    *,
    fmt: str = "fitq",
    fitq_version: int = 1,
    preset: str = "balanced",
    alpha: float = 1.0,
    damp: float = 0.01,
    gptaq_damp: float = 0.05,
    max_rel_shift: float = 0.35,
    beam: int = 32,
    starts: int = 1,
    group_size: int = 256,
    protect_edges: bool = False,
) -> dict:
    if fmt == "fitq2":
        fitq_version = 2
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()

    with safe_open(str(source_path), framework="pt", device="cpu") as sf:
        all_keys = sorted(sf.keys())
        src_meta = sf.metadata() or {}
        prefix = "model.diffusion_model." if any(k.startswith("model.diffusion_model.") for k in all_keys) else ""
        num_blocks = 0
        while f"{prefix}blocks.{num_blocks}.self_attn.q_proj.weight" in all_keys:
            num_blocks += 1
        assert num_blocks > 0, "Could not find Anima blocks.*.self_attn.q_proj.weight"
        x_dim = sf.get_slice(f"{prefix}blocks.0.self_attn.q_proj.weight").get_shape()[0]
        head_dim = sf.get_slice(f"{prefix}blocks.0.self_attn.q_norm.weight").get_shape()[0]
        n_heads = x_dim // head_dim
        mlp_dim = sf.get_slice(f"{prefix}blocks.0.mlp.layer1.weight").get_shape()[0]

        print(
            f"Anima GPTAQ ({fmt}, preset={preset}, alpha={alpha:.2f}, protect_edges={protect_edges}): "
            f"{num_blocks} blocks (dim={x_dim}, heads={n_heads}, head_dim={head_dim}, mlp={mlp_dim}), "
            f"{len(samples)} samples",
            flush=True,
        )

        xs_fp = [s["x"].clone() for s in samples]
        xs_q = [s["x"].clone() for s in samples]

        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = out_path.parent / f".{out_path.name}.tmp"
        written: set[str] = set()
        sqnrs: list[float] = []
        final_drift = 0.0

        def _quant_one(key: str, W_cpu: torch.Tensor, H: torch.Tensor, C: torch.Tensor | None):
            if fmt in ("fitq", "fitq2"):
                code = select_code(
                    key, tuple(W_cpu.shape), "anima",
                    preset=preset, num_blocks=num_blocks, protect_anima_edges=protect_edges,
                    fitq_version=fitq_version,
                )
                if code is None:
                    return None
                return quantize_matrix(
                    W_cpu, code, beam=beam, starts=starts if fitq_version >= 2 else 1,
                    H=H, C=C,
                    damp=damp, gptaq_alpha=alpha, gptaq_damp=gptaq_damp, gptaq_max_rel_shift=max_rel_shift,
                )
            else:
                if protect_edges:
                    code = select_code(
                        key, tuple(W_cpu.shape), "anima",
                        preset="balanced", num_blocks=num_blocks, protect_anima_edges=True,
                    )
                    if code is None:
                        return None
                qw, ws, sqnr = quantize_int8_convrot_matrix(
                    W_cpu, hessian=H, C=C,
                    group_size=group_size, damp=damp,
                    gptaq_alpha=alpha, gptaq_damp=gptaq_damp, gptaq_max_rel_shift=max_rel_shift,
                    device=dev,
                )
                return (qw, ws, sqnr)

        def _to_eval_obj(q_obj, W_cpu: torch.Tensor):
            if q_obj is None:
                return W_cpu.to(dev)
            if fmt in ("fitq", "fitq2"):
                qm: FitqQuantizedMatrix = q_obj
                return FitqQuantizedMatrix(
                    streams=qm.streams.to(dev),
                    s_row=qm.s_row.to(dev),
                    code=qm.code,
                    unit=qm.unit,
                    rot_in=qm.rot_in,
                    rot_out=qm.rot_out,
                    sign_in=None if qm.sign_in is None else qm.sign_in.to(dev),
                    sign_out=None if qm.sign_out is None else qm.sign_out.to(dev),
                    sqnr_db=qm.sqnr_db,
                    rel_err=qm.rel_err,
                )
            qw, ws, _ = q_obj
            return dequantize_int8_convrot(qw, ws, group_size=group_size, dtype=torch.bfloat16, device=dev)

        def _eval_lin(x: torch.Tensor, ev_obj) -> torch.Tensor:
            if isinstance(ev_obj, torch.Tensor):
                return F.linear(x, ev_obj.to(device=x.device, dtype=x.dtype))
            return _quant_linear_eval(x, ev_obj, fmt)

        out_meta = dict(src_meta)
        out_meta["quantization_method"] = f"asymmetric_block_ldlq_gptaq_{fmt}"
        out_meta["gptaq_alpha"] = f"{alpha:.3f}"

        payload_f = open(tmp_out, "wb")
        try:
            writer = _StreamWriter(payload_f)
            for bi in range(num_blocks):
                tb0 = time.perf_counter()
                bp = f"{prefix}blocks.{bi}."

                # Load block non-quantized params onto GPU
                sa_m1 = sf.get_tensor(f"{bp}adaln_modulation_self_attn.1.weight").to(dev)
                sa_m2 = sf.get_tensor(f"{bp}adaln_modulation_self_attn.2.weight").to(dev)
                ca_m1 = sf.get_tensor(f"{bp}adaln_modulation_cross_attn.1.weight").to(dev)
                ca_m2 = sf.get_tensor(f"{bp}adaln_modulation_cross_attn.2.weight").to(dev)
                ml_m1 = sf.get_tensor(f"{bp}adaln_modulation_mlp.1.weight").to(dev)
                ml_m2 = sf.get_tensor(f"{bp}adaln_modulation_mlp.2.weight").to(dev)

                sa_qn = sf.get_tensor(f"{bp}self_attn.q_norm.weight").to(dev)
                sa_kn = sf.get_tensor(f"{bp}self_attn.k_norm.weight").to(dev)
                ca_qn = sf.get_tensor(f"{bp}cross_attn.q_norm.weight").to(dev)
                ca_kn = sf.get_tensor(f"{bp}cross_attn.k_norm.weight").to(dev)

                # Load block target weights on CPU
                k_sa_q = f"{bp}self_attn.q_proj.weight"
                k_sa_k = f"{bp}self_attn.k_proj.weight"
                k_sa_v = f"{bp}self_attn.v_proj.weight"
                k_sa_o = f"{bp}self_attn.output_proj.weight"
                k_ca_q = f"{bp}cross_attn.q_proj.weight"
                k_ca_k = f"{bp}cross_attn.k_proj.weight"
                k_ca_v = f"{bp}cross_attn.v_proj.weight"
                k_ca_o = f"{bp}cross_attn.output_proj.weight"
                k_ml_1 = f"{bp}mlp.layer1.weight"
                k_ml_2 = f"{bp}mlp.layer2.weight"

                w_sa_q = sf.get_tensor(k_sa_q)
                w_sa_k = sf.get_tensor(k_sa_k)
                w_sa_v = sf.get_tensor(k_sa_v)
                w_sa_o = sf.get_tensor(k_sa_o)
                w_ca_q = sf.get_tensor(k_ca_q)
                w_ca_k = sf.get_tensor(k_ca_k)
                w_ca_v = sf.get_tensor(k_ca_v)
                w_ca_o = sf.get_tensor(k_ca_o)
                w_ml_1 = sf.get_tensor(k_ml_1)
                w_ml_2 = sf.get_tensor(k_ml_2)

                # Precompute per-sample AdaLN modulations & extra_pos
                sa_mods, ca_mods, ml_mods = [], [], []
                for si, s in enumerate(samples):
                    if s["extra_pos"] is not None:
                        xs_fp[si] = xs_fp[si] + s["extra_pos"]
                        xs_q[si] = xs_q[si] + s["extra_pos"]
                    emb = s["emb"].to(dev)
                    al = None if s["adaln_lora"] is None else s["adaln_lora"].to(dev)
                    sa_mods.append(_adaln_mod(emb, sa_m1, sa_m2, al))
                    ca_mods.append(_adaln_mod(emb, ca_m1, ca_m2, al))
                    ml_mods.append(_adaln_mod(emb, ml_m1, ml_m2, al))

                # --- Sub-block 1: Self-Attention ---
                # 1a) Accumulate shared H, C for self_attn.{q,k,v}_proj
                H_sa = torch.zeros((x_dim, x_dim), device=dev, dtype=torch.float32)
                C_sa = torch.zeros((x_dim, x_dim), device=dev, dtype=torch.float32)
                h_sa_fps, h_sa_qs = [], []
                for si, s in enumerate(samples):
                    sh, sc, _ = sa_mods[si]
                    cdtype = s["emb"].dtype
                    xf = _apply_norm_mod(xs_fp[si].to(dev), sc, sh, cdtype)
                    xq = _apply_norm_mod(xs_q[si].to(dev), sc, sh, cdtype)
                    b, t, hh, ww, d = xf.shape
                    xf_2d = xf.reshape(b, t * hh * ww, d)
                    xq_2d = xq.reshape(b, t * hh * ww, d)
                    _accum_hc(H_sa, C_sa, xf_2d, xq_2d)
                    h_sa_fps.append(xf_2d.cpu())
                    h_sa_qs.append(xq_2d.cpu())

                q_sa_q = _quant_one(k_sa_q, w_sa_q, H_sa, C_sa)
                q_sa_k = _quant_one(k_sa_k, w_sa_k, H_sa, C_sa)
                q_sa_v = _quant_one(k_sa_v, w_sa_v, H_sa, C_sa)
                del H_sa, C_sa

                ev_sa_q = _to_eval_obj(q_sa_q, w_sa_q)
                ev_sa_k = _to_eval_obj(q_sa_k, w_sa_k)
                ev_sa_v = _to_eval_obj(q_sa_v, w_sa_v)

                # 1b) Self-Attention core -> H, C for self_attn.output_proj
                H_sao = torch.zeros((x_dim, x_dim), device=dev, dtype=torch.float32)
                C_sao = torch.zeros((x_dim, x_dim), device=dev, dtype=torch.float32)
                ao_sa_fps, ao_sa_qs = [], []
                wq_g, wk_g, wv_g = w_sa_q.to(dev), w_sa_k.to(dev), w_sa_v.to(dev)
                for si, s in enumerate(samples):
                    xf = h_sa_fps[si].to(dev)
                    xq = h_sa_qs[si].to(dev)
                    rope = s["rope"]
                    qf = F.linear(xf, wq_g.to(xf.dtype))
                    kf = F.linear(xf, wk_g.to(xf.dtype))
                    vf = F.linear(xf, wv_g.to(xf.dtype))
                    aof = _self_attn_core(qf, kf, vf, sa_qn, sa_kn, rope, n_heads, head_dim)

                    qq = _eval_lin(xq, ev_sa_q)
                    kq = _eval_lin(xq, ev_sa_k)
                    vq = _eval_lin(xq, ev_sa_v)
                    aoq = _self_attn_core(qq, kq, vq, sa_qn, sa_kn, rope, n_heads, head_dim)

                    _accum_hc(H_sao, C_sao, aof, aoq)
                    ao_sa_fps.append(aof.cpu())
                    ao_sa_qs.append(aoq.cpu())
                del wq_g, wk_g, wv_g, ev_sa_q, ev_sa_k, ev_sa_v, h_sa_fps, h_sa_qs

                q_sa_o = _quant_one(k_sa_o, w_sa_o, H_sao, C_sao)
                del H_sao, C_sao
                ev_sa_o = _to_eval_obj(q_sa_o, w_sa_o)
                wo_g = w_sa_o.to(dev)
                for si in range(len(samples)):
                    _, _, gate = sa_mods[si]
                    xf_cur = xs_fp[si].to(dev)
                    xq_cur = xs_q[si].to(dev)
                    b, t, hh, ww, d = xf_cur.shape
                    of = F.linear(ao_sa_fps[si].to(dev), wo_g.to(ao_sa_fps[si].dtype)).reshape(b, t, hh, ww, d)
                    oq = _eval_lin(ao_sa_qs[si].to(dev), ev_sa_o).reshape(b, t, hh, ww, d)
                    xs_fp[si] = torch.addcmul(xf_cur, gate.to(xf_cur.dtype), of.to(xf_cur.dtype)).cpu()
                    xs_q[si] = torch.addcmul(xq_cur, gate.to(xq_cur.dtype), oq.to(xq_cur.dtype)).cpu()
                del wo_g, ev_sa_o, ao_sa_fps, ao_sa_qs

                # --- Sub-block 2: Cross-Attention ---
                ctx_dim = w_ca_k.shape[1]
                H_caq = torch.zeros((x_dim, x_dim), device=dev, dtype=torch.float32)
                C_caq = torch.zeros((x_dim, x_dim), device=dev, dtype=torch.float32)
                H_cakv = torch.zeros((ctx_dim, ctx_dim), device=dev, dtype=torch.float32)
                h_ca_fps, h_ca_qs = [], []
                for si, s in enumerate(samples):
                    sh, sc, _ = ca_mods[si]
                    cdtype = s["emb"].dtype
                    xf = _apply_norm_mod(xs_fp[si].to(dev), sc, sh, cdtype)
                    xq = _apply_norm_mod(xs_q[si].to(dev), sc, sh, cdtype)
                    b, t, hh, ww, d = xf.shape
                    xf_2d = xf.reshape(b, t * hh * ww, d)
                    xq_2d = xq.reshape(b, t * hh * ww, d)
                    _accum_hc(H_caq, C_caq, xf_2d, xq_2d)
                    ctx = s["ctx"].to(dev)
                    _accum_hc(H_cakv, None, ctx, ctx)
                    h_ca_fps.append(xf_2d.cpu())
                    h_ca_qs.append(xq_2d.cpu())

                q_ca_q = _quant_one(k_ca_q, w_ca_q, H_caq, C_caq)
                q_ca_k = _quant_one(k_ca_k, w_ca_k, H_cakv, None)
                q_ca_v = _quant_one(k_ca_v, w_ca_v, H_cakv, None)
                del H_caq, C_caq, H_cakv

                ev_ca_q = _to_eval_obj(q_ca_q, w_ca_q)
                ev_ca_k = _to_eval_obj(q_ca_k, w_ca_k)
                ev_ca_v = _to_eval_obj(q_ca_v, w_ca_v)

                H_cao = torch.zeros((x_dim, x_dim), device=dev, dtype=torch.float32)
                C_cao = torch.zeros((x_dim, x_dim), device=dev, dtype=torch.float32)
                ao_ca_fps, ao_ca_qs = [], []
                wq_g, wk_g, wv_g = w_ca_q.to(dev), w_ca_k.to(dev), w_ca_v.to(dev)
                for si, s in enumerate(samples):
                    xf = h_ca_fps[si].to(dev)
                    xq = h_ca_qs[si].to(dev)
                    ctx = s["ctx"].to(dev)
                    qf = F.linear(xf, wq_g.to(xf.dtype))
                    kf = F.linear(ctx, wk_g.to(ctx.dtype))
                    vf = F.linear(ctx, wv_g.to(ctx.dtype))
                    aof = _cross_attn_core(qf, kf, vf, ca_qn, ca_kn, n_heads, head_dim)

                    qq = _eval_lin(xq, ev_ca_q)
                    kq = _eval_lin(ctx, ev_ca_k)
                    vq = _eval_lin(ctx, ev_ca_v)
                    aoq = _cross_attn_core(qq, kq, vq, ca_qn, ca_kn, n_heads, head_dim)

                    _accum_hc(H_cao, C_cao, aof, aoq)
                    ao_ca_fps.append(aof.cpu())
                    ao_ca_qs.append(aoq.cpu())
                del wq_g, wk_g, wv_g, ev_ca_q, ev_ca_k, ev_ca_v, h_ca_fps, h_ca_qs

                q_ca_o = _quant_one(k_ca_o, w_ca_o, H_cao, C_cao)
                del H_cao, C_cao
                ev_ca_o = _to_eval_obj(q_ca_o, w_ca_o)
                wo_g = w_ca_o.to(dev)
                for si in range(len(samples)):
                    _, _, gate = ca_mods[si]
                    xf_cur = xs_fp[si].to(dev)
                    xq_cur = xs_q[si].to(dev)
                    b, t, hh, ww, d = xf_cur.shape
                    of = F.linear(ao_ca_fps[si].to(dev), wo_g.to(ao_ca_fps[si].dtype)).reshape(b, t, hh, ww, d)
                    oq = _eval_lin(ao_ca_qs[si].to(dev), ev_ca_o).reshape(b, t, hh, ww, d)
                    xs_fp[si] = torch.addcmul(xf_cur, gate.to(xf_cur.dtype), of.to(xf_cur.dtype)).cpu()
                    xs_q[si] = torch.addcmul(xq_cur, gate.to(xq_cur.dtype), oq.to(xq_cur.dtype)).cpu()
                del wo_g, ev_ca_o, ao_ca_fps, ao_ca_qs

                # --- Sub-block 3: MLP (layer1 -> GELU -> layer2) ---
                H_m1 = torch.zeros((x_dim, x_dim), device=dev, dtype=torch.float32)
                C_m1 = torch.zeros((x_dim, x_dim), device=dev, dtype=torch.float32)
                h_m1_fps, h_m1_qs = [], []
                for si, s in enumerate(samples):
                    sh, sc, _ = ml_mods[si]
                    cdtype = s["emb"].dtype
                    xf = _apply_norm_mod(xs_fp[si].to(dev), sc, sh, cdtype)
                    xq = _apply_norm_mod(xs_q[si].to(dev), sc, sh, cdtype)
                    _accum_hc(H_m1, C_m1, xf, xq)
                    h_m1_fps.append(xf.cpu())
                    h_m1_qs.append(xq.cpu())

                q_ml_1 = _quant_one(k_ml_1, w_ml_1, H_m1, C_m1)
                del H_m1, C_m1
                ev_ml_1 = _to_eval_obj(q_ml_1, w_ml_1)

                H_m2 = torch.zeros((mlp_dim, mlp_dim), device=dev, dtype=torch.float32)
                C_m2 = torch.zeros((mlp_dim, mlp_dim), device=dev, dtype=torch.float32)
                h_m2_fps, h_m2_qs = [], []
                w1_g = w_ml_1.to(dev)
                for si in range(len(samples)):
                    xf = h_m1_fps[si].to(dev)
                    xq = h_m1_qs[si].to(dev)
                    g_fp = F.gelu(F.linear(xf, w1_g.to(xf.dtype)))
                    g_q = F.gelu(_eval_lin(xq, ev_ml_1))
                    _accum_hc(H_m2, C_m2, g_fp, g_q)
                    h_m2_fps.append(g_fp.cpu())
                    h_m2_qs.append(g_q.cpu())
                del w1_g, ev_ml_1, h_m1_fps, h_m1_qs

                q_ml_2 = _quant_one(k_ml_2, w_ml_2, H_m2, C_m2)
                del H_m2, C_m2
                ev_ml_2 = _to_eval_obj(q_ml_2, w_ml_2)
                w2_g = w_ml_2.to(dev)
                drifts = []
                for si in range(len(samples)):
                    _, _, gate = ml_mods[si]
                    xf_cur = xs_fp[si].to(dev)
                    xq_cur = xs_q[si].to(dev)
                    of = F.linear(h_m2_fps[si].to(dev), w2_g.to(h_m2_fps[si].dtype))
                    oq = _eval_lin(h_m2_qs[si].to(dev), ev_ml_2)
                    yf = torch.addcmul(xf_cur, gate.to(xf_cur.dtype), of.to(xf_cur.dtype))
                    yq = torch.addcmul(xq_cur, gate.to(xq_cur.dtype), oq.to(xq_cur.dtype))
                    drifts.append(float((yf.float() - yq.float()).norm() / (yf.float().norm() + 1e-8)))
                    xs_fp[si] = yf.cpu()
                    xs_q[si] = yq.cpu()
                del w2_g, ev_ml_2, h_m2_fps, h_m2_qs
                final_drift = float(sum(drifts) / max(1, len(drifts)))

                # Stream quantized weights for this block to safetensors
                block_pairs = [
                    (k_sa_q, q_sa_q, w_sa_q), (k_sa_k, q_sa_k, w_sa_k),
                    (k_sa_v, q_sa_v, w_sa_v), (k_sa_o, q_sa_o, w_sa_o),
                    (k_ca_q, q_ca_q, w_ca_q), (k_ca_k, q_ca_k, w_ca_k),
                    (k_ca_v, q_ca_v, w_ca_v), (k_ca_o, q_ca_o, w_ca_o),
                    (k_ml_1, q_ml_1, w_ml_1), (k_ml_2, q_ml_2, w_ml_2),
                ]
                b_sqnrs = []
                for k, qo, w_orig in block_pairs:
                    if qo is None:
                        writer.write(k, w_orig)
                        written.add(k)
                    else:
                        s_db = _write_layer_result(writer, k, fmt, qo, written, group_size=group_size)
                        sqnrs.append(s_db)
                        b_sqnrs.append(s_db)

                del sa_m1, sa_m2, ca_m1, ca_m2, ml_m1, ml_m2, sa_qn, sa_kn, ca_qn, ca_kn
                if dev.type == "cuda" and (bi % 4 == 3):
                    torch.cuda.empty_cache()

                mean_b = sum(b_sqnrs) / len(b_sqnrs) if b_sqnrs else 999.0
                print(
                    f"Block {bi:2d}/{num_blocks - 1} | drift={final_drift:.4f} | "
                    f"mean SQNR={mean_b:5.2f} dB ({len(b_sqnrs)} layers) | {time.perf_counter() - tb0:5.1f}s",
                    flush=True,
                )

            # Copy all remaining (non-quantized) tensors verbatim
            for k in all_keys:
                if k not in written:
                    writer.write(k, sf.get_tensor(k))

            writer.finish(out_path, out_meta)
        finally:
            if not payload_f.closed:
                payload_f.close()
            if tmp_out.exists():
                tmp_out.unlink()

        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    elapsed = time.perf_counter() - t0
    size_mib = out_path.stat().st_size / (1024 * 1024)
    mean_sqnr = float(sum(sqnrs) / len(sqnrs)) if sqnrs else 0.0
    print(
        f"DONE Anima GPTAQ ({fmt}, alpha={alpha:.2f}): {len(sqnrs)} quantized layers | "
        f"mean SQNR={mean_sqnr:.2f} dB | final_drift={final_drift:.4f} | "
        f"{size_mib:.2f} MiB | {elapsed:.1f}s -> {out_path}",
        flush=True,
    )
    return {
        "format": fmt,
        "preset": preset,
        "alpha": alpha,
        "quantized_layers": len(sqnrs),
        "mean_sqnr_db": round(mean_sqnr, 3),
        "final_drift": round(final_drift, 5),
        "size_mib": round(size_mib, 2),
        "elapsed_s": round(elapsed, 1),
        "out": str(out_path),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Quantize Anima DiT with Asymmetric Block LDLQ (GPTAQ).")
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--format", choices=["fitq", "fitq2", "int8_convrot"], default="fitq")
    ap.add_argument("--fitq-version", type=int, choices=(1, 2), default=1)
    ap.add_argument("--preset", choices=list(PRESETS), default="balanced")
    ap.add_argument("--starts", type=int, choices=(1, 2, 4), default=1)
    ap.add_argument("--clip", type=Path, default=Path(COMFY_DIR) / "models/text_encoders/qwen_3_06b_base.safetensors")
    ap.add_argument("--load-samples", type=Path, default=None)
    ap.add_argument("--save-samples", type=Path, default=None)
    ap.add_argument("--capture-only", action="store_true")
    ap.add_argument("--prompts", type=int, default=4)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--gptaq-damp", type=float, default=0.05)
    ap.add_argument("--max-rel-shift", type=float, default=0.35)
    ap.add_argument("--beam", type=int, default=32)
    ap.add_argument("--group-size", type=int, default=256)
    ap.add_argument("--protect-edges", action="store_true")
    ap.add_argument("--stats-json", type=Path, default=None)
    args = ap.parse_args()

    if args.load_samples is not None and args.load_samples.is_file():
        obj = torch.load(args.load_samples, map_location="cpu", weights_only=True)
        samples = obj["samples"] if isinstance(obj, dict) and "samples" in obj else obj
        if not isinstance(samples, list) or not samples or not all(isinstance(s, dict) for s in samples):
            raise ValueError(f"Invalid cached sample schema in {args.load_samples}")
        print(f"Loaded {len(samples)} cached samples from {args.load_samples}", flush=True)
    else:
        samples = capture_anima_block0_samples(
            args.source, args.clip,
            num_prompts=args.prompts, steps=args.steps,
            save_path=args.save_samples or args.load_samples,
        )
        print(f"Captured {len(samples)} Anima blocks[0] calibration samples", flush=True)

    if args.capture_only:
        return
    if args.out is None:
        raise SystemExit("--out is required unless --capture-only is set")

    res = quantize_anima_gptaq(
        args.source, args.out, samples,
        fmt=args.format, fitq_version=2 if args.format == "fitq2" else args.fitq_version,
        preset=args.preset,
        alpha=args.alpha, damp=args.damp,
        gptaq_damp=args.gptaq_damp, max_rel_shift=args.max_rel_shift,
        beam=args.beam, starts=args.starts, group_size=args.group_size,
        protect_edges=args.protect_edges,
    )
    if args.stats_json is not None:
        args.stats_json.parent.mkdir(parents=True, exist_ok=True)
        args.stats_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
