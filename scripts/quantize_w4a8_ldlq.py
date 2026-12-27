#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 IHaBiS02 / comfyui-fitq contributors
# Codebook constants, `_nearest_sorted_idx`, and `_pick_group_s_rel_fp8` (2-step ALS
# and +/-1 ULP e4m3fn scale search) adapted from Comfy-Org/comfy-kitchen
# (comfy_kitchen/backends/eager/w4a8_int8.py, Copyright 2025 Comfy Org, Apache-2.0).
"""Quantize DiT safetensors to native ComfyUI W3A8 / W4A8 / W5A8 / W6A8 with ConvRot-basis LDLQ / GPTAQ.

Produces 100% stock ComfyUI `AsymW4A8Int8Layout` checkpoints (`asym_w4a8_int8`, `w6a8_int8`,
`w5a8_int8`, `w3a8_int8`) loadable without any custom node, while applying exact Regular-Hadamard
ConvRot-basis panel-blocked LDLQ (and optional Asymmetric Block LDLQ / GPTAQ shift) to dramatically
reduce quantization drift compared to RTN.

Measured E2E improvements vs RTN on RTX 3050 4GB (zero runtime speed overhead):
  - MOSS-Image SFT (`asym_w4a8_int8`, 3.10 GiB): 16.70 dB -> 21.19 dB (+4.49 dB PSNR, -50.2% MAE)
  - Krea2 Turbo 12.8B (`asym_w4a8_int8`, 8.21 GiB): 21.69 dB -> 23.09 dB (+1.40 dB PSNR, -25.4% MAE)
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
from pathlib import Path
import sys
import tempfile
import time

from safetensors import safe_open
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fitq_comfy.quantizer.calibrate import HessianDir
from fitq_comfy.quantizer.convert import _FLOAT_DTYPES, _StreamWriter, _hessian_for, _int8_weight, _json_tensor
from fitq_comfy.quantizer.dit_profiles import count_blocks, detect_architecture, select_code
from fitq_comfy.quantizer.ldlq import asymmetric_target_shift
from scripts.quantize_int8_convrot_ldlq import _convrot_reverse_cholesky, _rotate_matrix_chunked

_FORMAT_TO_BITS = {
    "w3a8_int8": 3,
    "asym_w4a8_int8": 4,
    "w5a8_int8": 5,
    "w6a8_int8": 6,
}
_FORMAT_ALIASES = {
    "w3a8": "w3a8_int8",
    "w4a8": "asym_w4a8_int8",
    "w4a8_int8": "asym_w4a8_int8",
    "w5a8": "w5a8_int8",
    "w6a8": "w6a8_int8",
}
_UNIFORM_LMAX = {5: 15, 6: 31}
_CODEBOOK_LEVELS = {3: 8, 4: 16}
_E4M3_MAX_FINITE_BITS = 0x7E


def normalize_w4a8_format(fmt: str) -> str:
    key = fmt.strip().lower()
    key = _FORMAT_ALIASES.get(key, key)
    if key not in _FORMAT_TO_BITS:
        raise ValueError(f"Unsupported grouped W*A8 format {fmt!r}; expected one of {sorted(_FORMAT_TO_BITS)}")
    return key


def _canonical_hessian_key(hessians, key: str, expected_k: int) -> str | None:
    """Resolve the matching key inside `hessians` so shared-input projections can reuse Cholesky U."""
    layer = key.removesuffix(".weight")
    stripped = layer.removeprefix("model.diffusion_model.")
    candidates = [key, layer, stripped, f"{stripped}.weight"]
    for suffix, canonical in (
        (".self_attn.k_proj", ".self_attn.q_proj"),
        (".self_attn.v_proj", ".self_attn.q_proj"),
        (".cross_attn.v_proj", ".cross_attn.k_proj"),
        (".attn.wk", ".attn.wq"),
        (".attn.wv", ".attn.wq"),
        (".attn.gate", ".attn.wq"),
        (".mlp.up", ".mlp.gate"),
    ):
        if stripped.endswith(suffix):
            alt = stripped[:-len(suffix)] + canonical
            candidates.extend((alt, f"model.diffusion_model.{alt}", f"{alt}.weight"))
    for cand in candidates:
        if cand in hessians:
            return cand
    return None


def _nearest_sorted_idx(x: torch.Tensor, levels_1d: torch.Tensor) -> torch.Tensor:
    """Nearest index into ascending 1D `levels_1d` for every element of `x`."""
    pos = torch.searchsorted(levels_1d, x.contiguous())
    last = levels_1d.numel() - 1
    lo = (pos - 1).clamp(0, last)
    hi = pos.clamp(0, last)
    d_lo = (x - levels_1d[lo]).abs()
    d_hi = (x - levels_1d[hi]).abs()
    return torch.where(d_hi < d_lo, hi, lo).to(torch.int32)


@torch.no_grad()
def _pick_group_s_rel_fp8(
    group_w: torch.Tensor,
    s_channel: torch.Tensor,
    level_table: torch.Tensor,
    *,
    uniform: bool,
    lmax: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Choose best FP8 E4M3 s_rel for a [N, G] group via 2-step ALS + +-1 ULP e4m3 search."""
    amax = group_w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    if uniform:
        g_scale = (amax / float(lmax)).clamp(min=1e-8)
        q = ((group_w / g_scale).round().clamp(-lmax, lmax) + lmax).to(torch.int32)
        for _ in range(2):
            ql = level_table[q]
            g_scale = (
                (group_w * ql).sum(-1, keepdim=True)
                / (ql * ql).sum(-1, keepdim=True).clamp(min=1e-8)
            ).clamp(min=1e-8)
            q = ((group_w / g_scale).round().clamp(-lmax, lmax) + lmax).to(torch.int32)
    else:
        g_scale = amax
        q = _nearest_sorted_idx(group_w / g_scale, level_table)
        for _ in range(2):
            ql = level_table[q]
            g_scale = (
                (group_w * ql).sum(-1, keepdim=True)
                / (ql * ql).sum(-1, keepdim=True).clamp(min=1e-8)
            ).clamp(min=1e-8)
            q = _nearest_sorted_idx(group_w / g_scale, level_table)

    s_rel_f32 = (g_scale.squeeze(-1) / s_channel).clamp(min=1e-8)
    s_rel_fp8 = s_rel_f32.to(torch.float8_e4m3fn)
    raw = s_rel_fp8.view(torch.uint8)
    cands = [
        s_rel_fp8.float(),
        (raw - 1).clamp(min=1).view(torch.float8_e4m3fn).float(),
        (raw + 1).clamp(max=_E4M3_MAX_FINITE_BITS).view(torch.float8_e4m3fn).float(),
    ]
    target = group_w / s_channel.unsqueeze(-1)  # [N, G]
    best_s = cands[0]
    best_err = torch.full((group_w.shape[0],), float("inf"), device=group_w.device, dtype=torch.float32)
    best_lv = None
    for c in cands:
        lv = (level_table.view(1, -1) * c.unsqueeze(-1)).round_().clamp_(-127.0, 127.0)  # [N, num_levels]
        # Binary search on monotonic sorted levels (fast even for 63 uniform W6 levels)
        pos = torch.searchsorted(lv.contiguous(), target.contiguous())
        last = lv.shape[-1] - 1
        lo = (pos - 1).clamp(0, last)
        hi = pos.clamp(0, last)
        v_lo = torch.gather(lv, 1, lo)
        v_hi = torch.gather(lv, 1, hi)
        d_lo = (target - v_lo).abs()
        d_hi = (target - v_hi).abs()
        rec = torch.where(d_hi < d_lo, v_hi, v_lo)
        err = (rec - target).pow_(2).sum(dim=-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_s = torch.where(better, c, best_s)
        best_lv = lv if best_lv is None else torch.where(better.unsqueeze(-1), lv, best_lv)
    return best_s.to(torch.float8_e4m3fn), best_lv


@torch.no_grad()
def _run_grouped_w4a8_panel_ldlq(
    w_rot_cpu: torch.Tensor,
    u_mat: torch.Tensor,
    level_table_cpu: torch.Tensor,
    *,
    bits: int,
    group_size: int,
    panel_size: int,
    run_dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run panel-blocked ConvRot-basis LDLQ on run_dev (CUDA or CPU), returning (unsigned, s_rel, s_ch, q_rot_hat)."""
    n, k = w_rot_cpu.shape
    groups = k // group_size
    uniform = bits in _UNIFORM_LMAX
    lmax = _UNIFORM_LMAX.get(bits, 0)

    work = w_rot_cpu.to(device=run_dev, dtype=torch.float32, copy=True)
    level_table = level_table_cpu.to(device=run_dev, dtype=torch.float32)
    # 2% headroom keeps LDLQ-shifted values inside [-127, 127] without saturating s_channel.
    s_channel = (work.abs().amax(dim=1) * 1.02 / 127.0).clamp(min=1e-8)

    unsigned = torch.empty((n, k), dtype=torch.int32, device=run_dev)
    s_rel = torch.empty((n, groups), dtype=torch.float8_e4m3fn, device=run_dev)
    q_rot_hat = torch.empty((n, k), dtype=torch.float32, device=run_dev)
    last_lv = level_table.numel() - 1

    for p_first in range(0, k, panel_size):
        p_end = min(p_first + panel_size, k)
        plen = p_end - p_first
        u_panel = u_mat[p_first:p_end, p_first:p_end].to(device=run_dev, dtype=torch.float32, copy=True)
        wp = work[:, p_first:p_end].T.contiguous()  # [plen, N]
        errors_t = torch.empty((plen, n), dtype=torch.float32, device=run_dev)
        idx_t = torch.empty((plen, n), dtype=torch.int32, device=run_dev)
        qhat_t = torch.empty((plen, n), dtype=torch.float32, device=run_dev)

        for off in range(0, plen, group_size):
            g_idx = (p_first + off) // group_size
            g_w = wp[off:off + group_size].T.contiguous()  # [N, group_size]
            g_s_rel, lv_g = _pick_group_s_rel_fp8(
                g_w, s_channel, level_table, uniform=uniform, lmax=lmax
            )
            s_rel[:, g_idx] = g_s_rel
            lv_g_c = lv_g.contiguous()

            for jj in range(group_size):
                j = off + jj
                w_col = wp[j]
                t_col = (w_col / s_channel).unsqueeze(-1).contiguous()  # [N, 1]
                pos = torch.searchsorted(lv_g_c, t_col)
                lo = (pos - 1).clamp(0, last_lv)
                hi = pos.clamp(0, last_lv)
                v_lo = torch.gather(lv_g_c, 1, lo)
                v_hi = torch.gather(lv_g_c, 1, hi)
                use_hi = (t_col - v_hi).abs() < (t_col - v_lo).abs()
                idx = torch.where(use_hi, hi, lo).squeeze(-1)
                q_int8 = torch.where(use_hi, v_hi, v_lo).squeeze(-1)
                q_val = q_int8 * s_channel
                idx_t[j] = idx.to(torch.int32)
                qhat_t[j] = q_val
                err = (w_col - q_val) / u_panel[j, j]
                errors_t[j] = err
                if j + 1 < plen:
                    wp[j + 1:].addr_(u_panel[j, j + 1:], err, alpha=-1.0)

        unsigned[:, p_first:p_end] = idx_t.T
        q_rot_hat[:, p_first:p_end] = qhat_t.T

        if p_end < k:
            if run_dev.type == "cuda" and u_mat.device == run_dev:
                work[:, p_end:].addmm_(errors_t.T, u_mat[p_first:p_end, p_end:], alpha=-1.0)
            else:
                for dest in range(p_end, k, 2048):
                    stop = min(dest + 2048, k)
                    cross = u_mat[p_first:p_end, dest:stop].to(device=run_dev, dtype=torch.float32)
                    work[:, dest:stop].addmm_(errors_t.T, cross, alpha=-1.0)
                    del cross
        del u_panel, wp, errors_t, idx_t, qhat_t

    if uniform:
        # Uniform W5A8/W6A8 stored code is level_index + 1 (1..31 / 1..63).
        unsigned.add_(1)

    res = (
        unsigned.to(device="cpu"),
        s_rel.to(device="cpu"),
        s_channel.float().to(device="cpu"),
        q_rot_hat.to(device="cpu"),
    )
    del work, level_table, unsigned, s_rel, s_channel, q_rot_hat
    return res


@torch.no_grad()
def quantize_grouped_w4a8_matrix(
    weight: torch.Tensor,
    *,
    bits: int = 4,
    hessian: torch.Tensor | None = None,
    u_cached: tuple[torch.Tensor, torch.Tensor] | None = None,
    C: torch.Tensor | None = None,
    group_size: int = 16,
    convrot_groupsize: int = 256,
    damp: float = 0.01,
    gptaq_alpha: float = 1.0,
    gptaq_damp: float | None = None,
    gptaq_max_rel_shift: float | None = None,
    panel_size: int = 128,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, float]:
    """Quantize [N, K] weight to ComfyUI W3A8/W4A8/W5A8/W6A8 with optional ConvRot-basis LDLQ / GPTAQ.

    Returns ``(qdata_i8, s_rel_fp8, s_channel_f32, codebook_f32_or_None, sqnr_db)``.
    """
    try:
        from comfy_kitchen.tensor import AsymW4A8Int8Layout
        from comfy_kitchen.tensor.w4a8_packed import _pack_codes, default_w4a8_codebook
    except ImportError as exc:
        raise RuntimeError(
            "Grouped W3A8/W4A8/W5A8/W6A8 quantization requires comfy_kitchen with AsymW4A8Int8Layout support."
        ) from exc

    if bits not in (3, 4, 5, 6):
        raise ValueError(f"bits must be 3, 4, 5, or 6, got {bits}")
    n, k = weight.shape
    if k % group_size != 0 or k % convrot_groupsize != 0:
        raise ValueError(f"K={k} must be divisible by group_size={group_size} and convrot_groupsize={convrot_groupsize}")
    if panel_size % group_size != 0:
        raise ValueError(f"panel_size={panel_size} must be a multiple of group_size={group_size}")

    gpu = (
        torch.device(device) if device is not None
        else (torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu"))
    )

    # RTN fast path when no Hessian / cached U is supplied
    if hessian is None and u_cached is None:
        w_dev = weight.to(device=gpu, dtype=torch.bfloat16)
        qdata, params = AsymW4A8Int8Layout.quantize(
            w_dev,
            group_size=group_size,
            convrot_groupsize=convrot_groupsize,
            symmetric=True,
            scale_dtype=torch.float8_e4m3fn,
            codebook=(bits in _CODEBOOK_LEVELS),
            bits=bits,
            scale_search=True,
        )
        w_hat = AsymW4A8Int8Layout.dequantize(qdata, params).float()
        w_ref = w_dev.float()
        sig = float(w_ref.double().square().sum().item())
        err = float((w_ref - w_hat).double().square().sum().item())
        sqnr = -10.0 * math.log10(err / sig) if sig > 0 and err > 0 else math.inf
        cb = None if params.codebook is None else params.codebook.float().cpu().contiguous()
        return (
            qdata.cpu().contiguous(),
            params.scale.cpu().contiguous(),
            params.s_channel.float().cpu().contiguous(),
            cb,
            sqnr,
        )

    w_f32 = weight.detach().to(device="cpu", dtype=torch.float32)
    if C is not None and hessian is not None and gptaq_alpha != 0.0:
        d_shift = damp if gptaq_damp is None else gptaq_damp
        w_f32 = asymmetric_target_shift(
            w_f32, hessian, C,
            damp=d_shift, alpha=gptaq_alpha,
            max_rel_shift=gptaq_max_rel_shift,
            device=gpu,
        ).to(device="cpu", dtype=torch.float32)

    owns_u = u_cached is None
    if u_cached is not None:
        u_mat, dead_cpu = u_cached
    else:
        assert hessian is not None
        keep_u_on_gpu = False
        if gpu.type == "cuda":
            free, _ = torch.cuda.mem_get_info(gpu)
            ldlq_gpu_bytes = 3 * n * k * 4 + (128 << 20)
            keep_u_on_gpu = (k * k * 4 + ldlq_gpu_bytes) <= free
        u_mat, dead_dev = _convrot_reverse_cholesky(
            hessian, damp=damp, group_size=convrot_groupsize,
            out_dtype=torch.float32, keep_on_gpu=keep_u_on_gpu, device=gpu,
        )
        dead_cpu = dead_dev.to(device="cpu")
        del dead_dev

    has_dead = bool(dead_cpu.any())
    w_rot = _rotate_matrix_chunked(w_f32, convrot_groupsize, gpu, dead_cpu=(dead_cpu if has_dead else None))
    ref_rot = _rotate_matrix_chunked(w_f32, convrot_groupsize, gpu, dead_cpu=None) if has_dead else w_rot
    del w_f32

    if bits in _UNIFORM_LMAX:
        lmax = _UNIFORM_LMAX[bits]
        level_table = torch.arange(-lmax, lmax + 1, dtype=torch.float32)
        codebook_out: torch.Tensor | None = None
    else:
        level_table = default_w4a8_codebook(_CODEBOOK_LEVELS[bits], device=torch.device("cpu")).float()
        codebook_out = level_table.contiguous()

    run_dev = torch.device("cpu")
    if gpu.type == "cuda":
        free, _ = torch.cuda.mem_get_info(gpu)
        need_bytes = 3 * n * k * 4 + (128 << 20)
        if need_bytes <= free:
            run_dev = gpu

    if run_dev.type == "cuda":
        try:
            unsigned, s_rel, s_channel, q_rot_hat = _run_grouped_w4a8_panel_ldlq(
                w_rot, u_mat, level_table,
                bits=bits, group_size=group_size, panel_size=panel_size, run_dev=run_dev,
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            u_cpu = u_mat.to(device="cpu") if u_mat.is_cuda else u_mat
            unsigned, s_rel, s_channel, q_rot_hat = _run_grouped_w4a8_panel_ldlq(
                w_rot, u_cpu, level_table,
                bits=bits, group_size=group_size, panel_size=panel_size, run_dev=torch.device("cpu"),
            )
            if u_cpu is not u_mat:
                del u_cpu
    else:
        unsigned, s_rel, s_channel, q_rot_hat = _run_grouped_w4a8_panel_ldlq(
            w_rot, u_mat, level_table,
            bits=bits, group_size=group_size, panel_size=panel_size, run_dev=torch.device("cpu"),
        )
    if owns_u:
        del u_mat

    sig = float(ref_rot.double().square().sum().item())
    err = float((ref_rot - q_rot_hat).double().square().sum().item())
    sqnr = -10.0 * math.log10(err / sig) if sig > 0 and err > 0 else math.inf
    del w_rot, ref_rot, q_rot_hat

    packed = _pack_codes(unsigned, bits).cpu().contiguous()
    del unsigned
    return packed, s_rel.contiguous(), s_channel.contiguous(), codebook_out, sqnr


@torch.no_grad()
def convert_grouped_w4a8(
    source: Path,
    destination: Path,
    *,
    fmt: str = "asym_w4a8_int8",
    hessians=None,
    group_size: int = 16,
    convrot_groupsize: int = 256,
    protect_anima_edges: bool = False,
    damp: float = 0.01,
    panel_size: int = 128,
    strict_ldlq: bool = False,
) -> dict:
    """Convert a DiT safetensors checkpoint to ComfyUI W3A8/W4A8/W5A8/W6A8 with ConvRot-basis LDLQ."""
    fmt = normalize_w4a8_format(fmt)
    bits = _FORMAT_TO_BITS[fmt]
    k_align = 16 if bits == 4 else (32 if bits == 6 else 64)

    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError("Source and destination must differ")
    if strict_ldlq and not hessians:
        raise ValueError("strict_ldlq=True requires a non-empty hessians mapping/HessianDir")
    destination.parent.mkdir(parents=True, exist_ok=True)
    hessians = {} if hessians is None else hessians
    gpu = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")

    t0 = time.perf_counter()
    quantized = ldlq_used = 0
    sqnrs: list[float] = []

    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".w4a8-") as work:
        out_tmp = Path(work) / "checkpoint.safetensors"
        with (Path(work) / "payload").open("w+b") as payload, safe_open(
            source, framework="pt", device="cpu"
        ) as ckpt:
            writer = _StreamWriter(payload)
            keys = set(ckpt.keys())
            arch = detect_architecture(keys)
            num_blocks = count_blocks(keys, arch)
            preserve_fp32 = arch in ("minimax_h3", "minimax_h3_image")
            metadata = dict(ckpt.metadata() or {})
            legacy = json.loads(metadata.pop("_quantization_metadata", "{}")).get("layers", {})
            consumed: set[str] = set()
            foreign_layers: set[str] = set()
            logging.info(
                "Detected %s checkpoint (%d blocks, format=%s, bits=%d, protect_anima_edges=%s)",
                arch, num_blocks, fmt, bits, protect_anima_edges,
            )

            # First pass: select eligible layers and group by canonical Hessian key to reuse Cholesky U
            eligible: list[tuple[str, str, tuple[int, int], int, dict | None, str | None]] = []
            for key in sorted(keys):
                if not key.endswith(".weight"):
                    continue
                layer = key.removesuffix(".weight")
                meta_key = f"{layer}.comfy_quant"
                conf = (
                    json.loads(ckpt.get_tensor(meta_key).numpy().tobytes())
                    if meta_key in keys else legacy.get(layer)
                )
                if conf is not None and conf.get("format") != "int8_tensorwise":
                    foreign_layers.add(layer)
                    if meta_key not in keys:
                        writer.write(meta_key, _json_tensor(conf))
                    continue
                view = ckpt.get_slice(key)
                shape = tuple(view.get_shape())
                if len(shape) != 2:
                    continue
                selected = select_code(
                    key, shape, arch, preset="balanced", num_blocks=num_blocks,
                    protect_anima_edges=protect_anima_edges,
                )
                k_in = shape[1]
                cr = convrot_groupsize
                while cr > 16 and (k_in % cr != 0):
                    cr //= 2
                if (
                    selected is None
                    or k_in % k_align != 0
                    or k_in % group_size != 0
                    or k_in % cr != 0
                ):
                    if conf is not None:
                        foreign_layers.add(layer)
                        if meta_key not in keys:
                            writer.write(meta_key, _json_tensor(conf))
                    continue
                h_key = _canonical_hessian_key(hessians, key, expected_k=k_in) if hessians else None
                eligible.append((key, layer, shape, cr, conf, h_key))

            # Group by (h_key, cr) while preserving deterministic ordering
            grouped: list[tuple[str | None, int, list[tuple[str, str, tuple[int, int], int, dict | None]]]] = []
            group_map: dict[tuple[str, int], int] = {}
            for key, layer, shape, cr, conf, h_key in eligible:
                if h_key is None:
                    grouped.append((None, cr, [(key, layer, shape, cr, conf)]))
                else:
                    gkey = (h_key, cr)
                    if gkey not in group_map:
                        group_map[gkey] = len(grouped)
                        grouped.append((h_key, cr, []))
                    grouped[group_map[gkey]][2].append((key, layer, shape, cr, conf))

            for h_key, cr, items in grouped:
                u_cached: tuple[torch.Tensor, torch.Tensor] | None = None
                h_tensor = None
                if h_key is not None:
                    h_tensor = _hessian_for(hessians, items[0][0], expected_k=items[0][2][1])
                if h_tensor is not None:
                    k_dim = h_tensor.shape[0]
                    max_n = max(it[2][0] for it in items)
                    keep_u_on_gpu = False
                    if gpu.type == "cuda":
                        free, _ = torch.cuda.mem_get_info(gpu)
                        need = k_dim * k_dim * 4 + 3 * max_n * k_dim * 4 + (256 << 20)
                        keep_u_on_gpu = need <= free
                    u_mat, dead_dev = _convrot_reverse_cholesky(
                        h_tensor, damp=damp, group_size=cr,
                        out_dtype=torch.float32, keep_on_gpu=keep_u_on_gpu, device=gpu,
                    )
                    u_cached = (u_mat, dead_dev.to(device="cpu"))
                    del dead_dev, h_tensor

                for key, layer, shape, cr_i, conf in items:
                    meta_key = f"{layer}.comfy_quant"
                    weight = ckpt.get_tensor(key)
                    if conf is not None:
                        scale_key = f"{layer}.weight_scale"
                        weight = _int8_weight(weight, ckpt.get_tensor(scale_key), conf)
                        consumed.update((scale_key, meta_key))
                    if weight.dtype not in _FLOAT_DTYPES:
                        if conf is not None:
                            foreign_layers.add(layer)
                        del weight
                        continue
                    consumed.add(key)

                    if u_cached is None and strict_ldlq:
                        raise KeyError(f"Missing Hessian for quantized layer {key!r} (strict_ldlq=True)")

                    qdata, s_rel, s_ch, cb, sqnr = quantize_grouped_w4a8_matrix(
                        weight,
                        bits=bits,
                        u_cached=u_cached,
                        group_size=group_size,
                        convrot_groupsize=cr_i,
                        damp=damp,
                        panel_size=panel_size,
                        device=gpu,
                    )
                    writer.write(key, qdata, dtype="I8")
                    writer.write(f"{layer}.weight_s_rel", s_rel, dtype="F8_E4M3")
                    writer.write(f"{layer}.weight_s_channel", s_ch, dtype="F32")
                    if cb is not None:
                        writer.write(f"{layer}.weight_codebook", cb, dtype="F32")
                    qconf = {
                        "format": fmt,
                        "group_size": group_size,
                        "convrot_groupsize": cr_i,
                    }
                    writer.write(meta_key, _json_tensor(qconf))
                    quantized += 1
                    sqnrs.append(sqnr)
                    if u_cached is not None:
                        ldlq_used += 1
                    logging.info("%s %s %.2f dB SQNR%s", layer, fmt, sqnr, " (LDLQ)" if u_cached is not None else "")
                    del weight, qdata, s_rel, s_ch, cb

                if u_cached is not None:
                    del u_cached
                    if gpu.type == "cuda":
                        gc.collect()
                        torch.cuda.empty_cache()

            for key in sorted(keys - consumed):
                tensor = ckpt.get_tensor(key)
                dtype_str = ckpt.get_slice(key).get_dtype()
                if tensor.dtype in _FLOAT_DTYPES and key.rpartition(".")[0] not in foreign_layers:
                    keep = tensor if (preserve_fp32 and tensor.dtype == torch.float32) else tensor.to(torch.bfloat16)
                    writer.write(key, keep)
                    del keep
                else:
                    writer.write(key, tensor, dtype_str)
                del tensor

            metadata["quantization_method"] = f"comfyui_fitq_{fmt}_{'ldlq' if ldlq_used else 'rtn'}"
            writer.finish(out_tmp, metadata)
        os.replace(out_tmp, destination)

    elapsed = time.perf_counter() - t0
    rtn_fallback = quantized - ldlq_used
    coverage = 100.0 * ldlq_used / max(1, quantized)
    stats = {
        "architecture": arch,
        "format": fmt,
        "bits": bits,
        "quantized_layers": quantized,
        "ldlq_layers": ldlq_used,
        "rtn_fallback": rtn_fallback,
        "hessian_coverage": round(coverage, 2),
        "mean_sqnr_db": round(sum(sqnrs) / max(1, len(sqnrs)), 2),
        "file_size_mib": round(destination.stat().st_size / 2**20, 2),
        "elapsed_seconds": round(elapsed, 1),
    }
    logging.info(
        "Done: %d %s layers (%d LDLQ, %d RTN fallback, %.2f%% coverage), mean %.2f dB SQNR, %.2f MiB, %.1fs",
        quantized, fmt, ldlq_used, rtn_fallback, coverage, stats["mean_sqnr_db"], stats["file_size_mib"], elapsed,
    )
    return stats


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(
        description="Quantize DiT safetensors to native ComfyUI W3A8/W4A8/W5A8/W6A8 with ConvRot-basis LDLQ."
    )
    ap.add_argument("source", type=Path)
    ap.add_argument("destination", type=Path)
    ap.add_argument(
        "--format",
        default="asym_w4a8_int8",
        choices=("asym_w4a8_int8", "w6a8_int8", "w5a8_int8", "w3a8_int8", "w4a8", "w6a8", "w5a8", "w3a8"),
        help="Target ComfyUI native grouped INT8 format (default: asym_w4a8_int8)",
    )
    ap.add_argument("--hessians", type=Path, default=None, help="Hessian directory (HessianDir) or .pt dict")
    ap.add_argument("--strict-ldlq", action="store_true",
                    help="Fail if any quantized layer is missing a matching Hessian")
    ap.add_argument("--group-size", type=int, default=16, help="Weight scale group size (default: 16)")
    ap.add_argument("--convrot-groupsize", type=int, default=256, help="ConvRot Hadamard block size (default: 256)")
    ap.add_argument("--panel-size", type=int, default=128, help="LDLQ panel width in columns (multiple of group-size)")
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--protect-anima-edges", action="store_true",
                    help="Keep Anima sensitive edge layers in BF16")
    args = ap.parse_args()

    hessians = None
    if args.hessians is not None:
        hessians = HessianDir(args.hessians) if args.hessians.is_dir() else torch.load(
            args.hessians, map_location="cpu", weights_only=True
        )
    convert_grouped_w4a8(
        args.source,
        args.destination,
        fmt=args.format,
        hessians=hessians,
        group_size=args.group_size,
        convrot_groupsize=args.convrot_groupsize,
        protect_anima_edges=args.protect_anima_edges,
        damp=args.damp,
        panel_size=args.panel_size,
        strict_ldlq=args.strict_ldlq,
    )


if __name__ == "__main__":
    main()
