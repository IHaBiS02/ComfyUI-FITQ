#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 IHaBiS02 / comfyui-fitq contributors
# `_regular_hadamard` and `_convrot_rotate_cols` adapted from Comfy-Org/comfy-kitchen
# (comfy_kitchen/tensor/int8_utils.py, Copyright 2025 Comfy Org, Apache-2.0).
"""Offline INT8-ConvRot (group=256, per-row) quantizer with rotated-basis LDLQ/GPTQ.

Produces ComfyUI / comfy_kitchen / rtx3050-comfy-opt compatible safetensors
checkpoints with `format="int8_tensorwise", per_row=True, convrot=True, convrot_groupsize=256`.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
from pathlib import Path
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from safetensors import safe_open

from fitq_comfy.quantizer.calibrate import HessianDir
from fitq_comfy.quantizer.convert import _StreamWriter, _hessian_for, _int8_weight, _json_tensor
from fitq_comfy.quantizer.dit_profiles import count_blocks, detect_architecture, select_code
from fitq_comfy.quantizer.ldlq import asymmetric_target_shift, prepare_hessian

_FLOAT_DTYPES = {torch.float32, torch.float16, torch.bfloat16}


def _regular_hadamard(group_size: int, dtype: torch.dtype = torch.float64, device="cpu") -> torch.Tensor:
    """Exact normalized Regular Hadamard matrix used by ConvRot (power of 4)."""
    if group_size < 4 or (group_size & (group_size - 1)) != 0 or (group_size.bit_length() - 1) % 2 != 0:
        raise ValueError(f"ConvRot Regular Hadamard group_size must be a power of 4, got {group_size}")
    h4 = torch.tensor(
        [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
        dtype=dtype, device=device,
    )
    h = h4
    cur = 4
    while cur < group_size:
        h = torch.kron(h, h4)
        cur *= 4
    return h / math.sqrt(group_size)


def _convrot_rotate_cols(mat: torch.Tensor, h_reg: torch.Tensor, group_size: int) -> torch.Tensor:
    """Right-multiply each block of group_size columns by h_reg.T (matches comfy_kitchen._rotate_weight)."""
    rows, cols = mat.shape
    return torch.matmul(mat.reshape(rows, cols // group_size, group_size), h_reg.T).reshape(rows, cols)


def _convrot_reverse_cholesky(
    hessian: torch.Tensor,
    damp: float,
    group_size: int,
    *,
    out_dtype: torch.dtype = torch.float64,
    keep_on_gpu: bool = False,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute inverse reverse Cholesky U in the exact ConvRot Regular Hadamard basis."""
    if device is not None:
        gpu = torch.device(device)
    else:
        gpu = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")

    def factor(dev: torch.device, solve_dtype: torch.dtype):
        h, dead = prepare_hessian(hessian, damp=damp, device=dev)
        if solve_dtype != torch.float64:
            h = h.to(dtype=solve_dtype)
        prev_mm = torch.backends.cuda.matmul.allow_tf32
        prev_cudnn = torch.backends.cudnn.allow_tf32
        if dev.type == "cuda" and solve_dtype == torch.float32:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        try:
            h_reg = _regular_hadamard(group_size, dtype=solve_dtype, device=dev)
            # Rotate both column and row bases: H_rot = B H B^T where B = block_diag(h_reg)
            h = _convrot_rotate_cols(h, h_reg, group_size)
            h = _convrot_rotate_cols(h.T, h_reg, group_size).T
            chol = torch.linalg.cholesky(h.flip((0, 1)))
            del h
            eye = torch.eye(chol.shape[0], dtype=solve_dtype, device=dev)
            inv = torch.linalg.solve_triangular(chol, eye, upper=False)
            del chol, eye
            target_dev = dev if (keep_on_gpu and dev.type == "cuda") else torch.device("cpu")
            u_out = inv.flip((0, 1)).to(device=target_dev, dtype=out_dtype)
            del inv
            if solve_dtype != torch.float64 and not torch.isfinite(u_out).all():
                raise torch.linalg.LinAlgError("FP32 convrot reverse_cholesky produced non-finite inverse")
            return u_out, dead.to(device=target_dev)
        finally:
            if dev.type == "cuda" and solve_dtype == torch.float32:
                torch.backends.cuda.matmul.allow_tf32 = prev_mm
                torch.backends.cudnn.allow_tf32 = prev_cudnn

    if gpu.type == "cuda":
        free, _ = torch.cuda.mem_get_info(gpu)
        if damp >= 1e-3 and 6 * hessian.numel() * 4 + hessian.numel() * 8 + (128 << 20) <= free:
            try:
                return factor(gpu, torch.float32)
            except (torch.linalg.LinAlgError, torch.cuda.OutOfMemoryError):
                torch.cuda.empty_cache()
        free, _ = torch.cuda.mem_get_info(gpu)
        if 8 * hessian.numel() * 8 + (128 << 20) <= free:
            try:
                return factor(gpu, torch.float64)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
    return factor(torch.device("cpu"), torch.float64)


@torch.no_grad()
def dequantize_int8_convrot(
    q_i8: torch.Tensor,
    scale: torch.Tensor,
    *,
    group_size: int = 256,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Inverse-rotate INT8-ConvRot weight back to standard linear weight basis [N, K]."""
    dev = torch.device(device) if device is not None else q_i8.device
    h_reg = _regular_hadamard(group_size, dtype=torch.float32, device=dev)
    w_rot = q_i8.to(device=dev, dtype=torch.float32) * scale.to(device=dev, dtype=torch.float32)
    # _regular_hadamard is symmetric orthogonal (H_reg == H_reg.T, H_reg @ H_reg = I).
    return _convrot_rotate_cols(w_rot, h_reg, group_size).to(dtype=dtype)


def _rotate_matrix_chunked(
    mat_cpu: torch.Tensor,
    group_size: int,
    compute_dev: torch.device,
    *,
    dead_cpu: torch.Tensor | None = None,
    row_chunk: int = 2048,
) -> torch.Tensor:
    """Rotate [N, K] FP32 matrix in ConvRot blocks, using CUDA row-chunks when available."""
    n, k = mat_cpu.shape
    if compute_dev.type != "cuda":
        h_reg = _regular_hadamard(group_size, dtype=torch.float32, device="cpu")
        src = mat_cpu.masked_fill(dead_cpu, 0.0) if dead_cpu is not None else mat_cpu
        return _convrot_rotate_cols(src, h_reg, group_size)
    try:
        h_reg = _regular_hadamard(group_size, dtype=torch.float32, device=compute_dev)
        dead_dev = dead_cpu.to(device=compute_dev) if dead_cpu is not None else None
        out = torch.empty((n, k), dtype=torch.float32, device="cpu")
        for start in range(0, n, row_chunk):
            stop = min(start + row_chunk, n)
            blk = mat_cpu[start:stop].to(device=compute_dev, dtype=torch.float32)
            if dead_dev is not None:
                blk.masked_fill_(dead_dev, 0.0)
            out[start:stop] = _convrot_rotate_cols(blk, h_reg, group_size).to(device="cpu")
        return out
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        h_reg = _regular_hadamard(group_size, dtype=torch.float32, device="cpu")
        src = mat_cpu.masked_fill(dead_cpu, 0.0) if dead_cpu is not None else mat_cpu
        return _convrot_rotate_cols(src, h_reg, group_size)


def _run_int8_panel_ldlq(
    w_rot_cpu: torch.Tensor,
    scale_cpu: torch.Tensor,
    u_mat: torch.Tensor,
    run_dev: torch.device,
    panel_size: int,
) -> torch.Tensor:
    """Run panel-blocked column LDLQ for INT8 on run_dev (CUDA or CPU) using contiguous panels."""
    n, k = w_rot_cpu.shape
    work = w_rot_cpu.to(device=run_dev, dtype=torch.float32, copy=True)
    scale_1d = scale_cpu[:, 0].to(device=run_dev, dtype=torch.float32)
    q_dev = torch.empty((n, k), dtype=torch.int8, device=run_dev)
    for first in range(0, k, panel_size):
        end = min(first + panel_size, k)
        plen = end - first
        u_panel = u_mat[first:end, first:end].to(device=run_dev, dtype=torch.float32, copy=True)
        # Transpose panel to [plen, N] contiguous so every column op and rank-1 addr_ is coalesced.
        wp = work[:, first:end].T.contiguous()
        errors_t = torch.empty((plen, n), dtype=torch.float32, device=run_dev)
        q_panel_t = torch.empty((plen, n), dtype=torch.int8, device=run_dev)
        for j in range(plen):
            w_col = wp[j]
            q_col = torch.clamp(torch.round(w_col / scale_1d), -127.0, 127.0)
            q_panel_t[j] = q_col.to(torch.int8)
            err = (w_col - q_col * scale_1d) / u_panel[j, j]
            errors_t[j] = err
            if j + 1 < plen:
                wp[j + 1:].addr_(u_panel[j, j + 1:], err, alpha=-1.0)
        q_dev[:, first:end] = q_panel_t.T
        if end < k:
            if run_dev.type == "cuda" and u_mat.device == run_dev:
                work[:, end:].addmm_(errors_t.T, u_mat[first:end, end:], alpha=-1.0)
            else:
                for dest in range(end, k, 1024):
                    stop = min(dest + 1024, k)
                    cross = u_mat[first:end, dest:stop].to(device=run_dev, dtype=torch.float32)
                    work[:, dest:stop].addmm_(errors_t.T, cross, alpha=-1.0)
                    del cross
        del u_panel, wp, errors_t, q_panel_t
    q_cpu = q_dev.to(device="cpu")
    del work, scale_1d, q_dev
    return q_cpu


@torch.no_grad()
def quantize_int8_convrot_matrix(
    weight: torch.Tensor,
    *,
    hessian: torch.Tensor | None = None,
    C: torch.Tensor | None = None,
    group_size: int = 256,
    damp: float = 0.01,
    gptaq_alpha: float = 1.0,
    gptaq_damp: float | None = None,
    gptaq_max_rel_shift: float | None = None,
    panel_size: int = 128,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Quantize [N, K] weight to INT8-ConvRot (group_size=256), with optional LDLQ / GPTAQ."""
    n, k = weight.shape
    if k % group_size != 0:
        raise ValueError(f"K={k} must be divisible by convrot group_size={group_size}")
    if C is not None and hessian is None:
        raise ValueError("Asymmetric GPTAQ shift (C) requires hessian (H_hat)")

    gpu = (
        torch.device(device)
        if device is not None
        else (torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu"))
    )

    w_f32 = weight.detach().to(device="cpu", dtype=torch.float32)
    if C is not None and gptaq_alpha != 0.0:
        w_f32 = asymmetric_target_shift(
            w_f32,
            hessian,
            C,
            damp=damp if gptaq_damp is None else gptaq_damp,
            alpha=gptaq_alpha,
            max_rel_shift=gptaq_max_rel_shift,
            device=gpu,
        ).to(device="cpu", dtype=torch.float32)

    ldlq_gpu_bytes = n * k * 5 + 2 * panel_size * n * 4 + (512 << 20)
    U = dead_cpu = None
    has_dead = False
    if hessian is not None:
        keep_u_on_gpu = False
        if gpu.type == "cuda":
            free, _ = torch.cuda.mem_get_info(gpu)
            # Keep FP32 U on GPU when U + work + q + panel buffers fit comfortably.
            keep_u_on_gpu = (k * k * 4 + ldlq_gpu_bytes + (256 << 20)) <= free
        U, dead = _convrot_reverse_cholesky(
            hessian,
            damp=damp,
            group_size=group_size,
            out_dtype=torch.float32,
            keep_on_gpu=keep_u_on_gpu,
            device=gpu,
        )
        dead_cpu = dead.to(device="cpu")
        has_dead = bool(dead_cpu.any())
        del dead

    if has_dead:
        w_rot = _rotate_matrix_chunked(w_f32, group_size, gpu, dead_cpu=dead_cpu)
        ref_rot = _rotate_matrix_chunked(w_f32, group_size, gpu, dead_cpu=None)
    else:
        w_rot = _rotate_matrix_chunked(w_f32, group_size, gpu, dead_cpu=None)
        ref_rot = w_rot
    del w_f32

    amax = w_rot.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
    scale = (amax / 127.0).to(torch.float32)  # [N, 1]

    if U is None:
        q = torch.clamp(torch.round(w_rot / scale), -127, 127).to(torch.int8)
    else:
        ldlq_dev = torch.device("cpu")
        if gpu.type == "cuda":
            free, _ = torch.cuda.mem_get_info(gpu)
            if ldlq_gpu_bytes <= free:
                ldlq_dev = gpu
        if ldlq_dev.type == "cuda":
            try:
                q = _run_int8_panel_ldlq(w_rot, scale, U, ldlq_dev, panel_size)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if U.is_cuda:
                    U = U.to(device="cpu")
                    torch.cuda.empty_cache()
                q = _run_int8_panel_ldlq(w_rot, scale, U, torch.device("cpu"), panel_size)
        else:
            if U.is_cuda:
                U = U.to(device="cpu")
                torch.cuda.empty_cache()
            q = _run_int8_panel_ldlq(w_rot, scale, U, torch.device("cpu"), panel_size)
        del U

    # Compute rotated-basis SQNR against unmasked rotated weights
    sig = 0.0
    err = 0.0
    if gpu.type == "cuda":
        try:
            for start in range(0, n, 1024):
                stop = min(start + 1024, n)
                ref_blk = ref_rot[start:stop].to(device=gpu, dtype=torch.float32)
                q_blk = q[start:stop].to(device=gpu, dtype=torch.float32)
                sc_blk = scale[start:stop].to(device=gpu, dtype=torch.float32)
                sig += ref_blk.double().square().sum().item()
                err += (ref_blk - q_blk * sc_blk).double().square().sum().item()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            recon = q.float() * scale
            sig = ref_rot.double().square().sum().item()
            err = (ref_rot - recon).double().square().sum().item()
    else:
        recon = q.float() * scale
        sig = ref_rot.double().square().sum().item()
        err = (ref_rot - recon).double().square().sum().item()
    sqnr = -10.0 * math.log10(err / sig) if sig > 0 and err > 0 else math.inf
    return q.contiguous(), scale.contiguous(), sqnr


@torch.no_grad()
def convert_int8_convrot(
    source: Path,
    destination: Path,
    *,
    hessians=None,
    group_size: int = 256,
    protect_anima_edges: bool = False,
    damp: float = 0.01,
    strict_ldlq: bool = False,
) -> dict:
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError("Source and destination must differ")
    if strict_ldlq and not hessians:
        raise ValueError("strict_ldlq=True requires a non-empty hessians mapping/HessianDir")
    destination.parent.mkdir(parents=True, exist_ok=True)
    hessians = {} if hessians is None else hessians
    t0 = time.perf_counter()
    quantized = ldlq_used = 0

    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".i8cr-") as work:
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
            consumed = set()
            foreign_layers = set()
            logging.info("Detected %s checkpoint (%d blocks, protect_anima_edges=%s)", arch, num_blocks, protect_anima_edges)

            for key in sorted(keys):
                if not key.endswith(".weight"):
                    continue
                layer = key.removesuffix(".weight")
                meta_key = f"{layer}.comfy_quant"
                conf = (json.loads(ckpt.get_tensor(meta_key).numpy().tobytes())
                        if meta_key in keys else legacy.get(layer))
                if conf is not None and conf.get("format") != "int8_tensorwise":
                    foreign_layers.add(layer)
                    if meta_key not in keys:
                        writer.write(meta_key, _json_tensor(conf))
                    continue
                view = ckpt.get_slice(key)
                shape = tuple(view.get_shape())
                selected = select_code(
                    key, shape, arch, preset="balanced", num_blocks=num_blocks,
                    protect_anima_edges=protect_anima_edges,
                )
                if selected is None or shape[1] % group_size != 0:
                    if conf is not None:
                        foreign_layers.add(layer)
                        if meta_key not in keys:
                            writer.write(meta_key, _json_tensor(conf))
                    continue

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

                h = _hessian_for(hessians, key, expected_k=shape[1])
                if h is None and strict_ldlq:
                    raise KeyError(f"Missing Hessian for quantized layer {key!r} (strict_ldlq=True)")
                q, scale, sqnr = quantize_int8_convrot_matrix(
                    weight, hessian=h, group_size=group_size, damp=damp
                )
                writer.write(key, q, dtype="I8")
                writer.write(f"{layer}.weight_scale", scale, dtype="F32")
                qconf = {
                    "format": "int8_tensorwise",
                    "per_row": True,
                    "convrot": True,
                    "convrot_groupsize": group_size,
                }
                if conf is not None and conf.get("full_precision_matrix_mult"):
                    qconf["full_precision_matrix_mult"] = True
                writer.write(meta_key, _json_tensor(qconf))
                quantized += 1
                if h is not None:
                    ldlq_used += 1
                logging.info("%s int8_convrot %.2f dB SQNR%s", layer, sqnr, " (LDLQ)" if h is not None else "")
                del weight, q, scale, h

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
            writer.finish(out_tmp, metadata)
        os.replace(out_tmp, destination)

    elapsed = time.perf_counter() - t0
    rtn_fallback = quantized - ldlq_used
    coverage = 100.0 * ldlq_used / max(1, quantized)
    stats = {
        "architecture": arch,
        "quantized_layers": quantized,
        "ldlq_layers": ldlq_used,
        "rtn_fallback": rtn_fallback,
        "hessian_coverage": round(coverage, 2),
        "file_size_mib": round(destination.stat().st_size / 2**20, 2),
        "elapsed_seconds": round(elapsed, 1),
    }
    logging.info(
        "Done: %d int8_convrot layers (%d LDLQ, %d RTN fallback, %.2f%% coverage), %.2f MiB, %.1fs",
        quantized, ldlq_used, rtn_fallback, coverage, stats["file_size_mib"], elapsed,
    )
    return stats


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description="Quantize DiT safetensors to INT8-ConvRot with LDLQ/GPTQ.")
    ap.add_argument("source", type=Path)
    ap.add_argument("destination", type=Path)
    ap.add_argument("--hessians", type=Path, default=None, help="Hessian directory (HessianDir) or .pt dict")
    ap.add_argument("--strict-ldlq", action="store_true",
                    help="Fail if any quantized layer is missing a matching Hessian")
    ap.add_argument("--group-size", type=int, default=256)
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--protect-anima-edges", action="store_true",
                    help="Keep Anima blocks.0/27 and blocks.1..3.mlp in BF16 (default: quantize all blocks!)")
    args = ap.parse_args()

    hessians = None
    if args.hessians is not None:
        hessians = HessianDir(args.hessians) if args.hessians.is_dir() else torch.load(
            args.hessians, map_location="cpu", weights_only=True
        )
    convert_int8_convrot(
        args.source, args.destination,
        hessians=hessians, group_size=args.group_size,
        protect_anima_edges=args.protect_anima_edges, damp=args.damp,
        strict_ldlq=args.strict_ldlq,
    )


if __name__ == "__main__":
    main()
