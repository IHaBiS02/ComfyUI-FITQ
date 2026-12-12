#!/usr/bin/env python3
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


def _convrot_reverse_cholesky(hessian: torch.Tensor, damp: float, group_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute inverse reverse Cholesky U in the exact ConvRot Regular Hadamard basis."""
    gpu = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")

    def factor(dev: torch.device):
        h, dead = prepare_hessian(hessian, damp=damp, device=dev)
        h_reg = _regular_hadamard(group_size, dtype=torch.float64, device=dev)
        # Rotate both column and row bases: H_rot = B H B^T where B = block_diag(h_reg)
        h = _convrot_rotate_cols(h, h_reg, group_size)
        h = _convrot_rotate_cols(h.T, h_reg, group_size).T
        chol = torch.linalg.cholesky(h.flip((0, 1)))
        del h
        eye = torch.eye(chol.shape[0], dtype=torch.float64, device=dev)
        inv = torch.linalg.solve_triangular(chol, eye, upper=False)
        del chol, eye
        return inv.flip((0, 1)).to(device="cpu"), dead.to(device="cpu")

    if gpu.type == "cuda":
        free, _ = torch.cuda.mem_get_info(gpu)
        if 8 * hessian.numel() * 8 + (128 << 20) <= free:
            try:
                return factor(gpu)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
    return factor(torch.device("cpu"))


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
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Quantize [N, K] weight to INT8-ConvRot (group_size=256), with optional LDLQ / GPTAQ."""
    n, k = weight.shape
    if k % group_size != 0:
        raise ValueError(f"K={k} must be divisible by convrot group_size={group_size}")
    if C is not None and hessian is None:
        raise ValueError("Asymmetric GPTAQ shift (C) requires hessian (H_hat)")

    w_f32 = weight.detach().to(device="cpu", dtype=torch.float32)
    if C is not None and gptaq_alpha != 0.0:
        solve_dev = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
        w_f32 = asymmetric_target_shift(
            w_f32,
            hessian,
            C,
            damp=damp if gptaq_damp is None else gptaq_damp,
            alpha=gptaq_alpha,
            max_rel_shift=gptaq_max_rel_shift,
            device=solve_dev,
        ).to(device="cpu", dtype=torch.float32)
    h_reg32 = _regular_hadamard(group_size, dtype=torch.float32, device="cpu")
    U = dead = None
    if hessian is not None:
        U, dead = _convrot_reverse_cholesky(hessian, damp=damp, group_size=group_size)
        w_masked = w_f32.masked_fill(dead, 0.0)
        w_rot = _convrot_rotate_cols(w_masked, h_reg32, group_size)
        del w_masked
    else:
        w_rot = _convrot_rotate_cols(w_f32, h_reg32, group_size)

    ref_rot = _convrot_rotate_cols(w_f32, h_reg32, group_size) if hessian is not None else w_rot
    del w_f32

    amax = w_rot.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
    scale = (amax / 127.0).to(torch.float32)  # [N, 1]
    scale_1d = scale[:, 0]

    if U is None:
        q = torch.clamp(torch.round(w_rot / scale), -127, 127).to(torch.int8)
    else:
        work = w_rot.clone()
        q = torch.empty((n, k), dtype=torch.int8, device="cpu")
        for first in range(0, k, panel_size):
            end = min(first + panel_size, k)
            plen = end - first
            u_panel = U[first:end, first:end].to(device="cpu", dtype=torch.float32, copy=True)
            errors = torch.empty((n, plen), dtype=torch.float32, device="cpu")
            for j in range(plen):
                col = first + j
                w_col = work[:, col]
                q_col = torch.clamp(torch.round(w_col / scale_1d), -127.0, 127.0)
                q[:, col] = q_col.to(torch.int8)
                err = (w_col - q_col * scale_1d) / u_panel[j, j]
                errors[:, j] = err
                if j + 1 < plen:
                    work[:, col + 1:end].addr_(err, u_panel[j, j + 1:], alpha=-1.0)
            if end < k:
                for dest in range(end, k, 1024):
                    stop = min(dest + 1024, k)
                    cross = U[first:end, dest:stop].to(device="cpu", dtype=torch.float32)
                    work[:, dest:stop].addmm_(errors, cross, alpha=-1.0)
                    del cross
            del u_panel, errors
        del work, U

    # Compute rotated-basis SQNR against unmasked rotated weights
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
            logging.info("Detected %s checkpoint (%d blocks, protect_anima_edges=%s)", arch, num_blocks, protect_anima_edges)

            for key in sorted(keys):
                if not key.endswith(".weight"):
                    continue
                layer = key.removesuffix(".weight")
                meta_key = f"{layer}.comfy_quant"
                conf = (json.loads(ckpt.get_tensor(meta_key).numpy().tobytes())
                        if meta_key in keys else legacy.get(layer))
                view = ckpt.get_slice(key)
                shape = tuple(view.get_shape())
                selected = select_code(
                    key, shape, arch, preset="balanced", num_blocks=num_blocks,
                    protect_anima_edges=protect_anima_edges,
                )
                if selected is None or shape[1] % group_size != 0:
                    continue

                weight = ckpt.get_tensor(key)
                if conf is not None:
                    if conf.get("format") != "int8_tensorwise":
                        del weight
                        continue
                    scale_key = f"{layer}.weight_scale"
                    weight = _int8_weight(weight, ckpt.get_tensor(scale_key), conf)
                    consumed.update((scale_key, meta_key))
                if weight.dtype not in _FLOAT_DTYPES:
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
                if tensor.dtype in _FLOAT_DTYPES:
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
