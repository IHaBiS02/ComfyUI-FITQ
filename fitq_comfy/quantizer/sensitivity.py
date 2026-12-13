# SPDX-License-Identifier: Apache-2.0
# Algorithmic inspiration: 2-point FP32 floor-cancelling sensitivity & marginal-gain bit-budget
# solver from Morrowmake/fitq (Apache-2.0), adapted for Diffusion Transformers (DiTs).
"""DiT layer-wise 2-point FP32 sensitivity probing and optimal mixed-precision FITQ bit allocator."""
from __future__ import annotations

import heapq
import json
import logging
import math
from pathlib import Path
import time

from safetensors import safe_open
import torch

from ..encoder import quantize_matrix
from ..spec import CODE_SPECS
from .dit_profiles import count_blocks, detect_architecture, select_code

# Empirical rate-distortion anchor exponents per FITQ code (relative MSE scale vs 1.0 at t4).
# Used to interpolate full candidate curves from a fast 2-point (low_code, high_code) probe.
_CODE_BPW: dict[str, float] = {name: float(sp.bits) for name, sp in CODE_SPECS.items()}
_ORDERED_CODES: tuple[str, ...] = tuple(sorted(_CODE_BPW, key=lambda c: _CODE_BPW[c]))


def _rd_curve_from_2pt(
    err_low: float,
    err_high: float,
    low_code: str,
    high_code: str,
    allowed_codes: tuple[str, ...],
) -> dict[str, float]:
    """Interpolate a smooth, strictly convex log-linear distortion curve across `allowed_codes`.

    Floor-cancellation: subtracts any irreducible floor below `err_high` and clamps inverted
    probes (`err_low <= err_high`) to zero excess sensitivity (matching Morrowmake/fitq 2pt-fp32).
    """
    b_lo = _CODE_BPW[low_code]
    b_hi = _CODE_BPW[high_code]
    if b_hi <= b_lo:
        raise ValueError(f"high_code ({high_code}, {b_hi} bpw) must exceed low_code ({low_code}, {b_lo} bpw)")
    excess = max(0.0, float(err_low) - float(err_high))
    if excess <= 0.0:
        return {c: 0.0 for c in allowed_codes}
    # Exponential distortion model: D(b) = A * 2^(-alpha * (b - b_lo))
    # Default slope alpha = 1.65 (slightly below ideal 2.0 to reflect finite-beam / residual floors)
    # calibrated from ratio err_low / max(err_high, eps) when both are positive and well-ordered.
    if err_high > 1e-12 and err_low > err_high * 1.05:
        alpha = math.log2(err_low / err_high) / (b_hi - b_lo)
        alpha = max(0.8, min(2.4, alpha))
    else:
        alpha = 1.65
    # Anchor so D(b_lo) - D(b_hi) == excess exactly
    denom = max(1e-9, 1.0 - (2.0 ** (-alpha * (b_hi - b_lo))))
    a_scale = excess / denom
    return {c: a_scale * (2.0 ** (-alpha * (_CODE_BPW[c] - b_lo))) for c in allowed_codes}


@torch.no_grad()
def score_layer_hessian_2pt(
    weight: torch.Tensor,
    hessian: torch.Tensor | None = None,
    *,
    low_code: str = "t2p5",
    high_code: str = "t5",
    rot_in_max: int = 1024,
    beam: int = 32,
    device: torch.device | str | None = None,
) -> dict:
    """Measure floor-cancelled 2-point H-weighted distortion sensitivity for one [N, K] linear layer.

    When ``hessian`` is provided, computes exact ``tr(Delta H Delta^T) / tr(W H W^T)`` in the
    original basis for both ``low_code`` and ``high_code``. Without ``hessian``, falls back to
    unweighted relative Frobenius distortion ``||Delta||_F^2 / ||W||_F^2``.
    """
    from .. import cuda_rt
    from ..hadamard import inv_rotate_out

    n, k = weight.shape
    rot_cap = 1 << (rot_in_max.bit_length() - 1)
    rot_in = min(k & -k, rot_cap)
    gpu = (
        torch.device(device)
        if device is not None
        else (torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu"))
    )
    w_f32 = weight.detach().to(device=gpu, dtype=torch.float32)

    if hessian is not None:
        h_f32 = hessian.detach().to(device=gpu, dtype=torch.float32)
        h_f32 = 0.5 * (h_f32 + h_f32.T)
        sig = float((w_f32 * (w_f32 @ h_f32)).sum(dtype=torch.float64).item())
    else:
        h_f32 = None
        sig = float(w_f32.double().square().sum().item())
    sig = max(sig, 1e-12)

    errs: dict[str, float] = {}
    for c in (low_code, high_code):
        q = quantize_matrix(
            w_f32, c, H=None, rot_in=rot_in, rot_out=1, beam=beam,
            compute_device=gpu, output_device=gpu,
        )
        sp = CODE_SPECS[c]
        q_u8 = cuda_rt.dequant_u8(sp, q.streams, n, k)
        w_rot_hat = (q_u8.float() - sp.centre) * q.unit * q.s_row.float()[:, None]
        if q.rot_in > 1:
            w_hat = inv_rotate_out(w_rot_hat, q.sign_in, q.rot_in)
        else:
            w_hat = w_rot_hat
        diff = w_f32 - w_hat
        if h_f32 is not None:
            e_val = float((diff * (diff @ h_f32)).sum(dtype=torch.float64).item())
        else:
            e_val = float(diff.double().square().sum().item())
        errs[c] = max(0.0, e_val) / sig
        del q, q_u8, w_rot_hat, w_hat, diff

    sens = max(0.0, errs[low_code] - errs[high_code])
    return {
        "numel": int(n * k),
        "err_low": errs[low_code],
        "err_high": errs[high_code],
        "sensitivity": sens,
        "low_code": low_code,
        "high_code": high_code,
    }


@torch.no_grad()
def measure_dit_2pt_sensitivity(
    model: torch.nn.Module,
    forward_fn,
    *,
    select=None,
    low_code: str = "t2p5",
    high_code: str = "t5",
    rot_in_max: int = 1024,
    beam: int = 32,
) -> dict[str, dict]:
    """Live 2-point FP32 denoising output sensitivity probe on an instantiated DiT module.

    Runs ``forward_fn()`` once to record reference FP32 output ``y_ref``, then perturbs each
    selected linear layer at ``low_code`` and ``high_code`` to compute floor-cancelled output
    MSE sensitivity ``max(0, mse_low - mse_high)``.
    """
    from .. import cuda_rt
    from ..hadamard import inv_rotate_out
    from .calibrate import _is_linear_like

    y_ref = forward_fn().detach().float()
    ref_energy = max(float(y_ref.double().square().sum().item()), 1e-12)
    rot_cap = 1 << (rot_in_max.bit_length() - 1)
    results: dict[str, dict] = {}

    for name, module in model.named_modules():
        if not _is_linear_like(module):
            continue
        if select is not None and not select(name, module):
            continue
        w_param = module.weight
        if w_param is None or w_param.ndim != 2:
            continue
        n, k = w_param.shape
        if n % 16 != 0 or k % 32 != 0:
            continue
        orig_data = w_param.data.clone()
        gpu = orig_data.device if orig_data.is_cuda else (
            torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
        )
        rot_in = min(k & -k, rot_cap)
        mses: dict[str, float] = {}
        try:
            for c in (low_code, high_code):
                q = quantize_matrix(
                    orig_data.to(device=gpu, dtype=torch.float32),
                    c, H=None, rot_in=rot_in, rot_out=1, beam=beam,
                    compute_device=gpu, output_device=gpu,
                )
                sp = CODE_SPECS[c]
                q_u8 = cuda_rt.dequant_u8(sp, q.streams, n, k)
                w_rot_hat = (q_u8.float() - sp.centre) * q.unit * q.s_row.float()[:, None]
                w_hat = (
                    inv_rotate_out(w_rot_hat, q.sign_in, q.rot_in).to(orig_data.dtype)
                    if q.rot_in > 1 else w_rot_hat.to(orig_data.dtype)
                )
                w_param.data.copy_(w_hat.to(device=orig_data.device, dtype=orig_data.dtype))
                y_pert = forward_fn().detach().float()
                mses[c] = float((y_pert - y_ref).double().square().sum().item()) / ref_energy
                del q, q_u8, w_rot_hat, w_hat, y_pert
        finally:
            w_param.data.copy_(orig_data)

        results[name] = {
            "numel": int(n * k),
            "err_low": mses[low_code],
            "err_high": mses[high_code],
            "sensitivity": max(0.0, mses[low_code] - mses[high_code]),
            "low_code": low_code,
            "high_code": high_code,
        }
    return results


def solve_bit_budget(
    layer_stats: dict[str, dict],
    *,
    target_bpw: float = 4.0,
    allowed_codes: tuple[str, ...] = ("t2p5", "t3", "t3p5", "t4", "t5", "t6"),
    low_code: str = "t2p5",
    high_code: str = "t5",
) -> tuple[dict[str, str], dict]:
    """Allocate per-layer FITQ codes minimizing total distortion subject to average bpw <= target_bpw.

    Uses a convex marginal-gain-per-bit max-heap allocator (greedy on the upper convex hull of
    rate-distortion steps, provably optimal for convex log-linear layer curves).
    """
    codes = tuple(sorted(set(allowed_codes), key=lambda c: _CODE_BPW[c]))
    if not codes:
        raise ValueError("allowed_codes must be nonempty")
    for c in codes:
        if c not in CODE_SPECS:
            raise ValueError(f"Unknown FITQ code {c!r}")
    if not layer_stats:
        return {}, {"target_bpw": target_bpw, "achieved_bpw": 0.0, "histogram": {}}

    total_params = sum(int(st["numel"]) for st in layer_stats.values())
    if total_params <= 0:
        raise ValueError("Total parameter count must be positive")
    budget_bits = float(target_bpw) * float(total_params)

    # Start every layer at the lowest allowed code
    idx_map: dict[str, int] = {name: 0 for name in layer_stats}
    curves: dict[str, dict[str, float]] = {}
    used_bits = 0.0
    for name, st in layer_stats.items():
        numel = int(st["numel"])
        used_bits += numel * _CODE_BPW[codes[0]]
        if "errors" in st and all(c in st["errors"] for c in codes):
            curves[name] = {c: float(st["errors"][c]) for c in codes}
        else:
            curves[name] = _rd_curve_from_2pt(
                float(st.get("err_low", st.get("sensitivity", 0.0))),
                float(st.get("err_high", 0.0)),
                st.get("low_code", low_code),
                st.get("high_code", high_code),
                codes,
            )

    # Build max-heap of ( -marginal_gain_per_bit, layer_name, next_idx )
    heap: list[tuple[float, str, int]] = []
    for name, st in layer_stats.items():
        if len(codes) > 1:
            c0, c1 = codes[0], codes[1]
            dbits = int(st["numel"]) * (_CODE_BPW[c1] - _CODE_BPW[c0])
            dgain = max(0.0, curves[name][c0] - curves[name][c1])
            heapq.heappush(heap, (-(dgain / max(dbits, 1e-9)), name, 1))

    while heap:
        neg_rate, name, next_i = heapq.heappop(heap)
        cur_i = idx_map[name]
        if next_i != cur_i + 1:
            continue
        numel = int(layer_stats[name]["numel"])
        dbits = numel * (_CODE_BPW[codes[next_i]] - _CODE_BPW[codes[cur_i]])
        if used_bits + dbits <= budget_bits + 1e-6:
            idx_map[name] = next_i
            used_bits += dbits
            if next_i + 1 < len(codes):
                c_cur, c_nxt = codes[next_i], codes[next_i + 1]
                db2 = numel * (_CODE_BPW[c_nxt] - _CODE_BPW[c_cur])
                dg2 = max(0.0, curves[name][c_cur] - curves[name][c_nxt])
                heapq.heappush(heap, (-(dg2 / max(db2, 1e-9)), name, next_i + 1))

    code_map = {name: codes[i] for name, i in idx_map.items()}
    hist: dict[str, int] = {}
    for c in code_map.values():
        hist[c] = hist.get(c, 0) + 1
    achieved_bpw = used_bits / total_params
    summary = {
        "target_bpw": float(target_bpw),
        "achieved_bpw": round(achieved_bpw, 4),
        "total_params": int(total_params),
        "num_layers": len(code_map),
        "histogram": dict(sorted(hist.items(), key=lambda kv: _CODE_BPW[kv[0]])),
    }
    return code_map, summary


@torch.no_grad()
def allocate_checkpoint_codes(
    source: Path | str,
    *,
    hessians=None,
    target_bpw: float = 4.0,
    allowed_codes: tuple[str, ...] = ("t3", "t3p5", "t4", "t5", "t6"),
    low_code: str = "t2p5",
    high_code: str = "t5",
    rot_in_max: int = 1024,
    beam: int = 32,
    protect_anima_edges: bool = True,
    save_path: Path | str | None = None,
) -> tuple[dict[str, str], dict]:
    """Probe every quantizable layer in a DiT checkpoint with 2-point Hessian sensitivity and solve bit budget."""
    from .convert import _FLOAT_DTYPES, _hessian_for, _int8_weight

    source = Path(source)
    t0 = time.perf_counter()
    layer_stats: dict[str, dict] = {}
    with safe_open(source, framework="pt", device="cpu") as ckpt:
        keys = set(ckpt.keys())
        arch = detect_architecture(keys)
        num_blocks = count_blocks(keys, arch)
        metadata = dict(ckpt.metadata() or {})
        legacy = json.loads(metadata.pop("_quantization_metadata", "{}")).get("layers", {})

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
                continue
            view = ckpt.get_slice(key)
            sel = select_code(
                key, view.get_shape(), arch, preset="balanced", num_blocks=num_blocks,
                protect_anima_edges=protect_anima_edges,
            )
            if sel is None:
                continue
            w = ckpt.get_tensor(key)
            if conf is not None:
                w = _int8_weight(w, ckpt.get_tensor(f"{layer}.weight_scale"), conf)
            if w.dtype not in _FLOAT_DTYPES:
                continue
            h = _hessian_for(hessians, key, expected_k=w.shape[1]) if hessians else None
            st = score_layer_hessian_2pt(
                w, h, low_code=low_code, high_code=high_code, rot_in_max=rot_in_max, beam=beam,
            )
            layer_stats[key] = st
            del w, h

    code_map, summary = solve_bit_budget(
        layer_stats,
        target_bpw=target_bpw,
        allowed_codes=allowed_codes,
        low_code=low_code,
        high_code=high_code,
    )
    summary["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    summary["layers"] = layer_stats
    logging.info(
        "Auto-budget allocated %d layers -> %.3f bpw (target %.3f) in %.1fs: %s",
        summary["num_layers"], summary["achieved_bpw"], target_bpw,
        summary["elapsed_seconds"], summary["histogram"],
    )
    if save_path is not None:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"code_map": code_map, "summary": summary}, indent=2), encoding="utf-8")
    return code_map, summary
