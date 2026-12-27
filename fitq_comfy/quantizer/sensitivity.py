# SPDX-License-Identifier: Apache-2.0
# Algorithmic inspiration: 2-point FP32 floor-cancelling sensitivity & exact DP + boundary-swap
# bit-budget solver from Morrowmake/fitq (fitq/budget/solver.py, Apache-2.0), adapted for DiTs.
"""DiT layer-wise 2-point FP32 sensitivity probing and optimal mixed-precision FITQ 1.0/2.0 bit allocator."""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path
import time

import numpy as np
from safetensors import safe_open
import torch

from ..encoder import quantize_matrix
from ..spec import CODE_SPECS, CODE_SPECS_V2, is_v2_code
from .dit_profiles import count_blocks, detect_architecture, select_code

_CODE_BPW: dict[str, float] = {name: float(sp.bits) for name, sp in CODE_SPECS.items()}
_ORDERED_CODES: tuple[str, ...] = tuple(sorted(_CODE_BPW, key=lambda c: (_CODE_BPW[c], CODE_SPECS[c].code_id)))

# Measured unit-variance Gaussian MSE per FITQ 2.0 code (Morrowmake/fitq presets/codes_fitq20.json).
_EMPIRICAL_MSE_V2: dict[str, float] = {
    "fq0p5":  0.55206275,
    "fq0p75": 0.38616577,
    "fq1":    0.28281239,
    "fq1p25": 0.19334909,
    "fq1p5":  0.13896789,
    "fq1p75": 0.10022081,
    "fq2":    0.06989529,
    "fq2p5":  0.03553551,
    "fq3":    0.01837767,
    "fq3p5":  0.00919249,
    "fq4":    0.00450784,
    "fq4p5":  0.00230550,
    "fq5":    0.00116190,
    "fq5p5":  0.00059492,
    "fq6":    0.00029686,
}


def default_budget_codes(fitq_version: int = 1, target_bpw: float = 4.0) -> tuple[tuple[str, ...], str, str]:
    """Return (allowed_codes, low_code, high_code) tailored to fitq_version and target_bpw."""
    if fitq_version == 2:
        if target_bpw <= 2.0:
            return (
                ("fq1", "fq1p25", "fq1p5", "fq1p75", "fq2", "fq2p5", "fq3", "fq3p5", "fq4"),
                "fq1",
                "fq3p5",
            )
        if target_bpw <= 3.5:
            return (
                ("fq1p5", "fq1p75", "fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6"),
                "fq2",
                "fq5",
            )
        return (
            ("fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6"),
            "fq2",
            "fq5",
        )
    if fitq_version == 1:
        if target_bpw <= 2.75:
            return (("t2", "t2p5", "t3", "t3p5", "t4", "t5"), "t2", "t4")
        if target_bpw <= 3.5:
            return (("t2p5", "t3", "t3p5", "t4", "t5", "t6"), "t2p5", "t5")
        return (("t3", "t3p5", "t4", "t5", "t6"), "t2p5", "t5")
    raise ValueError(f"Unsupported fitq_version {fitq_version!r}; expected 1 or 2")


def layer_storage_bytes(
    shape: tuple[int, int] | list[int] | None,
    code: str,
    *,
    numel: int | None = None,
    rot_in: int = 1,
    rot_out: int = 1,
) -> int:
    """Exact encoded byte size for a FITQ 1.0 or 2.0 layer (streams + scales + signs).

    FITQ 2.0 uses FP32 row scales (4 B/row); FITQ 1.0 uses FP16 row scales (2 B/row).
    When ``shape`` is unavailable (e.g. legacy synthetic stats dicts with only ``numel``),
    falls back to nominal packed stream bytes ``round(numel * bits / 8)``.
    """
    spec = CODE_SPECS[code]
    if shape is not None and len(shape) == 2:
        n, k = int(shape[0]), int(shape[1])
        streams_b = (n // 16) * (k // 16) * 4 * spec.W
        scale_b = (4 if spec.version >= 2 else 2) * n
        sign_in_b = 4 * ((k + 31) // 32) if rot_in > 1 else 0
        sign_out_b = 4 * ((n + 31) // 32) if rot_out > 1 else 0
        return int(streams_b + scale_b + sign_in_b + sign_out_b)
    if numel is None:
        raise ValueError("Either shape or numel must be provided")
    return int(round(int(numel) * float(spec.bits) / 8.0))


def _rd_curve_from_2pt(
    err_low: float,
    err_high: float,
    low_code: str,
    high_code: str,
    allowed_codes: tuple[str, ...],
) -> dict[str, float]:
    """Interpolate a smooth, convex distortion curve across ``allowed_codes``.

    Floor-cancellation subtracts any irreducible floor below ``err_high`` and clamps inverted
    probes (``err_low <= err_high``) to zero excess sensitivity. For FITQ 2.0 codes, uses the
    measured Gaussian MSE ratios from ``codes_fitq20.json`` modulated by the layer's empirical
    2-point slope exponent; for FITQ 1.0 codes, uses the log-linear exponential RD model.
    """
    b_lo = _CODE_BPW[low_code]
    b_hi = _CODE_BPW[high_code]
    if b_hi <= b_lo:
        raise ValueError(f"high_code ({high_code}, {b_hi} bpw) must exceed low_code ({low_code}, {b_lo} bpw)")
    excess = max(0.0, float(err_low) - float(err_high))
    if excess <= 0.0:
        return {c: 0.0 for c in allowed_codes}

    all_v2 = (
        low_code in _EMPIRICAL_MSE_V2
        and high_code in _EMPIRICAL_MSE_V2
        and all(c in _EMPIRICAL_MSE_V2 for c in allowed_codes)
    )
    if all_v2:
        r_lo = _EMPIRICAL_MSE_V2[low_code]
        r_hi = _EMPIRICAL_MSE_V2[high_code]
        if err_high > 1e-12 and err_low > err_high * 1.05:
            gamma = math.log(err_low / err_high) / math.log(r_lo / r_hi)
            gamma = max(0.60, min(1.35, gamma))
        else:
            gamma = 1.0
        s_lo = r_lo ** gamma
        s_hi = r_hi ** gamma
        a_scale = excess / max(1e-12, s_lo - s_hi)
        return {c: a_scale * (_EMPIRICAL_MSE_V2[c] ** gamma) for c in allowed_codes}

    if err_high > 1e-12 and err_low > err_high * 1.05:
        alpha = math.log2(err_low / err_high) / (b_hi - b_lo)
        alpha = max(0.8, min(2.4, alpha))
    else:
        alpha = 1.65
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
    rot_out: int = 1,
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
            w_f32, c, H=None, rot_in=rot_in, rot_out=rot_out, beam=beam,
            compute_device=gpu, output_device=gpu,
        )
        sp = CODE_SPECS[c]
        q_u8 = cuda_rt.dequant_u8(sp, q.streams, n, k)
        w_rot_hat = (q_u8.float() - sp.centre) * q.unit * q.s_row.float()[:, None]
        if q.rot_out > 1:
            w_rot_hat = inv_rotate_out(w_rot_hat.T, q.sign_out, q.rot_out).T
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
        "shape": [int(n), int(k)],
        "rot_in": int(rot_in),
        "rot_out": int(rot_out),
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
    """Live 2-point FP32 denoising output sensitivity probe on an instantiated DiT module."""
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
            "shape": [int(n), int(k)],
            "rot_in": int(rot_in),
            "rot_out": 1,
            "err_low": mses[low_code],
            "err_high": mses[high_code],
            "sensitivity": max(0.0, mses[low_code] - mses[high_code]),
            "low_code": low_code,
            "high_code": high_code,
        }
    return results


def _solve_dp(
    names: list[str],
    codes: tuple[str, ...],
    curves: dict[str, dict[str, float]],
    byte_costs: dict[str, dict[str, int]],
    budget_int: int,
) -> dict[str, int]:
    """Multiple-choice knapsack DP minimizing total distortion subject to exact byte budget."""
    base = {name: byte_costs[name][codes[0]] for name in names}
    min_total = sum(base.values())
    slack = budget_int - min_total
    if slack <= 0:
        return {name: 0 for name in names}
    quantum = max(1, slack // 100_000)
    m_bins = int(slack // quantum)
    inf = np.inf
    f = np.full(m_bins + 1, inf, dtype=np.float64)
    f[0] = 0.0
    choice = np.zeros((len(names), m_bins + 1), dtype=np.int8)
    g = np.empty_like(f)
    cand = np.empty_like(f)
    better = np.empty(m_bins + 1, dtype=bool)
    stop = 1
    for k, name in enumerate(names):
        g.fill(inf)
        next_stop = stop
        b0 = base[name]
        for j, c in enumerate(codes):
            q = -(-(byte_costs[name][c] - b0) // quantum)
            n = min(stop, m_bins + 1 - q)
            if n <= 0:
                continue
            next_stop = max(next_stop, q + n)
            view = g[q : q + n]
            np.add(f[:n], curves[name][c], out=cand[:n])
            np.less(cand[:n], view, out=better[:n])
            np.copyto(view, cand[:n], where=better[:n])
            np.copyto(choice[k, q : q + n], j, where=better[:n])
        stop = next_stop
        f, g = g, f
    jbest = int(np.argmin(f))
    if not np.isfinite(f[jbest]):
        return {name: 0 for name in names}
    out: dict[str, int] = {}
    j = jbest
    for k in range(len(names) - 1, -1, -1):
        name = names[k]
        ci = int(choice[k, j])
        out[name] = ci
        j -= -(-(byte_costs[name][codes[ci]] - base[name]) // quantum)
    return out


def _solve_hull_greedy(
    names: list[str],
    codes: tuple[str, ...],
    curves: dict[str, dict[str, float]],
    byte_costs: dict[str, dict[str, int]],
    budget_bytes: float,
) -> dict[str, int]:
    """Upper-convex-hull greedy marginal-gain-per-byte allocator (1-byte exact)."""
    hull: dict[str, list[tuple[int, int, float]]] = {}
    cur: dict[str, int] = {}
    for name in names:
        pts: list[tuple[int, int, float]] = []
        for idx, c in enumerate(codes):
            b = byte_costs[name][c]
            d = curves[name][c]
            if pts and d >= pts[-1][2]:
                continue
            while len(pts) >= 2:
                c1, _, d1 = pts[-2]
                c2, _, d2 = pts[-1]
                if (d1 - d2) * (b - c2) <= (d2 - d) * (c2 - c1):
                    pts.pop()
                else:
                    break
            pts.append((b, idx, d))
        if not pts:
            pts = [(byte_costs[name][codes[0]], 0, curves[name][codes[0]])]
        hull[name] = pts
        cur[name] = 0
    used = sum(hull[name][0][0] for name in names)
    while True:
        best_gain, best_name = 0.0, None
        for name, pts in hull.items():
            k = cur[name]
            if k + 1 < len(pts):
                db = pts[k + 1][0] - pts[k][0]
                if used + db <= budget_bytes + 1e-6:
                    gain = (pts[k][2] - pts[k + 1][2]) / max(db, 1)
                    if gain > best_gain:
                        best_gain, best_name = gain, name
        if best_name is None:
            break
        k = cur[best_name]
        used += hull[best_name][k + 1][0] - hull[best_name][k][0]
        cur[best_name] = k + 1
    return {name: hull[name][cur[name]][1] for name in names}


def _polish_assignment(
    names: list[str],
    codes: tuple[str, ...],
    curves: dict[str, dict[str, float]],
    byte_costs: dict[str, dict[str, int]],
    pos_in: dict[str, int],
    budget_bytes: float,
    *,
    strict_cap: bool = True,
) -> tuple[dict[str, int], float, float]:
    """Multi-step local polish inspired by FITQ 2.0 solver.py (fill, solo-down, swaps, 1-down-multi-up)."""
    pos = dict(pos_in)
    cur_used = float(sum(byte_costs[n][codes[pos[n]]] for n in names))

    def _greedy_fill(p_cur: dict[str, int], used_cur: float, *, skip_name: str | None = None):
        p_out = dict(p_cur)
        used = used_cur
        dc_gain = 0.0
        while (rem := budget_bytes - used) > 1e-6:
            best_up = None
            for name in names:
                if name == skip_name:
                    continue
                idx = p_out[name]
                if idx + 1 >= len(codes):
                    continue
                c0 = codes[idx]
                b0, d0 = byte_costs[name][c0], curves[name][c0]
                for j in range(idx + 1, len(codes)):
                    cj = codes[j]
                    db = byte_costs[name][cj] - b0
                    if db <= 0 or db > rem + 1e-9:
                        continue
                    gain = (d0 - curves[name][cj]) / db
                    if gain > 0.0:
                        cand = (gain, -db, name, j, db, curves[name][cj] - d0)
                        if best_up is None or cand > best_up:
                            best_up = cand
            if best_up is None:
                break
            _, _, nm, nj, db, dc = best_up
            p_out[nm] = nj
            used += db
            dc_gain += dc
        return p_out, used, dc_gain

    pos, cur_used, _ = _greedy_fill(pos, cur_used)

    for _ in range(256):
        rem = budget_bytes - cur_used
        downs: list[tuple[float, float, str, int]] = []
        ups: list[tuple[float, float, str, int]] = []
        for name in names:
            idx = pos[name]
            c0 = codes[idx]
            b0, d0 = byte_costs[name][c0], curves[name][c0]
            for j in range(idx):
                cj = codes[j]
                db = float(byte_costs[name][cj] - b0)
                if db < -1e-9:
                    downs.append((db, curves[name][cj] - d0, name, j))
            for j in range(idx + 1, len(codes)):
                cj = codes[j]
                db = float(byte_costs[name][cj] - b0)
                dc = curves[name][cj] - d0
                if db > 1e-9 and dc < -1e-12:
                    ups.append((db, dc, name, j))
        best_solo_down = max(
            ((-dc_d, -db_d, nm_d, idx_d, db_d) for db_d, dc_d, nm_d, idx_d in downs if dc_d < -1e-12),
            default=None,
        )
        if best_solo_down is not None:
            _, _, nm_d, idx_d, db_d = best_solo_down
            pos[nm_d] = idx_d
            pos, cur_used, _ = _greedy_fill(pos, cur_used + db_d)
            continue
        if not downs or not ups:
            break
        ups.sort(key=lambda t: t[0])
        best_swap = None
        for db_d, dc_d, nm_d, idx_d in downs:
            max_up_db = rem - db_d + 1e-9
            for db_u, dc_u, nm_u, idx_u in ups:
                if db_u > max_up_db:
                    break
                if nm_u != nm_d and (net_dc := dc_d + dc_u) < -1e-12:
                    cand = (-net_dc, -(db_d + db_u), nm_d, idx_d, nm_u, idx_u, db_d + db_u)
                    if best_swap is None or cand > best_swap:
                        best_swap = cand
        if best_swap is not None:
            _, _, nm_d, idx_d, nm_u, idx_u, net_db = best_swap
            pos[nm_d], pos[nm_u] = idx_d, idx_u
            pos, cur_used, _ = _greedy_fill(pos, cur_used + net_db)
            continue
        best_multi = None
        for db_d, dc_d, nm_d, idx_d in sorted(downs, key=lambda t: (t[1] / max(-t[0], 1.0), t[0]))[:12]:
            p_try = dict(pos)
            p_try[nm_d] = idx_d
            p_filled, used_f, dc_fill = _greedy_fill(p_try, cur_used + db_d, skip_name=nm_d)
            net_dc = dc_d + dc_fill
            if net_dc < -1e-12 and (best_multi is None or net_dc < best_multi[0]):
                best_multi = (net_dc, p_filled, used_f)
        if best_multi is not None:
            _, pos, cur_used = best_multi
            continue
        break

    if not strict_cap and cur_used < budget_bytes:
        gap_below, best_over = budget_bytes - cur_used, None
        for name in names:
            idx = pos[name]
            if idx + 1 >= len(codes):
                continue
            c0, c1 = codes[idx], codes[idx + 1]
            db = float(byte_costs[name][c1] - byte_costs[name][c0])
            over = db - gap_below
            if 0.0 < over < gap_below and (gain := (curves[name][c0] - curves[name][c1]) / db) > 0.0:
                cand = (-over, gain, name, idx + 1, db)
                if best_over is None or cand > best_over:
                    best_over = cand
        if best_over is not None:
            _, _, nm, next_idx, db = best_over
            pos[nm] = next_idx
            cur_used += db

    tot_obj = float(sum(curves[n][codes[pos[n]]] for n in names))
    return pos, tot_obj, cur_used


def solve_bit_budget(
    layer_stats: dict[str, dict],
    *,
    target_bpw: float = 4.0,
    allowed_codes: tuple[str, ...] | None = None,
    low_code: str | None = None,
    high_code: str | None = None,
    fitq_version: int | None = None,
    strict_cap: bool = True,
) -> tuple[dict[str, str], dict]:
    """Allocate per-layer FITQ 1.0 or 2.0 codes minimizing total distortion within exact byte budget.

    Combines high-resolution multiple-choice knapsack DP (>=100k quanta), convex-hull greedy
    cross-check, and multi-step local boundary-swap / 1-down-multi-up polish (inspired by
    Morrowmake/fitq `solver.py`), accounting for exact FITQ 2.0 FP32 scale bytes (4 B/row)
    versus FITQ 1.0 FP16 scale bytes (2 B/row).
    """
    if fitq_version is None:
        if allowed_codes:
            fitq_version = 2 if any(is_v2_code(c) for c in allowed_codes) else 1
        elif low_code is not None and is_v2_code(low_code):
            fitq_version = 2
        else:
            fitq_version = 1
    def_allowed, def_lo, def_hi = default_budget_codes(fitq_version, target_bpw)
    raw_allowed = def_allowed if allowed_codes is None else tuple(allowed_codes)
    low_code = def_lo if low_code is None else low_code
    high_code = def_hi if high_code is None else high_code

    codes = tuple(sorted(set(raw_allowed), key=lambda c: (_CODE_BPW[c], CODE_SPECS[c].code_id)))
    if not codes:
        raise ValueError("allowed_codes must be nonempty")
    for c in codes:
        if c not in CODE_SPECS:
            raise ValueError(f"Unknown FITQ code {c!r}")
    if not layer_stats:
        return {}, {
            "target_bpw": float(target_bpw),
            "achieved_bpw": 0.0,
            "achieved_effective_bpw": 0.0,
            "histogram": {},
        }

    names = sorted(layer_stats.keys())
    total_params = sum(int(layer_stats[n]["numel"]) for n in names)
    if total_params <= 0:
        raise ValueError("Total parameter count must be positive")
    budget_bytes = float(target_bpw) * float(total_params) / 8.0
    budget_int = int(math.floor(budget_bytes + 1e-6))

    curves: dict[str, dict[str, float]] = {}
    byte_costs: dict[str, dict[str, int]] = {}
    for name in names:
        st = layer_stats[name]
        shape = st.get("shape")
        numel = int(st["numel"])
        rot_in = int(st.get("rot_in", 1))
        rot_out = int(st.get("rot_out", 1))
        byte_costs[name] = {
            c: layer_storage_bytes(shape, c, numel=numel, rot_in=rot_in, rot_out=rot_out)
            for c in codes
        }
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

    min_total = sum(byte_costs[n][codes[0]] for n in names)
    max_total = sum(byte_costs[n][codes[-1]] for n in names)

    candidates: list[dict[str, int]] = []
    if budget_int <= min_total:
        candidates.append({n: 0 for n in names})
    elif budget_int >= max_total:
        candidates.append({
            n: min(range(len(codes)), key=lambda j, nm=n: (curves[nm][codes[j]], byte_costs[nm][codes[j]]))
            for n in names
        })
    else:
        candidates.append(_solve_dp(names, codes, curves, byte_costs, budget_int))
        candidates.append(_solve_hull_greedy(names, codes, curves, byte_costs, budget_bytes))

    best_res: tuple[float, float, dict[str, int]] | None = None
    for cand in candidates:
        p_pol, tot_obj, used_b = _polish_assignment(
            names, codes, curves, byte_costs, cand, budget_bytes, strict_cap=strict_cap,
        )
        if strict_cap and used_b > budget_bytes + 1e-6 and budget_int >= min_total:
            continue
        if best_res is None or (tot_obj, used_b) < (best_res[0], best_res[1]):
            best_res = (tot_obj, used_b, p_pol)
    if best_res is None:
        # Budget below cheapest allowed code: return cheapest assignment cleanly.
        p0 = {n: 0 for n in names}
        best_res = (
            float(sum(curves[n][codes[0]] for n in names)),
            float(min_total),
            p0,
        )

    tot_obj, used_bytes, best_pos = best_res
    code_map = {n: codes[best_pos[n]] for n in names}
    hist: dict[str, int] = {}
    nominal_bits = 0.0
    for n, c in code_map.items():
        hist[c] = hist.get(c, 0) + 1
        nominal_bits += int(layer_stats[n]["numel"]) * _CODE_BPW[c]
    achieved_nominal_bpw = nominal_bits / total_params
    achieved_effective_bpw = 8.0 * used_bytes / total_params
    summary = {
        "fitq_version": int(fitq_version),
        "target_bpw": float(target_bpw),
        "achieved_bpw": round(achieved_nominal_bpw, 4),
        "achieved_effective_bpw": round(achieved_effective_bpw, 4),
        "total_bytes": int(round(used_bytes)),
        "total_params": int(total_params),
        "num_layers": len(code_map),
        "total_distortion": float(tot_obj),
        "solver": "dp+greedy+polish",
        "histogram": dict(sorted(hist.items(), key=lambda kv: _CODE_BPW[kv[0]])),
    }
    return code_map, summary


@torch.no_grad()
def allocate_checkpoint_codes(
    source: Path | str,
    *,
    hessians=None,
    target_bpw: float = 4.0,
    fitq_version: int = 1,
    allowed_codes: tuple[str, ...] | None = None,
    low_code: str | None = None,
    high_code: str | None = None,
    rot_in_max: int = 1024,
    rot_out: int = 1,
    beam: int = 32,
    protect_anima_edges: bool = True,
    save_path: Path | str | None = None,
) -> tuple[dict[str, str], dict]:
    """Probe every quantizable layer in a DiT checkpoint with 2-point Hessian sensitivity and solve bit budget."""
    from .convert import _FLOAT_DTYPES, _hessian_for, _int8_weight

    if allowed_codes is not None and any(is_v2_code(c) for c in allowed_codes):
        fitq_version = 2
    def_allowed, def_lo, def_hi = default_budget_codes(fitq_version, target_bpw)
    allowed_codes = def_allowed if allowed_codes is None else tuple(allowed_codes)
    low_code = def_lo if low_code is None else low_code
    high_code = def_hi if high_code is None else high_code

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
                protect_anima_edges=protect_anima_edges, fitq_version=fitq_version,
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
                w, h, low_code=low_code, high_code=high_code,
                rot_in_max=rot_in_max, rot_out=rot_out, beam=beam,
            )
            layer_stats[key] = st
            del w, h

    code_map, summary = solve_bit_budget(
        layer_stats,
        target_bpw=target_bpw,
        allowed_codes=allowed_codes,
        low_code=low_code,
        high_code=high_code,
        fitq_version=fitq_version,
    )
    summary["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    summary["layers"] = layer_stats
    logging.info(
        "Auto-budget (FITQ v%d, %s) allocated %d layers -> %.3f nominal / %.3f effective bpw "
        "(target %.3f) in %.1fs: %s",
        fitq_version, summary["solver"], summary["num_layers"],
        summary["achieved_bpw"], summary["achieved_effective_bpw"], target_bpw,
        summary["elapsed_seconds"], summary["histogram"],
    )
    if save_path is not None:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"code_map": code_map, "summary": summary}, indent=2), encoding="utf-8")
    return code_map, summary
