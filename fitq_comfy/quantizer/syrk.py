# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
# Ported and adapted from Morrowmake/fitq (https://github.com/Morrowmake/fitq,
# fitq/convert/syrk.py, Apache-2.0); modifications by comfyui-fitq contributors
# (inlined FP32 matmul fallback and try/except fallback in syrk_gram).
"""Packed Lower-Triangle Triton SYRK (``X^T @ X``) for Hessian Gram accumulation.

Exploits symmetry of ``H = X^T @ X`` by launching ONLY lower-triangle output tiles
(``~0.5x`` FLOPs and zero ``X.T.contiguous()`` transpose copy), with L2-swizzled tile
order, deterministic Split-K FP64 cross-split reduction, and IEEE exact accumulation
(``input_precision="ieee"``). All configs are verified ``<= 99 KiB`` SMEM and 0 spills
on both SM80 and SM86 consumer GPUs.
"""
from __future__ import annotations

import os

import torch

_TRITON_OK = False
try:
    import triton
    import triton.language as tl

    _TRITON_OK = True
except ImportError:
    triton = None
    tl = None

SYRK_MODES = ("auto", "triton", "torch")
_LUT_CACHE: dict[tuple[int, int, int, int], tuple[torch.Tensor, torch.Tensor]] = {}


def syrk_mode() -> str:
    raw = os.environ.get("FITQ_SYRK", "auto").strip().lower()
    if raw not in SYRK_MODES:
        raise ValueError(f"FITQ_SYRK={raw!r}: expected one of {SYRK_MODES}")
    return raw


def _mm_f32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if a.is_cuda and a.dtype in (torch.bfloat16, torch.float16) and b.dtype == a.dtype:
        try:
            return torch.mm(a, b, out_dtype=torch.float32)
        except (TypeError, RuntimeError):
            pass
    return a.float() @ b.float()


def _get_lower_lut(D: int, BM: int, BN: int, group_m: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """L2-swizzled lower-triangle tile coordinates (rm, cn) intersecting row >= col."""
    nm = (D + BM - 1) // BM
    nn = (D + BN - 1) // BN
    dev_idx = device.index if device.index is not None else -1
    key = (dev_idx, nm, nn, (BM << 16) | (BN << 4) | group_m)
    got = _LUT_CACHE.get(key)
    if got is not None:
        return got
    strips = []
    for r0 in range(0, nm, group_m):
        r1 = min(r0 + group_m, nm)
        max_col = min(nn, (r1 * BM + BN - 1) // BN)
        strip = []
        for c in range(0, max_col):
            for r in range(r0, r1):
                if (r + 1) * BM - 1 >= c * BN:
                    strip.append((r, c))
        if strip:
            strips.append(strip)
    rows, cols = [], []
    for strip in reversed(strips):
        for r, c in strip:
            rows.append(r)
            cols.append(c)
    rm = torch.tensor(rows, dtype=torch.int32, device=device)
    cm = torch.tensor(cols, dtype=torch.int32, device=device)
    _LUT_CACHE[key] = (rm, cm)
    return rm, cm


if _TRITON_OK:

    @triton.jit
    def _syrk_lower_kernel(
        X_ptr,
        OUT_ptr,
        LUT_R_ptr,
        LUT_C_ptr,
        N,
        D,
        stride_xn,
        stride_xd,
        stride_om,
        stride_on,
        SPLIT_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        MODE: tl.constexpr,  # 0=sym_f32, 1=lower_f32, 2=packed_f32, 3=sym_acc_f64
        EVEN_K: tl.constexpr,
        EVEN_D: tl.constexpr,
    ):
        pid_tri = tl.program_id(0)
        pid_k = tl.program_id(1)

        tm = tl.load(LUT_R_ptr + pid_tri)
        tn = tl.load(LUT_C_ptr + pid_tri)

        offs_m = tm * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tn * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k_base = tl.arange(0, BLOCK_K)

        num_k_tiles = tl.cdiv(N, BLOCK_K)
        tiles_per_split = tl.cdiv(num_k_tiles, SPLIT_K)
        k_tile_start = pid_k * tiles_per_split
        k_tile_end = tl.minimum(k_tile_start + tiles_per_split, num_k_tiles)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for kt in range(k_tile_start, k_tile_end):
            offs_k = kt * BLOCK_K + offs_k_base
            ptrs_m = X_ptr + offs_k[:, None] * stride_xn + offs_m[None, :] * stride_xd
            ptrs_n = X_ptr + offs_k[:, None] * stride_xn + offs_n[None, :] * stride_xd
            if EVEN_K and EVEN_D:
                xm = tl.load(ptrs_m)
                xn = tl.load(ptrs_n)
            elif EVEN_D:
                mk = (offs_k < N)[:, None]
                xm = tl.load(ptrs_m, mask=mk, other=0.0)
                xn = tl.load(ptrs_n, mask=mk, other=0.0)
            else:
                mk = (offs_k < N)[:, None]
                xm = tl.load(ptrs_m, mask=mk & (offs_m[None, :] < D), other=0.0)
                xn = tl.load(ptrs_n, mask=mk & (offs_n[None, :] < D), other=0.0)
            acc = tl.dot(tl.trans(xm), xn, acc, input_precision="ieee")

        if SPLIT_K > 1:
            base = pid_k * stride_om + pid_tri * stride_on
            offs_r = tl.arange(0, BLOCK_M)
            offs_c = tl.arange(0, BLOCK_N)
            tl.store(OUT_ptr + base + offs_r[:, None] * BLOCK_N + offs_c[None, :], acc)
            return

        if MODE == 2:
            base = pid_tri * (BLOCK_M * BLOCK_N)
            offs_r = tl.arange(0, BLOCK_M)
            offs_c = tl.arange(0, BLOCK_N)
            tl.store(OUT_ptr + base + offs_r[:, None] * BLOCK_N + offs_c[None, :], acc)
            return

        in_bounds = (offs_m[:, None] < D) & (offs_n[None, :] < D)
        is_lower = offs_m[:, None] >= offs_n[None, :]
        out_ptrs = OUT_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on

        if MODE == 0:
            tl.store(out_ptrs, acc, mask=in_bounds & is_lower)
            acc_t = tl.trans(acc)
            in_bounds_t = (offs_n[:, None] < D) & (offs_m[None, :] < D)
            mask_upper = in_bounds_t & (offs_m[None, :] > offs_n[:, None])
            tl.store(OUT_ptr + offs_n[:, None] * stride_om + offs_m[None, :] * stride_on, acc_t, mask=mask_upper)
        elif MODE == 1:
            tl.store(out_ptrs, acc, mask=in_bounds & is_lower)

    @triton.jit
    def _syrk_splitk_reduce_kernel(
        WS_ptr,
        OUT_ptr,
        LUT_R_ptr,
        LUT_C_ptr,
        D,
        num_tri,
        stride_om,
        stride_on,
        SPLIT_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        SUB_M: tl.constexpr,
        SUB_N: tl.constexpr,
        MODE: tl.constexpr,
    ):
        pid_tri = tl.program_id(0)
        pid_sub = tl.program_id(1)
        n_sub_n = BLOCK_N // SUB_N
        sm = pid_sub // n_sub_n
        sn = pid_sub % n_sub_n

        tm = tl.load(LUT_R_ptr + pid_tri)
        tn = tl.load(LUT_C_ptr + pid_tri)
        offs_r = sm * SUB_M + tl.arange(0, SUB_M)
        offs_c = sn * SUB_N + tl.arange(0, SUB_N)
        tile_sz = BLOCK_M * BLOCK_N
        split_stride = num_tri * tile_sz
        tile_off = pid_tri * tile_sz + offs_r[:, None] * BLOCK_N + offs_c[None, :]

        acc64 = tl.zeros((SUB_M, SUB_N), dtype=tl.float64)
        for sk in range(SPLIT_K):
            acc64 += tl.load(WS_ptr + sk * split_stride + tile_off).to(tl.float64)

        if MODE == 2:
            tl.store(OUT_ptr + tile_off, acc64.to(tl.float32))
            return

        offs_m = tm * BLOCK_M + offs_r
        offs_n = tn * BLOCK_N + offs_c
        in_bounds = (offs_m[:, None] < D) & (offs_n[None, :] < D)
        is_lower = offs_m[:, None] >= offs_n[None, :]
        out_ptrs = OUT_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on

        if MODE == 0:
            acc32 = acc64.to(tl.float32)
            tl.store(out_ptrs, acc32, mask=in_bounds & is_lower)
            acc32_t = tl.trans(acc32)
            in_bounds_t = (offs_n[:, None] < D) & (offs_m[None, :] < D)
            mask_upper = in_bounds_t & (offs_m[None, :] > offs_n[:, None])
            tl.store(OUT_ptr + offs_n[:, None] * stride_om + offs_m[None, :] * stride_on, acc32_t, mask=mask_upper)
        elif MODE == 1:
            tl.store(out_ptrs, acc64.to(tl.float32), mask=in_bounds & is_lower)
        elif MODE == 3:
            old = tl.load(out_ptrs, mask=in_bounds & is_lower, other=0.0)
            tl.store(out_ptrs, old + acc64, mask=in_bounds & is_lower)
            acc64_t = tl.trans(acc64)
            in_bounds_t = (offs_n[:, None] < D) & (offs_m[None, :] < D)
            mask_upper = in_bounds_t & (offs_m[None, :] > offs_n[:, None])
            ptrs_t = OUT_ptr + offs_n[:, None] * stride_om + offs_m[None, :] * stride_on
            old_t = tl.load(ptrs_t, mask=mask_upper, other=0.0)
            tl.store(ptrs_t, old_t + acc64_t, mask=mask_upper)


def _select_config(N: int, D: int, dtype: torch.dtype) -> tuple[int, int, int, int, int, int, int]:
    """Select sm_86-safe (<= 99 KiB SMEM, 0 spills) config."""
    if dtype == torch.bfloat16:
        if D <= 1024:
            BM, BN, BK, nw, ns, gm = 64, 64, 64, 4, 4, 8
        else:
            BM, BN, BK, nw, ns, gm = 128, 256, 32, 8, 3, 4
    else:
        if D <= 1024:
            BM, BN, BK, nw, ns, gm = 64, 64, 32, 4, 3, 4
        else:
            BM, BN, BK, nw, ns, gm = 128, 128, 32, 8, 2, 4
    nm = (D + BM - 1) // BM
    nn = (D + BN - 1) // BN
    num_tri = sum(1 for r in range(nm) for c in range(nn) if (r + 1) * BM - 1 >= c * BN)
    split_k = 1
    if num_tri < 148 and N >= 4 * BK:
        split_k = min(max(1, (148 + num_tri - 1) // num_tri), max(1, N // (4 * BK)), 4)
    return BM, BN, BK, nw, ns, gm, split_k


def triton_syrk(
    X: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    layout: str = "sym",
) -> torch.Tensor:
    """Compute ``X^T @ X`` (or accumulate into FP64 ``out`` when ``layout='acc_fp64'``) via lower-triangle Triton SYRK."""
    if not _TRITON_OK:
        raise RuntimeError("triton_syrk requires Triton, which is not installed")
    if X.dim() != 2 or not X.is_cuda:
        raise ValueError(f"triton_syrk requires a 2D CUDA tensor, got shape={tuple(X.shape)} device={X.device}")
    if X.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"triton_syrk supports bfloat16 and float32, got {X.dtype}")
    mode_map = {"sym": 0, "lower": 1, "packed": 2, "acc_fp64": 3}
    if layout not in mode_map:
        raise ValueError(f"triton_syrk: unknown layout {layout!r}, expected one of {tuple(mode_map)}")

    N, D = X.shape
    if N == 0:
        if layout == "acc_fp64":
            return out if out is not None else torch.zeros((D, D), dtype=torch.float64, device=X.device)
        return torch.zeros((D, D), dtype=torch.float32, device=X.device)

    BM, BN, BK, nw, ns, gm, split_k = _select_config(N, D, X.dtype)
    lut_r, lut_c = _get_lower_lut(D, BM, BN, gm, X.device)
    num_tri = int(lut_r.numel())
    mode_id = mode_map[layout]

    if out is None:
        if layout == "packed":
            out = torch.empty((num_tri, BM, BN), dtype=torch.float32, device=X.device)
        elif layout == "acc_fp64":
            out = torch.zeros((D, D), dtype=torch.float64, device=X.device)
        else:
            out = torch.empty((D, D), dtype=torch.float32, device=X.device)

    even_k = (N % BK == 0)
    even_d = (D % BM == 0) and (D % BN == 0)
    if split_k == 1 and mode_id == 3:
        tmp = torch.empty((D, D), dtype=torch.float32, device=X.device)
        _syrk_lower_kernel[(num_tri, 1)](
            X, tmp, lut_r, lut_c, N, D, X.stride(0), X.stride(1),
            tmp.stride(0), tmp.stride(1),
            SPLIT_K=1, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK, MODE=0,
            EVEN_K=even_k, EVEN_D=even_d, num_warps=nw, num_stages=ns,
        )
        out.add_(tmp)
    elif split_k == 1:
        _syrk_lower_kernel[(num_tri, 1)](
            X, out, lut_r, lut_c, N, D, X.stride(0), X.stride(1),
            out.stride(0) if out.dim() == 2 else 0, out.stride(1) if out.dim() == 2 else 0,
            SPLIT_K=1, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK, MODE=mode_id,
            EVEN_K=even_k, EVEN_D=even_d, num_warps=nw, num_stages=ns,
        )
    else:
        ws = torch.empty((split_k, num_tri, BM, BN), dtype=torch.float32, device=X.device)
        _syrk_lower_kernel[(num_tri, split_k)](
            X, ws, lut_r, lut_c, N, D, X.stride(0), X.stride(1),
            num_tri * BM * BN, BM * BN,
            SPLIT_K=split_k, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK, MODE=mode_id,
            EVEN_K=even_k, EVEN_D=even_d, num_warps=nw, num_stages=ns,
        )
        sub_m, sub_n = min(64, BM), min(64, BN)
        n_sub = (BM // sub_m) * (BN // sub_n)
        _syrk_splitk_reduce_kernel[(num_tri, n_sub)](
            ws, out, lut_r, lut_c, D, num_tri,
            out.stride(0) if out.dim() == 2 else 0, out.stride(1) if out.dim() == 2 else 0,
            SPLIT_K=split_k, BLOCK_M=BM, BLOCK_N=BN, SUB_M=sub_m, SUB_N=sub_n,
            MODE=mode_id, num_warps=4,
        )
    return out


def _use_triton_for(X: torch.Tensor, mode: str) -> bool:
    if mode == "torch" or not X.is_cuda or X.dim() != 2:
        return False
    if mode == "triton":
        if not _TRITON_OK:
            raise RuntimeError("FITQ_SYRK=triton requested but Triton is not installed")
        return X.dtype in (torch.bfloat16, torch.float32) and X.shape[0] > 0
    if not _TRITON_OK or X.shape[0] < 64:
        return False
    D = X.shape[1]
    if X.dtype == torch.float32:
        return D >= 512
    if X.dtype == torch.bfloat16:
        return D >= 4096 and X.shape[0] >= 2048
    return False


def _fp64_gram(X: torch.Tensor) -> torch.Tensor:
    N, D = X.shape
    H = torch.zeros((D, D), dtype=torch.float64, device=X.device)
    if N == 0:
        return H
    chunk = max(64, (128 << 20) // max(1, D * 8))
    for i0 in range(0, N, chunk):
        xc = X[i0 : i0 + chunk].to(dtype=torch.float64)
        H.addmm_(xc.T, xc)
        del xc
    return (H + H.T).mul_(0.5)


def is_gram_psd(H: torch.Tensor, tol: float = 1e-3, *, symmetric: bool = False) -> bool:
    """Return True iff symmetric Gram matrix ``H`` is PD after ``tol * mean_live_diag`` damping."""
    if H.numel() == 0:
        return True
    Hc = H.to(dtype=torch.float32, copy=True)
    if not symmetric:
        Hc = (Hc + Hc.T).mul_(0.5)
    all_finite = torch.isfinite(Hc).all()
    diag = torch.diagonal(Hc)
    dead = diag <= 0
    live = ~dead
    live_cnt = live.sum()
    any_live = live_cnt > 0
    zero_d = torch.zeros_like(diag)
    mean_live = torch.where(
        any_live,
        torch.where(live, diag, zero_d).sum() / live_cnt.clamp_min(1).to(Hc.dtype),
        torch.ones((), dtype=Hc.dtype, device=Hc.device),
    )
    mean_ok = torch.isfinite(mean_live) & (mean_live > 0)
    live_f = live.to(Hc.dtype)
    new_diag = torch.where(live, diag + float(tol) * mean_live, torch.ones_like(diag))
    Hc.mul_(live_f[:, None])
    Hc.mul_(live_f[None, :])
    Hc.diagonal().copy_(new_diag)
    _, info = torch.linalg.cholesky_ex(Hc, check_errors=False)
    ok = all_finite & ((~any_live) | (mean_ok & (info == 0)))
    return bool(ok.item())


@torch.no_grad()
def syrk_gram(
    X: torch.Tensor,
    *,
    mode: str | None = None,
    psd_tol: float | None = 1e-3,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Compute symmetric Gram matrix ``X^T @ X`` using lower-triangle Triton SYRK when beneficial."""
    m = syrk_mode() if mode is None else mode
    if m not in SYRK_MODES:
        raise ValueError(f"syrk_gram: mode {m!r} not in {SYRK_MODES}")
    if X.dtype == torch.float64:
        H64 = _fp64_gram(X)
        if out_dtype == torch.float64:
            return H64
        H32 = H64.float()
        if out_dtype is None and psd_tol is not None and psd_tol > 0 and not is_gram_psd(H32, psd_tol, symmetric=True):
            return H64
        return H32 if out_dtype is None else H64.to(dtype=out_dtype)

    is_sym = False
    if _use_triton_for(X, m):
        try:
            H = triton_syrk(X, layout="sym")
            is_sym = True
        except Exception:
            H = _mm_f32(X.T, X)
    elif X.dtype == torch.float32:
        H = X.T @ X
    else:
        H = _mm_f32(X.T, X)

    if psd_tol is not None and psd_tol > 0 and H.numel() > 0 and not is_gram_psd(H, psd_tol, symmetric=is_sym):
        if bool(torch.isfinite(X).all()):
            H64 = _fp64_gram(X)
            if out_dtype == torch.float64:
                return H64
            H32 = H64.float()
            if out_dtype is None and not is_gram_psd(H32, psd_tol, symmetric=True):
                return H64
            H = H32 if out_dtype is None else H64.to(dtype=out_dtype)

    if out_dtype is not None and H.dtype != out_dtype:
        return H.to(dtype=out_dtype)
    return H
