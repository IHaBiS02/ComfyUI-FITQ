# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 IHaBiS02 / comfyui-fitq contributors
# `_diag_block_inv`, `prepare_hout`, and `reverse_cholesky_batch` adapted from
# Morrowmake/fitq (Copyright 2026 Morrowmake, Apache-2.0).
"""Column-block LDLQ with a binary64 inverse reverse Cholesky factor."""

import math
import threading

import torch

from ..hadamard import rotate_in

_TF32_LOCK = threading.RLock()


def prepare_hessian(H, damp=0.01, *, device=None):
    """Return the damped FP64 Hessian and a mask of dead original-basis inputs."""
    if H.ndim != 2 or H.shape[0] != H.shape[1] or H.shape[0] == 0:
        raise ValueError("H must be a nonempty square matrix")
    if not math.isfinite(damp) or damp < 0:
        raise ValueError("damp must be finite and nonnegative")
    h = H.to(device=device, dtype=torch.float64, copy=True)
    if not torch.isfinite(h).all():
        raise ValueError("H must be finite")
    h = (h + h.T).mul_(0.5)
    diagonal = h.diagonal()
    dead = diagonal <= 0
    live = ~dead
    mean_live = torch.where(live, diagonal, 0).sum() / live.sum().clamp_min(1)
    h.masked_fill_(dead[:, None], 0)
    h.masked_fill_(dead[None, :], 0)
    diagonal.copy_(torch.where(dead, 1, diagonal + damp * mean_live))
    return h, dead


def _no_tf32_ctx():
    """Thread-safe context manager disabling CUDA matmul TF32 for exact IEEE FP32 solves."""
    class _Ctx:
        def __enter__(self):
            _TF32_LOCK.acquire()
            self.prev_mm = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False

        def __exit__(self, exc_type, exc, tb):
            try:
                torch.backends.cuda.matmul.allow_tf32 = self.prev_mm
            finally:
                _TF32_LOCK.release()

    return _Ctx()


def _is_fast_fp64_gpu(device: torch.device) -> bool:
    """Return True on datacenter GPUs with full/half-rate FP64 (A100 SM80, H100 SM90)."""
    if device.type != "cuda":
        return False
    major, minor = torch.cuda.get_device_capability(device)
    return (major, minor) in {(8, 0), (9, 0)}


def reverse_cholesky(H, damp=0.01, *, device=None, rot_in=1, sign_in=None,
                     prefer_fp32=None, cholesky_dtype="auto"):
    """Return (U, dead), with U = flip(chol(flip(H_prepared))⁻¹).

    ``cholesky_dtype`` controls precision policy:
    - ``"fp64"``: strict IEEE FP64 Cholesky + triangular solve (CPU fallback on OOM).
    - ``"fp32"``: prefer GPU IEEE FP32 (TF32 disabled) with FP64 fallback on failure/non-finite.
    - ``"auto"`` (default): use FP64 on fast-FP64 datacenter GPUs (A100/H100); on consumer GPUs,
      try FP32 when ``damp >= 1e-3`` and verify factorization residual (<= 1e-3) before accepting,
      retrying in FP64 automatically if ill-conditioned.
    """
    if cholesky_dtype not in ("auto", "fp64", "fp32"):
        raise ValueError(f"cholesky_dtype must be 'auto', 'fp64', or 'fp32', got {cholesky_dtype!r}")
    device = torch.device(device if device is not None else H.device)

    def factor(on_device, solve_dtype, *, verify_residual=False):
        h, dead = prepare_hessian(H, damp, device=on_device)
        if solve_dtype != torch.float64:
            h = h.to(dtype=solve_dtype)
        ctx = _no_tf32_ctx() if (on_device.type == "cuda" and solve_dtype == torch.float32) else None
        if ctx is not None:
            ctx.__enter__()
        try:
            if rot_in != 1:
                h = rotate_in(h, sign_in, rot_in, dtype=solve_dtype)
                h = rotate_in(h.T, sign_in, rot_in, dtype=solve_dtype).T
            h_flip = h.flip((0, 1))
            del h
            chol = torch.linalg.cholesky(h_flip)
            v_probe = None
            if verify_residual and solve_dtype != torch.float64:
                diag_abs = chol.diagonal().abs()
                if not torch.isfinite(diag_abs).all() or float(diag_abs.min().item()) < 1e-6:
                    raise torch.linalg.LinAlgError("FP32 Cholesky diagonal near-singular")
                # Cheap O(K^2) randomized Freivalds check: ||L L^T v - H v|| / ||H v|| <= 1e-3
                gen = torch.Generator(device=on_device).manual_seed(0)
                v_probe = torch.randn((chol.shape[0], 4), dtype=solve_dtype, device=on_device, generator=gen)
                lhs = chol @ (chol.T @ v_probe)
                rhs = h_flip @ v_probe
                rel = (lhs - rhs).norm() / rhs.norm().clamp(min=1e-12)
                del lhs, rhs
                if not torch.isfinite(rel) or float(rel.item()) > 1e-3:
                    del v_probe
                    raise torch.linalg.LinAlgError(f"FP32 Cholesky residual too high ({float(rel.item()):.2e})")
            del h_flip
            eye = torch.eye(chol.shape[0], dtype=solve_dtype, device=on_device)
            inverse = torch.linalg.solve_triangular(chol, eye, upper=False)
            del eye
            if verify_residual and solve_dtype != torch.float64 and v_probe is not None:
                # Directly verify the inverse factor actually used by LDLQ: ||L (L^-1 v) - v|| / ||v|| <= 1e-3
                inv_res = (chol @ (inverse @ v_probe) - v_probe).norm() / v_probe.norm().clamp(min=1e-12)
                del v_probe
                if not torch.isfinite(inv_res) or float(inv_res.item()) > 1e-3:
                    raise torch.linalg.LinAlgError(f"FP32 Cholesky inverse residual too high ({float(inv_res.item()):.2e})")
            del chol
            out = inverse.flip((0, 1))
            del inverse
            if solve_dtype != torch.float64 and not torch.isfinite(out).all():
                raise torch.linalg.LinAlgError("FP32 reverse_cholesky produced non-finite inverse")
            return out, dead
        finally:
            if ctx is not None:
                ctx.__exit__(None, None, None)

    if cholesky_dtype == "fp64":
        try_fp32 = False
    elif cholesky_dtype == "fp32":
        try_fp32 = True
    elif prefer_fp32 is not None:
        try_fp32 = bool(prefer_fp32) and not _is_fast_fp64_gpu(device)
    else:
        try_fp32 = not _is_fast_fp64_gpu(device)

    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        if try_fp32 and damp >= 1e-3 and 6 * H.numel() * 4 + H.numel() * 8 + (128 << 20) <= free:
            try:
                return factor(device, torch.float32, verify_residual=(cholesky_dtype == "auto"))
            except torch.linalg.LinAlgError:
                torch.cuda.empty_cache()
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
        # Rotation, Cholesky, and the triangular solve need dense work buffers.
        free, _ = torch.cuda.mem_get_info(device)
        if 8 * H.numel() * 8 + (128 << 20) <= free:
            try:
                return factor(device, torch.float64)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
        device = torch.device("cpu")
    return factor(device, torch.float64)


def asymmetric_target_shift(W, H, C, *, damp=0.01, alpha=1.0, max_rel_shift=None,
                            device=None, row_batch=1024):
    """Return GPTAQ-shifted target weight W* = W + alpha * W @ C @ (H + damp*I)^-1.

    For undamped invertible H = X_hat^T X_hat and C = (X - X_hat)^T X_hat with alpha = 1
    and no norm cap, minimizing ||X_hat W_hat^T - X W^T||_F^2 is algebraically equivalent
    to standard LDLQ minimizing tr((W_hat - W*) H (W_hat - W*)^T) on W*. Using a separate
    relative damping ``damp``, fractional ``alpha < 1``, or ``max_rel_shift`` applies
    stabilization heuristics (regularized shift / shrinkage / per-row clipping) to prevent
    overfitting on small calibration sets.

    Args:
        W: [N, K] original floating-point weight matrix.
        H: [K, K] quantized-activation Hessian X_hat^T X_hat.
        C: [K, K] asymmetric cross-error matrix (X - X_hat)^T X_hat.
        damp: Relative diagonal damping fraction for H (finite, >= 0).
        alpha: Scaling factor in [0, 1] for the asymmetric correction (0 = no-op).
        max_rel_shift: Optional per-row L2 norm cap on ||delta_W_row|| / ||W_row|| (finite, > 0).
        device: Preferred compute device for the FP64 Cholesky solve (falls back to CPU on low VRAM).
        row_batch: Positive integer number of output rows transformed per batch to bound memory.
    """
    if W.ndim != 2 or not W.is_floating_point():
        raise ValueError("W must be a 2D floating-point matrix")
    n, k = W.shape
    if H.shape != (k, k) or C.shape != (k, k):
        raise ValueError(f"H and C must have shape ({k}, {k})")
    if isinstance(damp, bool) or not isinstance(damp, (int, float)) or not math.isfinite(damp) or damp < 0:
        raise ValueError("damp must be finite and nonnegative")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be a finite float in [0, 1]")
    if max_rel_shift is not None and (
        isinstance(max_rel_shift, bool) or not isinstance(max_rel_shift, (int, float))
        or not math.isfinite(max_rel_shift) or max_rel_shift <= 0
    ):
        raise ValueError("max_rel_shift must be None or a finite positive float")
    if isinstance(row_batch, bool) or not isinstance(row_batch, int) or row_batch < 1:
        raise ValueError("row_batch must be a positive integer")
    if alpha == 0.0:
        return W.to(dtype=torch.float32, copy=True)

    solve_device = torch.device(device if device is not None else W.device)
    use_gpu_fp32 = solve_device.type == "cuda" and float(damp) >= 1e-3
    if solve_device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(solve_device)
        need_bytes = (4 * k * k * 4 + k * k * 8 + (256 << 20)) if use_gpu_fp32 else (6 * k * k * 8 + (256 << 20))
        if need_bytes > free:
            solve_device = torch.device("cpu")
            use_gpu_fp32 = False

    def _factor_chol(on_device, solve_dtype):
        cur_damp = float(damp)
        chol = None
        dead = None
        last_err = None
        for _ in range(5):
            h_prep, dead = prepare_hessian(H, cur_damp, device=on_device)
            if solve_dtype != torch.float64:
                h_work = h_prep.to(dtype=solve_dtype)
                del h_prep
            else:
                h_work = h_prep
            try:
                chol = torch.linalg.cholesky(h_work)
                del h_work
                break
            except torch.cuda.OutOfMemoryError:
                del h_work
                raise
            except torch.linalg.LinAlgError as exc:
                del h_work
                last_err = exc
                cur_damp = max(cur_damp * 10.0, 1e-4)
        if chol is None:
            raise RuntimeError(f"Cholesky factorization failed even after adaptive damping ({cur_damp:g}): {last_err}")
        return chol, dead

    def _solve_direct_or_matrix(on_device, solve_dtype):
        ctx = _no_tf32_ctx() if (on_device.type == "cuda" and solve_dtype == torch.float32) else None
        if ctx is not None:
            ctx.__enter__()
        try:
            chol, dead = _factor_chol(on_device, solve_dtype)
            c_mat = C.to(device=on_device, dtype=solve_dtype, copy=True)
            if not torch.isfinite(c_mat).all():
                raise ValueError("C must be finite")
            # Dead columns in X_hat have zero leverage; keep dead rows so live correlated
            # channels in X_hat can still absorb error from channels that dropped out.
            c_mat.masked_fill_(dead[None, :], 0)

            # When N < K (e.g., MLP down_proj 5376x14336), compute B = W @ C first and solve
            # H @ delta^T = B^T for N RHS instead of K RHS (2.67x faster & avoids [K, K] S buffer).
            if n < k:
                wc = torch.empty((n, k), dtype=solve_dtype, device=on_device)
                for start in range(0, n, row_batch):
                    stop = min(start + row_batch, n)
                    w_blk = W[start:stop].to(device=on_device, dtype=solve_dtype)
                    wc[start:stop] = w_blk @ c_mat
                del c_mat
                delta_full = torch.cholesky_solve(wc.T, chol).T
                del wc, chol
                if not torch.isfinite(delta_full).all():
                    raise RuntimeError("asymmetric_target_shift produced non-finite delta")
                if alpha != 1.0:
                    delta_full.mul_(alpha)
                out_dev = on_device if on_device.type == "cpu" else W.device
                out_buf = torch.empty((n, k), dtype=torch.float32, device=out_dev)
                for start in range(0, n, row_batch):
                    stop = min(start + row_batch, n)
                    w_blk = W[start:stop].to(device=on_device, dtype=torch.float32)
                    d_blk = delta_full[start:stop].to(dtype=torch.float32)
                    if max_rel_shift is not None:
                        w_norm = torch.linalg.vector_norm(w_blk, dim=1, keepdim=True)
                        d_norm = torch.linalg.vector_norm(d_blk, dim=1, keepdim=True)
                        cap = w_norm * max_rel_shift
                        scale = torch.where(d_norm > cap, cap / d_norm.clamp_min(1e-12), torch.ones_like(d_norm))
                        d_blk = d_blk * scale
                    out_buf[start:stop] = (w_blk + d_blk).to(device=out_dev)
                del delta_full
                return out_buf, None

            # Solve H_prep @ S^T = C^T  =>  S = C @ H_prep^-1
            shift_mat = torch.cholesky_solve(c_mat.T, chol).T
            del chol, c_mat
            if not torch.isfinite(shift_mat).all():
                raise RuntimeError("asymmetric_target_shift produced non-finite shift matrix")
            shift_f32 = shift_mat.to(dtype=torch.float32)
            del shift_mat
            return None, shift_f32
        finally:
            if ctx is not None:
                ctx.__exit__(None, None, None)

    direct_out = None
    shift_f32 = None
    if solve_device.type == "cuda":
        oom_cpu_fallback = False
        try:
            if use_gpu_fp32:
                try:
                    direct_out, shift_f32 = _solve_direct_or_matrix(solve_device, torch.float32)
                except torch.cuda.OutOfMemoryError as exc:
                    exc.__traceback__ = None
                    raise
                except (torch.linalg.LinAlgError, RuntimeError) as exc:
                    exc.__traceback__ = None
                    torch.cuda.empty_cache()
                    free_now, _ = torch.cuda.mem_get_info(solve_device)
                    if 6 * k * k * 8 + (256 << 20) <= free_now:
                        direct_out, shift_f32 = _solve_direct_or_matrix(solve_device, torch.float64)
                    else:
                        oom_cpu_fallback = True
            else:
                direct_out, shift_f32 = _solve_direct_or_matrix(solve_device, torch.float64)
        except torch.cuda.OutOfMemoryError as exc:
            exc.__traceback__ = None
            oom_cpu_fallback = True
        if oom_cpu_fallback:
            torch.cuda.empty_cache()
            solve_device = torch.device("cpu")
            direct_out, shift_f32 = _solve_direct_or_matrix(solve_device, torch.float64)
    else:
        direct_out, shift_f32 = _solve_direct_or_matrix(solve_device, torch.float64)

    if direct_out is not None:
        if not torch.isfinite(direct_out).all():
            raise RuntimeError("asymmetric_target_shift produced non-finite shifted weights")
        return direct_out

    if alpha != 1.0:
        shift_f32.mul_(alpha)

    def _apply_rows(mul_dev: torch.device, out_dev: torch.device) -> torch.Tensor:
        s_dev = shift_f32.to(device=mul_dev)
        out_buf = torch.empty((n, k), dtype=torch.float32, device=out_dev)
        for start in range(0, n, row_batch):
            stop = min(start + row_batch, n)
            w_blk = W[start:stop].to(device=mul_dev, dtype=torch.float32)
            delta = w_blk @ s_dev
            if max_rel_shift is not None:
                w_norm = torch.linalg.vector_norm(w_blk, dim=1, keepdim=True)
                d_norm = torch.linalg.vector_norm(delta, dim=1, keepdim=True)
                cap = w_norm * max_rel_shift
                scale = torch.where(d_norm > cap, cap / d_norm.clamp_min(1e-12), torch.ones_like(d_norm))
                delta.mul_(scale)
            out_buf[start:stop] = (w_blk + delta).to(device=out_dev)
        return out_buf

    if solve_device.type == "cuda":
        try:
            out = _apply_rows(solve_device, W.device)
        except torch.cuda.OutOfMemoryError as exc:
            exc.__traceback__ = None
            torch.cuda.empty_cache()
            out = _apply_rows(torch.device("cpu"), torch.device("cpu"))
    else:
        out = _apply_rows(torch.device("cpu"), torch.device("cpu"))
    del shift_f32
    if not torch.isfinite(out).all():
        raise RuntimeError("asymmetric_target_shift produced non-finite shifted weights")
    return out


def _diag_block_inv(U: torch.Tensor, b: int = 16) -> torch.Tensor:
    """Batched inverses of the b x b upper-triangular diagonal blocks of U -> [n//b, b, b]."""
    n = U.shape[0]
    if n % b != 0:
        raise ValueError(f"Matrix dimension {n} must be a multiple of block size {b}")
    nb = n // b
    Ub = U.view(nb, b, nb, b).diagonal(dim1=0, dim2=2).permute(2, 0, 1).contiguous()
    eye = torch.eye(b, device=U.device, dtype=U.dtype).expand_as(Ub).contiguous()
    return torch.linalg.solve_triangular(Ub, eye, upper=True)


def prepare_hout(H_out: torch.Tensor, damp_out: float = 0.01, *, device=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepare dense output Hessian H_out (symmetrize, decouple dead rows, normalize live diag to 1, add damp_out*I)."""
    if H_out.ndim != 2 or H_out.shape[0] != H_out.shape[1] or H_out.shape[0] == 0:
        raise ValueError("H_out must be a nonempty square matrix")
    if not math.isfinite(damp_out) or damp_out < 0:
        raise ValueError("damp_out must be finite and nonnegative")
    ho = H_out.to(device=device, dtype=torch.float64, copy=True)
    if not torch.isfinite(ho).all():
        raise ValueError("H_out must be finite")
    ho = (ho + ho.T).mul_(0.5)
    diag = ho.diagonal()
    dead = diag <= 0
    live = ~dead
    if bool(dead.any()):
        ho.masked_fill_(dead[:, None], 0.0)
        ho.masked_fill_(dead[None, :], 0.0)
    if bool(live.any()):
        mean_live = diag[live].mean()
        if float(mean_live.item()) > 0.0:
            ho.div_(mean_live)
    if bool(dead.any()):
        ho.diagonal().masked_fill_(dead, 1.0)
    ho.diagonal().add_(float(damp_out))
    return ho, dead


@torch.no_grad()
def reverse_cholesky_batch(
    Hs,
    damp: float = 0.01,
    *,
    device=None,
    rot_in: int = 1,
    sign_ins=None,
    cholesky_dtype: str = "auto",
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Memory-chunked batched reverse Cholesky across same-shape Hessians (adapted from Morrowmake/fitq).

    Falls back per-item cleanly on OOM or non-PD matrices so individual error reporting and
    FP64 recovery are preserved.
    """
    Hs = list(Hs)
    B = len(Hs)
    if B == 0:
        return []
    if sign_ins is None:
        sign_ins = [None] * B
    if len(sign_ins) != B:
        raise ValueError(f"sign_ins length ({len(sign_ins)}) must match Hs length ({B})")
    k = int(Hs[0].shape[0])
    if any(h.ndim != 2 or tuple(h.shape) != (k, k) for h in Hs):
        raise ValueError("All Hessians in reverse_cholesky_batch must have identical square shape")
    dev = torch.device(device if device is not None else Hs[0].device)
    if B == 1 or dev.type != "cuda" or rot_in != 1:
        return [
            reverse_cholesky(h, damp, device=dev, rot_in=rot_in, sign_in=s, cholesky_dtype=cholesky_dtype)
            for h, s in zip(Hs, sign_ins)
        ]

    use_fp32 = (
        cholesky_dtype == "fp32"
        or (cholesky_dtype == "auto" and not _is_fast_fp64_gpu(dev) and float(damp) >= 1e-3)
    )
    solve_dtype = torch.float32 if use_fp32 else torch.float64
    elem_b = 4 if solve_dtype == torch.float32 else 8
    free, _ = torch.cuda.mem_get_info(dev)
    per_mat_bytes = max(1, k * k * elem_b * 5)
    chunk_b = max(1, min(B, (max(0, free - (256 << 20))) // per_mat_bytes))

    results: list[tuple[torch.Tensor, torch.Tensor]] = []
    for s0 in range(0, B, chunk_b):
        s1 = min(B, s0 + chunk_b)
        sub = Hs[s0:s1]
        sub_s = sign_ins[s0:s1]
        if len(sub) == 1:
            results.append(
                reverse_cholesky(sub[0], damp, device=dev, rot_in=1, sign_in=sub_s[0], cholesky_dtype=cholesky_dtype)
            )
            continue
        try:
            ctx = _no_tf32_ctx() if solve_dtype == torch.float32 else None
            if ctx is not None:
                ctx.__enter__()
            try:
                hc = torch.empty((len(sub), k, k), dtype=torch.float64, device=dev)
                for i, h in enumerate(sub):
                    hc[i].copy_(h)
                if not torch.isfinite(hc).all():
                    raise ValueError("Batch Hessian contains non-finite values")
                hc = (hc + hc.transpose(-1, -2)).mul_(0.5)
                diag = hc.diagonal(dim1=-2, dim2=-1)
                dead = diag <= 0
                live = ~dead
                if bool(dead.any()):
                    hc.masked_fill_(dead.unsqueeze(1) | dead.unsqueeze(2), 0.0)
                mean_live = torch.where(live, diag, 0.0).sum(dim=1) / live.sum(dim=1).clamp_min(1)
                diag.add_((float(damp) * mean_live).unsqueeze(1))
                if bool(dead.any()):
                    diag.masked_fill_(dead, 1.0)
                h_work = hc.to(dtype=solve_dtype) if solve_dtype != torch.float64 else hc
                del hc
                h_flip = h_work.flip(-2, -1)
                del h_work
                chol, info = torch.linalg.cholesky_ex(h_flip, check_errors=False)
                if bool((info != 0).any()):
                    raise torch.linalg.LinAlgError("Batched Cholesky failed on one or more matrices")
                del h_flip
                eye = torch.eye(k, dtype=solve_dtype, device=dev).expand_as(chol)
                inv = torch.linalg.solve_triangular(chol, eye, upper=False)
                del chol, eye
                out = inv.flip(-2, -1)
                del inv
                if not torch.isfinite(out).all():
                    raise torch.linalg.LinAlgError("Batched reverse_cholesky produced non-finite values")
                for i in range(len(sub)):
                    results.append((out[i].contiguous(), dead[i].contiguous()))
                del out, dead
            finally:
                if ctx is not None:
                    ctx.__exit__(None, None, None)
        except (torch.cuda.OutOfMemoryError, torch.linalg.LinAlgError, ValueError):
            torch.cuda.empty_cache()
            for h, s in zip(sub, sub_s):
                results.append(
                    reverse_cholesky(h, damp, device=dev, rot_in=1, sign_in=s, cholesky_dtype=cholesky_dtype)
                )
    return results


def block_ldlq(work, U, encode_block, *, panel_size=128, row_batch=1024):
    """Quantize 16 columns at a time, updating distant columns once per panel.

    Precomputes batched 16x16 diagonal block inverses per panel to eliminate sequential
    triangular solves inside the inner loop. The working matrix is modified in place.
    """
    if panel_size < 16 or panel_size % 16 or row_batch < 1:
        raise ValueError("panel_size must be a positive multiple of 16 and row_batch must be positive")
    n, k = work.shape
    for first in range(0, k, panel_size):
        end = min(first + panel_size, k)
        coefficients = U[first:end, first:end].to(work, copy=True)
        diag_inv = _diag_block_inv(coefficients, 16)
        errors = work.new_empty((n, end - first))
        for b_idx, col in enumerate(range(first, end, 16)):
            j = col - first
            block = work[:, col:col + 16]
            residual = block - encode_block(col, block)
            # For row-vector weights, E U_bb = W_b - Q_b  =>  E = (W_b - Q_b) U_bb^-1.
            error = residual @ diag_inv[b_idx]
            errors[:, j:j + 16] = error
            if col + 16 < end:
                work[:, col + 16:end].addmm_(error, coefficients[j:j + 16, j + 16:], alpha=-1)

        # Bound transfers and GEMM workspaces when the FP64 factor lives on CPU.
        if work.is_cuda and U.device == work.device:
            for dest in range(end, k, 2048):
                stop = min(dest + 2048, k)
                cross = U[first:end, dest:stop].to(work)
                work[:, dest:stop].addmm_(errors, cross, alpha=-1)
        else:
            for dest in range(end, k, 1024):
                stop = min(dest + 1024, k)
                cross = U[first:end, dest:stop].to(work)
                for row in range(0, n, row_batch):
                    rows = slice(row, row + row_batch)
                    work[rows, dest:stop].addmm_(errors[rows], cross, alpha=-1)


def two_sided_block_ldlq(work, U_in, U_out, encode_tile_batch, *, block_size=16):
    """Wavefront two-sided Block LDLQ minimizing tr(H_out Delta H_in Delta^T).

    Given upper-triangular reverse Cholesky factors U_in (H_in^-1 = U_in^T U_in) and
    U_out (H_out^-1 = U_out^T U_out), processes tiles (r, c) in anti-diagonal wavefronts
    w = r + c so all independent tiles on a wavefront are encoded in a single batched call.

    ``encode_tile_batch(coords, tiles_bhw)`` receives ``coords = list[(r, c)]`` and
    ``tiles_bhw`` of shape ``[B, block_size, block_size]``, stores encoded streams for
    each tile ``(r, c)``, and returns reconstructed FP32 tiles ``[B, block_size, block_size]``.
    """
    b = int(block_size)
    n, k = work.shape
    if n % b != 0 or k % b != 0:
        raise ValueError(f"work shape {(n, k)} must be divisible by block_size={b}")
    nr, nc = n // b, k // b
    ui = U_in.to(work)
    uo = U_out.to(work)
    ui_binv = _diag_block_inv(ui, b)                        # [nc, b, b]
    uo_binv_t = _diag_block_inv(uo, b).transpose(-1, -2).contiguous()  # [nr, b, b] = U_o[r,r]^{-T}

    for wave in range(nr + nc - 1):
        r_start = max(0, wave - (nc - 1))
        r_end = min(nr - 1, wave)
        coords = [(r, wave - r) for r in range(r_start, r_end + 1)]
        tiles = torch.stack(
            [work[r * b:(r + 1) * b, c * b:(c + 1) * b] for r, c in coords], dim=0
        )
        q_tiles = encode_tile_batch(coords, tiles)
        res = tiles - q_tiles.to(tiles)  # [B, b, b]

        r_idx = torch.tensor([r for r, _ in coords], device=work.device, dtype=torch.long)
        c_idx = torch.tensor([c for _, c in coords], device=work.device, dtype=torch.long)
        # E_rc = U_o[r,r]^{-T} @ (X_rc - Q_rc) @ U_i[c,c]^{-1}
        e_batch = torch.bmm(torch.bmm(uo_binv_t.index_select(0, r_idx), res), ui_binv.index_select(0, c_idx))

        for i, (r, c) in enumerate(coords):
            e_rc = e_batch[i]
            r0, r1 = r * b, (r + 1) * b
            c0, c1 = c * b, (c + 1) * b
            # G = E_rc @ U_i[c, c:]  -> shape [b, k - c0]
            g_tail = e_rc @ ui[c0:c1, c0:]
            if c1 < k:
                # Same row block r, later column blocks c' > c
                work[r0:r1, c1:].addmm_(uo[r0:r1, r0:r1].T, g_tail[:, b:], alpha=-1.0)
            if r1 < n:
                # Strictly later row blocks r' > r, column blocks c' >= c
                work[r1:, c0:].addmm_(uo[r0:r1, r1:].T, g_tail, alpha=-1.0)
