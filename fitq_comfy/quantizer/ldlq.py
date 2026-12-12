"""Column-block LDLQ with a binary64 inverse reverse Cholesky factor."""

import math

import torch

from ..hadamard import rotate_in


def prepare_hessian(H, damp=0.01, *, device=None):
    """Return the damped FP64 Hessian and a mask of dead original-basis inputs."""
    if H.ndim != 2 or H.shape[0] != H.shape[1] or H.shape[0] == 0:
        raise ValueError("H must be a nonempty square matrix")
    if not math.isfinite(damp) or damp < 0:
        raise ValueError("damp must be finite and nonnegative")
    h = H.to(device=device, dtype=torch.float64, copy=True)
    if not torch.isfinite(h).all():
        raise ValueError("H must be finite")
    diagonal = h.diagonal()
    dead = diagonal <= 0
    live = ~dead
    mean_live = torch.where(live, diagonal, 0).sum() / live.sum().clamp_min(1)
    h.masked_fill_(dead[:, None], 0)
    h.masked_fill_(dead[None, :], 0)
    diagonal.copy_(torch.where(dead, 1, diagonal + damp * mean_live))
    return h, dead


def reverse_cholesky(H, damp=0.01, *, device=None, rot_in=1, sign_in=None):
    """Return (U, dead), with U = flip(chol(flip(H_prepared))⁻¹)."""
    device = torch.device(device if device is not None else H.device)

    def factor(on_device):
        h, dead = prepare_hessian(H, damp, device=on_device)
        if rot_in != 1:
            h = rotate_in(h, sign_in, rot_in, dtype=torch.float64)
            h = rotate_in(h.T, sign_in, rot_in, dtype=torch.float64).T
        chol = torch.linalg.cholesky(h.flip((0, 1)))
        del h
        eye = torch.eye(chol.shape[0], dtype=torch.float64, device=on_device)
        inverse = torch.linalg.solve_triangular(chol, eye, upper=False)
        del chol, eye
        return inverse.flip((0, 1)), dead

    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        # Rotation, Cholesky, and the triangular solve need dense work buffers.
        if 8 * H.numel() * 8 + (128 << 20) <= free:
            try:
                return factor(device)
            except torch.cuda.OutOfMemoryError:
                pass
        device = torch.device("cpu")
    return factor(device)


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
    if solve_device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(solve_device)
        # Need h_prep, c, chol, shift_mat in FP64 plus headroom (~6 * K^2 * 8 bytes).
        if 6 * k * k * 8 + (256 << 20) > free:
            solve_device = torch.device("cpu")

    def solve_shift_matrix(on_device):
        cur_damp = float(damp)
        chol = None
        dead = None
        last_err = None
        for attempt in range(5):
            h_prep, dead = prepare_hessian(H, cur_damp, device=on_device)
            try:
                chol = torch.linalg.cholesky(h_prep)
                del h_prep
                break
            except torch.cuda.OutOfMemoryError:
                del h_prep
                raise
            except torch.linalg.LinAlgError as exc:
                del h_prep
                last_err = exc
                cur_damp = max(cur_damp * 10.0, 1e-4)
        if chol is None:
            raise RuntimeError(f"Cholesky factorization failed even after adaptive damping ({cur_damp:g}): {last_err}")
        c_mat = C.to(device=on_device, dtype=torch.float64, copy=True)
        if not torch.isfinite(c_mat).all():
            raise ValueError("C must be finite")
        # Dead columns in X_hat have zero leverage; keep dead rows so live correlated
        # channels in X_hat can still absorb error from channels that dropped out.
        c_mat.masked_fill_(dead[None, :], 0)
        # Solve H_prep @ S^T = C^T  =>  S = C @ H_prep^-1
        shift_mat = torch.cholesky_solve(c_mat.T, chol).T
        del chol, c_mat
        if not torch.isfinite(shift_mat).all():
            raise RuntimeError("asymmetric_target_shift produced non-finite shift matrix")
        shift_f32 = shift_mat.to(dtype=torch.float32)
        del shift_mat
        return shift_f32

    if solve_device.type == "cuda":
        try:
            shift_f32 = solve_shift_matrix(solve_device)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            solve_device = torch.device("cpu")
            shift_f32 = solve_shift_matrix(solve_device)
    else:
        shift_f32 = solve_shift_matrix(solve_device)

    if alpha != 1.0:
        shift_f32.mul_(alpha)

    def _apply_rows(mul_dev: torch.device) -> torch.Tensor:
        s_dev = shift_f32.to(device=mul_dev)
        out_buf = torch.empty((n, k), dtype=torch.float32, device=W.device)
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
            out_buf[start:stop] = (w_blk + delta).to(device=W.device)
        return out_buf

    if solve_device.type == "cuda":
        try:
            out = _apply_rows(solve_device)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            out = _apply_rows(torch.device("cpu"))
    else:
        out = _apply_rows(torch.device("cpu"))
    del shift_f32
    if not torch.isfinite(out).all():
        raise RuntimeError("asymmetric_target_shift produced non-finite shifted weights")
    return out


def block_ldlq(work, U, encode_block, *, panel_size=128, row_batch=1024):
    """Quantize 16 columns at a time, updating distant columns once per panel.

    The callback stores the encoded block and returns its reconstructed weights.
    The working matrix is modified in place.
    """
    if panel_size < 16 or panel_size % 16 or row_batch < 1:
        raise ValueError("panel_size must be a positive multiple of 16 and row_batch must be positive")
    n, k = work.shape
    for first in range(0, k, panel_size):
        end = min(first + panel_size, k)
        coefficients = U[first:end, first:end].to(work, copy=True)
        errors = work.new_empty((n, end - first))
        for col in range(first, end, 16):
            j = col - first
            block = work[:, col:col + 16]
            residual = block - encode_block(col, block)
            # For row-vector weights, E U_bb = W_b - Q_b.
            error = torch.linalg.solve_triangular(
                coefficients[j:j + 16, j:j + 16], residual, upper=True, left=False
            )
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
