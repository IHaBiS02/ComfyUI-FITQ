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
        for dest in range(end, k, 1024):
            stop = min(dest + 1024, k)
            cross = U[first:end, dest:stop].to(work)
            for row in range(0, n, row_batch):
                rows = slice(row, row + row_batch)
                work[rows, dest:stop].addmm_(errors[rows], cross, alpha=-1)
