"""Sylvester block rotations on NumPy arrays and PyTorch tensors."""
import math

import numpy as np
import torch

from .spec import unpack_sign_bits


def hadamard_block(x, block_size, *, dtype=None):
    """Apply an orthonormal FWHT along the last axis, in fp32 by default."""
    b = block_size
    if not 1 <= b <= 4096 or b & (b - 1) or x.shape[-1] % b:
        raise ValueError("block_size must be a power of two up to 4096 dividing the last axis")
    is_tensor = isinstance(x, torch.Tensor)
    work = x.to(dtype or torch.float32) if is_tensor else np.asarray(x, dtype=dtype or np.float32)
    if b == 1:
        return work
    width = 1
    while width < b:
        pairs = work.reshape(work.numel() // (2 * width) if is_tensor
                             else work.size // (2 * width), 2, width)
        lo, hi = pairs[:, 0], pairs[:, 1]
        pieces = (lo + hi, lo - hi)
        work = torch.stack(pieces, dim=1) if is_tensor else np.stack(pieces, axis=1)
        width *= 2
    return work.reshape(x.shape) * (1 / math.sqrt(b))


def _apply_signs(x, sign_bits):
    if sign_bits is None:
        return x
    n = x.shape[-1]
    if isinstance(x, torch.Tensor):
        if not isinstance(sign_bits, torch.Tensor):
            return x * torch.as_tensor(unpack_sign_bits(sign_bits, n), device=x.device)
        if sign_bits.dtype != torch.uint8 or sign_bits.numel() != 4 * ((n + 31) // 32):
            raise ValueError("Expected packed uint8 sign bits")
        i = torch.arange(n, device=x.device)
        bits = (sign_bits.to(x.device).reshape(-1)[i // 8] >> (i % 8)) & 1
        return torch.where(bits.bool(), -x, x)
    return x * unpack_sign_bits(sign_bits, n)


def rotate_in(x, sign_bits, rot_in, *, dtype=None):
    if rot_in == 1:
        return hadamard_block(x, 1, dtype=dtype)
    x = x.to(dtype or torch.float32) if isinstance(x, torch.Tensor) else np.asarray(x, dtype=dtype or np.float32)
    return hadamard_block(_apply_signs(x, sign_bits), rot_in, dtype=dtype)


def inv_rotate_out(y, sign_bits, rot_out):
    rotated = hadamard_block(y, rot_out)
    return rotated if rot_out == 1 else _apply_signs(rotated, sign_bits)


def rotate_weight(W, sign_in, rot_in, sign_out, rot_out):
    """Compute V W Uᵀ from an original-basis [N,K] weight."""
    rows = rotate_in(W, sign_in, rot_in)
    return rotate_in(rows.T, sign_out, rot_out).T
