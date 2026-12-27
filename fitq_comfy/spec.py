# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 IHaBiS02 / comfyui-fitq contributors
# Implements FITQ 1.0 and FITQ 2.0 codec constants, stream decoding, block-128 A8, and
# float-free v2 weights_sha256 from Morrowmake/fitq FORMAT.md (Copyright 2026 Morrowmake, CC BY 4.0).
"""FITQ 1.0 & 2.0 stream decoding, tile-order helpers, block-128 A8, and rotated weight arithmetic."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import hashlib
import math
import struct

import numpy as np

SYAV_K = (0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED)
FITQ_K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
FITQ_K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)
_U32 = 0xFFFFFFFF
_NIBBLES = 0x0F0F0F0F
_U32_NP = np.uint32


@dataclass(frozen=True, slots=True)
class CodeSpec:
    name: str
    code_id: int
    centre256: int
    default_unit: float
    W: int
    W_c: int
    W_f: int
    kS: int
    kS_c: int
    L: int
    f_bits: int = 0
    sc: int = 1
    delta: int = 0
    is_q2: bool = False
    V: int = 4
    family: str = "SYAV"
    version: int = 1
    max_c: int = 255

    @property
    def centre(self) -> float:
        return self.centre256 / 256

    @property
    def bits(self) -> float:
        return self.kS / self.V

    @property
    def n_steps(self) -> int:
        return 256 // self.V


_V1_SPECS = (
    CodeSpec("t2",   0, 32347, 0.01878814958035946,  16,  0,  0,  8, 0, 32, 0, 1, 0, False, 4, "SYAV", 1, 255),
    CodeSpec("t2p5", 1, 32347, 0.020539404824376106, 20,  0,  0, 10, 0, 32, 0, 1, 0, False, 4, "SYAV", 1, 255),
    CodeSpec("t3",   2, 32347, 0.02089974470436573,  24,  0,  0, 12, 0, 32, 0, 1, 0, False, 4, "SYAV", 1, 255),
    CodeSpec("t3p5", 3,  5376, 0.14546477794647217,  28, 12, 16, 14, 6, 24, 2, 1, 4, True,  4, "Q2",   1,  30),
    CodeSpec("t4",   4,  7296, 0.12019883841276169,  32, 16, 16, 16, 8, 32, 2, 1, 4, False, 4, "Q3",   1,  45),
    CodeSpec("t5",   5, 29312, 0.033017490059137344, 40, 16, 24, 20, 8, 32, 3, 4, 7, False, 4, "Q3",   1,  45),
    CodeSpec("t6",   6, 28800, 0.036778420209884644, 48, 16, 32, 24, 8, 32, 4, 4, 3, False, 4, "Q3",   1,  45),
)

_V2_SPECS = (
    CodeSpec("fq0p5",  7,   384, 0.7529288530349731,   4,  4,  0,  8,  8, 32, 0, 1, 0, False, 16, "V16_LIN",  2,  3),
    CodeSpec("fq0p75", 8,   256, 1.2829744815826416,   6,  6,  0, 12, 12, 32, 0, 1, 0, False, 16, "V16_TERN", 2,  2),
    CodeSpec("fq1",    9,  1920, 0.20955482125282288,  8,  8,  0,  8,  8, 32, 0, 1, 0, False,  8, "U4_V8",    2, 15),
    CodeSpec("fq1p25", 10, 3840, 0.1490979939699173,  10, 10,  0, 10, 10, 32, 0, 1, 0, True,   8, "Q2",       2, 30),
    CodeSpec("fq1p5",  11, 3840, 0.15032513439655304, 12, 12,  0, 12, 12, 32, 0, 1, 0, True,   8, "Q2",       2, 30),
    CodeSpec("fq1p75", 12, 3840, 0.16106264293193817, 14, 14,  0,  7,  7, 32, 0, 1, 0, True,   4, "Q2",       2, 30),
    CodeSpec("fq2",    13, 5760, 0.1252448558807373,  16, 16,  0,  8,  8, 32, 0, 1, 0, False,  4, "Q3",       2, 45),
    CodeSpec("fq2p5",  14, 5760, 0.13025465607643127, 20, 20,  0, 10, 10, 32, 0, 1, 0, False,  4, "Q3",       2, 45),
    CodeSpec("fq3",    15, 4864, 0.14904826879501343, 24, 16,  8, 12,  8, 32, 1, 1, 8, True,   4, "Q2",       2, 30),
    CodeSpec("fq3p5",  16, 5376, 0.14546477794647217, 28, 12, 16, 14,  6, 24, 2, 1, 4, True,   4, "Q2",       2, 30),
    CodeSpec("fq4",    17, 7296, 0.12019883841276169, 32, 16, 16, 16,  8, 32, 2, 1, 4, False,  4, "Q3",       2, 45),
    CodeSpec("fq4p5",  18, 7296, 0.12347698956727982, 36, 20, 16, 18, 10, 32, 2, 1, 4, False,  4, "Q3",       2, 45),
    CodeSpec("fq5",    19, 29312, 0.033017490059137344, 40, 16, 24, 20, 8, 32, 3, 4, 7, False, 4, "Q3",       2, 45),
    CodeSpec("fq5p5",  20, 24960, 0.03854004666209221,  44, 12, 32, 22, 6, 24, 4, 3, 4, False, 4, "Q3",       2, 45),
    CodeSpec("fq6",    21, 30720, 0.0354977548122406,   48, 16, 32, 24, 8, 32, 4, 3, 4, False, 4, "Q4",       2, 60),
)

CODE_SPECS_V1 = {spec.name: spec for spec in _V1_SPECS}
CODE_SPECS_V2 = {spec.name: spec for spec in _V2_SPECS}
CODE_SPECS = {**CODE_SPECS_V1, **CODE_SPECS_V2}


def _spec(code: str | CodeSpec) -> CodeSpec:
    if isinstance(code, str):
        if code in CODE_SPECS:
            return CODE_SPECS[code]
        raise ValueError(f"Unknown FITQ code: {code!r}")
    if isinstance(code, CodeSpec):
        canonical = CODE_SPECS.get(code.name)
        if canonical == code:
            return canonical
    raise ValueError(f"Unknown or invalid FITQ code spec: {code!r}")


def is_v2_code(code: str | CodeSpec) -> bool:
    """Return True if `code` is a FITQ 2.0 code (`fq0p5`..`fq6`)."""
    return _spec(code).version >= 2


def ring_word_counts(code: str | CodeSpec, nvals: int) -> tuple[int, int]:
    """Return `(W_c, W_f)` word counts for a ring of `nvals` values, enforcing FORMAT.md §3 rules."""
    spec = _spec(code)
    if nvals <= 0 or nvals > 256 or (nvals % 32) != 0:
        raise ValueError(f"{spec.name}: nvals must be a multiple of 32 in 32..256, got {nvals}")
    if spec.V == 16 and (nvals % 64) != 0:
        raise ValueError(f"{spec.name}: V=16 code requires nvals divisible by 64, got {nvals}")
    n_steps = nvals // spec.V
    stride = spec.kS_c or spec.kS
    if n_steps * stride < spec.L:
        raise ValueError(f"{spec.name}: ring of {nvals} values has {n_steps * stride} coarse bits < L={spec.L}")
    if (n_steps % 4) != 0:
        raise ValueError(f"{spec.name}: ring of {nvals} values ({n_steps} steps) must be a multiple of 4")
    w_c = (n_steps * stride + 31) // 32
    if spec.f_bits == 0:
        w_f = 0
    elif spec.f_bits == 1:
        w_f = (n_steps + 7) // 8
    elif spec.f_bits == 2:
        w_f = n_steps // 4
    elif spec.f_bits == 3:
        w_f = (3 * n_steps + 7) // 8
    elif spec.f_bits == 4:
        w_f = n_steps // 2
    else:
        raise ValueError(f"Unsupported f_bits={spec.f_bits}")
    return w_c, w_f


def _fine(words, t, bits):
    if bits == 1:
        return (words[t // 8] >> (t % 8)) & 0x01010101
    if bits == 2:
        return (words[t // 4] >> (2 * (t % 4))) & 0x03030303
    if bits == 4:
        return (words[t // 2] >> (4 * (t % 2))) & _NIBBLES
    group, step = divmod(t, 8)
    base = 3 * group
    if step < 6:
        return (words[base + step // 2] >> (3 * (step % 2))) & 0x07070707
    if step == 6:
        return ((words[base] >> 6) & 0x03030303) | ((words[base + 1] >> 4) & 0x04040404)
    return ((words[base + 1] >> 7) & 0x01010101) | ((words[base + 2] >> 5) & 0x06060606)


def _decode_step_quad(spec: CodeSpec, state, fine, step: int, quad: int = 0):
    """Decode one 4-byte packed uint32 quad (`quad in 0..V/4-1`) for scalar int or uint32 ndarray `state`."""
    phase = step & 3
    if spec.family == "SYAV":
        if isinstance(state, np.ndarray):
            with np.errstate(over="ignore"):
                a = state * _U32_NP(SYAV_K[phase])
                return (a & _U32_NP(0x87878787)) * _U32_NP(17) + a
        a = (state * SYAV_K[phase]) & _U32
        return ((a & 0x87878787) * 17 + a) & _U32

    is_arr = isinstance(state, np.ndarray)
    k0 = _U32_NP(FITQ_K0[phase]) if is_arr else FITQ_K0[phase]
    k1 = _U32_NP(FITQ_K1[phase]) if is_arr else FITQ_K1[phase]
    if is_arr:
        with np.errstate(over="ignore"):
            a = state * k0
            b = state * k1
            if spec.family == "V16_LIN":
                cw = (a >> _U32_NP(2 * quad)) & _U32_NP(0x03030303)
            elif spec.family == "V16_TERN":
                s = a - ((a >> _U32_NP(1)) & _U32_NP(0x55555555))
                cw = (s >> _U32_NP(2 * quad)) & _U32_NP(0x03030303)
            elif spec.family == "U4_V8":
                cw = (a & _U32_NP(_NIBBLES)) if quad == 0 else ((a >> _U32_NP(4)) & _U32_NP(_NIBBLES))
            elif spec.family == "Q2":
                x = a if quad == 0 else b
                cw = (x & _U32_NP(_NIBBLES)) + ((x >> _U32_NP(4)) & _U32_NP(_NIBBLES))
            elif spec.family == "Q3":
                cw = (a & _U32_NP(_NIBBLES)) + ((a >> _U32_NP(4)) & _U32_NP(_NIBBLES)) + (b & _U32_NP(_NIBBLES))
            elif spec.family == "Q4":
                cw = (
                    (a & _U32_NP(_NIBBLES)) + ((a >> _U32_NP(4)) & _U32_NP(_NIBBLES))
                    + (b & _U32_NP(_NIBBLES)) + ((b >> _U32_NP(4)) & _U32_NP(_NIBBLES))
                )
            else:
                raise ValueError(f"Unsupported FITQ family: {spec.family!r}")
            if spec.f_bits:
                return _U32_NP(spec.sc) * cw + _U32_NP(spec.delta) * _fine(fine, step, spec.f_bits)
            return cw
    else:
        a = (state * k0) & _U32
        b = (state * k1) & _U32
        if spec.family == "V16_LIN":
            cw = (a >> (2 * quad)) & 0x03030303
        elif spec.family == "V16_TERN":
            s = (a - ((a >> 1) & 0x55555555)) & _U32
            cw = (s >> (2 * quad)) & 0x03030303
        elif spec.family == "U4_V8":
            cw = (a & _NIBBLES) if quad == 0 else ((a >> 4) & _NIBBLES)
        elif spec.family == "Q2":
            x = a if quad == 0 else b
            cw = ((x & _NIBBLES) + ((x >> 4) & _NIBBLES)) & _U32
        elif spec.family == "Q3":
            cw = ((a & _NIBBLES) + ((a >> 4) & _NIBBLES) + (b & _NIBBLES)) & _U32
        elif spec.family == "Q4":
            cw = ((a & _NIBBLES) + ((a >> 4) & _NIBBLES) + (b & _NIBBLES) + ((b >> 4) & _NIBBLES)) & _U32
        else:
            raise ValueError(f"Unsupported FITQ family: {spec.family!r}")
        if spec.f_bits:
            return (spec.sc * cw + spec.delta * _fine(fine, step, spec.f_bits)) & _U32
        return cw


def decode_tiles(code, words_u32):
    """Decode a batch of complete 16x16 tiles, vectorizing across tile streams."""
    spec = _spec(code)
    words = np.asarray(words_u32).astype(np.uint32, copy=False)
    if words.ndim != 2 or words.shape[1] != spec.W:
        raise ValueError("Expected a matrix with one complete FITQ stream per row")
    stride = spec.kS_c or spec.kS
    steps = spec.n_steps
    ring_bits = steps * stride
    ring_words = ring_bits // 32
    fine = words[:, ring_words:].T if spec.f_bits else None
    nq = spec.V // 4
    result = np.empty((len(words), steps, spec.V), dtype=np.uint8)
    byte_shifts = np.arange(0, 32, 8, dtype=np.uint32)
    for step in range(steps):
        start = ((step + 1) * stride - spec.L) % ring_bits
        index, shift = divmod(start, 32)
        state = words[:, index] << _U32_NP(shift)
        if shift:
            state |= words[:, (index + 1) % ring_words] >> _U32_NP(32 - shift)
        state = state >> _U32_NP(32 - spec.L)
        for quad in range(nq):
            value = _decode_step_quad(spec, state, fine, step, quad)
            result[:, step, 4 * quad:4 * quad + 4] = (value[:, None] >> byte_shifts).astype(np.uint8)
    return result.reshape(-1, 16, 16)


def decode_ring(code, words_u32, nvals):
    """Decode a ring of `nvals` values into a flat uint8 array, verifying zero pad bits."""
    spec = _spec(code)
    w_c, w_f = ring_word_counts(spec, nvals)
    words = [int(word) & _U32 for word in np.asarray(words_u32).ravel()]
    if len(words) != w_c + w_f:
        raise ValueError(f"Incorrect number of FITQ stream words: expected {w_c + w_f}, got {len(words)}")
    steps = nvals // spec.V
    stride = spec.kS_c or spec.kS
    ring_bits = steps * stride
    cpad = 32 * w_c - ring_bits
    if cpad > 0 and (words[w_c - 1] & ((1 << cpad) - 1)):
        raise ValueError("Nonzero FITQ coarse ring pad bits")
    if spec.f_bits == 1 and (steps % 8) == 4:
        if words[w_c + w_f - 1] & 0xF0F0F0F0:
            raise ValueError("Nonzero FITQ f_bits=1 fine ring pad bits")
    elif spec.f_bits == 3 and (steps % 8) == 4:
        if (words[w_c + w_f - 2] | words[w_c + w_f - 1]) & 0xC0C0C0C0:
            raise ValueError("Nonzero FITQ f_bits=3 fine ring pad bits")
    fine = words[w_c:]
    nq = spec.V // 4
    result = np.empty(nvals, dtype=np.uint8)
    for step in range(steps):
        state = 0
        end = (step + 1) * stride
        for pos in range(end - spec.L, end):
            word, bit = divmod(pos % ring_bits, 32)
            state = (state << 1) | ((words[word] >> (31 - bit)) & 1)
        base = step * spec.V
        for quad in range(nq):
            value = _decode_step_quad(spec, state, fine, step, quad)
            result[base + 4 * quad:base + 4 * quad + 4] = [(value >> (8 * lane)) & 255 for lane in range(4)]
    return result


def decode_tile(code, words_u32):
    """Decode one 16x16 tile in row-major order."""
    return decode_ring(code, words_u32, 256).reshape(16, 16)


def packed_weight_f32(code, q_u8, unit, s_row):
    """Expand decoded q using a scalar or per-row scale (FP16 for FITQ 1.0, FP32 for FITQ 2.0)."""
    spec = _spec(code)
    values = np.asarray(q_u8, dtype=np.float32)
    if spec.version >= 2:
        scales = np.asarray(s_row, dtype=np.float32)
    else:
        scales = np.asarray(s_row, dtype=np.float16).astype(np.float32)
    if values.ndim >= 2 and scales.shape == values.shape[:-1]:
        scales = scales[..., None]
    return ((values - np.float32(spec.centre)) * np.float32(unit)) * scales


def tiles_input_to_row_major(streams, n: int, k: int, code: str | CodeSpec):
    """Convert FITQ 2.0 `input_major` `[K/16, N/16, W]` (or 2D `[K/16, (N/16)*W]`) to row-major `[N/16, (K/16)*W]`."""
    spec = _spec(code)
    nt_n, nt_k = n // 16, k // 16
    if hasattr(streams, "permute"):
        t = streams.reshape(nt_k, nt_n, spec.W)
        return t.permute(1, 0, 2).contiguous().reshape(nt_n, nt_k * spec.W)
    arr = np.asarray(streams).reshape(nt_k, nt_n, spec.W)
    return np.ascontiguousarray(arr.transpose(1, 0, 2)).reshape(nt_n, nt_k * spec.W)


def tiles_row_to_input_major(streams, n: int, k: int, code: str | CodeSpec):
    """Convert row-major `[N/16, (K/16)*W]` (or `[N/16, K/16, W]`) to FITQ 2.0 `input_major` `[K/16, N/16, W]`."""
    spec = _spec(code)
    nt_n, nt_k = n // 16, k // 16
    if hasattr(streams, "permute"):
        t = streams.reshape(nt_n, nt_k, spec.W)
        return t.permute(1, 0, 2).contiguous()
    arr = np.asarray(streams).reshape(nt_n, nt_k, spec.W)
    return np.ascontiguousarray(arr.transpose(1, 0, 2))


def quantize_activation_a8_block128(x_rot, block_size: int = 128):
    """FORMAT.md §4 normative FP32 ties-to-even block-`block_size` dynamic INT8 activation quantization.

    Accepts a NumPy array or PyTorch tensor `[M, K]`, returns `(x_q [M, K] int8, x_scale [M, K//b] float32,
    x_block_sum [M, K//b] int32)` with `b = min(block_size, largest_pow2_divisor(K))`.
    """
    if not (isinstance(block_size, int) and not isinstance(block_size, bool)
            and block_size >= 16 and (block_size & (block_size - 1)) == 0):
        raise ValueError(f"a8 block_size must be a power of 2 >= 16, got {block_size!r}")
    if hasattr(x_rot, "detach"):
        import torch
        xr = x_rot.to(dtype=torch.float32)
        m, k = xr.shape
        b = min(block_size, k & -k)
        nb = k // b
        xb = xr.reshape(m, nb, b)
        amax = xb.abs().amax(dim=-1).clamp_min(1e-8)
        s_inv = torch.full_like(amax, 127.0) / amax
        q = torch.round(xb * s_inv.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
        scale = amax / 127.0
        bsum = q.to(torch.int32).sum(dim=-1, dtype=torch.int32)
        return q.reshape(m, k), scale, bsum
    xr = np.asarray(x_rot, dtype=np.float32)
    m, k = xr.shape
    b = min(block_size, k & -k)
    nb = k // b
    xb = xr.reshape(m, nb, b)
    amax = np.maximum(np.abs(xb).max(axis=-1), np.float32(1e-8)).astype(np.float32)
    s_inv = (np.float32(127.0) / amax).astype(np.float32)
    scaled = (xb * s_inv[:, :, None]).astype(np.float32)
    q = np.clip(np.rint(scaled), np.float32(-127.0), np.float32(127.0)).astype(np.int8)
    scale = (amax / np.float32(127.0)).astype(np.float32)
    bsum = q.astype(np.int32).sum(axis=-1, dtype=np.int32)
    return q.reshape(m, k), scale, bsum


def _canon_str(s: str) -> str:
    out = ['"']
    for ch in s:
        o = ord(ch)
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif o in (0x08, 0x09, 0x0A, 0x0C, 0x0D):
            out.append({0x08: "\\b", 0x09: "\\t", 0x0A: "\\n", 0x0C: "\\f", 0x0D: "\\r"}[o])
        elif 0x20 <= o <= 0x7E:
            out.append(ch)
        elif o > 0xFFFF:
            o -= 0x10000
            out.append("\\u%04x\\u%04x" % (0xD800 | (o >> 10), 0xDC00 | (o & 0x3FF)))
        else:
            out.append("\\u%04x" % o)
    out.append('"')
    return "".join(out)


def _canon_real(x: float) -> str:
    if math.isnan(x) or math.isinf(x):
        raise ValueError("NaN / infinity")
    if x == 0.0:
        return "-0.0" if math.copysign(1.0, x) < 0 else "0.0"
    sign = "-" if x < 0 else ""
    _, digits, exp = Decimal(repr(abs(x))).as_tuple()
    ds = "".join(map(str, digits)).rstrip("0") or "0"
    xe = exp + len(digits)
    n = len(ds)
    if -4 < xe <= 16:
        if xe <= 0:
            body = "0." + "0" * (-xe) + ds
        elif xe >= n:
            body = ds + "0" * (xe - n) + ".0"
        else:
            body = ds[:xe] + "." + ds[xe:]
    else:
        e = xe - 1
        body = ds[0] + ("." + ds[1:] if n > 1 else "") + f"e{'-' if e < 0 else '+'}{abs(e):02d}"
    return sign + body


def canonical_json(v) -> str:
    """FORMAT.md §1.2 canonical ASCII JSON serializer (sorted keys, zero whitespace)."""
    if v is None:
        return "null"
    if v is True:
        return "true"
    if v is False:
        return "false"
    if type(v) is int:
        return str(v)
    if type(v) is float:
        return _canon_real(v)
    if type(v) is str:
        return _canon_str(v)
    if type(v) is list:
        return "[" + ",".join(canonical_json(x) for x in v) + "]"
    if type(v) is dict:
        return "{" + ",".join(_canon_str(k) + ":" + canonical_json(v[k]) for k in sorted(v)) + "}"
    raise ValueError(f"Unsupported JSON value type: {type(v)}")


def logical_weights_sha256_v2(tensor_sha256: dict, tensors: dict) -> str:
    """FORMAT.md §1.2 normative float-free layout-invariant `weights_sha256` for container v2."""
    logical = {}
    for name, rec in tensors.items():
        ent = {}
        for k, v in rec.items():
            if k in ("parts", "shard"):
                continue
            if k == "unit" and type(v) in (int, float):
                fv = float(v)
                if not math.isfinite(fv):
                    raise ValueError(f"non-finite unit: {v!r}")
                ent[k] = struct.pack(">f", fv).hex()
            else:
                ent[k] = v
        logical[name] = ent
    return hashlib.sha256(
        canonical_json({"tensor_sha256": tensor_sha256, "tensors": logical}).encode("ascii")
    ).hexdigest()


def pack_sign_bits(signs):
    """Pack +-1 signs as uint8 bytes, with -1 setting the corresponding bit."""
    signs = np.asarray(signs)
    if not np.all((signs == 1) | (signs == -1)):
        raise ValueError("Signs must be +1 or -1")
    bits = np.pad(signs.ravel() == -1, (0, -signs.size % 32))
    return np.packbits(bits, bitorder="little")


def unpack_sign_bits(sign_bits, n):
    """Unpack n signs into an int8 array and check zero padding."""
    packed = (np.frombuffer(sign_bits, dtype=np.uint8)
              if isinstance(sign_bits, (bytes, bytearray, memoryview))
              else np.asarray(sign_bits, dtype=np.uint8).ravel())
    if n < 0 or packed.size != 4 * ((n + 31) // 32):
        raise ValueError("Incorrect packed sign length")
    bits = np.unpackbits(packed, bitorder="little")
    if bits[n:].any():
        raise ValueError("Nonzero FITQ sign pad bits")
    return 1 - 2 * bits[:n].astype(np.int8)
