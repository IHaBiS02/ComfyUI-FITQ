"""FITQ 1.0 stream decoding and rotated weight arithmetic."""
from dataclasses import dataclass

import numpy as np

SYAV_K = (0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED)
FITQ_K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
FITQ_K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)
_U32 = 0xFFFFFFFF
_NIBBLES = 0x0F0F0F0F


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
    sc: int = 0
    delta: int = 0
    is_q2: bool = False
    V: int = 4

    @property
    def centre(self) -> float:
        return self.centre256 / 256

    @property
    def bits(self) -> float:
        return self.kS / self.V


CODE_SPECS = {
    spec.name: spec for spec in (
        CodeSpec("t2", 0, 32347, 0.01878814958035946, 16, 0, 0, 8, 0, 32),
        CodeSpec("t2p5", 1, 32347, 0.020539404824376106, 20, 0, 0, 10, 0, 32),
        CodeSpec("t3", 2, 32347, 0.02089974470436573, 24, 0, 0, 12, 0, 32),
        CodeSpec("t3p5", 3, 5376, 0.14546477794647217, 28, 12, 16, 14, 6, 24, 2, 1, 4, True),
        CodeSpec("t4", 4, 7296, 0.12019883841276169, 32, 16, 16, 16, 8, 32, 2, 1, 4),
        CodeSpec("t5", 5, 29312, 0.033017490059137344, 40, 16, 24, 20, 8, 32, 3, 4, 7),
        CodeSpec("t6", 6, 28800, 0.036778420209884644, 48, 16, 32, 24, 8, 32, 4, 4, 3),
    )
}


def _spec(code: str | CodeSpec) -> CodeSpec:
    if isinstance(code, str):
        return CODE_SPECS[code]
    if isinstance(code, CodeSpec):
        canonical = CODE_SPECS.get(code.name)
        if canonical == code:
            return canonical
    raise ValueError(f"Unknown or invalid FITQ code spec: {code!r}")


def _fine(words, t, bits):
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


def _decode_step_values(spec, state, fine, step):
    phase = step % 4
    if spec.f_bits:
        a = (state * FITQ_K0[phase]) & _U32
        coarse = (a & _NIBBLES) + ((a >> 4) & _NIBBLES)
        if not spec.is_q2:
            coarse += (state * FITQ_K1[phase]) & _NIBBLES
        return spec.sc * coarse + spec.delta * _fine(fine, step, spec.f_bits)
    a = (state * SYAV_K[phase]) & _U32
    return (a & 0x87878787) * 17 + a


def decode_tiles(code, words_u32):
    """Decode a batch of complete tiles, vectorizing across tile streams."""
    spec = _spec(code)
    words = np.asarray(words_u32).astype(np.uint32, copy=False)
    if words.ndim != 2 or words.shape[1] != spec.W:
        raise ValueError("Expected a matrix with one complete FITQ stream per row")
    stride = spec.kS_c or spec.kS
    ring_words = 2 * stride
    fine = words[:, ring_words:].T
    result = np.empty((len(words), 64, 4), dtype=np.uint8)
    for step in range(64):
        start = ((step + 1) * stride - spec.L) % (32 * ring_words)
        index, shift = divmod(start, 32)
        state = words[:, index] << shift
        if shift:
            state |= words[:, (index + 1) % ring_words] >> (32 - shift)
        value = _decode_step_values(spec, state >> (32 - spec.L), fine, step)
        result[:, step, :] = (value[:, None] >> np.arange(0, 32, 8, dtype=np.uint32))
    return result.reshape(-1, 16, 16)


def decode_ring(code, words_u32, nvals):
    """Decode a ring of 32*n values into a flat uint8 array."""
    spec = _spec(code)
    if nvals <= 0 or nvals % 32:
        raise ValueError("nvals must be a positive multiple of 32")
    words = [int(word) & _U32 for word in np.asarray(words_u32).ravel()]
    steps = nvals // 4
    stride = spec.kS_c or spec.kS
    ring_bits = steps * stride
    coarse_words = (ring_bits + 31) // 32
    if len(words) != (steps * spec.kS + 31) // 32:
        raise ValueError("Incorrect number of FITQ stream words")
    if words[coarse_words - 1] & ((1 << (-ring_bits % 32)) - 1):
        raise ValueError("Nonzero FITQ ring pad bits")
    fine = words[coarse_words:]
    result = np.empty(nvals, dtype=np.uint8)
    for step in range(steps):
        state = 0
        end = (step + 1) * stride
        for pos in range(end - spec.L, end):
            word, bit = divmod(pos % ring_bits, 32)
            state = (state << 1) | ((words[word] >> (31 - bit)) & 1)
        value = _decode_step_values(spec, state, fine, step)
        result[4 * step:4 * step + 4] = [(value >> (8 * lane)) & 255 for lane in range(4)]
    return result


def decode_tile(code, words_u32):
    """Decode one 16×16 tile in row-major order."""
    return decode_ring(code, words_u32, 256).reshape(16, 16)


def packed_weight_f32(code, q_u8, unit, s_row_f16):
    """Expand decoded q using a scalar or one fp16 scale per row."""
    values = np.asarray(q_u8, dtype=np.float32)
    scales = np.asarray(s_row_f16, dtype=np.float16).astype(np.float32)
    if values.ndim >= 2 and scales.shape == values.shape[:-1]:
        scales = scales[..., None]
    return ((values - np.float32(_spec(code).centre)) * np.float32(unit)) * scales


def pack_sign_bits(signs):
    """Pack ±1 signs as uint8 bytes, with -1 setting the corresponding bit."""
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
