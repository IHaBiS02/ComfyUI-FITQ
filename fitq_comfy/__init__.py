"""FITQ 1.0 reference arithmetic, SM86 inference, and weight quantization."""
from .encoder import FitqQuantizedMatrix, encode_tiles, quantize_matrix
from .hadamard import hadamard_block, inv_rotate_out, rotate_in, rotate_weight
from .spec import (
    CODE_SPECS, CodeSpec, decode_ring, decode_tile, pack_sign_bits,
    packed_weight_f32, unpack_sign_bits,
)

__all__ = [
    "CODE_SPECS", "CodeSpec", "decode_ring", "decode_tile", "pack_sign_bits",
    "packed_weight_f32", "unpack_sign_bits", "hadamard_block", "rotate_in",
    "inv_rotate_out", "rotate_weight", "FitqQuantizedMatrix", "encode_tiles", "quantize_matrix",
]
