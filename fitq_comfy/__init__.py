"""FITQ 1.0 & 2.0 reference arithmetic, SM86 inference, container v2, and weight quantization."""
from .container_v2 import FitqV2File, RefusedV2, load_packed_for_fitq_layout
from .encoder import FitqQuantizedMatrix, encode_tiles, quantize_matrix
from .hadamard import hadamard_block, inv_rotate_out, rotate_in, rotate_weight
from .spec import (
    CODE_SPECS,
    CODE_SPECS_V1,
    CODE_SPECS_V2,
    CodeSpec,
    canonical_json,
    decode_ring,
    decode_tile,
    decode_tiles,
    is_v2_code,
    logical_weights_sha256_v2,
    pack_sign_bits,
    packed_weight_f32,
    quantize_activation_a8_block128,
    ring_word_counts,
    tiles_input_to_row_major,
    tiles_row_to_input_major,
    unpack_sign_bits,
)

__all__ = [
    "CODE_SPECS", "CODE_SPECS_V1", "CODE_SPECS_V2", "CodeSpec", "is_v2_code",
    "ring_word_counts", "decode_ring", "decode_tile", "decode_tiles",
    "pack_sign_bits", "packed_weight_f32", "unpack_sign_bits",
    "tiles_input_to_row_major", "tiles_row_to_input_major",
    "quantize_activation_a8_block128", "canonical_json", "logical_weights_sha256_v2",
    "FitqV2File", "RefusedV2", "load_packed_for_fitq_layout",
    "hadamard_block", "rotate_in", "inv_rotate_out", "rotate_weight",
    "FitqQuantizedMatrix", "encode_tiles", "quantize_matrix",
]
