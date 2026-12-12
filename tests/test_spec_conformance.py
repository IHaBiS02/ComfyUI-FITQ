"""Conformance against the published FITQ 1.0 section 6.8 vectors."""
from dataclasses import dataclass, field
import os
from pathlib import Path
import unittest

import numpy as np
import torch

from fitq_comfy import (
    CODE_SPECS, decode_ring, decode_tile, pack_sign_bits, packed_weight_f32,
    unpack_sign_bits,
)
from fitq_comfy.cuda_rt import decode_ring_u8, dequant_u8

_DEFAULT_FORMAT = Path(__file__).resolve().parents[2] / (
    ".gemini/antigravity-cli/brain/"
    "3a0d27cb-b790-4d86-af9a-fae482a2ac53/scratch/fitq-upstream/FORMAT.md"
)


@dataclass
class Vector:
    code: str
    nvals: int
    words: list = field(default_factory=list)
    prefix: list = field(default_factory=list)
    total: int = 0
    checksum: int = 0
    unit: int | None = None
    row_scale: int | None = None
    weights: list = field(default_factory=list)


def read_vectors():
    path = Path(os.environ.get("FITQ_FORMAT_PATH", _DEFAULT_FORMAT))
    body = path.read_text().split("<!-- vectors:begin -->")[1].split("<!-- vectors:end -->")[0]
    vectors = []
    for line in body.splitlines():
        if not line or line.startswith("```"):
            continue
        key, *values = line.split()
        if key == "code":
            vector = Vector(values[0], int(values[2]) if len(values) == 3 else 256)
            vectors.append(vector)
        elif key == "words":
            vector.words.extend(int(word, 16) for word in values)
        elif key.startswith("q["):
            vector.prefix.extend(map(int, values))
        elif key == "sum":
            vector.total = int(values[0])
        elif key == "check":
            vector.checksum = int(values[0], 16)
        elif key == "unit":
            vector.unit = int(values[0].split(":")[1], 16)
        elif key == "srow":
            vector.row_scale = int(values[0], 16)
        elif key == "w[0:8]":
            vector.weights = [int(word, 16) for word in values]
        else:
            raise ValueError(f"Unknown vector field {key}")
    if len(vectors) != 19:
        raise ValueError(f"Expected 19 FITQ 1.0 vectors, got {len(vectors)}")
    return vectors


def sm86_available():
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 6)


class SpecConformance(unittest.TestCase):
    def check_vector(self, vector, q):
        np.testing.assert_array_equal(q[:len(vector.prefix)], vector.prefix)
        self.assertEqual(int(q.sum()), vector.total)
        self.assertEqual(int(q @ np.arange(1, q.size + 1, dtype=np.int64)) & 0xffffffff,
                         vector.checksum)
        if vector.weights:
            unit = np.array(vector.unit, dtype=np.uint32).view(np.float32)
            scale = np.array(vector.row_scale, dtype=np.uint16).view(np.float16)
            self.assertEqual(CODE_SPECS[vector.code].default_unit, unit)
            weights = packed_weight_f32(vector.code, q[:8], unit, scale)
            np.testing.assert_array_equal(weights.view(np.uint32), vector.weights)

    def test_python_vectors(self):
        for vector in read_vectors():
            with self.subTest(code=vector.code, nvals=vector.nvals):
                q = decode_ring(vector.code, vector.words, vector.nvals)
                self.check_vector(vector, q)
                if vector.nvals == 256:
                    np.testing.assert_array_equal(decode_tile(vector.code, vector.words).ravel(), q)

    def test_zero_streams_and_padding(self):
        for code, spec in CODE_SPECS.items():
            with self.subTest(code=code):
                self.assertFalse(decode_tile(code, [0] * spec.W).any())
        for code in ("t2p5", "t3p5"):
            words = [0] * ((CODE_SPECS[code].kS + 3) // 4)
            index = 2 if code == "t2p5" else 1
            words[index] = 1
            with self.assertRaisesRegex(ValueError, "pad"):
                decode_ring(code, words, 32)

    def test_sign_bits(self):
        signs = np.ones(35, dtype=np.int8)
        signs[[0, 7, 8, 31, 34]] = -1
        packed = pack_sign_bits(signs)
        np.testing.assert_array_equal(packed, [129, 1, 0, 128, 4, 0, 0, 0])
        np.testing.assert_array_equal(unpack_sign_bits(packed.tobytes(), 35), signs)
        packed[-1] = 1
        with self.assertRaisesRegex(ValueError, "pad"):
            unpack_sign_bits(packed, 35)

    @unittest.skipUnless(sm86_available(), "Requires a CUDA SM86 device")
    def test_cuda_vectors(self):
        for vector in read_vectors():
            with self.subTest(code=vector.code, nvals=vector.nvals):
                words = torch.from_numpy(np.array(vector.words, dtype=np.uint32)).cuda()
                if vector.nvals == 256:
                    q = dequant_u8(vector.code, words.reshape(1, -1), 16, 16).flatten()
                else:
                    q = decode_ring_u8(vector.code, words.view(torch.int32), vector.nvals)
                q = q.cpu().numpy()
                self.check_vector(vector, q)
                np.testing.assert_array_equal(q, decode_ring(vector.code, vector.words, vector.nvals))
