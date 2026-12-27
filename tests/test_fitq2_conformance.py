"""FITQ 2.0 specification conformance, Container v2, SM86 CUDA kernels, encoder, auto-budget, and ComfyUI tests."""
from __future__ import annotations

import base64
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np
import torch
import torch.nn.functional as F

from fitq_comfy import (
    CODE_SPECS,
    CODE_SPECS_V1,
    CODE_SPECS_V2,
    FitqV2File,
    RefusedV2,
    cuda_rt,
    decode_ring,
    decode_tile,
    encode_tiles,
    inv_rotate_out,
    is_v2_code,
    load_packed_for_fitq_layout,
    logical_weights_sha256_v2,
    pack_sign_bits,
    packed_weight_f32,
    quantize_activation_a8_block128,
    quantize_matrix,
    ring_word_counts,
    rotate_in,
    tiles_input_to_row_major,
    tiles_row_to_input_major,
)
from fitq_comfy import ops
from fitq_comfy.quantizer.sensitivity import (
    default_budget_codes,
    layer_storage_bytes,
    solve_bit_budget,
)
from test_spec_conformance import sm86_available

REPO_ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_V2_ROOT = REPO_ROOT.parent / "fitq-2.0"
UPSTREAM_VECTORS_V2 = UPSTREAM_V2_ROOT / "vectors_v2"

ALL_15_V2_CODES = (
    "fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75",
    "fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6",
)
SHORT_RINGS_V2 = (
    ("fq0p5", 64),
    ("fq0p75", 192),
    ("fq1", 160),
    ("fq5p5", 128),
)

# Normative FP32 unit IEEE-754 hex from Morrowmake/fitq FORMAT.md / check_spec_20.py
EXPECTED_V2_UNITS_HEX = {
    "fq0p5":  0x3F40BFF2,
    "fq0p75": 0x3FA43882,
    "fq1":    0x3E56958A,
    "fq1p25": 0x3E18AD25,
    "fq1p5":  0x3E19EED5,
    "fq1p75": 0x3E24ED9B,
    "fq2":    0x3E004030,
    "fq2p5":  0x3E05617A,
    "fq3":    0x3E18A01C,
    "fq3p5":  0x3E14F4B8,
    "fq4":    0x3DF62ACF,
    "fq4p5":  0x3DFCE181,
    "fq5":    0x3D073D59,
    "fq5p5":  0x3D1DDC2B,
    "fq6":    0x3D116618,
}


def _deterministic_v2_words(code_name: str, ring_vals: int) -> np.ndarray:
    spec = CODE_SPECS_V2[code_name]
    n_steps = ring_vals // spec.V
    wc, wf = ring_word_counts(spec, ring_vals)
    total = wc + wf
    words = []
    for i in range(total):
        h = hashlib.sha256(f"fitq20-golden:{code_name}:{ring_vals}:{i}".encode()).digest()
        words.append(int.from_bytes(h[:4], "little"))
    cpad = 32 * wc - n_steps * spec.kS_c
    if cpad > 0:
        words[wc - 1] &= (~((1 << cpad) - 1)) & 0xFFFFFFFF
    if spec.f_bits == 1 and (n_steps % 8) == 4:
        words[wc + wf - 1] &= 0x0F0F0F0F
    elif spec.f_bits == 3 and (n_steps % 8) == 4:
        words[wc + wf - 2] &= 0x3F3F3F3F
        words[wc + wf - 1] &= 0x3F3F3F3F
    return np.asarray(words, dtype=np.uint32)


def _independent_scalar_decode_v2(code_name: str, words: np.ndarray, ring_vals: int) -> np.ndarray:
    """Independent scalar-bit reference decoder matching FORMAT.md §2-3 word-for-word."""
    K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
    K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)
    sp = CODE_SPECS_V2[code_name]
    n_steps = ring_vals // sp.V
    wc, wf = ring_word_counts(sp, ring_vals)
    B = n_steps * sp.kS_c
    fw = [0] * n_steps
    pw = [int(x) for x in words[wc:]]
    if sp.f_bits == 1:
        for t in range(n_steps):
            fw[t] = (pw[t // 8] >> (t % 8)) & 0x01010101
    elif sp.f_bits == 2:
        for t in range(n_steps):
            fw[t] = (pw[t // 4] >> (2 * (t % 4))) & 0x03030303
    elif sp.f_bits == 4:
        for t in range(n_steps):
            fw[t] = (pw[t // 2] >> (4 * (t % 2))) & 0x0F0F0F0F
    elif sp.f_bits == 3:
        for t in range(n_steps):
            g, s = t // 8, t % 8
            if s < 6:
                fw[t] = (pw[3 * g + (s // 2)] >> (3 * (s % 2))) & 0x07070707
            elif s == 6:
                fw[t] = ((pw[3 * g] >> 6) & 0x03030303) | ((pw[3 * g + 1] >> 4) & 0x04040404)
            else:
                fw[t] = ((pw[3 * g + 1] >> 7) & 0x01010101) | ((pw[3 * g + 2] >> 5) & 0x06060606)

    out = np.empty(ring_vals, dtype=np.uint8)
    for t in range(n_steps):
        end_bit = (t + 1) * sp.kS_c
        st = 0
        for i in range(sp.L):
            pos = (end_bit - sp.L + i) % B
            bit = (int(words[pos >> 5]) >> (31 - (pos & 31))) & 1
            st = (st << 1) | bit
        ph = t & 3
        a = (st * K0[ph]) & 0xFFFFFFFF
        b = (st * K1[ph]) & 0xFFFFFFFF
        for qi in range(sp.V // 4):
            if sp.family == "V16_LIN":
                cw = (a >> (2 * qi)) & 0x03030303
            elif sp.family == "V16_TERN":
                s_val = (a - ((a >> 1) & 0x55555555)) & 0xFFFFFFFF
                cw = (s_val >> (2 * qi)) & 0x03030303
            elif sp.family == "U4_V8":
                cw = (a & 0x0F0F0F0F) if qi == 0 else ((a >> 4) & 0x0F0F0F0F)
            elif sp.family == "Q2":
                x = a if qi == 0 else b
                cw = (x - 15 * ((x >> 4) & 0x0F0F0F0F)) & 0xFFFFFFFF
            elif sp.family == "Q3":
                cw = ((a - 15 * ((a >> 4) & 0x0F0F0F0F)) + (b & 0x0F0F0F0F)) & 0xFFFFFFFF
            else:
                cw = ((a - 15 * ((a >> 4) & 0x0F0F0F0F)) + (b - 15 * ((b >> 4) & 0x0F0F0F0F))) & 0xFFFFFFFF
            for e in range(4):
                v = 4 * qi + e
                cv = (cw >> (8 * e)) & 0xFF
                fv = ((fw[t] >> (8 * e)) & 0xFF) if sp.f_bits > 0 else 0
                out[t * sp.V + v] = sp.sc * cv + sp.delta * fv
    return out


class Fitq2SpecConformance(unittest.TestCase):
    def test_code_tables_and_ieee_units(self):
        self.assertEqual(len(CODE_SPECS_V1), 7)
        self.assertEqual(len(CODE_SPECS_V2), 15)
        self.assertEqual(len(CODE_SPECS), 22)
        for name in ALL_15_V2_CODES:
            sp = CODE_SPECS_V2[name]
            self.assertTrue(is_v2_code(name))
            self.assertEqual(sp.version, 2)
            u_hex = struct.unpack("<I", struct.pack("<f", sp.default_unit))[0]
            self.assertEqual(u_hex, EXPECTED_V2_UNITS_HEX[name], f"{name}: unit hex mismatch")
            # All-zero stream decodes to all-zero q
            zeros = np.zeros(sp.W, dtype=np.uint32)
            q0 = decode_tile(name, zeros)
            self.assertEqual(q0.shape, (16, 16))
            self.assertTrue(np.all(q0 == 0))
        for name in CODE_SPECS_V1:
            self.assertFalse(is_v2_code(name))
            self.assertEqual(CODE_SPECS_V1[name].version, 1)

    def test_all_19_golden_vectors_and_pad_refusals(self):
        # 15 full 256-value tiles + 4 short rings
        vectors = [(c, 256) for c in ALL_15_V2_CODES] + list(SHORT_RINGS_V2)
        for cname, rvals in vectors:
            with self.subTest(code=cname, nvals=rvals):
                sp = CODE_SPECS_V2[cname]
                words = _deterministic_v2_words(cname, rvals)
                q = decode_ring(cname, words, rvals)
                q_ref = _independent_scalar_decode_v2(cname, words, rvals)
                np.testing.assert_array_equal(q, q_ref)
                # FP32 s_row weight formula 0-ULP check
                w_f32 = packed_weight_f32(cname, q, sp.default_unit, 0.1375)
                expected_w = ((q.astype(np.float32) - np.float32(sp.centre)) * np.float32(sp.default_unit)) * np.float32(0.1375)
                np.testing.assert_array_equal(w_f32.view(np.uint32), expected_w.view(np.uint32))
                # Signed-i8 factored-centre dot equivalence
                a_i8 = np.array([(((i * 7 - 31) % 61) or 1) for i in range(rvals)], dtype=np.int8)
                sum_a = int(a_i8.astype(np.int64).sum())
                dot_u = int((q.astype(np.int64) * a_i8.astype(np.int64)).sum())
                qs8 = (q ^ np.uint8(0x80)).view(np.int8)
                dot_s = int((qs8.astype(np.int64) * a_i8.astype(np.int64)).sum())
                self.assertEqual(dot_u - 128 * sum_a, dot_s)

        # Planted pad-bit & V=16 width refusals
        with self.assertRaises(ValueError):
            decode_ring("fq0p5", np.zeros(1, dtype=np.uint32), 32)
        with self.assertRaises(ValueError):
            decode_ring("fq0p5", np.zeros(2, dtype=np.uint32), 96)
        bad_fq2p5 = np.zeros(8, dtype=np.uint32)
        bad_fq2p5[7] = 1
        with self.assertRaises(ValueError):
            decode_ring("fq2p5", bad_fq2p5, 96)
        bad_fq1p75 = np.zeros(6, dtype=np.uint32)
        bad_fq1p75[5] = 1
        with self.assertRaises(ValueError):
            decode_ring("fq1p75", bad_fq1p75, 96)
        # Nonzero fine pad bits in fq3 (nvals=144 invalid, nvals=160 valid -> 40 steps -> rem 0; nvals=112 invalid;
        # nvals=16 -> invalid; nvals=144 invalid. Use nvals=48? No, nvals%32==0 -> nvals=112 invalid, nvals=32 -> 8 steps,
        # nvals=48 invalid. Wait: for f_bits=1 or 3, n_steps%8==4 happens at nvals=4*12=48? No, 32/4=8!
        # Since nvals%32==0 and V=4 -> n_steps is always a multiple of 8 for f_bits>0; check nvals=112 refused:)
        with self.assertRaises(ValueError):
            decode_ring("fq5", np.zeros(24, dtype=np.uint32), 112)

    def test_normative_float_free_weights_sha256_v2(self):
        # Exact FORMAT.md §1.2 normative test vector
        unit_f32 = struct.unpack(">f", bytes.fromhex("3f40bff2"))[0]
        tsha = {
            "L0.in.q": "11" * 32,
            "model.layers.0.self_attn.q_proj.weight": "22" * 32,
        }
        tens_single = {
            "L0.in.q": {
                "block": 16, "kind": "signs", "layer": 0, "n": 16, "parts": {"bits": "L0.in.q.signs"},
                "role": "signs", "shape": [16], "shard": 0,
            },
            "model.layers.0.self_attn.q_proj.weight": {
                "code": "fq0p5", "effort": "1x", "kind": "packed", "layer": 0,
                "parts": {
                    "s_row": "model.layers.0.self_attn.q_proj.weight.s_row",
                    "streams": "model.layers.0.self_attn.q_proj.weight.streams",
                },
                "role": "attn", "rot_in": 16, "rot_out": 1, "shape": [16, 16], "sign_in": "L0.in.q",
                "tile_order": "input_major", "unit": unit_f32, "shard": 0,
            },
        }
        tens_sharded = {k: dict(v, shard=idx) for idx, (k, v) in enumerate(sorted(tens_single.items()))}
        got_s = logical_weights_sha256_v2(tsha, tens_single)
        got_sh = logical_weights_sha256_v2(tsha, tens_sharded)
        self.assertEqual(got_s, got_sh)
        if (UPSTREAM_V2_ROOT / "FORMAT.md").is_file():
            import re
            txt = (UPSTREAM_V2_ROOT / "FORMAT.md").read_text(encoding="utf-8")
            m = re.search(
                r"<!-- weights-sha256-v2:begin -->\s*```[a-z]*\n(.*?)```\s*<!-- weights-sha256-v2:end -->",
                txt, re.S,
            )
            self.assertIsNotNone(m)
            kv = dict(line.split(" ", 1) for line in m.group(1).splitlines() if line.strip())
            self.assertEqual(got_s, kv["weights_sha256"])

    def test_a8_block128_ties_and_zero_floor_cpu(self):
        x = np.zeros((1, 256), dtype=np.float32)
        x[0, :8] = [127.0, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5, -127.0]
        a, sc, sums = quantize_activation_a8_block128(x, block_size=128)
        self.assertEqual(a[0, :8].tolist(), [127, 0, 2, 2, 0, -2, -2, -127])
        self.assertEqual(sc[0, 0], np.float32(1.0))
        self.assertEqual(sc[0, 1], np.float32(np.float32(1e-8) / np.float32(127.0)))
        self.assertEqual(sums[0, 0], int(a[0, :128].astype(np.int32).sum()))
        self.assertEqual(sums[0, 1], 0)

    def test_tile_order_roundtrip(self):
        rng = np.random.default_rng(42)
        row_maj = rng.integers(0, 2**32, size=(2, 3 * 16), dtype=np.uint32)
        inp_maj = tiles_row_to_input_major(row_maj, 32, 48, "fq2")
        self.assertEqual(inp_maj.shape, (3, 2, 16))
        back = tiles_input_to_row_major(inp_maj, 32, 48, "fq2")
        np.testing.assert_array_equal(back, row_maj)

    @unittest.skipUnless(UPSTREAM_VECTORS_V2.is_dir(), "Upstream fitq-2.0/vectors_v2 not present")
    def test_upstream_vectors_v2_containers_and_e2e_cpu(self):
        exp = json.loads((UPSTREAM_VECTORS_V2 / "EXPECTED.json").read_text(encoding="utf-8"))
        f_single = FitqV2File(UPSTREAM_VECTORS_V2 / "single")
        f_sharded = FitqV2File(UPSTREAM_VECTORS_V2 / "sharded")
        self.assertEqual(f_single.weights_sha256, f_sharded.weights_sha256)
        for label, ff in (("single", f_single), ("sharded", f_sharded)):
            want = exp["files"][label]
            self.assertEqual(ff.weights_sha256, want["weights_sha256"])
            for name, twant in want["tensors"].items():
                kind = twant["kind"]
                stored, w_rot, w_orig = ff.decode(name)
                if kind == "signs":
                    self.assertEqual(hashlib.sha256(stored.tobytes()).hexdigest(), twant["neg_sha256"])
                elif kind == "exact":
                    self.assertEqual(ff.tensors[name]["dtype"], twant["dtype"])
                    self.assertEqual(hashlib.sha256(stored.tobytes()).hexdigest(), twant["raw_sha256"])
                elif kind in ("packed", "plain8"):
                    self.assertEqual(hashlib.sha256(w_rot.tobytes()).hexdigest(), twant["rotated_f32_sha256"], name)
                    self.assertEqual(hashlib.sha256(w_orig.tobytes()).hexdigest(), twant["orig_f32_sha256"], name)
                    if "orig_f32_b64" in twant:
                        self.assertEqual(base64.b64encode(w_orig.tobytes()).decode("ascii"), twant["orig_f32_b64"])
                elif kind in ("int8row", "packedrow"):
                    self.assertEqual(hashlib.sha256(w_orig.tobytes()).hexdigest(), twant["values_f32_sha256"], name)

        # E2E 256x512 all 15 codes on CPU (exact SHA256 of dot_u8 & y_fp32, plus y_a8!)
        e2e_dir = UPSTREAM_VECTORS_V2 / "e2e_256x512"
        e2e_exp = json.loads((e2e_dir / "e2e_expected.json").read_text(encoding="utf-8"))
        ref_npz = np.load(e2e_dir / e2e_exp["reference_npz"])
        x_in = torch.from_numpy(ref_npz["X"].copy())  # [4, 512] f32
        x_q_blk = ref_npz["X_q"].reshape(4, 4, 128).astype(np.int32)
        f_e2e = FitqV2File(e2e_dir)
        self.assertEqual(f_e2e.weights_sha256, e2e_exp["weights_sha256"])
        for cname, cwant in e2e_exp["codes"].items():
            with self.subTest(code=cname):
                tname = cwant["tensor"]
                # Verify exact dot_u8 SHA256 and exact FP64->FP32 y_fp32 SHA256
                q_u8, _, w_orig = f_e2e.decode(tname)
                dot_u8 = np.einsum("mbk,nbk->mnb", x_q_blk, q_u8.reshape(256, 4, 128).astype(np.int32), optimize=True).astype(np.int32)
                self.assertEqual(hashlib.sha256(np.ascontiguousarray(dot_u8, dtype="<i4").tobytes()).hexdigest(), cwant["dot_u8_sha256"])
                y_fp32 = np.einsum("mk,nk->mn", x_in.numpy().astype(np.float64), w_orig.astype(np.float64), optimize=False).astype(np.float32)
                self.assertEqual(hashlib.sha256(y_fp32.tobytes()).hexdigest(), cwant["y_fp32_sha256"])
                # Verify y_a8 via ops.fitq_linear(..., a8_block_size=128) on CPU
                d = load_packed_for_fitq_layout(f_e2e, tname)
                y_a8 = ops.fitq_linear(
                    x_in, d["streams"], d["s_row"], d["code"], d["unit"],
                    d["rot_in"], d["rot_out"], d["sign_in"], d["sign_out"],
                    out_dtype=torch.float32, a8_block_size=128,
                ).numpy()
                y_a8_ref = ref_npz[f"y_a8__{cname}"]
                # CPU eager uses FP32 FWHT vs reference FP64 FWHT (max diff ~1e-5 on values of magnitude ~10)
                np.testing.assert_allclose(y_a8, y_a8_ref, atol=2e-5, rtol=1e-4)

    def test_auto_budget_dp_and_polish_v2_exact_bytes(self):
        # Verify exact FP32 (4 B/row) vs FP16 (2 B/row) scale byte accounting
        b_v2 = layer_storage_bytes((2048, 2048), "fq4", rot_in=1024, rot_out=1)
        b_v1 = layer_storage_bytes((2048, 2048), "t4", rot_in=1024, rot_out=1)
        # Same streams (32 words/tile * 4 B * 128*128 = 2,097,152 B), signs (256 B), scale diff = 2 * 2048 = 4096 B
        self.assertEqual(b_v2 - b_v1, 2 * 2048)

        allowed_3, lo_3, hi_3 = default_budget_codes(2, 3.0)
        self.assertIn("fq1p5", allowed_3)
        self.assertIn("fq6", allowed_3)
        self.assertTrue(all(is_v2_code(c) for c in allowed_3))

        # Construct realistic multi-shape DiT layers with distinct sensitivities
        stats = {}
        for i in range(24):
            shape = (2048, 2048) if i % 3 != 2 else (8192, 2048)
            sens = 1e-4 * (1.25 ** (i % 12))
            stats[f"blocks.{i}.proj.weight"] = {
                "numel": shape[0] * shape[1],
                "shape": list(shape),
                "rot_in": 1024,
                "rot_out": 1,
                "err_low": sens * 10.0,
                "err_high": sens * 0.5,
                "sensitivity": sens * 9.5,
                "low_code": lo_3,
                "high_code": hi_3,
            }
        for target in (3.0, 4.5):
            cmap, summary = solve_bit_budget(stats, target_bpw=target, fitq_version=2)
            self.assertEqual(len(cmap), len(stats))
            self.assertTrue(all(is_v2_code(c) for c in cmap.values()))
            self.assertLessEqual(summary["achieved_effective_bpw"], target + 1e-4)
            self.assertGreater(summary["achieved_effective_bpw"], target - 0.15)
            # Higher-sensitivity layers receive >= bits than lowest-sensitivity layer of same shape
            self.assertGreaterEqual(
                CODE_SPECS[cmap["blocks.9.proj.weight"]].bits,
                CODE_SPECS[cmap["blocks.0.proj.weight"]].bits,
            )


@unittest.skipUnless(sm86_available(), "Requires a CUDA SM86 device")
class Fitq2CudaConformance(unittest.TestCase):
    def test_all_19_golden_vectors_cuda_exact(self):
        vectors = [(c, 256) for c in ALL_15_V2_CODES] + list(SHORT_RINGS_V2)
        for cname, rvals in vectors:
            with self.subTest(code=cname, nvals=rvals):
                words = _deterministic_v2_words(cname, rvals)
                ref = decode_ring(cname, words, rvals)
                gpu_w = torch.from_numpy(words).cuda()
                got = cuda_rt.decode_ring_u8(cname, gpu_w, rvals).cpu().numpy()
                np.testing.assert_array_equal(got, ref)

    def test_centered_s8_algebraic_identity_all_15_codes(self):
        rng = np.random.default_rng(77)
        for cname in ALL_15_V2_CODES:
            sp = CODE_SPECS_V2[cname]
            scale_mult, rem_centre = ops._CENTERED_SPEC[sp.code_id]
            with self.subTest(code=cname):
                words = rng.integers(0, 2**32, (2, 4 * sp.W), dtype=np.uint32)
                gw = torch.from_numpy(words).cuda()
                q_u8 = cuda_rt.dequant_u8(cname, gw, 32, 64).float()
                w_c = cuda_rt.dequant_s8_centered(cname, gw, 32, 64).float()
                lhs = scale_mult * w_c - rem_centre
                rhs = q_u8 - sp.centre
                torch.testing.assert_close(lhs, rhs, atol=0, rtol=0)
                # Also verify non-64-multiple width (K=48 -> scalar dequant_s8_centered path)
                words48 = rng.integers(0, 2**32, (2, 3 * sp.W), dtype=np.uint32)
                gw48 = torch.from_numpy(words48).cuda()
                q_u8_48 = cuda_rt.dequant_u8(cname, gw48, 32, 48).float()
                w_c_48 = cuda_rt.dequant_s8_centered(cname, gw48, 32, 48).float()
                torch.testing.assert_close(scale_mult * w_c_48 - rem_centre, q_u8_48 - sp.centre, atol=0, rtol=0)

    def test_a8_block128_cuda_ties_and_zero_floor(self):
        x = np.zeros((3, 256), dtype=np.float32)
        x[0, :8] = [127.0, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5, -127.0]
        for i in range(8, 128):
            x[0, i] = float(np.float32(math.sin(i * 1.3) * 37.25))
        x[1] = np.linspace(-3.5, 4.25, 256, dtype=np.float32)
        x[2] = 0.0
        a_ref, sc_ref, sum_ref = quantize_activation_a8_block128(x, block_size=128)
        a_gpu, sc_gpu, sum_gpu = cuda_rt.fwht_quant_i8_block(torch.from_numpy(x).cuda(), block_size=128)
        np.testing.assert_array_equal(a_gpu.cpu().numpy(), a_ref)
        np.testing.assert_array_equal(sc_gpu.cpu().numpy().view(np.uint32), sc_ref.view(np.uint32))
        np.testing.assert_array_equal(sum_gpu.cpu().numpy(), sum_ref)

    @unittest.skipUnless(UPSTREAM_VECTORS_V2.is_dir(), "Upstream fitq-2.0/vectors_v2 not present")
    def test_upstream_e2e_256x512_cuda_all_15_codes(self):
        e2e_dir = UPSTREAM_VECTORS_V2 / "e2e_256x512"
        e2e_exp = json.loads((e2e_dir / "e2e_expected.json").read_text(encoding="utf-8"))
        ref_npz = np.load(e2e_dir / e2e_exp["reference_npz"])
        x_gpu = torch.from_numpy(ref_npz["X"].copy()).cuda()
        f_e2e = FitqV2File(e2e_dir)
        for cname, cwant in e2e_exp["codes"].items():
            with self.subTest(code=cname):
                d = load_packed_for_fitq_layout(f_e2e, cwant["tensor"], device="cuda")
                # Verify pre-inv_hadamard rotated output AND full end-to-end rotated output on CUDA
                y_rot_a8 = ops.fitq_linear(
                    x_gpu, d["streams"], d["s_row"], d["code"], d["unit"],
                    d["rot_in"], 1, d["sign_in"], None,
                    out_dtype=torch.float32, a8_block_size=128,
                ).cpu().numpy()
                np.testing.assert_allclose(y_rot_a8, ref_npz[f"y_rot_a8__{cname}"], atol=2e-5, rtol=1e-4)
                y_a8 = ops.fitq_linear(
                    x_gpu, d["streams"], d["s_row"], d["code"], d["unit"],
                    d["rot_in"], d["rot_out"], d["sign_in"], d["sign_out"],
                    out_dtype=torch.float32, a8_block_size=128,
                ).cpu().numpy()
                np.testing.assert_allclose(y_a8, ref_npz[f"y_a8__{cname}"], atol=2e-5, rtol=1e-4)

    def test_fitq2_hybrid_cutlass_and_gemm_paths(self):
        gen = torch.Generator().manual_seed(2026)
        rng = np.random.default_rng(2026)
        # Test zero-centre codes (fq0p5, fq2, fq3, fq4, fq4p5, fq6) and rank-1 codes (fq5, fq5p5)
        for cname in ("fq0p5", "fq1", "fq1p75", "fq3", "fq4", "fq4p5", "fq5", "fq5p5", "fq6"):
            sp = CODE_SPECS_V2[cname]
            for m, n, k in ((17, 64, 128), (256, 256, 256)):
                with self.subTest(code=cname, m=m, n=n, k=k):
                    words = rng.integers(0, 2**32, (n // 16, k // 16 * sp.W), dtype=np.uint32)
                    gw = torch.from_numpy(words).view(torch.int32).cuda()
                    s_row = (torch.rand(n, generator=gen, dtype=torch.float32) + 0.25).cuda()
                    signs = torch.from_numpy(pack_sign_bits(rng.choice([-1, 1], size=k))).view(torch.int32).cuda()
                    bias = torch.randn(n, generator=gen, dtype=torch.bfloat16).cuda()
                    residual = torch.randn(m, n, generator=gen, dtype=torch.bfloat16).cuda()
                    x = torch.randn(m, k, generator=gen, dtype=torch.bfloat16).cuda()
                    y = ops.fitq_linear(
                        x, gw, s_row, cname, sp.default_unit, 64, 1, signs, None,
                        bias=bias, residual=residual, residual_scale=0.5, out_dtype=torch.bfloat16,
                    )
                    w_ref = ops.fitq_dequantize(gw, s_row, cname, sp.default_unit, 64, 1, signs, None, torch.float32)
                    y_ref = (F.linear(x.float(), w_ref, bias.float()) * 0.5 + residual.float()).to(torch.bfloat16)
                    # INT8 activation quantization differs slightly from FP32 reference; verify tight correlation
                    rel = ((y.float() - y_ref.float()).norm() / y_ref.float().norm()).item()
                    self.assertLess(rel, 0.03)

    def test_fitq2_ctypes_vs_cpp_runtime_parity(self):
        rng = np.random.default_rng(123)
        sp = CODE_SPECS_V2["fq4"]
        n, k = 64, 128
        words = torch.from_numpy(rng.integers(0, 2**32, (n // 16, k // 16 * sp.W), dtype=np.uint32)).cuda()
        x = torch.randn(32, k, device="cuda", dtype=torch.float32)
        q_cpp = cuda_rt.dequant_u8("fq4", words, n, k)
        qc_cpp = cuda_rt.dequant_s8_centered("fq4", words, n, k)
        a_cpp, sc_cpp, sum_cpp = cuda_rt.fwht_quant_i8_block(x, block_size=128)

        cubin_bytes = cuda_rt.build_cubin("fitq_kernels_v2.cu", arch=cuda_rt._device_arch(words.device)).read_bytes()
        rt_ct = cuda_rt._CtypesRuntime(cubin_bytes)
        dev = words.device.index
        q_ct = torch.empty((n, k), device=words.device, dtype=torch.uint8)
        rt_ct.dequant_u8(dev, words.data_ptr(), q_ct.data_ptr(), (n // 16) * (k // 16), k, sp.code_id, 256)
        qc_ct = torch.empty((n, k), device=words.device, dtype=torch.int8)
        rt_ct.dequant_s8_centered(dev, words.data_ptr(), qc_ct.data_ptr(), k, sp.code_id, 0, n, words.shape[1])
        a_ct = torch.empty_like(a_cpp)
        sc_ct = torch.empty_like(sc_cpp)
        sum_ct = torch.empty_like(sum_cpp)
        rt_ct.fwht_quant_i8_block(
            dev, x.data_ptr(), 0, a_ct.data_ptr(), sc_ct.data_ptr(), sum_ct.data_ptr(),
            0, 32, k, 1, 128, 1.0, 0, 0,
        )
        torch.testing.assert_close(q_ct, q_cpp, atol=0, rtol=0)
        torch.testing.assert_close(qc_ct, qc_cpp, atol=0, rtol=0)
        torch.testing.assert_close(a_ct, a_cpp, atol=0, rtol=0)
        torch.testing.assert_close(sc_ct, sc_cpp, atol=0, rtol=0)
        torch.testing.assert_close(sum_ct, sum_cpp, atol=0, rtol=0)

    def test_fitq2_encoder_hibeam_multistart_ldlq_fp32_srow(self):
        gen = torch.Generator().manual_seed(314)
        tiles = torch.randn(16, 256, generator=gen).cuda()
        # High-beam (256, 512) + multi-start (starts=2) exact decode round-trip across V=16, 8, 4 and f_bits=0..4
        for cname in ("fq0p5", "fq1", "fq1p75", "fq3", "fq4", "fq5p5", "fq6"):
            sp = CODE_SPECS_V2[cname]
            with self.subTest(code=cname):
                s64, q64 = encode_tiles(cname, tiles, beam=64, starts=1)
                s256, q256 = encode_tiles(cname, tiles, beam=256, starts=2)
                for st, q in ((s64, q64), (s256, q256)):
                    q_dec = cuda_rt.dequant_u8(cname, st, len(tiles) * 16, 16).reshape_as(q)
                    torch.testing.assert_close(q, q_dec, atol=0, rtol=0)
                mse64 = (tiles - (q64.float() - sp.centre) * sp.default_unit).square().mean().item()
                mse256 = (tiles - (q256.float() - sp.centre) * sp.default_unit).square().mean().item()
                self.assertLessEqual(mse256, mse64 * 1.02)

        # quantize_matrix with FITQ 2.0 produces FP32 s_row and LDLQ beats RTN
        x = torch.randn(128, 256, generator=gen)
        x[16:] = 0.95 * x[:-16].clone() + 0.05 * x[16:].clone()
        w = torch.randn(64, 128, generator=gen).cuda()
        x = x.cuda()
        h = x @ x.T / x.shape[1]
        q_rtn = quantize_matrix(w, "fq4", H=None, rot_in=64, seed=5)
        q_ldlq = quantize_matrix(w, "fq4", H=h, rot_in=64, seed=5, srow_refit=True)
        self.assertEqual(q_rtn.s_row.dtype, torch.float32)
        self.assertEqual(q_ldlq.s_row.dtype, torch.float32)
        w_rtn = ops.fitq_dequantize(q_rtn.streams, q_rtn.s_row, "fq4", q_rtn.unit, q_rtn.rot_in, 1, q_rtn.sign_in, None, torch.float32)
        w_ldlq = ops.fitq_dequantize(q_ldlq.streams, q_ldlq.s_row, "fq4", q_ldlq.unit, q_ldlq.rot_in, 1, q_ldlq.sign_in, None, torch.float32)
        self.assertLess(((w - w_ldlq) @ x).norm().item(), ((w - w_rtn) @ x).norm().item())

    def test_fitq2_comfy_bridge_and_convert_checkpoint(self):
        comfy_dir = REPO_ROOT.parent / "ComfyUI"
        if not comfy_dir.is_dir():
            self.skipTest("ComfyUI directory not present")
        if str(comfy_dir) not in sys.path:
            sys.path.insert(0, str(comfy_dir))
        from comfy import ops as comfy_ops
        from fitq_comfy.comfy_bridge import install_comfy_fitq
        from fitq_comfy.quantizer.convert import convert_checkpoint
        from safetensors import safe_open
        from safetensors.torch import save_file

        install_comfy_fitq()
        gen = torch.Generator().manual_seed(99)
        w = torch.randn(64, 128, generator=gen, dtype=torch.bfloat16)
        qm = quantize_matrix(w.cuda(), "fq4", rot_in=64, seed=3, output_device="cpu")
        self.assertEqual(qm.s_row.dtype, torch.float32)

        # 1) Load row_major FITQ 2.0 ("format": "fitq", "version": "2.0") and input_major ("format": "fitq2")
        sd_rm = {
            "weight": qm.streams.clone(),
            "weight_scale": qm.s_row.clone(),
            "weight_sign_in": qm.sign_in.view(torch.int32).clone(),
            "comfy_quant": torch.tensor(list(json.dumps({
                "format": "fitq", "version": "2.0", "code": "fq4", "unit": qm.unit,
                "rot_in": qm.rot_in, "rot_out": 1,
            }).encode()), dtype=torch.uint8),
        }
        lin_rm = comfy_ops.mixed_precision_ops().Linear(128, 64, bias=False, device="cuda", dtype=torch.bfloat16)
        lin_rm.load_state_dict(sd_rm)

        w_im = torch.from_numpy(tiles_row_to_input_major(qm.streams.numpy().view(np.uint32), 64, 128, "fq4").view(np.int32))
        sd_im = {
            "weight": w_im,
            "weight_scale": qm.s_row.clone(),
            "weight_sign_in": qm.sign_in.view(torch.int32).clone(),
            "comfy_quant": torch.tensor(list(json.dumps({
                "format": "fitq2", "version": "2.0", "code": "fq4", "unit": qm.unit,
                "rot_in": qm.rot_in, "rot_out": 1, "tile_order": "input_major", "a8_block_size": 128,
            }).encode()), dtype=torch.uint8),
        }
        lin_im = comfy_ops.mixed_precision_ops().Linear(128, 64, bias=False, device="cuda", dtype=torch.bfloat16)
        lin_im.load_state_dict(sd_im)
        # Regression: FP32 weight_scale must NEVER be mutated in-place by load_state_dict, to(), clone(), or copy_from()
        orig_scale = qm.s_row.cuda()
        torch.testing.assert_close(lin_rm.weight.params.scale, orig_scale, atol=0, rtol=0)
        torch.testing.assert_close(lin_im.weight.params.scale, orig_scale, atol=0, rtol=0)
        lin_rm_cpu = lin_rm.to("cpu")
        lin_rm_gpu = lin_rm_cpu.to("cuda")
        torch.testing.assert_close(lin_rm_gpu.weight.params.scale, orig_scale, atol=0, rtol=0)
        torch.testing.assert_close(lin_rm_gpu.weight.params.eff_scale, orig_scale * qm.unit, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(lin_rm_gpu.weight.dequantize(), lin_im.weight.dequantize(), atol=0, rtol=0)
        x_chk = torch.randn(32, 128, device="cuda", dtype=torch.bfloat16)
        y_chk = lin_rm_gpu(x_chk)
        y_deq = F.linear(x_chk.float(), lin_rm_gpu.weight.dequantize().float()).to(torch.bfloat16)
        self.assertLess(((y_chk.float() - y_deq.float()).norm() / y_deq.float().norm()).item(), 0.03)

        # Verify save() round-trip preserves version 2.0 and a8_block_size
        saved = lin_im.state_dict()
        saved_conf = json.loads(saved["comfy_quant"].cpu().numpy().tobytes())
        self.assertEqual(saved_conf["version"], "2.0")
        self.assertEqual(saved_conf["code"], "fq4")
        self.assertEqual(saved_conf["a8_block_size"], 128)

        # Verify v2 refuses v1 code and refuses FP16 scale
        bad_v1_in_v2 = dict(sd_rm)
        bad_v1_in_v2["comfy_quant"] = torch.tensor(list(json.dumps({
            "format": "fitq2", "version": "2.0", "code": "t4", "unit": qm.unit, "rot_in": 64, "rot_out": 1,
        }).encode()), dtype=torch.uint8)
        lin_bad = comfy_ops.mixed_precision_ops().Linear(128, 64, bias=False, device="cuda", dtype=torch.bfloat16)
        with self.assertRaises(ValueError):
            lin_bad.load_state_dict(bad_v1_in_v2)

        bad_fp16 = dict(sd_rm)
        bad_fp16["weight_scale"] = qm.s_row.half()
        lin_bad2 = comfy_ops.mixed_precision_ops().Linear(128, 64, bias=False, device="cuda", dtype=torch.bfloat16)
        with self.assertRaises(ValueError):
            lin_bad2.load_state_dict(bad_fp16)

        # 2) Mini checkpoint auto-budget conversion with fitq_version=2
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "mini.safetensors"
            dst = Path(td) / "mini_fq2.safetensors"
            cm_path = Path(td) / "codemap.json"
            state = {
                "blocks.0.attn.q_proj.weight": torch.randn(64, 128, generator=gen, dtype=torch.bfloat16),
                "blocks.0.mlp.layer1.weight": torch.randn(128, 128, generator=gen, dtype=torch.bfloat16),
                "blocks.1.attn.q_proj.weight": torch.randn(64, 128, generator=gen, dtype=torch.bfloat16),
                "blocks.1.mlp.layer1.weight": torch.randn(128, 128, generator=gen, dtype=torch.bfloat16),
                "final_layer.weight": torch.randn(64, 64, generator=gen, dtype=torch.bfloat16),
            }
            save_file(state, str(src))
            stats = convert_checkpoint(
                src, dst, fitq_version=2, auto_budget=True, target_bpw=3.2,
                save_code_map=cm_path, beam=32,
            )
            self.assertEqual(stats["fitq_version"], 2)
            self.assertEqual(stats["quantized_layers"], 4)
            self.assertTrue(cm_path.is_file())
            with safe_open(str(dst), framework="pt", device="cpu") as sf:
                for layer in ("blocks.0.attn.q_proj", "blocks.0.mlp.layer1"):
                    conf = json.loads(sf.get_tensor(f"{layer}.comfy_quant").numpy().tobytes())
                    self.assertEqual(conf["version"], "2.0")
                    self.assertTrue(is_v2_code(conf["code"]))
                    self.assertEqual(sf.get_tensor(f"{layer}.weight_scale").dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
