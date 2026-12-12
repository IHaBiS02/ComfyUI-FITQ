"""FITQ encoder format, quality, throughput, and block LDLQ tests."""
import math
import unittest
from unittest.mock import patch

import numpy as np
import torch

from fitq_comfy import CODE_SPECS, decode_tile, pack_sign_bits, rotate_in
from fitq_comfy.cuda_rt import dequant_u8
from fitq_comfy.encoder import encode_tiles, quantize_matrix
from fitq_comfy.hadamard import inv_rotate_out
from fitq_comfy.quantizer import block_ldlq, prepare_hessian, reverse_cholesky
from test_spec_conformance import sm86_available


class LDLQReference(unittest.TestCase):
    def test_dead_inputs_and_inverse_factor(self):
        h = torch.tensor([[4., 0., 2.], [0., 0., 0.], [2., 0., 6.]])
        prepared, dead = prepare_hessian(h, 0.1)
        torch.testing.assert_close(prepared.diagonal(), torch.tensor([4.5, 1., 6.5]).double())
        self.assertEqual(dead.tolist(), [False, True, False])
        upper, _ = reverse_cholesky(h, 0.1)
        eye = torch.eye(3, dtype=torch.float64)
        torch.testing.assert_close(upper, upper.triu())
        torch.testing.assert_close(upper @ prepared @ upper.T, eye)

    def test_rotated_factor_with_low_vram_cpu_fallback(self):
        gen = torch.Generator().manual_seed(59)
        x = torch.randn(16, 48, generator=gen, dtype=torch.float64)
        h = x @ x.T
        signs = pack_sign_bits(torch.randint(0, 2, (16,), generator=gen) * 2 - 1)
        rotation = rotate_in(torch.eye(16, dtype=torch.float64), signs, 8, dtype=torch.float64).T
        prepared, _ = prepare_hessian(h)
        with patch("torch.cuda.mem_get_info", return_value=(0, 0)):
            upper, dead = reverse_cholesky(h, device="cuda:0", rot_in=8, sign_in=signs)
        self.assertEqual(upper.device.type, "cpu")
        self.assertFalse(dead.any())
        transformed = rotation @ prepared @ rotation.T
        torch.testing.assert_close(upper @ transformed @ upper.T, torch.eye(16, dtype=torch.float64))

    def test_lazy_updates_match_eager_updates(self):
        g = torch.Generator().manual_seed(22)
        x = torch.randn(64, 100, generator=g, dtype=torch.float64)
        upper, _ = reverse_cholesky(x @ x.T)
        w = torch.randn(23, 64, generator=g, dtype=torch.float64)
        encoded = []

        def quantize(col, block):
            q = block.round()
            encoded.append(q)
            return q

        expected = []
        eager = w.clone()
        for col in range(0, 64, 16):
            block = eager[:, col:col + 16]
            q = block.round()
            expected.append(q)
            error = torch.linalg.solve_triangular(
                upper[col:col + 16, col:col + 16], block - q, upper=True, left=False
            )
            eager[:, col + 16:] -= error @ upper[col:col + 16, col + 16:]
        block_ldlq(w, upper, quantize, panel_size=32, row_batch=7)
        torch.testing.assert_close(torch.cat(encoded, dim=1), torch.cat(expected, dim=1))


@unittest.skipUnless(sm86_available(), "Requires a CUDA SM86 device")
class EncoderRoundtrip(unittest.TestCase):
    def test_all_codes_roundtrip_and_gaussian_sqnr(self):
        minimum = {"t2": 9.5, "t2p5": 12.0, "t3": 14.5, "t3p5": 17.5,
                   "t4": 20.5, "t5": 26.0, "t6": 31.0}
        gen = torch.Generator().manual_seed(927)
        targets = torch.randn(96, 256, generator=gen).cuda()
        for code, spec in CODE_SPECS.items():
            with self.subTest(code=code):
                encode_tiles(code, targets[:1])
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                streams, q = encode_tiles(code, targets)
                end.record()
                end.synchronize()
                seconds = start.elapsed_time(end) / 1000
                self.assertEqual(streams.shape, (len(targets), spec.W))
                self.assertEqual(streams.dtype, torch.int32)
                self.assertEqual(q.dtype, torch.uint8)
                q_gpu = dequant_u8(code, streams, len(targets) * 16, 16).reshape_as(q)
                torch.testing.assert_close(q, q_gpu, atol=0, rtol=0)
                expected = np.stack([decode_tile(code, tile).ravel() for tile in streams.cpu().numpy()])
                np.testing.assert_array_equal(q.cpu().numpy(), expected)
                if spec.f_bits:
                    coarse_streams = streams.clone()
                    coarse_streams[:, spec.W_c:] = 0
                    base = dequant_u8(code, coarse_streams, len(targets) * 16, 16).reshape_as(q)
                    unit = targets.new_tensor(spec.default_unit)
                    delta = targets.new_tensor(spec.delta)
                    target_q = targets / unit + spec.centre
                    fine = ((target_q - base.float()) / delta).round().clamp(0, (1 << spec.f_bits) - 1)
                    torch.testing.assert_close(q, (base + spec.delta * fine).byte(), atol=0, rtol=0)
                decoded = (q.float() - spec.centre) * spec.default_unit
                sqnr = 10 * math.log10((targets.square().sum() / (targets - decoded).square().sum()).item())
                print(f"{code:5} {sqnr:.2f} dB  {len(targets) / seconds:,.0f} tiles/s")
                self.assertGreaterEqual(sqnr, minimum[code])

    def test_custom_beam_and_unit(self):
        targets = torch.zeros((2, 256), device="cuda")
        for code, beam in (("t2p5", 1), ("t3", 32), ("t3p5", 65), ("t5", 128)):
            with self.subTest(code=code, beam=beam):
                words, q = encode_tiles(code, targets, unit=0.07, beam=beam)
                expected = dequant_u8(code, words, 32, 16).reshape_as(q)
                torch.testing.assert_close(q, expected, atol=0, rtol=0)

    def test_matrix_ldlq_reduces_correlated_output_error(self):
        gen = torch.Generator().manual_seed(891)
        x = torch.randn(160, 512, generator=gen)
        x[16:] = 0.95 * x[:-16].clone() + 0.05 * x[16:].clone()
        w = torch.randn(64, 160, generator=gen).cuda()
        x = x.cuda()
        results = [
            quantize_matrix(w, "t4", H=h, rot_in=16, rot_out=16, seed=21)
            for h in (None, x @ x.T / x.shape[1])
        ]
        errors = []
        for result in results:
            self.assertEqual(result.streams.shape, (4, 10 * CODE_SPECS["t4"].W))
            self.assertEqual(result.s_row.dtype, torch.float16)
            self.assertTrue(torch.isfinite(result.s_row).all() and (result.s_row > 0).all())
            q = dequant_u8(result.code, result.streams, *w.shape)
            reconstructed = (q.float() - CODE_SPECS[result.code].centre) * result.unit * result.s_row[:, None]
            reconstructed = inv_rotate_out(reconstructed, result.sign_in, result.rot_in)
            reconstructed = inv_rotate_out(reconstructed.T, result.sign_out, result.rot_out).T
            rel_err = ((w - reconstructed).norm() / w.norm()).item()
            self.assertAlmostEqual(rel_err, result.rel_err, places=6)
            errors.append(((w - reconstructed) @ x).norm().item())
        self.assertLess(errors[1], errors[0], f"RTN, LDLQ errors: {errors}")


if __name__ == "__main__":
    unittest.main()
