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

    def test_asymmetric_target_shift_cpu_math_and_validation(self):
        from fitq_comfy.quantizer.ldlq import asymmetric_target_shift

        gen = torch.Generator().manual_seed(2026)
        s, n, k = 512, 64, 128
        x = torch.randn(s, k, generator=gen)
        drift = torch.eye(k) * torch.linspace(0.75, 1.25, k)
        drift[:-16, 16:] += 0.15 * torch.eye(k - 16)
        x_hat = x @ drift + 0.05 * torch.randn(s, k, generator=gen)
        w = torch.randn(n, k, generator=gen)

        h_hat = (x_hat.T @ x_hat) / s
        c_mat = ((x - x_hat).T @ x_hat) / s

        # 1) Exact continuous normal equation: (W* @ X_hat^T - W @ X^T) @ X_hat == 0 when damp=0.
        w_star = asymmetric_target_shift(w, h_hat, c_mat, damp=0.0, alpha=1.0, device="cpu")
        normal_res = ((x_hat @ w_star.T - x @ w.T).T @ x_hat) / s
        self.assertLess(normal_res.abs().max().item(), 1e-4)

        # 2) Zero-drift or alpha=0 reduces identically to W.
        torch.testing.assert_close(
            asymmetric_target_shift(w, h_hat, torch.zeros_like(c_mat), damp=0.01, alpha=1.0, device="cpu"),
            w, atol=1e-6, rtol=1e-6,
        )
        torch.testing.assert_close(
            asymmetric_target_shift(w, h_hat, c_mat, damp=0.01, alpha=0.0, device="cpu"),
            w, atol=0, rtol=0,
        )

        # 3) max_rel_shift clamps per-row shift norm.
        w_clamped = asymmetric_target_shift(w, h_hat, c_mat, damp=0.01, alpha=1.0, max_rel_shift=0.1, device="cpu")
        row_ratio = (w_clamped - w).norm(dim=1) / w.norm(dim=1)
        self.assertLessEqual(row_ratio.max().item(), 0.1 + 1e-5)

        # 4) Dead quantized channels with correlated surviving channels & rank-deficient H.
        x_hat_dead = x_hat.clone()
        x_hat_dead[:, :8] = 0.0
        h_dead = (x_hat_dead.T @ x_hat_dead) / s
        c_dead = ((x - x_hat_dead).T @ x_hat_dead) / s
        w_dead = asymmetric_target_shift(w, h_dead, c_dead, damp=0.0, alpha=1.0, device="cpu")
        self.assertTrue(torch.isfinite(w_dead).all())
        res_dead = ((x_hat_dead @ w_dead.T - x @ w.T).T @ x_hat_dead) / s
        self.assertLess(res_dead.abs().max().item(), 1e-4)

        # 5) Invalid parameter validation (M8).
        for bad_kw in (
            {"alpha": -0.1}, {"alpha": 1.5}, {"alpha": float("nan")}, {"alpha": True},
            {"row_batch": 0}, {"row_batch": -1}, {"damp": -0.01}, {"max_rel_shift": 0.0},
        ):
            with self.assertRaises(ValueError):
                asymmetric_target_shift(w, h_hat, c_mat, device="cpu", **bad_kw)

    def test_gptaq_oom_transactional_and_empty_calibration_guards(self):
        from unittest.mock import patch
        from scripts.quantize_moss_gptaq import _accum_hc

        # H7: CUDA OOM after H commit and before C commit must NOT double-count H.
        x_fp = torch.tensor([[1.0, 2.0], [3.0, 1.0]], dtype=torch.float32)
        x_q = torch.tensor([[2.0, 1.0], [3.0, 2.0]], dtype=torch.float32)
        h_exp = x_q.T @ x_q
        c_exp = (x_fp - x_q).T @ x_q

        h_acc = torch.zeros((2, 2), dtype=torch.float32)
        c_acc = torch.zeros((2, 2), dtype=torch.float32)

        class _FakeGpuTmp:
            def __init__(self):
                self._t = torch.zeros((2, 2), dtype=torch.float32)
                self._zeroed = False

            def addmm_(self, a, b):
                if self._zeroed:
                    raise torch.cuda.OutOfMemoryError("injected OOM during C")
                self._t.addmm_(a, b)
                return self

            def cpu(self):
                return self._t.clone()

            def zero_(self):
                self._zeroed = True
                self._t.zero_()
                return self

        fake_dev = torch.device("cuda", 0)
        orig_zeros = torch.zeros
        orig_to = torch.Tensor.to

        def _fake_zeros(shape, *a, device=None, **kw):
            if device == fake_dev:
                return _FakeGpuTmp()
            return orig_zeros(shape, *a, device=device, **kw)

        def _fake_to(self_t, *a, device=None, **kw):
            if device == fake_dev:
                return orig_to(self_t, *a, device="cpu", **kw)
            return orig_to(self_t, *a, device=device, **kw)

        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.current_device", return_value=0), \
             patch("torch.cuda.mem_get_info", return_value=(4 << 30, 4 << 30)), \
             patch("torch.cuda.empty_cache"), \
             patch("torch.zeros", side_effect=_fake_zeros), \
             patch.object(torch.Tensor, "to", _fake_to):
            _accum_hc(h_acc, c_acc, x_fp, x_q, batch_rows=2)

        torch.testing.assert_close(h_acc, h_exp, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(c_acc, c_exp, atol=1e-6, rtol=1e-6)

        # B3: CUDA OOM inside Cholesky must fall back to CPU instead of being swallowed by adaptive damping.
        from fitq_comfy.quantizer import ldlq as ldlq_mod

        devs = []
        orig_prep = ldlq_mod.prepare_hessian
        orig_chol = torch.linalg.cholesky

        def _prep_track(h_in, damp, device):
            devs.append(torch.device(device).type)
            return orig_prep(h_in, damp, device="cpu")

        def _chol_oom(mat):
            if devs and devs[-1] == "cuda":
                raise torch.cuda.OutOfMemoryError("injected Cholesky OOM")
            return orig_chol(mat)

        h2 = torch.eye(4, dtype=torch.float32)
        with patch("torch.cuda.mem_get_info", return_value=(4 << 30, 4 << 30)), \
             patch.object(ldlq_mod, "prepare_hessian", side_effect=_prep_track), \
             patch("torch.linalg.cholesky", side_effect=_chol_oom):
            out = ldlq_mod.asymmetric_target_shift(h2, h2, h2, damp=0.0, alpha=1.0, device="cuda")
        self.assertEqual(devs, ["cuda", "cpu"])
        torch.testing.assert_close(out, 2.0 * h2, atol=1e-5, rtol=1e-5)


@unittest.skipUnless(sm86_available(), "Requires a CUDA SM86 device")
class EncoderRoundtrip(unittest.TestCase):
    def test_all_codes_roundtrip_and_gaussian_sqnr(self):
        minimum = {
            "t2": 9.5, "t2p5": 12.0, "t3": 14.5, "t3p5": 17.5,
            "t4": 20.5, "t5": 26.0, "t6": 31.0,
            "fq0p5": 2.0, "fq0p75": 3.3, "fq1": 4.5, "fq1p25": 6.0,
            "fq1p5": 7.4, "fq1p75": 8.8, "fq2": 10.2, "fq2p5": 12.8,
            "fq3": 15.5, "fq3p5": 18.2, "fq4": 21.0, "fq4p5": 23.8,
            "fq5": 26.5, "fq5p5": 29.0, "fq6": 32.0,
        }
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

    def test_asymmetric_target_shift_and_gptaq_reduces_drift_error(self):
        gen = torch.Generator().manual_seed(2026)
        s, n, k = 512, 64, 128
        x = torch.randn(s, k, generator=gen)
        # Simulate systematic activation drift from prior quantized blocks:
        # anisotropic scaling + channel mixing + small noise.
        drift = torch.eye(k) * torch.linspace(0.75, 1.25, k)
        drift[:-16, 16:] += 0.15 * torch.eye(k - 16)
        x_hat = x @ drift + 0.05 * torch.randn(s, k, generator=gen)
        w = torch.randn(n, k, generator=gen)

        h_hat = (x_hat.T @ x_hat) / s
        c_mat = ((x - x_hat).T @ x_hat) / s

        # H8 & M8: All-zero Hessian or invalid gptaq_alpha must raise ValueError.
        w_gpu = w.cuda()
        with self.assertRaises(ValueError):
            quantize_matrix(w_gpu, "t4", H=torch.zeros_like(h_hat), rot_in=64, seed=7)
        for bad_alpha in (-0.5, 1.5, float("nan")):
            with self.assertRaises(ValueError):
                quantize_matrix(w_gpu, "t4", H=h_hat, C=c_mat, rot_in=64, gptaq_alpha=bad_alpha, seed=7)

        # End-to-end FITQ t4: Asymmetric Block LDLQ beats Symmetric LDLQ on true ||X_hat W_hat^T - X W^T||.
        x_gpu, x_hat_gpu = x.cuda(), x_hat.cuda()
        q_sym = quantize_matrix(w_gpu, "t4", H=h_hat, rot_in=64, seed=7)
        q_asym = quantize_matrix(w_gpu, "t4", H=h_hat, C=c_mat, rot_in=64, gptaq_alpha=1.0, seed=7)

        def recon(q_res):
            q_u8 = dequant_u8(q_res.code, q_res.streams, *w_gpu.shape)
            rec = (q_u8.float() - CODE_SPECS[q_res.code].centre) * q_res.unit * q_res.s_row[:, None]
            return inv_rotate_out(rec, q_res.sign_in, q_res.rot_in)

        y_true = x_gpu @ w_gpu.T
        err_sym = (x_hat_gpu @ recon(q_sym).T - y_true).norm().item()
        err_asym = (x_hat_gpu @ recon(q_asym).T - y_true).norm().item()
        print(f"GPTAQ t4 asymmetric error: sym={err_sym:.2f} -> asym={err_asym:.2f} ({err_sym / err_asym:.2f}x lower)")
        self.assertLess(err_asym, err_sym * 0.5)


if __name__ == "__main__":
    unittest.main()
