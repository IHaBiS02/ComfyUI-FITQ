"""Unit & GPU tests for upstream-inspired FITQ converter optimizations:
1. Triton lower-triangle SYRK (syrk.py)
2. Batched reverse Cholesky (reverse_cholesky_batch) & pre-inverted diagonal blocks
3. High-beam NVRTC histogram Top-K fused 2-pass encoder (beam 256..2048)
4. Two-sided wavefront Block LDLQ (H_in + H_out, rot_out > 1) & collect_output_hessians
5. DiT 2-point FP32 sensitivity probing & convex marginal-gain bit-budget allocator
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import unittest

from safetensors import safe_open
from safetensors.torch import save_file
import torch

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from fitq_comfy import cuda_rt, spec
from fitq_comfy.encoder import encode_tiles, quantize_matrix
from fitq_comfy.hadamard import inv_rotate_out
from fitq_comfy.quantizer.calibrate import collect_output_hessians
from fitq_comfy.quantizer.convert import convert_checkpoint
from fitq_comfy.quantizer.ldlq import prepare_hout, reverse_cholesky, reverse_cholesky_batch
from fitq_comfy.quantizer.sensitivity import (
    measure_dit_2pt_sensitivity,
    score_layer_hessian_2pt,
    solve_bit_budget,
)
from fitq_comfy.quantizer.syrk import _TRITON_OK, is_gram_psd, syrk_gram

_HAS_CUDA = torch.cuda.is_available() and cuda_rt.is_encoder_runtime_available(torch.device("cuda:0"))


def _dequant_matrix(q, n: int, k: int) -> torch.Tensor:
    sp = spec._spec(q.code)
    q_u8 = cuda_rt.dequant_u8(sp, q.streams.cuda(), n, k)
    w_rot = (q_u8.float() - sp.centre) * q.unit * q.s_row.cuda().float()[:, None]
    w = inv_rotate_out(w_rot, q.sign_in.cuda() if q.sign_in is not None else None, q.rot_in) if q.rot_in > 1 else w_rot
    if q.rot_out > 1:
        w = inv_rotate_out(w.T.contiguous(), q.sign_out.cuda() if q.sign_out is not None else None, q.rot_out).T.contiguous()
    return w.cpu()


class TestTritonSyrkAndBatchedCholesky(unittest.TestCase):
    @unittest.skipUnless(_HAS_CUDA, "CUDA required")
    def test_syrk_gram_matches_fp64_reference(self) -> None:
        g = torch.Generator(device="cuda").manual_seed(11)
        for dtype in (torch.float32, torch.bfloat16):
            for (rows, dim) in ((256, 512), (300, 530), (128, 1024)):
                with self.subTest(dtype=dtype, shape=(rows, dim)):
                    x = torch.randn((rows, dim), generator=g, device="cuda", dtype=dtype) * 0.25
                    ref = (x.double().T @ x.double()).float()
                    mode = "triton" if _TRITON_OK else "torch"
                    got = syrk_gram(x, mode=mode, out_dtype=torch.float32)
                    self.assertEqual(tuple(got.shape), (dim, dim))
                    self.assertTrue(torch.allclose(got, got.T, atol=1e-5, rtol=1e-5))
                    rel = float((got - ref).norm() / ref.norm().clamp_min(1e-12))
                    self.assertLess(rel, 1e-4 if dtype == torch.float32 else 2e-3)

    def test_syrk_psd_guard_on_rank_deficient_matrix(self) -> None:
        g = torch.Generator().manual_seed(19)
        base = torch.randn((32, 64), generator=g, dtype=torch.float32)
        x = torch.cat([base, base, base, base], dim=1)  # exact rank-deficient 4x repeat
        h = syrk_gram(x, mode="torch", psd_tol=1e-3)
        self.assertTrue(is_gram_psd(h, tol=1e-3))

    @unittest.skipUnless(_HAS_CUDA, "CUDA required")
    def test_reverse_cholesky_batch_matches_scalar_and_fallback(self) -> None:
        g = torch.Generator().manual_seed(23)
        hs = []
        for idx in range(4):
            x = torch.randn((256, 128), generator=g, dtype=torch.float32)
            h = (x.T @ x) / 256.0
            if idx == 2:
                # Inject dead channel
                h[:, 7] = 0.0
                h[7, :] = 0.0
            hs.append(h)

        batched = reverse_cholesky_batch(hs, damp=0.01, device="cuda:0", cholesky_dtype="fp64")
        self.assertEqual(len(batched), 4)
        for idx, (u_b, dead_b) in enumerate(batched):
            u_s, dead_s = reverse_cholesky(hs[idx], damp=0.01, device="cuda:0", cholesky_dtype="fp64")
            self.assertTrue(torch.equal(dead_b.cpu(), dead_s.cpu()))
            rel = float((u_b.cpu() - u_s.cpu()).norm() / u_s.cpu().norm().clamp_min(1e-12))
            self.assertLess(rel, 1e-10, f"Batch Cholesky mismatch at idx={idx}: rel={rel}")


@unittest.skipUnless(_HAS_CUDA, "SM80+ CUDA encoder required")
class TestHighBeamNVRTC(unittest.TestCase):
    def test_hibeam_exact_decode_parity_all_7_codes(self) -> None:
        g = torch.Generator(device="cuda").manual_seed(101)
        tiles = torch.randn((16, 256), generator=g, device="cuda", dtype=torch.float32)
        for code in ("t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"):
            sp = spec._spec(code)
            with self.subTest(code=code):
                streams_lo, q_lo = encode_tiles(code, tiles, beam=32)
                streams_hi, q_hi = encode_tiles(code, tiles, beam=512)
                q_dec = cuda_rt.dequant_u8(sp, streams_hi.reshape(1, -1), 16, 16 * 16).reshape(
                    16, 16, 16
                ).transpose(0, 1).reshape(16, 256)
                self.assertTrue(torch.equal(q_hi, q_dec), f"Decode mismatch for {code} beam=512")

                rec_lo = (q_lo.float() - sp.centre) * sp.default_unit
                rec_hi = (q_hi.float() - sp.centre) * sp.default_unit
                sq_lo = 10.0 * math.log10(float(tiles.pow(2).sum()) / float((tiles - rec_lo).pow(2).sum()))
                sq_hi = 10.0 * math.log10(float(tiles.pow(2).sum()) / float((tiles - rec_hi).pow(2).sum()))
                self.assertGreater(sq_hi, sq_lo + 0.25, f"{code}: beam=512 ({sq_hi:.2f} dB) vs beam=32 ({sq_lo:.2f} dB)")

    def test_hibeam_2048_smem_optin_roundtrip(self) -> None:
        g = torch.Generator(device="cuda").manual_seed(202)
        tiles = torch.randn((4, 256), generator=g, device="cuda", dtype=torch.float32)
        sp = spec._spec("t3p5")
        streams, q = encode_tiles("t3p5", tiles, beam=2048)
        q_dec = cuda_rt.dequant_u8(sp, streams.reshape(1, -1), 16, 4 * 16).reshape(16, 4, 16).transpose(0, 1).reshape(4, 256)
        self.assertTrue(torch.equal(q, q_dec))

    def test_hibeam_two_sided_bin_zoom_high_cut_regression(self) -> None:
        # Regression test for 2-sided cutoff-bin zoom when cut == 254 (high-cost cluster).
        sp = spec._spec("t4")
        tiles = torch.full((4, 256), 227.5, device="cuda", dtype=torch.float32)
        streams, q = encode_tiles("t4", tiles, beam=129, unit=1.0)
        q_dec = cuda_rt.dequant_u8(sp, streams.reshape(1, -1), 16, 4 * 16).reshape(16, 4, 16).transpose(0, 1).reshape(4, 256)
        self.assertTrue(torch.equal(q, q_dec))
        err_hi = float((tiles - (q.float() - sp.centre)).pow(2).mean().item())
        _, q_lo = encode_tiles("t4", tiles, beam=128, unit=1.0)
        err_lo = float((tiles - (q_lo.float() - sp.centre)).pow(2).mean().item())
        self.assertLessEqual(err_hi, err_lo + 1e-4)


@unittest.skipUnless(_HAS_CUDA, "SM80+ CUDA encoder required")
class TestTwoSidedWavefrontLDLQ(unittest.TestCase):
    def test_two_sided_ldlq_reduces_kronecker_loss(self) -> None:
        g = torch.Generator().manual_seed(77)
        n, k = 64, 128
        w = torch.randn((n, k), generator=g, dtype=torch.float32) * 0.1
        # Correlated input activations H_in
        u_in = torch.randn((k, 16), generator=g)
        x_in = torch.randn((192, 16), generator=g) @ u_in.T + 0.05 * torch.randn((192, k), generator=g)
        h_in = (x_in.T @ x_in) / x_in.shape[0]
        # Strongly correlated output sensitivity H_out (e.g. residual-stream Fisher)
        u_out = torch.randn((n, 8), generator=g)
        g_out = torch.randn((192, 8), generator=g) @ u_out.T + 0.02 * torch.randn((192, n), generator=g)
        h_out = (g_out.T @ g_out) / g_out.shape[0]

        q_1s = quantize_matrix(w, "t3p5", H=h_in, rot_in=128, rot_out=16, beam=32, seed=5)
        q_2s = quantize_matrix(w, "t3p5", H=h_in, H_out=h_out, damp_out=0.01, rot_in=128, rot_out=16, beam=32, seed=5)

        w_1s = _dequant_matrix(q_1s, n, k)
        w_2s = _dequant_matrix(q_2s, n, k)

        def _kron_loss(w_hat: torch.Tensor) -> float:
            d = (w - w_hat).double()
            return float((h_out.double() @ d * (d @ h_in.double())).sum().item())

        loss_1s = _kron_loss(w_1s)
        loss_2s = _kron_loss(w_2s)
        self.assertLess(
            loss_2s,
            loss_1s * 0.85,
            f"Two-sided LDLQ Kronecker loss ({loss_2s:.6e}) should beat one-sided ({loss_1s:.6e})",
        )

    def test_collect_output_hessians_hook(self) -> None:
        lin = torch.nn.Linear(32, 48, bias=False)
        x = torch.randn((16, 32), requires_grad=True)
        with collect_output_hessians(lin) as h_outs:
            y = lin(x)
            y.pow(2).sum().backward()
        self.assertIn("", h_outs)
        self.assertEqual(tuple(h_outs[""].shape), (48, 48))
        self.assertGreater(float(h_outs[""].diagonal().sum().item()), 0.0)


@unittest.skipUnless(_HAS_CUDA, "SM80+ CUDA encoder required")
class TestDiT2PtSensitivityAndBitBudget(unittest.TestCase):
    def test_solve_bit_budget_prioritizes_sensitive_layers(self) -> None:
        stats = {
            "blocks.0.attn.q.weight": {"numel": 1000, "err_low": 0.12, "err_high": 0.004},
            "blocks.1.mlp.fc1.weight": {"numel": 1000, "err_low": 0.005, "err_high": 0.001},
            "blocks.2.mlp.fc2.weight": {"numel": 1000, "err_low": 0.02, "err_high": 0.002},
            "blocks.3.attn.o.weight": {"numel": 1000, "err_low": 0.15, "err_high": 0.005},
        }
        code_map, summary = solve_bit_budget(stats, target_bpw=4.25, allowed_codes=("t3", "t3p5", "t4", "t5", "t6"))
        self.assertLessEqual(summary["achieved_bpw"], 4.25 + 1e-6)
        b = lambda name: spec._spec(code_map[name]).bits
        self.assertGreater(b("blocks.3.attn.o.weight"), b("blocks.1.mlp.fc1.weight"))
        self.assertGreater(b("blocks.0.attn.q.weight"), b("blocks.1.mlp.fc1.weight"))

    def test_live_2pt_sensitivity_and_auto_budget_checkpoint_roundtrip(self) -> None:
        g = torch.Generator().manual_seed(55)
        # Toy 2-layer DiT where layer 0 has 10x larger output scale than layer 1
        m = torch.nn.Sequential(
            torch.nn.Linear(64, 64, bias=False),
            torch.nn.Linear(64, 64, bias=False),
        ).cuda()
        with torch.no_grad():
            m[0].weight.copy_(torch.randn((64, 64), generator=g) * 0.5)
            m[1].weight.copy_(torch.randn((64, 64), generator=g) * 0.05)
        w0_orig = m[0].weight.data.clone()
        w1_orig = m[1].weight.data.clone()
        x = torch.randn((32, 64), generator=g).cuda()

        res = measure_dit_2pt_sensitivity(m, lambda: m[0](x) * 8.0 + m[1](x), beam=32)
        self.assertTrue(torch.equal(m[0].weight.data, w0_orig))
        self.assertTrue(torch.equal(m[1].weight.data, w1_orig))
        self.assertGreater(res["0"]["sensitivity"], res["1"]["sensitivity"] * 5.0)

        # Full checkpoint auto_budget + high-beam round-trip
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            src = tmp_p / "dit.safetensors"
            dst = tmp_p / "dit_autobudget.safetensors"
            w_a = torch.randn((64, 128), generator=g, dtype=torch.bfloat16) * 0.1
            w_b = torch.randn((64, 128), generator=g, dtype=torch.bfloat16) * 0.1
            h_a = torch.eye(128, dtype=torch.float32)
            # Ill-conditioned Hessian on layer A makes it far more sensitive than isotropic layer B
            h_a[0, 0] = 500.0
            h_b = torch.eye(128, dtype=torch.float32)
            save_file(
                {
                    "blocks.0.attn.q_proj.weight": w_a,
                    "blocks.0.mlp.fc1.weight": w_b,
                },
                str(src),
            )
            stats = convert_checkpoint(
                src, dst, auto_budget=True, target_bpw=4.25, beam=256,
                hessians={"blocks.0.attn.q_proj": h_a, "blocks.0.mlp.fc1": h_b},
                strict_ldlq=True,
            )
            self.assertEqual(stats["quantized_layers"], 2)
            self.assertEqual(stats["ldlq_layers"], 2)
            with safe_open(str(dst), framework="pt", device="cpu") as f:
                self.assertIn("blocks.0.attn.q_proj.weight", f.keys())
                self.assertIn("blocks.0.mlp.fc1.weight", f.keys())


if __name__ == "__main__":
    unittest.main()
