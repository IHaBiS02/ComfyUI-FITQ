"""Unit & round-trip tests for ComfyUI native W3A8/W4A8/W5A8/W6A8 ConvRot-basis LDLQ / GPTAQ."""
from __future__ import annotations

import json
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

try:
    from comfy_kitchen.tensor import AsymW4A8Int8Layout
    _HAS_W4A8 = True
except Exception:
    AsymW4A8Int8Layout = None
    _HAS_W4A8 = False

if _HAS_W4A8:
    from scripts.quantize_w4a8_ldlq import convert_grouped_w4a8, quantize_grouped_w4a8_matrix


def _correlated_problem(n: int = 128, k: int = 256, seed: int = 7) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    w = torch.randn((n, k), generator=g, dtype=torch.float32) * 0.1
    # Strongly correlated activations so LDLQ has meaningful cross-column error cancellation
    u = torch.randn((k, 32), generator=g, dtype=torch.float32)
    x = torch.randn((256, 32), generator=g, dtype=torch.float32) @ u.T + 0.05 * torch.randn((256, k), generator=g)
    h = (x.T @ x) / x.shape[0]
    return w, x, h


def _h_sqnr_db(w_ref: torch.Tensor, w_hat: torch.Tensor, h: torch.Tensor) -> float:
    sig = float((w_ref * (w_ref @ h)).sum().item())
    diff = w_ref - w_hat
    err = float((diff * (diff @ h)).sum().item())
    return 10.0 * math.log10(max(sig, 1e-12) / max(err, 1e-12))


@unittest.skipUnless(_HAS_W4A8, "comfy_kitchen.tensor.AsymW4A8Int8Layout unavailable")
class TestGroupedW4A8LDLQ(unittest.TestCase):
    def test_grouped_w4a8_ldlq_beats_rtn_all_bitwidths(self) -> None:
        """LDLQ must strictly improve H-weighted output SQNR over RTN across W3A8/W4A8/W5A8/W6A8."""
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        for bits in (3, 4, 5, 6):
            with self.subTest(bits=bits):
                w, _, h = _correlated_problem(n=128, k=256, seed=10 + bits)
                q_rtn, sr_rtn, sc_rtn, cb_rtn, _ = quantize_grouped_w4a8_matrix(
                    w, bits=bits, hessian=None, group_size=16, convrot_groupsize=256, device=dev
                )
                q_ldlq, sr_ldlq, sc_ldlq, cb_ldlq, _ = quantize_grouped_w4a8_matrix(
                    w, bits=bits, hessian=h, group_size=16, convrot_groupsize=256, damp=0.01, panel_size=64, device=dev
                )

                if bits in (3, 4):
                    self.assertIsNotNone(cb_rtn)
                    self.assertIsNotNone(cb_ldlq)
                    self.assertEqual(tuple(cb_ldlq.shape), (1 << bits,))
                else:
                    self.assertIsNone(cb_rtn)
                    self.assertIsNone(cb_ldlq)

                # Dequantize via stock comfy_kitchen AsymW4A8Int8Layout to prove 100% format compliance
                def _deq(q, sr, sc, cb):
                    p = AsymW4A8Int8Layout.Params(
                        scale=sr.to(dev),
                        s_channel=sc.to(dev),
                        correction=None,
                        codebook=None if cb is None else cb.to(dev),
                        group_size=16,
                        convrot_groupsize=256,
                        orig_dtype=torch.bfloat16,
                        orig_shape=tuple(w.shape),
                    )
                    return AsymW4A8Int8Layout.dequantize(q.to(dev), p).float().cpu()

                w_rtn = _deq(q_rtn, sr_rtn, sc_rtn, cb_rtn)
                w_ldlq = _deq(q_ldlq, sr_ldlq, sc_ldlq, cb_ldlq)
                sq_rtn = _h_sqnr_db(w, w_rtn, h)
                sq_ldlq = _h_sqnr_db(w, w_ldlq, h)
                self.assertGreater(
                    sq_ldlq,
                    sq_rtn + 2.0,
                    f"W{bits}A8 LDLQ ({sq_ldlq:.2f} dB) did not beat RTN ({sq_rtn:.2f} dB)",
                )

    def test_grouped_w4a8_gptaq_reduces_asymmetric_error(self) -> None:
        """GPTAQ shift W* = W + alpha W C (H_hat + dI)^{-1} should reduce ||W X - W_hat X_hat||^2."""
        w, x_ref, _ = _correlated_problem(n=64, k=256, seed=99)
        g = torch.Generator().manual_seed(101)
        x_hat = x_ref * 0.92 + 0.08 * torch.randn(x_ref.shape, generator=g)
        h_hat = (x_hat.T @ x_hat) / x_hat.shape[0]
        c_mat = ((x_ref - x_hat).T @ x_hat) / x_hat.shape[0]
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        def _run(use_c: bool) -> float:
            q, sr, sc, cb, _ = quantize_grouped_w4a8_matrix(
                w, bits=4, hessian=h_hat, C=(c_mat if use_c else None),
                gptaq_alpha=1.0, damp=0.01, gptaq_damp=0.05,
                group_size=16, convrot_groupsize=256, device=dev,
            )
            p = AsymW4A8Int8Layout.Params(
                scale=sr.to(dev), s_channel=sc.to(dev), correction=None,
                codebook=cb.to(dev), group_size=16, convrot_groupsize=256,
                orig_dtype=torch.bfloat16, orig_shape=tuple(w.shape),
            )
            w_hat = AsymW4A8Int8Layout.dequantize(q.to(dev), p).float().cpu()
            y_ref = x_ref @ w.T
            y_hat = x_hat @ w_hat.T
            return float((y_ref - y_hat).pow(2).mean().item())

        mse_ldlq = _run(use_c=False)
        mse_gptaq = _run(use_c=True)
        self.assertLess(
            mse_gptaq,
            mse_ldlq * 0.7,
            f"GPTAQ MSE ({mse_gptaq:.6f}) should beat plain LDLQ ({mse_ldlq:.6f})",
        )

    def test_convert_grouped_w4a8_safetensors_roundtrip(self) -> None:
        """Full checkpoint conversion writes valid ComfyUI comfy_quant metadata and F8_E4M3 s_rel."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "src.safetensors"
            dst = tmp_path / "dst_w4a8.safetensors"
            w, _, h = _correlated_problem(n=64, k=256, seed=123)
            save_file(
                {
                    "blocks.0.attn.wq.weight": w.to(torch.bfloat16),
                    "blocks.0.attn.wk.weight": (w * 0.8).to(torch.bfloat16),
                    "blocks.0.norm.weight": torch.ones(256, dtype=torch.bfloat16),
                },
                str(src),
            )
            stats = convert_grouped_w4a8(
                src, dst, fmt="asym_w4a8_int8",
                hessians={"blocks.0.attn.wq": h},
                group_size=16, convrot_groupsize=256, strict_ldlq=True,
            )
            self.assertEqual(stats["quantized_layers"], 2)
            self.assertEqual(stats["ldlq_layers"], 2)  # wk aliased to wq!
            self.assertEqual(stats["rtn_fallback"], 0)

            with safe_open(str(dst), framework="pt", device="cpu") as f:
                keys = set(f.keys())
                for layer in ("blocks.0.attn.wq", "blocks.0.attn.wk"):
                    self.assertIn(f"{layer}.weight", keys)
                    self.assertIn(f"{layer}.weight_s_rel", keys)
                    self.assertIn(f"{layer}.weight_s_channel", keys)
                    self.assertIn(f"{layer}.weight_codebook", keys)
                    self.assertIn(f"{layer}.comfy_quant", keys)
                    self.assertEqual(f.get_slice(f"{layer}.weight_s_rel").get_dtype(), "F8_E4M3")
                    conf = json.loads(f.get_tensor(f"{layer}.comfy_quant").numpy().tobytes())
                    self.assertEqual(conf, {"format": "asym_w4a8_int8", "group_size": 16, "convrot_groupsize": 256})
                self.assertIn("blocks.0.norm.weight", keys)


if __name__ == "__main__":
    unittest.main()
