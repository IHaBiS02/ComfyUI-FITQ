"""SM86 integration tests with a CPU reference and CUDA-event timings."""
import math
import unittest

import numpy as np
import torch

from fitq_comfy import (
    CODE_SPECS, decode_tile, hadamard_block, inv_rotate_out, pack_sign_bits, rotate_in,
    rotate_weight,
)
from fitq_comfy.cuda_rt import dequant_u8, fwht_quant_i8, gemm_sm86, inv_hadamard
from test_spec_conformance import sm86_available


def quant_reference(x, signs, rot, act):
    x = x.float()
    if act == 1:
        hidden, gate = x.chunk(2, dim=-1)
        x = (4 * (gate / 4).tanh() * gate.sigmoid()) * (25 * (hidden / 25).tanh())
    elif act == 2:
        x = torch.nn.functional.gelu(x, approximate="tanh")
    elif act == 3:
        gate, up = x.chunk(2, dim=-1)
        x = torch.nn.functional.silu(gate) * up
    x = rotate_in(x, signs, rot)
    amax = x.abs().amax(dim=1).clamp_min(1e-8)
    a = (x * (torch.full_like(amax, 127) / amax)[:, None]).round().clamp(-127, 127).to(torch.int8)
    return a, amax / 127, a.sum(dim=1, dtype=torch.int32)


class HadamardReference(unittest.TestCase):
    def test_sylvester_order_and_weight_rotation(self):
        rng = np.random.default_rng(213)
        for b in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096):
            with self.subTest(block=b):
                x = np.zeros((2, 2 * b), dtype=np.float32)
                x[0, b - 1] = 1
                x[1, b] = 1
                expected = np.zeros_like(x)
                expected[0, :b] = [(-1) ** i.bit_count() / math.sqrt(b) for i in range(b)]
                expected[1, b:] = 1 / math.sqrt(b)
                np.testing.assert_array_equal(hadamard_block(x, b), expected)

        w = rng.standard_normal((32, 64), dtype=np.float32)
        x = rng.standard_normal(64, dtype=np.float32)
        sign_in = pack_sign_bits(rng.choice([-1, 1], size=64))
        sign_out = pack_sign_bits(rng.choice([-1, 1], size=32))
        rotated = rotate_weight(w, sign_in, 32, sign_out, 16)
        y = inv_rotate_out(rotated @ rotate_in(x, sign_in, 32), sign_out, 16)
        np.testing.assert_allclose(y, w @ x, atol=8e-6, rtol=2e-6)


@unittest.skipUnless(sm86_available(), "Requires a CUDA SM86 device")
class CudaGemm(unittest.TestCase):
    def test_fwht_all_blocks_and_activations(self):
        gen = torch.Generator().manual_seed(771)
        cases = [(rot, max(rot, 64))
                 for rot in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)]
        cases.append((256, 8192))
        for i, (rot, k) in enumerate(cases):
            with self.subTest(rot=rot, k=k):
                act = i % 4
                width = k * (2 if act in (1, 3) else 1)
                dtype = (torch.float32, torch.float16, torch.bfloat16)[i % 3]
                x = torch.randn(3, width, generator=gen).to(dtype)
                x[0].zero_()
                signs = pack_sign_bits(torch.randint(0, 2, (k,), generator=gen) * 2 - 1)
                gpu_signs = torch.from_numpy(signs).cuda() if rot > 1 else None
                a, s, sums = fwht_quant_i8(x.cuda(), gpu_signs, rot, act)
                expected_a, expected_s, expected_sums = quant_reference(x, signs, rot, act)
                diff = (a.cpu().to(torch.int32) - expected_a.to(torch.int32)).abs()
                self.assertLessEqual(int(diff.max()), 1)
                self.assertLessEqual(int((diff > 0).sum()), max(1, a.numel() // 1000))
                torch.testing.assert_close(s.cpu(), expected_s, atol=2e-10, rtol=3e-7)
                torch.testing.assert_close(sums.cpu(), a.cpu().sum(dim=-1, dtype=torch.int32), atol=0, rtol=0)

        # x_scale is exactly one, so halfway inputs exercise ties-to-even.
        x = torch.tensor([[127., 0.5, -0.5, 1.5, -1.5, 2.5, -2.5]], device="cuda")
        a, _, sums = fwht_quant_i8(x)
        self.assertEqual(a.tolist(), [[127, 0, 0, 2, -2, 2, -2]])
        self.assertEqual(sums.tolist(), [127])

    def test_inverse_output_blocks_and_casts(self):
        gen = torch.Generator().manual_seed(323)
        for rot in (1, 2, 4, 8, 16, 32, 64, 128):
            y = torch.randn(3, 128, generator=gen).to(torch.float16)
            signs = pack_sign_bits(torch.randint(0, 2, (128,), generator=gen) * 2 - 1)
            gpu_signs = torch.from_numpy(signs).cuda() if rot > 1 else None
            with self.subTest(rot=rot):
                expected = inv_rotate_out(y, signs, rot).bfloat16()
                actual = inv_hadamard(y.cuda(), gpu_signs, rot, out_dtype=torch.bfloat16)
                torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)

    def test_gemm_all_codes(self):
        gen = torch.Generator().manual_seed(413)
        rng = np.random.default_rng(487)
        stream = torch.cuda.Stream()
        cases = (
            (1, 16, 32, 1, 1, 0, torch.float32),
            (17, 48, 96, 32, 1, 1, torch.float16),
            (65, 128, 160, 32, 128, 2, torch.bfloat16),
            (65, 48, 64, 1, 1, 0, torch.float32),
            (97, 80, 192, 64, 1, 0, torch.float32),
            (513, 128, 256, 128, 128, 3, torch.float32),
            (1024, 256, 512, 256, 1, 0, torch.bfloat16),
        )
        for code, spec in CODE_SPECS.items():
            for m, n, k, rot_in, rot_out, act, dtype in cases:
                with self.subTest(code=code, m=m, n=n, k=k, act=act, rot_out=rot_out):
                    words = rng.integers(0, 2**32, (n // 16, k // 16, spec.W), dtype=np.uint32)
                    q = np.empty((n, k), dtype=np.uint8)
                    for i in range(n // 16):
                        for j in range(k // 16):
                            q[16*i:16*(i+1), 16*j:16*(j+1)] = decode_tile(code, words[i, j])
                    signs_in = pack_sign_bits(rng.choice([-1, 1], size=k))
                    signs_out = pack_sign_bits(rng.choice([-1, 1], size=n))
                    bias = torch.randn(n, generator=gen).to(dtype) if m != 1 else None
                    residual = torch.randn(m, n, generator=gen).to(dtype) if m in (17, 65, 513) else None
                    eff = torch.rand(n, generator=gen).half().float() * spec.default_unit
                    x = torch.randn(m, k * (2 if act in (1, 3) else 1), generator=gen).to(dtype)
                    res_scale = 0.375
                    with torch.cuda.stream(stream):
                        gpu_words = torch.from_numpy(words.reshape(n // 16, -1)).cuda()
                        gpu_q = dequant_u8(code, gpu_words, n, k)
                        a, scales, sums = fwht_quant_i8(
                            x.cuda(), torch.from_numpy(signs_in).cuda(), rot_in, act
                        )
                        gpu_eff = eff.cuda()
                        kwargs = dict(
                            out_dtype=dtype, bias=None if bias is None else bias.cuda(),
                            residual=None if residual is None else residual.cuda(), res_scale=res_scale,
                            sign_out=torch.from_numpy(signs_out).cuda(), rot_out=rot_out,
                        )
                        actual = gemm_sm86(code, a, gpu_words, scales, sums, gpu_eff, **kwargs)
                        start = torch.cuda.Event(enable_timing=True)
                        stop = torch.cuda.Event(enable_timing=True)
                        start.record()
                        repeats = 10
                        for _ in range(repeats):
                            gemm_sm86(code, a, gpu_words, scales, sums, gpu_eff, **kwargs)
                        stop.record()
                        stop.synchronize()
                        ms = start.elapsed_time(stop) / repeats
                    print(f"{code:5} M={m:4} N={n:3} K={k:3}  {ms:.4f} ms  "
                          f"{2*m*n*k / (1e9 * ms):.3f} TFLOPS")

                    np.testing.assert_array_equal(gpu_q.cpu().numpy(), q)
                    # Use the actual integer activations to isolate GEMM from activation
                    # library differences near quantization thresholds.
                    a_cpu = a.cpu()
                    sums_cpu = a_cpu.sum(dim=1, dtype=torch.int32)
                    torch.testing.assert_close(sums.cpu(), sums_cpu, atol=0, rtol=0)
                    # Binary64 accumulates these small integer products exactly.
                    acc = (a_cpu.double() @ torch.from_numpy(q).double().T).float()
                    ref = (acc - spec.centre * sums_cpu.float()[:, None]) * scales.cpu()[:, None] * eff
                    ref = inv_rotate_out(ref, signs_out, rot_out)
                    if bias is not None:
                        ref = ref + bias.float()
                    ref = ref.to(dtype)
                    if residual is not None:
                        ref = (residual.double() + ref.double() * res_scale).float().to(dtype)
                    torch.testing.assert_close(actual.cpu(), ref, atol=0, rtol=0)

    def test_gemm_wide_tails_and_pipeline(self):
        gen = torch.Generator().manual_seed(911)
        rng = np.random.default_rng(912)
        cases = (
            (257, 272, 64, torch.bfloat16),    # wide M/N tails + 1-stage K
            (256, 256, 128, torch.bfloat16),   # 2-stage K
            (256, 256, 192, torch.bfloat16),   # 3-stage K
            (256, 256, 256, torch.bfloat16),   # 4-stage K
            (256, 256, 320, torch.bfloat16),   # 5-stage K
            (1153, 528, 128, torch.bfloat16),  # partial final M group
        )
        for code in ("t4", "t5", "t6"):
            spec = CODE_SPECS[code]
            for m, n, k, dtype in cases:
                with self.subTest(code=code, m=m, n=n, k=k):
                    words = rng.integers(0, 2**32, (n // 16, k // 16, spec.W), dtype=np.uint32)
                    q = np.empty((n, k), dtype=np.uint8)
                    for i in range(n // 16):
                        for j in range(k // 16):
                            q[16*i:16*(i+1), 16*j:16*(j+1)] = decode_tile(code, words[i, j])
                    bias = torch.randn(n, generator=gen).to(dtype)
                    residual = torch.randn(m, n, generator=gen).to(dtype)
                    eff = torch.rand(n, generator=gen).half().float() * spec.default_unit
                    x = torch.randn(m, k, generator=gen).to(dtype)
                    gpu_words = torch.from_numpy(words.reshape(n // 16, -1)).cuda()
                    a, scales, sums = fwht_quant_i8(x.cuda(), None, 1, 0)
                    actual = gemm_sm86(
                        code, a, gpu_words, scales, sums, eff.cuda(),
                        out_dtype=dtype, bias=bias.cuda(), residual=residual.cuda(),
                        res_scale=0.375, sign_out=None, rot_out=1,
                    )
                    a_cpu = a.cpu()
                    sums_cpu = a_cpu.sum(dim=1, dtype=torch.int32)
                    acc = (a_cpu.double() @ torch.from_numpy(q).double().T).float()
                    ref = (acc - spec.centre * sums_cpu.float()[:, None]) * scales.cpu()[:, None] * eff
                    ref = (ref + bias.float()).to(dtype)
                    ref = (residual.double() + ref.double() * 0.375).float().to(dtype)
                    torch.testing.assert_close(actual.cpu(), ref, atol=0, rtol=0)
