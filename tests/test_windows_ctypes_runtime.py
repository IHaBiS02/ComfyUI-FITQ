"""Tests for Windows native CUDA support, pure-Python ctypes driver runtime, and direct NVRTC CUBIN."""
import ctypes as ct
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

import torch

from fitq_comfy import cuda_rt, encoder, ops
from fitq_comfy.spec import CODE_SPECS, decode_tiles

_ALL_CODES = ("t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6")


def _can_compare_ctypes_vs_cpp() -> bool:
    if not torch.cuda.is_available():
        return False
    if torch.cuda.get_device_capability(0) < (8, 0):
        return False
    if not cuda_rt._cpp_toolchain_available():
        return False
    return cuda_rt.is_inference_runtime_available(torch.device("cuda:0"))


def _make_backend_runtimes(source_name: str = "fitq_kernels.cu"):
    dev = torch.device("cuda:0")
    arch = cuda_rt._device_arch(dev)
    cubin = cuda_rt.build_cubin(source_name, arch=arch).read_bytes()
    cpp_rt = cuda_rt._cpp_extension().Runtime(cubin)
    ctypes_rt = cuda_rt._CtypesRuntime(cubin)
    return cpp_rt, ctypes_rt


def _run_with_runtime(rt, fn, *, source_name: str = "fitq_kernels.cu"):
    """Run `fn()` with `_load_verified_runtime` returning `rt` for `source_name`."""
    real_loader = cuda_rt._load_verified_runtime
    target_source = source_name

    def _patched_loader(device, *, source_name: str = "fitq_kernels.cu", probe_symbol: str = "fitq_dequant_tiles_s8"):
        if source_name == target_source:
            return rt
        return real_loader(device, source_name=source_name, probe_symbol=probe_symbol)

    with mock.patch.object(cuda_rt, "_load_verified_runtime", side_effect=_patched_loader):
        return fn()


def _make_fake_nvrtc_dll(*, compile_rc: int = 0, version: tuple[int, int] = (13, 0)):
    """Create a realistic mock NVRTC CDLL whose probe compile returns `compile_rc`."""
    lib = mock.MagicMock()

    def _ver(maj_p, min_p):
        maj_p._obj.value, min_p._obj.value = version
        return 0

    def _create(prog_p, *_args):
        prog_p._obj.value = 0x1000
        return 0

    def _log_size(_prog, sz_p):
        sz_p._obj.value = 16
        return 0

    def _log(_prog, buf):
        buf.value = b"builtins error"
        return 0

    def _ptx_size(_prog, sz_p):
        sz_p._obj.value = 12
        return 0

    def _ptx(_prog, buf):
        buf.value = b".version 8.5"
        return 0

    lib.nvrtcVersion.side_effect = _ver
    lib.nvrtcCreateProgram.side_effect = _create
    lib.nvrtcCompileProgram.return_value = compile_rc
    lib.nvrtcGetProgramLogSize.side_effect = _log_size
    lib.nvrtcGetProgramLog.side_effect = _log
    lib.nvrtcGetPTXSize.side_effect = _ptx_size
    lib.nvrtcGetPTX.side_effect = _ptx
    lib.nvrtcDestroyProgram.return_value = 0
    lib.nvrtcGetErrorString.return_value = b"NVRTC_ERROR_BUILTIN_OPERATION_FAILURE"
    return lib


class CtypesVsCppEquivalenceTests(unittest.TestCase):
    """Verify exact numerical equivalence between _CtypesRuntime and C++ fitq_rt_ext on GPU."""

    @classmethod
    def setUpClass(cls):
        if not _can_compare_ctypes_vs_cpp():
            raise unittest.SkipTest("Requires SM80+ CUDA GPU and Linux C++ fitq_rt_ext toolchain")
        cls.dev = torch.device("cuda:0")
        cls.cpp_rt, cls.ctypes_rt = _make_backend_runtimes("fitq_kernels.cu")
        cls.cpp_enc_rt, cls.ctypes_enc_rt = _make_backend_runtimes("fitq_encoder.cu")

    def _pack_random_streams(self, code: str, n: int, k: int, seed: int) -> torch.Tensor:
        spec = CODE_SPECS[code]
        g = torch.Generator(device=self.dev).manual_seed(seed)
        return torch.randint(
            -2**31, 2**31 - 1, (n // 16, (k // 16) * spec.W),
            dtype=torch.int32, device=self.dev, generator=g,
        )

    def test_dequant_u8_s8_s8_centered_all_7_codes(self):
        for i, code in enumerate(_ALL_CODES):
            for n, k, n_start, n_chunk in ((64, 128, 0, 64), (64, 128, 16, 32), (64, 48, 16, 32)):
                with self.subTest(code=code, n=n, k=k, n_start=n_start, n_chunk=n_chunk):
                    words = self._pack_random_streams(code, n, k, seed=100 + i * 17 + k)

                    u8_cpp = _run_with_runtime(self.cpp_rt, lambda: cuda_rt.dequant_u8(code, words, n, k))
                    u8_ct = _run_with_runtime(self.ctypes_rt, lambda: cuda_rt.dequant_u8(code, words, n, k))
                    self.assertTrue(torch.equal(u8_ct, u8_cpp))

                    s8_cpp = _run_with_runtime(
                        self.cpp_rt, lambda: cuda_rt.dequant_s8(code, words, n, k, n_start, n_chunk)
                    )
                    s8_ct = _run_with_runtime(
                        self.ctypes_rt, lambda: cuda_rt.dequant_s8(code, words, n, k, n_start, n_chunk)
                    )
                    self.assertTrue(torch.equal(s8_ct, s8_cpp))

                    sc_cpp = _run_with_runtime(
                        self.cpp_rt, lambda: cuda_rt.dequant_s8_centered(code, words, n, k, n_start, n_chunk)
                    )
                    sc_ct = _run_with_runtime(
                        self.ctypes_rt, lambda: cuda_rt.dequant_s8_centered(code, words, n, k, n_start, n_chunk)
                    )
                    self.assertTrue(torch.equal(sc_ct, sc_cpp))

    def test_fwht_quant_i8_rotations_gated_and_large_k(self):
        cases = [
            (8, 128, 1, 0, torch.float32),
            (8, 128, 64, 0, torch.bfloat16),
            (8, 512, 512, 1, torch.bfloat16),   # gated SwiGLU
            (8, 256, 64, 2, torch.float16),     # GELU
            (8, 256, 128, 3, torch.bfloat16),   # gated GeGLU
            (4, 16384, 4096, 0, torch.bfloat16),  # > 48 KiB dynamic shared memory opt-in
            (4, 20480, 1024, 0, torch.bfloat16),  # K > 16384 scratch path
            (4, 20480, 512, 1, torch.bfloat16),   # K > 16384 gated SwiGLU
        ]
        for idx, (m, k, rot_in, act_code, dtype) in enumerate(cases):
            with self.subTest(m=m, k=k, rot_in=rot_in, act_code=act_code, dtype=dtype):
                g = torch.Generator(device=self.dev).manual_seed(200 + idx)
                width = k * (2 if act_code in (1, 3) else 1)
                x = torch.randn((m, width), device=self.dev, dtype=dtype, generator=g)
                signs = (
                    None
                    if rot_in == 1
                    else torch.randint(0, 256, (4 * ((k + 31) // 32),), dtype=torch.uint8, device=self.dev, generator=g)
                )
                cpp_out = _run_with_runtime(self.cpp_rt, lambda: cuda_rt.fwht_quant_i8(x, signs, rot_in, act_code))
                ct_out = _run_with_runtime(self.ctypes_rt, lambda: cuda_rt.fwht_quant_i8(x, signs, rot_in, act_code))
                for t_ct, t_cpp in zip(ct_out, cpp_out):
                    self.assertTrue(torch.equal(t_ct, t_cpp))

    def test_bf16_rank1_epilogue_v4_and_v8(self):
        g = torch.Generator(device=self.dev).manual_seed(301)
        configs = [
            (16, 128, 128, 0, 0.75),
            (16, 256, 128, 64, torch.linspace(0.5, 1.5, 128, device=self.dev, dtype=torch.float32)),
            (16, 28, 12, 4, 0.5),
            (16, 28, 12, 4, torch.linspace(0.25, 1.25, 12, device=self.dev, dtype=torch.float32)),
        ]
        for idx, (m, n_total, chunk, col_offset, rscale) in enumerate(configs):
            with self.subTest(idx=idx, n_total=n_total, chunk=chunk, col_offset=col_offset):
                src = torch.randn((m, chunk), device=self.dev, dtype=torch.bfloat16, generator=g)
                x_scale = torch.rand(m, device=self.dev, dtype=torch.float32, generator=g) * 0.1 + 0.01
                sum_a = torch.randint(-500, 500, (m,), device=self.dev, dtype=torch.int32, generator=g)
                eff_scale = torch.rand(chunk, device=self.dev, dtype=torch.float32, generator=g) * 0.1
                bias = torch.randn(chunk, device=self.dev, dtype=torch.bfloat16, generator=g) * 0.1
                residual = torch.randn((m, n_total), device=self.dev, dtype=torch.bfloat16, generator=g)
                out_cpp = torch.zeros((m, n_total), device=self.dev, dtype=torch.bfloat16)
                out_ct = torch.zeros((m, n_total), device=self.dev, dtype=torch.bfloat16)

                _run_with_runtime(
                    self.cpp_rt,
                    lambda: cuda_rt.bf16_rank1_epilogue(
                        src, x_scale, sum_a, eff_scale, 0.5, out_cpp,
                        col_offset=col_offset, bias=bias, residual=residual, res_scale=rscale,
                    ),
                )
                _run_with_runtime(
                    self.ctypes_rt,
                    lambda: cuda_rt.bf16_rank1_epilogue(
                        src, x_scale, sum_a, eff_scale, 0.5, out_ct,
                        col_offset=col_offset, bias=bias, residual=residual, res_scale=rscale,
                    ),
                )
                self.assertTrue(torch.equal(out_ct, out_cpp))

    def test_int32_epilogue_bf16_v4_and_generic(self):
        g = torch.Generator(device=self.dev).manual_seed(401)
        configs = [
            (16, 128, 64, 32, torch.bfloat16, torch.bfloat16, torch.bfloat16, 0.5),
            (16, 128, 64, 0, torch.bfloat16, torch.bfloat16, torch.bfloat16,
             torch.linspace(0.4, 1.4, 64, device=self.dev, dtype=torch.float32)),
            (16, 100, 30, 5, torch.float32, torch.float32, torch.float16, 1.25),
            (16, 96, 32, 16, torch.float16, torch.bfloat16, torch.float32,
             torch.tensor(0.8, device=self.dev, dtype=torch.float32)),
        ]
        for idx, (m, n_total, chunk, col_offset, out_dt, bias_dt, res_dt, rscale) in enumerate(configs):
            with self.subTest(idx=idx, out_dt=out_dt, chunk=chunk, col_offset=col_offset):
                acc = torch.randint(-10000, 10000, (m, chunk), device=self.dev, dtype=torch.int32, generator=g)
                x_scale = torch.rand(m, device=self.dev, dtype=torch.float32, generator=g) * 0.05 + 0.01
                sum_a = torch.randint(-1000, 1000, (m,), device=self.dev, dtype=torch.int32, generator=g)
                eff_scale = torch.rand(chunk, device=self.dev, dtype=torch.float32, generator=g) * 0.05
                bias = torch.randn(chunk, device=self.dev, dtype=bias_dt, generator=g) * 0.1
                residual = torch.randn((m, n_total), device=self.dev, dtype=res_dt, generator=g)
                out_cpp = torch.zeros((m, n_total), device=self.dev, dtype=out_dt)
                out_ct = torch.zeros((m, n_total), device=self.dev, dtype=out_dt)

                _run_with_runtime(
                    self.cpp_rt,
                    lambda: cuda_rt.int32_epilogue(
                        acc, x_scale, sum_a, eff_scale, 7.5, out_cpp,
                        col_offset=col_offset, bias=bias, residual=residual, res_scale=rscale,
                    ),
                )
                _run_with_runtime(
                    self.ctypes_rt,
                    lambda: cuda_rt.int32_epilogue(
                        acc, x_scale, sum_a, eff_scale, 7.5, out_ct,
                        col_offset=col_offset, bias=bias, residual=residual, res_scale=rscale,
                    ),
                )
                self.assertTrue(torch.equal(out_ct, out_cpp))

    def test_gemm_sm86_all_7_codes_small_normal_wide(self):
        shapes = [
            ("small_m", 32, 64, 128, 1, torch.bfloat16),
            ("small_k", 96, 64, 96, 1, torch.float16),
            ("normal", 128, 128, 128, 64, torch.bfloat16),
            ("wide", 256, 256, 128, 1, torch.bfloat16),
        ]
        for ci, code in enumerate(_ALL_CODES):
            for tag, m, n, k, rot_out, out_dt in shapes:
                with self.subTest(code=code, shape=tag):
                    g = torch.Generator(device=self.dev).manual_seed(500 + ci * 31 + m + k)
                    a = torch.randint(-127, 127, (m, k), device=self.dev, dtype=torch.int8, generator=g)
                    words = self._pack_random_streams(code, n, k, seed=600 + ci * 31 + m + k)
                    x_scale = torch.rand(m, device=self.dev, dtype=torch.float32, generator=g) * 0.05 + 0.01
                    sum_a = a.to(torch.int32).sum(dim=1, dtype=torch.int32)
                    eff_scale = torch.rand(n, device=self.dev, dtype=torch.float32, generator=g) * 0.05 + 0.005
                    bias = torch.randn(n, device=self.dev, dtype=out_dt, generator=g) * 0.1
                    residual = torch.randn((m, n), device=self.dev, dtype=out_dt, generator=g)
                    sign_out = (
                        None
                        if rot_out == 1
                        else torch.randint(0, 256, (4 * ((n + 31) // 32),), dtype=torch.uint8, device=self.dev, generator=g)
                    )
                    rscale = (
                        torch.linspace(0.5, 1.5, n, device=self.dev, dtype=torch.float32)
                        if tag == "wide"
                        else 0.75
                    )

                    y_cpp = _run_with_runtime(
                        self.cpp_rt,
                        lambda: cuda_rt.gemm_sm86(
                            code, a, words, x_scale, sum_a, eff_scale,
                            bias=bias, residual=residual, res_scale=rscale,
                            out_dtype=out_dt, sign_out=sign_out, rot_out=rot_out,
                        ),
                    )
                    y_ct = _run_with_runtime(
                        self.ctypes_rt,
                        lambda: cuda_rt.gemm_sm86(
                            code, a, words, x_scale, sum_a, eff_scale,
                            bias=bias, residual=residual, res_scale=rscale,
                            out_dtype=out_dt, sign_out=sign_out, rot_out=rot_out,
                        ),
                    )
                    self.assertTrue(torch.equal(y_ct, y_cpp))

    def test_inv_hadamard(self):
        g = torch.Generator(device=self.dev).manual_seed(701)
        for rot_out, in_dt, out_dt in (
            (1, torch.float32, torch.bfloat16),
            (16, torch.bfloat16, torch.bfloat16),
            (64, torch.float32, torch.float16),
            (128, torch.float32, torch.float32),
        ):
            with self.subTest(rot_out=rot_out, in_dt=in_dt, out_dt=out_dt):
                m, n = 16, 256
                y = torch.randn((m, n), device=self.dev, dtype=in_dt, generator=g)
                signs = (
                    None
                    if rot_out == 1
                    else torch.randint(0, 256, (4 * ((n + 31) // 32),), dtype=torch.uint8, device=self.dev, generator=g)
                )
                bias = torch.randn(n, device=self.dev, dtype=out_dt, generator=g) * 0.1
                res = torch.randn((m, n), device=self.dev, dtype=out_dt, generator=g)
                rscale = torch.linspace(0.5, 1.5, n, device=self.dev, dtype=torch.float32)

                o_cpp = _run_with_runtime(
                    self.cpp_rt,
                    lambda: cuda_rt.inv_hadamard(
                        y, signs, rot_out, out_dtype=out_dt, bias=bias, residual=res, res_scale=rscale,
                    ),
                )
                o_ct = _run_with_runtime(
                    self.ctypes_rt,
                    lambda: cuda_rt.inv_hadamard(
                        y, signs, rot_out, out_dtype=out_dt, bias=bias, residual=res, res_scale=rscale,
                    ),
                )
                self.assertTrue(torch.equal(o_ct, o_cpp))

    def test_encoder_quantize_matrix_all_7_codes(self):
        for ci, code in enumerate(_ALL_CODES):
            with self.subTest(code=code):
                g = torch.Generator(device=self.dev).manual_seed(800 + ci)
                w = torch.randn((64, 128), device=self.dev, dtype=torch.bfloat16, generator=g) * 0.1

                def _run_enc(k_rt, e_rt):
                    def _patched(device, *, source_name="fitq_kernels.cu", probe_symbol="fitq_dequant_tiles_s8"):
                        return e_rt if source_name == "fitq_encoder.cu" else k_rt

                    with mock.patch.object(cuda_rt, "_load_verified_runtime", side_effect=_patched):
                        return encoder.quantize_matrix(w, code, rot_in=64, beam=16, seed=42)

                q_cpp = _run_enc(self.cpp_rt, self.cpp_enc_rt)
                q_ct = _run_enc(self.ctypes_rt, self.ctypes_enc_rt)
                self.assertTrue(torch.equal(q_ct.streams, q_cpp.streams))
                self.assertTrue(torch.equal(q_ct.s_row, q_cpp.s_row))
                self.assertTrue(torch.equal(q_ct.sign_in, q_cpp.sign_in))

    def test_ctypes_runtime_thread_safety_and_fresh_thread_init_device(self):
        # Pre-allocate ALL output buffers on the main thread so worker threads perform ZERO
        # PyTorch allocations before entering _CtypesRuntime, genuinely exercising unbound context.
        words = self._pack_random_streams("t4", 64, 128, seed=999)
        ref = _run_with_runtime(self.cpp_rt, lambda: cuda_rt.dequant_u8("t4", words, 64, 128))
        arch = cuda_rt._device_arch(self.dev)
        cubin = cuda_rt.build_cubin("fitq_kernels.cu", arch=arch).read_bytes()

        # 1) Fresh-thread init_device with zero prior CUDA calls on that thread.
        init_rt = cuda_rt._CtypesRuntime(cubin)
        init_err: list[Exception] = []

        def _init_worker():
            try:
                init_rt.init_device(self.dev.index, "fitq_dequant_tiles_u8")
            except Exception as exc:
                init_err.append(exc)

        t_init = threading.Thread(target=_init_worker)
        t_init.start()
        t_init.join()
        self.assertEqual(init_err, [])

        # 2) 8 concurrent fresh threads launching kernels into pre-allocated outputs.
        fresh_rt = cuda_rt._CtypesRuntime(cubin)
        prealloc_outs = [torch.empty((64, 128), device=self.dev, dtype=torch.uint8) for _ in range(8)]
        torch.cuda.synchronize(self.dev)
        errors: list[Exception] = []
        err_lock = threading.Lock()
        barrier = threading.Barrier(8)

        def _worker(idx: int):
            try:
                barrier.wait()
                out = prealloc_outs[idx]
                fresh_rt.dequant_u8(
                    self.dev.index, words.data_ptr(), out.data_ptr(),
                    32, 128, CODE_SPECS["t4"].code_id, 256,
                )
                torch.cuda.synchronize(self.dev)
            except Exception as exc:
                with err_lock:
                    errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        for out in prealloc_outs:
            self.assertTrue(torch.equal(out, ref))


class CtypesReferenceCorrectnessTests(unittest.TestCase):
    """Platform-independent (Windows + Linux) numerical correctness tests for _CtypesRuntime."""

    @classmethod
    def setUpClass(cls):
        if not (torch.cuda.is_available() and torch.cuda.get_device_capability(0) >= (8, 0)):
            raise unittest.SkipTest("Requires SM80+ CUDA GPU")
        cls.dev = torch.device("cuda:0")
        arch = cuda_rt._device_arch(cls.dev)
        cls.ctypes_rt = cuda_rt._CtypesRuntime(cuda_rt.build_cubin("fitq_kernels.cu", arch=arch).read_bytes())
        cls.ctypes_enc_rt = cuda_rt._CtypesRuntime(cuda_rt.build_cubin("fitq_encoder.cu", arch=arch).read_bytes())

    def test_ctypes_dequant_and_gemm_match_python_spec_and_torch_ref_all_7_codes(self):
        for ci, code in enumerate(_ALL_CODES):
            spec = CODE_SPECS[code]
            n, k, m = 64, 128, 32
            with self.subTest(code=code):
                g = torch.Generator(device=self.dev).manual_seed(1100 + ci)
                words = torch.randint(
                    -2**31, 2**31 - 1, (n // 16, (k // 16) * spec.W),
                    dtype=torch.int32, device=self.dev, generator=g,
                )
                # Reference uint8 decode from pure Python spec
                w_np = words.cpu().numpy().view("uint32")
                tiles = decode_tiles(spec, w_np.reshape(-1, spec.W))
                ref_u8 = torch.from_numpy(
                    tiles.reshape(n // 16, k // 16, 16, 16).transpose(0, 2, 1, 3).reshape(n, k)
                ).to(self.dev)

                u8_ct = _run_with_runtime(self.ctypes_rt, lambda: cuda_rt.dequant_u8(code, words, n, k))
                self.assertTrue(torch.equal(u8_ct, ref_u8))

                # Reference GEMM against FP32 matmul
                x = torch.randn((m, k), device=self.dev, dtype=torch.bfloat16, generator=g)
                eff_scale = torch.rand(n, device=self.dev, dtype=torch.float32, generator=g) * 0.05 + 0.01
                bias = torch.randn(n, device=self.dev, dtype=torch.bfloat16, generator=g) * 0.1
                residual = torch.randn((m, n), device=self.dev, dtype=torch.bfloat16, generator=g)

                a, x_scale, sum_a = _run_with_runtime(self.ctypes_rt, lambda: cuda_rt.fwht_quant_i8(x, None, 1, 0))
                y_ct = _run_with_runtime(
                    self.ctypes_rt,
                    lambda: cuda_rt.gemm_sm86(
                        code, a, words, x_scale, sum_a, eff_scale,
                        bias=bias, residual=residual, res_scale=0.5, out_dtype=torch.bfloat16,
                    ),
                )
                w_ref = (ref_u8.float() - spec.centre) * eff_scale[:, None]
                lin_ref = (a.float() * x_scale[:, None]) @ w_ref.T + bias.float()
                ref = (residual.float() + 0.5 * lin_ref).to(torch.bfloat16)
                torch.testing.assert_close(y_ct.float(), ref.float(), atol=5e-2, rtol=2e-2)

    def test_ctypes_encoder_roundtrip_and_cuda_graph_capture_replay(self):
        def _patched(device, *, source_name="fitq_kernels.cu", probe_symbol="fitq_dequant_tiles_s8"):
            return self.ctypes_enc_rt if source_name == "fitq_encoder.cu" else self.ctypes_rt

        ops.clear_caches()
        g_rng = torch.Generator(device=self.dev).manual_seed(1234)
        w = torch.randn((64, 128), device=self.dev, dtype=torch.bfloat16, generator=g_rng) * 0.1
        with mock.patch.object(cuda_rt, "_load_verified_runtime", side_effect=_patched):
            q = encoder.quantize_matrix(w, "t4", rot_in=64, beam=16, seed=7)
            self.assertGreater(q.sqnr_db, 18.0)

            # Warmed CUDA Graph capture + replay strictly under _CtypesRuntime (no CUTLASS)
            x_buf = torch.randn((16, 128), device=self.dev, dtype=torch.bfloat16, generator=g_rng)
            stream = torch.cuda.Stream(device=self.dev)
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(self.dev))
            stream.wait_event(ev)
            with (
                mock.patch.object(cuda_rt, "has_cutlass_int8", return_value=False),
                torch.cuda.stream(stream),
            ):
                y_warm = ops.fitq_linear(
                    x_buf, q.streams, q.s_row, q.code, q.unit, q.rot_in, q.rot_out,
                    q.sign_in, q.sign_out, sign_in_key=b"ctypes_cg",
                )
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    y_cap = ops.fitq_linear(
                        x_buf, q.streams, q.s_row, q.code, q.unit, q.rot_in, q.rot_out,
                        q.sign_in, q.sign_out, sign_in_key=b"ctypes_cg",
                    )
            stream.synchronize()
            x_new = torch.randn((16, 128), device=self.dev, dtype=torch.bfloat16, generator=g_rng) * 2.0
            x_buf.copy_(x_new)
            graph.replay()
            torch.cuda.synchronize(self.dev)
            with mock.patch.object(cuda_rt, "has_cutlass_int8", return_value=False):
                y_ref = ops.fitq_linear(
                    x_new, q.streams, q.s_row, q.code, q.unit, q.rot_in, q.rot_out,
                    q.sign_in, q.sign_out, sign_in_key=None,
                )
            torch.testing.assert_close(y_cap, y_ref, atol=1e-2, rtol=1e-2)
            self.assertGreater((y_cap - y_warm).abs().max().item(), 1e-2)


class CtypesKernelParamsAbiTests(unittest.TestCase):
    """CPU-only mocked cuLaunchKernel ABI test dereferencing every kernelParams slot."""

    def _make_capturing_runtime(self):
        captured: list[dict] = []
        func_names: dict[int, str] = {}
        next_fn = [0x9000]

        fake_lib = mock.MagicMock()
        fake_lib.cuCtxGetCurrent.side_effect = lambda p: (setattr(p._obj, "value", 0x1234), 0)[1]
        fake_lib.cuCtxGetDevice.side_effect = lambda p: (setattr(p._obj, "value", 0), 0)[1]
        fake_lib.cuModuleLoadDataEx.side_effect = lambda p, *_: (setattr(p._obj, "value", 0x5678), 0)[1]

        def _get_fn(fn_p, _mod, name_b):
            handle = next_fn[0]
            next_fn[0] += 16
            fn_p._obj.value = handle
            func_names[handle] = name_b.decode("utf-8")
            return 0

        fake_lib.cuModuleGetFunction.side_effect = _get_fn
        fake_lib.cuFuncSetAttribute.return_value = 0

        def _launch(fn, gx, gy, gz, bx, by, bz, smem, stream, params, extra):
            captured.append({
                "name": func_names[fn.value],
                "grid": (gx, gy, gz),
                "block": (bx, by, bz),
                "shared": smem,
                "stream": stream.value,
                "params": params,
                "extra": extra,
            })
            return 0

        fake_lib.cuLaunchKernel.side_effect = _launch
        drv = cuda_rt._CtypesDriver(lib=fake_lib)
        rt = cuda_rt._CtypesRuntime(b"\x7fELF", driver=drv)
        return rt, captured

    @staticmethod
    def _read_params(params_arr, fmt_types: list[type]):
        out = []
        for idx, ctype in enumerate(fmt_types):
            addr = params_arr[idx]
            out.append(ctype.from_address(addr).value)
        return out

    def test_kernel_params_abi_64bit_ptrs_int64_strides_neg_floats_and_nulls(self):
        # Exercises >4 GiB pointers (64-bit), int64 strides (>2 GiB), negative floats, and NULL optional ptrs.
        hi_ptr = 0x1_2345_6780  # > 4 GiB, 16-byte aligned
        big_stride = 1 << 33    # > 32-bit signed max, multiple of 8

        fake_stream = mock.MagicMock()
        fake_stream.cuda_stream = 0xDEAD_BEEF
        with (
            mock.patch.object(torch.cuda, "device", return_value=mock.MagicMock()),
            mock.patch.object(torch.cuda, "current_stream", return_value=fake_stream),
        ):
            # 1) bf16_rank1_epilogue v8 (including NULL bias & >4 GiB ptrs & >32-bit int64 stride & neg float)
            rt, cap = self._make_capturing_runtime()
            seen = []

            orig_launch = rt._api().cuLaunchKernel.side_effect

            def _capture_v8(fn, gx, gy, gz, bx, by, bz, smem, stream, params, extra):
                rc = orig_launch(fn, gx, gy, gz, bx, by, bz, smem, stream, params, extra)
                seen.append(self._read_params(params, [
                    ct.c_uint64, ct.c_uint64, ct.c_uint64, ct.c_uint64,
                    ct.c_uint64, ct.c_uint64, ct.c_uint64,
                    ct.c_int32, ct.c_int32, ct.c_int32, ct.c_int64,
                    ct.c_float, ct.c_float, ct.c_uint64, ct.c_int32,
                ]))
                return rc

            rt._api().cuLaunchKernel.side_effect = _capture_v8
            rt.bf16_rank1_epilogue(
                0, hi_ptr, hi_ptr + 16, hi_ptr + 32, hi_ptr + 48, 0, hi_ptr + 64, hi_ptr + 80,
                16, 128, 64, 8, big_stride, -0.5, -1.25, 0, 0,
            )
            self.assertEqual(cap[-1]["name"], "fitq_bf16_rank1_epilogue_v8")
            self.assertEqual(cap[-1]["stream"], 0xDEAD_BEEF)
            vals = seen[-1]
            self.assertEqual(vals[:7], [hi_ptr, hi_ptr + 16, hi_ptr + 32, hi_ptr + 48, 0, hi_ptr + 64, hi_ptr + 80])
            self.assertEqual(vals[7:11], [128, 64, 8, big_stride])
            self.assertAlmostEqual(vals[11], -0.5, places=6)
            self.assertAlmostEqual(vals[12], -1.25, places=6)
            self.assertEqual(vals[13:], [0, 0])

            # 2) int32_epilogue generic (18 args, int64 stride, float shifted_centre & res_scale)
            rt2, cap2 = self._make_capturing_runtime()
            seen2 = []
            orig2 = rt2._api().cuLaunchKernel.side_effect

            def _capture_i32(fn, gx, gy, gz, bx, by, bz, smem, stream, params, extra):
                rc = orig2(fn, gx, gy, gz, bx, by, bz, smem, stream, params, extra)
                seen2.append(self._read_params(params, [
                    ct.c_uint64, ct.c_uint64, ct.c_uint64, ct.c_uint64,
                    ct.c_uint64, ct.c_uint64, ct.c_uint64,
                    ct.c_int32, ct.c_int32, ct.c_int32, ct.c_int64,
                    ct.c_int32, ct.c_int32, ct.c_int32,
                    ct.c_float, ct.c_float, ct.c_uint64, ct.c_int32,
                ]))
                return rc

            rt2._api().cuLaunchKernel.side_effect = _capture_i32
            rt2.int32_epilogue(
                0, hi_ptr, hi_ptr + 16, hi_ptr + 32, hi_ptr + 48, 0, 0, hi_ptr + 64,
                8, 64, 30, 5, -big_stride, 0, 1, 2, -7.5, 0.25, hi_ptr + 96, 1,
            )
            self.assertEqual(cap2[-1]["name"], "fitq_int32_epilogue")
            v2 = seen2[-1]
            self.assertEqual(v2[10], -big_stride)
            self.assertEqual(v2[11:14], [0, 1, 2])
            self.assertAlmostEqual(v2[14], -7.5, places=6)
            self.assertAlmostEqual(v2[15], 0.25, places=6)
            self.assertEqual(v2[16:], [hi_ptr + 96, 1])

            # 3) dequant_s8 offset pointer arithmetic (>4 GiB base + n_start/16 * words_per_row * 4)
            rt3, cap3 = self._make_capturing_runtime()
            seen3 = []
            orig3 = rt3._api().cuLaunchKernel.side_effect

            def _capture_s8(fn, gx, gy, gz, bx, by, bz, smem, stream, params, extra):
                rc = orig3(fn, gx, gy, gz, bx, by, bz, smem, stream, params, extra)
                seen3.append(self._read_params(params, [ct.c_uint64, ct.c_uint64, ct.c_int32, ct.c_int32]))
                return rc

            rt3._api().cuLaunchKernel.side_effect = _capture_s8
            rt3.dequant_s8(0, hi_ptr, hi_ptr + 0x1000, 128, 4, 32, 48, 256)
            self.assertEqual(cap3[-1]["name"], "fitq_dequant_tiles_s8_c4")
            self.assertEqual(seen3[-1], [hi_ptr + (32 // 16) * 256 * 4, hi_ptr + 0x1000, 128, 4])

            # 4) launch_kernel generic packed bytes (ptr + neg float + int32)
            rt4, cap4 = self._make_capturing_runtime()
            seen4 = []
            orig4 = rt4._api().cuLaunchKernel.side_effect

            def _capture_lk(fn, gx, gy, gz, bx, by, bz, smem, stream, params, extra):
                rc = orig4(fn, gx, gy, gz, bx, by, bz, smem, stream, params, extra)
                seen4.append(self._read_params(params, [ct.c_uint64, ct.c_float, ct.c_int32]))
                return rc

            rt4._api().cuLaunchKernel.side_effect = _capture_lk
            rt4.launch_kernel(
                "fitq_encode_t4_32", 0, (4, 1, 1), (256, 1, 1), 0,
                [struct.pack("=Q", hi_ptr), struct.pack("=f", -3.25), struct.pack("=i", 64)],
            )
            self.assertEqual(cap4[-1]["name"], "fitq_encode_t4_32")
            self.assertEqual(seen4[-1][0], hi_ptr)
            self.assertAlmostEqual(seen4[-1][1], -3.25, places=6)
            self.assertEqual(seen4[-1][2], 64)


class NvrtcDirectCubinAndPtxJitTests(unittest.TestCase):
    """Test direct NVRTC CUBIN build (without ptxas) and PTX driver-JIT loading."""

    def test_direct_nvrtc_cubin_without_ptxas_and_ptx_driver_jit(self):
        if not (torch.cuda.is_available() and torch.cuda.get_device_capability(0) >= (8, 0)):
            self.skipTest("Requires SM80+ CUDA GPU")
        lib = cuda_rt._nvrtc()
        if not cuda_rt._nvrtc_supports_cubin(lib):
            self.skipTest("Loaded NVRTC does not export nvrtcGetCUBIN")

        dev = torch.device("cuda:0")
        arch = cuda_rt._device_arch(dev)

        with tempfile.TemporaryDirectory() as tmp:
            cuda_rt._cache.cache_clear()
            try:
                with (
                    mock.patch.dict(os.environ, {"FITQ_CACHE_DIR": tmp}),
                    mock.patch.object(cuda_rt, "_ptxas", side_effect=AssertionError("ptxas must not be called")),
                ):
                    cubin_path = cuda_rt.build_cubin("fitq_kernels.cu", arch=arch)
                    cubin_bytes = cubin_path.read_bytes()
                    self.assertTrue(cubin_bytes.startswith(b"\x7fELF"))

                    rt_cubin = cuda_rt._CtypesRuntime(cubin_bytes)
                    rt_cubin.init_device(dev.index, "fitq_dequant_tiles_u8")

                    ptx_path = cuda_rt.build_ptx("fitq_kernels.cu", arch=min(arch, 86))
                    ptx_bytes = ptx_path.read_bytes()
                    self.assertIn(b".version", ptx_bytes)
                    rt_ptx = cuda_rt._CtypesRuntime(ptx_bytes)
                    rt_ptx.init_device(dev.index, "fitq_dequant_tiles_u8")

                    words = torch.zeros((2, 4 * CODE_SPECS["t4"].W), dtype=torch.int32, device=dev)
                    out_cubin = _run_with_runtime(rt_cubin, lambda: cuda_rt.dequant_u8("t4", words, 32, 64))
                    out_ptx = _run_with_runtime(rt_ptx, lambda: cuda_rt.dequant_u8("t4", words, 32, 64))
                    self.assertTrue(torch.equal(out_cubin, out_ptx))
            finally:
                cuda_rt._cache.cache_clear()

    def test_build_cubin_falls_back_to_ptxas_when_nvrtc_cubin_fails(self):
        fake_nvrtc = _make_fake_nvrtc_dll(version=(12, 8))
        fake_nvrtc.nvrtcGetCUBINSize = mock.MagicMock()
        fake_nvrtc.nvrtcGetCUBIN = mock.MagicMock()

        with tempfile.TemporaryDirectory() as tmp:
            cuda_rt._cache.cache_clear()
            try:
                def _fake_build_cached(target, command, files=None):
                    target.write_bytes(b"\x7fELF_FROM_PTXAS")

                with (
                    mock.patch.dict(os.environ, {"FITQ_CACHE_DIR": tmp}),
                    mock.patch.object(cuda_rt, "_nvrtc", return_value=fake_nvrtc),
                    mock.patch.object(cuda_rt, "_nvrtc_cubin", side_effect=RuntimeError("sm_120 unsupported")),
                    mock.patch.object(cuda_rt, "_ptxas", return_value=(Path("/fake/ptxas"), "release 12.8")) as m_ptxas,
                    mock.patch.object(cuda_rt, "_nvrtc_ptx", return_value=b".version 8.5\n"),
                    mock.patch.object(cuda_rt, "_build_cached", side_effect=_fake_build_cached),
                ):
                    out = cuda_rt.build_cubin("fitq_kernels.cu", arch=120)
                    self.assertEqual(out.read_bytes(), b"\x7fELF_FROM_PTXAS")
                    m_ptxas.assert_called_once_with(12, 8)
            finally:
                cuda_rt._cache.cache_clear()


class WindowsDiscoveryAndResilienceTests(unittest.TestCase):
    """Tests for Windows DLL discovery/validation, context rebinding, OOM, single-flight, and fallbacks."""

    def test_windows_nvrtc_ranking_numeric_sort_quoted_paths_and_builtins_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            site = root / "site-packages"
            fake_torch_file = site / "torch" / "__init__.py"
            torch_lib = site / "torch" / "lib"
            conda_bin = root / "conda_env" / "Library" / "bin"
            cuda_path_bin = root / "cuda_path" / "bin"
            path_old = root / "path_old"
            for d in (fake_torch_file.parent, torch_lib, conda_bin, cuda_path_bin, path_old):
                d.mkdir(parents=True, exist_ok=True)
            fake_torch_file.write_text("", encoding="utf-8")

            # Quoted CUDA_PATH and quoted + relative PATH entries
            rel_path_dir = Path(os.path.relpath(path_old, Path.cwd()))
            env = {
                "CUDA_PATH": f' "{root / "cuda_path"}" ',
                "CUDA_HOME": "",
                "PATH": f'"{rel_path_dir}"{os.pathsep}   ',
            }

            # 1) Numeric sort: nvrtc64_130_0.dll MUST beat nvrtc64_90_0.dll (lexicographical would pick 90!)
            dll_90 = path_old / "nvrtc64_90_0.dll"
            dll_90.write_bytes(b"")
            (path_old / "nvrtc-builtins64_90.dll").write_bytes(b"")
            dll_130_conda = conda_bin / "nvrtc64_130_0.dll"
            dll_130_conda.write_bytes(b"")
            (conda_bin / "nvrtc-builtins64_130.dll").write_bytes(b"")

            with (
                mock.patch.object(torch, "__file__", str(fake_torch_file)),
                mock.patch.object(sys, "prefix", str(root / "conda_env")),
                mock.patch.object(cuda_rt, "_preferred_cuda_major", return_value=12),
                mock.patch.dict(os.environ, env, clear=False),
            ):
                cands = cuda_rt._windows_nvrtc_candidates()
                self.assertEqual(cands[0], dll_130_conda.resolve())
                self.assertEqual(cands[1], dll_90.resolve())

            # 2) Incomplete torch/lib DLL (missing builtins) ranked BELOW complete CUDA_PATH DLL
            dll_torch_incomplete = torch_lib / "nvrtc64_130_0.dll"
            dll_torch_incomplete.write_bytes(b"")
            dll_cuda_complete = cuda_path_bin / "nvrtc64_130_0.dll"
            dll_cuda_complete.write_bytes(b"")
            (cuda_path_bin / "nvrtc-builtins64_130.dll").write_bytes(b"")

            with (
                mock.patch.object(torch, "__file__", str(fake_torch_file)),
                mock.patch.object(sys, "prefix", str(root / "empty_prefix")),
                mock.patch.object(cuda_rt, "_preferred_cuda_major", return_value=13),
                mock.patch.dict(os.environ, env, clear=False),
            ):
                cands = cuda_rt._windows_nvrtc_candidates()
                self.assertEqual(cands[0], dll_cuda_complete.resolve())
                self.assertEqual(cands[1], dll_torch_incomplete.resolve())

            # 3) Even if torch/lib has a dummy builtins file whose compile probe FAILS,
            # _nvrtc() rejects torch/lib and succeeds with CUDA_PATH/bin!
            (torch_lib / "nvrtc-builtins64_130.dll").write_bytes(b"")
            bad_lib = _make_fake_nvrtc_dll(compile_rc=6, version=(13, 0))
            good_lib = _make_fake_nvrtc_dll(compile_rc=0, version=(13, 0))
            builtin_lib = mock.MagicMock()
            call_log: list[tuple[str, str]] = []
            sentinel_handles: list[object] = []

            def _fake_add_dir(p_str: str):
                call_log.append(("add_dll_directory", p_str))
                h = object()
                sentinel_handles.append(h)
                return h

            def _fake_cdll(p_str: str):
                call_log.append(("CDLL", p_str))
                if "nvrtc-builtins" in p_str:
                    return builtin_lib
                if str(torch_lib.resolve()) in p_str:
                    return bad_lib
                return good_lib

            saved_paths = set(cuda_rt._DLL_DIRECTORY_PATHS)
            saved_handles = list(cuda_rt._DLL_DIRECTORY_HANDLES)
            saved_builtins = list(cuda_rt._NVRTC_BUILTIN_HANDLES)
            cuda_rt.is_runtime_available.cache_clear()
            try:
                cuda_rt._DLL_DIRECTORY_PATHS.clear()
                with (
                    mock.patch.object(sys, "platform", "win32"),
                    mock.patch.object(torch, "__file__", str(fake_torch_file)),
                    mock.patch.object(sys, "prefix", str(root / "empty_prefix")),
                    mock.patch.object(cuda_rt, "_preferred_cuda_major", return_value=13),
                    mock.patch.dict(os.environ, env, clear=False),
                    mock.patch.object(os, "add_dll_directory", side_effect=_fake_add_dir, create=True),
                    mock.patch.object(cuda_rt.ct, "CDLL", side_effect=_fake_cdll),
                ):
                    loaded = cuda_rt._nvrtc()
                self.assertIs(loaded, good_lib)
                # torch/lib add_dll_directory happened before its CDLL, failed probe, then CUDA_PATH/bin succeeded!
                add_dirs = [p for op, p in call_log if op == "add_dll_directory"]
                self.assertEqual(add_dirs, [str(torch_lib.resolve()), str(cuda_path_bin.resolve())])
                for h in sentinel_handles:
                    self.assertIn(h, cuda_rt._DLL_DIRECTORY_HANDLES)
                self.assertIn(builtin_lib, cuda_rt._NVRTC_BUILTIN_HANDLES)
            finally:
                cuda_rt.is_runtime_available.cache_clear()
                cuda_rt._DLL_DIRECTORY_PATHS.clear()
                cuda_rt._DLL_DIRECTORY_PATHS.update(saved_paths)
                cuda_rt._DLL_DIRECTORY_HANDLES[:] = saved_handles
                cuda_rt._NVRTC_BUILTIN_HANDLES[:] = saved_builtins

    def test_windows_ptxas_exe_discovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cuda_bin = root / "cuda" / "bin"
            cuda_x64 = cuda_bin / "x64"
            cuda_x64.mkdir(parents=True)
            ptxas_exe = cuda_x64 / "ptxas.exe"
            ptxas_exe.write_bytes(b"")

            with (
                mock.patch.object(sys, "platform", "win32"),
                mock.patch.dict(os.environ, {"CUDA_PATH": f'"{root / "cuda"}"', "CUDA_HOME": ""}, clear=False),
                mock.patch("shutil.which", return_value=None),
            ):
                cands = cuda_rt._ptxas_candidates()
                self.assertIn(ptxas_exe, cands)

    def test_windows_windll_nvcuda_and_missing_symbols_raise_runtime_error(self):
        fake_driver_lib = mock.MagicMock()
        fake_nvrtc = _make_fake_nvrtc_dll(compile_rc=0, version=(13, 0))

        cuda_rt.is_runtime_available.cache_clear()
        try:
            with (
                mock.patch.object(sys, "platform", "win32"),
                mock.patch.object(cuda_rt.ct, "WinDLL", return_value=fake_driver_lib, create=True) as m_windll,
                mock.patch.object(cuda_rt, "_nvrtc", return_value=fake_nvrtc),
                mock.patch("shutil.which", return_value=None),
                mock.patch.object(cuda_rt, "_ptxas", side_effect=AssertionError("ptxas must not be called on Windows")),
            ):
                self.assertTrue(cuda_rt.is_toolchain_available())
                self.assertTrue(cuda_rt.is_runtime_available())
                self.assertIs(cuda_rt._extension(), cuda_rt._CTYPES_EXT)
                m_windll.assert_called_once_with("nvcuda.dll")

            # Missing symbol on driver or NVRTC converts AttributeError -> RuntimeError
            class _EmptyLib:
                pass

            with self.assertRaisesRegex(RuntimeError, "Missing CUDA driver symbol"):
                cuda_rt._CtypesDriver(lib=_EmptyLib())
            with self.assertRaisesRegex(RuntimeError, "Missing NVRTC symbol"):
                cuda_rt._bind_nvrtc_symbols(_EmptyLib())

            # _check_nvrtc tolerates None error string cleanly
            bad_err_lib = mock.MagicMock()
            bad_err_lib.nvrtcGetErrorString.return_value = None
            with self.assertRaisesRegex(RuntimeError, "unknown NVRTC error"):
                cuda_rt._check_nvrtc(bad_err_lib, 7)
        finally:
            cuda_rt.is_runtime_available.cache_clear()

    def test_resolve_null_to_valid_null_to_null_and_wrong_device_rebinding(self):
        # 1) NULL -> valid context after init + set_device + stream.query()
        state = {"ctx": 0, "dev": -1}
        fake_lib = mock.MagicMock()
        fake_lib.cuCtxGetCurrent.side_effect = lambda p: (setattr(p._obj, "value", state["ctx"]), 0)[1]
        fake_lib.cuCtxGetDevice.side_effect = lambda p: (
            (setattr(p._obj, "value", state["dev"]), 0)[1] if state["ctx"] else 201
        )
        fake_lib.cuModuleLoadDataEx.side_effect = lambda p, *_: (setattr(p._obj, "value", 0x5555), 0)[1]
        fake_lib.cuModuleGetFunction.side_effect = lambda p, *_: (setattr(p._obj, "value", 0x6666), 0)[1]
        drv = cuda_rt._CtypesDriver(lib=fake_lib)
        rt = cuda_rt._CtypesRuntime(b"\x7fELF", driver=drv)

        fake_stream = mock.MagicMock()

        def _bind_on_query():
            state["ctx"] = 0xAAAA
            state["dev"] = 0
            return True

        fake_stream.query.side_effect = _bind_on_query
        with (
            mock.patch.object(torch.cuda, "init") as m_init,
            mock.patch.object(torch.cuda, "set_device") as m_set_dev,
            mock.patch.object(torch.cuda, "current_stream", return_value=fake_stream),
        ):
            fn = rt._resolve(0, "fitq_dequant_tiles_u8", 0)
            self.assertEqual(fn.value, 0x6666)
            m_init.assert_called_once()
            m_set_dev.assert_called_once_with(0)
            fake_stream.query.assert_called_once()

        # 2) NULL -> NULL after rebind attempt MUST raise RuntimeError (never use ctx_key = 0!)
        state_null = {"ctx": 0, "dev": -1}
        fake_lib2 = mock.MagicMock()
        fake_lib2.cuCtxGetCurrent.side_effect = lambda p: (setattr(p._obj, "value", state_null["ctx"]), 0)[1]
        fake_lib2.cuCtxGetDevice.side_effect = lambda p: 201
        rt2 = cuda_rt._CtypesRuntime(b"\x7fELF", driver=cuda_rt._CtypesDriver(lib=fake_lib2))
        with (
            mock.patch.object(torch.cuda, "init"),
            mock.patch.object(torch.cuda, "set_device"),
            mock.patch.object(torch.cuda, "current_stream", return_value=mock.MagicMock()),
        ):
            with self.assertRaisesRegex(RuntimeError, "Failed to bind CUDA driver context"):
                rt2._resolve(0, "fitq_dequant_tiles_u8", 0)
        fake_lib2.cuModuleLoadDataEx.assert_not_called()

        # 3) Wrong-device context (ctx bound to device 1 when device 0 requested) -> rebinds to device 0!
        state_wrong = {"ctx": 0x1111, "dev": 1}
        fake_lib3 = mock.MagicMock()
        fake_lib3.cuCtxGetCurrent.side_effect = lambda p: (setattr(p._obj, "value", state_wrong["ctx"]), 0)[1]
        fake_lib3.cuCtxGetDevice.side_effect = lambda p: (setattr(p._obj, "value", state_wrong["dev"]), 0)[1]
        fake_lib3.cuModuleLoadDataEx.side_effect = lambda p, *_: (setattr(p._obj, "value", 0x7777), 0)[1]
        fake_lib3.cuModuleGetFunction.side_effect = lambda p, *_: (setattr(p._obj, "value", 0x8888), 0)[1]
        rt3 = cuda_rt._CtypesRuntime(b"\x7fELF", driver=cuda_rt._CtypesDriver(lib=fake_lib3))

        rebind_stream = mock.MagicMock()

        def _rebind_to_0():
            state_wrong["ctx"] = 0x2222
            state_wrong["dev"] = 0
            return True

        rebind_stream.query.side_effect = _rebind_to_0
        with (
            mock.patch.object(torch.cuda, "init"),
            mock.patch.object(torch.cuda, "set_device") as m_set_0,
            mock.patch.object(torch.cuda, "current_stream", return_value=rebind_stream),
        ):
            fn3 = rt3._resolve(0, "fitq_dequant_tiles_u8", 0)
            self.assertEqual(fn3.value, 0x8888)
            m_set_0.assert_called_once_with(0)
            self.assertIn(0x2222, rt3._contexts)
            self.assertNotIn(0x1111, rt3._contexts)

    def test_transient_oom_in_load_verified_runtime_does_not_poison_cache(self):
        attempts = {"count": 0}

        class _FlakyOomRuntime:
            def __init__(self, image):
                self.image = image

            def init_device(self, idx, sym):
                attempts["count"] += 1
                if attempts["count"] == 1:
                    raise cuda_rt.CtypesCudaOomError("cuModuleLoadDataEx failed (2): out of memory")

        class _FlakyExt:
            Runtime = _FlakyOomRuntime
            CudaOomError = cuda_rt.CtypesCudaOomError

        cuda_rt.is_runtime_available.cache_clear()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                fake_cubin = Path(tmp) / "k.cubin"
                fake_cubin.write_bytes(b"\x7fELF")
                with (
                    mock.patch.object(cuda_rt, "_toolchain_available", return_value=True),
                    mock.patch.object(torch.cuda, "get_device_capability", return_value=(8, 6)),
                    mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
                    mock.patch.object(torch.cuda, "device", return_value=mock.MagicMock()),
                    mock.patch.object(cuda_rt, "_extension", return_value=_FlakyExt()),
                    mock.patch.object(cuda_rt, "build_cubin", return_value=fake_cubin) as m_cubin,
                    mock.patch.object(cuda_rt, "build_ptx", side_effect=AssertionError("must not fall back on OOM")),
                ):
                    # First attempt hits transient OOM -> returns False, does NOT try sm_80 or PTX, does NOT poison cache
                    self.assertFalse(cuda_rt.is_inference_runtime_available(torch.device("cuda:0")))
                    self.assertEqual(m_cubin.call_count, 1)
                    self.assertNotIn((0, "fitq_kernels.cu"), cuda_rt._DEVICE_RUNTIME_STATUS)

                    # Second attempt after VRAM frees up succeeds!
                    self.assertTrue(cuda_rt.is_inference_runtime_available(torch.device("cuda:0")))
                    self.assertEqual(attempts["count"], 2)
        finally:
            cuda_rt.is_runtime_available.cache_clear()

    def test_single_flight_load_verified_runtime_8_threads(self):
        build_calls = {"count": 0}
        init_calls = {"count": 0}

        class _SlowRuntime:
            def __init__(self, image):
                self.image = image

            def init_device(self, idx, sym):
                time.sleep(0.05)
                init_calls["count"] += 1

        class _SlowExt:
            Runtime = _SlowRuntime
            CudaOomError = cuda_rt.CtypesCudaOomError

        cuda_rt.is_runtime_available.cache_clear()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                fake_cubin = Path(tmp) / "k.cubin"
                fake_cubin.write_bytes(b"\x7fELF")

                def _slow_build(*_args, **_kwargs):
                    build_calls["count"] += 1
                    time.sleep(0.05)
                    return fake_cubin

                results: list[object] = []
                res_lock = threading.Lock()
                barrier = threading.Barrier(8)

                with (
                    mock.patch.object(torch.cuda, "get_device_capability", return_value=(8, 6)),
                    mock.patch.object(cuda_rt, "_extension", return_value=_SlowExt()),
                    mock.patch.object(cuda_rt, "build_cubin", side_effect=_slow_build),
                ):
                    def _worker():
                        barrier.wait()
                        rt = cuda_rt._load_verified_runtime(torch.device("cuda:0"))
                        with res_lock:
                            results.append(rt)

                    threads = [threading.Thread(target=_worker) for _ in range(8)]
                    for t in threads:
                        t.start()
                    for t in threads:
                        t.join()

                self.assertEqual(len(results), 8)
                self.assertEqual(build_calls["count"], 1)
                self.assertEqual(init_calls["count"], 1)
                self.assertTrue(all(r is results[0] for r in results))
        finally:
            cuda_rt.is_runtime_available.cache_clear()

    def test_oom_error_types_hot_path_cached_and_failed_cpp_ext_never_retries(self):
        # 1) Repeated oom_error_types() invokes _cpp_toolchain_available filesystem probe at most once.
        cuda_rt.is_runtime_available.cache_clear()
        try:
            with (
                mock.patch.object(sys, "platform", "linux"),
                mock.patch.dict(os.environ, {"FITQ_USE_CTYPES": ""}, clear=False),
                mock.patch("shutil.which", return_value=None) as m_which,
            ):
                for _ in range(20):
                    types = cuda_rt.oom_error_types()
                    self.assertIn(cuda_rt.CtypesCudaOomError, types)
                    self.assertIn(torch.OutOfMemoryError, types)
                self.assertEqual(m_which.call_count, 1)

            # 2) CalledProcessError / ImportError from _cpp_extension sets _CPP_EXT_FAILED and never retries g++.
            for exc_obj in (
                subprocess.CalledProcessError(1, ["g++"]),
                ImportError("libstdc++ version mismatch"),
            ):
                with self.subTest(exc=type(exc_obj).__name__):
                    cuda_rt.is_runtime_available.cache_clear()
                    with (
                        mock.patch.object(sys, "platform", "linux"),
                        mock.patch.dict(os.environ, {"FITQ_USE_CTYPES": ""}, clear=False),
                        mock.patch.object(cuda_rt, "_cpp_toolchain_available", return_value=True),
                        mock.patch.object(cuda_rt, "_cpp_extension", side_effect=exc_obj) as m_cpp,
                        mock.patch.object(cuda_rt, "_get_ctypes_driver", return_value=mock.MagicMock()),
                    ):
                        self.assertIs(cuda_rt._extension(), cuda_rt._CTYPES_EXT)
                        self.assertTrue(cuda_rt._CPP_EXT_FAILED)
                        self.assertTrue(cuda_rt._use_ctypes_backend())
                        # Subsequent calls must NOT retry _cpp_extension()!
                        self.assertIs(cuda_rt._extension(), cuda_rt._CTYPES_EXT)
                        self.assertIs(cuda_rt._extension(), cuda_rt._CTYPES_EXT)
                        self.assertEqual(m_cpp.call_count, 1)
        finally:
            cuda_rt.is_runtime_available.cache_clear()

    def test_stock_comfy_kitchen_type_error_falls_back_to_int_mm(self):
        if not torch.cuda.is_available():
            self.skipTest("Requires CUDA device")
        dev = torch.device("cuda:0")
        a = torch.zeros((16, 32), dtype=torch.int8, device=dev)
        b = torch.zeros((32, 32), dtype=torch.int8, device=dev)
        xs = torch.ones(16, dtype=torch.float32, device=dev)
        cr = torch.zeros(16, dtype=torch.float32, device=dev)
        ws = torch.ones(32, dtype=torch.float32, device=dev)
        out = torch.zeros((16, 32), dtype=torch.bfloat16, device=dev)

        class _BadSigCK:
            def cutlass_int8_dequant(self, *args):
                raise TypeError("incompatible function arguments")

            def cutlass_int8_dequant_rank1(self, *args):
                raise TypeError("incompatible function arguments")

        cuda_rt._CUTLASS_UNSUPPORTED.clear()
        try:
            with mock.patch.object(cuda_rt, "_cutlass_c", return_value=_BadSigCK()):
                self.assertFalse(cuda_rt.cutlass_int8_dequant(a, b, xs, ws, out))
                self.assertIn((0, "cutlass_int8_dequant"), cuda_rt._CUTLASS_UNSUPPORTED)
                self.assertFalse(cuda_rt.cutlass_int8_dequant_rank1(a, b, xs, cr, ws, out))
                self.assertIn((0, "cutlass_int8_dequant_rank1"), cuda_rt._CUTLASS_UNSUPPORTED)
        finally:
            cuda_rt._CUTLASS_UNSUPPORTED.clear()

    def test_ctypes_cuda_oom_error_and_oom_error_types(self):
        fake_lib = mock.MagicMock()

        def _err_str(code, ptr):
            ptr._obj.value = b"out of memory" if code == 2 else b"invalid value"
            return 0

        fake_lib.cuGetErrorString.side_effect = _err_str
        drv = cuda_rt._CtypesDriver(lib=fake_lib)

        drv.check(0, "cuLaunchKernel")
        with self.assertRaises(cuda_rt.CtypesCudaOomError) as ctx:
            drv.check(2, "cuLaunchKernel")
        self.assertIsInstance(ctx.exception, RuntimeError)
        self.assertIn("out of memory", str(ctx.exception))

        with self.assertRaises(RuntimeError) as ctx2:
            drv.check(1, "cuLaunchKernel")
        self.assertNotIsInstance(ctx2.exception, cuda_rt.CtypesCudaOomError)

        self.assertIn(cuda_rt.CtypesCudaOomError, cuda_rt.oom_error_types())
        self.assertIn(torch.OutOfMemoryError, cuda_rt.oom_error_types())

    def test_ctypes_runtime_shared_mem_opt_in_and_gemm_carveout(self):
        fake_lib = mock.MagicMock()
        fake_lib.cuCtxGetCurrent.side_effect = lambda p: (setattr(p._obj, "value", 0x1234), 0)[1]
        fake_lib.cuCtxGetDevice.side_effect = lambda p: (setattr(p._obj, "value", 0), 0)[1]
        fake_lib.cuModuleLoadDataEx.side_effect = lambda p, *_: (setattr(p._obj, "value", 0x5678), 0)[1]
        fake_lib.cuModuleGetFunction.side_effect = lambda p, *_: (setattr(p._obj, "value", 0x9ABC), 0)[1]
        fake_lib.cuFuncSetAttribute.return_value = 0
        fake_lib.cuLaunchKernel.return_value = 0

        drv = cuda_rt._CtypesDriver(lib=fake_lib)
        rt = cuda_rt._CtypesRuntime(b"\x7fELF", driver=drv)

        fake_stream = mock.MagicMock()
        fake_stream.cuda_stream = 0xCAFE
        with (
            mock.patch.object(torch.cuda, "device", return_value=mock.MagicMock()),
            mock.patch.object(torch.cuda, "current_stream", return_value=fake_stream),
        ):
            rt.gemm_sm86(
                "fitq_gemm_sm86_t6", 0,
                0x100, 0x200, 0x300, 0x400, 0x500, 0, 0, 0x600,
                256, 256, 128, 2, 0, 0, 1.0, 0, 0,
            )
            rt.gemm_sm86(
                "fitq_gemm_sm86_t6", 0,
                0x100, 0x200, 0x300, 0x400, 0x500, 0, 0, 0x600,
                256, 256, 128, 2, 0, 0, 1.0, 0, 0,
            )

        attr_calls = [tuple(c.args[1:]) for c in fake_lib.cuFuncSetAttribute.call_args_list]
        self.assertEqual(
            attr_calls,
            [
                (cuda_rt._CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100),
                (cuda_rt._CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 61440),
            ],
        )
        self.assertEqual(fake_lib.cuLaunchKernel.call_count, 2)
        self.assertEqual(fake_lib.cuLaunchKernel.call_args_list[0].args[8].value, 0xCAFE)


if __name__ == "__main__":
    unittest.main()
