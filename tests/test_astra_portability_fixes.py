"""Branch-forcing regression tests for GPT-6.3-Astra Round-1 & Round-2 fixes (B1-B4, M1-M16, m1-m10)."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from fitq_comfy import cuda_rt, encoder, ops
from fitq_comfy.quantizer import calibrate, dit_profiles, ldlq
from fitq_comfy.spec import CODE_SPECS

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"


def _ensure_comfy_importable(test_case: unittest.TestCase) -> None:
    if importlib.util.find_spec("comfy") is None:
        checkout = Path(__file__).resolve().parents[2] / "ComfyUI"
        if not (checkout / "comfy" / "ops.py").exists():
            test_case.skipTest("Requires a ComfyUI installation")
        sys.path.insert(0, str(checkout))
    if importlib.util.find_spec("comfy_kitchen") is None:
        test_case.skipTest("Requires comfy_kitchen")
    if not torch.cuda.is_available():
        from comfy.cli_args import args
        args.cpu = True


def _make_dummy_fitq_sd(n: int, k: int, code: str = "t4", *, rot_in: int = 1, rot_out: int = 1,
                        extra: dict | None = None) -> dict:
    spec = CODE_SPECS[code]
    sd = {
        "weight": torch.zeros((n // 16, k // 16 * spec.W), dtype=torch.int32),
        "weight_scale": torch.full((n,), 0.5, dtype=torch.float16),
        "comfy_quant": torch.tensor(
            list(json.dumps({
                "format": "fitq", "code": code, "unit": 0.12,
                "rot_in": rot_in, "rot_out": rot_out,
            }).encode("utf-8")),
            dtype=torch.uint8,
        ),
    }
    if rot_in > 1:
        sd["weight_sign_in"] = torch.zeros(((k + 31) // 32,), dtype=torch.int32)
    if rot_out > 1:
        sd["weight_sign_out"] = torch.zeros(((n + 31) // 32,), dtype=torch.int32)
    if extra:
        sd.update(extra)
    return sd


class AstraRound2RegressionTests(unittest.TestCase):
    def test_b1_lora_inplace_patch_and_real_model_patcher_unpatch_restores_fitq(self):
        """B1: Packed FITQ -> dense LoRA (inplace_update=True) -> copy_to_param/unpatch restores packed FITQ."""
        _ensure_comfy_importable(self)
        from comfy import model_patcher, ops as comfy_ops, quant_ops, utils as comfy_utils
        from fitq_comfy import comfy_bridge

        comfy_bridge.install_comfy_fitq()

        class _ToyNet(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = comfy_ops.mixed_precision_ops({"proj.": {"format": "fitq"}}).Linear(
                    64, 32, bias=False, dtype=torch.bfloat16
                )
                self.plain = torch.nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)

        net = _ToyNet()
        net.proj.load_state_dict(_make_dummy_fitq_sd(32, 64), strict=True)
        orig_qdata = net.proj.weight._qdata.clone()
        self.assertIsInstance(net.proj.weight, quant_ops.QuantizedTensor)

        # 1) Direct copy_to_param dense <-> packed transitions (used by ModelPatcher.unpatch_model & hooks)
        backup_qt = net.proj.weight.detach().clone()
        dense_w = torch.full((32, 64), 0.25, dtype=torch.bfloat16)
        net.proj.set_weight(dense_w, inplace_update=True)
        self.assertNotIsInstance(net.proj.weight, quant_ops.QuantizedTensor)

        # Restoring packed QuantizedTensor into a currently dense parameter must NOT crash!
        comfy_utils.copy_to_param(net, "proj.weight", backup_qt)
        self.assertIsInstance(net.proj.weight, quant_ops.QuantizedTensor)
        self.assertTrue(torch.equal(net.proj.weight._qdata, orig_qdata))

        # Restoring non-FITQ dense tensor still copies in-place preserving parameter identity
        plain_param = net.plain.weight
        comfy_utils.copy_to_param(net, "plain.weight", torch.zeros_like(plain_param))
        self.assertIs(net.plain.weight, plain_param)
        self.assertTrue(torch.equal(net.plain.weight, torch.zeros_like(plain_param)))

        # 2) Real ModelPatcher lifecycle: add_patches -> patch_model -> unpatch_model -> re-patch -> unpatch
        mp = model_patcher.ModelPatcher(net, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
        diff = torch.full((32, 64), 0.125, dtype=torch.float32)
        mp.add_patches({"proj.weight": ("diff", (diff,))}, strength_patch=1.0)
        for _ in range(2):
            mp.patch_model(device_to=torch.device("cpu"), load_weights=True)
            self.assertNotIsInstance(net.proj.weight, quant_ops.QuantizedTensor)
            mp.unpatch_model(device_to=torch.device("cpu"), unpatch_weights=True)
            self.assertIsInstance(net.proj.weight, quant_ops.QuantizedTensor)
            self.assertTrue(torch.equal(net.proj.weight._qdata, orig_qdata))

    def test_b2_sm90_sm120_never_fallback_to_sm8x_cubin_and_verify_init_device(self):
        """B2 + M8: SM90/SM120 never select SM8x cubin; PTX fallback + init_device verification enforced."""
        self.assertEqual(cuda_rt._compatible_cubin_arches(120), [120])
        self.assertEqual(cuda_rt._compatible_cubin_arches(90), [90])
        self.assertEqual(cuda_rt._compatible_cubin_arches(89), [89, 86, 80])
        self.assertEqual(cuda_rt._compatible_cubin_arches(86), [86, 80])
        self.assertIn(80, cuda_rt._ptx_fallback_arches(120))
        self.assertIn(86, cuda_rt._ptx_fallback_arches(120))

        # Mock SM120 where cubin build fails -> must try PTX driver JIT and call init_device()!
        calls = []

        class _FakeRuntime:
            def __init__(self, image):
                self.image = image
            def init_device(self, idx, sym):
                calls.append(("init", idx, sym, self.image))

        class _FakeExt:
            Runtime = _FakeRuntime

        cuda_rt.is_runtime_available.cache_clear()
        try:
            with (
                mock.patch.object(cuda_rt, "_toolchain_available", return_value=True),
                mock.patch.object(torch.cuda, "get_device_capability", return_value=(12, 0)),
                mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
                mock.patch.object(torch.cuda, "device", return_value=mock.MagicMock()),
                mock.patch.object(cuda_rt, "_extension", return_value=_FakeExt()),
                mock.patch.object(cuda_rt, "build_cubin", side_effect=RuntimeError("sm_120 unsupported by ptxas")) as m_cubin,
                mock.patch.object(cuda_rt, "build_ptx") as m_ptx,
            ):
                with tempfile.TemporaryDirectory() as td:
                    fake_ptx = Path(td) / "k.ptx"
                    fake_ptx.write_bytes(b".version 8.5\n.target sm_86\n")
                    m_ptx.return_value = fake_ptx
                    ok = cuda_rt.is_inference_runtime_available(torch.device("cuda:0"))
                self.assertTrue(ok)
                # Cubin was attempted ONLY for 120, NEVER for 89/86/80!
                self.assertEqual([c.kwargs["arch"] for c in m_cubin.call_args_list], [120])
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0][:3], ("init", 0, "fitq_dequant_tiles_s8"))

            # SM75 must be rejected directly by is_inference_runtime_available
            cuda_rt.is_runtime_available.cache_clear()
            with (
                mock.patch.object(cuda_rt, "_toolchain_available", return_value=True),
                mock.patch.object(torch.cuda, "get_device_capability", return_value=(7, 5)),
            ):
                self.assertFalse(cuda_rt.is_inference_runtime_available(torch.device("cuda:0")))
        finally:
            cuda_rt.is_runtime_available.cache_clear()

    def test_b3_sharded_writer_preserves_unrelated_files_and_rejects_symlinks(self):
        """B3: _ShardedWriter preserves unrelated sentinel files, prunes only managed shards, rejects symlinks."""
        if str(_SCRIPTS_DIR) not in sys.path:
            sys.path.insert(0, str(_SCRIPTS_DIR))
        import quantize_minimax_h3 as qh3

        with tempfile.TemporaryDirectory() as td:
            src_dir = Path(td) / "src"
            src_dir.mkdir()
            sf = src_dir / "model.safetensors"
            save_file({"norm.weight": torch.ones(16, dtype=torch.bfloat16)}, str(sf))

            # Symlink destination must be rejected
            real_target = Path(td) / "real_target"
            real_target.mkdir()
            sym_dst = Path(td) / "sym_dst"
            sym_dst.symlink_to(real_target)
            with self.assertRaises(ValueError):
                qh3._validate_non_overlapping_paths(sf, [sf], sym_dst, sharded=True)

            # Existing destination with unrelated sentinel files + obsolete shard
            out_dir = Path(td) / "out_sharded"
            out_dir.mkdir()
            sentinel_file = out_dir / "README_user_notes.txt"
            sentinel_file.write_text("DO NOT DELETE", encoding="utf-8")
            sentinel_sub = out_dir / "tokenizer"
            sentinel_sub.mkdir()
            (sentinel_sub / "vocab.json").write_text("{}", encoding="utf-8")
            obsolete = out_dir / "model-00099-of-00099.safetensors"
            obsolete.write_bytes(b"stale")

            w = qh3._ShardedWriter(out_dir, max_shard_bytes=1024 * 1024, metadata={"test": "1"})
            w.write("norm.weight", torch.ones(16, dtype=torch.bfloat16))
            w.finish()

            self.assertFalse(obsolete.exists())
            self.assertTrue((out_dir / "model.safetensors").is_file())
            self.assertTrue(sentinel_file.is_file())
            self.assertEqual(sentinel_file.read_text(encoding="utf-8"), "DO NOT DELETE")
            self.assertTrue((sentinel_sub / "vocab.json").is_file())

    def test_b4_benchmark_cond_cache_rejects_arbitrary_pickle_under_weights_only(self):
        """B4: _load_cond_cache_safe uses weights_only=True and rejects custom pickle payloads."""
        if str(_SCRIPTS_DIR) not in sys.path:
            sys.path.insert(0, str(_SCRIPTS_DIR))
        import benchmark_minimax_h3_compare as bmc

        with tempfile.TemporaryDirectory() as td:
            bad_pt = Path(td) / "evil.pt"
            # Serialize a non-primitive object that weights_only=True must reject
            torch.save({"prompt": "p", "positive": [object()], "negative": []}, bad_pt)
            self.assertIsNone(bmc._load_cond_cache_safe(bad_pt, "p"))

            good_pt = Path(td) / "good.pt"
            valid_obj = {
                "prompt": "hello",
                "positive": [[torch.ones(1, 4, 8), {"pooled_output": torch.zeros(1, 8)}]],
                "negative": [[torch.zeros(1, 4, 8), {}]],
            }
            torch.save(valid_obj, good_pt)
            loaded = bmc._load_cond_cache_safe(good_pt, "hello")
            self.assertIsNotNone(loaded)
            self.assertIsNone(bmc._load_cond_cache_safe(good_pt, "different prompt"))

    def test_m1_m2_hessian_fingerprint_payload_and_missing_file_validation(self):
        """M1 + M2: Fingerprint detects same-header different-weight files, nested transformer/, and missing .pt."""
        with tempfile.TemporaryDirectory() as td:
            # Two checkpoints with IDENTICAL tensor names, shapes, dtypes, and file sizes, differing ONLY in payload!
            # Make tensors large enough (> 128 KiB) that payload lies past the initial 64 KiB sample window.
            ckpt_a = Path(td) / "a.safetensors"
            ckpt_b = Path(td) / "b.safetensors"
            # Pad header with many dummy metadata entries or large payload past 64 KiB
            big_a = torch.zeros(65536, dtype=torch.float32)
            big_b = torch.zeros(65536, dtype=torch.float32)
            big_b[-1] = 42.0  # differs only at the tail of the payload!
            save_file({"w": big_a}, str(ckpt_a))
            save_file({"w": big_b}, str(ckpt_b))
            self.assertNotEqual(calibrate.fingerprint_checkpoint(ckpt_a), calibrate.fingerprint_checkpoint(ckpt_b))

            # Nested transformer/ directory discovery
            nested_root = Path(td) / "nested_repo"
            (nested_root / "transformer").mkdir(parents=True)
            save_file({"w": torch.ones(32)}, str(nested_root / "transformer" / "model.safetensors"))
            fp_nested = calibrate.fingerprint_checkpoint(nested_root)
            self.assertEqual(len(fp_nested), 24)

            # Missing .pt referenced by manifest must fail validate_hessian_dir
            hdir = Path(td) / "hess"
            fp_a = calibrate.fingerprint_checkpoint(ckpt_a)
            calibrate.save_hessian_dir(
                {"blocks.0.q": torch.eye(16), "blocks.0.k": torch.eye(16)},
                hdir,
                metadata={"fingerprint": fp_a, "architecture": "anima", "complete": True},
            )
            ok, _ = calibrate.validate_hessian_dir(hdir, expected_fingerprint=fp_a, expected_architecture="anima")
            self.assertTrue(ok)
            # Delete one .pt file -> must be caught!
            next(hdir.glob("*.pt")).unlink()
            ok_missing, reason = calibrate.validate_hessian_dir(hdir, expected_fingerprint=fp_a)
            self.assertFalse(ok_missing)
            self.assertIn("missing", reason)

            # Saving with a NEW fingerprint must prune stale manifest entries
            fp_b = calibrate.fingerprint_checkpoint(ckpt_b)
            calibrate.save_hessian_dir(
                {"blocks.1.v": torch.eye(16)},
                hdir,
                metadata={"fingerprint": fp_b, "architecture": "anima", "complete": True},
            )
            hd = calibrate.HessianDir(hdir)
            self.assertEqual(len(hd), 1)
            self.assertIn("blocks.1.v", hd)
            self.assertNotIn("blocks.0.q", hd)

    def test_m3_chunked_eager_output_rotation_16_row_tail_on_cpu(self):
        """M3: Pure-CPU chunked eager path with N=2064, K=1024, rot_out=16 handles 16-row tail sign padding."""
        n, k, rot_out = 2064, 1024, 16  # 8 MiB / (4*1024) = 2048 rows -> chunk 1 = 2048, tail = 16 rows!
        spec = CODE_SPECS["t4"]
        torch.manual_seed(11)
        streams = torch.zeros((n // 16, k // 16 * spec.W), dtype=torch.int32)
        s_row = torch.rand(n, dtype=torch.float16) * 0.1 + 0.05
        sign_out = torch.randint(-2**31, 2**31 - 1, ((n + 31) // 32,), dtype=torch.int32)
        # Ensure zero padding bits on last word for n=2064 (2064 % 32 == 16)
        sign_out[-1] = int(sign_out[-1].item()) & 0xFFFF
        x = torch.randn(2, k, dtype=torch.float32)
        bias = torch.randn(n, dtype=torch.float32)

        y_chunked = ops._eager_fitq_linear(
            x, streams, s_row, spec, 0.12, 1, rot_out, None, sign_out,
            bias, None, None, None, torch.float32,
        )
        w_full = ops.fitq_dequantize(
            streams, s_row, spec, 0.12, 1, rot_out, None, sign_out, torch.float32
        )
        y_ref = torch.nn.functional.linear(x, w_full, bias)
        torch.testing.assert_close(y_chunked, y_ref, atol=1e-4, rtol=1e-4)

    def test_m4_cuda_graph_cold_capture_rejects_eager_and_warm_capture_works(self):
        """M4: Cold CUDA graph capture refuses silent CPU eager fallback; warm capture replays fresh inputs."""
        if not (torch.cuda.is_available() and cuda_rt.is_runtime_available(torch.device("cuda:0"))):
            self.skipTest("Requires SM80+ CUDA runtime")
        dev = torch.device("cuda:0")
        ops.clear_caches()
        torch.manual_seed(0)
        w = torch.randn(64, 128, dtype=torch.bfloat16, device=dev) * 0.1
        q = encoder.quantize_matrix(w, "t4", rot_in=64, beam=16)
        x_buf = torch.randn(16, 128, dtype=torch.bfloat16, device=dev)

        # 1) Simulate cold capture where _can_use_cuda returns False -> must raise RuntimeError, not run CPU numpy
        with (
            mock.patch.object(ops, "_is_capturing", return_value=True),
            mock.patch.object(ops, "_can_use_cuda", return_value=False),
        ):
            with self.assertRaisesRegex(RuntimeError, "CUDA Graph capture"):
                ops.fitq_linear(x_buf, q.streams, q.s_row, q.code, q.unit, q.rot_in, q.rot_out, q.sign_in, q.sign_out)

        # 2) Real warmed CUDA graph capture with explicit producer->consumer event sync
        s = torch.cuda.Stream(device=dev)
        ev_ready = torch.cuda.Event()
        ev_ready.record(torch.cuda.current_stream(dev))
        s.wait_event(ev_ready)
        with torch.cuda.stream(s):
            y_warm = ops.fitq_linear(
                x_buf, q.streams, q.s_row, q.code, q.unit, q.rot_in, q.rot_out,
                q.sign_in, q.sign_out, sign_in_key=b"testkey",
            )
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                y_cap = ops.fitq_linear(
                    x_buf, q.streams, q.s_row, q.code, q.unit, q.rot_in, q.rot_out,
                    q.sign_in, q.sign_out, sign_in_key=b"testkey",
                )
        s.synchronize()
        x_new = torch.randn(16, 128, dtype=torch.bfloat16, device=dev) * 2.0
        x_buf.copy_(x_new)
        g.replay()
        torch.cuda.synchronize()
        y_ref = ops.fitq_linear(
            x_new, q.streams, q.s_row, q.code, q.unit, q.rot_in, q.rot_out,
            q.sign_in, q.sign_out, sign_in_key=None,
        )
        torch.testing.assert_close(y_cap, y_ref, atol=1e-2, rtol=1e-2)
        self.assertGreater((y_cap - y_warm).abs().max().item(), 1e-2)

    def test_m6_oom_retry_reduces_both_weight_and_acc_budgets_and_disables_async(self):
        """M6: _hybrid OOM retry actually lowers max_w_bytes, max_acc_bytes, and sets allow_async=False."""
        seen_calls = []

        def _fake_attempt(*args, **kwargs):
            seen_calls.append(kwargs)
            if len(seen_calls) == 1:
                raise torch.OutOfMemoryError("simulated OOM")
            return torch.zeros(4, 16)

        a = torch.zeros(4, 16, dtype=torch.int8)
        with (
            mock.patch.object(ops, "_hybrid_attempt", side_effect=_fake_attempt),
            mock.patch.object(torch.cuda, "empty_cache"),
        ):
            out = ops._hybrid(
                "t4", a, torch.zeros((1, 4), dtype=torch.int32),
                torch.ones(4), torch.zeros(4, dtype=torch.int32), torch.ones(16),
                bias=None, residual=None, res_scale=1.0, out_dtype=torch.bfloat16,
                sign_out=None, rot_out=1,
            )
        self.assertEqual(out.shape, (4, 16))
        self.assertEqual(len(seen_calls), 2)
        self.assertIsNotNone(seen_calls[1].get("max_w_bytes"))
        self.assertIsNotNone(seen_calls[1].get("max_acc_bytes"))
        self.assertFalse(seen_calls[1].get("allow_async"))

    def test_m10_cutlass_unsupported_runtime_error_caches_and_returns_false(self):
        """M10: Unsupported-arch CUTLASS RuntimeError returns False & caches; illegal access still raises."""
        if not torch.cuda.is_available():
            self.skipTest("Requires CUDA device for CUTLASS dispatch test")
        dev = torch.device("cuda:0")
        a = torch.zeros(16, 32, dtype=torch.int8, device=dev)
        b = torch.zeros(32, 32, dtype=torch.int8, device=dev)
        xs = torch.ones(16, dtype=torch.float32, device=dev)
        ws = torch.ones(32, dtype=torch.float32, device=dev)
        out = torch.zeros(16, 32, dtype=torch.bfloat16, device=dev)

        class _FakeCK:
            def __init__(self, exc):
                self.exc = exc
            def cutlass_int8_dequant(self, *args):
                raise self.exc

        cuda_rt._CUTLASS_UNSUPPORTED.clear()
        try:
            with mock.patch.object(cuda_rt, "_cutlass_c", return_value=_FakeCK(RuntimeError("no kernel image for sm_120"))):
                self.assertFalse(cuda_rt.cutlass_int8_dequant(a, b, xs, ws, out))
                self.assertIn((0, "cutlass_int8_dequant"), cuda_rt._CUTLASS_UNSUPPORTED)

            cuda_rt._CUTLASS_UNSUPPORTED.clear()
            with mock.patch.object(cuda_rt, "_cutlass_c", return_value=_FakeCK(RuntimeError("an illegal memory access was encountered"))):
                with self.assertRaisesRegex(RuntimeError, "illegal memory access"):
                    cuda_rt.cutlass_int8_dequant(a, b, xs, ws, out)
        finally:
            cuda_rt._CUTLASS_UNSUPPORTED.clear()

    def test_m11_scale_and_sign_mutation_invalidate_derived_layout_caches(self):
        """M11: Mutating params.scale or params.sign_in in-place invalidates derived eff_scale / sign_in_key."""
        _ensure_comfy_importable(self)
        from comfy import quant_ops
        from fitq_comfy import comfy_bridge
        from fitq_comfy.layout import FITQLayout

        comfy_bridge.install_comfy_fitq()
        spec = CODE_SPECS["t4"]
        n, k = 32, 64
        qdata = torch.zeros((n // 16, k // 16 * spec.W), dtype=torch.int32)
        scale = torch.ones(n, dtype=torch.float16)
        sign_in = torch.zeros((k // 32,), dtype=torch.int32)
        eff = scale.float() * 0.12
        params = FITQLayout.Params(
            scale, torch.float32, (n, k), "t4", 0.12, 64, 1, sign_in, None,
            eff, False, b"origkey", None, eff._version, scale._version, sign_in._version,
        )
        qt = quant_ops.QuantizedTensor(qdata, "FITQLayout", params)
        # Mutate scale and sign_in in place
        params.scale.mul_(2.0)
        params.sign_in.fill_(1)

        captured = {}
        def _spy_fitq_linear(*args, **kwargs):
            captured["eff_scale"] = kwargs.get("eff_scale")
            captured["sign_in_key"] = kwargs.get("sign_in_key")
            return torch.zeros(2, n)

        with mock.patch("fitq_comfy.layout.fitq_linear", side_effect=_spy_fitq_linear):
            FITQLayout.linear_input_act(qt, torch.zeros(2, k))
        self.assertIsNone(captured["eff_scale"])
        self.assertIsNone(captured["sign_in_key"])

    def test_m12_comfy_bridge_roundtrips_extra_params_and_validates_scales_and_signs(self):
        """M12 + m9: load_extra_params round-trips pre_quant_scale/input_scale and rejects bad scale/sign padding."""
        _ensure_comfy_importable(self)
        from comfy import ops as comfy_ops
        from fitq_comfy import comfy_bridge

        comfy_bridge.install_comfy_fitq()
        lin = comfy_ops.mixed_precision_ops({"l.": {"format": "fitq"}}).Linear(64, 32, bias=True, dtype=torch.bfloat16)
        pqs = torch.linspace(0.5, 1.5, 64, dtype=torch.bfloat16)
        sd = _make_dummy_fitq_sd(32, 64, extra={"bias": torch.zeros(32, dtype=torch.bfloat16), "pre_quant_scale": pqs})
        lin.load_state_dict(sd, strict=True)
        self.assertTrue(hasattr(lin, "pre_quant_scale"))
        torch.testing.assert_close(lin.pre_quant_scale, pqs)
        out_sd = lin.state_dict()
        self.assertIn("pre_quant_scale", out_sd)

        # Reject non-finite weight_scale
        lin_bad = comfy_ops.mixed_precision_ops({"l.": {"format": "fitq"}}).Linear(64, 32, bias=False, dtype=torch.bfloat16)
        sd_nan = _make_dummy_fitq_sd(32, 64)
        sd_nan["weight_scale"][0] = float("nan")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            lin_bad.load_state_dict(sd_nan, strict=True)

        # Reject nonzero sign padding bits (n=48 -> 48 % 32 == 16)
        lin_pad = comfy_ops.mixed_precision_ops({"l.": {"format": "fitq"}}).Linear(64, 48, bias=False, dtype=torch.bfloat16)
        sd_pad = _make_dummy_fitq_sd(48, 64, rot_out=16)
        sd_pad["weight_sign_out"][-1] = 0x00010000  # bit 16 set in padding region
        with self.assertRaisesRegex(ValueError, "nonzero padding bits"):
            lin_pad.load_state_dict(sd_pad, strict=True)

    def test_m13_minimax_converter_preserves_foreign_fitq_fp16_scales(self):
        """M13: quantize_minimax_h3 must preserve pre-existing FITQ FP16 weight_scale byte-for-byte."""
        if str(_SCRIPTS_DIR) not in sys.path:
            sys.path.insert(0, str(_SCRIPTS_DIR))
        import quantize_minimax_h3 as qh3

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "mixed.safetensors"
            dst = Path(td) / "out.safetensors"
            spec = CODE_SPECS["t4"]
            save_file(
                {
                    "blocks.1.attn.qkv_proj.weight": torch.zeros((2, 4 * spec.W), dtype=torch.int32),
                    "blocks.1.attn.qkv_proj.weight_scale": torch.ones(32, dtype=torch.float16),
                    "blocks.1.attn.qkv_proj.comfy_quant": torch.tensor(
                        list(b'{"format":"fitq","code":"t4","unit":0.12,"rot_in":1,"rot_out":1}'),
                        dtype=torch.uint8,
                    ),
                    "blocks.1.norm1.weight": torch.ones(64, dtype=torch.float32),
                },
                str(src),
            )
            qh3.quantize_minimax_h3(src, dst, fmt="fitq", preset="compact", sharded=False)
            with safe_open(dst, framework="pt", device="cpu") as f:
                self.assertEqual(f.get_slice("blocks.1.attn.qkv_proj.weight_scale").get_dtype(), "F16")
                self.assertEqual(f.get_slice("blocks.1.attn.qkv_proj.weight").get_dtype(), "I32")

    def test_m14_m15_cholesky_inverse_check_and_gptaq_oom_skips_gpu_fp64(self):
        """M14 + M15: reverse_cholesky checks inverse residual; asymmetric_target_shift routes OOM straight to CPU."""
        h = torch.eye(32, dtype=torch.float64) * 2.0
        u64, dead64 = ldlq.reverse_cholesky(h, damp=0.01, device="cpu", cholesky_dtype="fp64")
        self.assertEqual(u64.dtype, torch.float64)
        self.assertFalse(dead64.any())
        with self.assertRaises(ValueError):
            ldlq.reverse_cholesky(h, cholesky_dtype="bf16")

        # Verify asymmetric_target_shift on GPU OOM goes straight to CPU FP64 without attempting GPU FP64
        if torch.cuda.is_available():
            dev = torch.device("cuda:0")
            W = torch.randn(16, 32, dtype=torch.float32, device=dev)
            H = torch.eye(32, dtype=torch.float64)
            C = torch.zeros(32, 32, dtype=torch.float64)
            real_chol = torch.linalg.cholesky
            calls = []

            def _oom_on_gpu(mat, *args, **kwargs):
                calls.append((mat.device.type, mat.dtype))
                if mat.device.type == "cuda":
                    raise torch.cuda.OutOfMemoryError("simulated GPU OOM")
                return real_chol(mat, *args, **kwargs)

            with mock.patch.object(torch.linalg, "cholesky", side_effect=_oom_on_gpu):
                out = ldlq.asymmetric_target_shift(W, H, C, damp=0.01, alpha=1.0, device=dev)
            # Must NOT have attempted ("cuda", torch.float64) after ("cuda", torch.float32) OOM!
            self.assertEqual(calls, [("cuda", torch.float32), ("cpu", torch.float64)])
            self.assertEqual(out.device.type, "cpu")

    def test_stock_comfy_kitchen_t3_uses_cutlass_plus_bf16_rank1_epilogue(self):
        """Stock comfy-kitchen (without cutlass_int8_dequant_rank1) accelerates t2/t3/t5/t6 via CUTLASS + bf16_rank1_epilogue."""
        if not (torch.cuda.is_available() and cuda_rt.is_runtime_available(torch.device("cuda:0"))
                and cuda_rt.has_cutlass_int8(torch.device("cuda:0"))):
            self.skipTest("Requires SM80+ CUDA runtime with CUTLASS INT8")
        dev = torch.device("cuda:0")
        torch.manual_seed(123)
        w = torch.randn(256, 512, dtype=torch.bfloat16, device=dev) * 0.05
        q = encoder.quantize_matrix(w, "t3", rot_in=512, beam=16)
        x = torch.randn(256, 512, dtype=torch.bfloat16, device=dev)
        bias = torch.randn(256, dtype=torch.bfloat16, device=dev) * 0.1
        res = torch.randn(256, 256, dtype=torch.bfloat16, device=dev)
        with mock.patch.object(cuda_rt, "has_cutlass_int8_rank1", return_value=False):
            y_fast = ops.fitq_linear(
                x, q.streams, q.s_row, q.code, q.unit, q.rot_in, q.rot_out,
                q.sign_in, q.sign_out, bias=bias, residual=res, residual_scale=0.5,
            )
        with mock.patch.object(cuda_rt, "has_cutlass_int8", return_value=False):
            y_ref = ops.fitq_linear(
                x, q.streams, q.s_row, q.code, q.unit, q.rot_in, q.rot_out,
                q.sign_in, q.sign_out, bias=bias, residual=res, residual_scale=0.5,
            )
        diff = (y_fast.float() - y_ref.float())
        snr_db = 10.0 * torch.log10(y_ref.float().pow(2).mean() / diff.pow(2).mean().clamp_min(1e-18)).item()
        self.assertGreater(snr_db, 50.0)


if __name__ == "__main__":
    unittest.main()
