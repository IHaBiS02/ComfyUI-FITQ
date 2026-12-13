"""FITQ checkpoint, ComfyUI dispatch, and CUDA hybrid integration."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from fitq_comfy import CODE_SPECS
from fitq_comfy import cuda_rt, ops
from fitq_comfy.encoder import FitqQuantizedMatrix
from fitq_comfy.hadamard import inv_rotate_out
from fitq_comfy.quantizer.calibrate import collect_hessians
from fitq_comfy.quantizer.dit_profiles import detect_architecture, select_code


def _streams(code, n, k, device="cpu"):
    return torch.randint(-(2**31), 2**31 - 1, (n // 16, k // 16 * CODE_SPECS[code].W),
                         dtype=torch.int32, device=device)


def _fixture(n=80, k=32):
    return {
        "weight": _streams("t4", n, k),
        "weight_scale": torch.rand(n, dtype=torch.float16) + 0.5,
        "weight_sign_in": torch.randint(-10000, 10000, ((k + 31) // 32,), dtype=torch.int32),
        "weight_sign_out": torch.randint(1, 32768, ((n + 31) // 32,), dtype=torch.int32),
        "bias": torch.randn(n),
        "comfy_quant": torch.tensor(list(json.dumps({
            "format": "fitq", "code": "t4", "unit": 0.125, "rot_in": 16, "rot_out": 16,
        }).encode()), dtype=torch.uint8),
    }


class ProfilesAndCalibration(unittest.TestCase):
    def test_profiles(self):
        signatures = {
            "anima": "llm_adapter.blocks.0.cross_attn.q_proj.weight",
            "moss": "shared_block_modulation.weight",
            "krea2": "txtfusion.projector.weight",
        }
        for architecture, signature in signatures.items():
            keys = [signature, "layers.0.proj.ffn_up_gate.weight"]
            self.assertEqual(detect_architecture(keys), architecture)
        self.assertEqual(detect_architecture(["blocks.0.attn.weight"]), "generic")
        self.assertEqual(select_code("blocks.0.attn.wq.weight", (64, 32), "krea2"), "t4")
        self.assertEqual(select_code("blocks.0.attn.wq.weight", (64, 32), "krea2", preset="quality"), "t6")
        self.assertEqual(select_code("layers.0.proj.qkv.weight", (64, 32), "moss"), "t5")
        self.assertEqual(select_code("layers.0.proj.ffn_up_gate.weight", (64, 32), "moss",
                                     preset="quality"), "t5")
        self.assertEqual(select_code("layers.0.proj.ffn_up_gate.weight", (64, 32), "moss",
                                     preset="compact"), "t3p5")
        self.assertEqual(select_code("blocks.0.mlp.layer1.weight", (64, 32), "anima",
                                     preset="ultra"), "t2p5")
        self.assertEqual(select_code("blocks.0.mlp.layer1.weight", (64, 32), "anima",
                                     preset="extreme"), "t2")
        for key in ("llm_adapter.blocks.0.mlp.0.weight", "blocks.0.adaln_modulation_mlp.1.weight",
                    "blocks.0.q_norm.weight", "blocks.0.mlp.layer1.bias", "final_layer.linear.weight"):
            self.assertIsNone(select_code(key, (64, 32), "anima", code="t2"))

    def test_minimax_h3_and_h3_image_profiles_and_conversion(self):
        from safetensors import safe_open
        from safetensors.torch import save_file
        from fitq_comfy.quantizer.convert import convert_checkpoint
        from fitq_comfy.quantizer.dit_profiles import count_blocks
        from scripts.quantize_int8_convrot_ldlq import convert_int8_convrot
        from scripts.quantize_minimax_h3 import quantize_minimax_h3

        common_keys = [
            "video_patch_proj.weight",
            "condition_proj.weight",
            "token_refiner.blocks.0.attn.qkv_proj.weight",
            "token_refiner.blocks.0.mlp.fc1.weight",
            "blocks.0.attn.qkv_proj.weight",
            "blocks.0.attn.out_proj.weight",
            "blocks.0.attn.to_gate_compress.weight",
            "blocks.0.mlp.fc1.weight",
            "blocks.0.mlp.fc2.weight",
            "blocks.0.adaln_proj.linear.weight",
            "blocks.1.attn.qkv_proj.weight",
            "blocks.1.mlp.fc2.weight",
            "final_layer.video_out.weight",
        ]
        self.assertEqual(detect_architecture(common_keys), "minimax_h3_image")
        self.assertEqual(detect_architecture(common_keys + ["audio_patch_proj.weight"]), "minimax_h3")
        self.assertEqual(count_blocks(common_keys, "minimax_h3_image"), 2)

        for arch in ("minimax_h3", "minimax_h3_image"):
            self.assertEqual(select_code("blocks.0.attn.qkv_proj.weight", (96, 64), arch, preset="balanced"), "t5")
            self.assertEqual(select_code("blocks.0.attn.to_gate_compress.weight", (64, 64), arch, preset="compact"), "t4")
            self.assertEqual(select_code("blocks.0.mlp.fc1.weight", (128, 64), arch, preset="compact"), "t3p5")
            self.assertEqual(select_code("blocks.0.mlp.fc2.weight", (64, 64), arch, preset="ultra"), "t2p5")
            self.assertEqual(select_code("blocks.0.mlp.fc2.weight", (64, 64), arch, preset="extreme"), "t2")
            for keep in (
                "token_refiner.blocks.0.attn.qkv_proj.weight",
                "token_refiner.blocks.0.mlp.fc1.weight",
                "blocks.0.adaln_proj.linear.weight",
                "video_patch_proj.weight",
                "audio_patch_proj.weight",
                "condition_proj.weight",
                "time_embedder.proj_in.weight",
                "final_layer.video_out.weight",
                "final_layer.audio_out.weight",
            ):
                self.assertIsNone(select_code(keep, (64, 64), arch, code="t4"))

        # Synthetic mini MiniMax-H3-Image checkpoint: verify FITQ, INT8-ConvRot LDLQ, and FP32 island preservation.
        state = {
            "video_patch_proj.weight": torch.randn(256, 96, dtype=torch.float32),
            "condition_proj.weight": torch.randn(256, 256, dtype=torch.bfloat16),
            "rope.inv_freq": torch.linspace(0.01, 1.0, 16, dtype=torch.float32),
            "adaln_t_table": torch.randn(32, 64, dtype=torch.float32),
            "token_refiner.blocks.0.attn.qkv_proj.weight": torch.randn(256, 256, dtype=torch.bfloat16),
            "blocks.0.attn.qkv_proj.weight": torch.randn(256, 256, dtype=torch.bfloat16),
            "blocks.0.mlp.fc1.weight": torch.randn(512, 256, dtype=torch.bfloat16),
            "blocks.0.mlp.fc2.weight": torch.randn(256, 256, dtype=torch.bfloat16),
            "blocks.0.adaln_proj.linear.weight": torch.randn(64, 64, dtype=torch.float32),
            "final_layer.video_out.weight": torch.randn(96, 256, dtype=torch.float32),
        }
        x_cal = torch.randn(32, 256, dtype=torch.float32)
        h_mat = x_cal.T @ x_cal
        hessians = {"blocks.0.attn.qkv_proj": h_mat, "blocks.0.mlp.fc1": h_mat, "blocks.0.mlp.fc2": h_mat}

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "mini_h3_image.safetensors"
            fitq_out = Path(tmp) / "mini_h3_image_fitq.safetensors"
            i8_out = Path(tmp) / "mini_h3_image_i8.safetensors"
            h3_out = Path(tmp) / "mini_h3_image_stream.safetensors"
            save_file(state, src)

            fitq_stats = convert_checkpoint(src, fitq_out, preset="compact", beam=4, rot_in_max=256, hessians=hessians)
            self.assertEqual(fitq_stats["architecture"], "minimax_h3_image")
            self.assertEqual(fitq_stats["quantized_layers"], 3)
            with safe_open(fitq_out, framework="pt", device="cpu") as f:
                self.assertIn("blocks.0.attn.qkv_proj.comfy_quant", f.keys())
                self.assertNotIn("token_refiner.blocks.0.attn.qkv_proj.comfy_quant", f.keys())
                self.assertEqual(f.get_slice("video_patch_proj.weight").get_dtype(), "F32")
                self.assertEqual(f.get_slice("final_layer.video_out.weight").get_dtype(), "F32")
                self.assertEqual(f.get_slice("blocks.0.adaln_proj.linear.weight").get_dtype(), "F32")
                self.assertEqual(f.get_slice("rope.inv_freq").get_dtype(), "F32")
                self.assertEqual(f.get_slice("adaln_t_table").get_dtype(), "F32")

            i8_stats = convert_int8_convrot(src, i8_out, hessians=hessians, group_size=256)
            self.assertEqual(i8_stats["architecture"], "minimax_h3_image")
            self.assertEqual(i8_stats["quantized_layers"], 3)
            self.assertEqual(i8_stats["ldlq_layers"], 3)
            with safe_open(i8_out, framework="pt", device="cpu") as f:
                self.assertEqual(f.get_slice("blocks.0.mlp.fc2.weight").get_dtype(), "I8")
                self.assertEqual(f.get_slice("final_layer.video_out.weight").get_dtype(), "F32")

            h3_stats = quantize_minimax_h3(src, h3_out, fmt="fitq", preset="compact", beam=4, rot_in_max=256,
                                           protect_edges=False, hessians=hessians)
            self.assertEqual(h3_stats["quantized_layers"], 3)
            with safe_open(h3_out, framework="pt", device="cpu") as f:
                self.assertEqual(f.get_slice("video_patch_proj.weight").get_dtype(), "F32")
                self.assertEqual(f.get_slice("final_layer.video_out.weight").get_dtype(), "F32")

    def test_hessians(self):
        model = torch.nn.Sequential(torch.nn.Linear(4, 2))
        x = torch.randn(2, 3, 4)
        with collect_hessians(model, batch_rows=2) as hessians:
            model(x)
            model[0](input=x)
        expected = x.reshape(-1, 4).float()
        torch.testing.assert_close(hessians["0"], 2 * expected.T @ expected)
        self.assertFalse(model[0]._forward_pre_hooks)


class ComfyIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if importlib.util.find_spec("comfy") is None:
            checkout = Path(__file__).resolve().parents[2] / "ComfyUI"
            if not (checkout / "comfy" / "ops.py").exists():
                raise unittest.SkipTest("Requires a ComfyUI installation")
            sys.path.insert(0, str(checkout))
            cls.addClassCleanup(sys.path.remove, str(checkout))
        if importlib.util.find_spec("comfy_kitchen") is None:
            raise unittest.SkipTest("Requires Comfy Kitchen")
        if not torch.cuda.is_available():
            from comfy.cli_args import args
            args.cpu = True
        from comfy import model_detection, ops as comfy_ops, quant_ops
        from fitq_comfy.comfy_bridge import install_comfy_fitq

        cls.comfy_ops = comfy_ops
        cls.quant_ops = quant_ops
        cls.model_detection = model_detection
        install_comfy_fitq()
        loader = comfy_ops._load_quantized_module
        install_comfy_fitq()
        if loader is not comfy_ops._load_quantized_module:
            raise AssertionError("FITQ bridge installation is not idempotent")

    def test_module_safetensors_roundtrip_and_hooks(self):
        from safetensors.torch import load_file, save_file

        for device in ("cpu", "cuda") if _SM86 else ("cpu",):
            with self.subTest(device=device), torch.no_grad():
                cls = self.comfy_ops.mixed_precision_ops(compute_dtype=torch.float32).Linear
                first = cls(32, 80, device=device)
                first.load_state_dict(_fixture())
                self.assertFalse(self.quant_ops.QUANT_ALGOS["fitq"]["quantize_input"])
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "mini.safetensors"
                    save_file({k: v.detach().cpu().contiguous() for k, v in first.state_dict().items()}, path)
                    state = load_file(path)
                self.assertEqual(state["weight_sign_in"].dtype, torch.int32)
                self.assertEqual(state["weight_sign_out"].dtype, torch.int32)
                second = cls(32, 80, device=device)
                second.load_state_dict(state)
                x = torch.randn(2, 4, 32, device=device)
                torch.testing.assert_close(first(x), second(x), atol=0, rtol=0)
                expected = ops.fitq_linear(x, second.weight._qdata, second.weight.params.scale,
                                           "t4", 0.125, 16, 16, second.weight.params.sign_in,
                                           second.weight.params.sign_out, bias=second.bias)
                torch.testing.assert_close(second(x), expected, atol=0, rtol=0)
                w = second.weight
                torch.testing.assert_close(w.t().dequantize(), w.dequantize().t(), atol=0, rtol=0)
                torch.testing.assert_close(torch.mm(x.flatten(0, 1), w.t()), second(x).reshape(-1, 80)
                                           - second.bias, atol=2e-5, rtol=2e-5)
                torch.testing.assert_close(torch.addmm(second.bias, x.flatten(0, 1), w.t()), expected.flatten(0, 1))
                copy = w.clone()
                copy.copy_(w)
                torch.testing.assert_close(copy.dequantize(), w.dequantize(), atol=0, rtol=0)

                for act in (None, "situ", "gelu_tanh", "swiglu"):
                    data = torch.cat((x, x * 0.5), dim=-1) if act in ("situ", "swiglu") else x
                    residual = torch.randn_like(expected)
                    scale = residual.new_full((80,), 0.25)
                    fused = self.comfy_ops.linear_input_act(second, data, act, residual=residual,
                                                           residual_scale=scale)
                    linear_result = w.linear_input_act(data, second.bias, input_act=act)
                    torch.testing.assert_close(fused, torch.addcmul(residual, linear_result, scale))
                norm_weight = torch.ones(32, device=device)
                self.assertIs(w.linear_input_act(x, input_act="rms_norm", input_act_weight=norm_weight),
                              NotImplemented)

                outputs = []
                with second.register_forward_hook(lambda m, i, result: outputs.append(result)):
                    second(x)
                    self.comfy_ops.linear_input_act(second, x, "gelu_tanh")
                self.assertEqual(len(outputs), 2)
                torch.testing.assert_close(outputs[0], expected)

    def test_lora_set_weight_and_lowvram_fallback(self):
        from comfy import memory_management

        with torch.no_grad():
            cls = self.comfy_ops.mixed_precision_ops(compute_dtype=torch.bfloat16).Linear
            linear = cls(32, 80, device="cpu")
            linear.load_state_dict(_fixture())
            orig_weight = linear.weight
            delta = torch.full((80, 32), 0.25, dtype=torch.bfloat16)
            patched = linear.convert_weight(linear.weight) + delta
            linear.set_weight(patched)
            self.assertNotIsInstance(linear.weight, self.quant_ops.QuantizedTensor)
            x = torch.randn(2, 32, dtype=torch.bfloat16)
            torch.testing.assert_close(
                linear(x),
                torch.nn.functional.linear(x, patched, linear.bias),
                atol=1e-2,
                rtol=1e-2,
            )
            linear.set_weight(orig_weight)
            self.assertIsInstance(linear.weight, self.quant_ops.QuantizedTensor)
            self.assertTrue(torch.equal(linear.weight._qdata, orig_weight._qdata))

            # Low-VRAM patch path must keep patched float weights and not double-apply bias patches.
            linear.weight_lowvram_function = lambda w: w + delta.to(w.device, w.dtype)
            linear.bias_lowvram_function = lambda b: b + 1.0
            linear.seed_key = "fitq_bridge_lowvram"
            geom = [linear.weight, linear.bias]
            xfer_dest = torch.empty((memory_management.vram_aligned_size(geom),), dtype=torch.uint8, device="cpu")
            for src, dst in zip(geom, memory_management.interpret_gathered_like(geom, xfer_dest)):
                dst.copy_(src)
            linear._prefetch = {
                "resident": False,
                "signature": "sig",
                "xfer_dest": xfer_dest,
                "needs_cast": False,
                "cast_geometry": geom,
                "cast_dest": None,
            }
            for _ in range(2):
                w_lv, b_lv = self.comfy_ops.resolve_cast_module_with_vbar(
                    linear, torch.bfloat16, torch.device("cpu"), torch.bfloat16, torch.bfloat16, want_requant=True
                )
                self.assertNotIsInstance(w_lv, self.quant_ops.QuantizedTensor)
                self.assertFalse(linear._prefetch["resident"])
                torch.testing.assert_close(w_lv, patched, atol=1e-2, rtol=1e-2)
                torch.testing.assert_close(b_lv, linear.bias + 1.0, atol=1e-2, rtol=1e-2)

    def test_moss_lora_fused_qkv_offsets_and_prefetch_relayout(self):
        from comfy import lora as comfy_lora, memory_management, model_base

        with torch.no_grad():
            # 1. model_lora_keys_unet must see logical (N, K) for FITQ fused QKV (MOSS),
            #    while regular state_dict() still exposes packed (N // 16, ...) storage.
            cls = self.comfy_ops.mixed_precision_ops(compute_dtype=torch.bfloat16).Linear
            qkv = cls(64, 192, bias=False, device="cpu")
            qkv_fix = _fixture(192, 64)
            qkv_fix.pop("bias", None)
            qkv.load_state_dict(qkv_fix)

            class _DummyMoss(model_base.MOSSImage):
                def __init__(self, qkv_mod):
                    torch.nn.Module.__init__(self)
                    self.model_config = type("_Cfg", (), {"unet_config": {}})()
                    self.diffusion_model = torch.nn.Module()
                    layers = torch.nn.ModuleList([torch.nn.Module()])
                    layers[0].proj = torch.nn.ModuleDict({"qkv": qkv_mod})
                    self.diffusion_model.layers = layers

            dummy = _DummyMoss(qkv)
            self.assertEqual(dummy.state_dict()["diffusion_model.layers.0.proj.qkv.weight"].shape[0], 192 // 16)
            km = comfy_lora.model_lora_keys_unet(dummy, {})
            self.assertEqual(km["layers.0.proj.q"], ("diffusion_model.layers.0.proj.qkv.weight", (0, 0, 64)))
            self.assertEqual(km["layers.0.proj.k"], ("diffusion_model.layers.0.proj.qkv.weight", (0, 64, 64)))
            self.assertEqual(km["layers.0.proj.v"], ("diffusion_model.layers.0.proj.qkv.weight", (0, 128, 64)))
            # State dict remains packed after model_lora_keys_unet finishes.
            self.assertEqual(dummy.state_dict()["diffusion_model.layers.0.proj.qkv.weight"].shape[0], 192 // 16)

            # 2. Prefetch path (return_weights=False) must set _v_relayout without invoking
            #    lowvram_fn or crashing model_prefetch.pin_modules; subsequent forward
            #    (return_weights=True) applies lowvram_fn once and preserves accuracy.
            calls = []
            delta = torch.full((192, 64), 0.125, dtype=torch.bfloat16)
            expected_w = qkv.convert_weight(qkv.weight) + delta

            def _lowvram(w):
                calls.append(tuple(w.shape))
                return w + delta.to(w.device, w.dtype)

            qkv.weight_lowvram_function = _lowvram
            qkv.seed_key = "fitq_prefetch_relayout"
            geom = [qkv.weight, qkv.bias]
            xfer_dest = torch.empty((memory_management.vram_aligned_size(geom),), dtype=torch.uint8, device="cpu")
            for src, dst in zip(geom, memory_management.interpret_gathered_like(geom, xfer_dest)):
                if dst is not None:
                    dst.copy_(src)
            qkv._prefetch = {
                "resident": False,
                "signature": "sig",
                "xfer_dest": xfer_dest,
                "needs_cast": False,
                "cast_geometry": geom,
                "cast_dest": None,
            }
            ret = self.comfy_ops.resolve_cast_module_with_vbar(
                qkv, torch.bfloat16, torch.device("cpu"), torch.bfloat16, None, False, return_weights=False
            )
            self.assertIsNone(ret)
            self.assertTrue(getattr(qkv, "_v_relayout", False))
            self.assertIsNone(qkv._v_signature)
            self.assertFalse(qkv._prefetch["resident"])
            self.assertEqual(calls, [])

            w_lv, b_lv = self.comfy_ops.resolve_cast_module_with_vbar(
                qkv, torch.bfloat16, torch.device("cpu"), torch.bfloat16, torch.bfloat16, want_requant=True
            )
            self.assertIsNone(b_lv)
            self.assertEqual(calls, [(192, 64)])
            self.assertNotIsInstance(w_lv, self.quant_ops.QuantizedTensor)
            torch.testing.assert_close(w_lv, expected_w, atol=1e-2, rtol=1e-2)

            # 3. linear_input_act with weight_lowvram_function takes eager path (exactly 1 lowvram call).
            if torch.cuda.is_available():
                qkv._v = object()
                qkv._prefetch["xfer_dest"] = xfer_dest.to("cuda")
                x = torch.randn(2, 128, device="cuda", dtype=torch.bfloat16)
                calls.clear()
                out_act = self.comfy_ops.linear_input_act(qkv, x, "situ")
                self.assertEqual(calls, [(192, 64)])
                ref_act = torch.nn.functional.linear(
                    self.comfy_ops._eager_input_act(x, "situ"), expected_w.to("cuda")
                )
                torch.testing.assert_close(out_act, ref_act, atol=1e-2, rtol=1e-2)

    def test_detection_uses_logical_shapes(self):
        def with_prefix(state, prefix):
            return {prefix + k: v for k, v in state.items()}

        moss = {"shared_block_modulation.weight": torch.empty(384, 64)}
        moss.update(with_prefix(_fixture(160, 64), "layers.0.proj.ffn_up_gate."))
        config = self.model_detection.detect_unet_config(moss, "")
        self.assertEqual(config["ffn_dim"], 80)
        self.assertEqual(moss["layers.0.proj.ffn_up_gate.weight"].shape[0], 10)

        krea = {"txtfusion.projector.weight": torch.empty(32, 12),
                "first.weight": torch.empty(64, 64),
                "txtfusion.layerwise_blocks.0.prenorm.scale": torch.empty(32)}
        krea.update(with_prefix(_fixture(256, 64), "blocks.0.attn.wq."))
        krea.update(with_prefix(_fixture(128, 64), "blocks.0.attn.wk."))
        config = self.model_detection.detect_unet_config(krea, "")
        self.assertEqual((config["heads"], config["kvheads"]), (2, 1))

    def test_normal_diffusion_loader(self):
        from comfy.ldm.moss_image.model import MOSSImage
        from comfy.sd import load_diffusion_model
        from safetensors.torch import save_file

        model = MOSSImage(dim=128, ffn_dim=80, num_heads=1, num_layers=1,
                          operations=self.comfy_ops.disable_weight_init)
        state = {key: torch.zeros_like(value, dtype=torch.bfloat16)
                 for key, value in model.state_dict().items()}
        for key, value in _fixture(160, 128).items():
            if key != "bias":
                state["layers.0.proj.ffn_up_gate." + key] = value
        with tempfile.TemporaryDirectory() as directory, torch.no_grad():
            path = Path(directory) / "moss.safetensors"
            save_file(state, path)
            patcher = load_diffusion_model(str(path), model_options={"load_device": torch.device("cpu")},
                                           disable_dynamic=True)
            layer = patcher.model.diffusion_model.layers[0].proj["ffn_up_gate"]
            self.assertEqual(layer.quant_format, "fitq")
            self.assertEqual(layer.weight.shape, (160, 128))
            self.assertEqual(layer(torch.ones(1, 128)).shape, (1, 160))

    def test_convert_streamed_legacy_int8_convrot(self):
        from safetensors import safe_open
        from safetensors.torch import save_file
        from comfy_kitchen.backends.eager.quantization import (
            dequantize_int8_convrot_weight, quantize_int8_convrot_weight,
        )
        from fitq_comfy.quantizer.convert import convert_checkpoint

        key = "blocks.0.attn.wq.weight"
        qdata, scale = quantize_int8_convrot_weight(torch.randn(16, 32), 16)
        final_weight = torch.randn(16, 32)
        info = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 16}
        hessian = torch.eye(32, dtype=torch.float64)

        def encode(weight, code, *, H, rot_in, rot_out, beam):
            self.assertIs(H, hessian)
            torch.testing.assert_close(weight, dequantize_int8_convrot_weight(qdata, scale, 16))
            self.assertEqual((code, rot_in, rot_out, beam), ("t4", 32, 1, 7))
            return FitqQuantizedMatrix(_streams(code, 16, 32), torch.ones(16, dtype=torch.float16),
                                       torch.zeros(4, dtype=torch.uint8), None,
                                       code, 0.125, rot_in, rot_out, 22.0, 0.08)

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.safetensors"
            dest = source.with_name("dest.safetensors")
            save_file({key: qdata, "blocks.0.attn.wq.weight_scale": scale,
                       "txtfusion.projector.weight": final_weight, "first.weight": final_weight.clone(),
                       "counter": torch.tensor(12)},
                      source, metadata={"_quantization_metadata": json.dumps({"layers": {
                          key.removesuffix(".weight"): info,
                      }})})
            with patch("fitq_comfy.quantizer.convert.quantize_matrix", side_effect=encode):
                stats = convert_checkpoint(source, dest, hessians={key: hessian}, beam=7)
            self.assertEqual(stats["quantized_layers"], 1)
            self.assertEqual(stats["file_size"], dest.stat().st_size)
            with safe_open(dest, framework="pt") as result:
                self.assertEqual(result.metadata(), {})
                self.assertEqual(result.get_tensor("counter").item(), 12)
                torch.testing.assert_close(result.get_tensor("first.weight"), final_weight.bfloat16())
                cls = self.comfy_ops.mixed_precision_ops(compute_dtype=torch.float32).Linear
                module = cls(32, 16, bias=False, device="cpu")
                prefix = key.removesuffix("weight")
                module.load_state_dict({k.removeprefix(prefix): result.get_tensor(k)
                                        for k in result.keys() if k.startswith(prefix)})
                self.assertEqual(module(torch.ones(1, 32)).shape, (1, 16))


_SM86 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 6)


@unittest.skipUnless(_SM86, "Requires a CUDA SM86 device")
class HybridIntegration(unittest.TestCase):
    def test_hybrid_fused_fp32_reference_all_codes(self):
        m, n, k = 136, 144, 96
        x = torch.randn(2, m // 2, k, device="cuda", dtype=torch.bfloat16)
        scale = torch.rand(n, device="cuda", dtype=torch.float16) + 0.5
        signs_in = torch.randint(-10000, 10000, (k // 32,), dtype=torch.int32, device="cuda")
        signs_out = torch.randint(-10000, 10000, ((n + 31) // 32,), dtype=torch.int32, device="cuda")
        a, sx, sums = cuda_rt.fwht_quant_i8(x.reshape(m, k), signs_in.view(torch.uint8), 32)
        bias = torch.randn(n, device="cuda")
        for code, spec in CODE_SPECS.items():
            packed = _streams(code, n, k, "cuda")
            q = cuda_rt.dequant_u8(code, packed, n, k)
            signed_slice = cuda_rt.dequant_s8(code, packed, n, k, 64, 80)
            self.assertTrue(torch.equal(signed_slice.int(), q[64:].int() - 128))
            eff = scale.float() * spec.default_unit
            dot = a.cpu().double() @ (q.cpu().double() - spec.centre).T
            ref = dot.to(device=x.device, dtype=torch.float32) * sx[:, None] * eff
            for rotation, dtype in ((1, torch.float32), (16, torch.float16), (16, torch.bfloat16)):
                with self.subTest(code=code, rot_out=rotation, dtype=dtype):
                    residual = torch.randn(2, m // 2, n, device="cuda", dtype=dtype)
                    gain = torch.linspace(0, 1, n, device="cuda", dtype=dtype)
                    sign_out = signs_out.view(torch.uint8)
                    fused = cuda_rt.gemm_sm86(code, a, packed, sx, sums, eff, bias=bias,
                                              residual=residual.reshape(m, n), res_scale=gain,
                                              sign_out=sign_out, rot_out=rotation, out_dtype=dtype)
                    with patch.object(ops, "_CHUNK_BYTES", 64 * k):
                        hybrid = ops.fitq_linear(
                            x, packed, scale, code, spec.default_unit, 32, rotation, signs_in,
                            signs_out, bias=bias, residual=residual, residual_scale=gain, out_dtype=dtype,
                        )
                    self.assertTrue(torch.equal(hybrid.reshape(m, n), fused))
                    expected = inv_rotate_out(ref, sign_out, rotation) + bias
                    expected = torch.addcmul(residual.reshape(m, n), expected.to(dtype), gain)
                    tol = 2e-5 if dtype == torch.float32 else 2 * torch.finfo(dtype).eps
                    torch.testing.assert_close(fused.float(), expected.float(), atol=tol, rtol=tol)

    def test_fused_dispatch_for_small_m_or_unaligned_k(self):
        for m, k in ((128, 32), (136, 48)):
            with self.subTest(m=m, k=k):
                n = 32
                code = "t3p5"
                spec = CODE_SPECS[code]
                x = torch.randn(m, k, device="cuda")
                scale = torch.ones(n, device="cuda", dtype=torch.float16)
                packed = _streams(code, n, k, "cuda")
                a, sx, _ = cuda_rt.fwht_quant_i8(x)
                q = cuda_rt.dequant_u8(code, packed, n, k)
                expected = (a.cpu().double() @ (q.cpu().double() - spec.centre).T).float().cuda()
                expected = expected * sx[:, None] * spec.default_unit
                with patch.object(ops, "_hybrid", side_effect=AssertionError("Expected fused GEMM")):
                    y = ops.fitq_linear(x, packed, scale, code, spec.default_unit, 1, 1, None, None)
                torch.testing.assert_close(y, expected, atol=2e-5, rtol=2e-5)

    def test_hybrid_pads_unaligned_m(self):
        m, n, k = 133, 64, 64
        code = "t3p5"
        spec = CODE_SPECS[code]
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        scale = torch.rand(n, device="cuda", dtype=torch.float16) + 0.5
        packed = _streams(code, n, k, "cuda")
        a, sx, sums = cuda_rt.fwht_quant_i8(x)
        fused = cuda_rt.gemm_sm86(code, a, packed, sx, sums, scale.float() * spec.default_unit, out_dtype=torch.bfloat16)
        hybrid = ops.fitq_linear(x, packed, scale, code, spec.default_unit, 1, 1, None, None)
        self.assertTrue(torch.equal(hybrid, fused))

    def test_dit_throughput(self):
        def timing(fn):
            result = fn()
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(3):
                del result
                result = fn()
            stop.record()
            stop.synchronize()
            return start.elapsed_time(stop) / 3

        for name, m, n, k in (("Anima attention", 4096, 2048, 2048),
                              ("MOSS-Image FFN down", 4096, 3072, 8192)):
            x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
            scale = torch.ones(n, device="cuda", dtype=torch.float16)
            for code, spec in CODE_SPECS.items():
                packed = _streams(code, n, k, "cuda")

                def linear():
                    return ops.fitq_linear(x, packed, scale, code, spec.default_unit, 1, 1, None, None)

                with patch.object(ops, "_hybrid", cuda_rt.gemm_sm86):
                    fused_ms = timing(linear)
                hybrid_ms = timing(linear)
                ops_per_ms = 2 * m * n * k / 1e9
                print(f"{name} {code} hybrid {ops_per_ms / hybrid_ms:.2f} TOPS "
                      f"({hybrid_ms:.2f} ms), fused {ops_per_ms / fused_ms:.2f} TOPS "
                      f"({fused_ms:.2f} ms)", flush=True)


class CacheSafetyAndStrictLDLQ(unittest.TestCase):
    def setUp(self):
        ops.clear_caches()

    def tearDown(self):
        ops.clear_caches()

    def test_half_scale_cache_repeated_hits_mults_gc_and_id_reuse(self):
        import gc

        s = torch.linspace(0.5, 2.0, 64, dtype=torch.float32)
        # 1) Repeated lookups on the same multi-element tensor must hit cache without RuntimeError.
        r1 = ops._scaled_eff_scale(s, 0.5)
        r2 = ops._scaled_eff_scale(s, 0.5)
        self.assertIs(r1, r2)
        torch.testing.assert_close(r1, s * 0.5)

        # 2) Distinct scale_mult values on the same tensor must not collide.
        r_quarter = ops._scaled_eff_scale(s, 0.25)
        r_one = ops._scaled_eff_scale(s, 1.0)
        torch.testing.assert_close(r_quarter, s * 0.25)
        self.assertIs(r_one, s)
        self.assertIs(ops._scaled_eff_scale(s, 0.5), r1)

        # 3) In-place mutation of a normal tensor must invalidate cache via _version.
        s.mul_(3.0)
        r3 = ops._scaled_eff_scale(s, 0.5)
        self.assertIsNot(r3, r1)
        torch.testing.assert_close(r3, s * 0.5)

        # 4) Stale finalize token must NOT evict a newer entry occupying the same cache key (id reuse).
        cache_key = (id(s), 0.5, 0)
        stale_token = ops._HALF_SCALE_CACHE[cache_key][0] - 1
        ops._evict_half_scale(cache_key, stale_token)
        self.assertIn(cache_key, ops._HALF_SCALE_CACHE)

        # 5) Garbage collection evicts entry automatically.
        del s, r1, r2, r3, r_quarter, r_one
        gc.collect()
        self.assertNotIn(cache_key, ops._HALF_SCALE_CACHE)

    def test_inference_mode_scale_and_inplace_mutation(self):
        with torch.inference_mode():
            s = torch.linspace(0.5, 2.0, 64, dtype=torch.float32)
            self.assertTrue(s.is_inference())
            a = ops._scaled_eff_scale(s, 0.5)
            torch.testing.assert_close(a, s * 0.5)
            s.add_(1.0)
            b = ops._scaled_eff_scale(s, 0.5)
            torch.testing.assert_close(b, s * 0.5)
            self.assertFalse(torch.allclose(a, b))
            self.assertEqual(len(ops._HALF_SCALE_CACHE), 0)

    def test_t4_repeated_inference_mode_inplace_and_multistep_cuda(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
            self.skipTest("Requires SM80+ CUDA GPU")
        torch.manual_seed(0)
        m, n, k = 256, 64, 64
        code = "t4"
        spec = CODE_SPECS[code]
        packed = _streams(code, n, k, "cuda")
        scale = (torch.rand(n, device="cuda", dtype=torch.float16) + 0.5)
        sign_in = torch.randint(-10000, 10000, ((k + 31) // 32,), dtype=torch.int32, device="cuda")

        # 1) Repeated t4 calls on normal tensors hit _HALF_SCALE_CACHE & _ACT_CACHE and match uncached bit-for-bit.
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        eff_norm = scale.float() * spec.default_unit
        ops.clear_caches()
        ops.reset_cache_stats()
        y1 = ops.fitq_linear(x, packed, scale, code, spec.default_unit, 64, 1, sign_in, None,
                             eff_scale=eff_norm, sign_in_key=b"norm")
        y2 = ops.fitq_linear(x, packed, scale, code, spec.default_unit, 64, 1, sign_in, None,
                             eff_scale=eff_norm, sign_in_key=b"norm")
        st_norm = ops.cache_stats()
        self.assertEqual(st_norm["act_misses"], 1)
        self.assertEqual(st_norm["act_hits"], 1)
        if cuda_rt.has_cutlass_int8(x.device):
            self.assertEqual(st_norm["scale_misses"], 1)
            self.assertEqual(st_norm["scale_hits"], 1)
        ops.clear_caches()
        y_uncached = ops.fitq_linear(x, packed, scale, code, spec.default_unit, 64, 1, sign_in, None,
                                     eff_scale=eff_norm, sign_in_key=b"norm")
        self.assertTrue(torch.equal(y1, y2))
        self.assertTrue(torch.equal(y1, y_uncached))

        # 2) inference_mode() repeated calls + in-place mutation of inference activation & scale (no silent corruption).
        with torch.inference_mode():
            xi = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
            si = torch.rand(n, device="cuda", dtype=torch.float16) + 0.5
            yi1 = ops.fitq_linear(xi, packed, si, code, spec.default_unit, 64, 1, sign_in, None)
            yi2 = ops.fitq_linear(xi, packed, si, code, spec.default_unit, 64, 1, sign_in, None)
            self.assertTrue(torch.equal(yi1, yi2))

            # Mutate activation in-place inside inference_mode
            xi.add_(1.5)
            yi_mut = ops.fitq_linear(xi, packed, si, code, spec.default_unit, 64, 1, sign_in, None)
            ops.clear_caches()
            yi_mut_ref = ops.fitq_linear(xi.clone(), packed, si, code, spec.default_unit, 64, 1, sign_in, None)
            self.assertTrue(torch.equal(yi_mut, yi_mut_ref))
            self.assertFalse(torch.equal(yi1, yi_mut))

            # Mutate scale in-place inside inference_mode
            si.mul_(2.0)
            yi_smut = ops.fitq_linear(xi, packed, si, code, spec.default_unit, 64, 1, sign_in, None)
            ops.clear_caches()
            yi_smut_ref = ops.fitq_linear(xi, packed, si.clone(), code, spec.default_unit, 64, 1, sign_in, None)
            self.assertTrue(torch.equal(yi_smut, yi_smut_ref))
            self.assertFalse(torch.equal(yi_mut, yi_smut))

            # Stale eff_scale_centered passed without eff_scale_immutable=True must be rejected for inference tensors.
            eff_inf = si.float() * spec.default_unit
            stale_centered = ops.centered_eff_scale(code, eff_inf)
            eff_inf.mul_(2.0)
            yi_stale_guard = ops.fitq_linear(xi, packed, si, code, spec.default_unit, 64, 1, sign_in, None,
                                             eff_scale=eff_inf, eff_scale_centered=stale_centered)
            yi_fresh = ops.fitq_linear(xi, packed, si, code, spec.default_unit, 64, 1, sign_in, None,
                                       eff_scale=eff_inf)
            self.assertTrue(torch.equal(yi_stale_guard, yi_fresh))

            # 3) Multi-step denoising loop simulation (5 steps, shared input across Q/K/V projections).
            packed_k = _streams(code, n, k, "cuda")
            packed_v = _streams(code, n, k, "cuda")
            eff_s = scale.float() * spec.default_unit
            eff_sc = ops.centered_eff_scale(code, eff_s)
            self.assertIsNotNone(eff_sc)
            self.assertIsNone(ops.centered_eff_scale("t3p5", eff_s))
            lat = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
            for _step in range(5):
                ops.reset_cache_stats()
                with ops.shared_activation_scope():
                    q_out = ops.fitq_linear(lat, packed, scale, code, spec.default_unit, 64, 1, sign_in, None,
                                            eff_scale=eff_s, eff_scale_centered=eff_sc, sign_in_key=b"k")
                    k_out = ops.fitq_linear(lat, packed_k, scale, code, spec.default_unit, 64, 1, sign_in, None,
                                            eff_scale=eff_s, eff_scale_centered=eff_sc, sign_in_key=b"k")
                    v_out = ops.fitq_linear(lat, packed_v, scale, code, spec.default_unit, 64, 1, sign_in, None,
                                            eff_scale=eff_s, eff_scale_centered=eff_sc, sign_in_key=b"k")
                st = ops.cache_stats()
                self.assertEqual(st["act_misses"], 1)
                self.assertEqual(st["act_hits"], 2)
                self.assertEqual(st["act_bypass_inference"], 0)
                if cuda_rt.has_cutlass_int8(lat.device):
                    # Inference-mode eff_scale never trusts unversioned eff_scale_centered (H4).
                    self.assertEqual(st["scale_precomputed"], 0)
                    self.assertEqual(st["scale_bypass_inference"], 3)
                # Exiting shared_activation_scope() must have cleared scoped cache.
                self.assertIsNone(getattr(ops._ACT_SCOPE, "cache", None))

                ops.clear_caches()
                q_ref = ops.fitq_linear(lat.clone(), packed, scale, code, spec.default_unit, 64, 1, sign_in, None)
                k_ref = ops.fitq_linear(lat.clone(), packed_k, scale, code, spec.default_unit, 64, 1, sign_in, None)
                v_ref = ops.fitq_linear(lat.clone(), packed_v, scale, code, spec.default_unit, 64, 1, sign_in, None)
                self.assertTrue(torch.equal(q_out, q_ref))
                self.assertTrue(torch.equal(k_out, k_ref))
                self.assertTrue(torch.equal(v_out, v_ref))
                lat.mul_(0.9).add_(0.05)

    def test_cutlass_dispatch_guards_and_alignment(self):
        from unittest.mock import patch

        class _PlainOnlyCK:
            def __init__(self):
                self.called = []

            def cutlass_int8_dequant(self, *args):
                self.called.append("plain")
                return True

        mock_ck = _PlainOnlyCK()
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if not torch.cuda.is_available():
            self.skipTest("Requires CUDA device for CUTLASS dispatch unit checks")
        m, n, k = 256, 64, 64
        a = torch.ones((m, k), device=dev, dtype=torch.int8)
        b = torch.ones((n, k), device=dev, dtype=torch.int8)
        xs = torch.ones((m,), device=dev, dtype=torch.float32)
        ws = torch.ones((n,), device=dev, dtype=torch.float32)
        out = torch.zeros((m, n), device=dev, dtype=torch.bfloat16)
        res = torch.ones((m, n), device=dev, dtype=torch.bfloat16)
        with patch.object(cuda_rt, "_cutlass_c", return_value=mock_ck):
            # H1: must NOT fall through to plain cutlass_int8_dequant when residual is present!
            ok = cuda_rt.cutlass_int8_dequant(a, b, xs, ws, out, residual=res, res_scale=1.0)
            self.assertFalse(ok)
            self.assertEqual(mock_ck.called, [])

        # H2: FP32 non-exact scale (1.001) must be rejected by _scale_exact_for_dtype for BF16.
        self.assertFalse(cuda_rt._scale_exact_for_dtype(1.001, torch.bfloat16))
        self.assertTrue(cuda_rt._scale_exact_for_dtype(1.0, torch.bfloat16))
        self.assertFalse(cuda_rt._scale_exact_for_dtype(
            torch.tensor(1.0, dtype=torch.float32), torch.bfloat16, torch.float32
        ))
        self.assertTrue(cuda_rt._scale_exact_for_dtype(
            torch.tensor(1.0, dtype=torch.float32), torch.bfloat16, torch.bfloat16
        ))

        # H3: misaligned contiguous view (data_ptr % 16 == 8) is aligned to 16B before CUTLASS.
        misaligned = torch.ones(n + 4, device=dev, dtype=torch.bfloat16)[4:]
        self.assertTrue(misaligned.is_contiguous())
        self.assertEqual(misaligned.data_ptr() % 16, 8)
        aligned = cuda_rt._aligned16_contiguous(misaligned, torch.bfloat16)
        self.assertEqual(aligned.data_ptr() % 16, 0)

    def test_cutlass_fallback_cancellation_fp32_bias_and_concurrent_finalizers(self):
        import threading
        import weakref

        # H2: Explicit scalar cancellation (linear=1.0, residual=-1.0, scale=1.001) with misaligned residual.
        def _fake_gemm(a_t, b_t, xs_t, ws_t, out, **kwargs):
            if kwargs.get("residual") is not None:
                return False
            out.fill_(1.0)
            return True

        def _fake_rank1(a, b, xs, c_row, ws, out, **kwargs):
            if kwargs.get("residual") is not None:
                return False
            out.fill_(1.0)
            return True

        s = torch.ones(64, dtype=torch.float32)
        a = torch.ones(256, 64, dtype=torch.int8)
        xs = torch.ones(256, dtype=torch.float32)
        sa = torch.zeros(256, dtype=torch.int32)
        with patch.object(cuda_rt, "has_cutlass_int8", return_value=True), \
             patch.object(cuda_rt, "has_cutlass_int8_rank1", return_value=True), \
             patch.object(cuda_rt, "has_cutlass_int8_rank1_residual", return_value=True), \
             patch.object(cuda_rt, "cutlass_int8_dequant", side_effect=_fake_gemm), \
             patch.object(cuda_rt, "cutlass_int8_dequant_rank1", side_effect=_fake_rank1), \
             patch.object(cuda_rt, "dequant_s8_centered", return_value=None):
            for dt in (torch.bfloat16, torch.float16):
                for code in ("t4", "t5"):
                    r_buf = -torch.ones(256 * 64 + 1, dtype=dt)
                    y = ops._hybrid_cutlass(
                        CODE_SPECS[code], a, None, xs, sa, s, bias=None,
                        residual=r_buf[1:].reshape(256, 64), res_scale=1.001,
                        out_dtype=dt, sign_out=None, rot_out=1,
                    )
                    expected = (torch.tensor(1.001) - 1.0).to(dt)
                    torch.testing.assert_close(y[0, 0], expected, atol=0, rtol=0)

            # H6: FP32 bias with BF16 output must decline CUTLASS (return None) rather than downcast bias.
            y_fp32_bias = ops._hybrid_cutlass(
                CODE_SPECS["t5"], a, None, xs, sa, s,
                bias=torch.full((64,), -1.001, dtype=torch.float32),
                residual=None, res_scale=1.0, out_dtype=torch.bfloat16, sign_out=None, rot_out=1,
            )
            self.assertIsNone(y_fp32_bias)

        # M2: Concurrent misses on the same tensor must not leak finalizers.
        ops.clear_caches()
        src = torch.ones(64, dtype=torch.float32)
        before = len(weakref.finalize._registry)
        for _ in range(10):
            barrier = threading.Barrier(2)

            def _worker():
                barrier.wait()
                ops._scaled_eff_scale(src, 0.5)

            t1 = threading.Thread(target=_worker)
            t2 = threading.Thread(target=_worker)
            t1.start()
            t2.start()
            t1.join()
            t2.join()
            ops.clear_caches()
        after = len(weakref.finalize._registry)
        self.assertLessEqual(after, before)

        # B2: Cyclic GC triggering _evict_half_scale while _HALF_SCALE_LOCK is held must not deadlock.
        import gc

        class _Node:
            pass

        ops.clear_caches()
        cyc_t = torch.ones(32, dtype=torch.float32)
        ops._scaled_eff_scale(cyc_t, 0.5)
        a_n, b_n = _Node(), _Node()
        a_n.other, b_n.other, a_n.t = b_n, a_n, cyc_t
        del cyc_t, a_n, b_n
        with ops._HALF_SCALE_LOCK:
            gc.collect()
        self.assertEqual(len(ops._HALF_SCALE_CACHE), 0)

        # B5: _add_residual preserves PyTorch 0-d scalar dtype promotion and FP64 precision.
        y_bf16 = torch.ones(4, dtype=torch.bfloat16)
        r_bf16 = -torch.ones(4, dtype=torch.bfloat16)
        res_0d = ops._add_residual(y_bf16, r_bf16, torch.tensor(1.001, dtype=torch.float32))
        self.assertEqual(res_0d.dtype, torch.bfloat16)
        torch.testing.assert_close(res_0d, torch.full((4,), 0.001, dtype=torch.bfloat16), atol=1e-4, rtol=1e-2)
        y_f64 = torch.ones(4, dtype=torch.float64)
        r_f64 = -torch.ones(4, dtype=torch.float64)
        res_f64 = ops._add_residual(y_f64, r_f64, 1.000000001)
        self.assertEqual(res_f64.dtype, torch.float64)
        self.assertGreater(res_f64[0].item(), 5e-10)

    def test_hybrid_multichunk_cancellation_and_misaligned_cuda(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
            self.skipTest("Requires SM80+ CUDA GPU")
        torch.manual_seed(17)
        m, n, k = 256, 256, 128
        for code in ("t4", "t5"):
            spec = CODE_SPECS[code]
            packed = _streams(code, n, k, "cuda")
            scale = torch.rand(n, device="cuda", dtype=torch.float16) + 0.5
            x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
            bias = torch.randn(n + 4, device="cuda", dtype=torch.bfloat16)[4:]  # 8B offset
            residual = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)

            # Force multi-chunk strided path via _CHUNK_BYTES
            old_chunk = ops._CHUNK_BYTES
            try:
                ops._CHUNK_BYTES = 16384  # forces 2 chunks for 256x128
                # M5: Zero-centred residual-free strided multi-chunk CUTLASS case.
                y_nores = ops.fitq_linear(x, packed, scale, code, spec.default_unit, 1, 1, None, None, bias=bias)
                w_nores = ops.fitq_dequantize(packed, scale, code, spec.default_unit, 1, 1, None, None, torch.float32)
                a_q0, xs_q0, _ = cuda_rt.fwht_quant_i8(x, None, 1, 0)
                ref_nores = ((a_q0.float() * xs_q0[:, None]) @ w_nores.T + bias.float()).to(torch.bfloat16)
                torch.testing.assert_close(y_nores.float(), ref_nores.float(), atol=5e-2, rtol=2e-2)
                for rscale in (1.001, torch.tensor(1.001, device="cuda", dtype=torch.float32),
                               torch.linspace(0.5, 1.5, n, device="cuda", dtype=torch.bfloat16)):
                    with self.subTest(code=code, rscale=type(rscale).__name__):
                        y = ops.fitq_linear(x, packed, scale, code, spec.default_unit, 1, 1, None, None,
                                            bias=bias, residual=residual, residual_scale=rscale)
                        w = ops.fitq_dequantize(packed, scale, code, spec.default_unit, 1, 1, None, None,
                                                torch.float32)
                        a_q, xs_q, _ = cuda_rt.fwht_quant_i8(x, None, 1, 0)
                        x_rec = a_q.float() * xs_q[:, None]
                        lin = (x_rec @ w.T + bias.float()).to(torch.bfloat16)
                        rs = rscale.float() if isinstance(rscale, torch.Tensor) else float(rscale)
                        ref = (residual.float() + lin.float() * rs).to(torch.bfloat16)
                        torch.testing.assert_close(y.float(), ref.float(), atol=5e-2, rtol=2e-2)
            finally:
                ops._CHUNK_BYTES = old_chunk

    def test_scale_cache_finalizer_no_leak_and_autograd_bypass(self):
        import gc
        import weakref

        ops.clear_caches()
        s = torch.ones(16)
        before = len(weakref.finalize._registry)
        for _ in range(200):
            ops._scaled_eff_scale(s, 0.5)
            s.add_(1.0)
        mid = len(weakref.finalize._registry)
        # Replacing an entry detaches its old finalizer, so at most 1 live finalizer exists for s.
        self.assertLessEqual(mid - before, 2)
        ops.clear_caches()
        after = len(weakref.finalize._registry)
        self.assertLessEqual(after, before)

        # M4: is_runtime_available() must return False when only an NVRTC-incompatible ptxas exists.
        from unittest.mock import MagicMock

        def _nvrtc_13_0(maj_ptr, min_ptr):
            maj_ptr._obj.value, min_ptr._obj.value = 13, 0
            return 0

        fake_nvrtc = MagicMock()
        fake_nvrtc.nvrtcVersion.side_effect = _nvrtc_13_0
        cuda_rt.is_runtime_available.cache_clear()
        try:
            with patch.object(cuda_rt, "_nvrtc", return_value=fake_nvrtc), \
                 patch.object(cuda_rt, "_ptxas_candidates", return_value=[Path("/fake/ptxas")]), \
                 patch("os.access", return_value=True), \
                 patch.object(cuda_rt, "_ptxas_release", return_value=(12, 8, "release 12.8")):
                if sys.platform == "linux":
                    self.assertFalse(cuda_rt.is_runtime_available())
        finally:
            cuda_rt.is_runtime_available.cache_clear()

        # Autograd-tracked scale must not be retained by the cache.
        sg = torch.ones(16, requires_grad=True)
        wref = weakref.ref(sg)
        out_sg = ops._scaled_eff_scale(sg, 0.5)
        del out_sg, sg
        gc.collect()
        self.assertIsNone(wref())

    def test_convert_strict_ldlq_and_coverage_stats(self):
        from unittest.mock import patch
        from safetensors.torch import save_file
        from fitq_comfy.encoder import FitqQuantizedMatrix
        from fitq_comfy.quantizer.convert import convert_checkpoint
        from scripts.quantize_minimax_h3 import quantize_minimax_h3

        def _fake_quantize(weight, code, *, H=None, rot_in=None, rot_out=1, beam=None, **_kw):
            spec = CODE_SPECS[code]
            n, k = weight.shape
            return FitqQuantizedMatrix(
                streams=torch.zeros((n // 16, k // 16 * spec.W), dtype=torch.int32),
                s_row=torch.ones(n, dtype=torch.float16),
                sign_in=None, sign_out=None,
                code=code, unit=spec.default_unit, rot_in=1, rot_out=1,
                sqnr_db=25.0, rel_err=0.05,
            )

        state = {
            "blocks.0.attn.qkv.weight": torch.randn(64, 64, dtype=torch.bfloat16),
            "blocks.0.mlp.fc1.weight": torch.randn(64, 64, dtype=torch.bfloat16),
        }
        h = torch.eye(64, dtype=torch.float32)
        with tempfile.TemporaryDirectory() as tmp, \
             patch("fitq_comfy.quantizer.convert.quantize_matrix", side_effect=_fake_quantize), \
             patch("scripts.quantize_minimax_h3.quantize_matrix", side_effect=_fake_quantize):
            src = Path(tmp) / "src.safetensors"
            dst = Path(tmp) / "dst.safetensors"
            save_file(state, src)

            # Partial Hessian dict without strict_ldlq -> 50% coverage reported cleanly.
            stats_partial = convert_checkpoint(
                src, dst, code="t4", beam=2, rot_in_max=64, hessians={"blocks.0.attn.qkv": h}
            )
            self.assertEqual(stats_partial["quantized_layers"], 2)
            self.assertEqual(stats_partial["ldlq_layers"], 1)
            self.assertEqual(stats_partial["rtn_fallback"], 1)
            self.assertAlmostEqual(stats_partial["hessian_coverage"], 50.0)

            # strict_ldlq=True with missing Hessian -> raises KeyError.
            with self.assertRaises(KeyError):
                convert_checkpoint(
                    src, dst, code="t4", beam=2, rot_in_max=64,
                    hessians={"blocks.0.attn.qkv": h}, strict_ldlq=True,
                )

            # strict_ldlq=True with empty Hessians -> raises ValueError.
            with self.assertRaises(ValueError):
                convert_checkpoint(src, dst, code="t4", beam=2, rot_in_max=64, strict_ldlq=True)

            # strict_ldlq=True with complete Hessians -> 100% coverage.
            stats_full = convert_checkpoint(
                src, dst, code="t4", beam=2, rot_in_max=64,
                hessians={"blocks.0.attn.qkv": h, "blocks.0.mlp.fc1": h}, strict_ldlq=True,
            )
            self.assertEqual(stats_full["ldlq_layers"], 2)
            self.assertEqual(stats_full["rtn_fallback"], 0)
            self.assertAlmostEqual(stats_full["hessian_coverage"], 100.0)

            # Sharded converter strict_ldlq enforcement + coverage reporting (H5).
            sharded_dst = Path(tmp) / "sharded_out"
            with self.assertRaises(KeyError):
                quantize_minimax_h3(
                    src, sharded_dst, fmt="fitq", code="t4", protect_edges=False,
                    hessians={"blocks.0.attn.qkv": h}, strict_ldlq=True, sharded=True,
                )
            s_full = quantize_minimax_h3(
                src, sharded_dst, fmt="fitq", code="t4", protect_edges=False,
                hessians={"blocks.0.attn.qkv": h, "blocks.0.mlp.fc1": h},
                strict_ldlq=True, sharded=True,
            )
            self.assertEqual(s_full["ldlq_layers"], 2)
            self.assertEqual(s_full["rtn_fallback"], 0)
            self.assertAlmostEqual(s_full["hessian_coverage_pct"], 100.0)

    def test_params_copy_from_recomputes_centered_scale_and_dynamic_patcher_clears(self):
        if importlib.util.find_spec("comfy") is None:
            checkout = Path(__file__).resolve().parents[2] / "ComfyUI"
            if not (checkout / "comfy" / "ops.py").exists():
                self.skipTest("Requires a ComfyUI installation")
            sys.path.insert(0, str(checkout))
            self.addCleanup(sys.path.remove, str(checkout))
        if importlib.util.find_spec("comfy_kitchen") is None:
            self.skipTest("Requires Comfy Kitchen")
        if not torch.cuda.is_available():
            from comfy.cli_args import args
            args.cpu = True
        from comfy import model_patcher
        from comfy_kitchen.tensor.base import QuantizedTensor
        from fitq_comfy.layout import FITQLayout

        # H4: Params.copy_from recomputes eff_scale_centered even if src had stale centered scale.
        scale_src = torch.ones(64, dtype=torch.float16) * 2.0
        eff_src = scale_src.float() * 0.5
        stale_c = torch.zeros_like(eff_src)
        p_src = FITQLayout.Params(
            scale_src, torch.bfloat16, (64, 64), "t4", 0.5, 1, 1, None, None,
            eff_src, False, None, stale_c, eff_src._version,
        )
        scale_dst = torch.ones(64, dtype=torch.float16)
        eff_dst = scale_dst.float() * 0.5
        p_dst = FITQLayout.Params(
            scale_dst, torch.bfloat16, (64, 64), "t4", 0.5, 1, 1, None, None,
            eff_dst, False, None, ops.centered_eff_scale("t4", eff_dst), eff_dst._version,
        )
        p_dst.copy_from(p_src)
        torch.testing.assert_close(p_dst.eff_scale_centered, eff_src * 0.5)
        self.assertEqual(p_dst.eff_scale_version, p_dst.eff_scale._version)

        # H4: Params.clone() refreshes eff_scale_version so mutating the clone cannot hit a stale version.
        eff_src.mul_(2.0)  # bumps version to 1
        p_v1 = FITQLayout.Params(
            scale_src, torch.bfloat16, (64, 64), "t4", 0.5, 1, 1, None, None,
            eff_src, False, None, ops.centered_eff_scale("t4", eff_src), eff_src._version,
        )
        p_cloned = p_v1.clone()
        self.assertEqual(p_cloned.eff_scale_version, p_cloned.eff_scale._version)
        p_cloned.eff_scale.mul_(3.0)
        self.assertNotEqual(p_cloned.eff_scale_version, p_cloned.eff_scale._version)

        # B1: Device migration (qt.to('meta'), empty_like, params.to_device) must work cleanly.
        qt_mig = QuantizedTensor(_streams("t4", 64, 64), "FITQLayout", p_v1)
        qt_meta = qt_mig.to("meta")
        self.assertTrue(qt_meta.is_meta)
        p_cpu = p_v1.to_device(torch.device("cpu"))
        self.assertEqual(p_cpu.eff_scale_version, p_cpu.eff_scale._version)
        torch.testing.assert_close(p_cpu.eff_scale_centered, p_cpu.eff_scale * 0.5)

        # H4: FITQLayout.linear_input_act() under inference_mode() must NOT return stale centered scale after mutation.
        captured_ws = []

        def _cap_cutlass(a, b, xs, ws, out, **_kw):
            captured_ws.append(ws.clone())
            out.zero_()
            return True

        with torch.inference_mode():
            eff_inf = torch.ones(64, dtype=torch.float32)
            p_inf = FITQLayout.Params(
                torch.ones(64, dtype=torch.float16), torch.bfloat16, (64, 64),
                "t4", 1.0, 1, 1, None, None, eff_inf, False, None, eff_inf * 0.5, None,
            )
            qt_inf = QuantizedTensor(_streams("t4", 64, 64), "FITQLayout", p_inf)
            eff_inf.mul_(2.0)
            ops.clear_caches()
            with patch.object(ops, "_can_use_cuda", return_value=True), \
                 patch.object(cuda_rt, "has_cutlass_int8", return_value=True), \
                 patch.object(cuda_rt, "fwht_quant_i8", return_value=(
                     torch.ones(256, 64, dtype=torch.int8), torch.ones(256), torch.zeros(256, dtype=torch.int32)
                 )), \
                 patch.object(cuda_rt, "dequant_s8_centered", return_value=None), \
                 patch.object(cuda_rt, "cutlass_int8_dequant", side_effect=_cap_cutlass):
                FITQLayout.linear_input_act(qt_inf, torch.ones(256, 64, dtype=torch.bfloat16))
            self.assertEqual(len(captured_ws), 1)
            torch.testing.assert_close(captured_ws[0], torch.ones(64, dtype=torch.float32))

        # M3: ModelPatcherDynamic.partially_unload wrapper clears caches even on exception path.
        from fitq_comfy.comfy_bridge import install_comfy_fitq
        install_comfy_fitq()
        dyn_cls = getattr(model_patcher, "ModelPatcherDynamic", None)
        if dyn_cls is not None and "partially_unload" in dyn_cls.__dict__:
            self.assertTrue(getattr(dyn_cls.partially_unload, "_fitq_cache_wrapped", False))
            s = torch.ones(16)
            ops._scaled_eff_scale(s, 0.5)
            self.assertGreater(len(ops._HALF_SCALE_CACHE), 0)
            dummy = object.__new__(dyn_cls)
            try:
                dyn_cls.partially_unload(dummy, torch.device("cpu"))
            except Exception:
                pass
            self.assertEqual(len(ops._HALF_SCALE_CACHE), 0)
