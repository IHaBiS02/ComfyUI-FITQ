"""CPU-safe unit tests for MiniMax-H3 & MiniMax-H3-Image Asymmetric Block LDLQ (GPTAQ)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile

FITQ_DIR = Path(__file__).resolve().parents[1]
COMFY_DIR = FITQ_DIR.parent / "ComfyUI"
sys.argv = ["main.py", "--cpu"]
if str(COMFY_DIR) not in sys.path:
    sys.path.insert(0, str(COMFY_DIR))
if str(FITQ_DIR) not in sys.path:
    sys.path.insert(0, str(FITQ_DIR))

import torch
from safetensors import safe_open
from safetensors.torch import save_file

import comfy.options
comfy.options.enable_args_parsing()
import comfy.ldm.minimax.model as mm_h3
import comfy.model_detection as md
import comfy.ops as comfy_ops

from scripts.quantize_minimax_h3 import quantize_minimax_h3
from scripts.quantize_minimax_h3_gptaq import (
    _block_forward_fp,
    _inspect_h3_checkpoint,
    _load_samples_file,
    _validate_samples,
    quantize_minimax_h3_gptaq,
)


def _make_rope_table(seq: int, rot_dim: int = 48, dtype=torch.bfloat16) -> torch.Tensor:
    torch.manual_seed(7)
    ang = torch.randn(seq, rot_dim, dtype=torch.float32) * 0.5
    ang[:, rot_dim // 2 :] = ang[:, : rot_dim // 2]
    return mm_h3.rope_rotation_table(ang, dtype)


def test_block_forward_parity_with_comfyui():
    """Verify _block_forward_fp matches ComfyUI's real MiniMaxH3 DiTBlock.forward."""
    torch.manual_seed(42)
    hidden, heads, head_dim, ffn, t_dim = 256, 4, 64, 512, 128
    seq = 12
    for use_curves in (False, True):
        adaln_dtype = torch.float32 if use_curves else torch.bfloat16
        blk = mm_h3.DiTBlock(
            hidden, heads, head_dim, ffn, t_dim,
            eps=1e-5, qk_eps=1e-5,
            apply_silu=not use_curves, adaln_dtype=adaln_dtype,
            gate_compress=True, dtype=torch.bfloat16, device="cpu",
            operations=comfy_ops.disable_weight_init,
        )
        # Initialize non-zero weights (disable_weight_init leaves uninitialized memory)
        blk.requires_grad_(False)
        for p in blk.parameters():
            torch.nn.init.normal_(p, mean=0.0, std=0.02)

        x = torch.randn(seq, hidden, dtype=torch.bfloat16)
        t_emb = torch.randn(2, t_dim, dtype=adaln_dtype)
        per_tok = torch.tensor([0, 3, 0, 3], dtype=torch.long)
        mod_segments = [(0, 4, 1), (4, 8, 2), (8, 12, per_tok)]
        rope = _make_rope_table(seq, rot_dim=48, dtype=torch.bfloat16)

        with torch.inference_mode():
            ref = blk(x.clone(), t_emb, mod_segments, rope)
            bw = {
                "norm1_w": blk.norm1.weight,
                "norm2_w": blk.norm2.weight,
                "q_norm_w": blk.attn.q_norm.weight,
                "k_norm_w": blk.attn.k_norm.weight,
                "adaln_w": blk.adaln_proj.linear.weight,
                "adaln_b": blk.adaln_proj.linear.bias,
                "qkv_w": blk.attn.qkv_proj.weight,
                "out_w": blk.attn.out_proj.weight,
                "fc1_w": blk.mlp.fc1.weight,
                "fc2_w": blk.mlp.fc2.weight,
            }
            got = _block_forward_fp(
                x.clone(), t_emb, mod_segments, rope, bw,
                hidden=hidden, heads=heads, head_dim=head_dim, apply_silu=not use_curves,
            )
        max_diff = (ref.float() - got.float()).abs().max().item()
        assert max_diff < 5e-2, f"use_curves={use_curves} max_diff={max_diff}"
    print("PASS: test_block_forward_parity_with_comfyui")


def _build_synthetic_checkpoint(path: Path, *, audio: bool, use_curves: bool, pdd_steps: int = 1) -> tuple[dict, list[dict]]:
    torch.manual_seed(123)
    hidden, heads, head_dim, ffn, t_dim = 256, 4, 64, 512, 128
    num_layers = 4
    kwargs = dict(
        hidden_size=hidden, num_layers=num_layers, token_refiner_num_layers=1,
        num_attention_heads=heads, attention_head_dim=head_dim, ffn_hidden_size=ffn,
        latents_dim=24, patch_size=(1, 2, 2), text_dim=128,
        timestep_input_dim=64, time_embed_hidden_size=hidden, time_embed_dim=t_dim,
        rope_inv_freq_len=8, adaln_curve_grid=64 if use_curves else None,
        gate_compress=audio, pdd_steps=pdd_steps,
        dtype=torch.bfloat16, device="cpu", operations=comfy_ops.disable_weight_init,
    )
    if audio:
        model = mm_h3.MiniMaxH3Model(audio_latents_dim=32, **kwargs)
    else:
        model = mm_h3.MiniMaxH3ImageModel(pdd_sigmas=[1.0, 0.0], **kwargs)

    for p in model.parameters():
        torch.nn.init.normal_(p, mean=0.0, std=0.02)
    for b in model.buffers():
        torch.nn.init.uniform_(b, 0.01, 0.5)

    meta = {}
    if pdd_steps > 1:
        meta["config"] = json.dumps({"transformer": {"pdd_steps": pdd_steps}})
    save_file(model.state_dict(), str(path), metadata=meta)

    adaln_dtype = torch.float32 if use_curves else torch.bfloat16
    samples = []
    for i in range(2):
        seq = 16
        samples.append({
            "h": torch.randn(seq, hidden, dtype=torch.bfloat16),
            "t_emb": torch.randn(2, t_dim, dtype=adaln_dtype),
            "mod_segments": [(0, 6, 1), (6, 16, 0)],
            "rope_freqs": _make_rope_table(seq, rot_dim=48, dtype=torch.bfloat16),
        })
    return meta, samples


def test_end_to_end_video_and_image_both_formats():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        cases = [
            ("video_pdd4", True, False, 4, "minimax_h3"),
            ("image_curves", False, True, 1, "minimax_h3_image"),
        ]
        for tag, audio, use_curves, pdd_steps, exp_arch in cases:
            src = tmp / f"{tag}_bf16.safetensors"
            _, samples = _build_synthetic_checkpoint(src, audio=audio, use_curves=use_curves, pdd_steps=pdd_steps)
            info = _inspect_h3_checkpoint(src)
            assert info["arch"] == exp_arch, info
            assert info["use_adaln_curves"] == use_curves

            # Test v1 sample envelope roundtrip + rejection
            sp = tmp / f"{tag}_samples.pt"
            torch.save({
                "meta": {
                    "version": 1, "arch": exp_arch, "source_name": src.name,
                    "hidden_dim": info["hidden"], "num_blocks": info["num_blocks"],
                    "use_adaln_curves": use_curves,
                },
                "samples": samples,
            }, sp)
            loaded = _load_samples_file(
                sp, hidden=info["hidden"], head_dim=info["head_dim"],
                expected_arch=exp_arch, expected_num_blocks=info["num_blocks"],
                expected_curves=use_curves,
            )
            assert len(loaded) == 2

            fmts = ("fitq", "int8_convrot") if torch.cuda.is_available() else ("int8_convrot",)
            for fmt in fmts:
                out = tmp / f"{tag}_{fmt}.safetensors"
                res = quantize_minimax_h3_gptaq(
                    src, out, loaded,
                    fmt=fmt, preset="balanced", beam=8, group_size=256,
                    protect_edges=True, alpha=0.50, damp=0.01, gptaq_damp=0.05,
                    max_rel_shift=0.35, device="cuda" if torch.cuda.is_available() else "cpu",
                )
                # 2 middle blocks * (4 or 5 linears depending on to_gate_compress)
                exp_layers = 2 * (5 if audio else 4)
                assert res["quantized_layers"] == exp_layers, (tag, fmt, res)

                sd = {}
                with safe_open(out, framework="pt", device="cpu") as f:
                    out_meta = f.metadata() or {}
                    for k in f.keys():
                        sd[k] = f.get_tensor(k)

                # Metadata preservation (PDD config!)
                if pdd_steps > 1:
                    assert "config" in out_meta
                    assert json.loads(out_meta["config"])["transformer"]["pdd_steps"] == pdd_steps

                # Edge blocks stay BF16; middle blocks quantized
                assert "blocks.0.attn.qkv_proj.comfy_quant" not in sd
                assert "blocks.3.attn.qkv_proj.comfy_quant" not in sd
                assert "blocks.1.attn.qkv_proj.comfy_quant" in sd
                assert "blocks.2.mlp.fc2.comfy_quant" in sd
                if audio:
                    assert "blocks.1.attn.to_gate_compress.comfy_quant" in sd

                # FP32 islands preserved
                assert sd["video_patch_proj.weight"].dtype == torch.float32
                assert sd["final_layer.video_out.weight"].dtype == torch.float32
                if use_curves:
                    assert sd["adaln_t_table"].dtype == torch.float32

                # ComfyUI model_detection succeeds cleanly (blocks.0 is BF16 + metadata preserved)
                cfg = md.detect_unet_config(sd, "", metadata=out_meta)
                assert cfg is not None, (tag, fmt)
                assert cfg["image_model"] == exp_arch
                assert cfg["num_layers"] == 4
                assert cfg["hidden_size"] == 256
                assert cfg["num_attention_heads"] == 4
                assert cfg["ffn_hidden_size"] == 512
                assert cfg["latents_dim"] == 24
                if audio:
                    assert cfg["audio_latents_dim"] == 32
                    assert cfg["gate_compress"] is True
                if use_curves:
                    assert cfg["adaln_curve_grid"] == 64

    print("PASS: test_end_to_end_video_and_image_both_formats")


def test_sample_validation_rejects_bad_inputs():
    good = [{
        "h": torch.randn(8, 256, dtype=torch.bfloat16),
        "t_emb": torch.randn(2, 128, dtype=torch.bfloat16),
        "mod_segments": [(0, 8, 0)],
        "rope_freqs": _make_rope_table(8, rot_dim=48),
    }]
    _validate_samples(good, hidden=256, head_dim=64)

    bad_cases = [
        # Wrong hidden dim
        [{"h": torch.randn(8, 128, dtype=torch.bfloat16), "t_emb": good[0]["t_emb"], "mod_segments": [(0, 8, 0)], "rope_freqs": good[0]["rope_freqs"]}],
        # Out-of-bounds segment
        [{"h": good[0]["h"], "t_emb": good[0]["t_emb"], "mod_segments": [(0, 9, 0)], "rope_freqs": good[0]["rope_freqs"]}],
        # Out-of-bounds mod row
        [{"h": good[0]["h"], "t_emb": good[0]["t_emb"], "mod_segments": [(0, 8, 99)], "rope_freqs": good[0]["rope_freqs"]}],
        # Bad rope seq len
        [{"h": good[0]["h"], "t_emb": good[0]["t_emb"], "mod_segments": [(0, 8, 0)], "rope_freqs": _make_rope_table(4, rot_dim=48)}],
    ]
    for bc in bad_cases:
        try:
            _validate_samples(bc, hidden=256, head_dim=64)
            raise AssertionError("Expected ValueError")
        except ValueError:
            pass
    print("PASS: test_sample_validation_rejects_bad_inputs")


def test_rtn_script_preserves_pdd_metadata():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        src = tmp / "pdd_src.safetensors"
        out = tmp / "pdd_out.safetensors"
        _build_synthetic_checkpoint(src, audio=True, use_curves=False, pdd_steps=4)
        quantize_minimax_h3(src, out, fmt="int8_convrot", group_size=256, protect_edges=True)
        with safe_open(out, framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
        assert "config" in meta, meta
        assert json.loads(meta["config"])["transformer"]["pdd_steps"] == 4
    print("PASS: test_rtn_script_preserves_pdd_metadata")


if __name__ == "__main__":
    test_block_forward_parity_with_comfyui()
    test_end_to_end_video_and_image_both_formats()
    test_sample_validation_rejects_bad_inputs()
    test_rtn_script_preserves_pdd_metadata()
    print("ALL MINIMAX-H3 GPTAQ TESTS PASSED!")
