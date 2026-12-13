#!/usr/bin/env python3
"""Streaming merger for Lakonik/pi-H3 (2-step / 4-step) adapters into ComfyUI MiniMax-H3 BF16.

Streams the base BF16 checkpoint (`minimax_h3_fl2va_pruned_bf16.safetensors`) tensor-by-tensor
so peak host RAM stays < 4 GiB, applying the exact `Lakonik/ComfyUI-piFlow` mapping:
  - Non-LoRA adapter weights (`adaln_proj.linear.weight`, `final_layer.*`) replace base tensors
    (preserving each base tensor's original dtype, e.g. FP32 final heads / BF16 adaln_proj).
  - Diffusers LoRA pairs (`attn.to_out.0`, `ff.net.0.proj`, `ff.net.2`) merge in FP32 with
    `swap_scale_shift(lora_B)` on `ff.net.0.proj -> mlp.fc1` (matching ComfyUI's SwiGLU order).
  - Preserves base header metadata and attaches adapter `policy_config` metadata.

Supports both Diffusers-format (`Lakonik/pi-H3/pi_h3_1_5_{2,4}step_adapter/diffusion_pytorch_model.safetensors`)
and ComfyUI-named non-DWD adapters.
"""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

FITQ_DIR = Path(__file__).resolve().parents[1]
if str(FITQ_DIR) not in sys.path:
    sys.path.insert(0, str(FITQ_DIR))

from safetensors import safe_open
import torch

from fitq_comfy.quantizer.convert import _StreamWriter

_LORA_SUFFIXES = (
    (".lora_A.weight", ".lora_B.weight"),
    (".lora_A.default.weight", ".lora_B.default.weight"),
    (".lora_down.weight", ".lora_up.weight"),
)


def _swap_scale_shift(t: torch.Tensor) -> torch.Tensor:
    """Swap the two halves of dim=0 (matches comfy.utils.swap_scale_shift for SwiGLU fc1)."""
    a, b = t.chunk(2, dim=0)
    return torch.cat((b, a), dim=0)


def _build_diffusers_to_comfy_map(num_layers: int = 50) -> dict[str, tuple[str, bool]]:
    """Return {diffusers_key: (comfy_key, needs_swap_scale_shift)} for MiniMax-H3."""
    kmap: dict[str, tuple[str, bool]] = {
        "proj_in.weight": ("video_patch_proj.weight", False),
        "proj_in.bias": ("video_patch_proj.bias", False),
        "audio_proj_in.weight": ("audio_patch_proj.weight", False),
        "audio_proj_in.bias": ("audio_patch_proj.bias", False),
        "context_embedder.weight": ("condition_proj.weight", False),
        "context_embedder.bias": ("condition_proj.bias", False),
        "time_embedder.table": ("adaln_t_table", False),
        "token_refiner.final_norm.weight": ("token_refiner.final_norm.weight", False),
        "norm_out.norm.weight": ("final_layer.norm.weight", False),
        "norm_out.linear.weight": ("final_layer.adaln_proj.linear.weight", False),
        "norm_out.linear.bias": ("final_layer.adaln_proj.linear.bias", False),
        "norm_out.folded_bias": ("final_layer.adaln_proj.linear.bias", False),
        "proj_out.weight": ("final_layer.video_out.weight", False),
        "proj_out.bias": ("final_layer.video_out.bias", False),
        "audio_proj_out.weight": ("final_layer.audio_out.weight", False),
        "audio_proj_out.bias": ("final_layer.audio_out.bias", False),
    }
    for i in range(num_layers):
        pf = f"transformer_blocks.{i}"
        pt = f"blocks.{i}"
        kmap[f"{pf}.norm1.weight"] = (f"{pt}.norm1.weight", False)
        kmap[f"{pf}.norm2.weight"] = (f"{pt}.norm2.weight", False)
        kmap[f"{pf}.attn.norm_q.weight"] = (f"{pt}.attn.q_norm.weight", False)
        kmap[f"{pf}.attn.norm_k.weight"] = (f"{pt}.attn.k_norm.weight", False)
        kmap[f"{pf}.attn.to_out.0.weight"] = (f"{pt}.attn.out_proj.weight", False)
        kmap[f"{pf}.ff.net.0.proj.weight"] = (f"{pt}.mlp.fc1.weight", True)
        kmap[f"{pf}.ff.net.2.weight"] = (f"{pt}.mlp.fc2.weight", False)
        kmap[f"{pf}.adaln_proj.linear.weight"] = (f"{pt}.adaln_proj.linear.weight", False)
        kmap[f"{pf}.adaln_proj.linear.bias"] = (f"{pt}.adaln_proj.linear.bias", False)
        kmap[f"{pf}.adaln_proj.folded_bias"] = (f"{pt}.adaln_proj.linear.bias", False)
    return kmap


def merge_pi_h3_adapter(
    *,
    base_path: Path,
    adapter_path: Path,
    out_path: Path,
    strength: float = 1.0,
    device: str = "cuda",
) -> dict:
    t0 = time.perf_counter()
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")

    with safe_open(str(base_path), framework="pt", device="cpu") as base_f:
        base_meta = dict(base_f.metadata() or {})
        base_keys = list(base_f.keys())
        base_key_set = set(base_keys)
        num_layers = sum(k.startswith("blocks.") and k.endswith(".norm1.weight") for k in base_keys)
        if num_layers == 0:
            raise ValueError(f"Could not detect MiniMax-H3 blocks.* in {base_path}")
        diff_map = _build_diffusers_to_comfy_map(num_layers)

        with safe_open(str(adapter_path), framework="pt", device="cpu") as ad_f:
            ad_meta = dict(ad_f.metadata() or {})
            ad_keys = list(ad_f.keys())

            if any(k.startswith("dwd_") for k in ad_keys):
                raise ValueError(
                    f"{adapter_path.name} is a DWD adapter containing dwd_pixel_refiner/dwd_norm_out "
                    "modules that are not part of base MiniMax-H3. Use the non-DWD adapter "
                    "(e.g. pi_h3_1_5_4step_adapter/diffusion_pytorch_model.safetensors) for base merging."
                )

            # Parse adapter keys into replacements and LoRA pairs keyed by ComfyUI weight key
            replacements: dict[str, tuple[str, bool]] = {}
            lora_pairs: dict[str, tuple[str, str, str | None, bool]] = {}
            consumed_ad_keys: set[str] = set()

            # 1. Match LoRA pairs
            ad_key_set = set(ad_keys)
            for k in ad_keys:
                for suf_a, suf_b in _LORA_SUFFIXES:
                    if k.endswith(suf_a):
                        stem = k[: -len(suf_a)]
                        kb = stem + suf_b
                        if kb not in ad_key_set:
                            raise ValueError(f"Missing LoRA B key {kb} for {k}")
                        ka_alpha = stem + ".alpha" if (stem + ".alpha") in ad_key_set else None
                        weight_key_raw = stem + ".weight"
                        if weight_key_raw in diff_map:
                            target_k, swap_fc1 = diff_map[weight_key_raw]
                        elif weight_key_raw in base_key_set:
                            target_k, swap_fc1 = weight_key_raw, False
                        else:
                            raise ValueError(f"Unmapped pi-H3 LoRA key: {k}")
                        lora_pairs[target_k] = (k, kb, ka_alpha, swap_fc1)
                        consumed_ad_keys.update([k, kb])
                        if ka_alpha is not None:
                            consumed_ad_keys.add(ka_alpha)
                        break

            # 2. Match full-tensor replacement keys
            for k in ad_keys:
                if k in consumed_ad_keys:
                    continue
                if k in diff_map:
                    target_k, swap_fc1 = diff_map[k]
                elif k in base_key_set:
                    target_k, swap_fc1 = k, False
                else:
                    raise ValueError(f"Unmapped pi-H3 adapter key: {k}")
                if target_k not in base_key_set:
                    raise ValueError(f"Mapped pi-H3 target key {target_k} not found in {base_path.name}")
                replacements[target_k] = (k, swap_fc1)
                consumed_ad_keys.add(k)

            assert len(consumed_ad_keys) == len(ad_keys), (
                f"Unconsumed adapter keys: {set(ad_keys) - consumed_ad_keys}"
            )
            logging.info(
                "Merging %s into %s: %d LoRA pairs + %d direct replacements (strength=%.3f, dev=%s)",
                adapter_path.name, base_path.name, len(lora_pairs), len(replacements), strength, dev,
            )

            out_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_dir = Path(tempfile.mkdtemp(dir=out_path.parent, prefix=".pi-h3-merge-"))
            payload = (tmp_dir / "payload").open("w+b")
            writer = _StreamWriter(payload)

            merged_meta = dict(base_meta)
            for mk, mv in ad_meta.items():
                merged_meta[mk] = mv
            merged_meta["pi_h3_merged_adapter"] = adapter_path.name
            merged_meta["pi_h3_merge_strength"] = str(strength)

            try:
                replaced_cnt = 0
                lora_cnt = 0
                for k in base_keys:
                    base_t = base_f.get_tensor(k)
                    if k in replacements:
                        ad_k, swap_fc1 = replacements[k]
                        rep_t = ad_f.get_tensor(ad_k)
                        if swap_fc1:
                            rep_t = _swap_scale_shift(rep_t)
                        if tuple(rep_t.shape) != tuple(base_t.shape):
                            raise ValueError(
                                f"Shape mismatch replacing {k}: base {tuple(base_t.shape)} vs adapter {tuple(rep_t.shape)}"
                            )
                        writer.write(k, rep_t.to(dtype=base_t.dtype).contiguous())
                        replaced_cnt += 1
                    elif k in lora_pairs:
                        ka, kb, k_alpha, swap_fc1 = lora_pairs[k]
                        ta = ad_f.get_tensor(ka).to(device=dev, dtype=torch.float32)
                        tb = ad_f.get_tensor(kb).to(device=dev, dtype=torch.float32)
                        if swap_fc1:
                            tb = _swap_scale_shift(tb)
                        rank = int(ta.shape[0])
                        alpha = float(ad_f.get_tensor(k_alpha).item()) if k_alpha is not None else float(rank)
                        scale = float(strength) * (alpha / max(1, rank))
                        w = base_t.to(device=dev, dtype=torch.float32)
                        w.addmm_(tb, ta, alpha=scale)
                        writer.write(k, w.to(device="cpu", dtype=base_t.dtype).contiguous())
                        del ta, tb, w
                        lora_cnt += 1
                    else:
                        writer.write(k, base_t)

                out_tmp = tmp_dir / out_path.name
                writer.finish(out_tmp, merged_meta)
                os.replace(out_tmp, out_path)
            finally:
                payload.close()
                shutil.rmtree(tmp_dir, ignore_errors=True)

    elapsed_s = time.perf_counter() - t0
    size_gib = out_path.stat().st_size / (1024 ** 3)
    logging.info(
        "Merged checkpoint saved: %s (%.3f GiB, %d LoRA merged, %d replaced) in %.1fs",
        out_path.name, size_gib, lora_cnt, replaced_cnt, elapsed_s,
    )
    return {
        "base": base_path.name,
        "adapter": adapter_path.name,
        "output": out_path.name,
        "lora_merged": lora_cnt,
        "replaced": replaced_cnt,
        "strength": strength,
        "file_gib": round(size_gib, 3),
        "elapsed_s": round(elapsed_s, 1),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser(description="Merge Lakonik/pi-H3 adapter into ComfyUI MiniMax-H3 BF16")
    ap.add_argument("--base", type=Path, required=True, help="Base minimax_h3_fl2va_pruned_bf16.safetensors")
    ap.add_argument("--adapter", type=Path, required=True, help="pi-H3 non-DWD adapter safetensors")
    ap.add_argument("--out", type=Path, required=True, help="Output merged BF16 safetensors")
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    merge_pi_h3_adapter(
        base_path=args.base,
        adapter_path=args.adapter,
        out_path=args.out,
        strength=args.strength,
        device=args.device,
    )


if __name__ == "__main__":
    main()
