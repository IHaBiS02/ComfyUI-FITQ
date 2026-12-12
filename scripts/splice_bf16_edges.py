#!/usr/bin/env python3
"""Replace FITQ layers that dit_profiles keeps exact with original BF16 tensors from source."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from fitq_comfy.quantizer.dit_profiles import count_blocks, detect_architecture, select_code


def main():
    fitq_path, src_path, out_path = map(Path, sys.argv[1:4])
    with safe_open(src_path, framework="pt", device="cpu") as fsrc:
        src_keys = list(fsrc.keys())
        arch = detect_architecture(src_keys)
        nb = count_blocks(src_keys, arch)
        keep_exact = set()
        for k in src_keys:
            if k.endswith(".weight") and len(fsrc.get_slice(k).get_shape()) == 2:
                if select_code(k, tuple(fsrc.get_slice(k).get_shape()), arch, preset="balanced", num_blocks=nb) is None:
                    keep_exact.add(k.removesuffix(".weight"))

        out = {}
        with safe_open(fitq_path, framework="pt", device="cpu") as fq:
            meta = fq.metadata() or {}
            for k in fq.keys():
                layer = k.rsplit(".", 1)[0] if "." in k else ""
                if layer in keep_exact and k.endswith((".weight", ".weight_scale", ".weight_sign_in", ".weight_sign_out", ".comfy_quant")):
                    continue
                out[k] = fq.get_tensor(k)
        spliced = 0
        for layer in sorted(keep_exact):
            wk = f"{layer}.weight"
            if wk in src_keys and wk not in out:
                out[wk] = fsrc.get_tensor(wk).to(torch.bfloat16).contiguous()
                spliced += 1
    save_file(out, str(out_path), metadata=meta)
    print(f"Spliced {spliced} BF16 edge layers -> {out_path} ({out_path.stat().st_size / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
