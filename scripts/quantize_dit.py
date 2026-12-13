#!/usr/bin/env python3
"""Convert an Anima, MOSS-Image, Krea2, or generic DiT checkpoint to FITQ."""
import argparse
import json
import logging
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from fitq_comfy.quantizer.calibrate import HessianDir
from fitq_comfy.quantizer.convert import convert_checkpoint
from fitq_comfy.quantizer.dit_profiles import PRESETS
from fitq_comfy.spec import CODE_SPECS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--preset", choices=PRESETS, default="balanced")
    selection.add_argument("--code", choices=CODE_SPECS)
    selection.add_argument("--auto-budget", action="store_true",
                           help="Allocate per-layer FITQ codes via 2-point sensitivity to hit --target-bpw")
    parser.add_argument("--target-bpw", type=float, default=4.0,
                        help="Target average FITQ bits/weight when --auto-budget is set (default: 4.0)")
    parser.add_argument("--code-map", type=Path, default=None,
                        help="Optional JSON mapping layer keys to FITQ codes (overrides preset)")
    parser.add_argument("--rot-in-max", type=int, default=1024)
    parser.add_argument("--rot-out", type=int, default=1)
    parser.add_argument("--beam", type=int, choices=range(1, 2049), metavar="1..2048")
    parser.add_argument("--hessians", type=Path, help="Optional Hessian directory or torch.save dict for LDLQ")
    parser.add_argument("--h-outs", type=Path, default=None,
                        help="Optional output Hessian directory/dict for two-sided wavefront LDLQ")
    parser.add_argument("--strict-ldlq", action="store_true",
                        help="Fail immediately if any quantized layer is missing a matching Hessian")
    parser.add_argument("--cholesky-dtype", choices=["auto", "fp64", "fp32"], default="auto",
                        help="Cholesky precision policy for LDLQ (default: auto)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    def _load_h(path):
        if path is None:
            return None
        return HessianDir(path) if path.is_dir() else torch.load(path, map_location="cpu", weights_only=True, mmap=True)

    hessians = _load_h(args.hessians)
    h_outs = _load_h(args.h_outs)
    code_map = None
    if args.code_map is not None:
        raw = json.loads(args.code_map.read_text(encoding="utf-8"))
        code_map = raw["code_map"] if isinstance(raw, dict) and "code_map" in raw else raw
    convert_checkpoint(args.source, args.destination, preset=args.preset, code=args.code,
                       code_map=code_map, auto_budget=args.auto_budget, target_bpw=args.target_bpw,
                       rot_in_max=args.rot_in_max, rot_out=args.rot_out, beam=args.beam,
                       hessians=hessians, h_outs=h_outs, strict_ldlq=args.strict_ldlq,
                       cholesky_dtype=args.cholesky_dtype)


if __name__ == "__main__":
    main()
