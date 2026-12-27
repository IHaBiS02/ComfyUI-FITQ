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
    parser.add_argument("--fitq-version", type=int, choices=(1, 2), default=None,
                        help="FITQ format version (1=t2..t6 FP16 scales, 2=fq0p5..fq6 FP32 scales; auto-inferred from --code/--code-map)")
    parser.add_argument("--target-bpw", type=float, default=4.0,
                        help="Target average FITQ bits/weight when --auto-budget is set (default: 4.0)")
    parser.add_argument("--allowed-codes", type=str, default=None,
                        help="Optional comma-separated allowed FITQ codes for --auto-budget (e.g. fq2,fq2p5,fq3,fq4,fq5,fq6)")
    parser.add_argument("--save-code-map", type=Path, default=None,
                        help="Optional path to save the --auto-budget code map and sensitivity summary JSON")
    parser.add_argument("--code-map", type=Path, default=None,
                        help="Optional JSON mapping layer keys to FITQ codes (overrides preset)")
    parser.add_argument("--rot-in-max", type=int, default=1024)
    parser.add_argument("--rot-out", type=int, default=1)
    parser.add_argument("--beam", type=int, choices=range(1, 2049), metavar="1..2048")
    parser.add_argument("--starts", type=int, choices=(1, 2, 4), default=1,
                        help="Multi-start cyclic shifts for FITQ 2.0 encoder (1, 2, or 4; default: 1)")
    parser.add_argument("--a8-block-size", type=int, default=None,
                        help="Optional Block-b_a8 dynamic INT8 activation block size (e.g. 128 for FITQ 2.0)")
    parser.add_argument("--srow-refit", action="store_true",
                        help="Post-encode least-squares row scale refit")
    parser.add_argument("--energy-preserve-srow", action="store_true",
                        help="Post-encode energy-preserving row scale refit")
    parser.add_argument("--no-protect-anima-edges", action="store_true",
                        help="Disable keeping Anima blocks 0, 27, and early MLPs 1..3 in BF16")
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
    allowed_codes = (
        tuple(c.strip() for c in args.allowed_codes.split(",") if c.strip())
        if args.allowed_codes else None
    )
    convert_checkpoint(args.source, args.destination, preset=args.preset, code=args.code,
                       code_map=code_map, fitq_version=args.fitq_version,
                       auto_budget=args.auto_budget, target_bpw=args.target_bpw,
                       allowed_codes=allowed_codes, save_code_map=args.save_code_map,
                       rot_in_max=args.rot_in_max, rot_out=args.rot_out, beam=args.beam,
                       starts=args.starts, a8_block_size=args.a8_block_size,
                       srow_refit=args.srow_refit, energy_preserve_srow=args.energy_preserve_srow,
                       protect_anima_edges=not args.no_protect_anima_edges,
                       hessians=hessians, h_outs=h_outs, strict_ldlq=args.strict_ldlq,
                       cholesky_dtype=args.cholesky_dtype)


if __name__ == "__main__":
    main()
