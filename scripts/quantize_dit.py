#!/usr/bin/env python3
"""Convert an Anima, MOSS-Image, Krea2, or generic DiT checkpoint to FITQ."""
import argparse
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
    parser.add_argument("--rot-in-max", type=int, default=1024)
    parser.add_argument("--rot-out", type=int, default=1)
    parser.add_argument("--beam", type=int, choices=range(1, 129), metavar="1..128")
    parser.add_argument("--hessians", type=Path, help="Optional Hessian directory or torch.save dict for LDLQ")
    parser.add_argument("--strict-ldlq", action="store_true",
                        help="Fail immediately if any quantized layer is missing a matching Hessian")
    parser.add_argument("--cholesky-dtype", choices=["auto", "fp64", "fp32"], default="auto",
                        help="Cholesky precision policy for LDLQ (default: auto)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.hessians is None:
        hessians = None
    elif args.hessians.is_dir():
        hessians = HessianDir(args.hessians)
    else:
        hessians = torch.load(args.hessians, map_location="cpu", weights_only=True, mmap=True)
    convert_checkpoint(args.source, args.destination, preset=args.preset, code=args.code,
                       rot_in_max=args.rot_in_max, rot_out=args.rot_out, beam=args.beam,
                       hessians=hessians, strict_ldlq=args.strict_ldlq,
                       cholesky_dtype=args.cholesky_dtype)


if __name__ == "__main__":
    main()
