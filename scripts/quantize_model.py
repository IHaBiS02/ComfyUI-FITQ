#!/usr/bin/env python3
"""One-command DiT quantizer for ComfyUI (FITQ 1.0 or INT8-ConvRot, with automatic LDLQ).

Examples:
  # Anima BF16 -> FITQ balanced + automatic Hessian calibration & Block LDLQ
  python scripts/quantize_model.py \
      ../ComfyUI/models/diffusion_models/anima-aesthetic-v1.1.safetensors \
      models_out/anima-fitq-balanced-ldlq.safetensors

  # MOSS-Image BF16 -> FITQ balanced + LDLQ (reusing existing Hessian dir if present)
  python scripts/quantize_model.py \
      ../ComfyUI/models/diffusion_models/moss_image_sft_bf16.safetensors \
      models_out/moss-fitq-balanced-ldlq.safetensors \
      --hessians models_out/moss_sft_hessians

  # Krea2 BF16 -> FITQ compact + LDLQ
  python scripts/quantize_model.py \
      ../ComfyUI/models/diffusion_models/krea2_turbo_anime_v3.0_bf16.safetensors \
      models_out/krea2-fitq-compact-ldlq.safetensors --preset compact

  # Any DiT BF16 -> INT8-ConvRot + Regular-Hadamard LDLQ
  python scripts/quantize_model.py \
      ../ComfyUI/models/diffusion_models/anima-aesthetic-v1.1.safetensors \
      models_out/anima-int8convrot-ldlq.safetensors --format int8_convrot

  # Any DiT BF16 -> Native ComfyUI W4A8 / W6A8 + ConvRot-basis LDLQ (zero custom node needed!)
  python scripts/quantize_model.py \
      ../ComfyUI/models/diffusion_models/moss_image_sft_bf16.safetensors \
      models_out/moss-w4a8-ldlq.safetensors --format asym_w4a8_int8
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
import subprocess
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_DIR))

from safetensors import safe_open

from fitq_comfy.quantizer.dit_profiles import PRESETS, detect_architecture
from fitq_comfy.spec import CODE_SPECS

_CALIBRATABLE = {"anima", "moss", "krea2", "minimax_h3", "minimax_h3_image"}


def _detect_arch(source: Path) -> str:
    if source.is_dir():
        from scripts.quantize_minimax_h3 import _discover_shards
        _, weight_map = _discover_shards(source)
        return detect_architecture(set(weight_map.keys()))
    with safe_open(source, framework="pt", device="cpu") as f:
        return detect_architecture(set(f.keys()))


def _run(cmd: list[str]) -> None:
    logging.info("$ %s", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="One-command FITQ / INT8-ConvRot / W3A8-W6A8 quantizer with automatic Hessian calibration + LDLQ."
    )
    ap.add_argument("source", type=Path, help="Input .safetensors checkpoint or sharded HF directory")
    ap.add_argument("destination", type=Path, help="Output quantized .safetensors path (or dir with --sharded)")
    ap.add_argument(
        "--format",
        choices=("fitq", "fitq2", "int8_convrot", "asym_w4a8_int8", "w6a8_int8", "w5a8_int8", "w3a8_int8", "w4a8", "w6a8", "w5a8", "w3a8"),
        default="fitq",
        help="Target format (default: fitq; use fitq2 or --fitq-version 2 for FITQ 2.0)",
    )
    ap.add_argument("--fitq-version", type=int, choices=(1, 2), default=None,
                    help="FITQ format version (1 or 2; automatically 2 when --format fitq2)")
    sel = ap.add_mutually_exclusive_group()
    sel.add_argument("--preset", choices=PRESETS, default="balanced", help="FITQ quality preset (default: balanced)")
    sel.add_argument("--code", choices=sorted(CODE_SPECS), help="Override all FITQ layers with a single code")
    sel.add_argument("--auto-budget", action="store_true",
                     help="Allocate per-layer FITQ codes via 2-point sensitivity to hit --target-bpw")
    ap.add_argument("--target-bpw", type=float, default=4.0,
                    help="Target average FITQ bpw when --auto-budget is set (default: 4.0)")
    ap.add_argument("--allowed-codes", type=str, default=None,
                    help="Optional comma-separated allowed FITQ codes for --auto-budget")
    ap.add_argument("--save-code-map", type=Path, default=None,
                    help="Optional path to save --auto-budget code map JSON")
    ap.add_argument("--beam", type=int, default=32, help="FITQ Viterbi beam width 1..2048 (default: 32; 256..1024 for higher quality)")
    ap.add_argument("--starts", type=int, choices=(1, 2, 4), default=1, help="FITQ 2.0 multi-start shifts (1, 2, or 4)")
    ap.add_argument("--a8-block-size", type=int, default=None, help="Optional Block-b_a8 activation block size (e.g. 128)")
    ap.add_argument("--h-outs", type=Path, default=None,
                    help="Optional output Hessian dir/dict for two-sided wavefront LDLQ")
    ap.add_argument("--rot-in-max", type=int, default=1024, help="Max FITQ input Hadamard block size (default: 1024)")
    ap.add_argument("--rot-out", type=int, default=1, help="FITQ output Hadamard block size (default: 1)")
    ap.add_argument("--hessians", type=Path, default=None, help="Hessian directory (auto-created/reused when LDLQ enabled)")
    ldlq_grp = ap.add_mutually_exclusive_group()
    ldlq_grp.add_argument("--no-ldlq", action="store_true", help="Skip Hessian calibration and quantize with RTN only")
    ldlq_grp.add_argument("--strict-ldlq", action="store_true",
                          help="Fail if any quantized layer is missing a matching Hessian")
    ap.add_argument("--clip", type=Path, default=None, help="Optional text encoder path for calibration")
    ap.add_argument("--calib-steps", type=int, default=4, help="Denoising steps per calibration prompt (default: 4)")
    ap.add_argument("--calib-prompts", type=int, default=2, help="Number of calibration prompts (default: 2)")
    ap.add_argument("--blocks-per-pass", type=int, default=0, help="Calibration blocks per pass (0 = auto)")
    ap.add_argument("--calib-model", type=Path, default=None,
                    help="Optional lighter checkpoint (e.g. INT8) to run calibration passes on low-RAM hosts")
    ap.add_argument("--protect-anima-edges", action="store_true",
                    help="Keep Anima sensitive edge layers in BF16 (INT8-ConvRot mode)")
    ap.add_argument("--sharded", action="store_true", help="Write HF sharded directory output (e.g. MiniMax-H3)")
    ap.add_argument("--cholesky-dtype", choices=["auto", "fp64", "fp32"], default="auto",
                    help="Cholesky precision policy for LDLQ (default: auto)")
    ap.add_argument("--allow-unverified-hessians", action="store_true",
                    help="Allow reusing pre-existing Hessian directories lacking a matching provenance manifest")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    source = args.source.resolve()
    dest = args.destination.resolve()
    if (source.is_dir() or args.sharded) and args.format not in ("fitq", "int8_convrot"):
        ap.error(
            f"--format {args.format} currently supports single-file .safetensors checkpoints only "
            "(sharded directory input/output is supported for --format fitq and int8_convrot)."
        )
    arch = _detect_arch(source)
    logging.info("Detected architecture: %s (%s)", arch, source.name)

    from fitq_comfy.quantizer.calibrate import fingerprint_checkpoint, validate_hessian_dir

    hessian_dir: Path | None = None
    if not args.no_ldlq:
        hessian_dir = args.hessians.resolve() if args.hessians is not None else (
            dest.parent / f"{source.stem}_hessians"
        )
        calib_src_expected = args.calib_model.resolve() if args.calib_model is not None else source
        expected_fp = fingerprint_checkpoint(calib_src_expected) if calib_src_expected.exists() else None
        has_hessians = False
        if hessian_dir.is_dir() and any(hessian_dir.glob("*.pt")):
            ok, reason = validate_hessian_dir(
                hessian_dir,
                expected_fingerprint=expected_fp,
                expected_architecture=arch,
                require_complete=True,
            )
            if ok or args.allow_unverified_hessians:
                has_hessians = True
                if not ok:
                    logging.warning("Reusing unverified Hessians in %s (%s)", hessian_dir, reason)
            elif args.hessians is not None:
                ap.error(
                    f"Existing --hessians directory {hessian_dir} failed provenance validation ({reason}). "
                    "Pass --allow-unverified-hessians to override, or choose a fresh directory."
                )
            else:
                logging.warning(
                    "Ignoring stale/incomplete auto-cache Hessians in %s (%s); re-calibrating.",
                    hessian_dir, reason,
                )
        if not has_hessians:
            if arch not in _CALIBRATABLE:
                logging.warning(
                    "Auto-calibration only supports %s (got %s); continuing without LDLQ. "
                    "Pass --hessians with precomputed X^T X matrices if available.",
                    sorted(_CALIBRATABLE), arch,
                )
                hessian_dir = None
            elif source.is_dir() and args.calib_model is None:
                logging.warning(
                    "Source %s is a sharded directory; pass --calib-model /path/to/single.safetensors "
                    "or precomputed --hessians to run LDLQ. Continuing without LDLQ.",
                    source,
                )
                hessian_dir = None
            else:
                calib_src = args.calib_model.resolve() if args.calib_model is not None else source
                logging.info("Step 1/2: Collecting Hessians into %s (model=%s)...", hessian_dir, calib_src.name)
                calib_cmd = [
                    sys.executable,
                    str(SCRIPT_DIR / "calibrate_dit.py"),
                    "--arch", arch,
                    "--model", str(calib_src),
                    "--out", str(hessian_dir),
                    "--steps", str(args.calib_steps),
                    "--prompts", str(args.calib_prompts),
                ]
                if args.clip is not None:
                    calib_cmd += ["--clip", str(args.clip.resolve())]
                if args.blocks_per_pass > 0:
                    calib_cmd += ["--blocks-per-pass", str(args.blocks_per_pass)]
                _run(calib_cmd)
        else:
            logging.info("Step 1/2: Reusing existing Hessians in %s", hessian_dir)

    if args.strict_ldlq and hessian_dir is None:
        ap.error("--strict-ldlq requires Hessians, but none were provided and auto-calibration is unavailable for this input.")

    logging.info("Step 2/2: Quantizing %s -> %s (%s)...", source.name, dest.name, args.format)
    if source.is_dir() or args.sharded:
        cmd = [
            sys.executable,
            str(SCRIPT_DIR / "quantize_minimax_h3.py"),
            str(source),
            str(dest),
            "--format", args.format,
            "--beam", str(args.beam),
            "--rot-in-max", str(args.rot_in_max),
            "--rot-out", str(args.rot_out),
            "--cholesky-dtype", args.cholesky_dtype,
        ]
        if args.code:
            cmd += ["--code", args.code]
        elif args.auto_budget:
            cmd += ["--auto-budget", "--target-bpw", str(args.target_bpw)]
        else:
            cmd += ["--preset", args.preset]
        if hessian_dir is not None:
            cmd += ["--hessians", str(hessian_dir)]
        if args.h_outs is not None:
            cmd += ["--h-outs", str(args.h_outs.resolve())]
        if args.strict_ldlq:
            cmd.append("--strict-ldlq")
        if args.sharded:
            cmd.append("--sharded")
    elif args.format in ("fitq", "fitq2"):
        fitq_ver = 2 if args.format == "fitq2" else args.fitq_version
        cmd = [
            sys.executable,
            str(SCRIPT_DIR / "quantize_dit.py"),
            str(source),
            str(dest),
            "--beam", str(args.beam),
            "--rot-in-max", str(args.rot_in_max),
            "--rot-out", str(args.rot_out),
            "--cholesky-dtype", args.cholesky_dtype,
        ]
        if fitq_ver is not None:
            cmd += ["--fitq-version", str(fitq_ver)]
        if args.starts != 1:
            cmd += ["--starts", str(args.starts)]
        if args.a8_block_size is not None:
            cmd += ["--a8-block-size", str(args.a8_block_size)]
        if args.code:
            cmd += ["--code", args.code]
        elif args.auto_budget:
            cmd += ["--auto-budget", "--target-bpw", str(args.target_bpw)]
            if args.allowed_codes:
                cmd += ["--allowed-codes", args.allowed_codes]
            if args.save_code_map is not None:
                cmd += ["--save-code-map", str(args.save_code_map.resolve())]
        else:
            cmd += ["--preset", args.preset]
        if hessian_dir is not None:
            cmd += ["--hessians", str(hessian_dir)]
        if args.h_outs is not None:
            cmd += ["--h-outs", str(args.h_outs.resolve())]
        if args.strict_ldlq:
            cmd.append("--strict-ldlq")
    elif args.format == "int8_convrot":
        cmd = [
            sys.executable,
            str(SCRIPT_DIR / "quantize_int8_convrot_ldlq.py"),
            str(source),
            str(dest),
        ]
        if hessian_dir is not None:
            cmd += ["--hessians", str(hessian_dir)]
        if args.strict_ldlq:
            cmd.append("--strict-ldlq")
        if args.protect_anima_edges:
            cmd.append("--protect-anima-edges")
    else:
        cmd = [
            sys.executable,
            str(SCRIPT_DIR / "quantize_w4a8_ldlq.py"),
            str(source),
            str(dest),
            "--format", args.format,
        ]
        if hessian_dir is not None:
            cmd += ["--hessians", str(hessian_dir)]
        if args.strict_ldlq:
            cmd.append("--strict-ldlq")
        if args.protect_anima_edges:
            cmd.append("--protect-anima-edges")

    _run(cmd)
    if dest.is_file():
        logging.info("Finished: %s (%.2f GiB)", dest, dest.stat().st_size / (1024 ** 3))
    else:
        total = sum(p.stat().st_size for p in dest.rglob("*.safetensors"))
        logging.info("Finished: %s (%.2f GiB across shards)", dest, total / (1024 ** 3))


if __name__ == "__main__":
    main()
