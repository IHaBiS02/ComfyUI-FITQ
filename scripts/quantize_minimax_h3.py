#!/usr/bin/env python3
"""Cloud / Vast.ai streaming quantizer for MiniMax-H3 (33B Video+Audio) & MiniMax-H3-Image (33B).

Supports BOTH:
  - HuggingFace sharded transformer directories (`model.safetensors.index.json` or `*.safetensors`)
  - Single merged `.safetensors` checkpoints

Streams one shard and one tensor at a time so host RAM stays < 8 GiB even on 66 GB BF16 models,
and auto-scales GPU tile encoding across RTX 4090 / A100 / H100 / RTX 5090.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from safetensors import safe_open

from fitq_comfy.encoder import quantize_matrix
from fitq_comfy.quantizer.calibrate import HessianDir
from fitq_comfy.quantizer.convert import _StreamWriter, _hessian_for, _json_tensor
from fitq_comfy.quantizer.dit_profiles import PRESETS, count_blocks, detect_architecture, select_code
from fitq_comfy.spec import CODE_SPECS
from scripts.quantize_int8_convrot_ldlq import quantize_int8_convrot_matrix

_FLOAT_DTYPES = {torch.float32, torch.float16, torch.bfloat16}
_BLOCK_IDX_RE = re.compile(r"(?:^|\.)(?:blocks|layers|transformer_blocks)\.(\d+)\.")


def _discover_shards(source: Path) -> tuple[list[Path], dict[str, Path]]:
    if source.is_file():
        with safe_open(source, framework="pt", device="cpu") as f:
            return [source], {k: source for k in f.keys()}

    # Allow passing either repo root (containing transformer/) or transformer/ directly
    root = source / "transformer" if (source / "transformer").is_dir() else source
    index_path = root / "model.safetensors.index.json"
    if not index_path.is_file():
        candidates = sorted(root.glob("*.safetensors.index.json"))
        index_path = candidates[0] if candidates else None

    if index_path is not None and index_path.is_file():
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = {k: root / fname for k, fname in idx["weight_map"].items()}
        shards = sorted(set(weight_map.values()))
        return shards, weight_map

    shards = sorted(root.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors files found under {source}")
    weight_map: dict[str, Path] = {}
    for sp in shards:
        with safe_open(sp, framework="pt", device="cpu") as f:
            for k in f.keys():
                weight_map[k] = sp
    return shards, weight_map


def _block_index(key: str) -> int | None:
    m = _BLOCK_IDX_RE.search(key)
    return int(m.group(1)) if m else None


def _select_h3_code(
    key: str,
    shape: tuple[int, ...],
    *,
    architecture: str = "minimax_h3",
    preset: str,
    code: str | None,
    num_blocks: int,
    protect_edges: bool,
) -> str | None:
    selected = select_code(key, shape, architecture, preset=preset, code=code, num_blocks=num_blocks)
    if selected is None:
        return None
    if protect_edges and num_blocks >= 4:
        bidx = _block_index(key)
        if bidx is not None and (bidx == 0 or bidx == num_blocks - 1):
            return None
    return selected


class _ShardedWriter:
    """Streams output tensors into a staged sibling directory, then publishes shards atomically."""

    def __init__(self, out_dir: Path, max_shard_bytes: int, metadata: dict):
        self.out_dir = out_dir.resolve()
        self.out_dir.parent.mkdir(parents=True, exist_ok=True)
        self.max_shard_bytes = max_shard_bytes
        self.metadata = metadata
        self.weight_map: dict[str, str] = {}
        self.shard_files: list[Path] = []
        self._tmp_dir = Path(tempfile.mkdtemp(dir=self.out_dir.parent, prefix=".h3-work-"))
        self._stage_dir = Path(tempfile.mkdtemp(dir=self.out_dir.parent, prefix=".h3-stage-"))
        self._payload = None
        self._writer = None
        self._open_new_shard()

    def _open_new_shard(self):
        self._payload = (self._tmp_dir / f"payload_{len(self.shard_files)}").open("w+b")
        self._writer = _StreamWriter(self._payload)

    def _flush_shard(self):
        if self._writer is None or not self._writer.header:
            return
        idx = len(self.shard_files)
        tmp_out = self._tmp_dir / f"shard_{idx:05d}.safetensors"
        self._writer.finish(tmp_out, self.metadata)
        self._payload.close()
        self.shard_files.append(tmp_out)
        for k in self._writer.header:
            self.weight_map[k] = f"__SHARD_{idx}__"
        self._writer = None
        self._payload = None

    def write(self, key: str, tensor: torch.Tensor, dtype: str | None = None):
        if self._writer.offset > 0 and self._writer.offset + tensor.nbytes > self.max_shard_bytes:
            self._flush_shard()
            self._open_new_shard()
        self._writer.write(key, tensor, dtype=dtype)

    def abort(self) -> None:
        if self._payload is not None:
            self._payload.close()
            self._payload = None
        shutil.rmtree(self._tmp_dir, ignore_errors=True)
        shutil.rmtree(self._stage_dir, ignore_errors=True)

    def finish(self, extra_files: list[tuple[Path, str]] | None = None) -> int:
        self._flush_shard()
        total = len(self.shard_files)
        total_bytes = 0
        rename_map = {}
        managed_files: list[str] = []
        for i, tmp_out in enumerate(self.shard_files):
            final_name = (
                "model.safetensors" if total == 1
                else f"model-{i + 1:05d}-of-{total:05d}.safetensors"
            )
            staged_path = self._stage_dir / final_name
            os.replace(tmp_out, staged_path)
            total_bytes += staged_path.stat().st_size
            rename_map[f"__SHARD_{i}__"] = final_name
            managed_files.append(final_name)

        if total > 1:
            final_wmap = {k: rename_map[v] for k, v in self.weight_map.items()}
            index_obj = {"metadata": {"total_size": total_bytes}, "weight_map": final_wmap}
            (self._stage_dir / "model.safetensors.index.json").write_text(
                json.dumps(index_obj, indent=2, sort_keys=True), encoding="utf-8"
            )
            managed_files.append("model.safetensors.index.json")
        for src_file, dst_name in (extra_files or ()):
            if src_file.is_file():
                shutil.copy2(src_file, self._stage_dir / dst_name)
                managed_files.append(dst_name)

        manifest_name = ".fitq_shards_manifest.json"
        (self._stage_dir / manifest_name).write_text(
            json.dumps({"managed_files": sorted(set(managed_files))}, indent=2), encoding="utf-8"
        )
        shutil.rmtree(self._tmp_dir, ignore_errors=True)

        if self.out_dir.is_symlink():
            shutil.rmtree(self._stage_dir, ignore_errors=True)
            raise ValueError(f"Refusing to publish sharded output into symlink {self.out_dir}")

        if not self.out_dir.exists():
            try:
                os.replace(self._stage_dir, self.out_dir)
            except Exception:
                shutil.rmtree(self._stage_dir, ignore_errors=True)
                raise
            return total_bytes

        if not self.out_dir.is_dir():
            shutil.rmtree(self._stage_dir, ignore_errors=True)
            raise ValueError(f"Sharded destination exists and is not a directory: {self.out_dir}")

        # Existing destination: publish managed artifacts in place and delete ONLY previously
        # managed obsolete shards — never delete unrelated user files.
        prev_manifest_path = self.out_dir / manifest_name
        prev_managed: set[str] = set()
        if prev_manifest_path.is_file():
            try:
                raw_m = json.loads(prev_manifest_path.read_text(encoding="utf-8"))
                if isinstance(raw_m.get("managed_files"), list):
                    prev_managed = {str(x) for x in raw_m["managed_files"]}
            except Exception:
                prev_managed = set()
        else:
            # Backward compatibility for unmanifested shard dirs: only prune standard shard names.
            for existing in self.out_dir.iterdir():
                if existing.is_file() and (
                    existing.name in ("model.safetensors", "model.safetensors.index.json")
                    or re.fullmatch(r"model-\d{5}-of-\d{5}\.safetensors", existing.name)
                ):
                    prev_managed.add(existing.name)

        new_managed = set(managed_files)
        try:
            for name in sorted(new_managed):
                os.replace(self._stage_dir / name, self.out_dir / name)
            os.replace(self._stage_dir / manifest_name, self.out_dir / manifest_name)
        finally:
            shutil.rmtree(self._stage_dir, ignore_errors=True)

        for stale in sorted(prev_managed - new_managed):
            stale_path = self.out_dir / stale
            if stale_path.is_file() and not stale_path.is_symlink():
                stale_path.unlink(missing_ok=True)
        return total_bytes


def _validate_non_overlapping_paths(source: Path, shards: list[Path], destination: Path, *, sharded: bool) -> None:
    """Reject destinations that would overwrite source files, symlinks, or overlap source directories."""
    if destination.is_symlink():
        raise ValueError(f"Destination must not be a symlink: {destination}")
    src_res = source.resolve()
    dst_res = destination.resolve()
    shard_res = [p.resolve() for p in shards]
    if dst_res == src_res or dst_res in shard_res:
        raise ValueError(f"Destination {destination} must not overwrite source {source}")
    if sharded:
        for sp in shard_res:
            if dst_res == sp.parent or dst_res in sp.parents or sp in dst_res.parents:
                raise ValueError(
                    f"Sharded destination directory {destination} overlaps source checkpoint {sp}"
                )
        if src_res.is_dir() and (src_res in dst_res.parents or dst_res in src_res.parents):
            raise ValueError(
                f"Sharded destination directory {destination} overlaps source directory {source}"
            )


@torch.no_grad()
def quantize_minimax_h3(
    source: Path,
    destination: Path,
    *,
    fmt: str = "fitq",
    preset: str = "compact",
    code: str | None = None,
    rot_in_max: int = 1024,
    rot_out: int = 1,
    beam: int | None = 32,
    group_size: int = 256,
    protect_edges: bool = True,
    hessians=None,
    strict_ldlq: bool = False,
    sharded: bool = False,
    max_shard_gb: float = 4.5,
    dry_run: bool = False,
    cholesky_dtype: str = "auto",
) -> dict:
    shards, weight_map = _discover_shards(source)
    if not dry_run:
        _validate_non_overlapping_paths(source, shards, destination, sharded=sharded)
    all_keys = sorted(weight_map.keys())
    detected = detect_architecture(all_keys)
    arch = detected if detected in ("minimax_h3", "minimax_h3_image") else "minimax_h3"
    num_blocks = count_blocks(all_keys, arch)
    logging.info("Detected %s: %d tensors across %d shard(s), %d transformer blocks", arch, len(all_keys), len(shards), num_blocks)

    # Detect pre-existing foreign quantized layers (e.g. FITQ / NVFP4 / INT8) so we preserve
    # their packed weights and auxiliary tensors byte-for-byte without corrupting dtypes.
    foreign_layers: set[str] = set()
    legacy_quant_layers: dict = {}
    for k in all_keys:
        if k.endswith(".comfy_quant"):
            foreign_layers.add(k.removesuffix(".comfy_quant"))
    for sp in shards:
        with safe_open(sp, framework="pt", device="cpu") as f:
            src_meta = f.metadata() or {}
            qmeta_raw = src_meta.get("_quantization_metadata")
            if qmeta_raw:
                try:
                    parsed = json.loads(qmeta_raw)
                    for lname, lconf in (parsed.get("layers") or {}).items():
                        foreign_layers.add(lname)
                        legacy_quant_layers.setdefault(lname, lconf)
                except Exception:
                    pass
    foreign_aux_suffixes = (
        ".weight", ".weight_scale", ".weight_scale_2", ".weight_sign_in",
        ".weight_sign_out", ".input_scale", ".pre_quant_scale", ".comfy_quant",
    )
    foreign_keys: set[str] = set()
    if foreign_layers:
        for k in all_keys:
            for suf in foreign_aux_suffixes:
                if k.endswith(suf) and k.removesuffix(suf) in foreign_layers:
                    foreign_keys.add(k)
                    break

    # Dry-run plan & size estimate
    plan: dict[str, tuple[str | None, tuple[int, ...]]] = {}
    q_params = keep_params = q_bytes_est = keep_bytes_est = 0
    for sp in shards:
        with safe_open(sp, framework="pt", device="cpu") as f:
            for k in f.keys():
                sl = f.get_slice(k)
                sh = tuple(sl.get_shape())
                dt_str = sl.get_dtype()
                numel = 1
                for d in sh:
                    numel *= d
                if k in foreign_keys or dt_str not in ("F32", "F16", "BF16"):
                    sel = None
                else:
                    sel = _select_h3_code(
                        k, sh, architecture=arch, preset=preset, code=code, num_blocks=num_blocks, protect_edges=protect_edges
                    )
                    if fmt == "int8_convrot" and sel is not None and sh[1] % group_size != 0:
                        sel = None
                plan[k] = (sel, sh)
                if sel is not None:
                    q_params += numel
                    if fmt == "fitq":
                        q_bytes_est += numel * CODE_SPECS[sel].W * 4 // 256
                    else:
                        q_bytes_est += numel
                else:
                    keep_params += numel
                    keep_bytes_est += numel * 2

    tot_params = q_params + keep_params
    tot_est = q_bytes_est + keep_bytes_est
    logging.info(
        "Plan (%s/%s, protect_edges=%s): quantize %d layers (%.2fB, %.1f%%) | keep BF16 (%.2fB, %.1f%%) | est %.2f GiB (%.2f avg bpw)",
        fmt, preset, protect_edges,
        sum(1 for sel, _ in plan.values() if sel is not None),
        q_params / 1e9, 100.0 * q_params / max(1, tot_params),
        keep_params / 1e9, 100.0 * keep_params / max(1, tot_params),
        tot_est / 2**30, (8.0 * tot_est) / max(1, tot_params),
    )
    if dry_run:
        return {"total_params": tot_params, "quant_params": q_params, "est_gib": tot_est / 2**30}

    t0 = time.perf_counter()
    rot_cap = 1 << (rot_in_max.bit_length() - 1)
    if strict_ldlq and not hessians:
        raise ValueError("strict_ldlq=True requires a non-empty hessians mapping/HessianDir")
    hessians = {} if hessians is None else hessians
    quantized = 0
    ldlq_layers = 0
    rtn_fallback = 0

    # Preserve source safetensors header metadata (e.g. "config" containing pdd_steps for MiniMax-H3 PDD).
    meta: dict[str, str] = {}
    for sp in shards:
        with safe_open(sp, framework="pt", device="cpu") as f:
            src_meta = f.metadata() or {}
            for mk, mv in src_meta.items():
                if mk != "_quantization_metadata" and mk not in meta:
                    meta[mk] = mv
    if legacy_quant_layers:
        meta["_quantization_metadata"] = json.dumps({"format_version": "1.0", "layers": legacy_quant_layers})
    meta.update({"quantizer": "comfyui-fitq", "format": fmt, "preset": preset})
    if sharded:
        writer = _ShardedWriter(destination, int(max_shard_gb * (1024 ** 3)), meta)
        single_ctx = None
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        tmp_dir = Path(tempfile.mkdtemp(dir=destination.parent, prefix=".h3-single-"))
        payload = (tmp_dir / "payload").open("w+b")
        writer = _StreamWriter(payload)
        single_ctx = (tmp_dir, payload)

    try:
        for si, sp in enumerate(shards, 1):
            logging.info("Processing shard %d/%d: %s", si, len(shards), sp.name)
            with safe_open(sp, framework="pt", device="cpu") as f:
                for key in sorted(f.keys()):
                    sel, sh = plan[key]
                    tensor = f.get_tensor(key)
                    if sel is None:
                        if key in foreign_keys or tensor.dtype not in _FLOAT_DTYPES:
                            # Preserve foreign quantized weights/scales (e.g. FITQ FP16 weight_scale) byte-for-byte.
                            writer.write(key, tensor, dtype=f.get_slice(key).get_dtype())
                        else:
                            # Preserve FP32 islands (patch_proj, video_out, audio_out, time_embedder, adaln curves)
                            keep = tensor if tensor.dtype == torch.float32 else tensor.to(torch.bfloat16)
                            writer.write(key, keep)
                            del keep
                        del tensor
                        continue

                    layer = key.removesuffix(".weight")
                    meta_key = f"{layer}.comfy_quant"
                    n, k = sh
                    h = _hessian_for(hessians, key, expected_k=k)
                    if h is None and strict_ldlq:
                        raise KeyError(f"Missing Hessian for quantized layer {key!r} (strict_ldlq=True)")
                    if h is not None:
                        ldlq_layers += 1
                    else:
                        rtn_fallback += 1
                    if fmt == "fitq":
                        q = quantize_matrix(
                            tensor, sel, H=h, rot_in=min(k & -k, rot_cap),
                            rot_out=rot_out, beam=beam, cholesky_dtype=cholesky_dtype,
                        )
                        writer.write(key, q.streams)
                        writer.write(f"{layer}.weight_scale", q.s_row)
                        if q.sign_in is not None:
                            writer.write(f"{layer}.weight_sign_in", q.sign_in.view(torch.int32))
                        if q.sign_out is not None:
                            writer.write(f"{layer}.weight_sign_out", q.sign_out.view(torch.int32))
                        writer.write(meta_key, _json_tensor({
                            "format": "fitq", "code": q.code, "unit": q.unit,
                            "rot_in": q.rot_in, "rot_out": q.rot_out,
                        }))
                        sqnr = q.sqnr_db
                        del q
                    else:
                        q_i8, scale, sqnr = quantize_int8_convrot_matrix(
                            tensor, hessian=h, group_size=group_size
                        )
                        writer.write(key, q_i8, dtype="I8")
                        writer.write(f"{layer}.weight_scale", scale, dtype="F32")
                        writer.write(meta_key, _json_tensor({
                            "format": "int8_tensorwise", "per_row": True,
                            "convrot": True, "convrot_groupsize": group_size,
                        }))
                        del q_i8, scale
                    quantized += 1
                    logging.info(
                        "  [%d] %s %s %.2f dB SQNR%s",
                        quantized, layer, sel if fmt == "fitq" else "int8_convrot",
                        sqnr, " (LDLQ)" if h is not None else "",
                    )
                    del tensor, h

        if sharded:
            src_root = source / "transformer" if (source / "transformer").is_dir() else source
            cfg_file = src_root / "config.json"
            extra = [(cfg_file, "config.json")] if cfg_file.is_file() else []
            total_bytes = writer.finish(extra_files=extra)
        else:
            tmp_dir, payload = single_ctx
            out_tmp = tmp_dir / "checkpoint.safetensors"
            writer.finish(out_tmp, meta)
            payload.close()
            os.replace(out_tmp, destination)
            total_bytes = destination.stat().st_size
            shutil.rmtree(tmp_dir, ignore_errors=True)
    except Exception:
        if sharded:
            writer.abort()
        elif single_ctx is not None:
            single_ctx[1].close()
            shutil.rmtree(single_ctx[0], ignore_errors=True)
        raise

    elapsed = time.perf_counter() - t0
    coverage = 100.0 * ldlq_layers / max(1, quantized)
    logging.info(
        "DONE: %d quantized layers (%d LDLQ, %d RTN fallback, %.2f%% Hessian coverage) -> %s (%.2f GiB, %.1fs)",
        quantized, ldlq_layers, rtn_fallback, coverage, destination, total_bytes / 2**30, elapsed,
    )
    return {
        "quantized_layers": quantized,
        "ldlq_layers": ldlq_layers,
        "rtn_fallback": rtn_fallback,
        "hessian_coverage_pct": round(coverage, 2),
        "total_gib": total_bytes / 2**30,
        "elapsed_s": elapsed,
    }


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description="Quantize MiniMax-H3 / MiniMax-H3-Image (33B DiT) on Vast.ai / cloud GPU.")
    ap.add_argument("source", type=Path, help="HF model dir (or transformer/ subdir) or single .safetensors file")
    ap.add_argument("destination", type=Path, help="Output .safetensors file (or directory if --sharded)")
    ap.add_argument("--format", choices=["fitq", "int8_convrot"], default="fitq")
    ap.add_argument("--preset", choices=PRESETS, default="compact")
    ap.add_argument("--code", choices=sorted(CODE_SPECS), default=None)
    ap.add_argument("--beam", type=int, default=32, help="FITQ trellis beam width (32=fast, 64=best)")
    ap.add_argument("--rot-in-max", type=int, default=1024)
    ap.add_argument("--rot-out", type=int, default=1)
    ap.add_argument("--group-size", type=int, default=256, help="ConvRot group size for int8_convrot")
    ap.add_argument("--no-protect-edges", action="store_true", help="Also quantize first & last transformer blocks")
    ap.add_argument("--hessians", type=Path, default=None, help="Optional HessianDir or .pt dict for LDLQ")
    ap.add_argument("--strict-ldlq", action="store_true",
                    help="Fail if any quantized layer is missing a matching Hessian")
    ap.add_argument("--sharded", action="store_true", help="Write HF sharded directory instead of single .safetensors")
    ap.add_argument("--max-shard-gb", type=float, default=4.5)
    ap.add_argument("--cholesky-dtype", choices=["auto", "fp64", "fp32"], default="auto",
                    help="Cholesky precision policy for LDLQ (default: auto)")
    ap.add_argument("--dry-run", action="store_true", help="Inspect layers and print exact size estimate without quantizing")
    args = ap.parse_args()

    hessians = None
    if args.hessians is not None:
        hessians = HessianDir(args.hessians) if args.hessians.is_dir() else torch.load(
            args.hessians, map_location="cpu", weights_only=True, mmap=True
        )
    quantize_minimax_h3(
        args.source, args.destination,
        fmt=args.format, preset=args.preset, code=args.code,
        rot_in_max=args.rot_in_max, rot_out=args.rot_out, beam=args.beam,
        group_size=args.group_size, protect_edges=not args.no_protect_edges,
        hessians=hessians, strict_ldlq=args.strict_ldlq, sharded=args.sharded,
        max_shard_gb=args.max_shard_gb, dry_run=args.dry_run,
        cholesky_dtype=args.cholesky_dtype,
    )


if __name__ == "__main__":
    main()
