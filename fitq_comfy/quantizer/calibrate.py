"""Collect per-linear activation Hessians with bounded GPU and host RAM."""
from contextlib import contextmanager
from pathlib import Path
import re

import torch


def _is_linear_like(module):
    return isinstance(module, torch.nn.Linear) or (
        hasattr(module, "in_features") and hasattr(module, "out_features")
        and hasattr(module, "weight") and not isinstance(module, torch.nn.Embedding)
    )


def _safe_filename(name: str) -> str:
    import hashlib
    stem = re.sub(r"[^A-Za-z0-9._-]+", "__", name)
    digest = hashlib.blake2b(name.encode("utf-8"), digest_size=6).hexdigest()
    return f"{stem}__{digest}.pt"


@contextmanager
def _exclusive_file_lock(lock_path: Path):
    """Cross-platform exclusive file lock (POSIX fcntl / Windows msvcrt)."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as lock_f:
        if hasattr(lock_f, "fileno"):
            try:
                import fcntl
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
                return
            except ImportError:
                try:
                    import msvcrt
                    lock_f.seek(0)
                    msvcrt.locking(lock_f.fileno(), msvcrt.LK_LOCK, 1)
                    try:
                        yield
                    finally:
                        lock_f.seek(0)
                        msvcrt.locking(lock_f.fileno(), msvcrt.LK_UNLCK, 1)
                    return
                except ImportError:
                    pass
        yield


def _discover_checkpoint_files(source: Path) -> list[Path]:
    """Discover checkpoint safetensors files including nested transformer/ layouts."""
    if source.is_file():
        return [source]
    if not source.is_dir():
        raise FileNotFoundError(f"Checkpoint path not found: {source}")
    for candidate_dir in (source, source / "transformer"):
        if not candidate_dir.is_dir():
            continue
        index_json = candidate_dir / "model.safetensors.index.json"
        if index_json.is_file():
            import json
            raw = json.loads(index_json.read_text(encoding="utf-8"))
            wmap = raw.get("weight_map") or {}
            shard_names = sorted(set(wmap.values()))
            files = [candidate_dir / name for name in shard_names if (candidate_dir / name).is_file()]
            if files:
                return files
        shards = sorted(candidate_dir.glob("*.safetensors"))
        if shards:
            return shards
    raise FileNotFoundError(f"No .safetensors files found under checkpoint directory: {source}")


def fingerprint_checkpoint(source: str | Path) -> str:
    """Compute a fast, deterministic content fingerprint across header and payload bytes."""
    import hashlib
    import struct

    src = Path(source)
    files = _discover_checkpoint_files(src)
    h = hashlib.sha256()
    base = src if src.is_dir() else src.parent
    sample_size = 65536
    for f in files:
        st = f.stat()
        rel = f.relative_to(base).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(str(st.st_size).encode("utf-8"))
        h.update(b"\0")
        with f.open("rb") as fh:
            head = fh.read(sample_size)
            h.update(head)
            # Also sample past the safetensors JSON header into actual tensor payload bytes
            # so two checkpoints with identical schemas/sizes but different weights never collide.
            payload_start = 0
            if len(head) >= 8:
                hdr_len = struct.unpack("<Q", head[:8])[0]
                if 8 + hdr_len < st.st_size:
                    payload_start = 8 + hdr_len
            offsets = []
            if payload_start >= sample_size:
                offsets.append(payload_start)
            if st.st_size > payload_start + 2 * sample_size:
                offsets.append(payload_start + (st.st_size - payload_start) // 2)
            if st.st_size > sample_size:
                offsets.append(max(payload_start, st.st_size - sample_size))
            seen = set()
            for off in offsets:
                if off not in seen and 0 <= off < st.st_size:
                    seen.add(off)
                    fh.seek(off)
                    h.update(struct.pack("<Q", off))
                    h.update(fh.read(sample_size))
    return h.hexdigest()[:24]


class HessianDir:
    """Lazy directory-backed Hessian store that loads one matrix at a time."""

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        self._index: dict[str, Path] = {}
        self.metadata: dict = {}
        self.missing_files: list[str] = []
        manifest = self.directory / "manifest.json"
        if manifest.is_file():
            import json
            raw = json.loads(manifest.read_text(encoding="utf-8"))
            if isinstance(raw.get("__meta__"), dict):
                self.metadata = dict(raw["__meta__"])
            for name, fname in raw.items():
                if name == "__meta__" or not isinstance(fname, str):
                    continue
                p = self.directory / fname
                if p.is_file():
                    self._index[name] = p
                else:
                    self.missing_files.append(name)
        else:
            for p in self.directory.glob("*.pt"):
                self._index[p.stem] = p

    def __contains__(self, key: str) -> bool:
        return key in self._index

    def __len__(self) -> int:
        return len(self._index)

    def get(self, key: str, default=None):
        path = self._index.get(key)
        if path is None:
            return default
        return torch.load(path, map_location="cpu", weights_only=True)


def save_hessian_dir(hessians: dict[str, torch.Tensor], out_dir: str | Path, *,
                     save_dtype: torch.dtype = torch.float32,
                     metadata: dict | None = None) -> Path:
    """Write per-layer Hessians into out_dir transactionally under an exclusive directory lock."""
    import json
    import os
    import uuid

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    manifest_path = out_path / "manifest.json"
    lock_path = out_path / ".manifest.lock"
    pid_tag = f"{os.getpid()}_{uuid.uuid4().hex[:8]}"
    with _exclusive_file_lock(lock_path):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
        prev_meta = manifest.get("__meta__") if isinstance(manifest.get("__meta__"), dict) else {}
        new_fp = metadata.get("fingerprint") if isinstance(metadata, dict) else None
        # If starting a calibration for a different checkpoint fingerprint, reset stale manifest entries.
        if new_fp and prev_meta.get("fingerprint") and prev_meta.get("fingerprint") != new_fp:
            for old_name, old_fname in list(manifest.items()):
                if old_name != "__meta__" and isinstance(old_fname, str):
                    (out_path / old_fname).unlink(missing_ok=True)
            manifest = {}
            prev_meta = {}
        written: dict[str, str] = {}
        for name, mat in hessians.items():
            fname = _safe_filename(name)
            tmp = out_path / f"{fname}.{pid_tag}.tmp"
            t = mat.detach().to(device="cpu", dtype=save_dtype)
            torch.save(t, tmp)
            tmp.replace(out_path / fname)
            written[name] = fname
        manifest.update(written)
        if metadata is not None:
            merged_meta = dict(prev_meta)
            merged_meta.update(metadata)
            manifest["__meta__"] = merged_meta
        manifest_tmp = out_path / f"manifest.json.{pid_tag}.tmp"
        manifest_tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        manifest_tmp.replace(manifest_path)
    return out_path


def validate_hessian_dir(directory: str | Path, *, expected_fingerprint: str | None = None,
                         expected_architecture: str | None = None,
                         require_complete: bool = True) -> tuple[bool, str]:
    """Validate provenance, file integrity, and completion metadata of a HessianDir before reuse."""
    hdir = HessianDir(directory)
    if hdir.missing_files:
        return False, f"manifest references {len(hdir.missing_files)} missing Hessian file(s) (e.g. {hdir.missing_files[0]!r})"
    if len(hdir) == 0:
        return False, "no Hessian matrices found"
    meta = hdir.metadata
    if require_complete and not meta.get("complete", False):
        return False, "manifest missing 'complete: true' marker (unverified or interrupted calibration)"
    if expected_fingerprint and meta.get("fingerprint") != expected_fingerprint:
        return False, (
            f"checkpoint fingerprint mismatch (got {meta.get('fingerprint')!r}, "
            f"expected {expected_fingerprint!r})"
        )
    if expected_architecture and meta.get("architecture") and meta.get("architecture") != expected_architecture:
        return False, (
            f"architecture mismatch (got {meta.get('architecture')!r}, "
            f"expected {expected_architecture!r})"
        )
    return True, "ok"


@contextmanager
def collect_hessians(model, *, select=None, batch_rows=512, accum_dtype=torch.float32):
    """Yield a dict of CPU XᵀX matrices keyed by module name.

    Run representative forwards inside the context and save via save_hessian_dir
    or torch.save. Uses GPU FP32 matmul accumulation and frees GPU buffers
    immediately per forward call to stay safe on 4GB VRAM and bounded host RAM.
    """
    if batch_rows < 1:
        raise ValueError("batch_rows must be positive")
    hessians: dict[str, torch.Tensor] = {}
    handles = []
    forced = []

    def register(name, module):
        @torch.no_grad()
        def accumulate(_, args, kwargs):
            x = (args[0] if args else kwargs["input"]).detach()
            k = x.shape[-1]
            hessian = hessians.get(name)
            if hessian is None:
                hessian = hessians[name] = torch.zeros((k, k), dtype=accum_dtype, device="cpu")
            flat = x.reshape(-1, k)
            use_gpu = False
            if flat.is_cuda:
                free_vram, _ = torch.cuda.mem_get_info(flat.device)
                use_gpu = (k * k * 4 + (256 << 20)) <= free_vram
            if use_gpu:
                try:
                    # Prefer lower-triangle Triton SYRK when beneficial (~0.5x FLOPs, zero transpose copy).
                    from .syrk import syrk_gram

                    if flat.dtype in (torch.float32, torch.bfloat16) and flat.shape[0] <= max(batch_rows * 4, 2048):
                        acc = syrk_gram(flat, psd_tol=None, out_dtype=torch.float32)
                    else:
                        acc = torch.zeros((k, k), dtype=torch.float32, device=flat.device)
                        for rows in flat.split(batch_rows):
                            acc.add_(syrk_gram(rows if rows.dtype in (torch.float32, torch.bfloat16) else rows.float(),
                                               psd_tol=None, out_dtype=torch.float32))
                    hessian.add_(acc.to(device="cpu", dtype=accum_dtype))
                    del acc
                    return
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
            for rows in flat.split(batch_rows):
                rf = rows.to(device="cpu", dtype=accum_dtype)
                hessian.addmm_(rf.T, rf)

        handles.append(module.register_forward_pre_hook(accumulate, with_kwargs=True))
        if hasattr(module, "comfy_force_forward"):
            forced.append((module, module.comfy_force_forward))
            module.comfy_force_forward = True

    try:
        for name, module in model.named_modules():
            if _is_linear_like(module) and (select is None or select(name, module)):
                register(name, module)
        yield hessians
    finally:
        for handle in handles:
            handle.remove()
        for module, previous in forced:
            module.comfy_force_forward = previous


@contextmanager
def collect_output_hessians(model, *, select=None, batch_rows=512, accum_dtype=torch.float32):
    """Yield a dict of CPU output-gradient Gram matrices ``G^T G`` ([N, N]) for two-sided LDLQ.

    Run forward + backward passes inside the context (e.g. MSE or velocity loss wrt output).
    Uses lower-triangle Triton SYRK on CUDA when beneficial and immediately frees GPU buffers.
    """
    if batch_rows < 1:
        raise ValueError("batch_rows must be positive")
    h_outs: dict[str, torch.Tensor] = {}
    handles = []

    def register(name, module):
        @torch.no_grad()
        def accumulate_grad(_, __, grad_output):
            if not grad_output or grad_output[0] is None:
                return
            g = grad_output[0].detach()
            n = g.shape[-1]
            ho = h_outs.get(name)
            if ho is None:
                ho = h_outs[name] = torch.zeros((n, n), dtype=accum_dtype, device="cpu")
            flat = g.reshape(-1, n)
            use_gpu = False
            if flat.is_cuda:
                free_vram, _ = torch.cuda.mem_get_info(flat.device)
                use_gpu = (n * n * 4 + (256 << 20)) <= free_vram
            if use_gpu:
                try:
                    from .syrk import syrk_gram

                    if flat.dtype in (torch.float32, torch.bfloat16) and flat.shape[0] <= max(batch_rows * 4, 2048):
                        acc = syrk_gram(flat, psd_tol=None, out_dtype=torch.float32)
                    else:
                        acc = torch.zeros((n, n), dtype=torch.float32, device=flat.device)
                        for rows in flat.split(batch_rows):
                            acc.add_(syrk_gram(rows if rows.dtype in (torch.float32, torch.bfloat16) else rows.float(),
                                               psd_tol=None, out_dtype=torch.float32))
                    ho.add_(acc.to(device="cpu", dtype=accum_dtype))
                    del acc
                    return
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
            for rows in flat.split(batch_rows):
                rf = rows.to(device="cpu", dtype=accum_dtype)
                ho.addmm_(rf.T, rf)

        handles.append(module.register_full_backward_hook(accumulate_grad))

    try:
        for name, module in model.named_modules():
            if _is_linear_like(module) and (select is None or select(name, module)):
                register(name, module)
        yield h_outs
    finally:
        for handle in handles:
            handle.remove()
