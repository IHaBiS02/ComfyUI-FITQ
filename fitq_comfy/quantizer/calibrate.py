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


def fingerprint_checkpoint(source: str | Path) -> str:
    """Compute a fast, deterministic fingerprint of a checkpoint file or shard directory."""
    import hashlib
    src = Path(source)
    h = hashlib.sha256()
    files = sorted(src.glob("*.safetensors")) if src.is_dir() else [src]
    for f in files:
        st = f.stat()
        h.update(f.name.encode("utf-8"))
        h.update(str(st.st_size).encode("utf-8"))
        with f.open("rb") as fh:
            h.update(fh.read(65536))
    return h.hexdigest()[:24]


class HessianDir:
    """Lazy directory-backed Hessian store that loads one matrix at a time."""

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        self._index: dict[str, Path] = {}
        self.metadata: dict = {}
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
    """Write per-layer Hessians into out_dir, updating manifest.json atomically."""
    import json
    import os
    import uuid

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}
    pid_tag = f"{os.getpid()}_{uuid.uuid4().hex[:8]}"
    for name, mat in hessians.items():
        fname = _safe_filename(name)
        tmp = out_path / f"{fname}.{pid_tag}.tmp"
        t = mat.detach().to(device="cpu", dtype=save_dtype)
        torch.save(t, tmp)
        tmp.replace(out_path / fname)
        written[name] = fname
    manifest_path = out_path / "manifest.json"
    lock_path = out_path / ".manifest.lock"
    with _exclusive_file_lock(lock_path):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
        manifest.update(written)
        if metadata is not None:
            prev_meta = manifest.get("__meta__") if isinstance(manifest.get("__meta__"), dict) else {}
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
    """Validate provenance and completion metadata of a HessianDir before reuse."""
    hdir = HessianDir(directory)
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
                    # Keep temporary GPU Hessian in FP32 only for this single layer call.
                    acc = torch.zeros((k, k), dtype=torch.float32, device=flat.device)
                    for rows in flat.split(batch_rows):
                        rf = rows.float()
                        acc.addmm_(rf.T, rf)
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
