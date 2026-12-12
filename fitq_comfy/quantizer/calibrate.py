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


class HessianDir:
    """Lazy directory-backed Hessian store that loads one matrix at a time."""

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        self._index: dict[str, Path] = {}
        manifest = self.directory / "manifest.json"
        if manifest.is_file():
            import json
            for name, fname in json.loads(manifest.read_text(encoding="utf-8")).items():
                p = self.directory / fname
                if p.is_file():
                    self._index[name] = p
        else:
            for p in self.directory.glob("*.pt"):
                self._index[p.stem] = p

    def __contains__(self, key: str) -> bool:
        return key in self._index

    def get(self, key: str, default=None):
        path = self._index.get(key)
        if path is None:
            return default
        return torch.load(path, map_location="cpu", weights_only=True)


def save_hessian_dir(hessians: dict[str, torch.Tensor], out_dir: str | Path, *,
                     save_dtype: torch.dtype = torch.float32) -> Path:
    """Write per-layer Hessians into out_dir, updating manifest.json atomically."""
    import fcntl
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
    with lock_path.open("w") as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_EX)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
        manifest.update(written)
        manifest_tmp = out_path / f"manifest.json.{pid_tag}.tmp"
        manifest_tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        manifest_tmp.replace(manifest_path)
    return out_path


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
