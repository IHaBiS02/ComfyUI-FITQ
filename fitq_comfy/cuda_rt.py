# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 IHaBiS02 / comfyui-fitq contributors
# `_dlpack` helper idiom follows Comfy-Org/comfy-kitchen (Copyright 2025 Comfy Org, Apache-2.0).
"""Build and launch the FITQ CUDA kernels without nvcc.

Build artifacts default to the checkout's .cache/comfyui-fitq directory.
Set FITQ_CACHE_DIR to select another cache, such as ~/.cache/comfyui-fitq.
"""
import ctypes as ct
from functools import lru_cache
import hashlib
import importlib.util
import math
import os
import re
import shutil
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile
import threading

import torch

from .spec import _spec, ring_word_counts

_SOURCE = Path(__file__).resolve().parent / "csrc"
_CHECKOUT = _SOURCE.parent.parent
_DTYPE = {torch.float32: 0, torch.float16: 1, torch.bfloat16: 2}
_STREAM_DTYPES = (torch.int32, torch.uint32)
_CUTLASS_C = None
_CUTLASS_PROBED = False
_CUTLASS_UNSUPPORTED: set[tuple[int, str]] = set()
_EMPTY_CACHE = {}


def _is_cutlass_unsupported_error(exc: Exception) -> bool:
    if isinstance(exc, torch.OutOfMemoryError):
        return False
    msg = str(exc).lower()
    if any(bad in msg for bad in ("illegal memory access", "illegal address", "context is destroyed", "device-side assert", "out of memory")):
        return False
    return any(tok in msg for tok in (
        "unsupported", "not supported", "no kernel image", "not compiled",
        "sm_", "compute capability", "invalid configuration", "dtype", "alignment",
        "not implemented", "cutlass",
    ))


def _cutlass_c():
    global _CUTLASS_C, _CUTLASS_PROBED
    if not _CUTLASS_PROBED:
        _CUTLASS_PROBED = True
        try:
            from comfy_kitchen.backends.cuda import _C as ck_c
            if hasattr(ck_c, "cutlass_int8_dequant"):
                _CUTLASS_C = ck_c
        except Exception:
            _CUTLASS_C = None
    return _CUTLASS_C


def has_cutlass_int8(device) -> bool:
    dev = torch.device(device)
    if _cutlass_c() is None or dev.type != "cuda":
        return False
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    return ((idx, "cutlass_int8_dequant") not in _CUTLASS_UNSUPPORTED
            and torch.cuda.get_device_capability(dev)[0] >= 8)


def _empty_cuda(device, dtype):
    key = (device.index, dtype)
    t = _EMPTY_CACHE.get(key)
    if t is None:
        t = torch.empty(0, device=device, dtype=dtype)
        _EMPTY_CACHE[key] = t
    return t


def _dlpack(tensor: torch.Tensor):
    if tensor.requires_grad:
        tensor = tensor.detach()
    return tensor.__dlpack__(stream=-1)


def _aligned16_contiguous(tensor: torch.Tensor, dtype: torch.dtype | None = None) -> torch.Tensor:
    if dtype is not None and tensor.dtype != dtype:
        tensor = tensor.to(dtype)
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    return tensor if (tensor.data_ptr() & 15) == 0 else tensor.clone()


def _scale_exact_for_dtype(res_scale, out_dtype: torch.dtype, orig_dtype: torch.dtype | None = None) -> bool:
    """Return True if converting res_scale to out_dtype introduces zero rounding loss."""
    if res_scale is None or out_dtype == torch.float32:
        return True
    if isinstance(res_scale, torch.Tensor):
        src_dtype = res_scale.dtype if orig_dtype is None else orig_dtype
        return src_dtype == out_dtype
    val = float(res_scale)
    return float(torch.tensor(val, dtype=out_dtype).item()) == val


def _same_cuda_device(device: torch.device, *tensors) -> bool:
    if device.type != "cuda":
        return False
    for t in tensors:
        if isinstance(t, torch.Tensor) and t.device != device:
            return False
    return True


def cutlass_int8_dequant(a, b, x_scale, w_scale, out, *, bias=None, residual=None,
                         res_scale=None, res_scale_orig_dtype=None, col_offset=0) -> bool:
    """Run comfy_kitchen SM80+ CUTLASS INT8 GEMM with fused dequant, bias, and optional residual."""
    ck_c = _cutlass_c()
    if ck_c is None:
        return False
    if (a.ndim != 2 or b.ndim != 2 or out.ndim != 2
            or a.dtype != torch.int8 or b.dtype != torch.int8
            or not a.is_contiguous() or not b.is_contiguous()):
        return False
    m, k = a.shape
    n = b.shape[0]
    if (m < 1 or k < 16 or n < 16 or k % 16 or n % 16
            or b.shape[1] != k or x_scale.numel() != m or w_scale.numel() != n
            or out.shape[0] != m or not (0 <= col_offset <= out.shape[1] - n)):
        return False
    dtype_code = _DTYPE.get(out.dtype)
    if dtype_code is None:
        return False
    device = a.device
    if not _same_cuda_device(device, b, x_scale, w_scale, out, bias, residual, res_scale):
        return False
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    op_name = "cutlass_int8_dequant"
    with torch.cuda.device(device):
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
        if bias is None:
            bias_arg = _empty_cuda(device, out.dtype)
        else:
            if bias.numel() != n:
                return False
            bias_arg = _aligned16_contiguous(bias, out.dtype)
        ws_arg = _aligned16_contiguous(w_scale, torch.float32)
        xs_2d = _aligned16_contiguous(x_scale, torch.float32).reshape(m, 1)
        try:
            if residual is not None:
                op_name = "cutlass_int8_dequant_residual"
                if ((dev_idx, op_name) in _CUTLASS_UNSUPPORTED
                        or not hasattr(ck_c, op_name)
                        or not _scale_exact_for_dtype(res_scale, out.dtype, res_scale_orig_dtype)
                        or col_offset != 0 or out.shape[1] != n
                        or residual.dtype != out.dtype or residual.shape != out.shape
                        or not residual.is_contiguous()
                        or (residual.data_ptr() & 15) != 0 or (out.data_ptr() & 15) != 0):
                    return False
                if isinstance(res_scale, torch.Tensor):
                    if res_scale.numel() == 1:
                        rscale_arg = _aligned16_contiguous(res_scale.to(device=device, dtype=out.dtype).reshape(1).expand(n))
                    elif res_scale.numel() == n:
                        rscale_arg = _aligned16_contiguous(res_scale, out.dtype)
                    else:
                        return False
                else:
                    rscale_arg = torch.full((n,), 1.0 if res_scale is None else float(res_scale),
                                            device=device, dtype=out.dtype)
                return bool(ck_c.cutlass_int8_dequant_residual(
                    _dlpack(a), _dlpack(b), _dlpack(xs_2d), _dlpack(ws_arg),
                    _dlpack(bias_arg), _dlpack(rscale_arg), _dlpack(residual), _dlpack(out),
                    dtype_code, stream_ptr,
                ))
            if col_offset == 0 and out.shape[1] == n:
                if (dev_idx, op_name) in _CUTLASS_UNSUPPORTED:
                    return False
                return bool(ck_c.cutlass_int8_dequant(
                    _dlpack(a), _dlpack(b), _dlpack(xs_2d), _dlpack(ws_arg),
                    _dlpack(bias_arg), _dlpack(out), dtype_code, stream_ptr,
                ))
            op_name = "cutlass_int8_dequant_strided"
            if ((dev_idx, op_name) not in _CUTLASS_UNSUPPORTED
                    and hasattr(ck_c, op_name)
                    and out.is_contiguous() and (out.data_ptr() & 15) == 0
                    and (col_offset * out.element_size()) % 16 == 0):
                return bool(ck_c.cutlass_int8_dequant_strided(
                    _dlpack(a), _dlpack(b), _dlpack(xs_2d), _dlpack(ws_arg),
                    _dlpack(bias_arg), _dlpack(out), col_offset, dtype_code, stream_ptr,
                ))
            return False
        except TypeError:
            _CUTLASS_UNSUPPORTED.add((dev_idx, op_name))
            return False
        except RuntimeError as exc:
            if _is_cutlass_unsupported_error(exc):
                _CUTLASS_UNSUPPORTED.add((dev_idx, op_name))
                return False
            raise


def has_cutlass_int8_strided(device) -> bool:
    dev = torch.device(device)
    ck_c = _cutlass_c()
    if ck_c is None or dev.type != "cuda":
        return False
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    return ((idx, "cutlass_int8_dequant_strided") not in _CUTLASS_UNSUPPORTED
            and hasattr(ck_c, "cutlass_int8_dequant_strided")
            and torch.cuda.get_device_capability(dev)[0] >= 8)


def has_cutlass_int8_rank1(device) -> bool:
    dev = torch.device(device)
    ck_c = _cutlass_c()
    if ck_c is None or dev.type != "cuda":
        return False
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    return ((idx, "cutlass_int8_dequant_rank1") not in _CUTLASS_UNSUPPORTED
            and hasattr(ck_c, "cutlass_int8_dequant_rank1")
            and torch.cuda.get_device_capability(dev)[0] >= 8)


def has_cutlass_int8_rank1_residual(device) -> bool:
    dev = torch.device(device)
    ck_c = _cutlass_c()
    if ck_c is None or dev.type != "cuda":
        return False
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    return ((idx, "cutlass_int8_dequant_rank1_residual") not in _CUTLASS_UNSUPPORTED
            and hasattr(ck_c, "cutlass_int8_dequant_rank1_residual")
            and torch.cuda.get_device_capability(dev)[0] >= 8)


def cutlass_int8_dequant_rank1(a, b, x_scale, c_row, w_scale, out, *, bias=None,
                               residual=None, res_scale=None, res_scale_orig_dtype=None,
                               col_offset=0) -> bool:
    """Run comfy_kitchen SM80+ CUTLASS INT8 GEMM with fused rank-1 row correction + bias (+ optional residual)."""
    ck_c = _cutlass_c()
    if ck_c is None or not hasattr(ck_c, "cutlass_int8_dequant_rank1"):
        return False
    if (a.ndim != 2 or b.ndim != 2 or out.ndim != 2
            or a.dtype != torch.int8 or b.dtype != torch.int8
            or not a.is_contiguous() or not b.is_contiguous()):
        return False
    m, k = a.shape
    n = b.shape[0]
    if (m < 1 or k < 16 or n < 16 or k % 16 or n % 16
            or b.shape[1] != k or x_scale.numel() != m or c_row.numel() != m
            or w_scale.numel() != n or out.shape[0] != m
            or not (0 <= col_offset <= out.shape[1] - n)):
        return False
    dtype_code = _DTYPE.get(out.dtype)
    if dtype_code is None:
        return False
    device = a.device
    if not _same_cuda_device(device, b, x_scale, c_row, w_scale, out, bias, residual, res_scale):
        return False
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    op_name = "cutlass_int8_dequant_rank1"
    with torch.cuda.device(device):
        stream_ptr = torch.cuda.current_stream(device).cuda_stream
        if bias is None:
            bias_arg = _empty_cuda(device, out.dtype)
        else:
            if bias.numel() != n:
                return False
            bias_arg = _aligned16_contiguous(bias, out.dtype)
        ws_arg = _aligned16_contiguous(w_scale, torch.float32)
        xs_2d = _aligned16_contiguous(x_scale, torch.float32).reshape(m, 1)
        cr_2d = _aligned16_contiguous(c_row, torch.float32).reshape(m, 1)
        try:
            if residual is not None:
                op_name = "cutlass_int8_dequant_rank1_residual"
                if ((dev_idx, op_name) in _CUTLASS_UNSUPPORTED
                        or not hasattr(ck_c, op_name)
                        or not _scale_exact_for_dtype(res_scale, out.dtype, res_scale_orig_dtype)
                        or residual.dtype != out.dtype or residual.shape != out.shape
                        or not residual.is_contiguous()
                        or (residual.data_ptr() & 15) != 0 or (out.data_ptr() & 15) != 0):
                    return False
                if isinstance(res_scale, torch.Tensor):
                    if res_scale.numel() == 1:
                        rscale_arg = _aligned16_contiguous(res_scale.to(device=device, dtype=out.dtype).reshape(1).expand(n))
                    elif res_scale.numel() == n:
                        rscale_arg = _aligned16_contiguous(res_scale, out.dtype)
                    else:
                        return False
                else:
                    rscale_arg = torch.full((n,), 1.0 if res_scale is None else float(res_scale),
                                            device=device, dtype=out.dtype)
                if col_offset == 0 and out.shape[1] == n:
                    return bool(ck_c.cutlass_int8_dequant_rank1_residual(
                        _dlpack(a), _dlpack(b), _dlpack(xs_2d), _dlpack(cr_2d), _dlpack(ws_arg),
                        _dlpack(bias_arg), _dlpack(rscale_arg), _dlpack(residual), _dlpack(out),
                        dtype_code, stream_ptr,
                    ))
                op_name = "cutlass_int8_dequant_rank1_residual_strided"
                if ((dev_idx, op_name) not in _CUTLASS_UNSUPPORTED
                        and hasattr(ck_c, op_name)
                        and (col_offset * out.element_size()) % 16 == 0):
                    return bool(ck_c.cutlass_int8_dequant_rank1_residual_strided(
                        _dlpack(a), _dlpack(b), _dlpack(xs_2d), _dlpack(cr_2d), _dlpack(ws_arg),
                        _dlpack(bias_arg), _dlpack(rscale_arg), _dlpack(residual), _dlpack(out),
                        col_offset, dtype_code, stream_ptr,
                    ))
                return False
            if col_offset == 0 and out.shape[1] == n:
                if (dev_idx, op_name) in _CUTLASS_UNSUPPORTED:
                    return False
                return bool(ck_c.cutlass_int8_dequant_rank1(
                    _dlpack(a), _dlpack(b), _dlpack(xs_2d), _dlpack(cr_2d), _dlpack(ws_arg),
                    _dlpack(bias_arg), _dlpack(out), dtype_code, stream_ptr,
                ))
            op_name = "cutlass_int8_dequant_rank1_strided"
            if ((dev_idx, op_name) not in _CUTLASS_UNSUPPORTED
                    and hasattr(ck_c, op_name)
                    and out.is_contiguous() and (out.data_ptr() & 15) == 0
                    and (col_offset * out.element_size()) % 16 == 0):
                return bool(ck_c.cutlass_int8_dequant_rank1_strided(
                    _dlpack(a), _dlpack(b), _dlpack(xs_2d), _dlpack(cr_2d), _dlpack(ws_arg),
                    _dlpack(bias_arg), _dlpack(out), col_offset, dtype_code, stream_ptr,
                ))
            return False
        except TypeError:
            _CUTLASS_UNSUPPORTED.add((dev_idx, op_name))
            return False
        except RuntimeError as exc:
            if _is_cutlass_unsupported_error(exc):
                _CUTLASS_UNSUPPORTED.add((dev_idx, op_name))
                return False
            raise


def _try_writable_dir(path: Path) -> Path | None:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / f".write_probe_{os.getpid()}"
        probe.write_bytes(b"")
        probe.unlink(missing_ok=True)
        return path
    except OSError:
        return None


@lru_cache(maxsize=1)
def _cache() -> Path:
    env_dir = os.environ.get("FITQ_CACHE_DIR")
    if env_dir:
        directory = Path(env_dir).expanduser().resolve()
        directory.mkdir(parents=True, exist_ok=True)
        return directory
    candidates = [
        _CHECKOUT / ".cache" / "comfyui-fitq",
        Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "comfyui-fitq",
        Path(tempfile.gettempdir()) / f"comfyui-fitq-{os.getuid() if hasattr(os, 'getuid') else 'cache'}",
    ]
    for cand in candidates:
        resolved = _try_writable_dir(cand.expanduser().resolve())
        if resolved is not None:
            return resolved
    raise PermissionError(
        "No writable FITQ cache directory found; set FITQ_CACHE_DIR to a writable path."
    )


def _preferred_cuda_major() -> int:
    ver = getattr(torch.version, "cuda", None)
    if ver:
        try:
            return int(ver.split(".")[0])
        except (ValueError, IndexError):
            pass
    return 13


def _cuda_lib_dirs() -> list[Path]:
    site = Path(torch.__file__).resolve().parent.parent
    cu13 = [site / "nvidia" / "cu13" / "lib"]
    cu12 = [site / "nvidia" / "cuda_runtime" / "lib", site / "nvidia" / "cuda_nvrtc" / "lib"]
    candidates = (cu12 + cu13) if _preferred_cuda_major() == 12 else (cu13 + cu12)
    for env_var in ("CUDA_HOME", "CUDA_PATH"):
        val = os.environ.get(env_var)
        if val:
            base = Path(val)
            candidates.extend((base / "lib64", base / "lib"))
    candidates.extend((Path("/usr/local/cuda/lib64"), Path("/usr/local/cuda/lib")))
    seen: set[Path] = set()
    out: list[Path] = []
    for d in candidates:
        if d.is_dir() and d not in seen:
            seen.add(d)
            out.append(d)
    return out


def _cuda_include_dirs() -> list[Path]:
    site = Path(torch.__file__).resolve().parent.parent
    cu13 = [site / "nvidia" / "cu13" / "include"]
    cu12 = [site / "nvidia" / "cuda_runtime" / "include", site / "nvidia" / "cuda_nvrtc" / "include"]
    candidates = (cu12 + cu13) if _preferred_cuda_major() == 12 else (cu13 + cu12)
    triton = importlib.util.find_spec("triton")
    if triton is not None and triton.origin:
        candidates.append(Path(triton.origin).parent / "backends" / "nvidia" / "include")
    for env_var in ("CUDA_HOME", "CUDA_PATH"):
        val = os.environ.get(env_var)
        if val:
            candidates.append(Path(val) / "include")
    candidates.append(Path("/usr/local/cuda/include"))
    seen: set[Path] = set()
    out: list[Path] = []
    for d in candidates:
        if d.is_dir() and d not in seen:
            seen.add(d)
            out.append(d)
    return out


def _cuda_sonames(base: str) -> tuple[str, ...]:
    if _preferred_cuda_major() == 12:
        return (f"{base}.so.12", f"{base}.so.13", f"{base}.so")
    return (f"{base}.so.13", f"{base}.so.12", f"{base}.so")


def _find_cuda_lib(sonames: tuple[str, ...]) -> Path:
    for d in _cuda_lib_dirs():
        for name in sonames:
            p = d / name
            if p.is_file():
                return p
    raise FileNotFoundError(
        f"Could not locate any of {sonames} in {_cuda_lib_dirs()}. "
        "Install PyTorch with CUDA or CUDA 12/13 libraries."
    )


_DLL_DIRECTORY_HANDLES: list[object] = []
_DLL_DIRECTORY_PATHS: set[str] = set()
_DLL_DIRECTORY_LOCK = threading.Lock()
_NVRTC_BUILTIN_HANDLES: list[object] = []
_NVRTC_DLL_RE = re.compile(r"^nvrtc64_(\d+)_(\d+)\.dll$", re.IGNORECASE)
_NVRTC_BUILTINS_RE = re.compile(r"^nvrtc-builtins64_(\d+).*\.dll$", re.IGNORECASE)


def _clean_env_path(val: str) -> str:
    return val.strip().strip('"').strip()


def _register_dll_directory(directory: Path) -> None:
    """Register a DLL search directory on Windows and retain the handle for process lifetime."""
    add_dir = getattr(os, "add_dll_directory", None)
    if add_dir is None:
        return
    try:
        resolved = directory.resolve()
    except OSError:
        resolved = directory
    key = os.path.normcase(str(resolved))
    with _DLL_DIRECTORY_LOCK:
        if key in _DLL_DIRECTORY_PATHS:
            return
        handle = add_dir(str(resolved))
        _DLL_DIRECTORY_HANDLES.append(handle)
        _DLL_DIRECTORY_PATHS.add(key)


def _windows_nvrtc_dirs() -> list[Path]:
    torch_dir = Path(torch.__file__).resolve().parent
    site = torch_dir.parent
    cu13 = [site / "nvidia" / "cu13" / "bin", site / "nvidia" / "cu13" / "bin" / "x64"]
    cu12 = [site / "nvidia" / "cuda_nvrtc" / "bin", site / "nvidia" / "cuda_nvrtc" / "bin" / "x64"]
    candidates: list[Path] = [torch_dir / "lib"]
    candidates.extend((cu12 + cu13) if _preferred_cuda_major() == 12 else (cu13 + cu12))
    candidates.append(Path(sys.prefix) / "Library" / "bin")
    for env_var in ("CUDA_PATH", "CUDA_HOME"):
        raw = os.environ.get(env_var)
        if raw:
            cleaned = _clean_env_path(raw)
            if cleaned:
                base = Path(cleaned)
                candidates.extend((base / "bin", base / "bin" / "x64"))
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        cleaned = _clean_env_path(entry)
        if cleaned:
            candidates.append(Path(cleaned))
    seen: set[str] = set()
    out: list[Path] = []
    for d in candidates:
        try:
            resolved = d.resolve()
            if not resolved.is_dir():
                continue
        except OSError:
            continue
        key = os.path.normcase(str(resolved))
        if key not in seen:
            seen.add(key)
            out.append(resolved)
    return out


def _parse_windows_nvrtc_version(name: str) -> tuple[int, int]:
    m = _NVRTC_DLL_RE.match(name)
    if m:
        return int(m.group(1)), int(m.group(2))
    return 0, 0


def _matching_windows_builtins(nvrtc_path: Path) -> list[Path]:
    ver_num, _ = _parse_windows_nvrtc_version(nvrtc_path.name)
    ver_major = ver_num // 10 if ver_num >= 10 else 0
    matched: list[Path] = []
    fallback: list[Path] = []
    try:
        entries = list(nvrtc_path.parent.iterdir())
    except OSError:
        return []
    for p in entries:
        if not p.is_file():
            continue
        m = _NVRTC_BUILTINS_RE.match(p.name)
        if not m:
            continue
        b_ver = int(m.group(1))
        if ver_major and b_ver // 10 == ver_major:
            matched.append(p)
        else:
            fallback.append(p)
    return sorted(matched or fallback, key=lambda p: p.name.lower(), reverse=True)


def _windows_nvrtc_candidates() -> list[Path]:
    pref_major = _preferred_cuda_major()
    dirs = _windows_nvrtc_dirs()
    ranked: list[tuple[tuple[bool, bool, int, int, int], Path]] = []
    seen_files: set[str] = set()
    for dir_idx, d in enumerate(dirs):
        try:
            entries = list(d.iterdir())
        except OSError:
            continue
        for p in entries:
            if not p.is_file():
                continue
            low = p.name.lower()
            if not (low.startswith("nvrtc64_") and low.endswith(".dll")):
                continue
            key = os.path.normcase(str(p))
            if key in seen_files:
                continue
            seen_files.add(key)
            ver_num, patch_num = _parse_windows_nvrtc_version(p.name)
            matches_major = (ver_num // 10 == pref_major) if ver_num >= 10 else False
            has_builtins = bool(_matching_windows_builtins(p))
            ranked.append(((matches_major, has_builtins, ver_num, patch_num, -dir_idx), p))
    ranked.sort(key=lambda item: item[0], reverse=True)
    return [p for _, p in ranked]


def _find_windows_nvrtc() -> Path:
    cands = _windows_nvrtc_candidates()
    if cands:
        return cands[0]
    raise FileNotFoundError(
        f"Could not locate nvrtc64_*.dll in {_windows_nvrtc_dirs()}. "
        "Install PyTorch with CUDA or the NVIDIA CUDA NVRTC package."
    )


def _ptxas_candidates() -> list[Path]:
    is_win = sys.platform == "win32"
    exe = "ptxas.exe" if is_win else "ptxas"
    bw_exe = "ptxas-blackwell.exe" if is_win else "ptxas-blackwell"
    candidates: list[Path] = []
    for env_var in ("CUDA_HOME", "CUDA_PATH"):
        raw = os.environ.get(env_var)
        if raw:
            cleaned = _clean_env_path(raw)
            if cleaned:
                base = Path(cleaned)
                sub_dirs = (base / "bin", base / "bin" / "x64") if is_win else (base / "bin",)
                for sub in sub_dirs:
                    p = sub / exe
                    if p.is_file():
                        candidates.append(p)
    if not is_win:
        default_sys = Path("/usr/local/cuda/bin/ptxas")
        if default_sys.is_file():
            candidates.append(default_sys)
    found = shutil.which(exe)
    if found:
        candidates.append(Path(found))
    site = Path(torch.__file__).resolve().parent.parent
    wheel_rels = (
        ("nvidia/cu13/bin", "nvidia/cu13/bin/x64", "nvidia/cuda_nvcc/bin", "nvidia/cuda_nvcc/bin/x64")
        if is_win
        else ("nvidia/cu13/bin", "nvidia/cuda_nvcc/bin")
    )
    for rel in wheel_rels:
        p = site / rel / exe
        if p.is_file():
            candidates.append(p)
    triton = importlib.util.find_spec("triton")
    if triton is not None and triton.origin:
        triton_bin = Path(triton.origin).parent / "backends" / "nvidia" / "bin"
        for name in (bw_exe, exe):
            p = triton_bin / name
            if p.is_file():
                candidates.append(p)
    seen: set[str] = set()
    out: list[Path] = []
    for p in candidates:
        try:
            rp = p.resolve()
        except OSError:
            rp = p
        key = os.path.normcase(str(rp))
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def _ptxas_release(assembler: Path) -> tuple[int, int, str]:
    version = subprocess.check_output([str(assembler), "--version"], text=True)
    m = re.search(r"release\s+(\d+)\.(\d+)", version)
    if m:
        return int(m.group(1)), int(m.group(2)), version
    return 0, 0, version


def _ptxas(nvrtc_major: int = 0, nvrtc_minor: int = 0) -> tuple[Path, str]:
    cands = _ptxas_candidates()
    if not cands:
        raise FileNotFoundError(
            "Could not locate ptxas (checked CUDA_HOME/bin, /usr/local/cuda/bin, PATH, and Triton)."
        )
    parsed: list[tuple[Path, int, int, str]] = []
    errors: list[str] = []
    for p in cands:
        if not os.access(p, os.X_OK):
            errors.append(f"{p}: not executable")
            continue
        try:
            maj, min_, ver = _ptxas_release(p)
        except (OSError, subprocess.SubprocessError) as exc:
            errors.append(f"{p}: {exc}")
            continue
        parsed.append((p, maj, min_, ver))
    if not parsed:
        raise FileNotFoundError(f"No working ptxas found among {cands}: {'; '.join(errors)}")
    if nvrtc_major > 0:
        for p, maj, min_, ver in parsed:
            if (maj, min_) >= (nvrtc_major, nvrtc_minor):
                return p, ver
        # Known PTX 9.x -> 8.8/9.0/9.1 compatibility fallback for NVRTC 13.x + ptxas >= 12.9
        # (our kernels only emit SM80/SM86 instructions present since PTX 8.8; 12.8 remains rejected).
        if nvrtc_major == 13:
            compat = [item for item in parsed if (item[1], item[2]) >= (12, 9)]
            if compat:
                compat.sort(key=lambda item: (item[1], item[2]), reverse=True)
                return compat[0][0], compat[0][3]
        found_str = ", ".join(f"{p} ({maj}.{min_})" for p, maj, min_, _ in parsed)
        raise FileNotFoundError(
            f"No ptxas compatible with NVRTC {nvrtc_major}.{nvrtc_minor} found (checked: {found_str})"
        )
    # Prefer highest available assembler version when NVRTC version is unspecified.
    parsed.sort(key=lambda item: (item[1], item[2]), reverse=True)
    return parsed[0][0], parsed[0][3]


_CDLL_TYPE = ct.CDLL
_CUDA_SUCCESS = 0
_CUDA_ERROR_OUT_OF_MEMORY = 2
_CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
_CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT = 9
_DEFAULT_DYNAMIC_SHARED_LIMIT = 48 * 1024 - 256
_WIDE_WORDS = {
    "t2": 16, "t2p5": 20, "t3": 24, "t3p5": 28, "t4": 32, "t5": 40, "t6": 48,
    "fq0p5": 4, "fq0p75": 6, "fq1": 8, "fq1p25": 10, "fq1p5": 12, "fq1p75": 14,
    "fq2": 16, "fq2p5": 20, "fq3": 24, "fq3p5": 28, "fq4": 32, "fq4p5": 36,
    "fq5": 40, "fq5p5": 44, "fq6": 48,
}


class CtypesCudaOomError(RuntimeError):
    """Raised when the ctypes CUDA driver backend reports CUDA_ERROR_OUT_OF_MEMORY."""


def _load_cuda_driver_lib():
    if sys.platform == "win32":
        return ct.WinDLL("nvcuda.dll")
    return ct.CDLL("libcuda.so.1")


class _CtypesDriver:
    """Minimal ctypes wrapper around the CUDA Driver API functions."""

    def __init__(self, lib=None):
        if lib is None:
            lib = _load_cuda_driver_lib()
        self._lib = lib
        c_void_p = ct.c_void_p
        c_uint = ct.c_uint
        c_int = ct.c_int
        c_char_p = ct.c_char_p

        def _bind(name: str, argtypes: list, restype=c_int):
            try:
                fn = getattr(lib, name)
            except AttributeError as exc:
                raise RuntimeError(f"Missing CUDA driver symbol {name}") from exc
            fn.argtypes = argtypes
            fn.restype = restype
            return fn

        self.cuCtxGetCurrent = _bind("cuCtxGetCurrent", [ct.POINTER(c_void_p)])
        self.cuCtxGetDevice = _bind("cuCtxGetDevice", [ct.POINTER(c_int)])
        self.cuModuleLoadDataEx = _bind(
            "cuModuleLoadDataEx",
            [ct.POINTER(c_void_p), c_void_p, c_uint, c_void_p, c_void_p],
        )
        self.cuModuleGetFunction = _bind(
            "cuModuleGetFunction",
            [ct.POINTER(c_void_p), c_void_p, c_char_p],
        )
        self.cuFuncSetAttribute = _bind(
            "cuFuncSetAttribute",
            [c_void_p, c_int, c_int],
        )
        self.cuLaunchKernel = _bind(
            "cuLaunchKernel",
            [
                c_void_p,
                c_uint, c_uint, c_uint,
                c_uint, c_uint, c_uint,
                c_uint, c_void_p,
                ct.POINTER(c_void_p), c_void_p,
            ],
        )
        self.cuGetErrorString = _bind(
            "cuGetErrorString",
            [c_int, ct.POINTER(c_char_p)],
        )

    def check(self, result: int, operation: str) -> None:
        if result == _CUDA_SUCCESS:
            return
        msg_ptr = ct.c_char_p()
        try:
            self.cuGetErrorString(int(result), ct.byref(msg_ptr))
        except Exception:
            msg_ptr = ct.c_char_p(None)
        msg = msg_ptr.value.decode("utf-8", errors="replace") if msg_ptr.value else "unknown CUDA error"
        text = f"{operation} failed ({result}): {msg}"
        if result == _CUDA_ERROR_OUT_OF_MEMORY:
            raise CtypesCudaOomError(text)
        raise RuntimeError(text)


_CTYPES_DRIVER: _CtypesDriver | None = None
_CTYPES_DRIVER_LOCK = threading.Lock()


def _get_ctypes_driver() -> _CtypesDriver:
    global _CTYPES_DRIVER
    drv = _CTYPES_DRIVER
    if drv is not None:
        return drv
    with _CTYPES_DRIVER_LOCK:
        if _CTYPES_DRIVER is None:
            _CTYPES_DRIVER = _CtypesDriver()
        return _CTYPES_DRIVER


class _CtypesRuntime:
    """Pure-Python ctypes CUDA Driver runtime matching C++ fitq_rt_ext.Runtime 1:1."""

    def __init__(self, image: bytes, *, driver: _CtypesDriver | None = None):
        if isinstance(image, memoryview):
            image = image.tobytes()
        elif isinstance(image, bytearray):
            image = bytes(image)
        elif not isinstance(image, bytes):
            raise TypeError(f"Expected bytes image, got {type(image).__name__}")
        # create_string_buffer(bytes) preserves all bytes including embedded NULs AND appends
        # a trailing NUL so both ELF cubins and text PTX images are valid for cuModuleLoadDataEx.
        self._image_buf = ct.create_string_buffer(image)
        self._driver = driver
        self._contexts: dict[int, tuple[ct.c_void_p, dict[str, list]]] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _grid_size(blocks: int) -> int:
        if blocks < 0 or blocks > 0x7FFFFFFF:
            raise ValueError("FITQ CUDA grid is too large")
        return int(blocks)

    def _api(self) -> _CtypesDriver:
        return self._driver if self._driver is not None else _get_ctypes_driver()

    def _resolve(self, device: int, name: str, shared: int) -> ct.c_void_p:
        api = self._api()
        ctx = ct.c_void_p()
        bound_dev = ct.c_int(-1)
        api.check(api.cuCtxGetCurrent(ct.byref(ctx)), "cuCtxGetCurrent")
        if (
            not ctx.value
            or api.cuCtxGetDevice(ct.byref(bound_dev)) != _CUDA_SUCCESS
            or bound_dev.value != device
        ):
            # A newly spawned OS thread (e.g. ComfyUI's prompt worker) or a thread whose
            # driver context belongs to another GPU needs a non-blocking, zero-VRAM Runtime
            # API call to materialize and bind `device`'s primary context on this thread.
            torch.cuda.init()
            torch.cuda.set_device(device)
            torch.cuda.current_stream(device).query()
            api.check(api.cuCtxGetCurrent(ct.byref(ctx)), "cuCtxGetCurrent")
            dev_rc = api.cuCtxGetDevice(ct.byref(bound_dev))
            if not ctx.value or dev_rc != _CUDA_SUCCESS or bound_dev.value != device:
                raise RuntimeError(
                    f"Failed to bind CUDA driver context for device {device} "
                    f"(ctx={ctx.value}, cuCtxGetDevice rc={dev_rc}, bound_device={bound_dev.value})"
                )
        ctx_key = int(ctx.value)
        with self._lock:
            entry = self._contexts.get(ctx_key)
            if entry is None:
                mod = ct.c_void_p()
                api.check(
                    api.cuModuleLoadDataEx(
                        ct.byref(mod),
                        ct.cast(self._image_buf, ct.c_void_p),
                        0,
                        None,
                        None,
                    ),
                    "cuModuleLoadDataEx",
                )
                entry = (mod, {})
                self._contexts[ctx_key] = entry
            mod, funcs = entry
            fn_entry = funcs.get(name)
            if fn_entry is None:
                kernel = ct.c_void_p()
                api.check(
                    api.cuModuleGetFunction(ct.byref(kernel), mod, name.encode("utf-8")),
                    name,
                )
                if name.startswith("fitq_gemm_sm86_"):
                    api.cuFuncSetAttribute(
                        kernel,
                        _CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                        100,
                    )
                fn_entry = [kernel, 0]
                funcs[name] = fn_entry
            kernel, opted_in = fn_entry
            if shared > _DEFAULT_DYNAMIC_SHARED_LIMIT and shared > opted_in:
                api.check(
                    api.cuFuncSetAttribute(
                        kernel,
                        _CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                        int(shared),
                    ),
                    "cuFuncSetAttribute",
                )
                fn_entry[1] = int(shared)
            return kernel

    def _launch(self, name: str, device: int, grid, block, shared: int, params) -> None:
        with torch.cuda.device(device):
            stream_ptr = torch.cuda.current_stream(device).cuda_stream
            kernel = self._resolve(device, name, shared)
            api = self._api()
            api.check(
                api.cuLaunchKernel(
                    kernel,
                    int(grid[0]), int(grid[1]), int(grid[2]),
                    int(block[0]), int(block[1]), int(block[2]),
                    int(shared),
                    ct.c_void_p(stream_ptr),
                    params,
                    None,
                ),
                name,
            )

    def _launch_args(self, name: str, device: int, grid, block, shared: int, c_args: tuple) -> None:
        params = (ct.c_void_p * len(c_args))(*(ct.addressof(a) for a in c_args)) if c_args else None
        self._launch(name, device, grid, block, shared, params)

    def init_device(self, device: int, probe_symbol: str) -> None:
        with torch.cuda.device(device):
            _ = torch.cuda.current_stream(device).cuda_stream
            self._resolve(device, probe_symbol, 0)

    def launch_kernel(self, name: str, device: int, grid, block, shared: int, values) -> None:
        bufs = [(ct.c_char * len(v)).from_buffer_copy(v) for v in values]
        params = (ct.c_void_p * len(bufs))(*(ct.addressof(b) for b in bufs)) if bufs else None
        self._launch(name, device, grid, block, shared, params)

    def dequant_u8(self, device: int, words: int, out: int, tiles: int,
                   cols: int, code: int, nvals: int) -> None:
        c_args = (
            ct.c_size_t(words), ct.c_size_t(out),
            ct.c_int32(cols), ct.c_int32(code), ct.c_int32(nvals),
        )
        self._launch_args("fitq_dequant_tiles_u8", device, (tiles, 1, 1), (64, 1, 1), 0, c_args)

    def dequant_s8(self, device: int, words: int, out: int, cols: int, code: int,
                   n_start: int, n_chunk: int, words_per_row: int) -> None:
        words = int(words) + (int(n_start) // 16) * int(words_per_row) * 4
        c_args = (ct.c_size_t(words), ct.c_size_t(out), ct.c_int32(cols), ct.c_int32(code))
        if cols % 64 == 0:
            groups = self._grid_size((n_chunk // 16) * (cols // 64))
            self._launch_args("fitq_dequant_tiles_s8_c4", device, (groups, 1, 1), (256, 1, 1), 0, c_args)
        else:
            tiles = self._grid_size((n_chunk // 16) * (cols // 16))
            self._launch_args("fitq_dequant_tiles_s8", device, (tiles, 1, 1), (64, 1, 1), 0, c_args)

    def dequant_s8_centered(self, device: int, words: int, out: int, cols: int, code: int,
                            n_start: int, n_chunk: int, words_per_row: int) -> None:
        words = int(words) + (int(n_start) // 16) * int(words_per_row) * 4
        c_args = (ct.c_size_t(words), ct.c_size_t(out), ct.c_int32(cols), ct.c_int32(code))
        if cols % 64 == 0:
            groups = self._grid_size((n_chunk // 16) * (cols // 64))
            self._launch_args("fitq_dequant_tiles_s8_centered_c4", device, (groups, 1, 1), (256, 1, 1), 0, c_args)
        else:
            tiles = self._grid_size((n_chunk // 16) * (cols // 16))
            self._launch_args("fitq_dequant_tiles_s8_centered", device, (tiles, 1, 1), (64, 1, 1), 0, c_args)

    def bf16_rank1_epilogue(self, device: int, src: int, xscale: int, sum_: int,
                            effscale: int, bias: int, residual: int, out: int,
                            m: int, n: int, chunk: int, offset: int, residual_stride: int,
                            neg_rem_centre: float, res_scale: float, res_scales: int,
                            res_scale_stride: int) -> None:
        c_args = (
            ct.c_size_t(src), ct.c_size_t(xscale), ct.c_size_t(sum_), ct.c_size_t(effscale),
            ct.c_size_t(bias), ct.c_size_t(residual), ct.c_size_t(out),
            ct.c_int32(n), ct.c_int32(chunk), ct.c_int32(offset), ct.c_int64(residual_stride),
            ct.c_float(neg_rem_centre), ct.c_float(res_scale), ct.c_size_t(res_scales),
            ct.c_int32(res_scale_stride),
        )
        vec8 = (
            chunk % 8 == 0 and offset % 8 == 0 and n % 8 == 0
            and (src % 16 == 0) and (out % 16 == 0) and (effscale % 16 == 0)
            and (bias == 0 or bias % 16 == 0)
            and (residual == 0 or (residual % 16 == 0 and residual_stride % 8 == 0))
            and (res_scales == 0 or res_scale_stride == 0 or res_scales % 16 == 0)
        )
        if vec8:
            col_blocks = ((chunk // 8) + 255) // 256
            self._launch_args("fitq_bf16_rank1_epilogue_v8", device, (m, col_blocks, 1), (256, 1, 1), 0, c_args)
            return
        col_blocks = ((chunk // 4) + 255) // 256
        self._launch_args("fitq_bf16_rank1_epilogue_v4", device, (m, col_blocks, 1), (256, 1, 1), 0, c_args)

    def int32_epilogue(self, device: int, acc: int, xscale: int, sum_: int,
                       effscale: int, bias: int, residual: int, out: int,
                       m: int, n: int, chunk: int, offset: int, residual_stride: int,
                       dtype: int, bias_dtype: int, residual_dtype: int, shifted_centre: float,
                       res_scale: float, res_scales: int, res_scale_stride: int) -> None:
        vec4_bf16 = (
            dtype == 2
            and (bias == 0 or (bias_dtype == 2 and bias % 8 == 0))
            and (residual == 0 or (residual_dtype == 2 and residual % 8 == 0 and residual_stride % 4 == 0))
            and (res_scales == 0 or res_scale_stride == 0 or res_scales % 16 == 0)
            and chunk % 4 == 0 and offset % 4 == 0 and n % 4 == 0
            and (acc % 16 == 0) and (effscale % 16 == 0) and (out % 8 == 0)
        )
        if vec4_bf16:
            c_args = (
                ct.c_size_t(acc), ct.c_size_t(xscale), ct.c_size_t(sum_), ct.c_size_t(effscale),
                ct.c_size_t(bias), ct.c_size_t(residual), ct.c_size_t(out),
                ct.c_int32(n), ct.c_int32(chunk), ct.c_int32(offset), ct.c_int64(residual_stride),
                ct.c_float(shifted_centre), ct.c_float(res_scale), ct.c_size_t(res_scales),
                ct.c_int32(res_scale_stride),
            )
            col_blocks = ((chunk // 4) + 255) // 256
            self._launch_args("fitq_int32_epilogue_bf16_v4", device, (m, col_blocks, 1), (256, 1, 1), 0, c_args)
            return
        c_args = (
            ct.c_size_t(acc), ct.c_size_t(xscale), ct.c_size_t(sum_), ct.c_size_t(effscale),
            ct.c_size_t(bias), ct.c_size_t(residual), ct.c_size_t(out),
            ct.c_int32(n), ct.c_int32(chunk), ct.c_int32(offset), ct.c_int64(residual_stride),
            ct.c_int32(dtype), ct.c_int32(bias_dtype), ct.c_int32(residual_dtype),
            ct.c_float(shifted_centre), ct.c_float(res_scale), ct.c_size_t(res_scales),
            ct.c_int32(res_scale_stride),
        )
        col_blocks = (chunk + 255) // 256
        self._launch_args("fitq_int32_epilogue", device, (m, col_blocks, 1), (256, 1, 1), 0, c_args)

    def fwht_quant_i8(self, device: int, x: int, signs: int, out: int,
                      scale: int, sum_: int, scratch: int, rows: int,
                      cols: int, rot: int, norm: float, dtype: int, act: int) -> None:
        c_args = (
            ct.c_size_t(x), ct.c_size_t(signs), ct.c_size_t(out),
            ct.c_size_t(scale), ct.c_size_t(sum_), ct.c_size_t(scratch),
            ct.c_int32(cols), ct.c_int32(rot), ct.c_float(norm),
            ct.c_int32(dtype), ct.c_int32(act),
        )
        batch = min(cols, max(rot, 1024)) if scratch else cols
        shared = (batch + (batch >> 5)) * 4
        threads = 1024 if batch >= 8192 else (512 if batch >= 4096 else 256)
        self._launch_args("fitq_fwht_quant_i8", device, (rows, 1, 1), (threads, 1, 1), shared, c_args)

    def fwht_quant_i8_block(self, device: int, x: int, signs: int, out: int,
                            scales: int, sums: int, scratch: int, rows: int,
                            cols: int, rot: int, block_size: int, norm: float,
                            dtype: int, act: int) -> None:
        c_args = (
            ct.c_size_t(x), ct.c_size_t(signs), ct.c_size_t(out),
            ct.c_size_t(scales), ct.c_size_t(sums), ct.c_size_t(scratch),
            ct.c_int32(cols), ct.c_int32(rot), ct.c_int32(block_size),
            ct.c_float(norm), ct.c_int32(dtype), ct.c_int32(act),
        )
        batch = min(cols, max(rot, 1024)) if scratch else cols
        shared = (batch + (batch >> 5)) * 4
        threads = 1024 if batch >= 8192 else (512 if batch >= 4096 else 256)
        self._launch_args("fitq2_fwht_quant_i8_block", device, (rows, 1, 1), (threads, 1, 1), shared, c_args)

    def block_a8_accum(self, device: int, dot_s8: int, x_scale_blk: int, sum_a_blk: int,
                       f_acc: int, m: int, chunk: int, clear: int) -> None:
        c_args = (
            ct.c_size_t(dot_s8), ct.c_size_t(x_scale_blk), ct.c_size_t(sum_a_blk),
            ct.c_size_t(f_acc), ct.c_int32(chunk), ct.c_int32(clear),
        )
        col_blocks = (chunk + 255) // 256
        self._launch_args("fitq2_block_a8_accum", device, (m, col_blocks, 1), (256, 1, 1), 0, c_args)

    def block_a8_epilogue(self, device: int, f_acc: int, weighted_sum_a: int, eff_scale: int,
                          bias: int, residual: int, out: int, m: int, n: int, chunk: int,
                          offset: int, residual_stride: int, dtype: int, bias_dtype: int,
                          residual_dtype: int, centre: float, res_scale: float,
                          res_scales: int, res_scale_stride: int) -> None:
        c_args = (
            ct.c_size_t(f_acc), ct.c_size_t(weighted_sum_a), ct.c_size_t(eff_scale),
            ct.c_size_t(bias), ct.c_size_t(residual), ct.c_size_t(out),
            ct.c_int32(n), ct.c_int32(chunk), ct.c_int32(offset), ct.c_int64(residual_stride),
            ct.c_int32(dtype), ct.c_int32(bias_dtype), ct.c_int32(residual_dtype),
            ct.c_float(centre), ct.c_float(res_scale), ct.c_size_t(res_scales),
            ct.c_int32(res_scale_stride),
        )
        col_blocks = (chunk + 255) // 256
        self._launch_args("fitq2_block_a8_epilogue", device, (m, col_blocks, 1), (256, 1, 1), 0, c_args)

    def gemm_sm86(self, name: str, device: int, x: int, words: int,
                  xscale: int, sum_: int, effscale: int, bias: int,
                  residual: int, out: int, m: int, n: int, k: int, dtype: int,
                  bias_dtype: int, residual_dtype: int, res_scale: float,
                  res_scales: int, res_scale_stride: int) -> None:
        c_args = (
            ct.c_size_t(x), ct.c_size_t(words), ct.c_size_t(xscale), ct.c_size_t(sum_),
            ct.c_size_t(effscale), ct.c_size_t(bias), ct.c_size_t(residual), ct.c_size_t(out),
            ct.c_int32(m), ct.c_int32(n), ct.c_int32(k),
            ct.c_int32(dtype), ct.c_int32(bias_dtype), ct.c_int32(residual_dtype),
            ct.c_float(res_scale), ct.c_size_t(res_scales), ct.c_int32(res_scale_stride),
        )
        small = m <= 64 or k % 64 != 0
        if not small and n >= 256 and m >= 256 and (dtype != 2 or (out & 3) == 0):
            words_w = _WIDE_WORDS.get(name.rsplit("_", 1)[-1], 32)
            smem = 3 * (128 * 16 + 16 * 4 * words_w) * 4
            tiles = self._grid_size(((n + 255) // 256) * ((m + 127) // 128))
            self._launch_args(f"{name}_wide", device, (tiles, 1, 1), (256, 1, 1), smem, c_args)
            return
        bm = 64 if small else 128
        tiles = self._grid_size(((n + 63) // 64) * ((m + bm - 1) // bm))
        self._launch_args(f"{name}_small" if small else name, device, (tiles, 1, 1), (2 * bm, 1, 1), 0, c_args)

    def inv_hadamard(self, device: int, inp: int, signs: int, bias: int,
                     residual: int, out: int, rows: int, cols: int, rot: int,
                     norm: float, in_dtype: int, out_dtype: int, bias_dtype: int,
                     residual_dtype: int, res_scale: float, res_scales: int,
                     res_scale_stride: int) -> None:
        c_args = (
            ct.c_size_t(inp), ct.c_size_t(signs), ct.c_size_t(bias), ct.c_size_t(residual),
            ct.c_size_t(out), ct.c_int32(cols), ct.c_int32(rot), ct.c_float(norm),
            ct.c_int32(in_dtype), ct.c_int32(out_dtype), ct.c_int32(bias_dtype),
            ct.c_int32(residual_dtype), ct.c_float(res_scale), ct.c_size_t(res_scales),
            ct.c_int32(res_scale_stride),
        )
        tiles = self._grid_size((cols // rot) * rows)
        self._launch_args("fitq_inv_hadamard", device, (tiles, 1, 1), (rot, 1, 1), rot * 4, c_args)


class _CtypesExtension:
    Runtime = _CtypesRuntime
    CudaOomError = CtypesCudaOomError


_CTYPES_EXT = _CtypesExtension()


_CPP_EXT_FAILED = False
_OOM_ERROR_TYPES_CACHE: tuple[type[BaseException], ...] | None = None
_NVRTC_LIB = None
_NVRTC_LOCK = threading.Lock()


def _force_ctypes_env() -> bool:
    return os.environ.get("FITQ_USE_CTYPES", "").strip().lower() in ("1", "true", "yes", "on")


@lru_cache(maxsize=1)
def _cpp_toolchain_available() -> bool:
    if sys.platform != "linux" or shutil.which("g++") is None:
        return False
    py_inc = sysconfig.get_path("include")
    if not py_inc or not (Path(py_inc) / "Python.h").is_file():
        return False
    try:
        _find_cuda_lib(_cuda_sonames("libcudart"))
    except FileNotFoundError:
        return False
    return any((d / "cuda_runtime.h").is_file() for d in _cuda_include_dirs())


def _use_ctypes_backend() -> bool:
    if sys.platform == "win32":
        return True
    if _force_ctypes_env():
        return True
    if _CPP_EXT_FAILED:
        return True
    return not _cpp_toolchain_available()


def _nvrtc_supports_cubin(lib) -> bool:
    """Return True when the NVRTC library genuinely exposes direct CUBIN emission."""
    if isinstance(lib, _CDLL_TYPE):
        return hasattr(lib, "nvrtcGetCUBINSize") and hasattr(lib, "nvrtcGetCUBIN")
    for sym in ("nvrtcGetCUBINSize", "nvrtcGetCUBIN"):
        if sym in getattr(lib, "__dict__", {}):
            val = lib.__dict__[sym]
        elif any(sym in cls.__dict__ for cls in type(lib).__mro__):
            val = getattr(lib, sym)
        else:
            return False
        if not callable(val):
            return False
    return True


_DEVICE_RUNTIME_STATUS: dict[tuple[int, str], tuple[bool, str | None]] = {}


def oom_error_types() -> tuple[type[BaseException], ...]:
    """Return PyTorch and FITQ CUDA driver OOM exception classes (O(1) hot path)."""
    global _OOM_ERROR_TYPES_CACHE
    if _use_ctypes_backend():
        return (torch.OutOfMemoryError, CtypesCudaOomError)
    cached = _OOM_ERROR_TYPES_CACHE
    if cached is not None:
        return cached
    types: list[type[BaseException]] = [torch.OutOfMemoryError, CtypesCudaOomError]
    try:
        ext = _extension()
        drv_oom = getattr(ext, "CudaOomError", None)
        if drv_oom is not None and drv_oom not in types:
            types.append(drv_oom)
    except Exception:
        pass
    result = tuple(types)
    _OOM_ERROR_TYPES_CACHE = result
    return result


_VERIFIED_RUNTIMES: dict[tuple[int, str], object] = {}
_VERIFIED_RUNTIME_LOCKS: dict[tuple[int, str], threading.Lock] = {}
_VERIFIED_RUNTIME_LOCKS_GUARD = threading.Lock()


def _get_verified_runtime_lock(cache_key: tuple[int, str]) -> threading.Lock:
    with _VERIFIED_RUNTIME_LOCKS_GUARD:
        lock = _VERIFIED_RUNTIME_LOCKS.get(cache_key)
        if lock is None:
            lock = threading.Lock()
            _VERIFIED_RUNTIME_LOCKS[cache_key] = lock
        return lock


@lru_cache(maxsize=1)
def _toolchain_available() -> bool:
    """Return True when a usable FITQ CUDA JIT toolchain (Linux or Windows) is available."""
    if sys.platform == "win32":
        try:
            _cache()
            _get_ctypes_driver()
            lib = _nvrtc()
            major, minor = ct.c_int(), ct.c_int()
            _check_nvrtc(lib, lib.nvrtcVersion(ct.byref(major), ct.byref(minor)))
        except (FileNotFoundError, OSError, RuntimeError):
            return False
        return True
    if sys.platform != "linux":
        return False
    try:
        _cache()
        if _force_ctypes_env() or not _cpp_toolchain_available():
            _get_ctypes_driver()
        lib = _nvrtc()
        major, minor = ct.c_int(), ct.c_int()
        _check_nvrtc(lib, lib.nvrtcVersion(ct.byref(major), ct.byref(minor)))
        if not _nvrtc_supports_cubin(lib):
            _ptxas(major.value, minor.value)
    except (FileNotFoundError, OSError, RuntimeError, subprocess.SubprocessError):
        return False
    return True


def is_toolchain_available() -> bool:
    """Return True when the FITQ CUDA JIT toolchain is present (Linux or Windows)."""
    return _toolchain_available()


def _check_verified_device_runtime(
    device: torch.device,
    source_name: str,
    probe_symbol: str,
) -> bool:
    if not _toolchain_available():
        return False
    dev = torch.device(device)
    if dev.type != "cuda":
        return False
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    cache_key = (idx, source_name)
    cached = _DEVICE_RUNTIME_STATUS.get(cache_key)
    if cached is not None:
        return cached[0]
    try:
        cap = torch.cuda.get_device_capability(dev)
    except Exception:
        return False
    if cap < (8, 0):
        _DEVICE_RUNTIME_STATUS[cache_key] = (False, f"SM{cap[0]}{cap[1]} < SM80")
        return False
    with torch.cuda.device(dev):
        if torch.cuda.is_current_stream_capturing():
            return False
    try:
        _load_verified_runtime(dev, source_name=source_name, probe_symbol=probe_symbol)
        _DEVICE_RUNTIME_STATUS[cache_key] = (True, None)
        return True
    except Exception as exc:
        # Cache stable platform/compilation errors, not transient OOMs.
        if not isinstance(exc, oom_error_types()):
            _DEVICE_RUNTIME_STATUS[cache_key] = (False, str(exc))
        return False


def is_inference_runtime_available(device: torch.device) -> bool:
    """Return True when FITQ 1.0 inference kernels compile and load on `device` (SM80+)."""
    return _check_verified_device_runtime(device, "fitq_kernels.cu", "fitq_dequant_tiles_s8")


def is_v2_inference_runtime_available(device: torch.device) -> bool:
    """Return True when FITQ 2.0 inference kernels compile and load on `device` (SM80+)."""
    return _check_verified_device_runtime(device, "fitq_kernels_v2.cu", "fitq_dequant_tiles_s8")


def is_encoder_runtime_available(device: torch.device) -> bool:
    """Return True when FITQ 1.0 encoder kernels compile and load on `device` (SM80+)."""
    return _check_verified_device_runtime(device, "fitq_encoder.cu", "fitq_encode_t4_32")


def is_v2_encoder_runtime_available(device: torch.device) -> bool:
    """Return True when FITQ 2.0 encoder kernels compile and load on `device` (SM80+)."""
    return _check_verified_device_runtime(device, "fitq_encoder_v2.cu", "fitq_encode_fq4_32")


def is_runtime_available(device: torch.device | None = None) -> bool:
    """Return True when the FITQ CUDA runtime is buildable/loadable (for `device` if specified)."""
    if device is None:
        return is_toolchain_available()
    return is_inference_runtime_available(device)


def _clear_runtime_available_cache() -> None:
    global _CTYPES_DRIVER, _NVRTC_LIB, _CPP_EXT_FAILED, _OOM_ERROR_TYPES_CACHE
    _toolchain_available.cache_clear()
    _cpp_toolchain_available.cache_clear()
    _DEVICE_RUNTIME_STATUS.clear()
    _VERIFIED_RUNTIMES.clear()
    with _VERIFIED_RUNTIME_LOCKS_GUARD:
        _VERIFIED_RUNTIME_LOCKS.clear()
    _CUTLASS_UNSUPPORTED.clear()
    _runtime.cache_clear()
    _source_runtime.cache_clear()
    _CPP_EXT_FAILED = False
    _OOM_ERROR_TYPES_CACHE = None
    with _CTYPES_DRIVER_LOCK:
        _CTYPES_DRIVER = None
    with _NVRTC_LOCK:
        _NVRTC_LIB = None


is_runtime_available.cache_clear = _clear_runtime_available_cache


def _key(source, *settings):
    digest = hashlib.sha256(source)
    for setting in settings:
        digest.update(b"\0" + str(setting).encode())
    return digest.hexdigest()[:32]


def _write_cached_bytes(target: Path, data: bytes) -> None:
    if target.is_file():
        return
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        out = Path(temp) / target.name
        out.write_bytes(data)
        try:
            os.replace(out, target)
        except PermissionError:
            if not target.is_file():
                raise


def _build_cached(target, command, files=None):
    if target.is_file():
        return
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        directory = Path(temp)
        for name, data in (files or {}).items():
            (directory / name).write_bytes(data)
        output = directory / target.name
        subprocess.run([*command, "-o", str(output)], cwd=directory, check=True)
        try:
            os.replace(output, target)
        except PermissionError:
            if not target.is_file():
                raise


@lru_cache(maxsize=1)
def _cpp_extension():
    if os.name != "posix":
        raise RuntimeError(
            "C++ fitq_rt_ext builder supports Linux (POSIX) only; "
            "use the pure-Python ctypes CUDA driver runtime on Windows."
        )
    if shutil.which("g++") is None:
        raise FileNotFoundError("g++ not found on PATH; install g++ to compile the FITQ CUDA runtime wrapper.")
    source = _SOURCE / "fitq_rt_ext.cpp"
    torch_home = Path(torch.__file__).resolve().parent
    cudart = _find_cuda_lib(_cuda_sonames("libcudart"))
    inc_flags = [f"-I{d}" for d in _cuda_include_dirs()]
    flags = [
        "-std=c++20", "-O3", "-shared", "-fPIC", "-fvisibility=hidden",
        f"-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}",
        f"-I{sysconfig.get_path('include')}", f"-I{torch_home / 'include'}",
        *inc_flags, str(source),
        f"-L{torch_home / 'lib'}", f"-Wl,-rpath,{torch_home / 'lib'}",
        f"-L{cudart.parent}", f"-Wl,-rpath,{cudart.parent}",
        "-lc10_cuda", "-lc10", f"-l:{cudart.name}", "-ldl",
    ]
    compiler = subprocess.check_output(["g++", "--version"], text=True)
    key = _key(source.read_bytes(), torch.__version__, sys.version, compiler, *flags)
    target = _cache() / f"fitq_rt_ext-{key}{sysconfig.get_config_var('EXT_SUFFIX')}"
    _build_cached(target, ["g++", *flags])
    spec = importlib.util.spec_from_file_location("fitq_rt_ext", target)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _extension():
    """Return the active CUDA runtime backend (C++ fitq_rt_ext on Linux, ctypes on Windows/fallback)."""
    global _CPP_EXT_FAILED, _OOM_ERROR_TYPES_CACHE
    if _use_ctypes_backend():
        return _CTYPES_EXT
    try:
        return _cpp_extension()
    except (FileNotFoundError, OSError, ImportError, subprocess.SubprocessError):
        _CPP_EXT_FAILED = True
        _OOM_ERROR_TYPES_CACHE = None
        try:
            _get_ctypes_driver()
            return _CTYPES_EXT
        except Exception:
            pass
        raise


def _bind_nvrtc_symbols(lib):
    ptr, string, size = ct.c_void_p, ct.c_char_p, ct.c_size_t
    signatures = {
        "nvrtcVersion": [ct.POINTER(ct.c_int), ct.POINTER(ct.c_int)],
        "nvrtcCreateProgram": [ct.POINTER(ptr), string, string, ct.c_int,
                               ct.POINTER(string), ct.POINTER(string)],
        "nvrtcCompileProgram": [ptr, ct.c_int, ct.POINTER(string)],
        "nvrtcGetProgramLogSize": [ptr, ct.POINTER(size)],
        "nvrtcGetProgramLog": [ptr, ptr],
        "nvrtcGetPTXSize": [ptr, ct.POINTER(size)],
        "nvrtcGetPTX": [ptr, ptr],
        "nvrtcDestroyProgram": [ct.POINTER(ptr)],
        "nvrtcGetErrorString": [ct.c_int],
    }
    for name, args in signatures.items():
        try:
            fn = getattr(lib, name)
        except AttributeError as exc:
            raise RuntimeError(f"Missing NVRTC symbol {name}") from exc
        fn.argtypes = args
        if name != "nvrtcGetErrorString":
            fn.restype = ct.c_int
    lib.nvrtcGetErrorString.restype = string
    for opt_name, opt_args in (
        ("nvrtcGetCUBINSize", [ptr, ct.POINTER(size)]),
        ("nvrtcGetCUBIN", [ptr, ptr]),
    ):
        fn = getattr(lib, opt_name, None)
        if fn is not None:
            fn.argtypes = opt_args
            fn.restype = ct.c_int
    return lib


def _probe_nvrtc_compile(lib) -> None:
    """Verify NVRTC and its builtins DLL can compile a minimal 1-line kernel."""
    _nvrtc_ptx(
        lib,
        b'extern "C" __global__ void _fitq_probe(){}',
        (b"--gpu-architecture=compute_80",),
        "_fitq_probe.cu",
    )


def _nvrtc():
    global _NVRTC_LIB
    cached = _NVRTC_LIB
    if cached is not None:
        return cached
    with _NVRTC_LOCK:
        if _NVRTC_LIB is not None:
            return _NVRTC_LIB
        if sys.platform == "win32":
            cands = _windows_nvrtc_candidates()
            if not cands:
                raise FileNotFoundError(
                    f"Could not locate nvrtc64_*.dll in {_windows_nvrtc_dirs()}. "
                    "Install PyTorch with CUDA or the NVIDIA CUDA NVRTC package."
                )
            failures: list[str] = []
            for nvrtc_path in cands:
                try:
                    _register_dll_directory(nvrtc_path.parent)
                    for bpath in _matching_windows_builtins(nvrtc_path):
                        try:
                            _NVRTC_BUILTIN_HANDLES.append(ct.CDLL(str(bpath)))
                        except OSError:
                            pass
                    lib = _bind_nvrtc_symbols(ct.CDLL(str(nvrtc_path)))
                    _probe_nvrtc_compile(lib)
                    _NVRTC_LIB = lib
                    return lib
                except (OSError, RuntimeError, FileNotFoundError) as exc:
                    failures.append(f"{nvrtc_path}: {exc}")
            raise RuntimeError(
                "Failed to load a working Windows NVRTC DLL:\n  " + "\n  ".join(failures)
            )
        nvrtc_path = _find_cuda_lib(_cuda_sonames("libnvrtc"))
        lib = _bind_nvrtc_symbols(ct.CDLL(str(nvrtc_path)))
        _NVRTC_LIB = lib
        return lib


def _check_nvrtc(lib, result):
    if result:
        raw = lib.nvrtcGetErrorString(int(result))
        msg = raw.decode(errors="replace") if raw else f"unknown NVRTC error ({result})"
        raise RuntimeError(msg)


def _nvrtc_ptx(lib, source, options, source_name="fitq_kernels.cu"):
    program = ct.c_void_p()
    _check_nvrtc(lib, lib.nvrtcCreateProgram(
        ct.byref(program), source, source_name.encode(), 0, None, None
    ))
    try:
        flags = (ct.c_char_p * len(options))(*options)
        result = lib.nvrtcCompileProgram(program, len(flags), flags)
        size = ct.c_size_t()
        if result:
            _check_nvrtc(lib, lib.nvrtcGetProgramLogSize(program, ct.byref(size)))
            log = ct.create_string_buffer(size.value)
            _check_nvrtc(lib, lib.nvrtcGetProgramLog(program, log))
            raise RuntimeError(f"NVRTC compilation failed\n{log.value.decode(errors='replace')}")
        _check_nvrtc(lib, lib.nvrtcGetPTXSize(program, ct.byref(size)))
        ptx = ct.create_string_buffer(size.value)
        _check_nvrtc(lib, lib.nvrtcGetPTX(program, ptx))
        return ptx.value
    finally:
        lib.nvrtcDestroyProgram(ct.byref(program))


def _nvrtc_cubin(lib, source, options, source_name="fitq_kernels.cu") -> bytes:
    program = ct.c_void_p()
    _check_nvrtc(lib, lib.nvrtcCreateProgram(
        ct.byref(program), source, source_name.encode(), 0, None, None
    ))
    try:
        flags = (ct.c_char_p * len(options))(*options)
        result = lib.nvrtcCompileProgram(program, len(flags), flags)
        size = ct.c_size_t()
        if result:
            _check_nvrtc(lib, lib.nvrtcGetProgramLogSize(program, ct.byref(size)))
            log = ct.create_string_buffer(size.value)
            _check_nvrtc(lib, lib.nvrtcGetProgramLog(program, log))
            raise RuntimeError(f"NVRTC CUBIN compilation failed\n{log.value.decode(errors='replace')}")
        _check_nvrtc(lib, lib.nvrtcGetCUBINSize(program, ct.byref(size)))
        if size.value == 0:
            raise RuntimeError("NVRTC returned an empty CUBIN")
        cubin = ct.create_string_buffer(size.value)
        _check_nvrtc(lib, lib.nvrtcGetCUBIN(program, cubin))
        return cubin.raw
    finally:
        lib.nvrtcDestroyProgram(ct.byref(program))


def build_cubin(source_name="fitq_kernels.cu", *, arch=86) -> Path:
    """Compile a cubin, defaulting to SM86. Uses direct NVRTC CUBIN (no ptxas), falling back to ptxas."""
    source_path = _SOURCE / source_name
    source = source_path.read_bytes()
    nvrtc = _nvrtc()
    major, minor = ct.c_int(), ct.c_int()
    _check_nvrtc(nvrtc, nvrtc.nvrtcVersion(ct.byref(major), ct.byref(minor)))

    nvrtc_cubin_exc: Exception | None = None
    if _nvrtc_supports_cubin(nvrtc):
        sm_options = (
            f"--gpu-architecture=sm_{arch}".encode(), b"--std=c++17", b"--fmad=false",
            b"--prec-div=true", b"--ftz=false",
        )
        key = _key(source, major.value, minor.value, "nvrtc_cubin", *sm_options)
        target = _cache() / f"{source_path.stem}-sm{arch}-{key}.cubin"
        if target.is_file():
            return target
        try:
            cubin = _nvrtc_cubin(nvrtc, source, sm_options, source_path.name)
            _write_cached_bytes(target, cubin)
            return target
        except Exception as exc:
            nvrtc_cubin_exc = exc

    # Fallback: compile PTX with NVRTC and assemble with ptxas (e.g. older NVRTC or ptxas-blackwell).
    options = (f"--gpu-architecture=compute_{arch}".encode(), b"--std=c++17", b"--fmad=false",
               b"--prec-div=true", b"--ftz=false")
    try:
        assembler, assembler_version = _ptxas(major.value, minor.value)
    except FileNotFoundError:
        if nvrtc_cubin_exc is not None:
            raise nvrtc_cubin_exc
        raise
    # When falling back to a slightly older ptxas (>= 12.9) with NVRTC 13.x, clamp PTX 9.x
    # header to the highest PTX ISA that ptxas release accepts (kernels only use PTX <= 8.8 ops).
    ptx_version = None
    m_rel = re.search(r"release\s+(\d+)\.(\d+)", assembler_version)
    if m_rel and major.value == 13:
        asm_ver = (int(m_rel.group(1)), int(m_rel.group(2)))
        if asm_ver < (major.value, minor.value):
            ptx_version = {(12, 9): b"8.8", (13, 0): b"9.0", (13, 1): b"9.1"}.get(asm_ver)
    key = _key(source, major.value, minor.value, assembler_version, *options, ptx_version)
    target = _cache() / f"{source_path.stem}-sm{arch}-{key}.cubin"
    if not target.is_file():
        ptx = _nvrtc_ptx(nvrtc, source, options, source_path.name)
        if ptx_version:
            ptx = re.sub(rb"(?m)^\.version 9\.\d+$", b".version " + ptx_version, ptx)
        _build_cached(target, [str(assembler), f"-arch=sm_{arch}", "kernels.ptx"],
                      {"kernels.ptx": ptx})
    return target


def build_ptx(source_name="fitq_kernels.cu", *, arch=80) -> Path:
    """Compile forward-compatible NVRTC PTX for driver-JIT loading (e.g. SM90/SM120 fallback)."""
    source_path = _SOURCE / source_name
    source = source_path.read_bytes()
    options = (f"--gpu-architecture=compute_{arch}".encode(), b"--std=c++17", b"--fmad=false",
               b"--prec-div=true", b"--ftz=false")
    nvrtc = _nvrtc()
    major, minor = ct.c_int(), ct.c_int()
    _check_nvrtc(nvrtc, nvrtc.nvrtcVersion(ct.byref(major), ct.byref(minor)))
    key = _key(source, major.value, minor.value, *options, "ptx")
    target = _cache() / f"{source_path.stem}-compute{arch}-{key}.ptx"
    if not target.is_file():
        ptx = _nvrtc_ptx(nvrtc, source, options, source_path.name)
        _write_cached_bytes(target, ptx)
    return target


def _compatible_cubin_arches(arch: int) -> list[int]:
    """Return binary-compatible cubin targets strictly within the same SM major version."""
    major = arch // 10
    if major == 8:
        cands = [arch]
        for cand in (89, 86, 80):
            if cand < arch and cand not in cands:
                cands.append(cand)
        return cands
    # CUDA cubins are NOT binary-compatible across compute-capability major versions (e.g. SM8x -> SM90/SM120).
    return [arch]


def _ptx_fallback_arches(arch: int) -> list[int]:
    """Return forward-compatible PTX targets for CUDA driver JIT."""
    cands = [arch]
    for cand in (90, 89, 86, 80):
        if cand < arch and cand not in cands:
            cands.append(cand)
    return cands


def _load_verified_runtime(
    device: torch.device,
    *,
    source_name: str = "fitq_kernels.cu",
    probe_symbol: str = "fitq_dequant_tiles_s8",
):
    dev = torch.device(device)
    if dev.type != "cuda":
        raise ValueError("A CUDA device is required")
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    cache_key = (idx, source_name)
    cached = _VERIFIED_RUNTIMES.get(cache_key)
    if cached is not None:
        return cached
    with _get_verified_runtime_lock(cache_key):
        cached = _VERIFIED_RUNTIMES.get(cache_key)
        if cached is not None:
            return cached
        cap = torch.cuda.get_device_capability(dev)
        if cap < (8, 0):
            raise RuntimeError(f"FITQ CUDA kernels require SM80+, got SM{cap[0]}{cap[1]}")
        arch = _device_arch(dev)
        ext = _extension()
        oom_types = oom_error_types()
        last_exc: Exception | None = None
        # 1. Native / same-major cubin path (direct NVRTC CUBIN or ptxas fallback).
        for target_arch in _compatible_cubin_arches(arch):
            try:
                rt = ext.Runtime(build_cubin(source_name, arch=target_arch).read_bytes())
                rt.init_device(idx, probe_symbol)
                _VERIFIED_RUNTIMES[cache_key] = rt
                return rt
            except oom_types:
                raise
            except Exception as exc:
                last_exc = exc
        # 2. Forward-compatible PTX driver-JIT path (e.g. SM90/SM120 when NVRTC/ptxas lacks native target).
        for ptx_arch in _ptx_fallback_arches(arch):
            try:
                rt = ext.Runtime(build_ptx(source_name, arch=ptx_arch).read_bytes())
                rt.init_device(idx, probe_symbol)
                _VERIFIED_RUNTIMES[cache_key] = rt
                return rt
            except oom_types:
                raise
            except Exception as exc:
                last_exc = exc
        raise last_exc


@lru_cache(maxsize=None)
def _runtime(arch=86):
    oom_types = oom_error_types()
    last_exc = None
    for target_arch in _compatible_cubin_arches(arch):
        try:
            return _extension().Runtime(build_cubin(arch=target_arch).read_bytes())
        except oom_types:
            raise
        except Exception as exc:
            last_exc = exc
    for ptx_arch in _ptx_fallback_arches(arch):
        try:
            return _extension().Runtime(build_ptx(arch=ptx_arch).read_bytes())
        except oom_types:
            raise
        except Exception as exc:
            last_exc = exc
    raise last_exc


def _device_arch(device):
    major, minor = torch.cuda.get_device_capability(device)
    if major == 8:
        if minor >= 9:
            return 89
        return 80 if minor < 6 else 86
    return major * 10 + minor


def _device_runtime(device):
    return _load_verified_runtime(device, source_name="fitq_kernels.cu", probe_symbol="fitq_dequant_tiles_s8")


def _device_runtime_v2(device):
    return _load_verified_runtime(device, source_name="fitq_kernels_v2.cu", probe_symbol="fitq_dequant_tiles_s8")


def _device_runtime_for_spec(device, spec):
    return _device_runtime_v2(device) if spec.version >= 2 else _device_runtime(device)


def _check(tensor, name, device, dtypes, shape=None):
    if (tensor.device != device or not tensor.is_cuda or not tensor.is_contiguous()
            or tensor.dtype not in dtypes or (shape is not None and tensor.shape != shape)):
        raise ValueError(f"{name} must be contiguous CUDA {tuple(dtypes)} on {device}"
                         + (f" with shape {shape}" if shape is not None else ""))


def _ptr(tensor):
    return tensor.data_ptr() if tensor is not None else 0


def _dtype(tensor):
    return _DTYPE[tensor.dtype] if tensor is not None else 0


def _signs(sign_bits, x, cols, rot):
    if rot == 1:
        return 0
    if sign_bits is None:
        raise ValueError("A rotation with block size > 1 requires packed signs")
    _check(sign_bits, "sign_bits", x.device, (torch.uint8,), (4 * ((cols + 31) // 32),))
    return _ptr(sign_bits)


def _rotation(rot, cols, maximum):
    if not 1 <= rot <= maximum or rot & (rot - 1) or cols < 1 or cols % rot:
        raise ValueError(f"Rotation block must be a power of two up to {maximum} dividing {cols}")
    return 1.0 / math.sqrt(rot)


def dequant_u8(code, words, N, K):
    """Decode tile-major int32/uint32 streams into a [N,K] CUDA uint8 tensor."""
    spec = _spec(code)
    if N < 1 or K < 1 or N % 16 or K % 16:
        raise ValueError("N and K must be positive multiples of 16")
    _check(words, "words", words.device, _STREAM_DTYPES, (N // 16, K // 16 * spec.W))
    out = torch.empty((N, K), device=words.device, dtype=torch.uint8)
    _device_runtime_for_spec(words.device, spec).dequant_u8(
        words.device.index, _ptr(words), _ptr(out),
        N // 16 * (K // 16), K, spec.code_id, 256,
    )
    return out


def dequant_s8(code, words, N, K, n_start=0, n_chunk=None):
    """Decode a tile-aligned N slice to contiguous signed int8 weights."""
    spec = _spec(code)
    n_chunk = N - n_start if n_chunk is None else n_chunk
    if (N < 1 or K < 1 or n_start < 0 or n_chunk < 1 or n_start + n_chunk > N
            or any(v % 16 for v in (N, K, n_start, n_chunk))):
        raise ValueError("Expected positive tile-aligned dimensions and an in-bounds N slice")
    _check(words, "words", words.device, _STREAM_DTYPES, (N // 16, K // 16 * spec.W))
    out = torch.empty((n_chunk, K), device=words.device, dtype=torch.int8)
    _device_runtime_for_spec(words.device, spec).dequant_s8(
        words.device.index, _ptr(words), _ptr(out), K, spec.code_id,
        n_start, n_chunk, words.shape[1],
    )
    return out


def dequant_s8_centered(code, words, N, K, n_start=0, n_chunk=None):
    """Decode a tile-aligned N slice to centered signed int8 weights."""
    spec = _spec(code)
    n_chunk = N - n_start if n_chunk is None else n_chunk
    if (N < 1 or K < 1 or n_start < 0 or n_chunk < 1 or n_start + n_chunk > N
            or any(v % 16 for v in (N, K, n_start, n_chunk))):
        raise ValueError("Expected positive tile-aligned dimensions and an in-bounds N slice")
    _check(words, "words", words.device, _STREAM_DTYPES, (N // 16, K // 16 * spec.W))
    out = torch.empty((n_chunk, K), device=words.device, dtype=torch.int8)
    _device_runtime_for_spec(words.device, spec).dequant_s8_centered(
        words.device.index, _ptr(words), _ptr(out), K, spec.code_id,
        n_start, n_chunk, words.shape[1],
    )
    return out


def bf16_rank1_epilogue(src, x_scale, sum_a, eff_scale, rem_centre, out, *,
                        col_offset=0, bias=None, residual=None, res_scale=1.0):
    """Vectorized 4xBF16 rank-1 correction + bias + residual + chunk scatter epilogue."""
    m, chunk = src.shape
    device = src.device
    _check(src, "src", device, (torch.bfloat16,))
    _check(x_scale, "x_scale", device, (torch.float32,), (m,))
    _check(sum_a, "sum_a", device, (torch.int32,), (m,))
    _check(eff_scale, "eff_scale", device, (torch.float32,), (chunk,))
    _check(out, "out", device, (torch.bfloat16,))
    if (m < 1 or chunk < 1 or chunk % 4 or col_offset % 4 or out.shape[1] % 4
            or out.ndim != 2 or out.shape[0] != m or not 0 <= col_offset <= out.shape[1] - chunk
            or (src.data_ptr() & 7) or (out.data_ptr() & 7) or (eff_scale.data_ptr() & 15)):
        raise ValueError("bf16_rank1_epilogue requires 4-col aligned BF16 tensors")
    if bias is not None:
        _check(bias, "bias", device, (torch.bfloat16,), (chunk,))
        if bias.data_ptr() & 7:
            raise ValueError("bf16_rank1_epilogue bias must be 8-byte aligned")
    if residual is not None:
        if residual.shape == out.shape:
            residual = residual[:, col_offset:col_offset + chunk]
        if (residual.shape != src.shape or residual.device != device or residual.dtype != torch.bfloat16
                or residual.stride(1) != 1 or residual.stride(0) % 4 or (residual.data_ptr() & 7)):
            raise ValueError("bf16_rank1_epilogue residual must be 4-col aligned BF16")
    scales, res_scale, scale_stride = _residual_scale(res_scale, device, chunk)
    _device_runtime(device).bf16_rank1_epilogue(
        device.index, _ptr(src), _ptr(x_scale), _ptr(sum_a), _ptr(eff_scale),
        _ptr(bias), _ptr(residual), _ptr(out), m, out.shape[1], chunk, col_offset,
        0 if residual is None else residual.stride(0), float(-rem_centre),
        res_scale, _ptr(scales), scale_stride,
    )


def _residual_scale(scale, device, n):
    if isinstance(scale, torch.Tensor):
        if scale.numel() not in (1, n) or scale.device != device:
            raise ValueError("Expected a device scalar or per-column residual scale")
        if scale.numel() != 1:
            scale = _aligned16_contiguous(scale, torch.float32)
            return scale, 0.0, 1
        scale = scale.to(torch.float32).contiguous()
        return scale, 0.0, 0
    return None, float(scale), 0


def int32_epilogue(acc, x_scale, sum_a, eff_scale, shifted_centre, out, *,
                   col_offset=0, bias=None, residual=None, res_scale=1.0):
    """Write one contiguous accumulator chunk to a slice of the full output."""
    m, chunk = acc.shape
    device = acc.device
    _check(acc, "acc", device, (torch.int32,))
    _check(x_scale, "x_scale", device, (torch.float32,), (m,))
    _check(sum_a, "sum_a", device, (torch.int32,), (m,))
    _check(eff_scale, "eff_scale", device, (torch.float32,), (chunk,))
    _check(out, "out", device, _DTYPE)
    if m < 1 or chunk < 1 or out.ndim != 2 or out.shape[0] != m or not 0 <= col_offset <= out.shape[1] - chunk:
        raise ValueError("Accumulator does not fit the output slice")
    if bias is not None:
        _check(bias, "bias", device, _DTYPE, (chunk,))
    if residual is not None:
        if residual.shape == out.shape:
            residual = residual[:, col_offset:col_offset + chunk]
        if (residual.shape != acc.shape or residual.device != device or residual.dtype not in _DTYPE
                or residual.stride(1) != 1):
            raise ValueError("Residual must be a CUDA matrix with unit column stride")
    scales, res_scale, scale_stride = _residual_scale(res_scale, device, chunk)
    _device_runtime(device).int32_epilogue(
        device.index, _ptr(acc), _ptr(x_scale), _ptr(sum_a), _ptr(eff_scale),
        _ptr(bias), _ptr(residual), _ptr(out), m, out.shape[1], chunk, col_offset,
        0 if residual is None else residual.stride(0), _dtype(out), _dtype(bias),
        _dtype(residual), shifted_centre, res_scale, _ptr(scales), scale_stride,
    )


def decode_ring_u8(code, words, nvals):
    """Decode one tile or short ring on CUDA. Input pad bits must be zero."""
    spec = _spec(code)
    wc, wf = ring_word_counts(spec, nvals)
    _check(words, "words", words.device, _STREAM_DTYPES, (wc + wf,))
    out = torch.empty(nvals, device=words.device, dtype=torch.uint8)
    _device_runtime_for_spec(words.device, spec).dequant_u8(
        words.device.index, _ptr(words), _ptr(out), 1, 16, spec.code_id, nvals,
    )
    return out


def fwht_quant_i8_block(x, block_size=128, sign_bits=None, rot_in=1, act_code=0):
    """FITQ 2.0 normative Block-b_a8 dynamic INT8 activation quantization (ties-to-even, 1e-8 floor).

    Returns (a_i8 [M, K], scales_f32 [M, K // block_size], sums_i32 [M, K // block_size]).
    """
    _check(x, "x", x.device, _DTYPE)
    if x.ndim != 2 or x.shape[0] < 1 or act_code not in (0, 1, 2, 3):
        raise ValueError("Expected a nonempty input matrix and act_code 0..3")
    m, width = x.shape
    halves = 2 if act_code in (1, 3) else 1
    if width % halves:
        raise ValueError("Gated activations require two equal input halves")
    k = width // halves
    if block_size < 16 or block_size % 16 != 0 or k % block_size != 0:
        raise ValueError(f"block_size={block_size} must be a positive multiple of 16 dividing K={k}")
    norm = _rotation(rot_in, k, 4096)
    signs = _signs(sign_bits, x, k, rot_in)
    num_blocks = k // block_size
    out = torch.empty((m, k), device=x.device, dtype=torch.int8)
    scales = torch.empty((m, num_blocks), device=x.device, dtype=torch.float32)
    sums = torch.empty((m, num_blocks), device=x.device, dtype=torch.int32)
    rt = _device_runtime_v2(x.device)
    x_dtype = _dtype(x)
    if k <= 16384:
        rt.fwht_quant_i8_block(
            x.device.index, _ptr(x), signs, _ptr(out), _ptr(scales), _ptr(sums),
            0, m, k, rot_in, block_size, norm, x_dtype, act_code,
        )
    else:
        max_rows = max(1, (64 * 1024 * 1024) // (4 * k))
        chunk_rows = min(m, max_rows)
        scratch = torch.empty((chunk_rows, k), device=x.device, dtype=torch.float32)
        for start in range(0, m, chunk_rows):
            stop = min(start + chunk_rows, m)
            rows = stop - start
            rt.fwht_quant_i8_block(
                x.device.index, _ptr(x[start:stop]), signs, _ptr(out[start:stop]),
                _ptr(scales[start:stop]), _ptr(sums[start:stop]), _ptr(scratch),
                rows, k, rot_in, block_size, norm, x_dtype, act_code,
            )
    return out, scales, sums


def block_a8_accum(dot_s8, x_scale_blk, sum_a_blk, f_acc, *, clear=False):
    """Accumulate one block's int32 dot product (dot_s8 + 128*sum_a_blk) * x_scale_blk into FP32 f_acc."""
    m, chunk = dot_s8.shape
    device = dot_s8.device
    _check(dot_s8, "dot_s8", device, (torch.int32,))
    _check(x_scale_blk, "x_scale_blk", device, (torch.float32,), (m,))
    _check(sum_a_blk, "sum_a_blk", device, (torch.int32,), (m,))
    _check(f_acc, "f_acc", device, (torch.float32,), (m, chunk))
    _device_runtime_v2(device).block_a8_accum(
        device.index, _ptr(dot_s8), _ptr(x_scale_blk), _ptr(sum_a_blk),
        _ptr(f_acc), m, chunk, 1 if clear else 0,
    )


def block_a8_epilogue(f_acc, weighted_sum_a, eff_scale, centre, out, *,
                      col_offset=0, bias=None, residual=None, res_scale=1.0):
    """Finalize block-A8 FP32 accumulator with factored-centre, bias, and residual epilogue."""
    m, chunk = f_acc.shape
    device = f_acc.device
    _check(f_acc, "f_acc", device, (torch.float32,))
    _check(weighted_sum_a, "weighted_sum_a", device, (torch.float32,), (m,))
    _check(eff_scale, "eff_scale", device, (torch.float32,), (chunk,))
    _check(out, "out", device, _DTYPE)
    if m < 1 or chunk < 1 or out.ndim != 2 or out.shape[0] != m or not 0 <= col_offset <= out.shape[1] - chunk:
        raise ValueError("Block-A8 accumulator does not fit the output slice")
    if bias is not None:
        _check(bias, "bias", device, _DTYPE, (chunk,))
    if residual is not None:
        if residual.shape == out.shape:
            residual = residual[:, col_offset:col_offset + chunk]
        if (residual.shape != f_acc.shape or residual.device != device or residual.dtype not in _DTYPE
                or residual.stride(1) != 1):
            raise ValueError("Residual must be a CUDA matrix with unit column stride")
    scales, res_scale, scale_stride = _residual_scale(res_scale, device, chunk)
    _device_runtime_v2(device).block_a8_epilogue(
        device.index, _ptr(f_acc), _ptr(weighted_sum_a), _ptr(eff_scale),
        _ptr(bias), _ptr(residual), _ptr(out), m, out.shape[1], chunk, col_offset,
        0 if residual is None else residual.stride(0), _dtype(out), _dtype(bias),
        _dtype(residual), float(centre), res_scale, _ptr(scales), scale_stride,
    )


def fwht_quant_i8(x, sign_bits=None, rot_in=1, act_code=0):
    """Return (int8 activations, fp32 scales, int32 sums), with one scale per row."""
    _check(x, "x", x.device, _DTYPE)
    if x.ndim != 2 or x.shape[0] < 1 or act_code not in (0, 1, 2, 3):
        raise ValueError("Expected a nonempty input matrix and act_code 0..3")
    m, width = x.shape
    halves = 2 if act_code in (1, 3) else 1
    if width % halves:
        raise ValueError("Gated activations require two equal input halves")
    k = width // halves
    norm = _rotation(rot_in, k, 4096)
    signs = _signs(sign_bits, x, k, rot_in)
    out = torch.empty((m, k), device=x.device, dtype=torch.int8)
    scales = torch.empty(m, device=x.device, dtype=torch.float32)
    sums = torch.empty(m, device=x.device, dtype=torch.int32)
    rt = _device_runtime(x.device)
    x_dtype = _dtype(x)
    if k <= 16384:
        rt.fwht_quant_i8(x.device.index, _ptr(x), signs, _ptr(out), _ptr(scales),
                         _ptr(sums), 0, m, k, rot_in, norm, x_dtype, act_code)
    else:
        # Bound FP32 scratch for K > 16384 to <= 64 MiB by row-chunking (avoids multi-GiB OOM on 4 GB GPUs).
        max_rows = max(1, (64 * 1024 * 1024) // (4 * k))
        chunk_rows = min(m, max_rows)
        scratch = torch.empty((chunk_rows, k), device=x.device, dtype=torch.float32)
        for start in range(0, m, chunk_rows):
            stop = min(start + chunk_rows, m)
            rows = stop - start
            rt.fwht_quant_i8(
                x.device.index, _ptr(x[start:stop]), signs, _ptr(out[start:stop]),
                _ptr(scales[start:stop]), _ptr(sums[start:stop]), _ptr(scratch),
                rows, k, rot_in, norm, x_dtype, act_code,
            )
    return out, scales, sums


def _epilogue(x, m, n, out_dtype, bias, residual):
    if out_dtype not in _DTYPE:
        raise ValueError("Output dtype must be fp32, fp16, or bf16")
    if bias is not None:
        _check(bias, "bias", x.device, _DTYPE, (n,))
    if residual is not None:
        _check(residual, "residual", x.device, _DTYPE, (m, n))


def inv_hadamard(y, sign_bits=None, rot_out=1, *, out_dtype=None, bias=None,
                 residual=None, res_scale=1.0):
    """Inverse output rotation followed by original-basis bias and residual."""
    _check(y, "y", y.device, _DTYPE)
    if y.ndim != 2 or y.shape[0] < 1:
        raise ValueError("Expected a nonempty output matrix")
    m, n = y.shape
    norm = _rotation(rot_out, n, 128)
    signs = _signs(sign_bits, y, n, rot_out)
    out_dtype = y.dtype if out_dtype is None else out_dtype
    _epilogue(y, m, n, out_dtype, bias, residual)
    out = torch.empty_like(y, dtype=out_dtype)
    scales, res_scale, scale_stride = _residual_scale(res_scale, y.device, n)
    _device_runtime(y.device).inv_hadamard(y.device.index, _ptr(y), signs, _ptr(bias), _ptr(residual),
                            _ptr(out), m, n, rot_out, norm, _dtype(y), _DTYPE[out_dtype],
                            _dtype(bias), _dtype(residual), res_scale, _ptr(scales), scale_stride)
    return out


def gemm_sm86(code, a, words, x_scale, sum_a, eff_scale, *, bias=None, residual=None,
              res_scale=1.0, out_dtype=torch.bfloat16, sign_out=None, rot_out=1):
    """Multiply quantized activations by packed weights. eff_scale is fp32 unit*s_row."""
    spec = _spec(code)
    _check(a, "a", a.device, (torch.int8,))
    if a.ndim != 2 or a.shape[0] < 1 or a.shape[1] < 1 or a.shape[1] % 16:
        raise ValueError("a must have shape [M,K] with M >= 1 and K a positive multiple of 16")
    m, k = a.shape
    if k > 65536:
        raise ValueError(f"K={k} exceeds safe int32 accumulator limit (65536)")
    n = eff_scale.numel()
    _rotation(rot_out, n, 128)
    if n % 16:
        raise ValueError("N must be a multiple of 16")
    _check(words, "words", a.device, _STREAM_DTYPES, (n // 16, k // 16 * spec.W))
    _check(x_scale, "x_scale", a.device, (torch.float32,), (m,))
    _check(sum_a, "sum_a", a.device, (torch.int32,), (m,))
    _check(eff_scale, "eff_scale", a.device, (torch.float32,), (n,))
    _epilogue(a, m, n, out_dtype, bias, residual)
    _signs(sign_out, a, n, rot_out)
    if k % 32:
        # Pack a dummy final K tile for the fused kernel's 32-wide MMA.
        a = torch.nn.functional.pad(a, (0, 16))
        padding = words.new_zeros((n // 16, spec.W))
        words = torch.cat((words, padding), dim=1)
        k += 16
    if _ptr(a) % 16:
        a = a.clone()
    if _ptr(words) % 16:
        words = words.clone()
    intermediate = rot_out > 1
    out = torch.empty((m, n), device=a.device, dtype=torch.float32 if intermediate else out_dtype)
    kernel_bias = None if intermediate else bias
    kernel_residual = None if intermediate else residual
    scales, kernel_res_scale, scale_stride = _residual_scale(
        1.0 if intermediate else res_scale, a.device, n
    )
    _device_runtime_for_spec(a.device, spec).gemm_sm86(
        f"fitq_gemm_sm86_{spec.name}", a.device.index, _ptr(a), _ptr(words),
        _ptr(x_scale), _ptr(sum_a), _ptr(eff_scale), _ptr(kernel_bias),
        _ptr(kernel_residual), _ptr(out), m, n, k, _dtype(out),
        _dtype(kernel_bias), _dtype(kernel_residual), kernel_res_scale, _ptr(scales), scale_stride,
    )
    if intermediate:
        return inv_hadamard(out, sign_out, rot_out, out_dtype=out_dtype, bias=bias,
                            residual=residual, res_scale=res_scale)
    return out


@lru_cache(maxsize=None)
def _source_runtime(source_name, arch):
    return _extension().Runtime(build_cubin(source_name, arch=arch).read_bytes())


def launch_kernel(name, device, grid, block, args, *, shared_bytes=0, source_name=None):
    """Launch a symbol from the default or specified source on the current PyTorch stream.

    Pack each scalar as a separate bytes object using struct.pack. CUDA tensor
    arguments are passed by address and must be on device.
    """
    import struct

    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("A CUDA device is required")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    packed = []
    for arg in args:
        if isinstance(arg, torch.Tensor):
            if arg.device != device:
                raise ValueError("Kernel tensor argument is on a different device")
            arg = struct.pack("=Q", _ptr(arg))
        if not isinstance(arg, bytes) or not arg:
            raise ValueError("Kernel arguments must be CUDA tensors or nonempty packed bytes")
        packed.append(arg)
    runtime = (
        _load_verified_runtime(device, source_name="fitq_kernels.cu", probe_symbol=name)
        if source_name is None
        else _load_verified_runtime(device, source_name=source_name, probe_symbol=name)
    )
    runtime.launch_kernel(name, device.index, grid, block, shared_bytes, packed)
