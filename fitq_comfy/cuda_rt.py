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

import torch

from .spec import _spec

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
        "ComfyUI-FITQ CUDA runtime currently requires Linux with CUDA 12 or CUDA 13 libraries."
    )


def _ptxas_candidates() -> list[Path]:
    candidates: list[Path] = []
    for env_var in ("CUDA_HOME", "CUDA_PATH"):
        val = os.environ.get(env_var)
        if val:
            p = Path(val) / "bin" / "ptxas"
            if p.is_file():
                candidates.append(p)
    default_sys = Path("/usr/local/cuda/bin/ptxas")
    if default_sys.is_file():
        candidates.append(default_sys)
    found = shutil.which("ptxas")
    if found:
        candidates.append(Path(found))
    site = Path(torch.__file__).resolve().parent.parent
    for rel in ("nvidia/cu13/bin/ptxas", "nvidia/cuda_nvcc/bin/ptxas"):
        p = site / rel
        if p.is_file():
            candidates.append(p)
    triton = importlib.util.find_spec("triton")
    if triton is not None and triton.origin:
        triton_bin = Path(triton.origin).parent / "backends" / "nvidia" / "bin"
        for name in ("ptxas-blackwell", "ptxas"):
            p = triton_bin / name
            if p.is_file():
                candidates.append(p)
    seen: set[Path] = set()
    out: list[Path] = []
    for p in candidates:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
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


_DEVICE_RUNTIME_STATUS: dict[int, tuple[bool, str | None]] = {}


def oom_error_types() -> tuple[type[BaseException], ...]:
    """Return PyTorch and FITQ CUDA driver OOM exception classes."""
    try:
        ext = _extension()
        drv_oom = getattr(ext, "CudaOomError", None)
        if drv_oom is not None:
            return (torch.OutOfMemoryError, drv_oom)
    except Exception:
        pass
    return (torch.OutOfMemoryError,)


_VERIFIED_RUNTIMES: dict[tuple[int, str], object] = {}


@lru_cache(maxsize=1)
def _toolchain_available() -> bool:
    """Return True when a coherent, NVRTC-compatible Linux JIT toolchain is available."""
    if sys.platform != "linux" or shutil.which("g++") is None:
        return False
    try:
        _cache()
        _find_cuda_lib(_cuda_sonames("libcudart"))
        if not any((d / "cuda_runtime.h").is_file() for d in _cuda_include_dirs()):
            return False
        lib = _nvrtc()
        major, minor = ct.c_int(), ct.c_int()
        _check_nvrtc(lib, lib.nvrtcVersion(ct.byref(major), ct.byref(minor)))
        _ptxas(major.value, minor.value)
    except (FileNotFoundError, OSError, RuntimeError, subprocess.SubprocessError):
        return False
    return True


def is_toolchain_available() -> bool:
    """Return True when the Linux NVRTC/g++ JIT toolchain is present."""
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
    """Return True when FITQ inference kernels compile and load on `device` (SM80+)."""
    return _check_verified_device_runtime(device, "fitq_kernels.cu", "fitq_dequant_tiles_s8")


def is_encoder_runtime_available(device: torch.device) -> bool:
    """Return True when FITQ encoder kernels compile and load on `device` (SM80+)."""
    return _check_verified_device_runtime(device, "fitq_encoder.cu", "fitq_encode_t4_32")


def is_runtime_available(device: torch.device | None = None) -> bool:
    """Return True when the FITQ CUDA runtime is buildable/loadable (for `device` if specified)."""
    if device is None:
        return is_toolchain_available()
    return is_inference_runtime_available(device)


def _clear_runtime_available_cache() -> None:
    _toolchain_available.cache_clear()
    _DEVICE_RUNTIME_STATUS.clear()
    _VERIFIED_RUNTIMES.clear()
    _CUTLASS_UNSUPPORTED.clear()


is_runtime_available.cache_clear = _clear_runtime_available_cache


def _key(source, *settings):
    digest = hashlib.sha256(source)
    for setting in settings:
        digest.update(b"\0" + str(setting).encode())
    return digest.hexdigest()[:32]


def _build_cached(target, command, files=None):
    if target.is_file():
        return
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        directory = Path(temp)
        for name, data in (files or {}).items():
            (directory / name).write_bytes(data)
        output = directory / target.name
        subprocess.run([*command, "-o", str(output)], cwd=directory, check=True)
        os.replace(output, target)


@lru_cache(maxsize=1)
def _extension():
    if os.name != "posix":
        raise RuntimeError(
            "ComfyUI-FITQ NVRTC/g++ runtime builder currently supports Linux (POSIX) only; "
            "CPU/PyTorch eager fallback remains available."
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


def _nvrtc():
    nvrtc_path = _find_cuda_lib(_cuda_sonames("libnvrtc"))
    lib = ct.CDLL(str(nvrtc_path))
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
        getattr(lib, name).argtypes = args
    lib.nvrtcGetErrorString.restype = string
    return lib


def _check_nvrtc(lib, result):
    if result:
        raise RuntimeError(lib.nvrtcGetErrorString(result).decode())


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
            raise RuntimeError(f"NVRTC compilation failed\n{log.value.decode()}")
        _check_nvrtc(lib, lib.nvrtcGetPTXSize(program, ct.byref(size)))
        ptx = ct.create_string_buffer(size.value)
        _check_nvrtc(lib, lib.nvrtcGetPTX(program, ptx))
        return ptx.value
    finally:
        lib.nvrtcDestroyProgram(ct.byref(program))


def build_cubin(source_name="fitq_kernels.cu", *, arch=86) -> Path:
    """Compile a cubin, defaulting to SM86. This step can run without a GPU."""
    source_path = _SOURCE / source_name
    source = source_path.read_bytes()
    options = (f"--gpu-architecture=compute_{arch}".encode(), b"--std=c++17", b"--fmad=false",
               b"--prec-div=true", b"--ftz=false")
    nvrtc = _nvrtc()
    major, minor = ct.c_int(), ct.c_int()
    _check_nvrtc(nvrtc, nvrtc.nvrtcVersion(ct.byref(major), ct.byref(minor)))
    assembler, assembler_version = _ptxas(major.value, minor.value)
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
        with tempfile.TemporaryDirectory(dir=target.parent) as temp:
            out = Path(temp) / target.name
            out.write_bytes(ptx)
            os.replace(out, target)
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
    cap = torch.cuda.get_device_capability(dev)
    if cap < (8, 0):
        raise RuntimeError(f"FITQ CUDA kernels require SM80+, got SM{cap[0]}{cap[1]}")
    arch = _device_arch(dev)
    ext = _extension()
    last_exc: Exception | None = None
    # 1. Native / same-major cubin path (fast, pre-assembled by ptxas).
    for target_arch in _compatible_cubin_arches(arch):
        try:
            rt = ext.Runtime(build_cubin(source_name, arch=target_arch).read_bytes())
            rt.init_device(idx, probe_symbol)
            _VERIFIED_RUNTIMES[cache_key] = rt
            return rt
        except Exception as exc:
            last_exc = exc
    # 2. Forward-compatible PTX driver-JIT path (e.g. SM90/SM120 when ptxas lacks native target).
    for ptx_arch in _ptx_fallback_arches(arch):
        try:
            rt = ext.Runtime(build_ptx(source_name, arch=ptx_arch).read_bytes())
            rt.init_device(idx, probe_symbol)
            _VERIFIED_RUNTIMES[cache_key] = rt
            return rt
        except Exception as exc:
            last_exc = exc
    raise last_exc


@lru_cache(maxsize=None)
def _runtime(arch=86):
    last_exc = None
    for target_arch in _compatible_cubin_arches(arch):
        try:
            return _extension().Runtime(build_cubin(arch=target_arch).read_bytes())
        except Exception as exc:
            last_exc = exc
    for ptx_arch in _ptx_fallback_arches(arch):
        try:
            return _extension().Runtime(build_ptx(arch=ptx_arch).read_bytes())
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
    _device_runtime(words.device).dequant_u8(words.device.index, _ptr(words), _ptr(out),
                          N // 16 * (K // 16), K, spec.code_id, 256)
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
    _device_runtime(words.device).dequant_s8(
        words.device.index, _ptr(words), _ptr(out), K, spec.code_id,
        n_start, n_chunk, words.shape[1],
    )
    return out


def dequant_s8_centered(code, words, N, K, n_start=0, n_chunk=None):
    """Decode a tile-aligned N slice to centered signed int8 weights (zero-centre for t3p5/t4)."""
    spec = _spec(code)
    n_chunk = N - n_start if n_chunk is None else n_chunk
    if (N < 1 or K < 1 or n_start < 0 or n_chunk < 1 or n_start + n_chunk > N
            or any(v % 16 for v in (N, K, n_start, n_chunk))):
        raise ValueError("Expected positive tile-aligned dimensions and an in-bounds N slice")
    _check(words, "words", words.device, _STREAM_DTYPES, (N // 16, K // 16 * spec.W))
    out = torch.empty((n_chunk, K), device=words.device, dtype=torch.int8)
    _device_runtime(words.device).dequant_s8_centered(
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
    if nvals < 1 or nvals % 32:
        raise ValueError("nvals must be a positive multiple of 32")
    _check(words, "words", words.device, _STREAM_DTYPES, ((nvals * spec.kS + 127) // 128,))
    out = torch.empty(nvals, device=words.device, dtype=torch.uint8)
    _device_runtime(words.device).dequant_u8(words.device.index, _ptr(words), _ptr(out), 1, 16, spec.code_id, nvals)
    return out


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
    _device_runtime(a.device).gemm_sm86(f"fitq_gemm_sm86_{spec.name}", a.device.index, _ptr(a), _ptr(words),
                        _ptr(x_scale), _ptr(sum_a), _ptr(eff_scale), _ptr(kernel_bias),
                        _ptr(kernel_residual), _ptr(out), m, n, k, _dtype(out),
                        _dtype(kernel_bias), _dtype(kernel_residual), kernel_res_scale, _ptr(scales), scale_stride)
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
