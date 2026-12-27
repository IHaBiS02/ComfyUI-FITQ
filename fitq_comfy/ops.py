"""FITQ weight expansion and weight-only linear inference."""
from contextlib import contextmanager
import os
import threading
import weakref

import torch
import torch.nn.functional as F

from . import cuda_rt
from .hadamard import inv_rotate_out, rotate_in
from .spec import CODE_SPECS, _spec, decode_tiles, quantize_activation_a8_block128

_ACT_CODES = {None: 0, "situ": 1, "gelu_tanh": 2, "swiglu": 3}
_DEFAULT_CHUNK_BYTES = 16 * 1024 * 1024
_CHUNK_BYTES = _DEFAULT_CHUNK_BYTES
_DEFAULT_CUTLASS_W_BYTES = 48 * 1024 * 1024
_CUTLASS_W_BYTES = _DEFAULT_CUTLASS_W_BYTES
_DEVICE_CUTLASS_W_CAPS: dict[int, int] = {}
# (scale_mult, rem_centre) for centered signed int8 decode:
#   q - centre = scale_mult * w_s8 - rem_centre
_CENTERED_SPEC = {
    # FITQ 1.0 (code_id 0..6)
    0: (1.0, CODE_SPECS["t2"].centre - 128.0),
    1: (1.0, CODE_SPECS["t2p5"].centre - 128.0),
    2: (1.0, CODE_SPECS["t3"].centre - 128.0),
    3: (1.0, 0.0),    # t3p5: w_s8 = q - 21 (exact zero-centre)
    4: (0.5, 0.0),    # t4:   w_s8 = 2*q - 57 (exact zero-centre, 0.5x scale)
    5: (1.0, -0.5),   # t5:   w_s8 = q - 115
    6: (1.0, -0.5),   # t6:   w_s8 = q - 113
    # FITQ 2.0 (code_id 7..21): 13 of 15 codes achieve exact zero-centre (rem_centre = 0.0)!
    7:  (0.5, 0.0),   # fq0p5:  2*q - 3
    8:  (1.0, 0.0),   # fq0p75: q - 1
    9:  (0.5, 0.0),   # fq1:    2*q - 15
    10: (1.0, 0.0),   # fq1p25: q - 15
    11: (1.0, 0.0),   # fq1p5:  q - 15
    12: (1.0, 0.0),   # fq1p75: q - 15
    13: (0.5, 0.0),   # fq2:    2*q - 45
    14: (0.5, 0.0),   # fq2p5:  2*q - 45
    15: (1.0, 0.0),   # fq3:    q - 19
    16: (1.0, 0.0),   # fq3p5:  q - 21
    17: (0.5, 0.0),   # fq4:    2*q - 57
    18: (0.5, 0.0),   # fq4p5:  2*q - 57
    19: (1.0, -0.5),  # fq5:    q - 115
    20: (1.0, -0.5),  # fq5p5:  q - 98
    21: (1.0, 0.0),   # fq6:    q - 120 (exact zero-centre!)
}
_ACT_CACHE = None
_ACT_CACHE_TOKEN = 0
_ACT_SCOPE = threading.local()
_HALF_SCALE_CACHE: dict[
    tuple[int, float, int],
    tuple[int, "weakref.ref[torch.Tensor]", int, torch.Tensor, weakref.finalize],
] = {}
_HALF_SCALE_TOKEN = 0
_HALF_SCALE_LOCK = threading.RLock()
_DECODE_STREAMS: dict[int, torch.cuda.Stream] = {}
_CACHE_STATS = {
    "act_hits": 0,
    "act_misses": 0,
    "act_bypass_inference": 0,
    "scale_precomputed": 0,
    "scale_hits": 0,
    "scale_misses": 0,
    "scale_bypass_inference": 0,
}


def cache_stats() -> dict[str, int]:
    """Return a snapshot of activation and weight-scale cache counters."""
    return dict(_CACHE_STATS)


def reset_cache_stats() -> None:
    """Reset activation and weight-scale cache counters to zero."""
    for k in _CACHE_STATS:
        _CACHE_STATS[k] = 0


def centered_eff_scale(code: str, eff_scale: torch.Tensor) -> torch.Tensor | None:
    """Precompute the centered-int8 weight scale for codes with scale_mult != 1 (e.g. t4: 0.5x)."""
    scale_mult = _CENTERED_SPEC[_spec(code).code_id][0]
    return None if scale_mult == 1.0 else eff_scale * scale_mult


def _clear_scoped_act_cache() -> None:
    entry = getattr(_ACT_SCOPE, "cache", None)
    if entry is not None:
        entry[4].detach()
        _ACT_SCOPE.cache = None


@contextmanager
def shared_activation_scope():
    """Explicitly allow inference-tensor activation caching across structurally immutable sibling projections.

    The scoped inference cache is stored in thread-local state so concurrent threads do not
    evict each other. Callers must ensure cached inference tensors (and all storage aliases)
    remain immutable for the duration of the outermost scope. Exiting the outermost scope
    always clears the scoped cache and detaches its finalizer.
    """
    depth = getattr(_ACT_SCOPE, "depth", 0)
    _ACT_SCOPE.depth = depth + 1
    try:
        yield
    finally:
        _ACT_SCOPE.depth = depth
        if depth == 0:
            _clear_scoped_act_cache()


def _evict_half_scale(cache_key: tuple[int, float, int], token: int) -> None:
    with _HALF_SCALE_LOCK:
        entry = _HALF_SCALE_CACHE.get(cache_key)
        if entry is not None and entry[0] == token:
            _HALF_SCALE_CACHE.pop(cache_key, None)


def _is_capturing(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    with torch.cuda.device(device):
        return torch.cuda.is_current_stream_capturing()


def _scaled_eff_scale(eff_scale: torch.Tensor, scale_mult: float) -> torch.Tensor:
    global _HALF_SCALE_TOKEN
    if scale_mult == 1.0:
        return eff_scale
    if eff_scale.is_inference() or (eff_scale.is_cuda and _is_capturing(eff_scale.device)):
        _CACHE_STATS["scale_bypass_inference"] += 1
        return eff_scale * scale_mult
    if eff_scale.requires_grad:
        _CACHE_STATS["scale_misses"] += 1
        return eff_scale * scale_mult
    ver = eff_scale._version
    stream_id = torch.cuda.current_stream(eff_scale.device).cuda_stream if eff_scale.is_cuda else 0
    cache_key = (id(eff_scale), float(scale_mult), stream_id)
    with _HALF_SCALE_LOCK:
        entry = _HALF_SCALE_CACHE.get(cache_key)
        if (
            entry is not None
            and entry[1]() is eff_scale
            and entry[2] == ver
            and entry[3].device == eff_scale.device
            and entry[3].dtype == eff_scale.dtype
            and entry[3].shape == eff_scale.shape
        ):
            _CACHE_STATS["scale_hits"] += 1
            return entry[3]
    _CACHE_STATS["scale_misses"] += 1
    scaled = eff_scale * scale_mult
    try:
        ref = weakref.ref(eff_scale)
    except TypeError:
        return scaled
    with _HALF_SCALE_LOCK:
        existing = _HALF_SCALE_CACHE.get(cache_key)
        if (
            existing is not None
            and existing[1]() is eff_scale
            and existing[2] == ver
            and existing[3].device == eff_scale.device
            and existing[3].dtype == eff_scale.dtype
            and existing[3].shape == eff_scale.shape
        ):
            return existing[3]
        if existing is not None:
            existing[4].detach()
        _HALF_SCALE_TOKEN += 1
        token = _HALF_SCALE_TOKEN
        fin = weakref.finalize(eff_scale, _evict_half_scale, cache_key, token)
        _HALF_SCALE_CACHE[cache_key] = (token, ref, ver, scaled, fin)
    return scaled


def clear_caches() -> None:
    """Explicitly drop cached activation and weight-scale entries (e.g. after model patching/offload)."""
    _clear_act_cache()
    _clear_scoped_act_cache()
    with _HALF_SCALE_LOCK:
        for entry in list(_HALF_SCALE_CACHE.values()):
            entry[4].detach()
        _HALF_SCALE_CACHE.clear()


def _decode_stream(device: torch.device) -> torch.cuda.Stream:
    idx = device.index
    stream = _DECODE_STREAMS.get(idx)
    if stream is None:
        stream = torch.cuda.Stream(device=device)
        _DECODE_STREAMS[idx] = stream
    return stream


def _clear_act_cache():
    global _ACT_CACHE
    if _ACT_CACHE is not None:
        _ACT_CACHE[4].detach()
        _ACT_CACHE = None


def _evict_act_cache(token):
    global _ACT_CACHE
    if _ACT_CACHE is not None and _ACT_CACHE[0] == token:
        _ACT_CACHE = None


def _evict_scoped_act_cache(scope_state, token):
    entry = getattr(scope_state, "cache", None)
    if entry is not None and entry[0] == token:
        scope_state.cache = None


def _cached_fwht_quant_i8(x_orig, x_flat, sign_in, rot_in, act_code, sign_in_key):
    global _ACT_CACHE, _ACT_CACHE_TOKEN
    if x_orig.is_cuda and _is_capturing(x_orig.device):
        return cuda_rt.fwht_quant_i8(x_flat, _sign_bytes(sign_in), rot_in, act_code)
    is_inf = x_orig.is_inference()
    in_shared_scope = getattr(_ACT_SCOPE, "depth", 0) > 0
    if is_inf and not in_shared_scope:
        _CACHE_STATS["act_bypass_inference"] += 1
        return cuda_rt.fwht_quant_i8(x_flat, _sign_bytes(sign_in), rot_in, act_code)
    can_cache = (rot_in == 1 or sign_in_key is not None)
    use_scoped_slot = is_inf and in_shared_scope
    if can_cache:
        stream_id = torch.cuda.current_stream(x_orig.device).cuda_stream
        ver = None if is_inf else x_orig._version
        key = (
            ver, x_orig.data_ptr(), x_orig.shape, x_orig.stride(),
            x_orig.dtype, x_orig.device, stream_id, rot_in, act_code, sign_in_key,
        )
        entry = getattr(_ACT_SCOPE, "cache", None) if use_scoped_slot else _ACT_CACHE
        if entry is not None and entry[1]() is x_orig and entry[2] == key:
            _CACHE_STATS["act_hits"] += 1
            return entry[3]
    _CACHE_STATS["act_misses"] += 1
    result = cuda_rt.fwht_quant_i8(x_flat, _sign_bytes(sign_in), rot_in, act_code)
    if can_cache:
        try:
            ref = weakref.ref(x_orig)
        except TypeError:
            return result
        _ACT_CACHE_TOKEN += 1
        token = _ACT_CACHE_TOKEN
        if use_scoped_slot:
            old = getattr(_ACT_SCOPE, "cache", None)
            if old is not None:
                old[4].detach()
            fin = weakref.finalize(x_orig, _evict_scoped_act_cache, _ACT_SCOPE, token)
            _ACT_SCOPE.cache = (token, ref, key, result, fin)
        else:
            if _ACT_CACHE is not None:
                _ACT_CACHE[4].detach()
            fin = weakref.finalize(x_orig, _evict_act_cache, token)
            _ACT_CACHE = (token, ref, key, result, fin)
    return result


def _sign_bytes(sign):
    return None if sign is None else sign.contiguous().view(torch.uint8)


def _can_use_cuda(x, spec=None):
    if not (x.is_cuda and torch.version.cuda is not None
            and torch.cuda.get_device_capability(x.device) >= (8, 0)
            and cuda_rt.is_runtime_available(x.device)):
        return False
    if spec is not None and spec.version >= 2:
        return cuda_rt.is_v2_inference_runtime_available(x.device)
    return True


def _eager_activation(x, input_act):
    if input_act is None:
        return x
    if input_act == "gelu_tanh":
        return F.gelu(x, approximate="tanh")
    first, second = x.chunk(2, dim=-1)
    if input_act == "swiglu":
        return F.silu(first) * second
    if input_act == "situ":
        return (4.0 * torch.tanh(second / 4.0) * torch.sigmoid(second)) * (25.0 * torch.tanh(first / 25.0))
    raise ValueError(f"Unsupported FITQ activation {input_act!r}")


def _apply_residual_fp32(res_slice: torch.Tensor, tmp: torch.Tensor, scale) -> torch.Tensor:
    """Accumulate residual + scale * tmp in FP32 to preserve non-BF16/FP16 scalar precision."""
    if isinstance(scale, torch.Tensor):
        return torch.addcmul(res_slice.float(), tmp.float(), scale.float()).to(res_slice.dtype)
    return torch.add(res_slice.float(), tmp.float(), alpha=float(scale)).to(res_slice.dtype)


def _add_residual(y, residual, scale):
    if residual is None:
        return y
    if scale is None:
        scale = 1.0
    if isinstance(scale, torch.Tensor):
        out_dt = torch.result_type(residual, y)
        if scale.ndim > 0:
            out_dt = torch.promote_types(out_dt, scale.dtype)
        calc_dt = torch.float32 if out_dt in (torch.float16, torch.bfloat16) else out_dt
        return torch.addcmul(residual.to(calc_dt), y.to(calc_dt), scale.to(calc_dt)).to(out_dt)
    out_dt = torch.result_type(residual, y)
    calc_dt = torch.float32 if out_dt in (torch.float16, torch.bfloat16) else out_dt
    return torch.add(residual.to(calc_dt), y.to(calc_dt), alpha=float(scale)).to(out_dt)


def fitq_dequantize(streams, s_row, code, unit, rot_in, rot_out, sign_in, sign_out, out_dtype):
    """Expand a FITQ weight in its original basis on the streams' device."""
    spec = _spec(code)
    n = s_row.numel()
    k = streams.shape[1] // spec.W * 16
    if n == 0 or k == 0 or n % 16 or streams.shape != (n // 16, k // 16 * spec.W):
        raise ValueError("Packed streams and row scales do not describe an FITQ matrix")
    if _can_use_cuda(streams, spec) and rot_out == 1:
        streams_c = streams.contiguous()
        s_row_f = s_row.float()
        sign_in_b = _sign_bytes(sign_in) if rot_in > 1 else None
        # Bound FP32 dequant + FWHT scratch to ~32 MiB instead of O(N*K*16B) so large
        # text-encoder weights (e.g. 25600x5120 under full_precision_mm) never OOM on 4 GB GPUs.
        chunk_rows = min(n, max(16, (((8 * 1024 * 1024) // (4 * k)) // 16) * 16))
        out = torch.empty((n, k), dtype=out_dtype, device=streams.device)
        offset = 128.0 - spec.centre
        for start in range(0, n, chunk_rows):
            stop = min(start + chunk_rows, n)
            q_s8 = cuda_rt.dequant_s8(spec, streams_c, n, k, start, stop - start)
            w = q_s8.float()
            del q_s8
            w.add_(offset).mul_(unit).mul_(s_row_f[start:stop, None])
            if rot_in > 1:
                w = inv_rotate_out(w, sign_in_b, rot_in)
            out[start:stop].copy_(w)
            del w
        return out
    if _can_use_cuda(streams, spec):
        q = cuda_rt.dequant_u8(spec, streams.contiguous(), n, k)
    else:
        words = streams.cpu().numpy()
        q = torch.empty((n, k), dtype=torch.uint8, device="cpu")
        tile_cols = k // 16
        rows_per_batch = max(1, 4096 // tile_cols)
        for start in range(0, n // 16, rows_per_batch):
            stop = min(n // 16, start + rows_per_batch)
            tiles = decode_tiles(spec, words[start:stop].reshape(-1, spec.W))
            rows = tiles.reshape(stop - start, tile_cols, 16, 16).transpose(0, 2, 1, 3)
            q[start * 16:stop * 16] = torch.from_numpy(rows.reshape(-1, k))
        q = q.to(streams.device)
    weight = (q.float() - spec.centre) * unit * s_row.float()[:, None]
    if rot_out > 1:
        weight = inv_rotate_out(weight.T, _sign_bytes(sign_out), rot_out).T
    if rot_in > 1:
        weight = inv_rotate_out(weight, _sign_bytes(sign_in), rot_in)
    return weight.to(out_dtype).contiguous()


def _eager_fitq_linear(x, streams, s_row, spec, unit, rot_in, rot_out, sign_in, sign_out,
                       bias, input_act, residual, residual_scale, out_dtype):
    """Chunked eager FITQ linear for CPU, SM<80, unavailable CUDA JIT runtime, or autograd (bounds FP32 scratch to ~8 MiB)."""
    x_act = _eager_activation(x, input_act)
    n = s_row.numel()
    k = streams.shape[1] // spec.W * 16
    if n == 0 or not x_act.numel():
        y = torch.empty((*x_act.shape[:-1], n), device=x_act.device, dtype=out_dtype)
        return _add_residual(y, residual, residual_scale)
    align = max(16, rot_out)
    target_rows = max(align, (((8 * 1024 * 1024) // max(1, 4 * k)) // align) * align)
    if target_rows >= n:
        weight = fitq_dequantize(streams, s_row, spec, unit, rot_in, rot_out, sign_in, sign_out, x_act.dtype)
        y = F.linear(x_act, weight, bias).to(out_dtype)
        return _add_residual(y, residual, residual_scale)
    s_row_f32 = s_row.float()
    sign_in_b = _sign_bytes(sign_in) if rot_in > 1 else None
    sign_out_b = _sign_bytes(sign_out) if rot_out > 1 else None
    use_cuda_deq = _can_use_cuda(streams, spec)
    words_cpu = None if use_cuda_deq else streams.detach().cpu().contiguous().numpy().view("uint32")
    tile_cols = k // 16
    need_grad = torch.is_grad_enabled() and any(
        isinstance(t, torch.Tensor) and t.requires_grad
        for t in (x_act, bias, residual, residual_scale)
    )
    out_chunks = [] if need_grad else None
    out = None if need_grad else torch.empty((*x_act.shape[:-1], n), device=x_act.device, dtype=out_dtype)
    for start in range(0, n, target_rows):
        stop = min(start + target_rows, n)
        chunk = stop - start
        if use_cuda_deq:
            q_s8 = cuda_rt.dequant_s8(spec, streams.contiguous(), n, k, start, chunk)
            w_f32 = (q_s8.float() + (128.0 - float(spec.centre))) * float(unit) * s_row_f32[start:stop, None]
            del q_s8
        else:
            tiles = decode_tiles(spec, words_cpu[start // 16:stop // 16].reshape(-1, spec.W))
            q_u8 = torch.from_numpy(tiles.reshape(chunk // 16, tile_cols, 16, 16).transpose(0, 2, 1, 3).reshape(chunk, k))
            w_f32 = (q_u8.to(device=x_act.device, dtype=torch.float32) - float(spec.centre)) * float(unit) * s_row_f32[start:stop].to(x_act.device)[:, None]
            del q_u8
        if rot_out > 1:
            s_out_chunk = sign_out_b[(start // 8):((stop + 7) // 8)] if sign_out_b is not None else None
            if s_out_chunk is not None:
                s_out_chunk = F.pad(s_out_chunk.to(x_act.device), (0, (-s_out_chunk.numel()) % 4))
            w_f32 = inv_rotate_out(w_f32.T, s_out_chunk, rot_out).T
        if rot_in > 1:
            w_f32 = inv_rotate_out(w_f32, sign_in_b.to(x_act.device) if sign_in_b is not None else None, rot_in)
        w_chunk = w_f32.to(x_act.dtype)
        del w_f32
        b_chunk = None if bias is None else bias[start:stop]
        y_chunk = F.linear(x_act, w_chunk, b_chunk).to(out_dtype)
        del w_chunk
        if need_grad:
            out_chunks.append(y_chunk)
        else:
            out[..., start:stop] = y_chunk
    y = torch.cat(out_chunks, dim=-1) if need_grad else out
    return _add_residual(y, residual, residual_scale)


def _free_vram_budget(device: torch.device) -> int | None:
    """Return conservative available VRAM (free + PyTorch cached reusable) outside graph capture."""
    if device.type != "cuda" or _is_capturing(device):
        return None
    try:
        with torch.cuda.device(device):
            free_b, _ = torch.cuda.mem_get_info(device)
            cached_free = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
            return free_b + cached_free
    except Exception:
        return None


def _cutlass_w_cap(device: torch.device) -> int:
    """Choose the decoded-INT8 weight scratch cap for CUTLASS without strided-copy chunking on large GPUs."""
    if _CHUNK_BYTES != _DEFAULT_CHUNK_BYTES:
        return _CHUNK_BYTES
    if _CUTLASS_W_BYTES != _DEFAULT_CUTLASS_W_BYTES:
        return _CUTLASS_W_BYTES
    env_mb = os.environ.get("FITQ_CUTLASS_W_MB")
    if env_mb:
        try:
            mb = int(env_mb)
            if mb > 0:
                return mb * 1024 * 1024
        except ValueError:
            pass
    if device.type != "cuda":
        return _DEFAULT_CUTLASS_W_BYTES
    idx = device.index
    cap = _DEVICE_CUTLASS_W_CAPS.get(idx)
    if cap is None:
        total = torch.cuda.get_device_properties(device).total_memory
        if total >= 20 * (1024 ** 3):
            cap = 256 * 1024 * 1024
        elif total >= 12 * (1024 ** 3):
            cap = 160 * 1024 * 1024
        elif total >= 8 * (1024 ** 3):
            cap = 96 * 1024 * 1024
        else:
            cap = _DEFAULT_CUTLASS_W_BYTES
        _DEVICE_CUTLASS_W_CAPS[idx] = cap
    avail = _free_vram_budget(device)
    if avail is not None and cap > _DEFAULT_CUTLASS_W_BYTES:
        # Never request a weight scratch larger than 25% of currently available VRAM.
        cap = max(_DEFAULT_CUTLASS_W_BYTES, min(cap, avail // 4))
    return cap


def _hybrid_cutlass(spec, a, streams, x_scale, sum_a, eff_scale, *, bias, residual,
                    res_scale, out_dtype, sign_out, rot_out, eff_scale_centered=None,
                    res_scale_orig_dtype=None, eff_scale_version=None, max_w_bytes=None,
                    allow_async=True):
    m, k = a.shape
    n = eff_scale.numel()
    if k % 16 or n % 16 or not cuda_rt.has_cutlass_int8(a.device):
        return None
    scale_mult, rem_centre = _CENTERED_SPEC[spec.code_id]
    rotated = rot_out > 1
    work_dtype = torch.float32 if rotated else out_dtype
    # Use CUTLASS fused path for BF16/FP16 inference; keep FP32 on the int32 epilogue.
    if work_dtype == torch.float32:
        return None
    # Preserve FP32 bias precision: CUTLASS EVT reads bias in work_dtype only.
    if bias is not None and not rotated and bias.dtype != work_dtype:
        return None
    can_rank1_cutlass = rem_centre != 0.0 and not rotated and cuda_rt.has_cutlass_int8_rank1(a.device)
    can_bf16_rank1_epilogue = (
        rem_centre != 0.0
        and not rotated
        and not can_rank1_cutlass
        and out_dtype == torch.bfloat16
        and n % 4 == 0
    )
    if rem_centre != 0.0 and not (can_rank1_cutlass or can_bf16_rank1_epilogue):
        return None
    if scale_mult == 1.0:
        ws_full = eff_scale
    elif (
        eff_scale_centered is not None
        and not eff_scale.is_inference()
        and eff_scale_version is not None
        and eff_scale._version == eff_scale_version
        and eff_scale_centered.device == a.device
        and eff_scale_centered.dtype == torch.float32
        and eff_scale_centered.shape == (n,)
    ):
        _CACHE_STATS["scale_precomputed"] += 1
        ws_full = eff_scale_centered
    else:
        ws_full = _scaled_eff_scale(eff_scale, scale_mult)
    # Normalize alignment once for both CUTLASS and any vectorized BF16 epilogue fallback.
    ws_full = cuda_rt._aligned16_contiguous(ws_full, torch.float32)
    eff_full = ws_full if scale_mult == 1.0 else cuda_rt._aligned16_contiguous(eff_scale, torch.float32)
    bias_bf16 = (
        cuda_rt._aligned16_contiguous(bias, torch.bfloat16)
        if (can_bf16_rank1_epilogue and bias is not None)
        else bias
    )
    w_cap = _cutlass_w_cap(a.device) if max_w_bytes is None else max_w_bytes
    # When K >= 16384 and weights exceed a single chunk, cuBLASLt split-K beats multi-chunk CUTLASS+copy.
    if k >= 16384 and n * k > w_cap:
        return None
    max_n_w = w_cap // k
    max_chunk = max(64, (max_n_w // 64) * 64)
    if n <= max_chunk:
        chunk_size = n
    else:
        n_chunks = (n + max_chunk - 1) // max_chunk
        chunk_size = min(n, (((n + n_chunks - 1) // n_chunks + 63) // 64) * 64)
    out = torch.empty((m, n), device=a.device, dtype=work_dtype)

    # Fused 1-kernel CUTLASS EVT rank-1 path when comfy-kitchen exposes cutlass_int8_dequant_rank1(_residual)
    can_rank1_residual_cutlass = (
        can_rank1_cutlass and residual is not None
        and cuda_rt.has_cutlass_int8_rank1_residual(a.device)
        and cuda_rt._scale_exact_for_dtype(res_scale, out_dtype, res_scale_orig_dtype)
        and residual.dtype == out_dtype and residual.is_contiguous()
        and (residual.data_ptr() & 15) == 0 and (out.data_ptr() & 15) == 0
    )
    c_row = sum_a.float().mul_(-rem_centre).mul_(x_scale) if can_rank1_cutlass else None
    if can_rank1_cutlass and chunk_size == n:
        w_s8 = cuda_rt.dequant_s8_centered(spec, streams, n, k, 0, n)
        if residual is None or can_rank1_residual_cutlass:
            ok = cuda_rt.cutlass_int8_dequant_rank1(
                a, w_s8, x_scale, c_row, ws_full, out, bias=bias,
                residual=residual, res_scale=res_scale,
                res_scale_orig_dtype=res_scale_orig_dtype,
            )
            del w_s8
            if ok:
                return out
            return None
        # Exact FP32 rank-1 + bias in CUTLASS, then exact FP32-scale residual epilogue.
        ok = cuda_rt.cutlass_int8_dequant_rank1(
            a, w_s8, x_scale, c_row, ws_full, out, bias=bias,
        )
        del w_s8
        if not ok:
            return None
        if out_dtype == torch.bfloat16 and (residual.stride(0) % 4 == 0) and ((residual.data_ptr() & 7) == 0):
            cuda_rt.bf16_rank1_epilogue(
                out, x_scale, sum_a, ws_full, 0.0, out,
                col_offset=0, bias=None, residual=residual, res_scale=res_scale,
            )
            return out
        return _apply_residual_fp32(residual, out, res_scale)

    # Stock comfy-kitchen fast path for non-zero-centred BF16 codes (t2/t2p5/t3/t5/t6):
    # single CUTLASS INT8 GEMM (zero INT32 HBM round-trip) + vectorized in-place BF16 rank-1 epilogue.
    if can_bf16_rank1_epilogue and chunk_size == n:
        w_s8 = cuda_rt.dequant_s8_centered(spec, streams, n, k, 0, n)
        ok = cuda_rt.cutlass_int8_dequant(a, w_s8, x_scale, ws_full, out, bias=None)
        del w_s8
        if not ok:
            return None
        if residual is None or (residual.stride(0) % 4 == 0 and (residual.data_ptr() & 7) == 0):
            cuda_rt.bf16_rank1_epilogue(
                out, x_scale, sum_a, eff_full, rem_centre, out,
                col_offset=0, bias=bias_bf16, residual=residual, res_scale=res_scale,
            )
            return out
        cuda_rt.bf16_rank1_epilogue(
            out, x_scale, sum_a, eff_full, rem_centre, out,
            col_offset=0, bias=bias_bf16, residual=None,
        )
        return _apply_residual_fp32(residual, out, res_scale)

    if rem_centre == 0.0 and chunk_size == n and not rotated:
        w_s8 = cuda_rt.dequant_s8_centered(spec, streams, n, k, 0, n)
        if residual is not None:
            ok = cuda_rt.cutlass_int8_dequant(
                a, w_s8, x_scale, ws_full, out, bias=bias, residual=residual,
                res_scale=res_scale, res_scale_orig_dtype=res_scale_orig_dtype,
            )
            if ok:
                del w_s8
                return out
            # Fall back to CUTLASS without residual + FP32-scale residual epilogue.
            ok = cuda_rt.cutlass_int8_dequant(a, w_s8, x_scale, ws_full, out, bias=bias)
            del w_s8
            if not ok:
                return None
            if out_dtype == torch.bfloat16 and (residual.stride(0) % 4 == 0) and ((residual.data_ptr() & 7) == 0):
                cuda_rt.bf16_rank1_epilogue(
                    out, x_scale, sum_a, ws_full, 0.0, out,
                    col_offset=0, bias=None, residual=residual, res_scale=res_scale,
                )
                return out
            return _apply_residual_fp32(residual, out, res_scale)
        ok = cuda_rt.cutlass_int8_dequant(a, w_s8, x_scale, ws_full, out, bias=bias)
        del w_s8
        return out if ok else None

    ranges = [(s, min(s + chunk_size, n)) for s in range(0, n, chunk_size)]
    avail_vram = _free_vram_budget(a.device)
    # Async double-buffering holds up to 2 decoded chunks simultaneously; fall back to sync decode under pressure.
    async_fits = allow_async and (avail_vram is None or (2 * chunk_size * k <= avail_vram // 3))
    use_async_decode = len(ranges) > 1 and async_fits and not _is_capturing(a.device)
    next_buf = next_ev = None
    dec_submitted = False
    compute_stream = dec_stream = None
    if use_async_decode:
        compute_stream = torch.cuda.current_stream(a.device)
        dec_stream = _decode_stream(a.device)
        ev_input = torch.cuda.Event()
        ev_input.record(compute_stream)
        dec_stream.wait_event(ev_input)

        def _launch_decode(start_i, stop_i):
            nonlocal dec_submitted
            with torch.cuda.stream(dec_stream):
                streams.record_stream(dec_stream)
                dec_submitted = True
                buf = cuda_rt.dequant_s8_centered(spec, streams, n, k, start_i, stop_i - start_i)
                ev = torch.cuda.Event()
                ev.record(dec_stream)
            return buf, ev

    def _drain_pending():
        nonlocal next_buf, next_ev, dec_submitted
        if use_async_decode:
            if next_ev is not None:
                compute_stream.wait_event(next_ev)
                if next_buf is not None:
                    next_buf.record_stream(compute_stream)
                next_buf = None
                next_ev = None
            elif dec_submitted:
                compute_stream.wait_stream(dec_stream)
            if dec_submitted:
                streams.record_stream(dec_stream)
                dec_submitted = False

    try:
        if use_async_decode:
            next_buf, next_ev = _launch_decode(*ranges[0])
        for idx, (start, stop) in enumerate(ranges):
            chunk = stop - start
            if use_async_decode:
                w_s8, w_ev = next_buf, next_ev
                next_buf = next_ev = None
                compute_stream.wait_event(w_ev)
                w_s8.record_stream(compute_stream)
                if idx + 1 < len(ranges):
                    next_buf, next_ev = _launch_decode(*ranges[idx + 1])
            else:
                w_s8 = cuda_rt.dequant_s8_centered(spec, streams, n, k, start, chunk)
            in_place = (start == 0 and stop == n)
            chunk_scale = res_scale
            if not rotated and isinstance(res_scale, torch.Tensor) and res_scale.numel() != 1:
                chunk_scale = res_scale[start:stop]
            if can_rank1_cutlass:
                if residual is None or can_rank1_residual_cutlass:
                    ok = cuda_rt.cutlass_int8_dequant_rank1(
                        a, w_s8, x_scale, c_row, ws_full[start:stop], out,
                        bias=None if bias is None else bias[start:stop],
                        residual=residual, res_scale=chunk_scale,
                        res_scale_orig_dtype=res_scale_orig_dtype, col_offset=start,
                    )
                    del w_s8
                    if ok:
                        continue
                    return None
                tmp = out if in_place else torch.empty((m, chunk), device=a.device, dtype=work_dtype)
                ok = cuda_rt.cutlass_int8_dequant_rank1(
                    a, w_s8, x_scale, c_row, ws_full[start:stop], tmp,
                    bias=None if bias is None else bias[start:stop],
                )
                del w_s8
                if not ok:
                    if not in_place:
                        del tmp
                    return None
                if out_dtype == torch.bfloat16 and (residual.stride(0) % 4 == 0) and ((residual.data_ptr() & 7) == 0):
                    cuda_rt.bf16_rank1_epilogue(
                        tmp, x_scale, sum_a, ws_full[start:stop], 0.0, out,
                        col_offset=start, bias=None, residual=residual, res_scale=chunk_scale,
                    )
                else:
                    out[:, start:stop] = _apply_residual_fp32(residual[:, start:stop], tmp, chunk_scale)
                if not in_place:
                    del tmp
                continue
            if can_bf16_rank1_epilogue:
                tmp = out if in_place else torch.empty((m, chunk), device=a.device, dtype=torch.bfloat16)
                ok = cuda_rt.cutlass_int8_dequant(a, w_s8, x_scale, ws_full[start:stop], tmp, bias=None)
                del w_s8
                if not ok:
                    if not in_place:
                        del tmp
                    return None
                b_chunk = None if bias_bf16 is None else bias_bf16[start:stop]
                if residual is None or (residual.stride(0) % 4 == 0 and (residual.data_ptr() & 7) == 0):
                    cuda_rt.bf16_rank1_epilogue(
                        tmp, x_scale, sum_a, eff_full[start:stop], rem_centre, out,
                        col_offset=start, bias=b_chunk, residual=residual, res_scale=chunk_scale,
                    )
                else:
                    cuda_rt.bf16_rank1_epilogue(
                        tmp, x_scale, sum_a, eff_full[start:stop], rem_centre, tmp,
                        col_offset=0, bias=b_chunk, residual=None,
                    )
                    out[:, start:stop] = _apply_residual_fp32(residual[:, start:stop], tmp, chunk_scale)
                if not in_place:
                    del tmp
                continue
            if rem_centre == 0.0 and not rotated and residual is None and cuda_rt.has_cutlass_int8_strided(a.device):
                ok = cuda_rt.cutlass_int8_dequant(
                    a, w_s8, x_scale, ws_full[start:stop], out,
                    bias=None if bias is None else bias[start:stop], col_offset=start,
                )
                del w_s8
                if ok:
                    continue
                return None
            tmp = out if in_place else torch.empty((m, chunk), device=a.device, dtype=work_dtype)
            cutlass_bias = None if (rotated or bias is None) else bias[start:stop]
            ok = cuda_rt.cutlass_int8_dequant(a, w_s8, x_scale, ws_full[start:stop], tmp, bias=cutlass_bias)
            del w_s8
            if not ok:
                if not in_place:
                    del tmp
                return None
            if not rotated and residual is not None:
                if out_dtype == torch.bfloat16 and (residual.stride(0) % 4 == 0) and ((residual.data_ptr() & 7) == 0):
                    cuda_rt.bf16_rank1_epilogue(
                        tmp, x_scale, sum_a, ws_full[start:stop], 0.0, out,
                        col_offset=start, bias=None, residual=residual, res_scale=chunk_scale,
                    )
                else:
                    out[:, start:stop] = _apply_residual_fp32(residual[:, start:stop], tmp, chunk_scale)
            elif not in_place:
                if (work_dtype == torch.bfloat16 and chunk % 4 == 0 and start % 4 == 0 and n % 4 == 0
                        and (tmp.data_ptr() & 7) == 0 and (out.data_ptr() & 7) == 0):
                    cuda_rt.bf16_rank1_epilogue(
                        tmp, x_scale, sum_a, ws_full[start:stop], 0.0, out,
                        col_offset=start, bias=None, residual=None,
                    )
                else:
                    out[:, start:stop].copy_(tmp)
            if not in_place:
                del tmp
    finally:
        _drain_pending()

    if rotated:
        return cuda_rt.inv_hadamard(out, sign_out, rot_out, out_dtype=out_dtype,
                                    bias=bias, residual=residual, res_scale=res_scale)
    return out


def _hybrid_attempt(code, a, streams, x_scale, sum_a, eff_scale, *, bias, residual,
                    res_scale, out_dtype, sign_out, rot_out, eff_scale_centered=None,
                    res_scale_orig_dtype=None, eff_scale_version=None, max_w_bytes=None,
                    max_acc_bytes=None, allow_async=True):
    m, k = a.shape
    if k > 65536:
        raise ValueError(f"K={k} exceeds safe int32 accumulator limit (65536)")
    n = eff_scale.numel()
    spec = _spec(code)
    cutlass_out = _hybrid_cutlass(
        spec, a, streams, x_scale, sum_a, eff_scale,
        bias=bias, residual=residual, res_scale=res_scale,
        out_dtype=out_dtype, sign_out=sign_out, rot_out=rot_out,
        eff_scale_centered=eff_scale_centered,
        res_scale_orig_dtype=res_scale_orig_dtype,
        eff_scale_version=eff_scale_version,
        max_w_bytes=max_w_bytes,
        allow_async=allow_async,
    )
    if cutlass_out is not None:
        return cutlass_out
    # Fallback: cap dequantized weight chunk and int32 accumulator based on VRAM tier or retry budget.
    if max_w_bytes is not None:
        w_budget = max_w_bytes
    elif a.device.type == "cuda" and _CHUNK_BYTES == _DEFAULT_CHUNK_BYTES:
        w_budget = _cutlass_w_cap(a.device)
    else:
        w_budget = _CHUNK_BYTES
    max_n_w = w_budget // k
    if max_acc_bytes is not None:
        acc_cap = max_acc_bytes
    else:
        acc_cap = 48 * 1024 * 1024
        if a.device.type == "cuda" and _CHUNK_BYTES == _DEFAULT_CHUNK_BYTES:
            w_tier = _cutlass_w_cap(a.device) if max_w_bytes is None else min(_cutlass_w_cap(a.device), max_w_bytes)
            if w_tier >= 160 * 1024 * 1024:
                acc_cap = 192 * 1024 * 1024
            elif w_tier >= 96 * 1024 * 1024:
                acc_cap = 96 * 1024 * 1024
    max_n_acc = acc_cap // (4 * m)
    chunk_size = min(n, max(64, (min(max_n_w, max_n_acc) // 64) * 64))
    rotated = rot_out > 1
    out = torch.empty((m, n), device=a.device, dtype=torch.float32 if rotated else out_dtype)
    pad_m = (-m) % 8
    a_mm = F.pad(a, (0, 0, 0, pad_m)) if pad_m else a
    for start in range(0, n, chunk_size):
        stop = min(start + chunk_size, n)
        w_s8 = cuda_rt.dequant_s8(spec, streams, n, k, start, stop - start)
        acc = torch._int_mm(a_mm, w_s8.T)
        acc_view = acc[:m] if pad_m else acc
        chunk_scale = res_scale
        if not rotated and isinstance(res_scale, torch.Tensor) and res_scale.numel() != 1:
            chunk_scale = res_scale[start:stop]
        cuda_rt.int32_epilogue(
            acc_view, x_scale, sum_a, eff_scale[start:stop], spec.centre - 128.0, out,
            col_offset=start, bias=None if rotated or bias is None else bias[start:stop],
            residual=None if rotated else residual, res_scale=1.0 if rotated else chunk_scale,
        )
        # Release each chunk before allocating the next one.
        del acc_view, acc, w_s8
    del a_mm
    if rotated:
        return cuda_rt.inv_hadamard(out, sign_out, rot_out, out_dtype=out_dtype,
                                    bias=bias, residual=residual, res_scale=res_scale)
    return out


def _hybrid(code, a, streams, x_scale, sum_a, eff_scale, *, bias, residual,
            res_scale, out_dtype, sign_out, rot_out, eff_scale_centered=None,
            res_scale_orig_dtype=None, eff_scale_version=None):
    capturing = a.is_cuda and _is_capturing(a.device)
    if capturing:
        # Never call empty_cache() or mutate adaptive retry plans during CUDA Graph capture.
        return _hybrid_attempt(
            code, a, streams, x_scale, sum_a, eff_scale, bias=bias,
            residual=residual, res_scale=res_scale, out_dtype=out_dtype,
            sign_out=sign_out, rot_out=rot_out,
            eff_scale_centered=eff_scale_centered,
            res_scale_orig_dtype=res_scale_orig_dtype,
            eff_scale_version=eff_scale_version,
            allow_async=False,
        )
    oom_types = cuda_rt.oom_error_types()
    oom = False
    try:
        return _hybrid_attempt(code, a, streams, x_scale, sum_a, eff_scale, bias=bias,
                               residual=residual, res_scale=res_scale, out_dtype=out_dtype,
                               sign_out=sign_out, rot_out=rot_out,
                               eff_scale_centered=eff_scale_centered,
                               res_scale_orig_dtype=res_scale_orig_dtype,
                               eff_scale_version=eff_scale_version)
    except oom_types as exc:
        exc.__traceback__ = None
        oom = True
    if oom:
        _clear_act_cache()
        torch.cuda.empty_cache()
        retry_w = min(_DEFAULT_CUTLASS_W_BYTES, 24 * 1024 * 1024)
        retry_acc = 16 * 1024 * 1024
        try:
            return _hybrid_attempt(
                code, a, streams, x_scale, sum_a, eff_scale, bias=bias,
                residual=residual, res_scale=res_scale, out_dtype=out_dtype,
                sign_out=sign_out, rot_out=rot_out,
                eff_scale_centered=eff_scale_centered,
                res_scale_orig_dtype=res_scale_orig_dtype,
                eff_scale_version=eff_scale_version,
                max_w_bytes=retry_w,
                max_acc_bytes=retry_acc,
                allow_async=False,
            )
        except oom_types as exc:
            exc.__traceback__ = None
            _clear_act_cache()
            torch.cuda.empty_cache()
        return cuda_rt.gemm_sm86(code, a, streams, x_scale, sum_a, eff_scale, bias=bias,
                                 residual=residual, res_scale=res_scale, out_dtype=out_dtype,
                                 sign_out=sign_out, rot_out=rot_out)


def _eager_a8_block_linear(x, streams, s_row, spec, unit, rot_in, rot_out, sign_in, sign_out,
                           a8_block_size, bias, input_act, residual, residual_scale, out_dtype):
    """Exact FORMAT.md §4 Block-b_a8 eager reference (CPU or autograd/non-CUDA fallback)."""
    x_act = _eager_activation(x, input_act)
    n = s_row.numel()
    k = streams.shape[1] // spec.W * 16
    shape = (*x_act.shape[:-1], n)
    if n == 0 or not x_act.numel():
        y = torch.empty(shape, device=x_act.device, dtype=out_dtype)
        return _add_residual(y, residual, residual_scale)
    x_flat = x_act.reshape(-1, k).float()
    if rot_in > 1:
        x_rot = rotate_in(x_flat, _sign_bytes(sign_in), rot_in, dtype=torch.float32)
    else:
        x_rot = x_flat
    a_np, x_sc_np, sum_np = quantize_activation_a8_block128(
        x_rot.detach().cpu().numpy(), block_size=a8_block_size
    )
    a_t = torch.from_numpy(a_np)  # [M, K] i8
    x_sc = torch.from_numpy(x_sc_np)  # [M, nb] f32
    sum_t = torch.from_numpy(sum_np)  # [M, nb] i32
    words_cpu = streams.detach().cpu().contiguous().numpy().view("uint32")
    tiles = decode_tiles(spec, words_cpu.reshape(-1, spec.W))
    q_u8 = torch.from_numpy(
        tiles.reshape(n // 16, k // 16, 16, 16).transpose(0, 2, 1, 3).reshape(n, k)
    )
    m = a_t.shape[0]
    nb = k // a8_block_size
    f_acc = torch.zeros((m, n), dtype=torch.float32)
    for b_idx in range(nb):
        c0 = b_idx * a8_block_size
        c1 = c0 + a8_block_size
        dot = a_t[:, c0:c1].to(torch.int32) @ q_u8[:, c0:c1].to(torch.int32).T
        f_acc = f_acc + dot.float() * x_sc[:, b_idx : b_idx + 1]
    weighted_sum = (sum_t.float() * x_sc).sum(dim=1, keepdim=True)
    eff = s_row.detach().cpu().float() * float(unit)
    y = (f_acc - float(spec.centre) * weighted_sum) * eff[None, :]
    y = y.to(device=x_act.device)
    if rot_out > 1:
        y = inv_rotate_out(y, _sign_bytes(sign_out), rot_out)
    if bias is not None:
        y = y + bias.float()
    y = y.to(out_dtype).reshape(shape)
    return _add_residual(y, residual, residual_scale)


def _cuda_a8_block_linear(spec, x_flat, streams, eff_scale, rot_in, rot_out, sign_in, sign_out,
                          act_code, a8_block_size, *, bias, residual, res_scale, out_dtype):
    """CUDA Block-b_a8 dynamic INT8 linear matching FORMAT.md §4 (exact ties-to-even + 1e-8 floor)."""
    m = x_flat.shape[0]
    n = eff_scale.numel()
    k = streams.shape[1] // spec.W * 16
    a, x_scales, sum_a = cuda_rt.fwht_quant_i8_block(
        x_flat, block_size=a8_block_size, sign_bits=_sign_bytes(sign_in),
        rot_in=rot_in, act_code=act_code,
    )
    nb = k // a8_block_size
    weighted_sum_a = (sum_a.float() * x_scales).sum(dim=1).contiguous()
    rotated = rot_out > 1
    out = torch.empty((m, n), device=a.device, dtype=torch.float32 if rotated else out_dtype)

    w_budget = _cutlass_w_cap(a.device) if _CHUNK_BYTES == _DEFAULT_CHUNK_BYTES else _CHUNK_BYTES
    max_n_w = max(64, (w_budget // max(1, k) // 64) * 64)
    max_n_acc = max(64, ((48 * 1024 * 1024) // max(1, 4 * m) // 64) * 64)
    chunk_size = min(n, min(max_n_w, max_n_acc))

    m_pad = max(24, ((m + 7) // 8) * 8) if (m <= 16 or m % 8 != 0) else m
    pad_rows = m_pad - m
    a_blocks = []
    for b_idx in range(nb):
        c0 = b_idx * a8_block_size
        ab = a[:, c0:c0 + a8_block_size].contiguous()
        if pad_rows:
            ab = F.pad(ab, (0, 0, 0, pad_rows))
        a_blocks.append(ab)

    streams_c = streams.contiguous()
    for start in range(0, n, chunk_size):
        stop = min(start + chunk_size, n)
        chunk = stop - start
        w_s8 = cuda_rt.dequant_s8(spec, streams_c, n, k, start, chunk)
        f_acc = torch.empty((m, chunk), device=a.device, dtype=torch.float32)
        for b_idx in range(nb):
            c0 = b_idx * a8_block_size
            w_blk_t = w_s8[:, c0:c0 + a8_block_size].contiguous().T
            dot_s8 = torch._int_mm(a_blocks[b_idx], w_blk_t)[:m].contiguous()
            cuda_rt.block_a8_accum(
                dot_s8, x_scales[:, b_idx].contiguous(), sum_a[:, b_idx].contiguous(),
                f_acc, clear=(b_idx == 0),
            )
            del w_blk_t, dot_s8
        chunk_scale = res_scale
        if not rotated and isinstance(res_scale, torch.Tensor) and res_scale.numel() != 1:
            chunk_scale = res_scale[start:stop]
        cuda_rt.block_a8_epilogue(
            f_acc, weighted_sum_a, eff_scale[start:stop].contiguous(), spec.centre, out,
            col_offset=start,
            bias=None if (rotated or bias is None) else bias[start:stop],
            residual=None if rotated else residual,
            res_scale=1.0 if rotated else chunk_scale,
        )
        del f_acc, w_s8
    del a_blocks
    if rotated:
        return cuda_rt.inv_hadamard(out, _sign_bytes(sign_out), rot_out, out_dtype=out_dtype,
                                    bias=bias, residual=residual, res_scale=res_scale)
    return out


def fitq_linear(x, streams, s_row, code, unit, rot_in, rot_out, sign_in, sign_out,
                bias=None, input_act=None, residual=None, residual_scale=None,
                eff_scale=None, out_dtype=None, sign_in_key=None, eff_scale_centered=None,
                eff_scale_version=None, a8_block_size=None):
    """Evaluate FITQ linear over arbitrary leading dimensions."""
    act_code = _ACT_CODES[input_act]
    spec = _spec(code)
    n = s_row.numel()
    k = streams.shape[1] // spec.W * 16
    width = k * (2 if act_code in (1, 3) else 1)
    if x.ndim == 0 or x.shape[-1] != width:
        raise ValueError(f"FITQ linear expected an input of width {width}")
    if a8_block_size is not None:
        a8_block_size = int(a8_block_size)
        if a8_block_size < 16 or a8_block_size % 16 != 0 or k % a8_block_size != 0:
            raise ValueError(
                f"a8_block_size={a8_block_size} must be a positive multiple of 16 dividing K={k}"
            )
    out_dtype = x.dtype if out_dtype is None else out_dtype
    shape = (*x.shape[:-1], n)
    capturing = x.is_cuda and _is_capturing(x.device)
    need_cuda_v2 = spec.version >= 2 or a8_block_size is not None
    can_cuda = _can_use_cuda(x, spec) and (
        not need_cuda_v2 or cuda_rt.is_v2_inference_runtime_available(x.device)
    )
    need_eager = (
        not can_cuda or x.dtype not in cuda_rt._DTYPE
        or out_dtype not in cuda_rt._DTYPE or not x.numel()
        or k > 65536
        or (torch.is_grad_enabled() and any(
            t.requires_grad for t in (x, bias, residual, residual_scale) if isinstance(t, torch.Tensor)
        ))
    )
    if need_eager:
        if capturing:
            raise RuntimeError(
                "FITQ CUDA Graph capture cannot use the CPU/eager fallback "
                "(warm up the FITQ CUDA runtime on this device before capture and ensure K <= 65536)."
            )
        if a8_block_size is not None:
            return _eager_a8_block_linear(
                x, streams, s_row, spec, unit, rot_in, rot_out, sign_in, sign_out,
                a8_block_size, bias, input_act, residual, residual_scale, out_dtype,
            )
        return _eager_fitq_linear(
            x, streams, s_row, spec, unit, rot_in, rot_out, sign_in, sign_out,
            bias, input_act, residual, residual_scale, out_dtype,
        )

    x_orig = x
    x_flat = x.reshape(-1, width).contiguous()
    bias = None if bias is None else bias.contiguous()
    # Keep general broadcasting and dtype promotion in PyTorch. A device
    # scalar or one scale per output column needs no synchronization.
    tensor_scale = isinstance(residual_scale, torch.Tensor)
    simple_scale = not tensor_scale or (
        residual_scale.device == x_flat.device and residual_scale.dtype in cuda_rt._DTYPE
        and (residual_scale.ndim == 0 or (
            torch.promote_types(out_dtype, residual_scale.dtype) == out_dtype
            and residual_scale.ndim <= len(shape)
            and residual_scale.numel() in (1, n)
            and all(dim == 1 for dim in residual_scale.shape[:-1])
        ))
    )
    fuse_residual = (residual is not None and simple_scale and residual.shape == shape
                     and residual.dtype == out_dtype)
    res = residual.reshape(-1, n).contiguous() if fuse_residual else None
    res_scale = residual_scale if fuse_residual and residual_scale is not None else 1.0
    res_scale_orig_dtype = residual_scale.dtype if (fuse_residual and tensor_scale) else None
    if fuse_residual and tensor_scale:
        res_scale = res_scale.reshape(-1).float().contiguous()
    eff_scale = s_row.float() * unit if eff_scale is None else eff_scale.contiguous()
    if a8_block_size is not None:
        y = _cuda_a8_block_linear(
            spec, x_flat, streams, eff_scale, rot_in, rot_out, sign_in, sign_out,
            act_code, a8_block_size, bias=bias, residual=res, res_scale=res_scale,
            out_dtype=out_dtype,
        ).reshape(shape)
        return y if fuse_residual else _add_residual(y, residual, residual_scale)
    a, x_scale, sum_a = _cached_fwht_quant_i8(x_orig, x_flat, sign_in, rot_in, act_code, sign_in_key)
    m = a.shape[0]
    fused_max_m = 128
    env_fm = os.environ.get("FITQ_FUSED_MAX_M")
    if env_fm:
        try:
            fused_max_m = max(0, int(env_fm))
        except ValueError:
            pass
    use_fused = (m <= fused_max_m or k % 32 or n % 16 or min(n, 64) * k > _CHUNK_BYTES)
    if use_fused:
        y = cuda_rt.gemm_sm86(spec, a, streams.contiguous(), x_scale, sum_a, eff_scale, bias=bias,
                              residual=res, res_scale=res_scale, out_dtype=out_dtype,
                              sign_out=_sign_bytes(sign_out), rot_out=rot_out).reshape(shape)
    else:
        hybrid_kw = {}
        if res_scale_orig_dtype is not None:
            hybrid_kw["res_scale_orig_dtype"] = res_scale_orig_dtype
        if eff_scale_centered is not None:
            hybrid_kw["eff_scale_centered"] = eff_scale_centered
        if eff_scale_version is not None:
            hybrid_kw["eff_scale_version"] = eff_scale_version
        y = _hybrid(spec, a, streams.contiguous(), x_scale, sum_a, eff_scale, bias=bias,
                    residual=res, res_scale=res_scale, out_dtype=out_dtype,
                    sign_out=_sign_bytes(sign_out), rot_out=rot_out,
                    **hybrid_kw).reshape(shape)
    return y if fuse_residual else _add_residual(y, residual, residual_scale)
