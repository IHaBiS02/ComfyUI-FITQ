"""NVRTC FITQ tile encoding and matrix quantization."""

from dataclasses import dataclass
import math
import operator
import struct

import numpy as np
import torch

from . import cuda_rt
from .hadamard import rotate_weight
from .quantizer.ldlq import (
    asymmetric_target_shift,
    block_ldlq,
    prepare_hout,
    reverse_cholesky,
    two_sided_block_ldlq,
)
from .spec import _spec, pack_sign_bits, unpack_sign_bits


@dataclass(frozen=True, slots=True)
class FitqQuantizedMatrix:
    streams: torch.Tensor
    s_row: torch.Tensor
    sign_in: torch.Tensor | None
    sign_out: torch.Tensor | None
    code: str
    unit: float
    rot_in: int
    rot_out: int
    sqnr_db: float
    rel_err: float


def _settings(code, unit, beam, starts=1):
    spec = _spec(code)
    unit = spec.default_unit if unit is None else float(unit)
    if not 0 < unit <= torch.finfo(torch.float32).max:
        raise ValueError("unit must be a positive finite fp32 value")
    unit = struct.unpack("=f", struct.pack("=f", unit))[0]
    if unit == 0:
        raise ValueError("unit rounds to zero in fp32")
    if beam is None:
        beam = 128 if spec.name in ("t6", "fq6") else 64
    beam = operator.index(beam)
    if not 1 <= beam <= 2048:
        raise ValueError("beam must be between 1 and 2048")
    starts = operator.index(starts)
    if starts not in (1, 2, 4):
        raise ValueError("starts must be 1, 2, or 4")
    if spec.version < 2 and starts != 1:
        raise ValueError("Multi-start encoding (starts > 1) is supported for FITQ 2.0 codes only")
    return spec, unit, beam, starts


@torch.no_grad()
def encode_tiles(code, tiles_f32, unit=None, beam=None, *, starts=1):
    """Encode contiguous CUDA fp32 targets [B,256], returning streams and winning q.

    Supports beam widths 1..2048 for both FITQ 1.0 (`t2..t6`) and FITQ 2.0 (`fq0p5..fq6`):
    widths <= 128 use the warp-bitonic SMEM kernel (`fitq_encoder[_v2].cu`), while
    widths 129..2048 dispatch to the 256-bin histogram Top-K fused 2-pass kernel
    (`fitq_encoder[_v2]_hibeam.cu`) with bounded 64 MiB backtrace scratch.
    """
    spec, unit, beam, starts = _settings(code, unit, beam, starts)
    if tiles_f32.ndim != 2 or tiles_f32.shape[1] != 256:
        raise ValueError("tiles_f32 must have shape [B, 256]")
    cuda_rt._check(tiles_f32, "tiles_f32", tiles_f32.device, (torch.float32,))
    streams = torch.empty((len(tiles_f32), spec.W), device=tiles_f32.device, dtype=torch.int32)
    q = torch.empty(tiles_f32.shape, device=tiles_f32.device, dtype=torch.uint8)
    if len(tiles_f32):
        # A contiguous view can have a nonzero, unaligned storage offset.
        if tiles_f32.data_ptr() % 16:
            tiles_f32 = tiles_f32.clone()
        is_v2 = spec.version >= 2
        if beam <= 128:
            capacity = 32 if beam <= 32 else 64 if beam <= 64 else 128
            src = "fitq_encoder_v2.cu" if is_v2 else "fitq_encoder.cu"
            args = (tiles_f32, streams, q, struct.pack("=f", unit), struct.pack("=i", beam))
            if is_v2:
                args = (*args, struct.pack("=i", starts))
            cuda_rt.launch_kernel(
                f"fitq_encode_{spec.name}_{capacity}", tiles_f32.device, (len(tiles_f32), 1, 1),
                (256, 1, 1), args, source_name=src,
            )
        else:
            capacity = 256 if beam <= 256 else 512 if beam <= 512 else 1024 if beam <= 1024 else 2048
            shared_bytes = 48 * capacity + (2880 if is_v2 else 2112)
            src = "fitq_encoder_v2_hibeam.cu" if is_v2 else "fitq_encoder_hibeam.cu"
            max_chunk = max(1, (64 << 20) // (64 * capacity * 4))
            bt_pool = torch.empty((min(len(tiles_f32), max_chunk), 64, capacity),
                                  device=tiles_f32.device, dtype=torch.int32)
            for start in range(0, len(tiles_f32), max_chunk):
                stop = min(start + max_chunk, len(tiles_f32))
                t_chunk = tiles_f32[start:stop]
                if t_chunk.data_ptr() % 16:
                    t_chunk = t_chunk.clone()
                s_chunk = streams[start:stop]
                q_chunk = q[start:stop]
                args = (t_chunk, s_chunk, q_chunk, bt_pool, struct.pack("=f", unit), struct.pack("=i", beam))
                if is_v2:
                    args = (*args, struct.pack("=i", starts))
                cuda_rt.launch_kernel(
                    f"fitq_encode_hibeam_{spec.name}_{capacity}",
                    tiles_f32.device,
                    (stop - start, 1, 1),
                    (256, 1, 1),
                    args,
                    shared_bytes=shared_bytes,
                    source_name=src,
                )
    return streams, q


def _rotation_signs(signs, length, rot, generator, device):
    if rot == 1:
        return None
    if signs is None:
        signs = torch.randint(0, 2, (length,), generator=generator) * 2 - 1
    if isinstance(signs, (bytes, bytearray, memoryview)):
        signs = np.frombuffer(signs, dtype=np.uint8).copy()
    signs = torch.as_tensor(signs).detach().cpu().flatten()
    if signs.dtype == torch.uint8 and signs.numel() == 4 * ((length + 31) // 32):
        unpack_sign_bits(signs.numpy(), length)
    elif signs.numel() == length:
        signs = torch.from_numpy(pack_sign_bits(signs.numpy()))
    else:
        raise ValueError("Expected packed sign bits or one ±1 sign per dimension")
    return signs.to(device)


def _tiles(matrix):
    n, k = matrix.shape
    return matrix.reshape(n // 16, 16, k // 16, 16).transpose(1, 2).reshape(-1, 256).contiguous()


@torch.no_grad()
def quantize_matrix(W, code, *, H=None, H_out=None, C=None, rot_in=None, rot_out=1, sign_in=None, sign_out=None,
                    unit=None, beam=None, starts=1, damp=0.01, damp_out=0.01, gptaq_alpha=1.0, gptaq_damp=None,
                    gptaq_max_rel_shift=None, seed=0, compute_device=None, output_device=None,
                    cholesky_dtype="auto", srow_refit=False, energy_preserve_srow=False):
    """Quantize [N,K] weights, returning streams and packed signs on W.device.

    FITQ 1.0 codes (`t2..t6`) emit FP16 `s_row`; FITQ 2.0 codes (`fq0p5..fq6`) emit
    normative FP32 `s_row`. CPU weights are encoded in CUDA batches. When rot_in is
    omitted, use the largest power-of-two block up to 4096 that divides the input
    dimension. When C = (X - X_hat)^T X_hat is provided alongside H = X_hat^T X_hat,
    applies GPTAQ asymmetric target shifting W* = W + alpha * W C H^-1 before
    Block LDLQ. Quality metrics measure the unweighted error in the rotated basis.
    """
    spec, unit, beam, starts = _settings(code, unit, beam, starts)
    if srow_refit and energy_preserve_srow:
        raise ValueError("srow_refit and energy_preserve_srow are mutually exclusive")
    if W.ndim != 2 or not W.is_floating_point():
        raise ValueError("W must be a floating-point matrix")
    n, k = W.shape
    if min(n, k) < 16 or n % 16 or k % 16:
        raise ValueError("W dimensions must be positive multiples of 16")
    if k > 65536:
        raise ValueError(f"FITQ K={k} exceeds maximum runtime width 65536")
    if W.device.type not in ("cpu", "cuda"):
        raise ValueError("W must be on CPU or CUDA")
    if H is not None and H.shape != (k, k):
        raise ValueError("H must have shape [K,K]")
    if H_out is not None:
        if H is None:
            raise ValueError("H_out (two-sided LDLQ) requires input Hessian H")
        if H_out.shape != (n, n):
            raise ValueError("H_out must have shape [N,N]")
    if C is not None:
        if H is None:
            raise ValueError("C (asymmetric cross-error) requires H")
        if C.shape != (k, k):
            raise ValueError("C must have shape [K,K]")
    rot_in = min(k & -k, 4096) if rot_in is None else operator.index(rot_in)
    rot_out = operator.index(rot_out)
    cuda_rt._rotation(rot_in, k, 4096)
    cuda_rt._rotation(rot_out, n, 128)
    if compute_device is not None:
        gpu = torch.device(compute_device)
        if gpu.type != "cuda":
            raise ValueError("FITQ offline encoding requires a CUDA compute_device")
    elif W.is_cuda:
        gpu = W.device
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("FITQ offline encoding requires an NVIDIA CUDA GPU (SM80+)")
        gpu = torch.device("cuda", torch.cuda.current_device())
    enc_ok = (
        cuda_rt.is_v2_encoder_runtime_available(gpu)
        if spec.version >= 2
        else cuda_rt.is_encoder_runtime_available(gpu)
    )
    if not enc_ok:
        raise RuntimeError(f"FITQ CUDA encoder runtime is not available on {gpu} (requires SM80+ CUDA GPU)")
    out_dev = W.device if output_device is None else torch.device(output_device)
    generator = torch.Generator().manual_seed(seed)
    sign_in = _rotation_signs(sign_in, k, rot_in, generator, out_dev)
    sign_out = _rotation_signs(sign_out, n, rot_out, generator, out_dev)
    sign_in_gpu = None if sign_in is None else sign_in.to(gpu)
    sign_out_gpu = None if sign_out is None else sign_out.to(gpu)
    is_v2 = spec.version >= 2
    s_row_dtype = torch.float32 if is_v2 else torch.float16
    s_row_min = torch.finfo(torch.float32).tiny if is_v2 else (2.0 ** -14)
    s_row_max = torch.finfo(s_row_dtype).max
    s_row_gpu = torch.empty(n, device=gpu, dtype=s_row_dtype)
    output_group = max(16, rot_out)
    rows_per_batch = max(output_group, min(1024, (2 << 20) // k) // output_group * output_group)
    W_src = W
    if C is not None:
        if (
            isinstance(gptaq_alpha, bool)
            or not isinstance(gptaq_alpha, (int, float))
            or not math.isfinite(gptaq_alpha)
            or not (0.0 <= gptaq_alpha <= 1.0)
        ):
            raise ValueError("gptaq_alpha must be a finite float in [0, 1]")
        if gptaq_alpha > 0.0:
            W_src = asymmetric_target_shift(
                W, H, C,
                damp=damp if gptaq_damp is None else gptaq_damp,
                alpha=gptaq_alpha,
                max_rel_shift=gptaq_max_rel_shift,
                device=gpu,
            )
    U = U_out = dead_gpu = None
    work = None
    if H is not None:
        U, dead = reverse_cholesky(
            H, damp, device=gpu, rot_in=rot_in, sign_in=sign_in, cholesky_dtype=cholesky_dtype,
        )
        if bool(dead.all()):
            raise ValueError("Hessian has zero activation energy across all channels (empty or invalid calibration)")
        dead_gpu = dead.to(gpu)
        del dead
        if H_out is not None:
            ho_prep, _ = prepare_hout(H_out, damp_out, device=gpu)
            # Apply the exact same output Hadamard rotation to H_out if rot_out > 1
            U_out, _ = reverse_cholesky(
                ho_prep, damp=0.0, device=gpu, rot_in=rot_out, sign_in=sign_out, cholesky_dtype=cholesky_dtype,
            )
            del ho_prep

    packed_bytes = (n // 16) * (k // 16) * spec.W * 4
    free, _ = torch.cuda.mem_get_info(gpu)
    packed_device = gpu if packed_bytes + (512 << 20) <= free else torch.device("cpu")
    try:
        packed = torch.empty((n // 16, k // 16, spec.W), device=packed_device, dtype=torch.int32)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        packed = torch.empty((n // 16, k // 16, spec.W), device="cpu", dtype=torch.int32)

    if H is not None:
        free, _ = torch.cuda.mem_get_info(gpu)
        # Keep the LDLQ working matrix on GPU whenever ample VRAM remains after U and packed
        # (eliminates CPU GEMM / PCIe bottleneck on 16-80 GB GPUs while staying OOM-safe on 4 GB GPUs).
        need_bytes = n * k * 4 + n * 128 * 4 + (1536 << 20)
        work_device = gpu if need_bytes <= free else torch.device("cpu")
        try:
            work = torch.empty((n, k), dtype=torch.float32, device=work_device)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            work = torch.empty((n, k), dtype=torch.float32, device="cpu")

    def rotated(start, stop, *, mask_dead=True):
        source = W_src[start:stop].to(device=gpu, dtype=torch.float32)
        if mask_dead and dead_gpu is not None:
            source = source.masked_fill(dead_gpu, 0)
        signs = sign_out_gpu[start // 8:(stop + 7) // 8] if sign_out_gpu is not None else None
        if signs is not None:
            # The shared rotation helper expects a whole number of packed words.
            signs = torch.nn.functional.pad(signs, (0, -signs.numel() % 4))
        return rotate_weight(source, sign_in_gpu, rot_in, signs, rot_out)

    s_row_f32_gpu = None

    def encode_region(target, start, stop, col, end, *, reconstruct=False):
        rows = stop - start
        cols = end - col
        # Limit both normalization and the kernel launch to bounded tile batches.
        max_tile_cols = max(1, 4096 // (rows // 16))
        result = torch.empty(target.shape, dtype=torch.float32, device=target.device) if reconstruct else None
        scale = s_row_f32_gpu[start:stop] if s_row_f32_gpu is not None else s_row_gpu[start:stop].float()[:, None]
        for left in range(0, cols, 16 * max_tile_cols):
            right = min(left + 16 * max_tile_cols, cols)
            tgt = target[:, left:right]
            tiles = _tiles((tgt if tgt.is_cuda else tgt.to(gpu)) / scale)
            streams, q_tiles = encode_tiles(spec, tiles, unit, beam, starts=starts)
            streams_3d = streams.reshape(rows // 16, -1, spec.W)
            packed[start // 16:stop // 16, (col + left) // 16:(col + right) // 16] = (
                streams_3d if packed.device == streams_3d.device else streams_3d.to(packed.device)
            )
            if reconstruct:
                q = q_tiles.reshape(rows // 16, (right - left) // 16, 16, 16).transpose(1, 2).reshape(rows, right - left)
                rec = (q.float() - spec.centre) * unit * scale
                result[:, left:right] = rec if result.device == rec.device else rec.to(result.device)
        return result

    finite_ok = torch.tensor(True, device=gpu)
    for start in range(0, n, rows_per_batch):
        stop = min(start + rows_per_batch, n)
        target = rotated(start, stop)
        finite_ok &= torch.isfinite(target).all()
        rms = torch.linalg.vector_norm(target, dim=1) / math.sqrt(k)
        s_row_gpu[start:stop] = rms.clamp(s_row_min, s_row_max).to(s_row_dtype)
        if H is None:
            encode_region(target, start, stop, 0, k)
        else:
            work[start:stop] = target if work.device == target.device else target.to(work.device)
    if not bool(finite_ok.item()):
        raise ValueError("W must produce finite rotated weights")

    s_row_f32_gpu = s_row_gpu.float()[:, None]
    if H is not None:
        if U_out is not None:
            def encode_wavefront(coords, tiles_bhw):
                # Scale each [16, 16] tile by its corresponding output-row scales s_row[r*16:(r+1)*16]
                r_starts = [r * 16 for r, _ in coords]
                scales_b = torch.stack(
                    [s_row_f32_gpu[r0:r0 + 16] for r0 in r_starts], dim=0
                )  # [B, 16, 1]
                t_gpu = tiles_bhw if tiles_bhw.is_cuda else tiles_bhw.to(gpu)
                norm_tiles = (t_gpu / scales_b).reshape(len(coords), 256).contiguous()
                streams_b, q_b = encode_tiles(spec, norm_tiles, unit, beam, starts=starts)
                s_store = streams_b if packed.device == streams_b.device else streams_b.to(packed.device)
                for idx, (r, c) in enumerate(coords):
                    packed[r, c] = s_store[idx]
                rec = (q_b.reshape(len(coords), 16, 16).float() - spec.centre) * unit * scales_b
                return rec if tiles_bhw.device == rec.device else rec.to(tiles_bhw.device)

            two_sided_block_ldlq(work, U, U_out, encode_wavefront, block_size=16)
            del work, U, U_out
        else:
            ldlq_rows = min(n, 4096 * 16)
            def encode_block(col, block):
                if n <= ldlq_rows:
                    return encode_region(block, 0, n, col, col + 16, reconstruct=True)
                q = torch.empty_like(block)
                for start in range(0, n, ldlq_rows):
                    stop = min(start + ldlq_rows, n)
                    q[start:stop] = encode_region(block[start:stop], start, stop, col, col + 16,
                                                   reconstruct=True)
                return q

            block_ldlq(work, U, encode_block)
            del work, U

    if srow_refit or energy_preserve_srow:
        for start in range(0, n, rows_per_batch):
            stop = min(start + rows_per_batch, n)
            target = rotated(start, stop, mask_dead=False)
            max_cols = 16 * (4096 // ((stop - start) // 16))
            num = torch.zeros(stop - start, device=gpu, dtype=torch.float64)
            den = torch.zeros(stop - start, device=gpu, dtype=torch.float64)
            for col in range(0, k, max_cols):
                end = min(col + max_cols, k)
                streams_slice = packed[start // 16:stop // 16, col // 16:end // 16]
                streams = (streams_slice if streams_slice.is_cuda else streams_slice.to(gpu)).contiguous()
                q = cuda_rt.dequant_u8(spec, streams.flatten(1), stop - start, end - col)
                w_unit = ((q.float() - spec.centre) * unit).double()
                ref_d = target[:, col:end].double()
                if srow_refit:
                    num += (ref_d * w_unit).sum(dim=1)
                    den += w_unit.square().sum(dim=1)
                else:
                    num += ref_d.square().sum(dim=1)
                    den += w_unit.square().sum(dim=1)
            valid = den > 0.0
            if srow_refit:
                fitted = torch.where(valid, (num / den.clamp_min(1e-30)).float(), s_row_gpu[start:stop].float())
                fitted = torch.where(fitted > 0.0, fitted, s_row_gpu[start:stop].float())
            else:
                fitted = torch.where(valid, torch.sqrt(num / den.clamp_min(1e-30)).float(), s_row_gpu[start:stop].float())
            s_row_gpu[start:stop] = fitted.clamp(s_row_min, s_row_max).to(s_row_dtype)
        s_row_f32_gpu = s_row_gpu.float()[:, None]

    sig_gpu = torch.zeros((), device=gpu, dtype=torch.float64)
    err_gpu = torch.zeros((), device=gpu, dtype=torch.float64)
    for start in range(0, n, rows_per_batch):
        stop = min(start + rows_per_batch, n)
        target = rotated(start, stop, mask_dead=False)
        max_cols = 16 * (4096 // ((stop - start) // 16))
        scale = s_row_f32_gpu[start:stop]
        for col in range(0, k, max_cols):
            end = min(col + max_cols, k)
            streams_slice = packed[start // 16:stop // 16, col // 16:end // 16]
            streams = (streams_slice if streams_slice.is_cuda else streams_slice.to(gpu)).contiguous()
            q = cuda_rt.dequant_u8(spec, streams.flatten(1), stop - start, end - col)
            reference = target[:, col:end]
            diff = reference - (q.float() - spec.centre) * unit * scale
            sig_gpu += reference.double().square().sum()
            err_gpu += diff.double().square().sum()

    signal = sig_gpu.item()
    error = err_gpu.item()
    rel_err = math.sqrt(error / signal) if signal else (math.inf if error else 0.0)
    sqnr_db = -20 * math.log10(rel_err) if rel_err else math.inf
    packed_out = packed.flatten(1).to(out_dev)
    s_row_out = s_row_gpu.to(out_dev)
    return FitqQuantizedMatrix(packed_out, s_row_out, sign_in, sign_out, spec.name,
                               unit, rot_in, rot_out, sqnr_db, rel_err)
