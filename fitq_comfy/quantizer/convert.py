"""Convert a safetensors DiT checkpoint using one CPU weight and bounded GPU batches."""
import json
import logging
import os
from pathlib import Path
import shutil
import struct
import tempfile
import time

import torch
from safetensors import safe_open

from ..encoder import quantize_matrix
from ..spec import CODE_SPECS, is_v2_code
from .dit_profiles import PRESETS, count_blocks, detect_architecture, select_code

_FLOAT_DTYPES = {torch.float32, torch.float16, torch.bfloat16}
_STORAGE = {
    torch.int32: "I32", torch.int8: "I8", torch.float32: "F32",
    torch.float16: "F16", torch.bfloat16: "BF16", torch.uint8: "U8",
}


def _json_tensor(conf):
    return torch.tensor(list(json.dumps(conf, separators=(",", ":")).encode("utf-8")), dtype=torch.uint8)


def _int8_weight(weight, scale, conf):
    if weight.dtype == torch.uint8:
        weight = weight.view(torch.int8)
    if scale.ndim == 1 and weight.ndim == 2 and scale.numel() == weight.shape[0]:
        scale = scale[:, None]
    nested = conf.get("params")
    nested = nested if isinstance(nested, dict) else {}
    if conf.get("convrot", nested.get("convrot", False)):
        from comfy_kitchen.backends.eager.quantization import dequantize_int8_convrot_weight

        group = int(conf.get("convrot_groupsize", nested.get("convrot_groupsize", 256)))
        return dequantize_int8_convrot_weight(weight, scale, group)
    return weight.float() * scale


class _StreamWriter:
    # Reserve an 8-byte-aligned header slot (512 KiB holds ~4,500 tensors) so finish()
    # can patch the header in place and atomically rename without a second 10-20 GiB copy.
    _DEFAULT_HEADER_RESERVE = 512 * 1024

    def __init__(self, payload, *, reserve_header=_DEFAULT_HEADER_RESERVE):
        self.payload = payload
        self.header = {}
        self.offset = 0
        self.reserve_header = int(reserve_header)
        if self.reserve_header > 0:
            self.reserve_header = (self.reserve_header + 7) & ~7
            self.payload.seek(8 + self.reserve_header)

    def write(self, key, tensor, dtype=None):
        if key in self.header:
            raise ValueError(f"Duplicate checkpoint tensor {key}")
        tensor = tensor.detach().contiguous().cpu()
        end = self.offset + tensor.nbytes
        self.header[key] = {"dtype": dtype or _STORAGE[tensor.dtype],
                            "shape": list(tensor.shape), "data_offsets": [self.offset, end]}
        self.payload.write(memoryview(tensor.reshape(-1).view(torch.uint8).numpy()))
        self.offset = end

    def finish(self, destination, metadata):
        header = json.dumps({**self.header, "__metadata__": metadata},
                            ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        payload_name = getattr(self.payload, "name", None)
        if (
            self.reserve_header > 0
            and len(header) <= self.reserve_header
            and isinstance(payload_name, (str, os.PathLike))
            and os.path.exists(payload_name)
        ):
            padded = header + b" " * (self.reserve_header - len(header))
            self.payload.seek(0)
            self.payload.write(struct.pack("<Q", len(padded)))
            self.payload.write(padded)
            self.payload.flush()
            try:
                os.replace(payload_name, destination)
                return
            except OSError:
                pass
        header += b" " * (-len(header) % 8)
        with destination.open("wb") as handle:
            handle.write(struct.pack("<Q", len(header)))
            handle.write(header)
            self.payload.seek(8 + self.reserve_header if self.reserve_header > 0 else 0)
            shutil.copyfileobj(self.payload, handle, length=32 * 1024 * 1024)


def _hessian_for(hessians, key, expected_k=None):
    layer = key.removesuffix(".weight")
    stripped = layer.removeprefix("model.diffusion_model.")
    candidates = [key, layer, stripped, f"{stripped}.weight"]
    # Input-group aliasing: projections sharing an identical input share X^T X.
    for suffix, canonical in (
        (".self_attn.k_proj", ".self_attn.q_proj"), (".self_attn.v_proj", ".self_attn.q_proj"),
        (".cross_attn.v_proj", ".cross_attn.k_proj"),
        (".attn.wk", ".attn.wq"), (".attn.wv", ".attn.wq"), (".attn.gate", ".attn.wq"),
        (".mlp.up", ".mlp.gate"),
    ):
        if stripped.endswith(suffix):
            alt = stripped[:-len(suffix)] + canonical
            candidates.extend((alt, f"model.diffusion_model.{alt}", f"{alt}.weight"))
    for cand in candidates:
        if cand in hessians:
            h = hessians.get(cand)
            if h is not None and (expected_k is None or tuple(h.shape) == (expected_k, expected_k)):
                return h
    return None


@torch.no_grad()
def convert_checkpoint(source, destination, *, preset="balanced", code=None, code_map=None,
                       fitq_version=None, auto_budget=False, target_bpw=4.0,
                       allowed_codes=None, save_code_map=None,
                       rot_in_max=1024, rot_out=1, beam=None, starts=1,
                       a8_block_size=None, srow_refit=False, energy_preserve_srow=False,
                       protect_anima_edges=True, hessians=None, h_outs=None,
                       damp_out=0.01, strict_ldlq=False, cholesky_dtype="auto"):
    """Write a ComfyUI mixed-precision safetensors checkpoint atomically (FITQ 1.0 or 2.0)."""
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError("Source and destination checkpoints must differ")
    if rot_in_max < 1 or rot_in_max > 4096:
        raise ValueError("rot_in_max must be between 1 and 4096")
    if not 1 <= rot_out <= 128 or rot_out & (rot_out - 1):
        raise ValueError("rot_out must be a power of two up to 128")
    if preset not in PRESETS or (code is not None and code not in CODE_SPECS):
        raise ValueError("Unknown FITQ preset or code")
    if beam is not None and not 1 <= beam <= 2048:
        raise ValueError("beam must be between 1 and 2048")
    if strict_ldlq and not hessians:
        raise ValueError("strict_ldlq=True requires non-empty hessians")
    if fitq_version is None:
        if code is not None and is_v2_code(code):
            fitq_version = 2
        elif code_map is not None and any(is_v2_code(c) for c in code_map.values()):
            fitq_version = 2
        elif allowed_codes is not None and any(is_v2_code(c) for c in allowed_codes):
            fitq_version = 2
        else:
            fitq_version = 1
    if fitq_version not in (1, 2):
        raise ValueError(f"Unsupported fitq_version {fitq_version!r}; expected 1 or 2")
    if a8_block_size is not None and (int(a8_block_size) < 16 or int(a8_block_size) % 16 != 0):
        raise ValueError(f"a8_block_size must be a positive multiple of 16, got {a8_block_size!r}")

    budget_summary = None
    if auto_budget and code_map is None and code is None:
        from .sensitivity import allocate_checkpoint_codes
        code_map, budget_summary = allocate_checkpoint_codes(
            source,
            hessians=hessians,
            target_bpw=target_bpw,
            fitq_version=fitq_version,
            allowed_codes=allowed_codes,
            rot_in_max=rot_in_max,
            rot_out=rot_out,
            beam=32 if beam is None else min(beam, 64),
            protect_anima_edges=protect_anima_edges,
            save_path=save_code_map,
        )
    if code_map is not None:
        for k_cm, c_cm in code_map.items():
            if c_cm not in CODE_SPECS:
                raise ValueError(f"Unknown FITQ code {c_cm!r} in code_map for {k_cm!r}")
    rot_cap = 1 << (rot_in_max.bit_length() - 1)
    hessians = {} if hessians is None else hessians
    h_outs = {} if h_outs is None else h_outs
    started = time.perf_counter()
    quantized = ldlq_layers = rtn_fallback = weight_count = fitq_bytes = 0
    code_histogram: dict[str, int] = {}

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".fitq-") as work:
        output = Path(work) / "checkpoint.safetensors"
        with (Path(work) / "payload").open("w+b") as payload, safe_open(
            source, framework="pt", device="cpu"
        ) as checkpoint:
            writer = _StreamWriter(payload)
            keys = set(checkpoint.keys())
            architecture = detect_architecture(keys)
            num_blocks = count_blocks(keys, architecture)
            preserve_fp32 = architecture in ("minimax_h3", "minimax_h3_image")
            metadata = dict(checkpoint.metadata() or {})
            legacy = json.loads(metadata.pop("_quantization_metadata", "{}")).get("layers", {})
            consumed = set()
            foreign_layers = set()
            logging.info("Detected %s checkpoint (FITQ v%d)", architecture, fitq_version)

            for key in sorted(keys):
                if not key.endswith(".weight"):
                    continue
                layer = key.removesuffix(".weight")
                meta_key = f"{layer}.comfy_quant"
                conf = (json.loads(checkpoint.get_tensor(meta_key).numpy().tobytes())
                        if meta_key in keys else legacy.get(layer))
                if conf is not None and conf.get("format") != "int8_tensorwise":
                    foreign_layers.add(layer)
                    if meta_key not in keys:
                        writer.write(meta_key, _json_tensor(conf))
                    continue

                view = checkpoint.get_slice(key)
                if code_map is not None and (key in code_map or layer in code_map):
                    selected = code_map.get(key, code_map.get(layer))
                else:
                    selected = select_code(key, view.get_shape(), architecture, preset=preset,
                                           code=code, num_blocks=num_blocks,
                                           protect_anima_edges=protect_anima_edges,
                                           fitq_version=fitq_version)
                if selected is None and conf is not None:
                    foreign_layers.add(layer)
                    if meta_key not in keys:
                        writer.write(meta_key, _json_tensor(conf))
                    continue
                weight = checkpoint.get_tensor(key)
                if conf is not None:
                    scale_key = f"{layer}.weight_scale"
                    weight = _int8_weight(weight, checkpoint.get_tensor(scale_key), conf)
                    consumed.update((scale_key, meta_key))
                if weight.dtype not in _FLOAT_DTYPES:
                    del weight
                    continue
                consumed.add(key)
                if selected is None:
                    # Preserve FP32 islands on MiniMax-H3 / H3-Image (patch_proj, video_out, time_embedder, adaln curves)
                    keep = weight if (preserve_fp32 and weight.dtype == torch.float32) else weight.to(torch.bfloat16)
                    writer.write(key, keep)
                    del weight, keep
                    continue

                n, k = weight.shape
                if n % rot_out:
                    raise ValueError(f"{layer}: rot_out={rot_out} must divide N={n}")
                hessian = _hessian_for(hessians, key, expected_k=k)
                if hessian is None:
                    if strict_ldlq:
                        raise KeyError(
                            f"Missing Hessian for quantized layer {layer!r} (expected K={k}) with strict_ldlq=True"
                        )
                    rtn_fallback += 1
                else:
                    ldlq_layers += 1
                h_out = _hessian_for(h_outs, key, expected_k=n) if h_outs else None
                qm_kwargs = {} if cholesky_dtype == "auto" else {"cholesky_dtype": cholesky_dtype}
                if h_out is not None and hessian is not None:
                    qm_kwargs["H_out"] = h_out
                    qm_kwargs["damp_out"] = damp_out
                if is_v2_code(selected) and starts != 1:
                    qm_kwargs["starts"] = starts
                if srow_refit:
                    qm_kwargs["srow_refit"] = True
                if energy_preserve_srow:
                    qm_kwargs["energy_preserve_srow"] = True
                q = quantize_matrix(weight, selected, H=hessian, rot_in=min(k & -k, rot_cap),
                                    rot_out=rot_out, beam=beam, **qm_kwargs)
                start = writer.offset
                writer.write(key, q.streams)
                writer.write(f"{layer}.weight_scale", q.s_row)
                if q.sign_in is not None:
                    writer.write(f"{layer}.weight_sign_in", q.sign_in.view(torch.int32))
                if q.sign_out is not None:
                    writer.write(f"{layer}.weight_sign_out", q.sign_out.view(torch.int32))
                qconf = {"format": "fitq", "code": q.code, "unit": q.unit,
                         "rot_in": q.rot_in, "rot_out": q.rot_out}
                if is_v2_code(q.code):
                    qconf["version"] = "2.0"
                if a8_block_size is not None and k % int(a8_block_size) == 0:
                    qconf["a8_block_size"] = int(a8_block_size)
                if conf is not None and conf.get("full_precision_matrix_mult"):
                    qconf["full_precision_matrix_mult"] = True
                writer.write(meta_key, _json_tensor(qconf))
                fitq_bytes += writer.offset - start
                weight_count += weight.numel()
                quantized += 1
                code_histogram[q.code] = code_histogram.get(q.code, 0) + 1
                logging.info("%s %s %.2f dB SQNR%s", layer, selected, q.sqnr_db,
                             " (LDLQ)" if hessian is not None else "")
                del weight, q, hessian

            for key in sorted(keys - consumed):
                tensor = checkpoint.get_tensor(key)
                if tensor.dtype in _FLOAT_DTYPES and key.rpartition(".")[0] not in foreign_layers:
                    keep = tensor if (preserve_fp32 and tensor.dtype == torch.float32) else tensor.to(torch.bfloat16)
                    writer.write(key, keep)
                    del keep
                else:
                    writer.write(key, tensor, checkpoint.get_slice(key).get_dtype())
                del tensor
            writer.finish(output, metadata)
        os.replace(output, destination)

    coverage = (100.0 * ldlq_layers / quantized) if quantized else 0.0
    stats = {
        "architecture": architecture, "fitq_version": int(fitq_version),
        "quantized_layers": quantized,
        "ldlq_layers": ldlq_layers, "rtn_fallback": rtn_fallback,
        "hessian_coverage": coverage,
        "file_size": destination.stat().st_size,
        "effective_bpw": 8 * fitq_bytes / weight_count if weight_count else 0.0,
        "code_histogram": dict(sorted(code_histogram.items(), key=lambda kv: CODE_SPECS[kv[0]].bits)),
        "budget_summary": budget_summary,
        "elapsed_seconds": time.perf_counter() - started,
    }
    logging.info(
        "Quantized layers: %d | LDLQ layers: %d | RTN fallback: %d | Hessian coverage: %.2f%%",
        quantized, ldlq_layers, rtn_fallback, coverage,
    )
    logging.info("%d FITQ v%d layers, %.2f MiB file, %.3f effective bpw, %.1fs | codes=%s",
                 quantized, fitq_version, stats["file_size"] / 2**20, stats["effective_bpw"],
                 stats["elapsed_seconds"], stats["code_histogram"])
    return stats
