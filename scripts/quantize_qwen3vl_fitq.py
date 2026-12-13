#!/usr/bin/env python3
"""FITQ quantizer for Qwen3-VL 32B (MiniMax-H3 50-layer text encoder).

Supports BOTH:
  - `--mode gptaq` (default): Sequential 50-layer Asymmetric Block LDLQ (GPTAQ)
    using diverse text prompts tokenized with ComfyUI's MiniMaxH3Tokenizer (or a
    rich synthetic/custom prompt list), matching Qwen3-VL 32B causal GQA + q/k RMSNorm
    + SwiGLU + RoPE (theta=5,000,000).
  - `--mode rtn`: Zero-calibration fast streaming FITQ conversion (works on any GPU
    including 4 GB RTX 3050, ~5-10 min on RTX 5090).

Input checkpoints supported:
  - `qwen3vl_32b_minimax_h3_bf16.safetensors` (47.97 GiB)
  - `qwen3vl_32b_minimax_h3_int8_convrot.safetensors` (25.28 GiB, auto-dequantized
    layer-by-layer on GPU so you don't need to re-download the 48 GiB BF16 file!)

All non-quantized weights (`model.embed_tokens.*`, `visual.*` vision tower & DeepStack
mergers, RMSNorm weights, and edge layers `layers.0` / `layers.49` when
`protect_edges=True`) are preserved in exact original BF16/FP32, and the output loads
natively in ComfyUI's `Load CLIP` (type=`minimax`) with ComfyUI-FITQ installed.

Expected output sizes (MiniMax-H3 Qwen3-VL 32B, 50 layers, 24.38B linear params):
  - `quality`  (Attn t6 / MLP t5, edges BF16): ~16.5 GiB
  - `balanced` (Attn t5 / MLP t4, edges BF16): ~13.8 GiB
  - `compact`  (Attn t4 / MLP t3p5, edges BF16): ~12.4 GiB (smaller than nvfp4_awq 14.61 GiB!)
  - `ultra`    (Attn t3p5 / MLP t2p5, edges BF16): ~9.8 GiB (4x faster encoding than t3)
  - `extreme`  (Attn t3p5 / MLP t2, edges BF16): ~8.5 GiB (16x faster encoding than t3)

Examples:
  # Fast RTN from existing INT8-ConvRot or BF16 checkpoint:
  python scripts/quantize_qwen3vl_fitq.py \\
    --source ComfyUI/models/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors \\
    --out qwen3vl_32b_minimax_h3-fitq-compact-rtn.safetensors \\
    --mode rtn --preset compact --beam 32

  # High-fidelity Asymmetric Block LDLQ (GPTAQ) on cloud GPU (e.g. RTX 5090):
  python scripts/quantize_qwen3vl_fitq.py \\
    --comfy-dir ComfyUI \\
    --source ComfyUI/models/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors \\
    --out qwen3vl_32b_minimax_h3-fitq-compact-gptaq.safetensors \\
    --mode gptaq --preset compact --beam 32 --alpha 0.50
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import gc
import json
import logging
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

FITQ_DIR = Path(__file__).resolve().parents[1]
if str(FITQ_DIR) not in sys.path:
    sys.path.insert(0, str(FITQ_DIR))

import torch
import torch.nn.functional as F
from safetensors import safe_open

from fitq_comfy.encoder import FitqQuantizedMatrix, quantize_matrix
from fitq_comfy.ops import fitq_linear
from fitq_comfy.quantizer.convert import _StreamWriter, _json_tensor
from fitq_comfy.spec import CODE_SPECS
from scripts.quantize_int8_convrot_ldlq import dequantize_int8_convrot

_FLOAT_DTYPES = {torch.float32, torch.float16, torch.bfloat16}

_PRESET_CODES = {
    "quality": ("t6", "t5"),
    "balanced": ("t5", "t4"),
    "compact": ("t4", "t3p5"),
    "ultra": ("t3p5", "t2p5"),
    "extreme": ("t3p5", "t2"),
}

# Diverse image/video/audio conditioning prompts for GPTAQ calibration (32 prompts).
# Covers portraits, landscapes, anime, architecture, physics/motion, audio cues, dialogue,
# camera directions, lighting, textures, and technical descriptions.
CALIB_PROMPTS = [
    "A cinematic tracking shot of a red steam locomotive crossing a stone viaduct over a misty highland valley at dawn, rhythmic chugging and distant echoing whistle.",
    "Editorial studio portrait of an elderly violinist tuning a hand-carved cello in warm golden window light, crisp skin texture, rosin dust floating in the air, soft cello notes.",
    "Macro slow-motion footage of raindrops striking dark volcanic pebbles beside a mountain brook, glistening water ripples, gentle pattering rain and flowing stream.",
    "Wide architectural photograph of a minimalist concrete art museum beside a calm coastal bay at twilight, warm interior glow reflecting on glass and still water.",
    "Detailed anime illustration of a traveler in a weathered cloak standing atop a windswept cliff overlooking floating lantern islands under a star-filled sky.",
    "Handheld documentary shot inside a bustling Tokyo ramen shop at midnight, chef ladling steaming broth into ceramic bowls, sizzling wok, lively chatter and clinking dishes.",
    "Aerial drone sweep across terraced emerald rice paddies in Bali during early morning fog, sunlight breaking over palm ridges, distant birdsong and gentle wind.",
    "Close-up product photography of an antique brass mechanical pocket watch disassembled on dark walnut wood, intricate gears, sapphire jewels, dramatic side lighting.",
    "A golden retriever and a small child building a sandcastle on a sunny beach as gentle turquoise waves wash ashore, cheerful laughter and soft ocean surf.",
    "Cyberpunk street scene in heavy monsoon rain, holographic kanji signs reflecting off wet asphalt, pedestrians with clear umbrellas, ambient city hum and thunder.",
    "Oil painting style still life of pomegranates, figs, a silver goblet, and crumpled linen drapery on an oak table, chiaroscuro lighting, rich brushwork texture.",
    "Time-lapse of cumulus clouds billowing over snow-capped Alpine peaks as sunset turns the glaciers from brilliant white to deep crimson and violet.",
    "A jazz quartet performing in an intimate brick-walled basement club, warm tungsten spotlights, shimmering brass saxophone, upright bass, brushed snare drums.",
    "Underwater cinematography of a sea turtle gliding peacefully above a vibrant coral reef teeming with tropical fish, sunbeams piercing clear blue water.",
    "Cozy autumn library interior with floor-to-ceiling oak bookshelves, a crackling stone fireplace, leather armchair, steaming mug of tea, soft page turning sounds.",
    "High-speed sports photograph of a Formula racing car cornering through a chicane at dusk, glowing carbon brake discs, sparks flying, sharp motion blur background.",
    "Botanical watercolor illustration of wild irises, lavender sprigs, and honeybees on textured cotton paper, delicate ink outlines and translucent washes.",
    "A baker dusting sourdough loaves with flour in a rustic French bakery at sunrise, warm oven glow, crusty bread crackling as it cools on wooden racks.",
    "Sci-fi orbital space station rotating silently above Earth's curved horizon, aurora borealis ribbons glowing green over nightside continents, stark solar contrast.",
    "Traditional Kyoto wooden alleyway lined with glowing paper lanterns after evening rain, wet cobblestones reflecting warm amber light, quiet footsteps.",
    "Portrait of a potter shaping wet terracotta clay on a spinning wheel, sunlit ceramic dust, focused expression, earthy tones, shallow depth of field.",
    "Wild mustang horses galloping across a dusty red canyon floor in Utah during late afternoon, dramatic rim light, thundering hooves echoing off sandstone cliffs.",
    "Overhead flat-lay of an architect's desk with blueprint rolls, brass compass, fountain pen, coffee cup, and wooden scale model under soft north-facing daylight.",
    "A lone lighthouse perched on jagged basalt sea cliffs during a winter gale, towering ocean spray, sweeping beacon beam cutting through thick coastal fog.",
    "Stop-motion miniature diorama of a cozy woodland mouse cottage carved inside an oak tree root, tiny glowing windows, autumn leaves, whimsical handcrafted charm.",
    "Classical ballet dancer suspended mid-leap in an abandoned sunlit theater, billowing white tulle skirt, dust particles illuminated by tall arched windows.",
    "Street food vendor grilling skewers over glowing charcoal in a lively Marrakech night market, aromatic smoke rising, colorful spices, brass lamps and music.",
    "Close-up of frost crystals forming intricate fern-like patterns across a frosted cabin windowpane at dawn, pale blue winter sunlight, crystalline sparkle.",
    "A sailboat slicing through choppy emerald Baltic waters under billowing white canvas sails, salty spray catching sunlight, creaking rigging and seagulls.",
    "Black-and-white fine art street photograph of a rainy Paris boulevard from above, dramatic geometric shadows, glistening umbrellas, timeless film grain.",
    "A glassblower shaping molten amber glass at the end of a blowpipe inside a dark forge, intense orange radiance illuminating sparks and heat shimmer.",
    "Peaceful Nordic fjord at midsummer twilight, mirror-like water reflecting steep pine mountains and pastel pink clouds, quiet lapping against a wooden dock.",
]


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv).to(x.dtype) * weight.to(device=x.device, dtype=x.dtype)


def _rope_cos_sin(seq_len: int, head_dim: int, theta: float, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float64) / head_dim))
    pos = torch.arange(seq_len, device=device, dtype=torch.float64)
    freqs = torch.outer(pos, inv_freq)  # [S, head_dim/2]
    emb = torch.cat([freqs, freqs], dim=-1).float()  # [S, head_dim]
    return emb.cos().unsqueeze(0).unsqueeze(0), emb.sin().unsqueeze(0).unsqueeze(0)  # [1, 1, S, D]


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, S, D]
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rot = torch.cat((-x2, x1), dim=-1)
    return (x.float() * cos + rot.float() * sin).to(x.dtype)


def _attention_core(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_norm_w: torch.Tensor | None,
    k_norm_w: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    bsz, seq, _ = q.shape
    qh = q.view(bsz, seq, num_heads, head_dim)
    kh = k.view(bsz, seq, num_kv_heads, head_dim)
    vh = v.view(bsz, seq, num_kv_heads, head_dim)
    if q_norm_w is not None:
        qh = _rms_norm(qh, q_norm_w, eps=eps)
    if k_norm_w is not None:
        kh = _rms_norm(kh, k_norm_w, eps=eps)
    qh = _apply_rope(qh.transpose(1, 2), cos, sin)  # [B, Hq, S, D]
    kh = _apply_rope(kh.transpose(1, 2), cos, sin)  # [B, Hkv, S, D]
    vh = vh.transpose(1, 2)
    if num_kv_heads != num_heads:
        rep = num_heads // num_kv_heads
        kh = kh.repeat_interleave(rep, dim=1)
        vh = vh.repeat_interleave(rep, dim=1)
    out = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True)
    return out.transpose(1, 2).reshape(bsz, seq, num_heads * head_dim)


def _accum_hc(
    h_acc: torch.Tensor,
    c_acc: torch.Tensor,
    x_fp: torch.Tensor,
    x_q: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Accumulate H_hat += X_q^T X_q and C += (X_fp - X_q)^T X_q in FP32 with OOM fallback."""
    k = x_q.shape[-1]
    xf = x_fp.reshape(-1, k)
    xq = x_q.reshape(-1, k)
    batch_rows = 4096 if (h_acc.is_cuda and torch.cuda.mem_get_info(h_acc.device)[0] >= (2 << 30)) else 512
    for rf, rq in zip(xf.split(batch_rows), xq.split(batch_rows)):
        rq_f = None
        if h_acc.is_cuda:
            prev_tf32 = torch.backends.cuda.matmul.allow_tf32
            try:
                dev = h_acc.device
                rq_f = rq.to(device=dev, dtype=torch.float32)
                if rq.dtype == torch.bfloat16:
                    torch.backends.cuda.matmul.allow_tf32 = True
                h_acc.addmm_(rq_f.T, rq_f)
            except torch.cuda.OutOfMemoryError:
                rq_f = None
                h_acc = h_acc.to("cpu")
                c_acc = c_acc.to("cpu")
                torch.cuda.empty_cache()
                rq_c = rq.to(device="cpu", dtype=torch.float32)
                h_acc.addmm_(rq_c.T, rq_c)
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        else:
            rq_c = rq.to(device="cpu", dtype=torch.float32)
            h_acc.addmm_(rq_c.T, rq_c)

        if c_acc.is_cuda:
            try:
                dev = c_acc.device
                if rq_f is None or rq_f.device != dev:
                    rq_f = rq.to(device=dev, dtype=torch.float32)
                diff_f = rf.to(device=dev, dtype=torch.float32) - rq_f
                c_acc.addmm_(diff_f.T, rq_f)
            except torch.cuda.OutOfMemoryError:
                c_acc = c_acc.to("cpu")
                torch.cuda.empty_cache()
                rq_c = rq.to(device="cpu", dtype=torch.float32)
                diff_c = rf.to(device="cpu", dtype=torch.float32) - rq_c
                c_acc.addmm_(diff_c.T, rq_c)
        else:
            rq_c = rq.to(device="cpu", dtype=torch.float32)
            diff_c = rf.to(device="cpu", dtype=torch.float32) - rq_c
            c_acc.addmm_(diff_c.T, rq_c)
        del rq_f
    return h_acc, c_acc


def _alloc_hc(k: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        if 2 * k * k * 4 + (2048 << 20) <= free:
            try:
                return (
                    torch.zeros((k, k), dtype=torch.float32, device=device),
                    torch.zeros((k, k), dtype=torch.float32, device=device),
                )
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
    return (
        torch.zeros((k, k), dtype=torch.float32, device="cpu"),
        torch.zeros((k, k), dtype=torch.float32, device="cpu"),
    )


def _dequantize_source_weight(handle, keys: set[str], weight_key: str, dev: torch.device) -> tuple[torch.Tensor, set[str]]:
    """Load [N, K] weight as CPU BF16/FP32, auto-dequantizing INT8-ConvRot / INT8 sources."""
    layer = weight_key.removesuffix(".weight")
    meta_key = f"{layer}.comfy_quant"
    scale_key = f"{layer}.weight_scale"
    w = handle.get_tensor(weight_key)
    extra_consumed: set[str] = set()
    if meta_key in keys:
        conf = json.loads(handle.get_tensor(meta_key).numpy().tobytes())
        fmt = conf.get("format")
        if fmt == "int8_tensorwise":
            if w.dtype == torch.uint8:
                w = w.view(torch.int8)
            scale = handle.get_tensor(scale_key)
            if scale.ndim == 1 and w.ndim == 2 and scale.numel() == w.shape[0]:
                scale = scale[:, None]
            nested = conf.get("params") if isinstance(conf.get("params"), dict) else {}
            if conf.get("convrot", nested.get("convrot", False)):
                gs = int(conf.get("convrot_groupsize", nested.get("convrot_groupsize", 256)))
                w = dequantize_int8_convrot(w, scale, group_size=gs, dtype=torch.bfloat16, device=dev).to("cpu")
            else:
                w = (w.float() * scale.float()).to(torch.bfloat16)
            extra_consumed.update((meta_key, scale_key))
        else:
            raise ValueError(
                f"Unsupported source quantization format {fmt!r} on {weight_key}. "
                "Use bf16 or int8_convrot source checkpoint."
            )
    return w, extra_consumed


def _tokenize_prompts(comfy_dir: Path | None, prompts: list[str], vocab_size: int) -> list[torch.Tensor]:
    """Tokenize calibration prompts via ComfyUI's MiniMaxH3Tokenizer (or deterministic fallback)."""
    candidates = []
    if comfy_dir is not None:
        candidates.append(comfy_dir)
    if os.environ.get("COMFY_DIR"):
        candidates.append(Path(os.environ["COMFY_DIR"]))
    if FITQ_DIR.parent.name == "custom_nodes":
        candidates.append(FITQ_DIR.parent.parent)
    candidates.append(FITQ_DIR.parent / "ComfyUI")

    found_comfy = next((c for c in candidates if (c / "comfy").is_dir()), None)
    if found_comfy is not None:
        if str(found_comfy) not in sys.path:
            sys.path.insert(0, str(found_comfy))
        try:
            from comfy.text_encoders.minimax import MiniMaxH3Tokenizer
            tok = MiniMaxH3Tokenizer()
            seqs: list[torch.Tensor] = []
            for p in prompts:
                t_out = tok.tokenize_with_weights(p)
                key = next(iter(t_out))
                # Flatten chunks to a single token-id sequence
                ids = [int(tid) for chunk in t_out[key] for tid, _ in chunk if 0 <= int(tid) < vocab_size]
                if ids:
                    seqs.append(torch.tensor(ids, dtype=torch.long).unsqueeze(0))
            if seqs:
                logging.info("Tokenized %d prompts with ComfyUI MiniMaxH3Tokenizer (total %d tokens)",
                             len(seqs), sum(s.numel() for s in seqs))
                return seqs
        except Exception as exc:
            logging.warning("MiniMaxH3Tokenizer unavailable (%s); falling back to HuggingFace/synthetic tokens.", exc)

    # Fallback: try transformers Qwen2Tokenizer or deterministic common-token IDs
    gen = torch.Generator().manual_seed(20261212)
    logging.warning("Using synthetic token IDs for calibration (pass --comfy-dir for exact MiniMaxH3Tokenizer).")
    return [torch.randint(100, min(50000, vocab_size), (1, 128), generator=gen, dtype=torch.long) for _ in prompts]


def _eval_fitq_linear(x: torch.Tensor, qm: FitqQuantizedMatrix) -> torch.Tensor:
    return fitq_linear(
        x,
        qm.streams,
        qm.s_row,
        qm.code,
        qm.unit,
        qm.rot_in,
        qm.rot_out,
        qm.sign_in,
        qm.sign_out,
        out_dtype=x.dtype,
    )


@torch.no_grad()
def quantize_qwen3vl_fitq(
    source: Path,
    destination: Path,
    *,
    mode: str = "gptaq",
    preset: str = "compact",
    code_override: str | None = None,
    beam: int = 32,
    rot_cap: int = 1024,
    protect_edges: bool = True,
    alpha: float = 0.50,
    damp: float = 0.01,
    gptaq_damp: float = 0.05,
    max_rel_shift: float | None = 0.35,
    rtn_down_proj: bool = False,
    num_prompts: int = 32,
    comfy_dir: Path | None = None,
    dry_run: bool = False,
) -> dict:
    source, destination = Path(source), Path(destination)
    if not dry_run and source.resolve() == destination.resolve():
        raise ValueError("Source and destination must differ")
    if preset not in _PRESET_CODES:
        raise ValueError(f"Unknown preset {preset!r}; choose from {tuple(_PRESET_CODES)}")
    if code_override is not None and code_override not in CODE_SPECS:
        raise ValueError(f"Unknown code {code_override!r}")
    if mode not in ("gptaq", "rtn"):
        raise ValueError(f"Unknown mode {mode!r}")

    attn_code, mlp_code = (code_override, code_override) if code_override else _PRESET_CODES[preset]
    dev = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    if dev.type != "cuda":
        raise RuntimeError("FITQ encoding requires a CUDA GPU (SM86+)")

    t0 = time.perf_counter()
    with ExitStack() as stack:
        handle = stack.enter_context(safe_open(source, framework="pt", device="cpu"))
        all_keys = sorted(handle.keys())
        key_set = set(all_keys)
        metadata = dict(handle.metadata() or {})

        # Inspect layer count & geometry
        layer_indices = set()
        for k in all_keys:
            if k.startswith("model.layers."):
                rest = k[len("model.layers."):]
                idx_s = rest.split(".", 1)[0]
                if idx_s.isdigit():
                    layer_indices.add(int(idx_s))
        if not layer_indices:
            raise ValueError(f"No 'model.layers.*' tensors found in {source}")
        num_layers = max(layer_indices) + 1

        q_shape = tuple(handle.get_slice("model.layers.0.self_attn.q_proj.weight").get_shape())
        k_shape = tuple(handle.get_slice("model.layers.0.self_attn.k_proj.weight").get_shape())
        g_shape = tuple(handle.get_slice("model.layers.0.mlp.gate_proj.weight").get_shape())
        emb_shape = tuple(handle.get_slice("model.embed_tokens.weight").get_shape())

        hidden_size = int(q_shape[1])
        head_dim = int(handle.get_slice("model.layers.0.self_attn.q_norm.weight").get_shape()[0]) \
            if "model.layers.0.self_attn.q_norm.weight" in key_set else 128
        num_heads = int(q_shape[0]) // head_dim
        num_kv_heads = int(k_shape[0]) // head_dim
        intermediate_size = int(g_shape[0])
        vocab_size = int(emb_shape[0])

        logging.info(
            "Detected Qwen3-VL TE: %d layers, hidden=%d, heads=%d/%d (head_dim=%d), ffn=%d, vocab=%d",
            num_layers, hidden_size, num_heads, num_kv_heads, head_dim, intermediate_size, vocab_size,
        )

        # Partition keys per layer
        layer_keys: dict[int, list[str]] = {i: [] for i in range(num_layers)}
        non_layer_keys: list[str] = []
        for k in all_keys:
            if k.startswith("model.layers."):
                idx_s = k[len("model.layers."):].split(".", 1)[0]
                if idx_s.isdigit() and int(idx_s) in layer_keys:
                    layer_keys[int(idx_s)].append(k)
                    continue
            non_layer_keys.append(k)

        def _is_quantized_layer(layer_idx: int) -> bool:
            if protect_edges and num_layers >= 4 and layer_idx in (0, num_layers - 1):
                return False
            return True

        # Dry run summary
        q_layer_count = sum(7 for i in range(num_layers) if _is_quantized_layer(i))
        if dry_run:
            est_bits = 0.0
            for i in range(num_layers):
                q_en = _is_quantized_layer(i)
                for suffix, is_mlp in (
                    ("self_attn.q_proj.weight", False), ("self_attn.k_proj.weight", False),
                    ("self_attn.v_proj.weight", False), ("self_attn.o_proj.weight", False),
                    ("mlp.gate_proj.weight", True), ("mlp.up_proj.weight", True), ("mlp.down_proj.weight", True),
                ):
                    sh = handle.get_slice(f"model.layers.{i}.{suffix}").get_shape()
                    n_p = int(sh[0]) * int(sh[1])
                    if q_en:
                        c = CODE_SPECS[mlp_code if is_mlp else attn_code]
                        est_bits += n_p * c.bpw
                    else:
                        est_bits += n_p * 16.0
            non_lin_bytes = sum(
                int(math.prod(handle.get_slice(k).get_shape())) * 2
                for k in non_layer_keys
                if not k.endswith(".comfy_quant") and not k.endswith(".weight_scale")
            )
            est_gib = (est_bits / 8.0 + non_lin_bytes) / (1024 ** 3)
            print(
                f"DRY-RUN Qwen3-VL TE ({num_layers} layers, mode={mode}, preset={preset} "
                f"[attn={attn_code}/mlp={mlp_code}], protect_edges={protect_edges}): "
                f"{q_layer_count} quantized linears, est size ~{est_gib:.2f} GiB"
            )
            return {"dry_run": True, "quantized_layers": q_layer_count, "est_gib": round(est_gib, 2)}

        destination.parent.mkdir(parents=True, exist_ok=True)
        tmp_dir = Path(tempfile.mkdtemp(dir=destination.parent, prefix=".qwen3vl-fitq-"))
        payload = (tmp_dir / "payload").open("w+b")
        writer = _StreamWriter(payload)

        meta = dict(metadata)
        meta.pop("_quantization_metadata", None)
        meta.update({
            "quantizer": f"comfyui-fitq-qwen3vl-{mode}",
            "format": "fitq",
            "preset": preset,
            "gptaq_alpha": str(alpha) if mode == "gptaq" else "0.0",
        })

        low_vram_gpu = torch.cuda.get_device_properties(dev).total_memory < (12 << 30)
        high_vram_gpu = torch.cuda.get_device_properties(dev).total_memory >= (20 << 30)

        def _maybe_free_vram() -> None:
            if low_vram_gpu or torch.cuda.mem_get_info(dev)[0] < (6 << 30):
                torch.cuda.empty_cache()

        def _write_passthrough(k: str) -> None:
            t = handle.get_tensor(k)
            if t.dtype in _FLOAT_DTYPES:
                writer.write(k, t if t.dtype == torch.float32 else t.to(torch.bfloat16))
            else:
                raw_dtype = handle.get_slice(k).get_dtype()
                writer.write(k, t, dtype=raw_dtype)

        def _encode_and_write(
            weight_key: str,
            w_cpu: torch.Tensor,
            code_name: str,
            h_mat: torch.Tensor | None,
            c_mat: torch.Tensor | None,
        ) -> tuple[FitqQuantizedMatrix, float]:
            layer_name = weight_key.removesuffix(".weight")
            _, k_in = w_cpu.shape
            qm = quantize_matrix(
                w_cpu,
                code_name,
                H=h_mat,
                C=c_mat,
                damp=damp,
                gptaq_alpha=alpha if (h_mat is not None and c_mat is not None) else 0.0,
                gptaq_damp=gptaq_damp,
                gptaq_max_rel_shift=max_rel_shift,
                rot_in=min(k_in & -k_in, rot_cap),
                rot_out=1,
                beam=beam,
            )
            writer.write(weight_key, qm.streams)
            writer.write(f"{layer_name}.weight_scale", qm.s_row)
            if qm.sign_in is not None:
                writer.write(f"{layer_name}.weight_sign_in", qm.sign_in.view(torch.int32))
            if qm.sign_out is not None:
                writer.write(f"{layer_name}.weight_sign_out", qm.sign_out.view(torch.int32))
            writer.write(f"{layer_name}.comfy_quant", _json_tensor({
                "format": "fitq",
                "code": qm.code,
                "unit": qm.unit,
                "rot_in": qm.rot_in,
                "rot_out": qm.rot_out,
            }))
            return qm, float(qm.sqnr_db)

        quantized_layers = 0
        sqnr_values: list[float] = []
        last_drift: float | None = None

        try:
            # 1. Copy all non-layer tensors (embed_tokens, visual.*, etc.)
            for k in non_layer_keys:
                _write_passthrough(k)

            # 2. If GPTAQ mode, build initial token embeddings for all calibration prompts
            xs_fp: list[torch.Tensor] = []
            xs_q: list[torch.Tensor] = []
            rope_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            traj_dev = dev if high_vram_gpu else torch.device("cpu")

            if mode == "gptaq":
                prompts = CALIB_PROMPTS[: max(1, min(num_prompts, len(CALIB_PROMPTS)))]
                token_seqs = _tokenize_prompts(comfy_dir, prompts, vocab_size)
                embed_w = handle.get_tensor("model.embed_tokens.weight").to(dtype=torch.bfloat16)
                for ids in token_seqs:
                    h0 = F.embedding(ids, embed_w).to(device=traj_dev, dtype=torch.bfloat16)
                    xs_fp.append(h0)
                    xs_q.append(h0.clone())
                    seq_l = int(ids.shape[1])
                    if seq_l not in rope_cache:
                        rope_cache[seq_l] = _rope_cos_sin(seq_l, head_dim, 5000000.0, dev)
                del embed_w
                logging.info(
                    "Prepared %d calibration prompt trajectories (%d total tokens) on %s",
                    len(xs_fp), sum(x.shape[1] for x in xs_fp), traj_dev,
                )

            def _load_layer_weights(i: int) -> tuple[dict[str, torch.Tensor], set[str]]:
                lp = f"model.layers.{i}."
                projs = (
                    lp + "self_attn.q_proj.weight",
                    lp + "self_attn.k_proj.weight",
                    lp + "self_attn.v_proj.weight",
                    lp + "self_attn.o_proj.weight",
                    lp + "mlp.gate_proj.weight",
                    lp + "mlp.up_proj.weight",
                    lp + "mlp.down_proj.weight",
                )
                out_w: dict[str, torch.Tensor] = {}
                consumed_extra: set[str] = set()
                for pk in projs:
                    if pk in key_set:
                        w, extra = _dequantize_source_weight(handle, key_set, pk, dev)
                        out_w[pk] = w
                        consumed_extra.update(extra)
                return out_w, consumed_extra

            prefetch = stack.enter_context(ThreadPoolExecutor(max_workers=1))
            # Only prefetch on CPU-dequant or BF16 to avoid racing CUDA stream across threads
            can_prefetch = not any(k.endswith(".comfy_quant") for k in layer_keys[0])
            next_fut = prefetch.submit(_load_layer_weights, 0) if can_prefetch else None

            for i in range(num_layers):
                tb0 = time.perf_counter()
                lp = f"model.layers.{i}."
                if next_fut is not None:
                    l_weights, consumed_extra = next_fut.result()
                    next_fut = prefetch.submit(_load_layer_weights, i + 1) if (i + 1 < num_layers) else None
                else:
                    l_weights, consumed_extra = _load_layer_weights(i)

                q_k = lp + "self_attn.q_proj.weight"
                k_k = lp + "self_attn.k_proj.weight"
                v_k = lp + "self_attn.v_proj.weight"
                o_k = lp + "self_attn.o_proj.weight"
                gate_k = lp + "mlp.gate_proj.weight"
                up_k = lp + "mlp.up_proj.weight"
                down_k = lp + "mlp.down_proj.weight"
                quant_this_layer = _is_quantized_layer(i)

                # Write non-linear tensors (norms, biases) and all tensors of edge-protected layers
                for lk in layer_keys[i]:
                    if lk in consumed_extra:
                        continue
                    if lk in l_weights:
                        if not quant_this_layer:
                            writer.write(lk, l_weights[lk].to(torch.bfloat16))
                    else:
                        _write_passthrough(lk)

                if mode == "rtn":
                    if quant_this_layer:
                        for wk, c_name in (
                            (q_k, attn_code), (k_k, attn_code), (v_k, attn_code), (o_k, attn_code),
                            (gate_k, mlp_code), (up_k, mlp_code), (down_k, mlp_code),
                        ):
                            _, sqnr = _encode_and_write(wk, l_weights[wk], c_name, None, None)
                            quantized_layers += 1
                            sqnr_values.append(sqnr)
                        logging.info(
                            "Layer %02d/%02d RTN done in %.1fs | mean layer SQNR=%.2f dB",
                            i, num_layers - 1, time.perf_counter() - tb0,
                            sum(sqnr_values[-7:]) / 7.0,
                        )
                    else:
                        logging.info("Layer %02d/%02d kept BF16 (edge protection) in %.1fs",
                                     i, num_layers - 1, time.perf_counter() - tb0)
                    del l_weights
                    _maybe_free_vram()
                    continue

                # --- GPTAQ Sequential Propagation ---
                in_norm_w = handle.get_tensor(lp + "input_layernorm.weight").to(device=dev, dtype=torch.bfloat16)
                post_norm_w = handle.get_tensor(lp + "post_attention_layernorm.weight").to(device=dev, dtype=torch.bfloat16)
                q_norm_w = (
                    handle.get_tensor(lp + "self_attn.q_norm.weight").to(device=dev, dtype=torch.bfloat16)
                    if (lp + "self_attn.q_norm.weight") in key_set else None
                )
                k_norm_w = (
                    handle.get_tensor(lp + "self_attn.k_norm.weight").to(device=dev, dtype=torch.bfloat16)
                    if (lp + "self_attn.k_norm.weight") in key_set else None
                )

                qw_fp = l_weights[q_k].to(device=dev, dtype=torch.bfloat16)
                kw_fp = l_weights[k_k].to(device=dev, dtype=torch.bfloat16)
                vw_fp = l_weights[v_k].to(device=dev, dtype=torch.bfloat16)
                ow_fp = l_weights[o_k].to(device=dev, dtype=torch.bfloat16)
                gw_fp = l_weights[gate_k].to(device=dev, dtype=torch.bfloat16)
                uw_fp = l_weights[up_k].to(device=dev, dtype=torch.bfloat16)
                dw_fp = l_weights[down_k].to(device=dev, dtype=torch.bfloat16)

                if not quant_this_layer:
                    new_fp, new_q = [], []
                    for idx in range(len(xs_fp)):
                        xf = xs_fp[idx].to(device=dev, dtype=torch.bfloat16)
                        cos, sin = rope_cache[int(xf.shape[1])]
                        h1f = _rms_norm(xf, in_norm_w)
                        acf = _attention_core(
                            F.linear(h1f, qw_fp), F.linear(h1f, kw_fp), F.linear(h1f, vw_fp),
                            q_norm_w, k_norm_w, cos, sin,
                            num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim,
                        )
                        xmf = xf + F.linear(acf, ow_fp)
                        h2f = _rms_norm(xmf, post_norm_w)
                        yf = xmf + F.linear(F.silu(F.linear(h2f, gw_fp)) * F.linear(h2f, uw_fp), dw_fp)
                        new_fp.append(yf.to(traj_dev))
                        if torch.equal(xs_fp[idx], xs_q[idx]):
                            new_q.append(new_fp[-1].clone())
                        else:
                            xq = xs_q[idx].to(device=dev, dtype=torch.bfloat16)
                            h1q = _rms_norm(xq, in_norm_w)
                            acq = _attention_core(
                                F.linear(h1q, qw_fp), F.linear(h1q, kw_fp), F.linear(h1q, vw_fp),
                                q_norm_w, k_norm_w, cos, sin,
                                num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim,
                            )
                            xmq = xq + F.linear(acq, ow_fp)
                            h2q = _rms_norm(xmq, post_norm_w)
                            yq = xmq + F.linear(F.silu(F.linear(h2q, gw_fp)) * F.linear(h2q, uw_fp), dw_fp)
                            new_q.append(yq.to(traj_dev))
                    xs_fp, xs_q = new_fp, new_q
                    logging.info("Layer %02d/%02d kept BF16 (edge protection) in %.1fs",
                                 i, num_layers - 1, time.perf_counter() - tb0)
                    del l_weights, qw_fp, kw_fp, vw_fp, ow_fp, gw_fp, uw_fp, dw_fp, in_norm_w, post_norm_w
                    _maybe_free_vram()
                    continue

                def _to_dev_qm(qm_cpu: FitqQuantizedMatrix) -> FitqQuantizedMatrix:
                    return FitqQuantizedMatrix(
                        streams=qm_cpu.streams.to(dev),
                        s_row=qm_cpu.s_row.to(dev),
                        sign_in=None if qm_cpu.sign_in is None else qm_cpu.sign_in.to(dev),
                        sign_out=None if qm_cpu.sign_out is None else qm_cpu.sign_out.to(dev),
                        code=qm_cpu.code, unit=qm_cpu.unit,
                        rot_in=qm_cpu.rot_in, rot_out=qm_cpu.rot_out,
                        sqnr_db=qm_cpu.sqnr_db, rel_err=qm_cpu.rel_err,
                    )

                # Stage 1: input_layernorm -> shared (H_qkv, C_qkv) for q/k/v_proj
                h1_fps, h1_qs = [], []
                H_qkv, C_qkv = _alloc_hc(hidden_size, dev)
                for idx in range(len(xs_fp)):
                    h1f = _rms_norm(xs_fp[idx].to(device=dev, dtype=torch.bfloat16), in_norm_w)
                    h1q = _rms_norm(xs_q[idx].to(device=dev, dtype=torch.bfloat16), in_norm_w)
                    H_qkv, C_qkv = _accum_hc(H_qkv, C_qkv, h1f, h1q)
                    h1_fps.append(h1f.to(traj_dev))
                    h1_qs.append(h1q.to(traj_dev))

                qm_q, sq_q = _encode_and_write(q_k, l_weights[q_k], attn_code, H_qkv, C_qkv)
                qm_k, sq_k = _encode_and_write(k_k, l_weights[k_k], attn_code, H_qkv, C_qkv)
                qm_v, sq_v = _encode_and_write(v_k, l_weights[v_k], attn_code, H_qkv, C_qkv)
                quantized_layers += 3
                sqnr_values.extend((sq_q, sq_k, sq_v))
                del H_qkv, C_qkv
                q_dev, k_dev, v_dev = _to_dev_qm(qm_q), _to_dev_qm(qm_k), _to_dev_qm(qm_v)
                del qm_q, qm_k, qm_v

                # Stage 2: GQA attention core -> o_proj
                ac_fps, ac_qs = [], []
                H_o, C_o = _alloc_hc(num_heads * head_dim, dev)
                for idx in range(len(xs_fp)):
                    h1f = h1_fps[idx].to(device=dev, dtype=torch.bfloat16)
                    h1q = h1_qs[idx].to(device=dev, dtype=torch.bfloat16)
                    cos, sin = rope_cache[int(h1f.shape[1])]
                    acf = _attention_core(
                        F.linear(h1f, qw_fp), F.linear(h1f, kw_fp), F.linear(h1f, vw_fp),
                        q_norm_w, k_norm_w, cos, sin,
                        num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim,
                    )
                    acq = _attention_core(
                        _eval_fitq_linear(h1q, q_dev), _eval_fitq_linear(h1q, k_dev), _eval_fitq_linear(h1q, v_dev),
                        q_norm_w, k_norm_w, cos, sin,
                        num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim,
                    )
                    H_o, C_o = _accum_hc(H_o, C_o, acf, acq)
                    ac_fps.append(acf.to(traj_dev))
                    ac_qs.append(acq.to(traj_dev))
                del h1_fps, h1_qs, q_dev, k_dev, v_dev

                qm_o, sq_o = _encode_and_write(o_k, l_weights[o_k], attn_code, H_o, C_o)
                quantized_layers += 1
                sqnr_values.append(sq_o)
                del H_o, C_o
                o_dev = _to_dev_qm(qm_o)
                del qm_o

                # Stage 3: Residual 1 + post_attention_layernorm -> shared (H_mlp, C_mlp) for gate/up_proj
                xm_fps, xm_qs = [], []
                h2_fps, h2_qs = [], []
                H_mlp, C_mlp = _alloc_hc(hidden_size, dev)
                for idx in range(len(xs_fp)):
                    xf = xs_fp[idx].to(device=dev, dtype=torch.bfloat16)
                    xq = xs_q[idx].to(device=dev, dtype=torch.bfloat16)
                    acf = ac_fps[idx].to(device=dev, dtype=torch.bfloat16)
                    acq = ac_qs[idx].to(device=dev, dtype=torch.bfloat16)
                    xmf = xf + F.linear(acf, ow_fp)
                    xmq = xq + _eval_fitq_linear(acq, o_dev)
                    h2f = _rms_norm(xmf, post_norm_w)
                    h2q = _rms_norm(xmq, post_norm_w)
                    H_mlp, C_mlp = _accum_hc(H_mlp, C_mlp, h2f, h2q)
                    xm_fps.append(xmf.to(traj_dev))
                    xm_qs.append(xmq.to(traj_dev))
                    h2_fps.append(h2f.to(traj_dev))
                    h2_qs.append(h2q.to(traj_dev))
                del ac_fps, ac_qs, o_dev

                qm_g, sq_g = _encode_and_write(gate_k, l_weights[gate_k], mlp_code, H_mlp, C_mlp)
                qm_u, sq_u = _encode_and_write(up_k, l_weights[up_k], mlp_code, H_mlp, C_mlp)
                quantized_layers += 2
                sqnr_values.extend((sq_g, sq_u))
                del H_mlp, C_mlp
                g_dev, u_dev = _to_dev_qm(qm_g), _to_dev_qm(qm_u)
                del qm_g, qm_u

                # Stage 4: SwiGLU -> down_proj (K=25600; optional --rtn-down-proj on tight VRAM/RAM)
                act_fps, act_qs = [], []
                H_dn = C_dn = None
                if not rtn_down_proj:
                    H_dn, C_dn = _alloc_hc(intermediate_size, dev)
                for idx in range(len(xs_fp)):
                    h2f = h2_fps[idx].to(device=dev, dtype=torch.bfloat16)
                    h2q = h2_qs[idx].to(device=dev, dtype=torch.bfloat16)
                    actf = F.silu(F.linear(h2f, gw_fp)) * F.linear(h2f, uw_fp)
                    actq = F.silu(_eval_fitq_linear(h2q, g_dev)) * _eval_fitq_linear(h2q, u_dev)
                    if H_dn is not None:
                        H_dn, C_dn = _accum_hc(H_dn, C_dn, actf, actq)
                    act_fps.append(actf.to(traj_dev))
                    act_qs.append(actq.to(traj_dev))
                del h2_fps, h2_qs, g_dev, u_dev

                qm_d, sq_d = _encode_and_write(down_k, l_weights[down_k], mlp_code, H_dn, C_dn)
                quantized_layers += 1
                sqnr_values.append(sq_d)
                del H_dn, C_dn
                d_dev = _to_dev_qm(qm_d)
                del qm_d

                # Propagate hidden states to next layer
                new_fp, new_q, drifts = [], [], []
                for idx in range(len(xs_fp)):
                    xmf = xm_fps[idx].to(device=dev, dtype=torch.bfloat16)
                    xmq = xm_qs[idx].to(device=dev, dtype=torch.bfloat16)
                    af = act_fps[idx].to(device=dev, dtype=torch.bfloat16)
                    aq = act_qs[idx].to(device=dev, dtype=torch.bfloat16)
                    yf = xmf + F.linear(af, dw_fp)
                    yq = xmq + _eval_fitq_linear(aq, d_dev)
                    drifts.append(float((yf.float() - yq.float()).norm() / yf.float().norm().clamp_min(1e-12)))
                    new_fp.append(yf.to(traj_dev))
                    new_q.append(yq.to(traj_dev))
                xs_fp, xs_q = new_fp, new_q
                last_drift = sum(drifts) / max(1, len(drifts))
                logging.info(
                    "Layer %02d/%02d done in %.1fs | drift=%.4f | SQNR q=%.1f k=%.1f v=%.1f o=%.1f g=%.1f u=%.1f d=%.1f dB",
                    i, num_layers - 1, time.perf_counter() - tb0, last_drift,
                    sq_q, sq_k, sq_v, sq_o, sq_g, sq_u, sq_d,
                )
                del xm_fps, xm_qs, act_fps, act_qs, d_dev, l_weights
                del qw_fp, kw_fp, vw_fp, ow_fp, gw_fp, uw_fp, dw_fp, in_norm_w, post_norm_w
                if low_vram_gpu:
                    gc.collect()
                _maybe_free_vram()

            out_tmp = tmp_dir / "checkpoint.safetensors"
            writer.finish(out_tmp, meta)
            payload.close()
            os.replace(out_tmp, destination)
            total_bytes = destination.stat().st_size
            shutil.rmtree(tmp_dir, ignore_errors=True)
        except Exception:
            payload.close()
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise

    elapsed = time.perf_counter() - t0
    mean_sqnr = sum(sqnr_values) / max(1, len(sqnr_values))
    logging.info(
        "DONE Qwen3-VL 32B FITQ (%s %s): %d quantized layers | mean SQNR=%.2f dB -> %s (%.2f GiB, %.1fs)",
        mode, preset, quantized_layers, mean_sqnr, destination, total_bytes / (1024 ** 3), elapsed,
    )
    return {
        "mode": mode,
        "preset": preset,
        "attn_code": attn_code,
        "mlp_code": mlp_code,
        "beam": beam,
        "quantized_layers": quantized_layers,
        "mean_sqnr_db": round(mean_sqnr, 3),
        "final_drift": None if last_drift is None else round(last_drift, 5),
        "file_gib": round(total_bytes / (1024 ** 3), 3),
        "elapsed_s": round(elapsed, 1),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser(description="Quantize MiniMax-H3 Qwen3-VL 32B text encoder to FITQ.")
    ap.add_argument("--source", type=Path, required=True, help="Source qwen3vl_32b bf16 or int8_convrot .safetensors")
    ap.add_argument("--out", type=Path, required=True, help="Output FITQ .safetensors path")
    ap.add_argument("--mode", choices=["gptaq", "rtn"], default="gptaq")
    ap.add_argument("--preset", choices=list(_PRESET_CODES), default="compact")
    ap.add_argument("--code", default=None, help="Override single FITQ code for all quantized layers")
    ap.add_argument("--beam", type=int, default=32)
    ap.add_argument("--rot-cap", type=int, default=1024)
    ap.add_argument("--no-protect-edges", action="store_true", help="Also quantize layers.0 and layers.49")
    ap.add_argument("--alpha", type=float, default=0.50)
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--gptaq-damp", type=float, default=0.05)
    ap.add_argument("--max-rel-shift", type=float, default=0.35)
    ap.add_argument("--rtn-down-proj", action="store_true",
                    help="Skip 25600x25600 Hessian for mlp.down_proj in GPTAQ mode (saves VRAM/time on <=16 GB GPUs)")
    ap.add_argument("--prompts", type=int, default=32, help="Number of calibration prompts (1..32)")
    ap.add_argument("--comfy-dir", type=Path, default=None)
    ap.add_argument("--stats-json", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    res = quantize_qwen3vl_fitq(
        args.source,
        args.out,
        mode=args.mode,
        preset=args.preset,
        code_override=args.code,
        beam=args.beam,
        rot_cap=args.rot_cap,
        protect_edges=not args.no_protect_edges,
        alpha=args.alpha,
        damp=args.damp,
        gptaq_damp=args.gptaq_damp,
        max_rel_shift=args.max_rel_shift if args.max_rel_shift > 0 else None,
        rtn_down_proj=args.rtn_down_proj,
        num_prompts=args.prompts,
        comfy_dir=args.comfy_dir,
        dry_run=args.dry_run,
    )
    if args.stats_json is not None and not args.dry_run:
        args.stats_json.parent.mkdir(parents=True, exist_ok=True)
        args.stats_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
