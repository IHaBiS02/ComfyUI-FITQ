# Quantization & Presets Guide

> Korean version: [QUANTIZATION-ko.md](QUANTIZATION-ko.md)

`ComfyUI-FITQ` includes an end-to-end offline quantization toolchain supporting both **FITQ 1.0** (3–6 bit tail-biting trellis quantization with **Block LDLQ**) and **INT8-ConvRot + Regular-Hadamard LDLQ**.

---

## 1. One-Command Quick Start (`scripts/quantize_model.py`)

`scripts/quantize_model.py` automatically detects the DiT architecture, collects RAM-safe activation Hessians (`X^T X`) for LDLQ, and streams one layer at a time to write a ComfyUI-ready `.safetensors` checkpoint.

```bash
# Anima BF16 -> FITQ balanced + automatic LDLQ
python scripts/quantize_model.py \
    ../ComfyUI/models/diffusion_models/anima-aesthetic-v1.1.safetensors \
    models_out/anima-fitq-balanced-ldlq.safetensors

# MOSS-Image BF16 -> FITQ quality (t6 Attn / t5 MLP) + LDLQ (reusing Hessians)
python scripts/quantize_model.py \
    ../ComfyUI/models/diffusion_models/moss_image_sft_bf16.safetensors \
    models_out/moss-fitq-quality-ldlq.safetensors \
    --preset quality --hessians models_out/moss_sft_hessians

# Krea-2 BF16 -> FITQ compact + LDLQ (using INT8 checkpoint for low-RAM calibration)
python scripts/quantize_model.py \
    ../ComfyUI/models/diffusion_models/krea2_turbo_bf16.safetensors \
    models_out/krea2-fitq-compact-ldlq.safetensors \
    --preset compact --calib-model ../ComfyUI/models/diffusion_models/krea2_turbo_int8_convrot.safetensors

# MiniMax-H3 / MiniMax-H3-Image (33B; single .safetensors or sharded HF directory)
python scripts/quantize_model.py \
    /path/to/minimax_h3_image_bf16.safetensors \
    models_out/minimax-h3-image-fitq-compact-ldlq.safetensors \
    --preset compact --clip /path/to/qwen3vl_32b_text_encoder.safetensors

# Any DiT BF16 -> INT8-ConvRot + Regular-Hadamard LDLQ (native ComfyUI format)
python scripts/quantize_model.py \
    ../ComfyUI/models/diffusion_models/anima-aesthetic-v1.1.safetensors \
    models_out/anima-int8convrot-ldlq.safetensors \
    --format int8_convrot

# Fast RTN quantization without Hessian calibration
python scripts/quantize_model.py \
    /path/to/any_dit_bf16.safetensors \
    models_out/any_dit-fitq-balanced-rtn.safetensors \
    --preset balanced --no-ldlq
```

---

## 2. Presets & Bit Allocation

All scripts (`quantize_model.py`, `quantize_dit.py`, `quantize_minimax_h3.py`) share the same preset definitions from [fitq_comfy/quantizer/dit_profiles.py](../fitq_comfy/quantizer/dit_profiles.py).

| Preset | Attention Code | MLP / FFN Code | Effective bpw (quantized layers) | Recommended Use |
|---|---|---|---|---|
| **`quality`** | `t6` (6.0 bit) | `t5` (5.0 bit) | ~5.3 bpw | Maximum fidelity, strong CFG / SnapRef composition matching |
| **`balanced`** *(default)* | `t5` (5.0 bit; Krea-2: `t4`) | `t4` (4.0 bit) | ~4.3–4.5 bpw | Best quality-to-size trade-off for 2B–12B DiTs |
| **`compact`** | `t4` (4.0 bit) | `t3p5` (3.5 bit) | ~3.65 bpw | Large 12B–33B DiTs (Krea-2, MiniMax-H3) on 4–12 GB GPUs |
| **`ultra`** | `t3p5` (3.5 bit) | `t2p5` (2.5 bit) | ~2.8 bpw | Ultra-low VRAM/RAM footprint (4× faster encoding than `t3`) |
| **`extreme`** | `t3p5` (3.5 bit) | `t2` (2.0 bit) | ~2.45 bpw | Extreme compression / 2-bit MLP experiment (16× faster encoding than `t3`) |

### Estimated Checkpoint Sizes

| Model (BF16 Size) | `quality` (~5.3 bpw) | `balanced` (~4.35 bpw) | `compact` (~3.65 bpw) | `ultra` (~3.15 bpw) | `int8_convrot` (8 bpw) |
|---|---:|---:|---:|---:|---:|
| **Anima** (3.90 GiB) | ~1.8 GiB | **1.53 GiB** | ~1.3 GiB | ~1.1 GiB | **2.26 GiB** |
| **MOSS-Image** (9.47 GiB) | ~3.6 GiB | **3.01 GiB** | ~2.6 GiB | ~2.3 GiB | **5.04 GiB** |
| **Krea-2** (24.48 GiB) | ~8.2 GiB | ~6.4 GiB | **~5.9 GiB** | ~5.2 GiB | **12.57 GiB** |
| **MiniMax-H3 / H3-Image** (66 GiB) | ~22.5 GiB | ~18.5 GiB | ~16.0 GiB | ~14.0 GiB | ~34.0 GiB |

### Single-Code Override & Encoder Quality

- **Single code for all quantized layers**: pass `--code <name>` (`t2`, `t2p5`, `t3`, `t3p5`, `t4`, `t5`, `t6`) instead of `--preset`.
- **Viterbi beam width (`--beam`)**: default `32` (fast, near-optimal SQNR); `64` gives ~+0.1–0.2 dB extra SQNR at ~2× encode time.
- **Input Hadamard rotation (`--rot-in-max`)**: default `1024`. Automatically clamps to the largest power-of-two factor of `K` up to `rot_in_max` (e.g. `256` for `K=5376`, `1024` for `K=8192`).

---

## 3. Supported Architectures & Protected Layers

| Architecture | Auto-Detection Signature | Auto LDLQ Calibration | Main Quantized Blocks |
|---|---|---|---|
| **`anima`** | `llm_adapter.blocks.0.cross_attn.q_proj.weight` | Yes (`qwen_3_06b_base`) | `blocks.0..27` (`self_attn`, `cross_attn`, `mlp`) |
| **`moss`** | `shared_block_modulation.weight` + `layers.0.proj.ffn_up_gate.weight` | Yes (`qwen3.5_9b`) | `layers.0..41` (`qkv`, `o`, `ffn_up_gate`, `ffn_down`) |
| **`krea2`** | `txtfusion.projector.weight` | Yes (`qwen3vl_4b`) | `blocks.0..27` (`attn.*`, `mlp.*`) |
| **`minimax_h3`** | `video_patch_proj.weight` + `condition_proj.weight` + `audio_patch_proj.weight` | Yes (`CLIPType.MINIMAX`, `--clip`) | `blocks.0..49` (`qkv_proj`, `out_proj`, `to_gate_compress`, `fc1`, `fc2`) |
| **`minimax_h3_image`** | `video_patch_proj.weight` + `condition_proj.weight` (no `audio_patch_proj`) | Yes (`CLIPType.MINIMAX`, `--clip`) | `blocks.0..49` (`qkv_proj`, `out_proj`, `to_gate_compress`, `fc1`, `fc2`) |
| **`generic`** | Fallback for any standard DiT | Manual `--hessians` or `--no-ldlq` | `blocks`, `layers`, `transformer_blocks`, `double_blocks`, `single_blocks`, `joint_blocks` |

### Why Certain Layers Keep Original Precision

1. **FP32 Islands (kept verbatim as `F32`, never downcast to BF16)**:
   - Patch embedders (`video_patch_proj`, `audio_patch_proj`), final output heads (`final_layer.video_out`, `final_layer.audio_out`, especially MiniMax-H3 PDD residual heads), RoPE frequencies (`rope.inv_freq`), and timestep/curve tables (`time_embedder`, `adaln_t_table`, curve-mode `adaln_proj`).
   - BF16's 7-bit mantissa (`eps ≈ 0.0078`) degrades phase accuracy on long sequences and causes pixel/audio artifacts at VAE boundaries, while these layers account for `< 1%` of total parameters.
2. **Unquantized Control & Text-Refiner Layers (kept as `BF16`)**:
   - Text alignment refiners (`token_refiner`, `llm_adapter`, `condition_proj`, `txtfusion`) run once per prompt and steer all downstream DiT blocks.
   - Modulation / gating projections (`adaln_proj`, `adaln_modulation`, `shared_block_modulation`) and normalization layers (`norm*`, `q_norm`, `k_norm`) amplify quantization error across every activation in a block.
   - Alignment constraints: only 2D Linear weights with `N % 16 == 0` and `K % 32 == 0` (FITQ) or `K % 256 == 0` (INT8-ConvRot) are quantized. Conv2d/3d and 3D MoE tensors are automatically preserved.

---

## 4. Hessian Calibration & LDLQ (`scripts/calibrate_dit.py`)

Block LDLQ (for FITQ) and Regular-Hadamard LDLQ (for INT8-ConvRot) use per-layer activation covariance matrices `H = X^T X` to propagate quantization error into unquantized columns in the rotated basis.

```bash
# Collect RAM-safe per-layer Hessians into a HessianDir
python scripts/calibrate_dit.py \
    --arch moss \
    --model ../ComfyUI/models/diffusion_models/moss_image_sft_int8_convrot.safetensors \
    --out models_out/moss_sft_hessians \
    --steps 4 --prompts 2

# MiniMax-H3-Image calibration with explicit text encoder
python scripts/calibrate_dit.py \
    --arch minimax_h3_image \
    --model /path/to/minimax_h3_image_bf16.safetensors \
    --clip /path/to/qwen3vl_32b_text_encoder.safetensors \
    --out models_out/minimax_h3_image_hessians \
    --steps 4 --prompts 2 --blocks-per-pass 1
```

- **Low-RAM safety**: `calibrate_dit.py` splits blocks into multi-pass chunks (`--blocks-per-pass`), skips redundant projections that share an identical input (`k_proj`/`v_proj` reuse `q_proj`, `wk`/`wv`/`gate` reuse `wq`, `mlp.up` reuses `mlp.gate`), and writes one `.pt` file per layer with atomic `manifest.json` updates.
- **GPU-accelerated accumulation**: `collect_hessians` automatically accumulates `X^T X` on GPU whenever `4 * K^2 + 256 MiB` fits in free VRAM, falling back to CPU on low-VRAM GPUs.
- **Custom / `generic` architectures**: wrap your forward pass with `fitq_comfy.quantizer.calibrate.collect_hessians(model)` + `save_hessian_dir(hessians, out_dir)` and pass `--hessians <out_dir>` to `quantize_model.py`.

---

## 5. Individual Scripts & Cloud (Vast.ai) Pipeline

| Script | Purpose |
|---|---|
| [scripts/quantize_model.py](../scripts/quantize_model.py) | Unified one-command CLI (calibration + FITQ or INT8-ConvRot; single file or sharded dir) |
| [scripts/calibrate_dit.py](../scripts/calibrate_dit.py) | Standalone RAM-safe Hessian (`X^T X`) collector |
| [scripts/quantize_dit.py](../scripts/quantize_dit.py) | Standalone single-file FITQ 1.0 streaming converter |
| [scripts/quantize_int8_convrot_ldlq.py](../scripts/quantize_int8_convrot_ldlq.py) | Standalone single-file INT8-ConvRot (group=256) + LDLQ converter |
| [scripts/quantize_minimax_h3.py](../scripts/quantize_minimax_h3.py) | Sharded HF directory & single-file streaming quantizer for 33B MiniMax-H3 / H3-Image (supports `--dry-run` & `--sharded`) |
| [scripts/vastai_minimax_h3.sh](../scripts/vastai_minimax_h3.sh) | Turnkey Vast.ai cloud GPU script for downloading & quantizing MiniMax-H3 / H3-Image |

### Cloud Example (Vast.ai for MiniMax-H3 / H3-Image)

```bash
# Dry-run layer audit & exact size estimate (no GPU encoding)
python scripts/quantize_minimax_h3.py \
    /workspace/MiniMax-H3-Image /workspace/out.safetensors \
    --preset quality --dry-run

# Turnkey Vast.ai run (h3-image or h3-video; fitq or int8_convrot; quality/balanced/compact/ultra)
MODEL=h3-image FORMAT=fitq PRESET=compact BEAM=32 bash scripts/vastai_minimax_h3.sh
MODEL=h3-video FORMAT=fitq PRESET=quality BEAM=64 bash scripts/vastai_minimax_h3.sh
```

---

## 6. Key CLI Flags (`scripts/quantize_model.py`)

| Flag | Default | Description |
|---|---|---|
| `--format` | `fitq` | Target format: `fitq` or `int8_convrot` |
| `--preset` | `balanced` | FITQ preset: `quality`, `balanced`, `compact`, `ultra` |
| `--code` | *(none)* | Force a single FITQ code (`t2`..`t6`) on all quantized layers |
| `--beam` | `32` | FITQ Viterbi trellis beam width (`1..128`; `32` fast, `64` best) |
| `--rot-in-max` | `1024` | Max input Hadamard block size |
| `--rot-out` | `1` | Output Hadamard block size (power of 2 up to 128) |
| `--hessians` | *(auto)* | Hessian directory to create or reuse for LDLQ |
| `--no-ldlq` | `False` | Skip Hessian calibration and run RTN quantization |
| `--clip` | *(auto)* | Explicit text encoder `.safetensors` path for calibration |
| `--calib-model` | *(source)* | Lighter checkpoint (e.g. INT8) used only during calibration |
| `--calib-steps` / `--calib-prompts` | `4` / `2` | Denoising steps and prompt count per calibration pass |
| `--blocks-per-pass` | `0` *(auto)* | Max transformer blocks accumulated per calibration pass |
| `--protect-anima-edges` | `False` | Keep Anima first/last blocks and early MLPs in BF16 (`int8_convrot` mode) |
| `--sharded` | `False` | Output HuggingFace sharded safetensors directory instead of single file |
