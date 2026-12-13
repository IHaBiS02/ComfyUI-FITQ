# ComfyUI-FITQ

English | [한국어](README-ko.md)

Standalone ComfyUI custom node, SM80/SM86+ CUDA inference kernels, GPU tail-biting trellis encoder, and Block LDLQ offline quantizer implementing the **FITQ 1.0** (Fewest-Instruction Trellis Quantization) format for Diffusion Transformers (DiTs) — with full **SnapRef** & LoRA compatibility and zero edits to ComfyUI core.

## Highlights

- **Normative FITQ 1.0 Codec (`t2`, `t2p5`, `t3`, `t3p5`, `t4`, `t5`, `t6`)**: 100% conformant against all 19 published FITQ 1.0 section 6.8 test vectors.
- **Zero-`nvcc` SM86 CUDA Runtime**: Compiles `.cu` kernels via PyTorch's bundled `libnvrtc` + Triton's `ptxas` (Linux with `g++` and CUDA 12/13 libraries; CPU/PyTorch eager fallback works on any platform), featuring **Zero-Centre SWAR INT8 decoding (`t3p5`/`t4`)** directly feeding **`comfy_kitchen` CUTLASS INT8 (`cutlass_int8_dequant` / `cutlass_int8_dequant_residual` / `cutlass_int8_dequant_rank1(_residual)`)**, vectorized `uint4` BF16 residual epilogue (`fitq_bf16_rank1_epilogue_v8`), and a 3-stage `cp.async` `128×256` 1×8-warp `fitq_gemm_sm86_*_wide` fallback (`214–215` regs, 0 bytes spill, `2.38×` faster than hybrid at `M=256` and `1.30–1.38×` faster on MOSS FFNdn `t5`/`t6` with zero `W_s8` buffer; upgraded from the earlier `128×128` `18.4 TOPS` kernel). Achieves **32–40.7 TOPS** on RTX 3050 4GB Laptop, **matching INT8-ConvRot end-to-end speed on MOSS-Image (`75.84s` vs `76.00s`) and MOSS SnapRef (`103.31s` vs `106.17s`) at 40% smaller checkpoint size**.
- **GPU Tail-Biting Trellis Encoder + Block LDLQ (`d=16`)**: 2-pass QTIP Alg. 4 Viterbi encoder (up to 25k tiles/s on RTX 3050) + RAM-safe streaming Hessian calibration (`HessianDir`, < 3 GiB RAM) + FP64 reverse-Cholesky Block LDLQ.
- **Zero-Edit ComfyUI & SnapRef Integration**: Registers `FITQLayout` and `QUANT_ALGOS["fitq"]` dynamically at custom-node load time, preserves PyTorch forward hooks for **SnapRef Anima** and **SnapRef Moss**, and fuses `gelu_tanh`/`situ`/`swiglu`/residual via `linear_input_act`.
- **Cloud / Vast.ai 33B DiT Quantizer**: Streaming sharded-safetensors quantizer for **MiniMax-H3** & **MiniMax-H3-Image** ([docs/VASTAI_MINIMAX_H3.md](docs/VASTAI_MINIMAX_H3.md)).

## Real Benchmarks (RTX 3050 4GB Laptop, `rtx3050-comfy-opt` enabled)

> See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for side-by-side visual comparisons (Anima, MOSS-Image, SnapRef, Krea2) and SM86 kernel TOPS microbenchmarks.

### Anima v1.1 (`896×1152`, 20 steps, CFG 4.0, `er_sde`/`simple`)
| Model | File Size | Avg bpw (FITQ bpw) | KSampler (steady) | Peak RAM | Peak VRAM | vs BF16 PSNR / WinSSIM |
|---|---:|---:|---|---:|---:|---|
| BF16 (source) | 3.90 GiB | 16.00 | 50.84s (`2.483 s/it`) | 9.26 GiB | 2,856 MiB | ref |
| INT8 ConvRot (RTN, 254 blocks + 26 BF16 edges) | 2.47 GiB | 10.14 (~8.0) | 36.57s (`1.717 s/it`) | 5.12 GiB | 2,873 MiB | 21.47 dB / 0.7943 |
| **INT8 ConvRot + LDLQ (all 280 blocks)** | **2.26 GiB (-215 MiB)** | **9.28 (~8.0)** | **32.55s (`1.583 s/it`)** | **4.65 GiB** | **2,775 MiB** | **22.49 dB / 0.8262 (+1.02 dB)** |
| FITQ `compact` (RTN, 280 blocks) | 1.38 GiB | 5.67 (3.74) | 43.94s (`2.160 s/it`) | 3.33 GiB | 2,523 MiB | 14.42 dB / 0.4773 |
| **FITQ `balanced-ldlq` (280 blocks)** | **1.53 GiB (39.3%)** | **6.29 (4.47)** | **38.80s (`1.856 s/it`)** | **3.33 GiB** | **2,622 MiB** | **20.15 dB / 0.7496** |
| SnapRef Anima (`balanced-ldlq`, 16st) | 1.53 GiB | 6.29 (4.47) | 47.70s (`2.783 s/it`) | 4.83 GiB | 2,934 MiB | 18.21 dB / 0.7229 (vs INT8) |

### MOSS-Image SFT (`1024×1024`, 16 steps, CFG 2.5, `er_sde`/`simple`)
| Model | File Size | Avg bpw (FITQ bpw) | KSampler (steady) | Peak RAM | Peak VRAM | vs BF16 PSNR / WinSSIM |
|---|---:|---:|---|---:|---:|---|
| BF16 (source) | 9.47 GiB | 16.00 | 120.66s (`7.236 s/it`) | 25.35 GiB | 2,134 MiB | ref |
| INT8 ConvRot (RTN) | 5.04 GiB | 8.53 (~8.0) | 76.00s (`4.578 s/it`) | 13.44 GiB | 2,120 MiB | 29.38 dB / 0.9579 |
| INT8 ConvRot + LDLQ (168 layers) | 5.04 GiB | 8.53 (~8.0) | 78.08s (`4.669 s/it`) | 13.24 GiB | 2,120 MiB | 28.92 dB / 0.9524 |
| FITQ `compact` (RTN) | 2.64 GiB | 4.46 (3.67) | 84.75s (`5.137 s/it`) | 11.00 GiB | 2,316 MiB | 12.10 dB / 0.4628 (vs INT8) |
| **FITQ `balanced-ldlq`** | **3.01 GiB (31.7% of BF16)** | **5.08 (4.34)** | **75.84s (`4.588 s/it`, faster than INT8!)** | **11.38–12.17 GiB** | **2,246 MiB** | **23.81 dB / 0.8788** |
| SnapRef Moss (`balanced-ldlq`, 1024², SLG22, 20st) | 3.01 GiB | 5.08 (4.34) | **103.31s (`5.018 s/it`, faster than INT8!)** | **14.02 GiB (-9.23 GiB vs BF16)** | 2,413 MiB | identity preserved (16.96 dB / 0.6685 vs BF16) |

### Krea2 Turbo 12.8B (`1024×1024`, 8 steps, CFG 1.0, `euler`/`simple`)
| Model | File Size | Avg bpw (FITQ bpw) | KSampler (steady) | Peak RAM | Peak VRAM | vs INT8 PSNR / WinSSIM |
|---|---:|---:|---|---:|---:|---|
| INT8 ConvRot | 13.16 GiB | 8.81 (~8.0) | 41.50s (`4.763 s/it`) | 20.28 GiB | 2,548 MiB | ref |
| **FITQ `compact-ldlq`** | **6.41 GiB (-51.3%)** | **4.29 (3.66)** | **43.83s (`4.820 s/it`)** | **13.46 GiB (-6.82 GiB)** | **2,717 MiB** | **21.49 dB / 0.8140** |

> Note on Krea2 `INT8-ConvRot + LDLQ`: No BF16 Krea2 source exists locally (only `int8_convrot`), and re-quantizing INT8-ConvRot to INT8-ConvRot is an exact fixed point (`0/37,748,736` elements changed). Verified `K=16384` CPU Cholesky LDLQ path on real Krea2 `blocks.0.mlp.down` Hessian with a BF16-precision weight (`54.19 dB → 69.77 dB` H-weighted output SQNR, `+15.58 dB`).

## Installation

Symlink or clone this repository into `ComfyUI/custom_nodes/ComfyUI-FITQ`:

```bash
git clone https://github.com/IHaBiS02/ComfyUI-FITQ.git ComfyUI/custom_nodes/ComfyUI-FITQ
```

Restart ComfyUI — FITQ checkpoints load directly through the standard **Load Diffusion Model** node.

## Offline Quantization CLI

> Full guide to presets (`quality` / `balanced` / `compact` / `ultra`), protected FP32/BF16 layers, LDLQ Hessian calibration, MiniMax-H3 / H3-Image, and all CLI flags: **[docs/QUANTIZATION.md](docs/QUANTIZATION.md)** ([한국어](docs/QUANTIZATION-ko.md)).

### One-Command All-in-One (Recommended)
Auto-detects architecture (`anima`, `moss`, `krea2`, `minimax_h3`, `minimax_h3_image`, or generic DiT), collects/reuses Hessians, and quantizes to FITQ 1.0 or INT8-ConvRot + LDLQ:

```bash
# FITQ balanced + automatic Hessian calibration & Block LDLQ
python scripts/quantize_model.py \
    ../ComfyUI/models/diffusion_models/anima-aesthetic-v1.1.safetensors \
    models_out/anima-fitq-balanced-ldlq.safetensors

# Krea2 / large DiT with compact preset
python scripts/quantize_model.py \
    ../ComfyUI/models/diffusion_models/krea2_turbo_anime_v3.0_bf16.safetensors \
    models_out/krea2-fitq-compact-ldlq.safetensors --preset compact

# MiniMax-H3 / MiniMax-H3-Image (33B Video+Audio or Image; single file or sharded HF dir)
python scripts/quantize_model.py \
    /path/to/minimax_h3_image_bf16.safetensors \
    models_out/minimax-h3-image-fitq-compact-ldlq.safetensors \
    --preset compact --clip /path/to/qwen3vl_32b_text_encoder.safetensors

# INT8-ConvRot + Regular-Hadamard LDLQ
python scripts/quantize_model.py \
    ../ComfyUI/models/diffusion_models/anima-aesthetic-v1.1.safetensors \
    models_out/anima-int8convrot-ldlq.safetensors --format int8_convrot
```

Supported built-in architectures (auto-detected, including automatic LDLQ calibration): **`anima`**, **`moss`**, **`krea2`**, **`minimax_h3`**, **`minimax_h3_image`** (plus **`generic`** fallback for other DiTs; FP32 islands such as MiniMax-H3 `video_patch_proj` / `audio_patch_proj` / `final_layer` / `adaln_t_table` / `rope.inv_freq` and `token_refiner` are automatically preserved).

- **Quality presets** (embeddings, AdaLN, norms, and output heads stay unquantized):
  - `quality`: Attention `t6` / MLP `t5` (~5.3 bpw, highest fidelity)
  - `balanced` *(default)*: Attention `t5` (Krea2 `t4`) / MLP `t4` (~4.3–4.5 bpw)
  - `compact`: Attention `t4` / MLP `t3p5` (~3.65 bpw)
  - `ultra`: Attention `t3p5` / MLP `t2p5` (~2.8 bpw, 4× faster encoding than `t3`)
  - `extreme`: Attention `t3p5` / MLP `t2` (~2.45 bpw, 16× faster encoding than `t3`)
  - Single-code override: `--code t4` etc. (add `--no-ldlq` for fast RTN without Hessians)

### Step-by-Step Scripts

```bash
# 1) Collect RAM-safe per-layer Hessians (X^T X) for Block LDLQ
python scripts/calibrate_dit.py --arch moss \
    --model ComfyUI/models/diffusion_models/moss_image_sft_int8_convrot.safetensors \
    --out models_out/moss_sft_hessians --steps 4 --prompts 2

# 2) Quantize DiT checkpoint to FITQ with Block LDLQ
python scripts/quantize_dit.py \
    ComfyUI/models/diffusion_models/moss_image_sft_bf16.safetensors \
    models_out/moss_image_sft-fitq-balanced-ldlq.safetensors \
    --preset balanced --beam 32 --rot-in-max 1024 \
    --hessians models_out/moss_sft_hessians

# 3) Optional: Quantize DiT checkpoint to INT8-ConvRot with Regular-Hadamard LDLQ
python scripts/quantize_int8_convrot_ldlq.py \
    ComfyUI/models/diffusion_models/anima-aesthetic-v1.1.safetensors \
    models_out/anima-int8convrot-ldlq.safetensors \
    --hessians models_out/anima_v11_hessians
```

## Running Tests

```bash
python -m unittest discover -s tests -v
```

## License

Apache-2.0 ([LICENSE](LICENSE)). See [NOTICE](NOTICE) for FITQ 1.0 format specification (CC BY 4.0) and reference implementation (Apache-2.0) attribution.
