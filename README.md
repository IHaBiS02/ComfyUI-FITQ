# ComfyUI-FITQ

English | [한국어](README-ko.md)

Standalone ComfyUI custom node, SM80/SM86+ CUDA inference kernels, GPU tail-biting trellis encoders, and Block LDLQ / GPTAQ offline quantizer implementing both **FITQ 1.0** and **FITQ 2.0** (Fewest-Instruction Trellis Quantization, `0.5–6.0 bpw`) for Diffusion Transformers (DiTs) and Text Encoders — with full **SnapRef**, LoRA, and **[ComfyUI-MAGI2-FITQ](https://github.com/IHaBiS02/ComfyUI-MAGI2-FITQ)** compatibility and zero edits to ComfyUI core.

## Highlights

- **Normative FITQ 1.0 & FITQ 2.0 Codecs**:
  - **FITQ 2.0 (`fq0p5`, `fq0p75`, `fq1`, `fq1p25`, `fq1p5`, `fq1p75`, `fq2`, `fq2p5`, `fq3`, `fq3p5`, `fq4`, `fq4p5`, `fq5`, `fq5p5`, `fq6`)**: 15 codes spanning **`0.5 bpw` to `6.0 bpw`**, Container v2 (`container_v2.py`, float-free `weights_sha256`, optional Block-128 A8 activation quantization `--a8-block-size 128`), multi-start shifts (`--starts 1|2|4`), SM80/SM86+ NVRTC inference kernels (`fitq_kernels_v2.cu`), GPU trellis encoders (`fitq_encoder_v2.cu` + high-beam `fitq_encoder_v2_hibeam.cu`), sensitivity-guided exact DP auto-budget solver, and full conformance suite (`tests/test_fitq2_conformance.py`).
  - **FITQ 1.0 (`t2`, `t2p5`, `t3`, `t3p5`, `t4`, `t5`, `t6`)**: 100% conformant against all 19 published FITQ 1.0 §6.8 test vectors.
- **Zero-`nvcc` Cross-Platform SM80/SM86+ CUDA Runtime (Linux & Windows)**: Compiles `.cu` kernels via PyTorch's bundled `libnvrtc` directly to CUBIN via pure-Python `ctypes` CUDA Driver API (or `ptxas` + C++ extension on Linux) — **zero Visual Studio, `g++`, or `nvcc` required on Windows**, with automatic PyTorch eager fallback on older/non-CUDA hosts. Features **Zero-Centre SWAR INT8 decoding (`t3p5`/`t4` and FITQ 2.0 zero-centre codes)** directly feeding **`comfy_kitchen` CUTLASS INT8 (`cutlass_int8_dequant` / `cutlass_int8_dequant_residual` / `cutlass_int8_dequant_rank1(_residual)`)**, vectorized `uint4` BF16 residual epilogue (`fitq_bf16_rank1_epilogue_v8`), and a 3-stage `cp.async` `128×256` 1×8-warp `fitq_gemm_sm86_*_wide` fallback (`214–215` regs, 0 bytes spill). Achieves **32–40.7 TOPS** on RTX 3050 4GB Laptop, **matching INT8-ConvRot end-to-end speed on MOSS-Image (`75.84s` vs `76.00s`) and beating INT8-ConvRot on Krea2 Turbo (`56.56s` vs `64.89s`, `-12.8%`) and MOSS SnapRef (`103.31s` vs `106.17s`) at 40–51% smaller checkpoint size**.
- **Native ComfyUI `W3A8 / W4A8 / W5A8 / W6A8 + ConvRot-LDLQ` Quantizer (`scripts/quantize_w4a8_ldlq.py`)**: Produces 100% stock ComfyUI `AsymW4A8Int8Layout` checkpoints (zero custom node required at inference!) while applying Regular-Hadamard ConvRot-basis panel-blocked LDLQ & optional GPTAQ shift — boosting MOSS-Image W4A8 by **`+4.49 dB` PSNR (`-50.2%` MAE)** and Krea2 Turbo W4A8 by **`+1.40 dB` PSNR (`-25.4%` MAE)** over RTN with zero speed overhead.
- **High-Beam GPU Tail-Biting Trellis Encoders (`beam 1..2048`) + One-/Two-Sided Wavefront Block LDLQ / GPTAQ (`d=16`)**: Warp-bitonic SMEM encoder (`beam <= 128`, up to 25k tiles/s) + 256-bin histogram Top-K fused 2-pass NVRTC encoder (`beam 256..2048` with Pass-1 `anc[K]` early-exit, adding `+1.1–6.9 dB` tile SQNR at zero file-size/inference-speed cost) + Triton lower-triangle SYRK (`~0.5×` FLOPs Hessian capture) + batched FP64 reverse-Cholesky + two-sided wavefront LDLQ (`H_in` + `H_out`) + 2-point FP32 sensitivity exact DP + boundary-swap bit-budget allocator (`--auto-budget --target-bpw`).
- **Zero-Edit ComfyUI, SnapRef & MAGI-2 Ecosystem Integration**: Registers `FITQLayout` and `QUANT_ALGOS["fitq"]` dynamically at custom-node load time, preserves PyTorch forward hooks for **SnapRef Anima** and **SnapRef Moss**, fuses `gelu_tanh`/`situ`/`swiglu`/residual via `linear_input_act`, and serves as the FITQ 2.0 kernel/codec backend for **[ComfyUI-MAGI2-FITQ](https://github.com/IHaBiS02/ComfyUI-MAGI2-FITQ)** (482B Sand.ai MAGI-2 & Qwen3.5-27B text encoder).
- **Cloud / Vast.ai 33B DiT Quantizer**: Streaming sharded-safetensors quantizer for **MiniMax-H3** & **MiniMax-H3-Image** ([docs/VASTAI_MINIMAX_H3.md](docs/VASTAI_MINIMAX_H3.md)).

## Real Benchmarks (RTX 3050 4GB Laptop, `rtx3050-comfy-opt` enabled)

> See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for side-by-side visual comparisons (Anima, MOSS-Image, SnapRef, Krea2) and SM86 kernel TOPS microbenchmarks. Pre-quantized checkpoints are available on Hugging Face under [`IHaBiS`](https://huggingface.co/IHaBiS) (`Anima-FITQ`, `MOSS-Image-FITQ`, `Krea-2-FITQ`, `MiniMax-H3-FITQ`, `MiniMax-H3-Image-FITQ`, `MAGI-2-FITQ`, `MAGI-2-preview-FITQ`).

### Anima v1.1 (`896×1152`, 20 steps, CFG 4.0, `er_sde`/`simple`)
| Model | File Size | Avg bpw (FITQ bpw) | KSampler (steady) | Peak RAM | Peak VRAM | vs BF16 PSNR / WinSSIM |
|---|---:|---:|---|---:|---:|---|
| BF16 (source) | 3.90 GiB | 16.00 | 50.84s (`2.483 s/it`) | 9.26 GiB | 2,856 MiB | ref |
| INT8 ConvRot (RTN, 254 blocks + 26 BF16 edges) | 2.47 GiB | 10.14 (~8.0) | 36.57s (`1.717 s/it`) | 5.12 GiB | 2,873 MiB | 21.47 dB / 0.7943 |
| **INT8 ConvRot + LDLQ (all 280 blocks)** | **2.26 GiB (-215 MiB)** | **9.28 (~8.0)** | **32.55s (`1.583 s/it`)** | **4.65 GiB** | **2,775 MiB** | **22.49 dB / 0.8262 (+1.02 dB)** |
| **FITQ 2.0 Auto `4.5 bpw` LDLQ (254L, edges BF16)** | **1.84 GiB (47.2%)** | **4.50 eff (`fq3..fq6`)** | **43.59s (`1.952 s/it`)** | **3.33 GiB** | **2,934 MiB** | **20.28 dB / 0.7273** |
| **FITQ 2.0 Auto `3.0 bpw` min-2.5 LDLQ (all 280L)** | **1.23 GiB (31.5%)** | **3.00 eff (`fq2p5..fq4p5`)** | **38.00s (`1.779 s/it`, `-24.5%` vs BF16!)** | **3.33 GiB** | **2,307 MiB** | **17.27 dB / 0.6013** *(beats FITQ 1.0 Ultra GPTAQ `16.78 dB`)* |
| FITQ 1.0 `compact` (RTN, 280 blocks) | 1.38 GiB | 5.67 (3.74) | 43.94s (`2.160 s/it`) | 3.33 GiB | 2,523 MiB | 14.42 dB / 0.4773 |
| ComfyUI `W4A8` (RTN) | 1.54 GiB | 6.31 (~4.5) | 36.7s (`1.750 s/it`) | 4.35 GiB | 2,616 MiB | 18.51 dB / 0.6272 |
| **FITQ 1.0 `balanced-ldlq` (280 blocks)** | **1.53 GiB (39.3%)** | **6.29 (4.47)** | **38.80s (`1.856 s/it`)** | **3.33 GiB** | **2,622 MiB** | **20.15 dB / 0.7496** (`gptaq`: **20.98 dB**) |
| SnapRef Anima (`balanced-ldlq`, 16st) | 1.53 GiB | 6.29 (4.47) | 47.70s (`2.783 s/it`) | 4.83 GiB | 2,934 MiB | 18.21 dB / 0.7229 (vs INT8) |

### MOSS-Image SFT (`1024×1024`, 16 steps, CFG 2.5, `er_sde`/`simple`)
| Model | File Size | Avg bpw (FITQ bpw) | KSampler (steady) | Peak RAM | Peak VRAM | vs BF16 PSNR / WinSSIM |
|---|---:|---:|---|---:|---:|---|
| BF16 (source) | 9.47 GiB | 16.00 | 120.66s (`7.236 s/it`) | 25.35 GiB | 2,134 MiB | ref |
| INT8 ConvRot (RTN) | 5.04 GiB | 8.53 (~8.0) | 76.00s (`4.578 s/it`) | 13.44 GiB | 2,120 MiB | 29.38 dB / 0.9579 |
| INT8 ConvRot + LDLQ (168 layers) | 5.04 GiB | 8.53 (~8.0) | 78.08s (`4.669 s/it`) | 13.24 GiB | 2,120 MiB | 28.92 dB / 0.9524 |
| FITQ `compact` (RTN) | 2.64 GiB | 4.46 (3.67) | 84.75s (`5.137 s/it`) | 11.00 GiB | 2,316 MiB | 12.10 dB / 0.4628 (vs INT8) |
| ComfyUI `W4A8` (RTN, zero custom node) | 3.10 GiB | 5.24 (~4.5) | 68.78s (`4.136 s/it`) | 11.68 GiB | 2,120 MiB | 16.70 dB / 0.6859 |
| **ComfyUI `W4A8 + LDLQ` (zero custom node)** | **3.10 GiB** | **5.24 (~4.5)** | **73.61s (`4.162 s/it`)** | **11.66 GiB** | **2,120 MiB** | **21.19 dB / 0.7979 (`+4.49 dB` vs RTN)** |
| **FITQ `balanced-ldlq` / `gptaq`** | **3.01 GiB (31.7% of BF16)** | **5.08 (4.34)** | **75.84s (`4.588 s/it`, faster than INT8!)** | **11.38–12.17 GiB** | **2,246 MiB** | **23.81 dB / 0.8788** (`gptaq`: **24.68 dB / 0.8793**) |
| SnapRef Moss (`balanced-ldlq`, 1024², SLG22, 20st) | 3.01 GiB | 5.08 (4.34) | **103.31s (`5.018 s/it`, faster than INT8!)** | **14.02 GiB (-9.23 GiB vs BF16)** | 2,413 MiB | identity preserved (16.96 dB / 0.6685 vs BF16) |

### Krea2 Turbo 12.8B (`1024×1024`, 8 steps, CFG 1.0, `euler`/`simple`)
| Model | File Size | Avg bpw (FITQ bpw) | KSampler (steady) | Peak RAM | Peak VRAM | vs INT8 PSNR / WinSSIM |
|---|---:|---:|---|---:|---:|---|
| INT8 ConvRot (anime tuned) | 13.16 GiB | 8.81 (~8.0) | 64.89s (`5.082 s/it`) | 12.87 GiB | 986 MiB | ref |
| **FITQ `compact-ldlq`** (anime tuned) | **6.41 GiB (-51.3%)** | **4.29 (3.66)** | **56.56s (`4.827 s/it`, `-12.8%`, faster than INT8!)** | **10.73 GiB (-2.14 GiB)** | **1,123 MiB** | **21.49 dB / 0.8140** |
| Official Krea2 Turbo — ComfyUI `W4A8` (RTN) | 8.21 GiB | 5.49 (~4.5) | 41.25s (`4.415 s/it`) | 15.28 GiB | 1,924 MiB | 21.69 dB / 0.7997 |
| **Official Krea2 Turbo — ComfyUI `W4A8 + LDLQ`** | **8.21 GiB** | **5.49 (~4.5)** | **40.43s (`4.421 s/it`, fastest!)** | **15.29 GiB** | **1,924 MiB** | **23.09 dB / 0.8531 (`+1.40 dB` vs RTN)** |
| **Official Krea2 Turbo — FITQ `compact-ldlq`** | **6.41 GiB (-1.80 GiB)** | **4.29 (3.66)** | **43.91s (`4.698 s/it`)** | **13.45 GiB (-1.84 GiB)** | **2,044 MiB** | **22.16 dB / 0.8028** |

> Note on Krea2 `INT8-ConvRot + LDLQ`: No BF16 Krea2 source exists locally (only `int8_convrot`), and re-quantizing INT8-ConvRot to INT8-ConvRot is an exact fixed point (`0/37,748,736` elements changed). Verified `K=16384` CPU Cholesky LDLQ path on real Krea2 `blocks.0.mlp.down` Hessian with a BF16-precision weight (`54.19 dB → 69.77 dB` H-weighted output SQNR, `+15.58 dB`).

## Installation

Clone or symlink this repository into `ComfyUI/custom_nodes/ComfyUI-FITQ`:

```bash
git clone https://github.com/IHaBiS02/ComfyUI-FITQ.git ComfyUI/custom_nodes/ComfyUI-FITQ
```

Restart ComfyUI — both **FITQ 1.0** and **FITQ 2.0** checkpoints (including quantized Diffusion Models and Qwen3.5 FITQ 2.0 Text Encoders) load directly through standard ComfyUI loaders (**Load Diffusion Model** / **Load CLIP**).

## Offline Quantization CLI

> Full guide to presets (`quality` / `balanced` / `compact` / `ultra` / `extreme`), protected FP32/BF16 layers, LDLQ Hessian calibration, MiniMax-H3 / H3-Image, and all CLI flags: **[docs/QUANTIZATION.md](docs/QUANTIZATION.md)** ([한국어](docs/QUANTIZATION-ko.md)).

### One-Command All-in-One (Recommended)
Auto-detects architecture (`anima`, `moss`, `krea2`, `minimax_h3`, `minimax_h3_image`, or generic DiT), collects/reuses Hessians, and quantizes to **FITQ 2.0**, **FITQ 1.0**, **INT8-ConvRot + LDLQ**, or **native ComfyUI W3A8–W6A8 + ConvRot-LDLQ**:

```bash
# FITQ 2.0 sensitivity-guided auto-budget + Block LDLQ (recommended for 2.0–4.5 bpw!)
python scripts/quantize_model.py \
    ../ComfyUI/models/diffusion_models/anima-aesthetic-v1.1.safetensors \
    models_out/anima-fitq2-auto3p0-ldlq.safetensors \
    --format fitq2 --auto-budget --target-bpw 3.0 --beam 256

# FITQ 2.0 balanced preset with optional multi-start shifts & Block-128 A8
python scripts/quantize_model.py \
    ../ComfyUI/models/diffusion_models/moss_image_sft_bf16.safetensors \
    models_out/moss-fitq2-balanced-ldlq.safetensors \
    --format fitq2 --preset balanced --starts 2

# FITQ 1.0 balanced + automatic Hessian calibration & Block LDLQ
python scripts/quantize_model.py \
    ../ComfyUI/models/diffusion_models/anima-aesthetic-v1.1.safetensors \
    models_out/anima-fitq-balanced-ldlq.safetensors

# Sensitivity-guided mixed-precision auto-budget + high-beam (256..2048) NVRTC encoder
python scripts/quantize_model.py \
    ../ComfyUI/models/diffusion_models/moss_image_sft_bf16.safetensors \
    models_out/moss-fitq-auto4p0-b512.safetensors \
    --auto-budget --target-bpw 4.0 --beam 512

# MiniMax-H3 / MiniMax-H3-Image (33B Video+Audio or Image; single file or sharded HF dir)
python scripts/quantize_model.py \
    /path/to/minimax_h3_image_bf16.safetensors \
    models_out/minimax-h3-image-fitq-compact-ldlq.safetensors \
    --preset compact --clip /path/to/qwen3vl_32b_text_encoder.safetensors

# INT8-ConvRot + Regular-Hadamard LDLQ
python scripts/quantize_model.py \
    ../ComfyUI/models/diffusion_models/anima-aesthetic-v1.1.safetensors \
    models_out/anima-int8convrot-ldlq.safetensors --format int8_convrot

# Native ComfyUI W4A8 / W6A8 + ConvRot-LDLQ (100% stock ComfyUI, zero custom node at inference!)
python scripts/quantize_model.py \
    ../ComfyUI/models/diffusion_models/moss_image_sft_bf16.safetensors \
    models_out/moss-w4a8-ldlq.safetensors --format asym_w4a8_int8
# Supported native grouped formats: asym_w4a8_int8 (w4a8), w6a8_int8 (w6a8), w5a8_int8 (w5a8), w3a8_int8 (w3a8)
```

Supported built-in architectures (auto-detected, including automatic LDLQ calibration): **`anima`**, **`moss`**, **`krea2`**, **`minimax_h3`**, **`minimax_h3_image`** (plus **`generic`** fallback for other DiTs; FP32 islands such as MiniMax-H3 `video_patch_proj` / `audio_patch_proj` / `final_layer` / `adaln_t_table` / `rope.inv_freq` and `token_refiner` are automatically preserved).

- **Quality presets** (embeddings, AdaLN, norms, and output heads stay unquantized):
  - `quality`: Attention `fq6`/`t6` · MLP `fq5`/`t5` (~5.3 bpw, highest fidelity)
  - `balanced` *(default)*: Attention `fq5`/`t5` (Krea2 `fq4`/`t4`) · MLP `fq4`/`t4` (~4.3–4.5 bpw)
  - `compact`: Attention `fq4`/`t4` · MLP `fq3p5`/`t3p5` (~3.65 bpw)
  - `ultra`: Attention `fq3`/`t3p5` · MLP `fq2p5`/`t2p5` (~2.7–2.8 bpw)
  - `extreme`: Attention `fq2p5`/`t3p5` · MLP `fq2`/`t2` (~2.2–2.45 bpw)
  - Single-code override: `--code fq4` / `--code t4` etc. (add `--no-ldlq` for fast RTN without Hessians; use `--format fitq2 --auto-budget --target-bpw <bpw>` for arbitrary 0.5–6.0 bpw sensitivity-allocated mixed precision).

### Step-by-Step Scripts

```bash
# 1) Collect RAM-safe per-layer Hessians (X^T X) for Block LDLQ
python scripts/calibrate_dit.py --arch moss \
    --model ComfyUI/models/diffusion_models/moss_image_sft_int8_convrot.safetensors \
    --out models_out/moss_sft_hessians --steps 4 --prompts 2

# 2) Quantize DiT checkpoint to FITQ 2.0 (or FITQ 1.0) with Block LDLQ
python scripts/quantize_dit.py \
    ComfyUI/models/diffusion_models/moss_image_sft_bf16.safetensors \
    models_out/moss_image_sft-fitq2-balanced-ldlq.safetensors \
    --fitq-version 2 --preset balanced --beam 32 --rot-in-max 1024 \
    --hessians models_out/moss_sft_hessians

# 3) Optional: Quantize DiT checkpoint to INT8-ConvRot with Regular-Hadamard LDLQ
python scripts/quantize_int8_convrot_ldlq.py \
    ComfyUI/models/diffusion_models/anima-aesthetic-v1.1.safetensors \
    models_out/anima-int8convrot-ldlq.safetensors \
    --hessians models_out/anima_v11_hessians

# 4) Optional: Quantize DiT checkpoint to native ComfyUI W3A8/W4A8/W5A8/W6A8 with ConvRot-LDLQ
python scripts/quantize_w4a8_ldlq.py \
    ComfyUI/models/diffusion_models/moss_image_sft_bf16.safetensors \
    models_out/moss-w4a8-ldlq.safetensors \
    --format asym_w4a8_int8 --hessians models_out/moss_sft_hessians
```

## Running Tests

```bash
python -m unittest discover -s tests -v
```

## License

Apache-2.0 ([LICENSE](LICENSE)). See [NOTICE](NOTICE) for FITQ 1.0 & 2.0 format specifications (CC BY 4.0) and reference implementation (Apache-2.0) attributions.
