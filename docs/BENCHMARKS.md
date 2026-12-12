# ComfyUI-FITQ Benchmarks & Visual Comparisons

All measurements below were collected in isolated ComfyUI subprocesses on an **NVIDIA GeForce RTX 3050 4GB Laptop GPU (`sm_86`)** with 30 GiB system RAM, PyTorch `2.14.1+cu130`, `--use-ck-attention`, and `--feature-flag rtx3050_opt` enabled (zero edits to ComfyUI core).

Quality metrics are computed on the decoded RGB PNG outputs (`PSNR` in dB, `11×11 Windowed SSIM`, and `MAE / 255`).

---

## 1. SM86 CUDA Kernel Microbenchmark

MOSS-Image FFN Down (`M=4096, N=3072, K=8192`, BF16 I/O, `rot_in=1024`, `rot_out=1`) on RTX 3050 4GB Laptop:

| Path | `t2` | `t2p5` | `t3` | `t3p5` | `t4` | `t5` | `t6` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Optimized CUTLASS Hybrid (`dequant_s8_centered_c4` + `cutlass_int8_dequant` + `bf16_rank1_v4`)** | **40.67 TOPS** (`5.07 ms`) | **34.24 TOPS** (`6.02 ms`) | **33.42 TOPS** (`6.17 ms`) | **36.63 TOPS** (`5.63 ms`) | **38.16 TOPS** (`5.40 ms`) | **34.44 TOPS** (`5.99 ms`) | **33.20 TOPS** (`6.21 ms`) |
| **Fused zero-buffer (`fitq_gemm_sm86_*_wide`, 128×128 1×8-warp)** | **17.43 TOPS** (`11.82 ms`) | **16.63 TOPS** (`12.39 ms`) | **16.26 TOPS** (`12.68 ms`) | **16.32 TOPS** (`12.63 ms`) | **16.22 TOPS** (`12.71 ms`) | **15.50 TOPS** (`13.30 ms`) | **16.15 TOPS** (`12.77 ms`) |

- **Anima Attention (`4096×2048×2048`)**: `t4` **32.27 TOPS (`1.06 ms`)**, `t3p5` **32.31 TOPS (`1.06 ms`)**, `t5` **24.41 TOPS (`1.41 ms`)**; **Anima MLP1 (`4096×8192×2048`, `t4`)**: **10.22 ms → 4.54 ms (+125%)** via zero-centre SWAR decode + direct `cutlass_int8_dequant`.
- Small-batch (`M <= 128`) / OOM fallback automatically dispatches to zero-buffer `fitq_gemm_sm86_*_wide` (+60–80% faster than the original 128×64 tile, 0 bytes register spill, 2 CTAs/SM on SM86).

---

## 2. Anima v1.1 (`896×1152`, 20 steps, CFG 4.0, `er_sde`/`simple`)

![Anima v1.1 Comparison](images/anima_v11_compare.webp)

| Model | File Size | Avg bpw (FITQ bpw) | KSampler (steady) | Peak RAM | Peak VRAM | vs BF16 PSNR / WinSSIM / MAE |
|---|---:|---:|---|---:|---:|---|
| BF16 (source) | 3.90 GiB | 16.00 | 50.84s (`2.483 s/it`) | 9.26 GiB | 2,856 MiB | ref |
| INT8 ConvRot (RTN, 254 blocks + 26 BF16 edges) | 2.47 GiB | 10.14 (~8.0) | 36.57s (`1.717 s/it`) | 5.12 GiB | 2,873 MiB | 21.47 dB / 0.7943 / 11.04 |
| **INT8 ConvRot + LDLQ (all 280 blocks)** | **2.26 GiB (-215 MiB)** | **9.28 (~8.0)** | **32.55s (`1.583 s/it`)** | **4.65 GiB** | **2,775 MiB** | **22.49 dB / 0.8262 / 9.53 (+1.02 dB)** |
| FITQ `compact` (RTN, 280 blocks) | 1.38 GiB | 5.67 (3.74) | 43.94s (`2.160 s/it`) | 3.33 GiB | 2,523 MiB | 14.42 dB / 0.4773 / — |
| FITQ `balanced-ldlq` (254 blocks + 26 BF16 edges) | 1.84 GiB | 7.56 (4.47) | 44.12s (`2.104 s/it`) | 3.85 GiB | 2,711 MiB | 19.39 dB / 0.7205 / — |
| **FITQ `balanced-ldlq` (all 280 blocks)** | **1.53 GiB (39.3%)** | **6.29 (4.47)** | **38.80s (`1.856 s/it`, `-9.5%` after CUTLASS opt)** | **3.33 GiB** | **2,622 MiB** | **20.15 dB / 0.7496 / —** |

### SnapRef Anima (`snapref_v2a.safetensors`, `896×1152`, 16 steps)

![Anima SnapRef Comparison](images/anima_snapref_compare.webp)

| Model | File Size | KSampler (steady) | Peak RAM | Peak VRAM | vs INT8 PSNR / WinSSIM |
|---|---:|---|---:|---:|---|
| INT8 ConvRot (RTN) | 2.47 GiB | — | 7.10 GiB | — | ref |
| **FITQ `balanced-ldlq` (all 280 blocks)** | **1.53 GiB** | **47.70s (`2.783 s/it`)** | **4.83 GiB (-2.27 GiB)** | **2,934 MiB** | **18.21 dB / 0.7229** |

---

## 3. MOSS-Image SFT (`1024×1024`, 16 steps, CFG 2.5, `er_sde`/`simple`)

![MOSS-Image SFT Comparison](images/moss_sft_compare.webp)

| Model | File Size | Avg bpw (FITQ bpw) | KSampler (steady) | Peak RAM | Peak VRAM | vs BF16 PSNR / WinSSIM / MAE |
|---|---:|---:|---|---:|---:|---|
| BF16 (source) | 9.47 GiB | 16.00 | 120.66s (`7.236 s/it`) | 25.35 GiB | 2,134 MiB | ref |
| INT8 ConvRot (RTN) | 5.04 GiB | 8.53 (~8.0) | 76.00s (`4.578 s/it`) | 13.44 GiB | 2,120 MiB | 29.38 dB / 0.9579 / 4.69 |
| INT8 ConvRot + LDLQ (168 layers) | 5.04 GiB | 8.53 (~8.0) | 78.08s (`4.669 s/it`) | 13.24 GiB | 2,120 MiB | 28.92 dB / 0.9524 / 4.83 |
| FITQ `compact` (RTN) | 2.64 GiB | 4.46 (3.67) | 84.75s (`5.137 s/it`) | 11.00 GiB | 2,316 MiB | 12.10 dB / 0.4628 (vs INT8) |
| **FITQ `balanced-ldlq`** | **3.01 GiB (31.7% of BF16)** | **5.08 (4.34)** | **75.84s (`4.588 s/it`, faster than INT8!)** | **11.38–12.17 GiB** | **2,246 MiB** | **23.81 dB / 0.8788 / 10.56** |
| FITQ `balanced-ldlq` + INT8-LDLQ edges (`layers.0/41`) | 3.11 GiB | 5.25 | **75.86s (`4.577 s/it`)** | 12.26 GiB | 2,246 MiB | 22.78 dB / 0.8822 (vs INT8) |

### SnapRef Moss (`snapref_moss_v1_pre1.safetensors`, `1024×1024`, `SkipLayerGuidanceDiTSimple(22)`, 20 steps, CFG 4.0, `euler`/`simple`)

![MOSS-Image SnapRef Comparison](images/moss_snapref_compare.webp)

| Model | File Size | KSampler (steady) | Total E2E | Peak RAM | Peak VRAM | vs BF16 PSNR / WinSSIM / MAE |
|---|---:|---|---:|---:|---:|---|
| BF16 (source) | 9.47 GiB | 163.26s (`7.523 s/it`) | 203.93s | 23.25 GiB | 2,324 MiB | ref |
| INT8 ConvRot (RTN) | 5.04 GiB | 108.33s (`5.020 s/it`) | 126.72s | 15.99 GiB | 2,303 MiB | 23.30 dB / 0.8487 / 9.64 |
| **INT8 ConvRot + LDLQ** | **5.04 GiB** | **106.17s (`5.026 s/it`)** | **123.16s** | **16.04 GiB** | **2,303 MiB** | **22.79 dB / 0.8880 / 8.86** |
| **FITQ `balanced-ldlq` (CUTLASS opt)** | **3.01 GiB** | **103.31s (`5.018 s/it`, `-13.8%`, faster than INT8!)** | 121.0s | **14.02 GiB (-9.23 GiB)** | 2,413 MiB | 16.96 dB / 0.6685 (full character identity preserved) |
| FITQ `balanced-ldlq` + INT8-LDLQ edges (`layers.0/41`) | 3.11 GiB | 106.58s (`4.994 s/it`) | — | 14.10 GiB | — | 16.76 dB / 0.6670 |
| FITQ `balanced-ldlq` + BF16 edges (`layers.0/41`) | 3.32 GiB | 109.41s (`5.190 s/it`) | — | 14.30 GiB | — | 16.98 dB / 0.6738 |

---

## 4. Krea2 Turbo 12.8B (`1024×1024`, 8 steps, CFG 1.0, `euler`/`simple`)

![Krea2 Turbo Comparison](images/krea2_turbo_compare.webp)

| Model | File Size | Avg bpw (FITQ bpw) | KSampler (steady) | Peak RAM | Peak VRAM | vs INT8 PSNR / WinSSIM |
|---|---:|---:|---|---:|---:|---|
| INT8 ConvRot | 13.16 GiB | 8.81 (~8.0) | 41.50s (`4.763 s/it`) | 20.28 GiB | 2,548 MiB | ref |
| **FITQ `compact-ldlq`** | **6.41 GiB (-51.3%)** | **4.29 (3.66)** | **43.83s (`4.820 s/it`)** | **13.46 GiB (-6.82 GiB)** | **2,717 MiB** | **21.49 dB / 0.8140** |

---

## 5. LDLQ Ablation & Visual Diff Heatmaps (No-LDLQ vs LDLQ)

Each diff heatmap displays `|candidate - BF16| × 4` on a dark-to-bright perceptual scale (black = `0` error, indigo/magenta = minor error, bright orange/yellow = large drift).

### Anima v1.1 — FITQ & INT8-ConvRot (No-LDLQ vs LDLQ)

![Anima LDLQ Ablation and Diff Heatmaps](images/ldlq_ablation_anima.webp)

| Variant | Method | Size | vs BF16 PSNR | vs BF16 MAE (`/255`) | LDLQ Gain |
|---|---|---:|---:|---:|---|
| FITQ | No-LDLQ (`compact` RTN) | 1.38 GiB | 14.42 dB | 31.37 | baseline |
| FITQ | **With Block LDLQ (`balanced`)** | **1.53 GiB** | **20.15 dB** | **13.69** | **`+5.73 dB` (-56% MAE)** |
| INT8-ConvRot | No-LDLQ (RTN, 254 + 26 BF16 edges) | 2.47 GiB | 21.47 dB | 11.04 | baseline |
| INT8-ConvRot | **With Regular-Hadamard LDLQ (All 280)** | **2.26 GiB** | **22.49 dB** | **9.53** | **`+1.02 dB` (-14% MAE, -215 MiB, +8.5% faster)** |

### MOSS-Image SFT — FITQ & INT8-ConvRot (No-LDLQ vs LDLQ)

![MOSS-Image LDLQ Ablation and Diff Heatmaps](images/ldlq_ablation_moss.webp)

| Variant | Method | Size | vs BF16 PSNR | vs BF16 MAE (`/255`) | LDLQ Gain |
|---|---|---:|---:|---:|---|
| FITQ | No-LDLQ (`compact` RTN) | 2.64 GiB | 11.96 dB | 53.71 | baseline |
| FITQ | **With Block LDLQ (`balanced`)** | **3.01 GiB** | **23.81 dB** | **10.56** | **`+11.86 dB` (-80% MAE)** |
| INT8-ConvRot | No-LDLQ (RTN, 168 layers) | 5.04 GiB | 29.38 dB | 4.69 | baseline (already near-lossless at 8-bit) |
| INT8-ConvRot | With Regular-Hadamard LDLQ (168 layers) | 5.04 GiB | 28.92 dB | 4.83 | visually indistinguishable (~29 dB) |

---

## Key Takeaways

1. **Block LDLQ is essential for 3.5–4.5 bit FITQ on DiTs**: Adding Hessian-aware error feedback improves FITQ visual fidelity by **+5.7 dB on Anima** (`14.42 → 20.15 dB`) and **+11.7 dB on MOSS-Image** (`12.10 → 23.81 dB`), turning 3.5–4.5 bpw trellis checkpoints into production-usable DiT models at ~30–40% of BF16 size.
2. **Regular-Hadamard LDLQ also upgrades INT8-ConvRot on edge-sensitive models**: On Anima, quantizing all 280 blocks with INT8-ConvRot + LDLQ (`2.26 GiB`, `1.583 s/it`, `22.49 dB`) beats keeping 26 sensitive edge layers in BF16 under RTN (`2.47 GiB`, `1.717 s/it`, `21.47 dB`) in size, speed, **and** quality simultaneously.
3. **Full SnapRef compatibility**: Preserving PyTorch forward hooks in `linear_input_act` enables SnapRef Anima and SnapRef Moss to run seamlessly on FITQ checkpoints with **2–9 GiB lower system RAM**.
