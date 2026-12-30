# ComfyUI-FITQ

[English](README.md) | 한국어

Diffusion Transformer(DiT)와 텍스트 인코더를 위한 **FITQ 1.0 · FITQ 2.0**(Fewest-Instruction Trellis Quantization, `0.5–6.0 bpw`) ComfyUI 독립 커스텀 노드, SM80/SM86+ CUDA 추론 커널, GPU Tail-Biting Trellis 인코더, Block LDLQ / GPTAQ 오프라인 양자화기입니다. **ComfyUI 코어 코드를 단 한 줄도 수정하지 않고** 동작하며 **SnapRef**, 일반 LoRA, 그리고 **[ComfyUI-MAGI2-FITQ](https://github.com/IHaBiS02/ComfyUI-MAGI2-FITQ)**를 완벽하게 지원합니다.

## 주요 특징

- **표준 FITQ 1.0 & FITQ 2.0 코덱 지원**:
  - **FITQ 2.0 (`fq0p5`, `fq0p75`, `fq1`, `fq1p25`, `fq1p5`, `fq1p75`, `fq2`, `fq2p5`, `fq3`, `fq3p5`, `fq4`, `fq4p5`, `fq5`, `fq5p5`, `fq6`)**: **`0.5 bpw` ~ `6.0 bpw`** 15종 코드, Container v2(`container_v2.py`, float-free `weights_sha256`, 선택적 Block-128 A8 활성화 양자화 `--a8-block-size 128`), 멀티 스타트 시프트(`--starts 1|2|4`), SM80/SM86+ NVRTC 추론 커널(`fitq_kernels_v2.cu`), GPU 트렐리스 인코더(`fitq_encoder_v2.cu` + 고빔 `fitq_encoder_v2_hibeam.cu`), 2-Point 민감도 기반 정확 DP 자동 비트 배정 솔버, 전체 적합성 테스트(`tests/test_fitq2_conformance.py`) 포함.
  - **FITQ 1.0 (`t2`, `t2p5`, `t3`, `t3p5`, `t4`, `t5`, `t6`)**: 공식 FITQ 1.0 §6.8 테스트 벡터 19종 100% 일치.
- **`nvcc` 없는 Linux · Windows 네이티브 SM80/SM86+ CUDA 런타임**: PyTorch 내장 `libnvrtc`로 `.cu` 커널을 직접 CUBIN으로 컴파일하고 순수 Python `ctypes` CUDA Driver API로 실행합니다(**Windows에서 Visual Studio·`g++`·`nvcc` 불필요**, Linux에서는 `ptxas`/C++ 확장 경로도 지원, 그 외 플랫폼은 PyTorch eager 폴백). **Zero-Centre SWAR INT8 디코드(`t3p5`/`t4` 및 FITQ 2.0 zero-centre 코드) + `comfy_kitchen` CUTLASS INT8 직결(`cutlass_int8_dequant` / `cutlass_int8_dequant_residual` / `cutlass_int8_dequant_rank1(_residual)`)**, 벡터화 `uint4` BF16 residual 에필로그(`v8`), 3-stage `cp.async` `128×256` 1×8-워프 `fitq_gemm_sm86_*_wide` 폴백으로 RTX 3050 4GB 노트북 GPU에서 **32~40.7 TOPS**를 달성하고, **MOSS-Image(`75.84s` vs `76.00s`), Krea2 Turbo(`56.56s` vs `64.89s`, `-12.8%`), MOSS SnapRef(`103.31s` vs `106.17s`)에서 INT8-ConvRot과 동등하거나 더 빠른 속도로 파일 크기를 40~51% 절감**했습니다.
- **ComfyUI 네이티브 `W3A8 / W4A8 / W5A8 / W6A8 + ConvRot-LDLQ` 양자화기 (`scripts/quantize_w4a8_ldlq.py`)**: 순정 ComfyUI의 `AsymW4A8Int8Layout` 포맷(추론 시 커스텀 노드 불필요!)을 100% 유지하면서 Regular-Hadamard ConvRot 기저 패널-블록 LDLQ 및 선택적 GPTAQ 시프트를 적용해, 속도 손실 0%로 RTN 대비 화질을 대폭 끌어올립니다(**MOSS-Image W4A8 `+4.49 dB` / MAE `-50.2%`**, **Krea2 Turbo W4A8 `+1.40 dB` / MAE `-25.4%`**).
- **고빔 GPU Tail-Biting Trellis 인코더 (`beam 1..2048`) + 단/양방향 Wavefront Block LDLQ / GPTAQ (`d=16`)**: 워프 비토닉 인코더(`beam <= 128`, 최대 25k tiles/s) + 256-bin 히스토그램 Top-K Fused 2-Pass NVRTC 인코더(`beam 256..2048`, 파일 크기·추론 속도 변화 없이 SQNR `+1.1~6.9 dB` 향상) + Triton 하삼각 SYRK(`~0.5×` FLOPs 헤시안 수집) + 배치 FP64 Cholesky + 양방향 Wavefront LDLQ(`H_in`+`H_out`) + 2-Point FP32 민감도 정확 DP 자동 비트 배정(`--auto-budget --target-bpw`).
- **무수정 ComfyUI · SnapRef · MAGI-2 생태계 통합**: 커스텀 노드 로드 시 `FITQLayout`과 `QUANT_ALGOS["fitq"]`를 동적 등록하고, **SnapRef Anima / SnapRef Moss**의 PyTorch forward hook을 보존하며, `linear_input_act` 퓨전 및 LoRA를 지원하고, 482B Sand.ai MAGI-2 및 Qwen3.5-27B 텍스트 인코더용 **[ComfyUI-MAGI2-FITQ](https://github.com/IHaBiS02/ComfyUI-MAGI2-FITQ)**의 FITQ 2.0 코덱·커널 백엔드로 동작합니다.
- **클라우드 / Vast.ai 33B DiT 양자화기**: **MiniMax-H3** 및 **MiniMax-H3-Image**용 샤딩 safetensors 스트리밍 양자화 스크립트 포함([docs/VASTAI_MINIMAX_H3.md](docs/VASTAI_MINIMAX_H3.md)).

## 실측 벤치마크 (RTX 3050 4GB Laptop, `rtx3050-comfy-opt` 활성화)

> 생성 이미지 나란히 비교(Anima · MOSS-Image · SnapRef · Krea2)와 SM86 커널 TOPS 상세 표는 [docs/BENCHMARKS.md](docs/BENCHMARKS.md)를 참고하세요. 사전 양자화 체크포인트는 Hugging Face [`IHaBiS`](https://huggingface.co/IHaBiS) (`Anima-FITQ`, `MOSS-Image-FITQ`, `Krea-2-FITQ`, `MiniMax-H3-FITQ`, `MiniMax-H3-Image-FITQ`, `MAGI-2-FITQ`, `MAGI-2-preview-FITQ`)에서 바로 받을 수 있습니다.

### Anima v1.1 (`896×1152`, 20 steps, CFG 4.0, `er_sde`/`simple`)
| 모델 | 파일 크기 | 평균 bpw (FITQ bpw) | KSampler (steady) | 피크 RAM | 피크 VRAM | vs BF16 PSNR / WinSSIM |
|---|---:|---:|---|---:|---:|---|
| BF16 (원본) | 3.90 GiB | 16.00 | 50.84s (`2.483 s/it`) | 9.26 GiB | 2,856 MiB | 기준 |
| INT8 ConvRot (RTN, 254블록 + 민감 26개 BF16) | 2.47 GiB | 10.14 (~8.0) | 36.57s (`1.717 s/it`) | 5.12 GiB | 2,873 MiB | 21.47 dB / 0.7943 |
| **INT8 ConvRot + LDLQ (전 280블록)** | **2.26 GiB (-215 MiB)** | **9.28 (~8.0)** | **32.55s (`1.583 s/it`)** | **4.65 GiB** | **2,775 MiB** | **22.49 dB / 0.8262 (+1.02 dB)** |
| **FITQ 2.0 Auto `4.5 bpw` LDLQ (254L, 엣지 BF16)** | **1.84 GiB (47.2%)** | **4.50 eff (`fq3..fq6`)** | **43.59s (`1.952 s/it`)** | **3.33 GiB** | **2,934 MiB** | **20.28 dB / 0.7273** |
| **FITQ 2.0 Auto `3.0 bpw` min-2.5 LDLQ (전 280L)** | **1.23 GiB (31.5%)** | **3.00 eff (`fq2p5..fq4p5`)** | **38.00s (`1.779 s/it`, BF16 대비 `-24.5%`!)** | **3.33 GiB** | **2,307 MiB** | **17.27 dB / 0.6013** *(FITQ 1.0 Ultra GPTAQ `16.78 dB` 상회)* |
| FITQ 1.0 `compact` (RTN, 280블록) | 1.38 GiB | 5.67 (3.74) | 43.94s (`2.160 s/it`) | 3.33 GiB | 2,523 MiB | 14.42 dB / 0.4773 |
| ComfyUI `W4A8` (RTN) | 1.54 GiB | 6.31 (~4.5) | 36.7s (`1.750 s/it`) | 4.35 GiB | 2,616 MiB | 18.51 dB / 0.6272 |
| **FITQ 1.0 `balanced-ldlq` (280블록)** | **1.53 GiB (39.3%)** | **6.29 (4.47)** | **38.80s (`1.856 s/it`)** | **3.33 GiB** | **2,622 MiB** | **20.15 dB / 0.7496** (`gptaq`: **20.98 dB**) |
| SnapRef Anima (`balanced-ldlq`, 16st) | 1.53 GiB | 6.29 (4.47) | 47.70s (`2.783 s/it`) | 4.83 GiB | 2,934 MiB | 18.21 dB / 0.7229 (vs INT8) |

### MOSS-Image SFT (`1024×1024`, 16 steps, CFG 2.5, `er_sde`/`simple`)
| 모델 | 파일 크기 | 평균 bpw (FITQ bpw) | KSampler (steady) | 피크 RAM | 피크 VRAM | vs BF16 PSNR / WinSSIM |
|---|---:|---:|---|---:|---:|---|
| BF16 (원본) | 9.47 GiB | 16.00 | 120.66s (`7.236 s/it`) | 25.35 GiB | 2,134 MiB | 기준 |
| INT8 ConvRot (RTN) | 5.04 GiB | 8.53 (~8.0) | 76.00s (`4.578 s/it`) | 13.44 GiB | 2,120 MiB | 29.38 dB / 0.9579 |
| INT8 ConvRot + LDLQ (168 레이어) | 5.04 GiB | 8.53 (~8.0) | 78.08s (`4.669 s/it`) | 13.24 GiB | 2,120 MiB | 28.92 dB / 0.9524 |
| FITQ `compact` (RTN) | 2.64 GiB | 4.46 (3.67) | 84.75s (`5.137 s/it`) | 11.00 GiB | 2,316 MiB | 12.10 dB / 0.4628 (vs INT8) |
| ComfyUI `W4A8` (RTN, 커스텀 노드 불필요) | 3.10 GiB | 5.24 (~4.5) | 68.78s (`4.136 s/it`) | 11.68 GiB | 2,120 MiB | 16.70 dB / 0.6859 |
| **ComfyUI `W4A8 + LDLQ` (커스텀 노드 불필요)** | **3.10 GiB** | **5.24 (~4.5)** | **73.61s (`4.162 s/it`)** | **11.66 GiB** | **2,120 MiB** | **21.19 dB / 0.7979 (RTN 대비 `+4.49 dB`)** |
| **FITQ `balanced-ldlq` / `gptaq`** | **3.01 GiB (BF16의 31.7%)** | **5.08 (4.34)** | **75.84s (`4.588 s/it`, INT8 역전!)** | **11.38–12.17 GiB** | **2,246 MiB** | **23.81 dB / 0.8788** (`gptaq`: **24.68 dB / 0.8793**) |
| SnapRef Moss (`balanced-ldlq`, 1024², SLG22, 20st) | 3.01 GiB | 5.08 (4.34) | **103.31s (`5.018 s/it`, INT8 역전!)** | **14.02 GiB** | 2,413 MiB | 캐릭터 정체성 유지 (vs BF16 RAM `-9.23 GiB`) |

### Krea2 Turbo 12.8B (`1024×1024`, 8 steps, CFG 1.0, `euler`/`simple`)
| 모델 | 파일 크기 | 평균 bpw (FITQ bpw) | KSampler (steady) | 피크 RAM | 피크 VRAM | vs INT8 PSNR / WinSSIM |
|---|---:|---:|---|---:|---:|---|
| INT8 ConvRot (anime tuned) | 13.16 GiB | 8.81 (~8.0) | 64.89s (`5.082 s/it`) | 12.87 GiB | 986 MiB | 기준 |
| **FITQ `compact-ldlq`** (anime tuned) | **6.41 GiB (-51.3%)** | **4.29 (3.66)** | **56.56s (`4.827 s/it`, `-12.8%`, INT8 역전!)** | **10.73 GiB (-2.14 GiB)** | **1,123 MiB** | **21.49 dB / 0.8140** |
| 공식 Krea2 Turbo — ComfyUI `W4A8` (RTN) | 8.21 GiB | 5.49 (~4.5) | 41.25s (`4.415 s/it`) | 15.28 GiB | 1,924 MiB | 21.69 dB / 0.7997 |
| **공식 Krea2 Turbo — ComfyUI `W4A8 + LDLQ`** | **8.21 GiB** | **5.49 (~4.5)** | **40.43s (`4.421 s/it`, 최고 속도!)** | **15.29 GiB** | **1,924 MiB** | **23.09 dB / 0.8531 (RTN 대비 `+1.40 dB`)** |
| **공식 Krea2 Turbo — FITQ `compact-ldlq`** | **6.41 GiB (-1.80 GiB)** | **4.29 (3.66)** | **43.91s (`4.698 s/it`)** | **13.45 GiB (-1.84 GiB)** | **2,044 MiB** | **22.16 dB / 0.8028** |

## 설치 방법

이 저장소를 `ComfyUI/custom_nodes/ComfyUI-FITQ`에 클론하거나 심볼릭 링크로 연결합니다:

```bash
git clone https://github.com/IHaBiS02/ComfyUI-FITQ.git ComfyUI/custom_nodes/ComfyUI-FITQ
```

ComfyUI를 재시작하면 별도 전용 노드 없이 기존 표준 **Load Diffusion Model (`UNETLoader`)** 및 **Load CLIP** 노드로 **FITQ 1.0 / FITQ 2.0** `.safetensors` 모델(DiT 및 Qwen3.5 FITQ 2.0 텍스트 인코더 포함)을 바로 불러올 수 있습니다.

## 오프라인 양자화 CLI

> 프리셋(`quality` / `balanced` / `compact` / `ultra` / `extreme`), 원본 정밀도(FP32/BF16) 보호 레이어, LDLQ 헤시안 캘리브레이션, MiniMax-H3 / H3-Image, 전체 CLI 옵션 상세 안내: **[docs/QUANTIZATION-ko.md](docs/QUANTIZATION-ko.md)** ([English](docs/QUANTIZATION.md)).

### 원커맨드 올인원 스크립트 (권장)
모델 아키텍처(`anima`, `moss`, `krea2`, `minimax_h3`, `minimax_h3_image`, 일반 DiT)를 자동 감지하고, 헤시안 수집/재사용 후 **FITQ 2.0**, **FITQ 1.0**, **INT8-ConvRot + LDLQ**, 또는 **순정 ComfyUI W3A8–W6A8 + ConvRot-LDLQ**로 한 번에 양자화합니다.

```bash
# FITQ 2.0 2-Point 민감도 자동 비트 배정 + Block LDLQ (2.0~4.5 bpw 권장)
python scripts/quantize_model.py \
    ../ComfyUI/models/diffusion_models/anima-aesthetic-v1.1.safetensors \
    models_out/anima-fitq2-auto3p0-ldlq.safetensors \
    --format fitq2 --auto-budget --target-bpw 3.0 --beam 256

# FITQ 2.0 balanced 프리셋 + 멀티 스타트 시프트
python scripts/quantize_model.py \
    ../ComfyUI/models/diffusion_models/moss_image_sft_bf16.safetensors \
    models_out/moss-fitq2-balanced-ldlq.safetensors \
    --format fitq2 --preset balanced --starts 2

# FITQ 1.0 balanced 프리셋 + 자동 헤시안 캘리브레이션 & Block LDLQ
python scripts/quantize_model.py \
    ../ComfyUI/models/diffusion_models/anima-aesthetic-v1.1.safetensors \
    models_out/anima-fitq-balanced-ldlq.safetensors

# 2-Point 민감도 자동 비트 배정 + 고빔(256..2048) NVRTC 인코더
python scripts/quantize_model.py \
    ../ComfyUI/models/diffusion_models/moss_image_sft_bf16.safetensors \
    models_out/moss-fitq-auto4p0-b512.safetensors \
    --auto-budget --target-bpw 4.0 --beam 512

# MiniMax-H3 / MiniMax-H3-Image (33B 영상+오디오 / 이미지; 단일 파일 또는 샤드 폴더 지원)
python scripts/quantize_model.py \
    /path/to/minimax_h3_image_bf16.safetensors \
    models_out/minimax-h3-image-fitq-compact-ldlq.safetensors \
    --preset compact --clip /path/to/qwen3vl_32b_text_encoder.safetensors

# INT8-ConvRot + Regular-Hadamard LDLQ
python scripts/quantize_model.py \
    ../ComfyUI/models/diffusion_models/anima-aesthetic-v1.1.safetensors \
    models_out/anima-int8convrot-ldlq.safetensors --format int8_convrot

# 순정 ComfyUI 네이티브 W4A8 / W6A8 + ConvRot-LDLQ (추론 시 커스텀 노드 불필요!)
python scripts/quantize_model.py \
    ../ComfyUI/models/diffusion_models/moss_image_sft_bf16.safetensors \
    models_out/moss-w4a8-ldlq.safetensors --format asym_w4a8_int8
# 지원 포맷: asym_w4a8_int8 (w4a8), w6a8_int8 (w6a8), w5a8_int8 (w5a8), w3a8_int8 (w3a8)
```

- **기본 지원 아키텍처 (자동 감지 + 자동 LDLQ 캘리브레이션)**: **`anima`**, **`moss`**, **`krea2`**, **`minimax_h3`**, **`minimax_h3_image`** (그 외 표준 DiT는 `generic`으로 자동 폴백; MiniMax-H3/H3-Image의 `token_refiner` 및 FP32 유지 레이어 `video_patch_proj`·`audio_patch_proj`·`final_layer`·`adaln_t_table`·`rope.inv_freq` 자동 보존)

- **프리셋별 비트 배정** (임베딩·AdaLN·Norm·출력 헤드는 항상 원본 유지):
  - `quality`: Attention `fq6`/`t6` · MLP `fq5`/`t5` (~5.3 bpw, 최고 화질)
  - `balanced` *(기본)*: Attention `fq5`/`t5` (Krea2는 `fq4`/`t4`) · MLP `fq4`/`t4` (~4.3–4.5 bpw)
  - `compact`: Attention `fq4`/`t4` · MLP `fq3p5`/`t3p5` (~3.65 bpw)
  - `ultra`: Attention `fq3`/`t3p5` · MLP `fq2p5`/`t2p5` (~2.7–2.8 bpw)
  - `extreme`: Attention `fq2p5`/`t3p5` · MLP `fq2`/`t2` (~2.2–2.45 bpw)
  - 단일 비트 고정: `--code fq4` / `--code t4` 등 지정 (헤시안 없이 빠른 RTN만 수행하려면 `--no-ldlq`; 임의의 0.5–6.0 bpw 자동 혼합정밀도는 `--format fitq2 --auto-budget --target-bpw <bpw>` 사용).

### 단계별 스크립트

```bash
# 1) 저RAM 레이어별 헤시안(X^T X) 수집
python scripts/calibrate_dit.py --arch moss \
    --model ComfyUI/models/diffusion_models/moss_image_sft_int8_convrot.safetensors \
    --out models_out/moss_sft_hessians --steps 4 --prompts 2

# 2) FITQ 2.0 (또는 FITQ 1.0) + Block LDLQ 양자화
python scripts/quantize_dit.py \
    ComfyUI/models/diffusion_models/moss_image_sft_bf16.safetensors \
    models_out/moss_image_sft-fitq2-balanced-ldlq.safetensors \
    --fitq-version 2 --preset balanced --beam 32 --rot-in-max 1024 \
    --hessians models_out/moss_sft_hessians

# 3) 선택: INT8-ConvRot + Regular-Hadamard LDLQ 양자화
python scripts/quantize_int8_convrot_ldlq.py \
    ComfyUI/models/diffusion_models/anima-aesthetic-v1.1.safetensors \
    models_out/anima-int8convrot-ldlq.safetensors \
    --hessians models_out/anima_v11_hessians

# 4) 선택: 순정 ComfyUI 네이티브 W3A8/W4A8/W5A8/W6A8 + ConvRot-LDLQ 양자화
python scripts/quantize_w4a8_ldlq.py \
    ComfyUI/models/diffusion_models/moss_image_sft_bf16.safetensors \
    models_out/moss-w4a8-ldlq.safetensors \
    --format asym_w4a8_int8 --hessians models_out/moss_sft_hessians
```

## 테스트 실행

```bash
python -m unittest discover -s tests -v
```

## 라이선스

Apache-2.0 ([LICENSE](LICENSE)). FITQ 1.0 · 2.0 포맷 사양(CC BY 4.0) 및 참조 구현(Apache-2.0) 출처 표기는 [NOTICE](NOTICE)를 참고하세요.
