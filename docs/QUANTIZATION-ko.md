# 양자화 및 프리셋 가이드

> English version: [QUANTIZATION.md](QUANTIZATION.md)

`ComfyUI-FITQ`는 **FITQ 1.0**(3~6비트 tail-biting 트렐리스 양자화 + **Block LDLQ**)과 **INT8-ConvRot + Regular-Hadamard LDLQ**를 모두 지원하는 오프라인 양자화 툴체인을 제공합니다.

---

## 1. 원커맨드 빠른 시작 (`scripts/quantize_model.py`)

`scripts/quantize_model.py`는 DiT 아키텍처를 자동 감지한 뒤, 저RAM 방식으로 레이어별 활성값 헤시안(`X^T X`)을 수집해 LDLQ를 적용하고, 텐서 단위 스트리밍으로 ComfyUI용 `.safetensors` 체크포인트를 생성합니다.

```bash
# Anima BF16 -> FITQ balanced + 자동 LDLQ
python scripts/quantize_model.py \
    ../ComfyUI/models/diffusion_models/anima-aesthetic-v1.1.safetensors \
    models_out/anima-fitq-balanced-ldlq.safetensors

# MOSS-Image BF16 -> FITQ quality (t6 Attn / t5 MLP) + LDLQ (기존 헤시안 재사용)
python scripts/quantize_model.py \
    ../ComfyUI/models/diffusion_models/moss_image_sft_bf16.safetensors \
    models_out/moss-fitq-quality-ldlq.safetensors \
    --preset quality --hessians models_out/moss_sft_hessians

# Krea-2 BF16 -> FITQ compact + LDLQ (저RAM 환경에서 INT8 체크포인트로 캘리브레이션)
python scripts/quantize_model.py \
    ../ComfyUI/models/diffusion_models/krea2_turbo_bf16.safetensors \
    models_out/krea2-fitq-compact-ldlq.safetensors \
    --preset compact --calib-model ../ComfyUI/models/diffusion_models/krea2_turbo_int8_convrot.safetensors

# MiniMax-H3 / MiniMax-H3-Image (33B; 단일 파일 또는 샤드 HF 폴더 모두 지원)
python scripts/quantize_model.py \
    /path/to/minimax_h3_image_bf16.safetensors \
    models_out/minimax-h3-image-fitq-compact-ldlq.safetensors \
    --preset compact --clip /path/to/qwen3vl_32b_text_encoder.safetensors

# 임의 DiT BF16 -> INT8-ConvRot + Regular-Hadamard LDLQ (ComfyUI 네이티브 포맷)
python scripts/quantize_model.py \
    ../ComfyUI/models/diffusion_models/anima-aesthetic-v1.1.safetensors \
    models_out/anima-int8convrot-ldlq.safetensors \
    --format int8_convrot

# 헤시안 캘리브레이션 없이 빠른 RTN 양자화
python scripts/quantize_model.py \
    /path/to/any_dit_bf16.safetensors \
    models_out/any_dit-fitq-balanced-rtn.safetensors \
    --preset balanced --no-ldlq
```

---

## 2. 프리셋 및 비트 배정

모든 스크립트(`quantize_model.py`, `quantize_dit.py`, `quantize_minimax_h3.py`)는 [fitq_comfy/quantizer/dit_profiles.py](../fitq_comfy/quantizer/dit_profiles.py)의 프리셋 정의를 공통으로 사용합니다.

| 프리셋 | Attention 코드 | MLP / FFN 코드 | 평균 비트율 (양자화 레이어) | 추천 용도 |
|---|---|---|---|---|
| **`quality`** | `t6` (6.0비트) | `t5` (5.0비트) | ~5.3 bpw | 최고 화질, 높은 CFG / SnapRef 구도 일치도 중시 |
| **`balanced`** *(기본)* | `t5` (5.0비트; Krea-2는 `t4`) | `t4` (4.0비트) | ~4.3–4.5 bpw | 2B–12B DiT에서 용량 대비 화질 균형 최적 |
| **`compact`** | `t4` (4.0비트) | `t3p5` (3.5비트) | ~3.65 bpw | 12B–33B 대형 DiT (Krea-2, MiniMax-H3)용 |
| **`ultra`** | `t3p5` (3.5비트) | `t2p5` (2.5비트) | ~2.8 bpw | 초저용량 VRAM/RAM 절감 (`t3` 대비 인코딩 4배 빠름) |
| **`extreme`** | `t3p5` (3.5비트) | `t2` (2.0비트) | ~2.45 bpw | 극한 압축 / 2비트 MLP 실험 (`t3` 대비 인코딩 16배 빠름) |

### 모델별 예상 용량

| 모델 (BF16 원본) | `quality` (~5.3 bpw) | `balanced` (~4.35 bpw) | `compact` (~3.65 bpw) | `ultra` (~3.15 bpw) | `int8_convrot` (8 bpw) |
|---|---:|---:|---:|---:|---:|
| **Anima** (3.90 GiB) | ~1.8 GiB | **1.53 GiB** | ~1.3 GiB | ~1.1 GiB | **2.26 GiB** |
| **MOSS-Image** (9.47 GiB) | ~3.6 GiB | **3.01 GiB** | ~2.6 GiB | ~2.3 GiB | **5.04 GiB** |
| **Krea-2** (24.48 GiB) | ~8.2 GiB | ~6.4 GiB | **~5.9 GiB** | ~5.2 GiB | **12.57 GiB** |
| **MiniMax-H3 / H3-Image** (66 GiB) | ~22.5 GiB | ~18.5 GiB | ~16.0 GiB | ~14.0 GiB | ~34.0 GiB |

### 단일 비트 고정 및 인코더 세부 설정

- **단일 코드 강제 지정**: `--preset` 대신 `--code <이름>` (`t2`, `t2p5`, `t3`, `t3p5`, `t4`, `t5`, `t6`)을 주면 모든 양자화 대상 레이어를 하나의 코드로 고정합니다.
- **비터비 빔 폭 (`--beam`)**: 기본값 `32`(빠르고 SQNR 거의 최적), `64` 지정 시 인코딩 시간이 약 2배 늘어나지만 SQNR이 약 +0.1~0.2 dB 더 올라갑니다.
- **입력 아다마르 회전 (`--rot-in-max`)**: 기본값 `1024`. 각 레이어 `K` 차원의 2의 거듭제곱 약수 중 `rot_in_max` 이하 최대값을 자동 선택합니다(예: `K=5376` → `256`, `K=8192` → `1024`).

---

## 3. 지원 아키텍처 및 원본 정밀도 보호 레이어

| 아키텍처 | 자동 감지 키 시그니처 | 자동 LDLQ 캘리브레이션 | 주요 양자화 블록 |
|---|---|---|---|
| **`anima`** | `llm_adapter.blocks.0.cross_attn.q_proj.weight` | 지원 (`qwen_3_06b_base`) | `blocks.0..27` (`self_attn`, `cross_attn`, `mlp`) |
| **`moss`** | `shared_block_modulation.weight` + `layers.0.proj.ffn_up_gate.weight` | 지원 (`qwen3.5_9b`) | `layers.0..41` (`qkv`, `o`, `ffn_up_gate`, `ffn_down`) |
| **`krea2`** | `txtfusion.projector.weight` | 지원 (`qwen3vl_4b`) | `blocks.0..27` (`attn.*`, `mlp.*`) |
| **`minimax_h3`** | `video_patch_proj.weight` + `condition_proj.weight` + `audio_patch_proj.weight` | 지원 (`CLIPType.MINIMAX`, `--clip`) | `blocks.0..49` (`qkv_proj`, `out_proj`, `to_gate_compress`, `fc1`, `fc2`) |
| **`minimax_h3_image`** | `video_patch_proj.weight` + `condition_proj.weight` (`audio_patch_proj` 없음) | 지원 (`CLIPType.MINIMAX`, `--clip`) | `blocks.0..49` (`qkv_proj`, `out_proj`, `to_gate_compress`, `fc1`, `fc2`) |
| **`generic`** | 그 외 표준 DiT 자동 폴백 | 수동 `--hessians` 또는 `--no-ldlq` | `blocks`, `layers`, `transformer_blocks`, `double_blocks`, `single_blocks`, `joint_blocks` |

### 특정 레이어의 원본 정밀도를 보존하는 이유

1. **FP32 유지 레이어 (BF16 다운캐스트 없이 `F32` 그대로 보존)**:
   - 입출력 패치 프로젝션(`video_patch_proj`, `audio_patch_proj`), 출력 헤드(`final_layer.video_out`, `final_layer.audio_out`, 특히 MiniMax-H3의 PDD 잔차 헤드), RoPE 주파수(`rope.inv_freq`), 시간 임베딩/커브 테이블(`time_embedder`, `adaln_t_table`, 커브 모드 `adaln_proj`).
   - BF16은 유효숫자 가수부가 7비트(`eps ≈ 0.0078`)뿐이라, 긴 시퀀스 위치 위상이나 VAE 경계 출력에 쓰면 색 틀어짐·노이즈가 발생합니다. 반면 전체 파라미터 비중은 **1% 미만**이라 압축률 손해가 거의 없습니다.
2. **비양자화 제어·텍스트 리파이너 레이어 (`BF16` 유지)**:
   - 텍스트 임베딩 번역 블록(`token_refiner`, `llm_adapter`, `condition_proj`, `txtfusion`)은 프롬프트당 1번만 돌지만 뒤의 전체 DiT 블록 지시 해석을 좌우합니다.
   - 변조·게이트(`adaln_proj`, `adaln_modulation`, `shared_block_modulation`)와 정규화(`norm*`, `q_norm`, `k_norm`)는 블록 출력 전체에 곱해지므로 작은 오차도 크게 증폭됩니다.
   - 차원 조건: FITQ는 `N % 16 == 0, K % 32 == 0`, INT8-ConvRot은 `K % 256 == 0`인 2D `Linear`만 양자화하며, Conv2d/3d나 3D MoE 텐서는 자동으로 원본을 유지합니다.

---

## 4. 헤시안 캘리브레이션 및 LDLQ (`scripts/calibrate_dit.py`)

Block LDLQ(FITQ)와 Regular-Hadamard LDLQ(INT8-ConvRot)는 레이어별 입력 공분산 행렬 `H = X^T X`를 이용해, 회전 기저에서 발생하는 양자화 오차를 아직 양자화하지 않은 열로 보상합니다.

```bash
# 저RAM 레이어별 헤시안 디렉토리(HessianDir) 수집
python scripts/calibrate_dit.py \
    --arch moss \
    --model ../ComfyUI/models/diffusion_models/moss_image_sft_int8_convrot.safetensors \
    --out models_out/moss_sft_hessians \
    --steps 4 --prompts 2

# MiniMax-H3-Image 캘리브레이션 (텍스트 인코더 경로 직접 지정)
python scripts/calibrate_dit.py \
    --arch minimax_h3_image \
    --model /path/to/minimax_h3_image_bf16.safetensors \
    --clip /path/to/qwen3vl_32b_text_encoder.safetensors \
    --out models_out/minimax_h3_image_hessians \
    --steps 4 --prompts 2 --blocks-per-pass 1
```

- **저RAM 분할 수집**: `--blocks-per-pass` 단위로 블록을 나눠 수집하고, 동일 입력을 공유하는 투영(`k_proj`/`v_proj` → `q_proj`, `wk`/`wv`/`gate` → `wq`, `mlp.up` → `mlp.gate`)은 중복 저장을 건너뛰어 RAM과 디스크를 절약합니다.
- **여유 VRAM 기반 GPU 가속**: `4 * K^2 + 256 MiB`가 여유 VRAM에 들어가면 GPU에서 `X^T X`를 누적하고, 부족한 경우(예: 4GB GPU에서 큰 `K`) 자동으로 CPU 폴백합니다.
- **기타(`generic`) 아키텍처**: `fitq_comfy.quantizer.calibrate.collect_hessians(model)`과 `save_hessian_dir(hessians, out_dir)`로 헤시안을 저장한 뒤 `quantize_model.py --hessians <out_dir>`로 넘기면 LDLQ가 그대로 적용됩니다.

---

## 5. 개별 스크립트 및 클라우드(Vast.ai) 파이프라인

| 스크립트 | 역할 |
|---|---|
| [scripts/quantize_model.py](../scripts/quantize_model.py) | 통합 원커맨드 CLI (캘리브레이션 + FITQ / INT8-ConvRot, 단일 파일/샤드 폴더 모두 지원) |
| [scripts/calibrate_dit.py](../scripts/calibrate_dit.py) | 단독 저RAM 헤시안(`X^T X`) 수집기 |
| [scripts/quantize_dit.py](../scripts/quantize_dit.py) | 단독 단일 파일 FITQ 1.0 스트리밍 변환기 |
| [scripts/quantize_int8_convrot_ldlq.py](../scripts/quantize_int8_convrot_ldlq.py) | 단독 단일 파일 INT8-ConvRot (group=256) + LDLQ 변환기 |
| [scripts/quantize_minimax_h3.py](../scripts/quantize_minimax_h3.py) | 33B MiniMax-H3 / H3-Image용 샤드/단일 스트리밍 변환기 (`--dry-run`, `--sharded` 지원) |
| [scripts/vastai_minimax_h3.sh](../scripts/vastai_minimax_h3.sh) | Vast.ai 클라우드 GPU 원클릭 다운로드·양자화 실행 스크립트 |

### Vast.ai 클라우드 실행 예시 (MiniMax-H3 / H3-Image)

```bash
# 드라이런: 레이어별 배정 및 정확한 예상 용량 미리 확인 (인코딩 없음)
python scripts/quantize_minimax_h3.py \
    /workspace/MiniMax-H3-Image /workspace/out.safetensors \
    --preset quality --dry-run

# Vast.ai 원클릭 실행 (h3-image | h3-video, fitq | int8_convrot, quality | balanced | compact | ultra)
MODEL=h3-image FORMAT=fitq PRESET=compact BEAM=32 bash scripts/vastai_minimax_h3.sh
MODEL=h3-video FORMAT=fitq PRESET=quality BEAM=64 bash scripts/vastai_minimax_h3.sh
```

---

## 6. 주요 CLI 옵션 (`scripts/quantize_model.py`)

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--format` | `fitq` | 출력 포맷: `fitq` 또는 `int8_convrot` |
| `--preset` | `balanced` | FITQ 프리셋: `quality`, `balanced`, `compact`, `ultra` |
| `--code` | *(없음)* | 모든 양자화 대상 레이어에 단일 FITQ 코드(`t2`~`t6`) 고정 |
| `--beam` | `32` | FITQ 비터비 빔 폭 (`1..128`; `32` 빠름, `64` 최고 품질) |
| `--rot-in-max` | `1024` | 입력 아다마르 회전 최대 블록 크기 |
| `--rot-out` | `1` | 출력 아다마르 회전 블록 크기 (2의 거듭제곱, 최대 128) |
| `--hessians` | *(자동)* | LDLQ용 헤시안 디렉토리 경로 (있으면 재사용, 없으면 생성) |
| `--no-ldlq` | `False` | 헤시안 캘리브레이션을 건너뛰고 RTN으로만 양자화 |
| `--clip` | *(자동)* | 캘리브레이션에 사용할 텍스트 인코더 `.safetensors` 경로 직접 지정 |
| `--calib-model` | *(원본)* | 저RAM 호스트에서 캘리브레이션만 가벼운 체크포인트(예: INT8)로 실행 |
| `--calib-steps` / `--calib-prompts` | `4` / `2` | 캘리브레이션 스텝 수 및 프롬프트 개수 |
| `--blocks-per-pass` | `0` *(자동)* | 캘리브레이션 패스당 최대 누적 블록 수 |
| `--protect-anima-edges` | `False` | `int8_convrot` 모드에서 Anima 첫/마지막 블록 및 초반 MLP를 BF16 유지 |
| `--sharded` | `False` | 단일 파일 대신 HuggingFace 샤드 디렉토리로 저장 |
