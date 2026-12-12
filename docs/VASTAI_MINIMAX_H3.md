# Vast.ai에서 MiniMax-H3 / MiniMax-H3-Image (33B DiT) 양자화 가이드

33B DiT 모델은 원본 BF16 기준 약 **62~66 GB**라 로컬 4GB 노트북 대신 Vast.ai 클라우드 GPU에서 1회 양자화 후 결과 파일(`~14~19 GiB`)만 내려받는 것이 가장 빠르고 저렴합니다.

## 1. 추천 Vast.ai 인스턴스 스펙
| 항목 | 최소 권장 | 추천 (가성비 최고) |
|---|---|---|
| **GPU** | RTX 4090 (24 GB) / A100 40 GB | **RTX 4090 / RTX 5090 / H100 80 GB** (SM80~SM120 자동 NVRTC 컴파일) |
| **시스템 RAM** | 16 GB+ (스트리밍 변환이라 < 8 GB만 사용) | 32 GB+ |
| **디스크 (NVMe)** | **120 GB+** (원본 66 GB + 출력 16~20 GB + 임시 버퍼) | **150 GB** |
| **예상 변환 시간 (RTN, `beam=32`)** | RTX 4090: 약 **15~22분** | H100 80 GB: 약 **6~10분** |
| **예상 비용** | ~$0.15 ~ $0.35 | ~$0.25 ~ $0.50 |

> **참고**: `comfyui-fitq`는 `nvcc` 없이 PyTorch 내장 `libnvrtc` + Triton `ptxas`로 실행 GPU의 아키텍처(`sm_80`/`sm_86`/`sm_89`/`sm_90`)에 맞춰 자동으로 커널을 컴파일하므로 일반 PyTorch 2.4+ CUDA 도커 이미지에서 그대로 동작합니다.

## 2. 예상 출력 용량 (33B DiT 기준)
- **원본 BF16**: ~61.5 GiB
- **FITQ `balanced`** (`t5` Attn + `t4` MLP, 첫/끝 블록 BF16 보존): **~18.5 GiB** (30 GiB RAM PC 상주 가능)
- **FITQ `compact`** (`t4` Attn + `t3.5` MLP, 첫/끝 블록 BF16 보존): **~16.0 GiB**
- **FITQ `ultra`** (`t3.5` Attn + `t3` MLP): **~14.0 GiB**
- **INT8 ConvRot** (`--format int8_convrot`): **~32~34 GiB**

## 3. 실행 방법 (원클릭)
1. Vast.ai 인스턴스 접속 후 `comfyui-fitq` 폴더를 업로드(`scp` 또는 `git clone`)합니다.
2. HuggingFace 로그인(필요 시 `export HF_TOKEN=hf_...`) 후 실행:

```bash
# MiniMax-H3-Image -> 단일 ComfyUI용 FITQ compact (~16 GiB)
MODEL=h3-image FORMAT=fitq PRESET=compact BEAM=32 bash scripts/vastai_minimax_h3.sh

# MiniMax-H3 (Video+Audio) -> FITQ balanced (~18.5 GiB, 최고 화질 beam=64)
MODEL=h3-video FORMAT=fitq PRESET=balanced BEAM=64 bash scripts/vastai_minimax_h3.sh

# HuggingFace 샤딩 폴더 구조 그대로 출력하고 싶을 때
MODEL=h3-image FORMAT=fitq PRESET=compact SHARDED=1 bash scripts/vastai_minimax_h3.sh

# 먼저 레이어 매핑과 정확한 용량만 확인 (GPU 미사용, 5초)
python3 scripts/quantize_minimax_h3.py /workspace/minimax_h3_work/src/h3-image out.safetensors \
    --preset compact --dry-run
```

## 4. (선택) LDLQ 보정 적용
Hessian 디렉토리(`HessianDir` 포맷, `scripts/calibrate_dit.py` 또는 커스텀 캘리브레이션으로 생성)를 준비한 경우 `HESSIANS_DIR`만 넘기면 자동으로 Block LDLQ가 활성화됩니다:

```bash
HESSIANS_DIR=/workspace/h3_hessians MODEL=h3-image PRESET=balanced \
    bash scripts/vastai_minimax_h3.sh
```

## 5. 결과 파일 로컬로 가져오기
```bash
# 1) HuggingFace 비공개 리포에 고속 업로드 후 로컬 다운로드 (가장 빠름)
huggingface-cli upload <your-id>/minimax-h3-fitq /workspace/minimax_h3_work/out/ --private

# 2) 또는 scp / rsync로 직접 전송
scp -P <PORT> root@<HOST>:/workspace/minimax_h3_work/out/minimax-h3-image-fitq-compact.safetensors ./
```
