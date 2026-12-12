# AGENTS.md — ComfyUI-FITQ

## Repository Purpose

**ComfyUI-FITQ** is a standalone ComfyUI custom node, SM80/SM86+ CUDA inference runtime, GPU tail-biting trellis encoder, and offline Block LDLQ quantizer implementing the **FITQ 1.0** (Fewest-Instruction Trellis Quantization) format for Diffusion Transformers (DiTs) such as **Anima**, **MOSS-Image**, **Krea2**, and **MiniMax-H3**.

Its primary design goals are:
1. **Zero edits to ComfyUI core**: Register `FITQLayout`, `QUANT_ALGOS["fitq"]`, logical shape detection, checkpoint loading/saving, SnapRef hook preservation, and general LoRA fallbacks purely through runtime hooks installed at custom-node startup.
2. **Normative FITQ 1.0 conformance**: Match every published FITQ 1.0 §6.7–6.8 bit-level specification and test vector across all 7 codes (`t2`, `t2p5`, `t3`, `t3p5`, `t4`, `t5`, `t6`).
3. **High-throughput SM80/SM86+ inference without `nvcc`**: Compile `.cu` kernels at runtime via PyTorch's bundled `libnvrtc` + Triton's `ptxas`, achieving >40 TOPS on RTX 3050 4GB Laptop (`sm_86`) via coalesced tile dequantization + `torch._int_mm` + vectorized BF16 epilogue, with automatic OOM-safe fallback to zero-buffer register-decode `fitq_gemm_sm86`.
4. **Low-VRAM / low-RAM offline DiT quantization**: Support streaming Hessian collection (`HessianDir`), FP64 reverse-Cholesky Block LDLQ, GPU tail-biting Viterbi encoding, and Regular-Hadamard INT8-ConvRot + LDLQ quantization on consumer hardware (4 GB VRAM / 30 GB RAM) as well as cloud sharded 33B DiTs.

---

## Codebase Map

| Path | Responsibility |
|---|---|
| `__init__.py` | ComfyUI custom-node entry point; calls `install_comfy_fitq()` on load. |
| `fitq_comfy/spec.py` | Normative FITQ 1.0 codec table (`CODE_SPECS`), pure-PyTorch/NumPy ring & tile decoders, sign-bit packing/unpacking. |
| `fitq_comfy/hadamard.py` | Sylvester orthonormal block Walsh-Hadamard transforms (`rot_in <= 4096`, `rot_out <= 128`). |
| `fitq_comfy/csrc/fitq_kernels.cu` | SM80+ CUDA inference kernels: `fitq_dequant_tiles_u8`, `fitq_dequant_tiles_s8_c4`, `fitq_fwht_quant_i8`, `fitq_int32_epilogue_bf16_v4`, `fitq_gemm_sm86` (`mma.sync.aligned.m16n8k32`), `fitq_inv_hadamard`. |
| `fitq_comfy/csrc/fitq_encoder.cu` | GPU 2-pass QTIP Alg. 4 tail-biting Viterbi trellis encoder for all 7 FITQ codes. |
| `fitq_comfy/cuda_rt.py` | Zero-`nvcc` NVRTC + `ptxas` + `libcuda` driver launcher and disk/memory kernel cache. |
| `fitq_comfy/ops.py` | High-level `dequantize_fitq_weight` and `fitq_linear` dispatch (hybrid `torch._int_mm` with `M % 8` padding + weakref 1-entry activation cache + OOM fallback to fused SM86 GEMM). |
| `fitq_comfy/layout.py` | ComfyUI/Comfy-Kitchen `FITQLayout` subclass and ATen op registrations (`t`, `linear`, `mm`, `addmm`, `linear_input_act`). |
| `fitq_comfy/comfy_bridge.py` | Non-invasive ComfyUI integration: checkpoint load/save, `detect_unet_config` logical shape expansion, `linear_input_act` forward-hook preservation (SnapRef), and LoRA `set_weight` / low-VRAM `resolve_cast_module_with_vbar` fallbacks. |
| `fitq_comfy/quantizer/` | Offline DiT quantizer: `dit_profiles.py` (architecture detection & mixed-precision presets), `calibrate.py` (RAM-safe `HessianDir`), `ldlq.py` (FP64 reverse-Cholesky Block LDLQ), `convert.py` (streaming `.safetensors` converter). |
| `scripts/` | CLI entry points: `quantize_model.py` (one-command all-in-one), `calibrate_dit.py`, `quantize_dit.py`, `quantize_int8_convrot_ldlq.py`, `quantize_minimax_h3.py`, `vastai_minimax_h3.sh`. |
| `tests/` | Unit test suite (`test_spec_conformance.py`, `test_cuda_gemm.py`, `test_encoder_roundtrip.py`, `test_comfy_integration.py`) + E2E benchmark scripts (`bench_dit_e2e.py`, `bench_moss_snapref.py`). |
| `docs/` | Quantization & presets guides (`QUANTIZATION.md`, `QUANTIZATION-ko.md`), benchmarks & visual comparisons (`BENCHMARKS.md`, `images/*.webp`), Vast.ai 33B guide (`VASTAI_MINIMAX_H3.md`). |

---

## Engineering Invariants (Do Not Break)

1. **Never edit host `ComfyUI/` or `rtx3050-comfy-opt/`**: All host integration must remain inside `fitq_comfy/comfy_bridge.py`.
2. **Preserve FITQ 1.0 §6.7–6.8 conformance**:
   - Weight arithmetic is left-to-right FP32: `((float)q - (float)centre) * (float)unit * s_row`.
   - All 19 published §6.8 conformance vectors (`test_spec_conformance.py`) must pass in both Python and CUDA.
3. **Do not confuse Sylvester vs. Regular Hadamard**:
   - **FITQ 1.0** uses **Sylvester** Walsh-Hadamard transforms (`fitq_comfy/hadamard.py`, power-of-2 block sizes).
   - **Comfy-Kitchen INT8-ConvRot** (`scripts/quantize_int8_convrot_ldlq.py`) uses **Regular Hadamard** (`H_4` Kronecker powers, power-of-4 block sizes). Never mix the two bases when rotating Hessians.
4. **Keep low-VRAM / low-RAM safety**:
   - Never materialize all layer Hessians in RAM at once; stream through `HessianDir` and fall back to CPU Cholesky when `K` exceeds safe VRAM bounds (e.g., `K=16384`).
   - Hybrid `_int_mm` path must always keep its OOM fallback to zero-buffer `fitq_gemm_sm86` and pad `M % 8 != 0` cleanly.
   - Guard `K <= 65536` for int32 accumulators.
5. **Preserve PyTorch hooks and LoRA fallbacks**:
   - `linear_input_act` must route through `linear(...)` when local or global forward/pre-hooks exist (required for SnapRef Anima & SnapRef Moss).
   - `FITQLayout.quantize` is intentionally offline-only; `comfy_bridge.py` must keep `set_weight` and low-VRAM `resolve_cast_module_with_vbar` working with patched float weights and clean restoration of packed `QuantizedTensor` backups.
6. **Repository hygiene**:
   - Never commit `.safetensors` models, Hessian `.pt` files, `models_out/`, `results/`, `.cache/`, or API keys.
   - Maintain accurate third-party attribution in `NOTICE` (FITQ 1.0 spec & §6.8 vectors: CC BY 4.0, Copyright 2026 Morrowmake; reference code: Apache-2.0).

---

## Verification Commands

```bash
# Run full unit test suite (25 tests: spec conformance, SM86 CUDA GEMM, Viterbi/LDLQ, ComfyUI/SnapRef/LoRA)
TRITON_CACHE_DIR=/tmp/triton_cache python -m unittest discover -s tests -v

# Check one-command quantizer CLI
python scripts/quantize_model.py --help
```
