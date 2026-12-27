// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 IHaBiS02 / comfyui-fitq contributors
// FITQ 1.0 decoding and SM86 inference. Compiled by NVRTC.
// Implements the FITQ 1.0 codec constants and decoding specification from
// Morrowmake/fitq FORMAT.md (Copyright 2026 Morrowmake, CC BY 4.0).
typedef unsigned int uint32_t;
typedef unsigned short uint16_t;
typedef unsigned char uint8_t;

template<int Code>
struct Spec {
    static constexpr int words = 16 + 4 * Code + (Code > 4 ? 4 * (Code - 4) : 0);
    static constexpr int stride = Code < 3 ? 8 + 2 * Code : Code == 3 ? 6 : 8;
    static constexpr int state_bits = Code == 3 ? 24 : 32;
    static constexpr int fine_bits = Code < 3 ? 0 : Code <= 4 ? 2 : Code - 2;
    static constexpr float centre = (Code < 3 ? 32347 : Code == 3 ? 5376 :
                                     Code == 4 ? 7296 : Code == 5 ? 29312 : 28800) / 256.0f;
};

__device__ __forceinline__ uint32_t phase_constant(
    int phase, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    return phase & 2 ? (phase & 1 ? d : c) : (phase & 1 ? b : a);
}

template<int Bits>
__device__ __forceinline__ uint32_t fine_word(const uint32_t* words, int step) {
    if constexpr (Bits == 2) {
        return (words[step / 4] >> (2 * (step % 4))) & 0x03030303u;
    } else if constexpr (Bits == 4) {
        return (words[step / 2] >> (4 * (step % 2))) & 0x0F0F0F0Fu;
    } else {
        const uint32_t* group = words + 3 * (step / 8);
        int s = step % 8;
        if (s < 6) return (group[s / 2] >> (3 * (s % 2))) & 0x07070707u;
        if (s == 6) return ((group[0] >> 6) & 0x03030303u) | ((group[1] >> 4) & 0x04040404u);
        return ((group[1] >> 7) & 0x01010101u) | ((group[2] >> 5) & 0x06060606u);
    }
}

template<int Code>
__device__ __forceinline__ uint32_t decode_k0(int step) {
    if constexpr (Code < 3)
        return phase_constant(step, 0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu);
    return phase_constant(step, 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u);
}

__device__ __forceinline__ uint32_t decode_k1(int step) {
    return phase_constant(step, 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u);
}

template<int Code>
__device__ __forceinline__ uint32_t decode_value(
    uint32_t state, uint32_t k0, uint32_t k1, uint32_t fine) {
    uint32_t a = state * k0;
    if constexpr (Code < 3) {
        return (a & 0x87878787u) * 17u + a;
    } else {
        constexpr uint32_t mask = 0x0F0F0F0Fu;
        uint32_t coarse = (a & mask) + ((a >> 4) & mask);
        if constexpr (Code != 3) coarse += (state * k1) & mask;
        if constexpr (Code <= 4) return coarse + (fine << 2);
        if constexpr (Code == 5) return (coarse << 2) + ((fine << 3) - fine);
        return (coarse << 2) + ((fine << 1) + fine);
    }
}

template<int Code, bool Tile>
__device__ __forceinline__ uint32_t decode_step(const uint32_t* words, int step, int steps) {
    using S = Spec<Code>;
    int ring_bits = steps * S::stride;
    int start = (step + 1) * S::stride - S::state_bits;
    if (start < 0) start += ring_bits;
    int index = start / 32;
    int shift = start % 32;
    uint32_t state;
    if constexpr (Tile) {
        int next = index + 1 == ring_bits / 32 ? 0 : index + 1;
        state = __funnelshift_lc(words[next], words[index], shift);
        state >>= 32 - S::state_bits;
    } else {
        // Short rings wrap at their final data bit, which can precede word padding.
        state = 0;
        for (int bit = 0; bit < S::state_bits; ++bit) {
            int pos = start + bit;
            if (pos >= ring_bits) pos -= ring_bits;
            state = (state << 1) | ((words[pos / 32] >> (31 - pos % 32)) & 1u);
        }
    }
    uint32_t fine = 0;
    if constexpr (Code >= 3)
        fine = fine_word<S::fine_bits>(words + (ring_bits + 31) / 32, step);
    return decode_value<Code>(state, decode_k0<Code>(step), decode_k1(step), fine);
}

template<int Code>
__device__ __forceinline__ uint32_t center_s8(uint32_t word) {
    // Overflow-free SWAR centering of 4 uint8 codes into signed int8:
    //   t3p5: q in [0, 42],  centre=21.0  -> q - 21 in [-21, 21]      (exact zero-centre, scale 1.0)
    //   t4:   q in [0, 57],  centre=28.5  -> 2*q - 57 in [-57, 57]    (exact zero-centre, scale 0.5)
    //   t5:   q in [0, 229], centre=114.5 -> q - 115 in [-115, 114]   (rem_centre = -0.5)
    //   t6:   q in [0, 225], centre=112.5 -> q - 113 in [-113, 112]   (rem_centre = -0.5)
    //   t2..3:q in [0, 255], centre=126.35546875 -> q - 128           (rem_centre = -1.64453125)
    if constexpr (Code == 3) return (word + 0x6B6B6B6Bu) ^ 0x80808080u;
    else if constexpr (Code == 4) return ((word << 1) + 0x47474747u) ^ 0x80808080u;
    else if constexpr (Code == 5) return (word + 0x0D0D0D0Du) ^ 0x80808080u;
    else if constexpr (Code == 6) return (word + 0x0F0F0F0Fu) ^ 0x80808080u;
    else return word ^ 0x80808080u;
}

template<int Code, bool Signed = false, bool Centered = false>
__device__ void dequant(const uint32_t* streams, uint32_t* output, int cols, int nvals) {
    if (nvals == 256) {
        int step = threadIdx.x;
        int tile = blockIdx.x;
        int row = 16 * (tile / (cols / 16)) + step / 4;
        int col4 = 4 * (tile % (cols / 16)) + step % 4;
        uint32_t word = decode_step<Code, true>(streams + (long long)tile * Spec<Code>::words, step, 64);
        if constexpr (Centered) word = center_s8<Code>(word);
        else if constexpr (Signed) word ^= 0x80808080u;
        output[(long long)row * (cols / 4) + col4] = word;
    } else {
        for (int step = threadIdx.x; step < nvals / 4; step += blockDim.x) {
            output[step] = decode_step<Code, false>(streams, step, nvals / 4);
        }
    }
}

extern "C" __global__ void fitq_dequant_tiles_u8(
    const uint32_t* streams, uint32_t* output, int cols, int code, int nvals) {
    switch (code) {
        case 0: dequant<0>(streams, output, cols, nvals); break;
        case 1: dequant<1>(streams, output, cols, nvals); break;
        case 2: dequant<2>(streams, output, cols, nvals); break;
        case 3: dequant<3>(streams, output, cols, nvals); break;
        case 4: dequant<4>(streams, output, cols, nvals); break;
        case 5: dequant<5>(streams, output, cols, nvals); break;
        case 6: dequant<6>(streams, output, cols, nvals); break;
    }
}

template<int Code, bool Centered = false>
__device__ void dequant_s8_c4(const uint32_t* streams, uint32_t* output, int cols) {
    // 256 threads decode 4 adjacent K-tiles (64 cols x 16 rows = 1024B), then 64 threads emit
    // 16-byte uint4 coalesced global stores (4x fewer store instructions, 0 SMEM bank conflicts).
    __shared__ __align__(16) uint32_t smem[16][20];
    int tiles_per_row = cols / 16;
    int group = blockIdx.x;
    int tr = group / (tiles_per_row / 4);
    int tc_base = (group % (tiles_per_row / 4)) * 4;
    int tid = threadIdx.x;
    int t_local = tid >> 6;
    int step = tid & 63;
    long long tile_idx = (long long)tr * tiles_per_row + tc_base + t_local;
    uint32_t word = decode_step<Code, true>(streams + tile_idx * Spec<Code>::words, step, 64);
    word = Centered ? center_s8<Code>(word) : (word ^ 0x80808080u);
    smem[step >> 2][(t_local << 2) + (step & 3)] = word;
    __syncthreads();
    if (tid < 64) {
        int r_local = tid >> 2;
        int v4_local = tid & 3;
        int row = tr * 16 + r_local;
        int col16 = tc_base + v4_local;
        reinterpret_cast<uint4*>(output)[(long long)row * (cols / 16) + col16] =
            reinterpret_cast<const uint4*>(&smem[r_local][v4_local * 4])[0];
    }
}

// The launcher advances streams to the first packed tile row of the slice.
extern "C" __global__ void fitq_dequant_tiles_s8(
    const uint32_t* streams, uint32_t* output, int cols, int code) {
    switch (code) {
        case 0: dequant<0, true>(streams, output, cols, 256); break;
        case 1: dequant<1, true>(streams, output, cols, 256); break;
        case 2: dequant<2, true>(streams, output, cols, 256); break;
        case 3: dequant<3, true>(streams, output, cols, 256); break;
        case 4: dequant<4, true>(streams, output, cols, 256); break;
        case 5: dequant<5, true>(streams, output, cols, 256); break;
        case 6: dequant<6, true>(streams, output, cols, 256); break;
    }
}

extern "C" __global__ void fitq_dequant_tiles_s8_c4(
    const uint32_t* streams, uint32_t* output, int cols, int code) {
    switch (code) {
        case 0: dequant_s8_c4<0>(streams, output, cols); break;
        case 1: dequant_s8_c4<1>(streams, output, cols); break;
        case 2: dequant_s8_c4<2>(streams, output, cols); break;
        case 3: dequant_s8_c4<3>(streams, output, cols); break;
        case 4: dequant_s8_c4<4>(streams, output, cols); break;
        case 5: dequant_s8_c4<5>(streams, output, cols); break;
        case 6: dequant_s8_c4<6>(streams, output, cols); break;
    }
}

extern "C" __global__ void fitq_dequant_tiles_s8_centered(
    const uint32_t* streams, uint32_t* output, int cols, int code) {
    switch (code) {
        case 0: dequant<0, true, true>(streams, output, cols, 256); break;
        case 1: dequant<1, true, true>(streams, output, cols, 256); break;
        case 2: dequant<2, true, true>(streams, output, cols, 256); break;
        case 3: dequant<3, true, true>(streams, output, cols, 256); break;
        case 4: dequant<4, true, true>(streams, output, cols, 256); break;
        case 5: dequant<5, true, true>(streams, output, cols, 256); break;
        case 6: dequant<6, true, true>(streams, output, cols, 256); break;
    }
}

extern "C" __global__ void fitq_dequant_tiles_s8_centered_c4(
    const uint32_t* streams, uint32_t* output, int cols, int code) {
    switch (code) {
        case 0: dequant_s8_c4<0, true>(streams, output, cols); break;
        case 1: dequant_s8_c4<1, true>(streams, output, cols); break;
        case 2: dequant_s8_c4<2, true>(streams, output, cols); break;
        case 3: dequant_s8_c4<3, true>(streams, output, cols); break;
        case 4: dequant_s8_c4<4, true>(streams, output, cols); break;
        case 5: dequant_s8_c4<5, true>(streams, output, cols); break;
        case 6: dequant_s8_c4<6, true>(streams, output, cols); break;
    }
}

// Dtype IDs are shared with the host: 0 = fp32, 1 = fp16, 2 = bf16.
__device__ __forceinline__ float read_float(const void* ptr, long long i, int dtype) {
    float value;
    const void* address = static_cast<const uint8_t*>(ptr) + i * (dtype == 0 ? 4 : 2);
    asm("{ .reg .pred fp32, fp16; .reg .b16 bits; .reg .b32 wide;\n"
        "  setp.eq.s32 fp32, %2, 0; setp.eq.s32 fp16, %2, 1;\n"
        "  @fp32 ld.global.f32 %0, [%1];\n"
        "  @!fp32 ld.global.b16 bits, [%1];\n"
        "  @fp16 cvt.f32.f16 %0, bits;\n"
        "  setp.eq.s32 fp16, %2, 2;\n"
        "  @fp16 cvt.u32.u16 wide, bits;\n"
        "  @fp16 shl.b32 wide, wide, 16;\n"
        "  @fp16 mov.b32 %0, wide; }"
        : "=f"(value) : "l"(address), "r"(dtype) : "memory");
    return value;
}

__device__ __forceinline__ void write_float(void* ptr, long long i, int dtype, float value) {
    void* address = static_cast<uint8_t*>(ptr) + i * (dtype == 0 ? 4 : 2);
    asm volatile("{ .reg .pred fp32, fp16, bf16; .reg .b16 bits;\n"
                 "  setp.eq.s32 fp32, %2, 0; setp.eq.s32 fp16, %2, 1; setp.eq.s32 bf16, %2, 2;\n"
                 "  @fp16 cvt.rn.f16.f32 bits, %1; @bf16 cvt.rn.bf16.f32 bits, %1;\n"
                 "  @fp32 st.global.f32 [%0], %1; @!fp32 st.global.b16 [%0], bits; }"
                 :: "l"(address), "f"(value), "r"(dtype) : "memory");
}

__device__ __forceinline__ float signed_value(float x, const uint8_t* signs, int col) {
    return signs && ((signs[col / 8] >> (col % 8)) & 1) ? -x : x;
}

__device__ void fwht(float* data, int size, int block) {
    for (int width = 1; width < block; width *= 2) {
        for (int pair = threadIdx.x; pair < size / 2; pair += blockDim.x) {
            int lo = 2 * pair - (pair & (width - 1));
            int hi = lo + width;
            float a = data[lo], b = data[hi];
            data[lo] = a + b;
            data[hi] = a - b;
        }
        __syncthreads();
    }
}

// Each aligned run of 32 logical elements occupies a cyclic permutation of banks.
__device__ __forceinline__ int fwht_index(int i) {
    return i + (i >> 5);
}

__device__ __forceinline__ void store_fwht(
    float* data, float* scratch, int i, float value, float norm, float& amax) {
    if (scratch) scratch[i] = value * norm;
    else data[fwht_index(i)] = value;
    amax = fmaxf(amax, fabsf(value));
}

__device__ __forceinline__ void fwht_quant_stages(
    float* data, float* scratch, int size, int rot, float norm, float& amax) {
    int width = 32;
    // Keep the radix-2 operation order while holding two stages in registers.
    for (; 2 * width < rot; width *= 4) {
        bool final = 4 * width == rot;
        for (int group = threadIdx.x; group < size / 4; group += blockDim.x) {
            int i = 4 * group - 3 * (group & (width - 1));
            int j = i + width, k = j + width, l = k + width;
            float a = data[fwht_index(i)], b = data[fwht_index(j)];
            float c = data[fwht_index(k)], d = data[fwht_index(l)];
            float ab_sum = a + b, ab_diff = a - b;
            float cd_sum = c + d, cd_diff = c - d;
            if (final) {
                store_fwht(data, scratch, i, ab_sum + cd_sum, norm, amax);
                store_fwht(data, scratch, j, ab_diff + cd_diff, norm, amax);
                store_fwht(data, scratch, k, ab_sum - cd_sum, norm, amax);
                store_fwht(data, scratch, l, ab_diff - cd_diff, norm, amax);
            } else {
                data[fwht_index(i)] = ab_sum + cd_sum;
                data[fwht_index(j)] = ab_diff + cd_diff;
                data[fwht_index(k)] = ab_sum - cd_sum;
                data[fwht_index(l)] = ab_diff - cd_diff;
            }
        }
        if (!final) __syncthreads();
    }
    if (width < rot) {
        for (int pair = threadIdx.x; pair < size / 2; pair += blockDim.x) {
            int lo = 2 * pair - (pair & (width - 1));
            int hi = lo + width;
            float a = data[fwht_index(lo)], b = data[fwht_index(hi)];
            store_fwht(data, scratch, lo, a + b, norm, amax);
            store_fwht(data, scratch, hi, a - b, norm, amax);
        }
    }
}

// A packed halfword pair is loaded by the even lane and shared with its neighbor.
__device__ __forceinline__ float read_warp_input(
    const void* x, long long row, int col, int K, int dtype) {
    if (dtype != 0 && !(K & 1) && !((reinterpret_cast<unsigned long long>(x) | (row * 2)) & 3)) {
        uint32_t pair = 0;
        if (!(threadIdx.x & 1) && col < K)
            pair = reinterpret_cast<const uint32_t*>(static_cast<const uint16_t*>(x) + row)[col / 2];
        pair = __shfl_sync(0xffffffffu, pair, (threadIdx.x & 31) & ~1);
        uint16_t bits = pair >> (16 * (threadIdx.x & 1));
        if (dtype == 2) return __uint_as_float(uint32_t(bits) << 16);
        float value;
        asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
        return value;
    }
    return col < K ? read_float(x, row + col, dtype) : 0.0f;
}

__device__ __forceinline__ float activate(
    const void* x, long long row, int col, int K, int dtype, int act) {
    float first = read_warp_input(x, row, col, K, dtype);
    if (act == 0) return first;
    if (act == 2) {
        return 0.5f * first * (1.0f + tanhf(0.7978845608028654f *
               (first + 0.044715f * first * first * first)));
    }
    float second = read_warp_input(x, row + K, col, K, dtype);
    if (act == 3) return (first / (1.0f + expf(-first))) * second;
    return (4.0f * tanhf(second / 4.0f) * (1.0f / (1.0f + expf(-second)))) *
           (25.0f * tanhf(first / 25.0f));
}

extern "C" __global__ void fitq_fwht_quant_i8(
    const void* x, const uint8_t* signs, signed char* output, float* scales, int* sums,
    float* scratch, int K, int rot, float norm, int dtype, int act) {
    extern __shared__ float data[];
    __shared__ float max_values[32];
    __shared__ int sum_values[32];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    long long offset = (long long)blockIdx.x * K;
    long long input_offset = offset * ((act == 1 || act == 3) ? 2 : 1);
    float local_max = 0.0f;
    int batch = scratch ? max(rot, 1024) : K;
    for (int base = 0; base < K; base += batch) {
        int size = min(batch, K - base);
        float* scratch_batch = scratch ? scratch + offset + base : nullptr;
        for (int i = threadIdx.x; i - lane < size; i += blockDim.x) {
            int col = base + i;
            float v = activate(x, input_offset, col, K, dtype, act);
            if (rot > 1 && i < size) v = signed_value(v, signs, col);
            #pragma unroll
            for (int mask = 1; mask < 32; mask *= 2) {
                if (mask < rot) {
                    float other = __shfl_xor_sync(0xffffffffu, v, mask);
                    v = lane & mask ? other - v : v + other;
                }
            }
            if (i < size) {
                if (rot <= 32)
                    store_fwht(data, scratch_batch, i, v, norm, local_max);
                else
                    data[fwht_index(i)] = v;
            }
        }
        if (rot > 32) {
            __syncthreads();
            fwht_quant_stages(data, scratch_batch, size, rot, norm, local_max);
        }
        if (scratch) __syncthreads();
    }
    for (int shift = 16; shift; shift /= 2)
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, shift));
    if (!lane) max_values[warp] = local_max;
    __syncthreads();
    float amax = max_values[0];
    for (int w = 1; w < blockDim.x / 32; ++w) amax = fmaxf(amax, max_values[w]);
    amax = fmaxf(amax * norm, 1e-8f);
    float multiplier = 127.0f / amax;
    int total = 0;
    const float* transformed = scratch ? scratch + offset : data;
    signed char* row_out = output + offset;
    bool packed = !(reinterpret_cast<unsigned long long>(row_out) & 3);
    for (int col = 4 * threadIdx.x; col < K; col += 4 * blockDim.x) {
        uint32_t bytes = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (col + i < K) {
                float v = transformed[scratch ? col + i : fwht_index(col + i)];
                if (!scratch && rot > 1) v *= norm;
                float rounded = rintf(v * multiplier);
                int q = (int)fminf(127.0f, fmaxf(-127.0f, rounded));
                total += q;
                bytes |= uint32_t(uint8_t(q)) << (8 * i);
                if (!packed || K - col < 4) row_out[col + i] = (signed char)q;
            }
        }
        if (packed && K - col >= 4)
            reinterpret_cast<uint32_t*>(row_out)[col / 4] = bytes;
    }
    for (int shift = 16; shift; shift /= 2)
        total += __shfl_down_sync(0xffffffffu, total, shift);
    if (!lane) sum_values[warp] = total;
    __syncthreads();
    if (!threadIdx.x) {
        int sum = 0;
        for (int w = 0; w < blockDim.x / 32; ++w) sum += sum_values[w];
        sums[blockIdx.x] = sum;
        scales[blockIdx.x] = amax / 127.0f;
    }
}

__device__ __forceinline__ float epilogue(
    long long index, int dtype, float val, const void* bias,
    int bias_dtype, int col, const void* residual, int residual_dtype, float res_scale,
    const float* res_scales, int res_scale_stride) {
    if (bias) val += read_float(bias, col, bias_dtype);
    if (residual) {
        // ComfyUI rounds the linear result before the scaled residual add.
        asm("{ .reg .pred fp16, bf16; .reg .b16 bits; .reg .b32 wide;\n"
            "  setp.eq.s32 fp16, %1, 1; setp.eq.s32 bf16, %1, 2;\n"
            "  @fp16 cvt.rn.f16.f32 bits, %0; @bf16 cvt.rn.bf16.f32 bits, %0;\n"
            "  @fp16 cvt.f32.f16 %0, bits;\n"
            "  @bf16 cvt.u32.u16 wide, bits; @bf16 shl.b32 wide, wide, 16; @bf16 mov.b32 %0, wide; }"
            : "+f"(val) : "r"(dtype));
        float scale = res_scales ? res_scales[col * res_scale_stride] : res_scale;
        val = fmaf(scale, val, read_float(residual, index, residual_dtype));
    }
    return val;
}

extern "C" __global__ void fitq_int32_epilogue(
    const int* acc, const float* x_scale, const int* sum_a, const float* eff_scale,
    const void* bias, const void* residual, void* out, int N, int chunk,
    int col_offset, long long residual_stride, int dtype, int bias_dtype,
    int residual_dtype, float shifted_centre, float res_scale,
    const float* res_scales, int res_scale_stride) {
    int row = blockIdx.x;
    int col = blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= chunk) return;
    int sum = sum_a[row];
    // Restore the unsigned accumulator before rounding to fp32, matching
    // the fused kernel even when the integer dot product is large.
    int unsigned_acc = acc[(long long)row * chunk + col] + 128 * sum;
    float val = ((float)unsigned_acc - (shifted_centre + 128.0f) * (float)sum) *
                x_scale[row] * eff_scale[col];
    val = epilogue((long long)row * residual_stride + col, dtype, val, bias,
                   bias_dtype, col, residual, residual_dtype, res_scale, res_scales, res_scale_stride);
    write_float(out, (long long)row * N + col_offset + col, dtype, val);
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    uint32_t packed;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(packed) : "f"(lo), "f"(hi));
    return packed;
}

__device__ __forceinline__ float bf16_bits_to_f32(uint32_t bits) {
    float v;
    asm("mov.b32 %0, %1;" : "=f"(v) : "r"(bits << 16));
    return v;
}

extern "C" __global__ void fitq_int32_epilogue_bf16_v4(
    const int* acc, const float* x_scale, const int* sum_a, const float* eff_scale,
    const void* bias, const void* residual, void* out, int N, int chunk, int col_offset,
    long long residual_stride, float shifted_centre, float res_scale,
    const float* res_scales, int res_scale_stride) {
    int row = blockIdx.x;
    int col4 = blockIdx.y * blockDim.x + threadIdx.x;
    int col = col4 * 4;
    if (col >= chunk) return;
    int sum = sum_a[row];
    int sum128 = 128 * sum;
    float c_term = (shifted_centre + 128.0f) * (float)sum;
    float xs = x_scale[row];

    int4 a4 = reinterpret_cast<const int4*>(acc + (long long)row * chunk)[col4];
    float4 e4 = reinterpret_cast<const float4*>(eff_scale)[col4];

    float v0 = ((float)(a4.x + sum128) - c_term) * xs * e4.x;
    float v1 = ((float)(a4.y + sum128) - c_term) * xs * e4.y;
    float v2 = ((float)(a4.z + sum128) - c_term) * xs * e4.z;
    float v3 = ((float)(a4.w + sum128) - c_term) * xs * e4.w;

    if (bias) {
        uint2 b4 = reinterpret_cast<const uint2*>(bias)[col4];
        v0 += bf16_bits_to_f32(b4.x & 0xFFFFu);
        v1 += bf16_bits_to_f32(b4.x >> 16);
        v2 += bf16_bits_to_f32(b4.y & 0xFFFFu);
        v3 += bf16_bits_to_f32(b4.y >> 16);
    }

    if (residual) {
        uint32_t q01 = pack_bf16x2(v0, v1);
        uint32_t q23 = pack_bf16x2(v2, v3);
        v0 = bf16_bits_to_f32(q01 & 0xFFFFu);
        v1 = bf16_bits_to_f32(q01 >> 16);
        v2 = bf16_bits_to_f32(q23 & 0xFFFFu);
        v3 = bf16_bits_to_f32(q23 >> 16);

        uint2 r4 = reinterpret_cast<const uint2*>(
            static_cast<const uint16_t*>(residual) + (long long)row * residual_stride)[col4];
        float rs0, rs1, rs2, rs3;
        if (res_scales) {
            if (res_scale_stride) {
                if ((reinterpret_cast<unsigned long long>(res_scales) & 15ull) == 0ull) {
                    float4 sc4 = reinterpret_cast<const float4*>(res_scales)[col4];
                    rs0 = sc4.x; rs1 = sc4.y; rs2 = sc4.z; rs3 = sc4.w;
                } else {
                    rs0 = res_scales[col];
                    rs1 = res_scales[col + 1];
                    rs2 = res_scales[col + 2];
                    rs3 = res_scales[col + 3];
                }
            } else {
                rs0 = rs1 = rs2 = rs3 = res_scales[0];
            }
        } else {
            rs0 = rs1 = rs2 = rs3 = res_scale;
        }
        v0 = fmaf(rs0, v0, bf16_bits_to_f32(r4.x & 0xFFFFu));
        v1 = fmaf(rs1, v1, bf16_bits_to_f32(r4.x >> 16));
        v2 = fmaf(rs2, v2, bf16_bits_to_f32(r4.y & 0xFFFFu));
        v3 = fmaf(rs3, v3, bf16_bits_to_f32(r4.y >> 16));
    }

    uint2 out4;
    out4.x = pack_bf16x2(v0, v1);
    out4.y = pack_bf16x2(v2, v3);
    reinterpret_cast<uint2*>(static_cast<uint16_t*>(out) + (long long)row * N + col_offset)[col4] = out4;
}

// Vectorized 4xBF16 post-CUTLASS epilogue: applies optional rank-1 centre correction
// (-rem_centre * sum_a[r] * x_scale[r] * eff_scale[c]), bias, and residual add, writing to
// out[row, col_offset:col_offset+chunk]. Works both in-place (src == out) and as chunk scatter.
extern "C" __global__ void fitq_bf16_rank1_epilogue_v4(
    const void* src, const float* x_scale, const int* sum_a, const float* eff_scale,
    const void* bias, const void* residual, void* out, int N, int chunk,
    int col_offset, long long residual_stride, float neg_rem_centre,
    float res_scale, const float* res_scales, int res_scale_stride) {
    int row = blockIdx.x;
    int col4 = blockIdx.y * blockDim.x + threadIdx.x;
    int col = col4 * 4;
    if (col >= chunk) return;

    uint2 s4 = reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(src) + (long long)row * chunk)[col4];
    if (neg_rem_centre == 0.0f && !bias && !residual) {
        reinterpret_cast<uint2*>(static_cast<uint16_t*>(out) + (long long)row * N + col_offset)[col4] = s4;
        return;
    }
    float v0 = bf16_bits_to_f32(s4.x & 0xFFFFu);
    float v1 = bf16_bits_to_f32(s4.x >> 16);
    float v2 = bf16_bits_to_f32(s4.y & 0xFFFFu);
    float v3 = bf16_bits_to_f32(s4.y >> 16);

    if (neg_rem_centre != 0.0f) {
        float corr = neg_rem_centre * (float)sum_a[row] * x_scale[row];
        float4 e4 = reinterpret_cast<const float4*>(eff_scale)[col4];
        v0 += corr * e4.x;
        v1 += corr * e4.y;
        v2 += corr * e4.z;
        v3 += corr * e4.w;
    }

    if (bias) {
        uint2 b4 = reinterpret_cast<const uint2*>(bias)[col4];
        v0 += bf16_bits_to_f32(b4.x & 0xFFFFu);
        v1 += bf16_bits_to_f32(b4.x >> 16);
        v2 += bf16_bits_to_f32(b4.y & 0xFFFFu);
        v3 += bf16_bits_to_f32(b4.y >> 16);
    }

    if (residual) {
        // Match ComfyUI BF16 rounding before scaled residual add.
        uint32_t q01 = pack_bf16x2(v0, v1);
        uint32_t q23 = pack_bf16x2(v2, v3);
        v0 = bf16_bits_to_f32(q01 & 0xFFFFu);
        v1 = bf16_bits_to_f32(q01 >> 16);
        v2 = bf16_bits_to_f32(q23 & 0xFFFFu);
        v3 = bf16_bits_to_f32(q23 >> 16);

        uint2 r4 = reinterpret_cast<const uint2*>(
            static_cast<const uint16_t*>(residual) + (long long)row * residual_stride)[col4];
        float rs0, rs1, rs2, rs3;
        if (res_scales) {
            if (res_scale_stride) {
                if ((reinterpret_cast<unsigned long long>(res_scales) & 15ull) == 0ull) {
                    float4 sc4 = reinterpret_cast<const float4*>(res_scales)[col4];
                    rs0 = sc4.x; rs1 = sc4.y; rs2 = sc4.z; rs3 = sc4.w;
                } else {
                    rs0 = res_scales[col];
                    rs1 = res_scales[col + 1];
                    rs2 = res_scales[col + 2];
                    rs3 = res_scales[col + 3];
                }
            } else {
                rs0 = rs1 = rs2 = rs3 = res_scales[0];
            }
        } else {
            rs0 = rs1 = rs2 = rs3 = res_scale;
        }
        v0 = fmaf(rs0, v0, bf16_bits_to_f32(r4.x & 0xFFFFu));
        v1 = fmaf(rs1, v1, bf16_bits_to_f32(r4.x >> 16));
        v2 = fmaf(rs2, v2, bf16_bits_to_f32(r4.y & 0xFFFFu));
        v3 = fmaf(rs3, v3, bf16_bits_to_f32(r4.y >> 16));
    }

    uint2 out4;
    out4.x = pack_bf16x2(v0, v1);
    out4.y = pack_bf16x2(v2, v3);
    reinterpret_cast<uint2*>(static_cast<uint16_t*>(out) + (long long)row * N + col_offset)[col4] = out4;
}

// 16-byte vectorized 8xBF16 post-CUTLASS epilogue (halves load/store txns and CTA count vs v4).
extern "C" __global__ void fitq_bf16_rank1_epilogue_v8(
    const void* src, const float* x_scale, const int* sum_a, const float* eff_scale,
    const void* bias, const void* residual, void* out, int N, int chunk,
    int col_offset, long long residual_stride, float neg_rem_centre,
    float res_scale, const float* res_scales, int res_scale_stride) {
    int row = blockIdx.x;
    int col8 = blockIdx.y * blockDim.x + threadIdx.x;
    int col = col8 * 8;
    if (col >= chunk) return;

    uint4 s8 = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(src) + (long long)row * chunk)[col8];
    if (neg_rem_centre == 0.0f && !bias && !residual) {
        reinterpret_cast<uint4*>(static_cast<uint16_t*>(out) + (long long)row * N + col_offset)[col8] = s8;
        return;
    }
    float v[8] = {
        bf16_bits_to_f32(s8.x & 0xFFFFu), bf16_bits_to_f32(s8.x >> 16),
        bf16_bits_to_f32(s8.y & 0xFFFFu), bf16_bits_to_f32(s8.y >> 16),
        bf16_bits_to_f32(s8.z & 0xFFFFu), bf16_bits_to_f32(s8.z >> 16),
        bf16_bits_to_f32(s8.w & 0xFFFFu), bf16_bits_to_f32(s8.w >> 16),
    };

    if (neg_rem_centre != 0.0f) {
        float corr = neg_rem_centre * (float)sum_a[row] * x_scale[row];
        float4 e0 = reinterpret_cast<const float4*>(eff_scale)[col8 * 2];
        float4 e1 = reinterpret_cast<const float4*>(eff_scale)[col8 * 2 + 1];
        v[0] += corr * e0.x; v[1] += corr * e0.y; v[2] += corr * e0.z; v[3] += corr * e0.w;
        v[4] += corr * e1.x; v[5] += corr * e1.y; v[6] += corr * e1.z; v[7] += corr * e1.w;
    }

    if (bias) {
        uint4 b8 = reinterpret_cast<const uint4*>(bias)[col8];
        v[0] += bf16_bits_to_f32(b8.x & 0xFFFFu); v[1] += bf16_bits_to_f32(b8.x >> 16);
        v[2] += bf16_bits_to_f32(b8.y & 0xFFFFu); v[3] += bf16_bits_to_f32(b8.y >> 16);
        v[4] += bf16_bits_to_f32(b8.z & 0xFFFFu); v[5] += bf16_bits_to_f32(b8.z >> 16);
        v[6] += bf16_bits_to_f32(b8.w & 0xFFFFu); v[7] += bf16_bits_to_f32(b8.w >> 16);
    }

    if (residual) {
        uint32_t q0 = pack_bf16x2(v[0], v[1]), q1 = pack_bf16x2(v[2], v[3]);
        uint32_t q2 = pack_bf16x2(v[4], v[5]), q3 = pack_bf16x2(v[6], v[7]);
        v[0] = bf16_bits_to_f32(q0 & 0xFFFFu); v[1] = bf16_bits_to_f32(q0 >> 16);
        v[2] = bf16_bits_to_f32(q1 & 0xFFFFu); v[3] = bf16_bits_to_f32(q1 >> 16);
        v[4] = bf16_bits_to_f32(q2 & 0xFFFFu); v[5] = bf16_bits_to_f32(q2 >> 16);
        v[6] = bf16_bits_to_f32(q3 & 0xFFFFu); v[7] = bf16_bits_to_f32(q3 >> 16);

        uint4 r8 = reinterpret_cast<const uint4*>(
            static_cast<const uint16_t*>(residual) + (long long)row * residual_stride)[col8];
        float rs[8];
        if (res_scales) {
            if (res_scale_stride) {
                float4 sc0 = reinterpret_cast<const float4*>(res_scales)[col8 * 2];
                float4 sc1 = reinterpret_cast<const float4*>(res_scales)[col8 * 2 + 1];
                rs[0] = sc0.x; rs[1] = sc0.y; rs[2] = sc0.z; rs[3] = sc0.w;
                rs[4] = sc1.x; rs[5] = sc1.y; rs[6] = sc1.z; rs[7] = sc1.w;
            } else {
                float sc = res_scales[0];
                #pragma unroll
                for (int i = 0; i < 8; ++i) rs[i] = sc;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) rs[i] = res_scale;
        }
        v[0] = fmaf(rs[0], v[0], bf16_bits_to_f32(r8.x & 0xFFFFu));
        v[1] = fmaf(rs[1], v[1], bf16_bits_to_f32(r8.x >> 16));
        v[2] = fmaf(rs[2], v[2], bf16_bits_to_f32(r8.y & 0xFFFFu));
        v[3] = fmaf(rs[3], v[3], bf16_bits_to_f32(r8.y >> 16));
        v[4] = fmaf(rs[4], v[4], bf16_bits_to_f32(r8.z & 0xFFFFu));
        v[5] = fmaf(rs[5], v[5], bf16_bits_to_f32(r8.z >> 16));
        v[6] = fmaf(rs[6], v[6], bf16_bits_to_f32(r8.w & 0xFFFFu));
        v[7] = fmaf(rs[7], v[7], bf16_bits_to_f32(r8.w >> 16));
    }

    uint4 out8;
    out8.x = pack_bf16x2(v[0], v[1]);
    out8.y = pack_bf16x2(v[2], v[3]);
    out8.z = pack_bf16x2(v[4], v[5]);
    out8.w = pack_bf16x2(v[6], v[7]);
    reinterpret_cast<uint4*>(static_cast<uint16_t*>(out) + (long long)row * N + col_offset)[col8] = out8;
}

template<bool Predicated>
__device__ __forceinline__ void copy_async_16(
    uint32_t dst, unsigned long long src, int valid_bytes, bool active = true) {
    if constexpr (Predicated) {
        asm volatile("{ .reg .pred copy; setp.ne.u32 copy, %3, 0;"
                     " @copy cp.async.cg.shared.global [%0], [%1], 16, %2; }" ::
                     "r"(dst), "l"(src), "r"(valid_bytes), "r"(int(active)) : "memory");
    } else {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                     "r"(dst), "l"(src), "r"(valid_bytes) : "memory");
    }
}

template<int Code>
struct TileDecode {
    using S = Spec<Code>;
    static constexpr int RingWords = 2 * S::stride;
    uint32_t index, next, hi_index, hi_next;
    uint32_t fine_index, fine_next;
    int shift, fine_shift, fine_next_shift;
    uint32_t fine_mask, fine_next_mask;

    __device__ __forceinline__ TileDecode(int step, uint32_t base) {
        int start = (step + 1) * S::stride - S::state_bits;
        int lo = (start < 0 ? start + RingWords * 32 : start) / 32;
        int hi = (start + RingWords * 16) / 32;
        index = base + 4 * lo;
        next = base + 4 * (lo + 1 == RingWords ? 0 : lo + 1);
        hi_index = base + 4 * hi;
        hi_next = base + 4 * (hi + 1 == RingWords ? 0 : hi + 1);
        shift = start & 31;
        if constexpr (S::fine_bits == 2 || S::fine_bits == 4) {
            constexpr int per_word = 8 / S::fine_bits;
            fine_index = base + 4 * (RingWords + step / per_word);
            fine_shift = S::fine_bits * (step % per_word);
        } else if constexpr (S::fine_bits == 3) {
            int group = RingWords + 3 * (step / 8);
            int s = step % 8;
            fine_index = base + 4 * (group + (s < 6 ? s / 2 : s - 6));
            fine_next = base + 4 * (group + (s < 6 ? s / 2 : s - 5));
            fine_shift = s < 6 ? 3 * (s % 2) : s;
            fine_next_shift = s == 7 ? 5 : 4;
            fine_mask = s < 6 ? 0x07070707u : s == 6 ? 0x03030303u : 0x01010101u;
            fine_next_mask = s < 6 ? 0 : s == 6 ? 0x04040404u : 0x06060606u;
        }
    }
};

template<int Offset>
__device__ __forceinline__ uint32_t load_shared_word(uint32_t addr) {
    uint32_t word;
    asm volatile("ld.shared.b32 %0, [%1 + %2];" : "=r"(word) : "r"(addr), "n"(Offset) : "memory");
    return word;
}

template<int Code, int NTile, int KTile, int KTiles>
__device__ __forceinline__ uint32_t decode_tile_step(
    uint32_t stage, const TileDecode<Code>& layout, uint32_t k0, uint32_t k1) {
    constexpr int bits = Spec<Code>::fine_bits;
    constexpr int offset = 4 * Spec<Code>::words * (KTiles * (NTile / 2) + KTile);
    auto current = load_shared_word<offset>(stage + (NTile % 2 ? layout.hi_index : layout.index));
    auto next = load_shared_word<offset>(stage + (NTile % 2 ? layout.hi_next : layout.next));
    uint32_t state = __funnelshift_lc(next, current, layout.shift);
    state >>= 32 - Spec<Code>::state_bits;
    uint32_t fine = 0;
    // Advancing 32 steps skips four words per fine bit.
    constexpr int fine_offset = offset + (NTile % 2) * 16 * bits;
    if constexpr (bits == 2 || bits == 4) {
        constexpr uint32_t mask = bits == 2 ? 0x03030303u : 0x0F0F0F0Fu;
        fine = (load_shared_word<fine_offset>(stage + layout.fine_index) >> layout.fine_shift) & mask;
    } else if constexpr (bits == 3) {
        auto first = load_shared_word<fine_offset>(stage + layout.fine_index);
        auto second = load_shared_word<fine_offset>(stage + layout.fine_next);
        fine = ((first >> layout.fine_shift) & layout.fine_mask) |
               ((second >> layout.fine_next_shift) & layout.fine_next_mask);
    }
    return decode_value<Code>(state, k0, k1, fine);
}

__device__ __forceinline__ void load_a(uint32_t address, uint32_t (&fragment)[4]) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(fragment[0]), "=r"(fragment[1]), "=r"(fragment[2]), "=r"(fragment[3])
                 : "r"(address) : "memory");
}

__device__ __forceinline__ void mma(
    int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template<int BK>
__device__ __forceinline__ int a_shared_word(int row, int chunk) {
    if constexpr (BK == 64) {
        // Row parity selects the bank half. The XOR distributes each
        // half's four rows across its four 16-byte bank groups.
        return row * 16 + 4 * (chunk ^ ((row >> 1) & 3));
    } else {
        return row * 12 + 4 * chunk;
    }
}

template<bool Predicated, int BK>
__device__ __forceinline__ void copy_a_stage(
    uint32_t dst, unsigned long long src, int valid_bytes, int K, bool active = true) {
    copy_async_16<Predicated>(dst, src, valid_bytes & 255, active);
    if constexpr (BK == 64)
        copy_async_16<Predicated>(dst + 4096, src + 64ull * K, valid_bytes >> 8, active);
}

template<int Code, int BM>
__device__ __forceinline__ void gemm(
    const signed char* x, const uint32_t* weights, const float* x_scale, const int* sum_a,
    const float* eff_scale, const void* bias, const void* residual, void* out,
    int M, int N, int K, int dtype, int bias_dtype, int residual_dtype, float res_scale,
    const float* res_scales, int res_scale_stride) {
    constexpr int W = Spec<Code>::words;
    constexpr int STAGES = 3, BN = 64, GROUP_M = 8, M_TILES = BM / 32;
    constexpr int BK = BM == 128 ? 64 : 32;
    constexpr int K_TILES = BK / 16;
    constexpr int A_ROW_WORDS = BK == 64 ? 16 : 12;
    constexpr int A_STAGE_WORDS = BM * A_ROW_WORDS;
    // 33 KiB static plus SM86's 1 KiB per CTA limits residency to two CTAs.
    constexpr int B_STAGE_WORDS = BK == 64 ? 768 : 8 * W;
    // Four N warps on the large tile keep 32 accumulators per lane while
    // still sharing each decoded B fragment across four M fragments.
    constexpr int N_WARPS = BM == 128 ? 4 : 2;
    constexpr int N_TILES = BN / (8 * N_WARPS);
    __shared__ __align__(16) uint32_t a[STAGES][A_STAGE_WORDS], b[STAGES][B_STAGE_WORDS];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int group = lane / 4, tid = lane % 4;
    int blocks_m = (unsigned(M) + BM - 1) / BM;
    int blocks_n = (unsigned(N) + BN - 1) / BN;
    unsigned group_size = GROUP_M * unsigned(blocks_n);
    int first_m = (blockIdx.x / group_size) * GROUP_M;
    int group_m = min(blocks_m - first_m, GROUP_M);
    unsigned in_group = blockIdx.x % group_size;
    int row_base = BM * (first_m + in_group % group_m);
    int col_base = BN * (in_group / group_m);
    int warp_row = (warp / N_WARPS) * (BM / 2);
    int warp_col = (warp % N_WARPS) * (8 * N_TILES);
    int accum[N_TILES][M_TILES][4] = {};

    constexpr int A_CHUNKS_PER_ROW = BK / 16;
    constexpr int B_CHUNKS_PER_N_TILE = K_TILES * W / 4;
    static_assert(4 * B_CHUNKS_PER_N_TILE <= 2 * BM);
    int thread = threadIdx.x;
    int a_row = thread / A_CHUNKS_PER_ROW;
    int a_chunk = thread % A_CHUNKS_PER_ROW;
    int row = row_base + a_row;
    int col_tile = col_base / 16 + thread / B_CHUNKS_PER_N_TILE;
    // Pack the byte counts for rows 0..63 and 64..127 in one register.
    int valid_a_bytes = (row < M ? 16 : 0) | (BK == 64 && row + 64 < M ? 16 << 8 : 0);
    int valid_b_bytes = col_tile < N / 16 ? 16 : 0;
    bool copy_b = thread < 4 * B_CHUNKS_PER_N_TILE;
    auto a_gmem = reinterpret_cast<unsigned long long>(x) + (long long)row * K + 16 * a_chunk;
    auto b_gmem = reinterpret_cast<unsigned long long>(weights +
        (long long)(copy_b && valid_b_bytes ? col_tile : 0) * (K / 16) * W +
        4 * (thread % B_CHUNKS_PER_N_TILE));
    constexpr int B_K_BYTES = K_TILES * W * sizeof(uint32_t);
    uint32_t a_smem = (uint32_t)__cvta_generic_to_shared(a[0] + a_shared_word<BK>(a_row, a_chunk));
    uint32_t b_smem = (uint32_t)__cvta_generic_to_shared(b[0] + 4 * (copy_b ? thread : 0));
    constexpr int A_STAGE_BYTES = A_STAGE_WORDS * sizeof(uint32_t);
    constexpr int B_STAGE_BYTES = B_STAGE_WORDS * sizeof(uint32_t);

    copy_a_stage<false, BK>(a_smem, a_gmem, valid_a_bytes, K);
    copy_async_16<true>(b_smem, b_gmem, valid_b_bytes, copy_b);
    asm volatile("cp.async.commit_group;" ::: "memory");
    if (K > BK) {
        copy_a_stage<false, BK>(a_smem + A_STAGE_BYTES, a_gmem + BK, valid_a_bytes, K);
        copy_async_16<true>(b_smem + B_STAGE_BYTES, b_gmem + B_K_BYTES, valid_b_bytes, copy_b);
    }
    // Commit empty groups at the tail so wait_group 1 always releases the current tile.
    asm volatile("cp.async.commit_group;" ::: "memory");

    uint32_t a_load = (uint32_t)__cvta_generic_to_shared(
        a[0]);
    uint32_t a_lane = 4 * a_shared_word<BK>(warp_row + lane % 16, lane / 16);
    uint32_t b_base = (uint32_t)__cvta_generic_to_shared(
        b[0] + (warp % N_WARPS) * (N_TILES / 2) * K_TILES * W);
    uint32_t k0 = decode_k0<Code>(tid), k1 = decode_k1(tid);
    TileDecode<Code> layout(lane, b_base);
    // Anchor per-lane decode operands before the pipeline. Otherwise ptxas
    // may rematerialize parts of these expressions at the shared loads.
    asm volatile("" : "+r"(a_lane), "+r"(k0), "+r"(layout.index), "+r"(layout.next), "+r"(layout.shift));
    asm volatile("" : "+r"(layout.hi_index), "+r"(layout.hi_next));
    if constexpr (Code >= 4) asm volatile("" : "+r"(k1));
    if constexpr (Code >= 3) asm volatile("" : "+r"(layout.fine_index), "+r"(layout.fine_shift));
    if constexpr (Code == 5)
        asm volatile("" : "+r"(layout.fine_next), "+r"(layout.fine_next_shift),
                          "+r"(layout.fine_mask), "+r"(layout.fine_next_mask));

    // Keep addresses as integers so predicated-off tail copies can advance past K.
    a_gmem += 2 * BK;
    b_gmem += 2 * B_K_BYTES;
    uint32_t a_read = 0, b_read = 0;
    uint32_t a_write = 2 * A_STAGE_BYTES, b_write = 2 * B_STAGE_BYTES;
    #pragma unroll 1
    for (int k = 0; k < K; k += BK) {
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        bool prefetch = K - k > 2 * BK;
        copy_a_stage<true, BK>(a_smem + a_write, a_gmem, valid_a_bytes, K, prefetch);
        copy_async_16<true>(b_smem + b_write, b_gmem, valid_b_bytes, prefetch && copy_b);
        a_gmem += BK;
        b_gmem += B_K_BYTES;
        asm volatile("cp.async.commit_group;" ::: "memory");

        #pragma unroll
        for (int k_sub = 0; k_sub < BK / 32; ++k_sub) {
            uint32_t fragments[M_TILES][4];
            uint32_t av = a_load + a_read + (a_lane ^ (32 * k_sub));
            uint32_t bv = b_read + 2 * W * sizeof(uint32_t) * k_sub;
            #pragma unroll
            for (int m = 0; m < M_TILES; ++m)
                load_a(av + m * 16 * A_ROW_WORDS * sizeof(uint32_t), fragments[m]);

            #pragma unroll
            for (int n = 0; n < N_TILES; ++n) {
                uint32_t b0, b1;
                if (n == 0) {
                    b0 = decode_tile_step<Code, 0, 0, K_TILES>(bv, layout, k0, k1);
                    b1 = decode_tile_step<Code, 0, 1, K_TILES>(bv, layout, k0, k1);
                } else if (n == 1) {
                    b0 = decode_tile_step<Code, 1, 0, K_TILES>(bv, layout, k0, k1);
                    b1 = decode_tile_step<Code, 1, 1, K_TILES>(bv, layout, k0, k1);
                } else if (n == 2) {
                    b0 = decode_tile_step<Code, 2, 0, K_TILES>(bv, layout, k0, k1);
                    b1 = decode_tile_step<Code, 2, 1, K_TILES>(bv, layout, k0, k1);
                } else {
                    b0 = decode_tile_step<Code, 3, 0, K_TILES>(bv, layout, k0, k1);
                    b1 = decode_tile_step<Code, 3, 1, K_TILES>(bv, layout, k0, k1);
                }
                #pragma unroll
                for (int m = 0; m < M_TILES; ++m) {
                    const auto& f = fragments[m];
                    mma(accum[n][m], f[0], f[1], f[2], f[3], b0, b1);
                }
            }
        }
        uint32_t a_previous = a_read, b_previous = b_read;
        bool wrap = a_read == 2 * A_STAGE_BYTES;
        a_read = wrap ? 0 : a_read + A_STAGE_BYTES;
        b_read = wrap ? 0 : b_read + B_STAGE_BYTES;
        a_write = a_previous;
        b_write = b_previous;
    }

    #pragma unroll
    for (int n = 0; n < N_TILES; ++n) {
        #pragma unroll
        for (int m = 0; m < M_TILES; ++m) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int row = row_base + warp_row + 16 * m + group + (i / 2) * 8;
                int col = col_base + warp_col + 8 * n + 2 * tid + i % 2;
                if (row < M && col < N) {
                    float val = ((float)accum[n][m][i] - Spec<Code>::centre * (float)sum_a[row]) *
                                x_scale[row] * eff_scale[col];
                    long long index = (long long)row * N + col;
                    val = epilogue(index, dtype, val, bias, bias_dtype,
                                   col, residual, residual_dtype, res_scale, res_scales, res_scale_stride);
                    write_float(out, index, dtype, val);
                }
            }
        }
    }
}

__device__ __forceinline__ void write_bf16x2(void* ptr, long long i, float v0, float v1) {
    void* address = static_cast<uint8_t*>(ptr) + i * 2;
    asm volatile("{ .reg .b16 b0, b1; .reg .b32 packed;\n"
                 "  cvt.rn.bf16.f32 b0, %1; cvt.rn.bf16.f32 b1, %2;\n"
                 "  mov.b32 packed, {b0, b1};\n"
                 "  st.global.b32 [%0], packed; }"
                 :: "l"(address), "f"(v0), "f"(v1) : "memory");
}

// Wide 128x256 SM86 fused kernel: 1 M-warp x 8 N-warps (256 threads, M_TILES=8, N_TILES=4, 1 CTA/SM).
// Uses 3-stage cp.async + dynamic SMEM + hoisted A fragments + software-pipelined B decode + BF16x2 epilogue.
// Halves global A reads vs 128x128 and reuses each A ldmatrix.x4 across 4 N-tiles & each B decode across 8 M-tiles.
template<int Code>
__device__ __forceinline__ void gemm_wide(
    const signed char* x, const uint32_t* weights, const float* x_scale, const int* sum_a,
    const float* eff_scale, const void* bias, const void* residual, void* out,
    int M, int N, int K, int dtype, int bias_dtype, int residual_dtype, float res_scale,
    const float* res_scales, int res_scale_stride) {
    constexpr int W = Spec<Code>::words;
    constexpr int STAGES = 3, BM = 128, BN = 256, BK = 64, GROUP_M = 8;
    constexpr int K_TILES = 4, M_TILES = 8, N_TILES = 4;
    constexpr int A_ROW_WORDS = 16;
    constexpr int A_STAGE_WORDS = BM * A_ROW_WORDS;
    constexpr int B_STAGE_WORDS = 16 * K_TILES * W;
    constexpr int A_STAGE_BYTES = A_STAGE_WORDS * sizeof(uint32_t);
    constexpr int B_STAGE_BYTES = B_STAGE_WORDS * sizeof(uint32_t);

    extern __shared__ __align__(16) uint32_t smem_raw[];
    uint32_t* a_base = smem_raw;
    uint32_t* b_base_smem = smem_raw + STAGES * A_STAGE_WORDS;

    int thread = threadIdx.x;
    int lane = thread & 31, warp = thread >> 5;
    int group = lane >> 2, tid = lane & 3;
    int blocks_m = (unsigned(M) + BM - 1) / BM;
    int blocks_n = (unsigned(N) + BN - 1) / BN;
    unsigned group_size = GROUP_M * unsigned(blocks_n);
    int first_m = (blockIdx.x / group_size) * GROUP_M;
    int group_m = min(blocks_m - first_m, GROUP_M);
    unsigned in_group = blockIdx.x % group_size;
    int row_base = BM * (first_m + in_group % group_m);
    int col_base = BN * (in_group / group_m);
    int warp_col = warp * 32;
    int accum[N_TILES][M_TILES][4] = {};

    // A copy setup: 256 threads -> 64 rows x 4 chunks (16B each), doubled for rows 64..127.
    int a_row = thread >> 2;
    int a_chunk = thread & 3;
    int row = row_base + a_row;
    int valid_a_bytes = (row < M ? 16 : 0) | (row + 64 < M ? 16 << 8 : 0);
    auto a_gmem = reinterpret_cast<unsigned long long>(x) + (long long)row * K + 16 * a_chunk;
    uint32_t a_smem = (uint32_t)__cvta_generic_to_shared(a_base + a_shared_word<BK>(a_row, a_chunk));

    // B copy setup: 16 N-tiles x 4 K-tiles x (W/4) = 16*W chunks of 16B per stage.
    constexpr int B_CHUNKS_PER_N_TILE = K_TILES * W / 4; // == W
    constexpr int B_TOTAL_CHUNKS = 16 * B_CHUNKS_PER_N_TILE;
    constexpr int B_ITERS = (B_TOTAL_CHUNKS + 255) / 256;
    constexpr int B_K_BYTES = K_TILES * W * sizeof(uint32_t);
    int valid_b[B_ITERS];
    unsigned long long b_gmem[B_ITERS];
    uint32_t b_smem[B_ITERS];
    #pragma unroll
    for (int it = 0; it < B_ITERS; ++it) {
        int t = thread + 256 * it;
        int col_tile = col_base / 16 + t / B_CHUNKS_PER_N_TILE;
        bool active = (t < B_TOTAL_CHUNKS);
        valid_b[it] = (active && col_tile < N / 16) ? 16 : 0;
        b_gmem[it] = reinterpret_cast<unsigned long long>(weights +
            (long long)(valid_b[it] ? col_tile : 0) * (K / 16) * W + 4 * (t % B_CHUNKS_PER_N_TILE));
        b_smem[it] = (uint32_t)__cvta_generic_to_shared(b_base_smem + 4 * (active ? t : 0));
    }

    copy_a_stage<false, BK>(a_smem, a_gmem, valid_a_bytes, K);
    #pragma unroll
    for (int it = 0; it < B_ITERS; ++it) {
        int t = thread + 256 * it;
        copy_async_16<true>(b_smem[it], b_gmem[it], valid_b[it], t < B_TOTAL_CHUNKS);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    if (K > BK) {
        copy_a_stage<false, BK>(a_smem + A_STAGE_BYTES, a_gmem + BK, valid_a_bytes, K);
        #pragma unroll
        for (int it = 0; it < B_ITERS; ++it) {
            int t = thread + 256 * it;
            copy_async_16<true>(b_smem[it] + B_STAGE_BYTES, b_gmem[it] + B_K_BYTES, valid_b[it], t < B_TOTAL_CHUNKS);
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");

    uint32_t a_load = (uint32_t)__cvta_generic_to_shared(a_base);
    uint32_t a_lane = 4 * a_shared_word<BK>(lane % 16, lane / 16);
    uint32_t b_base = (uint32_t)__cvta_generic_to_shared(b_base_smem + warp * 2 * K_TILES * W);
    uint32_t k0 = decode_k0<Code>(tid), k1 = decode_k1(tid);
    TileDecode<Code> layout(lane, b_base);
    asm volatile("" : "+r"(a_lane), "+r"(k0), "+r"(layout.index), "+r"(layout.next), "+r"(layout.shift));
    asm volatile("" : "+r"(layout.hi_index), "+r"(layout.hi_next));
    if constexpr (Code >= 4) asm volatile("" : "+r"(k1));
    if constexpr (Code >= 3) asm volatile("" : "+r"(layout.fine_index), "+r"(layout.fine_shift));
    if constexpr (Code == 5)
        asm volatile("" : "+r"(layout.fine_next), "+r"(layout.fine_next_shift),
                          "+r"(layout.fine_mask), "+r"(layout.fine_next_mask));

    a_gmem += 2 * BK;
    #pragma unroll
    for (int it = 0; it < B_ITERS; ++it) b_gmem[it] += 2 * B_K_BYTES;
    uint32_t a_read = 0, b_read = 0;
    uint32_t a_write = 2 * A_STAGE_BYTES, b_write = 2 * B_STAGE_BYTES;

    #pragma unroll 1
    for (int k = 0; k < K; k += BK) {
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        bool prefetch = K - k > 2 * BK;
        copy_a_stage<true, BK>(a_smem + a_write, a_gmem, valid_a_bytes, K, prefetch);
        #pragma unroll
        for (int it = 0; it < B_ITERS; ++it) {
            int t = thread + 256 * it;
            copy_async_16<true>(b_smem[it] + b_write, b_gmem[it], valid_b[it], prefetch && (t < B_TOTAL_CHUNKS));
        }
        a_gmem += BK;
        #pragma unroll
        for (int it = 0; it < B_ITERS; ++it) b_gmem[it] += B_K_BYTES;
        asm volatile("cp.async.commit_group;" ::: "memory");

        #pragma unroll
        for (int k_sub = 0; k_sub < 2; ++k_sub) {
            uint32_t av = a_load + a_read + (a_lane ^ (32 * k_sub));
            uint32_t bv = b_read + 2 * W * sizeof(uint32_t) * k_sub;
            uint32_t a_frag[M_TILES][4];
            #pragma unroll
            for (int m = 0; m < M_TILES; ++m)
                load_a(av + m * 16 * A_ROW_WORDS * sizeof(uint32_t), a_frag[m]);

            uint32_t b0_cur = decode_tile_step<Code, 0, 0, K_TILES>(bv, layout, k0, k1);
            uint32_t b1_cur = decode_tile_step<Code, 0, 1, K_TILES>(bv, layout, k0, k1);
            #pragma unroll
            for (int n = 0; n < N_TILES; ++n) {
                uint32_t b0_next = 0, b1_next = 0;
                if (n == 0) {
                    b0_next = decode_tile_step<Code, 1, 0, K_TILES>(bv, layout, k0, k1);
                    b1_next = decode_tile_step<Code, 1, 1, K_TILES>(bv, layout, k0, k1);
                } else if (n == 1) {
                    b0_next = decode_tile_step<Code, 2, 0, K_TILES>(bv, layout, k0, k1);
                    b1_next = decode_tile_step<Code, 2, 1, K_TILES>(bv, layout, k0, k1);
                } else if (n == 2) {
                    b0_next = decode_tile_step<Code, 3, 0, K_TILES>(bv, layout, k0, k1);
                    b1_next = decode_tile_step<Code, 3, 1, K_TILES>(bv, layout, k0, k1);
                }
                #pragma unroll
                for (int m = 0; m < M_TILES; ++m)
                    mma(accum[n][m], a_frag[m][0], a_frag[m][1], a_frag[m][2], a_frag[m][3], b0_cur, b1_cur);
                b0_cur = b0_next;
                b1_cur = b1_next;
            }
        }
        uint32_t a_previous = a_read, b_previous = b_read;
        bool wrap = a_read == 2 * A_STAGE_BYTES;
        a_read = wrap ? 0 : a_read + A_STAGE_BYTES;
        b_read = wrap ? 0 : b_read + B_STAGE_BYTES;
        a_write = a_previous;
        b_write = b_previous;
    }

    float xs_lo[M_TILES], xs_hi[M_TILES], cs_lo[M_TILES], cs_hi[M_TILES];
    #pragma unroll
    for (int m = 0; m < M_TILES; ++m) {
        int r0 = row_base + 16 * m + group;
        int r1 = r0 + 8;
        if (r0 < M) { xs_lo[m] = x_scale[r0]; cs_lo[m] = Spec<Code>::centre * (float)sum_a[r0]; }
        if (r1 < M) { xs_hi[m] = x_scale[r1]; cs_hi[m] = Spec<Code>::centre * (float)sum_a[r1]; }
    }
    #pragma unroll
    for (int n = 0; n < N_TILES; ++n) {
        int c0 = col_base + warp_col + 8 * n + 2 * tid;
        if (c0 + 1 < N) {
            float ws0 = eff_scale[c0], ws1 = eff_scale[c0 + 1];
            #pragma unroll
            for (int m = 0; m < M_TILES; ++m) {
                int r0 = row_base + 16 * m + group;
                int r1 = r0 + 8;
                if (r0 < M) {
                    long long idx0 = (long long)r0 * N + c0;
                    float v0 = epilogue(idx0, dtype, ((float)accum[n][m][0] - cs_lo[m]) * xs_lo[m] * ws0,
                                        bias, bias_dtype, c0, residual, residual_dtype, res_scale, res_scales, res_scale_stride);
                    float v1 = epilogue(idx0 + 1, dtype, ((float)accum[n][m][1] - cs_lo[m]) * xs_lo[m] * ws1,
                                        bias, bias_dtype, c0 + 1, residual, residual_dtype, res_scale, res_scales, res_scale_stride);
                    if (dtype == 2) write_bf16x2(out, idx0, v0, v1);
                    else { write_float(out, idx0, dtype, v0); write_float(out, idx0 + 1, dtype, v1); }
                }
                if (r1 < M) {
                    long long idx1 = (long long)r1 * N + c0;
                    float v2 = epilogue(idx1, dtype, ((float)accum[n][m][2] - cs_hi[m]) * xs_hi[m] * ws0,
                                        bias, bias_dtype, c0, residual, residual_dtype, res_scale, res_scales, res_scale_stride);
                    float v3 = epilogue(idx1 + 1, dtype, ((float)accum[n][m][3] - cs_hi[m]) * xs_hi[m] * ws1,
                                        bias, bias_dtype, c0 + 1, residual, residual_dtype, res_scale, res_scales, res_scale_stride);
                    if (dtype == 2) write_bf16x2(out, idx1, v2, v3);
                    else { write_float(out, idx1, dtype, v2); write_float(out, idx1 + 1, dtype, v3); }
                }
            }
        } else if (c0 < N) {
            float ws0 = eff_scale[c0];
            #pragma unroll
            for (int m = 0; m < M_TILES; ++m) {
                int r0 = row_base + 16 * m + group;
                int r1 = r0 + 8;
                if (r0 < M) {
                    long long idx0 = (long long)r0 * N + c0;
                    float v0 = epilogue(idx0, dtype, ((float)accum[n][m][0] - cs_lo[m]) * xs_lo[m] * ws0,
                                        bias, bias_dtype, c0, residual, residual_dtype, res_scale, res_scales, res_scale_stride);
                    write_float(out, idx0, dtype, v0);
                }
                if (r1 < M) {
                    long long idx1 = (long long)r1 * N + c0;
                    float v2 = epilogue(idx1, dtype, ((float)accum[n][m][2] - cs_hi[m]) * xs_hi[m] * ws0,
                                        bias, bias_dtype, c0, residual, residual_dtype, res_scale, res_scales, res_scale_stride);
                    write_float(out, idx1, dtype, v2);
                }
            }
        }
    }
}

#define FITQ_GEMM_TILE(NAME, CODE, BM) \
extern "C" __global__ __launch_bounds__(2 * BM, 2) \
void fitq_gemm_sm86_##NAME( \
    const signed char* x, const uint32_t* weights, const float* x_scale, const int* sum_a, \
    const float* eff_scale, const void* bias, const void* residual, void* out, \
    int M, int N, int K, int dtype, int bias_dtype, int residual_dtype, float res_scale, \
    const float* res_scales, int res_scale_stride) { \
    gemm<CODE, BM>(x, weights, x_scale, sum_a, eff_scale, bias, residual, out, \
                   M, N, K, dtype, bias_dtype, residual_dtype, res_scale, res_scales, res_scale_stride); \
}
#define FITQ_GEMM_WIDE(NAME, CODE) \
extern "C" __global__ __launch_bounds__(256, 1) \
void fitq_gemm_sm86_##NAME##_wide( \
    const signed char* x, const uint32_t* weights, const float* x_scale, const int* sum_a, \
    const float* eff_scale, const void* bias, const void* residual, void* out, \
    int M, int N, int K, int dtype, int bias_dtype, int residual_dtype, float res_scale, \
    const float* res_scales, int res_scale_stride) { \
    gemm_wide<CODE>(x, weights, x_scale, sum_a, eff_scale, bias, residual, out, \
                    M, N, K, dtype, bias_dtype, residual_dtype, res_scale, res_scales, res_scale_stride); \
}
#define FITQ_GEMM(NAME, CODE) \
FITQ_GEMM_TILE(NAME, CODE, 128) \
FITQ_GEMM_TILE(NAME##_small, CODE, 64) \
FITQ_GEMM_WIDE(NAME, CODE)
FITQ_GEMM(t2, 0)
FITQ_GEMM(t2p5, 1)
FITQ_GEMM(t3, 2)
FITQ_GEMM(t3p5, 3)
FITQ_GEMM(t4, 4)
FITQ_GEMM(t5, 5)
FITQ_GEMM(t6, 6)

extern "C" __global__ void fitq_inv_hadamard(
    const void* input, const uint8_t* signs, const void* bias, const void* residual, void* out,
    int N, int rot, float norm, int in_dtype, int out_dtype,
    int bias_dtype, int residual_dtype, float res_scale,
    const float* res_scales, int res_scale_stride) {
    extern __shared__ float data[];
    int blocks_per_row = N / rot;
    int col = (blockIdx.x % blocks_per_row) * rot + threadIdx.x;
    long long index = (long long)(blockIdx.x / blocks_per_row) * N + col;
    data[threadIdx.x] = read_float(input, index, in_dtype);
    __syncthreads();
    fwht(data, rot, rot);
    float val = signed_value(data[threadIdx.x] * norm, signs, col);
    val = epilogue(index, out_dtype, val, bias, bias_dtype,
                   col, residual, residual_dtype, res_scale, res_scales, res_scale_stride);
    write_float(out, index, out_dtype, val);
}
