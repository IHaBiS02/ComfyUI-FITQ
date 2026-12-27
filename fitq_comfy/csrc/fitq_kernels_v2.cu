// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 IHaBiS02 / comfyui-fitq contributors
// FITQ 2.0 decoding (all 15 fq0p5..fq6 codes), Block-128 A8 quantization, and SM86 inference.
// Compiled via NVRTC (zero nvcc required). Implements the FITQ 2.0 codec constants and decoding
// specification from Morrowmake/fitq FORMAT.md (Copyright 2026 Morrowmake, CC BY 4.0).
typedef unsigned int uint32_t;
typedef unsigned short uint16_t;
typedef unsigned char uint8_t;

// Code IDs 7..21 correspond to FITQ 2.0 codes fq0p5..fq6.
// Mode IDs: 1=Q2, 2=Q3, 3=Q4, 16=U4_V8, 17=V16_TERN, 19=V16_LIN.
template<int Code> struct SpecV2;

template<> struct SpecV2<7>  { static constexpr int V=16, steps=16, stride=8,  state_bits=32, fine_bits=0, words=4,  coarse_words=4,  sc=1, delta=0, mode=19; static constexpr float centre=1.5f;   };
template<> struct SpecV2<8>  { static constexpr int V=16, steps=16, stride=12, state_bits=32, fine_bits=0, words=6,  coarse_words=6,  sc=1, delta=0, mode=17; static constexpr float centre=1.0f;   };
template<> struct SpecV2<9>  { static constexpr int V=8,  steps=32, stride=8,  state_bits=32, fine_bits=0, words=8,  coarse_words=8,  sc=1, delta=0, mode=16; static constexpr float centre=7.5f;   };
template<> struct SpecV2<10> { static constexpr int V=8,  steps=32, stride=10, state_bits=32, fine_bits=0, words=10, coarse_words=10, sc=1, delta=0, mode=1;  static constexpr float centre=15.0f;  };
template<> struct SpecV2<11> { static constexpr int V=8,  steps=32, stride=12, state_bits=32, fine_bits=0, words=12, coarse_words=12, sc=1, delta=0, mode=1;  static constexpr float centre=15.0f;  };
template<> struct SpecV2<12> { static constexpr int V=4,  steps=64, stride=7,  state_bits=32, fine_bits=0, words=14, coarse_words=14, sc=1, delta=0, mode=1;  static constexpr float centre=15.0f;  };
template<> struct SpecV2<13> { static constexpr int V=4,  steps=64, stride=8,  state_bits=32, fine_bits=0, words=16, coarse_words=16, sc=1, delta=0, mode=2;  static constexpr float centre=22.5f;  };
template<> struct SpecV2<14> { static constexpr int V=4,  steps=64, stride=10, state_bits=32, fine_bits=0, words=20, coarse_words=20, sc=1, delta=0, mode=2;  static constexpr float centre=22.5f;  };
template<> struct SpecV2<15> { static constexpr int V=4,  steps=64, stride=8,  state_bits=32, fine_bits=1, words=24, coarse_words=16, sc=1, delta=8, mode=1;  static constexpr float centre=19.0f;  };
template<> struct SpecV2<16> { static constexpr int V=4,  steps=64, stride=6,  state_bits=24, fine_bits=2, words=28, coarse_words=12, sc=1, delta=4, mode=1;  static constexpr float centre=21.0f;  };
template<> struct SpecV2<17> { static constexpr int V=4,  steps=64, stride=8,  state_bits=32, fine_bits=2, words=32, coarse_words=16, sc=1, delta=4, mode=2;  static constexpr float centre=28.5f;  };
template<> struct SpecV2<18> { static constexpr int V=4,  steps=64, stride=10, state_bits=32, fine_bits=2, words=36, coarse_words=20, sc=1, delta=4, mode=2;  static constexpr float centre=28.5f;  };
template<> struct SpecV2<19> { static constexpr int V=4,  steps=64, stride=8,  state_bits=32, fine_bits=3, words=40, coarse_words=16, sc=4, delta=7, mode=2;  static constexpr float centre=114.5f; };
template<> struct SpecV2<20> { static constexpr int V=4,  steps=64, stride=6,  state_bits=24, fine_bits=4, words=44, coarse_words=12, sc=3, delta=4, mode=2;  static constexpr float centre=97.5f;  };
template<> struct SpecV2<21> { static constexpr int V=4,  steps=64, stride=8,  state_bits=32, fine_bits=4, words=48, coarse_words=16, sc=3, delta=4, mode=3;  static constexpr float centre=120.0f; };

__device__ __forceinline__ uint32_t phase_constant(
    int phase, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    return phase & 2 ? (phase & 1 ? d : c) : (phase & 1 ? b : a);
}

__device__ __forceinline__ uint32_t decode_k0_v2(int phase) {
    return phase_constant(phase, 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u);
}

__device__ __forceinline__ uint32_t decode_k1_v2(int phase) {
    return phase_constant(phase, 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u);
}

template<int Bits>
__device__ __forceinline__ uint32_t fine_word_v2(const uint32_t* words, int step) {
    if constexpr (Bits == 1) {
        return (words[step >> 3] >> (step & 7)) & 0x01010101u;
    } else if constexpr (Bits == 2) {
        return (words[step >> 2] >> (2 * (step & 3))) & 0x03030303u;
    } else if constexpr (Bits == 4) {
        return (words[step >> 1] >> (4 * (step & 1))) & 0x0F0F0F0Fu;
    } else if constexpr (Bits == 3) {
        const uint32_t* group = words + 3 * (step >> 3);
        int s = step & 7;
        if (s < 6) return (group[s >> 1] >> (3 * (s & 1))) & 0x07070707u;
        if (s == 6) return ((group[0] >> 6) & 0x03030303u) | ((group[1] >> 4) & 0x04040404u);
        return ((group[1] >> 7) & 0x01010101u) | ((group[2] >> 5) & 0x06060606u);
    } else {
        return 0u;
    }
}

template<int Code>
__device__ __forceinline__ uint32_t decode_quad_v2(
    uint32_t state, uint32_t k0, uint32_t k1, uint32_t fine, int sub_q) {
    using S = SpecV2<Code>;
    constexpr uint32_t mask = 0x0F0F0F0Fu;
    uint32_t cw = 0u;
    if constexpr (S::mode == 19) {
        uint32_t a = state * k0;
        cw = (a >> (2 * sub_q)) & 0x03030303u;
    } else if constexpr (S::mode == 17) {
        uint32_t a = state * k0;
        uint32_t s = a - ((a >> 1) & 0x55555555u);
        cw = (s >> (2 * sub_q)) & 0x03030303u;
    } else if constexpr (S::mode == 16) {
        uint32_t a = state * k0;
        cw = (sub_q == 0) ? (a & mask) : ((a >> 4) & mask);
    } else if constexpr (S::mode == 1) {
        uint32_t x = state * ((S::V == 8 && sub_q == 1) ? k1 : k0);
        cw = (x & mask) + ((x >> 4) & mask);
    } else if constexpr (S::mode == 2) {
        uint32_t a = state * k0;
        uint32_t b = state * k1;
        cw = (a & mask) + ((a >> 4) & mask) + (b & mask);
    } else { // mode == 3 (Q4)
        uint32_t a = state * k0;
        uint32_t b = state * k1;
        cw = (a & mask) + ((a >> 4) & mask) + (b & mask) + ((b >> 4) & mask);
    }
    if constexpr (S::fine_bits == 0) {
        return cw;
    } else if constexpr (S::sc == 1 && S::delta == 8) {
        return cw + (fine << 3);
    } else if constexpr (S::sc == 1 && S::delta == 4) {
        return cw + (fine << 2);
    } else if constexpr (S::sc == 4 && S::delta == 7) {
        return (cw << 2) + ((fine << 3) - fine);
    } else { // sc == 3, delta == 4 (fq5p5, fq6)
        return ((cw << 1) + cw) + (fine << 2);
    }
}

template<int Code, bool Tile>
__device__ __forceinline__ uint32_t decode_step_v2(const uint32_t* words, int q_idx, int steps) {
    using S = SpecV2<Code>;
    constexpr int q_per_step = S::V >> 2;
    int step = q_idx / q_per_step;
    int sub_q = q_idx & (q_per_step - 1);
    int ring_bits = steps * S::stride;
    int start = (step + 1) * S::stride - S::state_bits;
    if (start < 0) start += ring_bits;
    uint32_t state;
    if constexpr (Tile) {
        int index = start >> 5;
        int shift = start & 31;
        int next = (index + 1 == S::coarse_words) ? 0 : (index + 1);
        state = __funnelshift_lc(words[next], words[index], shift);
        state >>= (32 - S::state_bits);
    } else {
        state = 0u;
        for (int bit = 0; bit < S::state_bits; ++bit) {
            int pos = start + bit;
            if (pos >= ring_bits) pos -= ring_bits;
            state = (state << 1) | ((words[pos >> 5] >> (31 - (pos & 31))) & 1u);
        }
    }
    uint32_t fine = 0u;
    if constexpr (S::fine_bits > 0) {
        fine = fine_word_v2<S::fine_bits>(words + ((ring_bits + 31) >> 5), step);
    }
    int ph = step & 3;
    return decode_quad_v2<Code>(state, decode_k0_v2(ph), decode_k1_v2(ph), fine, sub_q);
}

// Overflow-free SWAR signed int8 centering for all 15 FITQ 2.0 codes.
// 13 of 15 codes (fq0p5..fq4p5 and fq6!) achieve EXACT zero-centre (rem_centre = 0.0).
template<int Code>
__device__ __forceinline__ uint32_t center_s8_v2(uint32_t word) {
    if constexpr (Code == 7)  return ((word << 1) + 0x7D7D7D7Du) ^ 0x80808080u; // fq0p5:  2q-3
    else if constexpr (Code == 8)  return (word + 0x7F7F7F7Fu) ^ 0x80808080u;   // fq0p75: q-1
    else if constexpr (Code == 9)  return ((word << 1) + 0x71717171u) ^ 0x80808080u; // fq1: 2q-15
    else if constexpr (Code == 10 || Code == 11 || Code == 12) return (word + 0x71717171u) ^ 0x80808080u; // q-15
    else if constexpr (Code == 13 || Code == 14) return ((word << 1) + 0x53535353u) ^ 0x80808080u; // 2q-45
    else if constexpr (Code == 15) return (word + 0x6D6D6D6Du) ^ 0x80808080u;   // fq3:    q-19
    else if constexpr (Code == 16) return (word + 0x6B6B6B6Bu) ^ 0x80808080u;   // fq3p5:  q-21
    else if constexpr (Code == 17 || Code == 18) return ((word << 1) + 0x47474747u) ^ 0x80808080u; // 2q-57
    else if constexpr (Code == 19) return (word + 0x0D0D0D0Du) ^ 0x80808080u;   // fq5:    q-115
    else if constexpr (Code == 20) return (word + 0x1E1E1E1Eu) ^ 0x80808080u;   // fq5p5:  q-98
    else return (word + 0x08080808u) ^ 0x80808080u;                              // fq6:    q-120 (EXACT!)
}

template<int Code, bool Signed = false, bool Centered = false>
__device__ void dequant_v2(const uint32_t* streams, uint32_t* output, int cols, int nvals) {
    using S = SpecV2<Code>;
    if (nvals == 256) {
        int q_idx = threadIdx.x;
        int tile = blockIdx.x;
        int row = 16 * (tile / (cols / 16)) + (q_idx >> 2);
        int col4 = 4 * (tile % (cols / 16)) + (q_idx & 3);
        uint32_t word = decode_step_v2<Code, true>(streams + (long long)tile * S::words, q_idx, S::steps);
        if constexpr (Centered) word = center_s8_v2<Code>(word);
        else if constexpr (Signed) word ^= 0x80808080u;
        output[(long long)row * (cols / 4) + col4] = word;
    } else {
        int steps = nvals / S::V;
        for (int q_idx = threadIdx.x; q_idx < (nvals >> 2); q_idx += blockDim.x) {
            output[q_idx] = decode_step_v2<Code, false>(streams, q_idx, steps);
        }
    }
}

template<int Code, bool Centered = false>
__device__ void dequant_s8_c4_v2(const uint32_t* streams, uint32_t* output, int cols) {
    using S = SpecV2<Code>;
    __shared__ __align__(16) uint32_t smem[16][20];
    int tiles_per_row = cols / 16;
    int group = blockIdx.x;
    int tr = group / (tiles_per_row / 4);
    int tc_base = (group % (tiles_per_row / 4)) * 4;
    int tid = threadIdx.x;
    int t_local = tid >> 6;
    int q_idx = tid & 63;
    long long tile_idx = (long long)tr * tiles_per_row + tc_base + t_local;
    uint32_t word = decode_step_v2<Code, true>(streams + tile_idx * S::words, q_idx, S::steps);
    word = Centered ? center_s8_v2<Code>(word) : (word ^ 0x80808080u);
    smem[q_idx >> 2][(t_local << 2) + (q_idx & 3)] = word;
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

#define FITQ2_DISPATCH_15(FN, CODE, ...) \
    switch (CODE) { \
        case 7:  FN<7>(__VA_ARGS__); break; \
        case 8:  FN<8>(__VA_ARGS__); break; \
        case 9:  FN<9>(__VA_ARGS__); break; \
        case 10: FN<10>(__VA_ARGS__); break; \
        case 11: FN<11>(__VA_ARGS__); break; \
        case 12: FN<12>(__VA_ARGS__); break; \
        case 13: FN<13>(__VA_ARGS__); break; \
        case 14: FN<14>(__VA_ARGS__); break; \
        case 15: FN<15>(__VA_ARGS__); break; \
        case 16: FN<16>(__VA_ARGS__); break; \
        case 17: FN<17>(__VA_ARGS__); break; \
        case 18: FN<18>(__VA_ARGS__); break; \
        case 19: FN<19>(__VA_ARGS__); break; \
        case 20: FN<20>(__VA_ARGS__); break; \
        case 21: FN<21>(__VA_ARGS__); break; \
    }

#define FITQ2_DISPATCH_15_B(FN, B1, B2, CODE, ...) \
    switch (CODE) { \
        case 7:  FN<7, B1, B2>(__VA_ARGS__); break; \
        case 8:  FN<8, B1, B2>(__VA_ARGS__); break; \
        case 9:  FN<9, B1, B2>(__VA_ARGS__); break; \
        case 10: FN<10, B1, B2>(__VA_ARGS__); break; \
        case 11: FN<11, B1, B2>(__VA_ARGS__); break; \
        case 12: FN<12, B1, B2>(__VA_ARGS__); break; \
        case 13: FN<13, B1, B2>(__VA_ARGS__); break; \
        case 14: FN<14, B1, B2>(__VA_ARGS__); break; \
        case 15: FN<15, B1, B2>(__VA_ARGS__); break; \
        case 16: FN<16, B1, B2>(__VA_ARGS__); break; \
        case 17: FN<17, B1, B2>(__VA_ARGS__); break; \
        case 18: FN<18, B1, B2>(__VA_ARGS__); break; \
        case 19: FN<19, B1, B2>(__VA_ARGS__); break; \
        case 20: FN<20, B1, B2>(__VA_ARGS__); break; \
        case 21: FN<21, B1, B2>(__VA_ARGS__); break; \
    }

#define FITQ2_DISPATCH_15_C4(FN, B1, CODE, ...) \
    switch (CODE) { \
        case 7:  FN<7, B1>(__VA_ARGS__); break; \
        case 8:  FN<8, B1>(__VA_ARGS__); break; \
        case 9:  FN<9, B1>(__VA_ARGS__); break; \
        case 10: FN<10, B1>(__VA_ARGS__); break; \
        case 11: FN<11, B1>(__VA_ARGS__); break; \
        case 12: FN<12, B1>(__VA_ARGS__); break; \
        case 13: FN<13, B1>(__VA_ARGS__); break; \
        case 14: FN<14, B1>(__VA_ARGS__); break; \
        case 15: FN<15, B1>(__VA_ARGS__); break; \
        case 16: FN<16, B1>(__VA_ARGS__); break; \
        case 17: FN<17, B1>(__VA_ARGS__); break; \
        case 18: FN<18, B1>(__VA_ARGS__); break; \
        case 19: FN<19, B1>(__VA_ARGS__); break; \
        case 20: FN<20, B1>(__VA_ARGS__); break; \
        case 21: FN<21, B1>(__VA_ARGS__); break; \
    }

extern "C" __global__ void fitq_dequant_tiles_u8(
    const uint32_t* streams, uint32_t* output, int cols, int code, int nvals) {
    FITQ2_DISPATCH_15(dequant_v2, code, streams, output, cols, nvals);
}

extern "C" __global__ void fitq_dequant_tiles_s8(
    const uint32_t* streams, uint32_t* output, int cols, int code) {
    FITQ2_DISPATCH_15_B(dequant_v2, true, false, code, streams, output, cols, 256);
}

extern "C" __global__ void fitq_dequant_tiles_s8_c4(
    const uint32_t* streams, uint32_t* output, int cols, int code) {
    FITQ2_DISPATCH_15_C4(dequant_s8_c4_v2, false, code, streams, output, cols);
}

extern "C" __global__ void fitq_dequant_tiles_s8_centered(
    const uint32_t* streams, uint32_t* output, int cols, int code) {
    FITQ2_DISPATCH_15_B(dequant_v2, true, true, code, streams, output, cols, 256);
}

extern "C" __global__ void fitq_dequant_tiles_s8_centered_c4(
    const uint32_t* streams, uint32_t* output, int cols, int code) {
    FITQ2_DISPATCH_15_C4(dequant_s8_c4_v2, true, code, streams, output, cols);
}

// ============================================================================
// Float IO, Epilogue, and Normative Block-128 Dynamic INT8 Activation Kernel
// ============================================================================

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

__device__ __forceinline__ void write_bf16x2(void* ptr, long long i, float v0, float v1) {
    void* address = static_cast<uint8_t*>(ptr) + i * 2;
    asm volatile("{ .reg .b16 b0, b1; .reg .b32 packed;\n"
                 "  cvt.rn.bf16.f32 b0, %1; cvt.rn.bf16.f32 b1, %2;\n"
                 "  mov.b32 packed, {b0, b1};\n"
                 "  st.global.b32 [%0], packed; }"
                 :: "l"(address), "f"(v0), "f"(v1) : "memory");
}

__device__ __forceinline__ float signed_value(float x, const uint8_t* signs, int col) {
    return signs && ((signs[col >> 3] >> (col & 7)) & 1) ? -x : x;
}

__device__ __forceinline__ int fwht_index(int i) {
    return i + (i >> 5);
}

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

__device__ __forceinline__ void fwht_stages_norm(
    float* data, float* scratch, int size, int rot, float norm) {
    int width = 32;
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
                float r0 = (ab_sum + cd_sum) * norm, r1 = (ab_diff + cd_diff) * norm;
                float r2 = (ab_sum - cd_sum) * norm, r3 = (ab_diff - cd_diff) * norm;
                if (scratch) { scratch[i] = r0; scratch[j] = r1; scratch[k] = r2; scratch[l] = r3; }
                else { data[fwht_index(i)] = r0; data[fwht_index(j)] = r1; data[fwht_index(k)] = r2; data[fwht_index(l)] = r3; }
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
            float r0 = (a + b) * norm, r1 = (a - b) * norm;
            if (scratch) { scratch[lo] = r0; scratch[hi] = r1; }
            else { data[fwht_index(lo)] = r0; data[fwht_index(hi)] = r1; }
        }
    }
}

// FORMAT.md §4 normative Block-b_a8 dynamic INT8 activation quantization (ties-to-even, 1e-8 floor).
extern "C" __global__ void fitq2_fwht_quant_i8_block(
    const void* x, const uint8_t* signs, signed char* output, float* scales, int* sums,
    float* scratch, int K, int rot, int block_size, float norm, int dtype, int act) {
    extern __shared__ float data[];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int num_warps = blockDim.x >> 5;
    long long offset = (long long)blockIdx.x * K;
    long long input_offset = offset * ((act == 1 || act == 3) ? 2 : 1);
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
                    v = (lane & mask) ? (other - v) : (v + other);
                }
            }
            if (i < size) {
                if (rot <= 32) {
                    float vn = (rot > 1) ? (v * norm) : v;
                    if (scratch_batch) scratch_batch[i] = vn;
                    else data[fwht_index(i)] = vn;
                } else {
                    data[fwht_index(i)] = v;
                }
            }
        }
        if (rot > 32) {
            __syncthreads();
            fwht_stages_norm(data, scratch_batch, size, rot, norm);
        }
        __syncthreads();
    }

    const float* transformed = scratch ? scratch + offset : data;
    signed char* row_out = output + offset;
    int num_blocks = K / block_size;
    float* row_scales = scales + (long long)blockIdx.x * num_blocks;
    int* row_sums = sums + (long long)blockIdx.x * num_blocks;

    for (int blk = warp; blk < num_blocks; blk += num_warps) {
        int col0 = blk * block_size;
        float bmax = 0.0f;
        for (int i = lane; i < block_size; i += 32) {
            float v = transformed[scratch ? (col0 + i) : fwht_index(col0 + i)];
            bmax = fmaxf(bmax, fabsf(v));
        }
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1)
            bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, s));
        bmax = fmaxf(bmax, 1e-8f);
        float s_inv = 127.0f / bmax;
        int bsum = 0;
        for (int i = lane; i < block_size; i += 32) {
            float v = transformed[scratch ? (col0 + i) : fwht_index(col0 + i)];
            float r = rintf(v * s_inv);
            int q = (int)fminf(127.0f, fmaxf(-127.0f, r));
            row_out[col0 + i] = (signed char)q;
            bsum += q;
        }
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1)
            bsum += __shfl_xor_sync(0xffffffffu, bsum, s);
        if (lane == 0) {
            row_scales[blk] = bmax / 127.0f;
            row_sums[blk] = bsum;
        }
    }
}

__device__ __forceinline__ float epilogue(
    long long index, int dtype, float val, const void* bias,
    int bias_dtype, int col, const void* residual, int residual_dtype, float res_scale,
    const float* res_scales, int res_scale_stride) {
    if (bias) val += read_float(bias, col, bias_dtype);
    if (residual) {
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

// Accumulate one block's int32 dot product (dot_s8 + 128*sum_a) * x_scale into FP32 f_acc[M, chunk].
extern "C" __global__ void fitq2_block_a8_accum(
    const int* dot_s8, const float* x_scale_blk, const int* sum_a_blk,
    float* f_acc, int chunk, int clear) {
    int row = blockIdx.x;
    int col = blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= chunk) return;
    long long idx = (long long)row * chunk + col;
    int dot_u8 = dot_s8[idx] + 128 * sum_a_blk[row];
    float term = (float)dot_u8 * x_scale_blk[row];
    f_acc[idx] = clear ? term : (f_acc[idx] + term);
}

// Finalize block-A8 FP32 accumulator with factored-centre epilogue, bias, and residual.
extern "C" __global__ void fitq2_block_a8_epilogue(
    const float* f_acc, const float* weighted_sum_a, const float* eff_scale,
    const void* bias, const void* residual, void* out, int N, int chunk,
    int col_offset, long long residual_stride, int dtype, int bias_dtype,
    int residual_dtype, float centre, float res_scale,
    const float* res_scales, int res_scale_stride) {
    int row = blockIdx.x;
    int col = blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= chunk) return;
    long long idx = (long long)row * chunk + col;
    float val = (f_acc[idx] - centre * weighted_sum_a[row]) * eff_scale[col];
    val = epilogue((long long)row * residual_stride + col, dtype, val, bias,
                   bias_dtype, col, residual, residual_dtype, res_scale, res_scales, res_scale_stride);
    write_float(out, (long long)row * N + col_offset + col, dtype, val);
}

// ============================================================================
// Fused SM86 MMA GEMM (Normal 128x64, Small 64x64, Wide 128x256) for All 15 FITQ 2.0 Codes
// ============================================================================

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
struct TileDecodeV2 {
    using S = SpecV2<Code>;
    static constexpr int RingWords = S::coarse_words;
    static constexpr int QuadsPerStep = S::V >> 2;
    uint32_t index, next, hi_index, hi_next;
    uint32_t fine_index, fine_next;
    int shift, fine_shift, fine_next_shift;
    uint32_t fine_mask, fine_next_mask;
    int sub_q;

    __device__ __forceinline__ TileDecodeV2(int lane, uint32_t base) {
        int step = lane / QuadsPerStep;
        sub_q = lane & (QuadsPerStep - 1);
        int start = (step + 1) * S::stride - S::state_bits;
        int start_mod = start < 0 ? (start + RingWords * 32) : start;
        int lo = start_mod >> 5;
        int hi = (lo + (RingWords >> 1)) % RingWords;
        index = base + 4 * lo;
        next = base + 4 * (lo + 1 == RingWords ? 0 : lo + 1);
        hi_index = base + 4 * hi;
        hi_next = base + 4 * (hi + 1 == RingWords ? 0 : hi + 1);
        shift = start_mod & 31;
        fine_index = fine_next = 0;
        fine_shift = fine_next_shift = 0;
        fine_mask = fine_next_mask = 0;
        if constexpr (S::fine_bits == 1 || S::fine_bits == 2 || S::fine_bits == 4) {
            constexpr int per_word = 8 / S::fine_bits;
            fine_index = base + 4 * (RingWords + step / per_word);
            fine_shift = S::fine_bits * (step % per_word);
        } else if constexpr (S::fine_bits == 3) {
            int group = RingWords + 3 * (step >> 3);
            int s = step & 7;
            fine_index = base + 4 * (group + (s < 6 ? (s >> 1) : (s - 6)));
            fine_next = base + 4 * (group + (s < 6 ? (s >> 1) : (s - 5)));
            fine_shift = s < 6 ? 3 * (s & 1) : s;
            fine_next_shift = s == 7 ? 5 : 4;
            fine_mask = s < 6 ? 0x07070707u : (s == 6 ? 0x03030303u : 0x01010101u);
            fine_next_mask = s < 6 ? 0u : (s == 6 ? 0x04040404u : 0x06060606u);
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
__device__ __forceinline__ uint32_t decode_tile_step_v2(
    uint32_t stage, const TileDecodeV2<Code>& layout, uint32_t k0, uint32_t k1) {
    using S = SpecV2<Code>;
    constexpr int bits = S::fine_bits;
    constexpr int offset = 4 * S::words * (KTiles * (NTile / 2) + KTile);
    auto current = load_shared_word<offset>(stage + (NTile % 2 ? layout.hi_index : layout.index));
    auto next = load_shared_word<offset>(stage + (NTile % 2 ? layout.hi_next : layout.next));
    uint32_t state = __funnelshift_lc(next, current, layout.shift);
    state >>= (32 - S::state_bits);
    uint32_t fine = 0u;
    constexpr int fine_offset = offset + (NTile % 2) * 16 * bits;
    if constexpr (bits == 1) {
        fine = (load_shared_word<fine_offset>(stage + layout.fine_index) >> layout.fine_shift) & 0x01010101u;
    } else if constexpr (bits == 2 || bits == 4) {
        constexpr uint32_t mask = bits == 2 ? 0x03030303u : 0x0F0F0F0Fu;
        fine = (load_shared_word<fine_offset>(stage + layout.fine_index) >> layout.fine_shift) & mask;
    } else if constexpr (bits == 3) {
        auto first = load_shared_word<fine_offset>(stage + layout.fine_index);
        auto second = load_shared_word<fine_offset>(stage + layout.fine_next);
        fine = ((first >> layout.fine_shift) & layout.fine_mask) |
               ((second >> layout.fine_next_shift) & layout.fine_next_mask);
    }
    return decode_quad_v2<Code>(state, k0, k1, fine, layout.sub_q);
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
__device__ __forceinline__ void gemm_v2(
    const signed char* x, const uint32_t* weights, const float* x_scale, const int* sum_a,
    const float* eff_scale, const void* bias, const void* residual, void* out,
    int M, int N, int K, int dtype, int bias_dtype, int residual_dtype, float res_scale,
    const float* res_scales, int res_scale_stride) {
    using S = SpecV2<Code>;
    constexpr int W = S::words;
    constexpr int STAGES = 3, BN = 64, GROUP_M = 8, M_TILES = BM / 32;
    constexpr int BK = BM == 128 ? 64 : 32;
    constexpr int K_TILES = BK / 16;
    constexpr int A_ROW_WORDS = BK == 64 ? 16 : 12;
    constexpr int A_STAGE_WORDS = BM * A_ROW_WORDS;
    constexpr int B_STAGE_WORDS = BK == 64 ? 768 : 8 * W;
    constexpr int N_WARPS = BM == 128 ? 4 : 2;
    constexpr int N_TILES = BN / (8 * N_WARPS);
    __shared__ __align__(16) uint32_t a[STAGES][A_STAGE_WORDS], b[STAGES][B_STAGE_WORDS];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int group = lane >> 2, tid = lane & 3;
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
    asm volatile("cp.async.commit_group;" ::: "memory");

    uint32_t a_load = (uint32_t)__cvta_generic_to_shared(a[0]);
    uint32_t a_lane = 4 * a_shared_word<BK>(warp_row + (lane & 15), lane >> 4);
    uint32_t b_base = (uint32_t)__cvta_generic_to_shared(
        b[0] + (warp % N_WARPS) * (N_TILES / 2) * K_TILES * W);
    int phase = (lane / (S::V >> 2)) & 3;
    uint32_t k0 = decode_k0_v2(phase), k1 = decode_k1_v2(phase);
    TileDecodeV2<Code> layout(lane, b_base);
    asm volatile("" : "+r"(a_lane), "+r"(k0), "+r"(layout.index), "+r"(layout.next), "+r"(layout.shift));
    asm volatile("" : "+r"(layout.hi_index), "+r"(layout.hi_next));
    if constexpr (S::mode == 2 || S::mode == 3 || (S::mode == 1 && S::V == 8))
        asm volatile("" : "+r"(k1));
    if constexpr (S::fine_bits > 0)
        asm volatile("" : "+r"(layout.fine_index), "+r"(layout.fine_shift));
    if constexpr (S::fine_bits == 3)
        asm volatile("" : "+r"(layout.fine_next), "+r"(layout.fine_next_shift),
                          "+r"(layout.fine_mask), "+r"(layout.fine_next_mask));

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
                    b0 = decode_tile_step_v2<Code, 0, 0, K_TILES>(bv, layout, k0, k1);
                    b1 = decode_tile_step_v2<Code, 0, 1, K_TILES>(bv, layout, k0, k1);
                } else if (n == 1) {
                    b0 = decode_tile_step_v2<Code, 1, 0, K_TILES>(bv, layout, k0, k1);
                    b1 = decode_tile_step_v2<Code, 1, 1, K_TILES>(bv, layout, k0, k1);
                } else if (n == 2) {
                    b0 = decode_tile_step_v2<Code, 2, 0, K_TILES>(bv, layout, k0, k1);
                    b1 = decode_tile_step_v2<Code, 2, 1, K_TILES>(bv, layout, k0, k1);
                } else {
                    b0 = decode_tile_step_v2<Code, 3, 0, K_TILES>(bv, layout, k0, k1);
                    b1 = decode_tile_step_v2<Code, 3, 1, K_TILES>(bv, layout, k0, k1);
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
                int col = col_base + warp_col + 8 * n + 2 * tid + (i & 1);
                if (row < M && col < N) {
                    float val = ((float)accum[n][m][i] - S::centre * (float)sum_a[row]) *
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

template<int Code>
__device__ __forceinline__ void gemm_wide_v2(
    const signed char* x, const uint32_t* weights, const float* x_scale, const int* sum_a,
    const float* eff_scale, const void* bias, const void* residual, void* out,
    int M, int N, int K, int dtype, int bias_dtype, int residual_dtype, float res_scale,
    const float* res_scales, int res_scale_stride) {
    using S = SpecV2<Code>;
    constexpr int W = S::words;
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

    int a_row = thread >> 2;
    int a_chunk = thread & 3;
    int row = row_base + a_row;
    int valid_a_bytes = (row < M ? 16 : 0) | (row + 64 < M ? 16 << 8 : 0);
    auto a_gmem = reinterpret_cast<unsigned long long>(x) + (long long)row * K + 16 * a_chunk;
    uint32_t a_smem = (uint32_t)__cvta_generic_to_shared(a_base + a_shared_word<BK>(a_row, a_chunk));

    constexpr int B_CHUNKS_PER_N_TILE = K_TILES * W / 4;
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
    uint32_t a_lane = 4 * a_shared_word<BK>(lane & 15, lane >> 4);
    uint32_t b_base = (uint32_t)__cvta_generic_to_shared(b_base_smem + warp * 2 * K_TILES * W);
    int phase = (lane / (S::V >> 2)) & 3;
    uint32_t k0 = decode_k0_v2(phase), k1 = decode_k1_v2(phase);
    TileDecodeV2<Code> layout(lane, b_base);
    asm volatile("" : "+r"(a_lane), "+r"(k0), "+r"(layout.index), "+r"(layout.next), "+r"(layout.shift));
    asm volatile("" : "+r"(layout.hi_index), "+r"(layout.hi_next));
    if constexpr (S::mode == 2 || S::mode == 3 || (S::mode == 1 && S::V == 8))
        asm volatile("" : "+r"(k1));
    if constexpr (S::fine_bits > 0)
        asm volatile("" : "+r"(layout.fine_index), "+r"(layout.fine_shift));
    if constexpr (S::fine_bits == 3)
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

            uint32_t b0_cur = decode_tile_step_v2<Code, 0, 0, K_TILES>(bv, layout, k0, k1);
            uint32_t b1_cur = decode_tile_step_v2<Code, 0, 1, K_TILES>(bv, layout, k0, k1);
            #pragma unroll
            for (int n = 0; n < N_TILES; ++n) {
                uint32_t b0_next = 0, b1_next = 0;
                if (n == 0) {
                    b0_next = decode_tile_step_v2<Code, 1, 0, K_TILES>(bv, layout, k0, k1);
                    b1_next = decode_tile_step_v2<Code, 1, 1, K_TILES>(bv, layout, k0, k1);
                } else if (n == 1) {
                    b0_next = decode_tile_step_v2<Code, 2, 0, K_TILES>(bv, layout, k0, k1);
                    b1_next = decode_tile_step_v2<Code, 2, 1, K_TILES>(bv, layout, k0, k1);
                } else if (n == 2) {
                    b0_next = decode_tile_step_v2<Code, 3, 0, K_TILES>(bv, layout, k0, k1);
                    b1_next = decode_tile_step_v2<Code, 3, 1, K_TILES>(bv, layout, k0, k1);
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
        if (r0 < M) { xs_lo[m] = x_scale[r0]; cs_lo[m] = S::centre * (float)sum_a[r0]; }
        if (r1 < M) { xs_hi[m] = x_scale[r1]; cs_hi[m] = S::centre * (float)sum_a[r1]; }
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

#define FITQ2_GEMM_TILE(NAME, CODE, BM) \
extern "C" __global__ __launch_bounds__(2 * BM, 2) \
void fitq_gemm_sm86_##NAME( \
    const signed char* x, const uint32_t* weights, const float* x_scale, const int* sum_a, \
    const float* eff_scale, const void* bias, const void* residual, void* out, \
    int M, int N, int K, int dtype, int bias_dtype, int residual_dtype, float res_scale, \
    const float* res_scales, int res_scale_stride) { \
    gemm_v2<CODE, BM>(x, weights, x_scale, sum_a, eff_scale, bias, residual, out, \
                      M, N, K, dtype, bias_dtype, residual_dtype, res_scale, res_scales, res_scale_stride); \
}
#define FITQ2_GEMM_WIDE(NAME, CODE) \
extern "C" __global__ __launch_bounds__(256, 1) \
void fitq_gemm_sm86_##NAME##_wide( \
    const signed char* x, const uint32_t* weights, const float* x_scale, const int* sum_a, \
    const float* eff_scale, const void* bias, const void* residual, void* out, \
    int M, int N, int K, int dtype, int bias_dtype, int residual_dtype, float res_scale, \
    const float* res_scales, int res_scale_stride) { \
    gemm_wide_v2<CODE>(x, weights, x_scale, sum_a, eff_scale, bias, residual, out, \
                       M, N, K, dtype, bias_dtype, residual_dtype, res_scale, res_scales, res_scale_stride); \
}
#define FITQ2_GEMM(NAME, CODE) \
FITQ2_GEMM_TILE(NAME, CODE, 128) \
FITQ2_GEMM_TILE(NAME##_small, CODE, 64) \
FITQ2_GEMM_WIDE(NAME, CODE)

FITQ2_GEMM(fq0p5,  7)
FITQ2_GEMM(fq0p75, 8)
FITQ2_GEMM(fq1,    9)
FITQ2_GEMM(fq1p25, 10)
FITQ2_GEMM(fq1p5,  11)
FITQ2_GEMM(fq1p75, 12)
FITQ2_GEMM(fq2,    13)
FITQ2_GEMM(fq2p5,  14)
FITQ2_GEMM(fq3,    15)
FITQ2_GEMM(fq3p5,  16)
FITQ2_GEMM(fq4,    17)
FITQ2_GEMM(fq4p5,  18)
FITQ2_GEMM(fq5,    19)
FITQ2_GEMM(fq5p5,  20)
FITQ2_GEMM(fq6,    21)
