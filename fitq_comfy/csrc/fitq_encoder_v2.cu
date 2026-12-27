// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 IHaBiS02 / comfyui-fitq contributors
// FITQ 2.0 two-pass tail-biting beam Viterbi encoder (beam 1..128, starts in {1, 2, 4}).
// Compiled via NVRTC (zero nvcc required). Implements FITQ 2.0 codec constants and stream
// packing from Morrowmake/fitq FORMAT.md (Copyright 2026 Morrowmake, CC BY 4.0).
using Word = unsigned int;
using Key = unsigned long long;
constexpr Key invalid = ~0ull;
constexpr unsigned full_warp = 0xffffffffu;

template<int Code> struct SpecV2;

template<> struct SpecV2<7>  { static constexpr int V=16, steps=16, stride=8,  state_bits=32, fine_bits=0, words=4,  coarse_words=4,  sc=1, delta=0, mode=19; static constexpr Word state_mask=0xFFFFFFFFu; static constexpr float centre=1.5f;   };
template<> struct SpecV2<8>  { static constexpr int V=16, steps=16, stride=12, state_bits=32, fine_bits=0, words=6,  coarse_words=6,  sc=1, delta=0, mode=17; static constexpr Word state_mask=0xFFFFFFFFu; static constexpr float centre=1.0f;   };
template<> struct SpecV2<9>  { static constexpr int V=8,  steps=32, stride=8,  state_bits=32, fine_bits=0, words=8,  coarse_words=8,  sc=1, delta=0, mode=16; static constexpr Word state_mask=0xFFFFFFFFu; static constexpr float centre=7.5f;   };
template<> struct SpecV2<10> { static constexpr int V=8,  steps=32, stride=10, state_bits=32, fine_bits=0, words=10, coarse_words=10, sc=1, delta=0, mode=1;  static constexpr Word state_mask=0xFFFFFFFFu; static constexpr float centre=15.0f;  };
template<> struct SpecV2<11> { static constexpr int V=8,  steps=32, stride=12, state_bits=32, fine_bits=0, words=12, coarse_words=12, sc=1, delta=0, mode=1;  static constexpr Word state_mask=0xFFFFFFFFu; static constexpr float centre=15.0f;  };
template<> struct SpecV2<12> { static constexpr int V=4,  steps=64, stride=7,  state_bits=32, fine_bits=0, words=14, coarse_words=14, sc=1, delta=0, mode=1;  static constexpr Word state_mask=0xFFFFFFFFu; static constexpr float centre=15.0f;  };
template<> struct SpecV2<13> { static constexpr int V=4,  steps=64, stride=8,  state_bits=32, fine_bits=0, words=16, coarse_words=16, sc=1, delta=0, mode=2;  static constexpr Word state_mask=0xFFFFFFFFu; static constexpr float centre=22.5f;  };
template<> struct SpecV2<14> { static constexpr int V=4,  steps=64, stride=10, state_bits=32, fine_bits=0, words=20, coarse_words=20, sc=1, delta=0, mode=2;  static constexpr Word state_mask=0xFFFFFFFFu; static constexpr float centre=22.5f;  };
template<> struct SpecV2<15> { static constexpr int V=4,  steps=64, stride=8,  state_bits=32, fine_bits=1, words=24, coarse_words=16, sc=1, delta=8, mode=1;  static constexpr Word state_mask=0xFFFFFFFFu; static constexpr float centre=19.0f;  };
template<> struct SpecV2<16> { static constexpr int V=4,  steps=64, stride=6,  state_bits=24, fine_bits=2, words=28, coarse_words=12, sc=1, delta=4, mode=1;  static constexpr Word state_mask=0x00FFFFFFu; static constexpr float centre=21.0f;  };
template<> struct SpecV2<17> { static constexpr int V=4,  steps=64, stride=8,  state_bits=32, fine_bits=2, words=32, coarse_words=16, sc=1, delta=4, mode=2;  static constexpr Word state_mask=0xFFFFFFFFu; static constexpr float centre=28.5f;  };
template<> struct SpecV2<18> { static constexpr int V=4,  steps=64, stride=10, state_bits=32, fine_bits=2, words=36, coarse_words=20, sc=1, delta=4, mode=2;  static constexpr Word state_mask=0xFFFFFFFFu; static constexpr float centre=28.5f;  };
template<> struct SpecV2<19> { static constexpr int V=4,  steps=64, stride=8,  state_bits=32, fine_bits=3, words=40, coarse_words=16, sc=4, delta=7, mode=2;  static constexpr Word state_mask=0xFFFFFFFFu; static constexpr float centre=114.5f; };
template<> struct SpecV2<20> { static constexpr int V=4,  steps=64, stride=6,  state_bits=24, fine_bits=4, words=44, coarse_words=12, sc=3, delta=4, mode=2;  static constexpr Word state_mask=0x00FFFFFFu; static constexpr float centre=97.5f;  };
template<> struct SpecV2<21> { static constexpr int V=4,  steps=64, stride=8,  state_bits=32, fine_bits=4, words=48, coarse_words=16, sc=3, delta=4, mode=3;  static constexpr Word state_mask=0xFFFFFFFFu; static constexpr float centre=120.0f; };

__device__ __forceinline__ Word phase_constant(int phase, Word a, Word b, Word c, Word d) {
    return phase & 2 ? (phase & 1 ? d : c) : (phase & 1 ? b : a);
}

__device__ __forceinline__ Word k0_for(int step) {
    return phase_constant(step & 3, 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u);
}

__device__ __forceinline__ Word k1_for(int step) {
    return phase_constant(step & 3, 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u);
}

template<int Code>
__device__ __forceinline__ float score_v2(
    Word state, Word k0, Word k1, const float4* target_step, Word* decoded_out, Word& fine_out) {
    using S = SpecV2<Code>;
    constexpr Word mask = 0x0f0f0f0fu;
    constexpr int nq = S::V >> 2;
    Word a = state * k0;
    Word b = state * k1;
    fine_out = 0u;
    float error = 0.f;
    #pragma unroll
    for (int qi = 0; qi < nq; ++qi) {
        Word cw;
        if constexpr (S::mode == 19) {
            cw = (a >> (2 * qi)) & 0x03030303u;
        } else if constexpr (S::mode == 17) {
            Word s = a - ((a >> 1) & 0x55555555u);
            cw = (s >> (2 * qi)) & 0x03030303u;
        } else if constexpr (S::mode == 16) {
            cw = (qi == 0) ? (a & mask) : ((a >> 4) & mask);
        } else if constexpr (S::mode == 1) {
            Word x = (S::V == 8 && qi == 1) ? b : a;
            cw = (x & mask) + ((x >> 4) & mask);
        } else if constexpr (S::mode == 2) {
            cw = (a & mask) + ((a >> 4) & mask) + (b & mask);
        } else {
            cw = (a & mask) + ((a >> 4) & mask) + (b & mask) + ((b >> 4) & mask);
        }
        float4 tgt = target_step[qi];
        float tv[4] = {tgt.x, tgt.y, tgt.z, tgt.w};
        Word dq = 0u;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            int q = S::sc * int((cw >> (8 * e)) & 255u);
            if constexpr (S::fine_bits > 0) {
                float f = rintf((tv[e] - float(q)) / float(S::delta));
                int bits = int(fminf(fmaxf(f, 0.f), float((1 << S::fine_bits) - 1)));
                q += S::delta * bits;
                fine_out |= Word(bits) << (8 * e);
            }
            dq |= Word(q) << (8 * e);
            float diff = float(q) - tv[e];
            error += diff * diff;
        }
        if (decoded_out) decoded_out[qi] = dq;
    }
    return error;
}

template<int Size, bool Merge>
__device__ __forceinline__ void bitonic(Key (&keys)[Size / 32], int lane) {
    #pragma unroll
    for (int width = Merge ? Size : 2; width <= Size; width *= 2) {
        #pragma unroll
        for (int stride = width / 2; stride > 0; stride /= 2) {
            Key next[Size / 32];
            #pragma unroll
            for (int i = 0; i < Size / 32; ++i) {
                int pos = i * 32 + lane;
                Key other = stride >= 32 ? keys[i ^ (stride / 32)]
                                         : __shfl_xor_sync(full_warp, keys[i], stride);
                bool low = ((pos & width) == 0) == ((pos & stride) == 0);
                next[i] = (keys[i] < other) == low ? keys[i] : other;
            }
            #pragma unroll
            for (int i = 0; i < Size / 32; ++i) keys[i] = next[i];
        }
    }
}

template<int Capacity>
struct BeamV2 {
    Key warp_keys[8][Capacity];
    Word states[2][Capacity];
    float costs[2][Capacity];
    int owners[Capacity];
    int count;
    Word origin;
    float best_cost;
    Word history[64][Capacity];
    float4 target[64];
    Word path_states[64];
    Word symbols[64];
    Word fine[64];
};

template<int Code, int Capacity>
__device__ __forceinline__ void advance_v2(BeamV2<Capacity>& beam, int step, int input_step,
                                           int width, int fixed_bits, Word fixed_symbol) {
    using S = SpecV2<Code>;
    constexpr int nq = S::V >> 2;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int parity = step & 1;
    Word* states = beam.states[parity];
    float* costs = beam.costs[parity];
    if (tid == 0) beam.count = 0;
    __syncthreads();

    constexpr Word suffix_mask = S::state_mask >> S::stride;
    if (tid < width && costs[tid] >= 0.f) {
        Word suffix = states[tid] & suffix_mask;
        int earlier = 0;
        while (earlier < tid && (states[earlier] & suffix_mask) != suffix) ++earlier;
        if (earlier == tid) beam.owners[atomicAdd(&beam.count, 1)] = tid;
    }
    __syncthreads();

    int free_bits = S::stride - fixed_bits;
    int free_symbols = 1 << free_bits;
    int transitions = beam.count * free_symbols;
    Word k0 = k0_for(input_step), k1 = k1_for(input_step);
    const float4* tgt_ptr = beam.target + input_step * nq;
    Key best[Capacity / 32];
    #pragma unroll
    for (int i = 0; i < Capacity / 32; ++i) best[i] = invalid;
    Key cutoff = invalid;
    for (int batch = warp * Capacity; batch < transitions; batch += 8 * Capacity) {
        Key fresh[Capacity / 32];
        bool improves = false;
        #pragma unroll
        for (int i = 0; i < Capacity / 32; ++i) {
            int index = batch + 32 * i + lane;
            Key key = invalid;
            if (index < transitions) {
                int parent = beam.owners[index >> free_bits];
                Word symbol = ((index & (free_symbols - 1)) << fixed_bits) | fixed_symbol;
                Word state = ((states[parent] << S::stride) | symbol) & S::state_mask;
                Word f_tmp;
                float cost = costs[parent] + score_v2<Code>(state, k0, k1, tgt_ptr, nullptr, f_tmp);
                cost = cost >= 0.f ? cost : __uint_as_float(0x7f800000);
                key = (Key(__float_as_uint(cost)) << 32) | (Word(parent) << 16) | symbol;
            }
            fresh[i] = key;
            improves |= key < cutoff;
        }
        if (__any_sync(full_warp, improves)) {
            bitonic<Capacity, false>(fresh, lane);
            #pragma unroll
            for (int i = 0; i < Capacity / 32; ++i) {
                Key other = __shfl_xor_sync(full_warp, fresh[Capacity / 32 - 1 - i], 31);
                if (other < best[i]) best[i] = other;
            }
            bitonic<Capacity, true>(best, lane);
            cutoff = __shfl_sync(full_warp, best[Capacity / 32 - 1], 31);
        }
    }
    #pragma unroll
    for (int i = 0; i < Capacity / 32; ++i) beam.warp_keys[warp][32 * i + lane] = best[i];
    if (tid < width) beam.costs[parity ^ 1][tid] = -1.f;
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < Capacity / 32; ++i) {
        Key key = best[i];
        int rank = 32 * i + lane;
        if (key == invalid || rank >= width) continue;
        for (int w = 0; w < 8 && rank < width; ++w) {
            if (w == warp) continue;
            int lo = 0, hi = width - rank;
            while (lo < hi) {
                int mid = (lo + hi) >> 1;
                if (beam.warp_keys[w][mid] < key) lo = mid + 1;
                else hi = mid;
            }
            rank += lo;
        }
        if (rank < width) {
            Word edge = Word(key);
            beam.history[step][rank] = edge;
            beam.states[parity ^ 1][rank] =
                ((states[edge >> 16] << S::stride) | (edge & 65535u)) & S::state_mask;
            beam.costs[parity ^ 1][rank] = __uint_as_float(Word(key >> 32));
        }
    }
    __syncthreads();
}

template<int Code, int Capacity>
__device__ void encode_v2(const float* targets, Word* streams, Word* values,
                          float unit, int width, int starts) {
    using S = SpecV2<Code>;
    constexpr int nq = S::V >> 2;
    constexpr int half = S::steps >> 1;
    constexpr int LG = S::state_bits - S::stride;
    constexpr int n_origin_steps = (S::state_bits + S::stride - 1) / S::stride;

    __shared__ BeamV2<Capacity> beam;
    int tid = threadIdx.x;
    if (tid < 64) {
        float4 x = reinterpret_cast<const float4*>(targets)[64ull * blockIdx.x + tid];
        beam.target[tid] = make_float4(x.x / unit + S::centre, x.y / unit + S::centre,
                                       x.z / unit + S::centre, x.w / unit + S::centre);
    }
    if (tid == 0) beam.best_cost = __uint_as_float(0x7f800000);
    __syncthreads();

    int n_starts = (starts == 4) ? 4 : ((starts == 2) ? 2 : 1);
    int roll_stride = S::steps / n_starts;

    for (int s_idx = 0; s_idx < n_starts; ++s_idx) {
        int roll0 = s_idx * roll_stride;
        if (tid == 0) beam.origin = 0u;
        __syncthreads();

        for (int pass = 0; pass < 2; ++pass) {
            if (tid < width) {
                beam.states[0][tid] = beam.origin;
                beam.costs[0][tid] = tid == 0 ? 0.f : -1.f;
            }
            __syncthreads();
            for (int step = 0; step < S::steps; ++step) {
                int remaining = (S::steps - 1 - step) * S::stride;
                int fixed = pass ? min(S::stride, max(0, LG - remaining)) : 0;
                Word symbol = fixed ? ((beam.origin >> remaining) & ((1u << fixed) - 1u)) : 0u;
                int input_step = (roll0 + step + (pass ? 0 : half)) & (S::steps - 1);
                advance_v2<Code>(beam, step, input_step, width, fixed, symbol);
            }
            if (tid == 0) {
                int rank = 0;
                if (pass == 0) {
                    Word origin = 0u;
                    for (int step = S::steps - 1; step >= half - n_origin_steps; --step) {
                        Word edge = beam.history[step][rank];
                        if (step < half) {
                            int sh = (half - 1 - step) * S::stride;
                            if (sh < 32) origin |= (edge & 65535u) << sh;
                        }
                        rank = edge >> 16;
                    }
                    beam.origin = origin & S::state_mask;
                } else {
                    float final_cost = beam.costs[S::steps & 1][0];
                    if (s_idx == 0 || final_cost < beam.best_cost) {
                        beam.best_cost = final_cost;
                        Word local_sym[64];
                        for (int step = S::steps - 1; step >= 0; --step) {
                            Word edge = beam.history[step][rank];
                            local_sym[step] = edge & 65535u;
                            rank = edge >> 16;
                        }
                        Word state = beam.origin;
                        for (int step = 0; step < S::steps; ++step) {
                            state = ((state << S::stride) | local_sym[step]) & S::state_mask;
                            int tx = (roll0 + step) & (S::steps - 1);
                            beam.symbols[tx] = local_sym[step];
                            beam.path_states[tx] = state;
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid < S::steps) {
        Word dq[4];
        Word f = 0u;
        score_v2<Code>(beam.path_states[tid], k0_for(tid), k1_for(tid), beam.target + tid * nq, dq, f);
        #pragma unroll
        for (int qi = 0; qi < nq; ++qi) {
            values[64ull * blockIdx.x + tid * nq + qi] = dq[qi];
        }
        beam.fine[tid] = f;
    }
    __syncthreads();

    Word* output = streams + static_cast<unsigned long long>(blockIdx.x) * S::words;
    if (tid < S::coarse_words) {
        Word word = 0u;
        #pragma unroll
        for (int bit = 0; bit < 32; ++bit) {
            int pos = 32 * tid + bit;
            word = (word << 1) | ((beam.symbols[pos / S::stride] >> (S::stride - 1 - pos % S::stride)) & 1u);
        }
        output[tid] = word;
    }
    if constexpr (S::fine_bits != 0) {
        constexpr int fine_words = 8 * S::fine_bits;
        if (tid < fine_words) {
            Word word = 0u;
            if constexpr (S::fine_bits == 3) {
                int base = 8 * (tid / 3), slot = tid % 3;
                word = beam.fine[base + 2 * slot] | (beam.fine[base + 2 * slot + 1] << 3);
                if (slot == 0) word |= (beam.fine[base + 6] & 0x03030303u) << 6;
                if (slot == 1) word |= ((beam.fine[base + 6] & 0x04040404u) << 4)
                                     | ((beam.fine[base + 7] & 0x01010101u) << 7);
                if (slot == 2) word |= (beam.fine[base + 7] & 0x06060606u) << 5;
            } else {
                constexpr int spw = 8 / S::fine_bits;
                #pragma unroll
                for (int i = 0; i < spw; ++i)
                    word |= beam.fine[tid * spw + i] << (i * S::fine_bits);
            }
            output[S::coarse_words + tid] = word;
        }
    }
}

#define FITQ2_ENCODER(name, code, capacity) \
extern "C" __global__ __launch_bounds__(256) void fitq_encode_##name##_##capacity( \
    const float* targets, Word* streams, Word* values, float unit, int width, int starts) { \
    encode_v2<code, capacity>(targets, streams, values, unit, width, starts); \
}

#define FITQ2_CODE(name, code) \
    FITQ2_ENCODER(name, code, 32) \
    FITQ2_ENCODER(name, code, 64) \
    FITQ2_ENCODER(name, code, 128)

FITQ2_CODE(fq0p5,  7)
FITQ2_CODE(fq0p75, 8)
FITQ2_CODE(fq1,    9)
FITQ2_CODE(fq1p25, 10)
FITQ2_CODE(fq1p5,  11)
FITQ2_CODE(fq1p75, 12)
FITQ2_CODE(fq2,    13)
FITQ2_CODE(fq2p5,  14)
FITQ2_CODE(fq3,    15)
FITQ2_CODE(fq3p5,  16)
FITQ2_CODE(fq4,    17)
FITQ2_CODE(fq4p5,  18)
FITQ2_CODE(fq5,    19)
FITQ2_CODE(fq5p5,  20)
FITQ2_CODE(fq6,    21)
