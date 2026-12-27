// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 IHaBiS02 / comfyui-fitq contributors
// FITQ 1.0 two-pass tail-biting beam Viterbi. Compiled by NVRTC.
// Implements the FITQ 1.0 codec constants and packing specification from
// Morrowmake/fitq FORMAT.md (Copyright 2026 Morrowmake, CC BY 4.0).
using Word = unsigned int;
using Key = unsigned long long;
constexpr Key invalid = ~0ull;
constexpr unsigned full_warp = 0xffffffffu;

template<int Code>
struct Spec {
    static constexpr int stride = Code < 3 ? 8 + 2 * Code : Code == 3 ? 6 : 8;
    static constexpr int state_bits = Code == 3 ? 24 : 32;
    static constexpr Word state_mask = ~0u >> (32 - state_bits);
    static constexpr int coarse_words = 2 * stride;
    static constexpr int fine_bits = Code < 3 ? 0 : Code <= 4 ? 2 : Code - 2;
    static constexpr int words = coarse_words + 8 * fine_bits;
    static constexpr int sc = Code <= 4 ? 1 : 4;
    static constexpr int delta = Code <= 4 ? 4 : Code == 5 ? 7 : 3;
    static constexpr float centre = (Code < 3 ? 32347 : Code == 3 ? 5376 :
                                     Code == 4 ? 7296 : Code == 5 ? 29312 : 28800) / 256.f;
};

__device__ __forceinline__ Word phase_constant(int phase, Word a, Word b, Word c, Word d) {
    return phase & 2 ? (phase & 1 ? d : c) : (phase & 1 ? b : a);
}

template<int Code>
__device__ __forceinline__ Word k0_for(int step) {
    if constexpr (Code < 3)
        return phase_constant(step, 0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu);
    return phase_constant(step, 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u);
}

__device__ __forceinline__ Word k1_for(int step) {
    return phase_constant(step, 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u);
}

template<int Code>
__device__ __forceinline__ float score(Word state, Word k0, Word k1, float4 target,
                                       Word& decoded, Word& fine) {
    using S = Spec<Code>;
    Word a = state * k0;
    Word base;
    if constexpr (Code < 3) {
        base = (a & 0x87878787u) * 17u + a;
    } else {
        constexpr Word mask = 0x0f0f0f0fu;
        base = (a & mask) + ((a >> 4) & mask);
        if constexpr (Code != 3) base += (state * k1) & mask;
    }
    float targets[] = {target.x, target.y, target.z, target.w};
    decoded = fine = 0;
    float error = 0;
    #pragma unroll
    for (int v = 0; v < 4; ++v) {
        int q = S::sc * int((base >> (8 * v)) & 255);
        if constexpr (S::fine_bits > 0) {
            float f = rintf((targets[v] - q) / S::delta);
            int bits = int(fminf(fmaxf(f, 0.f), (1 << S::fine_bits) - 1));
            q += S::delta * bits;
            fine |= Word(bits) << (8 * v);
        }
        decoded |= Word(q) << (8 * v);
        float diff = q - targets[v];
        error += diff * diff;
    }
    return error;
}

// One sorted list per warp, striped over lanes in groups of 32 entries.
// Large bitonic strides exchange registers and small strides exchange lanes.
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
struct Beam {
    Key warp_keys[8][Capacity];
    Word states[2][Capacity];
    float costs[2][Capacity];
    int owners[Capacity];
    int count;
    Word origin;
    Word history[64][Capacity];
    float4 target[64];
    Word path_states[64];
    Word symbols[64];
    Word fine[64];
};

template<int Code, int Capacity>
__device__ __forceinline__ void advance(Beam<Capacity>& beam, int step, int input_step,
                                        int width, int fixed_bits, Word fixed_symbol) {
    using S = Spec<Code>;
    int tid = threadIdx.x;
    int lane = tid % 32;
    int warp = tid / 32;
    int parity = step & 1;
    Word* states = beam.states[parity];
    float* costs = beam.costs[parity];
    if (tid == 0) beam.count = 0;
    __syncthreads();

    // Parents are ranked by cost. Equal low suffixes have identical successor
    // sets, so only the first (cheapest) parent of a suffix can win.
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
    Word k0 = k0_for<Code>(input_step), k1 = k1_for(input_step);
    float4 target = beam.target[input_step];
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
                Word q, f;
                float cost = costs[parent] + score<Code>(state, k0, k1, target, q, f);
                // Map NaN to +infinity, keeping valid candidates ahead of padding.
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

    // The rank of each candidate is its warp rank plus insertion positions
    // in the other sorted lists. Keys are unique after suffix deduplication.
    #pragma unroll
    for (int i = 0; i < Capacity / 32; ++i) {
        Key key = best[i];
        int rank = 32 * i + lane;
        if (key == invalid || rank >= width) continue;
        for (int w = 0; w < 8 && rank < width; ++w) {
            if (w == warp) continue;
            int lo = 0, hi = width - rank;
            while (lo < hi) {
                int mid = (lo + hi) / 2;
                if (beam.warp_keys[w][mid] < key) lo = mid + 1;
                else hi = mid;
            }
            rank += lo;
        }
        if (rank < width) {
            Word edge = Word(key);
            beam.history[step][rank] = edge;
            beam.states[parity ^ 1][rank] =
                ((states[edge >> 16] << S::stride) | (edge & 65535)) & S::state_mask;
            beam.costs[parity ^ 1][rank] = __uint_as_float(Word(key >> 32));
        }
    }
    __syncthreads();
}

template<int Code, int Capacity>
__device__ void encode(const float* targets, Word* streams, Word* values, float unit, int width) {
    using S = Spec<Code>;
    __shared__ Beam<Capacity> beam;
    int tid = threadIdx.x;
    if (tid < 64) {
        float4 x = reinterpret_cast<const float4*>(targets)[64ull * blockIdx.x + tid];
        beam.target[tid] = make_float4(x.x / unit + S::centre, x.y / unit + S::centre,
                                       x.z / unit + S::centre, x.w / unit + S::centre);
    }
    if (tid == 0) beam.origin = 0;
    __syncthreads();

    for (int pass = 0; pass < 2; ++pass) {
        if (tid < width) {
            beam.states[0][tid] = beam.origin;
            beam.costs[0][tid] = tid == 0 ? 0.f : -1.f;
        }
        for (int step = 0; step < 64; ++step) {
            int remaining = (63 - step) * S::stride;
            int fixed = pass ? min(S::stride, max(0, S::state_bits - remaining)) : 0;
            Word symbol = fixed ? (beam.origin >> remaining) & ((1u << fixed) - 1) : 0;
            advance<Code>(beam, step, (step + (pass ? 0 : 32)) & 63, width, fixed, symbol);
        }
        if (tid == 0) {
            int rank = 0;
            if (pass == 0) {
                Word origin = 0;
                for (int step = 63; step >= 32 - (S::state_bits + S::stride - 1) / S::stride; --step) {
                    Word edge = beam.history[step][rank];
                    if (step <= 31) origin |= (edge & 65535) << ((31 - step) * S::stride);
                    rank = edge >> 16;
                }
                beam.origin = origin & S::state_mask;
            } else {
                for (int step = 63; step >= 0; --step) {
                    Word edge = beam.history[step][rank];
                    beam.symbols[step] = edge & 65535;
                    rank = edge >> 16;
                }
                Word state = beam.origin;
                for (int step = 0; step < 64; ++step) {
                    state = ((state << S::stride) | beam.symbols[step]) & S::state_mask;
                    beam.path_states[step] = state;
                }
            }
        }
        __syncthreads();
    }

    if (tid < 64) {
        Word q, f;
        score<Code>(beam.path_states[tid], k0_for<Code>(tid), k1_for(tid), beam.target[tid], q, f);
        values[64ull * blockIdx.x + tid] = q;
        beam.fine[tid] = f;
    }
    __syncthreads();
    Word* output = streams + static_cast<unsigned long long>(blockIdx.x) * S::words;
    if (tid < S::coarse_words) {
        Word word = 0;
        #pragma unroll
        for (int bit = 0; bit < 32; ++bit) {
            int pos = 32 * tid + bit;
            word = (word << 1) | ((beam.symbols[pos / S::stride] >> (S::stride - 1 - pos % S::stride)) & 1);
        }
        output[tid] = word;
    }
    if constexpr (S::fine_bits != 0) {
        if (tid < 8 * S::fine_bits) {
            Word word;
            if constexpr (S::fine_bits == 3) {
                int base = 8 * (tid / 3), slot = tid % 3;
                word = beam.fine[base + 2 * slot] | (beam.fine[base + 2 * slot + 1] << 3);
                if (slot == 0) word |= (beam.fine[base + 6] & 0x03030303u) << 6;
                if (slot == 1) word |= ((beam.fine[base + 6] & 0x04040404u) << 4)
                                      | ((beam.fine[base + 7] & 0x01010101u) << 7);
                if (slot == 2) word |= (beam.fine[base + 7] & 0x06060606u) << 5;
            } else {
                constexpr int steps = 8 / S::fine_bits;
                word = 0;
                #pragma unroll
                for (int i = 0; i < steps; ++i) word |= beam.fine[tid * steps + i] << (i * S::fine_bits);
            }
            output[S::coarse_words + tid] = word;
        }
    }
}

#define FITQ_ENCODER(name, code, capacity) \
extern "C" __global__ __launch_bounds__(256) void fitq_encode_##name##_##capacity( \
    const float* targets, Word* streams, Word* values, float unit, int width) { \
    encode<code, capacity>(targets, streams, values, unit, width); \
}

#define FITQ_CODE(name, code) \
    FITQ_ENCODER(name, code, 32) \
    FITQ_ENCODER(name, code, 64) \
    FITQ_ENCODER(name, code, 128)

FITQ_CODE(t2, 0)
FITQ_CODE(t2p5, 1)
FITQ_CODE(t3, 2)
FITQ_CODE(t3p5, 3)
FITQ_CODE(t4, 4)
FITQ_CODE(t5, 5)
FITQ_CODE(t6, 6)
