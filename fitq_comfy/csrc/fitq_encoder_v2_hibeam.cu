// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 IHaBiS02 / comfyui-fitq contributors
// FITQ 2.0 High-Beam (256..2048) 2-Stage Histogram Top-K + 1-Launch Fused 2-Pass Tail-Biting
// Viterbi Encoder covering all 15 fq0p5..fq6 codes (V in {16, 8, 4}, starts in {1, 2, 4}).
// Algorithmic inspiration: Morrowmake/fitq (Apache-2.0). Pure CUDA C++ compiled via NVRTC.
using Word = unsigned int;
constexpr Word kEmptyKey = 0xFFFFFFFFu;
constexpr unsigned long long kEmptyVal64 = ~0ull;
constexpr Word kInfU32 = 0x7F800000u;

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

__device__ __forceinline__ Word cost_to_u32(float cost) {
    if (cost == 0.f) return 0u;
    return (cost > 0.f && cost < __uint_as_float(kInfU32)) ? __float_as_uint(cost) : kInfU32;
}

__device__ __forceinline__ int u32_to_bin(Word u, Word lo_u, Word span_u) {
    if (u < lo_u) return 0;
    Word diff = u - lo_u;
    if (diff >= span_u) return 255;
    return int((static_cast<unsigned long long>(diff) * 255ull) / span_u);
}

struct alignas(16) FixedSmemV2 {
    float4 target[64];
    Word hist[256];
    Word best_path_states[64];
    Word best_symbols[64];
    Word fine[64];
    int num_owners;
    int next_active;
    int out_count;
    int tie_count;
    int b_cut;
    int below_count;
    Word origin;
    Word best_cost_u;
    Word min_parent_u;
    Word sample_max_u;
    Word max_seen_u;
    Word below_u;
    Word lo_u;
    Word hi_u;
    Word span_u;
    Word _pad;
};

static_assert(alignof(FixedSmemV2) == 16, "FixedSmemV2 must be 16-byte aligned");
static_assert((sizeof(FixedSmemV2) % 16) == 0, "FixedSmemV2 size must be a multiple of 16");
static_assert(48u * 2048u + sizeof(FixedSmemV2) <= 101376u,
              "Capacity=2048 dynamic SMEM must fit under SM86 99 KiB opt-in limit");

template<int Code, int Capacity>
__device__ void encode_hibeam_v2(
    const float* __restrict__ targets,
    Word* __restrict__ streams,
    Word* __restrict__ values,
    Word* __restrict__ bt_pool,
    float unit,
    int width,
    int starts
) {
    using S = SpecV2<Code>;
    constexpr int HT_SIZE = 2 * Capacity;
    constexpr Word suffix_mask = S::state_mask >> S::stride;
    constexpr int nq = S::V >> 2;
    constexpr int half = S::steps >> 1;
    constexpr int LG = S::state_bits - S::stride;

    extern __shared__ __align__(16) unsigned char dyn_smem[];
    Word* states0 = reinterpret_cast<Word*>(dyn_smem);
    Word* states1 = states0 + Capacity;
    float* costs0 = reinterpret_cast<float*>(states1 + Capacity);
    float* costs1 = costs0 + Capacity;
    Word* anc0 = reinterpret_cast<Word*>(costs1 + Capacity);
    Word* anc1 = anc0 + Capacity;
    Word* ht_key = anc1 + Capacity;
    unsigned long long* ht_val = reinterpret_cast<unsigned long long*>(ht_key + HT_SIZE);
    FixedSmemV2& sm = *reinterpret_cast<FixedSmemV2*>(ht_val + HT_SIZE);

    Word* owners = ht_key;
    Word* bt_tile = bt_pool + static_cast<unsigned long long>(blockIdx.x) * 64ull * Capacity;

    const int tid = threadIdx.x;
    if (tid < 64) {
        float4 x = reinterpret_cast<const float4*>(targets)[64ull * blockIdx.x + tid];
        sm.target[tid] = make_float4(
            x.x / unit + S::centre,
            x.y / unit + S::centre,
            x.z / unit + S::centre,
            x.w / unit + S::centre
        );
    }
    if (tid == 0) sm.best_cost_u = kInfU32;
    __syncthreads();

    int n_starts = (starts == 4) ? 4 : ((starts == 2) ? 2 : 1);
    int roll_stride = S::steps / n_starts;

    for (int s_idx = 0; s_idx < n_starts; ++s_idx) {
        int roll0 = s_idx * roll_stride;
        if (tid == 0) sm.origin = 0u;
        __syncthreads();

        for (int pass = 0; pass < 2; ++pass) {
            if (tid == 0) {
                states0[0] = sm.origin;
                costs0[0] = 0.f;
                anc0[0] = sm.origin;
                sm.next_active = 1;
            }
            __syncthreads();

            int cur_active = 1;
            int parity = 0;
            bool early_exited = false;

            for (int step = 0; step < S::steps; ++step) {
                Word* cur_states = parity ? states1 : states0;
                Word* nxt_states = parity ? states0 : states1;
                float* cur_costs = parity ? costs1 : costs0;
                float* nxt_costs = parity ? costs0 : costs1;
                Word* cur_anc = parity ? anc1 : anc0;
                Word* nxt_anc = parity ? anc0 : anc1;

                const int input_step = (roll0 + step + (pass ? 0 : half)) & (S::steps - 1);
                const int remaining = (S::steps - 1 - step) * S::stride;
                const int fixed_bits = pass ? min(S::stride, max(0, LG - remaining)) : 0;
                const Word fixed_symbol = fixed_bits ? ((sm.origin >> remaining) & ((1u << fixed_bits) - 1u)) : 0u;
                const int free_bits = S::stride - fixed_bits;
                const int free_symbols = 1 << free_bits;

                for (int i = tid; i < HT_SIZE; i += 256) {
                    ht_key[i] = kEmptyKey;
                    ht_val[i] = kEmptyVal64;
                }
                if (tid == 0) {
                    sm.num_owners = 0;
                    sm.min_parent_u = kInfU32;
                }
                __syncthreads();

                for (int i = tid; i < cur_active; i += 256) {
                    Word suf = cur_states[i] & suffix_mask;
                    Word cu = cost_to_u32(cur_costs[i]);
                    unsigned long long packed_val =
                        (static_cast<unsigned long long>(cu) << 32) | static_cast<unsigned long long>(i);
                    Word slot = (suf * 0x9e3779b1u) & static_cast<Word>(HT_SIZE - 1);
                    while (true) {
                        Word prev = atomicCAS(&ht_key[slot], kEmptyKey, suf);
                        if (prev == kEmptyKey || prev == suf) {
                            atomicMin(&ht_val[slot], packed_val);
                            break;
                        }
                        slot = (slot + 1u) & static_cast<Word>(HT_SIZE - 1);
                    }
                }
                __syncthreads();

                for (int i = tid; i < HT_SIZE; i += 256) {
                    unsigned long long val = ht_val[i];
                    if (val != kEmptyVal64) {
                        int p = static_cast<int>(val & 0xffffffffull);
                        int pos = atomicAdd(&sm.num_owners, 1);
                        owners[pos] = static_cast<Word>(p);
                        atomicMin(&sm.min_parent_u, static_cast<Word>(val >> 32));
                    }
                }
                __syncthreads();

                const int num_owners = sm.num_owners;
                const int transitions = num_owners * free_symbols;
                const Word k0 = k0_for(input_step);
                const Word k1 = k1_for(input_step);
                const float4* tgt_ptr = sm.target + input_step * nq;

                if (transitions <= width) {
                    for (int idx = tid; idx < transitions; idx += 256) {
                        int parent = static_cast<int>(owners[idx >> free_bits]);
                        Word symbol = (static_cast<Word>(idx & (free_symbols - 1)) << fixed_bits) | fixed_symbol;
                        Word state = ((cur_states[parent] << S::stride) | symbol) & S::state_mask;
                        Word f_tmp;
                        float c = cur_costs[parent] + score_v2<Code>(state, k0, k1, tgt_ptr, nullptr, f_tmp);
                        nxt_states[idx] = state;
                        nxt_costs[idx] = c;
                        if (pass == 0) {
                            nxt_anc[idx] = (step == half - 1) ? state : cur_anc[parent];
                        } else {
                            bt_tile[step * Capacity + idx] = (static_cast<Word>(parent) << 16) | symbol;
                        }
                    }
                    if (tid == 0) sm.next_active = transitions;
                    __syncthreads();
                } else {
                    if (tid == 0) sm.sample_max_u = 0u;
                    __syncthreads();
                    {
                        int stride_s = max(1, transitions / 256);
                        int s_idx_t = tid * stride_s;
                        if (s_idx_t < transitions) {
                            int parent = static_cast<int>(owners[s_idx_t >> free_bits]);
                            Word symbol = (static_cast<Word>(s_idx_t & (free_symbols - 1)) << fixed_bits) | fixed_symbol;
                            Word state = ((cur_states[parent] << S::stride) | symbol) & S::state_mask;
                            Word f_tmp;
                            float c = cur_costs[parent] + score_v2<Code>(state, k0, k1, tgt_ptr, nullptr, f_tmp);
                            Word u = cost_to_u32(c);
                            if (u < kInfU32) atomicMax(&sm.sample_max_u, u);
                        }
                    }
                    __syncthreads();

                    if (tid == 0) {
                        Word lo = sm.min_parent_u;
                        Word s_hi = (sm.sample_max_u > lo) ? sm.sample_max_u : (lo + 0x00800000u);
                        Word span = max(255u, s_hi - lo);
                        sm.below_u = 0u;
                        sm.below_count = 0;
                        sm.lo_u = lo;
                        sm.span_u = span;
                        sm.hi_u = lo + span;
                    }
                    __syncthreads();

                    for (int h_iter = 0; h_iter < 2; ++h_iter) {
                        sm.hist[tid] = 0u;
                        if (tid == 0) sm.max_seen_u = 0u;
                        __syncthreads();

                        const Word below_u = sm.below_u;
                        const Word lo_u = sm.lo_u;
                        const Word hi_u = sm.hi_u;
                        const Word span_u = sm.span_u;

                        if (free_symbols >= 256) {
                            for (int p_i = 0; p_i < num_owners; ++p_i) {
                                int parent = static_cast<int>(owners[p_i]);
                                float pc = cur_costs[parent];
                                if (h_iter > 0 && cost_to_u32(pc) > hi_u) continue;
                                Word p_state = cur_states[parent];
                                for (int s = tid; s < free_symbols; s += 256) {
                                    Word symbol = (static_cast<Word>(s) << fixed_bits) | fixed_symbol;
                                    Word state = ((p_state << S::stride) | symbol) & S::state_mask;
                                    Word f_tmp;
                                    float c = pc + score_v2<Code>(state, k0, k1, tgt_ptr, nullptr, f_tmp);
                                    Word u = cost_to_u32(c);
                                    if (h_iter == 0 && u < kInfU32) atomicMax(&sm.max_seen_u, u);
                                    if (h_iter == 0 || u >= below_u) {
                                        int bin = u32_to_bin(u, lo_u, span_u);
                                        atomicAdd(&sm.hist[bin], 1u);
                                    }
                                }
                            }
                        } else {
                            const int p_per_iter = 256 >> free_bits;
                            const int p_lane = tid >> free_bits;
                            const int s = tid & (free_symbols - 1);
                            const Word symbol = (static_cast<Word>(s) << fixed_bits) | fixed_symbol;
                            for (int p_base = 0; p_base < num_owners; p_base += p_per_iter) {
                                int p_i = p_base + p_lane;
                                if (p_i < num_owners) {
                                    int parent = static_cast<int>(owners[p_i]);
                                    float pc = cur_costs[parent];
                                    if (h_iter == 0 || cost_to_u32(pc) <= hi_u) {
                                        Word state = ((cur_states[parent] << S::stride) | symbol) & S::state_mask;
                                        Word f_tmp;
                                        float c = pc + score_v2<Code>(state, k0, k1, tgt_ptr, nullptr, f_tmp);
                                        Word u = cost_to_u32(c);
                                        if (h_iter == 0 && u < kInfU32) atomicMax(&sm.max_seen_u, u);
                                        if (h_iter == 0 || u >= below_u) {
                                            int bin = u32_to_bin(u, lo_u, span_u);
                                            atomicAdd(&sm.hist[bin], 1u);
                                        }
                                    }
                                }
                            }
                        }
                        __syncthreads();

                        if (tid == 0) {
                            const Word rem_width = static_cast<Word>(width - sm.below_count);
                            Word acc = 0u;
                            int cut = 255;
                            Word cut_count = 0u;
                            Word prefix_before_cut = 0u;
                            for (int b = 0; b < 256; ++b) {
                                Word c = sm.hist[b];
                                sm.hist[b] = acc;
                                acc += c;
                                if (cut == 255 && acc >= rem_width) {
                                    cut = b;
                                    cut_count = c;
                                    prefix_before_cut = sm.hist[b];
                                }
                            }
                            sm.b_cut = cut;
                            if (h_iter == 0) {
                                if (cut == 255) {
                                    Word new_hi = (sm.max_seen_u > sm.lo_u) ? (sm.max_seen_u + 1u) : kInfU32;
                                    sm.below_u = 0u;
                                    sm.below_count = 0;
                                    sm.span_u = max(255u, new_hi - sm.lo_u);
                                    sm.hi_u = sm.lo_u + sm.span_u;
                                } else if (cut_count > 1u && sm.span_u > 255u) {
                                    const Word bin_lo = sm.lo_u + static_cast<Word>(
                                        (static_cast<unsigned long long>(cut) * sm.span_u + 254ull) / 255ull);
                                    const Word bin_hi = sm.lo_u + static_cast<Word>(
                                        (static_cast<unsigned long long>(cut + 1) * sm.span_u + 254ull) / 255ull);
                                    if (bin_hi <= bin_lo + 1u) {
                                        sm.b_cut = cut | 0x10000;
                                    } else {
                                        sm.below_u = bin_lo;
                                        sm.below_count = static_cast<int>(prefix_before_cut);
                                        sm.lo_u = bin_lo;
                                        sm.span_u = max(255u, bin_hi - bin_lo);
                                        sm.hi_u = sm.lo_u + sm.span_u;
                                    }
                                } else {
                                    sm.b_cut = cut | 0x10000;
                                }
                            }
                        }
                        __syncthreads();
                        if (sm.b_cut & 0x10000) break;
                    }

                    const int b_cut = sm.b_cut & 0xffff;
                    const Word below_u = sm.below_u;
                    const int below_count = sm.below_count;
                    const int base_tie = below_count + static_cast<int>(sm.hist[b_cut]);
                    const int need_ties = width - base_tie;
                    const Word lo_u = sm.lo_u;
                    const Word span_u = sm.span_u;
                    const Word prune_u = (b_cut < 255)
                        ? (lo_u + static_cast<Word>((static_cast<unsigned long long>(b_cut + 1) * span_u + 254ull) / 255ull))
                        : kInfU32;

                    if (tid == 0) {
                        sm.out_count = 0;
                        sm.tie_count = 0;
                        sm.next_active = width;
                    }
                    __syncthreads();

                    if (free_symbols >= 256) {
                        for (int p_i = 0; p_i < num_owners; ++p_i) {
                            int parent = static_cast<int>(owners[p_i]);
                            float pc = cur_costs[parent];
                            if (b_cut < 255 && cost_to_u32(pc) > prune_u) continue;
                            Word p_state = cur_states[parent];
                            Word p_anc = (pass == 0) ? cur_anc[parent] : 0u;
                            for (int s = tid; s < free_symbols; s += 256) {
                                Word symbol = (static_cast<Word>(s) << fixed_bits) | fixed_symbol;
                                Word state = ((p_state << S::stride) | symbol) & S::state_mask;
                                Word f_tmp;
                                float c = pc + score_v2<Code>(state, k0, k1, tgt_ptr, nullptr, f_tmp);
                                Word u = cost_to_u32(c);
                                int pos = -1;
                                if (u < below_u) {
                                    pos = atomicAdd(&sm.out_count, 1);
                                } else {
                                    int bin = u32_to_bin(u, lo_u, span_u);
                                    if (bin < b_cut) {
                                        pos = atomicAdd(&sm.out_count, 1);
                                    } else if (bin == b_cut) {
                                        int t = atomicAdd(&sm.tie_count, 1);
                                        if (t < need_ties) pos = base_tie + t;
                                    }
                                }
                                if (pos >= 0 && pos < width) {
                                    nxt_states[pos] = state;
                                    nxt_costs[pos] = c;
                                    if (pass == 0) {
                                        nxt_anc[pos] = (step == half - 1) ? state : p_anc;
                                    } else {
                                        bt_tile[step * Capacity + pos] = (static_cast<Word>(parent) << 16) | symbol;
                                    }
                                }
                            }
                        }
                    } else {
                        const int p_per_iter = 256 >> free_bits;
                        const int p_lane = tid >> free_bits;
                        const int s = tid & (free_symbols - 1);
                        const Word symbol = (static_cast<Word>(s) << fixed_bits) | fixed_symbol;
                        for (int p_base = 0; p_base < num_owners; p_base += p_per_iter) {
                            int p_i = p_base + p_lane;
                            if (p_i < num_owners) {
                                int parent = static_cast<int>(owners[p_i]);
                                float pc = cur_costs[parent];
                                if (b_cut == 255 || cost_to_u32(pc) <= prune_u) {
                                    Word state = ((cur_states[parent] << S::stride) | symbol) & S::state_mask;
                                    Word f_tmp;
                                    float c = pc + score_v2<Code>(state, k0, k1, tgt_ptr, nullptr, f_tmp);
                                    Word u = cost_to_u32(c);
                                    int pos = -1;
                                    if (u < below_u) {
                                        pos = atomicAdd(&sm.out_count, 1);
                                    } else {
                                        int bin = u32_to_bin(u, lo_u, span_u);
                                        if (bin < b_cut) {
                                            pos = atomicAdd(&sm.out_count, 1);
                                        } else if (bin == b_cut) {
                                            int t = atomicAdd(&sm.tie_count, 1);
                                            if (t < need_ties) pos = base_tie + t;
                                        }
                                    }
                                    if (pos >= 0 && pos < width) {
                                        nxt_states[pos] = state;
                                        nxt_costs[pos] = c;
                                        if (pass == 0) {
                                            nxt_anc[pos] = (step == half - 1) ? state : cur_anc[parent];
                                        } else {
                                            bt_tile[step * Capacity + pos] = (static_cast<Word>(parent) << 16) | symbol;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    __syncthreads();
                }

                cur_active = sm.next_active;
                parity ^= 1;

                if (pass == 0 && step >= half) {
                    Word* a_now = parity ? anc1 : anc0;
                    Word a0 = a_now[0];
                    int different = 0;
                    for (int i = tid; i < cur_active; i += 256) {
                        if (a_now[i] != a0) {
                            different = 1;
                            break;
                        }
                    }
                    if (!__syncthreads_or(different)) {
                        if (tid == 0) sm.origin = a0 & S::state_mask;
                        __syncthreads();
                        early_exited = true;
                        break;
                    }
                }
            }

            if (tid == 0) {
                float* fin_costs = parity ? costs1 : costs0;
                Word* fin_anc = parity ? anc1 : anc0;
                if (pass == 0) {
                    if (!early_exited) {
                        int best_i = 0;
                        Word best_u = cost_to_u32(fin_costs[0]);
                        for (int i = 1; i < cur_active; ++i) {
                            Word u = cost_to_u32(fin_costs[i]);
                            if (u < best_u) {
                                best_u = u;
                                best_i = i;
                            }
                        }
                        sm.origin = fin_anc[best_i] & S::state_mask;
                    }
                } else {
                    int best_i = 0;
                    Word best_u = cost_to_u32(fin_costs[0]);
                    for (int i = 1; i < cur_active; ++i) {
                        Word u = cost_to_u32(fin_costs[i]);
                        if (u < best_u) {
                            best_u = u;
                            best_i = i;
                        }
                    }
                    if (s_idx == 0 || best_u < sm.best_cost_u) {
                        sm.best_cost_u = best_u;
                        Word local_sym[64];
                        int rank = best_i;
                        for (int step = S::steps - 1; step >= 0; --step) {
                            Word edge = bt_tile[step * Capacity + rank];
                            local_sym[step] = edge & 65535u;
                            rank = static_cast<int>(edge >> 16);
                        }
                        Word state = sm.origin;
                        for (int step = 0; step < S::steps; ++step) {
                            state = ((state << S::stride) | local_sym[step]) & S::state_mask;
                            int tx = (roll0 + step) & (S::steps - 1);
                            sm.best_symbols[tx] = local_sym[step];
                            sm.best_path_states[tx] = state;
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
        score_v2<Code>(sm.best_path_states[tid], k0_for(tid), k1_for(tid), sm.target + tid * nq, dq, f);
        #pragma unroll
        for (int qi = 0; qi < nq; ++qi) {
            values[64ull * blockIdx.x + tid * nq + qi] = dq[qi];
        }
        sm.fine[tid] = f;
    }
    __syncthreads();

    Word* output = streams + static_cast<unsigned long long>(blockIdx.x) * S::words;
    if (tid < S::coarse_words) {
        Word word = 0u;
        #pragma unroll
        for (int bit = 0; bit < 32; ++bit) {
            int pos = 32 * tid + bit;
            word = (word << 1) | ((sm.best_symbols[pos / S::stride] >> (S::stride - 1 - pos % S::stride)) & 1u);
        }
        output[tid] = word;
    }
    if constexpr (S::fine_bits != 0) {
        constexpr int fine_words = 8 * S::fine_bits;
        if (tid < fine_words) {
            Word word = 0u;
            if constexpr (S::fine_bits == 3) {
                int base = 8 * (tid / 3), slot = tid % 3;
                word = sm.fine[base + 2 * slot] | (sm.fine[base + 2 * slot + 1] << 3);
                if (slot == 0) word |= (sm.fine[base + 6] & 0x03030303u) << 6;
                if (slot == 1) word |= ((sm.fine[base + 6] & 0x04040404u) << 4)
                                     | ((sm.fine[base + 7] & 0x01010101u) << 7);
                if (slot == 2) word |= (sm.fine[base + 7] & 0x06060606u) << 5;
            } else {
                constexpr int spw = 8 / S::fine_bits;
                #pragma unroll
                for (int i = 0; i < spw; ++i)
                    word |= sm.fine[tid * spw + i] << (i * S::fine_bits);
            }
            output[S::coarse_words + tid] = word;
        }
    }
}

#define FITQ2_HIBEAM(name, code, capacity) \
extern "C" __global__ __launch_bounds__(256) void fitq_encode_hibeam_##name##_##capacity( \
    const float* targets, Word* streams, Word* values, Word* bt_pool, float unit, int width, int starts) { \
    encode_hibeam_v2<code, capacity>(targets, streams, values, bt_pool, unit, width, starts); \
}

#define FITQ2_HIBEAM_CODE(name, code) \
    FITQ2_HIBEAM(name, code, 256) \
    FITQ2_HIBEAM(name, code, 512) \
    FITQ2_HIBEAM(name, code, 1024) \
    FITQ2_HIBEAM(name, code, 2048)

FITQ2_HIBEAM_CODE(fq0p5,  7)
FITQ2_HIBEAM_CODE(fq0p75, 8)
FITQ2_HIBEAM_CODE(fq1,    9)
FITQ2_HIBEAM_CODE(fq1p25, 10)
FITQ2_HIBEAM_CODE(fq1p5,  11)
FITQ2_HIBEAM_CODE(fq1p75, 12)
FITQ2_HIBEAM_CODE(fq2,    13)
FITQ2_HIBEAM_CODE(fq2p5,  14)
FITQ2_HIBEAM_CODE(fq3,    15)
FITQ2_HIBEAM_CODE(fq3p5,  16)
FITQ2_HIBEAM_CODE(fq4,    17)
FITQ2_HIBEAM_CODE(fq4p5,  18)
FITQ2_HIBEAM_CODE(fq5,    19)
FITQ2_HIBEAM_CODE(fq5p5,  20)
FITQ2_HIBEAM_CODE(fq6,    21)
