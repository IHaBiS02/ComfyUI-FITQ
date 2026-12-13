// SPDX-License-Identifier: Apache-2.0
// FITQ 1.0 High-Beam (256..2048) 2-Stage Histogram Top-K + 1-Launch Fused 2-Pass Tail-Biting Viterbi Encoder.
// Algorithmic inspiration (Pass-1 anc[K] forward-propagation with early-exit & histogram top-K selection):
// Morrowmake/fitq (Apache-2.0). Pure CUDA C++ compiled via NVRTC (zero nvcc, Linux & Windows ctypes).
// Synchronized, racecheck-verified (0 hazards), synccheck-verified (0 errors), 64-bit lossless cost dedup,
// and true 2-sided cutoff-bin zoom [bin_lo, bin_hi).

using Word = unsigned int;
constexpr Word kEmptyKey = 0xFFFFFFFFu;
constexpr unsigned long long kEmptyVal64 = ~0ull;
constexpr Word kInfU32 = 0x7F800000u;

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
    float error = 0.f;
    #pragma unroll
    for (int v = 0; v < 4; ++v) {
        int q = S::sc * int((base >> (8 * v)) & 255);
        if constexpr (S::fine_bits > 0) {
            float f = rintf((targets[v] - q) / S::delta);
            int bits = int(fminf(fmaxf(f, 0.f), float((1 << S::fine_bits) - 1)));
            q += S::delta * bits;
            fine |= Word(bits) << (8 * v);
        }
        decoded |= Word(q) << (8 * v);
        float diff = q - targets[v];
        error += diff * diff;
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

struct alignas(16) FixedSmem {
    float4 target[64];
    union {
        Word hist[256];
        struct {
            Word path_states[64];
            Word symbols[64];
            Word fine[64];
        } epilogue;
    } scratch;
    int num_owners;
    int next_active;
    int out_count;
    int tie_count;
    int b_cut;
    int below_count;
    Word origin;
    Word min_parent_u;
    Word sample_max_u;
    Word max_seen_u;
    Word below_u;
    Word lo_u;
    Word hi_u;
    Word span_u;
};

static_assert(alignof(FixedSmem) == 16, "FixedSmem must be 16-byte aligned");
static_assert((sizeof(FixedSmem) % 16) == 0, "FixedSmem size must be a multiple of 16");
static_assert(48u * 2048u + sizeof(FixedSmem) <= 100864u,
              "Capacity=2048 dynamic SMEM must fit under SM86 99 KiB opt-in limit");

template<int Code, int Capacity>
__device__ void encode_hibeam(
    const float* __restrict__ targets,
    Word* __restrict__ streams,
    Word* __restrict__ values,
    Word* __restrict__ bt_pool,
    float unit,
    int width
) {
    using S = Spec<Code>;
    constexpr int HT_SIZE = 2 * Capacity;
    constexpr Word suffix_mask = S::state_mask >> S::stride;
    static_assert((32 * Capacity) % alignof(unsigned long long) == 0, "ht_val must be 8-byte aligned");
    static_assert((48 * Capacity) % alignof(FixedSmem) == 0, "FixedSmem must be 16-byte aligned");

    extern __shared__ __align__(16) unsigned char dyn_smem[];
    Word* states0 = reinterpret_cast<Word*>(dyn_smem);
    Word* states1 = states0 + Capacity;
    float* costs0 = reinterpret_cast<float*>(states1 + Capacity);
    float* costs1 = costs0 + Capacity;
    Word* anc0 = reinterpret_cast<Word*>(costs1 + Capacity);
    Word* anc1 = anc0 + Capacity;
    Word* ht_key = anc1 + Capacity;
    unsigned long long* ht_val = reinterpret_cast<unsigned long long*>(ht_key + HT_SIZE);
    FixedSmem& sm = *reinterpret_cast<FixedSmem*>(ht_val + HT_SIZE);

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

        for (int step = 0; step < 64; ++step) {
            Word* cur_states = parity ? states1 : states0;
            Word* nxt_states = parity ? states0 : states1;
            float* cur_costs = parity ? costs1 : costs0;
            float* nxt_costs = parity ? costs0 : costs1;
            Word* cur_anc = parity ? anc1 : anc0;
            Word* nxt_anc = parity ? anc0 : anc1;

            const int input_step = (step + (pass ? 0 : 32)) & 63;
            const int remaining = (63 - step) * S::stride;
            const int fixed_bits = pass ? min(S::stride, max(0, S::state_bits - remaining)) : 0;
            const Word fixed_symbol = fixed_bits ? ((sm.origin >> remaining) & ((1u << fixed_bits) - 1u)) : 0u;
            const int free_bits = S::stride - fixed_bits;
            const int free_symbols = 1 << free_bits;

            // --- Phase 1: O(1) SMEM hash-table suffix deduplication (lossless 32-bit FP32 cost key) ---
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
            const Word k0 = k0_for<Code>(input_step);
            const Word k1 = k1_for(input_step);
            const float4 target = sm.target[input_step];

            if (transitions <= width) {
                for (int idx = tid; idx < transitions; idx += 256) {
                    int parent = static_cast<int>(owners[idx >> free_bits]);
                    Word symbol = (static_cast<Word>(idx & (free_symbols - 1)) << fixed_bits) | fixed_symbol;
                    Word state = ((cur_states[parent] << S::stride) | symbol) & S::state_mask;
                    Word q_tmp, f_tmp;
                    float c = cur_costs[parent] + score<Code>(state, k0, k1, target, q_tmp, f_tmp);
                    nxt_states[idx] = state;
                    nxt_costs[idx] = c;
                    if (pass == 0) {
                        nxt_anc[idx] = (step == 31) ? state : cur_anc[parent];
                    } else {
                        bt_tile[step * Capacity + idx] = (static_cast<Word>(parent) << 16) | symbol;
                    }
                }
                if (tid == 0) sm.next_active = transitions;
                __syncthreads();
            } else {
                // --- Phase 3: 2-stage 256-bin IEEE-754 float-order Histogram Top-K ---
                if (tid == 0) sm.sample_max_u = 0u;
                __syncthreads();
                {
                    int stride_s = max(1, transitions / 256);
                    int s_idx = tid * stride_s;
                    if (s_idx < transitions) {
                        int parent = static_cast<int>(owners[s_idx >> free_bits]);
                        Word symbol = (static_cast<Word>(s_idx & (free_symbols - 1)) << fixed_bits) | fixed_symbol;
                        Word state = ((cur_states[parent] << S::stride) | symbol) & S::state_mask;
                        Word q_tmp, f_tmp;
                        float c = cur_costs[parent] + score<Code>(state, k0, k1, target, q_tmp, f_tmp);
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
                    sm.scratch.hist[tid] = 0u;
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
                                Word q_tmp, f_tmp;
                                float c = pc + score<Code>(state, k0, k1, target, q_tmp, f_tmp);
                                Word u = cost_to_u32(c);
                                if (h_iter == 0 && u < kInfU32) atomicMax(&sm.max_seen_u, u);
                                if (h_iter == 0 || u >= below_u) {
                                    int bin = u32_to_bin(u, lo_u, span_u);
                                    atomicAdd(&sm.scratch.hist[bin], 1u);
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
                                    Word q_tmp, f_tmp;
                                    float c = pc + score<Code>(state, k0, k1, target, q_tmp, f_tmp);
                                    Word u = cost_to_u32(c);
                                    if (h_iter == 0 && u < kInfU32) atomicMax(&sm.max_seen_u, u);
                                    if (h_iter == 0 || u >= below_u) {
                                        int bin = u32_to_bin(u, lo_u, span_u);
                                        atomicAdd(&sm.scratch.hist[bin], 1u);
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
                            Word c = sm.scratch.hist[b];
                            sm.scratch.hist[b] = acc;
                            acc += c;
                            if (cut == 255 && acc >= rem_width) {
                                cut = b;
                                cut_count = c;
                                prefix_before_cut = sm.scratch.hist[b];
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

                // --- Phase 4: Emit Top-K ---
                const int b_cut = sm.b_cut & 0xffff;
                const Word below_u = sm.below_u;
                const int below_count = sm.below_count;
                const int base_tie = below_count + static_cast<int>(sm.scratch.hist[b_cut]);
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
                            Word q_tmp, f_tmp;
                            float c = pc + score<Code>(state, k0, k1, target, q_tmp, f_tmp);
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
                                    nxt_anc[pos] = (step == 31) ? state : p_anc;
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
                                Word q_tmp, f_tmp;
                                float c = pc + score<Code>(state, k0, k1, target, q_tmp, f_tmp);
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
                                        nxt_anc[pos] = (step == 31) ? state : cur_anc[parent];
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

            // Pass-1 race-free early-exit check once all beam paths share the exact same step-31 origin
            if (pass == 0 && step >= 32) {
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
                int rank = best_i;
                for (int step = 63; step >= 0; --step) {
                    Word edge = bt_tile[step * Capacity + rank];
                    sm.scratch.epilogue.symbols[step] = edge & 65535u;
                    rank = static_cast<int>(edge >> 16);
                }
                Word state = sm.origin;
                for (int step = 0; step < 64; ++step) {
                    state = ((state << S::stride) | sm.scratch.epilogue.symbols[step]) & S::state_mask;
                    sm.scratch.epilogue.path_states[step] = state;
                }
            }
        }
        __syncthreads();
    }

    if (tid < 64) {
        Word q, f;
        score<Code>(sm.scratch.epilogue.path_states[tid], k0_for<Code>(tid), k1_for(tid), sm.target[tid], q, f);
        values[64ull * blockIdx.x + tid] = q;
        sm.scratch.epilogue.fine[tid] = f;
    }
    __syncthreads();

    Word* output = streams + static_cast<unsigned long long>(blockIdx.x) * S::words;
    if (tid < S::coarse_words) {
        Word word = 0;
        #pragma unroll
        for (int bit = 0; bit < 32; ++bit) {
            int pos = 32 * tid + bit;
            word = (word << 1) | ((sm.scratch.epilogue.symbols[pos / S::stride] >> (S::stride - 1 - pos % S::stride)) & 1u);
        }
        output[tid] = word;
    }
    if constexpr (S::fine_bits != 0) {
        if (tid < 8 * S::fine_bits) {
            Word word;
            if constexpr (S::fine_bits == 3) {
                int base = 8 * (tid / 3), slot = tid % 3;
                word = sm.scratch.epilogue.fine[base + 2 * slot] | (sm.scratch.epilogue.fine[base + 2 * slot + 1] << 3);
                if (slot == 0) word |= (sm.scratch.epilogue.fine[base + 6] & 0x03030303u) << 6;
                if (slot == 1) word |= ((sm.scratch.epilogue.fine[base + 6] & 0x04040404u) << 4)
                                     | ((sm.scratch.epilogue.fine[base + 7] & 0x01010101u) << 7);
                if (slot == 2) word |= (sm.scratch.epilogue.fine[base + 7] & 0x06060606u) << 5;
            } else {
                constexpr int steps = 8 / S::fine_bits;
                word = 0;
                #pragma unroll
                for (int i = 0; i < steps; ++i) word |= sm.scratch.epilogue.fine[tid * steps + i] << (i * S::fine_bits);
            }
            output[S::coarse_words + tid] = word;
        }
    }
}

#define FITQ_HIBEAM(name, code, capacity) \
extern "C" __global__ __launch_bounds__(256) void fitq_encode_hibeam_##name##_##capacity( \
    const float* targets, Word* streams, Word* values, Word* bt_pool, float unit, int width) { \
    encode_hibeam<code, capacity>(targets, streams, values, bt_pool, unit, width); \
}

#define FITQ_HIBEAM_CODE(name, code) \
    FITQ_HIBEAM(name, code, 256) \
    FITQ_HIBEAM(name, code, 512) \
    FITQ_HIBEAM(name, code, 1024) \
    FITQ_HIBEAM(name, code, 2048)

FITQ_HIBEAM_CODE(t2, 0)
FITQ_HIBEAM_CODE(t2p5, 1)
FITQ_HIBEAM_CODE(t3, 2)
FITQ_HIBEAM_CODE(t3p5, 3)
FITQ_HIBEAM_CODE(t4, 4)
FITQ_HIBEAM_CODE(t5, 5)
FITQ_HIBEAM_CODE(t6, 6)
