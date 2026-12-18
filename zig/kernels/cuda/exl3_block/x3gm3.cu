// x3gm v3: gm2_kernel's items, chains and epilogue (x3gm.cu) with claim-ahead items, LEAN decode and MTL 1 warps.

#define DSV41_X3GM_NO_INSTANCES
#include "x3gm.cu"

namespace dsv41_x3gm {  // each element: one mma chain over ascending k from +0.0, gm_kernel's epilogue: v2's bits

__device__ __forceinline__ void cp_async16_l2(void* smem, const void* gmem) {
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(tf_common::smem(smem)), "l"(gmem));
}
__device__ __forceinline__ void cp_async16_ca(void* smem, const void* gmem, bool ok) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(tf_common::smem(smem)), "l"(gmem),
                 "r"(ok ? 16 : 0));
}

// The 16-bit state at bit `OFF` of a 32-bit run.
template <int OFF>
__device__ __forceinline__ uint32_t window(uint32_t mm) {
    if constexpr (OFF == 0) return mm & 0xffffu;
    else if constexpr (OFF == 8) return __byte_perm(mm, 0u, 0x4421);
    else if constexpr (OFF == 16) return mm >> 16;
    else return (mm >> OFF) & 0xffffu;
}

template <int K2, int G, int J>
__device__ __forceinline__ void windows32(uint32_t mm, uint32_t (&st)[8]) {
    if constexpr (J < Fmt<K2>::GV) {
        st[G * Fmt<K2>::GV + J] = window<Fmt<K2>::off(J)>(mm);
        windows32<K2, G, J + 1>(mm, st);
    }
}

// decode_a's A fragment (same states), read from 32 bits when a run's highest window ends within them
template <int K2>
__device__ __forceinline__ void decode_a3(const uint32_t* tile, const LaneMap<K2>& m, uint32_t (&a)[4]) {
    constexpr int GV = Fmt<K2>::GV, NG = Fmt<K2>::NG, SPAN = Fmt<K2>::off(0) + 16;
    uint32_t st[8];
#pragma unroll
    for (int g = 0; g < NG; ++g) {
        const uint32_t whi = tile[m.hi[g]], wlo = tile[m.lo[g]];
        if constexpr (SPAN <= 32) {
            const uint32_t mm = __funnelshift_r(whi, wlo, m.sh[g]);   // low 32 bits of (wlo:whi) >> sh, sh 0..31
            if (g == 0) windows32<K2, 0, 0>(mm, st);
            else if (g == 1) windows32<K2, 1, 0>(mm, st);
        } else {
            const uint64_t mm = ((((uint64_t)wlo) << 32) | whi) >> m.sh[g];
#pragma unroll
            for (int j = 0; j < GV; ++j) st[g * GV + j] = (uint32_t)(mm >> Fmt<K2>::off(j)) & 0xffffu;
        }
    }
    a[0] = cb_pair<MUL1>(st[0], st[1]);
    a[1] = cb_pair<MUL1>(st[4], st[5]);
    a[2] = cb_pair<MUL1>(st[2], st[3]);
    a[3] = cb_pair<MUL1>(st[6], st[7]);
}

template <int K2, int LEAN>
__device__ __forceinline__ void decode3(const uint32_t* tile, const LaneMap<K2>& m, uint32_t (&a)[4]) {
    if constexpr (LEAN) decode_a3<K2>(tile, m, a);
    else decode_a<K2>(tile, m, a);
}

// kloop2 with LEAN's decode and `side(s)` after the barrier that opens stage s (stages 0 .. S - 1)
template <int N8, int MATS, int XM, int K2, int MTL, int NG, int KS, int NSA, int NGR, int LEAN, typename LoadFn,
          typename SideFn>
__device__ __forceinline__ void kloop3(float (&acc)[MTL][NG][4], const unsigned char* smem, int S, int xmat, int mat,
                                       int slice, int lr, int lc, const LaneMap<K2>& map, LoadFn&& load_stage,
                                       SideFn&& side) {
    using C = Cfg<MATS, XM, K2, MTL, NG, KS, NSA, NGR>;
    constexpr int BM = C::BM, LDA = C::LDA, CPR = C::CPR, TW = C::TW, PAIRS = N8 / 2;
#pragma unroll
    for (int s = 0; s < NSA - 1; ++s) {
        if (s < S) load_stage(s);
        cp_commit();
    }
    cp_wait<NSA - 2>();
    __syncthreads();
    for (int s = 0; s < S; ++s) {
        side(s);
        if (s + NSA - 1 < S) load_stage(s + NSA - 1);
        cp_commit();
        const unsigned char* st = smem + (size_t)(s % NSA) * C::STAGE;
        const half* A = reinterpret_cast<const half*>(st) + (size_t)xmat * BM * LDA;
        const uint32_t* Wd = reinterpret_cast<const uint32_t*>(st + C::A_BYTES) + (size_t)mat * KS * NB * TW +
                             slice * MTL * TW;
#pragma unroll
        for (int kk = 0; kk < KS; ++kk) {
            uint32_t af[MTL][4];
#pragma unroll
            for (int l = 0; l < MTL; ++l) decode3<K2, LEAN>(Wd + (kk * NB + l) * TW, map, af[l]);
            const int chunk = swz<CPR>(lr, kk * 2 + lc);
#pragma unroll
            for (int np = 0; np < PAIRS; ++np) {
                uint32_t b[4];
                ldmatrix4(b, A + (16 * np + lr) * LDA + chunk * 8);
                const uint32_t b01[2] = {b[0], b[1]}, b23[2] = {b[2], b[3]};
#pragma unroll
                for (int l = 0; l < MTL; ++l) {
                    mma16816(acc[l][2 * np], af[l], b01);
                    mma16816(acc[l][2 * np + 1], af[l], b23);
                }
            }
            if constexpr ((N8 & 1) != 0) {
                uint32_t b[2];
                ldmatrix2(b, A + (16 * PAIRS + lr) * LDA + chunk * 8);
#pragma unroll
                for (int l = 0; l < MTL; ++l) mma16816(acc[l][2 * PAIRS], af[l], b);
            }
        }
        cp_wait<NSA - 2>();
        __syncthreads();
    }
}

// gm2_item at LEAN's decode, `side` run inside its k loop
template <int MATS, int XM, int K2, int MTL, int NG, int KS, int NSA, int NGR, int LEAN, typename SideFn>
__device__ __forceinline__ void gm3_item(const Args& a, unsigned char* smem, const int* rows_sh, int e, int cnt,
                                         int nb, SideFn&& side) {
    using C = Cfg<MATS, XM, K2, MTL, NG, KS, NSA, NGR>;
    constexpr int THREADS = C::THREADS, BM = C::BM, LDA = C::LDA, LDE = C::LDE, ER = C::ER, CPR = C::CPR,
                  TW = C::TW, W = C::W;
    constexpr int ACH = XM * BM * CPR, WCH = MATS * KS * NB * K2;
    constexpr int APT = (ACH + THREADS - 1) / THREADS, WPT = (WCH + THREADS - 1) / THREADS;
    float* ep = reinterpret_cast<float*>(smem);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int mat = warp / C::WPM, slice = warp % C::WPM;
    const int xmat = XM == 1 ? 0 : mat;
    const int g = lane >> 2, t = lane & 3;
    const int K = a.K, N = a.N, KT = K >> 4, NTILES = N >> 4, S = KT / KS;
    const size_t se = (size_t)KT * NTILES * TW;
    const int lr = (lane & 7) + ((lane >> 4) << 3), lc = (lane >> 3) & 1;
    const LaneMap<K2> map(lane);
    const uint32_t* te0 = a.tp0 ? reinterpret_cast<const uint32_t*>(a.tp0[e]) : a.t0 + (size_t)e * se;
    const uint32_t* te1 = a.tp1 ? reinterpret_cast<const uint32_t*>(a.tp1[e]) : a.t1 + (size_t)e * se;
    const int cnt16 = (cnt + 15) & ~15;

    int a_src[APT], w_src[WPT];
#pragma unroll
    for (int j = 0; j < APT; ++j) {
        const int i = threadIdx.x + j * THREADS, r = (i / CPR) % BM, c = i % CPR;
        int v = -1;
        if (i < ACH && r < cnt16) v = rows_sh[r] < 0 ? -2 : rows_sh[r] * K + c * 8;
        a_src[j] = v;
    }
#pragma unroll
    for (int j = 0; j < WPT; ++j) {
        const int i = threadIdx.x + j * THREADS, q = i % K2, n = (i / K2) % NB, kk = (i / (K2 * NB)) % KS;
        w_src[j] = (kk * NTILES + nb * NB + n) * TW + q * 4;
    }
    auto load_stage = [&](int s) {
        unsigned char* st = smem + (size_t)(s % NSA) * C::STAGE;
        half* ra = reinterpret_cast<half*>(st);
        uint32_t* rw = reinterpret_cast<uint32_t*>(st + C::A_BYTES);
        const int k0 = s * KS * 16;
#pragma unroll
        for (int j = 0; j < APT; ++j) {
            const int i = threadIdx.x + j * THREADS, v = a_src[j];
            if (v != -1) {
                const int m = i / (BM * CPR), r = (i / CPR) % BM, c = i % CPR;
                cp_async16_ca(ra + ((size_t)m * BM + r) * LDA + swz<CPR>(r, c) * 8,
                              (m ? a.x1 : a.x0) + (v < 0 ? 0 : v + k0), v >= 0);
            }
        }
        const size_t ws = (size_t)s * KS * NTILES * TW;
#pragma unroll
        for (int j = 0; j < WPT; ++j) {
            const int i = threadIdx.x + j * THREADS;
            if (WCH % THREADS == 0 || i < WCH) {
                const int q = i % K2, n = (i / K2) % NB, kk = (i / (K2 * NB)) % KS, m = i / (K2 * NB * KS);
                cp_async16_l2(rw + ((m * KS + kk) * NB + n) * TW + q * 4, (m ? te1 : te0) + ws + w_src[j]);
            }
        }
    };

    float acc[MTL][NG][4];
#pragma unroll
    for (int l = 0; l < MTL; ++l)
#pragma unroll
        for (int n = 0; n < NG; ++n)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[l][n][c] = 0.f;

    const int n8 = (cnt + 7) >> 3;
#define GM3_K(G)                                                                                                     \
    kloop3<G, MATS, XM, K2, MTL, NG, KS, NSA, NGR, LEAN>(acc, smem, S, xmat, mat, slice, lr, lc, map, load_stage, side)
    switch (n8 <= 8 ? n8 : (n8 + 1) & ~1) {
        case 1: GM3_K(1); break;
        case 2: GM3_K(2); break;
        case 3: GM3_K(3); break;
        case 4: GM3_K(4); break;
        case 5: if constexpr (NG >= 6) GM3_K(5); break;
        case 6: if constexpr (NG >= 6) GM3_K(6); break;
        case 7: if constexpr (NG >= 8) GM3_K(7); break;
        case 8: if constexpr (NG >= 8) GM3_K(8); break;
        case 10: if constexpr (NG >= 10) GM3_K(10); break;
        case 12: if constexpr (NG >= 12) GM3_K(12); break;
        case 14: if constexpr (NG >= 14) GM3_K(14); break;
        default: if constexpr (NG >= 16) GM3_K(16); break;
    }
#undef GM3_K

    // epilogue: gm_kernel's
#pragma unroll
    for (int rd = 0; rd < C::ROUNDS; ++rd) {
        if (rd) __syncthreads();
        if (ER * rd < cnt) {
#pragma unroll
            for (int n = 0; n < NGR; ++n) {
                const int ng = rd * NGR + n;
                float* E = ep + ((size_t)mat * ER + 8 * n + 2 * t) * LDE + slice * 16 * MTL + g;
#pragma unroll
                for (int l = 0; l < MTL; ++l) {
                    E[l * 16] = acc[l][ng][0];
                    E[LDE + l * 16] = acc[l][ng][1];
                    E[l * 16 + 8] = acc[l][ng][2];
                    E[LDE + l * 16 + 8] = acc[l][ng][3];
                }
            }
        }
        __syncthreads();
        for (int r = warp; r < ER && ER * rd + r < cnt; r += W) {
            const int row = rows_sh[ER * rd + r];
            const int c0 = 4 * lane;
            const size_t col = (size_t)e * N + nb * 128 + c0;
            float v[4];
            *reinterpret_cast<float4*>(v) = *reinterpret_cast<const float4*>(ep + (size_t)r * LDE + c0);
            tf_exl3::fwht128(v, lane);
            if constexpr (MATS == 2) {
                float u[4];
                *reinterpret_cast<float4*>(u) = *reinterpret_cast<const float4*>(ep + ((size_t)ER + r) * LDE + c0);
                tf_exl3::fwht128(u, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float gg = fminf(v[j] * HAD * __half2float(a.sv0[col + j]), a.limit);
                    const float uu = fminf(fmaxf(u[j] * HAD * __half2float(a.sv1[col + j]), -a.limit), a.limit);
                    const float act = gg / (1.f + expf(-gg)) * uu;
                    v[j] = act * __half2float(a.sd[col + j]);
                }
                tf_exl3::fwht128(v, lane);
                half2* o = reinterpret_cast<half2*>(a.xd + (size_t)row * N + nb * 128 + c0);
                o[0] = __halves2half2(__float2half_rn(v[0] * HAD), __float2half_rn(v[1] * HAD));
                o[1] = __halves2half2(__float2half_rn(v[2] * HAD), __float2half_rn(v[3] * HAD));
            } else {
                float4 o;
                o.x = v[0] * HAD * __half2float(a.sv0[col + 0]);
                o.y = v[1] * HAD * __half2float(a.sv0[col + 1]);
                o.z = v[2] * HAD * __half2float(a.sv0[col + 2]);
                o.w = v[3] * HAD * __half2float(a.sv0[col + 3]);
                *reinterpret_cast<float4*>(a.y + (size_t)row * N + nb * 128 + c0) = o;
            }
        }
    }
}

__device__ __forceinline__ int ld_relaxed(const int* p) {
    int v;
    asm volatile("ld.global.relaxed.gpu.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
    return v;
}

// One v3 launch over the passes of every width (gm2_kernel's), the next item claimed and read during this one
template <int MATS, int XM, int MTL, int NG, int KS, int NSA, int NGR, int LEAN>
__global__ void __launch_bounds__(Smem2<MATS, XM, MTL, NG, KS, NSA, NGR>::THREADS,
                                  Smem2<MATS, XM, MTL, NG, KS, NSA, NGR>::MINB) gm3_kernel(const Args a) {
    constexpr int BM = NG * 8, THREADS = Smem2<MATS, XM, MTL, NG, KS, NSA, NGR>::THREADS, AHEAD = 5;
    constexpr int RPT = (BM + THREADS - 1) / THREADS;          // member rows a thread reads ahead
    extern __shared__ __align__(16) unsigned char smem[];
    __shared__ int rows_sh[2][BM];
    __shared__ int meta_sh[2][4];                               // item, expert, first index, members
    const int NBLK = a.N >> 7, total = a.npass[0] * NBLK;
    int next = blockIdx.x;
    // the first item, claimed and read as gm2_kernel does
    if (threadIdx.x == 0) {
        const int item = a.ticket ? atomicAdd(a.ticket, 1) : next;
        meta_sh[0][0] = item;
        if (item < total) {
            const int tt = item / NBLK;
            meta_sh[0][1] = a.pe[tt];
            meta_sh[0][2] = a.poff[tt];
            meta_sh[0][3] = a.pcnt[tt];
        }
    }
    next += gridDim.x;
    __syncthreads();
    if (meta_sh[0][0] < total)
        for (int i = threadIdx.x; i < BM; i += THREADS) rows_sh[0][i] = i < meta_sh[0][3] ? a.order[meta_sh[0][2] + i] : -1;
    int cur = 0;
    for (;;) {
        __syncthreads();                                        // this item's rows and meta are written
        const int item = meta_sh[cur][0];
        if (item >= total) break;
        const int nb = item % NBLK, e = meta_sh[cur][1], cnt = meta_sh[cur][3];
        const int nx = cur ^ 1;
        // the next item, one dependent step a stage: claim; pass entry; publish; member rows; publish
        int claim = 0, pe_v = 0, off_v = 0, cnt_v = 0, rows_v[RPT];
        auto side = [&](int s) {
            if (s == 0) {
                if (threadIdx.x == 0) claim = a.ticket ? atomicAdd(a.ticket, 1) : next;
                next += gridDim.x;
            } else if (s == 1) {
                if (threadIdx.x == 0 && claim < total) {
                    const int tt = claim / NBLK;
                    pe_v = ld_relaxed(a.pe + tt);
                    off_v = ld_relaxed(a.poff + tt);
                    cnt_v = ld_relaxed(a.pcnt + tt);
                }
            } else if (s == 2) {
                if (threadIdx.x == 0) {
                    meta_sh[nx][0] = claim;
                    meta_sh[nx][1] = pe_v;
                    meta_sh[nx][2] = off_v;
                    meta_sh[nx][3] = cnt_v;
                }
            } else if (s == 3) {
                const bool live = meta_sh[nx][0] < total;
                const int o = meta_sh[nx][2], c = meta_sh[nx][3];
#pragma unroll
                for (int j = 0; j < RPT; ++j) {
                    const int i = threadIdx.x + j * THREADS;
                    rows_v[j] = live && i < BM && i < c ? ld_relaxed(a.order + o + i) : -1;
                }
            } else if (s == 4) {
#pragma unroll
                for (int j = 0; j < RPT; ++j) {
                    const int i = threadIdx.x + j * THREADS;
                    if (i < BM) rows_sh[nx][i] = rows_v[j];
                }
            }
        };
        switch (a.k2e[e]) {                                     // block-uniform
#define GM3_CASE(K)                                                                                                   \
    case K:                                                                                                           \
        gm3_item<MATS, XM, K, MTL, NG, KS, Ring2<MATS, XM, K, MTL, NG, KS, NSA, NGR>::value, NGR, LEAN>(             \
            a, smem, rows_sh[cur], e, cnt, nb, side);                                                                 \
        break;
            GM2_WIDTHS(GM3_CASE)
#undef GM3_CASE
            default: break;
        }
        // a k loop shorter than AHEAD stages: the rest of the steps now, a barrier between each
        const int S = (a.K >> 4) / KS;
        for (int s = S; s < AHEAD; ++s) {
            __syncthreads();
            side(s);
        }
        cur = nx;
    }
}

// 0077: Direct fixed-width GU1 (K2=5 and K2=6) without the 7-width switch: 0 B stack/spills, 2 CTAs/SM.
template <int K2, int MATS, int XM, int MTL, int NG, int KS, int NSA, int NGR, int LEAN>
__device__ __forceinline__ void gm3_fixed_body(const Args& a) {
    constexpr int BM = NG * 8, THREADS = Smem2<MATS, XM, MTL, NG, KS, NSA, NGR>::THREADS, AHEAD = 5;
    constexpr int RPT = (BM + THREADS - 1) / THREADS;
    extern __shared__ __align__(16) unsigned char smem[];
    __shared__ int rows_sh[2][BM];
    __shared__ int meta_sh[2][4];
    const int NBLK = a.N >> 7, total = a.npass[0] * NBLK;
    int next = blockIdx.x;
    if (threadIdx.x == 0) {
        const int item = a.ticket ? atomicAdd(a.ticket, 1) : next;
        meta_sh[0][0] = item;
        if (item < total) {
            const int tt = item / NBLK;
            meta_sh[0][1] = a.pe[tt];
            meta_sh[0][2] = a.poff[tt];
            meta_sh[0][3] = a.pcnt[tt];
        }
    }
    next += gridDim.x;
    __syncthreads();
    if (meta_sh[0][0] < total)
        for (int i = threadIdx.x; i < BM; i += THREADS) rows_sh[0][i] = i < meta_sh[0][3] ? a.order[meta_sh[0][2] + i] : -1;
    int cur = 0;
    for (;;) {
        __syncthreads();
        const int item = meta_sh[cur][0];
        if (item >= total) break;
        const int nb = item % NBLK, e = meta_sh[cur][1], cnt = meta_sh[cur][3];
        const int nx = cur ^ 1;
        int claim = 0, pe_v = 0, off_v = 0, cnt_v = 0, rows_v[RPT];
        auto side = [&](int s) {
            if (s == 0) {
                if (threadIdx.x == 0) claim = a.ticket ? atomicAdd(a.ticket, 1) : next;
                next += gridDim.x;
            } else if (s == 1) {
                if (threadIdx.x == 0 && claim < total) {
                    const int tt = claim / NBLK;
                    pe_v = ld_relaxed(a.pe + tt);
                    off_v = ld_relaxed(a.poff + tt);
                    cnt_v = ld_relaxed(a.pcnt + tt);
                }
            } else if (s == 2) {
                if (threadIdx.x == 0) {
                    meta_sh[nx][0] = claim;
                    meta_sh[nx][1] = pe_v;
                    meta_sh[nx][2] = off_v;
                    meta_sh[nx][3] = cnt_v;
                }
            } else if (s == 3) {
                const bool live = meta_sh[nx][0] < total;
                const int o = meta_sh[nx][2], c = meta_sh[nx][3];
#pragma unroll
                for (int j = 0; j < RPT; ++j) {
                    const int i = threadIdx.x + j * THREADS;
                    rows_v[j] = live && i < BM && i < c ? ld_relaxed(a.order + o + i) : -1;
                }
            } else if (s == 4) {
#pragma unroll
                for (int j = 0; j < RPT; ++j) {
                    const int i = threadIdx.x + j * THREADS;
                    if (i < BM) rows_sh[nx][i] = rows_v[j];
                }
            }
        };
        gm3_item<MATS, XM, K2, MTL, NG, KS, Ring2<MATS, XM, K2, MTL, NG, KS, NSA, NGR>::value, NGR, LEAN>(
            a, smem, rows_sh[cur], e, cnt, nb, side);
        const int S = (a.K >> 4) / KS;
        for (int s = S; s < AHEAD; ++s) {
            __syncthreads();
            side(s);
        }
        cur = nx;
    }
}

template <int MATS, int XM, int MTL, int NG, int KS, int NSA, int NGR, int LEAN>
__global__ void __launch_bounds__(Smem2<MATS, XM, MTL, NG, KS, NSA, NGR>::THREADS,
                                  Smem2<MATS, XM, MTL, NG, KS, NSA, NGR>::MINB) gm3_gu1_k5(const Args a) {
    gm3_fixed_body<5, MATS, XM, MTL, NG, KS, NSA, NGR, LEAN>(a);
}

template <int MATS, int XM, int MTL, int NG, int KS, int NSA, int NGR, int LEAN>
__global__ void __launch_bounds__(Smem2<MATS, XM, MTL, NG, KS, NSA, NGR>::THREADS,
                                  Smem2<MATS, XM, MTL, NG, KS, NSA, NGR>::MINB) gm3_gu1_k6(const Args a) {
    gm3_fixed_body<6, MATS, XM, MTL, NG, KS, NSA, NGR, LEAN>(a);
}

}  // namespace dsv41_x3gm

// v3's tiles x LEAN: gate/up at v2's GU0/GU1 and 1-column-tile warps, down at DN0 and 8-warp tiles; a Zig test picks
#define DSV41_X3GM3(MATS, XM, MTL, NG, KS, NSA, NGR, LEAN) \
    template __global__ void dsv41_x3gm::gm3_kernel<MATS, XM, MTL, NG, KS, NSA, NGR, LEAN>(const dsv41_x3gm::Args);
DSV41_X3GM3(2, 2, 2, 8, 2, 4, 4, 0)
DSV41_X3GM3(2, 2, 2, 8, 2, 4, 4, 1)
DSV41_X3GM3(2, 2, 1, 8, 2, 4, 4, 1)
DSV41_X3GM3(2, 2, 1, 8, 4, 3, 4, 1)
DSV41_X3GM3(2, 1, 2, 8, 4, 3, 4, 1)
DSV41_X3GM3(2, 1, 1, 8, 4, 3, 4, 1)
DSV41_X3GM3(1, 1, 2, 8, 4, 4, 8, 0)
DSV41_X3GM3(1, 1, 2, 8, 4, 4, 8, 1)
DSV41_X3GM3(1, 1, 1, 8, 4, 4, 8, 0)
DSV41_X3GM3(1, 1, 1, 8, 4, 4, 8, 1)
DSV41_X3GM3(1, 1, 1, 8, 2, 6, 8, 1)

// 0077: Direct fixed-width GU1 instantiations (K2=5 and K2=6) covering 100% of homogeneous 1214 layers.
template __global__ void dsv41_x3gm::gm3_gu1_k5<2, 2, 2, 8, 2, 4, 4, 1>(const dsv41_x3gm::Args);
template __global__ void dsv41_x3gm::gm3_gu1_k6<2, 2, 2, 8, 2, 4, 4, 1>(const dsv41_x3gm::Args);

// v2's gate/up at the 128-member tile GU2 (TF_DSV41_GM_GU2), never built by x3gm.cu's bindings; tiles move data only
template __global__ void dsv41_x3gm::gm2_kernel<2, 2, GM_GU2>(const dsv41_x3gm::Args);

// =================================================================================================
// 0090: Native sm_121 FP8 E4M3 Tensor Core (mma.m16n8k32.e4m3) routed MoE gate/up (TF_DSV41_GM_FP8)
// =================================================================================================
namespace dsv41_x3gm {

__device__ __forceinline__ uint32_t fp8_cvt_f32x4(float a, float b, float c, float d) {
#if __CUDA_ARCH__ >= 890
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b), "f"(a));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(d), "f"(c));
    return (uint32_t)lo | ((uint32_t)hi << 16);
#else
    (void)a; (void)b; (void)c; (void)d;
    return 0u;
#endif
}

__device__ __forceinline__ uint32_t fp8_cvt_h2x2(uint32_t h01, uint32_t h23) {
#if __CUDA_ARCH__ >= 890
    uint16_t f01, f23;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(f01) : "r"(h01));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(f23) : "r"(h23));
    return (uint32_t)f01 | ((uint32_t)f23 << 16);
#else
    (void)h01; (void)h23;
    return 0u;
#endif
}

__device__ __forceinline__ void fp8_mma16832(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1;
#endif
}

template <int K2>
__device__ __forceinline__ void decode_a3_e4m3_half(const uint32_t* tile, const LaneMap<K2>& m,
                                                    uint32_t& r0, uint32_t& r1) {
    constexpr int GV = Fmt<K2>::GV, NG = Fmt<K2>::NG, SPAN = Fmt<K2>::off(0) + 16;
    uint32_t st[8];
#pragma unroll
    for (int g = 0; g < NG; ++g) {
        const uint32_t whi = tile[m.hi[g]], wlo = tile[m.lo[g]];
        if constexpr (SPAN <= 32) {
            const uint32_t mm = __funnelshift_r(whi, wlo, m.sh[g]);
            if (g == 0) windows32<K2, 0, 0>(mm, st);
            else if (g == 1) windows32<K2, 1, 0>(mm, st);
        } else {
            const uint64_t mm = ((((uint64_t)wlo) << 32) | whi) >> m.sh[g];
#pragma unroll
            for (int j = 0; j < GV; ++j) st[g * GV + j] = (uint32_t)(mm >> Fmt<K2>::off(j)) & 0xffffu;
        }
    }
    r0 = fp8_cvt_h2x2(cb_pair<MUL1>(st[0], st[1]), cb_pair<MUL1>(st[2], st[3]));
    r1 = fp8_cvt_h2x2(cb_pair<MUL1>(st[4], st[5]), cb_pair<MUL1>(st[6], st[7]));
}

template <int K2>
__device__ __forceinline__ void decode_a3_e4m3(const uint32_t* tile0, const uint32_t* tile1,
                                               const LaneMap<K2>& m, uint32_t (&a)[4]) {
    decode_a3_e4m3_half<K2>(tile0, m, a[0], a[1]);
    decode_a3_e4m3_half<K2>(tile1, m, a[2], a[3]);
}

template <int CPR>
__device__ __forceinline__ int swz8(int r, int c) {
    if constexpr (CPR == 2) return c ^ ((r >> 2) & 1);
    else if constexpr (CPR == 4) return c ^ ((r >> 1) & 3);
    else return c ^ (r & 7);
}

// KS=4 (K_STEP=64), NSA=2, NGR=2 (ER=16, EPI=16896 B < RING=28672 B) -> 3 CTAs/SM on GB10 (87,648 B <= 101,376 B).
template <int K2>
struct Fp8GuCfg {
    static constexpr int MATS = 2, XM = 2, MTL = 2, NG = 8, KS = 4, NSA = 2, NGR = 2;
    static constexpr int BM = NG * 8, WPM = NB / MTL, W = MATS * WPM, THREADS = W * 32;
    static constexpr int K_STEP = KS * 16, CPR = K_STEP / 16, LDA = K_STEP, TW = 4 * K2;
    static constexpr int LDE = 132, ER = NGR * 8, ROUNDS = NG / NGR;
    static constexpr size_t A_BYTES = (size_t)XM * BM * LDA;
    static constexpr size_t W_BYTES = (size_t)MATS * KS * NB * TW * sizeof(uint32_t);
    static constexpr size_t STAGE = A_BYTES + W_BYTES;
    static constexpr size_t RING = (size_t)NSA * STAGE;
    static constexpr size_t EPI = (size_t)MATS * ER * LDE * sizeof(float);
    static constexpr size_t SMEM = RING > EPI ? RING : EPI;
    static constexpr int MINB = 3;
};

template <int N8, int K2, typename LoadFn, typename SideFn>
__device__ __forceinline__ void kloop_fp8_gu(float (&acc)[2][8][4], const unsigned char* smem, int S, int mat,
                                             int slice, int lr, int lc, const LaneMap<K2>& map,
                                             LoadFn&& load_stage, SideFn&& side) {
    using C = Fp8GuCfg<K2>;
    constexpr int BM = C::BM, LDA = C::LDA, CPR = C::CPR, TW = C::TW, PAIRS = N8 / 2;
    if (0 < S) load_stage(0);
    cp_commit();
    cp_wait<0>();
    __syncthreads();
    for (int s = 0; s < S; ++s) {
        side(s);
        if (s + 1 < S) load_stage(s + 1);
        cp_commit();
        const unsigned char* st = smem + (size_t)(s & 1) * C::STAGE;
        const uint8_t* A = st + (size_t)mat * BM * LDA;
        const uint32_t* Wd = reinterpret_cast<const uint32_t*>(st + C::A_BYTES) + (size_t)mat * C::KS * NB * TW +
                             slice * C::MTL * TW;
#pragma unroll
        for (int kq = 0; kq < C::KS / 2; ++kq) {
            uint32_t af[2][4];
#pragma unroll
            for (int l = 0; l < 2; ++l)
                decode_a3_e4m3<K2>(Wd + ((2 * kq) * NB + l) * TW, Wd + ((2 * kq + 1) * NB + l) * TW, map, af[l]);
            const int chunk = swz8<CPR>(lr, kq * 2 + lc);
#pragma unroll
            for (int np = 0; np < PAIRS; ++np) {
                uint32_t b[4];
                ldmatrix4(b, A + (16 * np + lr) * LDA + chunk * 16);
#pragma unroll
                for (int l = 0; l < 2; ++l) {
                    fp8_mma16832(acc[l][2 * np], af[l], b[0], b[1]);
                    fp8_mma16832(acc[l][2 * np + 1], af[l], b[2], b[3]);
                }
            }
            if constexpr ((N8 & 1) != 0) {
                uint32_t b[2];
                ldmatrix2(b, A + (16 * PAIRS + lr) * LDA + chunk * 16);
#pragma unroll
                for (int l = 0; l < 2; ++l) fp8_mma16832(acc[l][2 * PAIRS], af[l], b[0], b[1]);
            }
        }
        cp_wait<0>();
        __syncthreads();
    }
}

template <int K2>
__device__ __forceinline__ void gm3_fp8_gu_body(const Args& a, const float* __restrict__ sc0,
                                                const float* __restrict__ sc1) {
    using C = Fp8GuCfg<K2>;
    constexpr int THREADS = C::THREADS, BM = C::BM, LDA = C::LDA, LDE = C::LDE, ER = C::ER, CPR = C::CPR,
                  TW = C::TW, W = C::W, AHEAD = 5;
    constexpr int ACH = C::XM * BM * CPR, WCH = C::MATS * C::KS * NB * K2;
    constexpr int APT = (ACH + THREADS - 1) / THREADS, WPT = (WCH + THREADS - 1) / THREADS;
    constexpr int RPT = (BM + THREADS - 1) / THREADS;
    extern __shared__ __align__(16) unsigned char smem[];
    __shared__ int rows_sh[2][BM];
    __shared__ int meta_sh[2][4];
    float* ep = reinterpret_cast<float*>(smem);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int mat = warp / C::WPM, slice = warp % C::WPM;
    const int g = lane >> 2, t = lane & 3;
    const int lr = (lane & 7) + ((lane >> 4) << 3), lc = (lane >> 3) & 1;
    const int K = a.K, N = a.N, KT = K >> 4, NTILES = N >> 4, S = KT / C::KS;
    const int NBLK = N >> 7, total = a.npass[0] * NBLK;
    const size_t se = (size_t)KT * NTILES * TW;
    const LaneMap<K2> map(lane);
    const uint8_t* x0 = reinterpret_cast<const uint8_t*>(a.x0);
    const uint8_t* x1 = reinterpret_cast<const uint8_t*>(a.x1);

    int next = blockIdx.x;
    if (threadIdx.x == 0) {
        const int item = a.ticket ? atomicAdd(a.ticket, 1) : next;
        meta_sh[0][0] = item;
        if (item < total) {
            const int tt = item / NBLK;
            meta_sh[0][1] = a.pe[tt];
            meta_sh[0][2] = a.poff[tt];
            meta_sh[0][3] = a.pcnt[tt];
        }
    }
    next += gridDim.x;
    __syncthreads();
    if (meta_sh[0][0] < total)
        for (int i = threadIdx.x; i < BM; i += THREADS)
            rows_sh[0][i] = i < meta_sh[0][3] ? a.order[meta_sh[0][2] + i] : -1;

    int cur = 0;
    for (;;) {
        __syncthreads();
        const int item = meta_sh[cur][0];
        if (item >= total) break;
        const int nb = item % NBLK, e = meta_sh[cur][1], cnt = meta_sh[cur][3];
        const int nx = cur ^ 1;
        int claim = 0, pe_v = 0, off_v = 0, cnt_v = 0, rows_v[RPT];
        auto side = [&](int s) {
            if (s == 0) {
                if (threadIdx.x == 0) claim = a.ticket ? atomicAdd(a.ticket, 1) : next;
                next += gridDim.x;
            } else if (s == 1) {
                if (threadIdx.x == 0 && claim < total) {
                    const int tt = claim / NBLK;
                    pe_v = ld_relaxed(a.pe + tt);
                    off_v = ld_relaxed(a.poff + tt);
                    cnt_v = ld_relaxed(a.pcnt + tt);
                }
            } else if (s == 2) {
                if (threadIdx.x == 0) {
                    meta_sh[nx][0] = claim;
                    meta_sh[nx][1] = pe_v;
                    meta_sh[nx][2] = off_v;
                    meta_sh[nx][3] = cnt_v;
                }
            } else if (s == 3) {
                const bool live = meta_sh[nx][0] < total;
                const int o = meta_sh[nx][2], c = meta_sh[nx][3];
#pragma unroll
                for (int j = 0; j < RPT; ++j) {
                    const int i = threadIdx.x + j * THREADS;
                    rows_v[j] = live && i < BM && i < c ? ld_relaxed(a.order + o + i) : -1;
                }
            } else if (s == 4) {
#pragma unroll
                for (int j = 0; j < RPT; ++j) {
                    const int i = threadIdx.x + j * THREADS;
                    if (i < BM) rows_sh[nx][i] = rows_v[j];
                }
            }
        };

        const uint32_t* te0 = a.tp0 ? reinterpret_cast<const uint32_t*>(a.tp0[e]) : a.t0 + (size_t)e * se;
        const uint32_t* te1 = a.tp1 ? reinterpret_cast<const uint32_t*>(a.tp1[e]) : a.t1 + (size_t)e * se;
        const int cnt16 = (cnt + 15) & ~15;
        int a_src[APT], w_src[WPT];
#pragma unroll
        for (int j = 0; j < APT; ++j) {
            const int i = threadIdx.x + j * THREADS, r = (i / CPR) % BM, c = i % CPR;
            int v = -1;
            if (i < ACH && r < cnt16) v = rows_sh[cur][r] < 0 ? -2 : rows_sh[cur][r] * K + c * 16;
            a_src[j] = v;
        }
#pragma unroll
        for (int j = 0; j < WPT; ++j) {
            const int i = threadIdx.x + j * THREADS, q = i % K2, n = (i / K2) % NB, kk = (i / (K2 * NB)) % C::KS;
            w_src[j] = (kk * NTILES + nb * NB + n) * TW + q * 4;
        }
        auto load_stage = [&](int s) {
            unsigned char* st = smem + (size_t)(s & 1) * C::STAGE;
            uint8_t* ra = st;
            uint32_t* rw = reinterpret_cast<uint32_t*>(st + C::A_BYTES);
            const int k0 = s * C::K_STEP;
#pragma unroll
            for (int j = 0; j < APT; ++j) {
                const int i = threadIdx.x + j * THREADS, v = a_src[j];
                if (v != -1) {
                    const int m = i / (BM * CPR), r = (i / CPR) % BM, c = i % CPR;
                    cp_async16_ca(ra + ((size_t)m * BM + r) * LDA + swz8<CPR>(r, c) * 16,
                                  (m ? x1 : x0) + (v < 0 ? 0 : v + k0), v >= 0);
                }
            }
            const size_t ws = (size_t)s * C::KS * NTILES * TW;
#pragma unroll
            for (int j = 0; j < WPT; ++j) {
                const int i = threadIdx.x + j * THREADS;
                if (WCH % THREADS == 0 || i < WCH) {
                    const int q = i % K2, n = (i / K2) % NB, kk = (i / (K2 * NB)) % C::KS, m = i / (K2 * NB * C::KS);
                    cp_async16_l2(rw + ((m * C::KS + kk) * NB + n) * TW + q * 4, (m ? te1 : te0) + ws + w_src[j]);
                }
            }
        };

        float acc[2][8][4];
#pragma unroll
        for (int l = 0; l < 2; ++l)
#pragma unroll
            for (int n = 0; n < 8; ++n)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[l][n][c] = 0.f;

        const int n8 = (cnt + 7) >> 3;
        switch (n8) {
            case 1: kloop_fp8_gu<1, K2>(acc, smem, S, mat, slice, lr, lc, map, load_stage, side); break;
            case 2: kloop_fp8_gu<2, K2>(acc, smem, S, mat, slice, lr, lc, map, load_stage, side); break;
            case 3: kloop_fp8_gu<3, K2>(acc, smem, S, mat, slice, lr, lc, map, load_stage, side); break;
            case 4: kloop_fp8_gu<4, K2>(acc, smem, S, mat, slice, lr, lc, map, load_stage, side); break;
            case 5: kloop_fp8_gu<5, K2>(acc, smem, S, mat, slice, lr, lc, map, load_stage, side); break;
            case 6: kloop_fp8_gu<6, K2>(acc, smem, S, mat, slice, lr, lc, map, load_stage, side); break;
            case 7: kloop_fp8_gu<7, K2>(acc, smem, S, mat, slice, lr, lc, map, load_stage, side); break;
            default: kloop_fp8_gu<8, K2>(acc, smem, S, mat, slice, lr, lc, map, load_stage, side); break;
        }
        for (int s = S; s < AHEAD; ++s) {
            __syncthreads();
            side(s);
        }

#pragma unroll
        for (int rd = 0; rd < C::ROUNDS; ++rd) {
            if (rd) __syncthreads();
            if (ER * rd < cnt) {
#pragma unroll
                for (int n = 0; n < C::NGR; ++n) {
                    const int ng = rd * C::NGR + n;
                    float* E = ep + ((size_t)mat * ER + 8 * n + 2 * t) * LDE + slice * 32 + g;
#pragma unroll
                    for (int l = 0; l < 2; ++l) {
                        E[l * 16] = acc[l][ng][0];
                        E[LDE + l * 16] = acc[l][ng][1];
                        E[l * 16 + 8] = acc[l][ng][2];
                        E[LDE + l * 16 + 8] = acc[l][ng][3];
                    }
                }
            }
            __syncthreads();
            for (int r = warp; r < ER && ER * rd + r < cnt; r += W) {
                const int row = rows_sh[cur][ER * rd + r];
                const int c0 = 4 * lane;
                const size_t col = (size_t)e * N + nb * 128 + c0;
                float v[4], u[4];
                *reinterpret_cast<float4*>(v) = *reinterpret_cast<const float4*>(ep + (size_t)r * LDE + c0);
                tf_exl3::fwht128(v, lane);
                *reinterpret_cast<float4*>(u) = *reinterpret_cast<const float4*>(ep + ((size_t)ER + r) * LDE + c0);
                tf_exl3::fwht128(u, lane);
                const float s0 = sc0[row] * HAD;
                const float s1 = sc1[row] * HAD;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float gg = fminf(v[j] * s0 * __half2float(a.sv0[col + j]), a.limit);
                    const float uu = fminf(fmaxf(u[j] * s1 * __half2float(a.sv1[col + j]), -a.limit), a.limit);
                    const float act = gg / (1.f + expf(-gg)) * uu;
                    v[j] = act * __half2float(a.sd[col + j]);
                }
                tf_exl3::fwht128(v, lane);
                half2* o = reinterpret_cast<half2*>(a.xd + (size_t)row * N + nb * 128 + c0);
                o[0] = __halves2half2(__float2half_rn(v[0] * HAD), __float2half_rn(v[1] * HAD));
                o[1] = __halves2half2(__float2half_rn(v[2] * HAD), __float2half_rn(v[3] * HAD));
            }
        }
        cur = nx;
    }
}

}  // namespace dsv41_x3gm

extern "C" __global__ void __launch_bounds__(256) tf_x3gm_rot_quant_e4m3(
    const __nv_bfloat16* __restrict__ x, int x_stride, const int* __restrict__ pick,
    const half* __restrict__ suh0, const half* __restrict__ suh1,
    uint8_t* __restrict__ out0, uint8_t* __restrict__ out1,
    float* __restrict__ sc0, float* __restrict__ sc1, int K, int slots, int P) {
    const int p = blockIdx.x;
    if (p >= P) return;
    extern __shared__ __align__(16) half sm_xh[];
    __shared__ float sm_max0[8], sm_max1[8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int e = pick[p], row = p / slots, nblk = K >> 7;
    half* sm0 = sm_xh;
    half* sm1 = sm_xh + K;
    float amax0 = 0.f, amax1 = 0.f;
    for (int blk = warp; blk < nblk; blk += 8) {
        const int col = blk * 128 + 4 * lane;
        const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x + (size_t)row * x_stride + col));
        const float2 xa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        const float2 xb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
        const float xf[4] = {xa.x, xa.y, xb.x, xb.y};
        {
            const uint2 sv = __ldg(reinterpret_cast<const uint2*>(suh0 + (size_t)e * K + col));
            const float2 sa = __half22float2(*reinterpret_cast<const half2*>(&sv.x));
            const float2 sb = __half22float2(*reinterpret_cast<const half2*>(&sv.y));
            float v[4] = {xf[0] * sa.x, xf[1] * sa.y, xf[2] * sb.x, xf[3] * sb.y};
            tf_exl3::fwht128(v, lane);
            const half2 h0 = __floats2half2_rn(v[0] * dsv41_x3gm::HAD, v[1] * dsv41_x3gm::HAD);
            const half2 h1 = __floats2half2_rn(v[2] * dsv41_x3gm::HAD, v[3] * dsv41_x3gm::HAD);
            uint2 hu;
            hu.x = *reinterpret_cast<const uint32_t*>(&h0);
            hu.y = *reinterpret_cast<const uint32_t*>(&h1);
            *reinterpret_cast<uint2*>(sm0 + col) = hu;
            const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            amax0 = fmaxf(amax0, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
        }
        {
            const uint2 sv = __ldg(reinterpret_cast<const uint2*>(suh1 + (size_t)e * K + col));
            const float2 sa = __half22float2(*reinterpret_cast<const half2*>(&sv.x));
            const float2 sb = __half22float2(*reinterpret_cast<const half2*>(&sv.y));
            float v[4] = {xf[0] * sa.x, xf[1] * sa.y, xf[2] * sb.x, xf[3] * sb.y};
            tf_exl3::fwht128(v, lane);
            const half2 h0 = __floats2half2_rn(v[0] * dsv41_x3gm::HAD, v[1] * dsv41_x3gm::HAD);
            const half2 h1 = __floats2half2_rn(v[2] * dsv41_x3gm::HAD, v[3] * dsv41_x3gm::HAD);
            uint2 hu;
            hu.x = *reinterpret_cast<const uint32_t*>(&h0);
            hu.y = *reinterpret_cast<const uint32_t*>(&h1);
            *reinterpret_cast<uint2*>(sm1 + col) = hu;
            const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            amax1 = fmaxf(amax1, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, off));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, off));
    }
    if (lane == 0) { sm_max0[warp] = amax0; sm_max1[warp] = amax1; }
    __syncthreads();
    if (warp == 0) {
        float m0 = (lane < 8) ? sm_max0[lane] : 0.f;
        float m1 = (lane < 8) ? sm_max1[lane] : 0.f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, off));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, off));
        }
        if (lane == 0) {
            const float s0 = fmaxf(m0, 1e-12f) / 448.0f;
            const float s1 = fmaxf(m1, 1e-12f) / 448.0f;
            sm_max0[0] = 1.0f / s0; sc0[p] = s0;
            sm_max1[0] = 1.0f / s1; sc1[p] = s1;
        }
    }
    __syncthreads();
    const float inv0 = sm_max0[0], inv1 = sm_max1[0];
    uint8_t* o0 = out0 + (size_t)p * K;
    uint8_t* o1 = out1 + (size_t)p * K;
    const int q = lane & 3, base = lane & ~3;
    for (int col = threadIdx.x * 4; col < K; col += 256 * 4) {
        {
            const uint2 raw = *reinterpret_cast<const uint2*>(sm0 + col);
            const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
            const uint32_t pk = dsv41_x3gm::fp8_cvt_f32x4(f0.x * inv0, f0.y * inv0, f1.x * inv0, f1.y * inv0);
            const uint32_t pa = __shfl_sync(0xffffffffu, pk, base | (q >> 1));
            const uint32_t pb = __shfl_sync(0xffffffffu, pk, base | ((q >> 1) + 2));
            *reinterpret_cast<uint32_t*>(o0 + col) = (q & 1) ? __byte_perm(pa, pb, 0x7632) : __byte_perm(pa, pb, 0x5410);
        }
        {
            const uint2 raw = *reinterpret_cast<const uint2*>(sm1 + col);
            const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
            const uint32_t pk = dsv41_x3gm::fp8_cvt_f32x4(f0.x * inv1, f0.y * inv1, f1.x * inv1, f1.y * inv1);
            const uint32_t pa = __shfl_sync(0xffffffffu, pk, base | (q >> 1));
            const uint32_t pb = __shfl_sync(0xffffffffu, pk, base | ((q >> 1) + 2));
            *reinterpret_cast<uint32_t*>(o1 + col) = (q & 1) ? __byte_perm(pa, pb, 0x7632) : __byte_perm(pa, pb, 0x5410);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 3) tf_x3gm_fp8_gu_k5(
    const dsv41_x3gm::Args a, const float* __restrict__ sc0, const float* __restrict__ sc1) {
    dsv41_x3gm::gm3_fp8_gu_body<5>(a, sc0, sc1);
}

extern "C" __global__ void __launch_bounds__(256, 3) tf_x3gm_fp8_gu_k6(
    const dsv41_x3gm::Args a, const float* __restrict__ sc0, const float* __restrict__ sc1) {
    dsv41_x3gm::gm3_fp8_gu_body<6>(a, sc0, sc1);
}
