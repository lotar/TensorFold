// EXL3 decode-row linear: any codebook, width, 1-128 rows, a row's bits only its own; port of tensorfold's linear.cu.
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include "exl3_decode.cuh"

namespace tf_exl3 {

enum DType : int { F16 = 0, BF16 = 1, F32 = 2 };

__device__ __forceinline__ int imin(int a, int b) { return a < b ? a : b; }

struct LinearArgs {
    const void* xh;          // fp16 [m, k], the hadamard-rotated inputs
    const uint32_t* t;       // trellis words
    long long stride_k;      // words between k tiles
    long long stride_nb;     // words between 128-column blocks
    const half* svh;         // fp16 [n], output hadamard scales
    const half* bias;        // fp16 [n] or null
    void* y;                 // output
    float* z;                // fp32 split partials [sk, m, n] or null
    int* counters;           // per (pass, block) arrival counts: zero at launch, reset by the block's last program
    int y_dtype;
    int n, sk, m, k;
    int o_stride;            // output row stride in elements (0 -> n)
};

struct RotInArgs {
    const void* x;           // f16 / bf16 / f32 [m, k]
    const half* suh;         // fp16 [k], input hadamard scales
    half* xh;                // fp16 [m, k] out
    int x_dtype;
    int m, k;
};

__device__ __forceinline__ void load4(const void* p, int dtype, size_t i, float (&v)[4]) {
    if (dtype == F32) {
        const float4 u = *reinterpret_cast<const float4*>(static_cast<const float*>(p) + i);
        v[0] = u.x; v[1] = u.y; v[2] = u.z; v[3] = u.w;
    } else if (dtype == BF16) {
        const uint2 u = *reinterpret_cast<const uint2*>(static_cast<const __nv_bfloat16*>(p) + i);
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
    } else {
        const uint2 u = *reinterpret_cast<const uint2*>(static_cast<const half*>(p) + i);
        const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
        const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
        v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
    }
}

__device__ __forceinline__ void store4(void* p, int dtype, size_t i, const float (&v)[4]) {
    if (dtype == F32) {
        *reinterpret_cast<float4*>(static_cast<float*>(p) + i) = make_float4(v[0], v[1], v[2], v[3]);
    } else if (dtype == BF16) {
        __nv_bfloat162 a = __floats2bfloat162_rn(v[0], v[1]), b = __floats2bfloat162_rn(v[2], v[3]);
        uint2 u;
        u.x = *reinterpret_cast<uint32_t*>(&a);
        u.y = *reinterpret_cast<uint32_t*>(&b);
        *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(p) + i) = u;
    } else {
        half2 a = __floats2half2_rn(v[0], v[1]), b = __floats2half2_rn(v[2], v[3]);
        uint2 u;
        u.x = *reinterpret_cast<uint32_t*>(&a);
        u.y = *reinterpret_cast<uint32_t*>(&b);
        *reinterpret_cast<uint2*>(static_cast<half*>(p) + i) = u;
    }
}

// The finished outputs of one row's 128 columns from their fp32 sums (4 a lane): H / sqrt(128), * svh, + bias.
__device__ __forceinline__ void finish(float (&v)[4], int lane, const half* svh, const half* bias, int col) {
    fwht128(v, lane);
    const uint2 sv2 = *reinterpret_cast<const uint2*>(svh + col);
    const half* hsv = reinterpret_cast<const half*>(&sv2);
    if (bias) {
        const uint2 b2 = *reinterpret_cast<const uint2*>(bias + col);
        const half* hbb = reinterpret_cast<const half*>(&b2);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = v[j] * HAD_SCALE * __half2float(hsv[j]) + __half2float(hbb[j]);
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = v[j] * HAD_SCALE * __half2float(hsv[j]);
    }
}

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

template <int K2>
__device__ __forceinline__ void decode_lane_mul1_hoisted(const uint32_t (&w)[3], int offset, uint32_t (&b0)[2], uint32_t (&b1)[2]) {
    const uint32_t hi = __funnelshift_l(w[1], w[0], offset);
    const uint32_t mid = __funnelshift_l(w[2], w[1], offset);
    const uint32_t lo = w[2] << offset;
    uint32_t s[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) s[j] = window16(hi, mid, lo, stream_end<K2>(j) - stream_end<K2>(0));
    b0[0] = decode2<CB_MUL1>(s[0], s[1]);
    b0[1] = decode2<CB_MUL1>(s[2], s[3]);
    b1[0] = decode2<CB_MUL1>(s[4], s[5]);
    b1[1] = decode2<CB_MUL1>(s[6], s[7]);
}

// A k step's words for one lane: the step is 8 tiles back to back, each lane takes the same slice of every tile.
template <int K2>
__device__ __forceinline__ void load_step(const uint32_t* step, int lane, uint32_t (&raw)[8 * lane_words<K2>()]) {
    constexpr int TW = tile_words<K2>(), LW = lane_words<K2>();
    int word, offset;
    lane_start<K2>(lane, word, offset);
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int q = 0; q < LW; ++q) raw[j * LW + q] = __ldg(step + j * TW + (word + q) % TW);
}

// Tile j's lane words from a loaded step.
template <int K2>
__device__ __forceinline__ void step_lane_words(const uint32_t (&raw)[8 * lane_words<K2>()], int j,
                                                uint32_t (&w)[lane_words<K2>()]) {
#pragma unroll
    for (int q = 0; q < lane_words<K2>(); ++q) w[q] = raw[j * lane_words<K2>() + q];
}

// Programmatic dependent launch: wait for the previous kernel's writes here (a no-op without it); trigger the next.
__device__ __forceinline__ void pdl_wait() { qmm_frag::grid_wait(); }
__device__ __forceinline__ void pdl_trigger() { qmm_frag::grid_launch(); }

// xh = fp16(((x * suh) @ H) / sqrt(128)): one warp per 128 columns, one block of 4 warps per 512.
__device__ __forceinline__ void rot_in_body(const void* x, int x_dtype, const half* suh, half* xh, int kdim) {
    pdl_trigger();
    pdl_wait();
    const int blk = blockIdx.x * 4 + (threadIdx.x >> 5), row = blockIdx.y, lane = threadIdx.x & 31;
    if (blk * 128 >= kdim) return;
    const int k = blk * 128 + 4 * lane;
    float v[4], s[4];
    load4(x, x_dtype, (size_t)row * kdim + k, v);
    load4(suh, F16, k, s);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= s[j];
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
    store4(xh, F16, (size_t)row * kdim + k, v);
}

extern "C" __global__ void __launch_bounds__(128) tf_exl3_rot_in(RotInArgs a) {
    rot_in_body(a.x, a.x_dtype, a.suh, a.xh, a.k);
}

// Up to three layers that read the same rows (a projection group): reads x once, rotates for all `count` members in one launch.
struct RotGroupArgs {
    const void* x;
    const half* suh[3];
    half* xh[3];
    int x_dtype;
    int m, k, count;
};

struct RotInFp8Args {
    const void* x;
    const half* suh;
    uint8_t* x8;
    float* xsc;
    int x_dtype;
    int m, k;
};

struct RotGroupFp8Args {
    const void* x;
    const half* suh[3];
    uint8_t* x8[3];
    float* xsc[3];
    int x_dtype;
    int m, k, count;
};

__device__ __forceinline__ uint32_t pack_k16_perm_e4m3_lin(const float (&v)[4], float inv_s, int lane) {
    const __nv_fp8_storage_t b0 = __nv_cvt_float_to_fp8(v[0] * inv_s, __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8_storage_t b1 = __nv_cvt_float_to_fp8(v[1] * inv_s, __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8_storage_t b2 = __nv_cvt_float_to_fp8(v[2] * inv_s, __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8_storage_t b3 = __nv_cvt_float_to_fp8(v[3] * inv_s, __NV_SATFINITE, __NV_E4M3);
    const uint32_t p = (uint32_t)b0 | ((uint32_t)b1 << 8) | ((uint32_t)b2 << 16) | ((uint32_t)b3 << 24);
    const int q = lane & 3, base = lane & ~3;
    const uint32_t pa = __shfl_sync(0xffffffffu, p, base | (q >> 1));
    const uint32_t pb = __shfl_sync(0xffffffffu, p, base | ((q >> 1) + 2));
    return (q & 1) ? __byte_perm(pa, pb, 0x7632) : __byte_perm(pa, pb, 0x5410);
}

// FP8 input rotation for pfdense_fp8: single-pass register-cached for K <= 16384, 2-pass for wider K (e.g. 40960).
extern "C" __global__ void tf_exl3_rot_in_fp8(RotInFp8Args a) {
    pdl_trigger();
    pdl_wait();
    const int row = blockIdx.x;
    if (row >= a.m) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarps = blockDim.x >> 5;
    const int nblks = a.k >> 7;
    __shared__ float sm[16];
    if (nblks <= 8 * nwarps) {
        float buf[8][4];
        float amax = 0.0f;
#pragma unroll
        for (int bi = 0; bi < 8; ++bi) {
            const int blk = warp + bi * nwarps;
            if (blk < nblks) {
                const int col = blk * 128 + 4 * lane;
                float v[4], s[4];
                load4(a.x, a.x_dtype, (size_t)row * a.k + col, v);
                load4(a.suh, F16, col, s);
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] *= s[j];
                fwht128(v, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    v[j] *= HAD_SCALE;
                    buf[bi][j] = v[j];
                    amax = fmaxf(amax, fabsf(v[j]));
                }
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        if (lane == 0) sm[warp] = amax;
        __syncthreads();
        if (warp == 0) {
            float m = (lane < nwarps) ? sm[lane] : 0.0f;
            for (int off = 8; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
            if (lane == 0) {
                const float sc = fmaxf(m, 1e-12f) / 448.0f;
                sm[0] = 1.0f / sc;
                a.xsc[row] = sc;
            }
        }
        __syncthreads();
        const float inv_s = sm[0];
#pragma unroll
        for (int bi = 0; bi < 8; ++bi) {
            const int blk = warp + bi * nwarps;
            if (blk < nblks) {
                const int col = blk * 128 + 4 * lane;
                *reinterpret_cast<uint32_t*>(a.x8 + (size_t)row * a.k + col) = pack_k16_perm_e4m3_lin(buf[bi], inv_s, lane);
            }
        }
        return;
    }
    // Wide K (> 16384): 2-pass exact per-row amax + FP8 pack with zero register spill.
    float amax = 0.0f;
    for (int blk = warp; blk < nblks; blk += nwarps) {
        const int col = blk * 128 + 4 * lane;
        float v[4], s[4];
        load4(a.x, a.x_dtype, (size_t)row * a.k + col, v);
        load4(a.suh, F16, col, s);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= s[j];
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(v[j] * HAD_SCALE));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    if (lane == 0) sm[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < nwarps) ? sm[lane] : 0.0f;
        for (int off = 8; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        if (lane == 0) {
            const float sc = fmaxf(m, 1e-12f) / 448.0f;
            sm[0] = 1.0f / sc;
            a.xsc[row] = sc;
        }
    }
    __syncthreads();
    const float inv_s = sm[0];
    for (int blk = warp; blk < nblks; blk += nwarps) {
        const int col = blk * 128 + 4 * lane;
        float v[4], s[4];
        load4(a.x, a.x_dtype, (size_t)row * a.k + col, v);
        load4(a.suh, F16, col, s);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= s[j];
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
        *reinterpret_cast<uint32_t*>(a.x8 + (size_t)row * a.k + col) = pack_k16_perm_e4m3_lin(v, inv_s, lane);
    }
}

// Grouped FP8 rotation for 2 or 3 weights sharing x (K <= 16384): reads x once per (row, blk), writes k16-permuted E4M3 + xsc.
struct SiluClampRotInArgs {
    const __nv_bfloat16* gu; // [m, 2*k] bf16 (gate at 0..k, up at k..2k)
    const half* suh;         // [k] fp16
    half* xh;                // [m, k] fp16 rotated out
    float limit;             // clamp threshold (20.0)
    int m, k;
};

// Fused decode silu_clamp + Hadamard rotation -> fp16 xh (eliminates standalone siluClamp + b.act traffic).
extern "C" __global__ void __launch_bounds__(128) tf_exl3_silu_clamp_rot_in(SiluClampRotInArgs a) {
    pdl_trigger();
    pdl_wait();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int blk = blockIdx.x * 4 + warp, row = blockIdx.y;
    const int col = blk * 128 + 4 * lane;
    if (col >= a.k || row >= a.m) return;
    const __nv_bfloat16* g_row = a.gu + (size_t)row * 2 * a.k;
    const __nv_bfloat16* u_row = g_row + a.k;
    const uint2 gv2 = *reinterpret_cast<const uint2*>(g_row + col);
    const uint2 uv2 = *reinterpret_cast<const uint2*>(u_row + col);
    const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv2);
    const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&uv2);
    const float2 g01 = __bfloat1622float2(gp[0]), g23 = __bfloat1622float2(gp[1]);
    const float2 u01 = __bfloat1622float2(up[0]), u23 = __bfloat1622float2(up[1]);
    const float gf[4] = {g01.x, g01.y, g23.x, g23.y};
    const float uf[4] = {u01.x, u01.y, u23.x, u23.y};
    const float lim = a.limit;
    float s[4], v[4];
    load4(a.suh, F16, col, s);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float g = gf[j] > lim ? lim : gf[j];
        const float hi = uf[j] > lim ? lim : uf[j];
        const float u = uf[j] < -lim ? -lim : hi;
        const float sig = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-g)));
        const float sg = __bfloat162float(__float2bfloat16_rn(__fmul_rn(g, sig)));
        const float act = __bfloat162float(__float2bfloat16_rn(__fmul_rn(sg, u)));
        v[j] = act * s[j];
    }
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
    store4(a.xh, F16, (size_t)row * a.k + col, v);
}

struct SiluClampRotInFp8Args {
    const __nv_bfloat16* gu;   // [m, 2*k] bf16 (gate at 0..k, up at k..2k)
    const half* suh;           // [k] fp16
    __nv_bfloat16* tmp;        // [m, k] bf16 scratch (reuses b.act)
    uint8_t* x8;               // [m, k] k16-permuted e4m3 out
    float* xsc;                // [m] fp32 per-row scale
    float limit;               // clamp threshold (e.g. 20.0)
    int m, k;
};

// Fused Ripple silu_clamp + Hadamard rotation + FP8 pack for wide K (down_proj k=40960):
// Pass 1: reads gu [m, 2k], computes exact silu_clamp -> * suh -> fwht128 * HAD_SCALE -> writes bf16 tmp & tracks row amax.
// Pass 2: reads already-rotated bf16 tmp -> packs k16-permuted e4m3 x8 (1 FWHT instead of 2, skips standalone silu_clamp).
extern "C" __global__ void tf_exl3_silu_clamp_rot_in_fp8(SiluClampRotInFp8Args a) {
    pdl_trigger();
    pdl_wait();
    const int row = blockIdx.x;
    if (row >= a.m) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarps = blockDim.x >> 5;
    const int nblks = a.k >> 7;
    const float lim = a.limit;
    const __nv_bfloat16* g_row = a.gu + (size_t)row * 2 * a.k;
    const __nv_bfloat16* u_row = g_row + a.k;
    __nv_bfloat16* t_row = a.tmp + (size_t)row * a.k;
    __shared__ float sm[16];
    float amax = 0.0f;
    for (int blk = warp; blk < nblks; blk += nwarps) {
        const int col = blk * 128 + 4 * lane;
        const uint2 gv2 = *reinterpret_cast<const uint2*>(g_row + col);
        const uint2 uv2 = *reinterpret_cast<const uint2*>(u_row + col);
        const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv2);
        const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&uv2);
        const float2 g01 = __bfloat1622float2(gp[0]), g23 = __bfloat1622float2(gp[1]);
        const float2 u01 = __bfloat1622float2(up[0]), u23 = __bfloat1622float2(up[1]);
        const float gf[4] = {g01.x, g01.y, g23.x, g23.y};
        const float uf[4] = {u01.x, u01.y, u23.x, u23.y};
        float s[4], v[4];
        load4(a.suh, F16, col, s);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float g = gf[j] > lim ? lim : gf[j];
            const float hi = uf[j] > lim ? lim : uf[j];
            const float u = uf[j] < -lim ? -lim : hi;
            const float sig = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-g)));
            const float sg = __bfloat162float(__float2bfloat16_rn(__fmul_rn(g, sig)));
            const float act = __bfloat162float(__float2bfloat16_rn(__fmul_rn(sg, u)));
            v[j] = act * s[j];
        }
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] *= HAD_SCALE;
            amax = fmaxf(amax, fabsf(v[j]));
        }
        __nv_bfloat162 b0 = __floats2bfloat162_rn(v[0], v[1]);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(v[2], v[3]);
        uint2 out2;
        out2.x = *reinterpret_cast<uint32_t*>(&b0);
        out2.y = *reinterpret_cast<uint32_t*>(&b1);
        *reinterpret_cast<uint2*>(t_row + col) = out2;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    if (lane == 0) sm[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < nwarps) ? sm[lane] : 0.0f;
        for (int off = 8; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        if (lane == 0) {
            const float sc = fmaxf(m, 1e-12f) / 448.0f;
            sm[0] = 1.0f / sc;
            a.xsc[row] = sc;
        }
    }
    __syncthreads();
    const float inv_s = sm[0];
    for (int blk = warp; blk < nblks; blk += nwarps) {
        const int col = blk * 128 + 4 * lane;
        const uint2 tv2 = *reinterpret_cast<const uint2*>(t_row + col);
        const __nv_bfloat162* tp = reinterpret_cast<const __nv_bfloat162*>(&tv2);
        const float2 t01 = __bfloat1622float2(tp[0]), t23 = __bfloat1622float2(tp[1]);
        const float v[4] = {t01.x, t01.y, t23.x, t23.y};
        *reinterpret_cast<uint32_t*>(a.x8 + (size_t)row * a.k + col) = pack_k16_perm_e4m3_lin(v, inv_s, lane);
    }
}

extern "C" __global__ void tf_exl3_rot_group_fp8(RotGroupFp8Args a) {
    pdl_trigger();
    pdl_wait();
    const int row = blockIdx.x;
    if (row >= a.m) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarps = blockDim.x >> 5;
    const int nblks = a.k >> 7;
    float xbuf[8][4];
#pragma unroll
    for (int bi = 0; bi < 8; ++bi) {
        const int blk = warp + bi * nwarps;
        if (blk < nblks) load4(a.x, a.x_dtype, (size_t)row * a.k + blk * 128 + 4 * lane, xbuf[bi]);
    }
    __shared__ float sm[16];
    for (int g = 0; g < a.count; ++g) {
        float buf[8][4];
        float amax = 0.0f;
#pragma unroll
        for (int bi = 0; bi < 8; ++bi) {
            const int blk = warp + bi * nwarps;
            if (blk < nblks) {
                const int col = blk * 128 + 4 * lane;
                float s[4], v[4];
                load4(a.suh[g], F16, col, s);
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = xbuf[bi][j] * s[j];
                fwht128(v, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    v[j] *= HAD_SCALE;
                    buf[bi][j] = v[j];
                    amax = fmaxf(amax, fabsf(v[j]));
                }
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        if (lane == 0) sm[warp] = amax;
        __syncthreads();
        if (warp == 0) {
            float m = (lane < nwarps) ? sm[lane] : 0.0f;
            for (int off = 8; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
            if (lane == 0) {
                const float sc = fmaxf(m, 1e-12f) / 448.0f;
                sm[0] = 1.0f / sc;
                a.xsc[g][row] = sc;
            }
        }
        __syncthreads();
        const float inv_s = sm[0];
#pragma unroll
        for (int bi = 0; bi < 8; ++bi) {
            const int blk = warp + bi * nwarps;
            if (blk < nblks) {
                const int col = blk * 128 + 4 * lane;
                *reinterpret_cast<uint32_t*>(a.x8[g] + (size_t)row * a.k + col) = pack_k16_perm_e4m3_lin(buf[bi], inv_s, lane);
            }
        }
        if (g + 1 < a.count) __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(128) tf_exl3_rot_group(RotGroupArgs a) {
    pdl_trigger();
    pdl_wait();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int blk = blockIdx.x * 4 + warp, row = blockIdx.y;
    const int k = blk * 128 + 4 * lane;
    if (k >= a.k) return;
    float xv[4];
    load4(a.x, a.x_dtype, (size_t)row * a.k + k, xv);
#pragma unroll
    for (int m = 0; m < 3; ++m) {
        if (m < a.count) {
            float s[4], v[4];
            load4(a.suh[m], F16, k, s);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = xv[j] * s[j];
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
            store4(a.xh[m], F16, (size_t)row * a.k + k, v);
        }
    }
}


// One program: (N / 128) * SK blocks, split-major like a (N / 128, SK) grid, WK warps each.
template <int K2, int CB, int WK>
__device__ __forceinline__ void linear_body(const LinearArgs& a, int bid) {
    constexpr int TW = tile_words<K2>(), LW = lane_words<K2>();
    constexpr bool VEC_MUL1 = (CB == CB_MUL1 && (K2 == 10 || K2 == 12 || K2 == 16));
    constexpr bool PF = !VEC_MUL1 && (K2 <= 12);              // the next k step's words load while this one decodes
    constexpr int SR = 8 * LW;
    extern __shared__ __align__(16) unsigned char smem_raw[]; // red[WK * RH * 128] floats (aliased with wsh for VEC_MUL1)
    float* red = reinterpret_cast<float*>(smem_raw);
    __shared__ int last;
    const int M = a.m, K = a.k, N = a.n, SK = a.sk, NB = N >> 7;
    const size_t y_stride = a.o_stride > 0 ? (size_t)a.o_stride : (size_t)N;
    const int RH = imin(M, 8);                                // rows of red a warp
    const int nb = bid % NB, split = bid / NB;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int per_warp = (K >> 4) / SK / WK;
    const int kt0 = split * (per_warp * WK) + warp * per_warp;
    const uint32_t* tiles = a.t + nb * a.stride_nb;
    const int col0 = nb * 128;

    if constexpr (!VEC_MUL1) {
        // (prefetching the first k steps to L2 before the wait measured a millisecond slower a token on GB10)
        pdl_wait();
    }

    int lword = 0, loff = 0, w1_idx = 0, w2_idx = 0;
    if constexpr (VEC_MUL1) {
        lane_start<K2>(lane, lword, loff);
        w1_idx = (lword + 1 >= TW) ? (lword + 1 - TW) : (lword + 1);
        w2_idx = (lword + 2 >= TW) ? (lword + 2 - TW) : (lword + 2);
    }

    for (int m0 = 0, pass = 0; m0 < M; m0 += 16, ++pass) {
        const int R = imin(16, M - m0);
        const bool has_hi = R > 8;

        float acc[8][2][4];
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[i][h][c] = 0.f;

        // the walk's rows for the mma, clamped so rows past the pass read inside the buffer (their outputs are dropped)
        const int r0 = m0 + (g < R ? g : R - 1), r1 = has_hi ? (m0 + (g + 8 < R ? g + 8 : R - 1)) : r0;
        const half* x0 = static_cast<const half*>(a.xh) + (size_t)r0 * K;
        const half* x1 = static_cast<const half*>(a.xh) + (size_t)r1 * K;
        const uint32_t* tile = tiles + (size_t)kt0 * a.stride_k;

        if constexpr (VEC_MUL1) {
            constexpr int STEP_U4 = 8 * TW / 4; // 80 for K2=10, 96 for K2=12, 128 for K2=16
            uint32_t* wsh = reinterpret_cast<uint32_t*>(smem_raw) + warp * (8 * TW);
            uint4 nx0 = make_uint4(0u, 0u, 0u, 0u), nx1 = make_uint4(0u, 0u, 0u, 0u), nx2 = make_uint4(0u, 0u, 0u, 0u), nx3 = make_uint4(0u, 0u, 0u, 0u);
            auto load1 = [&](int i) {
                const uint4* s0 = reinterpret_cast<const uint4*>(tile + (size_t)i * a.stride_k);
                nx0 = ld_cs_u4(s0 + lane);
                nx1 = ld_cs_u4(s0 + 32 + lane);
                if constexpr (STEP_U4 == 128) {
                    nx2 = ld_cs_u4(s0 + 64 + lane);
                    nx3 = ld_cs_u4(s0 + 96 + lane);
                } else if constexpr (STEP_U4 == 96) {
                    nx2 = ld_cs_u4(s0 + 64 + lane);
                } else {
                    if (lane < STEP_U4 - 64) nx2 = ld_cs_u4(s0 + 64 + lane);
                }
            };
            if (per_warp > 0) load1(0); // overlaps with rot_in on pass 0 before pdl_wait()
            if (pass == 0) pdl_wait();
#pragma unroll 1
            for (int i = 0; i < per_warp; ++i) {
                uint4* dst = reinterpret_cast<uint4*>(wsh);
                dst[lane] = nx0;
                dst[32 + lane] = nx1;
                if constexpr (STEP_U4 == 128) {
                    dst[64 + lane] = nx2;
                    dst[96 + lane] = nx3;
                } else if constexpr (STEP_U4 == 96) {
                    dst[64 + lane] = nx2;
                } else {
                    if (lane < STEP_U4 - 64) dst[64 + lane] = nx2;
                }
                if (i + 1 < per_warp) load1(i + 1);
                __syncwarp();
                const int k = (kt0 + i) * 16 + 2 * t;
                const uint32_t u[4] = {
                    __ldg(reinterpret_cast<const uint32_t*>(x0 + k)),
                    has_hi ? __ldg(reinterpret_cast<const uint32_t*>(x1 + k)) : 0u,
                    __ldg(reinterpret_cast<const uint32_t*>(x0 + k + 8)),
                    has_hi ? __ldg(reinterpret_cast<const uint32_t*>(x1 + k + 8)) : 0u,
                };
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t* tj = wsh + j * TW;
                    const uint32_t w[3] = {tj[lword], tj[w1_idx], tj[w2_idx]};
                    uint32_t b0[2], b1[2];
                    decode_lane_mul1_hoisted<K2>(w, loff, b0, b1);
                    mma16816(acc[j][0], u, b0);
                    mma16816(acc[j][1], u, b1);
                }
                __syncwarp();
            }
        } else {
            uint32_t cur[PF ? SR : 1], nxt[PF ? SR : 1];
            if constexpr (PF) load_step<K2>(tile, lane, cur);     // the weights do not wait for the previous kernel

            // x's fragments of k step kt: rows g (and g + 8): [0] [2] k 2t.., 2t + 8..; [1] [3] the same of row g + 8
            auto load_x = [&](int kt, uint32_t (&u)[4]) {
                u[0] = __ldg(reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t));
                u[2] = __ldg(reinterpret_cast<const uint32_t*>(x0 + kt * 16 + 2 * t + 8));
                u[1] = __ldg(reinterpret_cast<const uint32_t*>(x1 + kt * 16 + 2 * t));
                u[3] = __ldg(reinterpret_cast<const uint32_t*>(x1 + kt * 16 + 2 * t + 8));
            };
#pragma unroll 1
            for (int i = 0; i < per_warp; ++i) {
                uint32_t u[4];
                load_x(kt0 + i, u);
                if constexpr (PF) {
                    if (i + 1 < per_warp) load_step<K2>(tile + (size_t)(i + 1) * a.stride_k, lane, nxt);
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uint32_t w[LW];
                    if constexpr (PF) step_lane_words<K2>(cur, j, w);
                    else ldg_lane_words<K2>(tile + (size_t)i * a.stride_k + j * TW, lane, w);
                    uint32_t b0[2], b1[2];
                    decode_lane<K2, CB>(w, lane, b0, b1);
                    mma16816(acc[j][0], u, b0);
                    mma16816(acc[j][1], u, b1);
                }
                if constexpr (PF) {
#pragma unroll
                    for (int q = 0; q < SR; ++q) cur[q] = nxt[q];
                }
            }
        }

        if (m0 == 0) pdl_trigger();                  // the next kernel may launch: only the reduction is left
        // the warps' sums, added in warp order, rows 0-7 of the pass and then rows 8-15
        for (int rlo = 0; rlo < R; rlo += 8) {
            const int rn = imin(R - rlo, 8);
            __syncthreads();                         // red is reused by every half and pass
            if (g < RH) {
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int col = i * 16 + h * 8 + 2 * t;
                        *reinterpret_cast<float2*>(red + (warp * RH + g) * 128 + col) =
                            rlo ? make_float2(acc[i][h][2], acc[i][h][3])
                                : make_float2(acc[i][h][0], acc[i][h][1]);
                    }
            }
            __syncthreads();

            if (SK == 1) {
                for (int r = warp; r < rn; r += WK) {
                    float v[4];
                    const float4 u = *reinterpret_cast<const float4*>(red + r * 128 + 4 * lane);
                    v[0] = u.x; v[1] = u.y; v[2] = u.z; v[3] = u.w;
#pragma unroll
                    for (int w = 1; w < WK; ++w) {
                        const float4 q = *reinterpret_cast<const float4*>(red + (w * RH + r) * 128 + 4 * lane);
                        v[0] += q.x; v[1] += q.y; v[2] += q.z; v[3] += q.w;
                    }
                    finish(v, lane, a.svh, a.bias, col0 + 4 * lane);
                    store4(a.y, a.y_dtype, (size_t)(m0 + rlo + r) * y_stride + col0 + 4 * lane, v);
                }
            } else {
                for (int idx = threadIdx.x; idx < rn * 32; idx += WK * 32) {
                    const int r = idx >> 5, c = 4 * (idx & 31);
                    float4 s = *reinterpret_cast<const float4*>(red + r * 128 + c);
#pragma unroll
                    for (int w = 1; w < WK; ++w) {
                        const float4 q = *reinterpret_cast<const float4*>(red + (w * RH + r) * 128 + c);
                        s.x += q.x; s.y += q.y; s.z += q.z; s.w += q.w;
                    }
                    *reinterpret_cast<float4*>(a.z + ((size_t)split * M + m0 + rlo + r) * N + col0 + c) = s;
                }
            }
        }
        if (SK > 1) {
            __threadfence();
            __syncthreads();
            if (threadIdx.x == 0) last = atomicAdd(a.counters + pass * NB + nb, 1) == SK - 1;
            __syncthreads();
            if (last) {
                __threadfence();
                for (int r = warp; r < R; r += WK) {
                    const size_t at = ((size_t)m0 + r) * N + col0 + 4 * lane;
                    float4 s = __ldcg(reinterpret_cast<const float4*>(a.z + at));
                    for (int q = 1; q < SK; ++q) {
                        const float4 u = __ldcg(reinterpret_cast<const float4*>(a.z + (size_t)q * M * N + at));
                        s.x += u.x; s.y += u.y; s.z += u.z; s.w += u.w;
                    }
                    float v[4] = {s.x, s.y, s.z, s.w};
                    finish(v, lane, a.svh, a.bias, col0 + 4 * lane);
                    store4(a.y, a.y_dtype, (size_t)(m0 + r) * y_stride + col0 + 4 * lane, v);
                }
                if (threadIdx.x == 0) a.counters[pass * NB + nb] = 0;   // every program of the block has arrived
            }
        }
        __syncthreads();                             // red is reused in the next pass
    }
}

// 17-128 rows (mid-M): a program decodes each k step's tiles once for P 16-row passes, in linear_body's order and bits.
template <int K2, int CB, int WK, int P>
__device__ __forceinline__ void linear_mpg_body(LinearArgs a) {
    constexpr int TW = tile_words<K2>(), LW = lane_words<K2>();
    constexpr bool PF = K2 <= 12;
    constexpr int SR = 8 * LW;
    extern __shared__ __align__(16) float red[];              // WK * RH * 128 floats
    __shared__ int last;
    const int M = a.m, K = a.k, N = a.n, SK = a.sk, NB = N >> 7;
    const size_t y_stride = a.o_stride > 0 ? (size_t)a.o_stride : (size_t)N;
    const int RH = imin(M, 8);
    const int G = (M + 16 * P - 1) / (16 * P), grp = (int)blockIdx.x % G, nb = (int)blockIdx.x / G, split = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int per_warp = (K >> 4) / SK / WK;
    const int kt0 = split * (per_warp * WK) + warp * per_warp;
    const uint32_t* tiles = a.t + nb * a.stride_nb;
    const int col0 = nb * 128;
    const int mg = grp * 16 * P, pg = grp * P;

    float acc[P][8][2][4];
#pragma unroll
    for (int q = 0; q < P; ++q)
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[q][i][h][c] = 0.f;

    // each pass's rows for the mma, clamped inside the buffer (rows past M are computed and dropped)
    const half* x0[P];
    const half* x1[P];
#pragma unroll
    for (int q = 0; q < P; ++q) {
        const int mq = imin(mg + 16 * q, M - 1), Rq = imin(16, M - mq) < 1 ? 1 : imin(16, M - mq);
        const int r0 = mq + (g < Rq ? g : Rq - 1), r1 = mq + (g + 8 < Rq ? g + 8 : Rq - 1);
        x0[q] = static_cast<const half*>(a.xh) + (size_t)r0 * K;
        x1[q] = static_cast<const half*>(a.xh) + (size_t)r1 * K;
    }
    const uint32_t* tile = tiles + (size_t)kt0 * a.stride_k;
    uint32_t cur[PF ? SR : 1], nxt[PF ? SR : 1];
    if constexpr (PF) load_step<K2>(tile, lane, cur);
#pragma unroll 1
    for (int i = 0; i < per_warp; ++i) {
        const int kt = kt0 + i;
        uint32_t u[P][4];
#pragma unroll
        for (int q = 0; q < P; ++q) {
            u[q][0] = __ldg(reinterpret_cast<const uint32_t*>(x0[q] + kt * 16 + 2 * t));
            u[q][2] = __ldg(reinterpret_cast<const uint32_t*>(x0[q] + kt * 16 + 2 * t + 8));
            u[q][1] = __ldg(reinterpret_cast<const uint32_t*>(x1[q] + kt * 16 + 2 * t));
            u[q][3] = __ldg(reinterpret_cast<const uint32_t*>(x1[q] + kt * 16 + 2 * t + 8));
        }
        if constexpr (PF) {
            if (i + 1 < per_warp) load_step<K2>(tile + (size_t)(i + 1) * a.stride_k, lane, nxt);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t w[LW];
            if constexpr (PF) step_lane_words<K2>(cur, j, w);
            else ldg_lane_words<K2>(tile + (size_t)i * a.stride_k + j * TW, lane, w);
            uint32_t b0[2], b1[2];
            decode_lane<K2, CB>(w, lane, b0, b1);
#pragma unroll
            for (int q = 0; q < P; ++q) {
                mma16816(acc[q][j][0], u[q], b0);
                mma16816(acc[q][j][1], u[q], b1);
            }
        }
        if constexpr (PF) {
#pragma unroll
            for (int q = 0; q < SR; ++q) cur[q] = nxt[q];
        }
    }

#pragma unroll
    for (int q = 0; q < P; ++q) {
        const int m0 = mg + 16 * q, pass = pg + q;
        if (m0 >= M) break;
        const int R = imin(16, M - m0);
        // the warps' sums, added in warp order, rows 0-7 of the pass and then rows 8-15
        for (int rlo = 0; rlo < R; rlo += 8) {
            const int rn = imin(R - rlo, 8);
            __syncthreads();
            if (g < RH) {
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int col = i * 16 + h * 8 + 2 * t;
                        *reinterpret_cast<float2*>(red + (warp * RH + g) * 128 + col) =
                            rlo ? make_float2(acc[q][i][h][2], acc[q][i][h][3])
                                : make_float2(acc[q][i][h][0], acc[q][i][h][1]);
                    }
            }
            __syncthreads();
            if (SK == 1) {
                for (int r = warp; r < rn; r += WK) {
                    float v[4];
                    const float4 s4 = *reinterpret_cast<const float4*>(red + r * 128 + 4 * lane);
                    v[0] = s4.x; v[1] = s4.y; v[2] = s4.z; v[3] = s4.w;
#pragma unroll
                    for (int w = 1; w < WK; ++w) {
                        const float4 o = *reinterpret_cast<const float4*>(red + (w * RH + r) * 128 + 4 * lane);
                        v[0] += o.x; v[1] += o.y; v[2] += o.z; v[3] += o.w;
                    }
                    finish(v, lane, a.svh, a.bias, col0 + 4 * lane);
                    store4(a.y, a.y_dtype, (size_t)(m0 + rlo + r) * y_stride + col0 + 4 * lane, v);
                }
            } else {
                for (int idx = threadIdx.x; idx < rn * 32; idx += WK * 32) {
                    const int r = idx >> 5, c = 4 * (idx & 31);
                    float4 s4 = *reinterpret_cast<const float4*>(red + r * 128 + c);
#pragma unroll
                    for (int w = 1; w < WK; ++w) {
                        const float4 o = *reinterpret_cast<const float4*>(red + (w * RH + r) * 128 + c);
                        s4.x += o.x; s4.y += o.y; s4.z += o.z; s4.w += o.w;
                    }
                    *reinterpret_cast<float4*>(a.z + ((size_t)split * M + m0 + rlo + r) * N + col0 + c) = s4;
                }
            }
        }
        if (SK > 1) {
            __threadfence();
            __syncthreads();
            if (threadIdx.x == 0) last = atomicAdd(a.counters + pass * NB + nb, 1) == SK - 1;
            __syncthreads();
            if (last) {
                __threadfence();
                for (int r = warp; r < R; r += WK) {
                    const size_t at = ((size_t)m0 + r) * N + col0 + 4 * lane;
                    float4 s4 = __ldcg(reinterpret_cast<const float4*>(a.z + at));
                    for (int o = 1; o < SK; ++o) {
                        const float4 v4 = __ldcg(reinterpret_cast<const float4*>(a.z + (size_t)o * M * N + at));
                        s4.x += v4.x; s4.y += v4.y; s4.z += v4.z; s4.w += v4.w;
                    }
                    float v[4] = {s4.x, s4.y, s4.z, s4.w};
                    finish(v, lane, a.svh, a.bias, col0 + 4 * lane);
                    store4(a.y, a.y_dtype, (size_t)(m0 + r) * y_stride + col0 + 4 * lane, v);
                }
                if (threadIdx.x == 0) a.counters[pass * NB + nb] = 0;
            }
        }
    }
}

#include "exl3_linear_wc.cuh"

// One extern "C" kernel per instantiation: the fatbin carries __global__ functions, the host resolves them by name.
#define TF_EXL3_LINEAR(K2, CB, WK)                                                                               \
    extern "C" __global__ void __launch_bounds__((WK) * 32,                                                      \
        ((CB) == 2 && ((K2) == 10 || (K2) == 12 || (K2) == 16)) ? ((WK) == 4 ? 4 : ((WK) == 8 ? 2 : 1)) : 1)                   \
        tf_exl3_linear_##K2##_##CB##_##WK(tf_exl3::LinearArgs a) {                                               \
        tf_exl3::linear_body<K2, CB, WK>(a, blockIdx.x);                                                         \
    }

// Every width the format serves (linear.cu TF_EXL3_ALL plus 4.5-6.5): whole bits, all codebooks; 7.5 is not a width.
#define TF_EXL3_WIDTHS(K2, CB) TF_EXL3_LINEAR(K2, CB, 2) TF_EXL3_LINEAR(K2, CB, 4) TF_EXL3_LINEAR(K2, CB, 8)
#define TF_EXL3_CODEBOOK(CB)                                                                                \
    TF_EXL3_WIDTHS(2, CB) TF_EXL3_WIDTHS(4, CB) TF_EXL3_WIDTHS(6, CB) TF_EXL3_WIDTHS(8, CB)                 \
    TF_EXL3_WIDTHS(10, CB) TF_EXL3_WIDTHS(12, CB) TF_EXL3_WIDTHS(14, CB) TF_EXL3_WIDTHS(16, CB)
TF_EXL3_CODEBOOK(2) // mul1
TF_EXL3_WIDTHS(3, 2) TF_EXL3_WIDTHS(5, 2) TF_EXL3_WIDTHS(7, 2) TF_EXL3_WIDTHS(9, 2)
TF_EXL3_WIDTHS(11, 2) TF_EXL3_WIDTHS(13, 2)
TF_EXL3_CODEBOOK(1) // mcg
TF_EXL3_CODEBOOK(0) // inst3
// The mid-M kernels for the mul1 widths a dense family serves (3 to 6 bits), P = 1 (17-48 rows) and 2 (49-128).
#define TF_EXL3_MPG(K2, WK, P)                                                           \
    extern "C" __global__ void __launch_bounds__((WK) * 32)                              \
        tf_exl3_mpg_##K2##_##WK##_##P(tf_exl3::LinearArgs a) {                           \
        tf_exl3::linear_mpg_body<K2, 2, WK, P>(a);                                       \
    }
#define TF_EXL3_MPG_W(K2) TF_EXL3_MPG(K2, 2, 1) TF_EXL3_MPG(K2, 4, 1) TF_EXL3_MPG(K2, 8, 1) \
    TF_EXL3_MPG(K2, 2, 2) TF_EXL3_MPG(K2, 4, 2) TF_EXL3_MPG(K2, 8, 2)
TF_EXL3_MPG_W(6) TF_EXL3_MPG_W(8) TF_EXL3_MPG_W(10) TF_EXL3_MPG_W(12)
#undef TF_EXL3_MPG_W
#undef TF_EXL3_MPG
// A projection group: up to three layers of one K and warps, one launch; member i takes blocks ends[i - 1]..ends[i].
struct GroupArgs {
    LinearArgs l[3];
    int ends[3];
};
// Member i of a group runs linear_body on its own blocks, exactly as its own launch would.
__device__ __forceinline__ int group_member(const tf_exl3::GroupArgs& g, int b) {
    return b < g.ends[0] ? 0 : b < g.ends[1] ? 1 : 2;
}
extern "C" __global__ void __launch_bounds__(128) tf_exl3_group_8_2_4(tf_exl3::GroupArgs g) {
    const int b = blockIdx.x, i = group_member(g, b);
    tf_exl3::linear_body<8, 2, 4>(g.l[i], b - (i ? g.ends[i - 1] : 0));
}
extern "C" __global__ void __launch_bounds__(256) tf_exl3_group_8_2_8(tf_exl3::GroupArgs g) {
    const int b = blockIdx.x, i = group_member(g, b);
    tf_exl3::linear_body<8, 2, 8>(g.l[i], b - (i ? g.ends[i - 1] : 0));
}
// A visit's projections (Inkling 2: q, gate, r, k, v): up to five layers of one K, each its own input rows and scales.
struct RotGroup5Args {
    const void* x[5];
    const half* suh[5];
    half* xh[5];
    int x_dtype;
    int m, k;
};
template <typename T>
__device__ __forceinline__ T pick5(const T (&p)[5], int i) {
    return i == 0 ? p[0] : i == 1 ? p[1] : i == 2 ? p[2] : i == 3 ? p[3] : p[4];
}
extern "C" __global__ void __launch_bounds__(128) tf_exl3_rot_group5(RotGroup5Args a) {
    const int z = blockIdx.z;
    rot_in_body(pick5(a.x, z), a.x_dtype, pick5(a.suh, z), pick5(a.xh, z), a.k);
}
struct GroupArgs5 {
    LinearArgs l[5];
    int ends[5];
};
// Member i of a five-way group: linear_body on its own blocks, exactly as its own launch would.
template <int K2, int WK>
__device__ __forceinline__ void group5_body(const GroupArgs5& g) {
    const int b = blockIdx.x;
    const int i = b < g.ends[0] ? 0 : b < g.ends[1] ? 1 : b < g.ends[2] ? 2 : b < g.ends[3] ? 3 : 4;
    linear_body<K2, 2, WK>(g.l[i], b - (i ? g.ends[i - 1] : 0));
}
#define TF_EXL3_GROUP5(NAME, K2, WK) \
    extern "C" __global__ void __launch_bounds__((WK) * 32) NAME(tf_exl3::GroupArgs5 g) { group5_body<K2, WK>(g); }
TF_EXL3_GROUP5(tf_exl3_group5_8_2_4, 8, 4)
TF_EXL3_GROUP5(tf_exl3_group5_8_2_8, 8, 8)
TF_EXL3_GROUP5(tf_exl3_group5_10_2_4, 10, 4)
TF_EXL3_GROUP5(tf_exl3_group5_10_2_8, 10, 8)
TF_EXL3_GROUP5(tf_exl3_group5_12_2_4, 12, 4)
TF_EXL3_GROUP5(tf_exl3_group5_12_2_8, 12, 8)
#undef TF_EXL3_GROUP5
#undef TF_EXL3_CODEBOOK
#undef TF_EXL3_WIDTHS
}  // namespace tf_exl3
