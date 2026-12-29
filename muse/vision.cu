#include "vision.cuh"
#include "kernels.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cfloat>
#include <vector>

namespace muse {

namespace {

inline size_t align256(size_t n) { return (n + 255ull) & ~255ull; }

__device__ __forceinline__ float e8m0_to_f32(uint8_t e) {
    if (e == 0) return 5.877471754111438e-39f; // 2^-127
    if (e == 255) return 0.0f;
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

// 1) Dequantize MXFP8 weight[N, K] + E8M0 scale[N, K/32] -> BF16[N, K]
__global__ void k_mxfp8_dequant_bf16(const __nv_fp8_e4m3* __restrict__ W,
                                     const uint8_t* __restrict__ S,
                                     __nv_bfloat16* __restrict__ out,
                                     size_t total, int K) {
    const int KB = K >> 5;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (size_t)gridDim.x * blockDim.x) {
        int row = static_cast<int>(idx / static_cast<size_t>(K));
        int col = static_cast<int>(idx % static_cast<size_t>(K));
        float w = static_cast<float>(W[idx]);
        float s = e8m0_to_f32(__ldg(S + static_cast<size_t>(row) * KB + (col >> 5)));
        out[idx] = __float2bfloat16_rn(w * s);
    }
}

void mxfp8_dequant_to_bf16(const Mxfp8Mat& W, __nv_bfloat16* dst, cudaStream_t st) {
    const size_t total = static_cast<size_t>(W.N) * W.K;
    int blocks = static_cast<int>(std::min<size_t>((total + 255) / 256, 2048));
    k_mxfp8_dequant_bf16<<<blocks, 256, 0, st>>>(W.w, W.scales, dst, total, W.K);
}

void mxfp8_linear(const Mxfp8Mat& W, const __nv_bfloat16* X, __nv_bfloat16* Y,
                  int M, __nv_bfloat16* w_scratch, cudaStream_t st) {
    mxfp8_dequant_to_bf16(W, w_scratch, st);
    bf16_linear_alpha(w_scratch, X, Y, M, W.N, W.K, 1.0f, st);
}

// 2) Add bilinearly-interpolated 2D position embedding (use_ij_pos_encoding=true) + ln_pre,
//    writing directly into window-sorted `out_win[N, 1536]` in one fused pass!
__global__ void k_vis_pos_lnpre_winperm(const __nv_bfloat16* __restrict__ patch_raster, // [N, D]
                                        const __nv_bfloat16* __restrict__ pos_table,    // [1024, D]
                                        const __nv_bfloat16* __restrict__ ln_w,         // [D]
                                        const __nv_bfloat16* __restrict__ ln_b,         // [D]
                                        const int32_t* __restrict__ row_win,            // [N]
                                        const int32_t* __restrict__ col_win,            // [N]
                                        __nv_bfloat16* __restrict__ out_win,            // [N, D]
                                        int N, int D, int gh, int gw, float eps) {
    const int tok = blockIdx.x;
    if (tok >= N) return;
    const int r = __ldg(row_win + tok);
    const int c = __ldg(col_win + tok);
    const int raster_idx = r * gw + c;

    const float h_grid = (static_cast<float>(r) + 0.5f) * (32.0f / static_cast<float>(gh)) - 0.5f;
    const float w_grid = (static_cast<float>(c) + 0.5f) * (32.0f / static_cast<float>(gw)) - 0.5f;
    const int h_floor = static_cast<int>(floorf(h_grid));
    const int w_floor = static_cast<int>(floorf(w_grid));
    const int h_ceil  = h_floor + 1;
    const int w_ceil  = w_floor + 1;
    const float hf = h_grid - static_cast<float>(h_floor);
    const float wf = w_grid - static_cast<float>(w_floor);

    const bool hfv = (h_floor >= 0 && h_floor < 32);
    const bool hcv = (h_ceil  >= 0 && h_ceil  < 32);
    const bool wfv = (w_floor >= 0 && w_floor < 32);
    const bool wcv = (w_ceil  >= 0 && w_ceil  < 32);

    const int hfc = max(0, min(31, h_floor));
    const int hcc = max(0, min(31, h_ceil));
    const int wfc = max(0, min(31, w_floor));
    const int wcc = max(0, min(31, w_ceil));

    const size_t i00 = static_cast<size_t>(hfc * 32 + wfc) * D;
    const size_t i01 = static_cast<size_t>(hfc * 32 + wcc) * D;
    const size_t i10 = static_cast<size_t>(hcc * 32 + wfc) * D;
    const size_t i11 = static_cast<size_t>(hcc * 32 + wcc) * D;

    const float w00 = (hfv && wfv) ? (1.0f - hf) * (1.0f - wf) : 0.0f;
    const float w01 = (hfv && wcv) ? (1.0f - hf) * wf : 0.0f;
    const float w10 = (hcv && wfv) ? hf * (1.0f - wf) : 0.0f;
    const float w11 = (hcv && wcv) ? hf * wf : 0.0f;

    const __nv_bfloat16* x_row = patch_raster + static_cast<size_t>(raster_idx) * D;
    __nv_bfloat16* y_row = out_win + static_cast<size_t>(tok) * D;

    extern __shared__ float smem[]; // [D] + [8]
    float* tmp = smem;
    float* red = smem + D;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float p = w00 * __bfloat162float(__ldg(pos_table + i00 + i))
                + w01 * __bfloat162float(__ldg(pos_table + i01 + i))
                + w10 * __bfloat162float(__ldg(pos_table + i10 + i))
                + w11 * __bfloat162float(__ldg(pos_table + i11 + i));
        float v = __bfloat162float(__ldg(x_row + i)) + p;
        tmp[i] = v;
        sum += v;
    }
    sum = warp_reduce_sum(sum);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
        float s = (threadIdx.x < (blockDim.x >> 5)) ? red[threadIdx.x] : 0.0f;
        s = warp_reduce_sum(s);
        if (threadIdx.x == 0) red[0] = s / static_cast<float>(D);
    }
    __syncthreads();
    const float mean = red[0];

    float var = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float d = tmp[i] - mean;
        var += d * d;
    }
    var = warp_reduce_sum(var);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = var;
    __syncthreads();
    if (threadIdx.x < 32) {
        float s = (threadIdx.x < (blockDim.x >> 5)) ? red[threadIdx.x] : 0.0f;
        s = warp_reduce_sum(s);
        if (threadIdx.x == 0) red[0] = rsqrtf(s / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_std = red[0];

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float n = (tmp[i] - mean) * inv_std;
        float wv = __bfloat162float(__ldg(ln_w + i));
        float bv = __bfloat162float(__ldg(ln_b + i));
        y_row[i] = __float2bfloat16_rn(n * wv + bv);
    }
}

// 3) Standard LayerNorm over [N, D]
__global__ void k_vis_layernorm(const __nv_bfloat16* __restrict__ X,
                                const __nv_bfloat16* __restrict__ W,
                                const __nv_bfloat16* __restrict__ B,
                                __nv_bfloat16* __restrict__ Y,
                                int N, int D, float eps) {
    const int tok = blockIdx.x;
    if (tok >= N) return;
    const __nv_bfloat16* x_row = X + static_cast<size_t>(tok) * D;
    __nv_bfloat16* y_row = Y + static_cast<size_t>(tok) * D;
    __shared__ float red[8];

    float sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) sum += __bfloat162float(__ldg(x_row + i));
    sum = warp_reduce_sum(sum);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
        float s = (threadIdx.x < (blockDim.x >> 5)) ? red[threadIdx.x] : 0.0f;
        s = warp_reduce_sum(s);
        if (threadIdx.x == 0) red[0] = s / static_cast<float>(D);
    }
    __syncthreads();
    const float mean = red[0];

    float var = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float d = __bfloat162float(__ldg(x_row + i)) - mean;
        var += d * d;
    }
    var = warp_reduce_sum(var);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = var;
    __syncthreads();
    if (threadIdx.x < 32) {
        float s = (threadIdx.x < (blockDim.x >> 5)) ? red[threadIdx.x] : 0.0f;
        s = warp_reduce_sum(s);
        if (threadIdx.x == 0) red[0] = rsqrtf(s / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_std = red[0];

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float n = (__bfloat162float(__ldg(x_row + i)) - mean) * inv_std;
        float wv = __bfloat162float(__ldg(W + i));
        float bv = __bfloat162float(__ldg(B + i));
        y_row[i] = __float2bfloat16_rn(n * wv + bv);
    }
}

// 4) Bias-add + NeoX 2D RoPE + transpose [N, 16, 96] -> head-major [16, N, 96]
//    Note: q_in/k_in/v_in are [N, 1536] and q_hm/k_hm/v_hm are SEPARATE head-major [16, N, 96] buffers!
__global__ void k_vis_qkv_bias_rope_to_hm(const __nv_bfloat16* __restrict__ q_in,
                                          const __nv_bfloat16* __restrict__ k_in,
                                          const __nv_bfloat16* __restrict__ v_in,
                                          const __nv_bfloat16* __restrict__ qb,
                                          const __nv_bfloat16* __restrict__ kb,
                                          const __nv_bfloat16* __restrict__ vb,
                                          const int32_t* __restrict__ row_win,
                                          const int32_t* __restrict__ col_win,
                                          __nv_bfloat16* __restrict__ q_hm,
                                          __nv_bfloat16* __restrict__ k_hm,
                                          __nv_bfloat16* __restrict__ v_hm,
                                          int N) {
    const int tok = blockIdx.x;
    const int h   = blockIdx.y; // 0..15
    if (tok >= N) return;
    const int d = threadIdx.x;  // 0..47 (NeoX half = 48)
    const int hd = h * 96;

    const float pos_w = static_cast<float>(__ldg(col_win + tok) + 1);
    const float pos_h = static_cast<float>(__ldg(row_win + tok) + 1);
    const int freq_idx = (d < 24) ? d : (d - 24);
    const float pos = (d < 24) ? pos_w : pos_h;
    const float inv_freq = 1.0f / powf(kVisRopeTheta, static_cast<float>(2 * freq_idx) / 48.0f);
    float sin_v, cos_v;
    __sincosf(pos * inv_freq, &sin_v, &cos_v);

    const size_t src_base = static_cast<size_t>(tok) * 1536 + hd;
    const size_t dst_base = (static_cast<size_t>(h) * N + tok) * 96;

    float q0 = __bfloat162float(__ldg(q_in + src_base + d))      + __bfloat162float(__ldg(qb + hd + d));
    float q1 = __bfloat162float(__ldg(q_in + src_base + d + 48)) + __bfloat162float(__ldg(qb + hd + d + 48));
    q_hm[dst_base + d]      = __float2bfloat16_rn(q0 * cos_v - q1 * sin_v);
    q_hm[dst_base + d + 48] = __float2bfloat16_rn(q1 * cos_v + q0 * sin_v);

    float k0 = __bfloat162float(__ldg(k_in + src_base + d))      + __bfloat162float(__ldg(kb + hd + d));
    float k1 = __bfloat162float(__ldg(k_in + src_base + d + 48)) + __bfloat162float(__ldg(kb + hd + d + 48));
    k_hm[dst_base + d]      = __float2bfloat16_rn(k0 * cos_v - k1 * sin_v);
    k_hm[dst_base + d + 48] = __float2bfloat16_rn(k1 * cos_v + k0 * sin_v);

    v_hm[dst_base + d]      = __float2bfloat16_rn(__bfloat162float(__ldg(v_in + src_base + d))      + __bfloat162float(__ldg(vb + hd + d)));
    v_hm[dst_base + d + 48] = __float2bfloat16_rn(__bfloat162float(__ldg(v_in + src_base + d + 48)) + __bfloat162float(__ldg(vb + hd + d + 48)));
}

struct VisTile {
    int32_t seg_beg;
    int32_t seg_end;
    int32_t q_start;
};

// 5) Tensor Core Bidirectional ViT FlashAttention-2 (BM=64, BN=32, D=96, 2-stage cp.async)
//    Reads head-major Q, K, V [16, N, 96] and writes token-major O [N, 1536] directly (zero scratch, zero hm_to_tm!).
__global__ void __launch_bounds__(128, 2)
k_vis_flash_attn_tc_bf16_hm(const __nv_bfloat16* __restrict__ Q,
                            const __nv_bfloat16* __restrict__ K,
                            const __nv_bfloat16* __restrict__ V,
                            __nv_bfloat16* __restrict__ O,
                            const VisTile* __restrict__ tiles,
                            int N) {
    constexpr int kTile = 32;
    constexpr float kScaleLog2 = 0.10206207261596575f * 1.4426950408889634f;
    const VisTile tl = tiles[blockIdx.x];
    const int head   = blockIdx.y;
    const int wid    = threadIdx.x >> 5;  // 0..3 -> 16 queries/warp = 64 queries/CTA
    const int lane   = threadIdx.x & 31;
    const int gid    = lane >> 2;         // 0..7
    const int tid    = lane & 3;          // 0..3
    const int m_idx  = lane >> 3;         // 0..3
    const int r_in   = lane & 7;          // 0..7

    const int seg_beg = tl.seg_beg;
    const int seg_end = tl.seg_end;
    const int rq0     = tl.q_start + wid * 16 + gid;
    const int rq1     = rq0 + 8;
    const size_t qkv_base = static_cast<size_t>(head) * N * kVisHeadDim;

    uint32_t q_reg[6][4];
    float o[12][4];
    float m0 = -FLT_MAX, l0 = 0.0f;
    float m1 = -FLT_MAX, l1 = 0.0f;
#pragma unroll
    for (int dn = 0; dn < 12; ++dn) {
        o[dn][0] = 0.0f; o[dn][1] = 0.0f; o[dn][2] = 0.0f; o[dn][3] = 0.0f;
    }

    const __nv_bfloat16* qp0 = (rq0 < seg_end) ? (Q + qkv_base + static_cast<size_t>(rq0) * kVisHeadDim) : nullptr;
    const __nv_bfloat16* qp1 = (rq1 < seg_end) ? (Q + qkv_base + static_cast<size_t>(rq1) * kVisHeadDim) : nullptr;
#pragma unroll
    for (int ks = 0; ks < 6; ++ks) {
        const int db = ks * 16;
        q_reg[ks][0] = qp0 ? *reinterpret_cast<const uint32_t*>(qp0 + db + tid * 2)     : 0u;
        q_reg[ks][1] = qp1 ? *reinterpret_cast<const uint32_t*>(qp1 + db + tid * 2)     : 0u;
        q_reg[ks][2] = qp0 ? *reinterpret_cast<const uint32_t*>(qp0 + db + tid * 2 + 8) : 0u;
        q_reg[ks][3] = qp1 ? *reinterpret_cast<const uint32_t*>(qp1 + db + tid * 2 + 8) : 0u;
    }

    __shared__ __nv_bfloat16 sm_k[2][kTile][104];
    __shared__ __nv_bfloat16 sm_v[2][kTile][104];
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    auto issue_load = [&](int stage, int k0) {
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            const int idx = s * 128 + threadIdx.x;
            const int r   = idx / 12;
            const int c4  = idx - r * 12;
            const int pk  = k0 + r;
            if (pk < seg_end) {
                const size_t off = qkv_base + static_cast<size_t>(pk) * kVisHeadDim + c4 * 8;
                cp_async_cg_16(&sm_k[stage][r][c4 * 8], K + off);
                cp_async_cg_16(&sm_v[stage][r][c4 * 8], V + off);
            } else {
                *reinterpret_cast<uint4*>(&sm_k[stage][r][c4 * 8]) = z4;
                *reinterpret_cast<uint4*>(&sm_v[stage][r][c4 * 8]) = z4;
            }
        }
        cp_async_commit();
    };

    const int n_steps = (seg_end - seg_beg + kTile - 1) >> 5;
    if (n_steps > 0) issue_load(0, seg_beg);

#pragma unroll 1
    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const int k0  = seg_beg + step * kTile;
        if (step + 1 < n_steps) {
            issue_load(nxt, k0 + kTile);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        float s[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s[nt][0] = 0.0f; s[nt][1] = 0.0f; s[nt][2] = 0.0f; s[nt][3] = 0.0f;
        }
#pragma unroll
        for (int ks = 0; ks < 6; ++ks) {
            const int kc = ks * 16 + ((m_idx & 1) * 8);
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                const int kr = np * 16 + ((m_idx >> 1) * 8) + r_in;
                uint32_t kb[4];
                ldmatrix_x4(kb, &sm_k[cur][kr][kc]);
                mma_bf16_m16n8k16(s[np * 2 + 0], q_reg[ks], kb[0], kb[1]);
                mma_bf16_m16n8k16(s[np * 2 + 1], q_reg[ks], kb[2], kb[3]);
            }
        }

        float tm0 = -FLT_MAX, tm1 = -FLT_MAX;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int pk0 = k0 + nt * 8 + tid * 2;
            const int pk1 = pk0 + 1;
            const bool v0 = (pk0 < seg_end);
            const bool v1 = (pk1 < seg_end);
            s[nt][0] = v0 ? (s[nt][0] * kScaleLog2) : -FLT_MAX;
            s[nt][1] = v1 ? (s[nt][1] * kScaleLog2) : -FLT_MAX;
            s[nt][2] = v0 ? (s[nt][2] * kScaleLog2) : -FLT_MAX;
            s[nt][3] = v1 ? (s[nt][3] * kScaleLog2) : -FLT_MAX;
            tm0 = fmaxf(tm0, fmaxf(s[nt][0], s[nt][1]));
            tm1 = fmaxf(tm1, fmaxf(s[nt][2], s[nt][3]));
        }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 2));

        const float nm0 = fmaxf(m0, tm0);
        const float nm1 = fmaxf(m1, tm1);
        if (m0 != -FLT_MAX && nm0 > m0) {
            const float al0 = ptx_exp2(m0 - nm0);
            l0 *= al0;
#pragma unroll
            for (int dn = 0; dn < 12; ++dn) { o[dn][0] *= al0; o[dn][1] *= al0; }
        }
        if (m1 != -FLT_MAX && nm1 > m1) {
            const float al1 = ptx_exp2(m1 - nm1);
            l1 *= al1;
#pragma unroll
            for (int dn = 0; dn < 12; ++dn) { o[dn][2] *= al1; o[dn][3] *= al1; }
        }

        float tl0 = 0.0f, tl1 = 0.0f;
        uint32_t p_a[2][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float p0 = (s[nt][0] == -FLT_MAX) ? 0.0f : ptx_exp2(s[nt][0] - nm0);
            float p1 = (s[nt][1] == -FLT_MAX) ? 0.0f : ptx_exp2(s[nt][1] - nm0);
            float p2 = (s[nt][2] == -FLT_MAX) ? 0.0f : ptx_exp2(s[nt][2] - nm1);
            float p3 = (s[nt][3] == -FLT_MAX) ? 0.0f : ptx_exp2(s[nt][3] - nm1);
            tl0 += p0 + p1;
            tl1 += p2 + p3;
            __nv_bfloat162 b01 = __floats2bfloat162_rn(p0, p1);
            __nv_bfloat162 b23 = __floats2bfloat162_rn(p2, p3);
            const int ks = nt >> 1;
            const int hi = (nt & 1) * 2;
            p_a[ks][hi + 0] = *reinterpret_cast<const uint32_t*>(&b01);
            p_a[ks][hi + 1] = *reinterpret_cast<const uint32_t*>(&b23);
        }
        tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 1);
        tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 2);
        tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 1);
        tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 2);
        l0 += tl0;
        l1 += tl1;
        m0 = nm0;
        m1 = nm1;

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int vr = ks * 16 + ((m_idx & 1) * 8) + r_in;
#pragma unroll
            for (int dp = 0; dp < 6; ++dp) {
                const int vc = dp * 16 + ((m_idx >> 1) * 8);
                uint32_t vb[4];
                ldmatrix_x4_trans(vb, &sm_v[cur][vr][vc]);
                mma_bf16_m16n8k16(o[dp * 2 + 0], p_a[ks], vb[0], vb[1]);
                mma_bf16_m16n8k16(o[dp * 2 + 1], p_a[ks], vb[2], vb[3]);
            }
        }
        __syncthreads();
    }

    if (rq0 < seg_end) {
        const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        __nv_bfloat16* dp0 = O + static_cast<size_t>(rq0) * kVisHidden + head * kVisHeadDim;
#pragma unroll
        for (int dn = 0; dn < 12; ++dn) {
            __nv_bfloat162 r0 = __floats2bfloat162_rn(o[dn][0] * inv0, o[dn][1] * inv0);
            *reinterpret_cast<uint32_t*>(dp0 + dn * 8 + tid * 2) = *reinterpret_cast<const uint32_t*>(&r0);
        }
    }
    if (rq1 < seg_end) {
        const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        __nv_bfloat16* dp1 = O + static_cast<size_t>(rq1) * kVisHidden + head * kVisHeadDim;
#pragma unroll
        for (int dn = 0; dn < 12; ++dn) {
            __nv_bfloat162 r1 = __floats2bfloat162_rn(o[dn][2] * inv1, o[dn][3] * inv1);
            *reinterpret_cast<uint32_t*>(dp1 + dn * 8 + tid * 2) = *reinterpret_cast<const uint32_t*>(&r1);
        }
    }
}

std::vector<VisTile> build_vis_tiles(const std::vector<int>& seg_offs) {
    std::vector<VisTile> tiles;
    for (size_t si = 0; si + 1 < seg_offs.size(); ++si) {
        const int sb = seg_offs[si];
        const int se = seg_offs[si + 1];
        for (int qs = sb; qs < se; qs += 64) {
            tiles.push_back(VisTile{sb, se, qs});
        }
    }
    return tiles;
}

// 7) Residual add with bias: x[i] += y[i] + bias[col]
__global__ void k_vis_add_bias_residual(__nv_bfloat16* __restrict__ x,
                                        const __nv_bfloat16* __restrict__ y,
                                        const __nv_bfloat16* __restrict__ bias,
                                        size_t total, int D) {
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (size_t)gridDim.x * blockDim.x) {
        int col = static_cast<int>(idx % static_cast<size_t>(D));
        float v = __bfloat162float(x[idx]) + __bfloat162float(__ldg(y + idx)) + __bfloat162float(__ldg(bias + col));
        x[idx] = __float2bfloat16_rn(v);
    }
}

// 8) Exact GeLU-erf with optional bias
__global__ void k_vis_bias_gelu_erf(__nv_bfloat16* __restrict__ x,
                                    const __nv_bfloat16* __restrict__ bias,
                                    size_t total, int D) {
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (size_t)gridDim.x * blockDim.x) {
        int col = static_cast<int>(idx % static_cast<size_t>(D));
        float v = __bfloat162float(x[idx]);
        if (bias) v += __bfloat162float(__ldg(bias + col));
        x[idx] = __float2bfloat16_rn(0.5f * v * (1.0f + erff(v * 0.7071067811865475f)));
    }
}

// 9) Pixel shuffle 2x2 channel-outer + unpermute window -> raster:
//    out[o, c*4 + s] = in_win[inv_perm[raster_idx(o, s)], c] for c=0..1535, s=0..3
__global__ void k_vis_pixel_shuffle_channel_outer(const __nv_bfloat16* __restrict__ in_win, // [N, 1536]
                                                  const int32_t* __restrict__ inv_perm,     // [N]
                                                  __nv_bfloat16* __restrict__ out,          // [M, 6144]
                                                  int gh, int gw) {
    const int mw = gw >> 1;
    const int mh = gh >> 1;
    const int M  = mh * mw;
    const size_t total = static_cast<size_t>(M) * 6144;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (size_t)gridDim.x * blockDim.x) {
        const int o = static_cast<int>(idx / 6144);
        const int col = static_cast<int>(idx % 6144);
        const int c = col >> 2;
        const int s = col & 3;
        const int r2 = o / mw;
        const int c2 = o % mw;
        const int r  = (r2 << 1) + (s >> 1);
        const int cc = (c2 << 1) + (s & 1);
        const int src_win_tok = __ldg(inv_perm + r * gw + cc);
        out[idx] = __ldg(in_win + static_cast<size_t>(src_win_tok) * 1536 + c);
    }
}

void build_window_layout(int gh, int gw,
                         std::vector<int32_t>& inv_perm,
                         std::vector<int32_t>& row_win,
                         std::vector<int32_t>& col_win,
                         std::vector<int>& win_offs) {
    const int N = gh * gw;
    const int nw_h = (gh + kVisWindowSize - 1) / kVisWindowSize;
    const int nw_w = (gw + kVisWindowSize - 1) / kVisWindowSize;
    inv_perm.resize(N);
    row_win.resize(N);
    col_win.resize(N);
    win_offs.clear();
    win_offs.push_back(0);
    int cur = 0;
    for (int wr = 0; wr < nw_h; ++wr) {
        int r0 = wr * kVisWindowSize;
        int r1 = std::min(gh, r0 + kVisWindowSize);
        for (int wc = 0; wc < nw_w; ++wc) {
            int c0 = wc * kVisWindowSize;
            int c1 = std::min(gw, c0 + kVisWindowSize);
            for (int r = r0; r < r1; ++r) {
                for (int c = c0; c < c1; ++c) {
                    inv_perm[r * gw + c] = cur;
                    row_win[cur] = r;
                    col_win[cur] = c;
                    ++cur;
                }
            }
            win_offs.push_back(cur);
        }
    }
}

} // namespace

void MuseVisionEncoder::release_workspace() {
    if (cublas_) { cublasDestroy(cublas_); cublas_ = nullptr; }
    cudaFree(x_hidden_);   x_hidden_   = nullptr;
    cudaFree(x_norm_);     x_norm_     = nullptr;
    cudaFree(q_buf_);      q_buf_      = nullptr;
    cudaFree(k_buf_);      k_buf_      = nullptr;
    cudaFree(v_buf_);      v_buf_      = nullptr;
    cudaFree(attn_out_);   attn_out_   = nullptr;
    cudaFree(w_scratch_);  w_scratch_  = nullptr;
    cudaFree(mlp_mid_);    mlp_mid_    = nullptr;
    cudaFree(d_win_tiles_); d_win_tiles_ = nullptr; cudaFree(d_full_tiles_); d_full_tiles_ = nullptr;
    cudaFree(d_inv_perm_); d_inv_perm_ = nullptr;
    cudaFree(d_row_win_);  d_row_win_  = nullptr;
    cudaFree(d_col_win_);  d_col_win_  = nullptr;
    ws_bytes_ = 0;
}

MuseVisionEncoder::~MuseVisionEncoder() {
    end_batch(nullptr);
    release_workspace();
}

bool MuseVisionEncoder::alloc_workspace(std::string& err) {
    if (x_hidden_) return true;
    CUBLAS_CHECK(cublasCreate(&cublas_));
    CUBLAS_CHECK(cublasSetMathMode(cublas_, CUBLAS_DEFAULT_MATH));

    auto alloc_buf = [&](size_t bytes) -> void* {
        void* p = nullptr;
        size_t ab = align256(bytes);
        if (cudaMalloc(&p, ab) != cudaSuccess) return nullptr;
        ws_bytes_ += ab;
        return p;
    };

    x_hidden_  = static_cast<__nv_bfloat16*>(alloc_buf(static_cast<size_t>(kMaxPatches) * kVisHidden * 2));
    x_norm_    = static_cast<__nv_bfloat16*>(alloc_buf(static_cast<size_t>(kMaxPatches) * kVisHidden * 2));
    q_buf_     = static_cast<__nv_bfloat16*>(alloc_buf(static_cast<size_t>(kMaxPatches) * kVisHidden * 2));
    k_buf_     = static_cast<__nv_bfloat16*>(alloc_buf(static_cast<size_t>(kMaxPatches) * kVisHidden * 2));
    v_buf_     = static_cast<__nv_bfloat16*>(alloc_buf(static_cast<size_t>(kMaxPatches) * kVisHidden * 2));
    attn_out_  = static_cast<__nv_bfloat16*>(alloc_buf(static_cast<size_t>(kMaxPatches) * kVisHidden * 2));
    w_scratch_ = static_cast<__nv_bfloat16*>(alloc_buf(static_cast<size_t>(kVisInter) * kVisHidden * 2));
    mlp_mid_   = static_cast<__nv_bfloat16*>(alloc_buf(static_cast<size_t>(4096) * kVisInter * 2));
    d_win_tiles_  = alloc_buf(static_cast<size_t>(kMaxVisTiles) * sizeof(VisTile));
    d_full_tiles_ = alloc_buf(static_cast<size_t>(kMaxVisTiles) * sizeof(VisTile));
    d_inv_perm_ = static_cast<int32_t*>(alloc_buf(static_cast<size_t>(kMaxPatches) * sizeof(int32_t)));
    d_row_win_  = static_cast<int32_t*>(alloc_buf(static_cast<size_t>(kMaxPatches) * sizeof(int32_t)));
    d_col_win_  = static_cast<int32_t*>(alloc_buf(static_cast<size_t>(kMaxPatches) * sizeof(int32_t)));

    if (!x_hidden_ || !x_norm_ || !q_buf_ || !k_buf_ || !v_buf_ || !attn_out_ ||
        !w_scratch_ || !mlp_mid_ || !d_win_tiles_ || !d_full_tiles_ || !d_inv_perm_ || !d_row_win_ || !d_col_win_) {
        release_workspace();
        err = "Failed to allocate MuseVisionEncoder GPU workspace";
        return false;
    }
    return true;
}

bool MuseVisionEncoder::init(const MuseVisionWeights& weights, std::string& err) {
    if (!weights.loaded) {
        ready_ = false;
        return true;
    }
    w_ = &weights;
    if (!alloc_workspace(err)) return false;
    ready_ = true;
    fprintf(stderr, "[MuseVision] Initialized ViT-G/14 workspace: %.2f MiB (zero per-image malloc)\n",
            static_cast<double>(ws_bytes_) / (1024.0 * 1024.0));
    return true;
}

bool MuseVisionEncoder::init_ondemand(const std::string& model_dir, std::string& err) {
    pico::SafetensorsRepo repo;
    if (!repo.open(model_dir, err)) return false;
    if (!repo.find("model.vision_tower.patch_embedder.patch_embedding.weight")) {
        on_demand_ = false;
        fprintf(stderr, "[MuseVision] No vision_tower tensors found in %s (text-only mode)\n",
                model_dir.c_str());
        return true;
    }
    model_dir_ = model_dir;
    on_demand_ = true;
    ready_     = false;
    fprintf(stderr, "[MuseVision] On-Demand ViT-G/14 enabled: 0.00 MiB idle VRAM (swapped/streamed per image)\n");
    return true;
}

bool MuseVisionEncoder::begin_batch(cudaStream_t st, std::string& err) {
    if (!on_demand_ || batch_active_) return true;
    if (!alloc_workspace(err)) return false;
    size_t fb = 0, tb = 0;
    cudaMemGetInfo(&fb, &tb);
    if (fb >= (1750ull << 20)) {
        sess_full_w_ = std::make_unique<MuseWeights>();
        if (!sess_full_w_->load_vision(model_dir_, err)) {
            end_batch(st);
            return false;
        }
        w_ = &sess_full_w_->vis;
        sess_streaming_ = false;
    } else {
        sess_repo_ = std::make_unique<pico::SafetensorsRepo>();
        if (!sess_repo_->open(model_dir_, err)) { end_batch(st); return false; }
        sess_shared_w_ = std::make_unique<MuseWeights>();
        if (!sess_shared_w_->load_vision_shared(*sess_repo_, err)) { end_batch(st); return false; }
        sess_layer_arena_bytes_ = 40ull << 20;
        if (cudaMalloc(&sess_layer_arena_, sess_layer_arena_bytes_) != cudaSuccess) {
            sess_layer_arena_ = nullptr;
            end_batch(st);
            err = "Failed to allocate 40 MiB streaming vision layer arena";
            return false;
        }
        sess_layer_w_ = std::make_unique<MuseWeights>();
        sess_layer_w_->set_arena(sess_layer_arena_, sess_layer_arena_bytes_);
        w_ = &sess_shared_w_->vis;
        sess_streaming_ = true;
    }
    batch_active_ = true;
    return true;
}

void MuseVisionEncoder::end_batch(cudaStream_t st) {
    if (!on_demand_) return;
    if (st) cudaStreamSynchronize(st);
    sess_full_w_.reset();
    sess_layer_w_.reset();
    sess_shared_w_.reset();
    sess_repo_.reset();
    if (sess_layer_arena_) { cudaFree(sess_layer_arena_); sess_layer_arena_ = nullptr; }
    sess_layer_arena_bytes_ = 0;
    w_ = nullptr;
    batch_active_ = false;
    sess_streaming_ = false;
    release_workspace();
}

bool MuseVisionEncoder::encode_image(const MuseProcessedImage& img,
                                     __nv_bfloat16* d_out,
                                     cudaStream_t st) {
    if (!d_out) return false;
    bool local_batch = false;
    std::string berr;
    if (on_demand_) {
        if (!batch_active_) {
            if (!begin_batch(st, berr)) {
                fprintf(stderr, "[MuseVision] On-demand begin_batch failed: %s\n", berr.c_str());
                return false;
            }
            local_batch = true;
        }
    }
    struct LocalBatchGuard {
        MuseVisionEncoder* enc; bool active; cudaStream_t st;
        ~LocalBatchGuard() { if (active) enc->end_batch(st); }
    } bg{this, local_batch, st};
    if (!w_ || (!ready_ && !on_demand_)) return false;
    const int gh = img.grid_h;
    const int gw = img.grid_w;
    const int N  = img.num_patches();
    const int M  = img.num_merged_tokens();
    if (img.grid_t != 1 || gh < 2 || gw < 2 || (gh & 1) || (gw & 1) ||
        N <= 0 || N > kMaxPatches ||
        img.patches_bf16.size() != static_cast<size_t>(N) * kVisPatchDim) {
        fprintf(stderr, "[MuseVision] Invalid processed image grid=(%d,%d,%d)\n", img.grid_t, gh, gw);
        return false;
    }

    auto t0 = std::chrono::steady_clock::now();

    std::vector<int32_t> h_inv_perm, h_row_win, h_col_win;
    std::vector<int> win_offs;
    build_window_layout(gh, gw, h_inv_perm, h_row_win, h_col_win, win_offs);
    std::vector<int> full_offs = {0, N};

    auto h_win_tiles  = build_vis_tiles(win_offs);
    auto h_full_tiles = build_vis_tiles(full_offs);
    if ((int)h_win_tiles.size() > kMaxVisTiles || (int)h_full_tiles.size() > kMaxVisTiles) {
        fprintf(stderr, "[MuseVision] Tile count exceeds kMaxVisTiles\n");
        return false;
    }
    CUDA_CHECK(cudaMemcpyAsync(d_win_tiles_,  h_win_tiles.data(),  h_win_tiles.size() * sizeof(VisTile), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_full_tiles_, h_full_tiles.data(), h_full_tiles.size() * sizeof(VisTile), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_inv_perm_, h_inv_perm.data(), static_cast<size_t>(N) * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_row_win_,  h_row_win.data(),  static_cast<size_t>(N) * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_col_win_,  h_col_win.data(),  static_cast<size_t>(N) * sizeof(int32_t), cudaMemcpyHostToDevice, st));

    // Upload raw patches into q_buf_ temporarily (48 MiB >= 36.75 MiB), run patch_emb -> x_norm_
    CUDA_CHECK(cudaMemcpyAsync(q_buf_, img.patches_bf16.data(),
                               static_cast<size_t>(N) * kVisPatchDim * sizeof(uint16_t),
                               cudaMemcpyHostToDevice, st));
    bf16_linear_alpha(w_->patch_emb, q_buf_, x_norm_, N, kVisHidden, kVisPatchDim, 1.0f, st);

    // Add ij bilinear pos_emb + ln_pre + reorder into window order -> x_hidden_[N, 1536]
    const size_t ln_smem = (kVisHidden + 8) * sizeof(float);
    k_vis_pos_lnpre_winperm<<<N, 256, ln_smem, st>>>(
        x_norm_, w_->pos_emb, w_->ln_pre_w, w_->ln_pre_b,
        d_row_win_, d_col_win_, x_hidden_, N, kVisHidden, gh, gw, kVisEps);

    // 50 ViT Layers (every 4th + last is full attention; rest 32x32 window attention)
    for (int l = 0; l < kVisLayers; ++l) {
        if (sess_streaming_) {
            CUDA_CHECK(cudaStreamSynchronize(st));
            sess_layer_w_->reset_arena();
            if (!sess_layer_w_->load_vision_layer(*sess_repo_, l, berr)) {
                fprintf(stderr, "[MuseVision] Streaming layer %d load failed: %s\n", l, berr.c_str());
                return false;
            }
        }
        const auto& lw = sess_streaming_ ? sess_layer_w_->vis.layers[l] : w_->layers[l];
        k_vis_layernorm<<<N, 256, 0, st>>>(x_hidden_, lw.norm1_w, lw.norm1_b, x_norm_, N, kVisHidden, kVisEps);

        // Q, K, V projections stored temporarily in attn_out_, q_buf_... wait: need 3 separate [N, 1536] inputs
        // Use x_norm_ as input; write raw Q/K/V into attn_out_, k_buf_, v_buf_, then transpose+RoPE?
        // Careful: k_vis_qkv_bias_rope_to_hm needs non-aliasing output!
        // Phase A: raw Q -> k_buf_, K -> v_buf_, V -> attn_out_ (x_norm_ preserved). Wait: then q_buf_ is free for q_hm!
        // Even simpler: compute Q->attn_out_, K->q_buf_, wait k/v overwrite! No:
        // Do Q -> q_buf_? Wait q_hm/k_hm/v_hm need 3 buffers while reading raw Q,K,V = 6 buffers?
        // Memory trick: dequant+RoPE in-place or use mlp_mid_ (70 MiB >= 48 MiB!) as temp raw_Q or raw_V!
        // YES! mlp_mid_ is 70 MiB and completely free during Attention!
        // mlp_mid_ is 70 MiB >= 2 * 48 MiB, or hold V in mlp_mid_ + 48 MiB! Wait: mlp_mid_ is 4096*8960*2 = 73.4 MB!
        // Even safer: Q -> attn_out_, K -> mlp_mid_, V -> x_norm_ (after Q and K finish reading x_norm_? Wait: N<=16384 -> 16384*1536*2 = 48 MiB!)
        // Wait: if N <= 12288, 2 * N * 1536 * 2 <= 72 MiB; even better: x_norm_ is NOT needed after V projection!
        mxfp8_linear(lw.q_proj, x_norm_, attn_out_, N, w_scratch_, st);
        mxfp8_linear(lw.k_proj, x_norm_, mlp_mid_,  N, w_scratch_, st);
        mxfp8_linear(lw.v_proj, x_norm_, q_buf_,    N, w_scratch_, st);
        // Copy V from q_buf_ -> x_norm_? No, pass q_buf_ directly into x_norm_? Better: mxfp8_linear writes x_norm_ ONLY if dst != src!
        // Wait: q_buf_ has V, so copy q_buf_ -> x_norm_ (1 kernel) OR do V into x_norm_ directly? No, mxfp8_linear reads x_norm_!
        CUDA_CHECK(cudaMemcpyAsync(x_norm_, q_buf_, static_cast<size_t>(N) * kVisHidden * 2, cudaMemcpyDeviceToDevice, st));

        k_vis_qkv_bias_rope_to_hm<<<dim3(N, kVisHeads), 48, 0, st>>>(
            attn_out_, mlp_mid_, x_norm_,
            lw.q_bias, lw.k_bias, lw.v_bias,
            d_row_win_, d_col_win_,
            q_buf_, k_buf_, v_buf_, N);

        const bool is_full = is_vis_full_layer(l);
        const int n_tiles = is_full ? (int)h_full_tiles.size() : (int)h_win_tiles.size();
        const auto* d_tiles = static_cast<const VisTile*>(is_full ? d_full_tiles_ : d_win_tiles_);
        k_vis_flash_attn_tc_bf16_hm<<<dim3(n_tiles, kVisHeads), 128, 0, st>>>(
            q_buf_, k_buf_, v_buf_, attn_out_, d_tiles, N);

        const size_t total_hid = static_cast<size_t>(N) * kVisHidden;
        int blocks_h = static_cast<int>(std::min<size_t>((total_hid + 255) / 256, 2048));

        mxfp8_linear(lw.proj, attn_out_, x_norm_, N, w_scratch_, st);
        k_vis_add_bias_residual<<<blocks_h, 256, 0, st>>>(x_hidden_, x_norm_, lw.proj_bias, total_hid, kVisHidden);

        // MLP: norm2 -> fc1 (NVFP4 chunk<=4096) -> GeLU-erf -> fc2 (MXFP8) -> residual
        k_vis_layernorm<<<N, 256, 0, st>>>(x_hidden_, lw.norm2_w, lw.norm2_b, x_norm_, N, kVisHidden, kVisEps);
        nvfp4_dequant_to_bf16(lw.fc1, w_scratch_, st);
        // Split dequantized fc2 load vs fc1: do fc1 in chunks <= 4096 rows
        for (int r0 = 0; r0 < N; r0 += 4096) {
            int mr = std::min(4096, N - r0);
            bf16_linear_alpha(w_scratch_,
                              x_norm_ + static_cast<size_t>(r0) * kVisHidden,
                              mlp_mid_, mr, kVisInter, kVisHidden, lw.fc1.scale2, st);
            const size_t total_inter = static_cast<size_t>(mr) * kVisInter;
            int blocks_i = static_cast<int>(std::min<size_t>((total_inter + 255) / 256, 2048));
            k_vis_bias_gelu_erf<<<blocks_i, 256, 0, st>>>(mlp_mid_, lw.fc1_bias, total_inter, kVisInter);
            // Put chunk's partial fc1 output into attn_out_ chunk? First we must dequant fc2 OR dequant fc2 once outside!
            // Hold on: w_scratch_ holds fc1 right now; writing fc2 into w_scratch_ inside chunk loop works OR save chunk output!
            // Even cleaner: run all fc1 chunks? Wait mlp_mid_ only holds 4096 rows!
            // So store attn_out_[r0..] via mxfp8_dequant into q_buf_ (48 MiB >= 26.25 MiB!) so w_scratch_ isn't overwritten!
            if (r0 == 0) mxfp8_dequant_to_bf16(lw.fc2, q_buf_, st);
            bf16_linear_alpha(q_buf_, mlp_mid_,
                              attn_out_ + static_cast<size_t>(r0) * kVisHidden,
                              mr, kVisHidden, kVisInter, 1.0f, st);
        }
        k_vis_add_bias_residual<<<blocks_h, 256, 0, st>>>(x_hidden_, attn_out_, lw.fc2_bias, total_hid, kVisHidden);
    }

    // Post-LayerNorm
    k_vis_layernorm<<<N, 256, 0, st>>>(x_hidden_, w_->ln_post_w, w_->ln_post_b, x_norm_, N, kVisHidden, kVisEps);

    // Pixel Shuffle [N, 1536] -> [M, 6144] (written into q_buf_, max 4096*6144*2 = 48 MiB == sizeof(q_buf_))
    {
        const size_t total_shuf = static_cast<size_t>(M) * kVisOutHidden;
        int blocks = static_cast<int>(std::min<size_t>((total_shuf + 255) / 256, 2048));
        k_vis_pixel_shuffle_channel_outer<<<blocks, 256, 0, st>>>(x_norm_, d_inv_perm_, q_buf_, gh, gw);
    }

    // Adapter: fc1 [6144->4096] -> GeLU-erf -> fc2 [4096->4096] -> projection [4096->6656]
    bf16_linear_alpha(w_->adapter_fc1, q_buf_, k_buf_, M, kVisProjHidden, kVisOutHidden, 1.0f, st);
    {
        const size_t total_p = static_cast<size_t>(M) * kVisProjHidden;
        int blocks = static_cast<int>(std::min<size_t>((total_p + 255) / 256, 2048));
        k_vis_bias_gelu_erf<<<blocks, 256, 0, st>>>(k_buf_, nullptr, total_p, kVisProjHidden);
    }
    bf16_linear_alpha(w_->adapter_fc2, k_buf_, v_buf_, M, kVisProjHidden, kVisProjHidden, 1.0f, st);
    bf16_linear_alpha(w_->projection,  v_buf_, d_out,  M, kHidden,        kVisProjHidden, 1.0f, st);

    // perception_emb_norm: weightless RMSNorm(6656, eps=1e-5)
    rmsnorm_bf16(d_out, nullptr, d_out, M, kHidden, kRmsEps, st);

    if (const char* dbg = std::getenv("PICO_VISION_TIMING")) {
        if (std::atoi(dbg) != 0) {
            CUDA_CHECK(cudaStreamSynchronize(st));
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            fprintf(stderr, "[MuseVision] encode (%dx%d patches=%d -> %d tokens) in %.1f ms\n",
                    gh, gw, N, M, ms);
        }
    }
    return true;
}

bool vision_self_test() {
    fprintf(stderr, "=== MuseVision Standalone Kernel Parity Self-Test ===\n");
    cudaStream_t st = nullptr;
    CUDA_CHECK(cudaStreamCreate(&st));
    cublasHandle_t cublas = nullptr;
    CUBLAS_CHECK(cublasCreate(&cublas));

    auto max_diff = [](const std::vector<float>& a, const std::vector<__nv_bfloat16>& b) {
        float md = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) md = std::max(md, std::fabs(a[i] - __bfloat162float(b[i])));
        return md;
    };

    // Test 1: MXFP8 dequantization vs CPU E4M3 + E8M0
    {
        const int N = 32, K = 64;
        std::vector<uint8_t> hw(N * K), hs(N * (K / 32));
        std::vector<float> ref(N * K);
        for (int r = 0; r < N; ++r) {
            for (int kb = 0; kb < K / 32; ++kb) {
                uint8_t e = static_cast<uint8_t>(120 + ((r + kb) % 10));
                hs[r * (K / 32) + kb] = e;
                float sc = ldexpf(1.0f, static_cast<int>(e) - 127);
                for (int c = 0; c < 32; ++c) {
                    uint8_t fp8 = static_cast<uint8_t>((((r * 17 + c * 3) % 120) + 1) | ((r & 1) ? 0x80 : 0));
                    if ((fp8 & 0x7F) == 0x7F) fp8 = 0x38;
                    hw[r * K + kb * 32 + c] = fp8;
                    __nv_fp8_e4m3 f8;
                    std::memcpy(&f8, &fp8, 1);
                    ref[r * K + kb * 32 + c] = static_cast<float>(f8) * sc;
                }
            }
        }
        Mxfp8Mat mat;
        mat.N = N; mat.K = K;
        CUDA_CHECK(cudaMalloc(&mat.w, hw.size()));
        CUDA_CHECK(cudaMalloc(&mat.scales, hs.size()));
        CUDA_CHECK(cudaMemcpy(mat.w, hw.data(), hw.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(mat.scales, hs.data(), hs.size(), cudaMemcpyHostToDevice));
        __nv_bfloat16* d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_out, N * K * 2));
        mxfp8_dequant_to_bf16(mat, d_out, st);
        std::vector<__nv_bfloat16> h_out(N * K);
        CUDA_CHECK(cudaMemcpyAsync(h_out.data(), d_out, N * K * 2, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        float err = max_diff(ref, h_out);
        fprintf(stderr, "  [1] MXFP8 dequant max_err = %.6f\n", err);
        cudaFree(mat.w); cudaFree(mat.scales); cudaFree(d_out);
        if (err > 1e-2f) return false;
    }

    // Test 2: ij bilinear pos_emb + LayerNorm + win_perm
    {
        const int gh = 40, gw = 44, N = gh * gw, D = 1536;
        std::vector<int32_t> h_inv, h_row, h_col;
        std::vector<int> win_offs;
        build_window_layout(gh, gw, h_inv, h_row, h_col, win_offs);
        if (win_offs.back() != N || win_offs.size() != 5) {
            fprintf(stderr, "FAIL: unexpected window count %zu\n", win_offs.size() - 1);
            return false;
        }
        std::vector<__nv_bfloat16> h_patch(N * D), h_pos(1024 * D), h_w(D), h_b(D);
        for (int i = 0; i < N * D; ++i) h_patch[i] = __float2bfloat16_rn(sinf(i * 0.013f));
        for (int i = 0; i < 1024 * D; ++i) h_pos[i] = __float2bfloat16_rn(cosf(i * 0.017f) * 0.25f);
        for (int i = 0; i < D; ++i) { h_w[i] = __float2bfloat16_rn(1.0f + 0.001f * (i % 13)); h_b[i] = __float2bfloat16_rn(-0.05f); }

        __nv_bfloat16 *d_p, *d_pos, *d_w, *d_b, *d_out;
        int32_t *d_r, *d_c;
        CUDA_CHECK(cudaMalloc(&d_p, N * D * 2));
        CUDA_CHECK(cudaMalloc(&d_pos, 1024 * D * 2));
        CUDA_CHECK(cudaMalloc(&d_w, D * 2));
        CUDA_CHECK(cudaMalloc(&d_b, D * 2));
        CUDA_CHECK(cudaMalloc(&d_out, N * D * 2));
        CUDA_CHECK(cudaMalloc(&d_r, N * 4));
        CUDA_CHECK(cudaMalloc(&d_c, N * 4));
        CUDA_CHECK(cudaMemcpy(d_p, h_patch.data(), N * D * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), 1024 * D * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), D * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), D * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_r, h_row.data(), N * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_c, h_col.data(), N * 4, cudaMemcpyHostToDevice));

        k_vis_pos_lnpre_winperm<<<N, 256, (D + 8) * sizeof(float), st>>>(
            d_p, d_pos, d_w, d_b, d_r, d_c, d_out, N, D, gh, gw, kVisEps);
        std::vector<__nv_bfloat16> h_out(N * D);
        CUDA_CHECK(cudaMemcpyAsync(h_out.data(), d_out, N * D * 2, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));

        // Check tok 0 (corner r=0,c=0) and tok 500
        double max_e = 0.0;
        for (int tok : {0, 127, 500, N - 1}) {
            int r = h_row[tok], c = h_col[tok];
            float hg = (r + 0.5f) * (32.0f / gh) - 0.5f;
            float wg = (c + 0.5f) * (32.0f / gw) - 0.5f;
            int hf = (int)floorf(hg), wf = (int)floorf(wg);
            int hc = hf + 1, wc = wf + 1;
            float hfr = hg - hf, wfr = wg - wf;
            float w00 = (hf >= 0 && hf < 32 && wf >= 0 && wf < 32) ? (1 - hfr) * (1 - wfr) : 0.f;
            float w01 = (hf >= 0 && hf < 32 && wc >= 0 && wc < 32) ? (1 - hfr) * wfr : 0.f;
            float w10 = (hc >= 0 && hc < 32 && wf >= 0 && wf < 32) ? hfr * (1 - wfr) : 0.f;
            float w11 = (hc >= 0 && hc < 32 && wc >= 0 && wc < 32) ? hfr * wfr : 0.f;
            int hfc = std::clamp(hf, 0, 31), hcc = std::clamp(hc, 0, 31);
            int wfc = std::clamp(wf, 0, 31), wcc = std::clamp(wc, 0, 31);
            std::vector<double> tmp(D);
            double mean = 0.0;
            int rast = r * gw + c;
            for (int i = 0; i < D; ++i) {
                double p = w00 * __bfloat162float(h_pos[(hfc * 32 + wfc) * D + i])
                         + w01 * __bfloat162float(h_pos[(hfc * 32 + wcc) * D + i])
                         + w10 * __bfloat162float(h_pos[(hcc * 32 + wfc) * D + i])
                         + w11 * __bfloat162float(h_pos[(hcc * 32 + wcc) * D + i]);
                tmp[i] = __bfloat162float(h_patch[rast * D + i]) + p;
                mean += tmp[i];
            }
            mean /= D;
            double var = 0.0;
            for (int i = 0; i < D; ++i) var += (tmp[i] - mean) * (tmp[i] - mean);
            double inv = 1.0 / std::sqrt(var / D + kVisEps);
            for (int i = 0; i < D; ++i) {
                double ref = (tmp[i] - mean) * inv * __bfloat162float(h_w[i]) + __bfloat162float(h_b[i]);
                max_e = std::max(max_e, std::fabs(ref - __bfloat162float(h_out[tok * D + i])));
            }
        }
        fprintf(stderr, "  [2] Bilinear ij pos_emb + ln_pre + winperm max_err = %.6f\n", max_e);
        cudaFree(d_p); cudaFree(d_pos); cudaFree(d_w); cudaFree(d_b);
        cudaFree(d_out); cudaFree(d_r); cudaFree(d_c);
        if (max_e > 1.5e-2) return false;
    }

    // Test 3: NeoX 2D RoPE + Segmented Attention + HM->TM
    {
        const int N = 48;
        std::vector<int32_t> h_row(N), h_col(N);
        for (int i = 0; i < N; ++i) { h_row[i] = i / 8; h_col[i] = i % 8; }
        std::vector<__nv_bfloat16> h_q(N * 1536), h_k(N * 1536), h_v(N * 1536);
        std::vector<__nv_bfloat16> h_qb(1536), h_kb(1536), h_vb(1536);
        for (int i = 0; i < N * 1536; ++i) {
            h_q[i] = __float2bfloat16_rn(sinf(i * 0.01f) * 0.5f);
            h_k[i] = __float2bfloat16_rn(cosf(i * 0.02f) * 0.5f);
            h_v[i] = __float2bfloat16_rn(sinf(i * 0.03f) * 0.5f);
        }
        for (int i = 0; i < 1536; ++i) {
            h_qb[i] = __float2bfloat16_rn(0.01f);
            h_kb[i] = __float2bfloat16_rn(-0.01f);
            h_vb[i] = __float2bfloat16_rn(0.02f);
        }
        __nv_bfloat16 *d_qi, *d_ki, *d_vi, *d_qb, *d_kb, *d_vb, *d_qh, *d_kh, *d_vh, *d_oh, *d_out;
        int32_t *d_r, *d_c;
        void* d_sp;
        CUDA_CHECK(cudaMalloc(&d_qi, N * 1536 * 2));
        CUDA_CHECK(cudaMalloc(&d_ki, N * 1536 * 2));
        CUDA_CHECK(cudaMalloc(&d_vi, N * 1536 * 2));
        CUDA_CHECK(cudaMalloc(&d_qb, 1536 * 2));
        CUDA_CHECK(cudaMalloc(&d_kb, 1536 * 2));
        CUDA_CHECK(cudaMalloc(&d_vb, 1536 * 2));
        CUDA_CHECK(cudaMalloc(&d_qh, N * 1536 * 2));
        CUDA_CHECK(cudaMalloc(&d_kh, N * 1536 * 2));
        CUDA_CHECK(cudaMalloc(&d_vh, N * 1536 * 2));
        CUDA_CHECK(cudaMalloc(&d_oh, N * 1536 * 2));
        CUDA_CHECK(cudaMalloc(&d_out, N * 1536 * 2));
        CUDA_CHECK(cudaMalloc(&d_r, N * 4));
        CUDA_CHECK(cudaMalloc(&d_c, N * 4));
        CUDA_CHECK(cudaMalloc(&d_sp, 4ull << 20));
        CUDA_CHECK(cudaMemcpy(d_qi, h_q.data(), N * 1536 * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ki, h_k.data(), N * 1536 * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vi, h_v.data(), N * 1536 * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_qb, h_qb.data(), 1536 * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kb, h_kb.data(), 1536 * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vb, h_vb.data(), 1536 * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_r, h_row.data(), N * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_c, h_col.data(), N * 4, cudaMemcpyHostToDevice));

        k_vis_qkv_bias_rope_to_hm<<<dim3(N, kVisHeads), 48, 0, st>>>(
            d_qi, d_ki, d_vi, d_qb, d_kb, d_vb, d_r, d_c, d_qh, d_kh, d_vh, N);
        std::vector<int> segs = {0, 24, 48};
        auto ht = build_vis_tiles(segs);
        VisTile* d_t = nullptr;
        CUDA_CHECK(cudaMalloc(&d_t, ht.size() * sizeof(VisTile)));
        CUDA_CHECK(cudaMemcpyAsync(d_t, ht.data(), ht.size() * sizeof(VisTile), cudaMemcpyHostToDevice, st));
        k_vis_flash_attn_tc_bf16_hm<<<dim3((int)ht.size(), kVisHeads), 128, 0, st>>>(d_qh, d_kh, d_vh, d_out, d_t, N);
        cudaFree(d_t);
        std::vector<__nv_bfloat16> h_out(N * 1536);
        CUDA_CHECK(cudaMemcpyAsync(h_out.data(), d_out, N * 1536 * 2, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));

        // CPU FP64 check on tok 0 & tok 30 (seg 0=[0..24), seg 1=[24..48))
        auto rope_vec = [&](const std::vector<__nv_bfloat16>& src,
                            const std::vector<__nv_bfloat16>& b, int tok, int h) {
            std::vector<double> out(96);
            double pw = h_col[tok] + 1, ph = h_row[tok] + 1;
            for (int d = 0; d < 48; ++d) {
                double inv = 1.0 / std::pow(10000.0, (2.0 * (d < 24 ? d : d - 24)) / 48.0);
                double ang = (d < 24 ? pw : ph) * inv;
                double cv = std::cos(ang), sv = std::sin(ang);
                double x0 = __bfloat162float(src[tok * 1536 + h * 96 + d]) + __bfloat162float(b[h * 96 + d]);
                double x1 = __bfloat162float(src[tok * 1536 + h * 96 + d + 48]) + __bfloat162float(b[h * 96 + d + 48]);
                out[d]      = x0 * cv - x1 * sv;
                out[d + 48] = x1 * cv + x0 * sv;
            }
            return out;
        };
        double max_e = 0.0;
        const double sc = 1.0 / std::sqrt(96.0);
        for (int tok : {0, 30}) {
            int s0 = (tok < 24) ? 0 : 24, s1 = (tok < 24) ? 24 : 48;
            for (int h = 0; h < 16; ++h) {
                auto qv = rope_vec(h_q, h_qb, tok, h);
                std::vector<double> scores(s1 - s0);
                double mx = -1e30;
                for (int j = s0; j < s1; ++j) {
                    auto kv = rope_vec(h_k, h_kb, j, h);
                    double dot = 0.0;
                    for (int d = 0; d < 96; ++d) dot += qv[d] * kv[d];
                    scores[j - s0] = dot * sc;
                    mx = std::max(mx, scores[j - s0]);
                }
                double sm = 0.0;
                for (double& x : scores) { x = std::exp(x - mx); sm += x; }
                for (int d = 0; d < 96; ++d) {
                    double acc = 0.0;
                    for (int j = s0; j < s1; ++j) {
                        double vv = __bfloat162float(h_v[j * 1536 + h * 96 + d]) + __bfloat162float(h_vb[h * 96 + d]);
                        acc += (scores[j - s0] / sm) * vv;
                    }
                    max_e = std::max(max_e, std::fabs(acc - __bfloat162float(h_out[tok * 1536 + h * 96 + d])));
                }
            }
        }
        fprintf(stderr, "  [3] NeoX 2D RoPE + Segmented Attn max_err = %.6f\n", max_e);
        cudaFree(d_qi); cudaFree(d_ki); cudaFree(d_vi); cudaFree(d_qb); cudaFree(d_kb); cudaFree(d_vb);
        cudaFree(d_qh); cudaFree(d_kh); cudaFree(d_vh); cudaFree(d_oh); cudaFree(d_out);
        cudaFree(d_r); cudaFree(d_c); cudaFree(d_sp);
        if (max_e > 1e-2) return false;
    }

    // Test 4: Pixel shuffle 2x2 channel-outer + GeLU-erf
    {
        const int gh = 4, gw = 6, N = 24, M = 6;
        std::vector<int32_t> h_inv, h_r, h_c;
        std::vector<int> win_offs;
        build_window_layout(gh, gw, h_inv, h_r, h_c, win_offs);
        std::vector<__nv_bfloat16> h_in(N * 1536);
        for (int w = 0; w < N; ++w)
            for (int c = 0; c < 1536; ++c)
                h_in[w * 1536 + c] = __float2bfloat16_rn((float)((w * 17 + c) % 100) * 0.01f);

        __nv_bfloat16 *d_in, *d_out;
        int32_t* d_inv;
        CUDA_CHECK(cudaMalloc(&d_in, N * 1536 * 2));
        CUDA_CHECK(cudaMalloc(&d_out, M * 6144 * 2));
        CUDA_CHECK(cudaMalloc(&d_inv, N * 4));
        CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), N * 1536 * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_inv, h_inv.data(), N * 4, cudaMemcpyHostToDevice));
        k_vis_pixel_shuffle_channel_outer<<<256, 256, 0, st>>>(d_in, d_inv, d_out, gh, gw);
        k_vis_bias_gelu_erf<<<256, 256, 0, st>>>(d_out, nullptr, M * 6144, 6144);
        std::vector<__nv_bfloat16> h_out(M * 6144);
        CUDA_CHECK(cudaMemcpyAsync(h_out.data(), d_out, M * 6144 * 2, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));

        double max_e = 0.0;
        for (int r2 = 0; r2 < 2; ++r2) {
            for (int c2 = 0; c2 < 3; ++c2) {
                int o = r2 * 3 + c2;
                for (int s = 0; s < 4; ++s) {
                    int r = r2 * 2 + (s >> 1), c = c2 * 2 + (s & 1);
                    int w = h_inv[r * gw + c];
                    for (int ch : {0, 7, 1535}) {
                        double v = __bfloat162float(h_in[w * 1536 + ch]);
                        double ref = 0.5 * v * (1.0 + std::erf(v * 0.7071067811865475));
                        max_e = std::max(max_e, std::fabs(ref - __bfloat162float(h_out[o * 6144 + ch * 4 + s])));
                    }
                }
            }
        }
        fprintf(stderr, "  [4] Pixel Shuffle channel-outer + GeLU-erf max_err = %.6f\n", max_e);
        cudaFree(d_in); cudaFree(d_out); cudaFree(d_inv);
        if (max_e > 1e-2) return false;
    }

    cublasDestroy(cublas);
    cudaStreamDestroy(st);
    fprintf(stderr, "=== ALL MUSE VISION SELF-TESTS PASSED ===\n");
    return true;
}

} // namespace muse
