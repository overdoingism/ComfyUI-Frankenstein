// adaln.hip - adaLN 的 RMSNorm＋調變（scale、shift）與閘門殘差（gate），一列一個 workgroup（gfx1201）
// 本檔由 Claude（AI）撰寫，2026-12-09。
//
// 對象：MiniMax H3 的 DiT 區塊（ComfyUI 的 comfy\ldm\minimax\model.py）每層原本是
//   h = norm1(x)；h[a:b].mul_(1 + scale[row].to(bf16)).add_(shift[row].to(bf16))   （每個 segment）
//   x[a:b].addcmul_(attn_out[a:b], gate[row].to(bf16))；h = norm2(x)；…；x[a:b].addcmul_(mlp_out[a:b], gate2[row].to(bf16))
//   norm 是 PyTorch 的 _fused_rms_norm（另寫一份 h），調變向量（f32）每個 segment 轉型一次，mul_、add_、addcmul_ 各一趟。
// 這裡三個 kernel：
//   adaln_nm_bf16  ：h ＝ 調變(norm(x))                       讀 x、寫 h
//   adaln_gnm_bf16 ：x ＝ x ＋ o × gate；h ＝ 調變(norm(x))      讀 x、o，寫 x、h（x 原地）
//   adaln_g_bf16   ：x ＝ x ＋ o × gate                         讀 x、o，寫 x（x 原地）
// 逐位元（和 PyTorch 2.15 ROCm 版的運算相同）：
//   - RMSNorm 照 aten\src\ATen\native\cuda\layer_norm_kernel.cu（BSD-3-Clause）的 vectorized_layer_norm_kernel（rms_norm）：
//     ROCm 上 256 個執行緒（32 × 8 個 wave），執行緒 t 依序處理第 t、t+256、… 個 4 元素的向量，平方和 s ＋＝ v²
//     （bf16 的平方在 f32 裡是精確的，合不合成 fma 都一樣）；wave 內 shuffle down 16,8,4,2,1；wave 之間照它的樹
//     ((w0＋w4)＋(w2＋w6))＋((w1＋w5)＋(w3＋w7))；var＝s／N（正確捨入的除法）；rstd＝v_rsq_f32(var＋eps)
//     （rsqrtf；輸入小於 FLT_MIN 時先放大，照 LLVM 的展開）；y＝bf16(w × (rstd × x))。
//   - 調變照 PyTorch 的逐元素運算：sc＝bf16(scale)、m＝bf16(1 ＋ sc)、t＝bf16(y × m)、h＝bf16(f32(t ＋ bf16(shift)))。
//   - 閘門：x＝bf16(f32(x ＋ o × bf16(gate)))（兩個 bf16 的乘積在 f32 裡是精確的）。
//   - f32 → bf16 都是最近偶數捨入（同 c10::BFloat16）。全檔關掉 fp contract。
// 限制（其他情況由 Python 端走原本的路徑）：x、o、h 是 bf16、連續、每列 N 個元素，N 是 4 的倍數且 ≤ 8192；
//   norm 的 weight 是 bf16；調變向量是 f32／f16／bf16、各自連續且對齊；一次最多 8 個 segment（列的範圍連續）。
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#pragma clang fp contract(off)

#define AD_MAXSEG 8
#define AD_MAXV 8                       // 每個執行緒最多幾個 4 元素的向量（N ≤ 256 × 4 × 8）

struct AdalnArgs {
    const uint16_t* x; const uint16_t* o; const uint16_t* w;
    uint16_t* xo; uint16_t* h;
    long long row0;                     // 這次處理的第一列（x 的列號）
    long long seg_end[AD_MAXSEG];       // 各 segment 的結束列（不含），遞增
    const void* shift[AD_MAXSEG]; const void* scale[AD_MAXSEG]; const void* gate[AD_MAXSEG];
    int nseg, vcode, N; float eps;      // vcode：調變向量的型別 0＝f32、1＝f16、2＝bf16
};

__device__ __forceinline__ float bf(uint32_t b16) { return __uint_as_float(b16 << 16); }
__device__ __forceinline__ uint32_t to_bf(float x) {           // 最近偶數；NaN 保持 NaN
    const uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (u >> 16) | 0x40u;
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}
__device__ __forceinline__ float rbf(float x) { return bf(to_bf(x)); }

// 調變向量的第 d..d+3 個元素（轉成 bf16 的值）
__device__ __forceinline__ void ld_vec4(const void* p, int code, int d, float* v) {
    if (code == 0) {
        const float4 f = *(const float4*)((const float*)p + d);
        v[0] = rbf(f.x); v[1] = rbf(f.y); v[2] = rbf(f.z); v[3] = rbf(f.w);
    } else {
        const uint2 u = *(const uint2*)((const uint16_t*)p + d);
        const uint32_t e[4] = {u.x & 0xffffu, u.x >> 16, u.y & 0xffffu, u.y >> 16};
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = code == 2 ? bf(e[i]) : rbf(__half2float(__ushort_as_half((unsigned short)e[i])));
    }
}

__device__ __forceinline__ float rsq_llvm(float a) {
    const bool small = a < 0x1p-126f;
    const float r = __builtin_amdgcn_rsqf(small ? a * 0x1p24f : a);
    return small ? r * 0x1p12f : r;
}

// 一列 N 個元素的 rstd（同 PyTorch 的 compute_stats<rms_norm>）；xv 是本執行緒持有的向量（全部展開，留在暫存器）
__device__ __forceinline__ float row_rstd(const uint2 (&xv)[AD_MAXV], int nv, int N, float eps, float* ws) {
    const int t = threadIdx.x, lane = t & 31, wv = t >> 5;
    float s = 0.0f;
    #pragma unroll
    for (int k = 0; k < AD_MAXV; ++k) {
        if (k < nv) {
            const float a = bf(xv[k].x & 0xffffu), b = bf(xv[k].x >> 16), c = bf(xv[k].y & 0xffffu), d = bf(xv[k].y >> 16);
            s = s + a * a; s = s + b * b; s = s + c * c; s = s + d * d;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) s = s + __shfl_down(s, off, 32);
    if (lane == 0) ws[wv] = s;
    __syncthreads();
    if (t == 0) {
        const float tot = ((ws[0] + ws[4]) + (ws[2] + ws[6])) + ((ws[1] + ws[5]) + (ws[3] + ws[7]));
        ws[8] = rsq_llvm(tot / (float)N + eps);
    }
    __syncthreads();
    return ws[8];
}

__device__ __forceinline__ int find_seg(const AdalnArgs& A, long long r) {
    int s = 0;
    while (s < A.nseg - 1 && r >= A.seg_end[s]) ++s;
    return s;
}

__device__ __forceinline__ uint32_t pack2(float a, float b) { return to_bf(a) | (to_bf(b) << 16); }

// MODE 0：norm＋調變；1：閘門＋norm＋調變；2：閘門
// 讀取全部在歸約之前發出（x、o、gate、norm 的 weight、1＋scale、shift），歸約的同步期間讀取還在進行。
template <int MODE>
__device__ __forceinline__ void body(const AdalnArgs& A) {
    __shared__ float ws[9];
    const long long r = A.row0 + blockIdx.x;
    const int seg = find_seg(A, r);
    const int t = threadIdx.x, NV = A.N >> 2;
    const int nv = t < NV ? (NV - 1 - t) / 256 + 1 : 0;
    const uint2* xr = (const uint2*)(A.x + r * A.N);
    uint2 xv[AD_MAXV];
    #pragma unroll
    for (int k = 0; k < AD_MAXV; ++k) if (k < nv) xv[k] = xr[t + 256 * k];
    // 歸約之前先讀 weight 與調變向量（1＋scale、shift 先算成 bf16）
    const uint2* wr = (const uint2*)A.w;
    uint2 wv[AD_MAXV], mv[AD_MAXV], sv[AD_MAXV];
    if (MODE != 2) {
    #pragma unroll
    for (int k = 0; k < AD_MAXV; ++k) {
        if (k < nv) {
            const int d = 4 * (t + 256 * k);
            float sc[4], sh[4];
            ld_vec4(A.scale[seg], A.vcode, d, sc);
            ld_vec4(A.shift[seg], A.vcode, d, sh);
            wv[k] = wr[t + 256 * k];
            mv[k] = make_uint2(pack2(1.0f + sc[0], 1.0f + sc[1]), pack2(1.0f + sc[2], 1.0f + sc[3]));
            sv[k] = make_uint2(pack2(sh[0], sh[1]), pack2(sh[2], sh[3]));
        }
    }
    }
    if (MODE != 0) {                                         // x ＝ bf16(x ＋ o × bf16(gate))
        const uint2* orow = (const uint2*)(A.o + r * A.N);
        uint2 ov[AD_MAXV];
        float g[AD_MAXV][4];
        #pragma unroll
        for (int k = 0; k < AD_MAXV; ++k) {
            if (k < nv) {
                ov[k] = orow[t + 256 * k];
                ld_vec4(A.gate[seg], A.vcode, 4 * (t + 256 * k), g[k]);
            }
        }
        uint2* xw = (uint2*)(A.xo + r * A.N);
        #pragma unroll
        for (int k = 0; k < AD_MAXV; ++k) {
            if (k < nv) {
                xv[k] = make_uint2(pack2(bf(xv[k].x & 0xffffu) + bf(ov[k].x & 0xffffu) * g[k][0],
                                         bf(xv[k].x >> 16) + bf(ov[k].x >> 16) * g[k][1]),
                                   pack2(bf(xv[k].y & 0xffffu) + bf(ov[k].y & 0xffffu) * g[k][2],
                                         bf(xv[k].y >> 16) + bf(ov[k].y >> 16) * g[k][3]));
                xw[t + 256 * k] = xv[k];
            }
        }
    }
    if (MODE == 2) return;
    const float rstd = row_rstd(xv, nv, A.N, A.eps, ws);
    uint2* hr = (uint2*)(A.h + r * A.N);
    #pragma unroll
    for (int k = 0; k < AD_MAXV; ++k) {
        if (k < nv) {
            const uint32_t xw4[4] = {xv[k].x & 0xffffu, xv[k].x >> 16, xv[k].y & 0xffffu, xv[k].y >> 16};
            const uint32_t ww4[4] = {wv[k].x & 0xffffu, wv[k].x >> 16, wv[k].y & 0xffffu, wv[k].y >> 16};
            const uint32_t mm4[4] = {mv[k].x & 0xffffu, mv[k].x >> 16, mv[k].y & 0xffffu, mv[k].y >> 16};
            const uint32_t ss4[4] = {sv[k].x & 0xffffu, sv[k].x >> 16, sv[k].y & 0xffffu, sv[k].y >> 16};
            uint32_t o4[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float y = rbf(bf(ww4[i]) * (rstd * bf(xw4[i])));  // RMSNorm 的輸出（bf16）
                const float tm = rbf(y * bf(mm4[i]));                    // × (1 ＋ scale)
                o4[i] = to_bf(tm + bf(ss4[i]));                          // ＋ shift
            }
            hr[t + 256 * k] = make_uint2(o4[0] | (o4[1] << 16), o4[2] | (o4[3] << 16));
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void adaln_nm_bf16(AdalnArgs A) { body<0>(A); }
extern "C" __global__ __launch_bounds__(256) void adaln_gnm_bf16(AdalnArgs A) { body<1>(A); }
extern "C" __global__ __launch_bounds__(256) void adaln_g_bf16(AdalnArgs A) { body<2>(A); }
