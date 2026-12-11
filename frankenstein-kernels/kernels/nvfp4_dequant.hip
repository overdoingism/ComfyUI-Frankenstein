// nvfp4_dequant.hip - NVFP4 權重的反量化（gfx1201），和 comfy-kitchen 的 eager 版（dequantize_nvfp4）逐位元相同
// 本檔由 Claude（AI）撰寫，2026-12-04（MiniMax H3 文字編碼器的 NVFP4 反量化合成一個 kernel）。
// 格式與運算順序照 comfy-kitchen 0.2.41（Apache-2.0）的 backends\eager\quantization.py dequantize_nvfp4 與
// float_utils.py from_blocked（程式是自己寫的）。
//
// 格式：qx 是 [rows, cols/2] 的 uint8，每個 byte 兩個 E2M1；hi_first＝偶數位置的值在高 4 位元。
//   block_scales 是 F8_E4M3，每 16 個值一個，排成 cuBLAS 的 blocked 布局：(rows 補到 128 的倍數, cols/16 補到 4 的倍數)，
//   以 128×4 為一塊，塊內 offset＝(r%32)*16 + ((r%128)/32)*4 + (c%4)；塊的編號＝(r/128)*ncb + c/4（ncb＝欄塊數）。
//   per_tensor_scale 是 f32 的純量（在 GPU 上，kernel 自己讀，不同步）。
// eager 的算法（T＝輸出型別）：lut[n]（T）×total_scale，total_scale＝per_tensor.to(T) × block.to(T)，每個乘法捨入到 T。
//   f16／bf16：兩個 T 的乘積在 f32 裡是精確的，先用 float 算再捨入一次＝torch 的逐元素運算（opmath＝float）。
//   f32：直接 f32 乘法。E2M1 與 E4M3 轉成 T 都是精確的。只有乘法、沒有加法，fp contract 不影響，仍全檔關掉。
// 結構：一個 thread 處理一個 16 值的區塊（讀 8 bytes、1 個 scale，寫 16 個值）；256 threads 一個 workgroup。
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#pragma clang fp contract(off)

template <int OT> struct Out;
template <> struct Out<0> {
    typedef __half T;
    static __device__ __forceinline__ float rnd(float x) { return __half2float(__float2half_rn(x)); }
    static __device__ __forceinline__ T cv(float x) { return __float2half_rn(x); }
};
template <> struct Out<1> {
    typedef __hip_bfloat16 T;
    static __device__ __forceinline__ float rnd(float x) { return __bfloat162float(__float2bfloat16(x)); }
    static __device__ __forceinline__ T cv(float x) { return __float2bfloat16(x); }
};
template <> struct Out<2> {
    typedef float T;
    static __device__ __forceinline__ float rnd(float x) { return x; }
    static __device__ __forceinline__ T cv(float x) { return x; }
};

// E2M1：0, 0.5, 1, 1.5, 2, 3, 4, 6，第 4 位元是符號（8 是 -0）
__device__ __forceinline__ float e2m1(uint32_t n) {
    const float m[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = m[n & 7u];
    return (n & 8u) ? -v : v;
}

// F8_E4M3（fn：沒有無限大，0x7f／0xff 是 NaN），轉 f32 是精確的
__device__ __forceinline__ float e4m3(uint32_t b) {
    const uint32_t s = (b & 0x80u) << 24, e = (b >> 3) & 15u, m = b & 7u;
    if ((b & 0x7fu) == 0x7fu) return __uint_as_float(s | 0x7fc00000u);
    if (e == 0u) {
        const float v = (float)m * 0.001953125f;                    // m × 2^-9
        return s ? -v : v;
    }
    return __uint_as_float(s | ((e + 120u) << 23) | (m << 20));
}

template <int OT, bool HI>
__device__ __forceinline__ void dequant(const uint8_t* __restrict__ qx, const uint8_t* __restrict__ bs,
                                        const float* __restrict__ pts, void* __restrict__ dst,
                                        uint32_t cols16, uint32_t ncb, uint32_t nblk) {
    typedef typename Out<OT>::T T;
    const uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= nblk) return;
    const uint32_t r = g / cols16, c = g - r * cols16;
    const uint32_t so = (((r >> 7) * ncb + (c >> 2)) << 9) + ((r & 31u) << 4) + (((r >> 5) & 3u) << 2) + (c & 3u);
    const float ts = Out<OT>::rnd(Out<OT>::rnd(pts[0]) * e4m3(bs[so]));
    const uint2 q = reinterpret_cast<const uint2*>(qx)[g];       // 8 bytes＝16 個值（列寬 cols16×8 bytes，連續）
    T o[16];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t byte = ((k < 4 ? q.x : q.y) >> ((k & 3) * 8)) & 0xffu;
        const uint32_t a = HI ? (byte >> 4) : (byte & 15u), b = HI ? (byte & 15u) : (byte >> 4);
        o[2 * k] = Out<OT>::cv(e2m1(a) * ts);
        o[2 * k + 1] = Out<OT>::cv(e2m1(b) * ts);
    }
    uint4* d = reinterpret_cast<uint4*>(reinterpret_cast<T*>(dst) + (size_t)g * 16u);
    const uint4* s = reinterpret_cast<const uint4*>(o);
#pragma unroll
    for (int k = 0; k < (int)(16 * sizeof(T) / 16); ++k) d[k] = s[k];
}

#define FRANKEN_KERNEL(O, H, HB)                                                                                  \
    extern "C" __global__ void __launch_bounds__(256) nvfp4_dq_o##O##_h##H(                                       \
        const uint8_t* qx, const uint8_t* bs, const float* pts, void* dst, uint32_t cols16, uint32_t ncb,       \
        uint32_t nblk) {                                                                                          \
        dequant<O, HB>(qx, bs, pts, dst, cols16, ncb, nblk);                                                      \
    }

FRANKEN_KERNEL(0, 1, true)
FRANKEN_KERNEL(1, 1, true)
FRANKEN_KERNEL(2, 1, true)
FRANKEN_KERNEL(0, 0, false)
FRANKEN_KERNEL(1, 0, false)
FRANKEN_KERNEL(2, 0, false)
