// swiglu.hip - SwiGLU（silu(gate) * up）一趟算完（gfx1201），和 PyTorch 的 silu(gate).mul_(up) 逐位元相同
// 本檔由 Claude（AI）撰寫，2026-12-09。
//
// 輸入 x 是 [rows, 2n]（每列 gate 在前 n 個、up 在後 n 個，最後一維連續，列的間距 sx 個元素），輸出 y 是連續的 [rows, n]。
// PyTorch 原本是兩個 kernel：silu 把 gate 讀進來寫一份暫存（捨入成 bf16／f16），mul_ 再把暫存和 up 讀進來寫回暫存。
// 這裡每個元素讀一次 gate、一次 up、寫一次結果，中間值照 PyTorch 的順序捨入：
//   s = x / (1 + exp(-x))（float，同 PyTorch 2.15 的 aten/src/ATen/native/cuda/ActivationSiluKernel.cu），
//   s 捨入成 bf16／f16（c10 的 BFloat16／Half 建構子：ROCm 上就是 __float2bfloat16／__float2half），
//   再 float(s) * float(up) 捨入一次（mul_ 的 opmath 是 float；兩個 bf16／f16 的乘積在 float 裡是精確的）。
// 浮點運算的寫法照 PyTorch 的原始碼，編譯選項也和 PyTorch 的 HIP 部分相同（-O3、預設的 fp contract、不 flush 次正規數），
// 結果要實際比對位元（tests\test_swiglu.py 把 bf16／f16 的 65536 個值全部比過）。
// 結構：一個 thread 處理同一列的 8 個元素（gate、up 各讀 16 bytes，寫 16 bytes）；n 要是 8 的倍數、位址 16 bytes 對齊。
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

template <bool BF> struct T16;
template <> struct T16<true> {
    static __device__ __forceinline__ float f(uint16_t h) { return __bfloat162float(__ushort_as_bfloat16(h)); }
    static __device__ __forceinline__ uint16_t r(float x) { return __bfloat16_as_ushort(__float2bfloat16(x)); }
};
template <> struct T16<false> {
    static __device__ __forceinline__ float f(uint16_t h) { return __half2float(__ushort_as_half(h)); }
    static __device__ __forceinline__ uint16_t r(float x) { return __half_as_ushort(__float2half(x)); }
};

template <bool BF>
__device__ __forceinline__ uint32_t swiglu2(uint32_t g2, uint32_t u2) {
    uint32_t out = 0;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const float x = T16<BF>::f((uint16_t)(g2 >> (16 * h)));
        const float s = x / (1.0f + ::exp(-x));                       // silu（PyTorch 的寫法）
        const float p = T16<BF>::f(T16<BF>::r(s)) * T16<BF>::f((uint16_t)(u2 >> (16 * h)));   // mul_
        out |= (uint32_t)T16<BF>::r(p) << (16 * h);
    }
    return out;
}

template <bool BF>
__device__ __forceinline__ void swiglu(const uint16_t* __restrict__ x, uint16_t* __restrict__ y,
                                       uint64_t sx, uint32_t n, uint32_t nv, uint32_t total) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const uint32_t r = i / nv;
    const uint32_t c = (i - r * nv) * 8;
    const uint16_t* row = x + (uint64_t)r * sx;
    const uint4 g = *(const uint4*)(row + c);
    const uint4 u = *(const uint4*)(row + n + c);
    uint4 o;
    o.x = swiglu2<BF>(g.x, u.x);
    o.y = swiglu2<BF>(g.y, u.y);
    o.z = swiglu2<BF>(g.z, u.z);
    o.w = swiglu2<BF>(g.w, u.w);
    *(uint4*)(y + (uint64_t)r * n + c) = o;
}

// x：輸入的起點；y：輸出；sx：輸入列的間距（元素）；n：每列的輸出元素數（8 的倍數）；nv＝n/8；total＝rows*nv
extern "C" __global__ void __launch_bounds__(256) swiglu_bf16(const uint16_t* x, uint16_t* y, uint64_t sx, uint32_t n,
                                                              uint32_t nv, uint32_t total) {
    swiglu<true>(x, y, sx, n, nv, total);
}
extern "C" __global__ void __launch_bounds__(256) swiglu_f16(const uint16_t* x, uint16_t* y, uint64_t sx, uint32_t n,
                                                             uint32_t nv, uint32_t total) {
    swiglu<false>(x, y, sx, n, nv, total);
}
