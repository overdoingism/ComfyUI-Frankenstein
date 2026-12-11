// gguf_dequant.hip - GGUF 量化權重的反量化（gfx1201），和 ComfyUI-GGUF 的 torch 版本（dequant.py）逐位元相同
// 本檔由 Claude（AI）撰寫，2026-12-02。區塊格式依 GGUF／ggml 的定義（ggml，MIT）；運算順序照 ComfyUI-GGUF（Apache-2.0）的
// dequant.py，以求逐位元相同（程式是自己寫的）。
//
// ComfyUI-GGUF 的算法：d、dmin、m 是 f16，.to(dequant_dtype) 在 dequant_dtype 為 None 時不變；每個運算都是 torch 的
// 逐元素運算（先轉 float 算、再捨入回運算型別），最後 dequantize_tensor 才 .to(目標 dtype)。所以：
//   CT＝計算型別（每一步捨入到它）、OT＝輸出型別（最後一次轉型）；0＝f16、1＝bf16、2＝f32。
//   f32 的 24 位尾數 ≥ 2×11＋2，float 算完再捨入到 f16／bf16 和直接在 f16／bf16 算結果相同（不會有雙重捨入的差）。
// HIP 預設 -ffp-contract=fast：d*q - dm、d*q + m 會被合成 fma（少一次捨入），這裡全檔關掉。
//
// 結構：每種格式一個特性結構（BS＝每區塊的值數、TS＝每區塊的位元組數、decode8＝從區塊解出第 e0 起連續 8 個值）。
// 一個 workgroup（256 threads）處理 2048 個值（BS＝32 時 64 個區塊、BS＝256 時 8 個區塊）：先把這些區塊以 4 bytes 一次
// 搬進 LDS（呼叫端保證來源 4-byte 對齊；每組的位元組數都是 4 的倍數），每個 thread 解同一區塊裡連續 8 個值、一次寫出。
#include "gguf_blocks.h"

// ---------------------------------------------------------------- 共用的 kernel
template <int OT>
__device__ __forceinline__ void store8(void* dst, size_t idx, const float* v) {
    typedef typename Out<OT>::T T;
    T o[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = Out<OT>::cv(v[k]);
    T* d = reinterpret_cast<T*>(dst) + idx;
    if (sizeof(T) == 2) {
        *reinterpret_cast<uint4*>(d) = *reinterpret_cast<const uint4*>(o);
    } else {
        reinterpret_cast<uint4*>(d)[0] = reinterpret_cast<const uint4*>(o)[0];
        reinterpret_cast<uint4*>(d)[1] = reinterpret_cast<const uint4*>(o)[1];
    }
}

template <class F, int CT, int OT>
__device__ __forceinline__ void dequant(const uint8_t* __restrict__ src, void* __restrict__ dst, uint32_t nblk) {
    constexpr uint32_t NB = 2048u / F::BS, TPB = F::BS / 8u;          // 每個 workgroup 的區塊數、每個區塊的 thread 數
    static_assert((NB * F::TS) % 4u == 0, "group size must be a multiple of 4 bytes");
    __shared__ __attribute__((aligned(16))) uint8_t lds[NB * F::TS];
    const uint32_t b0 = blockIdx.x * NB;
    const uint32_t nb = min(NB, nblk - b0);
    const uint32_t bytes = nb * F::TS, nw = bytes >> 2;
    const uint32_t* s4 = reinterpret_cast<const uint32_t*>(src + (size_t)b0 * F::TS);
    uint32_t* l4 = reinterpret_cast<uint32_t*>(lds);
    for (uint32_t i = threadIdx.x; i < nw; i += blockDim.x) l4[i] = s4[i];
    for (uint32_t i = (nw << 2) + threadIdx.x; i < bytes; i += blockDim.x) lds[i] = src[(size_t)b0 * F::TS + i];
    __syncthreads();
    const uint32_t blk = threadIdx.x / TPB, e0 = (threadIdx.x % TPB) * 8u;
    if (blk >= nb) return;
    float v[8];
    F::template decode8<CT>(lds + blk * F::TS, e0, v);
    store8<OT>(dst, (size_t)(b0 + blk) * F::BS + e0, v);
}

#define FRANKEN_KERNEL(NAME, F, C, O) \
    extern "C" __global__ void __launch_bounds__(256) NAME##_c##C##_o##O(const uint8_t* s, void* d, uint32_t n) { dequant<F, C, O>(s, d, n); }
#define FRANKEN_KERNELS(NAME, F)                                                               \
    FRANKEN_KERNEL(NAME, F, 0, 0) FRANKEN_KERNEL(NAME, F, 0, 1) FRANKEN_KERNEL(NAME, F, 0, 2) \
    FRANKEN_KERNEL(NAME, F, 1, 0) FRANKEN_KERNEL(NAME, F, 1, 1) FRANKEN_KERNEL(NAME, F, 1, 2) \
    FRANKEN_KERNEL(NAME, F, 2, 0) FRANKEN_KERNEL(NAME, F, 2, 1) FRANKEN_KERNEL(NAME, F, 2, 2)

FRANKEN_KERNELS(gguf_q80, FQ8_0)
FRANKEN_KERNELS(gguf_q50, FQ5_0)
FRANKEN_KERNELS(gguf_q51, FQ5_1)
FRANKEN_KERNELS(gguf_q41, FQ4_1)
FRANKEN_KERNELS(gguf_q40, FQ4_0)
FRANKEN_KERNELS(gguf_iq4nl, FIQ4_NL)
FRANKEN_KERNELS(gguf_q6k, FQ6_K)
FRANKEN_KERNELS(gguf_q5k, FQ5_K)
FRANKEN_KERNELS(gguf_q4k, FQ4_K)
FRANKEN_KERNELS(gguf_q3k, FQ3_K)
FRANKEN_KERNELS(gguf_q2k, FQ2_K)
FRANKEN_KERNELS(gguf_iq4xs, FIQ4_XS)

// ---------------------------------------------------------------- BF16（每個值 2 bytes）
// dequant.py：(int16 → int32 << 16).view(float32)，不管計算型別一律是 f32，再 .to(目標)。每個 thread 8 個值，尾端逐一檢查。
template <int OT>
__device__ __forceinline__ void bf16(const uint16_t* __restrict__ src, void* __restrict__ dst, uint32_t n) {
    typedef typename Out<OT>::T T;
    const size_t i0 = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 8u;
    T* d = reinterpret_cast<T*>(dst);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (i0 + k < n) d[i0 + k] = Out<OT>::cv(__uint_as_float((uint32_t)src[i0 + k] << 16));
    }
}
extern "C" __global__ void __launch_bounds__(256) gguf_bf16_o0(const uint16_t* s, void* d, uint32_t n) { bf16<0>(s, d, n); }
extern "C" __global__ void __launch_bounds__(256) gguf_bf16_o1(const uint16_t* s, void* d, uint32_t n) { bf16<1>(s, d, n); }
extern "C" __global__ void __launch_bounds__(256) gguf_bf16_o2(const uint16_t* s, void* d, uint32_t n) { bf16<2>(s, d, n); }
