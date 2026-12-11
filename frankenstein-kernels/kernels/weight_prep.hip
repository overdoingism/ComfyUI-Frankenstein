// weight_prep.hip - 權重每次 forward 的準備，合成一趟（gfx1201）：LoRA 套用、GGUF 反量化＋LoRA、GGUF（＋LoRA）→ fp8／int8 片段
// 本檔由 Claude（AI）撰寫，2026-12-03。
//
// 數值照 ComfyUI 的順序（逐位元相同，不是近似）：
// - LoRA（ComfyUI 的 weight_adapter\lora.py：weight += function(((strength·alpha)·lora_diff).type(weight.dtype))，
//   lora_diff＝up@down 在 f32 算，由呼叫端用 torch.mm 算好傳進來）：
//     x＝T(diff·s)（f32 乘、捨入成權重的型別 T）；w＝T(float(w)＋float(x))（torch 的 bf16／f16 加法在 f32 裡算再捨入）。
//   s＝float(strength·alpha)（Python 的 double 乘完轉 f32，和 torch 的純量乘法相同）。
// - GGUF 反量化照 gguf_dequant.hip（gguf_blocks.h）：在計算型別 CT 裡逐步捨入，最後轉成輸出型別 OT。
// - fp8／int8 片段照 linear_quant.hip：每列 amax → inv＝qmax／amax、s＝1／inv；x·inv 夾住後轉 e4m3（RNE）或 rint 到 ±127，
//   寫成 frankenstein-wmma 的片段排列（64 列 × 64 個值一塊）。
// 全檔關掉 fma 合併（gguf_blocks.h 的 #pragma）。
//
// kernel：
//   lora_apply_o{0,1}(w, diff, s, n)：w（f16／bf16，就地）套一個 LoRA。
//   <格式>_lora_c{CT}_o{OT}(src, dst, nblk, diff, s)：反量化＋套一個 LoRA，寫出 OT（只有 f16、bf16）。
//   gguf_bf16_lora_o{OT}(src, dst, n, diff, s)：BF16 格式（以 f32 計算，同 gguf_dequant.hip）＋LoRA。
//   wq_<格式>_{fp8,i8}_c{CT}_o{OT}[_lora](src, frag, alpha, rows, k, diff, s)：一個 workgroup 一列（rows 補到 64 的倍數，
//     補的列寫 0）：反量化（＋LoRA）的值留在暫存器，求 amax、量化、寫片段；alpha[row]＝1／inv（＝linear_quant 的 s）。
//     k ≤ 16384、k 是 64 與區塊大小的倍數（呼叫端檢查）。
//   wq_<格式>_i8r_c{CT}_o{OT}[_lora](src, frag, alpha, rows, k, diff, s, nl)（12-06）：同上的 int8，量化前沿 K 做區塊 Hadamard
//     （寬 16·nl，nl＝8／16；k 是寬度的倍數，呼叫端檢查）。有損，見第 4 節。
#include "gguf_blocks.h"
#include "quant_pack.h"

// ---------------------------------------------------------------- LoRA 的一個值
__device__ __forceinline__ float to_f32(__half v) { return __half2float(v); }
__device__ __forceinline__ float to_f32(__hip_bfloat16 v) { return __bfloat162float(v); }

// d·s 先捨入成 f32 再轉 T（torch 的順序）。不加屏障的話，編譯器會把「乘、轉 f16」合成 v_fma_mixlo_f16（只捨入一次），
// f16 的結果和 torch 不同（12-03 的 test_weight.py 抓到）；asm 讓乘積先落在 f32 暫存器。bf16 沒有這種指令，一樣加。
__device__ __forceinline__ float f32_barrier(float x) {
    asm("" : "+v"(x));
    return x;
}

template <int OT>
__device__ __forceinline__ float lora1(float w, float d, float s) {
    return rnd<OT>(w + rnd<OT>(f32_barrier(d * s)));
}

// ---------------------------------------------------------------- 1. LoRA 套用（就地）
// 每個 thread 8 個值（呼叫端保證 w、diff 16-byte 對齊）；尾端逐一處理。
template <int OT>
__device__ __forceinline__ void lora_apply(void* __restrict__ wv, const float* __restrict__ diff, float s, uint32_t n) {
    typedef typename Out<OT>::T T;
    const size_t i0 = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 8u;
    if (i0 >= n) return;
    T* w = reinterpret_cast<T*>(wv) + i0;
    if (i0 + 8u <= n) {
        uint4 u = *reinterpret_cast<const uint4*>(w);
        T* t = reinterpret_cast<T*>(&u);
        const float4 d0 = reinterpret_cast<const float4*>(diff + i0)[0];
        const float4 d1 = reinterpret_cast<const float4*>(diff + i0)[1];
        const float d[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
#pragma unroll
        for (int k = 0; k < 8; ++k) t[k] = Out<OT>::cv(lora1<OT>(to_f32(t[k]), d[k], s));
        *reinterpret_cast<uint4*>(w) = u;
    } else {
        for (uint32_t k = 0; i0 + k < n; ++k) w[k] = Out<OT>::cv(lora1<OT>(to_f32(w[k]), diff[i0 + k], s));
    }
}
extern "C" __global__ void __launch_bounds__(256) lora_apply_o0(void* w, const float* d, float s, uint32_t n) { lora_apply<0>(w, d, s, n); }
extern "C" __global__ void __launch_bounds__(256) lora_apply_o1(void* w, const float* d, float s, uint32_t n) { lora_apply<1>(w, d, s, n); }

// ---------------------------------------------------------------- 2. 反量化＋LoRA
// 結構同 gguf_dequant.hip 的 dequant()：一個 workgroup 2048 個值，區塊先搬進 LDS；每個 thread 8 個值。
template <class F, int CT, int OT>
__device__ __forceinline__ void dequant_lora(const uint8_t* __restrict__ src, void* __restrict__ dst, uint32_t nblk,
                                             const float* __restrict__ diff, float s) {
    typedef typename Out<OT>::T T;
    constexpr uint32_t NB = 2048u / F::BS, TPB = F::BS / 8u;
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
    const size_t idx = (size_t)(b0 + blk) * F::BS + e0;
    const float4 d0 = reinterpret_cast<const float4*>(diff + idx)[0];
    const float4 d1 = reinterpret_cast<const float4*>(diff + idx)[1];
    const float d[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
    T o[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = Out<OT>::cv(lora1<OT>(rnd<OT>(v[k]), d[k], s));
    *reinterpret_cast<uint4*>(reinterpret_cast<T*>(dst) + idx) = *reinterpret_cast<const uint4*>(o);
}

#define DQL_KERNEL(NAME, F, C, O)                                                                                     \
    extern "C" __global__ void __launch_bounds__(256) NAME##_lora_c##C##_o##O(const uint8_t* s, void* d, uint32_t n, \
                                                                              const float* df, float sc) {           \
        dequant_lora<F, C, O>(s, d, n, df, sc);                                                                       \
    }
#define DQL_KERNELS(NAME, F) DQL_KERNEL(NAME, F, 0, 0) DQL_KERNEL(NAME, F, 0, 1) DQL_KERNEL(NAME, F, 1, 1)

DQL_KERNELS(gguf_q80, FQ8_0)
DQL_KERNELS(gguf_q50, FQ5_0)
DQL_KERNELS(gguf_q51, FQ5_1)
DQL_KERNELS(gguf_q41, FQ4_1)
DQL_KERNELS(gguf_q40, FQ4_0)
DQL_KERNELS(gguf_iq4nl, FIQ4_NL)
DQL_KERNELS(gguf_q6k, FQ6_K)
DQL_KERNELS(gguf_q5k, FQ5_K)
DQL_KERNELS(gguf_q4k, FQ4_K)
DQL_KERNELS(gguf_q3k, FQ3_K)
DQL_KERNELS(gguf_q2k, FQ2_K)
DQL_KERNELS(gguf_iq4xs, FIQ4_XS)

// BF16 格式：值＝bf16 位元放到 f32 的高 16 位（同 gguf_dequant.hip），轉成 OT 後套 LoRA。每個 thread 8 個值，尾端逐一檢查。
template <int OT>
__device__ __forceinline__ void bf16_lora(const uint16_t* __restrict__ src, void* __restrict__ dst, uint32_t n,
                                          const float* __restrict__ diff, float s) {
    typedef typename Out<OT>::T T;
    const size_t i0 = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 8u;
    T* d = reinterpret_cast<T*>(dst);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (i0 + k < n) d[i0 + k] = Out<OT>::cv(lora1<OT>(rnd<OT>(__uint_as_float((uint32_t)src[i0 + k] << 16)), diff[i0 + k], s));
    }
}
extern "C" __global__ void __launch_bounds__(256) gguf_bf16_lora_o0(const uint16_t* s, void* d, uint32_t n, const float* df, float sc) { bf16_lora<0>(s, d, n, df, sc); }
extern "C" __global__ void __launch_bounds__(256) gguf_bf16_lora_o1(const uint16_t* s, void* d, uint32_t n, const float* df, float sc) { bf16_lora<1>(s, d, n, df, sc); }

// ---------------------------------------------------------------- 3. GGUF（＋LoRA）→ fp8／int8 片段
// 一個 workgroup（256 threads）一列。列的量化區塊先搬進 LDS（列的起點不一定 4-byte 對齊：從對齊的位址開始搬，lead 是位移）；
// 每個 thread 處理第 t、t+256、… 段（一段＝16 個連續的值，≤ 4 段 → k ≤ 16384），值留在暫存器。
// 片段排列（linear_quant.hip）：列 r＝64g＋4·l0＋j、行 64b＋32h＋16·l1 起的 16 個值 → 片段塊 (g, b) 內第 16·t' byte，
// t'＝l0＋16·l1＋32·j＋128·h。這裡一段 c 的行＝16c → b＝c/4、h＝(c/2)%2、l1＝c%2。
constexpr uint32_t WQ_MAXK = 16384u, WQ_SEG = 4u;

__device__ __forceinline__ size_t frag_off(uint32_t c) {
    return (size_t)(c >> 2) * 4096u + 16u * (16u * (c & 1u) + 128u * ((c >> 1) & 1u));
}

template <class F, int CT, int OT, bool I8, bool LORA>
__device__ __forceinline__ void wq(const uint8_t* __restrict__ src, uint8_t* __restrict__ frag, float* __restrict__ alpha,
                                   uint32_t rows, uint32_t k, const float* __restrict__ diff, float s) {
    __shared__ __attribute__((aligned(16))) uint8_t lds[(WQ_MAXK / F::BS) * F::TS + 4];
    __shared__ float red[8];
    __shared__ float sh_inv;
    const uint32_t r = blockIdx.x, t = threadIdx.x;
    const uint32_t nc = k >> 4, kb = k >> 6;
    const uint32_t rr = r & 63u;
    uint8_t* fb = frag + (size_t)(r >> 6) * kb * 4096u + 16u * ((rr >> 2) + 32u * (rr & 3u));
    if (r >= rows) {                                                    // 補的列
        for (uint32_t c = t; c < nc; c += 256u) *reinterpret_cast<uint4*>(fb + frag_off(c)) = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
    const uint32_t nb = k / F::BS;
    const size_t start = (size_t)r * nb * F::TS;
    const size_t a0 = start & ~(size_t)3;
    const uint32_t lead = (uint32_t)(start - a0), bytes = lead + nb * F::TS, nw = bytes >> 2;
    const uint32_t* s4 = reinterpret_cast<const uint32_t*>(src + a0);
    uint32_t* l4 = reinterpret_cast<uint32_t*>(lds);
    for (uint32_t i = t; i < nw; i += 256u) l4[i] = s4[i];
    for (uint32_t i = (nw << 2) + t; i < bytes; i += 256u) lds[i] = src[a0 + i];
    __syncthreads();
    float v[WQ_SEG][16];
    float m = 0.0f;
#pragma unroll
    for (uint32_t q = 0; q < WQ_SEG; ++q) {
        const uint32_t c = t + 256u * q;
        if (c < nc) {
            const uint32_t e = 16u * c;
            const uint8_t* p = lds + lead + (e / F::BS) * F::TS;
            F::template decode8<CT>(p, e % F::BS, v[q]);
            F::template decode8<CT>(p, e % F::BS + 8u, v[q] + 8);
            if (LORA) {
                const float4* dp = reinterpret_cast<const float4*>(diff + (size_t)r * k + e);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float4 d = dp[i];
                    v[q][4 * i + 0] = lora1<OT>(rnd<OT>(v[q][4 * i + 0]), d.x, s);
                    v[q][4 * i + 1] = lora1<OT>(rnd<OT>(v[q][4 * i + 1]), d.y, s);
                    v[q][4 * i + 2] = lora1<OT>(rnd<OT>(v[q][4 * i + 2]), d.z, s);
                    v[q][4 * i + 3] = lora1<OT>(rnd<OT>(v[q][4 * i + 3]), d.w, s);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) v[q][i] = rnd<OT>(v[q][i]);
            }
#pragma unroll
            for (int i = 0; i < 16; ++i) m = fmaxf(m, fabsf(v[q][i]));
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor(m, off, 32));
    if ((t & 31u) == 0u) red[t >> 5] = m;
    __syncthreads();
    if (t == 0) {
        float mm = red[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) mm = fmaxf(mm, red[i]);
        const float qmax = I8 ? 127.0f : E4M3_MAX;
        float inv = (mm > 0.0f) ? qmax / mm : 1.0f;                      // 正確捨入的除法（build.py 的編譯旗標）
        if (!(inv <= 3.402823466e38f)) inv = 3.402823466e38f;
        sh_inv = inv;
        alpha[r] = 1.0f / inv;
    }
    __syncthreads();
    const float sc = sh_inv;
#pragma unroll
    for (uint32_t q = 0; q < WQ_SEG; ++q) {
        const uint32_t c = t + 256u * q;
        if (c < nc) {
            float f[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) f[i] = v[q][i] * sc;
            uint4 o;
            if (I8) {
                o.x = i8x4(f[0], f[1], f[2], f[3]);
                o.y = i8x4(f[4], f[5], f[6], f[7]);
                o.z = i8x4(f[8], f[9], f[10], f[11]);
                o.w = i8x4(f[12], f[13], f[14], f[15]);
            } else {
                o.x = fp8x4(f[0], f[1], f[2], f[3]);
                o.y = fp8x4(f[4], f[5], f[6], f[7]);
                o.z = fp8x4(f[8], f[9], f[10], f[11]);
                o.w = fp8x4(f[12], f[13], f[14], f[15]);
            }
            *reinterpret_cast<uint4*>(fb + frag_off(c)) = o;
        }
    }
}

#define WQ_KERNEL(NAME, F, Q, I8, C, O)                                                                                    \
    extern "C" __global__ void __launch_bounds__(256) wq_##NAME##_##Q##_c##C##_o##O(                                      \
        const uint8_t* s, uint8_t* fr, float* a, uint32_t rows, uint32_t k, const float* df, float sc) {                  \
        wq<F, C, O, I8, false>(s, fr, a, rows, k, df, sc);                                                                \
    }                                                                                                                      \
    extern "C" __global__ void __launch_bounds__(256) wq_##NAME##_##Q##_c##C##_o##O##_lora(                               \
        const uint8_t* s, uint8_t* fr, float* a, uint32_t rows, uint32_t k, const float* df, float sc) {                  \
        wq<F, C, O, I8, true>(s, fr, a, rows, k, df, sc);                                                                 \
    }
#define WQ_KERNELS(NAME, F)                                                                                    \
    WQ_KERNEL(NAME, F, fp8, false, 0, 0) WQ_KERNEL(NAME, F, fp8, false, 0, 1) WQ_KERNEL(NAME, F, fp8, false, 1, 1) \
    WQ_KERNEL(NAME, F, i8, true, 0, 0) WQ_KERNEL(NAME, F, i8, true, 0, 1) WQ_KERNEL(NAME, F, i8, true, 1, 1)

WQ_KERNELS(q80, FQ8_0)
WQ_KERNELS(q50, FQ5_0)
WQ_KERNELS(q51, FQ5_1)
WQ_KERNELS(q41, FQ4_1)
WQ_KERNELS(q40, FQ4_0)
WQ_KERNELS(iq4nl, FIQ4_NL)
WQ_KERNELS(q6k, FQ6_K)
WQ_KERNELS(q5k, FQ5_K)
WQ_KERNELS(q4k, FQ4_K)
WQ_KERNELS(q3k, FQ3_K)
WQ_KERNELS(q2k, FQ2_K)
WQ_KERNELS(iq4xs, FIQ4_XS)

// ---------------------------------------------------------------- 4. 3 的 int8 加區塊 Hadamard（12-06）
// 同 3（反量化（＋LoRA）、捨入成 OT 的值留在暫存器），量化前每列沿 K 每 16·nl 個值做未正規化的 Walsh–Hadamard
// （quant_pack.h 的 fwht_rt；nl＝8 或 16，即寬 128 或 256）。alpha＝1／inv（未正規化的 RB 倍由 activation 的 s 抵掉，
// linear_quant.hip 第 4 節）。一段 c 的 16 個值＝區塊裡的第 16·(c % nl)＋e 個值，c＝t＋256·q：相鄰的 nl 段在相鄰的 lane。
// 超出 k 的段以 0 參與旋轉（整組一起），不寫出。和「3 的反量化（＋LoRA）→ linear.ref_fwht → 量化」逐位元相同（tests\test_weight.py 4）。
template <class F, int CT, int OT, bool LORA>
__device__ __forceinline__ void wq_rot(const uint8_t* __restrict__ src, uint8_t* __restrict__ frag, float* __restrict__ alpha,
                                       uint32_t rows, uint32_t k, const float* __restrict__ diff, float s, uint32_t nl) {
    __shared__ __attribute__((aligned(16))) uint8_t lds[(WQ_MAXK / F::BS) * F::TS + 4];
    __shared__ float red[8];
    __shared__ float sh_inv;
    const uint32_t r = blockIdx.x, t = threadIdx.x, lane = t & 31u;
    const uint32_t nc = k >> 4, kb = k >> 6;
    const uint32_t rr = r & 63u;
    uint8_t* fb = frag + (size_t)(r >> 6) * kb * 4096u + 16u * ((rr >> 2) + 32u * (rr & 3u));
    if (r >= rows) {                                                    // 補的列
        for (uint32_t c = t; c < nc; c += 256u) *reinterpret_cast<uint4*>(fb + frag_off(c)) = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
    const uint32_t nb = k / F::BS;
    const size_t start = (size_t)r * nb * F::TS;
    const size_t a0 = start & ~(size_t)3;
    const uint32_t lead = (uint32_t)(start - a0), bytes = lead + nb * F::TS, nw = bytes >> 2;
    const uint32_t* s4 = reinterpret_cast<const uint32_t*>(src + a0);
    uint32_t* l4 = reinterpret_cast<uint32_t*>(lds);
    for (uint32_t i = t; i < nw; i += 256u) l4[i] = s4[i];
    for (uint32_t i = (nw << 2) + t; i < bytes; i += 256u) lds[i] = src[a0 + i];
    __syncthreads();
    float v[WQ_SEG][16];
    float m = 0.0f;
#pragma unroll
    for (uint32_t q = 0; q < WQ_SEG; ++q) {
        const uint32_t c = t + 256u * q;
        if (c < nc) {
            const uint32_t e = 16u * c;
            const uint8_t* p = lds + lead + (e / F::BS) * F::TS;
            F::template decode8<CT>(p, e % F::BS, v[q]);
            F::template decode8<CT>(p, e % F::BS + 8u, v[q] + 8);
            if (LORA) {
                const float4* dp = reinterpret_cast<const float4*>(diff + (size_t)r * k + e);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float4 d = dp[i];
                    v[q][4 * i + 0] = lora1<OT>(rnd<OT>(v[q][4 * i + 0]), d.x, s);
                    v[q][4 * i + 1] = lora1<OT>(rnd<OT>(v[q][4 * i + 1]), d.y, s);
                    v[q][4 * i + 2] = lora1<OT>(rnd<OT>(v[q][4 * i + 2]), d.z, s);
                    v[q][4 * i + 3] = lora1<OT>(rnd<OT>(v[q][4 * i + 3]), d.w, s);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) v[q][i] = rnd<OT>(v[q][i]);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) v[q][i] = 0.0f;
        }
    }
#pragma unroll
    for (uint32_t q = 0; q < WQ_SEG; ++q) {
        fwht_rt(v[q], lane, nl);
        if (t + 256u * q < nc) {
#pragma unroll
            for (int i = 0; i < 16; ++i) m = fmaxf(m, fabsf(v[q][i]));
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor(m, off, 32));
    if (lane == 0u) red[t >> 5] = m;
    __syncthreads();
    if (t == 0) {
        float mm = red[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) mm = fmaxf(mm, red[i]);
        float inv = (mm > 0.0f) ? 127.0f / mm : 1.0f;                    // 正確捨入的除法（build.py 的編譯旗標）
        if (!(inv <= 3.402823466e38f)) inv = 3.402823466e38f;
        sh_inv = inv;
        alpha[r] = 1.0f / inv;
    }
    __syncthreads();
    const float sc = sh_inv;
#pragma unroll
    for (uint32_t q = 0; q < WQ_SEG; ++q) {
        const uint32_t c = t + 256u * q;
        if (c < nc) {
            float f[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) f[i] = v[q][i] * sc;
            uint4 o;
            o.x = i8x4(f[0], f[1], f[2], f[3]);
            o.y = i8x4(f[4], f[5], f[6], f[7]);
            o.z = i8x4(f[8], f[9], f[10], f[11]);
            o.w = i8x4(f[12], f[13], f[14], f[15]);
            *reinterpret_cast<uint4*>(fb + frag_off(c)) = o;
        }
    }
}

#define WQR_KERNEL(NAME, F, C, O)                                                                                          \
    extern "C" __global__ void __launch_bounds__(256) wq_##NAME##_i8r_c##C##_o##O(                                        \
        const uint8_t* s, uint8_t* fr, float* a, uint32_t rows, uint32_t k, const float* df, float sc, uint32_t nl) {     \
        wq_rot<F, C, O, false>(s, fr, a, rows, k, df, sc, nl);                                                            \
    }                                                                                                                      \
    extern "C" __global__ void __launch_bounds__(256) wq_##NAME##_i8r_c##C##_o##O##_lora(                                 \
        const uint8_t* s, uint8_t* fr, float* a, uint32_t rows, uint32_t k, const float* df, float sc, uint32_t nl) {     \
        wq_rot<F, C, O, true>(s, fr, a, rows, k, df, sc, nl);                                                             \
    }
#define WQR_KERNELS(NAME, F) WQR_KERNEL(NAME, F, 0, 0) WQR_KERNEL(NAME, F, 0, 1) WQR_KERNEL(NAME, F, 1, 1)

WQR_KERNELS(q80, FQ8_0)
WQR_KERNELS(q50, FQ5_0)
WQR_KERNELS(q51, FQ5_1)
WQR_KERNELS(q41, FQ4_1)
WQR_KERNELS(q40, FQ4_0)
WQR_KERNELS(iq4nl, FIQ4_NL)
WQR_KERNELS(q6k, FQ6_K)
WQR_KERNELS(q5k, FQ5_K)
WQR_KERNELS(q4k, FQ4_K)
WQR_KERNELS(q3k, FQ3_K)
WQR_KERNELS(q2k, FQ2_K)
WQR_KERNELS(iq4xs, FIQ4_XS)
