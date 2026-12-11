// linear_quant.hip - 量化 Linear 的輸入準備：每列縮放、量化並寫成 frankenstein-wmma 的片段排列（gfx1201）
// 本檔由 Claude（AI）撰寫，2026-12-02（由早期的 fp8 Linear 原型改寫，加上 int8）。
//
// frankenstein-wmma 的 frank_v2_{bf16,f16}（fp8 e4m3）與 frank_v2_i8_*（int8）算
//   out[n][m] = round_T( fma( alpha[m]·Σ A[m][k]·B[n][k], s_tok[n], bias[m] ) )
// A（權重）、B（activation）都要「片段排列」（frankenstein-wmma docs\ABI.md；fp8 與 int8 相同）。這裡的 kernel 準備 A、B：
//   1. lq_row_scale_{bf16,f16}：每列 amax → inv＝qmax／amax（量化用的乘數）與 s＝1／inv（還原用的縮放，＝alpha 或 s_tok）。
//      qmax：fp8 用 448、int8 用 127。amax＝0 → inv＝1；inv 溢位成 inf → FLT_MAX。
//   2. lq_fp8_frag_{bf16,f16}：x·inv[row] 夾在 ±448 後轉 e4m3（RNE），寫成片段排列。
//      lq_i8_frag_{bf16,f16}：rint(x·inv[row])（就近取偶）夾在 ±127，寫成片段排列。
//   兩者都補到 64 列，補的列為 0。
//   3. lq_fused_{fp8,i8}_{bf16,f16}_{4,8,16}（12-03）：1＋2 合成一個 kernel，x 只讀一次（K ≤ 16384），結果逐位元相同。
//   4. lq_fused_i8r{128,256}_{bf16,f16}_{4,8,16}（12-06）：3 的 int8 加區塊 Hadamard 旋轉（有損，見第 4 節）。
// 和 Python 參考實作（frankenstein_core\linear.py 的 ref_*）逐位元相同。
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#include "quant_pack.h"

__device__ __forceinline__ float to_f(__hip_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float to_f(__half v) { return __half2float(v); }

template <typename T>
__device__ __forceinline__ void unpack8(uint4 u, float* f) {
    const T* p = reinterpret_cast<const T*>(&u);
#pragma unroll
    for (int i = 0; i < 8; ++i) f[i] = to_f(p[i]);
}

// 合成的 kernel（3）用：bf16 用位元運算展開成 f32（和 to_f 完全相同的值）。用 to_f 的話，編譯器會把「轉 f32、取 |x|、求最大」
// 縮回 bf16 去算再模擬捨入轉回來（NC＝16 時 VALU 多約七成，反而比分開的兩個 kernel 慢）。
template <typename T>
__device__ __forceinline__ void unpack8_bits(uint4 u, float* f) { unpack8<T>(u, f); }
template <>
__device__ __forceinline__ void unpack8_bits<__hip_bfloat16>(uint4 u, float* f) {
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        f[2 * i] = __builtin_bit_cast(float, w[i] << 16);
        f[2 * i + 1] = __builtin_bit_cast(float, w[i] & 0xffff0000u);
    }
}

// ---------------------------------------------------------------- 1. 每列縮放
// 一個 wave32 處理一列；每個 lane 一次讀 8 個值（16 bytes）。K 須為 8 的倍數（呼叫端保證 K % 64 == 0）。
template <typename T>
__device__ __forceinline__ void row_scale(const T* __restrict__ x, float* __restrict__ inv_out, float* __restrict__ s_out,
                                          uint32_t rows, uint32_t k, float qmax) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;
    const uint4* p = reinterpret_cast<const uint4*>(x + (size_t)row * k);
    const uint32_t nv = k >> 3;
    float m = 0.0f;
    for (uint32_t i = lane; i < nv; i += 32u) {
        float f[8];
        unpack8<T>(p[i], f);
#pragma unroll
        for (int j = 0; j < 8; ++j) m = fmaxf(m, fabsf(f[j]));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor(m, off, 32));
    if (lane == 0) {
        float inv = (m > 0.0f) ? qmax / m : 1.0f;                   // 正確捨入的除法（build.py 的編譯旗標）
        if (!(inv <= 3.402823466e38f)) inv = 3.402823466e38f;
        inv_out[row] = inv;
        s_out[row] = 1.0f / inv;
    }
}

extern "C" __global__ void __launch_bounds__(256) lq_row_scale_bf16(const __hip_bfloat16* x, float* inv, float* s, uint32_t rows, uint32_t k, float qmax) {
    row_scale<__hip_bfloat16>(x, inv, s, rows, k, qmax);
}
extern "C" __global__ void __launch_bounds__(256) lq_row_scale_f16(const __half* x, float* inv, float* s, uint32_t rows, uint32_t k, float qmax) {
    row_scale<__half>(x, inv, s, rows, k, qmax);
}

// ---------------------------------------------------------------- 2. 量化＋片段排列
// 一個 block（256 threads）寫一塊 64 列 × 64 bytes 的片段（4096 bytes，連續）：grid＝(K/64, pad64(rows)/64)。
// 片段內的順序是 [h][j][l1][l0][e]：thread t → l0＝t%16、l1＝(t/16)%2、j＝(t/32)%4、h＝t/128，
// 對應原矩陣的列 64g＋4·l0＋j、行 64b＋32h＋16·l1 起的 16 個值，寫到片段內第 16·t byte。
template <typename T, bool I8>
__device__ __forceinline__ void quant_frag(const T* __restrict__ x, const float* __restrict__ inv, uint8_t* __restrict__ frag,
                                           uint32_t rows, uint32_t k) {
    const uint32_t t = threadIdx.x;
    const uint32_t b = blockIdx.x, g = blockIdx.y, kb = k >> 6;
    const uint32_t l0 = t & 15u, l1 = (t >> 4) & 1u, j = (t >> 5) & 3u, h = t >> 7;
    const uint32_t row = 64u * g + 4u * l0 + j;
    const uint32_t col = 64u * b + 32u * h + 16u * l1;
    uint4 o = make_uint4(0u, 0u, 0u, 0u);
    if (row < rows) {
        const uint4* p = reinterpret_cast<const uint4*>(x + (size_t)row * k + col);
        const float sc = inv[row];
        float f[16];
        unpack8<T>(p[0], f);
        unpack8<T>(p[1], f + 8);
#pragma unroll
        for (int i = 0; i < 16; ++i) f[i] *= sc;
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
    }
    uint4* q = reinterpret_cast<uint4*>(frag + ((size_t)g * kb + b) * 4096u);
    q[t] = o;
}

extern "C" __global__ void __launch_bounds__(256) lq_fp8_frag_bf16(const __hip_bfloat16* x, const float* inv, uint8_t* frag, uint32_t rows, uint32_t k) {
    quant_frag<__hip_bfloat16, false>(x, inv, frag, rows, k);
}
extern "C" __global__ void __launch_bounds__(256) lq_fp8_frag_f16(const __half* x, const float* inv, uint8_t* frag, uint32_t rows, uint32_t k) {
    quant_frag<__half, false>(x, inv, frag, rows, k);
}
extern "C" __global__ void __launch_bounds__(256) lq_i8_frag_bf16(const __hip_bfloat16* x, const float* inv, uint8_t* frag, uint32_t rows, uint32_t k) {
    quant_frag<__hip_bfloat16, true>(x, inv, frag, rows, k);
}
extern "C" __global__ void __launch_bounds__(256) lq_i8_frag_f16(const __half* x, const float* inv, uint8_t* frag, uint32_t rows, uint32_t k) {
    quant_frag<__half, true>(x, inv, frag, rows, k);
}

// ---------------------------------------------------------------- 3. 1＋2 合成，x 只讀一次（12-03）
// 一個 block（256 threads）處理 4 列 4q..4q+3（＝片段裡同一個 l0、j＝0..3）：整段讀進暫存器、求每列 amax、
// 算 inv／s（同 row_scale）、量化（同 quant_frag）後寫進片段。數值的式子和 1、2 完全相同，所以逐位元相同。
// - 每個 thread 拿 16 個值一組（32 bytes）：第 c 組＝第 c / (K/16) 列、從第 (c % (K/16))·16 行起；c＝tid＋256·i（i < NC）。
//   相鄰的 thread 讀相鄰的 32 bytes（讀取合併）；寫出是每組 16 bytes、分散在片段裡（同一條 cache line 由相鄰的 block 補齊）。
// - NC＝每個 thread 最多幾組（模板參數）：K ≤ 1024·NC。呼叫端依 K 選 4／8／16；K > 16384 用 1、2 兩個 kernel。
// - grid＝pad64(rows)／4：補的列（rows 以上）寫 0，inv／s 只寫 rows 以內。
template <typename T, bool I8, int NC>
__device__ __forceinline__ void quant_fused(const T* __restrict__ x, float* __restrict__ inv_out, float* __restrict__ s_out,
                                            uint8_t* __restrict__ frag, uint32_t rows, uint32_t k, float qmax) {
    __shared__ float red[8][4];
    __shared__ float sinv[4];
    const uint32_t t = threadIdx.x, lane = t & 31u, wave = t >> 5;
    const uint32_t q = blockIdx.x, row0 = 4u * q;
    const uint32_t cpr = k >> 4, nch = 4u * cpr;
    uint4 v[NC][2];
    float m[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int i = 0; i < NC; ++i) {
        const uint32_t c = t + 256u * (uint32_t)i;
        v[i][0] = make_uint4(0u, 0u, 0u, 0u);
        v[i][1] = v[i][0];
        if (c < nch) {
            const uint32_t jr = c / cpr;
            if (row0 + jr < rows) {
                const uint4* p = reinterpret_cast<const uint4*>(x + (size_t)(row0 + jr) * k + (size_t)(c - jr * cpr) * 16u);
                v[i][0] = p[0];
                v[i][1] = p[1];
            }
        }
    }
#pragma unroll
    for (int i = 0; i < NC; ++i) {
        const uint32_t c = t + 256u * (uint32_t)i;
        if (c < nch) {
            const uint32_t jr = c / cpr;
            float f[16];
            unpack8_bits<T>(v[i][0], f);
            unpack8_bits<T>(v[i][1], f + 8);
            float cm = 0.0f;
#pragma unroll
            for (int e = 0; e < 16; ++e) cm = fmaxf(cm, fabsf(f[e]));
#pragma unroll
            for (int r = 0; r < 4; ++r) m[r] = (jr == (uint32_t)r) ? fmaxf(m[r], cm) : m[r];
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) m[r] = fmaxf(m[r], __shfl_xor(m[r], off, 32));
    }
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < 4; ++r) red[wave][r] = m[r];
    }
    __syncthreads();
    if (t < 4u) {
        float mm = red[0][t];
#pragma unroll
        for (int w = 1; w < 8; ++w) mm = fmaxf(mm, red[w][t]);
        float inv = (mm > 0.0f) ? qmax / mm : 1.0f;                     // 同 row_scale
        if (!(inv <= 3.402823466e38f)) inv = 3.402823466e38f;
        sinv[t] = inv;
        if (row0 + t < rows) {
            inv_out[row0 + t] = inv;
            s_out[row0 + t] = 1.0f / inv;
        }
    }
    __syncthreads();
    const uint32_t g = q >> 4, l0 = q & 15u, kb = k >> 6;
#pragma unroll
    for (int i = 0; i < NC; ++i) {
        const uint32_t c = t + 256u * (uint32_t)i;
        if (c < nch) {
            const uint32_t jr = c / cpr, col = (c - jr * cpr) * 16u;
            const uint32_t b = col >> 6, h = (col >> 5) & 1u, l1 = (col >> 4) & 1u;
            uint4 o = make_uint4(0u, 0u, 0u, 0u);
            if (row0 + jr < rows) {
                const float sc = sinv[jr];
                float f[16];
                unpack8_bits<T>(v[i][0], f);
                unpack8_bits<T>(v[i][1], f + 8);
#pragma unroll
                for (int e = 0; e < 16; ++e) f[e] *= sc;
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
            }
            const uint32_t tt = l0 + 16u * l1 + 32u * jr + 128u * h;
            *reinterpret_cast<uint4*>(frag + ((size_t)g * kb + b) * 4096u + 16u * tt) = o;
        }
    }
}

#define LQ_FUSED(NAME, T, I8, NC)                                                                                        \
    extern "C" __global__ void __launch_bounds__(256) NAME(const T* x, float* inv, float* s, uint8_t* frag, uint32_t rows, \
                                                           uint32_t k, float qmax) {                                       \
        quant_fused<T, I8, NC>(x, inv, s, frag, rows, k, qmax);                                                            \
    }
LQ_FUSED(lq_fused_fp8_bf16_4, __hip_bfloat16, false, 4)
LQ_FUSED(lq_fused_fp8_bf16_8, __hip_bfloat16, false, 8)
LQ_FUSED(lq_fused_fp8_bf16_16, __hip_bfloat16, false, 16)
LQ_FUSED(lq_fused_fp8_f16_4, __half, false, 4)
LQ_FUSED(lq_fused_fp8_f16_8, __half, false, 8)
LQ_FUSED(lq_fused_fp8_f16_16, __half, false, 16)
LQ_FUSED(lq_fused_i8_bf16_4, __hip_bfloat16, true, 4)
LQ_FUSED(lq_fused_i8_bf16_8, __hip_bfloat16, true, 8)
LQ_FUSED(lq_fused_i8_bf16_16, __hip_bfloat16, true, 16)
LQ_FUSED(lq_fused_i8_f16_4, __half, true, 4)
LQ_FUSED(lq_fused_i8_f16_8, __half, true, 8)
LQ_FUSED(lq_fused_i8_f16_16, __half, true, 16)

// ---------------------------------------------------------------- 4. 3 加區塊 Hadamard（int8，12-06）
// 每列沿 K 每 RB 個值做未正規化的 Walsh–Hadamard（quant_pack.h 的 fwht16xNL），再照 3 逐列量化成 int8、寫片段。
// - 未正規化：(x·Ĥ)·(W·Ĥ)ᵀ＝RB·x·Wᵀ。s＝(1／inv)·sfac：activation 傳 sfac＝1／RB（2 的冪次，乘法精確），權重傳 1，
//   GEMM 的結果就是 x·Wᵀ。inv 照 3（qmax 127）。
// - 一組 16 個值＝區塊裡的第 16·l＋e 個值：c＝t＋256·i，相鄰的 RB/16 組在相鄰的 lane（K 是 RB 的倍數、256 是 RB/16 的倍數，
//   一個區塊不會跨列、也不會跨 wave）。
// - 旋轉後的值不留在暫存器：求 amax 與量化兩趟各轉一次（同樣的運算，結果相同）。原始值 NC ≤ 8 時留在暫存器；
//   NC＝16 時第二趟從記憶體重讀（留著的話 bf16 溢出約 126 個 VGPR；這 4 列多半還在快取裡）。
// - 超出範圍的組（c ≥ 4·K/16）與補的列以 0 參與旋轉（整組一起，不影響有效的值），不寫出。
// - 數值和 frankenstein_core\linear.py 的 ref_fwht＋ref_scales＋ref_quant 逐位元相同（tests\test_linear.py 1c）。
// 第二趟的屏障：沒有它，編譯器把兩趟相同的旋轉（或相同的讀取）合併，旋轉後的 f32 全部留在暫存器（NC＝16 時溢出 452 個 VGPR）。
__device__ __forceinline__ uint4 opaque4(uint4 u) {
    asm volatile("" : "+v"(u.x), "+v"(u.y), "+v"(u.z), "+v"(u.w));
    return u;
}

// 第 c 組（16 個值，32 bytes）；超出範圍或補的列是 0。zoff：第二趟重讀時傳進一個編譯器看不出是 0 的 0，讀取才不會被合併。
template <typename T>
__device__ __forceinline__ void load_group(const T* __restrict__ x, uint32_t rows, uint32_t k, uint32_t row0, uint32_t c,
                                           uint32_t cpr, uint32_t nch, uint32_t zoff, uint4& a, uint4& b) {
    a = make_uint4(0u, 0u, 0u, 0u);
    b = a;
    if (c < nch) {
        const uint32_t jr = c / cpr;
        if (row0 + jr < rows) {
            const uint4* p = reinterpret_cast<const uint4*>(x + (size_t)(row0 + jr) * k + (size_t)(c - jr * cpr) * 16u + zoff);
            a = p[0];
            b = p[1];
        }
    }
}

template <typename T, int NC, int RB>
__device__ __forceinline__ void quant_fused_rot(const T* __restrict__ x, float* __restrict__ inv_out, float* __restrict__ s_out,
                                                uint8_t* __restrict__ frag, uint32_t rows, uint32_t k, float sfac) {
    constexpr int NL = RB / 16;
    constexpr bool KEEP = NC <= 8;
    __shared__ float red[8][4];
    __shared__ float sinv[4];
    const uint32_t t = threadIdx.x, lane = t & 31u, wave = t >> 5;
    const uint32_t q = blockIdx.x, row0 = 4u * q;
    const uint32_t cpr = k >> 4, nch = 4u * cpr;
    uint4 v[KEEP ? NC : 1][2];
    float m[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (KEEP) {
#pragma unroll
        for (int i = 0; i < NC; ++i) load_group<T>(x, rows, k, row0, t + 256u * (uint32_t)i, cpr, nch, 0u, v[i][0], v[i][1]);
    }
#pragma unroll
    for (int i = 0; i < NC; ++i) {
        const uint32_t c = t + 256u * (uint32_t)i;
        uint4 a, b;
        if constexpr (KEEP) {
            a = v[i][0];
            b = v[i][1];
        } else {
            load_group<T>(x, rows, k, row0, c, cpr, nch, 0u, a, b);
        }
        float f[16];
        unpack8_bits<T>(a, f);
        unpack8_bits<T>(b, f + 8);
        fwht16xNL<NL>(f, lane);
        if (c < nch) {
            const uint32_t jr = c / cpr;
            float cm = 0.0f;
#pragma unroll
            for (int e = 0; e < 16; ++e) cm = fmaxf(cm, fabsf(f[e]));
#pragma unroll
            for (int r = 0; r < 4; ++r) m[r] = (jr == (uint32_t)r) ? fmaxf(m[r], cm) : m[r];
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) m[r] = fmaxf(m[r], __shfl_xor(m[r], off, 32));
    }
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < 4; ++r) red[wave][r] = m[r];
    }
    __syncthreads();
    if (t < 4u) {
        float mm = red[0][t];
#pragma unroll
        for (int w = 1; w < 8; ++w) mm = fmaxf(mm, red[w][t]);
        float inv = (mm > 0.0f) ? 127.0f / mm : 1.0f;                   // 同 row_scale
        if (!(inv <= 3.402823466e38f)) inv = 3.402823466e38f;
        sinv[t] = inv;
        if (row0 + t < rows) {
            inv_out[row0 + t] = inv;
            s_out[row0 + t] = (1.0f / inv) * sfac;
        }
    }
    __syncthreads();
    uint32_t zoff = 0u;
    asm volatile("" : "+v"(zoff));
    const uint32_t g = q >> 4, l0 = q & 15u, kb = k >> 6;
#pragma unroll
    for (int i = 0; i < NC; ++i) {
        const uint32_t c = t + 256u * (uint32_t)i;
        uint4 a, b;
        if constexpr (KEEP) {
            a = opaque4(v[i][0]);
            b = opaque4(v[i][1]);
        } else {
            load_group<T>(x, rows, k, row0, c, cpr, nch, zoff, a, b);
        }
        float f[16];
        unpack8_bits<T>(a, f);
        unpack8_bits<T>(b, f + 8);
        fwht16xNL<NL>(f, lane);
        if (c < nch) {
            const uint32_t jr = c / cpr, col = (c - jr * cpr) * 16u;
            const uint32_t b = col >> 6, h = (col >> 5) & 1u, l1 = (col >> 4) & 1u;
            uint4 o = make_uint4(0u, 0u, 0u, 0u);
            if (row0 + jr < rows) {
                const float sc = sinv[jr];
#pragma unroll
                for (int e = 0; e < 16; ++e) f[e] *= sc;
                o.x = i8x4(f[0], f[1], f[2], f[3]);
                o.y = i8x4(f[4], f[5], f[6], f[7]);
                o.z = i8x4(f[8], f[9], f[10], f[11]);
                o.w = i8x4(f[12], f[13], f[14], f[15]);
            }
            const uint32_t tt = l0 + 16u * l1 + 32u * jr + 128u * h;
            *reinterpret_cast<uint4*>(frag + ((size_t)g * kb + b) * 4096u + 16u * tt) = o;
        }
    }
}

#define LQ_FUSED_ROT(NAME, T, NC, RB)                                                                                      \
    extern "C" __global__ void __launch_bounds__(256) NAME(const T* x, float* inv, float* s, uint8_t* frag, uint32_t rows, \
                                                           uint32_t k, float sfac) {                                       \
        quant_fused_rot<T, NC, RB>(x, inv, s, frag, rows, k, sfac);                                                        \
    }
LQ_FUSED_ROT(lq_fused_i8r128_bf16_4, __hip_bfloat16, 4, 128)
LQ_FUSED_ROT(lq_fused_i8r128_bf16_8, __hip_bfloat16, 8, 128)
LQ_FUSED_ROT(lq_fused_i8r128_bf16_16, __hip_bfloat16, 16, 128)
LQ_FUSED_ROT(lq_fused_i8r128_f16_4, __half, 4, 128)
LQ_FUSED_ROT(lq_fused_i8r128_f16_8, __half, 8, 128)
LQ_FUSED_ROT(lq_fused_i8r128_f16_16, __half, 16, 128)
LQ_FUSED_ROT(lq_fused_i8r256_bf16_4, __hip_bfloat16, 4, 256)
LQ_FUSED_ROT(lq_fused_i8r256_bf16_8, __hip_bfloat16, 8, 256)
LQ_FUSED_ROT(lq_fused_i8r256_bf16_16, __hip_bfloat16, 16, 256)
LQ_FUSED_ROT(lq_fused_i8r256_f16_4, __half, 4, 256)
LQ_FUSED_ROT(lq_fused_i8r256_f16_8, __half, 8, 256)
LQ_FUSED_ROT(lq_fused_i8r256_f16_16, __half, 16, 256)
