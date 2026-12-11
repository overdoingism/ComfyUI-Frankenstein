// quant_pack.h - fp8 e4m3／int8 的量化打包（4 個值 → 32 位元）：linear_quant.hip 與 weight_prep.hip 共用
// 本檔由 Claude（AI）撰寫，2026-12-03（從 linear_quant.hip 拆出，內容不變）。
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>

#define E4M3_MAX 448.0f

__device__ __forceinline__ uint32_t fp8x4(float a, float b, float c, float d) {
    a = __builtin_amdgcn_fmed3f(a, E4M3_MAX, -E4M3_MAX);
    b = __builtin_amdgcn_fmed3f(b, E4M3_MAX, -E4M3_MAX);
    c = __builtin_amdgcn_fmed3f(c, E4M3_MAX, -E4M3_MAX);
    d = __builtin_amdgcn_fmed3f(d, E4M3_MAX, -E4M3_MAX);
    uint32_t w = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);   // 低 16 位元：a、b
    return __builtin_amdgcn_cvt_pk_fp8_f32(c, d, w, true);           // 高 16 位元：c、d
}

__device__ __forceinline__ uint32_t i8x4(float a, float b, float c, float d) {
    const int qa = (int)fminf(fmaxf(__builtin_rintf(a), -127.0f), 127.0f);
    const int qb = (int)fminf(fmaxf(__builtin_rintf(b), -127.0f), 127.0f);
    const int qc = (int)fminf(fmaxf(__builtin_rintf(c), -127.0f), 127.0f);
    const int qd = (int)fminf(fmaxf(__builtin_rintf(d), -127.0f), 127.0f);
    return (uint32_t)(qa & 0xFF) | ((uint32_t)(qb & 0xFF) << 8) | ((uint32_t)(qc & 0xFF) << 16) | ((uint32_t)(qd & 0xFF) << 24);
}

// ---------------------------------------------------------------- 區塊 Hadamard（12-06，int8 的旋轉）
// 一列沿 K 每 NL·16 個值做一次未正規化的 Walsh–Hadamard：y[j]＝Σ_i (−1)^popcount(i&j)·x[i]（Sylvester 的順序）。
// 區塊裡的第 16·l＋e 個值在第 l 個 lane（相鄰的 NL 個 lane 一組，組的起點對齊 NL）的 f[e]。
// 蝶形由低位元到高位元：先在 thread 內（e 的位元 0～3），再跨 lane（l 的位元，__shfl_xor）。每一步 (a, b) → (a＋b, a−b)，
// 只有 f32 的加減（沒有乘法，fma 合併不影響），和 frankenstein_core\linear.py 的 ref_fwht 逐位元相同。
// 同一組的 lane 都要執行到這裡（不能在依 lane 分歧的分支裡呼叫）。
template <int NL>
__device__ __forceinline__ void fwht16xNL(float* f, uint32_t lane) {
#pragma unroll
    for (int h = 1; h < 16; h <<= 1) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if ((i & h) == 0) {
                const float a = f[i], b = f[i + h];
                f[i] = a + b;
                f[i + h] = a - b;
            }
        }
    }
#pragma unroll
    for (int off = 1; off < NL; off <<= 1) {
        const bool hi = (lane & (uint32_t)off) != 0u;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float p = __shfl_xor(f[i], off, 32);
            f[i] = hi ? p - f[i] : f[i] + p;                 // 高位元的 lane 拿到 a（對方）− b（自己）
        }
    }
}

// 執行期的區塊寬度：nl＝區塊寬度／16（8＝128、16＝256；整個 workgroup 相同）。
__device__ __forceinline__ void fwht_rt(float* f, uint32_t lane, uint32_t nl) {
    if (nl == 8u) {
        fwht16xNL<8>(f, lane);
    } else {
        fwht16xNL<16>(f, lane);
    }
}
