// gguf_blocks.h - GGUF 區塊格式的解碼（gfx1201）：gguf_dequant.hip 與 weight_prep.hip 共用
// 本檔由 Claude（AI）撰寫，2026-12-03（從 gguf_dequant.hip 拆出，內容不變；說明見 gguf_dequant.hip 的開頭）。
// 注意：本檔對 include 它之後的程式也關掉 fma 合併（#pragma clang fp contract(off)），以求和 ComfyUI-GGUF 逐位元相同。
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#pragma clang fp contract(off)

template <int CT> __device__ __forceinline__ float rnd(float x);
template <> __device__ __forceinline__ float rnd<0>(float x) { return __half2float(__float2half_rn(x)); }
template <> __device__ __forceinline__ float rnd<1>(float x) { return __bfloat162float(__float2bfloat16(x)); }
template <> __device__ __forceinline__ float rnd<2>(float x) { return x; }

template <int OT> struct Out;
template <> struct Out<0> { typedef __half T; static __device__ __forceinline__ T cv(float x) { return __float2half_rn(x); } };
template <> struct Out<1> { typedef __hip_bfloat16 T; static __device__ __forceinline__ T cv(float x) { return __float2bfloat16(x); } };
template <> struct Out<2> { typedef float T; static __device__ __forceinline__ T cv(float x) { return x; } };

__device__ __forceinline__ float f16_at(const uint8_t* p) {
    const uint16_t u = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
    return __half2float(__ushort_as_half(u));
}

__device__ __forceinline__ uint32_t u32_at(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

// IQ4_NL／IQ4_XS 的非均勻 4-bit 碼表（dequant.py 的 KVALUES）
__constant__ int8_t KVALUES[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// K 系列 12 bytes 的 6-bit 縮放與最小值（dequant.py 的 get_scale_min）：位元組 0..3＝d、4..7＝m、8..11＝m_d
__device__ __forceinline__ void scale_min_k4(const uint8_t* s, uint32_t j, uint32_t& sc, uint32_t& mn) {
    if (j < 4) {
        sc = s[j] & 0x3Fu;
        mn = s[4 + j] & 0x3Fu;
    } else {
        sc = (s[8 + j - 4] & 0x0Fu) | ((s[j - 4] >> 2) & 0x30u);
        mn = (s[8 + j - 4] >> 4) | ((s[4 + j - 4] >> 2) & 0x30u);
    }
}

// ---------------------------------------------------------------- 32 個值一區塊（值 e：低 4 bits＝qs[e%16] 的第 4·(e/16) 位起）
// Q8_0（34 bytes）：d、int8 x[32]。out = d * x
struct FQ8_0 {
    static constexpr uint32_t BS = 32, TS = 34;
    template <int CT> static __device__ __forceinline__ void decode8(const uint8_t* p, uint32_t e0, float* v) {
        const float d = rnd<CT>(f16_at(p));
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = rnd<CT>(d * (float)(int8_t)p[2 + e0 + k]);
    }
};
// Q5_0（22 bytes）：d、qh（uint32）、qs[16]。q = (低 4 bits | qh 第 e 位 << 4) - 16；out = d * q
struct FQ5_0 {
    static constexpr uint32_t BS = 32, TS = 22;
    template <int CT> static __device__ __forceinline__ void decode8(const uint8_t* p, uint32_t e0, float* v) {
        const float d = rnd<CT>(f16_at(p));
        const uint32_t qh = u32_at(p + 2), s = 4u * (e0 >> 4), j = e0 & 15u;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int q = (int)(((p[6 + j + k] >> s) & 0x0Fu) | (((qh >> (e0 + k)) & 1u) << 4)) - 16;
            v[k] = rnd<CT>(d * (float)q);
        }
    }
};
// Q5_1（24 bytes）：d、m、qh、qs[16]。out = (d * q) + m（乘、加各捨入一次）
struct FQ5_1 {
    static constexpr uint32_t BS = 32, TS = 24;
    template <int CT> static __device__ __forceinline__ void decode8(const uint8_t* p, uint32_t e0, float* v) {
        const float d = rnd<CT>(f16_at(p)), m = rnd<CT>(f16_at(p + 2));
        const uint32_t qh = u32_at(p + 4), s = 4u * (e0 >> 4), j = e0 & 15u;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t q = ((p[8 + j + k] >> s) & 0x0Fu) | (((qh >> (e0 + k)) & 1u) << 4);
            v[k] = rnd<CT>(rnd<CT>(d * (float)q) + m);
        }
    }
};
// Q4_1（20 bytes）：d、m、qs[16]。out = (d * q) + m
struct FQ4_1 {
    static constexpr uint32_t BS = 32, TS = 20;
    template <int CT> static __device__ __forceinline__ void decode8(const uint8_t* p, uint32_t e0, float* v) {
        const float d = rnd<CT>(f16_at(p)), m = rnd<CT>(f16_at(p + 2));
        const uint32_t s = 4u * (e0 >> 4), j = e0 & 15u;
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = rnd<CT>(rnd<CT>(d * (float)((p[4 + j + k] >> s) & 0x0Fu)) + m);
    }
};
// Q4_0（18 bytes）：d、qs[16]。out = d * (q - 8)
struct FQ4_0 {
    static constexpr uint32_t BS = 32, TS = 18;
    template <int CT> static __device__ __forceinline__ void decode8(const uint8_t* p, uint32_t e0, float* v) {
        const float d = rnd<CT>(f16_at(p));
        const uint32_t s = 4u * (e0 >> 4), j = e0 & 15u;
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = rnd<CT>(d * (float)((int)((p[2 + j + k] >> s) & 0x0Fu) - 8));
    }
};
// IQ4_NL（18 bytes）：d、qs[16]。out = d * KVALUES[q]
struct FIQ4_NL {
    static constexpr uint32_t BS = 32, TS = 18;
    template <int CT> static __device__ __forceinline__ void decode8(const uint8_t* p, uint32_t e0, float* v) {
        const float d = rnd<CT>(f16_at(p));
        const uint32_t s = 4u * (e0 >> 4), j = e0 & 15u;
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = rnd<CT>(d * (float)KVALUES[(p[2 + j + k] >> s) & 0x0Fu]);
    }
};

// ---------------------------------------------------------------- 256 個值一區塊（K 系列、IQ4_XS）
// Q6_K（210 bytes）：ql[128]、qh[64]、scales[16]（int8）、d。值 e：ql[64·(e/128) + e%64] 的第 4·((e/64)%2) 位起 4 bits；
//   qh[32·(e/128) + e%32] 的第 2·((e/32)%4) 位起 2 bits；q = (ql | qh << 4) - 32；out = (d * scales[e/16]) * q
struct FQ6_K {
    static constexpr uint32_t BS = 256, TS = 210;
    template <int CT> static __device__ __forceinline__ void decode8(const uint8_t* p, uint32_t e0, float* v) {
        const uint32_t h = e0 >> 7, sl = 4u * ((e0 >> 6) & 1u), jl = e0 & 63u;
        const uint32_t sh = 2u * ((e0 >> 5) & 3u), jh = e0 & 31u;
        const float d = rnd<CT>(f16_at(p + 208));
        const float dsc = rnd<CT>(d * (float)(int8_t)p[192 + (e0 >> 4)]);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int lo = (p[64u * h + jl + k] >> sl) & 0x0F;
            const int hi = (p[128u + 32u * h + jh + k] >> sh) & 0x03;
            v[k] = rnd<CT>(dsc * (float)((lo | (hi << 4)) - 32));
        }
    }
};
// Q5_K（176 bytes）：d、dmin、scales[12]、qh[32]、qs[128]。子區塊 s＝e/32：q 低 4 bits＝qs[32·(s/2) + e%32] 的第 4·(s%2) 位起，
//   第 5 bit＝qh[e%32] 的第 s 位；out = ((d * sc_s) * q) - (dmin * m_s)
struct FQ5_K {
    static constexpr uint32_t BS = 256, TS = 176;
    template <int CT> static __device__ __forceinline__ void decode8(const uint8_t* p, uint32_t e0, float* v) {
        const uint32_t s = e0 >> 5, l0 = e0 & 31u, a = s >> 1, b = 4u * (s & 1u);
        uint32_t sc, mn;
        scale_min_k4(p + 4, s, sc, mn);
        const float d = rnd<CT>(f16_at(p)), dmin = rnd<CT>(f16_at(p + 2));
        const float dsc = rnd<CT>(d * (float)sc), dmm = rnd<CT>(dmin * (float)mn);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t l = l0 + k;
            const uint32_t q = ((p[48 + 32 * a + l] >> b) & 0x0Fu) | (((p[16 + l] >> s) & 1u) << 4);
            v[k] = rnd<CT>(rnd<CT>(dsc * (float)q) - dmm);
        }
    }
};
// Q4_K（144 bytes）：d、dmin、scales[12]、qs[128]。同 Q5_K，沒有第 5 bit
struct FQ4_K {
    static constexpr uint32_t BS = 256, TS = 144;
    template <int CT> static __device__ __forceinline__ void decode8(const uint8_t* p, uint32_t e0, float* v) {
        const uint32_t s = e0 >> 5, l0 = e0 & 31u, a = s >> 1, b = 4u * (s & 1u);
        uint32_t sc, mn;
        scale_min_k4(p + 4, s, sc, mn);
        const float d = rnd<CT>(f16_at(p)), dmin = rnd<CT>(f16_at(p + 2));
        const float dsc = rnd<CT>(d * (float)sc), dmm = rnd<CT>(dmin * (float)mn);
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = rnd<CT>(rnd<CT>(dsc * (float)((p[16 + 32 * a + l0 + k] >> b) & 0x0Fu)) - dmm);
    }
};
// Q3_K（110 bytes）：hmask[32]、qs[64]、scales[12]、d。子區塊 i＝e/16 的縮放：
//   ((scales[i%8] >> 4·(i/8)) & 0xF) | (((scales[8 + i%4] >> 2·(i/4)) & 3) << 4)，再 - 32（int8）
//   q＝(qs[32·(e/128) + e%32] >> 2·((e/32)%4)) & 3，減去 4 × (hmask[e%32] 的第 e/32 位 反相)；out = (d * scale_i) * q
struct FQ3_K {
    static constexpr uint32_t BS = 256, TS = 110;
    template <int CT> static __device__ __forceinline__ void decode8(const uint8_t* p, uint32_t e0, float* v) {
        const uint8_t* sc = p + 96;
        const uint32_t i = e0 >> 4;
        const uint32_t lsc = (sc[i & 7u] >> (4u * (i >> 3))) & 0x0Fu;
        const uint32_t hsc = (sc[8 + (i & 3u)] >> (2u * (i >> 2))) & 0x03u;
        const int scale = (int)(lsc | (hsc << 4)) - 32;
        const float d = rnd<CT>(f16_at(p + 108));
        const float dl = rnd<CT>(d * (float)scale);
        const uint32_t a = e0 >> 7, sq = 2u * ((e0 >> 5) & 3u), hk = e0 >> 5, l0 = e0 & 31u;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t l = l0 + k;
            const int ql = (p[32 + 32 * a + l] >> sq) & 3;
            const int qh = ((p[l] >> hk) & 1) ^ 1;
            v[k] = rnd<CT>(dl * (float)(ql - (qh << 2)));
        }
    }
};
// Q2_K（84 bytes）：scales[16]、qs[64]、d、dmin。子區塊 i＝e/16：dl = d * (scales[i] & 0xF)、ml = dmin * (scales[i] >> 4)；
//   q＝(qs[32·(e/128) + e%32] >> 2·((e/32)%4)) & 3；out = (dl * q) - ml
struct FQ2_K {
    static constexpr uint32_t BS = 256, TS = 84;
    template <int CT> static __device__ __forceinline__ void decode8(const uint8_t* p, uint32_t e0, float* v) {
        const uint32_t i = e0 >> 4;
        const float d = rnd<CT>(f16_at(p + 80)), dmin = rnd<CT>(f16_at(p + 82));
        const float dl = rnd<CT>(d * (float)(p[i] & 0x0Fu)), ml = rnd<CT>(dmin * (float)(p[i] >> 4));
        const uint32_t a = e0 >> 7, sq = 2u * ((e0 >> 5) & 3u), l0 = e0 & 31u;
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = rnd<CT>(rnd<CT>(dl * (float)((p[16 + 32 * a + l0 + k] >> sq) & 3u)) - ml);
    }
};
// IQ4_XS（136 bytes）：d、scales_h（uint16）、scales_l[4]、qs[128]。子區塊 c＝e/32 的縮放：
//   ((scales_l[c/2] >> 4·(c%2)) & 0xF) | (((scales_h >> 2c) & 3) << 4)，再 - 32；
//   值：KVALUES[(qs[16c + e%16] >> 4·((e/16)%2)) & 0xF]；out = (d * scale_c) * KVALUES[...]
struct FIQ4_XS {
    static constexpr uint32_t BS = 256, TS = 136;
    template <int CT> static __device__ __forceinline__ void decode8(const uint8_t* p, uint32_t e0, float* v) {
        const uint32_t c = e0 >> 5;
        const uint32_t sh = (uint32_t)p[2] | ((uint32_t)p[3] << 8);
        const uint32_t sl = (p[4 + (c >> 1)] >> (4u * (c & 1u))) & 0x0Fu;
        const int scale = (int)(sl | (((sh >> (2u * c)) & 3u) << 4)) - 32;
        const float d = rnd<CT>(f16_at(p));
        const float dl = rnd<CT>(d * (float)scale);
        const uint32_t b = 4u * ((e0 >> 4) & 1u), j0 = e0 & 15u;
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = rnd<CT>(dl * (float)KVALUES[(p[8 + 16 * c + j0 + k] >> b) & 0x0Fu]);
    }
};
