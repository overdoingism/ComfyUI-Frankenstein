// rms_rope.hip - head dim 64 的 RMSNorm＋RoPE（gfx1201），和 comfy-kitchen 0.2.41 的 HIP 版（rms_rope）逐位元相同
// 本檔由 Claude（AI）撰寫，2026-12-06。
// 算法照 comfy-kitchen 0.2.41（Apache-2.0）的 backends\hip\ops\rms_rope.hip（rms_rope_kernel）與 backends\hip\rope_math.h
// （程式是自己寫的）。kitchen 在 head dim 64 用「一列一個 block、64 個執行緒、LDS 的樹狀歸約」，
// H3 影片 VAE 的形狀（[4,1797,32,64]）只有約 98 GB/s；這裡一個 wave（32 lanes）做一列、一個 workgroup 8 列。
//
// 和 kitchen 相同的地方（逐位元）：
//   - 平方和：kitchen 每個 thread t 持有 x[t]² 一個值，再依 s＝32,16,...,1 做 red[t] += red[t+s]。
//     這裡 lane l 持有 x[l]、x[l+32]：先 x[l]²＋x[l+32]²（＝s＝32 那一層），再 xor 16,8,4,2,1 的蝴蝶加法，
//     取 lane 0 的結果（lane 0 的結合順序和樹的根相同），廣播給整個 wave。
//   - rrms＝rsq(sum × (1/64) ＋ eps)：1/64 是 2 的冪、乘法是精確的；kitchen 用 -ffast-math 編，rsqrtf 是 v_rsq_f32，
//     這裡直接用 __builtin_amdgcn_rsqf。
//   - 正規化（轉的維度）：x × (rrms × scale)，捨入到 x 的型別（T）。原始碼寫的是 x × rrms × scale，
//     -ffast-math 讓編譯器改了結合順序，反組譯是先 rrms × scale 再乘 x（f16、bf16 兩種 T 都是）；之後照 freqs 的型別算：
//     out_a＝r(r(f00·xa) ＋ f01·xb)，out_b（split half）＝r(r(f11·xb) ＋ f10·xa)，（交錯）＝r(r(f10·xa) ＋ f11·xb)，
//     r＝捨入到 freqs 的型別，運算元先捨入到 freqs 的型別。f16／bf16 兩個值的乘積在 f32 裡是精確的，乘加合不合成結果都一樣。
//   - rot_dim 之後的維度：(x × rrms) × scale 存成 T：f16 是乘積直接捨入成 f16（kitchen 編出來是 v_fma_mixlo_f16），
//     bf16 是 f32 乘積再捨入成 bf16。
//   - 全檔關掉 fp contract（-ffp-contract=fast 的預設會把平方與加法合成 fma，和 kitchen 的捨入不同）。
// 支援：x（q、k）f16／bf16、head dim 64、freqs f16／bf16（f32 的 freqs 乘加的結合由編譯器決定，不接）、scale f32／f16／bf16、
//   split half 或交錯、rot_dim 偶數 ≤ 64；stride 任意（以元素計）。k 可省略。一個 wave 先讀完自己那一列再寫，可以原地。
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#pragma clang fp contract(off)

struct RopeArgs {
    const void* q; const void* k; const void* f; const void* qs; const void* ks; void* qo; void* ko;
    long long rows, dim1, dim2, fb, fd1, fd2;
    long long sx_b, sx_d1, sx_d2, sx_d;
    long long so_b, so_d1, so_d2, so_d;
    long long sf_b, sf_d1, sf_d2, sf_d, sf_rot, sf_pair;
    int rot, s_code; float eps; int has_k;
};

__device__ __forceinline__ float bf16_to_f(uint16_t b) { return __uint_as_float(((uint32_t)b) << 16); }
__device__ __forceinline__ uint16_t f_to_bf16(float x) {          // 最近偶數捨入（非 NaN；和 kitchen 的 round_bf16 相同）
    uint32_t u = __float_as_uint(x);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
__device__ __forceinline__ float round_bf16(float x) { return bf16_to_f(f_to_bf16(x)); }
// f16 的捨入用 inline asm（照 kitchen 的 rope_math.h）：寫成 __half2float(__float2half_rn(x)) 時，編譯器會把前面的
// f32 乘法與轉換合成 v_fma_mix*_f16（直接從精確的乘積捨入成 f16，少了 f32 那次捨入）。
__device__ __forceinline__ float round_f16(float x) {
    float r;
    asm volatile("v_cvt_f16_f32 %0, %1\n\tv_cvt_f32_f16 %0, %0" : "=v"(r) : "v"(x));
    return r;
}
// kitchen 的 f16 尾段（rot_dim 之後）：(x × rrms) 是 f32，再乘 scale 時編譯器用 v_fma_mixlo_f16，乘積直接捨入成 f16（一次）。
__device__ __forceinline__ uint16_t mul_f16_once(float a, float b) {
    uint32_t r;
    asm volatile("v_fma_mixlo_f16 %0, %1, %2, 0" : "=v"(r) : "v"(a), "v"(b));
    return (uint16_t)(r & 0xffffu);
}

// TC：0＝f16、1＝bf16（q、k 與輸出）；FC：freqs 同樣的編碼
template <int TC> __device__ __forceinline__ float ld(const void* p, long long i) {
    if (TC == 0) return __half2float(((const __half*)p)[i]);
    return bf16_to_f(((const uint16_t*)p)[i]);
}
template <int TC> __device__ __forceinline__ void st(void* p, long long i, float v) {   // v 已經是 T 的值（捨入過）
    if (TC == 0) { float r = round_f16(v); ((__half*)p)[i] = __float2half_rn(r); }
    else ((uint16_t*)p)[i] = f_to_bf16(v);
}
template <int TC> __device__ __forceinline__ void st_mul(void* p, long long i, float a, float b) {   // 尾段：a × b 存成 T
    if (TC == 0) ((uint16_t*)p)[i] = mul_f16_once(a, b);
    else ((uint16_t*)p)[i] = f_to_bf16(a * b);
}
template <int TC> __device__ __forceinline__ float rnd(float v) { return TC == 0 ? round_f16(v) : round_bf16(v); }

__device__ __forceinline__ float ld_scale(const void* p, int i, int code) {   // 0＝f32、1＝f16、2＝bf16（kitchen 的編碼）
    if (code == 0) return ((const float*)p)[i];
    if (code == 1) return __half2float(((const __half*)p)[i]);
    return bf16_to_f(((const uint16_t*)p)[i]);
}

// kitchen 的 rope_combine：r(r(fa)·r(xa)) 之後加 r(fb)·r(xb)，再捨入（r＝freqs 的型別）
template <int FC> __device__ __forceinline__ float combine(float fa, float xa, float fb, float xb) {
    const float pa = rnd<FC>(rnd<FC>(fa) * rnd<FC>(xa));
    return rnd<FC>(pa + rnd<FC>(fb) * rnd<FC>(xb));
}

// kitchen 的 1/head_dim 是 v_rcp_iflag_f32（-ffast-math 下的近似倒數），和 eps 用 fma 合在一起；照抄同一條指令。
__device__ __forceinline__ float rcp_iflag(float x) {
    float r;
    asm volatile("v_rcp_iflag_f32 %0, %1" : "=v"(r) : "v"(x));
    return r;
}

__device__ __forceinline__ float wave_sumsq(float a, float b) {
    float s = a * a + b * b;                                       // contract off：兩個平方各自捨入，再相加
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) s = s + __shfl_xor(s, off, 32);
    return __shfl(s, 0, 32);
}

template <int TC, int FC, bool SPLIT>
__device__ __forceinline__ void one(const void* x, const void* sc, void* o, float v0, float v1, float rrms,
                                    const RopeArgs& A, long long ooff, long long foff_row, int lane) {
    const int rot = A.rot;
    #pragma unroll
    for (int slot = 0; slot < 2; ++slot) {
        const int d = lane + 32 * slot;
        // 夥伴維度的值從持有它的 lane 取（所有 lane 都執行 shuffle）
        int pd = d, p = 0, role_b = 0;
        if (d < rot) {
            if (SPLIT) {
                const int half = rot >> 1;
                if (d < half) { p = d; pd = d + half; } else { p = d - half; pd = p; role_b = 1; }
            } else {
                p = d >> 1; pd = d ^ 1; role_b = d & 1;
            }
        }
        const float pv0 = __shfl(v0, pd & 31, 32), pv1 = __shfl(v1, pd & 31, 32);
        const float xv = slot ? v1 : v0;
        const float sd = ld_scale(sc, d, A.s_code);
        if (d >= rot) {
            st_mul<TC>(o, ooff + d * A.so_d, xv * rrms, sd);
            continue;
        }
        const float pv = (pd >> 5) ? pv1 : pv0;
        const float sp = ld_scale(sc, pd, A.s_code);
        const float nself = rnd<TC>(xv * (rrms * sd));                  // kitchen 編出來是 rrms×scale 先算
        const float npart = rnd<TC>(pv * (rrms * sp));
        const long long fo = foff_row + (long long)p * A.sf_d;
        float out;
        if (!role_b) {
            const float f00 = ld<FC>(A.f, fo), f01 = ld<FC>(A.f, fo + A.sf_pair);
            out = combine<FC>(f00, nself, f01, npart);                   // xa＝自己、xb＝夥伴
        } else {
            const float f10 = ld<FC>(A.f, fo + A.sf_rot), f11 = ld<FC>(A.f, fo + A.sf_rot + A.sf_pair);
            out = SPLIT ? combine<FC>(f11, nself, f10, npart)             // split half：r(f11·xb) ＋ f10·xa
                        : combine<FC>(f10, npart, f11, nself);            // 交錯：r(f10·xa) ＋ f11·xb
        }
        st<TC>(o, ooff + d * A.so_d, out);
    }
}

template <int TC, int FC, bool SPLIT>
__device__ __forceinline__ void body(const RopeArgs& A) {
    const int lane = threadIdx.x & 31;
    const long long row = (long long)blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= A.rows) return;
    const long long d2 = row % A.dim2, d1 = (row / A.dim2) % A.dim1, b = row / (A.dim2 * A.dim1);
    const long long xoff = b * A.sx_b + d1 * A.sx_d1 + d2 * A.sx_d2;
    const long long ooff = b * A.so_b + d1 * A.so_d1 + d2 * A.so_d2;
    const long long foff_row = (A.fb == 1 ? 0 : b) * A.sf_b + (A.fd1 == 1 ? 0 : d1) * A.sf_d1 +
                               (A.fd2 == 1 ? 0 : d2) * A.sf_d2;
    const float q0 = ld<TC>(A.q, xoff + lane * A.sx_d), q1 = ld<TC>(A.q, xoff + (lane + 32) * A.sx_d);
    float k0 = 0.0f, k1 = 0.0f;
    if (A.has_k) { k0 = ld<TC>(A.k, xoff + lane * A.sx_d); k1 = ld<TC>(A.k, xoff + (lane + 32) * A.sx_d); }
    const float sq = wave_sumsq(q0, q1);
    const float inv_d = rcp_iflag(64.0f);
    const float rq = __builtin_amdgcn_rsqf(__builtin_fmaf(sq, inv_d, A.eps));
    one<TC, FC, SPLIT>(A.q, A.qs, A.qo, q0, q1, rq, A, ooff, foff_row, lane);
    if (A.has_k) {
        const float sk = wave_sumsq(k0, k1);
        const float rk = __builtin_amdgcn_rsqf(__builtin_fmaf(sk, inv_d, A.eps));
        one<TC, FC, SPLIT>(A.k, A.ks, A.ko, k0, k1, rk, A, ooff, foff_row, lane);
    }
}

#define FK_ROPE(name, TC, FC, SPLIT) \
    extern "C" __global__ __launch_bounds__(256) void name(RopeArgs A) { body<TC, FC, SPLIT>(A); }

FK_ROPE(rms_rope_d64_xh_fh_s, 0, 0, true)
FK_ROPE(rms_rope_d64_xh_fb_s, 0, 1, true)
FK_ROPE(rms_rope_d64_xb_fh_s, 1, 0, true)
FK_ROPE(rms_rope_d64_xb_fb_s, 1, 1, true)
FK_ROPE(rms_rope_d64_xh_fh_i, 0, 0, false)
FK_ROPE(rms_rope_d64_xh_fb_i, 0, 1, false)
FK_ROPE(rms_rope_d64_xb_fh_i, 1, 0, false)
FK_ROPE(rms_rope_d64_xb_fb_i, 1, 1, false)

// ===================== head dim 128（2026-12-09） =====================
// 對照 kitchen 的 rms_rope_wave32_128_kernel（head dim 128、wave32 時用；一個 wave 一列，lane j 讀 x[j]、x[j+32]、
// x[j+64]、x[j+96]，每次 2 bytes），H3 DiT 的形狀（[1,37823,56,128]、rot_dim 96、原地）約 237 GB/s。
// 這裡一個 wave 一次處理連續的 rpw 列，lane L 讀 x[2L..2L+1]（reg0）與 x[64+2L..65+2L]（reg1），每次 4 bytes；
// scale 每個 wave 讀一次，freqs 在列的 freqs 位置沒變時（同一個 token 的各個頭）不重讀。
//
// 和 kitchen 的 wave32 版相同的地方（逐位元；反組譯 kitchen 0.2.41／0.2.42 的 code object 確認，兩版相同）：
//   - 平方和：kitchen 的 lane j 算 lo_j＝fma(x[j+64]², r(x[j]²))、hi_j＝fma(x[j+96]², r(x[j+32]²))（v_fmac 從 0 開始），
//     s_j＝lo_j＋hi_j，再 xor 16,8,4,2,1 的蝴蝶加法，取 lane 0 的結果。這裡 lane L＜16 持有 x[2L]、x[64+2L]（＝lo_{2L} 的兩個值）
//     與 x[2L+1]、x[65+2L]（lo_{2L+1}），lane L≥16 持有 hi_{2L-32}、hi_{2L-31} 的兩個值：hi 從 lane L^16 取，
//     之後 j 的 xor 16,8,4,2 對應 lane 的 xor 8,4,2,1，j 的 xor 1 是同一個 lane 的兩個值相加。lane 0 的結合順序和 kitchen 的 lane 0 相同。
//   - rrms＝rsq(fma(sum, 1/128, eps))，kitchen 編出來的 rsqrtf 在輸入小於 FLT_MIN 時先乘 2^24、結果乘 2^12：照做。
//   - 正規化（轉的維度）：同 64 那支，x × (rrms × scale)，捨入成 T；旋轉同 64 那支（rope_combine）。
//   - rot_dim 之後：bf16 是 f32 的 (x × rrms) × scale 再捨入；f16 是 (x × rrms) 接 v_fma_mixlo_f16（乘積直接捨入成 f16）。
// 限制（其他情況由 Python 端交回 kitchen）：x 的最後一維連續、每列的起點 4 bytes 對齊；split half 的 rot_dim/2 是偶數
// （配對的兩個元素在同一個 32 位元的值裡）；交錯的 rot_dim 偶數即可。

struct Rope128Args {
    const void* q; const void* k; const void* f; const void* qs; const void* ks; void* qo; void* ko;
    long long rows, dim1, dim2, fb, fd1, fd2;
    long long sx_b, sx_d1, sx_d2;
    long long so_b, so_d1, so_d2;
    long long sf_b, sf_d1, sf_d2, sf_d, sf_rot, sf_pair;
    int rot, s_code; float eps; int has_k; int rpw; int fvec;
};

template <int TC> __device__ __forceinline__ float lo16(uint32_t u) {
    if (TC == 0) return __half2float(__ushort_as_half((unsigned short)(u & 0xffffu)));
    return bf16_to_f((uint16_t)(u & 0xffffu));
}
template <int TC> __device__ __forceinline__ float hi16(uint32_t u) {
    if (TC == 0) return __half2float(__ushort_as_half((unsigned short)(u >> 16)));
    return bf16_to_f((uint16_t)(u >> 16));
}
template <int TC> __device__ __forceinline__ uint32_t bits16(float v) {   // 同 st<TC>
    if (TC == 0) return (uint32_t)__half_as_ushort(__float2half_rn(round_f16(v)));
    return (uint32_t)f_to_bf16(v);
}
template <int TC> __device__ __forceinline__ uint32_t bits16_mul(float a, float b) {   // 同 st_mul<TC>
    if (TC == 0) return (uint32_t)mul_f16_once(a, b);
    return (uint32_t)f_to_bf16(a * b);
}

__device__ __forceinline__ float rsq_kitchen(float x) {
    const bool small = x < 0x1p-126f;
    const float r = __builtin_amdgcn_rsqf(small ? x * 0x1p24f : x);
    return small ? r * 0x1p12f : r;
}

template <int TC> __device__ __forceinline__ float sumsq128(uint32_t u0, uint32_t u1) {
    const float a0 = lo16<TC>(u0), a1 = hi16<TC>(u0), c0 = lo16<TC>(u1), c1 = hi16<TC>(u1);
    const float e0 = __builtin_fmaf(c0, c0, a0 * a0);
    const float e1 = __builtin_fmaf(c1, c1, a1 * a1);
    float s0 = e0 + __shfl_xor(e0, 16, 32);
    float s1 = e1 + __shfl_xor(e1, 16, 32);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        s0 = s0 + __shfl_xor(s0, off, 32);
        s1 = s1 + __shfl_xor(s1, off, 32);
    }
    return __shfl(s0 + s1, 0, 32);
}

template <int FC> __device__ __forceinline__ void ldf2(const void* F, long long o, long long sp, int fvec,
                                                       float& x0, float& x1) {
    if (fvec) {
        const uint32_t u = *(const uint32_t*)((const uint16_t*)F + o);
        x0 = lo16<FC>(u); x1 = hi16<FC>(u);
    } else {
        x0 = ld<FC>(F, o); x1 = ld<FC>(F, o + sp);
    }
}

// 一個 32 位元的值（兩個元素 d、d+1）的 freqs：fr[0..3]＝元素 0 的 (fa, fb)、元素 1 的 (fa, fb)
// （role a：(f00, f01)；role b：(f10, f11)；交錯時元素 0 是 role a、元素 1 是 role b，同一個 p）
template <int FC, bool SPLIT> __device__ __forceinline__ void load_freqs(const Rope128Args& A, long long frow, int d,
                                                                         float* fr) {
    const int half = A.rot >> 1;
    if (SPLIT) {
        const int p = d < half ? d : d - half;
        const long long o = frow + (long long)p * A.sf_d + (d < half ? 0 : A.sf_rot);
        ldf2<FC>(A.f, o, A.sf_pair, A.fvec, fr[0], fr[1]);
        ldf2<FC>(A.f, o + A.sf_d, A.sf_pair, A.fvec, fr[2], fr[3]);
    } else {
        const long long o = frow + (long long)(d >> 1) * A.sf_d;
        ldf2<FC>(A.f, o, A.sf_pair, A.fvec, fr[0], fr[1]);
        ldf2<FC>(A.f, o + A.sf_rot, A.sf_pair, A.fvec, fr[2], fr[3]);
    }
}

// 一個 32 位元的值的兩個輸出。n＝自己正規化後的兩個值（T），pn＝夥伴的兩個值（split half 用）
template <int TC, int FC, bool SPLIT> __device__ __forceinline__ uint32_t rot_pair(int d, int half, float n0, float n1,
                                                                                  float p0, float p1, const float* fr) {
    float o0, o1;
    if (SPLIT) {
        if (d < half) {                                   // role a：r(f00·self) ＋ f01·partner
            o0 = combine<FC>(fr[0], n0, fr[1], p0);
            o1 = combine<FC>(fr[2], n1, fr[3], p1);
        } else {                                          // role b：r(f11·self) ＋ f10·partner（fr＝(f10, f11)）
            o0 = combine<FC>(fr[1], n0, fr[0], p0);
            o1 = combine<FC>(fr[3], n1, fr[2], p1);
        }
    } else {                                              // 交錯：元素 0＝xa、元素 1＝xb
        o0 = combine<FC>(fr[0], n0, fr[1], n1);           // r(f00·xa) ＋ f01·xb
        o1 = combine<FC>(fr[2], n0, fr[3], n1);           // r(f10·xa) ＋ f11·xb
    }
    return bits16<TC>(o0) | (bits16<TC>(o1) << 16);
}

template <int TC, int FC, bool SPLIT>
__device__ __forceinline__ void one128(uint32_t u0, uint32_t u1, const float* sc, const float* fr0, const float* fr1,
                                       const Rope128Args& A, void* out, long long ooff, int lane) {
    const int rot = A.rot, half = rot >> 1;
    const float rr = rsq_kitchen(__builtin_fmaf(sumsq128<TC>(u0, u1), 0.0078125f, A.eps));
    const int d0 = 2 * lane, d1 = 64 + 2 * lane;
    const float x00 = lo16<TC>(u0), x01 = hi16<TC>(u0), x10 = lo16<TC>(u1), x11 = hi16<TC>(u1);
    // 正規化（轉的維度用）：x × (rrms × scale)，捨入成 T
    const float n00 = rnd<TC>(x00 * (rr * sc[0])), n01 = rnd<TC>(x01 * (rr * sc[1]));
    const float n10 = rnd<TC>(x10 * (rr * sc[2])), n11 = rnd<TC>(x11 * (rr * sc[3]));
    float p00 = 0.0f, p01 = 0.0f, p10 = 0.0f, p11 = 0.0f;
    if (SPLIT) {                                          // 夥伴：d < half → d + half，否則 d − half（全部 lane 都做 shuffle）
        const uint32_t N0 = bits16<TC>(n00) | (bits16<TC>(n01) << 16);
        const uint32_t N1 = bits16<TC>(n10) | (bits16<TC>(n11) << 16);
        const int pd0 = d0 < rot ? (d0 < half ? d0 + half : d0 - half) : d0;
        const int pd1 = d1 < rot ? (d1 < half ? d1 + half : d1 - half) : d1;
        const uint32_t a0 = (uint32_t)__shfl((int)N0, (pd0 & 63) >> 1, 32), b0 = (uint32_t)__shfl((int)N1, (pd0 & 63) >> 1, 32);
        const uint32_t a1 = (uint32_t)__shfl((int)N0, (pd1 & 63) >> 1, 32), b1 = (uint32_t)__shfl((int)N1, (pd1 & 63) >> 1, 32);
        const uint32_t P0 = (pd0 >> 6) ? b0 : a0, P1 = (pd1 >> 6) ? b1 : a1;
        p00 = lo16<TC>(P0); p01 = hi16<TC>(P0); p10 = lo16<TC>(P1); p11 = hi16<TC>(P1);
    }
    uint32_t w0, w1;
    if (d0 < rot) w0 = rot_pair<TC, FC, SPLIT>(d0, half, n00, n01, p00, p01, fr0);
    else w0 = bits16_mul<TC>(x00 * rr, sc[0]) | (bits16_mul<TC>(x01 * rr, sc[1]) << 16);
    if (d1 < rot) w1 = rot_pair<TC, FC, SPLIT>(d1, half, n10, n11, p10, p11, fr1);
    else w1 = bits16_mul<TC>(x10 * rr, sc[2]) | (bits16_mul<TC>(x11 * rr, sc[3]) << 16);
    uint32_t* o = (uint32_t*)((uint16_t*)out + ooff);
    o[lane] = w0;
    o[32 + lane] = w1;
}

template <int TC, int FC, bool SPLIT>
__device__ __forceinline__ void body128(const Rope128Args& A) {
    const int lane = threadIdx.x & 31;
    long long row = ((long long)blockIdx.x * 8 + (threadIdx.x >> 5)) * A.rpw;
    if (row >= A.rows) return;
    const long long rend = row + A.rpw < A.rows ? row + A.rpw : A.rows;
    const int d0 = 2 * lane, d1 = 64 + 2 * lane;
    float qsc[4], ksc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    qsc[0] = ld_scale(A.qs, d0, A.s_code); qsc[1] = ld_scale(A.qs, d0 + 1, A.s_code);
    qsc[2] = ld_scale(A.qs, d1, A.s_code); qsc[3] = ld_scale(A.qs, d1 + 1, A.s_code);
    if (A.has_k) {
        ksc[0] = ld_scale(A.ks, d0, A.s_code); ksc[1] = ld_scale(A.ks, d0 + 1, A.s_code);
        ksc[2] = ld_scale(A.ks, d1, A.s_code); ksc[3] = ld_scale(A.ks, d1 + 1, A.s_code);
    }
    long long i2 = row % A.dim2;
    long long t = row / A.dim2;
    long long i1 = t % A.dim1, ib = t / A.dim1;
    long long fprev = -1;
    float fr0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, fr1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (; row < rend; ++row) {
        const long long xoff = ib * A.sx_b + i1 * A.sx_d1 + i2 * A.sx_d2;
        const long long ooff = ib * A.so_b + i1 * A.so_d1 + i2 * A.so_d2;
        const long long frow = (A.fb == 1 ? 0 : ib) * A.sf_b + (A.fd1 == 1 ? 0 : i1) * A.sf_d1 +
                               (A.fd2 == 1 ? 0 : i2) * A.sf_d2;
        const uint32_t* xq = (const uint32_t*)((const uint16_t*)A.q + xoff);
        const uint32_t q0 = xq[lane], q1 = xq[32 + lane];
        uint32_t k0 = 0, k1 = 0;
        if (A.has_k) {
            const uint32_t* xk = (const uint32_t*)((const uint16_t*)A.k + xoff);
            k0 = xk[lane]; k1 = xk[32 + lane];
        }
        if (frow != fprev) {
            fprev = frow;
            if (d0 < A.rot) load_freqs<FC, SPLIT>(A, frow, d0, fr0);
            if (d1 < A.rot) load_freqs<FC, SPLIT>(A, frow, d1, fr1);
        }
        one128<TC, FC, SPLIT>(q0, q1, qsc, fr0, fr1, A, A.qo, ooff, lane);
        if (A.has_k) one128<TC, FC, SPLIT>(k0, k1, ksc, fr0, fr1, A, A.ko, ooff, lane);
        if (++i2 == A.dim2) { i2 = 0; if (++i1 == A.dim1) { i1 = 0; ++ib; } }
    }
}

#define FK_ROPE128(name, TC, FC, SPLIT) \
    extern "C" __global__ __launch_bounds__(256) void name(Rope128Args A) { body128<TC, FC, SPLIT>(A); }

FK_ROPE128(rms_rope_d128_xh_fh_s, 0, 0, true)
FK_ROPE128(rms_rope_d128_xh_fb_s, 0, 1, true)
FK_ROPE128(rms_rope_d128_xb_fh_s, 1, 0, true)
FK_ROPE128(rms_rope_d128_xb_fb_s, 1, 1, true)
FK_ROPE128(rms_rope_d128_xh_fh_i, 0, 0, false)
FK_ROPE128(rms_rope_d128_xh_fb_i, 0, 1, false)
FK_ROPE128(rms_rope_d128_xb_fh_i, 1, 0, false)
FK_ROPE128(rms_rope_d128_xb_fb_i, 1, 1, false)

// ===================== head dim 64 的向量版（2026-12-14） =====================
// 算法和上面的 d64 版（kitchen 的 rms_rope_kernel）相同、逐位元相同；只改讀寫與分工：半個 wave（16 lanes）做一列、一個 wave
// 同時做兩列（lanes 0～15、16～31），lane l 一次讀 x[4l..4l+3]（8 bytes，一列 128 bytes 一次讀完）。每列固定的指令
// （平方和的歸約、rsq、廣播）兩列共用一份。一個 wave 連續處理 rpw 列；scale 每個 wave 讀一次，freqs 在列的 freqs
// 位置沒變時（同一個 token 的各個頭）不重讀。H3 影片 VAE 的形狀（[4,1797,32,64]、rot_dim 48、原地）原本約 200 GB/s。
//   - 平方和：kitchen 的 thread t 持有 x[t]²，依 s＝32,16,8,4,2,1 做 red[t] += red[t+s]。這裡 t＝4l＋e：
//     s＝32 是和 lane l^8 的同一個 e 相加；s＝16,8,4 是 lane 的 xor 4,2,1；s＝2、1 在同一個 lane 裡：(e0＋e2)＋(e1＋e3)。
//     xor 8 以下都不出半個 wave。l＝0 的結合順序和 kitchen 的樹根相同（加法可交換）。
//   - rrms、正規化、旋轉、rot_dim 之後的尾段：同上面的 d64 版（rcp_iflag(64)、v_rsq_f32 不縮放、x × (rrms × scale) 等）。
// 限制（其他情況由 Python 端用上面的 d64 版）：最後一維連續、每列的起點 8 bytes 對齊；split half 的 rot_dim 是 8 的倍數
// （一個 lane 的 4 個元素在同一側、夥伴也在同一個 lane）；交錯的 rot_dim 偶數即可。

// combine 的同值版：fa、fb 是從 freqs（型別 FC）讀出來的，rnd<FC> 是恆等；x 的型別和 freqs 相同時 xa、xb（已捨入成 T）
// 的 rnd<FC> 也是恆等。原本的寫法 rnd 用 asm volatile，編譯器刪不掉，這裡直接省略（結果相同）。
// 已經是 T 的值（捨入過）轉成 16 位元：直接轉（精確），不再做 round_f16 的 asm（bits16 是給還沒捨入成 T 的值用的）
template <int TC> __device__ __forceinline__ uint32_t bits16x(float v) {
    if (TC == 0) return (uint32_t)__half_as_ushort(__float2half_rn(v));
    return __float_as_uint(v) >> 16;
}

template <int FC, bool XSAME> __device__ __forceinline__ float combine_v(float fa, float xa, float fb, float xb) {
    const float pa = rnd<FC>(fa * (XSAME ? xa : rnd<FC>(xa)));
    return rnd<FC>(pa + fb * (XSAME ? xb : rnd<FC>(xb)));
}

template <int TC, int FC, bool SPLIT> __device__ __forceinline__ uint32_t rot_pair_v(int d, int half, float n0, float n1,
                                                                                    float p0, float p1, const float* fr) {
    constexpr bool XS = TC == FC;
    float o0, o1;
    if (SPLIT) {
        if (d < half) {
            o0 = combine_v<FC, XS>(fr[0], n0, fr[1], p0);
            o1 = combine_v<FC, XS>(fr[2], n1, fr[3], p1);
        } else {
            o0 = combine_v<FC, XS>(fr[1], n0, fr[0], p0);
            o1 = combine_v<FC, XS>(fr[3], n1, fr[2], p1);
        }
    } else {
        o0 = combine_v<FC, XS>(fr[0], n0, fr[1], n1);
        o1 = combine_v<FC, XS>(fr[2], n0, fr[3], n1);
    }
    if (XS) return bits16x<TC>(o0) | (bits16x<TC>(o1) << 16);      // o 已捨入成 FC＝T
    return bits16<TC>(o0) | (bits16<TC>(o1) << 16);
}

__device__ __forceinline__ float sumsq64h(const float* x, int lane) {
    float s[4];
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float q = x[e] * x[e];                               // contract off：平方各自捨入
        s[e] = q + __shfl_xor(q, 8, 32);                           // s＝32：x[t]² ＋ x[t+32]²
    }
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {                        // s＝16,8,4
        #pragma unroll
        for (int e = 0; e < 4; ++e) s[e] = s[e] + __shfl_xor(s[e], off, 32);
    }
    const float r = (s[0] + s[2]) + (s[1] + s[3]);                 // s＝2，再 s＝1
    return __shfl(r, lane & 16, 32);                               // 各半個 wave 的 l＝0
}

template <int TC, int FC, bool SPLIT>
__device__ __forceinline__ void one64h(uint2 u, const float* sc, const float* fr, const Rope128Args& A,
                                       void* out, long long ooff, int lane, bool valid) {
    const int rot = A.rot, half = rot >> 1;
    const float x[4] = {lo16<TC>(u.x), hi16<TC>(u.x), lo16<TC>(u.y), hi16<TC>(u.y)};
    const float rr = __builtin_amdgcn_rsqf(__builtin_fmaf(sumsq64h(x, lane), rcp_iflag(64.0f), A.eps));
    const int l = lane & 15, d = 4 * l;
    float n[4];
    #pragma unroll
    for (int e = 0; e < 4; ++e) n[e] = rnd<TC>(x[e] * (rr * sc[e]));
    float p[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (SPLIT) {                                                   // 夥伴：d < half → d + half，否則 d − half（全部 lane 都做 shuffle）
        const uint32_t N0 = bits16x<TC>(n[0]) | (bits16x<TC>(n[1]) << 16);   // n 已捨入成 T
        const uint32_t N1 = bits16x<TC>(n[2]) | (bits16x<TC>(n[3]) << 16);
        const int pd = d < rot ? (d < half ? d + half : d - half) : d;
        const int src = (lane & 16) | (pd >> 2);
        const uint32_t P0 = (uint32_t)__shfl((int)N0, src, 32), P1 = (uint32_t)__shfl((int)N1, src, 32);
        p[0] = lo16<TC>(P0); p[1] = hi16<TC>(P0); p[2] = lo16<TC>(P1); p[3] = hi16<TC>(P1);
    }
    uint32_t w0, w1;
    if (d < rot) w0 = rot_pair_v<TC, FC, SPLIT>(d, half, n[0], n[1], p[0], p[1], fr);
    else w0 = bits16_mul<TC>(x[0] * rr, sc[0]) | (bits16_mul<TC>(x[1] * rr, sc[1]) << 16);
    if (d + 2 < rot) w1 = rot_pair_v<TC, FC, SPLIT>(d + 2, half, n[2], n[3], p[2], p[3], fr + 4);
    else w1 = bits16_mul<TC>(x[2] * rr, sc[2]) | (bits16_mul<TC>(x[3] * rr, sc[3]) << 16);
    if (valid) ((uint2*)((uint16_t*)out + ooff))[l] = make_uint2(w0, w1);
}

template <int TC, int FC, bool SPLIT>
__device__ __forceinline__ void body64h(const Rope128Args& A) {
    const int lane = threadIdx.x & 31, h = lane >> 4, d = 4 * (lane & 15);
    long long row = ((long long)blockIdx.x * 8 + (threadIdx.x >> 5)) * A.rpw;
    if (row >= A.rows) return;                                     // 整個 wave 一起離開（rpw 是偶數）
    const long long rend = row + A.rpw < A.rows ? row + A.rpw : A.rows;
    float qsc[4], ksc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        qsc[e] = ld_scale(A.qs, d + e, A.s_code);
        if (A.has_k) ksc[e] = ld_scale(A.ks, d + e, A.s_code);
    }
    long long r = row + h;                                         // 這半個 wave 的列
    long long i2 = r % A.dim2;
    long long t = r / A.dim2;
    long long i1 = t % A.dim1, ib = t / A.dim1;
    long long fprev = -1;
    float fr[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (; row < rend; row += 2, r += 2) {
        const bool valid = r < rend;
        const long long xoff = ib * A.sx_b + i1 * A.sx_d1 + i2 * A.sx_d2;
        const long long ooff = ib * A.so_b + i1 * A.so_d1 + i2 * A.so_d2;
        uint2 qv = make_uint2(0u, 0u), kv = make_uint2(0u, 0u);
        if (valid) {
            qv = ((const uint2*)((const uint16_t*)A.q + xoff))[lane & 15];
            if (A.has_k) kv = ((const uint2*)((const uint16_t*)A.k + xoff))[lane & 15];
            const long long frow = (A.fb == 1 ? 0 : ib) * A.sf_b + (A.fd1 == 1 ? 0 : i1) * A.sf_d1 +
                                   (A.fd2 == 1 ? 0 : i2) * A.sf_d2;
            if (frow != fprev) {
                fprev = frow;
                if (d < A.rot) load_freqs<FC, SPLIT>(A, frow, d, fr);
                if (d + 2 < A.rot) load_freqs<FC, SPLIT>(A, frow, d + 2, fr + 4);
            }
        }
        one64h<TC, FC, SPLIT>(qv, qsc, fr, A, A.qo, ooff, lane, valid);
        if (A.has_k) one64h<TC, FC, SPLIT>(kv, ksc, fr, A, A.ko, ooff, lane, valid);
        i2 += 2;                                                   // 下一列（兩列之後）
        while (i2 >= A.dim2) { i2 -= A.dim2; if (++i1 == A.dim1) { i1 = 0; ++ib; } }
    }
}

#define FK_ROPE64V(name, TC, FC, SPLIT) \
    extern "C" __global__ __launch_bounds__(256) void name(Rope128Args A) { body64h<TC, FC, SPLIT>(A); }

FK_ROPE64V(rms_rope_d64v_xh_fh_s, 0, 0, true)
FK_ROPE64V(rms_rope_d64v_xh_fb_s, 0, 1, true)
FK_ROPE64V(rms_rope_d64v_xb_fh_s, 1, 0, true)
FK_ROPE64V(rms_rope_d64v_xb_fb_s, 1, 1, true)
FK_ROPE64V(rms_rope_d64v_xh_fh_i, 0, 0, false)
FK_ROPE64V(rms_rope_d64v_xh_fb_i, 0, 1, false)
FK_ROPE64V(rms_rope_d64v_xb_fh_i, 1, 0, false)
FK_ROPE64V(rms_rope_d64v_xb_fb_i, 1, 1, false)
