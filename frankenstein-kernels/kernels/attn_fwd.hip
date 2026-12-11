// attn_fwd.hip - 注意力前向（FlashAttention-2 式，一般精度）：gfx1201 的 WMMA（f16／bf16）
// 本檔由 Claude（AI）撰寫，2026-12-03。
//
//   O = softmax(scale · Q·Kᵀ) · V，每個 (batch, 頭) 獨立；不帶 mask、不是 causal、不帶 dropout；head dim 128 或 64
//   （64：*_d64，12-03 加的，sdxl 用）。
//   q、k、v、o 是 (B, H, S, D) 的邏輯形狀，任意的 batch／頭／序列 stride（元素為單位，須為 8 的倍數），最後一維連續。
//   kv 的長度任意（≥ 1；不滿一塊的部分遮掉），所以交叉注意力（kv 短）也可以用。
//   累加（QK、PV）與 softmax 用 f32；P 轉成輸入的型別（f16 或 bf16，就近取偶）再做 PV；輸出就近取偶。
//   attn_fwd_bf16_pf16（實驗，12-03）：bf16 輸入，QK 照 bf16，P 改成 f16（就近取偶），
//   V 在搬進 LDS 時轉成 f16，PV 用 f16 的 WMMA。P 的尾數 7 → 10 位元；V 在 f16 的正規範圍（|v| 6.1e-5～65504）內轉換
//   是精確的，更小的變成次正規數（絕對誤差 ≤ 2^-25），超過 65504 的飽和在 ±65504（朝零捨入）。
//   P 的模式（12-08，模板參數 PM；原本的進入點都是 PM_ROUND，機器碼不變）：
//   * *_px（PM_OFFSET，P 是 f16 時）：exp2 之後先乘 2^15 再轉 f16、列總和也加乘過的值。P 是相對這一塊最大值的
//     0～1，相對最大值不到 2^-14 的在 f16 是次正規數（間隔固定 2^-24，越小相對誤差越大），不到 2^-25 的變成 0；
//     乘 2^15 之後低到 2^-29 都是正規數。乘的是 2 的冪：P、列總和、PV 的累加都剛好是原本的 2^15 倍，acc ÷ l 不變；
//     沒有 P 落在 f16 次正規數的列，輸出和 PM_ROUND 逐位元相同。最大的 P＝32768，f16 放得下。
//   * attn_fwd_bf16_ptrunc（PM_TRUNC，只供測試）：bf16 的 P 朝零捨入（直接截掉低 16 位），列總和用截斷前的 f32。
//     這是 PyTorch 的 SDPA（AOTriton）在 bf16 上的做法（12-08 量的），權重整體小約 0.26%；用來做 A/B。
//
// 做法（跟誰學的）：
// - FlashAttention-2（Tri Dao 等）的前向：K、V 一塊一塊走過去，每列維持最大值 m 與總和 l（online softmax，
//   Milakov & Gimelshein 2018）。
// - gfx1201 上的排列沿用 Llama-Frankenstein（https://github.com/overdoingism/llama-Frankenstein）的 fp8 prefill 注意力（MIT；這裡自己重寫成 f16／bf16）：
//   * 算 Sᵀ＝K·Qᵀ（A＝K 從 LDS 讀，B＝Qᵀ 放在暫存器）。WMMA 16×16×16 的結果排列是「lane l 拿 query l%16、
//     key (l/16)·8＋0..7」，正好是 Oᵀ += Vᵀ·Pᵀ 的 B 運算元要的排列，P 不用經過 LDS。
//   * 每列最大值：每個 lane 先取自己的 32 個值，再和 lane l^16 合併一次；列總和每個 lane 自己累加，最後才合併。
//   * 最大值沒變（這個 wave 的 alpha 全是 1）時跳過 O 的縮放：乘 1 不改變數值，結果和每次都乘相同。
//   * 迴圈的 barrier 只等 LDS（global 讀的都是唯讀的輸入）。
// - Vᵀ 進 LDS 用 gfx12 的 global_load_tr_b128（12-03 實測：每 8 個 lane 一組，第 i 個 lane 拿到同組 8 個 lane 各自
//   讀的 8 個元素的第 i 個），讀進來就是「一個 d、8 個連續的 key」，再整塊 16 bytes 寫進 LDS。
// - 下一塊的 K、V 在算這一塊時先讀進暫存器（單一 LDS 緩衝，每塊兩個 barrier）。整塊時的位址每塊只算一次（見 load_tile）。
//
// LDS（D＝128）：K 64 列 × (128＋8) 個元素、Vᵀ 128 列 × (64＋8) 個元素，共 35.8 KB；列的 padding 讓 ds_load_b128 不撞 bank。
// D＝64：K 64 列 × (64＋8)、Vᵀ 64 列 × (64＋8)，共 18 KB。
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

constexpr int KT = 64;        // 每塊的 key 數
constexpr int QB = 16;        // 每個 wave 的 query 數
constexpr int VS = KT + 8;    // Vᵀ 在 LDS 裡每列的元素數（144 bytes）
// head dim D 是模板參數；K 在 LDS 裡每列 D＋8 個元素（D＝128：272 bytes）

typedef _Float16 v8h __attribute__((ext_vector_type(8)));
typedef __bf16 v8b __attribute__((ext_vector_type(8)));
typedef __fp16 v8p __attribute__((ext_vector_type(8)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef uint32_t v4u __attribute__((ext_vector_type(4)));
typedef uint32_t v8u __attribute__((ext_vector_type(8)));

template <bool BF>
__device__ __forceinline__ v8f wmma(v4u a, v4u b, v8f c) {
    if constexpr (BF) {
        return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(v8b, a), __builtin_bit_cast(v8b, b), c);
    } else {
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(v8h, a), __builtin_bit_cast(v8h, b), c);
    }
}

// P 的模式（見檔頭）
constexpr int PM_ROUND = 0;     // 就近取偶（原本的做法）
constexpr int PM_OFFSET = 1;    // f16 的 P 先乘 2^15
constexpr int PM_TRUNC = 2;     // bf16 的 P 朝零捨入（只供測試，照 AOTriton）
constexpr float P_OFFSET = 32768.0f;

// 8 個 f32 → 8 個 16 位元（就近取偶；TRUNC：bf16 朝零捨入）。bf16 的 P 沒有 NaN（exp2 的結果在 [0, 1]），用兩條指令的捨入。
template <bool BF, bool TRUNC = false>
__device__ __forceinline__ v4u pack_p(v8f p) {
    v4u r;
    if constexpr (BF) {
        // 整個向量一起 bit_cast：對單一元素 bit_cast（__builtin_bit_cast(uint32_t, p[i])）這版 clang 會讀到第 0 個元素
        const v8u u = __builtin_bit_cast(v8u, p);
        v8u h;
        if constexpr (TRUNC) h = u;
        else h = u + 0x7fffu + ((u >> 16) & 1u);
#pragma unroll
        for (int i = 0; i < 4; ++i) r[i] = __builtin_amdgcn_perm(h[2 * i + 1], h[2 * i], 0x07060302u);
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const _Float16 a = (_Float16)p[2 * i], b = (_Float16)p[2 * i + 1];
            r[i] = (uint32_t)__builtin_bit_cast(uint16_t, a) | ((uint32_t)__builtin_bit_cast(uint16_t, b) << 16);
        }
    }
    return r;
}

// 輸出用（可能有 NaN／inf）：照 IEEE 的就近取偶
template <bool BF>
__device__ __forceinline__ v4u pack_out(v8f x) {
    v4u r;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint16_t a, b;
        if constexpr (BF) {
            a = __builtin_bit_cast(uint16_t, (__bf16)x[2 * i]);
            b = __builtin_bit_cast(uint16_t, (__bf16)x[2 * i + 1]);
        } else {
            a = __builtin_bit_cast(uint16_t, (_Float16)x[2 * i]);
            b = __builtin_bit_cast(uint16_t, (_Float16)x[2 * i + 1]);
        }
        r[i] = (uint32_t)a | ((uint32_t)b << 16);
    }
    return r;
}

// 8 個 bf16 → 8 個 f16（attn_fwd_bf16_pf16 的 V）：bf16 左移 16 位就是 f32，再用 v_cvt_pk_rtz_f16_f32 兩個一組轉。
// f16 的正規範圍內 bf16 的 8 位有效位數放得下，轉換精確、和捨入方式無關；朝零捨入讓溢位飽和在 ±65504（不變成 inf）。
typedef float v4f __attribute__((ext_vector_type(4)));
typedef _Float16 v2h __attribute__((ext_vector_type(2)));
__device__ __forceinline__ v4u bf16_to_f16(v4u x) {
    const v4f lo = __builtin_bit_cast(v4f, x << 16);             // 整個向量一起 bit_cast（見 pack_p 的註解）
    const v4f hi = __builtin_bit_cast(v4f, x & 0xffff0000u);
    v4u r;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const v2h p = __builtin_bit_cast(v2h, __builtin_amdgcn_cvt_pkrtz(lo[i], hi[i]));
        r[i] = __builtin_bit_cast(uint32_t, p);
    }
    return r;
}

__device__ __forceinline__ float xor16(float x) {      // lane l 拿 lane l^16 的值
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(__builtin_bit_cast(int, x), __builtin_bit_cast(int, x),
                                                                  0x76543210, 0xfedcba98, false, false));
}

__device__ __forceinline__ void lds_barrier() {          // 只排序 LDS 的存取（輸入是唯讀的 global）
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

__device__ __forceinline__ v4u load_tr(const uint16_t* p) {
    const v8p v = __builtin_amdgcn_global_load_tr_b128_v8f16((__attribute__((address_space(1))) v8p*)p);
    return __builtin_bit_cast(v4u, v);
}

// 兩次矩陣乘的排程：QK 以 kd、PV 以 j 為外圈（4／8 個互不相依的累加），用 sched_group_barrier 讓 LDS 讀取先發
// 兩組（8 個）再和 WMMA 交錯（做法學 Llama-Frankenstein 的 fp8 注意力）。不排的話編譯器每個 WMMA 前都等 LDS 讀完（12-03 看組語），
// wan 自注意力 28.2 → 26.1 ms；累加順序不變，結果和不排時逐位元相同（12-03 實測）。
template <int NDS, int NMM>
__device__ __forceinline__ void sched_ds_mm() {          // DS 讀 8 個，(WMMA 4、DS 4)×6，WMMA 8
    __builtin_amdgcn_sched_group_barrier(0x100, 8, 0);
#pragma unroll
    for (int r = 0; r < (NDS - 8) / 4; ++r) {
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 4, 0);
    }
    __builtin_amdgcn_sched_group_barrier(0x008, NMM - (NDS - 8), 0);
}

// BF：輸入是 bf16；PF16（只在 BF 時有意義）：P、V 用 f16 做 PV；D：head dim（128 或 64）；PM：P 的模式（見檔頭）。
template <bool BF, bool PF16, int NW, int D, int PM = PM_ROUND>
__device__ __forceinline__ void attn_fwd(const uint16_t* __restrict__ q, const uint16_t* __restrict__ k,
                                         const uint16_t* __restrict__ v, uint16_t* __restrict__ o, int sq, int skv,
                                         long long qsb, long long qsh, long long qss, long long ksb, long long ksh,
                                         long long kss, long long vsb, long long vsh, long long vss, long long osb,
                                         long long osh, long long oss, float c) {
    constexpr int KS = D + 8;
    __shared__ __attribute__((aligned(16))) uint16_t Ks[KT * KS];
    __shared__ __attribute__((aligned(16))) uint16_t Vt[D * VS];
    constexpr bool PVBF = BF && !PF16;                   // PV 的 WMMA 型別
    static_assert(PM != PM_OFFSET || !PVBF, "the exponent offset is for an f16 P");
    static_assert(PM != PM_TRUNC || PVBF, "truncation is for a bf16 P");
    constexpr int NT = NW * 32;
    constexpr int KCR = D / 8;                           // K 每列幾個 16-byte 片段
    constexpr int KSH = __builtin_ctz(KCR);              // 位移與遮罩（D＝128 時和原本的 >>4、&15 相同）
    constexpr int NKC = KT * KCR / NT;                   // 每個 thread 每塊搬幾個 K 的 16-byte 片段
    constexpr int NVB = (KT / 16) * (D / 16) / NW;      // 每個 wave 每塊做幾次 16×16 的 Vᵀ 轉置讀取
    static_assert(NKC * NT == KT * KCR && NVB * NW == (KT / 16) * (D / 16), "tile split");
    static_assert((D / 16) % NVB == 0, "a wave's V blocks stay in one key block");

    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int h = blockIdx.y, b = blockIdx.z;
    const int tq = (blockIdx.x * NW + w) * QB + (lane & 15);
    const int tqc = min(tq, sq - 1);
    const uint16_t* qb = q + b * qsb + h * qsh;
    const uint16_t* kb = k + b * ksb + h * ksh;
    const uint16_t* vb = v + b * vsb + h * vsh;

    // Qᵀ（B 運算元）：lane 拿 query tqc 的 d＝kd·16＋(lane/16)·8＋0..7
    v4u qa[D / 16];
#pragma unroll
    for (int kd = 0; kd < D / 16; ++kd) qa[kd] = *(const v4u*)(qb + tqc * qss + kd * 16 + (lane >> 4) * 8);

    v8f acc[D / 16];                                     // Oᵀ：lane 拿 query lane%16 的 d＝i·16＋(lane/16)·8＋0..7
#pragma unroll
    for (int i = 0; i < D / 16; ++i) acc[i] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
    float m = -INFINITY, l = 0.f;

    // 搬運的分工
    // K：片段 cc＝tid＋i·NT，列＝cc/KCR，第 cc%KCR 個 16 bytes（每 KCR 個 lane 讀一整列；KCR＝D/8）。
    // Vᵀ：wave w 做 key 塊 kbk＝(w·NVB)/(D/16)、d 塊 (w·NVB)%(D/16)＋0..NVB−1；lane 給的位址是
    //     key＝kbk·16＋lane%8＋8·(lane/16)、d＝d塊·16＋8·((lane/8)%2)，拿回來的是 d＝d塊·16＋lane%16、
    //     key＝kbk·16＋8·(lane/16)＋0..7，寫到 Vt[d][key..key+7]。
    const int vkb = (w * NVB) / (D / 16), vdb0 = (w * NVB) % (D / 16);
    const int vrow = vkb * 16 + (lane & 7) + 8 * (lane >> 4);
    const int vcol = 8 * ((lane >> 3) & 1);
    // 整塊時的位址（2026-12-08）：這一塊第一列的位址（整個 workgroup 一致）每塊算一次，再加上迴圈外算好的
    // 每個 lane 的 32 位元位元組偏移。原本每塊每個 lane 都重算夾住的 64 位元位址（約 50 條 VALU，含 15 條整數乘法）。
    // 讀進來的資料相同，結果逐位元相同；不滿的最後一塊、或 stride 大到偏移放不進 32 位元時照原本的寫法。
    uint32_t koffb[NKC], voffb[NVB];
#pragma unroll
    for (int i = 0; i < NKC; ++i) {
        const int cc = tid + i * NT;
        koffb[i] = (uint32_t)(((long long)(cc >> KSH) * kss + (cc & (KCR - 1)) * 8) * 2);
    }
#pragma unroll
    for (int i = 0; i < NVB; ++i) voffb[i] = (uint32_t)(((long long)vrow * vss + (vdb0 + i) * 16 + vcol) * 2);
    const bool off32 = kss <= (1 << 24) && vss <= (1 << 24);    // 偏移 ≤ 63·2^24·2 B＋D·2 B，放得進 32 位元
    v4u kr[NKC], vr[NVB];
    auto load_tile = [&](int t) {
        const int k0 = t * KT;
        if (off32 && k0 + KT <= skv) {                   // 整塊（整個 workgroup 一致的分支）
            const char* kt = (const char*)(kb + (long long)k0 * kss);
            const char* vt = (const char*)(vb + (long long)k0 * vss);
#pragma unroll
            for (int i = 0; i < NKC; ++i) kr[i] = *(const v4u*)(kt + koffb[i]);
#pragma unroll
            for (int i = 0; i < NVB; ++i) vr[i] = load_tr((const uint16_t*)(vt + voffb[i]));
            return;
        }
#pragma unroll
        for (int i = 0; i < NKC; ++i) {
            const int cc = tid + i * NT;
            const int row = min(k0 + (cc >> KSH), skv - 1);
            kr[i] = *(const v4u*)(kb + row * kss + (cc & (KCR - 1)) * 8);
        }
        const int row = min(k0 + vrow, skv - 1);
#pragma unroll
        for (int i = 0; i < NVB; ++i) vr[i] = load_tr(vb + row * vss + (vdb0 + i) * 16 + vcol);
    };
    auto store_tile = [&]() {
#pragma unroll
        for (int i = 0; i < NKC; ++i) {
            const int cc = tid + i * NT;
            *(v4u*)&Ks[(cc >> KSH) * KS + (cc & (KCR - 1)) * 8] = kr[i];
        }
#pragma unroll
        for (int i = 0; i < NVB; ++i)
            *(v4u*)&Vt[((vdb0 + i) * 16 + (lane & 15)) * VS + vkb * 16 + 8 * (lane >> 4)] =
                (BF && PF16) ? bf16_to_f16(vr[i]) : vr[i];
    };

    const int ntile = (skv + KT - 1) / KT;
    load_tile(0);
    for (int t = 0; t < ntile; ++t) {
        if (t > 0) lds_barrier();                        // 上一塊大家都讀完了
        store_tile();
        if (t + 1 < ntile) load_tile(t + 1);             // 下一塊在算這一塊時讀進暫存器
        lds_barrier();                                   // 這一塊在 LDS 裡了

        // Sᵀ＝K·Qᵀ：s[j] 是 key j·16..j·16+15 × 這個 wave 的 16 個 query
        v8f s[KT / 16];
#pragma unroll
        for (int j = 0; j < KT / 16; ++j) s[j] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int kd = 0; kd < D / 16; ++kd)
#pragma unroll
            for (int j = 0; j < KT / 16; ++j) {
                const v4u a = *(const v4u*)&Ks[(j * 16 + (lane & 15)) * KS + kd * 16 + (lane >> 4) * 8];
                s[j] = wmma<BF>(a, qa[kd], s[j]);
            }
        sched_ds_mm<(KT / 16) * (D / 16), (KT / 16) * (D / 16)>();
        if (t * KT + KT > skv) {                         // 最後一塊不滿：多出的 key 不算（整個 workgroup 一致的分支）
#pragma unroll
            for (int j = 0; j < KT / 16; ++j)
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    if (t * KT + j * 16 + (lane >> 4) * 8 + e >= skv) s[j][e] = -INFINITY;
        }

        // online softmax（log2 域；c＝scale·log2e＞0）
        float mt = -INFINITY;
#pragma unroll
        for (int j = 0; j < KT / 16; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) mt = fmaxf(mt, s[j][e]);
        mt = fmaxf(mt, xor16(mt));
        const float mn = fmaxf(m, mt * c);
        const float alpha = __builtin_amdgcn_exp2f(m - mn);       // 第一塊：exp2(−inf)＝0
        m = mn;
        float ls = 0.f;
        v4u pb[KT / 16];
#pragma unroll
        for (int j = 0; j < KT / 16; ++j) {
            v8f p;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                p[e] = __builtin_amdgcn_exp2f(fmaf(s[j][e], c, -mn));
                if constexpr (PM == PM_OFFSET) p[e] *= P_OFFSET;   // 2 的冪：精確；l 也加乘過的值
                ls += p[e];
            }
            pb[j] = pack_p<PVBF, PM == PM_TRUNC>(p);
        }
        l = l * alpha + ls;
        if (__builtin_amdgcn_ballot_w32(alpha != 1.f)) {          // 這個 wave 有某個 query 的最大值變了
#pragma unroll
            for (int i = 0; i < D / 16; ++i) acc[i] *= alpha;
        }

        // Oᵀ += Vᵀ·Pᵀ
#pragma unroll
        for (int j = 0; j < KT / 16; ++j)
#pragma unroll
            for (int i = 0; i < D / 16; ++i) {
                const v4u a = *(const v4u*)&Vt[(i * 16 + (lane & 15)) * VS + j * 16 + (lane >> 4) * 8];
                acc[i] = wmma<PVBF>(a, pb[j], acc[i]);
            }
        sched_ds_mm<(KT / 16) * (D / 16), (KT / 16) * (D / 16)>();
    }

    l += xor16(l);
    if (tq >= sq) return;
    uint16_t* ob = o + b * osb + h * osh + tq * oss + (lane >> 4) * 8;
#pragma unroll
    for (int i = 0; i < D / 16; ++i) {
        v8f x;
#pragma unroll
        for (int e = 0; e < 8; ++e) x[e] = acc[i][e] / l;
        *(v4u*)(ob + i * 16) = pack_out<BF>(x);
    }
}

}  // namespace

#define ATTN_ARGS                                                                                                    \
    const uint16_t *__restrict__ q, const uint16_t *__restrict__ k, const uint16_t *__restrict__ v,                   \
        uint16_t *__restrict__ o, int sq, int skv, long long qsb, long long qsh, long long qss, long long ksb,         \
        long long ksh, long long kss, long long vsb, long long vsh, long long vss, long long osb, long long osh,       \
        long long oss, float c
#define ATTN_PASS q, k, v, o, sq, skv, qsb, qsh, qss, ksb, ksh, kss, vsb, vsh, vss, osb, osh, oss, c

// 每個 workgroup 8 個 wave（128 個 query）。4 個 wave 的版本 12-03 量過比較慢（wan 36.5 對 28.5 ms，排程前），沒有留。
extern "C" __global__ void __launch_bounds__(256) attn_fwd_f16(ATTN_ARGS) { attn_fwd<false, false, 8, 128>(ATTN_PASS); }
extern "C" __global__ void __launch_bounds__(256) attn_fwd_bf16(ATTN_ARGS) { attn_fwd<true, false, 8, 128>(ATTN_PASS); }
extern "C" __global__ void __launch_bounds__(256) attn_fwd_bf16_pf16(ATTN_ARGS) { attn_fwd<true, true, 8, 128>(ATTN_PASS); }
// head dim 64（12-03）
extern "C" __global__ void __launch_bounds__(256) attn_fwd_f16_d64(ATTN_ARGS) { attn_fwd<false, false, 8, 64>(ATTN_PASS); }
extern "C" __global__ void __launch_bounds__(256) attn_fwd_bf16_d64(ATTN_ARGS) { attn_fwd<true, false, 8, 64>(ATTN_PASS); }
extern "C" __global__ void __launch_bounds__(256) attn_fwd_bf16_pf16_d64(ATTN_ARGS) { attn_fwd<true, true, 8, 64>(ATTN_PASS); }

// 12-08：P 的指數偏移（_px，f16 的 P）與照 AOTriton 截斷 bf16 的 P（_ptrunc，只供測試）；見檔頭
extern "C" __global__ void __launch_bounds__(256) attn_fwd_f16_px(ATTN_ARGS) { attn_fwd<false, false, 8, 128, PM_OFFSET>(ATTN_PASS); }
extern "C" __global__ void __launch_bounds__(256) attn_fwd_bf16_pf16_px(ATTN_ARGS) { attn_fwd<true, true, 8, 128, PM_OFFSET>(ATTN_PASS); }
extern "C" __global__ void __launch_bounds__(256) attn_fwd_f16_px_d64(ATTN_ARGS) { attn_fwd<false, false, 8, 64, PM_OFFSET>(ATTN_PASS); }
extern "C" __global__ void __launch_bounds__(256) attn_fwd_bf16_pf16_px_d64(ATTN_ARGS) { attn_fwd<true, true, 8, 64, PM_OFFSET>(ATTN_PASS); }
extern "C" __global__ void __launch_bounds__(256) attn_fwd_bf16_ptrunc(ATTN_ARGS) { attn_fwd<true, false, 8, 128, PM_TRUNC>(ATTN_PASS); }
