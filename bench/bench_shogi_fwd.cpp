// ビルド: python3 ../dragster.py -o bench_shogi_fwd shogi_fwd.dsr ../examples/nn_nnue.dsr bench_shogi_fwd.cpp && ./bench_shogi_fwd
// 合成データのみ（重み・局面の値はこのファイルで乱数生成）。整数は完全一致で照合してから測る。
// NNUE 順伝播 512x2-16-32: Dragster vs C++
#include <immintrin.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
extern "C" {
int32_t fwd_dense(const int16_t*, const int16_t*, const int8_t*, const int32_t*, const int8_t*, const int32_t*, const int8_t*, int32_t, int32_t*, int32_t*);
int32_t fwd_sparse(const int16_t*, const int16_t*, const int8_t*, const int32_t*, const int8_t*, const int32_t*, const int8_t*, int32_t, int32_t*, int32_t*, const int32_t*, int32_t*);
void nnue_forward_vnni512(const int16_t*, const int16_t*, int32_t, const int8_t*, const int32_t*, const int8_t*, const int32_t*, const int8_t*, int32_t,
                          uint8_t*, int32_t*, uint8_t*, int32_t*, uint8_t*, int32_t*);
}
constexpr int W = 512, L1 = 16, L2 = 32, IN = 2 * W;
template <class T> T* A(size_t n) { T* p = (T*)aligned_alloc(64, (n * sizeof(T) + 63) / 64 * 64); memset(p, 0, (n * sizeof(T) + 63) / 64 * 64); return p; }
static int clamp127(int v) { return v < 0 ? 0 : v > 127 ? 127 : v; }
// 参照（スカラー）
static int32_t ref_fwd(const int16_t* own, const int16_t* opp, const int8_t* w1, const int32_t* b1, const int8_t* w2, const int32_t* b2, const int8_t* wo, int32_t bo) {
    uint8_t x[IN]; for (int j = 0; j < W; j++) { x[j] = clamp127(own[j]); x[W + j] = clamp127(opp[j]); }
    uint8_t h1[32] = {}, h2[32];
    for (int o = 0; o < L1; o++) { int s = b1[o]; for (int k = 0; k < IN; k++) s += x[k] * w1[o * IN + k]; h1[o] = clamp127(s >> 6); }
    for (int o = 0; o < L2; o++) { int s = b2[o]; for (int k = 0; k < 32; k++) s += h1[k] * w2[o * 32 + k]; h2[o] = clamp127(s >> 6); }
    int s = bo; for (int k = 0; k < 32; k++) s += h2[k] * wo[k]; return s;
}
// ---- C++: Dragster の fwd_sparse と同じ方法（AVX-512 VNNI intrinsics） ----
__attribute__((noinline)) int32_t cpp_sparse_fwd(const int16_t* own, const int16_t* opp, const int8_t* w1t, const int32_t* b1, const int8_t* w2t, const int32_t* b2, const int8_t* wo, int32_t bo) {
    alignas(64) int32_t x[260]; alignas(64) int32_t idx[260];
    for (int k = 0; k < W / 32; k++) {
        __m512i a = _mm512_load_si512(own + k * 32), b = _mm512_load_si512(opp + k * 32);
        __m512i z = _mm512_setzero_si512(), m = _mm512_set1_epi16(127);
        _mm256_store_si256((__m256i*)(x + k * 8), _mm512_cvtepi16_epi8(_mm512_min_epi16(_mm512_max_epi16(a, z), m)));
        _mm256_store_si256((__m256i*)(x + W / 4 + k * 8), _mm512_cvtepi16_epi8(_mm512_min_epi16(_mm512_max_epi16(b, z), m)));
    }
    x[256] = 0;
    int n = 0; const __m512i iota = _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
    for (int g = 0; g < 16; g++) { __m512i v = _mm512_load_si512(x + g * 16); __mmask16 mk = _mm512_test_epi32_mask(v, v);
        _mm512_mask_compressstoreu_epi32(idx + n, mk, _mm512_add_epi32(iota, _mm512_set1_epi32(g * 16))); n += __builtin_popcount(mk); }
    idx[n] = idx[n + 1] = idx[n + 2] = 256;
    __m512i s0 = _mm512_load_si512(b1), s1 = _mm512_setzero_si512(), s2 = s1, s3 = s1;
    for (int t = 0; t < n; t += 4) {
        s0 = _mm512_dpbusd_epi32(s0, _mm512_set1_epi32(x[idx[t]]), _mm512_load_si512(w1t + idx[t] * 64));
        s1 = _mm512_dpbusd_epi32(s1, _mm512_set1_epi32(x[idx[t + 1]]), _mm512_load_si512(w1t + idx[t + 1] * 64));
        s2 = _mm512_dpbusd_epi32(s2, _mm512_set1_epi32(x[idx[t + 2]]), _mm512_load_si512(w1t + idx[t + 2] * 64));
        s3 = _mm512_dpbusd_epi32(s3, _mm512_set1_epi32(x[idx[t + 3]]), _mm512_load_si512(w1t + idx[t + 3] * 64));
    }
    __m512i s = _mm512_add_epi32(_mm512_add_epi32(s0, s1), _mm512_add_epi32(s2, s3));
    s = _mm512_min_epi32(_mm512_max_epi32(_mm512_srai_epi32(s, 6), _mm512_setzero_si512()), _mm512_set1_epi32(127));
    alignas(64) int32_t h[16]; _mm_store_si128((__m128i*)h, _mm512_cvtepi32_epi8(s));
    __m512i a0 = _mm512_load_si512(b2), a1 = _mm512_load_si512(b2 + 16);
    for (int c = 0; c < 4; c++) { __m512i bx = _mm512_set1_epi32(h[c]);
        a0 = _mm512_dpbusd_epi32(a0, bx, _mm512_load_si512(w2t + c * 128)); a1 = _mm512_dpbusd_epi32(a1, bx, _mm512_load_si512(w2t + c * 128 + 64)); }
    a0 = _mm512_min_epi32(_mm512_max_epi32(_mm512_srai_epi32(a0, 6), _mm512_setzero_si512()), _mm512_set1_epi32(127));
    a1 = _mm512_min_epi32(_mm512_max_epi32(_mm512_srai_epi32(a1, 6), _mm512_setzero_si512()), _mm512_set1_epi32(127));
    __m256i h2 = _mm256_set_m128i(_mm512_cvtepi32_epi8(a1), _mm512_cvtepi32_epi8(a0));
    __m256i o = _mm256_dpbusd_epi32(_mm256_setzero_si256(), h2, _mm256_loadu_si256((const __m256i*)wo));
    __m128i q = _mm_add_epi32(_mm256_castsi256_si128(o), _mm256_extracti128_si256(o, 1));
    q = _mm_add_epi32(q, _mm_shuffle_epi32(q, 0x4E)); q = _mm_add_epi32(q, _mm_shuffle_epi32(q, 0xB1));
    return _mm_cvtsi128_si32(q) + bo;
}
using clk = std::chrono::steady_clock;
int main(int argc, char** argv) {
    std::mt19937 g(7);
    int8_t* w1 = A<int8_t>(L1 * IN); int32_t* b1 = A<int32_t>(L1); int8_t* w2 = A<int8_t>(L2 * 32); int32_t* b2 = A<int32_t>(L2); int8_t* wo = A<int8_t>(32);
    for (int i = 0; i < L1 * IN; i++) w1[i] = (int8_t)(g() % 256 - 128);
    for (int i = 0; i < L2 * 32; i++) w2[i] = (i % 32) < L1 ? (int8_t)(g() % 256 - 128) : 0;
    for (int i = 0; i < 32; i++) wo[i] = (int8_t)(g() % 256 - 128);
    for (int i = 0; i < L1; i++) b1[i] = (int)(g() % 20000) - 10000;
    for (int i = 0; i < L2; i++) b2[i] = (int)(g() % 20000) - 10000;
    int32_t bo = 1234;
    int8_t* w1t = A<int8_t>(257 * 64); int8_t* w2t = A<int8_t>(4 * 128);
    for (int c = 0; c < 256; c++) for (int o = 0; o < 16; o++) for (int j = 0; j < 4; j++) w1t[c * 64 + o * 4 + j] = w1[o * IN + 4 * c + j];
    for (int c = 0; c < 4; c++) for (int o = 0; o < 32; o++) for (int j = 0; j < 4; j++) w2t[c * 128 + o * 4 + j] = w2[o * 32 + 4 * c + j];
    int32_t* x = A<int32_t>(272); int32_t* h = A<int32_t>(16); int32_t* idx = A<int32_t>(272); int32_t* iota = A<int32_t>(16);
    for (int i = 0; i < 16; i++) iota[i] = i;
    uint8_t* l1_in = A<uint8_t>(IN); int32_t* l1_sum = A<int32_t>(32); uint8_t* l1_out = A<uint8_t>(32); int32_t* l2_sum = A<int32_t>(32); uint8_t* l2_out = A<uint8_t>(32); int32_t* out = A<int32_t>(16);
    const int NP = 256;
    int16_t* accs = A<int16_t>((size_t)NP * 2 * W);
    for (double dead : {0.0, 0.5, 0.7, 0.85}) {
        // かたまり（4要素）ごとに確率 dead で全部 0 以下、それ以外は要素ごとに半分 0 以下
        for (int p = 0; p < NP; p++) for (int c = 0; c < 2 * W / 4; c++) { bool d = (g() % 1000) < dead * 1000;
            for (int j = 0; j < 4; j++) { int v = d ? -(int)(g() % 300) : ((g() & 1) ? (int)(g() % 160) : -(int)(g() % 300)); accs[(size_t)p * 2 * W + c * 4 + j] = (int16_t)v; } }
        for (int p = 0; p < NP; p++) { const int16_t* own = accs + (size_t)p * 2 * W, *opp = own + W;
            int r = ref_fwd(own, opp, w1, b1, w2, b2, wo, bo);
            int b = fwd_dense(own, opp, w1t, b1, w2t, b2, wo, bo, x, h);
            int c = fwd_sparse(own, opp, w1t, b1, w2t, b2, wo, bo, x, h, iota, idx), d = cpp_sparse_fwd(own, opp, w1t, b1, w2t, b2, wo, bo);
            nnue_forward_vnni512(own, opp, 0, w1, b1, w2, b2, wo, bo, l1_in, l1_sum, l1_out, l2_sum, l2_out, out);
            if (b != r || c != r || d != r || out[0] != r) { printf("MISMATCH p=%d ref=%d dense=%d sparse=%d cpps=%d ex=%d\n", p, r, b, c, d, out[0]); return 1; } }
        printf("-- 0 のかたまり %.0f%% 相当（照合 %d 局面 ok）\n", dead * 100, NP);
        auto run = [&](const char* name, auto fn) { double best = 1e30; volatile int sink = 0;
            for (int rep = 0; rep < 20; rep++) { auto t0 = clk::now(); for (int it = 0; it < 40; it++) for (int p = 0; p < NP; p++) sink = sink + fn(accs + (size_t)p * 2 * W);
                double ns = std::chrono::duration<double, std::nano>(clk::now() - t0).count() / (40.0 * NP); if (ns < best) best = ns; }
            printf("   %-34s %6.1f ns\n", name, best); };
        run("dragster nn_nnue vnni512 (従来)", [&](const int16_t* a) { nnue_forward_vnni512(a, a + W, 0, w1, b1, w2, b2, wo, bo, l1_in, l1_sum, l1_out, l2_sum, l2_out, out); return out[0]; });
        run("dragster 転置 密", [&](const int16_t* a) { return fwd_dense(a, a + W, w1t, b1, w2t, b2, wo, bo, x, h); });
        run("dragster 転置 疎 (vcompress)", [&](const int16_t* a) { return fwd_sparse(a, a + W, w1t, b1, w2t, b2, wo, bo, x, h, iota, idx); });
        run("cpp 転置 疎 (AVX-512 intrinsics)", [&](const int16_t* a) { return cpp_sparse_fwd(a, a + W, w1t, b1, w2t, b2, wo, bo); });
    }
    return 0;
}
