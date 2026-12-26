// ビルド: python3 ../dragster.py -o bench_shogi_acc shogi_acc.dsr bench_shogi_acc.cpp && ./bench_shogi_acc
// 合成データのみ（重み・局面の値はこのファイルで乱数生成）。整数は完全一致で照合してから測る。
// 蓄積値の差分更新・全計算: Dragster vs C++（同じ方法を AVX-512 intrinsics で）
#include <immintrin.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <shogi_acc.dsr>
extern "C" {
void shogi_acc_update(const int16_t*, const int16_t*, int, const int32_t*, int, const int32_t*, int, int16_t*);
void shogi_acc_refresh(const int16_t*, const int16_t*, int, const int32_t*, int, int16_t*);
}

constexpr int W = 512;
constexpr int ROWS = 45 * 1629;  // halfka_hm2

static void cpp_avx512_update(int16_t* out, const int16_t* w, const int* minus, int nm, const int* plus, int np, const int16_t* src) {
    const int16_t* mr[8]; const int16_t* pr[8];
    for (int t = 0; t < nm; t++) mr[t] = &w[(size_t)minus[t] * W];
    for (int t = 0; t < np; t++) pr[t] = &w[(size_t)plus[t] * W];
    for (int j = 0; j < W; j += 32) {
        __m512i a = _mm512_load_si512((const void*)(src + j));
        for (int t = 0; t < nm; t++) a = _mm512_sub_epi16(a, _mm512_load_si512((const void*)(mr[t] + j)));
        for (int t = 0; t < np; t++) a = _mm512_add_epi16(a, _mm512_load_si512((const void*)(pr[t] + j)));
        _mm512_store_si512((void*)(out + j), a);
    }
}
static void cpp_scalar_refresh(int16_t* out, const int16_t* w, const int16_t* bias, const int* idx, int n) {
    // 素朴なスカラー参照（行ごとに全幅を足す）
    std::memcpy(out, bias, sizeof(int16_t) * W);
    for (int i = 0; i < n; i++) {
        const int16_t* row = &w[(size_t)idx[i] * W];
        for (int j = 0; j < W; j++) out[j] = (int16_t)(out[j] + row[j]);
    }
}
static void cpp_avx512_refresh(int16_t* out, const int16_t* w, const int16_t* bias, const int* idx, int n) {
    for (int j = 0; j < W; j += 32) {
        __m512i a = _mm512_load_si512((const void*)(bias + j));
        for (int i = 0; i < n; i++) a = _mm512_add_epi16(a, _mm512_load_si512((const void*)(w + (size_t)idx[i] * W + j)));
        _mm512_store_si512((void*)(out + j), a);
    }
}

static void cpp_avx512_refresh_ro(int16_t* out, const int16_t* w, const int16_t* bias, const int* idx, int n) {
    for (int j = 0; j < W; j += 32) _mm512_store_si512((void*)(out + j), _mm512_load_si512((const void*)(bias + j)));
    for (int i = 0; i < n; i++) {
        const int16_t* r = w + (size_t)idx[i] * W;
        for (int j = 0; j < W; j += 32)
            _mm512_store_si512((void*)(out + j), _mm512_add_epi16(_mm512_load_si512((const void*)(out + j)), _mm512_load_si512((const void*)(r + j))));
    }
}
static void cpp_avx512_refresh_ro_restrict(int16_t* __restrict__ out, const int16_t* __restrict__ w, const int16_t* __restrict__ bias, const int* __restrict__ idx, int n) {
    for (int j = 0; j < W; j += 32) _mm512_store_si512((void*)(out + j), _mm512_load_si512((const void*)(bias + j)));
    for (int i = 0; i < n; i++) {
        const int16_t* r = w + (size_t)idx[i] * W;
        for (int j = 0; j < W; j += 32)
            _mm512_store_si512((void*)(out + j), _mm512_add_epi16(_mm512_load_si512((const void*)(out + j)), _mm512_load_si512((const void*)(r + j))));
    }
}
static void cpp_avx512_refresh_regs(int16_t* out, const int16_t* w, const int16_t* bias, const int* idx, int n) {
    // 手でレジスタに載せた版（C++ の最善）
    __m512i a[W / 32];
    for (int j = 0; j < W / 32; j++) a[j] = _mm512_load_si512((const void*)(bias + 32 * j));
    for (int i = 0; i < n; i++) {
        const int16_t* r = w + (size_t)idx[i] * W;
        for (int j = 0; j < W / 32; j++) a[j] = _mm512_add_epi16(a[j], _mm512_load_si512((const void*)(r + 32 * j)));
    }
    for (int j = 0; j < W / 32; j++) _mm512_store_si512((void*)(out + 32 * j), a[j]);
}
static void cpp_avx512_update_regs(int16_t* out, const int16_t* w, const int* minus, int nm, const int* plus, int np, const int16_t* src) {
    __m512i a[W / 32];
    for (int j = 0; j < W / 32; j++) a[j] = _mm512_load_si512((const void*)(src + 32 * j));
    for (int i = 0; i < nm; i++) { const int16_t* r = w + (size_t)minus[i] * W;
        for (int j = 0; j < W / 32; j++) a[j] = _mm512_sub_epi16(a[j], _mm512_load_si512((const void*)(r + 32 * j))); }
    for (int i = 0; i < np; i++) { const int16_t* r = w + (size_t)plus[i] * W;
        for (int j = 0; j < W / 32; j++) a[j] = _mm512_add_epi16(a[j], _mm512_load_si512((const void*)(r + 32 * j))); }
    for (int j = 0; j < W / 32; j++) _mm512_store_si512((void*)(out + 32 * j), a[j]);
}
using clk = std::chrono::steady_clock;
int main(int argc, char** argv) {
    int pool = argc > 1 ? atoi(argv[1]) : 2000;  // 使う行の数（キャッシュに載る範囲）
    int16_t* w = (int16_t*)aligned_alloc(64, (size_t)ROWS * W * 2);
    int16_t* bias = (int16_t*)aligned_alloc(64, W * 2);
    std::mt19937 rng(1);
    for (size_t i = 0; i < (size_t)ROWS * W; i++) w[i] = (int16_t)(rng() % 200 - 100);
    for (int i = 0; i < W; i++) bias[i] = (int16_t)(rng() % 2000 - 1000);
    std::vector<int> rowpool(pool);
    for (auto& r : rowpool) r = rng() % ROWS;
    // 手ごとの (nm, np): 普通の手 1/1、駒取り 2/2、打ち 1/1
    const int NC = 4096;
    struct Case { int m[3], nm, p[3], np; };
    std::vector<Case> cases(NC);
    for (auto& c : cases) {
        int k = rng() % 10;
        c.nm = k < 7 ? 1 : 2; c.np = c.nm;
        for (int t = 0; t < 3; t++) { c.m[t] = rowpool[rng() % pool]; c.p[t] = rowpool[rng() % pool]; }
    }
    int16_t* a = (int16_t*)aligned_alloc(64, W * 2 * (NC + 1));
    int16_t* b = (int16_t*)aligned_alloc(64, W * 2 * (NC + 1));
    for (int i = 0; i < W; i++) a[i] = b[i] = bias[i];
    // 照合: 連鎖して全部の結果を比べる
    for (int i = 0; i < NC; i++) {
        auto& c = cases[i];
        cpp_avx512_update(a + (size_t)(i + 1) * W, w, c.m, c.nm, c.p, c.np, a + (size_t)i * W);
        acc_update(b + (size_t)i * W, w, c.m, c.nm, c.p, c.np, b + (size_t)(i + 1) * W);
    }
    if (memcmp(a, b, (size_t)W * 2 * (NC + 1))) { puts("MISMATCH update"); return 1; }
    int idx[40]; for (int i = 0; i < 40; i++) idx[i] = rowpool[rng() % pool];
    cpp_scalar_refresh(a, w, bias, idx, 40); acc_refresh(bias, w, idx, 40, b);
    if (memcmp(a, b, W * 2)) { puts("MISMATCH refresh"); return 1; }
    cpp_avx512_refresh(b, w, bias, idx, 40);
    if (memcmp(a, b, W * 2)) { puts("MISMATCH refresh512"); return 1; }

    auto run = [&](const char* name, auto fn) {
        double best = 1e30;
        for (int rep = 0; rep < 15; rep++) {
            auto t0 = clk::now();
            for (int it = 0; it < 50; it++)
                for (int i = 0; i < NC; i++) { fn(i); asm volatile("" ::: "memory"); }
            double ns = std::chrono::duration<double, std::nano>(clk::now() - t0).count() / (50.0 * NC);
            if (ns < best) best = ns;
        }
        printf("%-34s %7.2f ns/call\n", name, best);
    };
    using UF = void (*)(int16_t*, const int16_t*, const int*, int, const int*, int, const int16_t*);
    using DF = void (*)(const int16_t*, const int16_t*, const int*, int, const int*, int, int16_t*);
    using RF = void (*)(int16_t*, const int16_t*, const int16_t*, const int*, int);
    using DRF = void (*)(const int16_t*, const int16_t*, const int*, int, int16_t*);
    static UF volatile u_512 = cpp_avx512_update, u_regs = cpp_avx512_update_regs;
    static DF volatile d_upd = acc_update, d_upd_ro = acc_update_ro;
    static RF volatile r_sc = cpp_scalar_refresh, r_512 = cpp_avx512_refresh, r_ro = cpp_avx512_refresh_ro, r_ror = cpp_avx512_refresh_ro_restrict, r_regs = cpp_avx512_refresh_regs;
    static DRF volatile d_ref = acc_refresh, d_ref_ro = acc_refresh_ro;
    auto R=[&](int16_t* base,int i){return base+(size_t)(i&63)*W;};
    // 照合（行外版）
    for (int i = 0; i < NC; i++) { auto& c = cases[i]; cpp_avx512_update(R(a,i+1), w, c.m, c.nm, c.p, c.np, R(a,i)); acc_update_ro(R(a,i), w, c.m, c.nm, c.p, c.np, R(b,i+1)); if (memcmp(R(a,i+1), R(b,i+1), W*2)) { puts("MISMATCH update_ro"); return 1; } }
    for (int i = 0; i < NC; i++) { auto& c = cases[i]; cpp_avx512_update(R(a,i+1), w, c.m, c.nm, c.p, c.np, R(a,i)); shogi_acc_update(R(a,i), w, W, c.m, c.nm, c.p, c.np, R(b,i+1)); if (memcmp(R(a,i+1), R(b,i+1), W*2)) { puts("MISMATCH shogi_acc_update"); return 1; } }
    shogi_acc_refresh(bias, w, W, idx, 40, b); cpp_scalar_refresh(a, w, bias, idx, 40); if (memcmp(a, b, W*2)) { puts("MISMATCH shogi_acc_refresh"); return 1; }
    acc_refresh_ro(bias, w, idx, 40, b); cpp_scalar_refresh(a, w, bias, idx, 40); if (memcmp(a, b, W*2)) { puts("MISMATCH refresh_ro"); return 1; }
    std::vector<int> ridx(40 * 64); for (auto& r : ridx) r = rowpool[rng() % pool];
    for (int round = 0; round < 2; round++) {
    run("update cpp avx512", [&](int i) { auto& c = cases[i]; u_512(R(a,i+1), w, c.m, c.nm, c.p, c.np, R(a,i)); });
    run("update cpp avx512 regs", [&](int i) { auto& c = cases[i]; u_regs(R(a,i+1), w, c.m, c.nm, c.p, c.np, R(a,i)); });
    run("update dragster", [&](int i) { auto& c = cases[i]; d_upd(R(b,i), w, c.m, c.nm, c.p, c.np, R(b,i+1)); });
    run("update shogi.dsrh (W実行時)", [&](int i) { auto& c = cases[i]; shogi_acc_update(R(b,i), w, W, c.m, c.nm, c.p, c.np, R(b,i+1)); });
    run("update dragster ro", [&](int i) { auto& c = cases[i]; d_upd_ro(R(b,i), w, c.m, c.nm, c.p, c.np, R(b,i+1)); });
    run("refresh40 cpp scalar loop", [&](int i) { r_sc(a, w, bias, &ridx[(i & 63) * 40], 40); });
    run("refresh40 cpp avx512", [&](int i) { r_512(a, w, bias, &ridx[(i & 63) * 40], 40); });
    run("refresh40 cpp avx512 ro", [&](int i) { r_ro(a, w, bias, &ridx[(i & 63) * 40], 40); });
    run("refresh40 cpp avx512 ro restrict", [&](int i) { r_ror(a, w, bias, &ridx[(i & 63) * 40], 40); });
    run("refresh40 cpp avx512 regs", [&](int i) { r_regs(a, w, bias, &ridx[(i & 63) * 40], 40); });
    run("refresh40 dragster", [&](int i) { d_ref(bias, w, &ridx[(i & 63) * 40], 40, b); });
    run("refresh40 shogi.dsrh (W実行時)", [&](int i) { shogi_acc_refresh(bias, w, W, &ridx[(i & 63) * 40], 40, b); });
    run("refresh40 dragster ro", [&](int i) { d_ref_ro(bias, w, &ridx[(i & 63) * 40], 40, b); });
    puts("--");
    }
    return 0;
}
