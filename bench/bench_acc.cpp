// bench_acc: @acc（アキュムレータ分割）/ ロード結合 / hsum /
// @multiple（回数前提）の照合＋ベンチ。
// ビルド:
//   python3 dragster.py bench/bench_acc.dsr /tmp/bench_acc.ll
//   clang++ -O3 -march=native /tmp/bench_acc.ll bench/bench_acc.cpp -o /tmp/bench_acc
// 計測は候補を交互に回すラウンド制（best / median、ns/要素）。
// 浮動小数点は許容誤差、整数・コピーは完全一致で照合する。
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>
#include <immintrin.h>

extern "C" {
float dot_plain1(const float*, const float*, int);
float dot_plain_acc4(const float*, const float*, int);
float dot_plain_acc8(const float*, const float*, int);
float dot_fast1(const float*, const float*, int);
float dot_fast_acc4(const float*, const float*, int);
float dot_fast_simd(const float*, const float*, int);
float dot_fast_simd_mult(const float*, const float*, int);
float dot_vec1(const float*, const float*, int);
float dot_vec_acc4(const float*, const float*, int);
float dot_vec_acc4_mult(const float*, const float*, int);
int sum_i32_1(const int*, int);
int sum_i32_acc4(const int*, int);
float sum4_scalar(const float*, int);
float sum4_vec1(const float*, int);
float sum4_vec_acc4(const float*, int);
void copy4_scalar(const float*, float*, int);
void copy4_vec(const float*, float*, int);
void copy_seq(const float*, float*, int);
void matvec_a(const float*, const float*, float*, int, int);
void matvec_mult(const float*, const float*, float*, int, int);
float hs16_plain(__m512);
float hs16_fast(__m512);
float hmin16_plain(__m512);
float hmin16_fast(__m512);
}

static volatile double sink;
static int failures = 0;

static void check_close(const char* name, double got, double ref) {
    double tol = 1e-3 + 1e-4 * std::fabs(ref);
    if (std::fabs(got - ref) > tol) {
        printf("FAIL %s got %.6f ref %.6f\n", name, got, ref);
        failures++;
    }
}

struct Case {
    std::string name;
    std::function<double()> fn;  // 1回実行してチェックサムを返す
    long long elems;             // 1回あたりの要素数
};

// 候補を交互に測る（順序バイアスとドリフトを均す）
static void run_cases(const char* title, std::vector<Case> cases,
                      int inner, int rounds = 9) {
    printf("== %s (inner=%d, rounds=%d) ==\n", title, inner, rounds);
    std::vector<std::vector<double>> times(cases.size());
    std::vector<double> checks(cases.size(), 0.0);
    for (int r = 0; r < rounds; r++) {
        for (size_t c = 0; c < cases.size(); c++) {
            auto t0 = std::chrono::steady_clock::now();
            double acc = 0;
            for (int i = 0; i < inner; i++) acc += cases[c].fn();
            auto t1 = std::chrono::steady_clock::now();
            double ns = std::chrono::duration<double, std::nano>(t1 - t0)
                            .count() /
                        inner / (double)cases[c].elems;
            times[c].push_back(ns);
            checks[c] = acc / inner;
        }
    }
    for (size_t c = 0; c < cases.size(); c++) {
        auto t = times[c];
        std::sort(t.begin(), t.end());
        printf("%-22s best %7.3f  median %7.3f ns/elem  (check %.4f)\n",
               cases[c].name.c_str(), t.front(), t[t.size() / 2],
               checks[c]);
        sink = checks[c];
    }
}

int main() {
    const int N = 65536;
    float* a = (float*)aligned_alloc(64, N * 4);
    float* b = (float*)aligned_alloc(64, N * 4);
    float* y = (float*)aligned_alloc(64, N * 4);
    int* ia = (int*)aligned_alloc(64, N * 4);
    unsigned s = 12345;
    auto rnd = [&]() {
        s = s * 1664525u + 1013904223u;
        return (s >> 8) / 16777216.0f - 0.5f;
    };
    for (int i = 0; i < N; i++) a[i] = rnd();
    for (int i = 0; i < N; i++) { b[i] = rnd(); ia[i] = (int)(s >> 24) - 128; }

    // ---- 照合 ----
    for (int n : {0, 1, 3, 4, 5, 17, 64, 1000, 4096, 65536}) {
        double ref = 0;
        for (int i = 0; i < n; i++) ref += (double)a[i] * b[i];
        check_close("dot_plain1", dot_plain1(a, b, n), ref);
        check_close("dot_plain_acc4", dot_plain_acc4(a, b, n), ref);
        check_close("dot_plain_acc8", dot_plain_acc8(a, b, n), ref);
        check_close("dot_fast1", dot_fast1(a, b, n), ref);
        check_close("dot_fast_acc4", dot_fast_acc4(a, b, n), ref);
        check_close("dot_fast_simd", dot_fast_simd(a, b, n), ref);
        long long rsum = 0;
        for (int i = 0; i < n; i++) rsum += ia[i];
        if (sum_i32_1(ia, n) != rsum || sum_i32_acc4(ia, n) != rsum) {
            printf("FAIL sum_i32 n=%d\n", n);
            failures++;
        }
        if (n % 16 == 0)
            check_close("dot_fast_simd_mult", dot_fast_simd_mult(a, b, n),
                        ref);
        if (n % 64 == 0 && n > 0) {
            check_close("dot_vec1", dot_vec1(a, b, n), ref);
            check_close("dot_vec_acc4", dot_vec_acc4(a, b, n), ref);
            check_close("dot_vec_acc4_mult", dot_vec_acc4_mult(a, b, n),
                        ref);
        }
        if (n % 4 == 0 && n > 0) {
            double r4 = 0;
            for (int i = 0; i < n; i++) r4 += a[i];
            check_close("sum4_scalar", sum4_scalar(a, n / 4), r4);
            check_close("sum4_vec1", sum4_vec1(a, n / 4), r4);
            check_close("sum4_vec_acc4", sum4_vec_acc4(a, n / 4), r4);
            memset(y, 0, N * 4);
            copy4_scalar(a, y, n / 4);
            if (memcmp(a, y, n * 4)) { printf("FAIL copy4_scalar\n"); failures++; }
            memset(y, 0, N * 4);
            copy4_vec(a, y, n / 4);
            if (memcmp(a, y, n * 4)) { printf("FAIL copy4_vec\n"); failures++; }
            memset(y, 0, N * 4);
            copy_seq(a, y, n);
            if (memcmp(a, y, n * 4)) { printf("FAIL copy_seq\n"); failures++; }
        }
    }
    {
        // matvec 照合（rows=37, cols=64）
        const int rows = 37, cols = 64;
        std::vector<float> y1(rows), y2(rows);
        matvec_a(a, b, y1.data(), rows, cols);
        matvec_mult(a, b, y2.data(), rows, cols);
        for (int r = 0; r < rows; r++) {
            double ref = 0;
            for (int c = 0; c < cols; c++)
                ref += (double)a[r * cols + c] * b[c];
            check_close("matvec_a", y1[r], ref);
            check_close("matvec_mult", y2[r], ref);
        }
        __m512 v = _mm512_load_ps(a);
        double href = 0, hmin = a[0];
        for (int i = 0; i < 16; i++) {
            href += a[i];
            hmin = std::min(hmin, (double)a[i]);
        }
        check_close("hs16_plain", hs16_plain(v), href);
        check_close("hs16_fast", hs16_fast(v), href);
        check_close("hmin16_plain", hmin16_plain(v), hmin);
        check_close("hmin16_fast", hmin16_fast(v), hmin);
    }
    printf("checks: %s\n", failures ? "FAIL" : "all ok");
    if (failures) return 1;

    // ---- ベンチ ----
    for (int n : {4096, 65536}) {
        int inner = n == 4096 ? 2000 : 200;
        char title[64];
        snprintf(title, sizeof title, "dot/sum n=%d", n);
        run_cases(title,
                  {{"dot_plain1", [&] { return dot_plain1(a, b, n); }, n},
                   {"dot_plain_acc4", [&] { return dot_plain_acc4(a, b, n); }, n},
                   {"dot_plain_acc8", [&] { return dot_plain_acc8(a, b, n); }, n},
                   {"dot_fast1", [&] { return dot_fast1(a, b, n); }, n},
                   {"dot_fast_acc4", [&] { return dot_fast_acc4(a, b, n); }, n},
                   {"dot_fast_simd", [&] { return dot_fast_simd(a, b, n); }, n},
                   {"dot_fast_simd_mult", [&] { return dot_fast_simd_mult(a, b, n); }, n},
                   {"dot_vec1", [&] { return dot_vec1(a, b, n); }, n},
                   {"dot_vec_acc4", [&] { return dot_vec_acc4(a, b, n); }, n},
                   {"dot_vec_acc4_mult", [&] { return dot_vec_acc4_mult(a, b, n); }, n},
                   {"sum_i32_1", [&] { return (double)sum_i32_1(ia, n); }, n},
                   {"sum_i32_acc4", [&] { return (double)sum_i32_acc4(ia, n); }, n}},
                  inner);
        snprintf(title, sizeof title, "load/copy n=%d", n);
        run_cases(title,
                  {{"sum4_scalar", [&] { return sum4_scalar(a, n / 4); }, n},
                   {"sum4_vec1", [&] { return sum4_vec1(a, n / 4); }, n},
                   {"sum4_vec_acc4", [&] { return sum4_vec_acc4(a, n / 4); }, n},
                   {"copy4_scalar", [&] { copy4_scalar(a, y, n / 4); return (double)y[n - 1]; }, n},
                   {"copy4_vec", [&] { copy4_vec(a, y, n / 4); return (double)y[n - 1]; }, n},
                   {"copy_seq", [&] { copy_seq(a, y, n); return (double)y[n - 1]; }, n}},
                  inner);
    }
    // 小さい n: @multiple のエピローグ削除が効くか
    for (int n : {64, 256}) {
        char title[64];
        snprintf(title, sizeof title, "small dot n=%d", n);
        run_cases(title,
                  {{"dot_fast_simd", [&] { return dot_fast_simd(a, b, n); }, n},
                   {"dot_fast_simd_mult", [&] { return dot_fast_simd_mult(a, b, n); }, n},
                   {"dot_vec1", [&] { return dot_vec1(a, b, n); }, n},
                   {"dot_vec_acc4_mult", [&] { return dot_vec_acc4_mult(a, b, n); }, n}},
                  20000);
    }
    for (auto rc : {std::pair{64, 64}, std::pair{64, 256}}) {
        int rows = rc.first, cols = rc.second;
        char title[64];
        snprintf(title, sizeof title, "matvec %dx%d", rows, cols);
        run_cases(title,
                  {{"matvec_a", [&] { matvec_a(a, b, y, rows, cols); return (double)y[rows - 1]; },
                    (long long)rows * cols},
                   {"matvec_mult", [&] { matvec_mult(a, b, y, rows, cols); return (double)y[rows - 1]; },
                    (long long)rows * cols}},
                  2000);
    }
    {
        __m512 v = _mm512_load_ps(a);
        run_cases("hsum/hmin vec<f32,16> (ns/call, elems=1)",
                  {{"hs16_plain", [&] { return hs16_plain(v); }, 1},
                   {"hs16_fast", [&] { return hs16_fast(v); }, 1},
                   {"hmin16_plain", [&] { return hmin16_plain(v); }, 1},
                   {"hmin16_fast", [&] { return hmin16_fast(v); }, 1}},
                  200000);
    }
    return 0;
}
