// Dragster と「同じ前提を書いたC++」の比較ベンチ。
//
// 既存ベンチのC++側は __restrict__ 程度しか前提を書いていないため、
// Dragster の前提宣言（align=64 / noalias / 範囲 / fast-math /
// ループ注釈）と同等の前提をC++側にも書いた版を用意し、
// それと比べて勝てるかで言語としての価値を確かめる。
// C++カーネルは bench/bench_premise_kernels.cpp（別TU）に置き、Dragster側と
// 同じ外部関数呼び出しの条件に完全に揃える。同一TU内だと static +
// noinline でもコード配置の影響でC++側が約1割遅く見えることが
// あった（2026-12-13検証）。LTOは使わないこと。
//
// 計測はプロセスを分ける（DragsterプールとOpenMPプールのスピン待ちが
// CPUを取り合うため）:
//   ./bench_premise_clang dragster       # Dragster + 前提なしC++
//   ./bench_premise_clang premise-single # 前提C++単スレッドのみ
//     （clang++でビルドしてDragster IRと同じバックエンドで比べる用。
//       g++版とclang++版では前提なしC++自体の速度が違うため、
//       単スレッド比較はコンパイラを揃えること）
//   ./bench_premise_clang cache          # キャッシュサイズ別dot
//     （256bit自動ベクトル化 vs 明示512bit SIMD。clang++版で測ること。
//       256bit列の幅指定pragmaはclangのみ有効）
//   ./bench_premise_gcc premise          # 前提C++（単スレッド + OpenMP並列）
//   ./bench_premise_gcc premise-single   # 前提C++単スレッド（g++参考値）
//   ./bench_premise_clang verify         # 照合のみ
// 各ベンチはウォームアップ1回 + 7試行の best / median / max を出す。
// 複数回実行してばらつきを見ること（VMでは単発の外れ値が出る）。
// 単スレッド計測は taskset -c <cpu> で固定すると移行ノイズが減る。
//
// ビルド例（libompがない環境）:
//   for f in nn nn_simd parallel; do
//     python3 dragster.py examples/$f.dsr $f.ll
//     clang++ -O3 -march=native -ffast-math -c $f.ll -o $f.o
//   done
//   clang++ -O3 -march=native -ffast-math bench/bench_premise.cpp \
//       bench/bench_premise_kernels.cpp nn.o nn_simd.o parallel.o \
//       -o bench_premise_clang
//   g++ -O3 -march=native -ffast-math -fopenmp bench/bench_premise.cpp \
//       bench/bench_premise_kernels.cpp nn.o nn_simd.o parallel.o \
//       -o bench_premise_gcc
// libompがある環境では clang++ -fopenmp でも同じソースが使える
// （その場合ループpragmaは clang 側の分岐になる）。
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include <algorithm>
#include <random>
#include <vector>
#include <cstring>
#include <tuple>

#include "bench_premise_kernels.h"

extern "C" {
// examples/nn.dsr
float dot(const float* a, const float* b, int n);
void matvec_relu(const float* w, const float* x, const float* bias,
                 float* y, int rows, int cols);
void saxpy_relu(float alpha, const float* x, float* y, int n);
// examples/nn_simd.dsr
float dot_simd(const float* a, const float* b, int n);
float dot_simd8(const float* a, const float* b, int n);
void matvec_relu_simd(const float* w, const float* x, const float* bias,
                      float* y, int rows, int cols);
void saxpy_relu_simd(float alpha, const float* x, float* y, int n);
// examples/parallel.dsr
void matvec_relu_par(const float* w, const float* x, const float* bias,
                     float* y, int rows, int cols);
void saxpy_relu_par(float alpha, const float* x, float* y, int n);
void saxpy_relu_par_simd(float alpha, const float* x, float* y, int n);
}

template <typename T>
struct Aligned {
    T* p = nullptr;
    explicit Aligned(size_t n) {
        size_t bytes = std::max<size_t>(64, ((n * sizeof(T)) + 63) / 64 * 64);
        if (posix_memalign((void**)&p, 64, bytes) != 0) {
            perror("posix_memalign"); exit(1);
        }
    }
    ~Aligned() { free(p); }
    Aligned(const Aligned&) = delete;
    Aligned& operator=(const Aligned&) = delete;
    T& operator[](size_t i) { return p[i]; }
    const T& operator[](size_t i) const { return p[i]; }
};

static bool close(double got, double ref, double tol) {
    return std::fabs(got - ref) <= tol + 1e-4 * std::fabs(ref);
}

template <typename F>
static void bench(const char* name, int reps, F&& fn) {
    std::vector<double> times;
    double sink = 0;
    sink += fn(reps);  // ウォームアップ（キャッシュ・プール起動）
    for (int trial = 0; trial < 7; trial++) {
        auto t0 = std::chrono::steady_clock::now();
        sink += fn(reps);
        auto t1 = std::chrono::steady_clock::now();
        times.push_back(
            std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(times.begin(), times.end());
    printf("%-34s best %.3f ms median %.3f ms max %.3f ms (sink=%f)\n",
           name, times.front(), times[times.size() / 2], times.back(),
           sink);
}

int main(int argc, char** argv) {
    const char* mode = argc > 1 ? argv[1] : "verify";
    const bool do_dragster = std::strcmp(mode, "dragster") == 0;
    const bool do_premise = std::strcmp(mode, "premise") == 0
        || std::strcmp(mode, "premise-single") == 0;
    const bool do_omp = std::strcmp(mode, "premise") == 0;
    const bool do_cache = std::strcmp(mode, "cache") == 0;
    const bool do_verify = std::strcmp(mode, "verify") == 0 || do_dragster
        || do_premise || do_cache;
    if (!do_verify) {
        printf("usage: %s [dragster|premise|premise-single|cache|verify]\n",
               argv[0]);
        return 2;
    }
#ifndef _OPENMP
    if (do_omp) {
        printf("built without -fopenmp; premise parallel bench "
               "unavailable\n");
        return 2;
    }
#endif
    printf("mode=%s DRAGSTER_THREADS=%s OMP_NUM_THREADS=%s\n", mode,
           getenv("DRAGSTER_THREADS") ? getenv("DRAGSTER_THREADS") : "(unset)",
           getenv("OMP_NUM_THREADS") ? getenv("OMP_NUM_THREADS") : "(unset)");
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> uf(-1.0f, 1.0f);
    int checked = 0, failed = 0;
    auto check = [&](bool ok, const char* what) {
        checked++;
        if (!ok) { failed++; printf("FAIL: %s\n", what); }
    };

    // ---- 照合（前提が成り立つ入力のみ） ----
    {
        const int n = 8192;
        Aligned<float> a(n), b(n);
        for (int i = 0; i < n; i++) { a[i] = uf(rng); b[i] = uf(rng); }
        double ref = 0;
        for (int i = 0; i < n; i++) ref += (double)a[i] * b[i];
        check(close(dot_cpp(a.p, b.p, n), ref, 1e-2), "dot_cpp");
        check(close(dot_premise(a.p, b.p, n), ref, 1e-2), "dot_premise");
        check(close(dot_premise_256(a.p, b.p, n), ref, 1e-2),
              "dot_premise_256");
        check(close(dot(a.p, b.p, n), ref, 1e-2), "dot dragster");
        check(close(dot_simd(a.p, b.p, n), ref, 1e-2), "dot_simd dragster");
        check(close(dot_simd8(a.p, b.p, n), ref, 1e-2),
              "dot_simd8 dragster");
    }
    {
        const int rows = 512, cols = 512;
        Aligned<float> w((size_t)rows * cols), x(cols), bias(rows),
            y(rows), yref(rows);
        for (size_t i = 0; i < (size_t)rows * cols; i++) w[i] = uf(rng) * 0.05f;
        for (int i = 0; i < cols; i++) x[i] = uf(rng);
        for (int i = 0; i < rows; i++) bias[i] = uf(rng);
        matvec_cpp(w.p, x.p, bias.p, yref.p, rows, cols);
        auto verify_y = [&](const char* what) {
            bool ok = true;
            for (int i = 0; i < rows; i++) ok &= close(y[i], yref[i], 1e-3);
            check(ok, what);
        };
        matvec_premise(w.p, x.p, bias.p, y.p, rows, cols);
        verify_y("matvec_premise");
        matvec_relu(w.p, x.p, bias.p, y.p, rows, cols);
        verify_y("matvec dragster");
        matvec_relu_simd(w.p, x.p, bias.p, y.p, rows, cols);
        verify_y("matvec_simd dragster");
        if (do_omp) {
            matvec_premise_omp(w.p, x.p, bias.p, y.p, rows, cols);
            verify_y("matvec_premise_omp");
        }
        if (do_dragster) {
            matvec_relu_par(w.p, x.p, bias.p, y.p, rows, cols);
            verify_y("matvec_par dragster");
        }
    }
    for (int n : {65536, 1048576}) {
        Aligned<float> x(n), y(n), yref(n);
        for (int i = 0; i < n; i++) { x[i] = uf(rng); y[i] = uf(rng); }
        for (int i = 0; i < n; i++) {
            float v = 0.5f * x[i] + y[i];
            yref[i] = v > 0 ? v : 0.0f;
        }
        auto verify_y = [&](const char* what, auto&& fn) {
            Aligned<float> y2(n);
            for (int i = 0; i < n; i++) y2[i] = y[i];
            fn(y2.p);
            bool ok = true;
            for (int i = 0; i < n; i++) ok &= close(y2[i], yref[i], 1e-5);
            check(ok, what);
        };
        verify_y("saxpy_cpp", [&](float* yy) { saxpy_cpp(0.5f, x.p, yy, n); });
        verify_y("saxpy_premise",
                 [&](float* yy) { saxpy_premise(0.5f, x.p, yy, n); });
        if (n <= 65536)  // nn.dsr saxpy_relu の前提範囲
            verify_y("saxpy dragster",
                     [&](float* yy) { saxpy_relu(0.5f, x.p, yy, n); });
        if (n <= 1048576)  // nn_simd.dsr saxpy_relu_simd の前提範囲
            verify_y("saxpy_simd dragster",
                     [&](float* yy) { saxpy_relu_simd(0.5f, x.p, yy, n); });
        if (do_omp)
            verify_y("saxpy_premise_omp",
                     [&](float* yy) { saxpy_premise_omp(0.5f, x.p, yy, n); });
        if (do_dragster) {
            verify_y("saxpy_par dragster",
                     [&](float* yy) { saxpy_relu_par(0.5f, x.p, yy, n); });
            verify_y("saxpy_par_simd dragster",
                     [&](float* yy) { saxpy_relu_par_simd(0.5f, x.p, yy, n); });
        }
    }
    printf("verify: %d checks, %d failed\n", checked, failed);
    if (failed) return 1;
    if (std::strcmp(mode, "verify") == 0) return 0;

    // ---- ベンチ: キャッシュサイズ別dot ----
    // 256bit自動ベクトル化（前提C++ + vectorize_width(8)、clangのみ）
    // vs 明示512bit SIMD（dot_simd = vec<f32,16>×4acc）。
    // 参考列: 前提C++ネイティブ幅自動ベクトル化 / Dragster自動
    // ベクトル化（dot）/ 明示256bit（dot_simd8 = vec<f32,8>×4acc）。
    // サイズは2配列合計のフットプリントで決める（f32×2 = 8B/要素）:
    //   L1: n=2048（16KiB）/ L2: n=65536（512KiB）/
    //   L3: n=1048576（8MiB）/ メモリ: n=8388608（64MiB）
    // 前提範囲（n<=65536）に収めるため、大きいサイズは65536要素
    // チャンクに分けて呼ぶ（全実装同じチャンク分割・同じ呼び出し回数。
    // チャンク境界は64バイト整列を保つ）。
    if (do_cache) {
        using DotFn = float (*)(const float*, const float*, int);
        struct Impl { const char* name; DotFn fn; };
        const Impl impls[] = {
            {"autovec256 premise cpp", dot_premise_256},
            {"autovec native premise cpp", dot_premise},
            {"autovec dragster", dot},
            {"simd512 dragster", dot_simd},
            {"simd256 dragster", dot_simd8},
        };
        struct Size { const char* label; int n; int reps; };
        const Size sizes[] = {
            {"L1", 2048, 100000},
            {"L2", 65536, 2000},
            {"L3", 1048576, 200},
            {"mem", 8388608, 30},
        };
        for (const Size& sz : sizes) {
            Aligned<float> a(sz.n), b(sz.n);
            for (int i = 0; i < sz.n; i++) { a[i] = uf(rng); b[i] = uf(rng); }
            auto chunked = [&](DotFn fn) {
                double s = 0;
                for (int off = 0; off < sz.n; off += 65536) {
                    int chunk = std::min(65536, sz.n - off);
                    s += fn(a.p + off, b.p + off, chunk);
                }
                return s;
            };
            double ref = 0;
            for (int i = 0; i < sz.n; i++) ref += (double)a[i] * b[i];
            for (const Impl& im : impls) {
                char what[96];
                std::snprintf(what, sizeof(what), "cache %s %s", sz.label,
                              im.name);
                check(close(chunked(im.fn), ref, 1e-2), what);
            }
            printf("cache %s: n=%d footprint=%.0f KiB reps=%d\n", sz.label,
                   sz.n, sz.n * 8.0 / 1024.0, sz.reps);
            for (const Impl& im : impls) {
                char name[96];
                std::snprintf(name, sizeof(name), "dot %s %s", sz.label,
                              im.name);
                bench(name, sz.reps, [&](int r) {
                    double s = 0;
                    for (int i = 0; i < r; i++) {
                        // 純粋関数のループ不変ホイスティング防止
                        const float* p = a.p;
                        asm volatile("" : "+r"(p));
                        for (int off = 0; off < sz.n; off += 65536) {
                            int chunk = std::min(65536, sz.n - off);
                            s += im.fn(p + off, b.p + off, chunk);
                        }
                    }
                    return s;
                });
            }
        }
        printf("verify(cache): %d checks, %d failed\n", checked, failed);
        return failed ? 1 : 0;
    }

    // ---- ベンチ: dot 8192x5000 ----
    {
        const int n = 8192, reps = 5000;
        Aligned<float> a(n), b(n);
        for (int i = 0; i < n; i++) { a[i] = uf(rng); b[i] = uf(rng); }
        if (do_dragster) {
            bench("dot cpp (no premise)", reps, [&](int r) {
                double s = 0; for (int i = 0; i < r; i++) { const float* p=a.p; asm volatile("" : "+r"(p)); s += dot_cpp(p, b.p, n); } return s; });
            bench("dot dragster", reps, [&](int r) {
                double s = 0; for (int i = 0; i < r; i++) { const float* p=a.p; asm volatile("" : "+r"(p)); s += dot(p, b.p, n); } return s; });
            bench("dot dragster simd", reps, [&](int r) {
                double s = 0; for (int i = 0; i < r; i++) { const float* p=a.p; asm volatile("" : "+r"(p)); s += dot_simd(p, b.p, n); } return s; });
        } else {
            bench("dot cpp (no premise)", reps, [&](int r) {
                double s = 0; for (int i = 0; i < r; i++) { const float* p=a.p; asm volatile("" : "+r"(p)); s += dot_cpp(p, b.p, n); } return s; });
            bench("dot cpp premise", reps, [&](int r) {
                double s = 0; for (int i = 0; i < r; i++) { const float* p=a.p; asm volatile("" : "+r"(p)); s += dot_premise(p, b.p, n); } return s; });
        }
    }
    // ---- ベンチ: matvec 512x512x200（単）/ x500（並列） ----
    {
        const int rows = 512, cols = 512;
        Aligned<float> w((size_t)rows * cols), x(cols), bias(rows), y(rows);
        for (size_t i = 0; i < (size_t)rows * cols; i++) w[i] = uf(rng) * 0.05f;
        for (int i = 0; i < cols; i++) x[i] = uf(rng);
        for (int i = 0; i < rows; i++) bias[i] = uf(rng);
        if (do_dragster) {
            bench("matvec cpp (no premise)", 200, [&](int r) {
                double s = 0; for (int i = 0; i < r; i++) { matvec_cpp(w.p, x.p, bias.p, y.p, rows, cols); s += y[i % rows]; } return s; });
            bench("matvec dragster", 200, [&](int r) {
                double s = 0; for (int i = 0; i < r; i++) { matvec_relu(w.p, x.p, bias.p, y.p, rows, cols); s += y[i % rows]; } return s; });
            bench("matvec dragster simd", 200, [&](int r) {
                double s = 0; for (int i = 0; i < r; i++) { matvec_relu_simd(w.p, x.p, bias.p, y.p, rows, cols); s += y[i % rows]; } return s; });
            bench("matvec dragster par", 500, [&](int r) {
                double s = 0; for (int i = 0; i < r; i++) { matvec_relu_par(w.p, x.p, bias.p, y.p, rows, cols); s += y[i % rows]; } return s; });
        } else {
            bench("matvec cpp (no premise)", 200, [&](int r) {
                double s = 0; for (int i = 0; i < r; i++) { matvec_cpp(w.p, x.p, bias.p, y.p, rows, cols); s += y[i % rows]; } return s; });
            bench("matvec cpp premise", 200, [&](int r) {
                double s = 0; for (int i = 0; i < r; i++) { matvec_premise(w.p, x.p, bias.p, y.p, rows, cols); s += y[i % rows]; } return s; });
            if (do_omp) bench("matvec cpp premise omp", 500, [&](int r) {
                double s = 0; for (int i = 0; i < r; i++) { matvec_premise_omp(w.p, x.p, bias.p, y.p, rows, cols); s += y[i % rows]; } return s; });
        }
    }
    // ---- ベンチ: saxpy 65536x2000（単）/ 1048576x400（並列） ----
    for (auto [n, reps, parallel] : std::vector<std::tuple<int, int, bool>>{
             {65536, 2000, false}, {1048576, 400, true}}) {
        Aligned<float> x(n), y(n);
        for (int i = 0; i < n; i++) { x[i] = uf(rng); y[i] = uf(rng); }
        char name[64];
        if (do_dragster) {
            std::snprintf(name, sizeof(name), "saxpy n=%d cpp (no premise)", n);
            bench(name, reps, [&](int r) {
                double s = 0; for (int i = 0; i < r; i++) { saxpy_cpp(0.5f, x.p, y.p, n); s += y[i % n]; } return s; });
            if (!parallel) {
                bench("saxpy dragster", reps, [&](int r) {
                    double s = 0; for (int i = 0; i < r; i++) { saxpy_relu(0.5f, x.p, y.p, n); s += y[i % n]; } return s; });
                bench("saxpy dragster simd", reps, [&](int r) {
                    double s = 0; for (int i = 0; i < r; i++) { saxpy_relu_simd(0.5f, x.p, y.p, n); s += y[i % n]; } return s; });
            } else {
                bench("saxpy dragster par", reps, [&](int r) {
                    double s = 0; for (int i = 0; i < r; i++) { saxpy_relu_par(0.5f, x.p, y.p, n); s += y[i % n]; } return s; });
                bench("saxpy dragster par+simd", reps, [&](int r) {
                    double s = 0; for (int i = 0; i < r; i++) { saxpy_relu_par_simd(0.5f, x.p, y.p, n); s += y[i % n]; } return s; });
            }
        } else {
            std::snprintf(name, sizeof(name), "saxpy n=%d cpp (no premise)", n);
            bench(name, reps, [&](int r) {
                double s = 0; for (int i = 0; i < r; i++) { saxpy_cpp(0.5f, x.p, y.p, n); s += y[i % n]; } return s; });
            if (!parallel) {
                bench("saxpy cpp premise", reps, [&](int r) {
                    double s = 0; for (int i = 0; i < r; i++) { saxpy_premise(0.5f, x.p, y.p, n); s += y[i % n]; } return s; });
            } else if (do_omp) {
                bench("saxpy cpp premise omp", reps, [&](int r) {
                    double s = 0; for (int i = 0; i < r; i++) { saxpy_premise_omp(0.5f, x.p, y.p, n); s += y[i % n]; } return s; });
            }
        }
    }
    return 0;
}
