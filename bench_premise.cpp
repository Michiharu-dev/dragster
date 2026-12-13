// Dragster と「同じ前提を書いたC++」の比較ベンチ。
//
// 既存ベンチのC++側は __restrict__ 程度しか前提を書いていないため、
// Dragster の前提宣言（align=64 / noalias / 範囲 / fast-math /
// ループ注釈）と同等の前提をC++側にも書いた版を用意し、
// それと比べて勝てるかで言語としての価値を確かめる。
//
// 前提C++版が使うもの:
//   __builtin_assume_aligned(p, 64)   … align=64
//   __restrict__                      … noalias
//   ASSUME(n % 64 == 0 等)  … 範囲・倍数の前提
//   ループpragma                      … @simd / @unroll / ivdep 相当
//     clang: #pragma clang loop vectorize(enable) interleave_count(4)
//     gcc:   #pragma GCC ivdep + #pragma omp simd aligned(...:64)
//   -ffast-math                       … f32<fast>
//   __attribute__((hot))              … @hot
// 並列版は OpenMP にも同じ前提を書く（assume_aligned + omp simd）。
//
// 単スレッドC++関数は noinline にする。staticのままだと計測ループに
// インライン展開され、外部関数呼び出しのDragster側と条件が揃わず
// C++側が約1割遅く見える（2026-12-13検証: clang前提dotは
// インライン時約3.73ms、別TU/noinlineで約3.34ms、Dragsterと同等）。
//
// 計測はプロセスを分ける（DragsterプールとOpenMPプールのスピン待ちが
// CPUを取り合うため）:
//   ./bench_premise dragster   # Dragster + 前提なしC++
//   ./bench_premise premise    # 前提C++（単スレッド + OpenMP並列）
//   ./bench_premise premise-single  # 前提C++単スレッドのみ
//     （clang++でビルドしてDragster IRと同じバックエンドで比べる用。
//       g++版とclang++版では前提なしC++自体の速度が違うため、
//       単スレッド比較はコンパイラを揃えること）
//   ./bench_premise verify     # 照合のみ
// 各ベンチは7試行の best と median を出す。複数回実行して
// ばらつきを見ること（VMでは単発の外れ値が出る）。
//
// ビルド例（libompがない環境）:
//   for f in nn nn_simd parallel; do
//     python3 dragster.py examples/$f.dsr $f.ll
//     clang++ -O3 -march=native -ffast-math -c $f.ll -o $f.o
//   done
//   g++ -O3 -march=native -ffast-math -fopenmp bench_premise.cpp \
//       nn.o nn_simd.o parallel.o -o bench_premise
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

extern "C" {
// examples/nn.dsr
float dot(const float* a, const float* b, int n);
void matvec_relu(const float* w, const float* x, const float* bias,
                 float* y, int rows, int cols);
void saxpy_relu(float alpha, const float* x, float* y, int n);
// examples/nn_simd.dsr
float dot_simd(const float* a, const float* b, int n);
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

// ループ前提pragma（コンパイラ別）。Dragster の @simd/@unroll 相当。
#if defined(__clang__)
#define PREMISE_LOOP _Pragma("clang loop vectorize(enable) interleave_count(4)")
#define ASSUME(x) __builtin_assume(x)
#elif defined(__GNUC__)
#define PREMISE_LOOP _Pragma("GCC ivdep")
// GCC 13 には __builtin_assume がないため C++23 [[assume]] を使う
#define ASSUME(x) [[assume(x)]]
#else
#define PREMISE_LOOP
#define ASSUME(x)
#endif

// ---- 前提なしC++（既存ベンチ相当: __restrict__ のみ） ----
__attribute__((hot,noinline))
static float dot_cpp(const float* __restrict__ a,
                     const float* __restrict__ b, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; i++) sum += a[i] * b[i];
    return sum;
}
__attribute__((hot,noinline))
static void matvec_cpp(const float* __restrict__ w,
                       const float* __restrict__ x,
                       const float* __restrict__ bias,
                       float* __restrict__ y, int rows, int cols) {
    for (int r = 0; r < rows; r++) {
        float sum = bias[r];
        const float* __restrict__ wr = w + (size_t)r * cols;
        for (int c = 0; c < cols; c++) sum += wr[c] * x[c];
        y[r] = sum > 0.0f ? sum : 0.0f;
    }
}
__attribute__((hot,noinline))
static void saxpy_cpp(float alpha, const float* __restrict__ x,
                      float* __restrict__ y, int n) {
    for (int i = 0; i < n; i++) {
        float v = alpha * x[i] + y[i];
        y[i] = v > 0.0f ? v : 0.0f;
    }
}

// ---- 前提C++（Dragsterと同じ前提を全部書く） ----
__attribute__((hot,noinline))
static float dot_premise(const float* __restrict__ a0,
                         const float* __restrict__ b0, int n) {
    const float* __restrict__ a =
        (const float*)__builtin_assume_aligned(a0, 64);
    const float* __restrict__ b =
        (const float*)__builtin_assume_aligned(b0, 64);
    ASSUME(n >= 0 && n <= 65536 && n % 64 == 0);
    float sum = 0.0f;
    PREMISE_LOOP
    for (int i = 0; i < n; i++) sum += a[i] * b[i];
    return sum;
}
__attribute__((hot,noinline))
static void matvec_premise(const float* __restrict__ w0,
                           const float* __restrict__ x0,
                           const float* __restrict__ bias0,
                           float* __restrict__ y0, int rows, int cols) {
    const float* __restrict__ w =
        (const float*)__builtin_assume_aligned(w0, 64);
    const float* __restrict__ x =
        (const float*)__builtin_assume_aligned(x0, 64);
    const float* __restrict__ bias =
        (const float*)__builtin_assume_aligned(bias0, 64);
    float* __restrict__ y = (float*)__builtin_assume_aligned(y0, 64);
    ASSUME(rows >= 0 && rows <= 4096);
    ASSUME(cols >= 0 && cols <= 4096 && cols % 16 == 0);
    for (int r = 0; r < rows; r++) {
        float sum = bias[r];
        const float* __restrict__ wr =
            (const float*)__builtin_assume_aligned(w + (size_t)r * cols, 64);
        PREMISE_LOOP
        for (int c = 0; c < cols; c++) sum += wr[c] * x[c];
        y[r] = sum > 0.0f ? sum : 0.0f;
    }
}
__attribute__((hot,noinline))
static void saxpy_premise(float alpha, const float* __restrict__ x0,
                          float* __restrict__ y0, int n) {
    const float* __restrict__ x =
        (const float*)__builtin_assume_aligned(x0, 64);
    float* __restrict__ y = (float*)__builtin_assume_aligned(y0, 64);
    ASSUME(n >= 0 && n <= 16777216 && n % 16 == 0);
    PREMISE_LOOP
    for (int i = 0; i < n; i++) {
        float v = alpha * x[i] + y[i];
        y[i] = v > 0.0f ? v : 0.0f;
    }
}

// ---- 前提C++ + OpenMP並列（@parallel + 前提 相当） ----
__attribute__((hot,noinline))
static void matvec_premise_omp(const float* __restrict__ w0,
                               const float* __restrict__ x0,
                               const float* __restrict__ bias0,
                               float* __restrict__ y0, int rows, int cols) {
    const float* __restrict__ w =
        (const float*)__builtin_assume_aligned(w0, 64);
    const float* __restrict__ x =
        (const float*)__builtin_assume_aligned(x0, 64);
    const float* __restrict__ bias =
        (const float*)__builtin_assume_aligned(bias0, 64);
    float* __restrict__ y = (float*)__builtin_assume_aligned(y0, 64);
    ASSUME(rows >= 0 && rows <= 8192);
    ASSUME(cols >= 0 && cols <= 8192 && cols % 16 == 0);
#pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; r++) {
        float sum = bias[r];
        const float* __restrict__ wr =
            (const float*)__builtin_assume_aligned(w + (size_t)r * cols, 64);
        PREMISE_LOOP
        for (int c = 0; c < cols; c++) sum += wr[c] * x[c];
        y[r] = sum > 0.0f ? sum : 0.0f;
    }
}
__attribute__((hot,noinline))
static void saxpy_premise_omp(float alpha, const float* __restrict__ x0,
                              float* __restrict__ y0, int n) {
    const float* __restrict__ x =
        (const float*)__builtin_assume_aligned(x0, 64);
    float* __restrict__ y = (float*)__builtin_assume_aligned(y0, 64);
    ASSUME(n >= 0 && n <= 16777216 && n % 16 == 0);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        float v = alpha * x[i] + y[i];
        y[i] = v > 0.0f ? v : 0.0f;
    }
}

static bool close(double got, double ref, double tol) {
    return std::fabs(got - ref) <= tol + 1e-4 * std::fabs(ref);
}

template <typename F>
static void bench(const char* name, int reps, F&& fn) {
    std::vector<double> times;
    double sink = 0;
    for (int trial = 0; trial < 7; trial++) {
        auto t0 = std::chrono::steady_clock::now();
        sink += fn(reps);
        auto t1 = std::chrono::steady_clock::now();
        times.push_back(
            std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(times.begin(), times.end());
    printf("%-34s best %.3f ms median %.3f ms (sink=%f)\n", name,
           times.front(), times[times.size() / 2], sink);
}

int main(int argc, char** argv) {
    const char* mode = argc > 1 ? argv[1] : "verify";
    const bool do_dragster = std::strcmp(mode, "dragster") == 0;
    const bool do_premise = std::strcmp(mode, "premise") == 0
        || std::strcmp(mode, "premise-single") == 0;
    const bool do_omp = std::strcmp(mode, "premise") == 0;
    const bool do_verify = std::strcmp(mode, "verify") == 0 || do_dragster
        || do_premise;
    if (!do_verify) {
        printf("usage: %s [dragster|premise|premise-single|verify]\n", argv[0]);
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
        check(close(dot(a.p, b.p, n), ref, 1e-2), "dot dragster");
        check(close(dot_simd(a.p, b.p, n), ref, 1e-2), "dot_simd dragster");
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
