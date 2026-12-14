// bench/bench_premise.cpp 用C++カーネル（別TU）。
//
// Dragster側は生成IRを別オブジェクトとしてリンクする外部関数
// 呼び出しなので、C++側も別TUの外部関数にして条件を揃える。
// 同一TU内だと static + noinline でもコード配置の影響で約1割
// 遅く見えることがあった（2026-12-13検証）。LTOは使わないこと。
//
// 前提C++版が使うもの（Dragsterの前提宣言と対応）:
//   __builtin_assume_aligned(p, 64)   … align=64
//   __restrict__                      … noalias
//   ASSUME(n % 64 == 0 等)            … 範囲・倍数の前提
//   ループpragma                      … @simd / @unroll / ivdep 相当
//     clang: #pragma clang loop vectorize(enable) interleave_count(4)
//     gcc:   #pragma GCC ivdep
//   -ffast-math（ビルドフラグ）       … f32<fast>
//   __attribute__((hot))              … @hot
// 並列版は OpenMP にも同じ前提を書く。
#include <cstddef>

#include "bench_premise_kernels.h"

// ループ前提pragma（コンパイラ別）。Dragster の @simd/@unroll 相当。
#if defined(__clang__)
#define PREMISE_LOOP _Pragma("clang loop vectorize(enable) interleave_count(4)")
// 256bit幅に制限した自動ベクトル化（vectorize_width(8) = f32x8）。
// Intel系で prefer-vector-width=256 により自動ベクトル化が256bitで
// 止まる条件を、512bitが使える環境でも再現するためのもの。
#define PREMISE_LOOP_256 \
    _Pragma("clang loop vectorize(enable) vectorize_width(8) interleave_count(4)")
#define ASSUME(x) __builtin_assume(x)
#elif defined(__GNUC__)
#define PREMISE_LOOP _Pragma("GCC ivdep")
// GCCには幅指定pragmaがないため256bit保証はできない（キャッシュ別
// ベンチの256bit列はclang++ビルドで測ること）。
#define PREMISE_LOOP_256 _Pragma("GCC ivdep")
// GCC 13 には __builtin_assume がないため C++23 [[assume]] を使う
#define ASSUME(x) [[assume(x)]]
#else
#define PREMISE_LOOP
#define PREMISE_LOOP_256
#define ASSUME(x)
#endif

// ---- 前提なしC++（既存ベンチ相当: __restrict__ のみ） ----
__attribute__((hot, noinline))
extern "C" float dot_cpp(const float* __restrict__ a,
                         const float* __restrict__ b, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; i++) sum += a[i] * b[i];
    return sum;
}
__attribute__((hot, noinline))
extern "C" void matvec_cpp(const float* __restrict__ w,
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
__attribute__((hot, noinline))
extern "C" void saxpy_cpp(float alpha, const float* __restrict__ x,
                          float* __restrict__ y, int n) {
    for (int i = 0; i < n; i++) {
        float v = alpha * x[i] + y[i];
        y[i] = v > 0.0f ? v : 0.0f;
    }
}

// ---- 前提C++（Dragsterと同じ前提を全部書く） ----
__attribute__((hot, noinline))
extern "C" float dot_premise(const float* __restrict__ a0,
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
// 前提C++・256bit自動ベクトル化版（dot_premise と幅指定だけが違う）
__attribute__((hot, noinline))
extern "C" float dot_premise_256(const float* __restrict__ a0,
                                 const float* __restrict__ b0, int n) {
    const float* __restrict__ a =
        (const float*)__builtin_assume_aligned(a0, 64);
    const float* __restrict__ b =
        (const float*)__builtin_assume_aligned(b0, 64);
    ASSUME(n >= 0 && n <= 65536 && n % 64 == 0);
    float sum = 0.0f;
    PREMISE_LOOP_256
    for (int i = 0; i < n; i++) sum += a[i] * b[i];
    return sum;
}
__attribute__((hot, noinline))
extern "C" void matvec_premise(const float* __restrict__ w0,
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
__attribute__((hot, noinline))
extern "C" void saxpy_premise(float alpha, const float* __restrict__ x0,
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
// -fopenmp なしでビルドすると pragma が無視され直列版になる
// （libomp がない環境の clang++ ビルド用。並列計測は g++ 版で行う）。
__attribute__((hot, noinline))
extern "C" void matvec_premise_omp(const float* __restrict__ w0,
                                   const float* __restrict__ x0,
                                   const float* __restrict__ bias0,
                                   float* __restrict__ y0, int rows,
                                   int cols) {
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
__attribute__((hot, noinline))
extern "C" void saxpy_premise_omp(float alpha, const float* __restrict__ x0,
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
