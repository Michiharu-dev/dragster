// bench/bench_premise.cpp 用C++カーネルの宣言。
//
// 実体は bench/bench_premise_kernels.cpp（別TU）。計測ハーネス側TUに
// 定義を置くと、noinline を付けてもコード配置（アライメント等）の
// 影響でC++側だけ約1割遅く見えることがあったため、Dragster側と
// 同じ「外部関数呼び出し」の条件に完全に揃える。LTOは使わないこと
// （使うと別TU化の意味が消える）。
#pragma once

extern "C" {
// 前提なしC++（__restrict__ のみ）
float dot_cpp(const float* a, const float* b, int n);
void matvec_cpp(const float* w, const float* x, const float* bias,
                float* y, int rows, int cols);
void saxpy_cpp(float alpha, const float* x, float* y, int n);
// 前提C++（Dragsterと同じ前提を全部書く）
float dot_premise(const float* a, const float* b, int n);
void matvec_premise(const float* w, const float* x, const float* bias,
                    float* y, int rows, int cols);
void saxpy_premise(float alpha, const float* x, float* y, int n);
// 前提C++ + 256bit幅に制限した自動ベクトル化（clangのみ幅保証。
// prefer-vector-width=256 で止まる環境の自動ベクトル化を再現する用）
float dot_premise_256(const float* a, const float* b, int n);
// 前提C++ + OpenMP並列（-fopenmp なしでビルドすると直列版になる）
void matvec_premise_omp(const float* w, const float* x, const float* bias,
                        float* y, int rows, int cols);
void saxpy_premise_omp(float alpha, const float* x, float* y, int n);
}
