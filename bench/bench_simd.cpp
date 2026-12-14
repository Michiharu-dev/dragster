// Dragster明示的SIMD版 (nn_simd.dsr) の照合 + ベンチ
// 比較: C++スカラー(-O3 -march=native -ffast-math, __restrict__) /
//       Dragster従来版(nn.dsr) / C++ AVX-512 intrinsics
// 浮動小数点は fast-math 前提のため許容誤差で照合する。
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include <algorithm>
#include <random>
#include <string>
#include <vector>
#include <immintrin.h>

extern "C" {
// 従来版 (nn.dsr)
float dot(const float* a, const float* b, int n);
void matvec_relu(const float* w, const float* x, const float* bias,
                 float* y, int rows, int cols);
void saxpy_relu(float alpha, const float* x, float* y, int n);
// SIMD版 (nn_simd.dsr)
float dot_simd1(const float* a, const float* b, int n);
float dot_simd(const float* a, const float* b, int n);
float dot_simd_pf(const float* a, const float* b, int n);
float dot_simd8(const float* a, const float* b, int n);
float dot_tuned(const float* a, const float* b, int n);
void matvec_relu_simd(const float* w, const float* x, const float* bias,
                      float* y, int rows, int cols);
void saxpy_relu_simd(float alpha, const float* x, float* y, int n);
void saxpy_relu_simd_nt(float alpha, const float* x, float* y, int n);
}

template <typename T>
struct Aligned {
    T* p = nullptr;
    size_t n = 0;
    explicit Aligned(size_t n_) : n(n_) {
        size_t bytes = std::max<size_t>(64, ((n * sizeof(T)) + 63) / 64 * 64);
        if (posix_memalign((void**)&p, 64, bytes) != 0) { perror("posix_memalign"); exit(1); }
    }
    ~Aligned() { free(p); }
    Aligned(const Aligned&) = delete;
    Aligned& operator=(const Aligned&) = delete;
    T& operator[](size_t i) { return p[i]; }
    const T& operator[](size_t i) const { return p[i]; }
};

// ---- C++スカラー版 ----
__attribute__((hot))
float dot_cpp(const float* __restrict__ a, const float* __restrict__ b, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; i++) sum += a[i] * b[i];
    return sum;
}
__attribute__((hot))
void matvec_relu_cpp(const float* __restrict__ w, const float* __restrict__ x,
                     const float* __restrict__ bias, float* __restrict__ y,
                     int rows, int cols) {
    for (int r = 0; r < rows; r++) {
        float sum = bias[r];
        const float* __restrict__ wr = w + (size_t)r * cols;
        for (int c = 0; c < cols; c++) sum += wr[c] * x[c];
        y[r] = sum > 0.0f ? sum : 0.0f;
    }
}

// ---- C++ AVX-512 intrinsics版（天井確認用） ----
__attribute__((hot, target("avx512f,fma")))
float dot_intrin(const float* __restrict__ a, const float* __restrict__ b, int n) {
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 64 <= n; i += 64) {
        acc0 = _mm512_fmadd_ps(_mm512_load_ps(a + i), _mm512_load_ps(b + i), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_load_ps(a + i + 16), _mm512_load_ps(b + i + 16), acc1);
        acc2 = _mm512_fmadd_ps(_mm512_load_ps(a + i + 32), _mm512_load_ps(b + i + 32), acc2);
        acc3 = _mm512_fmadd_ps(_mm512_load_ps(a + i + 48), _mm512_load_ps(b + i + 48), acc3);
    }
    __m512 acc = _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
    for (; i + 16 <= n; i += 16)
        acc = _mm512_fmadd_ps(_mm512_load_ps(a + i), _mm512_load_ps(b + i), acc);
    float sum = _mm512_reduce_add_ps(acc);
    for (; i < n; i++) sum += a[i] * b[i];
    return sum;
}
__attribute__((hot, target("avx512f,fma")))
void matvec_relu_intrin(const float* __restrict__ w, const float* __restrict__ x,
                        const float* __restrict__ bias, float* __restrict__ y,
                        int rows, int cols) {
    for (int r = 0; r < rows; r++) {
        const float* __restrict__ wr = w + (size_t)r * cols;
        __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
        __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
        int i = 0;
        for (; i + 64 <= cols; i += 64) {
            acc0 = _mm512_fmadd_ps(_mm512_load_ps(wr + i), _mm512_load_ps(x + i), acc0);
            acc1 = _mm512_fmadd_ps(_mm512_load_ps(wr + i + 16), _mm512_load_ps(x + i + 16), acc1);
            acc2 = _mm512_fmadd_ps(_mm512_load_ps(wr + i + 32), _mm512_load_ps(x + i + 32), acc2);
            acc3 = _mm512_fmadd_ps(_mm512_load_ps(wr + i + 48), _mm512_load_ps(x + i + 48), acc3);
        }
        __m512 acc = _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
        for (; i + 16 <= cols; i += 16)
            acc = _mm512_fmadd_ps(_mm512_load_ps(wr + i), _mm512_load_ps(x + i), acc);
        float sum = _mm512_reduce_add_ps(acc) + bias[r];
        y[r] = sum > 0.0f ? sum : 0.0f;
    }
}

static bool close(double got, double ref, double tol) {
    return std::fabs(got - ref) <= tol + 1e-4 * std::fabs(ref);
}

int main() {
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> uf(-1.0f, 1.0f);
    int checked = 0;

    std::vector<int> sizes = {0,1,2,3,7,15,16,17,31,32,33,63,64,65,100,127,128,129,
                              255,256,257,1000,4096,8192};
    for (int n : sizes) {
        Aligned<float> a(n), b(n), y(n), yref(n);
        for (int i = 0; i < n; i++) { a[i] = uf(rng); b[i] = uf(rng); y[i] = uf(rng); }
        double ref = 0;
        for (int i = 0; i < n; i++) ref += (double)a[i] * b[i];
        struct { const char* name; float (*fn)(const float*, const float*, int); } dots[] = {
            {"dot_simd1", dot_simd1}, {"dot_simd", dot_simd},
            {"dot_simd_pf", dot_simd_pf}, {"dot_simd8", dot_simd8},
            {"dot_tuned", dot_tuned}};
        for (auto& d : dots) {
            if (!close(d.fn(a.p, b.p, n), ref, 1e-3)) {
                printf("MISMATCH %s n=%d\n", d.name, n); return 1;
            }
            checked++;
        }
        float alpha = 0.375f;
        for (int i = 0; i < n; i++) yref[i] = std::max(alpha * a[i] + y[i], 0.0f);
        Aligned<float> y2(n);
        for (int i = 0; i < n; i++) y2[i] = y[i];
        saxpy_relu_simd(alpha, a.p, y.p, n);
        saxpy_relu_simd_nt(alpha, a.p, y2.p, n);
        for (int i = 0; i < n; i++) {
            if (!close(y[i], yref[i], 1e-6)) { printf("MISMATCH saxpy_relu_simd n=%d i=%d\n", n, i); return 1; }
            if (!close(y2[i], yref[i], 1e-6)) { printf("MISMATCH saxpy_relu_simd_nt n=%d i=%d\n", n, i); return 1; }
        }
        checked += 2;
    }

    // matvec: cols は16の倍数（SIMD版の前提）
    std::vector<std::pair<int,int>> shapes = {{0,16},{1,16},{3,32},{16,16},{33,64},{128,64},{64,128},{7,512}};
    for (auto [rows, cols] : shapes) {
        Aligned<float> w((size_t)rows * cols), x(cols), bias(rows), y(rows);
        for (size_t i = 0; i < (size_t)rows * cols; i++) w[i] = uf(rng);
        for (int i = 0; i < cols; i++) x[i] = uf(rng);
        for (int i = 0; i < rows; i++) bias[i] = uf(rng);
        matvec_relu_simd(w.p, x.p, bias.p, y.p, rows, cols);
        for (int r = 0; r < rows; r++) {
            double ref = bias[r];
            for (int c = 0; c < cols; c++) ref += (double)w[(size_t)r * cols + c] * x[c];
            if (!close(y[r], std::max(ref, 0.0), 1e-3)) {
                printf("MISMATCH matvec_relu_simd %dx%d r=%d\n", rows, cols, r);
                return 1;
            }
        }
        checked++;
    }
    printf("verify: %d cases OK\n", checked);

    auto bench = [](const char* name, int reps, auto&& fn) {
        double best = 1e100;
        double sink = 0;
        for (int trial = 0; trial < 7; trial++) {
            auto t0 = std::chrono::steady_clock::now();
            sink += fn(reps);
            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            best = std::min(best, ms);
        }
        printf("%-28s best %.3f ms (sink=%f)\n", name, best, sink);
        return best;
    };

    // tune.py の実測選択ではスコア対象（dot dragster tuned）だけ測る。
    // 比較用ベンチは人間向けで、計測前のキャッシュを汚すため省く。
    const bool only_tuned = getenv("DRAGSTER_BENCH_ONLY_TUNED") != nullptr;
    {
        // データサイズとキャッシュ状態は計測条件（候補ではない）。
        // tune.py --data-size / --cache-state が環境変数で指定する。
        // 既定8192要素・状態なし。l1/l2/l3 は温めて（warmup）測り、
        // mem は rep ごとに clflush で冷やしてから測る（作業集合が
        // 前提上限でL3を超えられなくてもメモリ条件にできる）。
        const char* env_n = getenv("DRAGSTER_BENCH_N");
        const int N = env_n ? atoi(env_n) : 8192;
        const char* env_cs = getenv("DRAGSTER_CACHE_STATE");
        const char* cache_state = env_cs ? env_cs : "none";
        const bool cold = std::string(cache_state) == "mem";
        if (!cold && std::string(cache_state) != "none" &&
            std::string(cache_state) != "l1" &&
            std::string(cache_state) != "l2" &&
            std::string(cache_state) != "l3") {
            fprintf(stderr, "unknown DRAGSTER_CACHE_STATE=%s\n", cache_state);
            return 2;
        }
        // 1 trial の総要素数をほぼ一定に（大きいNで下限100回に
        // 張り付いて無駄に長くならないよう下限は20回）。
        const int REPS = std::max(20, 5000 * 8192 / std::max(1, N));
        printf("dot bench N=%d reps=%d\n", N, REPS);
        Aligned<float> a(N), b(N);
        for (int i = 0; i < N; i++) { a[i] = uf(rng); b[i] = uf(rng); }
        if (!only_tuned) {
            bench("dot cpp", REPS, [&](int reps) {
                double s = 0; for (int r = 0; r < reps; r++) s += dot_cpp(a.p, b.p, N); return s; });
            // 前提 n<=65536 の版は大きいNでは測らない（前提違反を
            // 黙って踏まない。dot_tuned の前提は n<=1048576）。
            if (N <= 65536) {
                bench("dot dragster scalar", REPS, [&](int reps) {
                    double s = 0; for (int r = 0; r < reps; r++) s += dot(a.p, b.p, N); return s; });
                bench("dot dragster simd1", REPS, [&](int reps) {
                    double s = 0; for (int r = 0; r < reps; r++) s += dot_simd1(a.p, b.p, N); return s; });
                bench("dot dragster simd4", REPS, [&](int reps) {
                    double s = 0; for (int r = 0; r < reps; r++) s += dot_simd(a.p, b.p, N); return s; });
                bench("dot dragster simd4+pf", REPS, [&](int reps) {
                    double s = 0; for (int r = 0; r < reps; r++) s += dot_simd_pf(a.p, b.p, N); return s; });
                bench("dot dragster simd8", REPS, [&](int reps) {
                    double s = 0; for (int r = 0; r < reps; r++) s += dot_simd8(a.p, b.p, N); return s; });
            } else {
                printf("dot dragster scalar/simd1/simd4/simd4+pf/simd8 "
                       "skipped (premise n<=65536 < N=%d)\n", N);
            }
        }
        if (cold) {
            printf("cache-state %s flush=clflush-per-rep warmup_reps=0\n",
                   cache_state);
            double best = 1e100, sink = 0;
            for (int trial = 0; trial < 7; trial++) {
                double ms = 0;
                for (int r = 0; r < REPS; r++) {
                    for (int i = 0; i < N; i += 16) {
                        _mm_clflush(a.p + i);
                        _mm_clflush(b.p + i);
                    }
                    _mm_mfence();
                    auto t0 = std::chrono::steady_clock::now();
                    sink += dot_tuned(a.p, b.p, N);
                    auto t1 = std::chrono::steady_clock::now();
                    ms += std::chrono::duration<double, std::milli>(
                              t1 - t0).count();
                }
                best = std::min(best, ms);
            }
            printf("%-28s best %.3f ms (sink=%f)\n",
                   "dot dragster tuned", best, sink);
        } else {
            // 温める: 1 trial 分を計測前に回し、常駐レベルと周波数を
            // 落ち着かせる（only_tuned 時も条件を自己完結させる）。
            double warm_sink = 0;
            for (int r = 0; r < REPS; r++) warm_sink += dot_tuned(a.p, b.p, N);
            printf("cache-state %s flush=none warmup_reps=%d "
                   "(warm_sink=%f)\n", cache_state, REPS, warm_sink);
            bench("dot dragster tuned", REPS, [&](int reps) {
                double s = 0; for (int r = 0; r < reps; r++) s += dot_tuned(a.p, b.p, N); return s; });
        }
        if (!only_tuned) {
            bench("dot cpp intrinsics", REPS, [&](int reps) {
                double s = 0; for (int r = 0; r < reps; r++) s += dot_intrin(a.p, b.p, N); return s; });
        }
    }
    if (!only_tuned) {
        const int R = 512, C = 512, REPS = 200;
        Aligned<float> w((size_t)R * C), x(C), bias(R), y(R);
        for (size_t i = 0; i < (size_t)R * C; i++) w[i] = uf(rng);
        for (int i = 0; i < C; i++) x[i] = uf(rng);
        for (int i = 0; i < R; i++) bias[i] = uf(rng);
        bench("matvec cpp", REPS, [&](int reps) {
            double s = 0;
            for (int r = 0; r < reps; r++) { matvec_relu_cpp(w.p, x.p, bias.p, y.p, R, C); s += y[r % R]; }
            return s; });
        bench("matvec dragster scalar", REPS, [&](int reps) {
            double s = 0;
            for (int r = 0; r < reps; r++) { matvec_relu(w.p, x.p, bias.p, y.p, R, C); s += y[r % R]; }
            return s; });
        bench("matvec dragster simd", REPS, [&](int reps) {
            double s = 0;
            for (int r = 0; r < reps; r++) { matvec_relu_simd(w.p, x.p, bias.p, y.p, R, C); s += y[r % R]; }
            return s; });
        bench("matvec cpp intrinsics", REPS, [&](int reps) {
            double s = 0;
            for (int r = 0; r < reps; r++) { matvec_relu_intrin(w.p, x.p, bias.p, y.p, R, C); s += y[r % R]; }
            return s; });
    }
    for (int N : {65536, 1048576}) {
        if (only_tuned) break;
        const int REPS = N == 65536 ? 2000 : 200;
        Aligned<float> x(N), y(N), y0(N);
        for (int i = 0; i < N; i++) { x[i] = std::fabs(uf(rng)); y0[i] = uf(rng); }
        char label[64];
        if (N <= 65536) {  // 従来版 saxpy_relu の前提は n<=65536
            snprintf(label, sizeof label, "saxpy_relu dragster scalar N=%d", N);
            bench(label, REPS, [&](int reps) {
                for (int i = 0; i < N; i++) y[i] = y0[i];
                for (int r = 0; r < reps; r++) saxpy_relu(0.001f, x.p, y.p, N);
                return (double)y[N / 2]; });
        }
        snprintf(label, sizeof label, "saxpy_relu dragster simd N=%d", N);
        bench(label, REPS, [&](int reps) {
            for (int i = 0; i < N; i++) y[i] = y0[i];
            for (int r = 0; r < reps; r++) saxpy_relu_simd(0.001f, x.p, y.p, N);
            return (double)y[N / 2]; });
        snprintf(label, sizeof label, "saxpy_relu dragster simd_nt N=%d", N);
        bench(label, REPS, [&](int reps) {
            for (int i = 0; i < N; i++) y[i] = y0[i];
            for (int r = 0; r < reps; r++) saxpy_relu_simd_nt(0.001f, x.p, y.p, N);
            return (double)y[N / 2]; });
    }
    return 0;
}
