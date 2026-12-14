// Dragster版 @parallel の照合 + ベンチ
// 比較: Dragster単スレッド版（nn.dsr / nn_simd.dsr）、C++単スレッド版、
// C++自前スレッドプール版、本物のOpenMP版（-fopenmp）。
// Dragster側は pthread をIR内蔵プールで呼ぶだけなので、追加リンク
// フラグは不要（glibcでは -pthread なしでもリンクできる）。
// スレッド数は環境変数 DRAGSTER_THREADS / OMP_NUM_THREADS で変える。
//
// 計測はプロセスを分けること（両プールのスピン待ちがCPUを取り合って
// 数字が壊れるため）:
//   ./bench_parallel dragster   # 照合 + Dragster/C++単/C++自前プール
//   ./bench_parallel openmp     # OpenMPのみ（Dragsterプールは起動しない）
//   ./bench_parallel verify     # 照合のみ
// 引数なしは全部入り（同一プロセス。数字は参考値）。
// OpenMP版のビルド例（libompがある環境）:
//   clang++ -O3 -march=native -ffast-math -fopenmp bench/bench_parallel.cpp \
//       parallel.ll nn.ll nn_simd.ll -o bench_parallel
// libompがない環境では、.ll を clang++ で .o にしてから
// g++ -fopenmp（libgomp）でリンクする:
//   clang++ -O3 -march=native -c parallel.ll -o parallel.o （nn等も同様）
//   g++ -O3 -march=native -ffast-math -fopenmp bench/bench_parallel.cpp \
//       parallel.o nn.o nn_simd.o -o bench_parallel
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include <algorithm>
#include <random>
#include <vector>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <cstring>

extern "C" {
// examples/parallel.dsr
void matvec_relu_par(const float* w, const float* x, const float* bias,
                     float* y, int rows, int cols);
void matvec_relu_par_simd(const float* w, const float* x, const float* bias,
                          float* y, int rows, int cols);
void saxpy_relu_par(float alpha, const float* x, float* y, int n);
void saxpy_relu_par_simd(float alpha, const float* x, float* y, int n);
void relu_inplace_par2(float* y, int n);
// examples/nn.dsr（単スレッド版）
void matvec_relu(const float* w, const float* x, const float* bias,
                 float* y, int rows, int cols);
// examples/nn_simd.dsr（単スレッドSIMD版）
void matvec_relu_simd(const float* w, const float* x, const float* bias,
                      float* y, int rows, int cols);
void saxpy_relu_simd(float alpha, const float* x, float* y, int n);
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


// ---- C++自前スレッドプール（比較用。Dragster側と同じ静的分割） ----
struct CppPool {
    int T;
    std::vector<std::thread> workers;
    std::mutex m;
    std::condition_variable cv_work, cv_done;
    std::function<void(int, int)> job;
    long generation = 0;
    int remaining = 0;
    explicit CppPool(int t) : T(t) {
        for (int tid = 1; tid < T; tid++) {
            workers.emplace_back([this, tid] {
                long seen = 0;
                std::unique_lock<std::mutex> lk(m);
                for (;;) {
                    cv_work.wait(lk, [&] { return generation != seen; });
                    seen = generation;
                    auto fn = job;
                    lk.unlock();
                    fn(tid, T);
                    lk.lock();
                    if (--remaining == 0) cv_done.notify_one();
                }
            });
        }
        for (auto& th : workers) th.detach();
    }
    void run(std::function<void(int, int)> fn) {
        if (T == 1) { fn(0, 1); return; }
        {
            std::lock_guard<std::mutex> lk(m);
            job = fn;
            remaining = T - 1;
            generation++;
        }
        cv_work.notify_all();
        fn(0, T);
        std::unique_lock<std::mutex> lk(m);
        cv_done.wait(lk, [&] { return remaining == 0; });
    }
};
static CppPool& cpp_pool() {
    static CppPool* pool_ptr = new CppPool([] {
        const char* e = getenv("DRAGSTER_THREADS");
        int t = e ? atoi(e) : (int)std::thread::hardware_concurrency();
        return std::max(1, std::min(64, t));
    }());
    return *pool_ptr;  // デストラクタで待機中ワーカを壊さないようリーク
}
template <typename F>
static void parallel_for_cpp(int n, F&& body) {
    cpp_pool().run([&](int tid, int T) {
        int chunk = (n + T - 1) / T;
        int lo = std::min(tid * chunk, n);
        int hi = std::min(lo + chunk, n);
        for (int i = lo; i < hi; i++) body(i);
    });
}

// ---- C++参照 ----
static void matvec_relu_ref(const float* __restrict__ w, const float* __restrict__ x,
                            const float* __restrict__ bias, float* __restrict__ y,
                            int rows, int cols) {
    for (int r = 0; r < rows; r++) {
        double sum = bias[r];
        for (int c = 0; c < cols; c++) sum += (double)w[(size_t)r * cols + c] * x[c];
        y[r] = sum > 0 ? (float)sum : 0.0f;
    }
}
__attribute__((hot))
static void matvec_relu_cpp(const float* __restrict__ w, const float* __restrict__ x,
                            const float* __restrict__ bias, float* __restrict__ y,
                            int rows, int cols) {
    for (int r = 0; r < rows; r++) {
        float sum = bias[r];
        const float* __restrict__ wr = w + (size_t)r * cols;
        for (int c = 0; c < cols; c++) sum += wr[c] * x[c];
        y[r] = sum > 0.0f ? sum : 0.0f;
    }
}
__attribute__((hot))
static void matvec_relu_cpp_pool(const float* __restrict__ w, const float* __restrict__ x,
                            const float* __restrict__ bias, float* __restrict__ y,
                            int rows, int cols) {
parallel_for_cpp(rows, [&](int r) {
        float sum = bias[r];
        const float* __restrict__ wr = w + (size_t)r * cols;
        for (int c = 0; c < cols; c++) sum += wr[c] * x[c];
        y[r] = sum > 0.0f ? sum : 0.0f;
    });
}
__attribute__((hot))
static void saxpy_relu_cpp(float alpha, const float* __restrict__ x,
                           float* __restrict__ y, int n) {
    for (int i = 0; i < n; i++) {
        float v = alpha * x[i] + y[i];
        y[i] = v > 0.0f ? v : 0.0f;
    }
}
__attribute__((hot))
static void saxpy_relu_cpp_pool(float alpha, const float* __restrict__ x,
                           float* __restrict__ y, int n) {
parallel_for_cpp(n, [&](int i) {
        float v = alpha * x[i] + y[i];
        y[i] = v > 0.0f ? v : 0.0f;
    });
}

// ---- 本物のOpenMP版（比較用。計測は別プロセスで） ----
__attribute__((hot))
static void matvec_relu_openmp(const float* __restrict__ w, const float* __restrict__ x,
                               const float* __restrict__ bias, float* __restrict__ y,
                               int rows, int cols) {
#pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; r++) {
        float sum = bias[r];
        const float* __restrict__ wr = w + (size_t)r * cols;
        for (int c = 0; c < cols; c++) sum += wr[c] * x[c];
        y[r] = sum > 0.0f ? sum : 0.0f;
    }
}
__attribute__((hot))
static void saxpy_relu_openmp(float alpha, const float* __restrict__ x,
                              float* __restrict__ y, int n) {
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
static double bench_best(F&& f, int rounds = 5) {
    double best = 1e100;
    for (int i = 0; i < rounds; i++) {
        auto t0 = std::chrono::steady_clock::now();
        f();
        auto t1 = std::chrono::steady_clock::now();
        best = std::min(best, std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    return best;
}

int main(int argc, char** argv) {
    const char* mode = argc > 1 ? argv[1] : "all";
    const bool do_verify = std::strcmp(mode, "openmp") != 0;
    const bool do_dragster = std::strcmp(mode, "dragster") == 0
        || std::strcmp(mode, "all") == 0;
    const bool do_openmp = std::strcmp(mode, "openmp") == 0
        || std::strcmp(mode, "all") == 0;
    if (!do_verify && !do_dragster && !do_openmp
            && std::strcmp(mode, "verify") != 0) {
        printf("usage: %s [dragster|openmp|verify|all]\n", argv[0]);
        return 2;
    }
#ifndef _OPENMP
    if (do_openmp && std::strcmp(mode, "all") != 0) {
        printf("built without -fopenmp; OpenMP bench unavailable\n");
        return 2;
    }
#endif
    const char* env = getenv("DRAGSTER_THREADS");
    const char* omp_env = getenv("OMP_NUM_THREADS");
    printf("mode=%s DRAGSTER_THREADS=%s OMP_NUM_THREADS=%s\n", mode,
           env ? env : "(unset: affinity CPUs)",
           omp_env ? omp_env : "(unset)");
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> uf(-1.0f, 1.0f);
    int checked = 0, failed = 0;
    auto check = [&](bool ok, const char* what) {
        checked++;
        if (!ok) { failed++; printf("FAIL: %s\n", what); }
    };

    if (do_verify) {
    // ---- 照合: matvec（行数がスレッド数で割り切れないケース含む） ----
    for (auto [rows, cols] : std::vector<std::pair<int,int>>{
             {0,16},{1,16},{2,16},{3,16},{5,16},{17,16},{100,64},
             {511,512},{512,512},{513,512},{777,256},{1024,1024}}) {
        Aligned<float> w((size_t)rows * cols), x(cols), bias(rows),
            y(rows), y2(rows), yref(rows);
        for (size_t i = 0; i < (size_t)rows * cols; i++) w[i] = uf(rng) * 0.05f;
        for (int i = 0; i < cols; i++) x[i] = uf(rng);
        for (int i = 0; i < rows; i++) bias[i] = uf(rng);
        matvec_relu_ref(w.p, x.p, bias.p, yref.p, rows, cols);
        matvec_relu_par(w.p, x.p, bias.p, y.p, rows, cols);
        matvec_relu_par_simd(w.p, x.p, bias.p, y2.p, rows, cols);
        bool ok = true, ok2 = true;
        for (int i = 0; i < rows; i++) {
            ok &= close(y[i], yref[i], 1e-3);
            ok2 &= close(y2[i], yref[i], 1e-3);
        }
        check(ok, "matvec_relu_par");
        check(ok2, "matvec_relu_par_simd");
    }
    // 非16倍数cols（par版のみ）
    for (auto [rows, cols] : std::vector<std::pair<int,int>>{{7,13},{100,37},{333,100}}) {
        Aligned<float> w((size_t)rows * cols), x(cols), bias(rows), y(rows), yref(rows);
        for (size_t i = 0; i < (size_t)rows * cols; i++) w[i] = uf(rng) * 0.05f;
        for (int i = 0; i < cols; i++) x[i] = uf(rng);
        for (int i = 0; i < rows; i++) bias[i] = uf(rng);
        matvec_relu_ref(w.p, x.p, bias.p, yref.p, rows, cols);
        matvec_relu_par(w.p, x.p, bias.p, y.p, rows, cols);
        bool ok = true;
        for (int i = 0; i < rows; i++) ok &= close(y[i], yref[i], 1e-3);
        check(ok, "matvec_relu_par odd cols");
    }
    // ---- 照合: saxpy / relu ----
    for (int n : {0,1,2,15,16,17,31,100,1000,65537,1000003}) {
        Aligned<float> x(n), y(n), y2(n), yref(n);
        for (int i = 0; i < n; i++) { x[i] = uf(rng); y[i] = uf(rng); }
        for (int i = 0; i < n; i++) {
            float v = 0.5f * x[i] + y[i];
            yref[i] = v > 0 ? v : 0.0f;
            y2[i] = y[i];
        }
        saxpy_relu_par(0.5f, x.p, y.p, n);
        saxpy_relu_par_simd(0.5f, x.p, y2.p, n);
        bool ok = true, ok2 = true;
        for (int i = 0; i < n; i++) {
            ok &= close(y[i], yref[i], 1e-5);
            ok2 &= close(y2[i], yref[i], 1e-5);
        }
        check(ok, "saxpy_relu_par");
        check(ok2, "saxpy_relu_par_simd");
        relu_inplace_par2(y.p, n);
        bool ok3 = true;
        for (int i = 0; i < n; i++) ok3 &= (y[i] >= 0.0f);
        check(ok3, "relu_inplace_par2");
    }
    // 繰り返し呼び出し（プール再利用・世代管理の確認）
    {
        const int rows = 256, cols = 256;
        Aligned<float> w((size_t)rows * cols), x(cols), bias(rows), y(rows), yref(rows);
        for (size_t i = 0; i < (size_t)rows * cols; i++) w[i] = uf(rng) * 0.05f;
        for (int i = 0; i < cols; i++) x[i] = uf(rng);
        for (int i = 0; i < rows; i++) bias[i] = uf(rng);
        matvec_relu_ref(w.p, x.p, bias.p, yref.p, rows, cols);
        bool ok = true;
        for (int rep = 0; rep < 200; rep++) {
            matvec_relu_par(w.p, x.p, bias.p, y.p, rows, cols);
            for (int i = 0; i < rows; i++) ok &= close(y[i], yref[i], 1e-3);
        }
        check(ok, "matvec_relu_par x200 repeat");
    }
    printf("verify: %d checks, %d failed\n", checked, failed);
    if (failed) return 1;
    if (std::strcmp(mode, "verify") == 0) return 0;
    }

    volatile float sink = 0;
    // ---- ベンチ: matvec 512x512（小さい: 起床コストが見える） ----
    for (auto [rows, cols, reps] : std::vector<std::tuple<int,int,int>>{
             {512, 512, 500}, {2048, 2048, 50}}) {
        Aligned<float> w((size_t)rows * cols), x(cols), bias(rows), y(rows);
        for (size_t i = 0; i < (size_t)rows * cols; i++) w[i] = uf(rng) * 0.05f;
        for (int i = 0; i < cols; i++) x[i] = uf(rng);
        for (int i = 0; i < rows; i++) bias[i] = uf(rng);
        auto run = [&](auto&& fn) {
            return bench_best([&] {
                for (int i = 0; i < reps; i++) fn();
                sink += y[rows / 2];
            });
        };
        if (do_dragster) {
            printf("matvec+ReLU %dx%d x%d: C++ %.2fms / Dragster単 %.2fms / "
                   "Dragster単SIMD %.2fms / C++自前プール %.2fms / "
                   "Dragster並列 %.2fms / Dragster並列+SIMD %.2fms\n",
                   rows, cols, reps,
                   run([&]{ matvec_relu_cpp(w.p, x.p, bias.p, y.p, rows, cols); }),
                   run([&]{ matvec_relu(w.p, x.p, bias.p, y.p, rows, cols); }),
                   run([&]{ matvec_relu_simd(w.p, x.p, bias.p, y.p, rows, cols); }),
                   run([&]{ matvec_relu_cpp_pool(w.p, x.p, bias.p, y.p, rows, cols); }),
                   run([&]{ matvec_relu_par(w.p, x.p, bias.p, y.p, rows, cols); }),
                   run([&]{ matvec_relu_par_simd(w.p, x.p, bias.p, y.p, rows, cols); }));
        }
        if (do_openmp) {
            printf("matvec+ReLU %dx%d x%d: C++ %.2fms / OpenMP %.2fms\n",
                   rows, cols, reps,
                   run([&]{ matvec_relu_cpp(w.p, x.p, bias.p, y.p, rows, cols); }),
                   run([&]{ matvec_relu_openmp(w.p, x.p, bias.p, y.p, rows, cols); }));
        }
    }
    // ---- ベンチ: saxpy ----
    for (auto [n, reps] : std::vector<std::pair<int,int>>{
             {65536, 2000}, {1048576, 400}}) {
        Aligned<float> x(n), y(n);
        for (int i = 0; i < n; i++) { x[i] = uf(rng); y[i] = uf(rng); }
        auto run = [&](auto&& fn) {
            return bench_best([&] {
                for (int i = 0; i < reps; i++) fn();
                sink += y[n / 2];
            });
        };
        if (do_dragster) {
            printf("saxpy+ReLU n=%d x%d: C++ %.2fms / Dragster単SIMD %.2fms / "
                   "C++自前プール %.2fms / Dragster並列 %.2fms / "
                   "Dragster並列+SIMD %.2fms\n",
                   n, reps,
                   run([&]{ saxpy_relu_cpp(0.5f, x.p, y.p, n); }),
                   run([&]{ saxpy_relu_simd(0.5f, x.p, y.p, n); }),
                   run([&]{ saxpy_relu_cpp_pool(0.5f, x.p, y.p, n); }),
                   run([&]{ saxpy_relu_par(0.5f, x.p, y.p, n); }),
                   run([&]{ saxpy_relu_par_simd(0.5f, x.p, y.p, n); }));
        }
        if (do_openmp) {
            printf("saxpy+ReLU n=%d x%d: C++ %.2fms / OpenMP %.2fms\n",
                   n, reps,
                   run([&]{ saxpy_relu_cpp(0.5f, x.p, y.p, n); }),
                   run([&]{ saxpy_relu_openmp(0.5f, x.p, y.p, n); }));
        }
    }
    printf("sink=%f\n", (float)sink);
    return 0;
}
