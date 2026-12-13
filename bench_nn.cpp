// Dragster版 nn.dsr の照合 + ベンチ
// C++参照（-O3 -march=native -ffast-math、__restrict__付き）と同一条件で比較。
// 浮動小数点は fast-math 前提のためビット一致は求めず許容誤差で照合する。
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include <algorithm>
#include <random>
#include <vector>

extern "C" {
float dot(const float* a, const float* b, int n);
float dot_relu(const float* a, const float* b, int n);
double dot64(const double* a, const double* b, int n);
void matvec_relu(const float* w, const float* x, const float* bias,
                 float* y, int rows, int cols);
void saxpy(float alpha, const float* x, float* y, int n);
void saxpy_relu(float alpha, const float* x, float* y, int n);
void relu_inplace(float* y, int n);
void clamp_vec(float* y, float lo, float hi, int n);
double sumsq(const float* x, int n);
}

// 64バイト整列バッファ（Dragster側の align=64 前提を満たす）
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

// ---- C++版（ベンチ比較用） ----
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
__attribute__((hot))
void saxpy_relu_cpp(float alpha, const float* __restrict__ x,
                    float* __restrict__ y, int n) {
    for (int i = 0; i < n; i++) y[i] = alpha * x[i] + y[i];
    for (int i = 0; i < n; i++) y[i] = y[i] > 0.0f ? y[i] : 0.0f;
}

static bool close(double got, double ref, double tol) {
    return std::fabs(got - ref) <= tol + 1e-4 * std::fabs(ref);
}

int main() {
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> uf(-1.0f, 1.0f);
    int checked = 0;

    std::vector<int> sizes = {0,1,2,3,7,16,17,63,64,65,100,255,256,257,1000,4096};
    for (int n : sizes) {
        Aligned<float> a(n), b(n), y(n), yref(n);
        Aligned<double> a64(n), b64(n);
        for (int i = 0; i < n; i++) {
            a[i] = uf(rng); b[i] = uf(rng);
            a64[i] = a[i]; b64[i] = b[i];
            y[i] = uf(rng);
        }
        double ref = 0;
        for (int i = 0; i < n; i++) ref += (double)a[i] * b[i];
        if (!close(dot(a.p, b.p, n), ref, 1e-3)) { printf("MISMATCH dot n=%d\n", n); return 1; }
        if (!close(dot_relu(a.p, b.p, n), std::max(ref, 0.0), 1e-3)) { printf("MISMATCH dot_relu n=%d\n", n); return 1; }
        if (!close(dot64(a64.p, b64.p, n), ref, 1e-9)) { printf("MISMATCH dot64 n=%d\n", n); return 1; }
        checked += 3;

        float alpha = 0.375f;
        for (int i = 0; i < n; i++) yref[i] = std::max(alpha * a[i] + y[i], 0.0f);
        saxpy_relu(alpha, a.p, y.p, n);
        for (int i = 0; i < n; i++)
            if (!close(y[i], yref[i], 1e-6)) { printf("MISMATCH saxpy_relu n=%d i=%d\n", n, i); return 1; }
        checked++;

        for (int i = 0; i < n; i++) y[i] = uf(rng) * 2.0f;
        for (int i = 0; i < n; i++) yref[i] = std::min(std::max(y[i], -0.5f), 0.25f);
        clamp_vec(y.p, -0.5f, 0.25f, n);
        for (int i = 0; i < n; i++)
            if (!close(y[i], yref[i], 1e-6)) { printf("MISMATCH clamp_vec n=%d i=%d\n", n, i); return 1; }
        checked++;

        if (n <= 1024) {
            double ss = 0;
            for (int i = 0; i < n; i++) ss += (double)a[i] * a[i];
            if (!close(sumsq(a.p, n), ss, 1e-4)) { printf("MISMATCH sumsq n=%d\n", n); return 1; }
            checked++;
        }
    }

    std::vector<std::pair<int,int>> shapes = {{0,5},{1,1},{3,7},{16,16},{33,65},{128,64},{64,128}};
    for (auto [rows, cols] : shapes) {
        Aligned<float> w((size_t)rows * cols), x(cols), bias(rows), y(rows);
        for (size_t i = 0; i < (size_t)rows * cols; i++) w[i] = uf(rng);
        for (int i = 0; i < cols; i++) x[i] = uf(rng);
        for (int i = 0; i < rows; i++) bias[i] = uf(rng);
        matvec_relu(w.p, x.p, bias.p, y.p, rows, cols);
        for (int r = 0; r < rows; r++) {
            double ref = bias[r];
            for (int c = 0; c < cols; c++) ref += (double)w[(size_t)r * cols + c] * x[c];
            if (!close(y[r], std::max(ref, 0.0), 1e-3)) {
                printf("MISMATCH matvec_relu %dx%d r=%d got=%f ref=%f\n", rows, cols, r, y[r], std::max(ref, 0.0));
                return 1;
            }
        }
        checked++;
    }
    printf("verify: %d cases OK\n", checked);

    // ---- ベンチ（同一バイナリ内で交互測定） ----
    auto bench = [](const char* name, int reps, auto&& fn) {
        double best = 1e100;
        double sink = 0;
        for (int trial = 0; trial < 5; trial++) {
            auto t0 = std::chrono::steady_clock::now();
            sink += fn(reps);
            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            best = std::min(best, ms);
        }
        printf("%-28s best %.3f ms (sink=%f)\n", name, best, sink);
    };

    {
        const int N = 8192, REPS = 5000;
        Aligned<float> a(N), b(N);
        for (int i = 0; i < N; i++) { a[i] = uf(rng); b[i] = uf(rng); }
        bench("dot cpp", REPS, [&](int reps) {
            double s = 0; for (int r = 0; r < reps; r++) s += dot_cpp(a.p, b.p, N); return s;
        });
        bench("dot dragster", REPS, [&](int reps) {
            double s = 0; for (int r = 0; r < reps; r++) s += dot(a.p, b.p, N); return s;
        });
    }
    {
        const int R = 512, C = 512, REPS = 200;
        Aligned<float> w((size_t)R * C), x(C), bias(R), y(R);
        for (size_t i = 0; i < (size_t)R * C; i++) w[i] = uf(rng);
        for (int i = 0; i < C; i++) x[i] = uf(rng);
        for (int i = 0; i < R; i++) bias[i] = uf(rng);
        bench("matvec_relu cpp", REPS, [&](int reps) {
            double s = 0;
            for (int r = 0; r < reps; r++) { matvec_relu_cpp(w.p, x.p, bias.p, y.p, R, C); s += y[r % R]; }
            return s;
        });
        bench("matvec_relu dragster", REPS, [&](int reps) {
            double s = 0;
            for (int r = 0; r < reps; r++) { matvec_relu(w.p, x.p, bias.p, y.p, R, C); s += y[r % R]; }
            return s;
        });
    }
    {
        const int N = 65536, REPS = 2000;
        Aligned<float> x(N), y(N), y0(N);
        for (int i = 0; i < N; i++) { x[i] = std::fabs(uf(rng)); y0[i] = uf(rng); }
        bench("saxpy_relu cpp", REPS, [&](int reps) {
            for (int i = 0; i < N; i++) y[i] = y0[i];
            for (int r = 0; r < reps; r++) saxpy_relu_cpp(0.001f, x.p, y.p, N);
            return (double)y[N / 2];
        });
        bench("saxpy_relu dragster", REPS, [&](int reps) {
            for (int i = 0; i < N; i++) y[i] = y0[i];
            for (int r = 0; r < reps; r++) saxpy_relu(0.001f, x.p, y.p, N);
            return (double)y[N / 2];
        });
    }
    return 0;
}
