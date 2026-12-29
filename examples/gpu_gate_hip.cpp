// BoardMix gate の実機確認: Dragster 版カーネルと HIP C++ 版カーネルを
// 同じ入力で走らせ、CPU f32 版との誤差と実行時間を比べる。
//
//   dragster --target-triple=amdgcn-amd-amdhsa --target-cpu=gfx1201 \
//       --llvm-version=18 examples/gpu_gate.dsr gpu_gate.ll
//   clang -O2 -target amdgcn-amd-amdhsa -mcpu=gfx1201 -nogpulib \
//       -shared gpu_gate.ll -o gpu_gate.hsaco
//   hipcc -O2 examples/gpu_gate_hip.cpp -o gpu_gate_hip
//   ./gpu_gate_hip gpu_gate.hsaco [iterations]
//
// packed 版 (gate2 / gate4) も同じ入力で測るときは、2つ目の HSACO を渡す:
//   dragster --hsaco -o gpu_gate_packed.hsaco examples/gpu_gate_packed.dsr
//   ./gpu_gate_hip gpu_gate.hsaco 5000 gpu_gate_packed.hsaco
//
// 時間は2通り出す: hipEvent で測った平均と、ホスト側の実時間
// (1000回起動して終了を待つ、を200回測った中央値。1回あたりに換算)。
// 短いカーネルではイベントの値がぶれるので、比較には後者を使う。
//
// 入力は決定的な乱数（u/v/b は標準偏差16、m は標準偏差1/9 の正規分布）。
// 誤差は2通り出す: f16 化した入力を f32 で計算した CPU 版との差
// （蓄積方法だけの差）と、元の f32 入力の CPU 版との差（入力の f16 化込み）。
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CHECK(expr)                                                        \
    do {                                                                   \
        hipError_t err = (expr);                                           \
        if (err != hipSuccess) {                                           \
            std::fprintf(stderr, "%s failed: %s\n", #expr,                 \
                         hipGetErrorString(err));                          \
            return 1;                                                      \
        }                                                                  \
    } while (0)

constexpr int I = 81;
constexpr int K = 320;
constexpr int N = I * K;
constexpr int WALL_BATCHES = 200;
constexpr int WALL_BATCH = 1000;

__global__ __launch_bounds__(320) void gate_f16_hip(
    const __half* u, const __half* v, const __half* m, const __half* b,
    __half* y) {
    const int i = blockIdx.x;
    const int k = threadIdx.x;
    const int r = i * K + k;
    __half acc = b[r];
    for (int j = 0; j < I; ++j)
        acc = __hfma(m[i * I + j], v[j * K + k], acc);
    const __half lo = __float2half(-128.0f);
    const __half hi = __float2half(128.0f);
    const __half cu = __hmin(__hmax(u[r], lo), hi);
    const __half ca = __hmin(__hmax(acc, lo), hi);
    y[r] = __hmul(cu, ca);
}

__global__ __launch_bounds__(320) void gate_f32acc_hip(
    const __half* u, const __half* v, const __half* m, const __half* b,
    __half* y) {
    const int i = blockIdx.x;
    const int k = threadIdx.x;
    const int r = i * K + k;
    float acc = __half2float(b[r]);
    for (int j = 0; j < I; ++j)
        acc = fmaf(__half2float(m[i * I + j]),
                   __half2float(v[j * K + k]), acc);
    const float cu = fminf(fmaxf(__half2float(u[r]), -128.0f), 128.0f);
    const float ca = fminf(fmaxf(acc, -128.0f), 128.0f);
    y[r] = __float2half(cu * ca);
}

static void cpu_ref(const std::vector<float>& u, const std::vector<float>& v,
                    const std::vector<float>& m, const std::vector<float>& b,
                    std::vector<float>& y) {
    for (int i = 0; i < I; ++i) {
        for (int k = 0; k < K; ++k) {
            float acc = b[i * K + k];
            for (int j = 0; j < I; ++j)
                acc = fmaf(m[i * I + j], v[j * K + k], acc);
            const float cu = fminf(fmaxf(u[i * K + k], -128.0f), 128.0f);
            const float ca = fminf(fmaxf(acc, -128.0f), 128.0f);
            y[i * K + k] = cu * ca;
        }
    }
}

static void report(const char* name, const std::vector<__half>& y,
                   const std::vector<float>& ref_f16in,
                   const std::vector<float>& ref_orig) {
    double max1 = 0, mean1 = 0, max2 = 0, mean2 = 0;
    for (int n = 0; n < N; ++n) {
        const double got = __half2float(y[n]);
        const double e1 = std::fabs(got - ref_f16in[n]);
        const double e2 = std::fabs(got - ref_orig[n]);
        max1 = std::fmax(max1, e1);
        mean1 += e1;
        max2 = std::fmax(max2, e2);
        mean2 += e2;
    }
    std::printf("%-18s vs f16-input CPU: max=%8.4f mean=%8.5f | "
                "vs original f32 CPU: max=%8.4f mean=%8.5f\n",
                name, max1, mean1 / N, max2, mean2 / N);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s gpu_gate.hsaco [iterations] [gpu_gate_packed.hsaco]\n",
                     argv[0]);
        return 2;
    }
    const int iters = argc > 2 ? std::atoi(argv[2]) : 5000;

    std::mt19937 rng(20261228);
    std::normal_distribution<float> dist_uvb(0.0f, 16.0f);
    std::normal_distribution<float> dist_m(0.0f, 1.0f / 9.0f);
    std::vector<float> u32(N), v32(N), b32(N), m32(I * I);
    for (auto& x : u32) x = dist_uvb(rng);
    for (auto& x : v32) x = dist_uvb(rng);
    for (auto& x : b32) x = dist_uvb(rng);
    for (auto& x : m32) x = dist_m(rng);

    auto to_half = [](const std::vector<float>& in) {
        std::vector<__half> out(in.size());
        for (size_t n = 0; n < in.size(); ++n) out[n] = __float2half(in[n]);
        return out;
    };
    auto to_float = [](const std::vector<__half>& in) {
        std::vector<float> out(in.size());
        for (size_t n = 0; n < in.size(); ++n) out[n] = __half2float(in[n]);
        return out;
    };
    const auto u16 = to_half(u32), v16 = to_half(v32), b16 = to_half(b32),
               m16 = to_half(m32);

    std::vector<float> ref_orig(N), ref_f16in(N);
    cpu_ref(u32, v32, m32, b32, ref_orig);
    cpu_ref(to_float(u16), to_float(v16), to_float(m16), to_float(b16),
            ref_f16in);

    __half *du, *dv, *dm, *db, *dy;
    CHECK(hipMalloc(&du, N * sizeof(__half)));
    CHECK(hipMalloc(&dv, N * sizeof(__half)));
    CHECK(hipMalloc(&dm, I * I * sizeof(__half)));
    CHECK(hipMalloc(&db, N * sizeof(__half)));
    CHECK(hipMalloc(&dy, N * sizeof(__half)));
    CHECK(hipMemcpy(du, u16.data(), N * sizeof(__half),
                    hipMemcpyHostToDevice));
    CHECK(hipMemcpy(dv, v16.data(), N * sizeof(__half),
                    hipMemcpyHostToDevice));
    CHECK(hipMemcpy(dm, m16.data(), I * I * sizeof(__half),
                    hipMemcpyHostToDevice));
    CHECK(hipMemcpy(db, b16.data(), N * sizeof(__half),
                    hipMemcpyHostToDevice));

    hipModule_t module = nullptr;
    hipFunction_t dragster_f16 = nullptr, dragster_f32acc = nullptr;
    CHECK(hipModuleLoad(&module, argv[1]));
    CHECK(hipModuleGetFunction(&dragster_f16, module, "gate_f16"));
    CHECK(hipModuleGetFunction(&dragster_f32acc, module, "gate_f32acc"));

    hipModule_t packed = nullptr;
    hipFunction_t dragster_gate2 = nullptr, dragster_gate4 = nullptr;
    if (argc > 3) {
        CHECK(hipModuleLoad(&packed, argv[3]));
        CHECK(hipModuleGetFunction(&dragster_gate2, packed, "gate2"));
        CHECK(hipModuleGetFunction(&dragster_gate4, packed, "gate4"));
    }

    hipEvent_t start, stop;
    CHECK(hipEventCreate(&start));
    CHECK(hipEventCreate(&stop));
    std::vector<__half> y(N);

    // launch() は1回起動して hipError_t を返す
    auto run = [&](const char* name, auto launch) -> int {
        CHECK(hipMemset(dy, 0, N * sizeof(__half)));
        for (int n = 0; n < 100; ++n) CHECK(launch());
        CHECK(hipDeviceSynchronize());
        CHECK(hipEventRecord(start));
        for (int n = 0; n < iters; ++n) CHECK(launch());
        CHECK(hipEventRecord(stop));
        CHECK(hipEventSynchronize(stop));
        float ms = 0;
        CHECK(hipEventElapsedTime(&ms, start, stop));

        std::vector<double> us(WALL_BATCHES);
        for (auto& t : us) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int n = 0; n < WALL_BATCH; ++n) CHECK(launch());
            CHECK(hipDeviceSynchronize());
            t = std::chrono::duration<double, std::micro>(
                    std::chrono::steady_clock::now() - t0)
                    .count() /
                WALL_BATCH;
        }
        std::sort(us.begin(), us.end());

        CHECK(hipMemcpy(y.data(), dy, N * sizeof(__half),
                        hipMemcpyDeviceToHost));
        std::printf("%-18s %8.3f us/launch (event)  %8.3f us/launch (wall median)\n",
                    name, ms * 1000.0 / iters, us[WALL_BATCHES / 2]);
        report(name, y, ref_f16in, ref_orig);
        return 0;
    };
    // 1次元起動: grid = I (81), group = threads
    auto run_module = [&](const char* name, hipFunction_t fn, int threads) {
        void* args[] = {&du, &dv, &dm, &db, &dy};
        return run(name, [&] {
            return hipModuleLaunchKernel(fn, I, 1, 1, threads, 1, 1, 0,
                                         nullptr, args, nullptr);
        });
    };
    auto run_hip = [&](const char* name, auto kernel) {
        return run(name, [&] {
            kernel<<<I, K>>>(du, dv, dm, db, dy);
            return hipGetLastError();
        });
    };

    if (run_module("dragster gate_f16", dragster_f16, K)) return 1;
    if (run_module("dragster f32acc", dragster_f32acc, K)) return 1;
    if (run_hip("hip gate_f16", gate_f16_hip)) return 1;
    if (run_hip("hip f32acc", gate_f32acc_hip)) return 1;
    if (packed) {
        if (run_module("dragster gate2", dragster_gate2, K / 2)) return 1;
        if (run_module("dragster gate4", dragster_gate4, K / 4)) return 1;
        CHECK(hipModuleUnload(packed));
    }

    CHECK(hipModuleUnload(module));
    CHECK(hipFree(du));
    CHECK(hipFree(dv));
    CHECK(hipFree(dm));
    CHECK(hipFree(db));
    CHECK(hipFree(dy));
    return 0;
}
