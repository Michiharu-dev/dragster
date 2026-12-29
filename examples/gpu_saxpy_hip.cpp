// Dragster で出した saxpy カーネルを HIP から読み込んで確かめる最小プログラム。
//
//   dragster --target-triple=amdgcn-amd-amdhsa --target-cpu=gfx1201 \
//       --llvm-version=18 examples/gpu_saxpy.dsr gpu_saxpy.ll
//   clang -O2 -target amdgcn-amd-amdhsa -mcpu=gfx1201 -nogpulib \
//       -shared gpu_saxpy.ll -o gpu_saxpy.hsaco
//   hipcc -O2 examples/gpu_saxpy_hip.cpp -o gpu_saxpy_hip
//   ./gpu_saxpy_hip gpu_saxpy.hsaco
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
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

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s gpu_saxpy.hsaco\n", argv[0]);
        return 2;
    }

    constexpr int n = 100000;
    constexpr int group = 256;
    constexpr float a = 2.5f;
    std::vector<float> x(n), y(n), expected(n);
    for (int i = 0; i < n; ++i) {
        x[i] = static_cast<float>(i % 1000) * 0.25f - 100.0f;
        y[i] = static_cast<float>(i % 97) - 48.0f;
        expected[i] = a * x[i] + y[i];
    }

    float *dx = nullptr, *dy = nullptr;
    CHECK(hipMalloc(&dx, n * sizeof(float)));
    CHECK(hipMalloc(&dy, n * sizeof(float)));
    CHECK(hipMemcpy(dx, x.data(), n * sizeof(float),
                    hipMemcpyHostToDevice));
    CHECK(hipMemcpy(dy, y.data(), n * sizeof(float),
                    hipMemcpyHostToDevice));

    hipModule_t module = nullptr;
    hipFunction_t kernel = nullptr;
    CHECK(hipModuleLoad(&module, argv[1]));
    CHECK(hipModuleGetFunction(&kernel, module, "saxpy"));

    int nn = n;
    void* args[] = {&dx, &dy, const_cast<float*>(&a), &nn};
    const unsigned grid = (n + group - 1) / group;
    CHECK(hipModuleLaunchKernel(kernel, grid, 1, 1, group, 1, 1,
                                0, nullptr, args, nullptr));
    CHECK(hipDeviceSynchronize());
    CHECK(hipMemcpy(y.data(), dy, n * sizeof(float),
                    hipMemcpyDeviceToHost));

    double max_err = 0.0;
    for (int i = 0; i < n; ++i)
        max_err = std::fmax(max_err, std::fabs(y[i] - expected[i]));

    CHECK(hipModuleUnload(module));
    CHECK(hipFree(dx));
    CHECK(hipFree(dy));

    std::printf("saxpy n=%d max_err=%g\n", n, max_err);
    return max_err <= 1e-5 ? 0 : 1;
}
