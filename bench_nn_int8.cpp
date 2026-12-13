// Dragster int8積和 第1層風カーネル (examples/nn_int8.dsr) の照合 + ベンチ
// 合成データのみ。整数演算なので照合は完全一致（許容誤差なし）。
// maddubs版の前提範囲: 入力0..127 / 重み-127..127（飽和が起きない範囲）。
// VNNI版は u8/i8 全範囲でも照合する。
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

extern "C" {
void layer_maddubs256(const uint8_t*, const int8_t*, const int32_t*, int32_t*);
void layer_maddubs512(const uint8_t*, const int8_t*, const int32_t*, int32_t*);
void layer_vnni256(const uint8_t*, const int8_t*, const int32_t*, int32_t*);
void layer_vnni512(const uint8_t*, const int8_t*, const int32_t*, int32_t*);
void layer_vnni512_fallback(const uint8_t*, const int8_t*, const int32_t*,
                            int32_t*);
}

constexpr int IN = 1024;
constexpr int OUT = 16;

template <typename T>
struct Aligned {
    T* p = nullptr;
    explicit Aligned(size_t n) {
        size_t bytes = std::max<size_t>(64, (n * sizeof(T) + 63) / 64 * 64);
        if (posix_memalign((void**)&p, 64, bytes) != 0) {
            perror("posix_memalign");
            exit(1);
        }
    }
    ~Aligned() { free(p); }
    Aligned(const Aligned&) = delete;
    Aligned& operator=(const Aligned&) = delete;
};

static void ref_layer(const uint8_t* x, const int8_t* w, const int32_t* bias,
                      int32_t* out) {
    for (int o = 0; o < OUT; o++) {
        int64_t s = bias[o];
        for (int i = 0; i < IN; i++) s += (int64_t)x[i] * w[o * IN + i];
        out[o] = (int32_t)s;
    }
}

int main() {
    std::mt19937 rng(20261213);
    Aligned<uint8_t> x(IN);
    Aligned<int8_t> w((size_t)OUT * IN);
    Aligned<int32_t> bias(OUT), out(OUT), ref(OUT);
    int checked = 0;

    struct Fn {
        const char* name;
        void (*fn)(const uint8_t*, const int8_t*, const int32_t*, int32_t*);
        bool full_range;  // u8/i8全範囲でも完全一致するか
    };
    Fn fns[] = {
        {"layer_maddubs256", layer_maddubs256, false},
        {"layer_maddubs512", layer_maddubs512, false},
        {"layer_vnni256", layer_vnni256, true},
        {"layer_vnni512", layer_vnni512, true},
        {"layer_vnni512_fallback", layer_vnni512_fallback, true},
    };

    // 前提範囲（入力0..127 / 重み-127..127）で全版を照合。
    // 境界値（0/127/-127）を必ず含める。
    for (int trial = 0; trial < 200; trial++) {
        for (int i = 0; i < IN; i++) x.p[i] = (uint8_t)(rng() % 128);
        for (size_t i = 0; i < (size_t)OUT * IN; i++)
            w.p[i] = (int8_t)((int)(rng() % 255) - 127);
        for (int o = 0; o < OUT; o++) bias.p[o] = (int32_t)rng();
        if (trial == 0) {
            for (int i = 0; i < IN; i++) x.p[i] = 127;
            for (size_t i = 0; i < (size_t)OUT * IN; i++) w.p[i] = -127;
        }
        if (trial == 1) {
            for (int i = 0; i < IN; i++) x.p[i] = (i % 2) ? 0 : 127;
            for (size_t i = 0; i < (size_t)OUT * IN; i++)
                w.p[i] = (i % 2) ? 127 : -127;
        }
        ref_layer(x.p, w.p, bias.p, ref.p);
        for (auto& f : fns) {
            f.fn(x.p, w.p, bias.p, out.p);
            for (int o = 0; o < OUT; o++) {
                if (out.p[o] != ref.p[o]) {
                    printf("MISMATCH %s trial=%d o=%d got=%d ref=%d\n",
                           f.name, trial, o, out.p[o], ref.p[o]);
                    return 1;
                }
            }
            checked++;
        }
    }
    // 全範囲（入力0..255 / 重み-128..127）でVNNI系だけ照合
    for (int trial = 0; trial < 200; trial++) {
        for (int i = 0; i < IN; i++) x.p[i] = (uint8_t)(rng() % 256);
        for (size_t i = 0; i < (size_t)OUT * IN; i++)
            w.p[i] = (int8_t)((int)(rng() % 256) - 128);
        for (int o = 0; o < OUT; o++) bias.p[o] = (int32_t)rng();
        ref_layer(x.p, w.p, bias.p, ref.p);
        for (auto& f : fns) {
            if (!f.full_range) continue;
            f.fn(x.p, w.p, bias.p, out.p);
            for (int o = 0; o < OUT; o++) {
                if (out.p[o] != ref.p[o]) {
                    printf("MISMATCH %s full-range trial=%d o=%d "
                           "got=%d ref=%d\n",
                           f.name, trial, o, out.p[o], ref.p[o]);
                    return 1;
                }
            }
            checked++;
        }
    }
    printf("verify: %d cases OK (exact integer match)\n", checked);

    // ベンチ用データ（前提範囲内）
    for (int i = 0; i < IN; i++) x.p[i] = (uint8_t)(rng() % 128);
    for (size_t i = 0; i < (size_t)OUT * IN; i++)
        w.p[i] = (int8_t)((int)(rng() % 255) - 127);
    for (int o = 0; o < OUT; o++) bias.p[o] = (int32_t)(rng() % 1000);

    const int REPS = 50000;
    auto bench = [&](const char* name, auto&& fn) {
        std::vector<double> times;
        int64_t sink = 0;
        for (int trial = 0; trial < 9; trial++) {
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < REPS; r++) {
                fn();
                sink += out.p[r & (OUT - 1)];
            }
            auto t1 = std::chrono::steady_clock::now();
            times.push_back(
                std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        std::sort(times.begin(), times.end());
        double best = times.front(), median = times[times.size() / 2];
        printf("%-28s best %.3f ms  median %.3f ms  (%.1f ns/call, sink=%lld)\n",
               name, best, median, best * 1e6 / REPS, (long long)sink);
        return best;
    };

    bench("layer scalar cpp", [&] { ref_layer(x.p, w.p, bias.p, out.p); });
    bench("layer maddubs256", [&] { layer_maddubs256(x.p, w.p, bias.p, out.p); });
    bench("layer maddubs512", [&] { layer_maddubs512(x.p, w.p, bias.p, out.p); });
    bench("layer vnni256", [&] { layer_vnni256(x.p, w.p, bias.p, out.p); });
    bench("layer vnni512", [&] { layer_vnni512(x.p, w.p, bias.p, out.p); });
    bench("layer vnni512 fallback",
          [&] { layer_vnni512_fallback(x.p, w.p, bias.p, out.p); });
    return 0;
}
