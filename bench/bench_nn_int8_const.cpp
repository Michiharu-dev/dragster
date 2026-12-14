// Dragster サイズ決め打ち（const）+ 詰め物前提（padded）
// 第1層風カーネル (examples/nn_int8_const.dsr) の照合 + ベンチ。
// 合成データのみ。整数演算なので照合は完全一致（許容誤差なし）。
// 比較対象:
//   _dyn    実行時サイズ引数版（定数化前）
//   _const  const + size/padded 前提版（定数化後）
//   無印    examples/nn_int8.dsr のリテラル決め打ち版（参考）
// maddubs版の前提範囲: 入力0..127 / 重み-127..127。
// VNNI版は u8/i8 全範囲でも照合する。
// 詰め物（実長の先64要素）はゼロに保つ（padded前提）。
// ビルド例:
//   python3 dragster.py examples/nn_int8.dsr nn_int8.ll
//   python3 dragster.py examples/nn_int8_const.dsr nn_int8_const.ll
//   clang++ -O3 -march=native bench/bench_nn_int8_const.cpp \
//       nn_int8.ll nn_int8_const.ll -o bench_nn_int8_const
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <utility>
#include <vector>

extern "C" {
// examples/nn_int8.dsr（リテラル決め打ち、参考）
void layer_maddubs512(const uint8_t*, const int8_t*, const int32_t*,
                      int32_t*);
void layer_vnni512(const uint8_t*, const int8_t*, const int32_t*, int32_t*);
// examples/nn_int8_const.dsr
void layer_maddubs256_dyn(const uint8_t*, const int8_t*, const int32_t*,
                          int32_t*, int, int);
void layer_maddubs512_dyn(const uint8_t*, const int8_t*, const int32_t*,
                          int32_t*, int, int);
void layer_vnni256_dyn(const uint8_t*, const int8_t*, const int32_t*,
                       int32_t*, int, int);
void layer_vnni512_dyn(const uint8_t*, const int8_t*, const int32_t*,
                       int32_t*, int, int);
void layer_maddubs256_const(const uint8_t*, const int8_t*, const int32_t*,
                            int32_t*);
void layer_maddubs512_const(const uint8_t*, const int8_t*, const int32_t*,
                            int32_t*);
void layer_vnni256_const(const uint8_t*, const int8_t*, const int32_t*,
                         int32_t*);
void layer_vnni512_const(const uint8_t*, const int8_t*, const int32_t*,
                         int32_t*);
void layer_vnni512_const_fallback(const uint8_t*, const int8_t*,
                                  const int32_t*, int32_t*);
int32_t dot_tail_vnni512(const uint8_t*, const int8_t*);
int32_t dot_tail_maddubs512(const uint8_t*, const int8_t*);
}

constexpr int IN = 1024;
constexpr int OUT = 16;
constexpr int TAIL = 1000;
constexpr int PAD = 64;

template <typename T>
struct Aligned {
    T* p = nullptr;
    explicit Aligned(size_t n) {  // n要素 + 詰め物PAD要素をゼロ確保
        size_t bytes =
            std::max<size_t>(64, ((n + PAD) * sizeof(T) + 63) / 64 * 64);
        if (posix_memalign((void**)&p, 64, bytes) != 0) {
            perror("posix_memalign");
            exit(1);
        }
        std::memset(p, 0, bytes);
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
    Aligned<uint8_t> x(IN), xt(TAIL);
    Aligned<int8_t> w((size_t)OUT * IN), wt(TAIL);
    Aligned<int32_t> bias(OUT), out(OUT), ref(OUT);
    int checked = 0;

    using LayerFn = std::function<void()>;
    struct Fn {
        const char* name;
        LayerFn fn;
        bool full_range;
    };
    std::vector<Fn> fns = {
        {"maddubs256_dyn",
         [&] { layer_maddubs256_dyn(x.p, w.p, bias.p, out.p, IN, OUT); },
         false},
        {"maddubs256_const",
         [&] { layer_maddubs256_const(x.p, w.p, bias.p, out.p); }, false},
        {"maddubs512_dyn",
         [&] { layer_maddubs512_dyn(x.p, w.p, bias.p, out.p, IN, OUT); },
         false},
        {"maddubs512_const",
         [&] { layer_maddubs512_const(x.p, w.p, bias.p, out.p); }, false},
        {"maddubs512_literal",
         [&] { layer_maddubs512(x.p, w.p, bias.p, out.p); }, false},
        {"vnni256_dyn",
         [&] { layer_vnni256_dyn(x.p, w.p, bias.p, out.p, IN, OUT); }, true},
        {"vnni256_const",
         [&] { layer_vnni256_const(x.p, w.p, bias.p, out.p); }, true},
        {"vnni512_dyn",
         [&] { layer_vnni512_dyn(x.p, w.p, bias.p, out.p, IN, OUT); }, true},
        {"vnni512_const",
         [&] { layer_vnni512_const(x.p, w.p, bias.p, out.p); }, true},
        {"vnni512_literal",
         [&] { layer_vnni512(x.p, w.p, bias.p, out.p); }, true},
        {"vnni512_const_fallback",
         [&] { layer_vnni512_const_fallback(x.p, w.p, bias.p, out.p); },
         true},
    };

    auto verify_layer = [&](bool full_range) {
        for (int trial = 0; trial < 200; trial++) {
            for (int i = 0; i < IN; i++)
                x.p[i] = (uint8_t)(rng() % (full_range ? 256 : 128));
            for (size_t i = 0; i < (size_t)OUT * IN; i++)
                w.p[i] = full_range ? (int8_t)((int)(rng() % 256) - 128)
                                    : (int8_t)((int)(rng() % 255) - 127);
            for (int o = 0; o < OUT; o++) bias.p[o] = (int32_t)rng();
            if (trial == 0 && !full_range) {
                for (int i = 0; i < IN; i++) x.p[i] = 127;
                for (size_t i = 0; i < (size_t)OUT * IN; i++) w.p[i] = -127;
            }
            if (trial == 1 && !full_range) {
                for (int i = 0; i < IN; i++) x.p[i] = (i % 2) ? 0 : 127;
                for (size_t i = 0; i < (size_t)OUT * IN; i++)
                    w.p[i] = (i % 2) ? 127 : -127;
            }
            ref_layer(x.p, w.p, bias.p, ref.p);
            for (auto& f : fns) {
                if (full_range && !f.full_range) continue;
                f.fn();
                for (int o = 0; o < OUT; o++) {
                    if (out.p[o] != ref.p[o]) {
                        printf("MISMATCH %s trial=%d o=%d got=%d ref=%d\n",
                               f.name, trial, o, out.p[o], ref.p[o]);
                        exit(1);
                    }
                }
                checked++;
            }
        }
    };
    verify_layer(false);
    verify_layer(true);

    // 詰め物で端数を消す dot（実長1000、詰め物はゼロのまま）
    for (int trial = 0; trial < 200; trial++) {
        for (int i = 0; i < TAIL; i++) xt.p[i] = (uint8_t)(rng() % 128);
        for (int i = 0; i < TAIL; i++)
            wt.p[i] = (int8_t)((int)(rng() % 255) - 127);
        int64_t s = 0;
        for (int i = 0; i < TAIL; i++) s += (int64_t)xt.p[i] * wt.p[i];
        if (dot_tail_vnni512(xt.p, wt.p) != (int32_t)s ||
            dot_tail_maddubs512(xt.p, wt.p) != (int32_t)s) {
            printf("MISMATCH dot_tail trial=%d\n", trial);
            return 1;
        }
        checked += 2;
    }
    // 全範囲は VNNI 版のみ
    for (int trial = 0; trial < 200; trial++) {
        for (int i = 0; i < TAIL; i++) xt.p[i] = (uint8_t)(rng() % 256);
        for (int i = 0; i < TAIL; i++)
            wt.p[i] = (int8_t)((int)(rng() % 256) - 128);
        int64_t s = 0;
        for (int i = 0; i < TAIL; i++) s += (int64_t)xt.p[i] * wt.p[i];
        if (dot_tail_vnni512(xt.p, wt.p) != (int32_t)s) {
            printf("MISMATCH dot_tail_vnni512 full-range trial=%d\n", trial);
            return 1;
        }
        checked++;
    }
    printf("verify: %d cases OK (exact integer match)\n", checked);

    // ベンチ用データ（前提範囲内、詰め物ゼロ維持）
    for (int i = 0; i < IN; i++) x.p[i] = (uint8_t)(rng() % 128);
    for (size_t i = 0; i < (size_t)OUT * IN; i++)
        w.p[i] = (int8_t)((int)(rng() % 255) - 127);
    for (int o = 0; o < OUT; o++) bias.p[o] = (int32_t)(rng() % 1000);
    for (int i = 0; i < TAIL; i++) xt.p[i] = (uint8_t)(rng() % 128);
    for (int i = 0; i < TAIL; i++)
        wt.p[i] = (int8_t)((int)(rng() % 255) - 127);

    struct Bench {
        const char* name;
        LayerFn fn;
        std::vector<double> times_ms;
    };
    std::vector<Bench> benches;
    for (auto& f : fns) benches.push_back({f.name, f.fn, {}});
    benches.push_back({"dot_tail_vnni512",
                       [&] { out.p[0] = dot_tail_vnni512(xt.p, wt.p); },
                       {}});
    benches.push_back({"dot_tail_maddubs512",
                       [&] { out.p[0] = dot_tail_maddubs512(xt.p, wt.p); },
                       {}});

    const int REPS = 50000;
    const int TRIALS = 9;
    int64_t sink = 0;
    // ウォームアップ
    for (auto& b : benches)
        for (int r = 0; r < REPS / 10; r++) {
            b.fn();
            sink += out.p[r & (OUT - 1)];
        }
    // 試行ごとに計測順を回してドリフトの影響を均す
    for (int trial = 0; trial < TRIALS; trial++) {
        for (size_t j = 0; j < benches.size(); j++) {
            Bench& b = benches[(j + trial) % benches.size()];
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < REPS; r++) {
                b.fn();
                sink += out.p[r & (OUT - 1)];
            }
            auto t1 = std::chrono::steady_clock::now();
            b.times_ms.push_back(
                std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
    }
    for (auto& b : benches) {
        auto times = b.times_ms;
        std::sort(times.begin(), times.end());
        double best = times.front(), median = times[times.size() / 2];
        printf("%-26s best %7.1f ns/call  median %7.1f ns/call\n", b.name,
               best * 1e6 / REPS, median * 1e6 / REPS);
    }
    printf("sink=%lld\n", (long long)sink);
    return 0;
}
