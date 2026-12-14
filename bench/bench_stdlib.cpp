// Dragster 標準ライブラリ（サーチ/ソート）照合・ベンチ
// 照合: std::sort / std::lower_bound / 線形探索と完全一致。
// ベンチ: サイズ別（16/64/1024/100000）に C++ 標準と比較。
// 使い方: dragster.py examples/stdlib_search_sort.dsr stdlib.ll
//         clang++ -std=c++20 -O3 -march=native bench/bench_stdlib.cpp stdlib.ll -o bench_stdlib
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

extern "C" {
int find_linear(const int*, int, int);
int find_linear_simd(const int*, int, int);
int find_linear_simd4(const int*, int, int);
int lower_bound_i32(const int*, int, int);
void build_eytzinger(const int*, int*, int);
int lower_bound_eytzinger(const int*, int, int);
int lower_bound_eytzinger_pf(const int*, int, int);
void insertion_sort_i32(int*, int);
void sort16_network(int*);
void sort32_network(int*);
void sort64_network(int*);
void radix_sort_i32(int*, int*, int*, int);
void radix_sort16_i32(int*, int*, int*, int);
void introsort_i32(int*, int);
int stalin_sort_i32(int*, int);
}

static int failures = 0;
#define CHECK(cond, ...) do { if (!(cond)) { \
    std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
    std::printf(__VA_ARGS__); std::printf("\n"); ++failures; } } while (0)

struct Aligned {
    int* p; size_t n;
    explicit Aligned(size_t n_) : n(n_) {
        p = (int*)std::aligned_alloc(64, ((n + 64) * sizeof(int) + 63) & ~size_t(63));
        std::memset(p, 0, (n + 64) * sizeof(int));
    }
    ~Aligned() { std::free(p); }
    Aligned(const Aligned&) = delete;
    int& operator[](size_t i) { return p[i]; }
    int operator[](size_t i) const { return p[i]; }
};

static void fill_random(int* a, int n, std::mt19937& rng, int mode) {
    for (int i = 0; i < n; ++i) {
        switch (mode) {
        case 0: a[i] = (int)rng(); break;                       // 全域ランダム
        case 1: a[i] = (int)(rng() % 16) - 8; break;           // 重複多め
        case 2: a[i] = i; break;                                // 整列済み
        case 3: a[i] = n - i; break;                            // 逆順
        default: a[i] = (int)(rng() % 1000); break;
        }
    }
}

static void verify() {
    std::mt19937 rng(12345);
    long long cases = 0;

    // --- 探索 ---
    for (int n : {0, 1, 15, 16, 17, 64, 100, 1024, 100000}) {
        for (int mode = 0; mode < 5; ++mode) {
            Aligned a(n ? n : 1);
            fill_random(a.p, n, rng, mode);
            std::vector<int> sorted(a.p, a.p + n);
            std::sort(sorted.begin(), sorted.end());
            Aligned s(n ? n : 1);
            std::copy(sorted.begin(), sorted.end(), s.p);
            for (int q = 0; q < 50; ++q) {
                int key = (q % 2 == 0 && n > 0) ? a.p[rng() % n]
                                                : (int)rng() % 2000 - 1000;
                int want_find = -1;
                for (int i = 0; i < n; ++i) if (a.p[i] == key) { want_find = i; break; }
                CHECK(find_linear(a.p, n, key) == want_find,
                      "find_linear n=%d key=%d", n, key);
                if (n % 16 == 0 && n > 0)
                    CHECK(find_linear_simd(a.p, n, key) == want_find,
                          "find_linear_simd n=%d key=%d", n, key);
                if (n % 64 == 0 && n > 0)
                    CHECK(find_linear_simd4(a.p, n, key) == want_find,
                          "find_linear_simd4 n=%d key=%d", n, key);
                int want_lb = (int)(std::lower_bound(sorted.begin(), sorted.end(), key)
                                    - sorted.begin());
                CHECK(lower_bound_i32(s.p, n, key) == want_lb,
                      "lower_bound n=%d key=%d", n, key);
                cases += 4;
            }
        }
    }
    // Eytzinger（n+1 が2の冪）
    for (int n : {1, 3, 7, 15, 63, 1023, 131071}) {
        Aligned s(n), e(n + 1);
        fill_random(s.p, n, rng, 4);
        std::sort(s.p, s.p + n);
        build_eytzinger(s.p, e.p, n);
        for (int q = 0; q < 200; ++q) {
            int key = (q % 2 == 0) ? s.p[rng() % n] : (int)(rng() % 1200) - 100;
            int want = (int)(std::lower_bound(s.p, s.p + n, key) - s.p);
            CHECK(lower_bound_eytzinger(e.p, n, key) == want,
                  "eytzinger n=%d key=%d", n, key);
            CHECK(lower_bound_eytzinger_pf(e.p, n, key) == want,
                  "eytzinger_pf n=%d key=%d", n, key);
            cases += 2;
        }
    }

    // --- ソート ---
    for (int n : {0, 1, 2, 15, 16, 17, 32, 64, 100, 1024, 100000}) {
        for (int mode = 0; mode < 5; ++mode) {
            Aligned a(n ? n : 1), tmp(n ? n : 1), cnt(65536);
            fill_random(a.p, n, rng, mode);
            std::vector<int> want(a.p, a.p + n);
            std::sort(want.begin(), want.end());
            auto run = [&](const char* name, auto fn) {
                Aligned b(n ? n : 1);
                std::copy(a.p, a.p + n, b.p);
                fn(b.p);
                CHECK(std::equal(want.begin(), want.end(), b.p),
                      "%s n=%d mode=%d", name, n, mode);
                ++cases;
            };
            if (n <= 1024)
                run("insertion", [&](int* b){ insertion_sort_i32(b, n); });
            if (n == 16) run("sort16_network", [&](int* b){ sort16_network(b); });
            if (n == 32) run("sort32_network", [&](int* b){ sort32_network(b); });
            if (n == 64) run("sort64_network", [&](int* b){ sort64_network(b); });
            run("radix8", [&](int* b){ radix_sort_i32(b, tmp.p, cnt.p, n); });
            run("radix16", [&](int* b){ radix_sort16_i32(b, tmp.p, cnt.p, n); });
            run("introsort", [&](int* b){ introsort_i32(b, n); });
            // スターリンソート: 出力が昇順であること
            {
                Aligned b(n ? n : 1);
                std::copy(a.p, a.p + n, b.p);
                int w = stalin_sort_i32(b.p, n);
                CHECK(std::is_sorted(b.p, b.p + w), "stalin n=%d mode=%d", n, mode);
                ++cases;
            }
        }
    }
    std::printf("verify: %lld cases, %d failures\n", cases, failures);
}

// ---------- ベンチ ----------
using Clock = std::chrono::steady_clock;
static volatile long long sink_ll;
static double bench_best(int trials, auto&& fn) {
    double best = 1e100;
    for (int t = 0; t < trials; ++t) {
        auto t0 = Clock::now();
        fn();
        auto t1 = Clock::now();
        best = std::min(best, std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    return best;
}

static void bench() {
    std::mt19937 rng(999);
    std::printf("\n== search (ns/query, best) ==\n");
    for (int n : {16, 64, 1024, 100000}) {
        Aligned a(n);
        fill_random(a.p, n, rng, 4);
        std::sort(a.p, a.p + n);
        const int Q = n <= 1024 ? 50000 : 5000;
        std::vector<int> keys(Q);
        for (auto& k : keys) k = (int)(rng() % 1200) - 100;
        auto run = [&](const char* name, auto fn) {
            long long acc = 0;
            double ms = bench_best(5, [&]{
                for (int k : keys) acc += fn(k);
            });
            sink_ll = acc;
            std::printf("n=%-7d %-24s %8.2f ns/query\n", n, name, ms * 1e6 / Q);
        };
        run("std::lower_bound", [&](int k){
            return (int)(std::lower_bound(a.p, a.p + n, k) - a.p); });
        run("dragster lower_bound", [&](int k){ return lower_bound_i32(a.p, n, k); });
        if (n % 16 == 0)
            run("dragster find_simd", [&](int k){ return find_linear_simd(a.p, n, k); });
        if (n % 64 == 0)
            run("dragster find_simd4", [&](int k){ return find_linear_simd4(a.p, n, k); });
        run("std::find", [&](int k){
            auto it = std::find(a.p, a.p + n, k);
            return it == a.p + n ? -1 : (int)(it - a.p); });
    }
    // Eytzinger は完全二分木サイズで
    for (int n : {1023, 131071}) {
        Aligned a(n), e(n + 1);
        fill_random(a.p, n, rng, 4);
        std::sort(a.p, a.p + n);
        build_eytzinger(a.p, e.p, n);
        const int Q = n <= 1024 ? 50000 : 5000;
        std::vector<int> keys(Q);
        for (auto& k : keys) k = (int)(rng() % 1200) - 100;
        auto run = [&](const char* name, auto fn) {
            long long acc = 0;
            double ms = bench_best(5, [&]{
                for (int k : keys) acc += fn(k);
            });
            sink_ll = acc;
            std::printf("n=%-7d %-24s %8.2f ns/query\n", n, name, ms * 1e6 / Q);
        };
        run("std::lower_bound", [&](int k){
            return (int)(std::lower_bound(a.p, a.p + n, k) - a.p); });
        run("dragster lower_bound", [&](int k){ return lower_bound_i32(a.p, n, k); });
        run("dragster eytzinger", [&](int k){ return lower_bound_eytzinger(e.p, n, k); });
        run("dragster eytzinger_pf", [&](int k){ return lower_bound_eytzinger_pf(e.p, n, k); });
    }

    std::printf("\n== sort (us/sort, best, ランダム入力) ==\n");
    for (int n : {16, 64, 1024, 100000}) {
        const int reps = n <= 64 ? 50000 : (n <= 1024 ? 5000 : 50);
        Aligned base(n), tmp(n), cnt(65536);
        fill_random(base.p, n, rng, 0);
        // コピー済み入力を reps 分用意してソートだけ測る
        std::vector<Aligned*> copies;
        int pool = std::min(reps, 100);
        for (int i = 0; i < pool; ++i) {
            auto* c = new Aligned(n);
            std::copy(base.p, base.p + n, c->p);
            copies.push_back(c);
        }
        auto run = [&](const char* name, auto fn) {
            double ms = bench_best(3, [&]{
                for (int r = 0; r < reps; ++r) {
                    Aligned* c = copies[r % pool];
                    std::copy(base.p, base.p + n, c->p);
                    fn(c->p);
                }
            });
            // コピー分を差し引くためコピーのみも測る
            double cp = bench_best(3, [&]{
                for (int r = 0; r < reps; ++r) {
                    Aligned* c = copies[r % pool];
                    std::copy(base.p, base.p + n, c->p);
                    sink_ll += c->p[0];
                }
            });
            std::printf("n=%-7d %-24s %10.3f us/sort (copy込み %.3f)\n",
                        n, name, (ms - cp) * 1000.0 / reps, ms * 1000.0 / reps);
        };
        run("std::sort", [&](int* b){ std::sort(b, b + n); });
        if (n == 16) run("dragster sort16_network", [&](int* b){ sort16_network(b); });
        if (n == 64) run("dragster sort64_network", [&](int* b){ sort64_network(b); });
        if (n == 64) run("dragster insertion", [&](int* b){ insertion_sort_i32(b, n); });
        run("dragster introsort", [&](int* b){ introsort_i32(b, n); });
        run("dragster radix8", [&](int* b){ radix_sort_i32(b, tmp.p, cnt.p, n); });
        run("dragster radix16", [&](int* b){ radix_sort16_i32(b, tmp.p, cnt.p, n); });
        for (auto* c : copies) delete c;
    }
}

int main() {
    verify();
    if (failures) return 1;
    bench();
    return 0;
}
