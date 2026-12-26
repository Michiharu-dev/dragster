// ビルド: python3 ../dragster.py -o bench_shogi_drop shogi_drop.dsr bench_shogi_drop.cpp && ./bench_shogi_drop
// 合成データのみ（重み・局面の値はこのファイルで乱数生成）。整数は完全一致で照合してから測る。
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
struct BB { uint64_t lo, hi; };
extern "C" { int drops_loop(BB, int, uint16_t*); int drops_compress(BB, int, const uint16_t*, uint16_t*); }
__attribute__((noinline)) int cpp_loop(BB t, int pt, uint16_t* out) {
    int n = 0; uint64_t lo = t.lo, hi = t.hi; int base = pt << 7;
    while (lo) { out[n++] = (uint16_t)(base | __builtin_ctzll(lo)); lo &= lo - 1; }
    while (hi) { out[n++] = (uint16_t)(base | (64 + __builtin_ctzll(hi))); hi &= hi - 1; }
    return n;
}
int main() {
    alignas(64) static uint16_t iota[96]; for (int i = 0; i < 96; i++) iota[i] = i;
    std::mt19937_64 g(9); const int N = 4096;
    for (int dens : {8, 20, 45, 70}) {
        std::vector<BB> ts(N);
        for (auto& t : ts) { t = {0, 0}; for (int s = 0; s < 81; s++) if ((int)(g() % 81) < dens) { if (s < 64) t.lo |= 1ULL << s; else t.hi |= 1ULL << (s - 64); } }
        alignas(64) static uint16_t a[N * 100], b[N * 100], c[N * 100];
        int na = 0, nb = 0, nc = 0;
        for (int i = 0; i < N; i++) { int pt = 1 + i % 7; na += cpp_loop(ts[i], pt, a + na); nb += drops_loop(ts[i], pt, b + nb); nc += drops_compress(ts[i], pt, iota, c + nc); }
        if (na != nb || na != nc || memcmp(a, b, na * 2) || memcmp(a, c, na * 2)) { puts("MISMATCH"); return 1; }
        printf("-- 1局面あたり平均 %.1f 手（照合 ok）\n", (double)na / N);
        auto run = [&](const char* name, auto fn) { double best = 1e30;
            for (int rep = 0; rep < 30; rep++) { auto t0 = std::chrono::steady_clock::now(); int n = 0;
                for (int it = 0; it < 20; it++) { n = 0; for (int i = 0; i < N; i++) n += fn(ts[i], 1 + i % 7, a + n); }
                asm volatile("" ::: "memory");
                double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / (20.0 * N); if (ns < best) best = ns; }
            printf("   %-28s %6.2f ns\n", name, best); };
        run("cpp pop_lsb loop", [&](BB t, int pt, uint16_t* o) { return cpp_loop(t, pt, o); });
        run("dragster loop", [&](BB t, int pt, uint16_t* o) { return drops_loop(t, pt, o); });
        run("dragster shogi_list16", [&](BB t, int pt, uint16_t* o) { return drops_compress(t, pt, iota, o); });
    }
}
