// ビルド: python3 ../dragster.py -o bench_shogi_bb shogi_bb.dsr bench_shogi_bb.cpp && ./bench_shogi_bb
// 合成データのみ（重み・局面の値はこのファイルで乱数生成）。整数は完全一致で照合してから測る。
// 飛び駒の利き: Dragster vs C++（同じ方法）
#include <immintrin.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
struct BB { uint64_t lo, hi; };
struct LineMask { uint64_t mlo, mhi; int32_t nlo, off; };
extern "C" {
void bench_pext(const LineMask*, const BB*, const BB*, const int*, int, BB*);
int shogi_init_lines(LineMask*, BB*);
}
static inline void setb(BB& b, int sq) { if (sq < 64) b.lo |= 1ULL << sq; else b.hi |= 1ULL << (sq - 64); }
static inline bool tst(const BB& b, int sq) { return sq < 64 ? (b.lo >> sq) & 1 : (b.hi >> (sq - 64)) & 1; }
const int DX[8] = {0, 1, -1, 1, 0, -1, 1, -1}, DY[8] = {1, 0, 1, 1, -1, 0, -1, -1};
// 線: 0=縦(dx0,dy1) 1=横(dx1,dy0) 2=斜め(1,1) 3=斜め(-1,1)
const int LX[4] = {0, 1, 1, -1}, LY[4] = {1, 0, 1, 1};
alignas(64) static LineMask LM[4][81];
static std::vector<BB> TAB;

static BB slide(int sq, const BB& occ, int dx, int dy) {
    BB r{0, 0}; int x = sq % 9, y = sq / 9;
    for (int k = 1;; k++) { int nx = x + dx * k, ny = y + dy * k; if (nx < 0 || nx > 8 || ny < 0 || ny > 8) break;
        int s = ny * 9 + nx; setb(r, s); if (tst(occ, s)) break; }
    return r;
}
static void init() {
    for (int k = 0; k < 4; k++) for (int sq = 0; sq < 81; sq++) {
        // 対象マス: 線上で端を除く
        BB m{0, 0}; int x = sq % 9, y = sq / 9;
        for (int sgn = -1; sgn <= 1; sgn += 2) for (int t = 1;; t++) {
            int nx = x + sgn * LX[k] * t, ny = y + sgn * LY[k] * t;
            int nx2 = nx + sgn * LX[k], ny2 = ny + sgn * LY[k];
            if (nx < 0 || nx > 8 || ny < 0 || ny > 8) break;
            if (nx2 < 0 || nx2 > 8 || ny2 < 0 || ny2 > 8) break;  // 端は除く
            setb(m, ny * 9 + nx);
        }
        LineMask& L = LM[k][sq];
        L.mlo = m.lo; L.mhi = m.hi; L.nlo = __builtin_popcountll(m.lo); L.off = (int)TAB.size();
        int nb = __builtin_popcountll(m.lo) + __builtin_popcountll(m.hi);
        for (int i = 0; i < (1 << nb); i++) {
            BB o{_pdep_u64(i, m.lo), _pdep_u64((uint64_t)i >> L.nlo, m.hi)};
            BB a = slide(sq, o, LX[k], LY[k]), b = slide(sq, o, -LX[k], -LY[k]);
            TAB.push_back(BB{a.lo | b.lo, a.hi | b.hi});
        }
    }
}
__attribute__((noinline)) void cpp_bench_pext(const BB* occ, const int* sqs, int n, BB* out) {
    uint64_t xlo = 0, xhi = 0; const BB* tab = TAB.data();
    for (int i = 0; i < n; i++) {
        int sq = sqs[i]; BB o = occ[i]; BB a[4];
        for (int k = 0; k < 4; k++) { const LineMask& m = LM[k][sq];
            a[k] = tab[m.off + (_pext_u64(o.lo, m.mlo) | (_pext_u64(o.hi, m.mhi) << m.nlo))]; }
        xlo ^= (a[0].lo | a[1].lo) ^ ((a[2].lo | a[3].lo) << 1);
        xhi ^= (a[0].hi | a[1].hi) ^ ((a[2].hi | a[3].hi) << 1);
    }
    *out = BB{xlo, xhi};
}
using clk = std::chrono::steady_clock;
int main() {
    init();
    printf("pext table: %zu entries (%zu KB)\n", TAB.size(), TAB.size() * 16 / 1024);
    // Dragster 側の表は shogi.dsrh の shogi_init_lines で作る（C++ 側の表とは別に持つ）
    LineMask* dlm = (LineMask*)aligned_alloc(64, 4 * 81 * sizeof(LineMask));
    BB* dtab = (BB*)aligned_alloc(64, 16384 * sizeof(BB));
    if (shogi_init_lines(dlm, dtab) != 16384) { puts("bad table size"); return 1; }
    const int N = 1 << 16;
    std::mt19937_64 g(3);
    BB* occ = (BB*)aligned_alloc(64, N * sizeof(BB)); std::vector<int> sqs(N);
    for (int i = 0; i < N; i++) { BB o{0, 0}; int cnt = 20 + g() % 21; for (int k = 0; k < cnt; k++) setb(o, g() % 81);
        occ[i] = o; sqs[i] = g() % 81; }
    // 照合（1件ずつ）
    for (int i = 0; i < 4096; i++) { BB c, d;
        bench_pext(dlm, dtab, occ + i, &sqs[i], 1, &c); cpp_bench_pext(occ + i, &sqs[i], 1, &d);
        BB t;
        BB ref{0, 0}; for (int d2 = 0; d2 < 8; d2++) { t = slide(sqs[i], occ[i], DX[d2], DY[d2]);
            bool bis = (DX[d2] != 0 && DY[d2] != 0); ref.lo ^= bis ? t.lo << 1 : t.lo; ref.hi ^= bis ? t.hi << 1 : t.hi; }
        if (c.lo != ref.lo || c.hi != ref.hi || d.lo != ref.lo || d.hi != ref.hi) {
            printf("MISMATCH at %d\n", i); return 1; } }
    puts("check ok");
    auto run = [&](const char* name, auto fn) { double best = 1e30;
        for (int rep = 0; rep < 30; rep++) { auto t0 = clk::now(); fn(); double ns = std::chrono::duration<double, std::nano>(clk::now() - t0).count() / N; if (ns < best) best = ns; }
        printf("%-30s %6.2f ns/局面（飛車+角）\n", name, best); };
    BB o1, o2;
    for (int round = 0; round < 2; round++) {
    run("pext cpp", [&] { cpp_bench_pext(occ, sqs.data(), N, &o1); });
    run("pext dragster (shogi.dsrh)", [&] { bench_pext(dlm, dtab, occ, sqs.data(), N, &o2); });
    }
    return 0;
}
