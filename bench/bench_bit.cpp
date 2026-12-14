// Myers/Hyyro bit-parallel Levenshtein, multi-word (64bit x W) + carry
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <chrono>
#include <algorithm>
#include <vector>
#include <string>
#include <random>

int lev_ref(const char* a, int n, const char* b, int m) {
    std::vector<std::vector<int>> dp(n + 1, std::vector<int>(m + 1));
    for (int i = 0; i <= n; i++) dp[i][0] = i;
    for (int j = 0; j <= m; j++) dp[0][j] = j;
    for (int i = 1; i <= n; i++)
        for (int j = 1; j <= m; j++) {
            int cost = (a[i-1] == b[j-1]) ? 0 : 1;
            dp[i][j] = std::min({dp[i-1][j] + 1, dp[i][j-1] + 1, dp[i-1][j-1] + cost});
        }
    return dp[n][m];
}

// FastCode版DP (bench/bench.cpp lev_fast と同一) 比較用
__attribute__((hot))
int lev_fast(const char* __restrict__ a, int n, const char* __restrict__ b, int m) {
    if (!(n >= 0 && n <= 4096)) __builtin_unreachable();
    if (!(m >= 0 && m <= 4096)) __builtin_unreachable();
    static thread_local int buf[2][4097];
    int* __restrict__ prev = buf[0];
    int* __restrict__ cur = buf[1];
    for (int j = 0; j <= m; j++) prev[j] = j;
    for (int i = 1; i <= n; i++) {
        cur[0] = i;
        char ca = a[i-1];
        #pragma GCC unroll 8
        for (int j = 1; j <= m; j++) {
            int cost = (ca == b[j-1]) ? 0 : 1;
            int x = prev[j] + 1;
            int y = cur[j-1] + 1;
            int z = prev[j-1] + cost;
            int t = x < y ? x : y;
            cur[j] = t < z ? t : z;
        }
        std::swap(prev, cur);
    }
    return prev[m];
}

// ビット並列版: 前提 n,m in [0,4096]
__attribute__((hot))
int lev_bit(const char* __restrict__ a, int n, const char* __restrict__ b, int m) {
    if (!(n >= 0 && n <= 4096)) __builtin_unreachable();
    if (!(m >= 0 && m <= 4096)) __builtin_unreachable();
    if (m == 0) return n;
    if (n == 0) return m;
    // pattern = b (短い方をpatternにしてワード数を減らす)
    const char* __restrict__ pat = b;
    const char* __restrict__ txt = a;
    int plen = m, tlen = n;
    if (m > n) { pat = a; txt = b; plen = n; tlen = m; }
    const int W = (plen + 63) >> 6;              // 1..64
    const uint64_t lastMask = (plen & 63) ? ((1ULL << (plen & 63)) - 1ULL) : ~0ULL;
    const int scoreWord = W - 1;
    const uint64_t scoreBit = 1ULL << ((plen - 1) & 63);

    static thread_local uint64_t Peq[256][64];
    static thread_local uint64_t Pv[64], Mv[64];
    for (int c = 0; c < 256; c++) std::memset(Peq[c], 0, sizeof(uint64_t) * W);
    for (int i = 0; i < plen; i++)
        Peq[(unsigned char)pat[i]][i >> 6] |= 1ULL << (i & 63);
    for (int w = 0; w < W; w++) { Pv[w] = ~0ULL; Mv[w] = 0; }
    Pv[W-1] = lastMask;

    int score = plen;
    for (int i = 0; i < tlen; i++) {
        const uint64_t* __restrict__ Eq = Peq[(unsigned char)txt[i]];
        uint64_t carry = 0;        // 加算キャリー
        uint64_t phCarry = 1;      // Ph左シフト注入ビット (bit0 = 1)
        uint64_t mhCarry = 0;      // Mh左シフト注入ビット
        for (int w = 0; w < W; w++) {
            uint64_t eq = Eq[w];
            uint64_t pv = Pv[w];
            uint64_t mv = Mv[w];
            uint64_t xv = eq | mv;
            // Xh = (((Eq & Pv) + Pv + carry) ^ Pv) | Eq
            unsigned __int128 sum = (unsigned __int128)(eq & pv) + pv + carry;
            carry = (uint64_t)(sum >> 64);
            uint64_t xh = ((uint64_t)sum ^ pv) | eq;
            uint64_t ph = mv | ~(xh | pv);
            uint64_t mh = pv & xh;
            if (w == scoreWord) {
                if (ph & scoreBit) score++;
                if (mh & scoreBit) score--;
            }
            uint64_t phShifted = (ph << 1) | phCarry;
            uint64_t mhShifted = (mh << 1) | mhCarry;
            phCarry = ph >> 63;
            mhCarry = mh >> 63;
            Pv[w] = mhShifted | ~(xv | phShifted);
            Mv[w] = phShifted & xv;
        }
        Pv[W-1] &= lastMask;
        Mv[W-1] &= lastMask;
    }
    return score;
}

int main() {
    std::mt19937 rng(12345);
    int checked = 0;
    // 小ケース + ワード境界 (63,64,65,127,128,129,192,200) + 長め
    std::vector<int> lens = {0,1,2,3,5,10,31,32,33,63,64,65,100,127,128,129,191,192,193,255,256,300};
    for (int t = 0; t < 2000; t++) {
        int n, m;
        if (t < 1000) { n = rng() % 40; m = rng() % 40; }
        else { n = lens[rng() % lens.size()]; m = lens[rng() % lens.size()]; }
        int alpha = 2 + rng() % 25;
        std::string a(n, 'a'), b(m, 'a');
        for (auto& c : a) c = 'a' + rng() % alpha;
        for (auto& c : b) c = 'a' + rng() % alpha;
        int x = lev_bit(a.data(), n, b.data(), m);
        int y = lev_ref(a.data(), n, b.data(), m);
        if (x != y) { printf("MISMATCH n=%d m=%d alpha=%d bit=%d ref=%d\n", n, m, alpha, x, y); return 1; }
        checked++;
    }
    // 同一文字列・完全不一致の端ケース
    for (int L : lens) {
        std::string a(L, 'x'), b(L, 'x'), c(L, 'y');
        if (lev_bit(a.data(), L, b.data(), L) != 0) { printf("MISMATCH identical L=%d\n", L); return 1; }
        if (lev_bit(a.data(), L, c.data(), L) != lev_ref(a.data(), L, c.data(), L)) { printf("MISMATCH disjoint L=%d\n", L); return 1; }
        checked += 2;
    }
    printf("verify: %d cases OK\n", checked);

    const int N = 2000;
    std::string a(N, 'a'), b(N, 'b');
    for (int i = 0; i < N; i++) { a[i] = 'a' + (i * 7) % 26; b[i] = 'a' + (i * 11) % 26; }
    auto bench = [&](const char* name, auto fn) {
        // warmup
        volatile long long sink = fn(a.data(), N, b.data(), N); (void)sink;
        for (int trial = 0; trial < 5; trial++) {
            auto t0 = std::chrono::steady_clock::now();
            long long sum = 0;
            for (int r = 0; r < 20; r++) sum += fn(a.data(), N, b.data(), N);
            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            printf("%s: %.3f ms (sum=%lld)\n", name, ms, sum);
        }
    };
    bench("dp_fast", lev_fast);
    bench("bit    ", lev_bit);
    return 0;
}
