#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <chrono>
#include <algorithm>
#include <vector>
#include <string>

// 素朴版
int lev_naive(const char* a, int n, const char* b, int m) {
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

// FastCode版: 前提宣言 + チェック外し + 2行DP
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

int main() {
    const int N = 2000;
    std::string a(N, 'a'), b(N, 'b');
    for (int i = 0; i < N; i++) { a[i] = 'a' + (i * 7) % 26; b[i] = 'a' + (i * 11) % 26; }
    auto bench = [&](const char* name, auto fn) {
        auto t0 = std::chrono::steady_clock::now();
        long long sum = 0;
        for (int r = 0; r < 20; r++) sum += fn(a.data(), N, b.data(), N);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        printf("%s: %.1f ms (sum=%lld)\n", name, ms, sum);
    };
    bench("naive", lev_naive);
    bench("fast ", lev_fast);
    return 0;
}
