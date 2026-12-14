#include <cstdio>
#include <chrono>
#include <string>
#include <vector>
#include <algorithm>
#include <random>

extern "C" int lev(const char* a, int n, const char* b, int m);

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

int main() {
    // 照合テスト: ランダム小ケース + 端ケース
    std::mt19937 rng(42);
    int checked = 0;
    for (int t = 0; t < 500; t++) {
        int n = rng() % 40, m = rng() % 40;
        std::string a(n, 'a'), b(m, 'a');
        for (auto& c : a) c = 'a' + rng() % 4;
        for (auto& c : b) c = 'a' + rng() % 4;
        int x = lev(a.data(), n, b.data(), m);
        int y = lev_ref(a.data(), n, b.data(), m);
        if (x != y) { printf("MISMATCH n=%d m=%d fc=%d ref=%d\n", n, m, x, y); return 1; }
        checked++;
    }
    printf("verify: %d cases OK\n", checked);

    // bench/bench.cpp と同じ条件
    const int N = 2000;
    std::string a(N, 'a'), b(N, 'b');
    for (int i = 0; i < N; i++) { a[i] = 'a' + (i * 7) % 26; b[i] = 'a' + (i * 11) % 26; }
    for (int trial = 0; trial < 5; trial++) {
        auto t0 = std::chrono::steady_clock::now();
        long long sum = 0;
        for (int r = 0; r < 20; r++) sum += lev(a.data(), N, b.data(), N);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        printf("fastcode: %.1f ms (sum=%lld)\n", ms, sum);
    }
    return 0;
}
