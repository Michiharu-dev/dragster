#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <chrono>
#include <vector>
#include <random>
extern "C" {
int32_t branch_if(const int32_t*, int);
int32_t likely_if(const int32_t*, int);
int32_t branchless_if(const int32_t*, int);
int32_t branch_heavy(const int32_t*, int);
int32_t branchless_heavy(const int32_t*, int);
}
using Fn = int32_t (*)(const int32_t*, int);
double bench(Fn f, const std::vector<int32_t>& av, int reps, int32_t& out) {
    alignas(64) static int32_t buf[65536];
    for (size_t i=0;i<av.size();i++) buf[i]=av[i];
    struct A { int32_t* p; size_t n; const int32_t* data() const { return p; } size_t size() const { return n; } } a{buf, av.size()};
    double best = 1e100;
    for (int r = 0; r < reps; r++) {
        auto t0 = std::chrono::steady_clock::now();
        int32_t s = 0;
        for (int k = 0; k < 20; k++) s += f(a.data(), (int)a.size());
        auto t1 = std::chrono::steady_clock::now();
        out = s;
        double ns = std::chrono::duration<double, std::nano>(t1 - t0).count()
                    / (20.0 * a.size());
        if (ns < best) best = ns;
    }
    return best;
}
int main() {
    const int N = 65536;
    std::mt19937 rng(12345);
    struct Case { const char* name; std::vector<int32_t> a; };
    std::vector<Case> cases;
    { Case c{"99% positive", {}}; c.a.resize(N);
      for (auto& x : c.a) x = (rng() % 100 == 0) ? -(int)(rng()%500+1) : (int)(rng()%500+1);
      cases.push_back(std::move(c)); }
    { Case c{"50% random", {}}; c.a.resize(N);
      for (auto& x : c.a) x = (rng() % 2) ? (int)(rng()%500+1) : -(int)(rng()%500+1);
      cases.push_back(std::move(c)); }
    { Case c{"50% alternating", {}}; c.a.resize(N);
      for (int i = 0; i < N; i++) c.a[i] = (i % 2) ? (int)(rng()%500+1) : -(int)(rng()%500+1);
      cases.push_back(std::move(c)); }
    for (auto& c : cases) {
        int32_t o1,o2,o3,o4,o5;
        double b = bench(branch_if, c.a, 7, o1);
        double l = bench(likely_if, c.a, 7, o2);
        double bl = bench(branchless_if, c.a, 7, o3);
        double bh = bench(branch_heavy, c.a, 3, o4);
        double blh = bench(branchless_heavy, c.a, 3, o5);
        printf("%-16s branch %.2f ns/elem | @likely %.2f | @branchless %.2f | heavy branch %.2f | heavy branchless %.2f | match %d %d\n",
               c.name, b, l, bl, bh, blh, o1==o2 && o1==o3, o4==o5);
    }
}
