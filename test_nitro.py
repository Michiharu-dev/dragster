#!/usr/bin/env python3
"""nitro.dsrh のテスト（test_dragster.py とは別立て）。

- nitro.dsrh 単体と examples/nitro_import.dsr がコンパイルできる
- stdlib.dsrh と併用しても名前が衝突しない
- 別フォルダから import "nitro.dsrh"; が同梱探索で通る
- ドライバーで実行ファイルを作り、近似の性質を照合する:
  同符号dotの誤差が小さい / 粗いソートのペア一致率が高い /
  サンプリング探索は4の倍数位置だけ見つける /
  近似最大値は真の最大値以下 / スターリンは昇順で生存数が合う /
  近似exp・logの誤差が小さい / 近似sigmoid・tanh・siluの誤差が
  小さく両端で飽和する / 粗いヒストグラムの合計が合う /
  サンプリング分位数が真値に近い / 近似二乗距離の誤差が小さい

実行: python3 test_nitro.py
"""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
FAILED = []


def check(name, ok, detail=""):
    print(("ok: " if ok else "FAIL: ") + name + (f" {detail}" if detail and not ok else ""))
    if not ok:
        FAILED.append(name)


def run(args, cwd=None):
    return subprocess.run(args, capture_output=True, text=True, cwd=cwd)


def main():
    dragster = [sys.executable, os.path.join(HERE, "dragster.py")]
    with tempfile.TemporaryDirectory() as td:
        # 1. import例のコンパイル（通常 / --check）
        for extra in ([], ["--check"]):
            r = run(dragster + extra + [os.path.join(HERE, "examples", "nitro_import.dsr"),
                                        os.path.join(td, "nitro_import.ll")])
            check(f"nitro_import compile {' '.join(extra) or 'normal'}",
                  r.returncode == 0, r.stderr[-500:])

        # 2. stdlib と併用（名前衝突なし）
        both = os.path.join(td, "both.dsr")
        with open(both, "w") as f:
            f.write('import "stdlib.dsrh";\nimport "nitro.dsrh";\n'
                    'fn f(a: ptr<i32, noalias, nonnull, align=64, mut>,'
                    ' n: int<0..1048576>) -> i32 {\n'
                    '    return nitro_sort_stalin_i32(a, n) + stalin_sort_i32(a, n)\n}\n')
        r = run(dragster + [both, os.path.join(td, "both.ll")], cwd=td)
        check("stdlib+nitro co-import (bundled, other folder)",
              r.returncode == 0, r.stderr[-500:])

        # 3. 実行照合（ドライバーでビルドして走らせる）
        harness = os.path.join(td, "harness.cpp")
        with open(harness, "w") as f:
            f.write(r'''
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <nitro.dsr>
static void* aligned_alloc64(size_t n) {
    void* p = nullptr; posix_memalign(&p, 64, ((n + 63) & ~size_t(63))); return p;
}
int main() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> uf(0.f, 1.f);
    int fails = 0;
    // 同符号dot: 誤差が小さいこと（実測約1%、ここでは5%未満を要求）
    const int N = 8192;
    float* a = (float*)aligned_alloc64(N * 4);
    float* b = (float*)aligned_alloc64(N * 4);
    for (int i = 0; i < N; i++) { a[i] = uf(rng); b[i] = uf(rng); }
    double exact = 0; for (int i = 0; i < N; i++) exact += (double)a[i] * b[i];
    double half = nitro_dot_half_f32(a, b, N);
    double quarter = nitro_dot_quarter_f32(a, b, N);
    double mean = nitro_mean_half_f32(a, N);
    double exact_mean = 0; for (int i = 0; i < N; i++) exact_mean += a[i];
    exact_mean /= N;
    printf("dot half relerr %.3f%% quarter %.3f%% mean relerr %.3f%%\n",
           fabs(half - exact) / exact * 100, fabs(quarter - exact) / exact * 100,
           fabs(mean - exact_mean) / exact_mean * 100);
    if (fabs(half - exact) / exact > 0.05) fails++;
    if (fabs(quarter - exact) / exact > 0.10) fails++;
    if (fabs(mean - exact_mean) / exact_mean > 0.05) fails++;
    // 粗いソート: 多重集合が保たれ、ペア一致率が高いこと
    const int SN = 100000;
    int32_t* sa = (int32_t*)aligned_alloc64(SN * 4);
    int32_t* tmp = (int32_t*)aligned_alloc64(SN * 4);
    int32_t* cnt = (int32_t*)aligned_alloc64(256 * 4);
    std::vector<int32_t> orig(SN);
    std::uniform_int_distribution<int32_t> ui;
    for (int i = 0; i < SN; i++) orig[i] = ui(rng);
    memcpy(sa, orig.data(), SN * 4);
    nitro_sort_coarse_i32(sa, tmp, cnt, SN);
    std::vector<int32_t> sorted(sa, sa + SN), expect = orig;
    std::sort(sorted.begin(), sorted.end());
    std::sort(expect.begin(), expect.end());
    if (sorted != expect) { printf("coarse sort multiset mismatch\n"); fails++; }
    long conc = 0, pairs = 200000;
    for (long t = 0; t < pairs; t++) {
        int i = std::uniform_int_distribution<int>(0, SN - 1)(rng);
        int j = std::uniform_int_distribution<int>(0, SN - 1)(rng);
        if (i == j) { t--; continue; }
        if (i > j) std::swap(i, j);
        if (sa[i] <= sa[j]) conc++;
    }
    double pair_ok = 100.0 * conc / pairs;
    printf("coarse sort pair concordance %.2f%%\n", pair_ok);
    if (pair_ok < 99.0) fails++;
    // サンプリング探索: 4の倍数位置だけ見つける
    for (int i = 0; i < SN; i++) sa[i] = i * 2;
    if (nitro_find_sampled_i32(sa, SN, 4000 * 2) != 4000) fails++;
    if (nitro_find_sampled_i32(sa, SN, 4001 * 2) != -1) fails++;
    // 近似最大値: 真の最大値以下で、サンプル内最大と一致
    std::uniform_int_distribution<int32_t> ui_signed(-1000000, 1000000);
    for (int i = 0; i < SN; i++) sa[i] = ui_signed(rng);
    int32_t sm = nitro_max_sampled_i32(sa, SN);
    int32_t tm = *std::max_element(sa, sa + SN);
    int32_t expect_sm = sa[0];
    for (int i = 4; i < SN; i += 4) expect_sm = std::max(expect_sm, sa[i]);
    if (sm != expect_sm || sm > tm) fails++;
    // 正の数の近似: 一様符号なら真値の近く（ここでは10%未満）
    long pos = 0; for (int i = 0; i < SN; i++) if (sa[i] > 0) pos++;
    long approx_pos = nitro_count_positive_sampled_i32(sa, SN);
    printf("count positive exact %ld approx %ld\n", pos, approx_pos);
    if (fabs((double)approx_pos - pos) / pos > 0.10) fails++;

    // 近似exp/log: 誤差が小さいこと（実測 exp 最大約8e-4 / log 最大約6e-4）
    {
        const int EN = 8192;
        float* ex = (float*)aligned_alloc64(EN * 4);
        float* eo = (float*)aligned_alloc64(EN * 4);
        std::uniform_real_distribution<float> uex(-10.f, 10.f), uey(0.001f, 1000.f);
        double maxre = 0, maxae = 0;
        for (int i = 0; i < EN; i++) ex[i] = uex(rng);
        nitro_exp_array_f32(ex, eo, EN);
        for (int i = 0; i < EN; i++) {
            double e = std::exp((double)ex[i]);
            maxre = std::max(maxre, fabs(eo[i] - e) / e);
            if (fabs(nitro_exp_f32(ex[i]) - eo[i]) > 0) fails++;
        }
        for (int i = 0; i < EN; i++) ex[i] = uey(rng);
        nitro_log_array_f32(ex, eo, EN);
        for (int i = 0; i < EN; i++) {
            maxae = std::max(maxae, fabs((double)eo[i] - std::log((double)ex[i])));
            if (fabs(nitro_log_f32(ex[i]) - eo[i]) > 0) fails++;
        }
        printf("exp max relerr %.2e log max abserr %.2e\n", maxre, maxae);
        if (maxre > 2e-3 || maxae > 2e-3) fails++;
        free(ex); free(eo);
    }
    // 近似sigmoid/tanh/silu: 誤差が小さく、値域に収まり、両端で飽和すること
    // （実測 sigmoid 最大約1.9e-4 / tanh 最大約3.9e-4 /
    //  silu 最大約1.8e-4、x=-10..10）
    {
        const int EN = 8192;
        float* ex = (float*)aligned_alloc64(EN * 4);
        float* eo = (float*)aligned_alloc64(EN * 4);
        std::uniform_real_distribution<float> uex(-10.f, 10.f);
        for (int i = 0; i < EN; i++) ex[i] = uex(rng);
        double maxsig = 0, maxtanh = 0, maxsilu = 0;
        nitro_sigmoid_array_f32(ex, eo, EN);
        for (int i = 0; i < EN; i++) {
            double e = 1.0 / (1.0 + std::exp(-(double)ex[i]));
            maxsig = std::max(maxsig, fabs((double)eo[i] - e));
            if (eo[i] < 0.f || eo[i] > 1.f) fails++;
        }
        nitro_tanh_array_f32(ex, eo, EN);
        for (int i = 0; i < EN; i++) {
            maxtanh = std::max(maxtanh, fabs((double)eo[i] - std::tanh((double)ex[i])));
            if (eo[i] < -1.f || eo[i] > 1.f) fails++;
        }
        nitro_silu_array_f32(ex, eo, EN);
        for (int i = 0; i < EN; i++) {
            double e = (double)ex[i] / (1.0 + std::exp(-(double)ex[i]));
            maxsilu = std::max(maxsilu, fabs((double)eo[i] - e));
            // silu の値域: 最小約-0.2785、x>0 では 0<o<x、x<0 では x<o<0
            if (eo[i] < -0.28f) fails++;
            if (ex[i] > 0.f && (eo[i] <= 0.f || eo[i] >= ex[i])) fails++;
            if (ex[i] < 0.f && (eo[i] >= 0.f || eo[i] <= ex[i])) fails++;
        }
        printf("sigmoid max abserr %.2e tanh max abserr %.2e silu max abserr %.2e\n",
               maxsig, maxtanh, maxsilu);
        if (maxsig > 5e-4 || maxtanh > 1e-3 || maxsilu > 5e-4) fails++;
        // 飽和: 前提の両端と原点（n は16の倍数なので16要素で回す）
        for (int i = 0; i < 16; i++) ex[i] = 0.f;
        ex[0] = -80.f; ex[1] = 80.f; ex[2] = 0.f;
        nitro_sigmoid_array_f32(ex, eo, 16);
        if (eo[0] > 1e-6f || eo[1] != 1.f || fabs(eo[2] - 0.5f) > 1e-6f) fails++;
        ex[0] = -40.f; ex[1] = 40.f; ex[2] = 0.f;
        nitro_tanh_array_f32(ex, eo, 16);
        if (eo[0] != -1.f || eo[1] != 1.f || fabs(eo[2]) > 1e-6f) fails++;
        ex[0] = -80.f; ex[1] = 80.f; ex[2] = 0.f;
        nitro_silu_array_f32(ex, eo, 16);
        if (fabs(eo[0]) > 1e-6f || eo[1] != 80.f || fabs(eo[2]) > 1e-6f) fails++;
        free(ex); free(eo);
    }
    // 粗いヒストグラム: 合計が n と一致し、バケット誤差がほどほど
    {
        std::uniform_int_distribution<int32_t> ufull;
        for (int i = 0; i < SN; i++) sa[i] = ufull(rng);
        nitro_histogram_sampled_i32(sa, cnt, SN);
        long tot = 0; double maxrel = 0;
        std::vector<long> exact_cnt(256, 0);
        for (int i = 0; i < SN; i++) exact_cnt[((sa[i] >> 24) & 255) ^ 128]++;
        for (int i = 0; i < 256; i++) {
            tot += cnt[i];
            if (exact_cnt[i] > 200)
                maxrel = std::max(maxrel, fabs((double)cnt[i] - exact_cnt[i]) / exact_cnt[i]);
        }
        printf("histogram total %ld max bucket relerr %.1f%%\n", tot, maxrel * 100);
        if (tot != SN || maxrel > 0.5) fails++;
    }
    // サンプリング分位数: 一様分布で真の分位数に近いこと
    {
        for (int i = 0; i < SN; i++) sa[i] = ui_signed(rng);
        std::vector<int32_t> sorted_q(sa, sa + SN);
        std::sort(sorted_q.begin(), sorted_q.end());
        for (int q : {10, 50, 90}) {
            int32_t v = nitro_quantile_sampled_i32(sa, tmp, SN, q);
            int32_t exact = sorted_q[(size_t)q * (SN - 1) / 100];
            printf("quantile q=%d approx %d exact %d\n", q, v, exact);
            if (fabs((double)v - exact) / 2000000 > 0.03) fails++;
        }
        // 整列済み・逆順・全同値でも止まらず正しいこと
        for (int mode = 0; mode < 3; mode++) {
            for (int i = 0; i < SN; i++) sa[i] = mode == 0 ? i : mode == 1 ? SN - i : 42;
            int32_t v = nitro_quantile_sampled_i32(sa, tmp, SN, 50);
            if (mode == 2 && v != 42) fails++;
            if (mode < 2 && (v < 40000 || v > 60000)) fails++;
        }
    }
    // 近似二乗距離: 寄与が均等なら誤差が小さいこと（実測約0.2%）
    {
        double exact_d = 0;
        for (int i = 0; i < N; i++) { double d = a[i] - b[i]; exact_d += d * d; }
        double approx_d = nitro_dist2_half_f32(a, b, N);
        printf("dist2 exact %.2f approx %.2f relerr %.3f%%\n",
               exact_d, approx_d, fabs(approx_d - exact_d) / exact_d * 100);
        if (fabs(approx_d - exact_d) / exact_d > 0.05) fails++;
    }
    // スターリン: 昇順で、生存数が手計算と一致
    memcpy(sa, orig.data(), SN * 4);
    int surv = nitro_sort_stalin_i32(sa, SN);
    for (int i = 1; i < surv; i++) if (sa[i - 1] > sa[i]) fails++;
    int expect_surv = 1; int32_t last = orig[0];
    for (int i = 1; i < SN; i++) if (orig[i] >= last) { last = orig[i]; expect_surv++; }
    if (surv != expect_surv) fails++;
    printf("stalin survivors %d/%d fails=%d\n", surv, SN, fails);
    return fails ? 1 : 0;
}
''')
        # nitro.dsr: ヘッダを import するだけの翻訳単位
        unit = os.path.join(td, "nitro.dsr")
        with open(unit, "w") as f:
            f.write('import "nitro.dsrh";\n')
        exe = os.path.join(td, "nitro_test")
        r = run(dragster + ["-o", exe, unit, harness], cwd=td)
        check("driver build nitro harness", r.returncode == 0,
              (r.stdout + r.stderr)[-800:])
        if r.returncode == 0:
            r = run([exe])
            print(r.stdout, end="")
            check("nitro runtime properties", r.returncode == 0, r.stderr[-500:])

    print(f"nitro tests: {'all ok' if not FAILED else 'FAILED ' + str(FAILED)}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
