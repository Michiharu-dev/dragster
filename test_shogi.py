#!/usr/bin/env python3
"""shogi.dsrh のテスト（test_dragster.py とは別立て）。

- shogi.dsrh 単体・--check・examples/shogi_import.dsr がコンパイルできる
- stdlib.dsrh・nitro.dsrh と併用しても名前が衝突しない
- 別フォルダから import "shogi.dsrh"; が同梱探索で通る
- 実行照合（clang++ と AVX-512 F/BW/VL/VBMI2・VNNI・BMI2 があれば）:
  飛車・角・香の利き（pext 表）を素朴な一歩ずつの参照と照合 /
  shogi_list16・shogi_list32 をビットの小さい順の一覧と照合 /
  蓄積値の差分更新・全計算を int16 ラップの参照と照合 /
  第1層（転置・密・疎）と活性化を素朴な積和と照合（全部完全一致）

実行: python3 test_shogi.py
"""
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
FAILED = []


def check(name, ok, detail=""):
    print(("ok: " if ok else "FAIL: ") + name
          + (f" {detail}" if detail and not ok else ""))
    if not ok:
        FAILED.append(name)


def run(args, cwd=None):
    return subprocess.run(args, capture_output=True, text=True, cwd=cwd)


WRAP = """
fn t_init(lm: ptr<ShogiLine, noalias, nonnull, mut>,
          tab: ptr<ShogiBB, noalias, nonnull, mut>) -> i32 {
    return shogi_init_lines(lm, tab)
}
fn t_attacks(lm: ptr<ShogiLine, noalias, nonnull>, tab: ptr<ShogiBB, noalias, nonnull>,
             sq: int<0..80>, occ: ptr<ShogiBB, noalias, nonnull>,
             out: ptr<ShogiBB, noalias, nonnull, mut>) -> void {
    o = occ[0]
    out[0] = shogi_rook_attacks(lm, tab, sq, o)
    out[1] = shogi_bishop_attacks(lm, tab, sq, o)
    out[2] = shogi_lance_attacks(lm, tab, sq, 1, o)
    out[3] = shogi_lance_attacks(lm, tab, sq, 0, o)
}
fn t_bits(b: ptr<ShogiBB, noalias, nonnull>, r: ptr<i32, noalias, nonnull, mut>) -> void {
    r[0] = shogi_popcount(b[0])
    r[1] = shogi_lsb(b[0])
    r[2] = shogi_msb(b[0])
}
fn t_list16(b: ptr<ShogiBB, noalias, nonnull>, tag: i32,
            iota: ptr<u16, noalias, nonnull, align=64>,
            out: ptr<u16, noalias, nonnull, mut>) -> i32 {
    return shogi_list16(b[0], tag, iota, out)
}
fn t_list32(b: ptr<ShogiBB, noalias, nonnull>, tag: i32,
            iota: ptr<i32, noalias, nonnull, align=64>,
            out: ptr<i32, noalias, nonnull, mut>) -> i32 {
    return shogi_list32(b[0], tag, iota, out)
}
fn t_iota(a: ptr<u16, noalias, nonnull, align=64, mut>,
          b: ptr<i32, noalias, nonnull, align=64, mut>) -> void {
    shogi_init_iota16(a)
    shogi_init_iota32(b)
}
fn t_l1(own: ptr<i16, noalias, nonnull, align=64>, opp: ptr<i16, noalias, nonnull, align=64>,
        w_len: int<32..8192>, wt: ptr<i8, noalias, nonnull, align=64>,
        bias: ptr<i32, noalias, nonnull, align=64>,
        x: ptr<i32, noalias, nonnull, align=64, mut>,
        iota: ptr<i32, noalias, nonnull, align=64>,
        idx: ptr<i32, noalias, nonnull, mut>,
        hd: ptr<i32, noalias, nonnull, align=64, mut>,
        hs: ptr<i32, noalias, nonnull, align=64, mut>) -> i32 {
    shogi_clamp_acc(own, opp, w_len, x)
    nch = w_len / 2
    shogi_act16(shogi_affine16_dense(x, wt, bias, nch), hd)
    n = shogi_nnz_chunks(x, nch, iota, idx)
    shogi_act16(shogi_affine16_sparse(x, wt, bias, idx, n), hs)
    return n
}
"""

HARNESS = r"""
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
struct BB { uint64_t lo, hi; };
struct Line { uint64_t mlo, mhi; int32_t nlo, off; };
extern "C" {
int t_init(Line*, BB*);
void t_attacks(const Line*, const BB*, int, const BB*, BB*);
void t_bits(const BB*, int32_t*);
int t_list16(const BB*, int, const uint16_t*, uint16_t*);
int t_list32(const BB*, int, const int32_t*, int32_t*);
void t_iota(uint16_t*, int32_t*);
void shogi_acc_update(const int16_t*, const int16_t*, int, const int32_t*, int, const int32_t*, int, int16_t*);
void shogi_acc_refresh(const int16_t*, const int16_t*, int, const int32_t*, int, int16_t*);
void shogi_transpose4(const int8_t*, int, int, int8_t*);
int t_l1(const int16_t*, const int16_t*, int, const int8_t*, const int32_t*, int32_t*, const int32_t*, int32_t*, int32_t*, int32_t*);
}
template <class T> T* A(size_t n) { size_t b = (n * sizeof(T) + 63) / 64 * 64; T* p = (T*)aligned_alloc(64, b); memset(p, 0, b); return p; }
static void setb(BB& b, int s) { if (s < 64) b.lo |= 1ULL << s; else b.hi |= 1ULL << (s - 64); }
static bool tst(const BB& b, int s) { return s < 64 ? (b.lo >> s) & 1 : (b.hi >> (s - 64)) & 1; }
static BB slide(int sq, BB occ, int dx, int dy) { BB r{0, 0}; int x = sq % 9, y = sq / 9;
    for (int k = 1;; k++) { int nx = x + dx * k, ny = y + dy * k; if (nx < 0 || nx > 8 || ny < 0 || ny > 8) break;
        setb(r, ny * 9 + nx); if (tst(occ, ny * 9 + nx)) break; } return r; }
static BB U(BB a, BB b) { return {a.lo | b.lo, a.hi | b.hi}; }
static bool EQ(BB a, BB b) { return a.lo == b.lo && a.hi == b.hi; }
int main() {
    int bad = 0; std::mt19937_64 g(11);
    Line* lm = A<Line>(4 * 81); BB* tab = A<BB>(16384);
    int used = t_init(lm, tab); if (used != 16384) { printf("table size %d\n", used); bad++; }
    for (int it = 0; it < 20000; it++) {
        BB o{0, 0}; int cnt = g() % 45; for (int k = 0; k < cnt; k++) setb(o, g() % 81);
        int sq = g() % 81; BB r[4]; t_attacks(lm, tab, sq, &o, r);
        BB rook = U(U(slide(sq, o, 0, 1), slide(sq, o, 0, -1)), U(slide(sq, o, 1, 0), slide(sq, o, -1, 0)));
        BB bis = U(U(slide(sq, o, 1, 1), slide(sq, o, -1, -1)), U(slide(sq, o, -1, 1), slide(sq, o, 1, -1)));
        bad += !EQ(r[0], rook) + !EQ(r[1], bis) + !EQ(r[2], slide(sq, o, 0, -1)) + !EQ(r[3], slide(sq, o, 0, 1));
        int32_t bits[3]; t_bits(&o, bits);
        int pc = __builtin_popcountll(o.lo) + __builtin_popcountll(o.hi);
        int ls = o.lo ? __builtin_ctzll(o.lo) : (o.hi ? 64 + __builtin_ctzll(o.hi) : 128);
        int ms = o.hi ? 127 - __builtin_clzll(o.hi) : (o.lo ? 63 - __builtin_clzll(o.lo) : -1);
        bad += (bits[0] != pc) + (bits[1] != ls) + (bits[2] != ms);
    }
    if (bad) printf("attacks bad=%d\n", bad);
    // 一覧
    uint16_t* i16 = A<uint16_t>(96); int32_t* i32 = A<int32_t>(96); t_iota(i16, i32);
    for (int it = 0; it < 20000; it++) {
        BB t{0, 0}; int dens = g() % 82; for (int s = 0; s < 81; s++) if ((int)(g() % 81) < dens) setb(t, s);
        uint16_t o16[100]; int32_t o32[100]; int tag = (int)(g() % 64) << 7;
        int n16 = t_list16(&t, tag, i16, o16), n32 = t_list32(&t, tag, i32, o32), k = 0;
        for (int s = 0; s < 81; s++) if (tst(t, s)) { bad += (k >= n16) || o16[k] != (tag | s); bad += (k >= n32) || o32[k] != (tag | s); k++; }
        bad += (k != n16) + (k != n32);
    }
    if (bad) printf("list bad=%d\n", bad);
    // 蓄積値
    const int WL = 256, ROWS = 500;
    int16_t* w = A<int16_t>((size_t)ROWS * WL); int16_t* bias = A<int16_t>(WL);
    for (int i = 0; i < ROWS * WL; i++) w[i] = (int16_t)(g() % 65536);
    for (int i = 0; i < WL; i++) bias[i] = (int16_t)(g() % 65536);
    int16_t* a = A<int16_t>(WL); int16_t* b = A<int16_t>(WL); int16_t* ref = A<int16_t>(WL);
    for (int it = 0; it < 500; it++) {
        int32_t idx[40]; int n = g() % 41; for (int i = 0; i < n; i++) idx[i] = g() % ROWS;
        shogi_acc_refresh(bias, w, WL, idx, n, a);
        for (int j = 0; j < WL; j++) { uint16_t s = (uint16_t)bias[j]; for (int i = 0; i < n; i++) s += (uint16_t)w[idx[i] * WL + j]; ref[j] = (int16_t)s; }
        bad += memcmp(a, ref, WL * 2) != 0;
        int32_t mi[8], pl[8]; int nm = g() % 9, np = g() % 9;
        for (int i = 0; i < 8; i++) { mi[i] = g() % ROWS; pl[i] = g() % ROWS; }
        shogi_acc_update(a, w, WL, mi, nm, pl, np, b);
        for (int j = 0; j < WL; j++) { uint16_t s = (uint16_t)a[j]; for (int i = 0; i < nm; i++) s -= (uint16_t)w[mi[i] * WL + j];
            for (int i = 0; i < np; i++) s += (uint16_t)w[pl[i] * WL + j]; ref[j] = (int16_t)s; }
        bad += memcmp(b, ref, WL * 2) != 0;
    }
    if (bad) printf("acc bad=%d\n", bad);
    // 第1層（w_len = 256 -> 入力 512 バイト = 128 かたまり、出力 16）
    const int IN = 2 * WL, NCH = IN / 4;
    int8_t* w1 = A<int8_t>(16 * IN); int32_t* b1 = A<int32_t>(16);
    for (int i = 0; i < 16 * IN; i++) w1[i] = (int8_t)(g() % 256);
    for (int i = 0; i < 16; i++) b1[i] = (int)(g() % 40000) - 20000;
    int8_t* wt = A<int8_t>((NCH + 1) * 64); memset(wt, 0x55, (NCH + 1) * 64);
    shogi_transpose4(w1, 16, IN, wt);
    for (int c = 0; c < NCH; c++) for (int o = 0; o < 16; o++) for (int j = 0; j < 4; j++) bad += wt[(c * 16 + o) * 4 + j] != w1[o * IN + 4 * c + j];
    for (int i = 0; i < 64; i++) bad += wt[NCH * 64 + i] != 0;
    int16_t* own = A<int16_t>(WL); int16_t* opp = A<int16_t>(WL);
    int32_t* x = A<int32_t>(NCH + 16); int32_t* idx = A<int32_t>(NCH + 16); int32_t* hd = A<int32_t>(16); int32_t* hs = A<int32_t>(16);
    for (int it = 0; it < 300; it++) {
        int dead = g() % 100;
        for (int j = 0; j < WL; j++) { own[j] = (int16_t)((int)(g() % 100) < dead ? -(int)(g() % 200) : (int)(g() % 300) - 50);
                                       opp[j] = (int16_t)((int)(g() % 100) < dead ? -(int)(g() % 200) : (int)(g() % 300) - 50); }
        int n = t_l1(own, opp, WL, wt, b1, x, i32, idx, hd, hs);
        (void)n;
        uint8_t xin[IN]; for (int j = 0; j < WL; j++) { xin[j] = own[j] < 0 ? 0 : own[j] > 127 ? 127 : own[j]; xin[WL + j] = opp[j] < 0 ? 0 : opp[j] > 127 ? 127 : opp[j]; }
        int nz = 0; for (int c = 0; c < NCH; c++) nz += (xin[4 * c] | xin[4 * c + 1] | xin[4 * c + 2] | xin[4 * c + 3]) != 0;
        bad += n != nz;
        for (int o = 0; o < 16; o++) { int s = b1[o]; for (int k = 0; k < IN; k++) s += xin[k] * w1[o * IN + k];
            int v = s >> 6; v = v < 0 ? 0 : v > 127 ? 127 : v;
            bad += ((uint8_t*)hd)[o] != v; bad += ((uint8_t*)hs)[o] != v; }
    }
    printf("bad=%d\n", bad); return bad != 0;
}
"""


def cpu_flags():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("flags"):
                    return set(line.split(":", 1)[1].split())
    except OSError:
        pass
    return set()


def main():
    dragster = [sys.executable, os.path.join(HERE, "dragster.py")]
    with tempfile.TemporaryDirectory() as td:
        # 1. 単体・--check・import 例
        for extra in ([], ["--check"]):
            r = run(dragster + extra + [os.path.join(HERE, "examples", "shogi_import.dsr"),
                                        os.path.join(td, "shogi_import.ll")])
            check(f"shogi_import compile {' '.join(extra) or 'normal'}",
                  r.returncode == 0, r.stderr[-500:])
        # 2. stdlib・nitro と併用（別フォルダから同梱探索）
        both = os.path.join(td, "both.dsr")
        with open(both, "w") as f:
            f.write('import "stdlib.dsrh";\nimport "nitro.dsrh";\nimport "shogi.dsrh";\n'
                    'fn f(a: ptr<i32, noalias, nonnull, align=64, mut>,'
                    ' n: int<0..1048576>) -> i32 {\n'
                    '    return nitro_sort_stalin_i32(a, n) + stalin_sort_i32(a, n)\n}\n')
        r = run(dragster + [both, os.path.join(td, "both.ll")], cwd=td)
        check("stdlib+nitro+shogi co-import (bundled, other folder)",
              r.returncode == 0, r.stderr[-500:])
        # 3. 実行照合
        if shutil.which("clang++") is None:
            print("skip runtime test: clang++ not found")
        elif not {"avx512f", "avx512bw", "avx512vl", "avx512_vbmi2",
                  "avx512_vnni", "bmi2"} <= cpu_flags():
            print("skip runtime test: CPU lacks AVX-512 F/BW/VL/VBMI2/VNNI or BMI2")
        else:
            src = os.path.join(td, "t_shogi.dsr")
            with open(src, "w") as f:
                f.write(f'import "{os.path.join(HERE, "shogi.dsrh")}";\n' + WRAP)
            cpp = os.path.join(td, "h.cpp")
            with open(cpp, "w") as f:
                f.write(HARNESS)
            for extra in ([], ["--check"]):
                label = " ".join(extra) or "normal"
                exe = os.path.join(td, "t_shogi" + ("_check" if extra else ""))
                r = run(dragster + extra + ["-o", exe, src, cpp])
                check(f"runtime build {label}", r.returncode == 0, r.stderr[-800:])
                if r.returncode == 0:
                    r = run([exe])
                    check(f"runtime shogi.dsrh matches reference ({label})",
                          r.returncode == 0 and "bad=0" in r.stdout,
                          (r.stdout + r.stderr)[-500:])
    if FAILED:
        print(f"\n{len(FAILED)} FAILED: {FAILED}")
        return 1
    print("\nshogi tests: all ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
