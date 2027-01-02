#!/usr/bin/env python3
"""ビット演算組み込みのテスト（将棋エンジンのビットボード・指し手生成向け）。

- popcnt / ctlz / cttz / bswap / bitrev（u64 と整数 vec）、pext / pdep、
  bmaskN（u64 -> vec<i1,N>、vmask の逆）の IR と引数個数エラー、
  スカラー float の暗黙変換エラー（fptoui 素通しの回帰）
- pext / pdep は bmi2 なしの --target-features で同じ結果のループに切り替わる
- bitrev は gfni があれば xmm 経由（pshufb + gf2p8affineqb）、無ければ
  LLVM の bitreverse.i64
- 実行時照合（clang++ があれば）: 素朴な参照実装と完全一致
  （ネイティブ版・フォールバック版の両方。bmask + vcompress の指し手詰め）
- vpdpbusd を使う .ll と、同じ intrinsic を使う C++ を -flto で一緒に
  リンクできる（LLVM 19 以前は入力 <M x i32> で宣言する。新しい形だと
  宣言が衝突してリンクが落ちていた回帰）

実行: python3 test_bits.py
"""
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from dragster import Codegen, Parser, tokenize  # noqa: E402

FAILED = []


def check(name, ok, detail=""):
    print(("ok: " if ok else "FAIL: ") + name
          + (f" {detail}" if detail and not ok else ""))
    if not ok:
        FAILED.append(name)


def compile_src(src, **kw):
    fns = Parser(tokenize(src)).parse_program()
    return Codegen(fns, **kw).generate()


def expect_error(name, src, **kw):
    try:
        compile_src(src, **kw)
    except (ValueError, SyntaxError) as e:
        print(f"ok (error as expected): {name}: {e}")
        return
    check(name + " (should error)", False)


SRC = """
fn t_popcnt(x: u64) -> i32 { return popcnt(x) }
fn t_ctlz(x: u64) -> i32 { return ctlz(x) }
fn t_cttz(x: u64) -> i32 { return cttz(x) }
fn t_bswap(x: u64) -> u64 { return bswap(x) }
fn t_bitrev(x: u64) -> u64 { return bitrev(x) }
fn t_pext(x: u64, m: u64) -> u64 { return pext(x, m) }
fn t_pdep(x: u64, m: u64) -> u64 { return pdep(x, m) }
fn t_vec(p: ptr<u64, noalias, nonnull, align=64, mut>) -> void {
    v = vload8(p, 0)
    vstore(p, 0, popcnt(v))
    vstore(p, 8, ctlz(v))
    vstore(p, 16, cttz(v))
    vstore(p, 24, bswap(v))
    vstore(p, 32, bitrev(v))
}
fn t_range(x: u64) -> int<0..64> { return popcnt(x) + 0 }
// 0..95 の番号のうち、ビットが立っているものだけを詰めて書く
fn t_squares(lo: u64, hi: u64, iota: ptr<u16, noalias, nonnull, align=64>,
             out: ptr<u16, noalias, nonnull, mut>) -> i32 {
    n = vcompress(out, 0, bmask32(lo), vload32(iota, 0))
    n += vcompress(out, n, bmask32(lo >> 32), vload32(iota, 32))
    n += vcompress(out, n, bmask32(hi), vload32(iota, 64))
    return n
}
fn t_bmask16(x: u64, p: ptr<i32, noalias, nonnull, align=64, mut>) -> void {
    m: vec<i1,16> = bmask16(x)
    vstore(p, 0, m ? 1 : 0)
}
"""

NATIVE = "+avx512f,+avx512bw,+avx512vl,+avx512cd,+avx512vpopcntdq,+bmi,+bmi2,+lzcnt,+popcnt,+gfni,+avx512vbmi2"
PLAIN = "+avx2,+popcnt"   # bmi2・gfni なし

ir = compile_src(SRC, target_features=NATIVE)
for intr in ("llvm.ctpop.i64", "llvm.ctlz.i64", "llvm.cttz.i64",
             "llvm.bswap.i64", "llvm.x86.bmi.pext.64",
             "llvm.x86.bmi.pdep.64", "llvm.ctpop.v8i64",
             "llvm.ctlz.v8i64", "llvm.cttz.v8i64", "llvm.bswap.v8i64",
             "llvm.bitreverse.v8i64", "bitcast i32"):
    check(f"IR has {intr}", intr in ir)
check("bitrev with gfni goes through <2 x i64>",
      "llvm.bitreverse.v2i64" in ir and "llvm.bitreverse.i64(" not in ir)
check("bmask16 is trunc + bitcast to <16 x i1>",
      "trunc i64" in ir and "to <16 x i1>" in ir)

ir2 = compile_src(SRC, target_features=PLAIN)
check("pext/pdep fall back without bmi2",
      "__dragster_pext_fallback" in ir2 and "__dragster_pdep_fallback" in ir2
      and "llvm.x86.bmi" not in ir2)
check("bitrev without gfni stays scalar bitreverse",
      "llvm.bitreverse.i64(" in ir2)

for _name, _call in (
    ("popcnt no args", "popcnt()"),
    ("ctlz two args", "ctlz(x, x)"),
    ("bswap no args", "bswap()"),
    ("bitrev two args", "bitrev(x, x)"),
    ("pext one arg", "pext(x)"),
    ("pdep three args", "pdep(x, x, x)"),
    ("bmask32 two args", "bmask32(x, x)"),
):
    expect_error(_name, f"""
fn f(x: u64) -> i32 {{
    y = {_call}
    return 0 }}
""")
expect_error("popcnt on float vec", """
fn f(p: ptr<f32, noalias, nonnull, align=64>) -> vec<f32,16> {
    return popcnt(vload16(p, 0))
}
""")
expect_error("bswap on byte vec", """
fn f(p: ptr<u8, noalias, nonnull, align=64>) -> vec<u8,64> {
    return bswap(vload64(p, 0))
}
""")
expect_error("bmask into numeric var", """
fn f(x: u64) -> i32 {
    v: vec<i32,16> = bmask16(x)
    return 0
}
""")
# スカラー float は fptoui が黙って挟まっていた（負値・NaN では
# poison）。float vec は既にエラーだったのにスカラーだけ通っていた。
# 浮動小数点->整数の暗黙変換はエラーという言語規則に揃える。
# 整数の小さい型は従来通り暗黙拡張で通る（符号付きは符号拡張）。
for _name, _call, _decl in (
    ("popcnt float", "popcnt(x)", "x: f32"),
    ("ctlz float", "ctlz(x)", "x: f64"),
    ("cttz float", "cttz(x)", "x: f32"),
    ("bswap float", "bswap(x)", "x: f32"),
    ("bitrev float", "bitrev(x)", "x: f64"),
    ("pext float value", "pext(x, 255)", "x: f32"),
    ("pdep float mask", "pdep(1, x)", "x: f64"),
    ("bmask16 float", "bmask16(x)", "x: f32"),
    ("popcnt float literal", "popcnt(1.5)", "x: i32"),
):
    expect_error(_name, f"""
fn f({_decl}) -> i32 {{
    y = {_call}
    return 0 }}
""")
expect_error("addcarry float", """
fn f(x: f32) -> u64 {
    s: u64 = 0
    c: u64 = 0
    (s, c) = addcarry(x, 1, 0)
    return s
}
""")
check("popcnt(i32) still sign-extends implicitly",
      "sext i32" in compile_src(
          "fn f(x: i32) -> i32 { return popcnt(x) }"))
check("popcnt(u64(x)) explicit float conversion still works",
      "fptoui" in compile_src(
          "fn f(x: f32) -> i32 { return popcnt(u64(x)) }"))

# 単項 ~ は二項 & | ^ と同じく float に通さない。汎用経路は
# xor float という不正IRを出し、エラーが次段の clang で出ていた。
# マスク vec<i1,N> への ~ は ! と同じ反転として受ける。
def expect_tilde_error(name, src):
    try:
        compile_src(src)
    except (ValueError, SyntaxError) as e:
        check(name, "bitwise ~ on float" in str(e)
              and "bitcast" in str(e) and "line " in str(e), str(e))
        return
    check(name + " (should error)", False)


for _name, _src in (
    ("tilde f32", "fn f(x: f32) -> f32 { return ~x }"),
    ("tilde f64", "fn f(x: f64) -> f64 { return ~x }"),
    ("tilde f16", "fn f(x: f16) -> f16 { return ~x }"),
    ("tilde float literal", "fn f() -> f32 { return ~1.5 }"),
    ("tilde vec<f32,16>",
     "fn f(x: vec<f32,16>) -> vec<f32,16> { return ~x }"),
    ("tilde vec<f16,8>",
     "fn f(x: vec<f16,8>) -> vec<f16,8> { return ~x }"),
):
    expect_tilde_error(_name, _src)
check("tilde i32 unchanged",
      "xor i32 %x, -1" in compile_src(
          "fn f(x: i32) -> i32 { return ~x }"))
check("tilde u64 unchanged",
      "xor i64 %x, -1" in compile_src(
          "fn f(x: u64) -> u64 { return ~x }"))
check("tilde vec<i32,8> unchanged",
      "xor <8 x i32> %x" in compile_src(
          "fn f(x: vec<i32,8>) -> vec<i32,8> { return ~x }"))
_mask_tilde = compile_src("""
fn f(out: ptr<f32, mut>, x: vec<f32,16>) -> i32 {
    m = x > 0.0
    return vcompress(out, 0, ~m, x)
}
""")
_mask_not = compile_src("""
fn f(out: ptr<f32, mut>, x: vec<f32,16>) -> i32 {
    m = x > 0.0
    return vcompress(out, 0, !m, x)
}
""")
check("tilde mask == not mask", _mask_tilde == _mask_not)
check("tilde via bitcast still works",
      "xor i32" in compile_src(
          "fn f(x: f32) -> i32 { return ~bitcast<i32>(x) }"))

# 定数シフト量の範囲外・定数ゼロ除算は poison が確定するので
# コンパイルエラー。変数シフト量・変数除数は前提違反として
# 素通しのまま（実行時検査は入れない）。
for _name, _src in (
    ("shift i32 by 32", "fn f(x: i32) -> i32 { return x << 32 }"),
    ("shift i32 by -1", "fn f(x: i32) -> i32 { return x << -1 }"),
    ("shift u32 right by 32", "fn f(x: u32) -> u32 { return x >> 32 }"),
    ("shift u64 by 64", "fn f(x: u64) -> u64 { return x << 64 }"),
    ("shift vec<u8,16> by 8",
     "fn f(x: vec<u8,16>) -> vec<u8,16> { return x << 8 }"),
    ("shift by const 32",
     "const N = 32\nfn f(x: i32) -> i32 { return x << N }"),
    ("shift by const expr 32",
     "fn f(x: i32) -> i32 { return x << (16 + 16) }"),
    ("div by const zero", "fn f(x: i32) -> i32 { return x / 0 }"),
    ("rem by const zero", "fn f(x: i32) -> i32 { return x % 0 }"),
    ("rem by named const zero",
     "const Z = 0\nfn f(x: i32) -> i32 { return x % Z }"),
):
    expect_error(_name, _src)
check("shift i32 by 31 still works",
      "shl i32 %x, 31" in compile_src(
          "fn f(x: i32) -> i32 { return x << 31 }"))
check("shift u64 by 63 still works",
      "shl i64 %x, 63" in compile_src(
          "fn f(x: u64) -> u64 { return x << 63 }"))
check("shift i8 scalar by 8 still works (promoted to i32)",
      "shl i32" in compile_src(
          "fn f(x: i8) -> i32 { return x << 8 }"))
check("variable shift amount still passes through",
      "shl i32 %x, %n" in compile_src(
          "fn f(x: i32, n: i32) -> i32 { return x << n }"))
check("variable divisor still passes through",
      "sdiv i32 %x, %n" in compile_src(
          "fn f(x: i32, n: i32) -> i32 { return x / n }"))
check("float div by 0.0 still works (inf)",
      "fdiv" in compile_src(
          "fn f(x: f32) -> f32 { return x / 0.0 }"))

# --- VNNI の宣言の形（LLVM 19 以前は入力も <M x i32>） ---
VNNI = """
fn d(a: ptr<u8, noalias, nonnull, align=64>, b: ptr<i8, noalias, nonnull, align=64>,
     acc: ptr<i32, noalias, nonnull, align=64, mut>) -> void {
    vstore(acc, 0, vpdpbusd(vload8(acc, 0), vload32(a, 0), vload32(b, 0)))
}
"""
old = compile_src(VNNI, target_features="+avx512vnni,+avx512vl", llvm_version=18)
new = compile_src(VNNI, target_features="+avx512vnni,+avx512vl", llvm_version=20)
check("vpdpbusd declared with <8 x i32> inputs for LLVM 18",
      "@llvm.x86.avx512.vpdpbusd.256(<8 x i32>, <8 x i32>, <8 x i32>)" in old)
check("vpdpbusd declared with <32 x i8> inputs for LLVM 20+",
      "@llvm.x86.avx512.vpdpbusd.256(<8 x i32>, <32 x i8>, <32 x i8>)" in new)

# --- 実行時照合 ---
HARNESS = r"""
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
extern "C" {
int t_popcnt(uint64_t); int t_ctlz(uint64_t); int t_cttz(uint64_t);
uint64_t t_bswap(uint64_t); uint64_t t_bitrev(uint64_t);
uint64_t t_pext(uint64_t, uint64_t); uint64_t t_pdep(uint64_t, uint64_t);
void t_vec(uint64_t*);
int t_squares(uint64_t, uint64_t, const uint16_t*, uint16_t*);
void t_bmask16(uint64_t, int32_t*);
}
static uint64_t rev(uint64_t x) { uint64_t r = 0; for (int i = 0; i < 64; i++) if (x >> i & 1) r |= 1ULL << (63 - i); return r; }
static uint64_t bsw(uint64_t x) { uint64_t r = 0; for (int i = 0; i < 8; i++) r |= ((x >> (8 * i)) & 0xFF) << (8 * (7 - i)); return r; }
static int pc(uint64_t x) { int n = 0; for (int i = 0; i < 64; i++) n += x >> i & 1; return n; }
static int lz(uint64_t x) { for (int i = 63; i >= 0; i--) if (x >> i & 1) return 63 - i; return 64; }
static int tz(uint64_t x) { for (int i = 0; i < 64; i++) if (x >> i & 1) return i; return 64; }
static uint64_t ext(uint64_t x, uint64_t m) { uint64_t r = 0; int k = 0; for (int i = 0; i < 64; i++) if (m >> i & 1) { if (x >> i & 1) r |= 1ULL << k; k++; } return r; }
static uint64_t dep(uint64_t x, uint64_t m) { uint64_t r = 0; int k = 0; for (int i = 0; i < 64; i++) if (m >> i & 1) { if (x >> k & 1) r |= 1ULL << i; k++; } return r; }
int main(int argc, char** argv) {
    bool simd = argc > 1;
    std::mt19937_64 g(5); int bad = 0;
    alignas(64) uint64_t buf[40]; alignas(64) uint16_t iota[96]; uint16_t out[100];
    for (int i = 0; i < 96; i++) iota[i] = (uint16_t)i;
    for (int it = 0; it < 50000; it++) {
        uint64_t x = g(), m = g(); int sh = g() % 64;
        if (it % 4 == 1) x >>= sh; if (it % 4 == 2) x <<= sh; if (it % 97 == 0) x = 0; if (it % 5 == 0) m &= g();
        bad += t_popcnt(x) != pc(x); bad += t_ctlz(x) != lz(x); bad += t_cttz(x) != tz(x);
        bad += t_bswap(x) != bsw(x); bad += t_bitrev(x) != rev(x);
        bad += t_pext(x, m) != ext(x, m); bad += t_pdep(x, m) != dep(x, m);
        if (simd && it % 8 == 0) {
            uint64_t in[8];
            for (int k = 0; k < 8; k++) { buf[k] = g() >> (g() % 64); if (k == 3) buf[k] = 0; in[k] = buf[k]; }
            t_vec(buf);
            for (int k = 0; k < 8; k++) { uint64_t v = in[k];
                bad += buf[k] != (uint64_t)pc(v); bad += buf[8 + k] != (uint64_t)lz(v); bad += buf[16 + k] != (uint64_t)tz(v);
                bad += buf[24 + k] != bsw(v); bad += buf[32 + k] != rev(v); }
            uint64_t lo = g() & g(), hi = (g() & g()) & 0x1FFFF;
            int n = t_squares(lo, hi, iota, out), k = 0;
            for (int s = 0; s < 81; s++) if (s < 64 ? (lo >> s & 1) : (hi >> (s - 64) & 1)) { bad += k >= n || out[k] != s; k++; }
            bad += k != n;
            alignas(64) int32_t mm[16]; t_bmask16(x, mm);
            for (int b = 0; b < 16; b++) bad += mm[b] != (int)(x >> b & 1);
        }
    }
    printf("bad=%d\n", bad); return bad != 0;
}
"""

VNNI_CPP = r"""
#include <immintrin.h>
#include <cstdint>
#include <cstdio>
extern "C" void d(const uint8_t*, const int8_t*, int32_t*);
int main() {
    alignas(64) uint8_t a[32]; alignas(64) int8_t b[32]; alignas(64) int32_t acc[8] = {};
    for (int i = 0; i < 32; i++) { a[i] = (uint8_t)(i * 7 + 3); b[i] = (int8_t)(i * 5 - 70); }
    d(a, b, acc);
    __m256i r = _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_load_si256((const __m256i*)a), _mm256_load_si256((const __m256i*)b));
    alignas(32) int32_t ref[8]; _mm256_store_si256((__m256i*)ref, r);
    for (int i = 0; i < 8; i++) if (acc[i] != ref[i]) { puts("mismatch"); return 1; }
    puts("ok"); return 0;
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


CLANG = shutil.which("clang++")
if CLANG is None:
    print("skip runtime tests: clang++ not found")
else:
    flags = cpu_flags()
    have_native = {"avx512f", "avx512bw", "avx512vl", "avx512cd",
                   "avx512_vpopcntdq", "bmi2", "gfni",
                   "avx512_vbmi2"} <= flags
    with tempfile.TemporaryDirectory() as td:
        cpp = os.path.join(td, "h.cpp")
        with open(cpp, "w") as f:
            f.write(HARNESS)
        builds = [("fallback", PLAIN, False)]
        if have_native:
            builds.insert(0, ("native", NATIVE, True))
        else:
            print("skip native runtime test: CPU lacks AVX-512/BMI2/GFNI/VBMI2")
        for label, feats, simd in builds:
            src = SRC if simd else SRC.split("fn t_vec")[0] + """
fn t_vec(p: ptr<u64, noalias, nonnull, align=64, mut>) -> void { }
fn t_squares(lo: u64, hi: u64, iota: ptr<u16, noalias, nonnull, align=64>,
             out: ptr<u16, noalias, nonnull, mut>) -> i32 { return 0 }
fn t_bmask16(x: u64, p: ptr<i32, noalias, nonnull, align=64, mut>) -> void { }
"""
            ll = os.path.join(td, f"{label}.ll")
            with open(ll, "w") as f:
                f.write(compile_src(src, target_features=feats))
            exe = os.path.join(td, label)
            march = ["-march=native"] if simd else ["-mavx2", "-mpopcnt"]
            r = subprocess.run([CLANG, "-O2", *march, cpp, ll, "-o", exe],
                               capture_output=True, text=True)
            if r.returncode != 0:
                check(f"runtime build {label}", False, r.stderr[-400:])
                continue
            args = [exe, "simd"] if simd else [exe]
            r = subprocess.run(args, capture_output=True, text=True)
            check(f"runtime bits {label} match reference",
                  r.returncode == 0 and "bad=0" in r.stdout, r.stdout)
        if {"avx512_vnni", "avx512vl"} <= flags:
            cpp2 = os.path.join(td, "v.cpp")
            with open(cpp2, "w") as f:
                f.write(VNNI_CPP)
            ll = os.path.join(td, "v.ll")
            with open(ll, "w") as f:
                f.write(compile_src(VNNI))
            exe = os.path.join(td, "v")
            r = subprocess.run([CLANG, "-O2", "-march=native", "-flto",
                                cpp2, ll, "-o", exe],
                               capture_output=True, text=True)
            check("vpdpbusd .ll + C++ intrinsic link together with -flto",
                  r.returncode == 0, r.stderr[-400:])
            if r.returncode == 0:
                r = subprocess.run([exe], capture_output=True, text=True)
                check("vpdpbusd LTO result matches C++ intrinsic",
                      r.returncode == 0 and "ok" in r.stdout, r.stdout)
        else:
            print("skip VNNI LTO test: CPU lacks AVX512-VNNI")


# 非整列ベクトルロード/ストア（vload_u / vload64_u / vstore_u）:
# align=1 で焼かれ、型・範囲・読み書き前提の検査は整列版と同じ
_ULD = """
fn f(p: ptr<u8, noalias, nonnull>) -> u64 {
    kv: vec<u8,64> = 65
    return vmask(vload64_u(p, 3) == kv) + vmask(vload_u(p, 1) == kv)
}
fn g(p: ptr<u8, noalias, nonnull, mut>, v: vec<u8,64>) -> void {
    vstore_u(p, 3, v)
}
"""
_ir = compile_src(_ULD)
check("vload_u/vstore_u align=1",
      _ir.count("align 1,") == 3 and "align 64" not in _ir, _ir)
_ir_check = compile_src(_ULD, check=True)
check("vload_u --check has no align check",
      "not 64-byte aligned" not in _ir_check, _ir_check)
expect_error("vload64_u arity",
             "fn f(p: ptr<u8>) -> u64 { return vmask(vload64_u(p)) }\n")
expect_error("vload64_u non-ptr",
             "fn f(x: i32) -> u64 { return vmask(vload64_u(x, 0)) }\n")
expect_error("vload64_u writeonly",
             "fn f(p: ptr<u8, writeonly>) -> u64"
             " { return vmask(vload64_u(p, 0)) }\n")
expect_error("vstore_u readonly",
             "fn f(p: ptr<u8>, v: vec<u8,64>) -> void"
             " { vstore_u(p, 0, v) }\n")
expect_error("vstore_u elem mismatch",
             "fn f(p: ptr<i32, mut>, v: vec<u8,64>) -> void"
             " { vstore_u(p, 0, v) }\n")
expect_error("vstore_u scalar value",
             "fn f(p: ptr<u8, mut>) -> void { vstore_u(p, 0, 1) }\n")
expect_error("define vload_u builtin",
             "fn vload_u(p: ptr<u8>, i: i32) -> i32 { return i }\n")

if FAILED:
    print(f"\n{len(FAILED)} FAILED: {FAILED}")
    sys.exit(1)
print("\nbit tests: all ok")
