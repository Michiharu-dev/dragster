#!/usr/bin/env python3
"""vperm（レーンをまたぐ可変並べ替え）と prefetch_range（範囲の先読み）のテスト。

- vperm(t, idx): レーン i に t[idx[i] mod N]。符号帳（4ビット番号 + 16値の表）
  を1命令で引く用。i32/u32/f32 x16・x8、u64/f64 x8、i16 x32/x16/x8、
  i8 x64/x32/x16 で x86 intrinsic（vpermd/ps/q/pd/w/b）を出し、
  --target-features で機能が無ければ同じ結果の汎用IRに切り替わる
- 型の食い違い・浮動小数点の番号・引数個数はエラー
- prefetch_range(p, i, n): ceil(n*要素サイズ/64) 回の prefetch。n は定数
  （const・tune_ 可）。0以下・定数でない・64線超はエラー
- 実行時照合（clang があれば）: 素朴な参照実装と完全一致
  （ネイティブ版と汎用IR版の両方。番号の上位ビットは無視される）

実行: python3 test_vperm.py
"""
import os
import random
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


# (表の要素型, 番号の要素型, レーン数, 期待する intrinsic, C の型, C の番号型)
CASES = [
    ("i32", "i32", 16, "permvar.si.512", "int32_t", "int32_t"),
    ("u32", "u32", 16, "permvar.si.512", "uint32_t", "uint32_t"),
    ("f32", "i32", 16, "permvar.sf.512", "float", "int32_t"),
    ("i32", "u32", 8, "avx2.permd", "int32_t", "uint32_t"),
    ("f32", "u32", 8, "avx2.permps", "float", "uint32_t"),
    ("u64", "u64", 8, "permvar.di.512", "uint64_t", "uint64_t"),
    ("f64", "u64", 8, "permvar.df.512", "double", "uint64_t"),
    ("i16", "u16", 32, "permvar.hi.512", "int16_t", "uint16_t"),
    ("i16", "i16", 16, "permvar.hi.256", "int16_t", "int16_t"),
    ("u16", "u16", 8, "permvar.hi.128", "uint16_t", "uint16_t"),
    ("i8", "u8", 64, "permvar.qi.512", "int8_t", "uint8_t"),
    ("u8", "u8", 32, "permvar.qi.256", "uint8_t", "uint8_t"),
    ("i8", "i8", 16, "permvar.qi.128", "int8_t", "int8_t"),
]


def fn_name(et, ei, n):
    return f"vp_{et}_{ei}_{n}"


def make_src():
    out = []
    for et, ei, n, _i, _c, _ci in CASES:
        out.append(
            f"fn {fn_name(et, ei, n)}(t: ptr<{et}, noalias, nonnull, align=64>, "
            f"x: ptr<{ei}, noalias, nonnull, align=64>, "
            f"o: ptr<{et}, noalias, nonnull, align=64, mut>) -> void {{\n"
            f"    vstore(o, 0, vperm(vload{n}(t, 0), vload{n}(x, 0)))\n}}\n")
    # 符号帳の形: u32 に4ビット番号8個、シフトして引く
    out.append(
        "fn cb_decode(t: ptr<i32, noalias, nonnull, align=64>, "
        "w: ptr<u32, noalias, nonnull, align=64>, "
        "o: ptr<i32, noalias, nonnull, align=64, mut>) -> void {\n"
        "    tb = vload16(t, 0)\n    v = vload16(w, 0)\n"
        "    @unroll(full)\n    for q in 0..8 {\n"
        "        vstore(o, q * 16, vperm(tb, v >> (4 * q)))\n    }\n}\n")
    out.append(
        "const ROW = 384\n"
        "fn pf_sum(a: ptr<i16, noalias, nonnull, align=64>, rows: ptr<i32, noalias, nonnull>, "
        "n: i32) -> i32 {\n"
        "    s = 0\n"
        "    for k in 0..n {\n"
        "        prefetch_range(a, rows[k + 1] * ROW, ROW)\n"
        "        r = a + rows[k] * ROW\n"
        "        for j in 0..ROW {\n            s = s + i32(r[j])\n        }\n"
        "    }\n    return s\n}\n")
    return "".join(out)


SRC = make_src()


def test_ir():
    ir = compile_src(SRC)
    for et, ei, n, intr, _c, _ci in CASES:
        check(f"intrinsic {et}/{ei}x{n} -> {intr}", f"@llvm.x86.{'avx512.' if 'avx2' not in intr else ''}{intr}" in ir)
    # 汎用IR: 機能を明示して外すと intrinsic が出ない
    ir2 = compile_src(SRC, target_features="+sse2")
    check("fallback has no permvar", "permvar" not in ir2 and "avx2.perm" not in ir2)
    check("fallback masks index", "and i32" in ir2 and "extractelement" in ir2)
    # avx512f だけ: vpermd は出るが vpermw / vpermb は汎用IR
    ir3 = compile_src(SRC, target_features="+avx512f,+avx2")
    check("avx512f only: si.512 yes", "permvar.si.512" in ir3)
    check("avx512f only: hi.512 no", "permvar.hi.512" not in ir3)
    check("avx512f only: qi.512 no", "permvar.qi.512" not in ir3)
    # vl が無ければ 256/128 の vpermw は出さない
    ir4 = compile_src(SRC, target_features="+avx512f,+avx512bw")
    check("no vl: hi.256 no", "permvar.hi.256" not in ir4 and "permvar.hi.512" in ir4)
    # prefetch_range: 384 x i16 = 768B -> 12 回
    body = ir.split("define")[[i for i, b in enumerate(ir.split("define")) if "@pf_sum" in b][0]]
    check("prefetch_range 12 lines", body.count("@llvm.prefetch(") == 12, str(body.count("@llvm.prefetch(")))
    # --check 版も通る
    try:
        compile_src(SRC, check=True)
        check("--check compiles", True)
    except TypeError:
        print("skip: --check keyword differs")
    except Exception as e:  # noqa: BLE001
        check("--check compiles", False, str(e))


def test_prefetch_range_counts():
    for elem, n, lines in (("u8", 64, 1), ("u8", 65, 2), ("i32", 16, 1), ("i32", 17, 2),
                           ("f64", 100, 13), ("i16", 1, 1)):
        src = (f"fn f(p: ptr<{elem}, noalias, nonnull>, i: i32) -> void {{\n"
               f"    prefetch_range(p, i, {n})\n}}\n")
        ir = compile_src(src)
        check(f"prefetch_range {elem} x{n} -> {lines}", ir.count("call void @llvm.prefetch(") == lines,
              str(ir.count("call void @llvm.prefetch(")))
    src = ("@tune(pf=[2, 4])\nfn f(p: ptr<i32, noalias, nonnull>, i: i32) -> void {\n"
           "    prefetch_range(p, i, tune_pf * 16)\n}\n")
    check("prefetch_range tune const", compile_src(src).count("call void @llvm.prefetch(") == 2)


def test_errors():
    base = "fn f(t: ptr<{a}, noalias, nonnull, align=64>, x: ptr<{b}, noalias, nonnull, align=64>) -> void {{\n    {body}\n}}\n"
    expect_error("vperm lane count mismatch",
                 base.format(a="i32", b="i32", body="v = vperm(vload16(t, 0), vload8(x, 0))"))
    expect_error("vperm lane width mismatch",
                 base.format(a="i32", b="i16", body="v = vperm(vload16(t, 0), vload16(x, 0))"))
    expect_error("vperm float index",
                 base.format(a="i32", b="f32", body="v = vperm(vload16(t, 0), vload16(x, 0))"))
    expect_error("vperm scalar",
                 base.format(a="i32", b="i32", body="v = vperm(t[0], x[0])"))
    expect_error("vperm arity",
                 base.format(a="i32", b="i32", body="v = vperm(vload16(t, 0))"))
    pf = "fn f(p: ptr<i32, noalias, nonnull>, i: i32, n: i32) -> void {{\n    {body}\n}}\n"
    expect_error("prefetch_range non-const n", pf.format(body="prefetch_range(p, i, n)"))
    expect_error("prefetch_range zero", pf.format(body="prefetch_range(p, i, 0)"))
    expect_error("prefetch_range too many lines", pf.format(body="prefetch_range(p, i, 2000)"))
    expect_error("prefetch_range not ptr", pf.format(body="prefetch_range(n, i, 4)"))
    expect_error("prefetch_range arity", pf.format(body="prefetch_range(p, i)"))


def cpu_flags():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("flags"):
                return set(line.split(":")[1].split())
    except OSError:
        pass
    return set()


def c_driver():
    lines = ['#include <stdint.h>', '#include <stdio.h>', '#include <string.h>',
             '#include <stdlib.h>', '#include "k.h"']
    lines.append("static uint64_t s = 88172645463325252ull;")
    lines.append("static uint64_t rnd(void) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }")
    lines.append("int main(void) { int bad = 0;")
    for et, ei, n, _i, ct, ci in CASES:
        f = fn_name(et, ei, n)
        lines.append(f"  for (int it = 0; it < 200; it++) {{")
        lines.append(f"    _Alignas(64) {ct} t[{n}]; _Alignas(64) {ci} x[{n}]; _Alignas(64) {ct} o[{n}];")
        if ct in ("float", "double"):
            lines.append(f"    for (int i = 0; i < {n}; i++) t[i] = ({ct})((int)(rnd() % 2001) - 1000) / 8;")
        else:
            lines.append(f"    for (int i = 0; i < {n}; i++) t[i] = ({ct})rnd();")
        lines.append(f"    for (int i = 0; i < {n}; i++) x[i] = ({ci})rnd();  /* 上位ビットも乱数 */")
        lines.append(f"    {f}(t, x, o);")
        lines.append(f"    for (int i = 0; i < {n}; i++) if (memcmp(&o[i], &t[(uint64_t)x[i] & {n - 1}], sizeof(o[i]))) bad++;")
        lines.append("  }")
        lines.append(f'  if (bad) {{ printf("mismatch {f}\\n"); return 1; }}')
    lines.append("  { _Alignas(64) int32_t t[16]; _Alignas(64) uint32_t w[16]; _Alignas(64) int32_t o[128];")
    lines.append("    for (int i = 0; i < 16; i++) { t[i] = (int32_t)rnd(); w[i] = (uint32_t)rnd(); }")
    lines.append("    cb_decode(t, w, o);")
    lines.append("    for (int q = 0; q < 8; q++) for (int j = 0; j < 16; j++) if (o[q * 16 + j] != t[(w[j] >> (4 * q)) & 15]) bad++;")
    lines.append('    if (bad) { printf("mismatch cb_decode\\n"); return 1; } }')
    lines.append("  { int16_t* a = aligned_alloc(64, 1000 * 384 * 2); int32_t rows[101]; int32_t ref = 0;")
    lines.append("    for (int i = 0; i < 1000 * 384; i++) a[i] = (int16_t)rnd();")
    lines.append("    for (int k = 0; k < 101; k++) rows[k] = (int)(rnd() % 1000);")
    lines.append("    for (int k = 0; k < 100; k++) for (int j = 0; j < 384; j++) ref += a[rows[k] * 384 + j];")
    lines.append('    if (pf_sum(a, rows, 100) != ref) { printf("mismatch pf_sum\\n"); return 1; } free(a); }')
    lines.append('  printf("all match\\n"); return 0; }')
    return "\n".join(lines) + "\n"


def test_runtime():
    clang = shutil.which("clang")
    if not clang:
        print("skip: runtime (no clang)")
        return
    flags = cpu_flags()
    native_ok = {"avx512f", "avx512bw", "avx512vl", "avx512vbmi", "avx2"} <= flags
    with tempfile.TemporaryDirectory() as d:
        hdr = []
        for et, ei, n, _i, ct, ci in CASES:
            hdr.append(f"void {fn_name(et, ei, n)}(const {ct}* t, const {ci}* x, {ct}* o);")
        hdr.append("void cb_decode(const int32_t* t, const uint32_t* w, int32_t* o);")
        hdr.append("int32_t pf_sum(const int16_t* a, const int32_t* rows, int32_t n);")
        open(os.path.join(d, "k.h"), "w").write("#include <stdint.h>\n" + "\n".join(hdr) + "\n")
        open(os.path.join(d, "main.c"), "w").write(c_driver())
        variants = [("fallback", "+sse2,+sse4.2,+avx,+avx2", ["-O2", "-mavx2"])]
        if native_ok:
            variants.insert(0, ("native", None, ["-O2", "-march=native"]))
        else:
            print("skip: native vperm run (cpu lacks avx512vbmi/vl/bw)")
        for name, tf, cflags in variants:
            kw = {} if tf is None else {"target_features": tf}
            ll = os.path.join(d, f"k_{name}.ll")
            open(ll, "w").write(compile_src(SRC, **kw))
            exe = os.path.join(d, f"t_{name}")
            r = subprocess.run([clang, *cflags, ll, os.path.join(d, "main.c"), "-o", exe],
                               capture_output=True, text=True)
            if r.returncode:
                check(f"runtime build {name}", False, r.stderr[-800:])
                continue
            r = subprocess.run([exe], capture_output=True, text=True)
            check(f"runtime {name}", r.returncode == 0 and "all match" in r.stdout, r.stdout + r.stderr)


if __name__ == "__main__":
    test_ir()
    test_prefetch_range_counts()
    test_errors()
    test_runtime()
    if FAILED:
        print(f"\n{len(FAILED)} FAILED: {FAILED}")
        sys.exit(1)
    print("\nall passed")
