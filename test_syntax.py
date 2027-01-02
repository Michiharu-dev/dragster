#!/usr/bin/env python3
"""字句と小さな文法のテスト: 16進・2進の整数リテラルと、エラーの行番号。

- 0x1F / 0X1f / 0b101 は10進リテラルと同じ値・同じ扱いになる
  （式・const・型の中の定数式・u64 の全ビット）
- 0xG1 / 0b102 / 0x のような壊れたリテラルは行番号付きエラー
- vec の添字が定数でないとき・範囲外のときは行番号付きエラー
  （以前は変数添字で "line 0" と出ていた）
- 実行時照合（clang があれば）: 16進・2進の値を実行して確かめる

実行: python3 test_syntax.py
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


def expect_error(name, src, want=None, **kw):
    try:
        compile_src(src, **kw)
    except (ValueError, SyntaxError) as e:
        msg = str(e)
        if want and want not in msg:
            check(name + f" (message should mention {want!r})", False, msg)
            return
        check(name, True)
        return
    check(name + " (should error)", False)


# --- 16進・2進リテラル ---
toks = [t.text for t in tokenize("a = 0x1F + 0X1f + 0b101 + 0B11 + 10")
        if t.kind == "num"]
check("hex/binary literals become decimal tokens",
      toks == ["31", "31", "5", "3", "10"], repr(toks))

SAME = {
    "hex": "fn f() -> i32 { return 0xFF }",
    "dec": "fn f() -> i32 { return 255 }",
}
ir_hex = compile_src(SAME["hex"])
ir_dec = compile_src(SAME["dec"])
check("0xFF compiles to the same IR as 255", ir_hex == ir_dec)

ir = compile_src("""
const LANES = 0x10
const MASK = 0b1111
fn g(v: vec<i32, LANES>) -> i32 {
    return hsum(v) & MASK
}
fn h() -> u64 {
    return 0xFFFFFFFFFFFFFFFF
}
""")
check("hex const as vec width", "<16 x i32>" in ir)
check("binary const in expression", "and i32" in ir and ", 15" in ir)
check("u64 all ones from hex", "ret i64 -1" in ir or
      "18446744073709551615" in ir, ir[-400:])

check("hex in range type gives the same IR as decimal",
      compile_src("fn r(x: int<0..0xFF>) -> i32 { return x }")
      == compile_src("fn r(x: int<0..255>) -> i32 { return x }"))

expect_error("bad hex digit", "fn f() -> i32 {\n    return 0xG1\n}",
             "line 2: bad integer literal '0xG1'")
expect_error("bad binary digit", "fn f() -> i32 {\n    return 0b102\n}",
             "line 2: bad integer literal '0b102'")
expect_error("hex prefix only", "fn f() -> i32 {\n\n    return 0x\n}",
             "line 3: bad integer literal '0x'")

# --- vec 添字のエラー行番号 ---
expect_error("variable vec index has a line number",
             "fn f(v: vec<i32,16>, i: i32) -> i32 {\n    return v[i]\n}",
             "line 2: vec index must be a constant in 0..15")
expect_error("variable vec index message is not 'line 0'",
             "fn f(v: vec<i32,16>, i: i32) -> i32 {\n    return v[i]\n}",
             "variable index is not supported")
expect_error("out-of-range vec index",
             "fn f(v: vec<i32,16>) -> i32 {\n\n    return v[16]\n}",
             "line 3: vec index must be a constant in 0..15, got 16")
ir = compile_src("fn f(v: vec<i32,16>) -> i32 { return v[0x3] }")
check("hex constant vec index", "extractelement" in ir and "i32 3" in ir)

# --- ループ変換注釈の個数0 ---
LOOP = """
fn f(p: ptr<f32>, n: i32) -> f32 {
    s: f32 = 0.0
    %s for i in 0..n { s += p[i] }
    return s
}
"""
for ann in ("@unroll(0)", "@simd(0)", "@interleave(0)"):
    expect_error(f"{ann} is an error", LOOP % ann,
                 f"line 4: {ann.split('(')[0]} argument is the count")
expect_error("@unroll(0) on while is an error", """
fn f(n: i32) -> i32 {
    i: i32 = 0
    @unroll(0) while i < n { i += 1 }
    return i
}
""", "line 4: @unroll argument is the count")
for knob in ("unroll", "simd", "interleave"):
    expect_error(f"@tune {knob} candidate 0 is an error",
                 LOOP % f"@tune({knob}=[0,2])",
                 f"line 4: @tune {knob} candidates are counts")
for ann in ("@unroll(1)", "@unroll(full)", "@simd(1)",
            "@interleave(1)", "@tune(unroll=[1,2])"):
    ir = compile_src(LOOP % ann)
    check(f"{ann} still compiles", "define" in ir)

# --- 注釈の重複（@assume 以外は全部エラー）と @hot+@cold 併記 ---
for anns in ("@parallel(host) @parallel(4)",
             "@parallel(4) @parallel(host)",
             "@parallel(2) @parallel(4)",
             "@unroll(2) @unroll(4)",
             "@simd(4) @simd(8)",
             "@interleave(2) @interleave(4)",
             "@tune(unroll=[2]) @tune(simd=[8])",
             "@acc(2) @acc(4)",
             "@multiple(16) @multiple(16)"):
    dup = anns.split("(")[0]
    expect_error(f"duplicate {dup} is an error", LOOP % anns,
                 f"line 4: duplicate {dup} annotation")
expect_error("duplicate @pure is an error",
             "@pure @pure fn f() -> i32 { return 1 }",
             "line 1: duplicate @pure annotation")
expect_error("duplicate @kernel is an error",
             "@kernel @kernel fn f() -> void { }",
             "line 1: duplicate @kernel annotation")
expect_error("duplicate @group is an error",
             "@kernel @group(64) @group(128) fn f() -> void { }",
             "line 1: duplicate @group annotation")
expect_error("duplicate @likely is an error", """
fn f(x: i32) -> i32 {
    @likely @likely if x > 0 { return 1 }
    return 0
}
""", "line 3: duplicate @likely annotation")
for anns in ("@hot @cold", "@cold @hot"):
    expect_error(f"{anns} cannot be combined",
                 f"{anns} fn f() -> i32 {{ return 1 }}",
                 "line 1: @hot and @cold cannot be combined")
# 正常系: @assume は複数可、単独注釈と @tune 1個まとめは通る
ir = compile_src(LOOP % "@assume(n > 0) @assume(n < 1000000) @simd")
check("multiple @assume still compiles", "define" in ir)
ir = compile_src("@pure @hot fn f() -> i32 { return 1 }")
check("single @pure/@hot still compiles", "define" in ir)
ir = compile_src(LOOP % "@tune(unroll=[2], simd=[8])")
check("@tune knobs in one annotation still compiles", "define" in ir)

# --- 実行時照合 ---
RUN_SRC = """
extern fn printf(fmt: ptr<u8>, ...) -> i32
const MASK = 0xFF
fn main() -> i32 {
    a: u64 = 0x1FF
    b: u64 = 0b1010
    c: u64 = 0xFFFFFFFFFFFFFFFF
    e: i32 = 0x7FFFFFFF
    printf("%llu %llu %llx %d %d\\n", a & u64(MASK), b, c, e, MASK)
    return 0
}
"""
CLANG = shutil.which("clang")
if CLANG is None:
    print("skip runtime tests: clang not found")
else:
    with tempfile.TemporaryDirectory() as td:
        ll = os.path.join(td, "lit.ll")
        with open(ll, "w") as f:
            f.write(compile_src(RUN_SRC))
        exe = os.path.join(td, "lit")
        r = subprocess.run([CLANG, "-O2", ll, "-o", exe],
                           capture_output=True, text=True)
        if r.returncode != 0:
            check("runtime build", False, r.stderr[-600:])
        else:
            r = subprocess.run([exe], capture_output=True, text=True)
            want = "255 10 ffffffffffffffff 2147483647 255"
            check("runtime hex/binary values", r.stdout.strip() == want,
                  repr(r.stdout))

if FAILED:
    print(f"\n{len(FAILED)} FAILED: {FAILED}")
    sys.exit(1)
print("\nsyntax tests: all ok")
