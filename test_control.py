#!/usr/bin/env python3
"""制御構文のテスト: while / break / continue と、短絡評価の && / ||。

- while ループ、for / while の中の break・continue（入れ子、外側変数の
  合流、ptr と構造体の変数）
- && と || はスカラーの真偽にだけ使え、右辺は必要なときだけ評価する
- 注釈との組み合わせ: while には @unroll と @assume が付く。@simd の
  ループでは break できない。@parallel の本体では continue はよいが、
  本体直下の break はできない（中の入れ子ループの break はよい）
- エラー: ループの外の break / continue、マスク（vec<i1,N>）への && / ||、
  void 呼び出しを条件に使う形（不正IR・KeyError の回帰）
- while を含む関数には willreturn を付けない（終わらないかもしれない）
- 実行時照合（clang++ があれば）: 通常ビルドと --check ビルドの両方

実行: python3 test_control.py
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
        if want and want not in str(e):
            check(name + f" (message should mention {want!r})", False, str(e))
            return
        print(f"ok (error as expected): {name}: {e}")
        return
    check(name + " (should error)", False)


SRC = """
extern fn probe(x: i32) -> i32

struct P { x: i32, y: i32 }

fn count_bits(x: u64) -> i32 {
    n: i32 = 0
    v = x
    while v != 0 {
        v = v & (v - 1)
        n += 1
    }
    return n
}

fn find_first(a: ptr<i32, noalias, nonnull>, n: int<0..1000000>,
              key: i32) -> i32 {
    r: i32 = -1
    for i in 0..n {
        if a[i] == key {
            r = i
            break
        }
    }
    return r
}

fn sum_skip(a: ptr<i32, noalias, nonnull>, n: int<0..1000000>) -> i32 {
    s: i32 = 0
    for i in 0..n {
        if a[i] < 0 {
            continue
        }
        if a[i] > 1000 && a[i] < 2000 || a[i] == 7 {
            s += 100
            continue
        }
        s += a[i]
    }
    return s
}

fn nested(n: i32) -> i32 {
    c: i32 = 0
    i: i32 = 0
    while i < n {
        j: i32 = 0
        while j < 10 {
            j += 1
            if j == 5 { continue }
            if j == 8 { break }
            c += 1
        }
        i += 1
        if c > 1000 { break }
    }
    return c
}

fn last_neg(a: ptr<i32, noalias, nonnull>, n: int<0..1000000>) -> i32 {
    // ptr 変数を break / continue の両方の道で動かして合流させる
    q = a
    k: i32 = 0
    while k < n {
        if a[k] < 0 {
            q = a + k
            k += 1
            continue
        }
        if a[k] == 99 { break }
        k += 1
    }
    return q[0]
}

fn walk(n: i32) -> i32 {
    // 構造体の変数を break / continue で合流させる
    p = P { x: 0, y: 0 }
    i: i32 = 0
    while true_i(1) != 0 {
        i += 1
        if i > n { break }
        if i % 3 == 0 {
            p = P { x: p.x, y: p.y + 1 }
            continue
        }
        p = P { x: p.x + 1, y: p.y }
    }
    return p.x * 100 + p.y
}

fn true_i(x: i32) -> i32 { return x }

fn first_set(x: u64) -> i32 {
    // 条件が定数の while（抜けるのは break だけ）
    i: i32 = 0
    v = x | (u64(1) << u64(63))
    while 1 {
        if (v & 1) != 0 { break }
        v = v >> 1
        i += 1
    }
    return i
}

fn sc_and(a: i32) -> i32 {
    if a > 0 && probe(a) > 0 { return 1 }
    return 0
}

fn sc_or(a: i32) -> i32 {
    if a > 0 || probe(a) > 0 { return 1 }
    return 0
}

fn logic_value(a: i32, b: i32) -> i32 {
    // && / || を値として使う（三項の条件）
    return (a > 0 && b > 0) || a == b ? 1 : 0
}

fn null_guard(p: ptr<i32, noalias>, n: i32) -> i32 {
    if p != 0 && p[0] > n { return 1 }
    return 0
}

fn unrolled_while(n: i32) -> i32 {
    s: i32 = 0
    i: i32 = 0
    @unroll(4)
    while i < n {
        s += i
        i += 1
    }
    return s
}

fn par_continue(a: ptr<i32, noalias, nonnull, mut>, n: int<0..1024>) -> void {
    @parallel
    for i in 0..n {
        if a[i] < 0 { continue }
        j: i32 = 0
        while j < 100 {
            if j >= a[i] { break }
            j += 1
        }
        a[i] = j * 2
    }
}
"""

HARNESS = r"""
#include <cstdio>
#include <cstdint>
#include <initializer_list>
extern "C" {
int count_bits(uint64_t); int find_first(int*, int, int);
int sum_skip(int*, int); int nested(int); int last_neg(int*, int);
int walk(int); int first_set(uint64_t); int sc_and(int); int sc_or(int); int logic_value(int, int);
int null_guard(int*, int); int unrolled_while(int);
void par_continue(int*, int);
static int calls = 0;
int probe(int x) { calls++; return x; }
}
int main() {
    int bad = 0;
#define EQ(a, b) do { long _a = (a), _b = (b); if (_a != _b) { \
    printf("mismatch %s: %ld != %ld\n", #a, _a, _b); bad++; } } while (0)
    for (uint64_t x : {0ull, 1ull, 0xF0F0ull, ~0ull, 0x8000000000000001ull})
        EQ(count_bits(x), __builtin_popcountll(x));
    int a[] = {5, -3, 1500, 7, 2, 9};
    EQ(find_first(a, 6, 7), 3); EQ(find_first(a, 6, 42), -1);
    EQ(find_first(a, 0, 5), -1);
    EQ(sum_skip(a, 6), 5 + 100 + 100 + 2 + 9);
    EQ(nested(3), 18); EQ(nested(0), 0); EQ(nested(1000), 1002);
    int b[] = {4, -1, 6, -7, 99, -8};
    EQ(last_neg(b, 6), -7); EQ(last_neg(b, 0), 4);
    for (int n : {0, 1, 2, 3, 7, 30}) {
        int x = 0, y = 0;
        for (int i = 1; i <= n; i++) { if (i % 3 == 0) y++; else x++; }
        EQ(walk(n), x * 100 + y);
    }
    for (uint64_t x : {0ull, 1ull, 8ull, 0x100000ull, 0x8000000000000000ull})
        EQ(first_set(x), __builtin_ctzll(x | 0x8000000000000000ull));
    calls = 0; EQ(sc_and(-1), 0); EQ(calls, 0);
    EQ(sc_and(3), 1); EQ(calls, 1);
    calls = 0; EQ(sc_or(3), 1); EQ(calls, 0);
    EQ(sc_or(-2), 0); EQ(calls, 1);
    EQ(logic_value(1, 2), 1); EQ(logic_value(-1, 2), 0);
    EQ(logic_value(-4, -4), 1); EQ(logic_value(1, -2), 0);
    int v = 50;
    EQ(null_guard(nullptr, 1), 0); EQ(null_guard(&v, 10), 1);
    EQ(null_guard(&v, 60), 0);
    for (int n : {0, 1, 5, 101}) EQ(unrolled_while(n), n * (n - 1) / 2);
    int c[300];
    for (int i = 0; i < 300; i++) c[i] = (i % 7 == 0) ? -i : (i * 37) % 150;
    int ref[300];
    for (int i = 0; i < 300; i++) {
        if (c[i] < 0) { ref[i] = c[i]; continue; }
        int j = 0; while (j < 100) { if (j >= c[i]) break; j++; }
        ref[i] = j * 2;
    }
    par_continue(c, 300);
    for (int i = 0; i < 300; i++) EQ(c[i], ref[i]);
    printf("bad=%d\n", bad);
    return bad != 0;
}
"""

# --- IR の形 ---
ir = compile_src(SRC)
check("compiles", "define" in ir)
check("&& / || lower to branches (short-circuit), not bitwise and/or of i1",
      "and i1" not in ir and "or i1" not in ir)


def fn_attrs(ir, name):
    for line in ir.splitlines():
        if line.startswith("define") and f"@{name}(" in line:
            return line
    return ""


check("fn with while has no willreturn",
      "willreturn" not in fn_attrs(ir, "count_bits"))
check("fn with only for keeps willreturn",
      "willreturn" in fn_attrs(ir, "find_first"))
check("while with a computed condition keeps mustprogress",
      "mustprogress" in fn_attrs(ir, "count_bits"))
check("while 1 (constant condition) drops mustprogress",
      "mustprogress" not in fn_attrs(ir, "first_set"))
check("@unroll(4) on while emits unroll.count 4",
      '!"llvm.loop.unroll.count", i32 4' in ir)
ir_c = compile_src(SRC, check=True)
check("compiles with --check", "define" in ir_c)

# --- エラー ---
expect_error("bare return in non-void fn", """
fn f() -> i32 {
    x: i32 = 1
    return }
""", "line 4: return without a value")
expect_error("bare return in ptr fn", """
fn f(p: ptr<f32, noalias>) -> ptr<f32, noalias> {
    return }
""", "return without a value")
expect_error("bare return in vec fn", """
fn f(v: vec<f32, 8>) -> vec<f32, 8> {
    return }
""", "return without a value")
check("bare return in void fn still ok",
      "ret void" in compile_src("fn f() -> void { return }"))
expect_error("break outside a loop", """
fn f(x: i32) -> i32 { if x > 0 { break } return x }
""", "break")
expect_error("continue outside a loop", """
fn f(x: i32) -> i32 { continue
  return x }
""", "continue")
expect_error("break in @simd loop", """
fn f(a: ptr<f32, noalias, nonnull>, n: int<0..1024>) -> f32<fast> {
    s: f32<fast> = 0.0
    @simd
    for i in 0..n {
        if a[i] < 0.0 { break }
        s += a[i]
    }
    return s
}
""", "@simd")
expect_error("break directly in @parallel body", """
fn f(a: ptr<i32, noalias, nonnull, mut>, n: int<0..1024>) -> void {
    @parallel
    for i in 0..n {
        if a[i] < 0 { break }
        a[i] = 1
    }
}
""", "@parallel")
expect_error("&& on masks", """
fn f(p: ptr<i32, noalias, nonnull, align=64>) -> u64 {
    v = vload16(p, 0)
    m = (v > 0) && (v < 9)
    return vmask(m)
}
""", "&&")
expect_error("|| on masks", """
fn f(p: ptr<i32, noalias, nonnull, align=64>) -> u64 {
    v = vload16(p, 0)
    m = (v > 0) || (v < 9)
    return vmask(m)
}
""", "||")
expect_error("@simd on while", """
fn f(n: i32) -> i32 {
    i: i32 = 0
    @simd
    while i < n { i += 1 }
    return i
}
""")
# void 呼び出しを条件にすると icmp ne void None, 0 という不正IRが
# 出ていた（while / && / || / @assume / ! の全経路）。行番号付き
# エラーにする。複合代入の void は KeyError トレースバックだった。
for _name, _src in (
    ("void while condition",
     "fn g() -> void {}\nfn f() -> i32 { while g() { return 1 }\n"
     "  return 0 }"),
    ("void && operand",
     "fn g() -> void {}\nfn f() -> i32 { if g() && 1 { return 1 }\n"
     "  return 0 }"),
    ("void || operand",
     "fn g() -> void {}\nfn f() -> i32 { if 1 || g() { return 1 }\n"
     "  return 0 }"),
    ("void @assume",
     "fn g() -> void {}\nfn f(x: i32) -> i32 { @assume(g())\n"
     "  return x }"),
    ("void ! operand",
     "fn g() -> void {}\nfn f() -> i32 { return !g() ? 1 : 0 }"),
    ("void compound assignment",
     "fn g() -> void {}\nfn f() -> i32 { x: i32 = 0\n"
     "  x += g()\n  return x }"),
):
    expect_error(_name, _src, "void")

# ループ合流（phi）への変換も代入と同じ検査を通る。ループ内で
# 型違いに再宣言したり、型注釈なし変数へ広い型・float を代入
# したりすると env の型が phi の型と食い違うが、以前は合流で
# 黙って trunc / fptosi され、暗黙切り捨て禁止をすり抜けていた
# （直線コード・if では同じ形がエラーになる）。
for _name, _src, _want in (
    ("redecl wider in while",
     "fn f() -> i32 { x: i32 = 1\n"
     "  while x < 2 { x: u64 = 5000000000\n    break }\n"
     "  return x }", "implicit narrowing"),
    ("redecl float in for",
     "fn f() -> i32 { x: i32 = 1\n"
     "  for i in 0..3 { x: f32 = 1.5 }\n"
     "  return x }", "implicit float"),
    ("redecl wider at continue",
     "fn f() -> i32 { x: i32 = 1\n"
     "  while x < 2 { x: u64 = 5000000000\n    continue }\n"
     "  return x }", "implicit narrowing"),
    ("untyped assign wider in while",
     "fn f(y: u64) -> i32 { x = 1\n"
     "  while x < 2 { x = y\n    break }\n"
     "  return x }", "implicit narrowing"),
    ("untyped assign float in for",
     "fn f(y: f32) -> i32 { x = 1\n"
     "  for i in 0..3 { x = y }\n"
     "  return x }", "implicit float"),
    ("redecl signed into unsigned in while",
     "fn f(y: i32) -> u64 { x: u64 = 1\n"
     "  while x < 2 { x: i32 = y\n    break }\n"
     "  return x }", "implicit narrowing"),
):
    expect_error(_name, _src, _want)
# 正常系は従来通り: 同型の再宣言、複合代入（対象型の幅で回る）、
# f32<->f64（暗黙変換として許可されている）。
for _name, _src in (
    ("redecl same type in while",
     "fn f() -> i32 { x: i32 = 1\n"
     "  while x < 2 { x: i32 = 2\n    break }\n"
     "  return x }"),
    ("compound wider in while wraps",
     "fn f(y: u64) -> i32 { x: i32 = 1\n"
     "  while x < 2 { x += y\n    break }\n"
     "  return x }"),
    ("redecl f64 into f32 in while",
     "fn f(y: f64) -> f32 { x: f32 = 1.0\n"
     "  while x < 2.0 { x: f64 = y\n    break }\n"
     "  return x }"),
):
    try:
        compile_src(_src)
        check(_name, True)
    except (ValueError, SyntaxError) as e:
        check(_name, False, str(e))

# --- 実行時照合 ---
CLANG = shutil.which("clang++")
if CLANG is None:
    print("skip runtime tests: clang++ not found")
else:
    with tempfile.TemporaryDirectory() as td:
        cpp = os.path.join(td, "h.cpp")
        with open(cpp, "w") as f:
            f.write(HARNESS)
        for label, kw, opt in [("normal", {}, "-O2"),
                               ("check", {"check": True}, "-O1")]:
            ll = os.path.join(td, f"{label}.ll")
            with open(ll, "w") as f:
                f.write(compile_src(SRC, **kw))
            exe = os.path.join(td, label)
            r = subprocess.run([CLANG, opt, "-pthread", cpp, ll, "-o", exe],
                               capture_output=True, text=True)
            if r.returncode != 0:
                check(f"runtime build {label}", False, r.stderr[-600:])
                continue
            r = subprocess.run([exe], capture_output=True, text=True)
            check(f"runtime control flow {label} matches C++",
                  r.returncode == 0 and "bad=0" in r.stdout, r.stdout[-600:])

if FAILED:
    print(f"\n{len(FAILED)} FAILED: {FAILED}")
    sys.exit(1)
print("\ncontrol tests: all ok")
