#!/usr/bin/env python3
"""Dragster 回帰テスト。

- @parallel 本体から外側変数への書き込み（代入・複合代入・swap・
  型注釈付き宣言・タプル代入）が全てコンパイルエラーになること
- 本体ローカルの宣言・タプル代入は正常にコンパイルできること
- @parallel から呼ばれる関数の static が thread_local になること
- static array バッファ名の decay（ptr 引数・代入・戻り値・vload・
  extern・@parallel 内・構造体/2次元配列、size 前提照合、--check
  境界、全体/行 alias scope、バッファ名への代入・シャドウのエラー）
- ptr 同士の三項演算子・比較（decay・行ポインタ・文字列・null 比較
  p == 0 / !p・p - i、合流 scope の readonly/alias・extent 合併）と
  ptr 要素型不一致の全経路エラー（引数/extern・宣言・代入・戻り値・
  三項/比較・if/ループ合流・swap・構造体フィールド・ptr 要素格納。
  f32<fast>・int<lo..hi>・要素なし ptr=u8 は同要素として通る）
- --check 前提検査モードが違反で abort し、正常系を通すこと
- fork 後も @parallel が動くこと（プール初期化リセット）
- 小さい @parallel ループを間を空けながら100万回呼んでも固まらないこと
  （ロックフリー起床の Dekker型起こし忘れ回帰。fence seq_cst 必須。
  眠り/起床の経路を通すため、短いスピン上限でビルドして回す）
- @parallel プールのスピン上限が時間（readcyclecounter）で数えられること
- i32 の加算は値域が非負と分かる時だけ nuw（負の値で a + 5 == 0 が
  常に偽に畳まれる誤コンパイルの回帰）、乗算は nsw 付き
- @tune つまみ（定数焼き込み・候補外/未宣言/書き込み/候補衝突のエラー）
- tune.py の統計判定（t分位点・対差の採用/棄却/保留・候補除外）
- target-cpu 等の関数属性（指定時のみ付く）
- 整数SIMD（vec<i8/u8/i16/i32>・maddubs/maddwd/vpdpbusd・飽和変換。
  VNNIなし target-features では汎用IRフォールバックに切り替わる）
- tune.py の組探索（paired_knobs）と prefetch「なし」候補0
- @assume/@pure/@cold・未知注釈エラー・狭い型への暗黙切り捨て禁止・
  フォールバック警告・size=式・読み取り同士のnoalias許容
- @likely/@unlikely 分岐重み・@branchless select 化と形のエラー
  （if前の@assume併用・各辺の型変換/暗黙切り捨て禁止・
  --checkの選ばれない側の危険演算検査・int<lo..hi>代入先の
  範囲検査はselect後1回だけ＝clamp形を含む）
- const サイズ決め打ち / ptr size・padded 前提（dereferenceable・
  完全展開メタデータ・--check の詰め物ゼロ/境界検査・形照合エラー）
- bitcast<T>(x) 同ビット幅読み替え（vec幅変換・f32<->i32・
  スカラー<->vec・符号違いは命令なし・幅違いは行番号付きエラー）。
  broadcast はスカラーの vec 代入（全レーン複製）で足りること
- @acc(N) アキュムレータ分割（scalar/vec fma・端数・inclusive・
  オフセット境界・形/併用/範囲型エラー）と @multiple(N) 回数前提
  （assume 化・--check 違反 abort・@acc と組んで端数ループ削除）
- readonly への書き込み / writeonly からの読み取り / readonly を
  mut 引数へ渡す格下げがコンパイルエラーになること。readonly の
  重複属性を出さないこと。fast前提なし float hsum/hmin の警告
- import ".dsrh" ヘッダ（相対解決・入れ子・ダイヤモンド・重複防止・
  循環検出・欠落/拡張子/配置エラー・ヘッダ内エラーのファイル名表示・
  stdlib.dsrh と examples の import 例）
- 単体動作 第1段（extern fn 宣言と可変長 printf・C既定昇格、
  fn main の2形と末尾returnなし=0、文字列リテラルの静的定数・
  共有・readonly・--check 境界、examples/hello.dsr を
  dragster.py -> clang でリンクして実行）
- コンパイラドライバー（-o OUT FILE... で実行ファイルまで。
  hello単体 / lev+bench_fc / g++版、#include <x.dsr> と生成
  ヘッダー、clang無し・18未満エラー、--tune 実測選択とキャッシュ）
- Windows（MSVCターゲット clang）対応（-flto に -fuse-ld=lld
  既定・利用者指定優先、-pthread なし、-o 拡張子なしは .exe、
  .ll の triple は clang の実効 triple で datalayout なし。
  実機ビルド・実行は GitHub Actions windows-latest）
- 構造体（値型。定義・リテラル位置/名前/全0・フィールド読み書き・
  入れ子・array/ptr要素・引数/戻り値の値コピー・importヘッダ定義・
  readonlyフィールド迂回禁止・循環/arrayフィールド/境界等のエラー、
  examples/struct.dsr 単体実行）
- 対象LLVM版 --llvm-version（既定は clang --version から判定。
  captures(none) は21以降・20以下は nocapture、range 属性は
  19以降・18は llvm.assume 代替、17以下はエラー。
  clang-18 があれば hello/lev を実機で通し、無ければ
  18互換IRの構文照合）

実行: python3 test_dragster.py
clang++ が見つかれば実行時テストも回す（なければコンパイル検査のみ）。
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dragster import (Codegen, Parser, _driver_is_windows,  # noqa: E402
                      _driver_link_flags, _driver_output_path,
                      _extra_target_arg, _parse_driver_args,
                      collect_tunes, detect_target_triple,
                      dsr_header_text, load_program,
                      parse_clang_version, tokenize)
from tune import (alpha_per_look, filter_knobs, make_combos,  # noqa: E402
                  paired_decision, t_quantile)


def compile_src(src, check=False, **kw):
    fns = Parser(tokenize(src)).parse_program()
    return Codegen(fns, check=check, **kw).generate()


FAILED = []


def expect_error(name, src, **kw):
    try:
        compile_src(src, **kw)
    except (ValueError, SyntaxError) as e:
        print(f"ok (error as expected): {name}: {e}")
        return
    FAILED.append(name)
    print(f"FAIL (compiled but should error): {name}")


def expect_ok(name, src, check=False, **kw):
    try:
        ir = compile_src(src, check=check, **kw)
    except Exception as e:  # noqa: BLE001
        FAILED.append(name)
        print(f"FAIL (error but should compile): {name}: {e}")
        return ""
    print(f"ok: {name}")
    return ir


HEADER = """
fn f(a: ptr<f32, noalias, nonnull, align=64, mut>,
     n: int<0..1024>) -> f32<fast> {
    sum: f32<fast> = 0.0
    s: u64 = 0
    c: u64 = 0
    @parallel
    for i in 0..n {
        BODY
    }
    return sum
}
"""

# --- 外側変数への書き込みは全てエラー ---
expect_error("decl writes captured sum",
             HEADER.replace("BODY", "sum: f32<fast> = sum + a[i]"))
expect_error("decl shadows captured sum (no read)",
             HEADER.replace("BODY", "sum: f32<fast> = a[i]"))
expect_error("tuple_assign writes captured s/c",
             HEADER.replace("BODY", "(s, c) = addcarry(s, u64(i), c)"))
expect_error("tuple_assign one captured one new",
             HEADER.replace("BODY", "(s, d) = addcarry(s, u64(i), c)"))
expect_error("assign writes captured sum",
             HEADER.replace("BODY", "sum = sum + a[i]"))
expect_error("compound writes captured sum",
             HEADER.replace("BODY", "sum += a[i]"))
expect_error("swap writes captured s/c",
             HEADER.replace("BODY", "swap(s, c)"))
expect_error("decl writes captured in nested for",
             HEADER.replace("BODY",
                            "for j in 0..4 { sum: f32<fast> = a[i] }"))
expect_error("tuple writes captured in if branch",
             HEADER.replace("BODY",
                            "if i > 0 { (s, c) = addcarry(s, u64(i), c) }"))
expect_error("unknown variable read",
             HEADER.replace("BODY", "a[i] = missing + a[i]"))

# --- 本体ローカルは正常系 ---
expect_ok("local decl + compound", HEADER.replace("BODY", """
        local_sum: f32<fast> = 0.0
        local_sum += a[i]
        a[i] = local_sum
"""))
expect_ok("local tuple_assign", HEADER.replace("BODY", """
        (ls, lc) = addcarry(u64(i), u64(i), u64(0))
        a[i] = f32(ls + lc)
"""))
expect_ok("local redecl in nested loop", HEADER.replace("BODY", """
        acc: f32<fast> = 0.0
        for j in 0..4 {
            acc: f32<fast> = acc + a[i]
        }
        a[i] = acc
"""))
expect_ok("implicit local assign", HEADER.replace("BODY", """
        tmp = a[i] * 2.0
        a[i] = tmp
"""))

# --- static の thread_local 化 ---
STATIC_SRC = """
fn bump(x: f32<fast>) -> f32<fast> {
    static scratch: array<f32, 4>
    scratch[0] = x
    return scratch[0] + 1.0
}
fn apply_par(a: ptr<f32, noalias, nonnull, align=64, mut>,
             n: int<0..65536>) -> void {
    @parallel
    for i in 0..n {
        a[i] = bump(a[i])
    }
}
fn seq_static(x: f32<fast>) -> f32<fast> {
    static buf: array<f32, 4>
    buf[0] = x
    return buf[0]
}
"""
ir = expect_ok("static thread_local source", STATIC_SRC)
if "internal thread_local global" in ir and "@bump.scratch" in ir:
    print("ok: bump.scratch is thread_local")
else:
    FAILED.append("thread_local")
    print("FAIL: bump.scratch is not thread_local")
if "@seq_static.buf = internal global" in ir:
    print("ok: seq_static.buf stays shared global")
else:
    FAILED.append("shared static")
    print("FAIL: seq_static.buf should stay shared global")

# --- static array バッファ名の decay（ptr 引数へそのまま渡せる） ---
_DECAY_SRC = """
struct Point { x: i32, y: i32 }
extern fn ext_sum(p: ptr<f32>, n: i32) -> f32
fn fill(p: ptr<f32, mut, size=4>, n: i32) -> void {
    for i in 0..n { p[i] = 1.0 }
}
fn fill_pt(p: ptr<Point, mut>) -> void { p[1].x = 10 }
fn fill_row(p: ptr<i32, mut, size=4>) -> void { p[3] = 7 }
fn decay() -> f32 {
    static buf: array<f32, 4>
    static pts: array<Point, 4>
    static grid: array<array<i32, 4>, 2>
    fill(buf, 4)                    // mut 引数へ
    q: ptr<f32, mut> = buf         // ptr 変数へ
    p = buf                         // 型注釈なし代入
    p[0] = 2.0
    fill_pt(pts)                    // 構造体配列
    fill_row(grid)                  // 2次元は葉要素へのフラット ptr
    fill_row(grid[1])               // 行ポインタ（従来形）
    s: f32 = ext_sum(buf, 4)        // extern 境界
    return buf[0] + q[1] + f32(pts[1].x + grid[0][3] + grid[1][3]) + s
}
fn decay_ptr() -> ptr<f32, mut> {
    static buf: array<f32, 4>
    return buf                      // 戻り値
}
fn decay_vload() -> f32<fast> {
    static buf: array<f32<fast>, 64>
    buf[0] = 3.0
    return hsum(vload(buf, 0))      // vload 第1引数
}
fn decay_parallel() -> f32 {
    static buf: array<f32, 64>
    @parallel
    for i in 0..64 { fill(buf, 4) }
    return buf[0]
}
"""
_ir = expect_ok("static array decays to ptr argument", _DECAY_SRC)
if "call void @fill(ptr @decay.buf" in _ir:
    print("ok: decay passes the global address directly (no gep)")
else:
    FAILED.append("decay IR shape")
    print("FAIL decay IR shape: no direct @decay.buf call")
expect_ok("static array decay check mode", _DECAY_SRC, check=True)
# 形前提: 実長より大きい size 要求は全体・行ともコンパイルエラー
expect_error("static decay size premise too big",
             "fn f(p: ptr<f32, mut, size=8>) -> void { p[7] = 1.0 }\n"
             "fn u() -> f32 { static b: array<f32, 4>\n"
             "    f(b)\n    return b[0] }\n")
expect_error("static row size premise too big",
             "fn f(p: ptr<i32, mut, size=8>) -> void { p[7] = 1 }\n"
             "fn u() -> i32 { static b: array<array<i32, 4>, 2>\n"
             "    f(b[1])\n    return b[1][0] }\n")
# --check: decay 経由の添字も実長で境界検査される
_ir = expect_ok("static decay index checked",
                "fn u(i: int<0..16>) -> f32 {\n"
                "    static b: array<f32, 4>\n"
                "    p = b\n"
                "    return p[i]\n}\n", check=True)
if "ptr index (size=4, padded=0)" in _ir:
    print("ok: decay extent feeds --check bounds")
else:
    FAILED.append("decay check extent")
    print("FAIL decay check extent: no bounds check in IR")
# 全体 scope と行 scope は重なるので互いに noalias にしない
_ir = expect_ok("static whole/row alias scopes",
                "fn u() -> i32 {\n"
                "    static b: array<array<i32, 4>, 2>\n"
                "    p = b\n"
                "    p[0] = 7\n"
                "    b[0][1] = p[4]\n"
                "    return b[1][0] + p[0]\n}\n")
_scope_ids = dict(re.findall(
    r'!(\d+) = distinct !\{!\d+, !\d+, !"u:(b(?:\[\d+\])?)"\}', _ir))
_scope_ids = {v: k for k, v in _scope_ids.items()}
_noalias_of = {}
for _m in re.finditer(
        r"!alias\.scope !(\d+), !noalias !(\d+)", _ir):
    _noalias_of.setdefault(_m.group(1), _m.group(2))
_lists = dict(re.findall(r"!(\d+) = !\{([^}]*)\}", _ir))
def _noalias_names(scope_name):
    sid = _scope_ids.get(scope_name)
    for list_id, members in _lists.items():
        if members.strip() == f"!{sid}":
            na = _noalias_of.get(list_id)
            return {n for n, i in _scope_ids.items()
                    if f"!{i}" in _lists.get(na, "")}
    return set()
if "b[0]" not in _noalias_names("b") \
        and "b" not in _noalias_names("b[0]") \
        and "b[1]" in _noalias_names("b[0]"):
    print("ok: whole/row scopes alias, sibling rows noalias")
else:
    FAILED.append("whole/row alias scope")
    print(f"FAIL whole/row alias scope: {_scope_ids} {_lists}")
# バッファ名への代入・シャドウはエラー（buf[i] と buf の食い違い防止）
for _name, _src in [
    ("assign to static buffer",
     "fn u() -> f32 { static b: array<f32, 4>\n"
     "    b = b\n    return b[0] }\n"),
    ("decl shadows static buffer",
     "fn u() -> f32 { static b: array<f32, 4>\n"
     "    b: f32 = 1.0\n    return b }\n"),
    ("compound on static buffer",
     "fn u() -> f32 { static b: array<f32, 4>\n"
     "    b += 1\n    return b[0] }\n"),
    ("swap static buffer",
     "fn u() -> f32 { static b: array<f32, 4>\n"
     "    p = b\n    swap(b, p)\n    return b[0] }\n"),
    ("branchless assign to static buffer",
     "fn u(c: i32) -> f32 { static b: array<f32, 4>\n"
     "    @branchless\n"
     "    if c > 0 { b = b } else { b = b }\n"
     "    return b[0] }\n"),
    ("param shadows static buffer",
     "fn u(b: f32) -> f32 { static b: array<f32, 4>\n"
     "    return b }\n"),
    ("loop var shadows static buffer",
     "fn u() -> f32 { static b: array<f32, 4>\n"
     "    s: f32 = 0.0\n"
     "    for b in 0..4 { s += 1.0 }\n"
     "    return s + b[0] }\n"),
    ("soa static has no decay value",
     "struct P { x: f32 }\n"
     "fn f(p: ptr<f32, mut>) -> void {}\n"
     "fn u() -> f32 { static b: soa<P, 4>\n"
     "    f(b)\n    return b[0].x }\n"),
    ("scalar static has no decay value",
     "fn u() -> i32 { static x: i32\n    return x }\n"),
    ("duplicate static buffer",
     "fn u() -> f32 { static b: array<f32, 4>\n"
     "    static b: array<f32, 4>\n    return b[0] }\n"),
]:
    expect_error(_name, _src)

# --- ptr 同士の三項演算子・比較と要素型不一致 ---
# 三項/比較は decay 以前から KeyError: 'ptr_float' で落ちていた。
# 要素型不一致は decay・行・ptr 引数/変数/戻り値の全経路で素通り
# していた。どちらも「同じ要素型なら自然に動き、違えば案内付き
# コンパイルエラー」に寄せる。
_PTR_SRC = """
struct Holder { p: ptr<f32, mut> }
extern fn ext_log(fmt: ptr<u8>, ...) -> i32
fn pick(c: i32, a: ptr<f32, mut>, b: ptr<f32, mut>) -> f32 {
    p = c > 0 ? a : b
    p[0] = 1.0
    q: ptr<f32, mut> = a < b ? a : b
    r = p - 1
    if a == b { return q[0] }
    if a != b { if a <= b { return r[1] } }
    if a > b { return q[0] }
    if a >= b { return q[0] }
    return p[0]
}
fn ptr_forms(c: i32, argv: ptr<ptr<u8>>) -> f32 {
    static buf: array<f32, 4>
    static other: array<f32, 8>
    static grid: array<array<i32, 4>, 2>
    p = c > 0 ? buf : other          // decay 同士
    row = c > 0 ? grid[0] : grid[1]  // 行ポインタ同士
    flat = c > 0 ? grid[0] : grid    // 行と全体 decay（同じ葉要素）
    s = c > 0 ? "hi" : "yo"          // 文字列（readonly のまま）
    arg = c > 0 ? argv[0] : argv[1]  // 入れ子 ptr の要素
    h: Holder = Holder{c > 0 ? buf : other}
    @assume(p != 0)
    if p == 0 { return 0.0 }
    if !p { return 0.0 }
    if p { p[1] = 2.0 }
    n: i32 = ext_log(s, p, row, arg)
    return p[0] + f32(row[0] + flat[0] + n) + h.p[1]
        + hsum(vload(c > 0 ? buf : other, 0))
}
fn ptr_compat(c: i32, a: ptr<f32<fast>, mut>, b: ptr<f32, mut>,
              x: ptr<int<0..9>, mut>, y: ptr<i32, mut>,
              raw: ptr<mut>, bytes: ptr<u8, mut>) -> f32 {
    // fast 前提・範囲型・要素なし ptr（= u8）は要素型の違いではない
    p = c > 0 ? a : b
    q = c > 0 ? x : y
    r = c > 0 ? raw : bytes
    return p[0] + f32(q[0]) + f32(r[0])
}
fn ptr_merge(c: i32, a: ptr<f32, mut>, b: ptr<f32, mut>) -> f32 {
    p = a
    if c > 0 { p = a } else { p = b }
    for i in 0..4 { p = p + 1 }
    swap(a, b)
    return p[0] + a[0]
}
"""
_ir = expect_ok("ptr ternary and comparison", _PTR_SRC)
if "select i1" in _ir and ", ptr %" in _ir \
        and "icmp ult ptr" in _ir and "icmp eq ptr" in _ir \
        and ", null" in _ir:
    print("ok: ptr select / icmp / null compare IR")
else:
    FAILED.append("ptr ternary IR shape")
    print("FAIL ptr ternary IR shape")
expect_ok("ptr ternary and comparison check mode", _PTR_SRC,
          check=True)
# 合流 extent: 両側で成り立つ分だけ残る（size 前提・--check 境界）
expect_ok("ptr ternary extent satisfies size premise",
          "fn f(p: ptr<f32, mut, size=4>) -> void { p[3] = 1.0 }\n"
          "fn u(c: i32) -> f32 { static a: array<f32, 4>\n"
          "    static b: array<f32, 8>\n"
          "    p = c > 0 ? a : b\n    f(p)\n    return p[0] }\n")
expect_error("ptr ternary extent too small for size premise",
             "fn f(p: ptr<f32, mut, size=4>) -> void { p[3] = 1.0 }\n"
             "fn u(c: i32) -> f32 { static a: array<f32, 4>\n"
             "    static b: array<f32, 2>\n"
             "    p = c > 0 ? a : b\n    f(p)\n    return p[0] }\n")
_ir = expect_ok("ptr ternary extent feeds --check bounds",
                "fn u(c: i32, i: int<0..16>) -> f32 {\n"
                "    static a: array<f32, 4>\n"
                "    static b: array<f32, 8>\n"
                "    p = c > 0 ? a : b\n"
                "    return p[i] }\n", check=True)
if "ptr index (size=4, padded=0)" in _ir:
    print("ok: ternary extent is the smaller side in --check")
else:
    FAILED.append("ptr ternary check extent")
    print("FAIL ptr ternary check extent")
# 合流 scope: 元バッファと noalias にはしない
_ir = expect_ok("ptr ternary alias scope",
                "fn u(c: i32) -> f32 {\n"
                "    static a: array<f32, 4>\n"
                "    static b: array<f32, 4>\n"
                "    p = c > 0 ? a : b\n"
                "    p[0] = 1.0\n"
                "    return a[0] + b[0] + p[0] }\n")
_scope_ids = {v: k for k, v in re.findall(
    r'!(\d+) = distinct !\{!\d+, !\d+, !"((?:u:[ab]|merged:[^"]+))"\}',
    _ir)}
_lists = dict(re.findall(r"!(\d+) = !\{([^}]*)\}", _ir))
_merged = [n for n in _scope_ids if n.startswith("merged:")]
_noalias_names = set()
for _m in re.finditer(r"!alias\.scope !(\d+), !noalias !(\d+)", _ir):
    if _lists.get(_m.group(1), "").strip() == \
            f"!{_scope_ids.get(_merged[0])}" if _merged else False:
        _noalias_names = {n for n, i in _scope_ids.items()
                          if f"!{i}" in _lists.get(_m.group(2), "")}
if _merged and "u:a" not in _noalias_names \
        and "u:b" not in _noalias_names:
    print("ok: ternary ptr aliases both source buffers")
else:
    FAILED.append("ptr ternary alias scope")
    print(f"FAIL ptr ternary alias scope: {_scope_ids} {_lists}")
# 要素型不一致は全経路でエラー（素通り・内部エラーの両方を潰す）
for _name, _src in [
    ("ptr elem mismatch decay arg",
     "fn f(p: ptr<i32, mut>) -> void { p[0] = 1 }\n"
     "fn u() -> f32 { static b: array<f32, 4>\n"
     "    f(b)\n    return b[0] }\n"),
    ("ptr elem mismatch row arg",
     "fn f(p: ptr<f32, mut>) -> void { p[0] = 1.0 }\n"
     "fn u() -> i32 { static g: array<array<i32, 4>, 2>\n"
     "    f(g[1])\n    return g[0][0] }\n"),
    ("ptr elem mismatch ptr arg",
     "fn f(p: ptr<i32, mut>) -> void { p[0] = 1 }\n"
     "fn u(a: ptr<f32, mut>) -> void { f(a) }\n"),
    ("ptr elem mismatch extern arg",
     "extern fn ext(p: ptr<i32, mut>) -> void\n"
     "fn u() -> f32 { static b: array<f32, 4>\n"
     "    ext(b)\n    return b[0] }\n"),
    ("ptr elem mismatch decl",
     "fn u(a: ptr<f32, mut>) -> i32 {"
     " q: ptr<i32, mut> = a\n    return q[0] }\n"),
    ("ptr elem mismatch typed assign",
     "fn u(a: ptr<f32, mut>, b: ptr<i32, mut>) -> i32 {"
     " b = a\n    return b[0] }\n"),
    ("ptr elem mismatch untyped assign",
     "fn u(a: ptr<f32, mut>, b: ptr<i32, mut>) -> f32 {"
     " p = a\n    p = b\n    return p[0] }\n"),
    ("ptr elem mismatch return",
     "fn u(a: ptr<f32, mut>) -> ptr<i32, mut> { return a }\n"),
    ("ptr elem mismatch decay return",
     "fn u() -> ptr<i32, mut> { static b: array<f32, 4>\n"
     "    return b }\n"),
    ("ptr elem mismatch ternary",
     "fn u(c: i32, a: ptr<f32, mut>, b: ptr<i32, mut>) -> f32 {"
     " p = c > 0 ? a : b\n    return p[0] }\n"),
    ("ptr elem mismatch comparison",
     "fn u(a: ptr<f32>, b: ptr<i32>) -> i32 {"
     " return a == b ? 1 : 0 }\n"),
    ("ptr elem mismatch if decl branches",
     "fn u(c: i32, a: ptr<f32, mut>, b: ptr<i32, mut>) -> f32 {\n"
     "    if c > 0 { p: ptr<f32, mut> = a }"
     " else { p: ptr<i32, mut> = b }\n"
     "    return p[0] }\n"),
    ("ptr elem mismatch loop assign",
     "fn u(a: ptr<f32, mut>, b: ptr<i32, mut>) -> f32 {"
     " p = a\n    for i in 0..4 { p = b }\n    return p[0] }\n"),
    ("ptr elem mismatch swap",
     "fn u(a: ptr<f32, mut>, b: ptr<i32, mut>) -> f32 {"
     " swap(a, b)\n    return a[0] }\n"),
    ("ptr elem mismatch struct literal",
     "struct S { p: ptr<i32, mut> }\n"
     "fn u(a: ptr<f32, mut>) -> i32 { s: S = S{a}\n"
     "    return s.p[0] }\n"),
    ("ptr elem mismatch struct field assign",
     "struct S { p: ptr<i32, mut> }\n"
     "fn u(a: ptr<f32, mut>, b: ptr<i32, mut>) -> i32 {"
     " s: S = S{b}\n    s.p = a\n    return s.p[0] }\n"),
    ("ptr elem mismatch ptr element store",
     "fn u(pp: ptr<ptr<i32, mut>, mut>, a: ptr<f32, mut>) -> i32 {"
     " pp[0] = a\n    return pp[0][0] }\n"),
    ("ptr elem mismatch string decl",
     "fn u() -> i32 { q: ptr<i32> = \"hi\"\n    return q[0] }\n"),
    ("ptr elem mismatch nested",
     "fn f(p: ptr<ptr<i32, mut>, mut>) -> void {}\n"
     "fn u(a: ptr<ptr<f32, mut>, mut>) -> void { f(a) }\n"),
    ("ptr elem mismatch struct types",
     "struct P { x: i32 }\nstruct Q { x: i32 }\n"
     "fn f(p: ptr<P, mut>) -> void {}\n"
     "fn u(a: ptr<Q, mut>) -> void { f(a) }\n"),
    ("ptr elem mismatch sign",
     "fn f(p: ptr<i8, mut>) -> void { p[0] = 1 }\n"
     "fn u(a: ptr<u8, mut>) -> void { f(a) }\n"),
    ("ptr elem mismatch bare ptr is u8",
     "fn f(p: ptr<mut>) -> void { p[0] = 1 }\n"
     "fn u(a: ptr<i8, mut>) -> void { f(a) }\n"),
    ("ptr ternary with integer",
     "fn u(c: i32, a: ptr<f32>) -> f32 {"
     " p = c > 0 ? a : 0\n    return p[0] }\n"),
    ("ptr comparison with nonzero integer",
     "fn u(a: ptr<f32>) -> i32 { return a == 1 ? 1 : 0 }\n"),
    ("ptr plus ptr",
     "fn u(a: ptr<f32>, b: ptr<f32>) -> f32 {"
     " p = a + b\n    return p[0] }\n"),
    ("ptr minus ptr",
     "fn u(a: ptr<f32>, b: ptr<f32>) -> i32 { return a - b }\n"),
    ("min on ptrs",
     "fn u(a: ptr<f32>, b: ptr<f32>) -> f32 {"
     " p = min(a, b)\n    return p[0] }\n"),
    ("ptr assigned to float decl",
     "fn u(a: ptr<f32>) -> f32 { x: f32 = a\n    return x }\n"),
    ("integer assigned to ptr decl",
     "fn u() -> f32 { q: ptr<f32, mut> = 0\n    return q[0] }\n"),
    ("vec condition with ptr branches",
     "fn u(v: vec<f32, 16>, a: ptr<f32>, b: ptr<f32>) -> f32 {"
     " p = (v > 0.0) ? a : b\n    return p[0] }\n"),
    ("readonly ternary write",
     "fn u(c: i32) -> u8 { p = c > 0 ? \"hi\" : \"yo\"\n"
     "    p[0] = 65\n    return p[0] }\n"),
    ("readonly ternary to mut arg",
     "fn f(p: ptr<u8, mut>) -> void { p[0] = 65 }\n"
     "fn u(c: i32) -> void { f(c > 0 ? \"hi\" : \"yo\") }\n"),
    ("ptr of array element",
     "fn u(a: ptr<array<f32, 4>, mut>) -> f32 {"
     " return a[0][0] }\n"),
    ("array value decl",
     "fn u() -> f32 { x: array<f32, 4> = 1.0\n    return x }\n"),
]:
    expect_error(_name, _src)

# --- @tune つまみと target 属性 ---
TUNE_SRC = """
@tune(block=[64, 128], prefetch=[1024, 4096])
@hot
fn kern(a: ptr<f32, noalias, nonnull, align=64, mut>,
        n: int<0..65536>) -> f32<fast> {
    sum: f32<fast> = 0.0
    @tune(unroll=[2, 4])
    for i in 0..n / tune_block {
        prefetch(a, i * tune_block + tune_prefetch)
        sum += a[i * tune_block]
    }
    return sum
}
"""
knobs = collect_tunes(Parser(tokenize(TUNE_SRC)).parse_program())
if knobs == {"block": [64, 128], "prefetch": [1024, 4096],
             "unroll": [2, 4]}:
    print("ok: collect_tunes")
else:
    FAILED.append("collect_tunes")
    print(f"FAIL collect_tunes: {knobs}")
ir = expect_ok("tune default (first candidate)", TUNE_SRC)
if "llvm.loop.unroll.count\", i32 2" in ir and "target-cpu" not in ir:
    print("ok: tune default baked, no target attrs by default")
else:
    FAILED.append("tune default")
    print("FAIL tune default / target attrs")
ir = expect_ok("tune selected + target attrs", TUNE_SRC,
               tune_values={"block": 128, "unroll": 4},
               target_cpu="znver5", target_features="+avx512f,+avx512bw",
               prefer_vector_width=512)
if ('"target-cpu"="znver5"' in ir
        and '"target-features"="+avx512f,+avx512bw"' in ir
        and '"prefer-vector-width"="512"' in ir
        and "llvm.loop.unroll.count\", i32 4" in ir):
    print("ok: tune selection + target attrs in IR")
else:
    FAILED.append("tune selected")
    print("FAIL tune selection / target attrs")
expect_error("tune value not in candidates", TUNE_SRC,
             tune_values={"block": 999})
expect_error("tune unknown knob", TUNE_SRC, tune_values={"nope": 1})
expect_error("write to tune constant", TUNE_SRC.replace(
    "sum += a[i * tune_block]", "tune_block = 1"))
expect_error("conflicting tune candidates", TUNE_SRC + """
@tune(block=[32, 64])
fn other(x: f32<fast>) -> f32<fast> { return x }
""")
expect_error("bad target-cpu", TUNE_SRC, target_cpu='x" evil')
expect_error("bad prefer-vector-width", TUNE_SRC, prefer_vector_width=100)

# --- tune.py 統計判定 ---
for p, df, want in [(0.975, 4, 2.776), (0.975, 9, 2.262),
                    (0.995, 10, 3.169), (0.975, 30, 2.042)]:
    got = t_quantile(p, df)
    if abs(got - want) < 0.002:
        print(f"ok: t_quantile({p},{df})={got:.3f}")
    else:
        FAILED.append(f"t_quantile {p} {df}")
        print(f"FAIL t_quantile({p},{df})={got} want {want}")
# 明らかに速い（平均5%改善・ばらつき小）-> 採用
d = paired_decision([-0.52, -0.48, -0.51, -0.49, -0.50, -0.53], 10.0)
print(f"paired adopt case: {d}")
if d["decision"] != "adopt":
    FAILED.append("paired adopt")
# ばらつきが大きく差が0をまたぐ -> 保留（採用しない）
d = paired_decision([0.4, -0.4, 0.3, -0.3, 0.2, -0.2], 10.0)
print(f"paired noisy case: {d}")
if d["decision"] == "adopt":
    FAILED.append("paired noisy must not adopt")
# 有意だが改善率が最小効果未満 -> 棄却
d = paired_decision([-0.05] * 6, 10.0)
print(f"paired tiny effect case: {d}")
if d["decision"] != "reject":
    FAILED.append("paired tiny effect")
# 遅い候補 -> 棄却
d = paired_decision([0.5, 0.4, 0.6, 0.5, 0.45, 0.55], 10.0)

# alpha spending: 判定回数で割る（looks=10で alpha/10）
assert abs(alpha_per_look(0.05, 6, 15) - 0.005) < 1e-12
assert alpha_per_look(0.05, 6, 6) == 0.05
# 補正後は同じ差でも採用されにくくなる（境界ケース）
border = [-0.30, -0.05, -0.28, -0.02, -0.25, -0.08]
d_loose = paired_decision(border, 10.0, alpha=0.05)
d_strict = paired_decision(border, 10.0, alpha=alpha_per_look(0.05, 6, 15))
assert d_strict["ci"][1] > d_loose["ci"][1]  # 区間が広がる
print("alpha spending ok")
if d["decision"] != "reject":
    FAILED.append("paired slower")
else:
    print("ok: paired slower rejected")
# 意味のない候補の除外
knobs, excluded = filter_knobs(
    {"prefetch": [1024, 256, 4096]},
    {"knob_limits": {"prefetch": {"max": 1024, "reason": "test"}}})
if knobs == {"prefetch": [1024, 256]} and len(excluded) == 1 \
        and excluded[0]["value"] == 4096:
    print("ok: filter_knobs excludes meaningless candidate")
else:
    FAILED.append("filter_knobs")
    print(f"FAIL filter_knobs: {knobs} {excluded}")

# --- 実行時テスト（clang++ があれば） ---
CLANG = shutil.which("clang++") or "/usr/lib/llvm-23/bin/clang++"
if not os.path.exists(CLANG):
    print("skip runtime tests: clang++ not found")
else:
    harness = r"""
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <unistd.h>
#include <sched.h>
#include <sys/wait.h>
extern "C" {
void apply_par(float* a, int n);
float checked(const float* a, int n);
void fill_par(float* a, int n);
}
static float buf[65536] __attribute__((aligned(64)));
int main(int argc, char** argv) {
    const char* mode = argc > 1 ? argv[1] : "all";
    if (std::strcmp(mode, "bad") == 0) {           // bad range: --check で abort するはず
        printf("%f\n", checked(buf, 2000));
        return 0;
    }
    if (std::strcmp(mode, "stress") == 0) {
        // 小さい並列ループを間を空けながら繰り返す。ワーカが
        // cond_wait に落ちた直後に次のジョブが来る状況を量産し、
        // 起こし忘れ（Dekker型）で固まらないことを確かめる。
        // 回数は環境変数 DRAGSTER_STRESS_ITERS で調整可（既定100万）。
        const char* e = std::getenv("DRAGSTER_STRESS_ITERS");
        long iters = e ? std::atol(e) : 1000000L;
        for (long it = 0; it < iters; it++) {
            int n = 1 + (int)(it % 64);
            fill_par(buf, n);
            if (buf[n - 1] != 2.0f) {
                printf("FAIL stress it=%ld n=%d got=%f\n", it, n, buf[n - 1]);
                return 1;
            }
            if (it % 997 == 996) usleep(300);       // ワーカを寝かせる
            else if (it % 7 == 6) sched_yield();    // 順序を乱す
        }
        printf("ok: parallel stress x%ld\n", iters);
        return 0;
    }
    if (std::strcmp(mode, "align") == 0) {           // misaligned: --check で abort するはず
        printf("%f\n", checked(buf + 1, 10));
        return 0;
    }
    for (int i = 0; i < 65536; i++) buf[i] = (float)i;
    for (int rep = 0; rep < 50; rep++) {
        for (int i = 0; i < 65536; i++) buf[i] = (float)i;
        apply_par(buf, 65536);
        for (int i = 0; i < 65536; i++)
            if (buf[i] != (float)i + 1.0f) {
                printf("FAIL static isolation i=%d got=%f\n", i, buf[i]);
                return 1;
            }
    }
    printf("ok: static isolation x50\n");
    if (std::fabs(checked(buf, 100) - 100.0f) > 1e-3) {
        printf("FAIL checked good path\n");
        return 1;
    }
    printf("ok: checked good path\n");
    // fork 後も並列が動くこと
    fill_par(buf, 65536);
    pid_t pid = fork();
    if (pid == 0) {
        fill_par(buf, 65536);
        for (int i = 0; i < 65536; i++)
            if (buf[i] != 2.0f) _exit(2);
        _exit(0);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        printf("FAIL fork child status=%d\n", status);
        return 1;
    }
    printf("ok: fork child parallel\n");
    return 0;
}
"""
    src = STATIC_SRC + """
fn checked(a: ptr<f32, noalias, nonnull, align=64>,
           n: int<0..1024>) -> f32<fast> {
    return f32(n)
}
fn fill_par(a: ptr<f32, noalias, nonnull, align=64, mut>,
            n: int<0..65536>) -> void {
    @parallel
    for i in 0..n {
        a[i] = 2.0
    }
}
"""
    with tempfile.TemporaryDirectory() as td:
        with open(os.path.join(td, "harness.cpp"), "w") as f:
            f.write(harness)
        for check in (False, True):
            ir_path = os.path.join(td, f"test{'.check' if check else ''}.ll")
            with open(ir_path, "w") as f:
                f.write(compile_src(src, check=check))
            exe = os.path.join(td, f"test{'.check' if check else ''}")
            r = subprocess.run(
                [CLANG, "-O2", "-march=native",
                 os.path.join(td, "harness.cpp"), ir_path, "-o", exe],
                capture_output=True, text=True)
            if r.returncode != 0:
                FAILED.append(f"runtime build check={check}")
                print(f"FAIL build check={check}:\n{r.stderr}")
                continue
            env = dict(os.environ, DRAGSTER_THREADS="4")
            r = subprocess.run([exe], capture_output=True, text=True,
                               env=env, timeout=60)
            print(r.stdout, end="")
            if r.returncode != 0:
                FAILED.append(f"runtime check={check}")
                print(f"FAIL runtime check={check} rc={r.returncode} {r.stderr}")
            if not check and r.returncode == 0:
                # 起こし忘れ回帰は「ワーカが眠りに落ちる瞬間にジョブが
                # 来る」状況が要る。本番のスピン上限（約1〜2ms）だと
                # usleep(300) では眠らないので、短いスピン上限で別に
                # ビルドして眠り/起床の経路を毎回通す。
                saved_spin = Codegen.POOL_SPIN_CYCLES
                Codegen.POOL_SPIN_CYCLES = 1 << 14
                try:
                    short_ir = compile_src(src)
                finally:
                    Codegen.POOL_SPIN_CYCLES = saved_spin
                short_ll = os.path.join(td, "test.shortspin.ll")
                with open(short_ll, "w") as f:
                    f.write(short_ir)
                exe = os.path.join(td, "test.shortspin")
                rb = subprocess.run(
                    [CLANG, "-O2", "-march=native",
                     os.path.join(td, "harness.cpp"), short_ll, "-o", exe],
                    capture_output=True, text=True)
                if rb.returncode != 0:
                    FAILED.append("short-spin build")
                    print(f"FAIL short-spin build:\n{rb.stderr}")
                try:
                    r2 = subprocess.run([exe, "stress"],
                                        capture_output=True, text=True,
                                        env=env, timeout=180)
                    print(r2.stdout, end="")
                    if r2.returncode != 0:
                        FAILED.append("parallel stress")
                        print(f"FAIL parallel stress rc={r2.returncode} "
                              f"{r2.stderr}")
                except subprocess.TimeoutExpired:
                    FAILED.append("parallel stress timeout")
                    print("FAIL parallel stress: timeout (hang?)")
            if check:
                for mode in ("bad", "align"):
                    r = subprocess.run([exe, mode], capture_output=True,
                                       text=True, env=env, timeout=60)
                    if r.returncode == 0 or "dragster check failed" not in (
                            r.stdout + r.stderr):
                        FAILED.append(f"check mode {mode}")
                        print(f"FAIL check mode {mode} rc={r.returncode} "
                              f"out={r.stdout} err={r.stderr}")
                    else:
                        print(f"ok: --check aborts on {mode}: "
                              f"{(r.stdout + r.stderr).strip()}")
                # 1コア1スレッド前提の検査: taskset で1コアに絞って
                # DRAGSTER_THREADS=2 なら警告が一度だけ出て、処理は
                # 止まらない。スレッド数が足りていれば警告は出ない。
                if shutil.which("taskset"):
                    over_env = dict(os.environ, DRAGSTER_THREADS="2")
                    r = subprocess.run(
                        ["taskset", "-c", "0", exe],
                        capture_output=True, text=True, env=over_env,
                        timeout=60)
                    # fork 子でも一度出るので回数は1以上でよい
                    if r.returncode != 0 or r.stderr.count(
                            "dragster check warning") < 1:
                        FAILED.append("parallel oversubscription warning")
                        print(f"FAIL oversubscription warning "
                              f"rc={r.returncode} err={r.stderr}")
                    else:
                        print("ok: --check warns once on oversubscription")
                    ok_env = dict(os.environ, DRAGSTER_THREADS="1")
                    r = subprocess.run(
                        ["taskset", "-c", "0", exe],
                        capture_output=True, text=True, env=ok_env,
                        timeout=60)
                    if r.returncode != 0 or "dragster check warning" in (
                            r.stdout + r.stderr):
                        FAILED.append("parallel no-warning when threads fit")
                        print(f"FAIL no-warning rc={r.returncode} "
                              f"err={r.stderr}")
                    else:
                        print("ok: --check silent when threads fit cores")


# --- @parallel プールのスピン上限は時間（TSCサイクル）で数える ---
_spin_ir = compile_src("""
fn fpar(a: ptr<f32, noalias, nonnull, align=64, mut>,
        n: int<0..65536>) -> void {
    @parallel
    for i in 0..n {
        a[i] = 2.0
    }
}
""")
_spin_cmp = f"icmp uge i64 %spin.elapsed, {Codegen.POOL_SPIN_CYCLES}"
if ("call i64 @llvm.readcyclecounter()" in _spin_ir
        and _spin_ir.count(_spin_cmp) == 2
        and "%spin.count" not in _spin_ir
        and "SPIN_CYCLES" not in _spin_ir):
    print("ok: @parallel pool spin is bounded by time (readcyclecounter)")
else:
    FAILED.append("pool spin by time")
    print("FAIL @parallel pool spin bound is not time-based")


# --- i32 の add/mul のラップ前提: nsw は常に、nuw は両辺が非負の時だけ ---
_wrap_ir = compile_src("""
fn g(a: i32) -> i32 {
    b = a + 5
    if b == 0 {
        return 1
    }
    return 0
}
fn h(p: ptr<f32, noalias, nonnull>, n: int<0..4096>) -> f32 {
    s: f32 = 0.0
    for k in 0..n / 64 {
        s = s + p[k * 64]
    }
    return s
}
""")
_g_ir = _wrap_ir.split("define")[1]
_h_ir = _wrap_ir.split("define")[2]
if ("add nsw i32 %a, 5" in _g_ir and "nuw" not in _g_ir
        and "mul nsw i32 %k" in _h_ir):
    print("ok: i32 add of possibly-negative value has no nuw; "
          "index mul gets nsw")
else:
    FAILED.append("i32 wrap flags")
    print("FAIL i32 wrap flags (a + 5 must not be nuw; k * 64 needs nsw)")

# --- ループ変数の増分: 開始値が負になりうるなら nuw を付けない ---
_iv_ir = compile_src("""
fn f(a: i32, b: i32) -> i32 {
    c: i32 = 0
    for i in a..b {
        c = c + 1
    }
    return c
}
fn g(b: i32) -> i32 {
    c: i32 = 0
    for i in 0..b {
        c = c + 1
    }
    return c
}
""")
_ivf = _iv_ir.split("define")[1]
_ivg = _iv_ir.split("define")[2]
if (re.search(r"%i\.next\d* = add nsw i32", _ivf)
        and re.search(r"%i\.next\d* = add nuw nsw i32", _ivg)):
    print("ok: loop IV increment has nuw only when the start is >= 0")
else:
    FAILED.append("loop IV nuw")

# --- 複合代入: 負数 += に nuw を付けず、範囲型の前提を張り直さない ---
_comp_ir = compile_src("""
fn f(x: int<0..100>, d: i32) -> i32 {
    x += d
    if x < 0 { return 1 }
    return 0
}
fn g(x: i32, d: int<-100..0>) -> i32 {
    x += d
    if x < 0 { return 1 }
    return 0
}
""")
def _no_assume_after_add(ir):
    # 関数ごとに、+= の add より後ろに llvm.assume が無いこと
    # （引数の範囲型による関数入口の assume は数えない）
    for fn in ir.split("define ")[1:]:
        body = fn.split("\n}")[0]
        pos = body.find(" = add ")
        if pos < 0 or "call void @llvm.assume" in body[pos:]:
            return False
    return True
if "add nuw" not in _comp_ir and _no_assume_after_add(_comp_ir):
    print("ok: compound += of a negative has no nuw and does not "
          "re-assert the declared range")
else:
    FAILED.append("compound negative +=")
    print("FAIL compound += negative (nuw / range assume)")

# --- a と a2 のような接頭辞関係の変数を同じループで更新 ---
_prefix_ir = compile_src("""
fn f() -> i32 {
    a = 0
    a2 = 100
    for i in 0..10 {
        a += 1
        a2 += 2
    }
    return a * 1000 + a2
}
fn g() -> i32 {
    a = 0
    a2 = 100
    while a < 10 {
        a += 1
        a2 += 2
    }
    return a * 1000 + a2
}
""")
if ("%NEXT_" not in _prefix_ir
        and not re.search(r"%arith\d+2\b", _prefix_ir)):
    print("ok: prefix-related variables (a / a2) survive loop phi "
          "placeholder substitution")
else:
    FAILED.append("prefix variable phi")
    print("FAIL a/a2 loop phi placeholder substitution")

# --- @parallel(N) の N を変えて交互に回しても壊れない ---
# 拡張で作られたワーカが過去ジョブを再実行しないことと、
# active 外で遅れたワーカが次ジョブの ctx を掴まないこと。
_alt_ir = compile_src("""
fn f() -> i32 {
    static buf: array<i32, 64>
    for r in 0..300 {
        @parallel(2)
        for i in 0..64 { buf[i] += 1 }
        @parallel(4)
        for i in 0..64 { buf[i] += 1 }
        @parallel(3)
        for i in 0..64 { buf[i] += 1 }
        @parallel(4)
        for i in 0..64 { buf[i] += 1 }
    }
    return buf[0] + buf[63]
}
""")
if ("@dragster.pool.ack" in _alt_ir
        and "%gen.snap" in _alt_ir):
    print("ok: @parallel pool workers carry creation generation "
          "and ack before the next job is published")
else:
    FAILED.append("parallel alternating N")
    print("FAIL @parallel alternating-N pool protocol")

# --- 2026-12-28 バグ報告8件の回帰 ---
_nan_ir = compile_src("""
fn isnan(x: f32) -> i32 { if x != x { return 1 } return 0 }
""")
_clamp_ir = compile_src("""
fn f(x: u32) -> u8 { return clamp_u8(x) }
fn g(v: vec<u32, 8>) -> vec<u8, 8> { return clamp_u8(v) }
fn h(v: vec<u32, 8>) -> u32 { return hsum(v) }
""")
_ok8 = ("fcmp une" in _nan_ir
        and "llvm.smax.i64" in _clamp_ir
        and "llvm.umin" in _clamp_ir
        and "call i32 @llvm.vector.reduce.add" in _clamp_ir
        and "call u32" not in _clamp_ir)
for _src8 in (
        "fn main() -> i32 { y: i32 = 5\n y += 1.9\n return y }",
        "fn main() -> i32 { a: u8 = 1\n b: i32 = 300\n"
        " swap(a, b)\n return a }"):
    try:
        compile_src(_src8)
        _ok8 = False
    except Exception:
        pass
for _src8 in (
        "fn main() -> i32 { static buf: array<u8, 64>\n"
        " for i in 0..64 { buf[i] = 3 }\n sum: u8 = 0\n"
        " @acc(4)\n for i in 0..64 { sum += buf[i] }\n"
        " return sum }",
        "fn f(n: int<0..9>) -> i32 { static buf: array<u8, 64>\n"
        " @parallel(2)\n for i in 0..64 { x: u8 = n\n"
        " buf[i] = x }\n return buf[0] }\n"
        "fn main() -> i32 { return f(3) }"):
    try:
        compile_src(_src8)
    except Exception:
        _ok8 = False
_arr_ir = compile_src("""
fn main() -> i32 { static buf: array<int<0..9>, 4>
    buf[0] = 300
    return buf[0] }
""", check=True)
_ok8 = _ok8 and "dragster check failed" in _arr_ir
if _ok8:
    print("ok: NaN !=, clamp_u8(u32), compound float, swap types, "
          "--check array range store, hsum u32, @acc u8, "
          "@parallel capture range")
else:
    FAILED.append("2026-12-28 bug report 8")
    print("FAIL 2026-12-28 bug report 8 regressions")

# --- --check の範囲検査漏れ（複合代入・++・swap）---
_okc = True
for _srcc in (
        "fn main() -> i32 { x: int<0..9> = 5\n x += 300\n"
        " return x }",
        "fn main() -> i32 { x: int<0..9> = 9\n x++\n return x }",
        "fn main() -> i32 { a: int<0..9> = 5\n b: i32 = 300\n"
        " swap(a, b)\n return a }"):
    _okc = _okc and "dragster check failed" in compile_src(
        _srcc, check=True)
if _okc:
    print("ok: --check range on compound/++/swap")
else:
    FAILED.append("--check range compound/inc/swap")
    print("FAIL --check range compound/inc/swap")

# --- clamp_* は float 入力を黙って変換しない（GUIDE 明記）---
_okf = True
for _srcf in ("fn main() -> i32 { return clamp_u8(300.9) }",
              "fn f(v: vec<f32, 4>) -> vec<u8, 4> {"
              " return clamp_u8(v) }\n"
              "fn main() -> i32 { return 0 }"):
    try:
        compile_src(_srcf)
        _okf = False
    except Exception:
        pass
if _okf:
    print("ok: clamp_* rejects float input")
else:
    FAILED.append("clamp float input")
    print("FAIL clamp float input")

# --- 同じ入力なら同じIR（PYTHONHASHSEED に依らない）---
_lev2 = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "examples", "lev2.dsr")
with tempfile.TemporaryDirectory() as _td:
    _outs = []
    for _seed in ("1", "2", "3"):
        _ll = os.path.join(_td, f"l{_seed}.ll")
        subprocess.run([sys.executable, os.path.abspath(__file__).replace(
            "test_dragster.py", "dragster.py"), _lev2, _ll],
            env=dict(os.environ, PYTHONHASHSEED=_seed),
            check=True, capture_output=True)
        with open(_ll) as _f:
            _outs.append(_f.read())
if len(set(_outs)) == 1:
    print("ok: IR is identical across PYTHONHASHSEED values")
else:
    FAILED.append("deterministic IR")

# --- nocapture は p[i] / vload 等で読み書きするだけの引数にだけ ---
_cap_ir = compile_src("""
fn keep(pp: ptr<ptr<i32>, mut, nonnull>, p: ptr<i32, mut, nonnull>) -> void {
    pp[0] = p
}
fn pass(p: ptr<i32, mut, nonnull>) -> ptr<i32, mut> {
    return p
}
fn sum(p: ptr<i32, nonnull>, n: int<0..64>) -> i32 {
    s: i32 = 0
    for i in 0..n {
        s = s + p[i]
    }
    return s
}
""")
# LLVM 21以降は captures(none)、20以下は nocapture と綴るので揃える
_cap = {l.split("@")[1].split("(")[0]: l.replace("captures(none)", "nocapture")
        for l in _cap_ir.splitlines() if l.startswith("define")}
if ("nocapture %pp" in _cap["keep"] and "nocapture %p," not in _cap["keep"]
        and not _cap["keep"].split("%pp,")[1].count("nocapture")
        and "nocapture" not in _cap["pass"]
        and "nocapture %p" in _cap["sum"]):
    print("ok: nocapture only on pointer params that are only read/written through")
else:
    FAILED.append("nocapture")

# --- willreturn / nounwind は本当に言える関数にだけ ---
_eff_src = """
extern fn puts(s: ptr<u8>) -> i32
fn say() -> void {
    r: i32 = puts("hi")
}
fn wrap() -> void {
    say()
}
fn fact(n: i32) -> i32 {
    if n <= 1 {
        return 1
    }
    return n * fact(n - 1)
}
fn add1(x: i32) -> i32 {
    return x + 1
}
"""
_eff = {l.split("@")[1].split("(")[0]: l
        for l in compile_src(_eff_src).splitlines() if l.startswith("define")}
_effc = {l.split("@")[1].split("(")[0]: l
         for l in compile_src(_eff_src, check=True).splitlines()
         if l.startswith("define") and "@dragster." not in l}
if ("nounwind" not in _eff["say"] and "willreturn" not in _eff["say"]
        and "nounwind" not in _eff["wrap"]
        and "willreturn" not in _eff["wrap"]
        and "nounwind" in _eff["fact"] and "willreturn" not in _eff["fact"]
        and "nounwind willreturn" in _eff["add1"]
        and "willreturn" not in _effc["add1"]):
    print("ok: willreturn/nounwind only where extern calls, recursion "
          "and --check aborts cannot break them")
else:
    FAILED.append("willreturn/nounwind")

# --- readonly のポインタを mut の置き場へ格納するのはエラー（行番号つき） ---
try:
    compile_src("""fn cp(p: ptr<i32, nonnull>,
      out: ptr<ptr<i32, mut>, mut, nonnull>) -> void {
    out[0] = p
}
""")
    FAILED.append("readonly ptr stored into mut slot")
except ValueError as _e:
    if "line 3" in str(_e) and "readonly" in str(_e):
        print(f"ok (error as expected): readonly ptr into mut slot: {_e}")
    else:
        FAILED.append("readonly ptr stored into mut slot (message)")
# --- LLVM 19+ の引数 assume: 負の下限では ule 一本にしない ---
_neg19 = Codegen(Parser(tokenize("""
fn neg(x: int<-127..127>) -> i32 {
    return x + 1
}
fn pos(x: int<0..127>) -> i32 {
    return x + 1
}
""")).parse_program(), llvm_version=19).generate()
_neg_fn = _neg19.split("define")[1]
_pos_fn = _neg19.split("define")[2]
if ("icmp ule i32 %x" not in _neg_fn and "icmp sge i32 %x, -127" in _neg_fn
        and "icmp sle i32 %x, 127" in _neg_fn
        and "icmp ule i32 %x, 127" in _pos_fn):
    print("ok: LLVM 19+ param assume uses ule only when lo >= 0")
else:
    FAILED.append("LLVM 19 negative-range param assume")
# --- 宣言範囲は本番で事実（assume）、--check では実行時検査 ---
_rt_src = """
fn bucket(a: i32, b: i32) -> i32 {
    q: int<0..100000> = a - b
    return q / 16
}
fn clamp7(v: i32) -> i32 {
    y: int<0..127> = 0
    @branchless
    if v > 127 {
        y = 127
    } else {
        y = v
    }
    return y
}
"""
_rt = compile_src(_rt_src)
_rtc = compile_src(_rt_src, check=True)
_rt_b = _rt.split("define")[1]
_rt_c = _rt.split("define")[2]
_sel = re.search(r"(%y\.sel\d*) = select", _rt_c)
if (re.search(r"icmp sge i32 %\S+, 0\n\s+call void @llvm.assume", _rt_b)
        and "icmp sle i32" in _rt_b and "100000" in _rt_b
        and _sel and _rt_c.count("= icmp s") == 3
        and _rt_c.index("range.fact") > _rt_c.index(_sel.group(1) + " =")
        and "range.fact" not in _rtc and "check.hi" in _rtc):
    print("ok: int<lo..hi> assignments are assumed in production "
          "(after the @branchless select), checked under --check")
else:
    FAILED.append("declared range as fact")
expect_ok("readonly ptr into readonly slot, mut ptr into mut slot", """
fn a(p: ptr<i32, nonnull>, out: ptr<ptr<i32>, mut, nonnull>) -> void {
    out[0] = p
}
fn b(p: ptr<i32, mut, nonnull>, out: ptr<ptr<i32, mut>, mut, nonnull>) -> void {
    out[0] = p
}
""")


# --- 整数SIMD / int8積和 / 飽和変換 ---
INT_SIMD_SRC = """
fn layer(acc: ptr<i32, noalias, nonnull, align=64>,
         a: ptr<u8, noalias, nonnull, align=64>,
         b: ptr<i8, noalias, nonnull, align=64>,
         out: ptr<i32, noalias, nonnull, align=64, mut>) -> void {
    ones: vec<i16,32> = 1
    s: vec<i16,32> = maddubs(vload64(a, 0), vload64(b, 0))
    t: vec<i32,16> = maddwd(s, ones)
    u: vec<i32,16> = vpdpbusd(vload16(acc, 0), vload64(a, 0), vload64(b, 0))
    vstore(out, 0, t + u)
}
fn pack(a: ptr<i32, noalias, nonnull, align=64>,
        out: ptr<u8, noalias, nonnull, align=64, mut>) -> void {
    vstore(out, 0, clamp_u8(vload16(a, 0)))
}
fn red(a: ptr<i16, noalias, nonnull, align=64>) -> i32 {
    return hsum(vload32(a, 0)) + hmin(vload32(a, 0)) + hmax(vload32(a, 0))
}
"""
ir = expect_ok("int simd source", INT_SIMD_SRC)
for needle in ("llvm.x86.avx512.pmaddubs.w.512",
               "llvm.x86.avx512.pmaddw.d.512",
               "llvm.x86.avx512.vpdpbusd.512"):
    if needle in ir:
        print(f"ok: {needle} emitted")
    else:
        FAILED.append(needle)
        print(f"FAIL: {needle} not in IR")
# VNNIなし target-features では vpdpbusd が汎用IRフォールバックになる
ir_novnni = expect_ok("int simd without vnni", INT_SIMD_SRC,
                      target_features="+avx512bw,+avx512f")
if "vpdpbusd" not in ir_novnni and "pmaddubs" in ir_novnni:
    print("ok: vpdpbusd falls back without VNNI feature")
else:
    FAILED.append("vnni fallback")
    print("FAIL: vpdpbusd should fall back without VNNI feature")
expect_error("maddubs wrong elem types", """
fn f(a: ptr<i8, noalias, nonnull, align=64>,
     b: ptr<i8, noalias, nonnull, align=64>) -> vec<i16,32> {
    return maddubs(vload64(a, 0), vload64(b, 0))
}
""")
expect_error("vpdpbusd lane mismatch", """
fn f(acc: ptr<i32, noalias, nonnull, align=64>,
     a: ptr<u8, noalias, nonnull, align=64>,
     b: ptr<i8, noalias, nonnull, align=64>) -> vec<i32,16> {
    return vpdpbusd(vload16(acc, 0), vload32(a, 0), vload32(b, 0))
}
""")

# --- vmask / cttz（SIMD探索用） ---
ir = expect_ok("vmask/cttz source", """
fn find16(a: ptr<i32, noalias, nonnull, align=64>, key: i32) -> i32 {
    kv: vec<i32,16> = key
    m: u64 = vmask(vload16(a, 0) == kv)
    return m == 0 ? -1 : cttz(m)
}
""")
if "bitcast <16 x i1>" in ir and "llvm.cttz.i64" in ir:
    print("ok: vmask bitcast + cttz intrinsic")
else:
    FAILED.append("vmask/cttz IR")
    print("FAIL: vmask/cttz IR missing bitcast/cttz")
expect_error("vmask non-compare", """
fn f(a: ptr<i32, noalias, nonnull, align=64>) -> u64 {
    return vmask(vload16(a, 0))
}
""")

# --- tune.py 組探索 / prefetchなし ---
combos = make_combos(
    {"simd_bits": [512, 256], "acc": [4, 8],
     "prefetch": [0, 128, 256, 512, 1024]},
    [["simd_bits", "acc"]])
if len(combos) == 10 and all(
        (c["simd_bits"], c["acc"]) in [(512, 4), (256, 8)]
        for c in combos) and any(c["prefetch"] == 0 for c in combos):
    print("ok: paired_knobs combos (width x accumulators, prefetch none)")
else:
    FAILED.append("paired_knobs")
    print(f"FAIL paired_knobs: {combos}")
knobs, excluded = filter_knobs(
    {"prefetch": [0, 128, 4096]},
    {"knob_limits": {"prefetch": {"max": 1024, "reason": "test"}}})
if knobs["prefetch"] == [0, 128] and len(excluded) == 1:
    print("ok: prefetch none (0) kept, oversized excluded")
else:
    FAILED.append("prefetch none filter")
    print(f"FAIL prefetch none filter: {knobs} {excluded}")

# --- const サイズ決め打ち / ptr size・padded 前提 ---
CONST_SRC = """
const IN = 1024
const OUT = 16
const W = OUT * IN
const TAIL = 1000
@hot
fn layer_c(x: ptr<u8, noalias, nonnull, align=64, size=IN, padded=64>,
           w: ptr<i8, noalias, nonnull, align=64, size=W, padded=64>,
           out: ptr<i32, noalias, nonnull, align=64, size=OUT, mut>)
        -> void {
    for o in 0..OUT {
        acc: vec<i32,16> = 0
        for k in 0..IN / 64 {
            acc = vpdpbusd(acc, vload64(x, k * 64),
                           vload64(w, o * IN + k * 64))
        }
        out[o] = hsum(acc)
    }
}
@hot
fn dot_tail_c(x: ptr<u8, noalias, nonnull, align=64, size=TAIL, padded=64>,
              w: ptr<i8, noalias, nonnull, align=64, size=TAIL, padded=64>)
        -> i32 {
    acc: vec<i32,16> = 0
    for k in 0..(TAIL + 63) / 64 {
        acc = vpdpbusd(acc, vload64(x, k * 64), vload64(w, k * 64))
    }
    return hsum(acc)
}
fn read_at_c(x: ptr<u8, noalias, nonnull, align=64, size=TAIL, padded=64>,
             i: int<0..4096>) -> i32 {
    return i32(x[i])
}
fn scratch_c(x: ptr<f32, noalias, nonnull, align=64, size=IN>) -> f32<fast> {
    static buf: array<f32, IN>
    s: f32<fast> = 0.0
    for i in 0..IN / 64 {
        buf[i] = x[i]
        s += buf[i]
    }
    return s
}
"""
ir = expect_ok("const size/padded source", CONST_SRC)
for needle in ("dereferenceable(1088)",      # x: (1024+64) * 1B
               "dereferenceable(16448)",     # w: (16384+64) * 1B
               "dereferenceable(64)",        # out: 16 * 4B
               "llvm.loop.unroll.full",      # const回数ループ完全展開
               "[1024 x float]"):            # array<f32, IN>
    if needle in ir:
        print(f"ok: const IR has {needle}")
    else:
        FAILED.append(f"const IR {needle}")
        print(f"FAIL: const IR missing {needle}")
ir_check = expect_ok("const size/padded check source", CONST_SRC, check=True)
if ("dereferenceable" not in ir_check
        and "padding is not zero" in ir_check
        and "llvm.loop.unroll.full" not in ir_check):
    print("ok: --check strips premise attrs, checks padding zero")
else:
    FAILED.append("const check IR")
    print("FAIL: --check should strip dereferenceable/unroll.full and "
          "check padding zero")
# リテラルだけのループには自動完全展開を付けない（従来挙動維持）
ir_lit = expect_ok("literal loop no auto unroll", """
fn f(a: ptr<f32, noalias, nonnull, align=64, mut>) -> void {
    for i in 0..16 {
        a[i] = 0.0
    }
}
""")
if "llvm.loop.unroll.full" not in ir_lit:
    print("ok: literal loop keeps previous behavior")
else:
    FAILED.append("literal loop unroll")
    print("FAIL: literal loop should not auto-unroll")
expect_error("write to const", CONST_SRC.replace(
    "out[o] = hsum(acc)", "IN = 3"))
expect_error("duplicate const", "const A = 1\nconst A = 2\n" + CONST_SRC)
expect_error("const referencing later const",
             "const A = B + 1\nconst B = 2\nfn f() -> i32 { return A }\n")
expect_error("const tune_ prefix reserved",
             "const tune_x = 1\nfn f() -> i32 { return tune_x }\n")
expect_error("padded without size", """
fn f(x: ptr<u8, noalias, nonnull, align=64, padded=64>) -> i32 {
    return i32(x[0])
}
""")
expect_error("unknown ptr attr typo", """
fn f(x: ptr<u8, noalias, nonnull, align=64, paddded=64>) -> i32 {
    return i32(x[0])
}
""")
expect_error("size with unknown const", """
fn f(x: ptr<u8, noalias, nonnull, align=64, size=NOPE>) -> i32 {
    return i32(x[0])
}
""")
expect_error("call with smaller extent", """
const IN = 1024
fn need(x: ptr<u8, noalias, nonnull, align=64, size=IN, padded=64>)
        -> i32 {
    return i32(x[0])
}
fn give(x: ptr<u8, noalias, nonnull, align=64, size=512, padded=64>)
        -> i32 {
    return need(x)
}
""")
expect_ok("call with matching extent", """
const IN = 1024
fn need(x: ptr<u8, noalias, nonnull, align=64, size=IN, padded=64>)
        -> i32 {
    return i32(x[0])
}
fn give(x: ptr<u8, noalias, nonnull, align=64, size=IN, padded=128>)
        -> i32 {
    return need(x)
}
""")
expect_error("param collides with const", """
const IN = 1024
fn f(IN: int<0..4096>) -> i32 { return IN }
""")

# --check 実行時: 詰め物ゼロ前提と境界（正常系は通り、違反は abort）
if os.path.exists(CLANG):
    pad_harness = r"""
#include <cstdio>
#include <cstring>
#include <cstdint>
extern "C" {
int32_t dot_tail_c(const uint8_t*, const int8_t*);
int32_t read_at_c(const uint8_t*, int);
}
static uint8_t x[1064] __attribute__((aligned(64)));
static int8_t w[1064] __attribute__((aligned(64)));
int main(int argc, char** argv) {
    const char* mode = argc > 1 ? argv[1] : "good";
    for (int i = 0; i < 1000; i++) { x[i] = 1; w[i] = 2; }
    if (std::strcmp(mode, "badpad") == 0) x[1000] = 9;  // 詰め物が非ゼロ
    if (std::strcmp(mode, "badindex") == 0) {
        printf("%d\n", read_at_c(x, 2000));  // size+padded の外
        return 0;
    }
    // 詰め物内（実長1000の先）はゼロとして読める
    if (read_at_c(x, 1030) != 0) { printf("FAIL pad read\n"); return 1; }
    int32_t s = dot_tail_c(x, w);
    if (s != 2000) { printf("FAIL dot_tail got=%d\n", s); return 1; }
    printf("ok: padded good path\n");
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        with open(os.path.join(td, "pad_harness.cpp"), "w") as f:
            f.write(pad_harness)
        for check in (False, True):
            ir_path = os.path.join(td, f"pad{'.check' if check else ''}.ll")
            with open(ir_path, "w") as f:
                f.write(compile_src(CONST_SRC, check=check))
            exe = os.path.join(td, f"pad{'.check' if check else ''}")
            r = subprocess.run(
                [CLANG, "-O2", "-march=native",
                 os.path.join(td, "pad_harness.cpp"), ir_path, "-o", exe],
                capture_output=True, text=True)
            if r.returncode != 0:
                FAILED.append(f"padded build check={check}")
                print(f"FAIL padded build check={check}:\n{r.stderr}")
                continue
            r = subprocess.run([exe], capture_output=True, text=True,
                               timeout=60)
            print(r.stdout, end="")
            if r.returncode != 0:
                FAILED.append(f"padded good check={check}")
                print(f"FAIL padded good check={check} rc={r.returncode} "
                      f"{r.stderr}")
            if check:
                for mode in ("badpad", "badindex"):
                    r = subprocess.run([exe, mode], capture_output=True,
                                       text=True, timeout=60)
                    if r.returncode == 0 or "dragster check failed" not in (
                            r.stdout + r.stderr):
                        FAILED.append(f"padded check {mode}")
                        print(f"FAIL padded check {mode} rc={r.returncode} "
                              f"out={r.stdout} err={r.stderr}")
                    else:
                        print(f"ok: --check aborts on {mode}: "
                              f"{(r.stdout + r.stderr).strip()}")


# --- GUIDE検証で見つかった問題の回帰 ---
# 1. @assume(式) / @pure / @cold が実装されている
ir = expect_ok("assume/pure/cold", """
@pure
@cold
fn f(n: int<0..1024>) -> i32 {
    @assume(n % 64 == 0)
    return n % 7
}
@assume(1 == 1)
fn g(n: i32) -> i32 {
    @assume(n > 0)
    @simd
    for i in 0..n {
    }
    return n
}
""")
if "llvm.assume" in ir and "memory(read)" in ir and " cold" in ir:
    print("ok: assume/pure/cold in IR")
else:
    FAILED.append("assume/pure/cold IR")
    print("FAIL assume/pure/cold IR")
ir = expect_ok("assume check mode", """
fn f(n: i32) -> i32 {
    @assume(n % 64 == 0)
    return n
}
""", check=True)
if "@assume premise" in ir:
    print("ok: --check verifies @assume")
else:
    FAILED.append("assume check")
    print("FAIL --check @assume")

# 2. 未知注釈・配置違いは行番号付きエラー
expect_error("unknown annotation typo", """
fn f(n: i32) -> i32 {
    @paralel
    for i in 0..n {
    }
    return n
}
""")
expect_error("annotation wrong placement", """
@simd
fn f(n: i32) -> i32 { return n }
""")
expect_error("annotation bad arg", """
fn f(n: i32) -> i32 {
    @parallel(x)
    for i in 0..n {
    }
    return n
}
""")
try:
    compile_src("\n\n@paralel\nfn f(n: i32) -> i32 { return n }")
    FAILED.append("error line number")
    print("FAIL error line number (compiled)")
except (ValueError, SyntaxError) as e:
    if "line 3" in str(e):
        print(f"ok: error has line number: {e}")
    else:
        FAILED.append("error line number")
        print(f"FAIL error line number: {e}")

# 3. 狭い型への暗黙切り捨て禁止（明示キャスト・clamp・範囲内は可）
expect_error("narrowing store int range to u8", """
fn f(x: int<0..1000>, out: ptr<u8, mut>) -> void { out[0] = x }
""")
expect_error("narrowing store i32 to u8 (clamp forgotten)", """
fn f(x: i32, out: ptr<u8, mut>) -> void { out[0] = x }
""")
expect_error("narrowing decl", "fn f(x: i32) -> u8 { y: u8 = x return y }")
expect_error("narrowing literal", """
fn f(out: ptr<u8, mut>) -> void { out[0] = 256 }
""")
expect_error("narrowing return", "fn f(x: i32) -> u8 { return x }")
expect_error("narrowing argument", """
fn g(y: u8) -> u8 { return y }
fn f(x: i32) -> u8 { return g(x) }
""")
expect_error("narrowing in check mode too", """
fn f(x: int<0..1000>, out: ptr<u8, mut>) -> void { out[0] = x }
""", check=True)
expect_ok("narrowing fits declared range", """
fn f(x: int<0..100>, out: ptr<u8, mut>) -> void { out[0] = x }
""")
expect_ok("explicit cast truncates", """
fn f(x: int<0..1000>, out: ptr<u8, mut>) -> void { out[0] = u8(x) }
""")
expect_ok("clamp saturates", """
fn f(x: i32, out: ptr<u8, mut>) -> void { out[0] = clamp_u8(x) }
""")
expect_ok("min/max bounded fits", """
fn f(x: i32, out: ptr<u8, mut>) -> void {
    out[0] = min(max(x, 0), 127)
}
""")

# 4. フォールバック: target-features 明示時のみ自動切替、
#    未指定時は警告付きで intrinsic（ビルド機ネイティブ前提）
VNNI_SRC = """
fn f(acc: vec<i32,16>, a: vec<u8,64>, b: vec<i8,64>) -> vec<i32,16> {
    return vpdpbusd(acc, a, b)
}
"""
fns = Parser(tokenize(VNNI_SRC)).parse_program()
cg = Codegen(fns)
ir = cg.generate()
if "llvm.x86.avx512.vpdpbusd.512" in ir and cg.warnings:
    print("ok: unspecified target-features warns + intrinsic")
else:
    FAILED.append("vnni unspecified warning")
    print("FAIL vnni unspecified warning")
ir = expect_ok("vnni fallback with explicit features", VNNI_SRC,
               target_features="+avx2")
if "vpdpbusd" not in ir:
    print("ok: explicit features without VNNI falls back")
else:
    FAILED.append("vnni fallback")
    print("FAIL vnni fallback")

# 6. size= の式、読み取り同士の noalias 重なり許容
expect_ok("size= expression", """
const MR = 4
const MC = 8
fn f(a: ptr<f32, noalias, nonnull, size=MR * MC, padded=MC>) -> f32 {
    return a[0]
}
""")
ir = expect_ok("read-read noalias check", """
fn dot(x: ptr<f32, noalias, nonnull>,
       y: ptr<f32, noalias, nonnull>) -> f32 {
    return x[0] * y[0]
}
""", check=True)
if "alias (noalias)" not in ir:
    print("ok: read-read overlap allowed in --check")
else:
    FAILED.append("read-read noalias")
    print("FAIL read-read noalias")
ir = expect_ok("read-write noalias check", """
fn f(x: ptr<f32, noalias, nonnull>,
     y: ptr<f32, noalias, nonnull, mut>) -> void {
    y[0] = x[0]
}
""", check=True)
if "alias (noalias)" in ir:
    print("ok: read-write overlap still checked")
else:
    FAILED.append("read-write noalias")
    print("FAIL read-write noalias")

# 実行時: @assume 違反で --check が abort し、dot(x,x) は通る
if os.path.exists(CLANG):
    harness = r"""
#include <cstdio>
#include <cstring>
#include <cstdint>
extern "C" {
int32_t assume_f(int);
float dot2(const float*, const float*);
}
int main(int argc, char** argv) {
    const char* mode = argc > 1 ? argv[1] : "good";
    alignas(64) float x[4] = {2.0f, 0, 0, 0};
    if (std::strcmp(mode, "badassume") == 0) {
        printf("%d\n", assume_f(3));
        return 0;
    }
    if (dot2(x, x) != 4.0f) { printf("FAIL dot(x,x)\n"); return 1; }
    if (assume_f(128) != 128) { printf("FAIL assume good\n"); return 1; }
    printf("ok: assume/dot runtime\n");
    return 0;
}
"""
    src = """
fn assume_f(n: i32) -> i32 {
    @assume(n % 64 == 0)
    return n
}
fn dot2(x: ptr<f32, noalias, nonnull, align=64>,
        y: ptr<f32, noalias, nonnull, align=64>) -> f32 {
    return x[0] * y[0]
}
"""
    with tempfile.TemporaryDirectory() as td:
        with open(os.path.join(td, "h.cpp"), "w") as f:
            f.write(harness)
        ir_path = os.path.join(td, "h.ll")
        with open(ir_path, "w") as f:
            f.write(compile_src(src, check=True))
        exe = os.path.join(td, "h")
        r = subprocess.run([CLANG, "-O2", "-march=native",
                            os.path.join(td, "h.cpp"), ir_path,
                            "-o", exe], capture_output=True, text=True)
        if r.returncode != 0:
            FAILED.append("assume runtime build")
            print(f"FAIL assume runtime build:\n{r.stderr}")
        else:
            r = subprocess.run([exe], capture_output=True, text=True,
                               timeout=60)
            print(r.stdout, end="")
            if r.returncode != 0:
                FAILED.append("assume runtime good")
                print(f"FAIL assume runtime good rc={r.returncode}")
            r = subprocess.run([exe, "badassume"],
                               capture_output=True, text=True, timeout=60)
            if r.returncode == 0 or "dragster check failed" not in (
                    r.stdout + r.stderr):
                FAILED.append("assume runtime bad")
                print(f"FAIL assume runtime bad rc={r.returncode} "
                      f"out={r.stdout} err={r.stderr}")
            else:
                print("ok: --check aborts on false @assume")


# --- @likely / @unlikely / @branchless（if文の高速化）---
ir = expect_ok("likely/unlikely/branchless", """
fn f(x: i32) -> i32 {
    y = 0
    @likely(95)
    if x > 0 { y = 1 } else { y = 2 }
    @unlikely
    if x > 100 { y = 3 }
    @branchless
    if x > 0 { y = x + 1 } else { y = 0 - x }
    @branchless
    if x > 10 { y = y + 100 }
    return y
}
""")
if ('branch_weights", i32 95, i32 5' in ir
        and 'branch_weights", i32 1, i32 99' in ir
        and ir.count("select i1") == 2):
    print("ok: branch weights + branchless select in IR")
else:
    FAILED.append("likely/branchless IR")
    print("FAIL likely/branchless IR")
expect_error("likely percent out of range", """
fn f(x: i32) -> i32 {
    y = 0
    @likely(50)
    if x > 0 { y = 1 }
    return y
}
""")
expect_error("likely+unlikely combined", """
fn f(x: i32) -> i32 {
    y = 0
    @likely
    @unlikely
    if x > 0 { y = 1 }
    return y
}
""")
expect_error("branchless+likely combined", """
fn f(x: i32) -> i32 {
    y = 0
    @branchless
    @likely
    if x > 0 { y = 1 }
    return y
}
""")
expect_error("likely on for", """
fn f(n: i32) -> i32 {
    @likely
    for i in 0..n {
    }
    return n
}
""")
expect_error("branchless multi-stmt side", """
fn f(x: i32) -> i32 {
    y = 0
    @branchless
    if x > 0 {
        y = 1
        y = 2
    } else { y = 3 }
    return y
}
""")
expect_error("branchless different vars", """
fn f(x: i32) -> i32 {
    y = 0
    z = 0
    @branchless
    if x > 0 { y = 1 } else { z = 2 }
    return y + z
}
""")

# @assume は if の前でも使え、@likely/@branchless と併用できる
# （@likely/@branchless 追加時の退行回帰）
ir = expect_ok("assume before if/likely/branchless", """
fn f(x: i32) -> i32 {
    y = 0
    @assume(x > 0)
    if x > 0 { y = 1 }
    @assume(x < 100)
    @likely(95)
    if x > 1 { y = 2 }
    @branchless
    @assume(x != 50)
    if x > 2 { y = 3 } else { y = 4 }
    @assume(x > 0)
    @assume(x < 1000)
    @unlikely
    if x > 500 { y = 5 }
    return y
}
""")
if ir.count("call void @llvm.assume") >= 5 \
        and "branch_weights" in ir and "select i1" in ir:
    print("ok: @assume before if with @likely/@branchless in IR")
else:
    FAILED.append("assume before if IR")
    print("FAIL assume before if IR")
ir = expect_ok("assume before if check mode", """
fn f(x: i32) -> i32 {
    y = 0
    @assume(x > 0)
    @branchless
    if x > 0 { y = 1 } else { y = 2 }
    return y
}
""", check=True)
expect_ok("assume before if captures in parallel", """
fn f(a: ptr<i32, noalias, nonnull, align=64, mut>,
     n: i32, lim: i32) -> void {
    @parallel
    for i in 0..n {
        @assume(lim > 0)
        if a[i] > 0 { a[i] = 1 }
    }
}
""")
if "@assume premise" in ir:
    print("ok: --check verifies @assume before if")
else:
    FAILED.append("assume before if check")
    print("FAIL --check @assume before if")

# @branchless の各辺は通常の宣言・代入と同じ型変換を通る
expect_error("branchless narrowing decl literal", """
fn f(x: i32) -> i32 {
    @branchless
    if x > 0 { y: u8 = 300 } else { y: u8 = 1 }
    return i32(y)
}
""")
expect_error("branchless narrowing assign literal", """
fn f(x: i32) -> i32 {
    y: u8 = 0
    @branchless
    if x > 0 { y = 300 }
    return i32(y)
}
""")
expect_error("branchless narrowing assign var", """
fn f(x: i32, z: i32) -> i32 {
    y: u8 = 0
    @branchless
    if x > 0 { y = z } else { y = 1 }
    return i32(y)
}
""")
expect_error("assign narrowing literal (shared conversion)", """
fn f() -> i32 {
    y: u8 = 0
    y = 300
    return i32(y)
}
""")
ir = expect_ok("branchless u8 in range", """
fn f(x: i32) -> i32 {
    y: u8 = 0
    @branchless
    if x > 0 { y = 200 } else { y = 1 }
    return i32(y)
}
""")
if "select i1" in ir and ", i8 200, i8 1" in ir:
    print("ok: @branchless u8 select stays i8")
else:
    FAILED.append("branchless u8 select")
    print("FAIL branchless u8 select")
# float 変数への整数リテラル代入（INT_KINDS + tuple の TypeError 回帰）
ir = expect_ok("branchless float var int literal", """
fn f(x: i32) -> f32 {
    t: f32 = 0.0
    @branchless
    if x > 0 { t = 1 } else { t = 2 }
    return t
}
""")
if "select i1" in ir and ", float 1.0, float 2.0" in ir:
    print("ok: @branchless float select with int literals")
else:
    FAILED.append("branchless float select")
    print("FAIL branchless float select")
expect_ok("branchless float decl int literal", """
fn f(x: i32) -> f32 {
    @branchless
    if x > 0 { t: f32 = 1 } else { t: f32 = 2 }
    return t
}
""")

# --check は @branchless の選ばれない側も検査する
ir = expect_ok("branchless div check mode", """
fn f(x: i32) -> i32 {
    s = 0
    @branchless
    if x != 0 { s = 100 / x }
    return s
}
""", check=True)
if "branchless：反対側が安全でない" in ir \
        and "integer division by zero" in ir \
        and ir.index("integer division by zero") < ir.index("sdiv"):
    print("ok: --check guards @branchless division")
else:
    FAILED.append("branchless div check IR")
    print("FAIL branchless div check IR")
if os.path.exists(CLANG):
    harness = r"""
#include <cstdio>
#include <cstdlib>
extern "C" { int bf(int); int bg(int); int bh(int); }
int main(int argc, char** argv) {
    int mode = std::atoi(argv[1]);
    int x = std::atoi(argv[2]);
    int r = mode == 0 ? bf(x) : mode == 1 ? bg(x) : bh(x);
    printf("%d\n", r);
    return 0;
}
"""
    src = """
fn bf(x: i32) -> i32 {
    s = 0
    @branchless
    if x != 0 { s = 100 / x }
    return s
}
fn bg(x: i32) -> i32 {
    s = 7
    @branchless
    if x == 0 { s = 1 } else { s = 100 % x }
    return s
}
fn bh(x: i32) -> i32 {
    s = 0
    @branchless
    if x < 32 { s = 1 << x }
    return s
}
"""
    with tempfile.TemporaryDirectory() as td:
        with open(os.path.join(td, "h.cpp"), "w") as fh:
            fh.write(harness)
        ir_path = os.path.join(td, "h.ll")
        with open(ir_path, "w") as fh:
            fh.write(compile_src(src, check=True))
        exe = os.path.join(td, "h")
        r = subprocess.run([CLANG, "-O2", "-march=native",
                            os.path.join(td, "h.cpp"), ir_path,
                            "-o", exe], capture_output=True, text=True)
        if r.returncode != 0:
            FAILED.append("branchless check runtime build")
            print(f"FAIL branchless check runtime build:\n{r.stderr}")
        else:
            for mode, x, want in ((0, 4, "25"), (1, 3, "1"),
                                  (2, 4, "16")):
                r = subprocess.run([exe, str(mode), str(x)],
                                   capture_output=True, text=True,
                                   timeout=60)
                if r.returncode != 0 or r.stdout.strip() != want:
                    FAILED.append(f"branchless check good {mode}")
                    print(f"FAIL branchless check good mode={mode} "
                          f"rc={r.returncode} out={r.stdout} "
                          f"err={r.stderr}")
                else:
                    print(f"ok: --check @branchless safe side "
                          f"mode={mode} -> {want}")
            for mode, x in ((0, 0), (1, 0), (2, 32), (2, -1)):
                r = subprocess.run([exe, str(mode), str(x)],
                                   capture_output=True, text=True,
                                   timeout=60)
                if r.returncode == 0 or \
                        "branchless：反対側が安全でない" not in (
                            r.stdout + r.stderr):
                    FAILED.append(
                        f"branchless check unsafe {mode} {x}")
                    print(f"FAIL branchless check unsafe mode={mode} "
                          f"x={x} rc={r.returncode} "
                          f"out={r.stdout} err={r.stderr}")
                else:
                    print(f"ok: --check stops unsafe @branchless "
                          f"side mode={mode} x={x}")

# @branchless の int<lo..hi> 代入先は各辺で範囲検査せず、
# select で選んだ後の値に一度だけ通常の代入表示で検査する。
# clamp の形（v=200 では else 側の v が選ばれない）が止まらないこと。
clamp_src = """
fn clamp_hi(v: i32) -> i32 {
    y: int<0..127> = 0
    @branchless
    if v > 127 { y = 127 } else { y = v }
    return y
}
fn clamp_decl(v: i32) -> i32 {
    @branchless
    if v > 127 { y: int<0..127> = 127 } else { y: int<0..127> = v }
    return y
}
fn selected_bad(v: i32) -> i32 {
    y: int<0..127> = 0
    @branchless
    if v > 127 { y = v } else { y = 0 }
    return y
}
"""
ir = expect_ok("branchless clamp check mode", clamp_src, check=True)
if (ir.count("assign y in clamp_hi above 127") == 1
        and ir.count("assign y in clamp_hi below 0") == 1
        and ir.count("assign y in clamp_decl above 127") == 1
        and ir.count("assign y in selected_bad above 127") == 1
        and "branchless：反対側が安全でない: assign" not in ir):
    print("ok: @branchless int range check once after select")
else:
    FAILED.append("branchless clamp range check IR")
    print("FAIL branchless clamp range check IR")
# 配列の範囲外読みは今まで通り両辺で検査し、反対側表示になる
ir = expect_ok("branchless array index check mode", """
fn f(a: ptr<i32, noalias, nonnull, align=64, size=16>,
     x: i32) -> i32 {
    s = 0
    @branchless
    if x < 16 { s = a[x] } else { s = 0 }
    return s
}
""", check=True)
if "branchless：反対側が安全でない: ptr index" in ir:
    print("ok: --check still guards @branchless array index")
else:
    FAILED.append("branchless array index check IR")
    print("FAIL branchless array index check IR")
if os.path.exists(CLANG):
    harness = r"""
#include <cstdio>
#include <cstdlib>
extern "C" { int clamp_hi(int); int clamp_decl(int);
             int selected_bad(int); }
int main(int argc, char** argv) {
    int mode = std::atoi(argv[1]);
    int x = std::atoi(argv[2]);
    int r = mode == 0 ? clamp_hi(x)
          : mode == 1 ? clamp_decl(x) : selected_bad(x);
    printf("%d\n", r);
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        with open(os.path.join(td, "h.cpp"), "w") as fh:
            fh.write(harness)
        ir_path = os.path.join(td, "h.ll")
        with open(ir_path, "w") as fh:
            fh.write(compile_src(clamp_src, check=True))
        exe = os.path.join(td, "h")
        r = subprocess.run([CLANG, "-O2", "-march=native",
                            os.path.join(td, "h.cpp"), ir_path,
                            "-o", exe], capture_output=True, text=True)
        if r.returncode != 0:
            FAILED.append("branchless clamp runtime build")
            print(f"FAIL branchless clamp runtime build:\n{r.stderr}")
        else:
            # clamp: 選ばれない側が範囲外（200）でも止まらない
            for mode, x, want in ((0, 200, "127"), (0, 50, "50"),
                                  (1, 200, "127"), (1, 50, "50"),
                                  (2, 50, "0")):
                r = subprocess.run([exe, str(mode), str(x)],
                                   capture_output=True, text=True,
                                   timeout=60)
                if r.returncode != 0 or r.stdout.strip() != want:
                    FAILED.append(f"branchless clamp good {mode} {x}")
                    print(f"FAIL branchless clamp good mode={mode} "
                          f"x={x} rc={r.returncode} out={r.stdout} "
                          f"err={r.stderr}")
                else:
                    print(f"ok: --check @branchless clamp "
                          f"mode={mode} x={x} -> {want}")
            # 選ばれた値が範囲外なら通常の代入表示で止まる
            r = subprocess.run([exe, "2", "200"],
                               capture_output=True, text=True,
                               timeout=60)
            out = r.stdout + r.stderr
            if r.returncode == 0 \
                    or "assign y in selected_bad above 127" not in out \
                    or "branchless：反対側が安全でない" in out:
                FAILED.append("branchless selected range violation")
                print(f"FAIL branchless selected range violation "
                      f"rc={r.returncode} out={r.stdout} "
                      f"err={r.stderr}")
            else:
                print("ok: --check stops selected @branchless value "
                      "with plain assign message")

# --- bitcast<T>(x): 同ビット幅の読み替え（本体組み込み） ---
bitcast_src = """
fn pack(key: i32, out: ptr<u8, noalias, nonnull, align=64, mut>) -> void {
    kv: vec<i32,16> = key
    vstore(out, 0, bitcast<vec<u8,64>>(kv))
}
fn unpack(p: ptr<u8, noalias, nonnull, align=64>,
          out: ptr<i32, noalias, nonnull, align=64, mut>) -> void {
    v = vload(p, 0)
    w: vec<i32,16> = bitcast<vec<i32,16>>(v)
    vstore(out, 0, w)
}
fn f2i(x: f32) -> i32 { return bitcast<i32>(x) }
fn i2f(x: i32) -> f32 { return bitcast<f32>(x) }
fn d2u(x: f64) -> u64 { return bitcast<u64>(x) }
fn u2bytes(x: u64) -> vec<u8,8> { return bitcast<vec<u8,8>>(x) }
fn sign(x: vec<u8,64>) -> vec<i8,64> { return bitcast<vec<i8,64>>(x) }
fn lit() -> vec<u8,4> { return bitcast<vec<u8,4>>(16909060) }
fn zero() -> vec<u8,64> { return bitcast<vec<u8,64>>(0) }
"""
ir = expect_ok("bitcast vec/scalar", bitcast_src)
expect_ok("bitcast vec/scalar check mode", bitcast_src, check=True)
for needle in ("bitcast <16 x i32>", "to <64 x i8>",
               "bitcast <64 x i8>", "to <16 x i32>",
               "bitcast float", "to i32",
               "bitcast i32", "to float",
               "bitcast double", "to i64",
               "bitcast i64", "to <8 x i8>",
               "bitcast i32 16909060 to <4 x i8>",
               "ret <64 x i8> zeroinitializer",
               "shufflevector <16 x i32>"):
    if needle not in ir:
        FAILED.append(f"bitcast IR {needle}")
        print(f"FAIL bitcast IR missing: {needle}")
# 符号違いだけの読み替えは命令を出さない（sign 関数内に bitcast なし）
if "bitcast" in ir.split("@sign", 1)[1].split("define", 1)[0]:
    FAILED.append("bitcast sign-only emits instruction")
    print("FAIL bitcast sign-only should be a relabel")
else:
    print("ok: bitcast sign-only is a relabel (no instruction)")

# 幅違い・対象型違いは行番号付きエラー
expect_error("bitcast width mismatch vec", """
fn f(x: vec<i32,16>) -> vec<u8,32> {
    return bitcast<vec<u8,32>>(x)
}
""")
expect_error("bitcast width mismatch scalar", """
fn f(x: f32) -> u64 { return bitcast<u64>(x) }
""")
expect_error("bitcast width mismatch scalar-vec", """
fn f(x: i32) -> vec<u8,8> { return bitcast<vec<u8,8>>(x) }
""")
expect_error("bitcast needs target type", """
fn f(x: i32) -> i32 { return bitcast(x) }
""")
expect_error("bitcast ptr target", """
fn f(x: i32) -> i32 { return bitcast<ptr<i32>>(x) }
""")
expect_error("bitcast range target", """
fn f(x: i32) -> i32 { return bitcast<int<0..127>>(x) }
""")
expect_error("bitcast ptr source", """
fn f(p: ptr<i32, noalias, nonnull>) -> i32 {
    return bitcast<i32>(p)
}
""")
expect_error("bitcast literal too wide", """
fn f() -> i8 { return bitcast<i8>(300) }
""")
expect_error("bitcast float literal wide vec", """
fn f() -> vec<u8,64> { return bitcast<vec<u8,64>>(1.5) }
""")
expect_error("fn bitcast reserved", """
fn bitcast(x: i32) -> i32 { return x }
""")
try:
    compile_src("""
fn f(x: vec<i32,16>) -> vec<u8,32> {
    return bitcast<vec<u8,32>>(x)
}
""")
    FAILED.append("bitcast error line number")
    print("FAIL bitcast width mismatch should error")
except (ValueError, SyntaxError) as e:
    if "line 3" in str(e) and "512 bits" in str(e) \
            and "256 bits" in str(e):
        print(f"ok: bitcast width error has line number: {e}")
    else:
        FAILED.append("bitcast error line number")
        print(f"FAIL bitcast error line number: {e}")

if os.path.exists(CLANG):
    harness = r"""
#include <cstdint>
#include <cstdio>
#include <cstring>
extern "C" {
void pack(int, unsigned char*);
void unpack(const unsigned char*, int*);
int f2i(float);
float i2f(int);
unsigned long long d2u(double);
}
alignas(64) static unsigned char buf[64];
alignas(64) static int ibuf[16];
int main() {
    int bad = 0;
    // 4バイト broadcast + bitcast: key のバイト列が全レーンに複製
    pack(0x04030201, buf);
    for (int i = 0; i < 64; i++)
        if (buf[i] != (unsigned char)(i % 4 + 1)) bad++;
    unpack(buf, ibuf);
    for (int i = 0; i < 16; i++)
        if (ibuf[i] != 0x04030201) bad++;
    if (f2i(1.0f) != 1065353216) bad++;
    if (f2i(1.5f) != 1069547520) bad++;
    if (i2f(1065353216) != 1.0f) bad++;
    if (d2u(1.0) != 4607182418800017408ULL) bad++;
    printf(bad ? "bad %d\n" : "ok\n", bad);
    return bad != 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        with open(os.path.join(td, "h.cpp"), "w") as fh:
            fh.write(harness)
        for check in (False, True):
            ir_path = os.path.join(td, "h.ll")
            with open(ir_path, "w") as fh:
                fh.write(compile_src(bitcast_src, check=check))
            exe = os.path.join(td, "h")
            r = subprocess.run([CLANG, "-O2", "-march=native",
                                os.path.join(td, "h.cpp"), ir_path,
                                "-o", exe], capture_output=True, text=True)
            if r.returncode != 0:
                FAILED.append(f"bitcast runtime build check={check}")
                print(f"FAIL bitcast runtime build check={check}:\n"
                      f"{r.stderr}")
                continue
            r = subprocess.run([exe], capture_output=True, text=True,
                               timeout=60)
            if r.returncode != 0 or r.stdout.strip() != "ok":
                FAILED.append(f"bitcast runtime check={check}")
                print(f"FAIL bitcast runtime check={check} "
                      f"rc={r.returncode} out={r.stdout} err={r.stderr}")
            else:
                print(f"ok: bitcast runtime values check={check}")

# ---------- import ".dsrh" ヘッダ ----------
def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write(text)
    return path


def expect_import_error(name, main_path, needle):
    try:
        fns = load_program(main_path)
        Codegen(fns).generate()
    except (ValueError, SyntaxError, OSError) as e:
        if needle in str(e):
            print(f"ok (error as expected): {name}: {e}")
        else:
            FAILED.append(name)
            print(f"FAIL {name}: error lacks {needle!r}: {e}")
        return
    FAILED.append(name)
    print(f"FAIL (compiled but should error): {name}")


with tempfile.TemporaryDirectory() as td:
    _write(os.path.join(td, "lib.dsrh"),
           "const K = 41\n"
           "fn helper(x: i32) -> i32 { return x + K }\n")
    _write(os.path.join(td, "sub", "mid.dsrh"),
           'import "../lib.dsrh";\n'
           "fn mid(x: i32) -> i32 { return helper(x) * 2 }\n")
    # 相対解決・入れ子・重複 import（./ 経由でも1回だけ）・
    # セミコロン有無の両方・const の共有
    main_path = _write(
        os.path.join(td, "main.dsr"),
        'import "lib.dsrh";\n'
        'import "./lib.dsrh"\n'
        'import "sub/mid.dsrh";\n'
        "fn main_fn(x: i32) -> i32 { return mid(x) + helper(0) }\n")
    try:
        ir = Codegen(load_program(main_path)).generate()
        if ir.count("@helper(") >= 1 and \
                ir.count("define weak_odr dso_local noundef i32 @helper") == 1 and \
                "@mid" in ir and "@main_fn" in ir:
            print("ok: import relative/nested/dedup")
        else:
            FAILED.append("import relative/nested/dedup")
            print("FAIL import relative/nested/dedup: defines missing")
    except Exception as e:  # noqa: BLE001
        FAILED.append("import relative/nested/dedup")
        print(f"FAIL import relative/nested/dedup: {e}")

    # カレントディレクトリに依存しない（絶対パスで開けば相対解決は
    # import するファイル基準）
    cwd = os.getcwd()
    try:
        os.chdir(tempfile.gettempdir())
        Codegen(load_program(os.path.abspath(main_path))).generate()
        print("ok: import resolution is cwd-independent")
    except Exception as e:  # noqa: BLE001
        FAILED.append("import cwd-independent")
        print(f"FAIL import cwd-independent: {e}")
    finally:
        os.chdir(cwd)

    # ダイヤモンド: 共通ヘッダは1回だけ入る
    _write(os.path.join(td, "common.dsrh"),
           "fn common() -> i32 { return 7 }\n")
    _write(os.path.join(td, "left.dsrh"),
           'import "common.dsrh";\n'
           "fn left() -> i32 { return common() + 1 }\n")
    _write(os.path.join(td, "right.dsrh"),
           'import "common.dsrh";\n'
           "fn right() -> i32 { return common() + 2 }\n")
    dia = _write(os.path.join(td, "dia.dsr"),
                 'import "left.dsrh";\nimport "right.dsrh";\n'
                 "fn dia() -> i32 { return left() + right() }\n")
    try:
        ir = Codegen(load_program(dia)).generate()
        if ir.count("define weak_odr dso_local noundef i32 @common") == 1:
            print("ok: import diamond included once")
        else:
            FAILED.append("import diamond")
            print("FAIL import diamond: common defined more than once")
    except Exception as e:  # noqa: BLE001
        FAILED.append("import diamond")
        print(f"FAIL import diamond: {e}")

    # 循環・自己 import
    _write(os.path.join(td, "a.dsrh"),
           'import "b.dsrh";\nfn fa() -> i32 { return 1 }\n')
    _write(os.path.join(td, "b.dsrh"),
           'import "a.dsrh";\nfn fb() -> i32 { return 2 }\n')
    expect_import_error(
        "import circular",
        _write(os.path.join(td, "cyc.dsr"),
               'import "a.dsrh";\nfn m() -> i32 { return fa() }\n'),
        "circular import: cyc.dsr -> a.dsrh -> b.dsrh -> a.dsrh")
    _write(os.path.join(td, "self.dsrh"),
           'import "self.dsrh";\nfn fs() -> i32 { return 1 }\n')
    expect_import_error(
        "import self circular",
        _write(os.path.join(td, "selfmain.dsr"),
               'import "self.dsrh";\nfn m() -> i32 { return fs() }\n'),
        "circular import")

    # 欠落・拡張子・配置・文法
    expect_import_error(
        "import missing file",
        _write(os.path.join(td, "miss.dsr"),
               'import "nope.dsrh";\nfn m() -> i32 { return 1 }\n'),
        "cannot import 'nope.dsrh'")
    expect_import_error(
        "import non-dsrh",
        _write(os.path.join(td, "ext.dsr"),
               'import "lib.dsr";\nfn m() -> i32 { return 1 }\n'),
        "must be a .dsrh header")
    expect_import_error(
        "import inside function",
        _write(os.path.join(td, "inner.dsr"),
               'fn m() -> i32 {\n    import "lib.dsrh";\n'
               "    return 1\n}\n"),
        "only allowed at the top level")
    expect_import_error(
        "import needs string",
        _write(os.path.join(td, "nostr.dsr"),
               "import lib\nfn m() -> i32 { return 1 }\n"),
        "import needs a string path")

    # 同名関数・同名 const の衝突（両方の定義位置が出る）
    expect_import_error(
        "import duplicate function",
        _write(os.path.join(td, "dupfn.dsr"),
               'import "lib.dsrh";\n'
               "fn helper(x: i32) -> i32 { return x }\n"),
        "duplicate function helper")
    expect_import_error(
        "import duplicate const",
        _write(os.path.join(td, "dupconst.dsr"),
               'import "lib.dsrh";\nconst K = 1\n'
               "fn m() -> i32 { return K }\n"),
        "duplicate const K")

    # ヘッダ内のエラーはヘッダのファイル名と行番号で出る
    _write(os.path.join(td, "bad.dsrh"),
           "fn ok_fn() -> i32 { return 1 }\n"
           "fn bad_fn() -> i32 { return missing_var }\n")
    expect_import_error(
        "import header error location",
        _write(os.path.join(td, "badmain.dsr"),
               'import "bad.dsrh";\nfn m() -> i32 { return ok_fn() }\n'),
        "bad.dsrh: line 2")

    # 実行時: ヘッダ越しの値が通常版・--check 版とも一致
    if os.path.exists(CLANG):
        harness = (
            "#include <cstdio>\n"
            'extern "C" int main_fn(int);\n'
            "int main() {\n"
            "    int bad = 0;\n"
            "    if (main_fn(0) != 123) bad++;\n"   # (0+41)*2 + 41
            "    if (main_fn(1) != 125) bad++;\n"
            '    printf(bad ? "bad %d\\n" : "ok\\n", bad);\n'
            "    return bad != 0;\n}\n")
        _write(os.path.join(td, "h.cpp"), harness)
        for check in (False, True):
            ir_path = os.path.join(td, "h.ll")
            with open(ir_path, "w") as fh:
                fh.write(Codegen(load_program(main_path),
                                 check=check).generate())
            exe = os.path.join(td, "h")
            r = subprocess.run([CLANG, "-O2", "-march=native",
                                os.path.join(td, "h.cpp"), ir_path,
                                "-o", exe], capture_output=True, text=True)
            if r.returncode != 0:
                FAILED.append(f"import runtime build check={check}")
                print(f"FAIL import runtime build check={check}:\n"
                      f"{r.stderr}")
                continue
            r = subprocess.run([exe], capture_output=True, text=True,
                               timeout=60)
            if r.returncode != 0 or r.stdout.strip() != "ok":
                FAILED.append(f"import runtime check={check}")
                print(f"FAIL import runtime check={check} "
                      f"rc={r.returncode} out={r.stdout} err={r.stderr}")
            else:
                print(f"ok: import runtime values check={check}")

# 文字列リテラルは ptr<u8>（i32 へは返せない）。
# 文字列ソースからの import は案内エラー
expect_error("string literal as i32",
             'fn f() -> i32 { return "x" }\n')
expect_error("import from source string",
             'import "lib.dsrh";\nfn f() -> i32 { return 1 }\n')

# stdlib.dsrh と examples の import 例が読めること
_here = os.path.dirname(os.path.abspath(__file__))
try:
    _names = [fn.value[0] for fn in load_program(
        os.path.join(_here, "examples", "stdlib_import.dsr"))]
    _shim = [fn.value[0] for fn in load_program(
        os.path.join(_here, "examples", "stdlib_search_sort.dsr"))]
    if "sort_and_find" in _names and "introsort_i32" in _names and \
            "lower_bound_i32" in _names and \
            "stalin_sort_i32" in _shim and len(_shim) == 23:
        print(f"ok: stdlib.dsrh via examples "
              f"(import example {len(_names)} fns, shim {len(_shim)} fns)")
    else:
        FAILED.append("stdlib.dsrh examples")
        print(f"FAIL stdlib.dsrh examples: {_names} / {_shim}")
except Exception as e:  # noqa: BLE001
    FAILED.append("stdlib.dsrh examples")
    print(f"FAIL stdlib.dsrh examples: {e}")

# find_bytes / count_utf8_chars（stdlib バイト列）: 境界ケースを
# std::string::find と完全一致照合。h には詰め物128バイトを確保
if os.path.exists(CLANG):
    with tempfile.TemporaryDirectory() as _td:
        _src = os.path.join(_td, "fb.dsr")
        with open(_src, "w") as _f:
            _f.write('import "stdlib.dsrh";\n'
                     'fn t_find(h: ptr<u8, noalias, nonnull>,'
                     ' n: int<0..16777216>,'
                     ' needle: ptr<u8, noalias, nonnull>,'
                     ' m: int<0..64>) -> i32 {'
                     ' return find_bytes(h, n, needle, m) }\n'
                     'fn t_count(h: ptr<u8, noalias, nonnull>,'
                     ' n: int<0..16777216>) -> i32 {'
                     ' return count_utf8_chars(h, n) }\n')
        _ll = os.path.join(_td, "fb.ll")
        with open(_ll, "w") as _f:
            _f.write(Codegen(load_program(_src)).generate())
        _cpp = os.path.join(_td, "fb.cpp")
        with open(_cpp, "w") as _f:
            _f.write(r"""
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
extern "C" int32_t t_find(const uint8_t*, int32_t, const uint8_t*, int32_t);
extern "C" int32_t t_count(const uint8_t*, int32_t);
static int bad = 0;
int main() {
    std::vector<std::pair<std::string, std::string>> cases = {
        {"", ""}, {"a", ""}, {"", "a"}, {"a", "a"}, {"a", "b"},
        {"abc", "abcd"}, {"hello dragster world", "dragster"},
        {"dragster", "dragster"}, {"aaaaaaaaaaaaaaaa", "aaaa"},
        {"ababababab", "babab"}, {"xyz", "q"}, {"abcabcabc", "cabcab"}};
    std::string big(100000, 'x'); big.replace(99990, 8, "dragster");
    cases.push_back({big, "dragster"});
    cases.push_back({std::string(100000, 'a'), "aaaaab"});
    std::string per; for (int i = 0; i < 50000; i++) per += "ab";
    cases.push_back({per, "bababa"});
    std::string t200(200, 'y'); t200.replace(192, 8, "dragster");
    cases.push_back({t200, "dragster"});
    std::string t64(64, 'y'); t64.replace(56, 8, "dragster");
    cases.push_back({t64, "dragster"});
    std::string t65(65, 'y'); t65.replace(57, 8, "dragster");
    cases.push_back({t65, "dragster"});
    std::string nd64(64, 'z'); std::string t500(500, 'y');
    t500.replace(400, 64, nd64); cases.push_back({t500, nd64});
    for (size_t ci = 0; ci < cases.size(); ci++) {
        auto& [h, nd] = cases[ci];
        std::vector<uint8_t> buf(h.size() + 128, 0);
        memcpy(buf.data(), h.data(), h.size());
        int got = t_find(buf.data(), (int)h.size(),
                         (const uint8_t*)nd.data(), (int)nd.size());
        int want = nd.empty() ? 0
            : (h.find(nd) == std::string::npos ? -1 : (int)h.find(nd));
        if (got != want) {
            printf("FAIL case%zu got %d want %d\n", ci, got, want);
            bad = 1;
        }
    }
    auto cnt = [](const std::string& s) {
        std::vector<uint8_t> b(s.size() + 128, 0);
        memcpy(b.data(), s.data(), s.size());
        return t_count(b.data(), (int)s.size());
    };
    if (cnt("") != 0 || cnt("hello") != 5) bad = 1;
    std::string jp = "\xe3\x81\x93\xe3\x82\x93\xe3\x81\xab"
                     "\xe3\x81\xa1\xe3\x81\xaf";
    if (cnt(jp) != 5) bad = 1;
    std::string lng; for (int i = 0; i < 10000; i++) lng += jp.substr(0, 3);
    if (cnt(lng) != 10000) bad = 1;
    std::string tail(100, 'a'); tail += jp.substr(0, 3);
    if (cnt(tail) != 101) bad = 1;
    printf(bad ? "bad\n" : "ok\n");
    return bad;
}
""")
        _exe = os.path.join(_td, "fb")
        _r = subprocess.run([CLANG, "-O2", "-march=native", _ll, _cpp,
                             "-o", _exe], capture_output=True, text=True)
        if _r.returncode != 0:
            FAILED.append("find_bytes build")
            print(f"FAIL find_bytes build: {_r.stderr[-400:]}")
        else:
            _r = subprocess.run([_exe], capture_output=True, text=True)
            if _r.returncode == 0:
                print("ok: find_bytes / count_utf8_chars runtime")
            else:
                FAILED.append("find_bytes runtime")
                print(f"FAIL find_bytes runtime: {_r.stdout} {_r.stderr}")


# --- @acc(N) / @multiple(N) / readonly・writeonly / hsum警告 ---
ACC_SRC = """
fn dot_acc(a: ptr<f32, noalias, nonnull, align=64>,
           b: ptr<f32, noalias, nonnull, align=64>,
           n: int<0..1048576>) -> f32 {
    sum: f32 = 0.0
    @acc(4)
    for i in 0..n { sum += a[i] * b[i] }
    return sum
}
fn sum_acc_incl(a: ptr<i32, noalias, nonnull, align=64>,
                n: int<0..1048576>) -> i32 {
    sum: i32 = 100
    @acc(3)
    for i in 0..=n { sum += a[i] }
    return sum
}
fn dot_vec_acc_mult(a: ptr<f32, noalias, nonnull, align=64>,
                    b: ptr<f32, noalias, nonnull, align=64>,
                    n: int<0..1048576>) -> f32<fast> {
    acc: vec<f32,16> = 0.0
    @acc(4)
    @multiple(4)
    for k in 0..n / 16 {
        acc = fma(vload16(a, k * 16), vload16(b, k * 16), acc)
    }
    return hsum(acc)
}
fn sum_mult(a: ptr<f32, noalias, nonnull, align=64>,
            n: int<0..1048576>) -> f32<fast> {
    sum: f32<fast> = 0.0
    @multiple(16)
    @simd
    for i in 0..n { sum += a[i] }
    return sum
}
"""
ir = expect_ok("@acc/@multiple source", ACC_SRC)
expect_ok("@acc/@multiple source --check", ACC_SRC, check=True)
if "llvm.assume" in ir:
    print("ok: @multiple becomes llvm.assume")
else:
    FAILED.append("@multiple assume")
    print("FAIL @multiple assume not in IR")
# @multiple(4) + @acc(4) は端数ループを出さない:
# dot_vec_acc_mult 内の for.header はメイン1つだけ
import re as _re
_fn = ir.split("@dot_vec_acc_mult")[1].split("define ")[0]
if len(_re.findall(r"for\.header\d+:", _fn)) == 1:
    print("ok: @acc+@multiple drops remainder loop")
else:
    FAILED.append("@acc+@multiple remainder")
    print("FAIL @acc+@multiple remainder loop still present")
_ACC_BASE = ("fn f(a: ptr<f32, noalias, nonnull, align=64>, "
             "n: int<0..1024>) -> f32 { sum: f32 = 0.0\n %s\n"
             " return sum }")
expect_error("@acc with @simd", _ACC_BASE % (
    "@acc(4)\n @simd\n for i in 0..n { sum += a[i] }"))
expect_error("@acc with @parallel", _ACC_BASE % (
    "@acc(4)\n @parallel\n for i in 0..n { sum += a[i] }"))
expect_error("@acc two statements", _ACC_BASE % (
    "@acc(4)\n for i in 0..n { sum += a[i]\n sum += a[i] }"))
expect_error("@acc reads accumulator", _ACC_BASE % (
    "@acc(4)\n for i in 0..n { sum += sum + a[i] }"))
expect_error("@acc range accumulator",
             "fn f(a: ptr<i32, noalias, nonnull, align=64>, "
             "n: int<0..1024>) -> i32 { sum: int<0..100> = 0\n"
             " @acc(4)\n for i in 0..n { sum += a[i] }\n"
             " return sum }")
expect_error("@acc(0)", _ACC_BASE % (
    "@acc(0)\n for i in 0..n { sum += a[i] }"))
expect_error("@acc(17)", _ACC_BASE % (
    "@acc(17)\n for i in 0..n { sum += a[i] }"))
expect_error("@multiple without arg", _ACC_BASE % (
    "@multiple\n for i in 0..n { sum += a[i] }"))
expect_error("@multiple(3) not power of two", _ACC_BASE % (
    "@multiple(3)\n for i in 0..n { sum += a[i] }"))
expect_error("@acc on fn",
             "@acc(4)\n" + _ACC_BASE % "for i in 0..n { sum += a[i] }")
expect_ok("@acc default count", _ACC_BASE % (
    "@acc\n for i in 0..n { sum += a[i] }"))
expect_ok("@acc assign form", _ACC_BASE % (
    "@acc(2)\n for i in 0..n { sum = a[i] + sum }"))

# readonly / writeonly のアクセス整合
expect_error("write through readonly (mut-less)",
             "fn f(x: ptr<f32, noalias, nonnull, align=64>) -> void "
             "{ x[0] = 1.0 }")
expect_error("write through derived readonly",
             "fn f(w: ptr<f32, noalias, nonnull, align=64>, "
             "r: int<0..16>, c: int<0..16>) -> void "
             "{ wr = w + r * c\n wr[0] = 1.0 }")
expect_error("read from writeonly",
             "fn f(x: ptr<f32, noalias, nonnull, align=64, writeonly>)"
             " -> f32 { return x[0] }")
expect_ok("write to writeonly",
          "fn f(x: ptr<f32, noalias, nonnull, align=64, writeonly>)"
          " -> void { x[0] = 1.0 }")
expect_error("readonly passed to mut param",
             "fn g(y: ptr<f32, noalias, nonnull, align=64, mut>)"
             " -> void { y[0] = 1.0 }\n"
             "fn f(x: ptr<f32, noalias, nonnull, align=64>) -> void "
             "{ g(x) }")
expect_error("vstore to readonly",
             "fn f(y: ptr<f32, noalias, nonnull, align=64>, "
             "v: vec<f32,16>) -> void { vstore(y, 0, v) }")
ir = expect_ok("explicit readonly",
               "fn f(x: ptr<f32, noalias, nonnull, align=64, "
               "readonly>) -> f32 { return x[0] }")
if ir.count("readonly") == 1:
    print("ok: readonly attribute not duplicated")
else:
    FAILED.append("readonly duplicate")
    print(f"FAIL readonly count={ir.count('readonly')}")

# fast前提なし float hsum/hmin は警告、fast ありは無警告
ir = expect_ok("hsum plain warns",
               "fn f(v: vec<f32,16>) -> f32 { return hsum(v) }")
if "without fast-math premise is sequential" in ir:
    print("ok: hsum plain warning in IR")
else:
    FAILED.append("hsum plain warning")
    print("FAIL hsum plain warning missing")
ir = expect_ok("hsum fast no warning",
               "fn f(v: vec<f32,16>) -> f32<fast> { return hsum(v) }")
if "without fast-math premise" not in ir:
    print("ok: hsum fast no warning")
else:
    FAILED.append("hsum fast warning")
    print("FAIL hsum fast should not warn")

# 実行時: @acc の値（端数含む）と @multiple 違反の --check abort
if os.path.exists(CLANG):
    _harness = r"""
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <initializer_list>
extern "C" {
float dot_acc(const float*, const float*, int);
int sum_acc_incl(const int*, int);
float dot_vec_acc_mult(const float*, const float*, int);
float sum_mult(const float*, int);
}
static float a[65536] __attribute__((aligned(64)));
static float b[65536] __attribute__((aligned(64)));
static int ia[65536] __attribute__((aligned(64)));
int main(int argc, char** argv) {
    unsigned s = 999;
    for (int i = 0; i < 65536; i++) {
        s = s * 1664525u + 1013904223u;
        a[i] = (s >> 8) / 16777216.0f - 0.5f;
    }
    for (int i = 0; i < 65536; i++) {
        s = s * 1664525u + 1013904223u;
        b[i] = (s >> 8) / 16777216.0f - 0.5f;
        ia[i] = (int)(s >> 24) - 128;
    }
    if (argc > 1 && std::strcmp(argv[1], "badmult") == 0) {
        printf("%f\n", sum_mult(a, 100));  // 16の倍数でない
        return 0;
    }
    for (int n : {0, 1, 3, 4, 5, 17, 64, 1000, 65536}) {
        double ref = 0;
        for (int i = 0; i < n; i++) ref += (double)a[i] * b[i];
        if (std::fabs(dot_acc(a, b, n) - ref) >
                1e-3 + 1e-4 * std::fabs(ref)) {
            printf("FAIL dot_acc n=%d\n", n);
            return 1;
        }
        long long r2 = 100;
        for (int i = 0; i <= n && i < 65536; i++) r2 += ia[i];
        if (n < 65536 && sum_acc_incl(ia, n) != r2) {
            printf("FAIL sum_acc_incl n=%d\n", n);
            return 1;
        }
        if (n % 64 == 0 && n > 0 &&
                std::fabs(dot_vec_acc_mult(a, b, n) - ref) >
                    1e-3 + 1e-4 * std::fabs(ref)) {
            printf("FAIL dot_vec_acc_mult n=%d\n", n);
            return 1;
        }
        if (n % 16 == 0) {
            double r3 = 0;
            for (int i = 0; i < n; i++) r3 += a[i];
            if (std::fabs(sum_mult(a, n) - r3) >
                    1e-3 + 1e-4 * std::fabs(r3)) {
                printf("FAIL sum_mult n=%d\n", n);
                return 1;
            }
        }
    }
    printf("ok\n");
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        with open(os.path.join(td, "harness.cpp"), "w") as f:
            f.write(_harness)
        for check in (False, True):
            ir_path = os.path.join(td, "acc.ll")
            with open(ir_path, "w") as f:
                f.write(compile_src(ACC_SRC, check=check))
            exe = os.path.join(td, "acc_test")
            r = subprocess.run(
                [CLANG, "-O2", "-march=native",
                 os.path.join(td, "harness.cpp"), ir_path, "-o", exe],
                capture_output=True, text=True)
            if r.returncode != 0:
                FAILED.append(f"@acc runtime build check={check}")
                print(f"FAIL @acc build check={check}:\n{r.stderr}")
                continue
            r = subprocess.run([exe], capture_output=True, text=True,
                               timeout=60)
            if r.returncode != 0 or r.stdout.strip() != "ok":
                FAILED.append(f"@acc runtime check={check}")
                print(f"FAIL @acc runtime check={check} "
                      f"rc={r.returncode} out={r.stdout} err={r.stderr}")
            else:
                print(f"ok: @acc/@multiple runtime values check={check}")
            if check:
                r = subprocess.run([exe, "badmult"],
                                   capture_output=True, text=True,
                                   timeout=60)
                if r.returncode == 0 or "@multiple(16)" not in (
                        r.stdout + r.stderr):
                    FAILED.append("@multiple check abort")
                    print(f"FAIL @multiple check abort rc={r.returncode} "
                          f"out={r.stdout} err={r.stderr}")
                else:
                    print("ok: --check aborts on @multiple violation")


# ---- 単体動作 第1段: extern fn / main / 文字列リテラル ----
HELLO_SRC = (
    'extern fn puts(s: ptr<u8>) -> i32\n'
    'extern fn printf(fmt: ptr<u8>, ...) -> i32\n'
    'fn main(argc: i32, argv: ptr<ptr<u8>>) -> i32 {\n'
    '    puts("hello, Dragster")\n'
    '    printf("argc=%d argv[0]=%s\\n", argc, argv[0])\n'
    '    return 0\n'
    '}\n')
_ir = expect_ok("extern/main/string IR", HELLO_SRC)
for _needle in ("declare i32 @puts(ptr readonly)",
                "declare i32 @printf(ptr readonly, ...)",
                '@.str.0 = private unnamed_addr constant '
                '[16 x i8] c"hello, Dragster\\00", align 1',
                "define dso_local noundef i32 @main(",
                "call i32 (ptr, ...) @printf("):
    if _needle not in _ir:
        FAILED.append(f"hello IR { _needle }")
        print(f"FAIL hello IR missing: {_needle}")
    else:
        print(f"ok: hello IR has {_needle[:48]}")
# 同内容リテラルは定数を共有する
_ir = compile_src(
    'extern fn puts(s: ptr<u8>) -> i32\n'
    'fn main() -> i32 { puts("same")\n puts("same")\n return 0 }\n')
if _ir.count("@.str.") == 3 and _ir.count("constant [5 x i8]") == 1:
    print("ok: identical string literals share one constant")
else:
    FAILED.append("string literal dedupe")
    print(f"FAIL string literal dedupe:\n{_ir}")
# main の末尾 return なしは 0 を返す（C準拠）
_ir = compile_src('fn main() -> i32 { x = 1 }\n')
if "ret i32 0" in _ir:
    print("ok: main fallthrough returns 0")
else:
    FAILED.append("main fallthrough")
    print("FAIL main fallthrough")
for _name, _src in [
        ("string to mut decl",
         'fn f() -> i32 { s: ptr<u8, mut> = "hi"\n return s[0] }\n'),
        ("write through string",
         'fn f() -> i32 { s = "hi"\n s[0] = 65\n return 0 }\n'),
        ("bad main return", 'fn main() -> void { }\n'),
        ("bad main params",
         'fn main(x: i32) -> i32 { return x }\n'),
        ("extern vec param",
         'extern fn f(v: vec<f32, 4>) -> i32\n'
         'fn g() -> i32 { return 0 }\n'),
        ("extern range param",
         'extern fn f(x: int<0..9>) -> i32\n'
         'fn g() -> i32 { return 0 }\n'),
        ("extern duplicate definition",
         'extern fn f() -> i32\nfn f() -> i32 { return 0 }\n'),
        ("extern main",
         'extern fn main() -> i32\nfn g() -> i32 { return 0 }\n'),
        ("variadic too few args",
         'extern fn printf(fmt: ptr<u8>, ...) -> i32\n'
         'fn main() -> i32 { printf()\n return 0 }\n'),
        ("bad string escape",
         'fn f() -> i32 { s = "a\\q"\n return s[0] }\n')]:
    expect_error(_name, _src)

# examples/hello.dsr を dragster.py -> clang で単体実行（通常/--check）
_CLANG_C = shutil.which("clang") or "/usr/lib/llvm-23/bin/clang"
if os.path.exists(_CLANG_C):
    with tempfile.TemporaryDirectory() as td:
        for check in (False, True):
            ll = os.path.join(td, "hello.ll")
            exe = os.path.join(td, "hello")
            cmd = [sys.executable,
                   os.path.join(_here, "dragster.py")]
            if check:
                cmd.append("--check")
            cmd += [os.path.join(_here, "examples", "hello.dsr"), ll]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                FAILED.append(f"hello.dsr compile check={check}")
                print(f"FAIL hello.dsr compile check={check}: "
                      f"{r.stderr}")
                continue
            r = subprocess.run([_CLANG_C, ll, "-o", exe],
                               capture_output=True, text=True)
            if r.returncode != 0:
                FAILED.append(f"hello.dsr link check={check}")
                print(f"FAIL hello.dsr link check={check}: "
                      f"{r.stderr}")
                continue
            r = subprocess.run([exe, "a", "b"],
                               capture_output=True, text=True,
                               timeout=60)
            if r.returncode != 0 \
                    or "hello, Dragster" not in r.stdout \
                    or "argc=3" not in r.stdout \
                    or f"argv[0]={exe}" not in r.stdout:
                FAILED.append(f"hello.dsr run check={check}")
                print(f"FAIL hello.dsr run check={check} "
                      f"rc={r.returncode} out={r.stdout}")
            else:
                print(f"ok: examples/hello.dsr standalone "
                      f"check={check}")
        # 可変長昇格・文字列添字・宣言・escape の実行時値
        src = (
            'extern fn printf(fmt: ptr<u8>, ...) -> i32\n'
            'fn main() -> i32 {\n'
            '    s: ptr<u8> = "A\\x42\\tC"\n'
            '    x: f32 = 1.5\n'
            '    b: u8 = 3\n'
            '    printf("%d %d %f %d %s\\n", s[0], s[1], x, b, s)\n'
            '    return 7\n'
            '}\n')
        for check in (False, True):
            ll = os.path.join(td, "promo.ll")
            exe = os.path.join(td, "promo")
            with open(ll, "w") as f:
                f.write(compile_src(src, check=check))
            r = subprocess.run([_CLANG_C, ll, "-o", exe],
                               capture_output=True, text=True)
            if r.returncode != 0:
                FAILED.append(f"variadic promotion build {check}")
                print(f"FAIL variadic promotion build: {r.stderr}")
                continue
            r = subprocess.run([exe], capture_output=True,
                               text=True, timeout=60)
            if r.returncode != 7 \
                    or r.stdout != "65 66 1.500000 3 AB\tC\n":
                FAILED.append(f"variadic promotion run {check}")
                print(f"FAIL variadic promotion check={check} "
                      f"rc={r.returncode} out={r.stdout!r}")
            else:
                print(f"ok: variadic promotion/string values "
                      f"check={check}")


# --- 対象LLVM版 --llvm-version（古い clang 対応） ---
# captures(none) は LLVM 21 以降のみ（20以下は nocapture）、
# range(i32 ...) 属性は LLVM 19 以降のみ（18は llvm.assume 代替）。
_LLVM_SRC = """
@pure
fn pick(a: ptr<f32, noalias, nonnull, align=64>,
        n: int<2..9>) -> int<0..9> {
    return n
}
fn caller(a: ptr<f32, noalias, nonnull, align=64>,
          n: int<2..9>) -> i32 {
    return pick(a, n)
}
"""
for _v, _cap, _range in [(18, "nocapture", False),
                         (19, "nocapture", True),
                         (20, "nocapture", True),
                         (21, "captures(none)", True)]:
    _ir = expect_ok(f"llvm-version {_v}", _LLVM_SRC, llvm_version=_v)
    _other = "captures(none)" if _cap == "nocapture" else "nocapture"
    if _cap in _ir and _other not in _ir \
            and (("range(i32" in _ir) == _range) \
            and "memory(read)" in _ir:
        print(f"ok: llvm-version {_v} attribute spelling")
    else:
        FAILED.append(f"llvm-version {_v} spelling")
        print(f"FAIL llvm-version {_v} spelling")
# 18では範囲前提を assume で補う（引数の下限・上限、戻り値の両端）
_ir18 = compile_src(_LLVM_SRC, llvm_version=18)
if "icmp sge i32 %n, 2" in _ir18 and "icmp sle i32 %n, 9" in _ir18 \
        and "icmp sge i32 %call" in _ir18 \
        and "icmp sle i32 %call" in _ir18:
    print("ok: llvm-version 18 range premise via assume")
else:
    FAILED.append("llvm-version 18 assume")
    print("FAIL llvm-version 18 assume")
expect_error("llvm-version 17 unsupported", _LLVM_SRC, llvm_version=17)
# clang --version の版判定（Ubuntu/Debian/素の形式）
if parse_clang_version("Ubuntu clang version 23.1.8 (++2026)") == 23 \
        and parse_clang_version("Debian clang version 18.1.3") == 18 \
        and parse_clang_version("clang version 19.1.0") == 19 \
        and parse_clang_version("gcc version 13") is None:
    print("ok: parse clang version")
else:
    FAILED.append("parse clang version")
    print("FAIL parse clang version")
# hello/lev を --llvm-version=18 で生成し、18で読めない書き方が
# 残っていないことを照合する。clang-18 があれば実機でも通す。
_CLANG18 = shutil.which("clang-18") or "/usr/lib/llvm-18/bin/clang"
with tempfile.TemporaryDirectory() as td:
    for _name in ("hello", "lev"):
        _ll = os.path.join(td, f"{_name}18.ll")
        _r = subprocess.run(
            [sys.executable, os.path.join(_here, "dragster.py"),
             "--llvm-version=18",
             os.path.join(_here, "examples", f"{_name}.dsr"), _ll],
            capture_output=True, text=True)
        if _r.returncode != 0:
            FAILED.append(f"{_name} llvm-version=18 generate")
            print(f"FAIL {_name} llvm-version=18: {_r.stderr}")
            continue
        with open(_ll) as _f:
            _ir = _f.read()
        if "captures(" not in _ir and "range(i32" not in _ir \
                and "nocapture" in _ir:
            print(f"ok: {_name}.dsr llvm-version=18 syntax")
        else:
            FAILED.append(f"{_name} llvm-version=18 syntax")
            print(f"FAIL {_name} llvm-version=18 syntax")
        if os.path.exists(_CLANG18):
            if _name == "hello":
                _exe = os.path.join(td, "hello18")
                _r = subprocess.run([_CLANG18, _ll, "-o", _exe],
                                    capture_output=True, text=True)
                if _r.returncode == 0:
                    _r = subprocess.run([_exe, "a"], capture_output=True,
                                        text=True, timeout=60)
                if _r.returncode == 0 \
                        and "hello, Dragster" in _r.stdout \
                        and "argc=2" in _r.stdout:
                    print("ok: hello.dsr with clang-18")
                else:
                    FAILED.append("hello clang-18")
                    print(f"FAIL hello clang-18 rc={_r.returncode} "
                          f"out={_r.stdout} err={_r.stderr}")
            else:
                _r = subprocess.run(
                    [_CLANG18, "-O2", "-c", _ll,
                     "-o", os.path.join(td, "lev18.o")],
                    capture_output=True, text=True)
                if _r.returncode == 0:
                    print("ok: lev.dsr with clang-18")
                else:
                    FAILED.append("lev clang-18")
                    print(f"FAIL lev clang-18: {_r.stderr}")
    # CLI の不正な版指定はエラーで止まる
    for _bad in ("--llvm-version=17", "--llvm-version=abc"):
        _r = subprocess.run(
            [sys.executable, os.path.join(_here, "dragster.py"), _bad,
             os.path.join(_here, "examples", "hello.dsr"),
             os.path.join(td, "bad.ll")],
            capture_output=True, text=True)
        if _r.returncode != 0 and "llvm-version" in _r.stderr:
            print(f"ok: CLI rejects {_bad}")
        else:
            FAILED.append(f"CLI {_bad}")
            print(f"FAIL CLI {_bad} rc={_r.returncode} err={_r.stderr}")


# --- Windows（MSVCターゲット clang）対応 ---
# 実機ビルド・実行は .github/workflows/windows.yml（windows-latest
# で hello / lev）。ここでは OS に依らない分岐を照合する。
_win_flags = _driver_link_flags(True, [], True)
_win_user_ld = _driver_link_flags(True, ["-fuse-ld=link"], True)
_lin_flags = _driver_link_flags(False, [], True)
_win_gxx_flags = _driver_link_flags(True, [], False)
if "-flto" in _win_flags and "-fuse-ld=lld" in _win_flags \
        and "-pthread" not in _win_flags \
        and "-fuse-ld=lld" not in _win_user_ld \
        and "-pthread" in _lin_flags \
        and "-fuse-ld=lld" not in _lin_flags \
        and "-flto" not in _win_gxx_flags \
        and "-pthread" not in _win_gxx_flags:
    print("ok: windows link flags (lld for -flto, no -pthread, "
          "user -fuse-ld= wins)")
else:
    FAILED.append("windows link flags")
    print(f"FAIL windows link flags: {_win_flags} {_win_user_ld} "
          f"{_lin_flags} {_win_gxx_flags}")
if _driver_output_path("hello", True) == "hello.exe" \
        and _driver_output_path("hello.exe", True) == "hello.exe" \
        and _driver_output_path("hello.dll", True) == "hello.dll" \
        and _driver_output_path(os.path.join("out", "hello"), True) \
            == os.path.join("out", "hello.exe") \
        and _driver_output_path("hello", False) == "hello":
    print("ok: windows -o without extension gets .exe")
else:
    FAILED.append("windows output path")
    print("FAIL windows output path")
if _driver_is_windows("x86_64-pc-windows-msvc19.33.0", "linux") \
        and _driver_is_windows("x86_64-pc-windows-gnu", "linux") \
        and _driver_is_windows("x86_64-pc-linux-gnu", "win32") \
        and not _driver_is_windows("x86_64-pc-linux-gnu", "linux") \
        and _extra_target_arg(
            ["-Ifoo", "--target=x86_64-pc-windows-msvc"]) \
            == "x86_64-pc-windows-msvc":
    print("ok: windows detection from triple / host")
else:
    FAILED.append("windows detection")
    print("FAIL windows detection")
# .ll の triple は指定通り・datalayout なし・Linux 固定でない。
# 空指定では triple 自体を書かない。不正な triple はエラー。
_WIN_SRC = "fn f(x: i32) -> i32 { return x + 1 }\n"
_ir_win = compile_src(
    _WIN_SRC, target_triple="x86_64-pc-windows-msvc19.33.0")
_ir_none = compile_src(_WIN_SRC, target_triple="")
if 'target triple = "x86_64-pc-windows-msvc19.33.0"' in _ir_win \
        and "target datalayout" not in _ir_win \
        and "linux" not in _ir_win \
        and "target triple" not in _ir_none \
        and "target datalayout" not in _ir_none:
    print("ok: target triple in .ll (no datalayout, not linux-fixed)")
else:
    FAILED.append("target triple in .ll")
    print("FAIL target triple in .ll")
expect_error("bad target triple", _WIN_SRC,
             target_triple='x" ; evil')
# --target-triple=（空）は省略指定として次の引数を食わない
_out, _inputs, _opts, _tv = _parse_driver_args(
    ["--target-triple=", "-o", "hello", "hello.dsr"])
if _opts["target_triple"] == "" and _inputs == ["hello.dsr"]:
    print("ok: driver --target-triple= omits triple")
else:
    FAILED.append("driver --target-triple=")
    print(f"FAIL driver --target-triple=: {_opts} {_inputs}")
# 実効 triple を優先して聞く（MSVC の版数付き triple でないと
# -Woverride-module 警告が出るため）。偽 clang で照合する。
if os.name != "nt":
    with tempfile.TemporaryDirectory() as td:
        _fake = os.path.join(td, "fake-clang")
        with open(_fake, "w") as _f:
            _f.write(
                "#!/bin/sh\n"
                "for a in \"$@\"; do\n"
                "  if [ \"$a\" = -print-effective-triple ]; then\n"
                "    echo x86_64-pc-windows-msvc19.33.0; exit 0; fi\n"
                "  if [ \"$a\" = -print-target-triple ]; then\n"
                "    echo x86_64-pc-windows-msvc; exit 0; fi\n"
                "done\n"
                "echo 'clang version 19.1.0'\n")
        os.chmod(_fake, 0o755)
        if detect_target_triple(_fake) \
                == "x86_64-pc-windows-msvc19.33.0":
            print("ok: detect effective target triple")
        else:
            FAILED.append("detect effective triple")
            print("FAIL detect effective triple: "
                  f"{detect_target_triple(_fake)}")
        # 実効 triple が聞けない clang では -print-target-triple
        _fake2 = os.path.join(td, "fake-clang2")
        with open(_fake2, "w") as _f:
            _f.write(
                "#!/bin/sh\n"
                "for a in \"$@\"; do\n"
                "  if [ \"$a\" = -print-target-triple ]; then\n"
                "    echo x86_64-pc-windows-msvc; exit 0; fi\n"
                "done\n"
                "exit 1\n")
        os.chmod(_fake2, 0o755)
        if detect_target_triple(_fake2) == "x86_64-pc-windows-msvc":
            print("ok: detect target triple fallback")
        else:
            FAILED.append("detect triple fallback")
            print("FAIL detect triple fallback")


# --- コンパイラドライバー（-o OUT FILE...） ---
# hello.dsr 単体 / lev.dsr+bench_fc.cpp / g++ 版の3通りと、
# #include <x.dsr> 経由（生成ヘッダー）、clang 無し・18未満の
# エラー、--tune 実測選択とキャッシュを回す。
_lev_fns = load_program(os.path.join(_here, "examples", "lev.dsr"))
_header = dsr_header_text(_lev_fns, "lev.dsr")
if 'extern "C" {' in _header and "#ifdef __cplusplus" in _header \
        and "int lev(const char* __restrict__ a, int n, " \
            "const char* __restrict__ b, int m);" in _header:
    print("ok: driver header text for lev.dsr")
else:
    FAILED.append("driver header text")
    print(f"FAIL driver header text:\n{_header}")
if os.path.exists(_CLANG_C):
    with tempfile.TemporaryDirectory() as td:
        def _driver(name, args, env=None):
            cmd = [sys.executable, os.path.join(_here, "dragster.py")] \
                + args
            full_env = dict(os.environ)
            if env:
                full_env.update(env)
            return subprocess.run(cmd, capture_output=True, text=True,
                                  timeout=300, env=full_env)

        # 1. hello.dsr 単体
        _exe = os.path.join(td, "hello")
        _r = _driver("hello", ["-o", _exe,
                               os.path.join(_here, "examples",
                                            "hello.dsr")])
        _run = subprocess.run([_exe, "a"], capture_output=True,
                              text=True, timeout=60) \
            if _r.returncode == 0 else None
        if _run and _run.returncode == 0 \
                and "hello, Dragster" in _run.stdout \
                and "argc=2" in _run.stdout \
                and "override-module" not in _r.stderr:
            print("ok: driver hello.dsr standalone")
        else:
            FAILED.append("driver hello")
            print(f"FAIL driver hello rc={_r.returncode} "
                  f"err={_r.stderr}")
        # 2. lev.dsr + bench_fc.cpp（明示入力）
        _exe = os.path.join(td, "bench_fc")
        _r = _driver("lev+bench_fc",
                     ["-o", _exe,
                      os.path.join(_here, "examples", "lev.dsr"),
                      os.path.join(_here, "bench", "bench_fc.cpp")])
        _run = subprocess.run([_exe], capture_output=True, text=True,
                              timeout=120) if _r.returncode == 0 else None
        if _run and _run.returncode == 0 \
                and "verify: 500 cases OK" in _run.stdout:
            print("ok: driver lev.dsr + bench_fc.cpp")
        else:
            FAILED.append("driver lev+bench_fc")
            print(f"FAIL driver lev+bench_fc rc={_r.returncode} "
                  f"err={_r.stderr}")
        # 3. g++ 版（.ll は clang -c で .o、リンクは g++）
        if shutil.which("g++"):
            _exe = os.path.join(td, "bench_gcc")
            _r = _driver("g++", ["--cxx=g++", "-v", "-o", _exe,
                                 os.path.join(_here, "examples",
                                              "lev.dsr"),
                                 os.path.join(_here, "bench",
                                              "bench_fc.cpp")])
            _run = subprocess.run([_exe], capture_output=True,
                                  text=True, timeout=120) \
                if _r.returncode == 0 else None
            if _run and _run.returncode == 0 \
                    and "verify: 500 cases OK" in _run.stdout \
                    and "clang" in _r.stderr and " -c " in _r.stderr \
                    and "g++" in _r.stderr:
                print("ok: driver lev.dsr + bench_fc.cpp with g++")
            else:
                FAILED.append("driver g++")
                print(f"FAIL driver g++ rc={_r.returncode} "
                      f"err={_r.stderr}")
        # #include <lev.dsr> 経由（生成ヘッダーを -I で通す）
        _main_cpp = os.path.join(td, "main.cpp")
        with open(_main_cpp, "w") as _f:
            _f.write('#include <lev.dsr>\n#include <cstdio>\n'
                     '#include <cstring>\n'
                     'int main() { const char* a = "kitten";\n'
                     '  const char* b = "sitting";\n'
                     '  std::printf("lev=%d\\n", lev(a, '
                     '(int)std::strlen(a), b, '
                     '(int)std::strlen(b)));\n  return 0; }\n')
        _exe = os.path.join(td, "inc")
        _r = _driver("include", ["-o", _exe, _main_cpp,
                                 "-I" + os.path.join(_here,
                                                     "examples")])
        _run = subprocess.run([_exe], capture_output=True, text=True,
                              timeout=60) if _r.returncode == 0 else None
        if _run and _run.returncode == 0 \
                and _run.stdout.strip() == "lev=3":
            print("ok: driver #include <lev.dsr>")
        else:
            FAILED.append("driver include")
            print(f"FAIL driver include rc={_r.returncode} "
                  f"err={_r.stderr}")
        # include 先が無ければ分かるエラー
        _r = _driver("include missing", ["-o", os.path.join(td, "x"),
                                         _main_cpp])
        if _r.returncode != 0 and "#include <lev.dsr> not found" \
                in _r.stderr:
            print("ok: driver include-not-found error")
        else:
            FAILED.append("driver include missing")
            print(f"FAIL driver include missing rc={_r.returncode} "
                  f"err={_r.stderr}")
        # clang が無い / 18未満は分かるエラー
        _hello = os.path.join(_here, "examples", "hello.dsr")
        _r = _driver("no clang",
                     ["-o", os.path.join(td, "x"), _hello],
                     env={"DRAGSTER_CLANG": "/nonexistent/clang"})
        if _r.returncode != 0 and "clang not found" in _r.stderr \
                and ">= 18" in _r.stderr:
            print("ok: driver clang-not-found error")
        else:
            FAILED.append("driver no clang")
            print(f"FAIL driver no clang rc={_r.returncode} "
                  f"err={_r.stderr}")
        _fake = os.path.join(td, "fake-clang")
        with open(_fake, "w") as _f:
            _f.write('#!/bin/sh\necho "clang version 17.0.0"\n')
        os.chmod(_fake, 0o755)
        _r = _driver("old clang",
                     ["-o", os.path.join(td, "x"), _hello],
                     env={"DRAGSTER_CLANG": _fake})
        if _r.returncode != 0 and "LLVM 17, too old" in _r.stderr:
            print("ok: driver old-clang error")
        else:
            FAILED.append("driver old clang")
            print(f"FAIL driver old clang rc={_r.returncode} "
                  f"err={_r.stderr}")
        # --tune: 実測選択 + キャッシュ（2回目はキャッシュ）
        _k_dsr = os.path.join(td, "k.dsr")
        with open(_k_dsr, "w") as _f:
            _f.write(
                'extern fn printf(fmt: ptr<u8>, ...) -> i32\n'
                '@tune(block=[1, 4])\n'
                'fn work(n: int<0..1048576>) -> f32 {\n'
                '    static buf: array<f32, 65536>\n'
                '    s: f32 = 0.0\n'
                '    for i in 0..n {\n'
                '        buf[i] = buf[i] + 1.0\n'
                '        s += buf[i] * tune_block\n'
                '    }\n'
                '    return s\n'
                '}\n'
                'fn main() -> i32 {\n'
                '    total: f32 = 0.0\n'
                '    for r in 0..200 { total += work(65536) }\n'
                '    printf("total=%f\\n", total)\n'
                '    return 0\n'
                '}\n')
        _cache = os.path.join(td, "cache")
        _exe = os.path.join(td, "k")
        _r1 = _driver("tune", ["--tune", "--cache-dir", _cache,
                               "-o", _exe, _k_dsr])
        _run = subprocess.run([_exe], capture_output=True, text=True,
                              timeout=60) if _r1.returncode == 0 else None
        _r2 = _driver("tune cached",
                      ["--tune", "--cache-dir", _cache,
                       "-o", os.path.join(td, "k2"), _k_dsr])
        if _run and _run.returncode == 0 \
                and "total=" in _run.stdout \
                and "--tune: selected" in _r1.stderr \
                and os.path.isdir(_cache) \
                and any(n.startswith("driver-tune-")
                        for n in os.listdir(_cache)) \
                and _r2.returncode == 0 \
                and "cached selection" in _r2.stderr:
            print("ok: driver --tune measure + cache")
        else:
            FAILED.append("driver --tune")
            print(f"FAIL driver --tune rc1={_r1.returncode} "
                  f"rc2={_r2.returncode} err1={_r1.stderr} "
                  f"err2={_r2.stderr}")
        # --tune でつまみが無ければ既定でビルド
        _r = _driver("tune no knobs",
                     ["--tune", "-o", os.path.join(td, "hello2"),
                      _hello])
        if _r.returncode == 0 and "no @tune knobs" in _r.stderr:
            print("ok: driver --tune with no knobs")
        else:
            FAILED.append("driver --tune no knobs")
            print(f"FAIL driver --tune no knobs rc={_r.returncode} "
                  f"err={_r.stderr}")
        # 引用符の #include "x.dsr" は理由付きエラー（<x.dsr> を案内）
        _qdir = os.path.join(td, "quoted")
        os.makedirs(_qdir, exist_ok=True)
        shutil.copy(os.path.join(_here, "examples", "lev.dsr"), _qdir)
        _qcpp = os.path.join(_qdir, "q.cpp")
        with open(_qcpp, "w") as _f:
            _f.write('#include "lev.dsr"\nint main() { return 0; }\n')
        _r = _driver("quoted include",
                     ["-o", os.path.join(_qdir, "q"), _qcpp])
        if _r.returncode != 0 and "q.cpp:1" in _r.stderr \
                and "#include <lev.dsr>" in _r.stderr:
            print('ok: driver quoted #include "x.dsr" error')
        else:
            FAILED.append("driver quoted include")
            print(f"FAIL driver quoted include rc={_r.returncode} "
                  f"err={_r.stderr}")
        # 同梱ヘッダ: 無関係なフォルダからでも import "stdlib.dsrh"; が
        # dragster.py の隣（pip install 後はパッケージ内）の stdlib.dsrh を読む
        _sdir = os.path.join(td, "elsewhere")
        os.makedirs(_sdir, exist_ok=True)
        _sdsr = os.path.join(_sdir, "s.dsr")
        with open(_sdsr, "w") as _f:
            _f.write('import "stdlib.dsrh";\n'
                     'fn f(a: ptr<i32, noalias, nonnull, align=64, mut>,\n'
                     '     n: int<0..131072>, key: i32) -> i32 {\n'
                     '    introsort_i32(a, n)\n'
                     '    return lower_bound_i32(a, n, key)\n'
                     '}\n')
        _r = _driver("bundled import",
                     [_sdsr, os.path.join(_sdir, "s.ll")])
        if _r.returncode == 0 \
                and os.path.exists(os.path.join(_sdir, "s.ll")):
            print("ok: import of bundled stdlib.dsrh from any folder")
        else:
            FAILED.append("bundled import")
            print(f"FAIL bundled import rc={_r.returncode} "
                  f"err={_r.stderr}")
        # Windows triple で @parallel は生成時に行番号付きエラー
        _pdsr = os.path.join(td, "par.dsr")
        with open(_pdsr, "w") as _f:
            _f.write('fn f(a: ptr<f32, noalias, nonnull, mut>,\n'
                     '     n: int<0..1024>) -> void {\n'
                     '    @parallel\n'
                     '    for i in 0..n { a[i] = a[i] + 1.0 }\n'
                     '}\n')
        _r = _driver("windows parallel",
                     ["--target-triple=x86_64-pc-windows-msvc",
                      _pdsr, os.path.join(td, "par.ll")])
        if _r.returncode != 0 and "par.dsr: line 3" in _r.stderr \
                and "@parallel is not supported on Windows" \
                in _r.stderr:
            print("ok: @parallel on Windows triple is a line error")
        else:
            FAILED.append("windows @parallel")
            print(f"FAIL windows @parallel rc={_r.returncode} "
                  f"err={_r.stderr}")


# --- 構造体（単体化の次段。値型・ヒープなし） ---
_STRUCT_SRC = """
struct Point { x: i32, y: i32 }
struct Line { a: Point, b: Point, w: f32 }
fn moved(p: Point, dx: i32) -> Point {
    p.x += dx
    return p
}
fn main() -> i32 {
    static pts: array<Point, 4>
    pts[1] = Point{10, 20}
    pts[1].x += 1
    ln: Line = Line{Point{1, 2}, Point{3, 4}, 0.5}
    ln.b.y += 10
    p: Point = Point{x: 3, y: 4}
    q: Point = moved(p, 10)
    for i in 0..4 {
        q.y += i
    }
    if q.x > 10 {
        q = Point{q.x, q.y + 1}
    } else {
        q.x = 0
    }
    r: Point = q.x > 10 ? q : Point{}
    @branchless
    if r.y > 0 { r = Point{r.x, 7} } else { r = Point{r.x, 8} }
    a: Point = Point{1, 2}
    b: Point = Point{3, 4}
    swap(a, b)
    return pts[1].x + pts[1].y + ln.a.x + ln.b.y
        + p.x + q.x + r.y + a.x * 10 + b.y
}
"""
_ir = expect_ok("struct literal/field/param/return/nested/array",
                _STRUCT_SRC)
if "%struct.Point = type { i32, i32 }" in _ir \
        and "insertvalue %struct.Point" in _ir \
        and "extractvalue %struct.Point" in _ir \
        and "alloca" not in _ir and "malloc" not in _ir:
    print("ok: struct is a plain LLVM value (no heap/alloca)")
else:
    FAILED.append("struct IR shape")
    print("FAIL struct IR shape")
expect_ok("struct ptr field + self reference",
          "struct Node { v: i32, next: ptr<Node, mut> }\n"
          "fn f(n: ptr<Node, mut>) -> i32 {\n"
          "    n[0].v += 1\n"
          "    return n[0].next[0].v\n"
          "}\n")
expect_ok("struct vec/range fields",
          "struct P { v: vec<f32, 4>, x: int<0..10> }\n"
          "fn f(a: f32) -> f32 {\n"
          "    p: P = P{a, 3}\n"
          "    return hsum(p.v) + f32(p.x)\n"
          "}\n")
for _name, _src in [
        ("struct unknown field",
         "struct P { x: i32 }\nfn f(p: P) -> i32 { return p.z }\n"),
        ("struct literal missing field",
         "struct P { x: i32, y: i32 }\n"
         "fn f() -> P { return P{x: 1} }\n"),
        ("struct literal extra field",
         "struct P { x: i32 }\n"
         "fn f() -> P { return P{x: 1, z: 2} }\n"),
        ("struct literal duplicate field",
         "struct P { x: i32 }\n"
         "fn f() -> P { return P{x: 1, x: 2} }\n"),
        ("struct literal wrong count",
         "struct P { x: i32, y: i32 }\n"
         "fn f() -> P { return P{1} }\n"),
        ("struct literal mixed fields",
         "struct P { x: i32, y: i32 }\n"
         "fn f() -> P { return P{x: 1, 2} }\n"),
        ("struct value cycle",
         "struct A { b: B }\nstruct B { a: A }\n"
         "fn f() -> i32 { return 0 }\n"),
        ("struct array field",
         "struct A { buf: array<i32, 4> }\n"
         "fn f() -> i32 { return 0 }\n"),
        ("struct empty",
         "struct A {}\nfn f() -> i32 { return 0 }\n"),
        ("struct duplicate definition",
         "struct A { x: i32 }\nstruct A { y: i32 }\n"
         "fn f() -> i32 { return 0 }\n"),
        ("struct duplicate field definition",
         "struct A { x: i32, x: i32 }\n"
         "fn f() -> i32 { return 0 }\n"),
        ("struct at extern boundary",
         "struct P { x: i32 }\nextern fn g(p: P) -> i32\n"
         "fn f() -> i32 { return 0 }\n"),
        ("struct arithmetic",
         "struct P { x: i32 }\n"
         "fn f(a: P, b: P) -> P { return a + b }\n"),
        ("struct equality",
         "struct P { x: i32 }\n"
         "fn f(a: P, b: P) -> i32 { return a == b ? 1 : 0 }\n"),
        ("struct assign other struct",
         "struct P { x: i32 }\nstruct Q { x: i32 }\n"
         "fn f() -> i32 { p: P = P{1}\n q: Q = Q{2}\n"
         " p = q\n return p.x }\n"),
        ("struct field on pointer",
         "struct P { x: i32 }\n"
         "fn f(p: ptr<P>) -> i32 { return p.x }\n"),
        ("vec of struct",
         "struct P { x: i32 }\n"
         "fn f(v: vec<P, 4>) -> i32 { return 0 }\n"),
        ("struct narrow field",
         "struct P { x: u8 }\nfn f(v: i32) -> P { return P{v} }\n"),
        ("struct readonly field write",
         'struct S { buf: ptr<u8> }\n'
         'fn f() -> i32 { s: S = S{"hi"}\n'
         " s.buf[0] = 65\n return s.buf[0] }\n"),
        ("struct mut field readonly value",
         'struct S { buf: ptr<u8, mut> }\n'
         'fn f() -> i32 { s: S = S{"hi"}\n return s.buf[0] }\n'),
        ("struct parallel captured write",
         "struct P { x: i32 }\n"
         "fn f(n: i32) -> i32 { p: P = P{0}\n"
         " @parallel\n for i in 0..n { p.x += i }\n"
         " return p.x }\n")]:
    expect_error(_name, _src)

# struct を .dsrh ヘッダから import できること
with tempfile.TemporaryDirectory() as td:
    with open(os.path.join(td, "point.dsrh"), "w") as _f:
        _f.write("struct Point { x: i32, y: i32 }\n"
                 "fn point_sum(p: Point) -> i32 {\n"
                 "    return p.x + p.y\n"
                 "}\n")
    _main = os.path.join(td, "main.dsr")
    with open(_main, "w") as _f:
        _f.write('import "point.dsrh";\n'
                 "fn main() -> i32 {\n"
                 "    return point_sum(Point{3, 4})\n"
                 "}\n")
    try:
        _ir = Codegen(load_program(_main)).generate()
        assert "%struct.Point = type { i32, i32 }" in _ir
        print("ok: struct defined in imported .dsrh header")
    except Exception as e:  # noqa: BLE001
        FAILED.append("struct import")
        print(f"FAIL struct import: {e}")

# 構造体の実行時値（通常/--check）と範囲フィールドの検査
_CLANG_S = shutil.which("clang") or "/usr/lib/llvm-23/bin/clang"
if os.path.exists(_CLANG_S):
    with tempfile.TemporaryDirectory() as td:
        for check in (False, True):
            ll = os.path.join(td, "struct.ll")
            exe = os.path.join(td, "struct")
            with open(ll, "w") as _f:
                _f.write(compile_src(_STRUCT_SRC, check=check))
            r = subprocess.run([_CLANG_S, ll, "-o", exe],
                               capture_output=True, text=True)
            if r.returncode != 0:
                FAILED.append(f"struct link check={check}")
                print(f"FAIL struct link check={check}: {r.stderr}")
                continue
            r = subprocess.run([exe], capture_output=True, text=True,
                               timeout=60)
            # 11+20 + 1+14 + 3 + 13 + 7 + 30 + 2 = 101
            if r.returncode != 101:
                FAILED.append(f"struct run check={check}")
                print(f"FAIL struct run check={check} "
                      f"rc={r.returncode}")
            else:
                print(f"ok: struct runtime values check={check}")
        # int<lo..hi> フィールド違反は --check で止まる
        _range_src = ("struct P { x: int<0..10> }\n"
                      "fn main() -> i32 {\n"
                      "    p: P = P{99}\n"
                      "    return p.x\n"
                      "}\n")
        ll = os.path.join(td, "range.ll")
        exe = os.path.join(td, "range")
        with open(ll, "w") as _f:
            _f.write(compile_src(_range_src, check=True))
        r = subprocess.run([_CLANG_S, ll, "-o", exe],
                           capture_output=True, text=True)
        r = subprocess.run([exe], capture_output=True, text=True,
                           timeout=60) if r.returncode == 0 else r
        if r.returncode != 0 and "check failed" in r.stderr:
            print("ok: struct range field checked in --check")
        else:
            FAILED.append("struct range check")
            print(f"FAIL struct range check rc={r.returncode} "
                  f"err={r.stderr}")
        # examples/struct.dsr 単体実行
        ll = os.path.join(td, "struct_demo.ll")
        exe = os.path.join(td, "struct_demo")
        r = subprocess.run(
            [sys.executable, os.path.join(_here, "dragster.py"),
             os.path.join(_here, "examples", "struct.dsr"), ll],
            capture_output=True, text=True)
        if r.returncode == 0:
            r = subprocess.run([_CLANG_S, ll, "-o", exe],
                               capture_output=True, text=True)
        if r.returncode == 0:
            r = subprocess.run([exe], capture_output=True, text=True,
                               timeout=60)
        if r.returncode == 0 and "p=(3,4) q=(13,24)" in r.stdout:
            print("ok: examples/struct.dsr standalone (value copy)")
        else:
            FAILED.append("struct.dsr example")
            print(f"FAIL struct.dsr example rc={r.returncode} "
                  f"out={r.stdout} err={r.stderr}")


# --- soa<Struct, N>（配置宣言。static格納専用、格納だけ転置） ---
_SOA_SRC = """
struct Particle { x: f32<fast>, y: f32<fast>, vx: f32<fast>, vy: f32<fast> }
fn main() -> i32 {
    static ps: soa<Particle, 4>
    ps[1] = Particle{10.0, 20.0, 1.0, 2.0}
    ps[1].x += 5.0
    ps[2].y = 3.0
    p: Particle = ps[1]
    return i32(p.x + p.y + ps[1].vx + ps[2].y)
}
"""
_ir = expect_ok("soa static field read/write/whole gather-scatter",
                _SOA_SRC)
# 格納はフィールド別配列（64B詰めで [16 x float] x4）、
# フィールドごとに別alias scope
if "{ [16 x float], [16 x float], [16 x float], [16 x float] }" in _ir \
        and '!"main:ps.x"' in _ir and '!"main:ps.vx"' in _ir \
        and "alloca" not in _ir and "malloc" not in _ir:
    print("ok: soa storage is transposed field arrays")
else:
    FAILED.append("soa IR shape")
    print("FAIL soa IR shape")
expect_ok("soa const size + parallel update",
          "const N = 1024\n"
          "struct P { x: f32<fast>, vx: f32<fast> }\n"
          "fn f(n: int<0..1024>) -> void {\n"
          "    static ps: soa<P, N>\n"
          "    @parallel\n"
          "    for i in 0..n { ps[i].x += ps[i].vx }\n"
          "}\n")
for _name, _src in [
        ("soa as parameter",
         "struct P { x: i32 }\n"
         "fn f(ps: soa<P, 4>) -> i32 { return ps[0].x }\n"),
        ("soa as local",
         "struct P { x: i32 }\n"
         "fn f() -> i32 { ps: soa<P, 4> = 0\n return 0 }\n"),
        ("soa non-struct element",
         "fn f() -> i32 { static ps: soa<i32, 4>\n return 0 }\n"),
        ("soa ptr field",
         "struct P { x: i32, q: ptr<u8> }\n"
         "fn f() -> i32 { static ps: soa<P, 4>\n return ps[0].x }\n"),
        ("soa nested struct field",
         "struct Q { x: i32 }\nstruct P { q: Q }\n"
         "fn f() -> i32 { static ps: soa<P, 4>\n return 0 }\n"),
        ("soa vec field",
         "struct P { v: vec<f32, 4> }\n"
         "fn f() -> i32 { static ps: soa<P, 4>\n return 0 }\n"),
        ("soa unknown field",
         "struct P { x: i32 }\n"
         "fn f() -> i32 { static ps: soa<P, 4>\n return ps[0].z }\n"),
        ("soa assign other struct",
         "struct P { x: i32 }\nstruct Q { x: i32 }\n"
         "fn f() -> i32 { static ps: soa<P, 4>\n ps[0] = Q{1}\n"
         "    return 0 }\n"),
        ("soa zero size",
         "struct P { x: i32 }\n"
         "fn f() -> i32 { static ps: soa<P, 0>\n return 0 }\n"),
        ("soa bare value",
         "struct P { x: i32 }\n"
         "fn f() -> i32 { static ps: soa<P, 4>\n return ps }\n"),
        ("soa as struct field",
         "struct P { x: i32 }\nstruct Q { ps: soa<P, 4> }\n"
         "fn f() -> i32 { return 0 }\n"),
        ("array of soa",
         "struct P { x: i32 }\n"
         "fn f() -> i32 { static a: array<soa<P, 4>, 2>\n"
         "    return 0 }\n"),
]:
    expect_error(_name, _src)

# soa の実行時値（通常/--check）と境界外の --check 検査
if os.path.exists(_CLANG_S):
    with tempfile.TemporaryDirectory() as td:
        for check in (False, True):
            ll = os.path.join(td, "soa.ll")
            exe = os.path.join(td, "soa")
            with open(ll, "w") as _f:
                _f.write(compile_src(_SOA_SRC, check=check))
            r = subprocess.run([_CLANG_S, ll, "-o", exe],
                               capture_output=True, text=True)
            if r.returncode != 0:
                FAILED.append(f"soa link check={check}")
                print(f"FAIL soa link check={check}: {r.stderr}")
                continue
            r = subprocess.run([exe], capture_output=True, text=True,
                               timeout=60)
            # (10+5) + 20 + 1 + 3 = 39
            if r.returncode != 39:
                FAILED.append(f"soa run check={check}")
                print(f"FAIL soa run check={check} rc={r.returncode}")
            else:
                print(f"ok: soa runtime values check={check}")
        _oob_src = ("struct P { x: i32 }\n"
                    "fn four() -> i32 { return 4 }\n"
                    "fn main() -> i32 {\n"
                    "    static ps: soa<P, 4>\n"
                    "    i: i32 = four()\n"
                    "    ps[i].x = 1\n"
                    "    return ps[i].x\n"
                    "}\n")
        ll = os.path.join(td, "soa_oob.ll")
        exe = os.path.join(td, "soa_oob")
        with open(ll, "w") as _f:
            _f.write(compile_src(_oob_src, check=True))
        r = subprocess.run([_CLANG_S, ll, "-o", exe],
                           capture_output=True, text=True)
        r = subprocess.run([exe], capture_output=True, text=True,
                           timeout=60) if r.returncode == 0 else r
        if r.returncode != 0 and "check failed" in r.stderr:
            print("ok: soa index checked in --check")
        else:
            FAILED.append("soa oob check")
            print(f"FAIL soa oob check rc={r.returncode} "
                  f"err={r.stderr}")
        # examples/soa.dsr 単体実行
        ll = os.path.join(td, "soa_demo.ll")
        exe = os.path.join(td, "soa_demo")
        r = subprocess.run(
            [sys.executable, os.path.join(_here, "dragster.py"),
             os.path.join(_here, "examples", "soa.dsr"), ll],
            capture_output=True, text=True)
        if r.returncode == 0:
            r = subprocess.run([_CLANG_S, ll, "-o", exe],
                               capture_output=True, text=True)
        if r.returncode == 0:
            r = subprocess.run([exe], capture_output=True, text=True,
                               timeout=60)
        if r.returncode == 0 and "ps[10]=(11.000000,20.500000)" in r.stdout:
            print("ok: examples/soa.dsr standalone (transposed storage)")
        else:
            FAILED.append("soa.dsr example")
            print(f"FAIL soa.dsr example rc={r.returncode} "
                  f"out={r.stdout} err={r.stderr}")


# static array decay の実行時値（通常/--check）と境界外の --check 検査
if os.path.exists(_CLANG_S):
    _decay_main = """
fn fill(p: ptr<f32, mut>, n: i32) -> void {
    for i in 0..n { p[i] = f32(i + 1) }
}
fn main() -> i32 {
    static buf: array<f32, 4>
    static grid: array<array<i32, 4>, 2>
    fill(buf, 4)
    p = grid
    p[5] = 30
    grid[1][2] = 12
    return i32(buf[0] + buf[3]) + grid[1][1] + p[6]
}
"""
    with tempfile.TemporaryDirectory() as td:
        for check in (False, True):
            ll = os.path.join(td, "decay.ll")
            exe = os.path.join(td, "decay")
            with open(ll, "w") as _f:
                _f.write(compile_src(_decay_main, check=check))
            r = subprocess.run([_CLANG_S, ll, "-o", exe],
                               capture_output=True, text=True)
            if r.returncode != 0:
                FAILED.append(f"decay link check={check}")
                print(f"FAIL decay link check={check}: {r.stderr}")
                continue
            r = subprocess.run([exe], capture_output=True, text=True,
                               timeout=60)
            # (1+4) + 30 + 12 = 47
            if r.returncode != 47:
                FAILED.append(f"decay run check={check}")
                print(f"FAIL decay run check={check} rc={r.returncode}")
            else:
                print(f"ok: static decay runtime values check={check}")
        _oob_src = ("fn four() -> i32 { return 4 }\n"
                    "fn main() -> i32 {\n"
                    "    static b: array<f32, 4>\n"
                    "    p = b\n"
                    "    i: i32 = four()\n"
                    "    p[i] = 1.0\n"
                    "    return i32(p[i])\n"
                    "}\n")
        ll = os.path.join(td, "decay_oob.ll")
        exe = os.path.join(td, "decay_oob")
        with open(ll, "w") as _f:
            _f.write(compile_src(_oob_src, check=True))
        r = subprocess.run([_CLANG_S, ll, "-o", exe],
                           capture_output=True, text=True)
        r = subprocess.run([exe], capture_output=True, text=True,
                           timeout=60) if r.returncode == 0 else r
        if r.returncode != 0 and "check failed" in r.stderr:
            print("ok: decay index checked in --check")
        else:
            FAILED.append("decay oob check")
            print(f"FAIL decay oob check rc={r.returncode} "
                  f"err={r.stderr}")


# ptr 三項演算子・比較の実行時値（通常/--check）
if os.path.exists(_CLANG_S):
    _ptr_main = """
fn main() -> i32 {
    static a: array<i32, 4>
    static b: array<i32, 4>
    static grid: array<array<i32, 4>, 2>
    a[0] = 10
    b[0] = 20
    grid[0][1] = 1
    grid[1][1] = 2
    p = 1 > 0 ? a : b
    q = 0 > 0 ? a : b
    row = p == a ? grid[0] : grid[1]
    r = q - 1
    total: i32 = p[0] + q[0] + row[1] + r[1]
    if p != q { total += 100 }
    if p == 0 { total += 1000 }
    if !p { total += 10000 }
    return total
}
"""
    with tempfile.TemporaryDirectory() as td:
        for check in (False, True):
            ll = os.path.join(td, "ptr.ll")
            exe = os.path.join(td, "ptr")
            with open(ll, "w") as _f:
                _f.write(compile_src(_ptr_main, check=check))
            r = subprocess.run([_CLANG_S, ll, "-o", exe],
                               capture_output=True, text=True)
            if r.returncode != 0:
                FAILED.append(f"ptr link check={check}")
                print(f"FAIL ptr link check={check}: {r.stderr}")
                continue
            r = subprocess.run([exe], capture_output=True, text=True,
                               timeout=60)
            # 10 + 20 + 1 + 20 (r[1] = b[0]) + 100 = 151
            if r.returncode != 151:
                FAILED.append(f"ptr run check={check}")
                print(f"FAIL ptr run check={check} rc={r.returncode}")
            else:
                print(f"ok: ptr ternary runtime values check={check}")

# --- vcompress（filter用 圧縮ストア） ---
ir = expect_ok("vcompress source", """
fn filter16(a: ptr<f32, noalias, align=64>,
            out: ptr<f32, mut, noalias>) -> i32 {
    th: vec<f32,16> = 0.5
    v: vec<f32,16> = vload16(a, 0)
    return vcompress(out, 0, v > th, v)
}
""")
if "llvm.masked.compressstore.v16f32" in ir and "llvm.ctpop.i64" in ir:
    print("ok: vcompress compressstore + ctpop intrinsic")
else:
    FAILED.append("vcompress IR")
    print("FAIL: vcompress IR missing compressstore/ctpop")
expect_error("vcompress non-compare cond", """
fn f(out: ptr<f32, mut>, v: vec<f32,16>) -> i32 {
    return vcompress(out, 0, v, v)
}
""")
expect_error("vcompress element mismatch", """
fn f(out: ptr<i32, mut>, v: vec<f32,16>) -> i32 {
    th: vec<f32,16> = 0.5
    return vcompress(out, 0, v > th, v)
}
""")
expect_error("vcompress lane mismatch", """
fn f(out: ptr<f32, mut>, v: vec<f32,16>, w: vec<f32,8>) -> i32 {
    th: vec<f32,8> = 0.5
    return vcompress(out, 0, w > th, v)
}
""")
expect_error("vcompress readonly ptr", """
fn f(out: ptr<f32>, v: vec<f32,16>) -> i32 {
    th: vec<f32,16> = 0.5
    return vcompress(out, 0, v > th, v)
}
""")

# vcompress の実行時値（通常/--check）と extent 超えの --check 検査
if os.path.exists(_CLANG_S):
    _vc_main = """
fn main() -> i32 {
    static a: array<f32, 32>
    static out: array<f32, 32>
    for i in 0..32 { a[i] = f32(i) }
    c: i32 = 0
    th: vec<f32,16> = 10.5
    for k in 0..2 {
        v: vec<f32,16> = vload16(a, k * 16)
        c += vcompress(out, c, v > th, v)
    }
    return c + i32(out[0]) + i32(out[20])
}
"""
    with tempfile.TemporaryDirectory() as td:
        for check in (False, True):
            ll = os.path.join(td, "vc.ll")
            exe = os.path.join(td, "vc")
            with open(ll, "w") as _f:
                _f.write(compile_src(_vc_main, check=check))
            r = subprocess.run([_CLANG_S, ll, "-o", exe],
                               capture_output=True, text=True)
            if r.returncode != 0:
                FAILED.append(f"vcompress link check={check}")
                print(f"FAIL vcompress link check={check}: {r.stderr}")
                continue
            r = subprocess.run([exe], capture_output=True, text=True,
                               timeout=60)
            # 11..31 の21個、out[0]=11, out[20]=31 -> 21+11+31=63
            if r.returncode != 63:
                FAILED.append(f"vcompress run check={check}")
                print(f"FAIL vcompress run check={check} "
                      f"rc={r.returncode}")
            else:
                print(f"ok: vcompress runtime values check={check}")
        _vc_oob = ("fn main() -> i32 {\n"
                   "    static out: array<f32, 4>\n"
                   "    v: vec<f32,16> = 1.0\n"
                   "    th: vec<f32,16> = 0.5\n"
                   "    return vcompress(out, 0, v > th, v)\n"
                   "}\n")
        ll = os.path.join(td, "vc_oob.ll")
        exe = os.path.join(td, "vc_oob")
        with open(ll, "w") as _f:
            _f.write(compile_src(_vc_oob, check=True))
        r = subprocess.run([_CLANG_S, ll, "-o", exe],
                           capture_output=True, text=True)
        r = subprocess.run([exe], capture_output=True, text=True,
                           timeout=60) if r.returncode == 0 else r
        if r.returncode != 0 and "check failed" in r.stderr:
            print("ok: vcompress extent checked in --check")
        else:
            FAILED.append("vcompress oob check")
            print(f"FAIL vcompress oob check rc={r.returncode} "
                  f"err={r.stderr}")


# --- vexpand（vcompress の逆: 詰まった列を真レーンへ散らす） ---
# 読み取りなので readonly ptr でよい（vcompress との対の違い）
ir = expect_ok("vexpand source", """
fn scatter16(packed: ptr<f32, noalias>,
             key: ptr<f32, noalias, align=64>,
             out: ptr<f32, mut, noalias>) -> i32 {
    th: vec<f32,16> = 0.5
    base: vec<f32,16> = -1.0
    v: vec<f32,16> = base
    d: i32 = 0
    (v, d) = vexpand(packed, 0, vload16(key, 0) > th, base)
    vstore(out, 0, v)
    return d
}
""")
if "llvm.masked.expandload.v16f32" in ir and "llvm.ctpop.i64" in ir:
    print("ok: vexpand expandload + ctpop intrinsic")
else:
    FAILED.append("vexpand IR")
    print("FAIL: vexpand IR missing expandload/ctpop")
expect_error("vexpand non-compare cond", """
fn f(packed: ptr<f32>, v: vec<f32,16>) -> i32 {
    w: vec<f32,16> = v
    d: i32 = 0
    (w, d) = vexpand(packed, 0, v, v)
    return d
}
""")
expect_error("vexpand element mismatch", """
fn f(packed: ptr<i32>, v: vec<f32,16>) -> i32 {
    th: vec<f32,16> = 0.5
    w: vec<f32,16> = v
    d: i32 = 0
    (w, d) = vexpand(packed, 0, v > th, v)
    return d
}
""")
expect_error("vexpand lane mismatch", """
fn f(packed: ptr<f32>, v: vec<f32,16>, k: vec<f32,8>) -> i32 {
    th: vec<f32,8> = 0.5
    w: vec<f32,16> = v
    d: i32 = 0
    (w, d) = vexpand(packed, 0, k > th, v)
    return d
}
""")
expect_error("vexpand writeonly ptr", """
fn f(packed: ptr<f32, writeonly>, v: vec<f32,16>) -> i32 {
    th: vec<f32,16> = 0.5
    w: vec<f32,16> = v
    d: i32 = 0
    (w, d) = vexpand(packed, 0, v > th, v)
    return d
}
""")
expect_error("vexpand wrong arg count", """
fn f(packed: ptr<f32>, v: vec<f32,16>) -> i32 {
    th: vec<f32,16> = 0.5
    w: vec<f32,16> = v
    d: i32 = 0
    (w, d) = vexpand(packed, 0, v > th)
    return d
}
""")
# タプルで受けない使い方・宣言型と合わない受け方は案内付きエラー
expect_error("vexpand result not tuple-assigned", """
fn f(packed: ptr<f32>, v: vec<f32,16>) -> vec<f32,16> {
    th: vec<f32,16> = 0.5
    w: vec<f32,16> = vexpand(packed, 0, v > th, v)
    return w
}
""")
expect_error("vexpand tuple lane mismatch on receive", """
fn f(packed: ptr<f32>, v: vec<f32,16>) -> i32 {
    th: vec<f32,16> = 0.5
    w: vec<f32,8> = 0.0
    d: i32 = 0
    (w, d) = vexpand(packed, 0, v > th, v)
    return d
}
""")

# vexpand の実行時値（通常/--check）: 交互マスク（偽レーンは base 保持）・
# 全真・全偽・i32 要素。bad は不一致の数（0 が正解）
if os.path.exists(_CLANG_S):
    _ve_main = """
fn main() -> i32 {
    static packed: array<f32, 64>
    static key: array<f32, 32>
    static out: array<f32, 32>
    for i in 0..64 { packed[i] = f32(i + 100) }
    for i in 0..32 { key[i] = f32(i % 2) }
    bad: i32 = 0
    c: i32 = 0
    th: vec<f32,16> = 0.5
    base: vec<f32,16> = -1.0
    for k in 0..2 {
        v: vec<f32,16> = base
        d: i32 = 0
        (v, d) = vexpand(packed, c, vload16(key, k * 16) < th, base)
        c += d
        vstore(out, k * 16, v)
    }
    if c != 16 { bad += 1 }
    if out[0] != 100.0 { bad += 1 }
    if out[1] != -1.0 { bad += 1 }
    if out[2] != 101.0 { bad += 1 }
    if out[15] != -1.0 { bad += 1 }
    if out[16] != 108.0 { bad += 1 }
    if out[30] != 115.0 { bad += 1 }
    v2: vec<f32,16> = base
    d2: i32 = 0
    (v2, d2) = vexpand(packed, c, vload16(key, 0) > -0.5, base)
    if d2 != 16 { bad += 1 }
    vstore(out, 0, v2)
    if out[0] != 116.0 { bad += 1 }
    if out[15] != 131.0 { bad += 1 }
    (v2, d2) = vexpand(packed, 0, vload16(key, 0) < -0.5, base)
    if d2 != 0 { bad += 1 }
    vstore(out, 0, v2)
    if out[0] != -1.0 { bad += 1 }
    if out[15] != -1.0 { bad += 1 }
    static packed_i: array<i32, 16>
    static key_i: array<i32, 16>
    static out_i: array<i32, 16>
    for i in 0..16 { packed_i[i] = i + 200 }
    for i in 0..16 { key_i[i] = i % 2 }
    base_i: vec<i32,16> = -7
    th_i: vec<i32,16> = 0
    vi: vec<i32,16> = base_i
    di: i32 = 0
    (vi, di) = vexpand(packed_i, 0, vload16(key_i, 0) > th_i, base_i)
    if di != 8 { bad += 1 }
    vstore(out_i, 0, vi)
    if out_i[0] != -7 { bad += 1 }
    if out_i[1] != 200 { bad += 1 }
    if out_i[3] != 201 { bad += 1 }
    if out_i[15] != 207 { bad += 1 }
    return bad
}
"""
    with tempfile.TemporaryDirectory() as td:
        for check in (False, True):
            ll = os.path.join(td, "ve.ll")
            exe = os.path.join(td, "ve")
            with open(ll, "w") as _f:
                _f.write(compile_src(_ve_main, check=check))
            r = subprocess.run([_CLANG_S, ll, "-o", exe],
                               capture_output=True, text=True)
            if r.returncode != 0:
                FAILED.append(f"vexpand link check={check}")
                print(f"FAIL vexpand link check={check}: {r.stderr}")
                continue
            r = subprocess.run([exe], capture_output=True, text=True,
                               timeout=60)
            if r.returncode != 0:
                FAILED.append(f"vexpand run check={check}")
                print(f"FAIL vexpand run check={check} "
                      f"rc={r.returncode}")
            else:
                print(f"ok: vexpand runtime values check={check}")
        _ve_oob = ("fn main() -> i32 {\n"
                   "    static packed: array<f32, 4>\n"
                   "    v: vec<f32,16> = 1.0\n"
                   "    th: vec<f32,16> = 0.5\n"
                   "    w: vec<f32,16> = v\n"
                   "    d: i32 = 0\n"
                   "    (w, d) = vexpand(packed, 0, v > th, v)\n"
                   "    return d\n"
                   "}\n")
        ll = os.path.join(td, "ve_oob.ll")
        exe = os.path.join(td, "ve_oob")
        with open(ll, "w") as _f:
            _f.write(compile_src(_ve_oob, check=True))
        r = subprocess.run([_CLANG_S, ll, "-o", exe],
                           capture_output=True, text=True)
        r = subprocess.run([exe], capture_output=True, text=True,
                           timeout=60) if r.returncode == 0 else r
        if r.returncode != 0 and "check failed" in r.stderr:
            print("ok: vexpand extent checked in --check")
        else:
            FAILED.append("vexpand oob check")
            print(f"FAIL vexpand oob check rc={r.returncode} "
                  f"err={r.stderr}")


# --- マスク論理演算（vec<i1,N> の & | ^ と !） ---
# 共通型経由だと vec<i32,N> に昇格して cond に渡せなかった。
# 範囲 filter (v > lo) & (v < hi) が vcompress の cond に書ける。
for _op, _ins in (("&", "and"), ("|", "or"), ("^", "xor")):
    ir = expect_ok(f"mask {_op} source", f"""
fn f(out: ptr<f32, mut>, v: vec<f32,16>) -> i32 {{
    lo: vec<f32,16> = 0.5
    hi: vec<f32,16> = 2.0
    return vcompress(out, 0, (v > lo) {_op} (v < hi), v)
}}
""")
    if f"= {_ins} <16 x i1>" in ir and "llvm.masked.compressstore" in ir:
        print(f"ok: mask {_op} keeps vec<i1,16>")
    else:
        FAILED.append(f"mask {_op} IR")
        print(f"FAIL: mask {_op} IR")
ir = expect_ok("mask not source", """
fn f(out: ptr<f32, mut>, v: vec<f32,16>) -> i32 {
    th: vec<f32,16> = 0.5
    return vcompress(out, 0, !(v > th), v)
}
""")
if "= xor <16 x i1>" in ir:
    print("ok: mask ! keeps vec<i1,16>")
else:
    FAILED.append("mask not IR")
    print("FAIL: mask not IR")
expect_error("mask lane mismatch", """
fn f(v: vec<f32,16>, w: vec<f32,8>) -> u64 {
    th: vec<f32,16> = 0.5
    th8: vec<f32,8> = 0.5
    return vmask((v > th) & (w > th8))
}
""")
expect_error("not on numeric vec", """
fn f(v: vec<f32,16>) -> i32 {
    return !(v)
}
""")
# 範囲 filter の実行時値（通常/--check）
if os.path.exists(_CLANG_S):
    _range_main = """
fn main() -> i32 {
    static a: array<f32, 32>
    static out: array<f32, 32>
    for i in 0..32 { a[i] = f32(i) }
    c: i32 = 0
    lo: vec<f32,16> = 10.5
    hi: vec<f32,16> = 20.5
    for k in 0..2 {
        v: vec<f32,16> = vload16(a, k * 16)
        c += vcompress(out, c, (v > lo) & (v < hi), v)
    }
    return c + i32(out[0]) + i32(out[9])
}
"""
    with tempfile.TemporaryDirectory() as td:
        for check in (False, True):
            ll = os.path.join(td, "range.ll")
            exe = os.path.join(td, "range")
            with open(ll, "w") as _f:
                _f.write(compile_src(_range_main, check=check))
            r = subprocess.run([_CLANG_S, ll, "-o", exe],
                               capture_output=True, text=True)
            if r.returncode != 0:
                FAILED.append(f"range filter link check={check}")
                print(f"FAIL range filter link check={check}: {r.stderr}")
                continue
            r = subprocess.run([exe], capture_output=True, text=True,
                               timeout=60)
            # 11..20 の10個、out[0]=11, out[9]=20 -> 10+11+20=41
            if r.returncode != 41:
                FAILED.append(f"range filter run check={check}")
                print(f"FAIL range filter run check={check} "
                      f"rc={r.returncode}")
            else:
                print(f"ok: range filter runtime values check={check}")

# --- マスク変数 vec<i1,N>（宣言・再代入・引数・戻り値で再利用） ---
# 比較結果を1回作って vcompress / vexpand / vmask / 三項で使い回す
# 定番形。型を宣言できなかった穴の修正。
ir = expect_ok("mask variable decl/param/return source", """
fn flip(m: vec<i1,16>) -> vec<i1,16> { return !m }
fn bits(m: vec<i1,16>) -> u64 { return vmask(m) }
fn f(out: ptr<f32, mut>, packed: ptr<f32>, v: vec<f32,16>) -> i32 {
    lo: vec<f32,16> = 0.5
    hi: vec<f32,16> = 2.0
    m: vec<i1,16> = (v > lo) & (v < hi)
    c: i32 = vcompress(out, 0, m, v)
    (w, d) = vexpand(packed, 0, m, v)
    m = flip(m)
    sel: vec<f32,16> = m ? v : w
    return c + d + i32(bits(m)) + i32(hsum(sel))
}
""")
if "noundef <16 x i1> @flip(<16 x i1> noundef %m)" in ir \
        and "llvm.masked.compressstore" in ir \
        and "llvm.masked.expandload" in ir \
        and "select <16 x i1>" in ir:
    print("ok: mask variable IR (param/return/compress/expand/select)")
else:
    FAILED.append("mask variable IR")
    print("FAIL: mask variable IR shape")
# 三項の両辺・if合流でもマスク型を保つ（vec<i32,N> に化けない）
ir = expect_ok("mask ternary/if merge keeps type", """
fn f(v: vec<f32,16>, w: vec<f32,16>) -> u64 {
    m: vec<i1,16> = v > w
    m = vmask(m) > 0 ? m : !m
    if vmask(m) > 0 { m = w > v } else { m = v == w }
    for i in 0..2 { m = m | (v > w) }
    return vmask(m)
}
""")
if "select i1" in ir and "phi <16 x i1>" in ir:
    print("ok: mask ternary/if/loop merge stays vec<i1,16>")
else:
    FAILED.append("mask merge IR")
    print("FAIL: mask merge IR shape")
# 64レーン超の宣言自体は可（比較結果をそのまま持てる）。上限は
# vmask / vcompress / vexpand 側の検査。
expect_ok("mask variable over 64 lanes decl", """
fn f(v: vec<i8,128>, w: vec<i8,128>) -> vec<i8,128> {
    m: vec<i1,128> = v > w
    return m ? v : w
}
""")
expect_error("mask variable over 64 lanes vmask", """
fn f(v: vec<i8,128>) -> u64 {
    m: vec<i1,128> = v > v
    return vmask(m)
}
""")
# 開けていない範囲・型検査の迂回は全部エラー
for _name, _src in (
    ("scalar i1 decl", """
fn f() -> i32 { x: i1 = 1
    return i32(x) }
"""),
    ("vec<i1> without lane count", """
fn f(v: vec<f32,16>) -> u64 { m: vec<i1> = v > v
    return vmask(m) }
"""),
    ("vec<i1,0>", """
fn f(v: vec<f32,16>) -> u64 { m: vec<i1,0> = v > v
    return vmask(m) }
"""),
    ("array<i1,N> static", """
fn f() -> i32 { static b: array<i1, 16>
    return 0 }
"""),
    ("ptr<i1> param", """
fn f(p: ptr<i1>) -> i32 { return 0 }
"""),
    ("ptr<vec<i1,16>> param", """
fn f(p: ptr<vec<i1,16>>) -> i32 { return 0 }
"""),
    ("struct mask field", """
struct S { m: vec<i1,16> }
fn f(s: S) -> i32 { return 0 }
"""),
    ("static mask", """
fn f() -> i32 { static m: vec<i1,16>
    return 0 }
"""),
    ("static array of masks", """
fn f(v: vec<f32,16>) -> u64 { static b: array<vec<i1,16>, 2>
    b[0] = v > v
    return vmask(b[0]) }
"""),
    ("extern mask param", """
extern fn g(m: vec<i1,16>) -> i32
fn f() -> i32 { return 0 }
"""),
    ("mask decl from numeric vec", """
fn f(v: vec<f32,16>) -> u64 { m: vec<i1,16> = v
    return vmask(m) }
"""),
    ("mask decl broadcast 1", """
fn f() -> u64 { m: vec<i1,16> = 1
    return vmask(m) }
"""),
    ("mask decl broadcast 0", """
fn f() -> u64 { m: vec<i1,16> = 0
    return vmask(m) }
"""),
    ("mask decl scalar comparison splat", """
fn f(x: i32) -> u64 { m: vec<i1,16> = x > 0
    return vmask(m) }
"""),
    ("mask decl lane mismatch", """
fn f(v: vec<f32,8>) -> u64 { m: vec<i1,16> = v > v
    return vmask(m) }
"""),
    ("mask reassign numeric vec", """
fn f(v: vec<f32,16>) -> u64 { m: vec<i1,16> = v > v
    m = v
    return vmask(m) }
"""),
    ("mask reassign lane mismatch", """
fn f(v: vec<f32,16>, w: vec<f32,8>) -> u64 {
    m: vec<i1,16> = v > v
    m = w > w
    return vmask(m) }
"""),
    ("numeric var from mask", """
fn f(v: vec<f32,16>) -> i32 { m: vec<i1,16> = v > v
    x: vec<i32,16> = m
    return hsum(x) }
"""),
    ("mask arg lane mismatch", """
fn g(m: vec<i1,8>) -> u64 { return vmask(m) }
fn f(v: vec<f32,16>) -> u64 { m: vec<i1,16> = v > v
    return g(m) }
"""),
    ("mask arg numeric vec", """
fn g(m: vec<i1,16>) -> u64 { return vmask(m) }
fn f(v: vec<f32,16>) -> u64 { return g(v) }
"""),
    ("mask return numeric vec", """
fn f(v: vec<f32,16>) -> vec<i1,16> { return v }
"""),
    ("mask return lane mismatch", """
fn f(v: vec<f32,8>) -> vec<i1,16> { return v > v }
"""),
    ("mask compound +=", """
fn f(v: vec<f32,16>) -> u64 { m: vec<i1,16> = v > v
    m += m
    return vmask(m) }
"""),
    ("mask swap lane mismatch", """
fn f(v: vec<f32,16>, w: vec<f32,8>) -> u64 {
    a: vec<i1,16> = v > v
    b: vec<i1,8> = w > w
    swap(a, b)
    return vmask(a) }
"""),
    ("mask as scalar condition", """
fn f(v: vec<f32,16>) -> i32 { m: vec<i1,16> = v > v
    if m { return 1 }
    return 0 }
"""),
    ("hsum mask", """
fn f(v: vec<f32,16>) -> i32 { m: vec<i1,16> = v > v
    return hsum(m) }
"""),
    ("bitcast to mask", """
fn f(x: u64) -> u64 { m = bitcast<vec<i1,64>>(x)
    return vmask(m) }
"""),
):
    expect_error(_name, _src)
# @parallel と vcompress の併用で ctpop の declare が重複しない
ir = expect_ok("parallel + vcompress ctpop declare once", """
fn main() -> i32 {
    static a: array<f32, 32>
    static out: array<f32, 32>
    v: vec<f32,16> = vload16(a, 0)
    th: vec<f32,16> = 0.5
    m: vec<i1,16> = v > th
    c: i32 = vcompress(out, 0, m, v)
    @parallel
    for i in 0..16 { out[i] = f32(c) }
    return c
}
""")
if ir.count("declare i64 @llvm.ctpop.i64(i64)") == 1:
    print("ok: ctpop declared once with @parallel")
else:
    FAILED.append("ctpop declare duplicate")
    print("FAIL: ctpop declare duplicate with @parallel")
# 実行時値（通常/--check）: 同じマスクで filter して復元、引数・
# 戻り値・三項・if合流・ループ・@parallel キャプチャ
# （コンテキスト構造体への store/load 経由）まで通す。
if os.path.exists(_CLANG_S):
    _mask_main = """
fn flip(m: vec<i1,16>) -> vec<i1,16> { return !m }
fn bits(m: vec<i1,16>) -> u64 { return vmask(m) }
fn main() -> i32 {
    static a: array<f32, 32>
    static out: array<f32, 32>
    static back: array<f32, 32>
    static par: array<f32, 16>
    for i in 0..32 { a[i] = f32(i) }
    lo: vec<f32,16> = 10.5
    hi: vec<f32,16> = 20.5
    zero: vec<f32,16> = 0.0
    c: i32 = 0
    for k in 0..2 {
        v: vec<f32,16> = vload16(a, k * 16)
        m: vec<i1,16> = (v > lo) & (v < hi)
        start: i32 = c
        c += vcompress(out, c, m, v)
        (w, d) = vexpand(out, start, m, zero)
        c += d - 5
        vstore(back, k * 16, w)
    }
    v: vec<f32,16> = vload16(a, 0)
    m: vec<i1,16> = (v > lo) & (v < hi)
    score: i32 = c + i32(out[0]) + i32(out[9])
        + i32(back[11]) + i32(back[20]) + i32(back[10])
    score += bits(m) == 63488 ? 1 : 0
    score += bits(flip(m)) == 2047 ? 2 : 0
    m2: vec<i1,16> = c > 0 ? m : flip(m)
    score += bits(m2) == 63488 ? 4 : 0
    if c > 0 { m2 = flip(m) } else { m2 = m }
    score += bits(m2) == 2047 ? 8 : 0
    for i in 0..2 { m2 = m2 | m }
    score += bits(m2) == 65535 ? 16 : 0
    score += bits(m ^ flip(m)) == 65535 ? 32 : 0
    score += bits(!(m & flip(m))) == 65535 ? 64 : 0
    @parallel
    for i in 0..16 {
        par[i] = f32(i32((vmask(m) >> u64(i)) & 1))
    }
    score += i32(par[11]) + i32(par[15]) + i32(par[10])
    return score
}
"""
    with tempfile.TemporaryDirectory() as td:
        for check in (False, True):
            ll = os.path.join(td, "maskvar.ll")
            exe = os.path.join(td, "maskvar")
            with open(ll, "w") as _f:
                _f.write(compile_src(_mask_main, check=check))
            r = subprocess.run([_CLANG_S, ll, "-o", exe, "-pthread"],
                               capture_output=True, text=True)
            if r.returncode != 0:
                FAILED.append(f"mask variable link check={check}")
                print(f"FAIL mask variable link check={check}: "
                      f"{r.stderr}")
                continue
            r = subprocess.run([exe], capture_output=True, text=True,
                               timeout=60)
            # c=10, out=11..20, back[11]=11, back[20]=20, back[10]=0
            # -> 72。検査得点 1+2+4+8+16+32+64=127、par=1+1+0=2
            if r.returncode != 201:
                FAILED.append(f"mask variable run check={check}")
                print(f"FAIL mask variable run check={check} "
                      f"rc={r.returncode}")
            else:
                print(f"ok: mask variable runtime values check={check}")

# --- マスク条件三項のスカラー辺 broadcast（m ? 1 : 0） ---
# GUIDE と hsum のエラー文が「数値が欲しければ m ? 1 : 0」と案内
# していたのに、両辺スカラーだと vec 辺必須エラーになっていた穴。
# 片辺だけスカラーは従来から通っていた。辺の共通型を条件レーン数
# の vec に上げて coerce の splat に通す（整数リテラル辺は
# vec<i32,N>、浮動小数点リテラル辺は vec<f32,N>）。
ir = expect_ok("mask ternary scalar branches source", """
fn f(v: vec<f32,16>, w: vec<f32,16>, s: i32) -> i32 {
    m: vec<i1,16> = v > w
    x: vec<i32,16> = m ? 1 : 0
    y: vec<f32,16> = m ? 1.0 : 0.0
    z: vec<i32,16> = m ? s : 0
    return hsum(x) + i32(hsum(y)) + hsum(z)
}
""")
if "select <16 x i1>" in ir and "<16 x i32> <i32 1" in ir \
        and "<16 x float> <float 1.0" in ir \
        and "shufflevector <16 x i32>" in ir:
    print("ok: mask ternary scalar branches broadcast IR")
else:
    FAILED.append("mask ternary scalar branches IR")
    print("FAIL: mask ternary scalar branches IR shape")
# 64レーン超でも select なので上限なし。狭い vec への宣言は
# 三項の値域推論（0..1）で通る（スカラー条件三項と同じ扱い）。
expect_ok("mask ternary scalar branches over 64 lanes", """
fn f(v: vec<i8,128>, w: vec<i8,128>) -> i32 {
    y: vec<i32,128> = (v > w) ? 1 : 0
    return hsum(y)
}
""")
expect_ok("mask ternary scalar branches to vec<i8> decl", """
fn f(v: vec<f32,16>) -> i32 {
    x: vec<i8,16> = (v > v) ? 1 : 0
    return hsum(x)
}
""")
# 開けていない範囲: ptr / struct / スカラー比較同士の辺、非マスク
# vec 条件、レーン数違いの vec 辺は従来通りエラー
for _name, _src in (
    ("mask ternary ptr branches", """
fn f(v: vec<f32,16>, p: ptr<f32>, q: ptr<f32>) -> ptr<f32> {
    return (v > v) ? p : q }
"""),
    ("mask ternary struct branches", """
struct S { x: i32 }
fn f(v: vec<f32,16>, a: S, b: S) -> S { return (v > v) ? a : b }
"""),
    ("mask ternary scalar bool branches", """
fn f(v: vec<f32,16>, x: i32, y: i32) -> u64 {
    m: vec<i1,16> = (v > v) ? (x > 0) : (y > 0)
    return vmask(m) }
"""),
    ("non-mask vec cond scalar branches", """
fn f(v: vec<f32,16>) -> i32 {
    y: vec<i32,16> = v ? 1 : 0
    return hsum(y) }
"""),
    ("mask ternary vec branch lane mismatch", """
fn f(v: vec<f32,16>) -> i32 {
    x: vec<i32,8> = 1
    y: vec<i32,16> = (v > v) ? x : 0
    return hsum(y) }
"""),
):
    expect_error(_name, _src)
# 隣接構文の回帰: スカラー条件（スカラー辺 / vec辺）、マスク条件
# （vec辺同士 / 片辺スカラー / マスク辺同士）は従来通り
expect_ok("ternary adjacent forms regression", """
fn f(v: vec<f32,16>, w: vec<f32,16>, c: i32) -> i32 {
    a: i32 = c > 0 ? 1 : 0
    b: vec<f32,16> = c > 0 ? v : w
    d: vec<f32,16> = (v > w) ? v : w
    e: vec<f32,16> = (v > w) ? v : 0.0
    m: vec<i1,16> = (v > w) ? (v > w) : (w > v)
    return a + i32(hsum(b)) + i32(hsum(d)) + i32(hsum(e))
        + i32(vmask(m))
}
""")
# 実行時値（通常/--check）: 真レーン8個（8..15）で数える
if os.path.exists(_CLANG_S):
    _mask_ternary_main = """
fn main() -> i32 {
    static a: array<f32, 16>
    for i in 0..16 { a[i] = f32(i) }
    v: vec<f32,16> = vload16(a, 0)
    th: vec<f32,16> = 7.5
    m: vec<i1,16> = v > th
    s: i32 = 3
    score: i32 = hsum(m ? 1 : 0)
    score += i32(hsum(m ? 1.0 : 0.0))
    score += hsum(m ? s : 0)
    score += hsum((v > th) ? 2 : 1)
    x: vec<i8,16> = m ? 1 : 0
    score += hsum(x)
    score += hsum(m ? ((v < th) ? 10 : 2) : 1)
    return score
}
"""
    with tempfile.TemporaryDirectory() as td:
        for check in (False, True):
            ll = os.path.join(td, "maskternary.ll")
            exe = os.path.join(td, "maskternary")
            with open(ll, "w") as _f:
                _f.write(compile_src(_mask_ternary_main, check=check))
            r = subprocess.run([_CLANG_S, ll, "-o", exe, "-pthread"],
                               capture_output=True, text=True)
            if r.returncode != 0:
                FAILED.append(f"mask ternary link check={check}")
                print(f"FAIL mask ternary link check={check}: "
                      f"{r.stderr}")
                continue
            r = subprocess.run([exe], capture_output=True, text=True,
                               timeout=60)
            # 真8レーン: 8 + 8 + 24 + 24 + 8 + 24 = 96
            if r.returncode != 96:
                FAILED.append(f"mask ternary run check={check}")
                print(f"FAIL mask ternary run check={check} "
                      f"rc={r.returncode}")
            else:
                print(f"ok: mask ternary runtime values check={check}")


# マスク同士のシフト: vec<i1,N> のまま shl/lshr を出すとシフト量1が
# ビット幅1以上で poison になる。マスク同士の + 等と同じく
# vec<i32,N> へ昇格してからシフトする。片辺だけマスクは従来通りエラー
ir = expect_ok("mask shift promotes to vec<i32>", """
fn f(v: vec<f32,16>, w: vec<f32,16>) -> i32 {
    m: vec<i1,16> = v > w
    x: vec<i32,16> = m << m
    y: vec<i32,16> = (v > w) >> (w > v)
    return hsum(x) + hsum(y)
}
""")
if "shl <16 x i32>" in ir and "ashr <16 x i32>" in ir \
        and "shl <16 x i1>" not in ir and "lshr <16 x i1>" not in ir:
    print("ok: mask shift promoted IR (no i1 shift / poison)")
else:
    FAILED.append("mask shift promoted IR")
    print("FAIL: mask shift promoted IR shape")
for _name, _src in (
    ("mask shift by literal", """
fn f(v: vec<f32,16>) -> i32 {
    m: vec<i1,16> = v > v
    x: vec<i32,16> = m << 1
    return hsum(x) }
"""),
    ("mask shift by vec<i32>", """
fn f(v: vec<f32,16>, n: vec<i32,16>) -> i32 {
    m: vec<i1,16> = v > v
    x: vec<i32,16> = m << n
    return hsum(x) }
"""),
    ("mask shift lane mismatch", """
fn f(v: vec<f32,16>, w: vec<f32,8>) -> i32 {
    x: vec<i32,16> = (v > v) << (w > w)
    return hsum(x) }
"""),
    ("mask shift result is not a mask", """
fn f(v: vec<f32,16>) -> u64 {
    m: vec<i1,16> = v > v
    n: vec<i1,16> = m << m
    return vmask(n) }
"""),
):
    expect_error(_name, _src)
# 実行時値（通常/--check）: m は真8レーン、m<<m は真レーンで2、
# m>>m は真レーンで0、(v>th)<<(v<th) は真レーンで1
if os.path.exists(_CLANG_S):
    _mask_shift_main = """
fn main() -> i32 {
    static a: array<f32, 16>
    for i in 0..16 { a[i] = f32(i) }
    v: vec<f32,16> = vload16(a, 0)
    th: vec<f32,16> = 7.5
    m: vec<i1,16> = v > th
    score: i32 = hsum(m << m)
    score += hsum(m >> m)
    score += hsum((v > th) << (v < th))
    score += hsum(m + m)
    return score
}
"""
    with tempfile.TemporaryDirectory() as td:
        for check in (False, True):
            ll = os.path.join(td, "maskshift.ll")
            exe = os.path.join(td, "maskshift")
            with open(ll, "w") as _f:
                _f.write(compile_src(_mask_shift_main, check=check))
            r = subprocess.run([_CLANG_S, ll, "-o", exe, "-pthread"],
                               capture_output=True, text=True)
            if r.returncode != 0:
                FAILED.append(f"mask shift link check={check}")
                print(f"FAIL mask shift link check={check}: {r.stderr}")
                continue
            r = subprocess.run([exe], capture_output=True, text=True,
                               timeout=60)
            # 真8レーン: 16 + 0 + 8 + 16 = 40
            if r.returncode != 40:
                FAILED.append(f"mask shift run check={check}")
                print(f"FAIL mask shift run check={check} "
                      f"rc={r.returncode}")
            else:
                print(f"ok: mask shift runtime values check={check}")


# 組み込みの引数個数: 不足は IndexError、余分は黙って無視、に
# なっていた経路を行番号付き案内エラーに揃える。min/max は
# 可変長（1個は恒等）で、min(m) 単独は min(m, m) と同じく
# vec<i32,N> へ昇格する（KeyError 'i1' で落ちていた）。
for _name, _call in (
    ("hsum no args", "hsum()"),
    ("hsum extra arg", "hsum(x, x)"),
    ("min no args", "min()"),
    ("max no args", "max()"),
    ("cast no args", "i32()"),
    ("cast extra arg", "i32(s, s)"),
    ("fma two args", "fma(v, v)"),
    ("fma four args", "fma(v, v, v, v)"),
    ("vload one arg", "vload(p)"),
    ("vload16 extra arg", "vload16(p, 0, 0)"),
    ("vstore two args", "vstore(p, 0)"),
    ("prefetch one arg", "prefetch(p)"),
    ("maddubs one arg", "maddubs(x)"),
    ("vpdpbusd two args", "vpdpbusd(x, x)"),
    ("addcarry two args", "addcarry(s, s)"),
    ("vcompress three args", "vcompress(p, 0, m)"),
    ("vmask no args", "vmask()"),
    ("cttz no args", "cttz()"),
    ("clamp no args", "clamp_i8()"),
):
    expect_error(_name, f"""
fn f(v: vec<f32,16>, x: vec<i32,16>, s: i32,
     p: ptr<i32, mut>) -> i32 {{
    m: vec<i1,16> = v > v
    y = {_call}
    return 0 }}
""")
ir = expect_ok("min/max single mask promotes", """
fn f(v: vec<f32,16>, w: vec<f32,16>) -> i32 {
    m: vec<i1,16> = v > w
    return hsum(min(m)) + hsum(max(m))
}
""")
if "zext <16 x i1>" in ir and "llvm.smin.v16i32" not in ir \
        and "llvm.smax.v16i32" not in ir:
    print("ok: min/max single mask IR (promoted, no intrinsic)")
else:
    FAILED.append("min/max single mask IR")
    print("FAIL: min/max single mask IR shape")

# 宣言側の検証漏れ: 同名引数は %x の再定義になる不正IRを出し、
# vec<T,0> は幅省略の内部表現と衝突してネイティブ幅に化け、
# int<10..5> は空の前提（range属性と assume が矛盾）を通していた。
# いずれもコンパイル時のみで実行時コストはない。
for _name, _src in (
    ("duplicate fn parameter", """
fn f(x: i32, x: i32) -> i32 {
    return x
}
"""),
    ("duplicate extern parameter", """
extern fn g(x: i32, x: i32) -> i32
fn f(x: i32) -> i32 {
    return g(x, x)
}
"""),
    ("extern auto name collides", """
extern fn g(arg1: i32, i32) -> i32
fn f(x: i32) -> i32 {
    return g(x, x)
}
"""),
    ("vec<i32,0> parameter", """
fn f(v: vec<i32,0>) -> i32 {
    return 0
}
"""),
    ("vec<f32,0> local", """
fn f(x: f32) -> f32 {
    v: vec<f32,0> = x
    return hsum(v)
}
"""),
    ("empty int range parameter", """
fn f(x: int<10..5>) -> i32 {
    return x
}
"""),
    ("empty int range local", """
fn f(x: i32) -> i32 {
    y: int<5..-5> = x
    return y
}
"""),
):
    expect_error(_name, _src)
expect_ok("native-width vec still ok", """
fn f(v: vec<f32>) -> f32 {
    return hsum(v)
}
""")
expect_ok("single-value int range still ok", """
fn f(x: int<5..5>) -> i32 {
    return x
}
""")
expect_ok("distinct parameters still ok", """
fn f(x: i32, y: i32) -> i32 {
    return x + y
}
""")

# --- 同じヘッダを2つの .dsr が import してもリンクできる（weak_odr） ---
# ヘッダ（.dsrh）の関数と、その中の static は weak_odr で出す。以前は
# 普通の dso_local 定義だったので、同じヘッダを import した .dsr を
# 2つ一緒にリンクすると多重定義で落ちていた（stdlib.dsrh でも同じ）。
ir = expect_ok("non-header fn linkage", """
fn plain(x: i32) -> i32 { return x }
""")
if "define dso_local" in ir and "weak_odr" not in ir:
    print("ok: non-header fn stays dso_local")
else:
    FAILED.append("non-header fn linkage")
    print("FAIL: non-header fn linkage changed")
if shutil.which("clang++"):
    with tempfile.TemporaryDirectory() as td:
        _write(os.path.join(td, "cnt.dsrh"),
               "fn hcount() -> i32 {\n static c: array<i32, 4>\n"
               " c[0] = c[0] + 1\n return c[0]\n}\n")
        for _m in ("a", "b"):
            _write(os.path.join(td, f"{_m}.dsr"),
                   'import "cnt.dsrh";\nimport "stdlib.dsrh";\n'
                   f"fn c{_m}() -> i32 {{ return hcount() }}\n")
        _write(os.path.join(td, "m.cpp"),
               'extern "C" int ca(); extern "C" int cb();\n'
               "int main() { ca(); ca(); return cb() == 3 ? 0 : 1; }\n")
        _ll = os.path.join(td, "a.ll")
        r = subprocess.run([sys.executable, os.path.join(_here, "dragster.py"),
                            os.path.join(td, "a.dsr"), _ll],
                           capture_output=True, text=True)
        _txt = open(_ll).read() if r.returncode == 0 else ""
        if "define weak_odr dso_local" in _txt and \
                "@hcount.c = weak_odr dso_local global" in _txt:
            print("ok: header fn and its static are weak_odr")
        else:
            FAILED.append("header weak_odr IR")
            print("FAIL: header fn/static not weak_odr")
        _modes = [[]] + ([["--cxx=g++"]] if shutil.which("g++") else [])
        for _extra in _modes:
            _lab = " ".join(_extra) or "clang"
            _exe = os.path.join(td, "m" + ("_g" if _extra else ""))
            r = subprocess.run(
                [sys.executable, os.path.join(_here, "dragster.py")] + _extra
                + ["-o", _exe, os.path.join(td, "a.dsr"),
                   os.path.join(td, "b.dsr"), os.path.join(td, "m.cpp")],
                capture_output=True, text=True, cwd=td)
            if r.returncode != 0:
                FAILED.append(f"two modules import same header ({_lab})")
                print(f"FAIL two modules import same header ({_lab}): "
                      f"{r.stderr[-400:]}")
                continue
            r = subprocess.run([_exe], capture_output=True, text=True)
            if r.returncode == 0:
                print("ok: two modules import same header, "
                      f"one shared static ({_lab})")
            else:
                FAILED.append(f"header static shared ({_lab})")
                print(f"FAIL: header static not shared ({_lab})")



# --- NaN / 無限大 / f16 変換の実行時テスト ---
# min/max は NaN でないほうを返し、clamp は NaN を通す。
# f16 変換は 65504 が最大有限値で、それを超えると inf になる。
_nan_src = """
fn dmin(a: f32, b: f32) -> f32 { return min(a, b) }
fn dmax(a: f32, b: f32) -> f32 { return max(a, b) }
fn dclamp(a: f32) -> f32 { return clamp(a, -128.0, 128.0) }
fn dclamp16(a: f32) -> f32 {
    return f32(clamp(f16(a), -128.0, 128.0))
}
fn dclampv(p: ptr<f32>, q: ptr<f32, mut>) -> void {
    vstore(q, 0, clamp(vload8(p, 0), -1.0, 1.0))
}
fn dlt(a: f32, b: f32) -> i32 { return a < b ? 1 : 0 }
fn dne(a: f32, b: f32) -> i32 { return a != b ? 1 : 0 }
fn deq(a: f32, b: f32) -> i32 { return a == b ? 1 : 0 }
fn dto16(a: f32) -> f32 { return f32(f16(a)) }
"""
_nan_ir = compile_src(_nan_src)
if "@llvm.maximum.f32" in _nan_ir and "@llvm.minimum.f32" in _nan_ir \
        and "@llvm.maximum.f16" in _nan_ir \
        and "@llvm.minnum.f32" in _nan_ir \
        and "@llvm.maxnum.f32" in _nan_ir:
    print("ok: clamp/min/max IR (maximum/minimum vs minnum/maxnum)")
else:
    FAILED.append("clamp/min/max IR")
    print("FAIL: clamp/min/max IR")
if shutil.which("clang++") or os.path.exists(CLANG):
    with tempfile.TemporaryDirectory() as _td:
        _ll = os.path.join(_td, "nan.ll")
        _cpp = os.path.join(_td, "nan.cpp")
        _exe = os.path.join(_td, "nan")
        open(_ll, "w").write(_nan_ir)
        open(_cpp, "w").write(r"""
#include <cmath>
#include <cstdio>
extern "C" float dmin(float, float);
extern "C" float dmax(float, float);
extern "C" float dclamp(float);
extern "C" float dclamp16(float);
extern "C" void dclampv(const float*, float*);
extern "C" int dlt(float, float);
extern "C" int dne(float, float);
extern "C" int deq(float, float);
extern "C" float dto16(float);
static int bad = 0;
static void eq(const char* n, float got, float want) {
    if (!(got == want)) { printf("FAIL %s: %f != %f\n", n, got, want); bad = 1; }
}
static void isna(const char* n, float got) {
    if (!std::isnan(got)) { printf("FAIL %s: %f not NaN\n", n, got); bad = 1; }
}
int main() {
    float nan = NAN, inf = INFINITY;
    eq("min(nan,1)", dmin(nan, 1), 1);
    eq("min(1,nan)", dmin(1, nan), 1);
    eq("max(nan,1)", dmax(nan, 1), 1);
    eq("max(1,nan)", dmax(1, nan), 1);
    isna("min(nan,nan)", dmin(nan, nan));
    eq("min(inf,1)", dmin(inf, 1), 1);
    eq("max(-inf,1)", dmax(-inf, 1), 1);
    eq("min(-inf,inf)", dmin(-inf, inf), -inf);
    isna("clamp(nan)", dclamp(nan));
    eq("clamp(inf)", dclamp(inf), 128);
    eq("clamp(-inf)", dclamp(-inf), -128);
    eq("clamp(200)", dclamp(200), 128);
    eq("clamp(-200)", dclamp(-200), -128);
    eq("clamp(3)", dclamp(3), 3);
    isna("clamp16(nan)", dclamp16(nan));
    eq("clamp16(inf)", dclamp16(inf), 128);
    eq("clamp16(70000)", dclamp16(70000), 128);
    alignas(32) float in[8] = {nan, inf, -inf, 2, -2, 0.5f, -0.5f, 1};
    alignas(32) float out[8] = {};
    dclampv(in, out);
    isna("clampv[0]", out[0]);
    eq("clampv[1]", out[1], 1);
    eq("clampv[2]", out[2], -1);
    eq("clampv[3]", out[3], 1);
    eq("clampv[5]", out[5], 0.5f);
    if (dlt(nan, 1) != 0 || dne(nan, nan) != 1 || deq(nan, nan) != 0
        || dlt(-inf, inf) != 1 || deq(inf, inf) != 1) {
        printf("FAIL comparisons\n"); bad = 1;
    }
    eq("to16(65504)", dto16(65504), 65504);
    eq("to16(65520)", dto16(65520), inf);
    eq("to16(70000)", dto16(70000), inf);
    eq("to16(-70000)", dto16(-70000), -inf);
    eq("to16(inf)", dto16(inf), inf);
    isna("to16(nan)", dto16(nan));
    return bad;
}
""")
        _r = subprocess.run([CLANG, "-O2", "-march=native", _ll, _cpp,
                             "-o", _exe], capture_output=True, text=True)
        if _r.returncode != 0:
            FAILED.append("NaN runtime build")
            print(f"FAIL NaN runtime build: {_r.stderr[-400:]}")
        else:
            _r = subprocess.run([_exe], capture_output=True, text=True)
            if _r.returncode == 0:
                print("ok: NaN/inf/clamp/f16 runtime")
            else:
                FAILED.append("NaN runtime")
                print(f"FAIL NaN runtime: {_r.stdout} {_r.stderr}")


if FAILED:
    print(f"\n{len(FAILED)} FAILED: {FAILED}")
    sys.exit(1)
print("\nall tests passed")
