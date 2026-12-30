#!/usr/bin/env python3
"""字句と小さな文法のテスト。

- vec の添字が定数でないとき・範囲外のときは行番号付きエラー
  （以前は変数添字で "line 0" と出ていた）

実行: python3 test_syntax.py
"""
import os
import sys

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

if FAILED:
    print(f"\n{len(FAILED)} FAILED: {FAILED}")
    sys.exit(1)
print("\nsyntax tests: all ok")
