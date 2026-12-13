#!/usr/bin/env python3
"""Dragster 回帰テスト。

- @parallel 本体から外側変数への書き込み（代入・複合代入・swap・
  型注釈付き宣言・タプル代入）が全てコンパイルエラーになること
- 本体ローカルの宣言・タプル代入は正常にコンパイルできること
- @parallel から呼ばれる関数の static が thread_local になること
- --check 前提検査モードが違反で abort し、正常系を通すこと
- fork 後も @parallel が動くこと（プール初期化リセット）
- @tune つまみ（定数焼き込み・候補外/未宣言/書き込み/候補衝突のエラー）
- target-cpu 等の関数属性（指定時のみ付く）

実行: python3 test_dragster.py
clang++ が見つかれば実行時テストも回す（なければコンパイル検査のみ）。
"""
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dragster import Codegen, Parser, collect_tunes, tokenize  # noqa: E402


def compile_src(src, check=False, **kw):
    fns = Parser(tokenize(src)).parse_program()
    return Codegen(fns, check=check, **kw).generate()


FAILED = []


def expect_error(name, src, **kw):
    try:
        compile_src(src, **kw)
    except ValueError as e:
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

if FAILED:
    print(f"\n{len(FAILED)} FAILED: {FAILED}")
    sys.exit(1)
print("\nall tests passed")
