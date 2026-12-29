#!/usr/bin/env python3
"""@parallel(host) と dragster_pool_sleep() の回帰テスト。

- host 形式: part/parts が署名末尾に付き、担当範囲だけ実行される。
  parts=1・2・3・7・回数より多い数で、全 part の合計が逐次版と
  完全に一致し、各要素がちょうど1回だけ書かれること。
- 端数は前の part から配る（担当回数の列で確認）。
- プール/pthread コードを出さず、Windows triple でも生成できる。
- ループ外書き込み・2個目の host・通常 @parallel との併用・
  part/parts 引数衝突・本体直下 break/return はエラー。
- pool sleep: 既定では何も出さず（既存 @parallel の IR は従来通り）、
  --export-pool-sleep[=名前] のときだけ C から呼べる関数を出し、
  Dragster 内組み込み参照だけなら internal で出す。眠らせた後の
  CPU 使用がほぼ 0 で、次の @parallel で起きて正しく計算すること。
  @parallel 入り .dsr 2 個のリンク（オプションなし／別名 export）。
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dragster import Codegen, Parser, dsr_header_text, tokenize  # noqa: E402

CHECKS = 0


def check(cond, msg=""):
    global CHECKS
    CHECKS += 1
    assert cond, msg


def gen(src, triple="", check_mode=False, export=None):
    return Codegen(Parser(tokenize(src)).parse_program(),
                   llvm_version=18, target_triple=triple,
                   check=check_mode,
                   export_pool_sleep=export).generate()


def expect_error(src, needle, triple=""):
    try:
        gen(src, triple)
    except (SyntaxError, ValueError) as e:
        check(needle in str(e), (needle, e))
    else:
        raise AssertionError(f"expected error containing {needle!r}")


HOST_SRC = """
fn fill(y: ptr<i32, mut>, cnt: ptr<i32, mut>, lo: i32, hi: i32) -> void {
    @parallel(host)
    for i in lo..hi {
        y[i - lo] = i * i + 1
        cnt[i - lo] = cnt[i - lo] + 1
    }
}
fn fill_inc(y: ptr<i32, mut>, cnt: ptr<i32, mut>, lo: i32, hi: i32) -> void {
    @parallel(host)
    for i in lo..=hi {
        y[i - lo] = i
        cnt[i - lo] = cnt[i - lo] + 1
    }
}
fn par_scale(y: ptr<f32, mut>, x: ptr<f32>, n: i32) -> void {
    @parallel
    for i in 0..n {
        y[i] = x[i] * 3.0
    }
}
fn sleep_now() -> void {
    dragster_pool_sleep()
}
"""

C_MAIN = r"""
#include <stdio.h>
#include <string.h>
#include <time.h>
void fill(int*, int*, int, int, int, int);
void fill_inc(int*, int*, int, int, int, int);
void par_scale(float*, const float*, int);
void sleep_now(void);
static int fails = 0;
#define EXPECT(cond) do { if (!(cond)) { \
    printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #cond); fails++; } \
    } while (0)
static void run_case(int lo, int hi, int parts) {
    int n = hi - lo;
    static int y[512], cnt[512];
    for (int i = 0; i < n; i++) { y[i] = -777; cnt[i] = 0; }
    for (int part = 0; part < parts; part++)
        fill(y, cnt, lo, hi, part, parts);
    for (int i = 0; i < n; i++) {
        int v = lo + i;
        EXPECT(y[i] == v * v + 1);   /* 逐次版と完全一致 */
        EXPECT(cnt[i] == 1);         /* 漏れ・重なりなし */
    }
}
int main(void) {
    int partss[] = {1, 2, 3, 7, 100};
    for (int k = 0; k < 5; k++) {
        run_case(0, 100, partss[k]);     /* 端数あり (100 % 7 = 2) */
        run_case(0, 10, partss[k]);      /* parts > 回数を含む */
        run_case(-30, 25, partss[k]);    /* 負の lo */
        run_case(5, 5, partss[k]);       /* 空範囲 */
        run_case(0, 1, partss[k]);
    }
    /* 端数の配り方: 10回を3分割 -> 4,3,3（前から1回ずつ） */
    {
        int y[16], cnt[16];
        int expect_len[3] = {4, 3, 3};
        for (int part = 0; part < 3; part++) {
            memset(cnt, 0, sizeof cnt);
            fill(y, cnt, 0, 10, part, 3);
            int got = 0;
            for (int i = 0; i < 10; i++) got += cnt[i];
            EXPECT(got == expect_len[part]);
            /* 担当は連続区間 [start, start+len) */
            int start = part == 0 ? 0 : (part == 1 ? 4 : 7);
            for (int i = 0; i < 10; i++)
                EXPECT(cnt[i] == (i >= start &&
                                  i < start + expect_len[part]));
        }
    }
    /* inclusive 範囲 */
    {
        int y[16], cnt[16];
        memset(cnt, 0, sizeof cnt);
        for (int part = 0; part < 3; part++)
            fill_inc(y, cnt, 2, 8, part, 3);
        for (int i = 0; i < 7; i++) {
            EXPECT(y[i] == i + 2);
            EXPECT(cnt[i] == 1);
        }
    }
    /* 範囲外 part/parts は何もしない */
    {
        int y[4] = {-1, -1, -1, -1}, cnt[4] = {0, 0, 0, 0};
        fill(y, cnt, 0, 4, -1, 2);
        fill(y, cnt, 0, 4, 2, 2);
        fill(y, cnt, 0, 4, 0, 0);
        fill(y, cnt, 0, 4, 0, -3);
        for (int i = 0; i < 4; i++) EXPECT(y[i] == -1 && cnt[i] == 0);
    }
    /* pool_sleep: 眠らせてから次の @parallel で起きて正しく計算 */
    {
        static float x[4096], y[4096];
        for (int i = 0; i < 4096; i++) x[i] = (float)i;
        sleep_now();  /* 一度も @parallel 前に呼んでも固まらない */
        par_scale(y, x, 4096);
        for (int i = 0; i < 4096; i++) EXPECT(y[i] == 3.0f * i);
        for (int round = 0; round < 20; round++) {
            sleep_now();
            struct timespec ts = {0, 20 * 1000 * 1000};
            nanosleep(&ts, NULL);  /* ワーカが眠る時間を置く */
            memset(y, 0, sizeof y);
            par_scale(y, x, 4096);
            for (int i = 0; i < 4096; i++)
                EXPECT(y[i] == 3.0f * i);
        }
    }
    if (fails) { printf("%d failures\n", fails); return 1; }
    printf("ok\n");
    return 0;
}
"""


def main():
    # --- IR の形 ---
    ir = gen(HOST_SRC)
    check("i32 noundef %part, i32 noundef %parts" in ir, ir[:2000])
    # 組み込み参照のみ: internal で出し、外には見せない
    check("define internal void @dragster.pool.sleep()" in ir)
    check("call void @dragster.pool.sleep()" in ir)
    check("@dragster_pool_sleep" not in ir)
    check("@dragster.pool.sleep.requested" in ir)

    par_only = """
fn par_scale(y: ptr<f32, mut>, x: ptr<f32>, n: i32) -> void {
    @parallel
    for i in 0..n { y[i] = x[i] * 3.0 }
}
"""
    # 既定: sleep の仕掛けは一切出ない（従来 IR と同じ形）
    ir = gen(par_only)
    check("sleep.requested" not in ir)
    check("pool_sleep" not in ir)
    check("@dragster.pool.sleep()" not in ir)
    # --export-pool-sleep（名前省略相当）: C から呼べる形で出る
    ir = gen(par_only, export="dragster_pool_sleep")
    check("define dso_local void @dragster_pool_sleep()" in ir)
    check("@dragster.pool.sleep.requested" in ir)
    # 別名 export + 組み込み参照: 実装は1つ、組み込みもその名前を呼ぶ
    ir = gen(HOST_SRC, export="my_pool_sleep")
    check("define dso_local void @my_pool_sleep()" in ir)
    check("call void @my_pool_sleep()" in ir)
    check("@dragster_pool_sleep" not in ir)
    check("define internal void @dragster.pool.sleep" not in ir)
    # --check 版でも export できる
    ir = gen(par_only, check_mode=True, export="dragster_pool_sleep")
    check("define dso_local void @dragster_pool_sleep()" in ir)

    host_only = """
fn f(y: ptr<f32, mut>, n: i32) -> void {
    @parallel(host)
    @simd
    for i in 0..n { y[i] = y[i] * 2.0 }
}
"""
    ir = gen(host_only)
    check("pthread" not in ir, "host-only must not emit pthread")
    check("dragster.pool" not in ir, "host-only must not emit pool")
    # Windows triple でも生成できる（通常 @parallel はエラー）
    ir_w = gen(host_only, "x86_64-pc-windows-msvc")
    check("pthread" not in ir_w)
    check("%part" in ir_w and "%parts" in ir_w)
    # --check 版でも生成できる
    gen(host_only, check_mode=True)
    check(True)

    # ヘッダー: part/parts。pool sleep 宣言は export 指定時だけ
    hdr = dsr_header_text(
        Parser(tokenize(HOST_SRC)).parse_program(), "x.dsr")
    check("void fill(int32_t* y, int32_t* cnt, int32_t lo, "
          "int32_t hi, int32_t part, int32_t parts);" in hdr, hdr)
    check("pool_sleep" not in hdr, hdr)
    hdr = dsr_header_text(
        Parser(tokenize(HOST_SRC)).parse_program(), "x.dsr",
        export_pool_sleep="my_pool_sleep")
    check("void my_pool_sleep(void);" in hdr, hdr)
    hdr_host = dsr_header_text(
        Parser(tokenize(host_only)).parse_program(), "x.dsr")
    check("int32_t part, int32_t parts" in hdr_host, hdr_host)
    check("dragster_pool_sleep" not in hdr_host, hdr_host)

    # --- エラー系 ---
    expect_error("""
fn f(y: ptr<i32, mut>, n: i32) -> void {
    @parallel(host)
    for i in 0..n { y[i] = i }
    @parallel(host)
    for i in 0..n { y[i] = i }
}
""", "only one @parallel(host)")
    expect_error("""
fn f(y: ptr<i32, mut>, n: i32) -> void {
    y[0] = 1
    @parallel(host)
    for i in 0..n { y[i] = i }
}
""", "write outside the @parallel(host) loop")
    expect_error("""
fn g() -> i32 { return 1 }
fn f(y: ptr<i32, mut>, n: i32) -> void {
    t = g()
    @parallel(host)
    for i in 0..n { y[i] = i + t }
}
""", "outside the @parallel(host) loop")
    expect_error("""
fn f(y: ptr<i32, mut>, n: i32) -> void {
    @parallel
    for i in 0..n { y[i] = i }
    @parallel(host)
    for i in 0..n { y[i] = i }
}
""", "cannot be combined")
    expect_error("""
fn f(y: ptr<i32, mut>, n: i32, part: i32) -> void {
    @parallel(host)
    for i in 0..n { y[i] = i }
}
""", "collides with the part/parts")
    expect_error("""
fn f(y: ptr<i32, mut>, n: i32) -> void {
    @parallel(host)
    for i in 0..n {
        if i > 3 { break }
        y[i] = i
    }
}
""", "break in a @parallel(host) loop")
    expect_error("""
fn f(y: ptr<i32, mut>, n: i32) -> i32 {
    @parallel(host)
    for i in 0..n {
        if i > 3 { return i }
        y[i] = i
    }
    return 0
}
""", "return inside @parallel(host)")
    expect_error("""
fn f(y: ptr<i32, mut>, n: i32) -> void {
    @parallel(bogus)
    for i in 0..n { y[i] = i }
}
""", "must be a number or 'host'")
    expect_error("""
fn f(y: ptr<i32, mut>, n: i32) -> void {
    for k in 0..2 {
        @parallel(host)
        for i in 0..n { y[i] = i }
    }
}
""", "nested inside another loop")
    expect_error("""
fn f() -> void { dragster_pool_sleep() }
""", "not supported on Windows",
                 triple="x86_64-pc-windows-msvc")
    # --export-pool-sleep: @parallel が無いモジュールはエラー
    for src in ("fn f() -> void { }\n", host_only):
        try:
            gen(src, export="dragster_pool_sleep")
        except ValueError as e:
            check("no @parallel loop" in str(e), e)
        else:
            raise AssertionError("export without @parallel")
    # 名前が C 識別子でない / 既存関数と衝突
    try:
        gen(par_only, export="9bad-name")
    except ValueError as e:
        check("bad --export-pool-sleep name" in str(e), e)
    else:
        raise AssertionError("bad export name")
    try:
        gen(par_only, export="par_scale")
    except ValueError as e:
        check("collides" in str(e), e)
    else:
        raise AssertionError("export name collision")
    # ローカル準備計算と return は許す
    gen("""
fn f(y: ptr<i32, mut>, n: i32) -> i32 {
    m = n * 2
    @parallel(host)
    for i in 0..n { y[i] = i + m }
    return m
}
""")
    check(True)

    # --- 実行時照合 ---
    clang = shutil.which("clang") or shutil.which("clang++")
    if not clang:
        print(f"skip runtime tests: clang not found ({CHECKS} checks)")
        return
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "host.ll").write_text(gen(HOST_SRC))
        (td / "main.c").write_text(C_MAIN)
        exe = td / "host_test"
        r = subprocess.run(
            [clang, "-O2", "-march=native", str(td / "host.ll"),
             str(td / "main.c"), "-o", str(exe), "-pthread"],
            capture_output=True, text=True)
        check(r.returncode == 0, r.stderr)
        r = subprocess.run([str(exe)], capture_output=True,
                           text=True, timeout=60,
                           env={"DRAGSTER_THREADS": "4",
                                "PATH": "/usr/bin:/bin"})
        check(r.returncode == 0 and "ok" in r.stdout,
              r.stdout + r.stderr)
        two_dsr_runtime(clang, td)
        cli_checks(td)
    print(f"test_parallel_host: ok ({CHECKS} checks)")


PAR_A = """
fn par_a(y: ptr<f32, mut>, x: ptr<f32>, n: i32) -> void {
    @parallel
    for i in 0..n { y[i] = x[i] * 2.0 + 1.0 }
}
"""
PAR_B = """
fn par_b(y: ptr<f32, mut>, x: ptr<f32>, n: i32) -> void {
    @parallel
    for i in 0..n { y[i] = x[i] * 5.0 - 3.0 }
}
"""

# 2モジュール: 別々のプール。sleep 前・計算途中の sleep・眠らせた後の
# CPU 使用（ほぼ0）・次の @parallel での起床と正解をまとめて見る。
# SLEEP_A / SLEEP_B は export 名（無ければ呼ばない形に差し替える）。
TWO_C = r"""
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <pthread.h>
void par_a(float*, const float*, int);
void par_b(float*, const float*, int);
#ifdef SLEEP_A
void SLEEP_A(void);
#endif
#ifdef SLEEP_B
void SLEEP_B(void);
#endif
static int fails = 0;
#define EXPECT(cond) do { if (!(cond)) { \
    printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #cond); fails++; } \
    } while (0)
static float x[8192], ya[8192], yb[8192];
static void verify(void) {
    for (int i = 0; i < 8192; i++) {
        EXPECT(ya[i] == 2.0f * i + 1.0f);
        EXPECT(yb[i] == 5.0f * i - 3.0f);
    }
}
static void run_both(void) {
    memset(ya, 0, sizeof ya); memset(yb, 0, sizeof yb);
    par_a(ya, x, 8192);
    par_b(yb, x, 8192);
    verify();
}
static void *big_a(void *arg) {
    (void)arg;
    for (int r = 0; r < 200; r++) par_a(ya, x, 8192);
    return NULL;
}
static double cpu_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}
int main(void) {
    for (int i = 0; i < 8192; i++) x[i] = (float)i;
#ifdef SLEEP_A
    SLEEP_A();  /* 一度も @parallel 前 */
    SLEEP_B();
#endif
    run_both();
#ifdef SLEEP_A
    /* 片方だけ眠らせても、もう片方と次の実行は正しい */
    SLEEP_A();
    run_both();
    SLEEP_B();
    run_both();
    /* 計算の途中で呼んでも固まらず、結果も正しい */
    {
        pthread_t th;
        pthread_create(&th, NULL, big_a, NULL);
        for (int k = 0; k < 50; k++) SLEEP_A();
        pthread_join(th, NULL);
        par_b(yb, x, 8192);
        verify();
    }
    /* 眠らせた後の CPU 使用はほぼ 0（400ms 待って測る） */
    run_both();
    SLEEP_A(); SLEEP_B();
    {
        double c0 = cpu_ms();
        struct timespec ts = {0, 400 * 1000 * 1000};
        nanosleep(&ts, NULL);
        double used = cpu_ms() - c0;
        printf("cpu_ms_after_sleep=%.2f\n", used);
        EXPECT(used < 50.0);
    }
    run_both();  /* 起きて正しい答え */
#endif
    if (fails) { printf("%d failures\n", fails); return 1; }
    printf("ok\n");
    return 0;
}
"""


def two_dsr_runtime(clang, td):
    env = {"DRAGSTER_THREADS": "4", "PATH": "/usr/bin:/bin"}
    (td / "two.c").write_text(TWO_C)
    for tag, ea, eb in (("plain", None, None),
                        ("named", "sleep_a", "sleep_b")):
        (td / f"a_{tag}.ll").write_text(gen(PAR_A, export=ea))
        (td / f"b_{tag}.ll").write_text(gen(PAR_B, export=eb))
        exe = td / f"two_{tag}"
        cmd = [clang, "-O2", "-march=native",
               str(td / f"a_{tag}.ll"), str(td / f"b_{tag}.ll"),
               str(td / "two.c"), "-o", str(exe), "-pthread"]
        if ea:
            cmd += [f"-DSLEEP_A={ea}", f"-DSLEEP_B={eb}"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        check(r.returncode == 0, r.stderr)
        r = subprocess.run([str(exe)], capture_output=True,
                           text=True, timeout=60, env=env)
        check(r.returncode == 0 and "ok" in r.stdout,
              r.stdout + r.stderr)
        if ea:
            print("  " + r.stdout.strip().splitlines()[0])


def cli_checks(td):
    # CLI: --export-pool-sleep / =名前 / エラー系（IR モードと driver）
    here = Path(__file__).resolve().parent
    (td / "par.dsr").write_text(PAR_A)
    (td / "plain.dsr").write_text("fn f() -> i32 { return 1 }\n")

    def cli(*args):
        return subprocess.run(
            [sys.executable, str(here / "dragster.py"), *args],
            capture_output=True, text=True, timeout=60)

    r = cli("--export-pool-sleep", str(td / "par.dsr"),
            str(td / "o1.ll"))
    check(r.returncode == 0, r.stderr)
    check("define dso_local void @dragster_pool_sleep()"
          in (td / "o1.ll").read_text())
    r = cli("--export-pool-sleep=my_sleep", str(td / "par.dsr"),
            str(td / "o2.ll"))
    check(r.returncode == 0, r.stderr)
    check("define dso_local void @my_sleep()"
          in (td / "o2.ll").read_text())
    r = cli(str(td / "par.dsr"), str(td / "o3.ll"))
    check(r.returncode == 0, r.stderr)
    check("sleep.requested" not in (td / "o3.ll").read_text())
    r = cli("--export-pool-sleep", str(td / "plain.dsr"),
            str(td / "o4.ll"))
    check(r.returncode != 0 and "no @parallel" in r.stderr, r.stderr)
    r = cli("--export-pool-sleep=9bad", str(td / "par.dsr"),
            str(td / "o5.ll"))
    check(r.returncode != 0 and "bad --export-pool-sleep" in r.stderr,
          r.stderr)
    # driver モード（-o）でも同じオプションが効く
    (td / "main2.c").write_text(
        "#include <par.dsr>\n"
        "int main(void) { float x[4] = {1,2,3,4}, y[4];"
        " par_a(y, x, 4); dragster_pool_sleep();"
        " return y[3] == 9.0f ? 0 : 1; }\n")
    r = cli("--export-pool-sleep", "-o", str(td / "drv"),
            str(td / "par.dsr"), str(td / "main2.c"))
    check(r.returncode == 0, r.stderr)
    r = subprocess.run([str(td / "drv")], capture_output=True,
                       text=True, timeout=60)
    check(r.returncode == 0, r.stdout + r.stderr)


if __name__ == "__main__":
    main()
