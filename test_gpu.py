#!/usr/bin/env python3
"""GPU カーネル最小機能の回帰テスト。

IR の形（@kernel / @group / addrspace(1) / ID / barrier / f16）を
固定し、clang があれば gfx1201 と sm_90 の命令生成まで確かめる。
実機実行は examples/gpu_saxpy_hip.cpp 側の担当。
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dragster import Codegen, Parser, tokenize  # noqa: E402

SAXPY = """
@kernel
@group(256)
fn saxpy(x: ptr<f32>, y: ptr<f32, mut>, a: f32, n: i32) -> void {
    i = group_id(0) * 256 + local_id(0)
    if i < n {
        y[i] = a * x[i] + y[i]
    }
    barrier()
}
"""

GATE16 = """
@kernel
@group(128)
fn gate(x: ptr<f16>, w: ptr<f16>, y: ptr<f16, mut>, n: i32) -> void {
    i = group_id(0) * 128 + local_id(0)
    if i < n {
        h: f16 = fma(x[i], w[i], f16(0.5))
        y[i] = f16(f32(h) + 1.0)
    }
}
"""


def gen(src, triple, cpu):
    return Codegen(Parser(tokenize(src)).parse_program(),
                   llvm_version=18, target_triple=triple,
                   target_cpu=cpu).generate()


def expect_error(src, triple, cpu, needle):
    try:
        gen(src, triple, cpu)
    except (SyntaxError, ValueError) as e:
        assert needle in str(e), (needle, e)
    else:
        raise AssertionError(f"expected error containing {needle!r}")


def asm(ir, clang_args):
    clang = shutil.which("clang")
    if not clang:
        return None
    with tempfile.TemporaryDirectory() as td:
        ll = Path(td) / "k.ll"
        out = Path(td) / "k.s"
        ll.write_text(ir)
        r = subprocess.run([clang, "-O2", *clang_args, "-S",
                            str(ll), "-o", str(out)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            if "No available targets" in r.stderr:
                return None  # そのバックエンドが無い clang
            raise AssertionError(r.stderr)
        return out.read_text()


def main():
    amd = gen(SAXPY, "amdgcn-amd-amdhsa", "gfx1201")
    assert "define dso_local amdgpu_kernel void @saxpy(" in amd
    assert amd.count("ptr addrspace(1)") >= 2
    assert '"amdgpu-flat-work-group-size"="256,256"' in amd
    assert "!reqd_work_group_size" in amd
    assert "@llvm.amdgcn.workitem.id.x()" in amd
    assert "@llvm.amdgcn.workgroup.id.x()" in amd
    assert 'fence syncscope("workgroup") release' in amd
    assert "call void @llvm.amdgcn.s.barrier()" in amd
    assert 'fence syncscope("workgroup") acquire' in amd

    nv = gen(SAXPY, "nvptx64-nvidia-cuda", "sm_90")
    assert nv.count("ptr addrspace(1)") >= 2
    assert '!nvvm.annotations = !{' in nv
    assert '!"kernel", i32 1, !"maxntidx", i32 256' in nv
    assert "@llvm.nvvm.read.ptx.sreg.tid.x()" in nv
    assert "@llvm.nvvm.read.ptx.sreg.ctaid.x()" in nv
    assert "call void @llvm.nvvm.barrier0()" in nv

    gate = gen(GATE16, "amdgcn-amd-amdhsa", "gfx1201")
    assert "load half" in gate
    assert "store half" in gate
    assert "@llvm.fma.f16(half" in gate
    assert "fpext half" in gate and "to float" in gate
    assert "fptrunc float" in gate and "to half" in gate

    # CPU 向け @kernel は行番号付きエラー
    expect_error("@kernel\nfn k() -> void {}",
                 "x86_64-unknown-linux-gnu", None,
                 "line 1: @kernel k needs a GPU target triple")
    expect_error("@kernel\nfn k() -> i32 { return 1 }",
                 "amdgcn-amd-amdhsa", "gfx1201",
                 "line 2: @kernel k must return void")
    expect_error("@group(64)\nfn k() -> void {}",
                 "amdgcn-amd-amdhsa", "gfx1201",
                 "line 1: @group on k needs @kernel")
    expect_error("fn k() -> i32 { return local_id(0) }",
                 "x86_64-unknown-linux-gnu", None,
                 "line 1: local_id() needs a GPU target triple")
    expect_error("@kernel fn k() -> void { x = local_id(3) }",
                 "amdgcn-amd-amdhsa", "gfx1201",
                 "dimension must be a constant 0, 1, or 2")

    amd_asm = asm(amd, ["-target", "amdgcn-amd-amdhsa",
                        "-mcpu=gfx1201", "-nogpulib"])
    if amd_asm is not None:
        assert ".amdhsa_kernel saxpy" in amd_asm
        assert "global_load_b32" in amd_asm
        assert "global_store_b32" in amd_asm
        assert "s_barrier" in amd_asm
    nv_asm = asm(nv, ["-target", "nvptx64-nvidia-cuda",
                      "-march=sm_90"])
    if nv_asm is not None:
        assert ".visible .entry saxpy" in nv_asm
        assert ".maxntid 256" in nv_asm
        # clang 18 は .f32、clang 23 は .b32 で出す
        assert ("ld.global.b32" in nv_asm
                or "ld.global.f32" in nv_asm)
        assert ("st.global.b32" in nv_asm
                or "st.global.f32" in nv_asm)
        assert "bar.sync" in nv_asm
    gate_asm = asm(gate, ["-target", "amdgcn-amd-amdhsa",
                          "-mcpu=gfx1201", "-nogpulib"])
    if gate_asm is not None:
        assert "v_fma_f16" in gate_asm
        assert "global_store_b16" in gate_asm

    # BoardMix gate 例と vec<f16,2> の packed fma
    gate_src = (Path(__file__).resolve().parent / "examples"
                / "gpu_gate.dsr").read_text()
    gate_amd = gen(gate_src, "amdgcn-amd-amdhsa", "gfx1201")
    assert "amdgpu_kernel void @gate_f16(" in gate_amd
    assert "amdgpu_kernel void @gate_f32acc(" in gate_amd
    assert '"amdgpu-flat-work-group-size"="320,320"' in gate_amd
    gate_amd_asm = asm(gate_amd, ["-target", "amdgcn-amd-amdhsa",
                                  "-mcpu=gfx1201", "-nogpulib"])
    if gate_amd_asm is not None:
        assert "v_fmac_f16" in gate_amd_asm
        # clip は clang 23 で v_med3_num_f16、clang 18 では
        # v_pk_max_num_f16 + v_pk_min_num_f16 になる
        assert ("v_med3_num_f16" in gate_amd_asm
                or ("v_pk_max_num_f16" in gate_amd_asm
                    and "v_pk_min_num_f16" in gate_amd_asm))
        assert "global_store_b16" in gate_amd_asm
    pk = gen("""
fn pk(a: vec<f16,2>, b: vec<f16,2>, c: vec<f16,2>) -> vec<f16,2> {
    return fma(a, b, c)
}
""", "amdgcn-amd-amdhsa", "gfx1201")
    assert "@llvm.fma.v2f16" in pk
    pk_asm = asm(pk, ["-target", "amdgcn-amd-amdhsa",
                      "-mcpu=gfx1201", "-nogpulib"])
    if pk_asm is not None:
        assert "v_pk_fma_f16" in pk_asm

    # wmma / sqrt / rsqrt / vec 定数添字 / ローカル配列
    wmma_src = """
@kernel
@group(64)
fn k(a: ptr<f16>, b: ptr<f16>, y: ptr<f32, mut>, x: ptr<f32>) -> void {
    va = vload8(a, 0)
    vb = vload8(b, 0)
    vc: vec<f32, 8> = 0.0
    t = wmma(va, vb, vc)
    arr: array<f32, 8>
    @unroll(full)
    for i in 0..8 { arr[i] = t[i] }
    s: f32 = 0.0
    @unroll(full)
    for i in 0..8 { s += arr[i] }
    y[local_id(0)] = s + sqrt(x[0]) + rsqrt(x[1])
}
@kernel
@group(32)
fn k2(y: ptr<f32, mut>, x: ptr<f32>) -> void {
    rows: array<vec<f32, 8>, 4>
    @unroll(full)
    for i in 0..4 { rows[i] = vload8(x, i * 8) }
    s: f32 = 0.0
    @unroll(full)
    for i in 0..4 { s += rows[i][0] }
    y[local_id(0)] = s
}
"""
    wir = gen(wmma_src, "amdgcn-amd-amdhsa", "gfx1201")
    assert ("@llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v8f16"
            in wir)
    assert "@llvm.sqrt.f32" in wir
    assert "@llvm.amdgcn.rsq.f32" in wir
    assert "extractelement <8 x float>" in wir
    assert "alloca [8 x float]" in wir
    assert "alloca [4 x <8 x float>]" in wir
    wasm = asm(wir, ["-target", "amdgcn-amd-amdhsa",
                      "-mcpu=gfx1201", "-nogpulib"])
    if wasm is not None:
        assert "v_wmma_f32_16x16x16_f16" in wasm
        assert "sqrt_f32" in wasm
        assert "rsq_f32" in wasm
        # @unroll(full) のローカル配列は scratch に落ちない
        assert "private_segment_fixed_size 0" in wasm
    expect_error(wmma_src, "nvptx64-nvidia-cuda", "sm_90",
                 "wmma needs AMD gfx1201")
    expect_error(wmma_src.replace("@group(64)", "@group(48)"),
                 "amdgcn-amd-amdhsa", "gfx1201",
                 "multiple of 32")
    expect_error("""
@kernel
@group(32)
fn k(y: ptr<f32, mut>) -> void { y[0] = rsqrt(2.0) }
""", "nvptx64-nvidia-cuda", "sm_90", "rsqrt needs AMD gfx1201")
    expect_error("""
fn f(v: vec<f32, 8>, i: i32) -> f32 { return v[i] }
""", "amdgcn-amd-amdhsa", "gfx1201", "vec index must be a constant")

    # --hsaco 1コマンド生成と scratch 警告
    import os
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "k.dsr"
        src.write_text(wmma_src)
        out = Path(td) / "k.hsaco"
        r = subprocess.run(
            [sys.executable, str(Path(__file__).resolve().parent
                                 / "dragster.py"),
             "--hsaco", "-o", str(out), str(src)],
            capture_output=True, text=True)
        if shutil.which("clang"):
            assert r.returncode == 0, r.stderr
            assert out.exists() and out.stat().st_size > 0
            assert "scratch" not in r.stderr
            src.write_text("""
@kernel
@group(64)
fn k(y: ptr<f32, mut>, n: i32) -> void {
    arr: array<f32, 64>
    for i in 0..64 { arr[i] = 1.0 }
    y[local_id(0)] = arr[n]
}
""")
            r = subprocess.run(
                [sys.executable, str(Path(__file__).resolve().parent
                                     / "dragster.py"),
                 "--hsaco", "-o", str(out), str(src)],
                capture_output=True, text=True)
            assert r.returncode == 0, r.stderr
            assert "scratch" in r.stderr

    packed_src = (Path(__file__).resolve().parent / "examples"
                  / "gpu_gate_packed.dsr").read_text()
    packed_asm = asm(gen(packed_src, "amdgcn-amd-amdhsa",
                         "gfx1201"),
                     ["-target", "amdgcn-amd-amdhsa",
                      "-mcpu=gfx1201", "-nogpulib"])
    if packed_asm is not None:
        assert "v_pk_fma_f16" in packed_asm
        assert "global_load_b32" in packed_asm
        assert "global_load_b64" in packed_asm


    # NaN: min/max は NaN でないほう、clamp は NaN を通す。
    # 比較・f16 変換 (65504 超は inf) も IR/asm で固定する。
    nan_src = """
@kernel
@group(64)
fn nk(x: ptr<f32>, h: ptr<f16>, y: ptr<f32, mut>,
      yh: ptr<f16, mut>) -> void {
    i = local_id(0)
    a = x[i]
    y[i] = clamp(a, -128.0, 128.0) + min(a, 1.0) + max(a, 1.0)
    y[i + 64] = a != a ? 1.0 : 0.0
    y[i + 128] = a < 1.0 ? 1.0 : 0.0
    yh[i] = clamp(h[i], -128.0, 128.0)
    yh[i + 64] = f16(a)
    v = vload8(x, i * 8)
    vstore(y, i * 8 + 256, clamp(v, -1.0, 1.0))
    w = vload2(h, i * 2)
    vstore(yh, i * 2 + 128, clamp(w, -1.0, 1.0))
    arr: array<f16, 8>
    rows: array<vec<f16, 8>, 4>
    @unroll(full)
    for j in 0..8 { arr[j] = clamp(h[j], -128.0, 128.0) }
    @unroll(full)
    for j in 0..4 { rows[j] = vload8(h, j * 8) }
    t: f16 = f16(0.0)
    @unroll(full)
    for j in 0..8 { t += arr[j] }
    @unroll(full)
    for j in 0..4 { t += rows[j][0] }
    yh[i + 192] = t
}
"""
    nir = gen(nan_src, "amdgcn-amd-amdhsa", "gfx1201")
    assert "@llvm.maximum.f32" in nir and "@llvm.minimum.f32" in nir
    assert "@llvm.maximum.f16" in nir and "@llvm.minimum.f16" in nir
    assert "@llvm.maximum.v8f32" in nir
    assert "@llvm.maximum.v2f16" in nir
    assert "@llvm.minnum.f32" in nir and "@llvm.maxnum.f32" in nir
    assert "fcmp une" in nir and "fcmp olt" in nir
    assert "fptrunc float" in nir and "to half" in nir
    assert "alloca [8 x half]" in nir
    assert "alloca [4 x <8 x half>]" in nir
    nasm = asm(nir, ["-target", "amdgcn-amd-amdhsa",
                     "-mcpu=gfx1201", "-nogpulib"])
    if nasm is not None:
        # maximum+minimum は gfx1201 で1命令に融合する
        assert "v_maximumminimum_f32" in nasm
        assert ("v_maximumminimum_f16" in nasm
                or ("v_pk_maximum_f16" in nasm
                    and "v_pk_minimum_f16" in nasm))
        assert "private_segment_fixed_size 0" in nasm
    nnv = gen(nan_src, "nvptx64-nvidia-cuda", "sm_90")
    assert "@llvm.maximum.f32" in nnv
    nnv_asm = asm(nnv, ["-target", "nvptx64-nvidia-cuda",
                        "-march=sm_90"])
    if nnv_asm is not None:
        assert "max.NaN.f32" in nnv_asm
        assert "min.NaN.f32" in nnv_asm
    # clamp の型エラーは行番号付き
    expect_error("fn f(x: i32) -> i32 { return clamp(x, 0, 1) }",
                 "amdgcn-amd-amdhsa", "gfx1201",
                 "line 1: clamp(x, lo, hi) needs f32/f16")
    expect_error("fn f(x: f64) -> f64 { return clamp(x, 0.0, 1.0) }",
                 "amdgcn-amd-amdhsa", "gfx1201",
                 "line 1: clamp(x, lo, hi) needs f32/f16")
    expect_error(
        "fn f(x: vec<f32,8>, y: vec<f32,4>) -> vec<f32,8> "
        "{ return clamp(x, y, y) }",
        "amdgcn-amd-amdhsa", "gfx1201", "line 1: clamp:")
    expect_error("fn f(x: f32) -> f32 { return clamp(x, 0.0) }",
                 "amdgcn-amd-amdhsa", "gfx1201",
                 "clamp: expected 3 args, got 2")
    expect_error("""
@kernel
@group(32)
fn k(y: ptr<f32, mut>) -> void {
    arr: array<i32, 8>
    y[0] = 1.0
}
""", "amdgcn-amd-amdhsa", "gfx1201",
                 "kernel local array element must be f32, f16")

    print("test_gpu: ok")


if __name__ == "__main__":
    main()
