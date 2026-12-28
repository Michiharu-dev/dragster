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
        subprocess.run([clang, "-O2", *clang_args, "-S", str(ll),
                        "-o", str(out)], check=True,
                       capture_output=True, text=True)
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

    print("test_gpu: ok")


if __name__ == "__main__":
    main()
