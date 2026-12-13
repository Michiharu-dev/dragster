#!/usr/bin/env python3
"""Dragster 実測選択ツール（段階1）。設計は DESIGN_TUNING.md。

配布物は「ソース（候補版入り）＋コンパイルツール」。このツールが
起動したPCのCPUを調べ、@tune 候補を実測し、そのPC専用の最速版を
ビルドして選択する。本体は起動時CPU確認をしない。別PCでの動作は
保証しない。

使い方:
  python3 tune.py cpu                 # CPU情報をJSONで出す
  python3 tune.py run nn_simd         # 候補を実測して最速を選択
  python3 tune.py run nn_simd --force # キャッシュを無視して再実測

選択結果は ~/.cache/dragster/tune-<対象>.json にCPUキー付きで保存され、
同じPCでは再ビルドしない。選択されたIRと実行ファイルは
~/.cache/dragster/build-<対象>/ に置く。
"""
import argparse
import hashlib
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from dragster import Codegen, Parser, collect_tunes, tokenize  # noqa: E402

# 実測対象の登録簿。score_label はハーネス出力の行頭ラベルで、
# その行の "best X ms" を候補のスコアにする。verify は照合行の正規表現。
TARGETS = {
    "nn_simd": {
        "src": "examples/nn_simd.dsr",
        "extra_srcs": ["examples/nn.dsr"],
        "harness": "bench_simd.cpp",
        "score_label": "dot dragster simd4+pf",
        "verify": r"verify: 152 cases OK",
    },
}

# /proc/cpuinfo の flags から LLVM target-features へ写すもの（代表的なもの）
FEATURE_MAP = {
    "sse4_1": "+sse4.1", "sse4_2": "+sse4.2", "avx": "+avx",
    "avx2": "+avx2", "fma": "+fma", "f16c": "+f16c",
    "bmi1": "+bmi", "bmi2": "+bmi2", "popcnt": "+popcnt",
    "avx512f": "+avx512f", "avx512bw": "+avx512bw",
    "avx512cd": "+avx512cd", "avx512dq": "+avx512dq",
    "avx512vl": "+avx512vl", "avx512vbmi": "+avx512vbmi",
    "avx512_vbmi2": "+avx512vbmi2", "avx512_vnni": "+avx512vnni",
    "avx512_bitalg": "+avx512bitalg",
    "avx512_vpopcntdq": "+avx512vpopcntdq",
    "avx512_bf16": "+avx512bf16", "avx_vnni": "+avxvnni",
    "gfni": "+gfni", "vaes": "+vaes", "vpclmulqdq": "+vpclmulqdq",
}


def read_text(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def parse_cpu_list(text):
    """'0-3,8' 形式のCPUリストを [0,1,2,3,8] に。"""
    cpus = []
    for part in (text or "").split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            cpus.extend(range(int(lo), int(hi) + 1))
        else:
            cpus.append(int(part))
    return cpus


def cpu_info():
    """CPU情報を集める。Linux前提（/proc/cpuinfo + sysfs）。

    P/Eコア判定は可能な範囲で: hybrid PMU（cpu_core/cpu_atom）>
    cpu_capacity > 最大周波数の差。判定できなければ全コア同格
    （core_type は "unknown"、p_cores は全論理CPU）。
    """
    procs = []
    cur = {}
    text = read_text("/proc/cpuinfo") or ""
    for line in text.splitlines() + [""]:
        if not line.strip():
            if cur:
                procs.append(cur)
                cur = {}
            continue
        if ":" in line:
            k, v = line.split(":", 1)
            cur[k.strip()] = v.strip()
    first = procs[0] if procs else {}
    flags = sorted(set(first.get("flags", "").split()))

    logical = []
    for i, p in enumerate(procs):
        base = f"/sys/devices/system/cpu/cpu{i}"
        entry = {
            "id": i,
            "package": int(read_text(f"{base}/topology/physical_package_id")
                           or p.get("physical id", 0)),
            "core_id": int(read_text(f"{base}/topology/core_id")
                           or p.get("core id", i)),
            "thread_siblings": parse_cpu_list(
                read_text(f"{base}/topology/thread_siblings_list")),
            "capacity": (int(read_text(f"{base}/cpu_capacity"))
                         if read_text(f"{base}/cpu_capacity") else None),
            "max_freq_khz": (int(read_text(
                f"{base}/cpufreq/cpuinfo_max_freq"))
                if read_text(f"{base}/cpufreq/cpuinfo_max_freq") else None),
        }
        logical.append(entry)

    # 物理コアとHT相方
    phys = {}
    for e in logical:
        phys.setdefault((e["package"], e["core_id"]), []).append(e["id"])
    physical_cores = sorted(sorted(v) for v in phys.values())

    # P/E判定
    p_cores, e_cores, core_type = None, [], "unknown"
    core_list = read_text("/sys/devices/cpu_core/cpus")
    atom_list = read_text("/sys/devices/cpu_atom/cpus")
    if core_list and atom_list:
        p_cores = parse_cpu_list(core_list)
        e_cores = parse_cpu_list(atom_list)
        core_type = "hybrid-pmu"
    else:
        caps = {e["id"]: e["capacity"] for e in logical
                if e["capacity"] is not None}
        if caps and len(set(caps.values())) > 1:
            top = max(caps.values())
            p_cores = sorted(i for i, c in caps.items() if c == top)
            e_cores = sorted(i for i, c in caps.items() if c != top)
            core_type = "cpu_capacity"
        else:
            freqs = {e["id"]: e["max_freq_khz"] for e in logical
                     if e["max_freq_khz"]}
            if freqs and max(freqs.values()) > min(freqs.values()) * 1.1:
                top = max(freqs.values())
                p_cores = sorted(i for i, f in freqs.items()
                                 if f > top * 0.9)
                e_cores = sorted(i for i in freqs if i not in p_cores)
                core_type = "max_freq"
    if p_cores is None:
        p_cores = [e["id"] for e in logical]

    # キャッシュ（cpu0のsysfsから。共有範囲も記録）
    caches = []
    idx = 0
    while True:
        base = f"/sys/devices/system/cpu/cpu0/cache/index{idx}"
        if not os.path.isdir(base):
            break
        caches.append({
            "level": int(read_text(f"{base}/level") or 0),
            "type": read_text(f"{base}/type"),
            "size": read_text(f"{base}/size"),
            "line_size": int(read_text(f"{base}/coherency_line_size") or 0),
            "shared_cpus": parse_cpu_list(
                read_text(f"{base}/shared_cpu_list")),
        })
        idx += 1

    if "avx512f" in flags:
        simd_bits = 512
    elif "avx2" in flags or "avx" in flags:
        simd_bits = 256
    else:
        simd_bits = 128

    info = {
        "model_name": first.get("model name"),
        "vendor_id": first.get("vendor_id"),
        "family": first.get("cpu family"),
        "model": first.get("model"),
        "stepping": first.get("stepping"),
        "microcode": first.get("microcode"),
        "flags": flags,
        "simd_bits": simd_bits,
        "cache_line_size": int(first.get("cache_alignment") or 64),
        "logical_cpus": len(logical),
        "physical_cores": physical_cores,
        "affinity": sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity") else None,
        "core_type": core_type,
        "p_cores": p_cores,
        "e_cores": e_cores,
        "caches": caches,
        "llvm_host_cpu": llvm_host_cpu(),
    }
    info["cpu_key"] = cpu_key(info)
    return info


def llvm_host_cpu():
    """llc --version の Host CPU（LLVM自身の判定）。無ければNone。"""
    for cand in (os.environ.get("DRAGSTER_LLC"), shutil.which("llc"),
                 "/usr/lib/llvm-23/bin/llc"):
        if cand and os.path.exists(cand):
            try:
                out = subprocess.run([cand, "--version"], capture_output=True,
                                     text=True, timeout=10).stdout
            except (OSError, subprocess.TimeoutExpired):
                continue
            m = re.search(r"Host CPU:\s*(\S+)", out)
            if m:
                return m.group(1)
    return None


def cpu_key(info):
    """キャッシュキー。型番・世代・命令セット・コア構成が変われば変わる。

    アフィニティ（taskset等）は含めない。BIOS/マイクロコード更新や
    VM移動で見えるCPUが変わればキーも変わり、再実測になる。
    """
    material = {
        k: info.get(k) for k in (
            "model_name", "vendor_id", "family", "model", "stepping",
            "microcode", "flags", "logical_cpus", "physical_cores",
            "core_type", "p_cores", "e_cores", "simd_bits")
    }
    blob = json.dumps(material, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def target_options(info):
    """CPU情報から dragster.py の target オプションを組み立てる。"""
    features = [FEATURE_MAP[f] for f in info["flags"] if f in FEATURE_MAP]
    return {
        "target_cpu": info.get("llvm_host_cpu"),
        "target_features": ",".join(features) if features else None,
        "prefer_vector_width": info["simd_bits"],
    }


def find_clang():
    for cand in (os.environ.get("DRAGSTER_CLANGXX"), shutil.which("clang++"),
                 "/usr/lib/llvm-23/bin/clang++"):
        if cand and os.path.exists(cand):
            return cand
    raise SystemExit("clang++ not found (set DRAGSTER_CLANGXX)")


def gen_ir(src_path, tune_values, target, check=False):
    with open(src_path) as f:
        fns = Parser(tokenize(f.read())).parse_program()
    # つまみは対象ソース側の宣言分だけ渡す（補助ソースに宣言が無くてもよい）
    declared = collect_tunes(fns)
    values = {k: v for k, v in tune_values.items() if k in declared}
    return Codegen(fns, check=check, tune_values=values,
                   **target).generate()


def build_and_run(target_name, spec, tune_values, target, clang,
                  workdir, check=False):
    """候補1つをビルドして1回実行し、(照合OKか, スコアms, 出力) を返す。

    候補ごとに別プロセスで実行する（スピン待ち等の干渉回避）。
    """
    ir_paths = []
    srcs = [spec["src"]] + spec.get("extra_srcs", [])
    for src in srcs:
        ir = gen_ir(os.path.join(HERE, src), tune_values, target,
                    check=check)
        name = os.path.splitext(os.path.basename(src))[0]
        path = os.path.join(workdir, name + (".check.ll" if check else ".ll"))
        with open(path, "w") as f:
            f.write(ir)
        ir_paths.append(path)
    exe = os.path.join(workdir, "bench" + (".check" if check else ""))
    # ハーネス側（intrinsics含む）は -march=native でコンパイルする。
    # Dragster IR側は target 属性でCPUが明示されているため、
    # このフラグが無くても黙ってSSEには落ちない。
    cmd = [clang, "-O3", "-march=native", "-ffast-math",
           os.path.join(HERE, spec["harness"])] + ir_paths + ["-o", exe]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        return False, None, f"build failed:\n{r.stderr[-2000:]}", exe, ir_paths
    r = subprocess.run([exe], capture_output=True, text=True, timeout=600)
    out = r.stdout + r.stderr
    verified = (r.returncode == 0
                and re.search(spec["verify"], out) is not None
                and "MISMATCH" not in out)
    ms = None
    for line in out.splitlines():
        if line.startswith(spec["score_label"]):
            m = re.search(r"best\s+([0-9.]+)\s*ms", line)
            if m:
                ms = float(m.group(1))
    return verified, ms, out, exe, ir_paths


def run_target(args):
    if args.target not in TARGETS:
        raise SystemExit(f"unknown target {args.target!r} "
                         f"(known: {sorted(TARGETS)})")
    spec = TARGETS[args.target]
    info = cpu_info()
    cache_dir = args.cache_dir or os.path.expanduser("~/.cache/dragster")
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"tune-{args.target}.json")

    with open(os.path.join(HERE, spec["src"])) as f:
        knobs = collect_tunes(Parser(tokenize(f.read())).parse_program())

    if not args.force and os.path.exists(cache_path):
        with open(cache_path) as f:
            cached = json.load(f)
        sel = cached.get("selected", {})
        if cached.get("cpu_key") == info["cpu_key"] and all(
                sel.get(k) in vals for k, vals in knobs.items()):
            cached["cached"] = True
            print(json.dumps(cached, ensure_ascii=False, indent=2))
            return

    names = list(knobs)
    combos = [dict(zip(names, vals)) for vals in
              itertools.product(*(knobs[n] for n in names))] or [{}]
    if len(combos) > args.max_candidates:
        raise SystemExit(
            f"{len(combos)} candidates exceeds --max-candidates="
            f"{args.max_candidates} (coordinate descent is stage 2; "
            f"trim @tune candidates or raise the limit)")
    target = {} if args.no_target_attrs else target_options(info)
    clang = find_clang()
    print(f"cpu: {info['model_name']} key={info['cpu_key']} "
          f"target={target}", file=sys.stderr)
    print(f"knobs: {knobs} -> {len(combos)} candidates, "
          f"{args.repeats} repeats each", file=sys.stderr)

    results = []
    best = None
    with tempfile.TemporaryDirectory(prefix="dragster-tune-") as tmp:
        for i, combo in enumerate(combos):
            workdir = os.path.join(tmp, f"cand{i}")
            os.makedirs(workdir)
            verified_all, scores, last_out = True, [], ""
            exe = ir_paths = None
            for _ in range(args.repeats):
                verified, ms, out, exe, ir_paths = build_and_run(
                    args.target, spec, combo, target, clang, workdir)
                last_out = out
                verified_all = verified_all and verified and ms is not None
                if ms is not None:
                    scores.append(ms)
            entry = {"tune": combo, "verified": verified_all,
                     "ms": min(scores) if scores else None,
                     "scores": scores}
            results.append(entry)
            print(f"  {combo}: verified={verified_all} "
                  f"ms={entry['ms']}", file=sys.stderr)
            if verified_all and (best is None or entry["ms"] < best["ms"]):
                best = entry
                best_files = (exe, list(ir_paths))
        if best is None:
            raise SystemExit("no candidate passed verification\n"
                             + last_out[-2000:])

        # 選択候補を前提検査モード版でも照合する（本番出力には足さない）
        check_verified = None
        if not args.no_check_verify:
            workdir = os.path.join(tmp, "check")
            os.makedirs(workdir)
            check_verified, _ms, out, _e, _i = build_and_run(
                args.target, spec, best["tune"], target, clang, workdir,
                check=True)
            print(f"  check-mode verify of selected: {check_verified}",
                  file=sys.stderr)
            if not check_verified:
                raise SystemExit("selected candidate failed --check "
                                 "verification\n" + out[-2000:])

        # 選択版のIRと実行ファイルをキャッシュ側に残す（このPC専用版）
        build_dir = os.path.join(cache_dir, f"build-{args.target}")
        os.makedirs(build_dir, exist_ok=True)
        exe, ir_paths = best_files
        shutil.copy(exe, os.path.join(build_dir, "bench"))
        for p in ir_paths:
            shutil.copy(p, os.path.join(build_dir, os.path.basename(p)))

    record = {
        "target": args.target,
        "cpu_key": info["cpu_key"],
        "cpu": {k: info[k] for k in (
            "model_name", "vendor_id", "family", "model", "stepping",
            "microcode", "simd_bits", "logical_cpus", "core_type",
            "p_cores", "e_cores", "llvm_host_cpu")},
        "target_options": target,
        "knobs": knobs,
        "selected": best["tune"],
        "selected_ms": best["ms"],
        "check_verified": check_verified,
        "results": results,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "cached": False,
    }
    with open(cache_path, "w") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
    print(json.dumps(record, ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("cpu", help="CPU情報をJSONで出す")
    rp = sub.add_parser("run", help="候補を実測して最速を選択")
    rp.add_argument("target", help=f"対象（{', '.join(sorted(TARGETS))}）")
    rp.add_argument("--force", action="store_true",
                    help="キャッシュを無視して再実測")
    rp.add_argument("--repeats", type=int, default=3,
                    help="候補ごとの実行回数（別プロセス、best採用）")
    rp.add_argument("--max-candidates", type=int, default=64,
                    help="候補組み合わせ数の上限")
    rp.add_argument("--cache-dir", default=None,
                    help="キャッシュ置き場（既定 ~/.cache/dragster）")
    rp.add_argument("--no-target-attrs", action="store_true",
                    help="target属性を付けない（比較用）")
    rp.add_argument("--no-check-verify", action="store_true",
                    help="選択候補の前提検査モード照合を省略")
    args = ap.parse_args()
    if args.cmd == "cpu":
        print(json.dumps(cpu_info(), ensure_ascii=False, indent=2))
    else:
        run_target(args)


if __name__ == "__main__":
    main()
