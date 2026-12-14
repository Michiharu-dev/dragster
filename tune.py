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
  python3 tune.py run nn_simd --cache-state l1   # L1常駐条件で選択
  python3 tune.py run nn_simd --cache-state mem  # メモリ（冷）条件で選択
  python3 tune.py selftest            # 計測条件まわりの単体テスト

選択結果は ~/.cache/dragster/tune-<対象>[-<条件>].json にCPUキー付きで
保存され、同じPC・同じ計測条件では再ビルドしない。選択されたIRと
実行ファイルは ~/.cache/dragster/build-<対象>[-<条件>]/ に置く。
条件ごとにファイルが分かれるので、L1用とメモリ用の選択が共存する。

候補選択は統計判定で行う（「実測で選ぶ」が芯なので、ばらつきに
負けない形にする）:
- 既定候補（各つまみの先頭値）と候補を交互に（順序も入れ替えて）
  繰り返し実行し、対になった差（候補-既定）を集める。
- 差の平均の信頼区間（t区間、多候補時はBonferroni補正）が0を
  またがず、かつ平均改善率が最小効果（既定1%）以上のときだけ採用。
- 有意に速い候補が無ければ既定のまま（速いふりをしない）。
- 判定が付いた候補から順に打ち切る（逐次判定。SPRTと同じ考え方で、
  無駄な計測をしない）。ただし毎ラウンド判定すると誤採用率が名目
  水準を超えるため、判定回数（looks = max_rounds-min_rounds+1）で
  alphaを割る alpha spending（Bonferroni型）で補正する。
- 意味のない候補（対象配列より大きいprefetch距離等）は対象登録簿の
  knob_limits で最初から除外する。prefetch の「なし」は候補 0 として
  明示的に入れる（大きい距離で代用しない）。
- ベクトル幅と足し込み本数のような相関する軸は paired_knobs で組に
  して探索する（512bit×4本 / 256bit×8本 のような対だけを測る。
  直積で無意味な組み合わせを測らない）。
- データサイズは候補ではなく計測条件。--data-size で指定し、
  実際の使い方に合わせた大きさで測る（キャッシュキーにも含める）。
  小さい配列はL1/L2に乗り続けprefetchが効く余地がないため、
  条件を間違えると選択も間違う。
- キャッシュ状態も計測条件（候補軸ではない）。--cache-state
  l1|l2|l3|mem で用途に合う常駐レベルを選ぶ。プリセットはCPUの
  キャッシュ取得値から作業集合の目安を算出して data_size を決める
  （L1dの1/2、L2の1/2、共有L3の1/4、memはL3の2倍目標）。
  l1/l2/l3 は計測前に温め（warmup）、mem は rep ごとに clflush で
  冷やしてから測る（対象関数の前提上限で作業集合がL3を超えられない
  場合でも、サイズでなく冷化で本当にメモリ条件にするため）。
  --data-size と併用した場合はサイズは明示指定が優先し、
  キャッシュ状態は温める/冷やす制御と記録に使う（不整合は警告）。
  条件はキャッシュキーと保存ファイル名に含める。
"""
import argparse
import hashlib
import math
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
if not __package__:
    # チェックアウトから直接使うとき（python3 tune.py / import tune）は
    # 隣の dragster.py を読む。pip install 後は dragster パッケージの
    # 一部（dragster.tune）なので sys.path を触らない。
    sys.path.insert(0, HERE)
from dragster import Codegen, collect_tunes, load_program  # noqa: E402

# 実測対象の登録簿。score_label はハーネス出力の行頭ラベルで、
# その行の "best X ms" を候補のスコアにする。verify は照合行の正規表現。
TARGETS = {
    "nn_simd": {
        "src": "examples/nn_simd.dsr",
        "extra_srcs": ["examples/nn.dsr"],
        "harness": "bench/bench_simd.cpp",
        "score_label": "dot dragster tuned",
        "verify": r"verify: 176 cases OK",
        # ベクトル幅と足し込み本数は組で探索する（対だけ測る）
        "paired_knobs": [["simd_bits", "acc"]],
        # データサイズは計測条件（候補ではない）。既定8192要素。
        "data_size": 8192,
        "data_size_env": "DRAGSTER_BENCH_N",
        # キャッシュ状態も計測条件。ハーネスへ環境変数で指示する。
        # bench_only_env: スコア対象だけ測る（比較用ベンチを省き、
        # 計測前のキャッシュ汚染と実行時間を減らす）。
        "cache_state_env": "DRAGSTER_CACHE_STATE",
        "bench_only_env": "DRAGSTER_BENCH_ONLY_TUNED",
        # 作業集合の換算: dot は f32 配列2本を読むので 8 byte/要素。
        "working_set_bytes_per_elem": 8,
        # dot_tuned の前提 n<0..1048576> が上限。これを超える
        # 作業集合はサイズでは作れない（mem は clflush 冷化で作る）。
        "max_data_size": 1048576,
        # 意味のない候補の除外: prefetch距離が対象配列に対して
        # 大きすぎると実質「prefetchなし」を選ぶだけになるため、
        # 計測条件の data_size の1/8で上限を切る（条件連動。
        # 既定8192では従来どおり1024）。「なし」は候補0で明示。
        "knob_limits": {
            "prefetch": {"max_fraction_of_data_size": 0.125,
                         "reason": "対象配列（data_size）の1/8まで"
                                   "（なしは候補0で明示）"},
        },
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


def parse_cache_size(text):
    """sysfs のキャッシュサイズ表記（'48K' '1024K' '32M' 等）を byte に。"""
    if text is None:
        return None
    m = re.fullmatch(r"\s*(\d+)\s*([KMG]?)\s*", str(text), re.IGNORECASE)
    if not m:
        return None
    mult = {"": 1, "K": 1024, "M": 1024 ** 2, "G": 1024 ** 3}
    return int(m.group(1)) * mult[m.group(2).upper()]


def cache_sizes(info):
    """cpu_info の caches から {1: L1d byte, 2: L2 byte, 3: L3 byte}。

    L1は Data を優先（Instruction は作業集合に関係しない）。
    取れなかったレベルはキー自体を欠く。
    """
    sizes = {}
    for c in info.get("caches", []):
        level, size = c.get("level"), parse_cache_size(c.get("size"))
        if not level or not size:
            continue
        if level == 1 and c.get("type") != "Data":
            sizes.setdefault(level, size)
        else:
            sizes[level] = size
    return sizes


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
    info["cache_bytes"] = {f"l{lv}": sz
                           for lv, sz in sorted(cache_sizes(info).items())}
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
    # キャッシュ構成もキーに入れる（同型番でもキャッシュが違えば
    # --cache-state プリセットの作業集合も選択結果も変わりうる）。
    material["caches"] = [
        {k: c.get(k) for k in ("level", "type", "size", "shared_cpus")}
        for c in info.get("caches", [])]
    blob = json.dumps(material, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


# ---- 計測条件（データサイズ＋キャッシュ状態） ----
#
# どちらも候補軸ではなく計測条件。用途（小さい配列を繰り返すのか、
# 大きい配列を流すのか）に合わせて選び、キャッシュキーに含める。

CACHE_STATES = ("l1", "l2", "l3", "mem")
# プリセットの作業集合目標 = そのレベルの容量×係数。
# L1/L2 はコア専有なので1/2（連想度・他データ分の余裕）。
# L3 は全コア共有なので1/4（他コア・他プロセスと分け合う前提）。
# mem は L3 の2倍を目標にするが、対象の前提上限で届かない場合は
# rep ごとの clflush 冷化でメモリ条件にする（flush_mode="clflush"）。
CACHE_STATE_FRACTION = {"l1": (1, 0.5), "l2": (2, 0.5),
                        "l3": (3, 0.25), "mem": (3, 2.0)}
# sysfs から取れない環境（VM等）向けの仮定値。使ったら警告に残す。
ASSUMED_CACHE_BYTES = {1: 32 * 1024, 2: 256 * 1024, 3: 8 * 1024 ** 2}


def resolve_condition(spec, info, cache_state=None, data_size=None):
    """計測条件を確定する。戻り値はJSONにそのまま残せる dict。

    cache_state プリセットはキャッシュ取得値から data_size を算出。
    data_size 明示指定があればサイズはそちらが優先（状態は
    温める/冷やす制御と記録に使う）。不整合は warnings に入れる
    （黙って条件を偽らない。ただし mem は冷化で成立するので、
    作業集合がL3に収まっても不整合とはしない）。
    """
    if cache_state is not None and cache_state not in CACHE_STATES:
        raise SystemExit(f"unknown cache-state {cache_state!r} "
                         f"(known: {', '.join(CACHE_STATES)})")
    bpe = spec.get("working_set_bytes_per_elem", 1)
    max_n = spec.get("max_data_size")
    sizes = cache_sizes(info)
    warnings = []
    derived_n = target_ws = None
    capped = False
    if cache_state is not None:
        level, frac = CACHE_STATE_FRACTION[cache_state]
        cap_bytes = sizes.get(level)
        if cap_bytes is None:
            cap_bytes = ASSUMED_CACHE_BYTES[level]
            warnings.append(
                f"L{level} cache size unavailable; assumed "
                f"{cap_bytes} bytes for the {cache_state} preset")
        target_ws = int(cap_bytes * frac)
        # 64要素単位に切り下げ（ベクトル幅・ライン境界に揃える）
        derived_n = max(64, (target_ws // bpe) // 64 * 64)
        if max_n and derived_n > max_n:
            derived_n, capped = max_n, True
    if data_size is not None:
        n = data_size
    elif derived_n is not None:
        n = derived_n
    else:
        n = spec.get("data_size")
    if n is None or n <= 0:
        raise SystemExit(f"bad data-size {n!r} (must be positive)")
    if max_n and n > max_n:
        raise SystemExit(
            f"data-size {n} exceeds this target's max {max_n} "
            f"(premise of the tuned function); for a memory-bound "
            f"condition use --cache-state mem (cold-flushed reps)")
    ws = n * bpe
    if capped and data_size is None:
        warnings.append(
            f"{cache_state} preset target working set {target_ws} bytes "
            f"capped at data_size={n} ({ws} bytes) by the target's "
            f"max_data_size={max_n}")
    if cache_state in ("l1", "l2", "l3"):
        level = int(cache_state[1])
        cap_bytes = sizes.get(level, ASSUMED_CACHE_BYTES[level])
        if ws > cap_bytes:
            warnings.append(
                f"working set {ws} bytes exceeds {cache_state} "
                f"({cap_bytes} bytes); it will not stay resident there")
        if level > 1:
            lower = sizes.get(level - 1,
                              ASSUMED_CACHE_BYTES[level - 1])
            if ws <= lower:
                warnings.append(
                    f"working set {ws} bytes fits L{level - 1} "
                    f"({lower} bytes); measured residency will be "
                    f"L{level - 1}, not {cache_state}")
    if cache_state == "mem" and sizes.get(3) and ws <= sizes[3]:
        warnings.append(
            f"working set {ws} bytes fits L3 ({sizes[3]} bytes) by "
            f"size alone; mem condition is made by clflush-cold reps, "
            f"not by streaming size")
    # 保存ファイル名の条件スラッグ。既定条件（状態なし・既定サイズ）
    # は従来名のまま（None）。それ以外は条件ごとにファイルを分ける。
    if cache_state is None and n == spec.get("data_size"):
        slug = None
    elif cache_state is not None and n == derived_n:
        slug = cache_state
    elif cache_state is not None:
        slug = f"{cache_state}-n{n}"
    else:
        slug = f"n{n}"
    return {
        "cache_state": cache_state,
        "data_size": n,
        "derived_data_size": derived_n,
        "working_set_bytes": ws,
        "working_set_bytes_per_elem": bpe,
        "cache_bytes": {f"l{lv}": sz for lv, sz in sorted(sizes.items())},
        "target_working_set_bytes": target_ws,
        "capped": capped,
        # mem は rep ごとに冷やす。l1/l2/l3 は温める。状態なしは
        # 従来どおり（ただし scored bench の warmup は常に行う）。
        "flush_mode": ("clflush" if cache_state == "mem"
                       else "warm" if cache_state else None),
        "warnings": warnings,
        "slug": slug,
    }


def target_options(info):
    """CPU情報から dragster.py の target オプションを組み立てる。"""
    features = [FEATURE_MAP[f] for f in info["flags"] if f in FEATURE_MAP]
    return {
        "target_cpu": info.get("llvm_host_cpu"),
        "target_features": ",".join(features) if features else None,
        "prefer_vector_width": info["simd_bits"],
    }


# ---- 統計判定（候補選択） ----

def _betacf(a, b, x):
    """不完全ベータ関数の連分数（Numerical Recipes）。"""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1e-300:
        d = 1e-300
    d = 1.0 / d
    h = d
    for m in range(1, 201):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-300:
            d = 1e-300
        c = 1.0 + aa / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-300:
            d = 1e-300
        c = 1.0 + aa / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-12:
            break
    return h


def _betainc(a, b, x):
    """正則化不完全ベータ関数 I_x(a,b)。"""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                  + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def t_cdf(t, df):
    x = df / (df + t * t)
    ib = _betainc(df / 2.0, 0.5, x)
    return 1.0 - 0.5 * ib if t >= 0 else 0.5 * ib


def t_quantile(p, df):
    """Student t分布の分位点（二分探索）。"""
    if not 0.0 < p < 1.0 or df < 1:
        raise ValueError(f"bad t_quantile({p}, {df})")
    lo, hi = -100.0, 100.0
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def paired_decision(diffs, default_mean, alpha=0.05, min_effect=0.01):
    """対差（候補-既定、負が速い）から採用可否を判定する。

    戻り値 dict: decision は "adopt"（有意に速い）/ "reject"
    （意味のある改善は見込めない）/ "continue"（判定保留）。
    採用条件: 差の平均の信頼区間（水準 1-alpha）が0をまたがず
    （上限<0）、平均改善率 >= min_effect。
    棄却条件: 信頼区間の下限が -min_effect*default_mean より大きく、
    楽観的に見ても最小効果に届かない。
    """
    n = len(diffs)
    if n < 2 or default_mean <= 0:
        return {"decision": "continue", "n": n, "mean_diff": None,
                "ci": None, "improvement": None}
    mean = sum(diffs) / n
    var = sum((d - mean) ** 2 for d in diffs) / (n - 1)
    se = math.sqrt(var / n)
    crit = t_quantile(1.0 - alpha / 2.0, n - 1)
    lo, hi = mean - crit * se, mean + crit * se
    improvement = -mean / default_mean
    if hi < 0 and improvement >= min_effect:
        decision = "adopt"
    elif lo > -min_effect * default_mean:
        decision = "reject"
    else:
        decision = "continue"
    return {"decision": decision, "n": n, "mean_diff": mean,
            "ci": [lo, hi], "improvement": improvement}


def alpha_per_look(alpha, min_rounds, max_rounds):
    """逐次判定の alpha spending（Bonferroni型）。

    min_rounds..max_rounds の各ラウンドで判定する（最大 looks 回）と、
    毎回水準 alpha で判定した場合の誤採用率は名目水準を超える。
    1回あたり alpha/looks に割ることで、全体の誤採用率を alpha 以下に
    抑える（保守的だが単純で、候補数分のBonferroniと併用できる）。
    """
    looks = max(1, max_rounds - min_rounds + 1)
    return alpha / looks


def filter_knobs(knobs, spec, data_size=None):
    """knob_limits で意味のない候補を除外する。(絞ったknobs, 除外記録)

    上限は固定値 "max" か、計測条件に連動する
    "max_fraction_of_data_size"（data_size の割合）で指定する。
    後者は data_size が分からない呼び出しでは適用しない。
    """
    limits = spec.get("knob_limits", {})
    filtered, excluded = {}, []
    for name, vals in knobs.items():
        lim = limits.get(name)
        max_v = None
        if lim:
            if "max" in lim:
                max_v = lim["max"]
            elif "max_fraction_of_data_size" in lim and data_size:
                max_v = int(data_size
                            * lim["max_fraction_of_data_size"])
        if lim and max_v is not None:
            kept = [v for v in vals if v <= max_v]
            for v in vals:
                if v not in kept:
                    excluded.append({"knob": name, "value": v,
                                     "max": max_v,
                                     "reason": lim.get("reason", "")})
            if not kept:
                raise SystemExit(f"all candidates for {name} excluded "
                                 f"by knob_limits {lim}")
            if vals[0] not in kept:
                raise SystemExit(f"default {name}={vals[0]} excluded by "
                                 f"knob_limits {lim}; fix the source")
            filtered[name] = kept
        else:
            filtered[name] = list(vals)
    return filtered, excluded



def make_combos(knobs, paired_knobs=None):
    """候補組み合わせを作る。

    paired_knobs は組で探索する軸のリスト（例: [["simd_bits", "acc"]]）。
    組の中は候補リストの同じ位置同士だけを対にし（512×4 / 256×8）、
    組同士・単独軸とは直積を取る。組の候補数が揃っていなければエラー。
    """
    paired = [list(g) for g in (paired_knobs or [])]
    grouped = [n for g in paired for n in g]
    if len(grouped) != len(set(grouped)):
        raise SystemExit(f"paired_knobs overlap: {paired}")
    axes = []          # 各軸は「部分割り当て dict のリスト」
    for group in paired:
        for n in group:
            if n not in knobs:
                raise SystemExit(f"paired knob {n} not declared "
                                 f"(declared: {sorted(knobs)})")
        lengths = {len(knobs[n]) for n in group}
        if len(lengths) != 1:
            raise SystemExit(
                f"paired knobs {group} candidate counts differ: "
                f"{[len(knobs[n]) for n in group]}")
        axes.append([dict(zip(group, vals)) for vals in
                     zip(*(knobs[n] for n in group))])
    for name in knobs:
        if name not in grouped:
            axes.append([{name: v} for v in knobs[name]])
    combos = []
    for parts in itertools.product(*axes) if axes else [()]:
        combo = {}
        for part in parts:
            combo.update(part)
        combos.append({n: combo[n] for n in knobs})
    return combos


def find_clang():
    for cand in (os.environ.get("DRAGSTER_CLANGXX"), shutil.which("clang++"),
                 "/usr/lib/llvm-23/bin/clang++"):
        if cand and os.path.exists(cand):
            return cand
    raise SystemExit("clang++ not found (set DRAGSTER_CLANGXX)")


def gen_ir(src_path, tune_values, target, check=False):
    fns = load_program(src_path)  # import ".dsrh" も展開する
    # つまみは対象ソース側の宣言分だけ渡す（補助ソースに宣言が無くてもよい）
    declared = collect_tunes(fns)
    values = {k: v for k, v in tune_values.items() if k in declared}
    # simd_bits つまみはネイティブ幅（vec<f32> / vload）にも反映する
    simd_bits = tune_values.get("simd_bits", 512)
    return Codegen(fns, check=check, tune_values=values,
                   simd_bits=simd_bits, **target).generate()


def build_candidate(spec, tune_values, target, clang, workdir,
                    check=False):
    """候補1つをビルドする。(exe, ir_paths, エラー文字列 or None)"""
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
        return exe, ir_paths, f"build failed:\n{r.stderr[-2000:]}"
    return exe, ir_paths, None


def run_exe(spec, exe, data_size=None, cache_state=None):
    """ビルド済み候補を別プロセスで1回実行し (照合OK, スコアms, 出力)。

    data_size / cache_state は計測条件（候補ではない）。対象登録簿の
    data_size_env / cache_state_env 経由でハーネスに渡す。スコア対象
    だけ測る bench_only_env も渡す（比較用ベンチは人間向けで、候補
    選択には不要なうえ計測前のキャッシュを汚す）。
    cache_state 指定時はハーネスが条件をエコーしたことも照合条件に
    する（古いハーネスが条件を黙って無視したまま「その条件で測った」
    ことにならないように）。
    """
    env = dict(os.environ)
    if data_size is not None and spec.get("data_size_env"):
        env[spec["data_size_env"]] = str(data_size)
    if cache_state is not None and spec.get("cache_state_env"):
        env[spec["cache_state_env"]] = cache_state
    if spec.get("bench_only_env"):
        env[spec["bench_only_env"]] = "1"
    r = subprocess.run([exe], capture_output=True, text=True, timeout=600,
                       env=env)
    out = r.stdout + r.stderr
    verified = (r.returncode == 0
                and re.search(spec["verify"], out) is not None
                and "MISMATCH" not in out)
    if cache_state is not None:
        verified = verified and f"cache-state {cache_state}" in out
    ms = None
    for line in out.splitlines():
        if line.startswith(spec["score_label"]):
            m = re.search(r"best\s+([0-9.]+)\s*ms", line)
            if m:
                ms = float(m.group(1))
    return verified, ms, out


def build_and_run(target_name, spec, tune_values, target, clang,
                  workdir, check=False, data_size=None, cache_state=None):
    exe, ir_paths, err = build_candidate(spec, tune_values, target,
                                         clang, workdir, check=check)
    if err:
        return False, None, err, exe, ir_paths
    verified, ms, out = run_exe(spec, exe, data_size=data_size,
                                cache_state=cache_state)
    return verified, ms, out, exe, ir_paths

def run_target(args):
    if args.target not in TARGETS:
        raise SystemExit(f"unknown target {args.target!r} "
                         f"(known: {sorted(TARGETS)})")
    spec = TARGETS[args.target]
    info = cpu_info()
    # 計測条件（候補軸ではない）を先に確定する。候補の除外上限も
    # 保存ファイル名も条件に連動する。
    condition = resolve_condition(spec, info,
                                  cache_state=args.cache_state,
                                  data_size=args.data_size)
    data_size = condition["data_size"]
    cache_state = condition["cache_state"]
    for w in condition["warnings"]:
        print(f"condition warning: {w}", file=sys.stderr)
    cache_dir = args.cache_dir or os.path.expanduser("~/.cache/dragster")
    os.makedirs(cache_dir, exist_ok=True)
    slug = condition["slug"]
    suffix = f"-{slug}" if slug else ""
    cache_path = os.path.join(cache_dir,
                              f"tune-{args.target}{suffix}.json")

    raw_knobs = collect_tunes(
        load_program(os.path.join(HERE, spec["src"])))
    knobs, excluded = filter_knobs(raw_knobs, spec, data_size=data_size)
    for e in excluded:
        print(f"excluded candidate {e['knob']}={e['value']}: "
              f"{e['reason']}", file=sys.stderr)

    if not args.force and os.path.exists(cache_path):
        with open(cache_path) as f:
            cached = json.load(f)
        sel = cached.get("selected", {})
        if cached.get("cpu_key") == info["cpu_key"] \
                and cached.get("data_size") == data_size \
                and cached.get("cache_state") == cache_state and all(
                sel.get(k) in vals for k, vals in knobs.items()):
            cached["cached"] = True
            print(json.dumps(cached, ensure_ascii=False, indent=2))
            return

    names = list(knobs)
    combos = make_combos(knobs, spec.get("paired_knobs")) or [{}]
    if len(combos) > args.max_candidates:
        raise SystemExit(
            f"{len(combos)} candidates exceeds --max-candidates="
            f"{args.max_candidates} (coordinate descent is stage 2; "
            f"trim @tune candidates or raise the limit)")
    # 既定候補 = 各つまみの先頭値。候補は既定より有意に速いときだけ採用。
    default_combo = {n: knobs[n][0] for n in names}
    target = {} if args.no_target_attrs else target_options(info)
    clang = find_clang()
    print(f"cpu: {info['model_name']} key={info['cpu_key']} "
          f"target={target}", file=sys.stderr)
    print(f"condition: cache_state={cache_state} "
          f"data_size={data_size} "
          f"working_set={condition['working_set_bytes']}B "
          f"flush_mode={condition['flush_mode']} slug={slug}",
          file=sys.stderr)
    print(f"knobs: {knobs} paired={spec.get('paired_knobs')} "
          f"-> {len(combos)} candidates "
          f"(default {default_combo}), paired rounds "
          f"{args.min_rounds}..{args.max_rounds}, alpha={args.alpha}, "
          f"min_effect={args.min_effect}", file=sys.stderr)

    results = []
    best = None
    with tempfile.TemporaryDirectory(prefix="dragster-tune-") as tmp:
        # 全候補を1回ずつビルドし、照合を通ったものだけ残す
        built = []  # dict: combo, exe, ir_paths, scores, diffs, decision
        for i, combo in enumerate(combos):
            workdir = os.path.join(tmp, f"cand{i}")
            os.makedirs(workdir)
            exe, ir_paths, err = build_candidate(
                spec, combo, target, clang, workdir)
            if err:
                print(f"  {combo}: {err}", file=sys.stderr)
                built.append({"tune": combo, "verified": False,
                              "exe": exe, "ir_paths": ir_paths})
                continue
            verified, ms, out = run_exe(spec, exe, data_size=data_size,
                                        cache_state=cache_state)
            print(f"  {combo}: verified={verified} first_ms={ms}",
                  file=sys.stderr)
            built.append({"tune": combo, "verified": verified and ms,
                          "exe": exe, "ir_paths": ir_paths,
                          "scores": [], "diffs": [],
                          "decision": None})
        default_entry = next((b for b in built
                              if b["tune"] == default_combo), None)
        if default_entry is None or not default_entry["verified"]:
            raise SystemExit("default candidate failed verification")
        challengers = [b for b in built
                       if b["tune"] != default_combo and b["verified"]]
        # 多候補の同時判定は Bonferroni 補正で水準を分ける。
        # さらに逐次判定の回数分 alpha spending で割る（誤採用率抑制）。
        alpha_each = alpha_per_look(
            args.alpha / max(1, len(challengers)),
            args.min_rounds, args.max_rounds)

        # 交互計測: ラウンドごとに既定と候補を対で測り、順序も入れ替える。
        # 判定が付いた候補は打ち切る（逐次判定）。
        pending = list(challengers)
        default_scores = []
        for rnd in range(args.max_rounds):
            if not pending and rnd >= args.min_rounds:
                break
            for cand in list(pending):
                if rnd % 2 == 0:
                    _, d_ms, _ = run_exe(spec, default_entry["exe"],
                                         data_size=data_size,
                                         cache_state=cache_state)
                    _, c_ms, _ = run_exe(spec, cand["exe"],
                                         data_size=data_size,
                                         cache_state=cache_state)
                else:
                    _, c_ms, _ = run_exe(spec, cand["exe"],
                                         data_size=data_size,
                                         cache_state=cache_state)
                    _, d_ms, _ = run_exe(spec, default_entry["exe"],
                                         data_size=data_size,
                                         cache_state=cache_state)
                if d_ms is None or c_ms is None:
                    cand["verified"] = False
                    pending.remove(cand)
                    continue
                default_scores.append(d_ms)
                cand["scores"].append(c_ms)
                cand["diffs"].append(c_ms - d_ms)
                if len(cand["diffs"]) >= args.min_rounds:
                    d = paired_decision(
                        cand["diffs"],
                        sum(default_scores) / len(default_scores),
                        alpha=alpha_each, min_effect=args.min_effect)
                    cand["decision"] = d
                    if d["decision"] != "continue":
                        pending.remove(cand)
            print(f"  round {rnd + 1}: pending="
                  f"{[c['tune'] for c in pending]}", file=sys.stderr)
        for cand in challengers:
            if cand["decision"] is None:
                cand["decision"] = paired_decision(
                    cand["diffs"],
                    sum(default_scores) / max(1, len(default_scores)),
                    alpha=alpha_each, min_effect=args.min_effect)
            d = cand["decision"]
            print(f"  {cand['tune']}: {d['decision']} "
                  f"n={d['n']} mean_diff={d['mean_diff']} ci={d['ci']} "
                  f"improvement={d['improvement']}", file=sys.stderr)

        default_mean = (sum(default_scores) / len(default_scores)
                        if default_scores else None)
        adopted = [c for c in challengers
                   if c["decision"]["decision"] == "adopt"]
        if adopted:
            chosen = min(adopted,
                         key=lambda c: sum(c["scores"]) / len(c["scores"]))
            chosen_ms = sum(chosen["scores"]) / len(chosen["scores"])
            selection = "adopted: significantly faster than default"
        else:
            chosen = default_entry
            chosen_ms = default_mean
            selection = "default: no candidate significantly faster"
        print(f"selected {chosen['tune']}: {selection}",
              file=sys.stderr)
        default_entry["scores"] = default_scores
        for b in built:
            entry = {"tune": b["tune"], "verified": bool(b["verified"]),
                     "scores": b.get("scores", []),
                     "ms": (sum(b["scores"]) / len(b["scores"])
                            if b.get("scores") else None)}
            if b["tune"] != default_combo and b.get("decision"):
                entry["diffs"] = b["diffs"]
                entry["decision"] = b["decision"]
            results.append(entry)
        best = {"tune": chosen["tune"], "ms": chosen_ms}
        best_files = (chosen["exe"], list(chosen["ir_paths"]))

        # 選択候補を前提検査モード版でも照合する（本番出力には足さない）
        check_verified = None
        if not args.no_check_verify:
            workdir = os.path.join(tmp, "check")
            os.makedirs(workdir)
            check_verified, _ms, out, _e, _i = build_and_run(
                args.target, spec, best["tune"], target, clang, workdir,
                check=True, data_size=data_size,
                cache_state=cache_state)
            print(f"  check-mode verify of selected: {check_verified}",
                  file=sys.stderr)
            if not check_verified:
                raise SystemExit("selected candidate failed --check "
                                 "verification\n" + out[-2000:])

        # 選択版のIRと実行ファイルをキャッシュ側に残す（このPC専用版。
        # 条件ごとに分けるので別条件の選択を上書きしない）
        build_dir = os.path.join(cache_dir,
                                 f"build-{args.target}{suffix}")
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
            "p_cores", "e_cores", "llvm_host_cpu", "cache_bytes")},
        "target_options": target,
        "knobs": knobs,
        "paired_knobs": spec.get("paired_knobs"),
        "data_size": data_size,
        "cache_state": cache_state,
        "condition": condition,
        "cache_file": os.path.basename(cache_path),
        "build_dir": os.path.basename(build_dir),
        "excluded_candidates": excluded,
        "default": default_combo,
        "selection": selection,
        "alpha": args.alpha,
        "min_effect": args.min_effect,
        "rounds": {"min": args.min_rounds, "max": args.max_rounds},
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


def selftest():
    """計測条件まわりの単体テスト（統計判定は test_dragster.py 側）。"""
    assert parse_cache_size("48K") == 48 * 1024
    assert parse_cache_size("1024K") == 1024 * 1024
    assert parse_cache_size("32M") == 32 * 1024 ** 2
    assert parse_cache_size("bogus") is None
    assert parse_cache_size(None) is None
    info = {"caches": [
        {"level": 1, "type": "Data", "size": "48K"},
        {"level": 1, "type": "Instruction", "size": "32K"},
        {"level": 2, "type": "Unified", "size": "1024K"},
        {"level": 3, "type": "Unified", "size": "32768K"}]}
    assert cache_sizes(info) == {1: 48 * 1024, 2: 1024 ** 2,
                                 3: 32 * 1024 ** 2}
    spec = TARGETS["nn_simd"]
    # プリセット: L1d 48K の1/2 / 8B = 3072、L2 1M の1/2 / 8B = 65536、
    # L3 32M の1/4 / 8B = 1048576（上限ちょうど）、mem は2倍目標が
    # 上限でキャップされ clflush 冷化になる。
    c = resolve_condition(spec, info, cache_state="l1")
    assert (c["data_size"], c["working_set_bytes"], c["slug"],
            c["flush_mode"]) == (3072, 24576, "l1", "warm"), c
    c = resolve_condition(spec, info, cache_state="l2")
    assert c["data_size"] == 65536 and c["slug"] == "l2", c
    c = resolve_condition(spec, info, cache_state="l3")
    assert c["data_size"] == 1048576 and not c["capped"], c
    c = resolve_condition(spec, info, cache_state="mem")
    assert c["data_size"] == 1048576 and c["capped"], c
    assert c["flush_mode"] == "clflush" and c["warnings"], c
    # 既定条件は従来スラッグ（None）。明示サイズはスラッグに残る。
    c = resolve_condition(spec, info)
    assert (c["data_size"], c["slug"], c["cache_state"]) == \
        (8192, None, None), c
    c = resolve_condition(spec, info, data_size=16384)
    assert c["slug"] == "n16384", c
    # 明示サイズ優先＋不整合警告（L1と言いながらL1を超える等）
    c = resolve_condition(spec, info, cache_state="l1", data_size=65536)
    assert c["data_size"] == 65536 and c["slug"] == "l1-n65536", c
    assert any("exceeds l1" in w for w in c["warnings"]), c
    c = resolve_condition(spec, info, cache_state="l3", data_size=1024)
    assert any("fits L2" in w for w in c["warnings"]), c
    # キャッシュ不明環境は仮定値＋警告（黙って決めない）
    c = resolve_condition(spec, {"caches": []}, cache_state="l1")
    assert c["data_size"] == 2048 and c["warnings"], c
    # 上限超過・不正状態はエラー
    for kw in ({"data_size": 1048577}, {"data_size": 0},
               {"cache_state": "l4"}):
        try:
            resolve_condition(spec, info, **kw)
        except SystemExit:
            pass
        else:
            raise AssertionError(f"resolve_condition({kw}) must fail")
    # prefetch 上限は条件連動（L1条件では 512/1024 が落ち、0は残る。
    # 既定8192では従来どおり1024まで）
    knobs = {"prefetch": [0, 128, 256, 512, 1024]}
    kept, excluded = filter_knobs(knobs, spec, data_size=3072)
    assert kept["prefetch"] == [0, 128, 256], kept
    assert [e["value"] for e in excluded] == [512, 1024], excluded
    kept, _ = filter_knobs(knobs, spec, data_size=8192)
    assert kept["prefetch"] == [0, 128, 256, 512, 1024], kept
    print("selftest ok: cache-state presets / warnings / slugs / "
          "condition-linked knob limits")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("cpu", help="CPU情報をJSONで出す")
    sub.add_parser("selftest", help="計測条件まわりの単体テスト")
    rp = sub.add_parser("run", help="候補を実測して最速を選択")
    rp.add_argument("target", help=f"対象（{', '.join(sorted(TARGETS))}）")
    rp.add_argument("--force", action="store_true",
                    help="キャッシュを無視して再実測")
    rp.add_argument("--min-rounds", type=int, default=6,
                    help="判定に必要な最小の対計測ラウンド数")
    rp.add_argument("--max-rounds", type=int, default=15,
                    help="対計測ラウンド数の上限（逐次判定で打ち切り）")
    rp.add_argument("--alpha", type=float, default=0.05,
                    help="有意水準（多候補時はBonferroni補正）")
    rp.add_argument("--min-effect", type=float, default=0.01,
                    help="採用に必要な最小の平均改善率（既定1%%）")
    rp.add_argument("--max-candidates", type=int, default=64,
                    help="候補組み合わせ数の上限")
    rp.add_argument("--cache-dir", default=None,
                    help="キャッシュ置き場（既定 ~/.cache/dragster）")
    rp.add_argument("--no-target-attrs", action="store_true",
                    help="target属性を付けない（比較用）")
    rp.add_argument("--no-check-verify", action="store_true",
                    help="選択候補の前提検査モード照合を省略")
    rp.add_argument("--data-size", type=int, default=None,
                    help="計測条件のデータサイズ（候補ではない。"
                         "実際の使い方に合わせる。既定は対象登録簿の値。"
                         "--cache-state と併用時はサイズはこちらが優先）")
    rp.add_argument("--cache-state", choices=CACHE_STATES, default=None,
                    help="計測条件のキャッシュ状態（候補軸ではない）。"
                         "l1/l2/l3 はそのレベルに常駐する作業集合で"
                         "温めて測り、mem は rep ごとに冷やして測る。"
                         "サイズはCPUキャッシュ取得値から算出する")
    args = ap.parse_args()
    if args.cmd == "cpu":
        print(json.dumps(cpu_info(), ensure_ascii=False, indent=2))
    elif args.cmd == "selftest":
        selftest()
    else:
        run_target(args)


if __name__ == "__main__":
    main()
