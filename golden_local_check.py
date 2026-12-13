#!/usr/bin/env python3
"""ローカル専用 golden データと実重みによる NNUE 完全一致照合。

使い方:
  python3 golden_local_check.py --nn-bin <nn.bin> --golden <golden.jsonl>
  python3 golden_local_check.py --nn-bin <nn.bin> --golden <golden.jsonl> \\
      --expect-sha256 <hex> [--scalar-only] [--clang <clang++>]

対象は halfkahm2_512x2-16-32 形（蓄積 512x2 -> 16 -> 32 -> 1）の
nn.bin と、その中間値を記録した golden JSONL（1行1件、フィールドは
acc_black / acc_white / stm / l1_in / l1_sum / l1_out / l2_sum /
l2_out / out）。golden ファイル自体の形式説明はデータ側の README を
正とし、ここでは長さと型だけを検証する。

秘匿資産の扱い（重要）:
- 重みファイルと golden データはローカル専用。パスは引数で受け取り、
  このスクリプトに実パス・重みの値・中間値を埋め込まない。
- リポジトリへのコミット・アップロード・外部送信はしない
  （golden-local/ は .gitignore 対象）。
- 出力は件数（一致/不一致）と層・経路・ビルド名のみ。具体値は
  一切表示しない。生成物（IR・実行ファイル・入出力バイナリ）は
  一時ディレクトリに作り、終了時に消す。重みはハーネスが nn.bin を
  直接読むため、重みのコピーファイルも作らない。

照合内容:
1. nn.bin レイアウト推定の検証（ヘッダのアーキテクチャ文字列と
   ファイルサイズから各層のオフセットを決め、末尾までちょうど
   消費することを確認）。
2. スカラー参照実装（純Python）で蓄積から出力まで全層を計算し、
   golden と完全一致するか。
3. Dragster 実装 examples/nn_nnue.dsr の5経路
   （maddubs256 / maddubs512 / vnni256 / vnni512 /
   vnni512_fallback）を golden_check.py と同じ3ビルド
   （native / no-vnni / avx2-only）で実行し、全層・全件が
   ビット単位で完全一致するか。CPU が対応しないビルドは実行を
   スキップし、その旨を表示する（IR 検査は常に行う）。
"""
import argparse
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
from operator import mul

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from golden_check import BUILDS, cpu_flags, find_clang  # noqa: E402

PATHS = ["maddubs256", "maddubs512", "vnni256", "vnni512",
         "vnni512_fallback"]
LAYERS = ["l1_in", "l1_sum", "l1_out", "l2_sum", "l2_out", "out"]
FIELD_LEN = {"acc_black": 512, "acc_white": 512, "l1_in": 1024,
             "l1_sum": 16, "l1_out": 32, "l2_sum": 32, "l2_out": 32}


class LayoutError(ValueError):
    pass


def parse_nn_bin(data):
    """nn.bin（halfkahm2_512x2-16-32）のレイアウトを推定して検証する。

    構造（Stockfish/YaneuraOu 系 NNUE 形式）:
      u32 version, u32 hash, u32 arch_len, arch 文字列,
      u32 feature_transformer_hash,
      i16 ft_bias[512], i16 ft_weights[features][512],
      u32 network_hash,
      i32 b1[16], i8 w1[16][1024],
      i32 b2[32], i8 w2[32][32]（入力16を32に詰めた形）,
      i32 bo, i8 wo[32]
    戻り値: (features, network_hash_offset, weights dict)
    weights の値は呼び出し側のメモリ内でのみ使う（表示しない）。
    """
    if len(data) < 12:
        raise LayoutError("ファイルが短すぎる")
    arch_len = struct.unpack_from("<I", data, 8)[0]
    if not 0 < arch_len < 4096 or 12 + arch_len > len(data):
        raise LayoutError("アーキテクチャ文字列長が不正")
    arch = data[12:12 + arch_len].decode("ascii", errors="strict")
    m = re.search(r"HalfKA_hm2\(Friend\)\[(\d+)->512x2\]", arch)
    if not m:
        raise LayoutError("HalfKA_hm2 512x2 のアーキテクチャでない")
    for frag in ("AffineTransform[1<-32]", "ClippedReLU[32]",
                 "AffineTransform[32<-16]", "ClippedReLU[16]",
                 "AffineTransformSparseInput[16<-1024]"):
        if frag not in arch:
            raise LayoutError(f"アーキテクチャに {frag} がない")
    features = int(m.group(1))
    off = 12 + arch_len
    off += 4                      # feature transformer hash
    off += 512 * 2                # ft bias i16[512]
    off += features * 512 * 2     # ft weights i16[features][512]
    network_off = off
    off += 4                      # network hash

    def take(fmt, count):
        nonlocal off
        size = struct.calcsize(f"<{count}{fmt}")
        if off + size > len(data):
            raise LayoutError("層データがファイル末尾を超える")
        vals = struct.unpack_from(f"<{count}{fmt}", data, off)
        off += size
        return vals

    weights = {
        "b1": take("i", 16),
        "w1": take("b", 16 * 1024),
        "b2": take("i", 32),
        "w2": take("b", 32 * 32),
        "bo": take("i", 1)[0],
        "wo": take("b", 32),
    }
    if off != len(data):
        raise LayoutError(
            f"末尾に {len(data) - off} バイトの余り/不足がある"
            "（レイアウト推定が合っていない）")
    return features, network_off, weights


def load_golden(path):
    cases = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            for field, n in FIELD_LEN.items():
                v = r.get(field)
                if (not isinstance(v, list) or len(v) != n
                        or any(isinstance(x, bool) or not isinstance(x, int)
                               for x in v)):
                    raise LayoutError(
                        f"{lineno}行目: {field} が長さ{n}の整数配列でない")
            if r.get("stm") not in (0, 1) or not isinstance(r.get("out"), int):
                raise LayoutError(f"{lineno}行目: stm/out が不正")
            cases.append(r)
    if not cases:
        raise LayoutError("golden ケースが0件")
    return cases


def clamp127(v):
    return 0 if v < 0 else 127 if v > 127 else v


def scalar_forward(case, w):
    """蓄積から出力までスカラーで計算し、層ごとの結果を返す。"""
    first = case["acc_black"] if case["stm"] == 0 else case["acc_white"]
    second = case["acc_white"] if case["stm"] == 0 else case["acc_black"]
    l1_in = [clamp127(v) for v in first] + [clamp127(v) for v in second]
    l1_sum = [w["b1"][o] + sum(map(mul, l1_in, w["w1"][o * 1024:(o + 1) * 1024]))
              for o in range(16)]
    l1_out = [clamp127(v >> 6) for v in l1_sum] + [0] * 16
    l2_sum = [w["b2"][o] + sum(map(mul, l1_out, w["w2"][o * 32:(o + 1) * 32]))
              for o in range(32)]
    l2_out = [clamp127(v >> 6) for v in l2_sum]
    out = w["bo"] + sum(map(mul, l2_out, w["wo"]))
    return {"l1_in": l1_in, "l1_sum": l1_sum, "l1_out": l1_out,
            "l2_sum": l2_sum, "l2_out": l2_out, "out": out}


def count_matches(cases, results):
    """層ごとに完全一致したケース数を数える（具体値は出さない）。"""
    counts = {layer: 0 for layer in LAYERS}
    for case, got in zip(cases, results):
        for layer in LAYERS:
            if got[layer] == case[layer]:
                counts[layer] += 1
    return counts


HARNESS_CPP = r"""
// golden_local_check.py 埋め込みハーネス。重みは nn.bin を直接読み、
// メモリ内でのみ使う（コピーファイルを作らない）。
// argv: nn.bin network_hash_offset cases.bin out.bin
// cases.bin: u32 n, 続いて n 件 {i32 stm, i16 acc_black[512],
//   i16 acc_white[512]}
// out.bin: n 件 x 5経路 x {u8 l1_in[1024], i32 l1_sum[16],
//   u8 l1_out[32], i32 l2_sum[32], u8 l2_out[32], i32 out}
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
using Fn = void (*)(const int16_t*, const int16_t*, int32_t,
                    const int8_t*, const int32_t*, const int8_t*,
                    const int32_t*, const int8_t*, int32_t,
                    uint8_t*, int32_t*, uint8_t*, int32_t*, uint8_t*,
                    int32_t*);
extern "C" {
void nnue_forward_maddubs256(const int16_t*, const int16_t*, int32_t,
    const int8_t*, const int32_t*, const int8_t*, const int32_t*,
    const int8_t*, int32_t, uint8_t*, int32_t*, uint8_t*, int32_t*,
    uint8_t*, int32_t*);
void nnue_forward_maddubs512(const int16_t*, const int16_t*, int32_t,
    const int8_t*, const int32_t*, const int8_t*, const int32_t*,
    const int8_t*, int32_t, uint8_t*, int32_t*, uint8_t*, int32_t*,
    uint8_t*, int32_t*);
void nnue_forward_vnni256(const int16_t*, const int16_t*, int32_t,
    const int8_t*, const int32_t*, const int8_t*, const int32_t*,
    const int8_t*, int32_t, uint8_t*, int32_t*, uint8_t*, int32_t*,
    uint8_t*, int32_t*);
void nnue_forward_vnni512(const int16_t*, const int16_t*, int32_t,
    const int8_t*, const int32_t*, const int8_t*, const int32_t*,
    const int8_t*, int32_t, uint8_t*, int32_t*, uint8_t*, int32_t*,
    uint8_t*, int32_t*);
void nnue_forward_vnni512_fallback(const int16_t*, const int16_t*, int32_t,
    const int8_t*, const int32_t*, const int8_t*, const int32_t*,
    const int8_t*, int32_t, uint8_t*, int32_t*, uint8_t*, int32_t*,
    uint8_t*, int32_t*);
}
static int32_t b1[16] __attribute__((aligned(64)));
static int8_t w1[16 * 1024] __attribute__((aligned(64)));
static int32_t b2[32] __attribute__((aligned(64)));
static int8_t w2[32 * 32] __attribute__((aligned(64)));
static int8_t wo[64] __attribute__((aligned(64)));
static int16_t acc_black[512] __attribute__((aligned(64)));
static int16_t acc_white[512] __attribute__((aligned(64)));
static uint8_t l1_in[1024] __attribute__((aligned(64)));
static int32_t l1_sum[16] __attribute__((aligned(64)));
static uint8_t l1_out[64] __attribute__((aligned(64)));
static int32_t l2_sum[32] __attribute__((aligned(64)));
static uint8_t l2_out[64] __attribute__((aligned(64)));
static int32_t outv[16] __attribute__((aligned(64)));
static bool rd(FILE* f, void* p, size_t n) { return fread(p, 1, n, f) == n; }
int main(int argc, char** argv) {
    if (argc != 5) return 2;
    FILE* fnn = fopen(argv[1], "rb");
    FILE* fin = fopen(argv[3], "rb");
    FILE* fout = fopen(argv[4], "wb");
    if (!fnn || !fin || !fout) return 2;
    long net_off = strtol(argv[2], nullptr, 10);
    int32_t bo = 0;
    if (fseek(fnn, net_off + 4, SEEK_SET) != 0 ||
        !rd(fnn, b1, sizeof b1) || !rd(fnn, w1, sizeof w1) ||
        !rd(fnn, b2, sizeof b2) || !rd(fnn, w2, sizeof w2) ||
        !rd(fnn, &bo, 4) || !rd(fnn, wo, 32)) return 2;
    fclose(fnn);
    uint32_t n = 0;
    if (!rd(fin, &n, 4)) return 2;
    Fn fns[5] = {nnue_forward_maddubs256, nnue_forward_maddubs512,
                 nnue_forward_vnni256, nnue_forward_vnni512,
                 nnue_forward_vnni512_fallback};
    for (uint32_t c = 0; c < n; c++) {
        int32_t stm = 0;
        if (!rd(fin, &stm, 4) || !rd(fin, acc_black, sizeof acc_black) ||
            !rd(fin, acc_white, sizeof acc_white)) return 2;
        for (Fn fn : fns) {
            // 未書き込み検出用の番兵で埋める
            memset(l1_in, 0xA5, sizeof l1_in);
            memset(l1_sum, 0xA5, sizeof l1_sum);
            memset(l1_out, 0xA5, sizeof l1_out);
            memset(l2_sum, 0xA5, sizeof l2_sum);
            memset(l2_out, 0xA5, sizeof l2_out);
            memset(outv, 0xA5, sizeof outv);
            fn(acc_black, acc_white, stm, w1, b1, w2, b2, wo, bo,
               l1_in, l1_sum, l1_out, l2_sum, l2_out, outv);
            if (fwrite(l1_in, 1, 1024, fout) != 1024 ||
                fwrite(l1_sum, 4, 16, fout) != 16 ||
                fwrite(l1_out, 1, 32, fout) != 32 ||
                fwrite(l2_sum, 4, 32, fout) != 32 ||
                fwrite(l2_out, 1, 32, fout) != 32 ||
                fwrite(outv, 4, 1, fout) != 1) return 2;
        }
    }
    fclose(fin);
    fclose(fout);
    return 0;
}
"""

# 1経路分の出力レコード: (層, struct書式, 個数)
RECORD = [("l1_in", "B", 1024), ("l1_sum", "i", 16), ("l1_out", "B", 32),
          ("l2_sum", "i", 32), ("l2_out", "B", 32), ("out", "i", 1)]


def run_dragster(cases, nn_bin, network_off, clang):
    """3ビルド x 5経路を実行し {(build, path): 層別一致数} と IR 情報を返す。"""
    flags = cpu_flags()
    blob = [struct.pack("<I", len(cases))]
    for case in cases:
        blob.append(struct.pack("<i", case["stm"]))
        blob.append(struct.pack("<512h", *case["acc_black"]))
        blob.append(struct.pack("<512h", *case["acc_white"]))
    results, ir_notes = {}, {}
    with tempfile.TemporaryDirectory() as td:
        harness = os.path.join(td, "harness.cpp")
        with open(harness, "w") as f:
            f.write(HARNESS_CPP)
        cases_bin = os.path.join(td, "cases.bin")
        with open(cases_bin, "wb") as f:
            f.write(b"".join(blob))
        for build_name, features, need in BUILDS:
            ir_path = os.path.join(td, f"nn_nnue.{build_name}.ll")
            cmd = [sys.executable, os.path.join(HERE, "dragster.py")]
            if features:
                cmd.append(f"--target-features={features}")
            cmd += [os.path.join(HERE, "examples", "nn_nnue.dsr"), ir_path]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(f"dragster.py ({build_name}) 失敗:\n{r.stderr}")
            with open(ir_path) as f:
                ir = f.read()
            ir_notes[build_name] = {
                "vpdpbusd_intrinsic": "vpdpbusd" in ir,
                "pmaddubs_intrinsic": "pmaddubs" in ir or "pmadd.ub.sw" in ir,
            }
            if not need <= flags:
                for path in PATHS:
                    results[(build_name, path)] = None
                continue
            exe = os.path.join(td, f"harness.{build_name}")
            r = subprocess.run([clang, "-O2", "-march=native", harness,
                                ir_path, "-o", exe],
                               capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(f"clang++ ({build_name}) 失敗:\n{r.stderr}")
            out_bin = os.path.join(td, f"out.{build_name}.bin")
            r = subprocess.run([exe, nn_bin, str(network_off),
                                cases_bin, out_bin],
                               capture_output=True, text=True, timeout=600)
            if r.returncode != 0:
                raise RuntimeError(f"ハーネス ({build_name}) 失敗 "
                                   f"rc={r.returncode}")
            with open(out_bin, "rb") as f:
                raw = f.read()
            rec_size = sum(struct.calcsize(f"<{n}{fmt}")
                           for _, fmt, n in RECORD)
            if len(raw) != rec_size * len(PATHS) * len(cases):
                raise RuntimeError(f"ハーネス出力サイズ不一致 ({build_name})")
            per_path = {p: [] for p in PATHS}
            pos = 0
            for _ in cases:
                for path in PATHS:
                    got = {}
                    for layer, fmt, n in RECORD:
                        vals = struct.unpack_from(f"<{n}{fmt}", raw, pos)
                        pos += struct.calcsize(f"<{n}{fmt}")
                        got[layer] = vals[0] if n == 1 else list(vals)
                    per_path[path].append(got)
            for path in PATHS:
                results[(build_name, path)] = count_matches(
                    cases, per_path[path])
    return results, ir_notes


def main():
    ap = argparse.ArgumentParser(
        description="ローカル専用 golden + 実重み NNUE 完全一致照合"
                    "（出力は件数のみ）")
    ap.add_argument("--nn-bin", required=True, help="nn.bin のパス（ローカル）")
    ap.add_argument("--golden", required=True,
                    help="golden.jsonl のパス（ローカル専用）")
    ap.add_argument("--expect-sha256",
                    help="nn.bin の期待 sha256（指定時は一致を必須とする）")
    ap.add_argument("--scalar-only", action="store_true",
                    help="スカラー参照のみ照合する")
    ap.add_argument("--clang", help="clang++ のパス")
    args = ap.parse_args()

    with open(args.nn_bin, "rb") as f:
        data = f.read()
    if args.expect_sha256:
        digest = hashlib.sha256(data).hexdigest()
        print(f"nn.bin sha256 一致: {'はい' if digest == args.expect_sha256.lower() else 'いいえ'}")
        if digest != args.expect_sha256.lower():
            return 1
    features, network_off, weights = parse_nn_bin(data)
    print(f"レイアウト推定 OK: 特徴数 {features}、"
          f"ファイル末尾までちょうど消費（{len(data)} バイト）")
    cases = load_golden(args.golden)
    kinds = {}
    for case in cases:
        kinds[case.get("kind", "?")] = kinds.get(case.get("kind", "?"), 0) + 1
    print(f"golden {len(cases)} 件（内訳 {kinds}）")

    failures = []
    scalar_counts = count_matches(
        cases, [scalar_forward(c, weights) for c in cases])
    print("スカラー参照: " + " / ".join(
        f"{layer} {scalar_counts[layer]}/{len(cases)}" for layer in LAYERS))
    if any(scalar_counts[layer] != len(cases) for layer in LAYERS):
        failures.append("scalar")

    if not args.scalar_only:
        clang = find_clang(args.clang)
        if clang is None:
            print("clang++ が見つからない（--clang で指定）", file=sys.stderr)
            return 2
        results, ir_notes = run_dragster(cases, args.nn_bin, network_off,
                                         clang)
        for build_name, _, _ in BUILDS:
            note = ir_notes[build_name]
            print(f"[{build_name}] IR: vpdpbusd intrinsic="
                  f"{'あり' if note['vpdpbusd_intrinsic'] else 'なし'} / "
                  f"pmaddubs intrinsic="
                  f"{'あり' if note['pmaddubs_intrinsic'] else 'なし'}")
            if build_name == "native" and not note["vpdpbusd_intrinsic"]:
                failures.append("native IR に vpdpbusd intrinsic がない")
            if build_name != "native" and note["vpdpbusd_intrinsic"]:
                failures.append(f"{build_name} IR に vpdpbusd intrinsic が残る")
            for path in PATHS:
                counts = results[(build_name, path)]
                if counts is None:
                    print(f"[{build_name}] {path}: CPU非対応のため実行スキップ")
                    continue
                ok = all(counts[layer] == len(cases) for layer in LAYERS)
                print(f"[{build_name}] {path}: " + " / ".join(
                    f"{layer} {counts[layer]}/{len(cases)}"
                    for layer in LAYERS) + ("  OK" if ok else "  FAIL"))
                if not ok:
                    failures.append(f"{build_name}/{path}")

    if failures:
        print(f"\nFAIL: {len(failures)} 件（{', '.join(failures)}）")
        return 1
    print("\nall exact-match checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
