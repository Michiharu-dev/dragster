#!/usr/bin/env python3
"""整数演算のビット単位完全一致（golden）照合基盤。

許容誤差は一切ない。期待値と実測値は整数として完全一致しなければ
ならない（i32 等の固定幅型はラップ後のビットパターンで比較する）。

====================================================================
golden データ形式（JSON Lines、version 1）— 仕様の正本は
GOLDEN_FORMAT.md。ここでは要約する。

ファイルは UTF-8 テキスト、1行1JSONオブジェクト。空行と `#` で始まる
行は無視する。先頭行は任意でヘッダ:

  {"kind": "header", "format": "golden-jsonl", "version": 1,
   "shared": {"<名前>": <テンソル>, ...},   # 全ケース共通（重み等）
   ...任意のメタ情報（未知フィールドは無視）...}

以降はケース行（想定規模は約1200件）:

  {"kind": "case", "id": "<一意なID>",
   "layers": [{"name": "<層名>",
               "input":    {"x": <テンソル>, "w": {"ref": "<shared名>"},
                            "bias": <テンソル>},
               "expected": {"out": <テンソル>}}],
   "tags": [...], ...任意のメタ情報...}

- layers を省略し、ケース直下に input / expected を書いてもよい
  （単一層 "main" とみなす）。層ごとに input / expected を持てるので、
  各層の入出力期待値をそのまま記録できる。
- キーの別名を受け付ける: id|name|index、input|inputs、
  expected|output|outputs。テンソル名の別名はランナー側で吸収する
  （x|input|act、w|weight|weights、bias|b、out|output|y）。
- テンソルの書き方は4通り:
    1. 数値の（入れ子）配列            [0, 1, 2, ...] / [[...], [...]]
    2. {"dtype": "u8", "shape": [1024], "data": [0, 1, ...]}
    3. {"dtype": "i8", "shape": [16, 1024],
        "encoding": "base64", "data": "<リトルエンディアン生バイト列>"}
       encoding は "base64" | "hex" | "list"（既定 list）
    4. {"ref": "<shared名>"}           ヘッダ shared への参照
  dtype は u8|i8|u16|i16|u32|i32|u64|i64。省略時は i32（収まらなければ
  i64）と推定する。整数テンソルに浮動小数点・真偽値・文字列数値は
  許さない（読み込み時にエラー）。dtype の範囲外の値もエラー。
- 比較は完全一致のみ。固定幅 dtype では値域外の期待値も
  ラップしてビットパターンで比べる（例: i32 の 4294967295 と -1 は一致）。

外部で用意された golden データの形式がこの仕様と少し違う場合は、
まずこのリーダーの別名・符号化の吸収範囲で読めるか試し、読めない
差分だけをここに追加すること（比較の厳密さは緩めない）。

====================================================================
このスクリプトの動作:

  python3 golden_check.py                 # 合成データを生成して照合
  python3 golden_check.py --cases 1200    # 件数指定（既定1200）
  python3 golden_check.py --golden FILE   # 既存goldenファイルを読んで照合
  python3 golden_check.py --keep-golden F # 生成した合成データを保存
  python3 golden_check.py --selftest-only # リーダーの自己テストのみ

照合対象は examples/nn_int8.dsr の全経路:
  layer_maddubs256 / layer_maddubs512 / layer_vnni256 / layer_vnni512 /
  layer_vnni512_fallback（明示フォールバック）
を、3通りのビルドで実行する:
  native      target-features 未指定（VNNI intrinsic を出す）
  no-vnni     +avx2,+avx512f,+avx512bw,+avx512vl
              （vpdpbusd が汎用IRフォールバックに自動切替）
  avx2-only   +avx2（512bit系も全て汎用IRフォールバック）
CPU が対応しないビルドは実行をスキップし、その旨を報告する
（IR生成と intrinsic 有無の検査は常に行う）。

maddubs 経路の意味論: ペア積和が i16 に飽和する。入力 0..127 /
重み -127..127 の範囲では飽和が起きず真の内積と完全一致する。
範囲外では飽和モデル（ペア積和を i16 にクランプしてから総和）と
完全一致することを検査し、golden 期待値との差異件数は情報として
報告する（仕様通りの差異であり失敗ではない）。
VNNI 経路とフォールバック経路は u8/i8 全範囲で golden と完全一致
しなければならない。

合成データのみを使う。外部データ・秘匿資産には触れない。
"""
import argparse
import base64
import binascii
import json
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from operator import mul

HERE = os.path.dirname(os.path.abspath(__file__))
IN_N, OUT_N = 1024, 16          # examples/nn_int8.dsr の層形状
KERNELS = ["layer_maddubs256", "layer_maddubs512",
           "layer_vnni256", "layer_vnni512", "layer_vnni512_fallback"]

# ---------------------------------------------------------------------
# テンソルと dtype
# ---------------------------------------------------------------------
# dtype -> (struct書式, バイト数, 最小値, 最大値)
DTYPES = {
    "u8":  ("B", 1, 0, 255),
    "i8":  ("b", 1, -128, 127),
    "u16": ("H", 2, 0, 65535),
    "i16": ("h", 2, -32768, 32767),
    "u32": ("I", 4, 0, 4294967295),
    "i32": ("i", 4, -2147483648, 2147483647),
    "u64": ("Q", 8, 0, 18446744073709551615),
    "i64": ("q", 8, -9223372036854775808, 9223372036854775807),
}


class GoldenError(ValueError):
    """golden データの形式違反。"""


@dataclass
class Tensor:
    dtype: str
    shape: tuple
    data: tuple          # フラット化した int のタプル（行優先）

    @property
    def numel(self):
        n = 1
        for s in self.shape:
            n *= s
        return n

    def to_bytes(self):
        fmt, _, _, _ = DTYPES[self.dtype]
        return struct.pack(f"<{len(self.data)}{fmt}", *self.data)


def _check_int(v, where):
    if isinstance(v, bool) or not isinstance(v, int):
        raise GoldenError(f"{where}: 整数でない値 {v!r}（完全一致照合では"
                          "浮動小数点・真偽値・文字列数値は受け付けない）")
    return v


def _flatten_nested(obj, where):
    """入れ子配列を (shape, フラットなリスト) にする。 ragged はエラー。"""
    if not isinstance(obj, list):
        return (), [_check_int(obj, where)]
    if not obj:
        return (0,), []
    sub_shape, flat = _flatten_nested(obj[0], where)
    for i, item in enumerate(obj[1:], 1):
        s, f = _flatten_nested(item, where)
        if s != sub_shape:
            raise GoldenError(f"{where}: 配列の形が不揃い（要素{i}）")
        flat.extend(f)
    return (len(obj),) + sub_shape, flat


def _validate_values(dtype, data, where):
    _, _, lo, hi = DTYPES[dtype]
    for i, v in enumerate(data):
        if not lo <= v <= hi:
            raise GoldenError(f"{where}: data[{i}]={v} が {dtype} の"
                              f"範囲 [{lo}, {hi}] 外")


def parse_tensor(obj, shared, where="tensor"):
    """JSON値から Tensor を作る。shared は名前->Tensor の辞書。"""
    if isinstance(obj, list):
        shape, data = _flatten_nested(obj, where)
        dtype = "i32" if all(DTYPES["i32"][2] <= v <= DTYPES["i32"][3]
                             for v in data) else "i64"
        return Tensor(dtype, shape, tuple(data))
    if not isinstance(obj, dict):
        raise GoldenError(f"{where}: テンソルは配列かオブジェクト: {obj!r}")
    if "ref" in obj:
        name = obj["ref"]
        if name not in shared:
            raise GoldenError(f"{where}: shared 参照 {name!r} が未定義")
        t = shared[name]
        if "dtype" in obj and obj["dtype"] != t.dtype:
            raise GoldenError(f"{where}: ref {name!r} の dtype 不一致"
                              f"（{obj['dtype']} != {t.dtype}）")
        if "shape" in obj and tuple(obj["shape"]) != t.shape:
            raise GoldenError(f"{where}: ref {name!r} の shape 不一致"
                              f"（{obj['shape']} != {list(t.shape)}）")
        return t
    dtype = obj.get("dtype")
    if dtype is not None and dtype not in DTYPES:
        raise GoldenError(f"{where}: 未知の dtype {dtype!r}")
    if "data" not in obj:
        raise GoldenError(f"{where}: data も ref もないテンソル")
    raw = obj["data"]
    encoding = obj.get("encoding", "list")
    shape = tuple(obj["shape"]) if "shape" in obj else None
    if shape is not None:
        for s in shape:
            _check_int(s, where + ".shape")
            if s < 0:
                raise GoldenError(f"{where}: shape に負の値 {shape}")
    if encoding == "list":
        if not isinstance(raw, list):
            raise GoldenError(f"{where}: encoding=list の data は配列")
        inferred, data = _flatten_nested(raw, where)
        if shape is None:
            shape = inferred
    elif encoding in ("base64", "hex"):
        if dtype is None:
            raise GoldenError(f"{where}: encoding={encoding} には dtype が必須")
        if shape is None:
            raise GoldenError(f"{where}: encoding={encoding} には shape が必須")
        if not isinstance(raw, str):
            raise GoldenError(f"{where}: encoding={encoding} の data は文字列")
        try:
            blob = (base64.b64decode(raw, validate=True)
                    if encoding == "base64" else bytes.fromhex(raw))
        except (binascii.Error, ValueError) as e:
            raise GoldenError(f"{where}: {encoding} デコード失敗: {e}")
        fmt, size, _, _ = DTYPES[dtype]
        if len(blob) % size:
            raise GoldenError(f"{where}: バイト列長 {len(blob)} が "
                              f"{dtype} の要素サイズ {size} で割り切れない")
        data = list(struct.unpack(f"<{len(blob) // size}{fmt}", blob))
    else:
        raise GoldenError(f"{where}: 未知の encoding {encoding!r}")
    if dtype is None:
        dtype = "i32" if all(DTYPES["i32"][2] <= v <= DTYPES["i32"][3]
                             for v in data) else "i64"
    _validate_values(dtype, data, where)
    t = Tensor(dtype, shape, tuple(data))
    if t.numel != len(data):
        raise GoldenError(f"{where}: shape {list(shape)} の要素数 "
                          f"{t.numel} と data 長 {len(data)} が不一致")
    return t


# ---------------------------------------------------------------------
# golden ファイルのリーダー
# ---------------------------------------------------------------------
@dataclass
class Layer:
    name: str
    inputs: dict         # 名前 -> Tensor
    expected: dict       # 名前 -> Tensor


@dataclass
class Case:
    id: str
    layers: list
    meta: dict = field(default_factory=dict)


@dataclass
class GoldenFile:
    header: dict
    shared: dict
    cases: list


def _first(d, keys, default=None):
    for k in keys:
        if k in d:
            return d[k]
    return default


def _parse_tensor_map(obj, shared, where, single_name):
    """input/expected の値（辞書 or 単一テンソル）を名前->Tensor にする。"""
    if obj is None:
        return {}
    if isinstance(obj, dict) and not ({"data", "ref"} & set(obj)):
        return {name: parse_tensor(t, shared, f"{where}.{name}")
                for name, t in obj.items()}
    return {single_name: parse_tensor(obj, shared, where)}


def _parse_layer(obj, shared, where, default_name):
    if not isinstance(obj, dict):
        raise GoldenError(f"{where}: 層はオブジェクト")
    name = str(_first(obj, ["name", "id"], default_name))
    inputs = _parse_tensor_map(_first(obj, ["input", "inputs"]),
                               shared, f"{where}.input", "x")
    expected = _parse_tensor_map(
        _first(obj, ["expected", "output", "outputs"]),
        shared, f"{where}.expected", "out")
    if not inputs and not expected:
        raise GoldenError(f"{where}: input も expected もない層")
    return Layer(name, inputs, expected)


def parse_golden_text(text, source="<text>"):
    """JSON Lines テキストを GoldenFile にする。"""
    header, shared, cases, seen_ids = {}, {}, [], set()
    for lineno, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        where = f"{source}:{lineno}"
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as e:
            raise GoldenError(f"{where}: JSONとして読めない: {e}")
        if not isinstance(obj, dict):
            raise GoldenError(f"{where}: 1行はJSONオブジェクト")
        kind = obj.get("kind")
        if kind == "header" or (kind is None and not cases and not header
                                and ("shared" in obj or "format" in obj)):
            if header:
                raise GoldenError(f"{where}: ヘッダが複数ある")
            header = obj
            version = obj.get("version", 1)
            if not isinstance(version, int) or version > 1:
                raise GoldenError(f"{where}: 未対応の version {version!r}"
                                  "（このリーダーは version 1 まで）")
            for name, t in (obj.get("shared") or {}).items():
                shared[name] = parse_tensor(t, shared, f"{where}.shared.{name}")
            continue
        if kind not in (None, "case"):
            raise GoldenError(f"{where}: 未知の kind {kind!r}")
        cid = _first(obj, ["id", "name", "index"])
        cid = str(cid) if cid is not None else f"case-{len(cases)}"
        if cid in seen_ids:
            raise GoldenError(f"{where}: ケースID {cid!r} が重複")
        seen_ids.add(cid)
        if "layers" in obj:
            if not isinstance(obj["layers"], list) or not obj["layers"]:
                raise GoldenError(f"{where}: layers は空でない配列")
            layers = [_parse_layer(l, shared, f"{where}.layers[{i}]",
                                   f"layer{i}")
                      for i, l in enumerate(obj["layers"])]
        elif "layer" in obj:
            layers = [_parse_layer(obj["layer"], shared, f"{where}.layer",
                                   "main")]
        else:
            layers = [_parse_layer(obj, shared, where, "main")]
        meta = {k: v for k, v in obj.items()
                if k not in ("kind", "id", "name", "index",
                             "layers", "layer", "input", "inputs",
                             "expected", "output", "outputs")}
        cases.append(Case(cid, layers, meta))
    return GoldenFile(header, shared, cases)


def read_golden(path):
    with open(path, encoding="utf-8") as f:
        return parse_golden_text(f.read(), source=path)


# ---------------------------------------------------------------------
# 完全一致比較（許容誤差なし）
# ---------------------------------------------------------------------
def normalize(value, dtype):
    """固定幅 dtype のビットパターンに正規化する（ラップ）。"""
    _, size, lo, _ = DTYPES[dtype]
    bits = size * 8
    v = value & ((1 << bits) - 1)
    if lo < 0 and v >= (1 << (bits - 1)):
        v -= 1 << bits
    return v


def compare_exact(expected, got, dtype="i32", limit=8):
    """expected（Tensor か int 列）と got（int 列）を完全一致で比べる。

    戻り値: (不一致総数, [(index, expected, got), ...] 先頭 limit 件)
    """
    exp = expected.data if isinstance(expected, Tensor) else tuple(expected)
    if len(exp) != len(got):
        raise GoldenError(f"長さ不一致: expected {len(exp)} vs got {len(got)}")
    bad = []
    for i, (e, g) in enumerate(zip(exp, got)):
        if normalize(e, dtype) != normalize(g, dtype):
            bad.append((i, normalize(e, dtype), normalize(g, dtype)))
    return len(bad), bad[:limit]


# ---------------------------------------------------------------------
# 参照モデル（真の内積 / maddubs 飽和モデル）
# ---------------------------------------------------------------------
def wrap_i32(v):
    return normalize(v, "i32")


def reference_layer(x, w, bias):
    """out[o] = wrap_i32(bias[o] + sum_i x[i]*w[o*IN+i])。純Python版。"""
    return [wrap_i32(bias[o] + sum(map(mul, x, w[o * IN_N:(o + 1) * IN_N])))
            for o in range(OUT_N)]


def saturated_layer(x, w, bias):
    """maddubs 経路の意味論: ペア積和を i16 に飽和してから総和する。"""
    out = []
    for o in range(OUT_N):
        row = w[o * IN_N:(o + 1) * IN_N]
        s = bias[o]
        for i in range(0, IN_N, 2):
            pair = x[i] * row[i] + x[i + 1] * row[i + 1]
            s += max(-32768, min(32767, pair))
        out.append(wrap_i32(s))
    return out


def _numpy_models(xs, ws, biases):
    """numpy があれば全ケース分の (真の内積, 飽和モデル) を高速計算。

    int64 で計算するので整数として厳密（|内積| <= 1024*255*128 < 2^63）。
    戻り値は None（numpy なし）か (refs, sats) のリスト。
    """
    try:
        import numpy as np
    except ImportError:
        return None
    refs, sats = [], []
    for x, w, bias in zip(xs, ws, biases):
        xa = np.asarray(x, dtype=np.int64)
        wa = np.asarray(w, dtype=np.int64).reshape(OUT_N, IN_N)
        ba = np.asarray(bias, dtype=np.int64)
        refs.append([wrap_i32(int(v)) for v in wa @ xa + ba])
        pairs = (wa[:, 0::2] * xa[0::2] + wa[:, 1::2] * xa[1::2])
        sats.append([wrap_i32(int(v)) for v in
                     np.clip(pairs, -32768, 32767).sum(axis=1) + ba])
    return refs, sats


# ---------------------------------------------------------------------
# 合成データ生成器
# ---------------------------------------------------------------------
def _tensor_json(dtype, shape, data, encoding="base64"):
    if encoding == "list":
        return {"dtype": dtype, "shape": list(shape), "data": list(data)}
    blob = struct.pack(f"<{len(data)}{DTYPES[dtype][0]}", *data)
    return {"dtype": dtype, "shape": list(shape), "encoding": "base64",
            "data": base64.b64encode(blob).decode("ascii")}


def _edge_cases():
    """境界値ケース。(domain, x, w, bias, tag) のリスト。

    domain="restricted": x 0..127 / w -127..127（maddubs でも厳密）
    domain="full":       x 0..255 / w -128..127（VNNI系のみ厳密）
    """
    edges = []
    z_x, z_w, z_b = [0] * IN_N, [0] * (OUT_N * IN_N), [0] * OUT_N
    edges.append(("restricted", z_x, z_w, z_b, "all-zero"))
    edges.append(("restricted", [127] * IN_N, [127] * (OUT_N * IN_N),
                  [0] * OUT_N, "max-x-max-w"))
    edges.append(("restricted", [127] * IN_N, [-127] * (OUT_N * IN_N),
                  [0] * OUT_N, "max-x-min-w"))
    edges.append(("restricted", [127 if i % 2 else 0 for i in range(IN_N)],
                  [127 if i % 2 else -127 for i in range(OUT_N * IN_N)],
                  [0] * OUT_N, "alternating-extremes"))
    edges.append(("full", [255] * IN_N, [127] * (OUT_N * IN_N),
                  [0] * OUT_N, "full-max"))
    edges.append(("full", [255] * IN_N, [-128] * (OUT_N * IN_N),
                  [0] * OUT_N, "full-min-w"))
    edges.append(("full", [255 if i % 2 else 0 for i in range(IN_N)],
                  [-128 if i % 2 else 127 for i in range(OUT_N * IN_N)],
                  [0] * OUT_N, "full-alternating"))
    # 単一ホット: x[0] のみ非ゼロ、重み行ごとに値を変える
    x = [0] * IN_N
    x[0] = 127
    w = [0] * (OUT_N * IN_N)
    for o in range(OUT_N):
        w[o * IN_N] = o - 8
    edges.append(("restricted", x, w, list(range(OUT_N)), "single-hot"))
    # bias の境界と i32 ラップ
    for tag, b in [("bias-int32-max", 2147483647),
                   ("bias-int32-min", -2147483648),
                   ("bias-minus-one", -1)]:
        edges.append(("restricted", [127] * IN_N, [127] * (OUT_N * IN_N),
                      [b] * OUT_N, tag))
        edges.append(("full", [255] * IN_N, [-128] * (OUT_N * IN_N),
                      [b] * OUT_N, tag + "-full"))
    # ランプ
    edges.append(("full", [i % 256 for i in range(IN_N)],
                  [(i % 256) - 128 for i in range(OUT_N * IN_N)],
                  [i * 1000 - 8000 for i in range(OUT_N)], "ramp"))
    edges.append(("restricted", [i % 128 for i in range(IN_N)],
                  [(i % 255) - 127 for i in range(OUT_N * IN_N)],
                  [0] * OUT_N, "ramp-restricted"))
    return edges


def generate_synthetic(n_cases, seed):
    """合成 golden データを JSON Lines の行（dict）リストとして作る。

    重みは shared に置き（制限域・全域それぞれ複数セット）、ケースは
    参照する。境界値ケースだけ重み・bias をケース内に持つ。
    期待値は真の内積（i32 ラップ）で、生成後にリーダーで読み戻して
    照合するので、書き出し→読み込みの往復も同時に検証される。
    """
    rng = random.Random(seed)
    n_weight_sets = 8
    shared, weight_sets = {}, {"restricted": [], "full": []}
    for domain in ("restricted", "full"):
        for s in range(n_weight_sets):
            if domain == "restricted":
                w = [rng.randint(-127, 127) for _ in range(OUT_N * IN_N)]
            else:
                w = [rng.randint(-128, 127) for _ in range(OUT_N * IN_N)]
            bias = [rng.randint(-2**31, 2**31 - 1) for _ in range(OUT_N)]
            shared[f"w_{domain}_{s}"] = _tensor_json(
                "i8", (OUT_N, IN_N), w)
            shared[f"bias_{domain}_{s}"] = _tensor_json(
                "i32", (OUT_N,), bias, encoding="list")
            weight_sets[domain].append((f"w_{domain}_{s}",
                                        f"bias_{domain}_{s}", w, bias))
    header = {"kind": "header", "format": "golden-jsonl", "version": 1,
              "description": "synthetic exact-match cases (generated)",
              "seed": seed, "shared": shared}
    lines = [header]
    edges = _edge_cases()
    n_random = max(0, n_cases - len(edges))
    dists = ["uniform", "sparse", "small", "binary"]
    for idx in range(n_random + len(edges)):
        if idx < len(edges):
            domain, x, w, bias, tag = edges[idx]
            inp = {"x": _tensor_json("u8", (IN_N,), x),
                   "w": _tensor_json("i8", (OUT_N, IN_N), w),
                   "bias": _tensor_json("i32", (OUT_N,), bias,
                                        encoding="list")}
            expected = reference_layer(x, w, bias)
            cid = f"edge-{idx:02d}-{tag}"
        else:
            domain = "restricted" if idx % 2 == 0 else "full"
            dist = dists[(idx // 2) % len(dists)]
            hi = 127 if domain == "restricted" else 255
            if dist == "uniform":
                x = [rng.randint(0, hi) for _ in range(IN_N)]
            elif dist == "sparse":
                x = [rng.randint(0, hi) if rng.random() < 0.1 else 0
                     for _ in range(IN_N)]
            elif dist == "small":
                x = [rng.randint(0, 15) for _ in range(IN_N)]
            else:  # binary
                x = [hi if rng.random() < 0.5 else 0 for _ in range(IN_N)]
            w_name, b_name, w, bias = weight_sets[domain][
                rng.randrange(n_weight_sets)]
            inp = {"x": _tensor_json("u8", (IN_N,), x),
                   "w": {"ref": w_name}, "bias": {"ref": b_name}}
            expected = reference_layer(x, w, bias)
            cid = f"case-{idx:04d}"
            tag = dist
        lines.append({
            "kind": "case", "id": cid, "tags": [domain, tag],
            "layers": [{"name": "layer0", "input": inp,
                        "expected": {"out": _tensor_json(
                            "i32", (OUT_N,), expected, encoding="list")}}],
        })
    return lines


def write_golden(path, lines):
    with open(path, "w", encoding="utf-8") as f:
        for obj in lines:
            f.write(json.dumps(obj, ensure_ascii=False,
                               separators=(",", ":")) + "\n")


# ---------------------------------------------------------------------
# カーネル実行（examples/nn_int8.dsr を3ビルドで）
# ---------------------------------------------------------------------
HARNESS_CPP = r"""
// golden_check.py 埋め込みハーネス: 二進入力を読み、全カーネルの
// 出力を二進で書く。入力: u32 n, 続いて n 件 x[1024]u8 w[16384]i8
// bias[16]i32。出力: n 件 x 5カーネル x 16 i32（KERNELS 順）。
#include <cstdint>
#include <cstdio>
#include <cstdlib>
extern "C" {
void layer_maddubs256(const uint8_t*, const int8_t*, const int32_t*, int32_t*);
void layer_maddubs512(const uint8_t*, const int8_t*, const int32_t*, int32_t*);
void layer_vnni256(const uint8_t*, const int8_t*, const int32_t*, int32_t*);
void layer_vnni512(const uint8_t*, const int8_t*, const int32_t*, int32_t*);
void layer_vnni512_fallback(const uint8_t*, const int8_t*, const int32_t*,
                            int32_t*);
}
static uint8_t x[1024] __attribute__((aligned(64)));
static int8_t w[16384] __attribute__((aligned(64)));
static int32_t bias[16] __attribute__((aligned(64)));
static int32_t out[16] __attribute__((aligned(64)));
int main(int argc, char** argv) {
    if (argc != 3) { fprintf(stderr, "usage: %s in.bin out.bin\n", argv[0]); return 2; }
    FILE* fin = fopen(argv[1], "rb");
    FILE* fout = fopen(argv[2], "wb");
    if (!fin || !fout) { perror("fopen"); return 2; }
    uint32_t n = 0;
    if (fread(&n, 4, 1, fin) != 1) { fprintf(stderr, "bad input\n"); return 2; }
    using Fn = void (*)(const uint8_t*, const int8_t*, const int32_t*, int32_t*);
    Fn fns[5] = {layer_maddubs256, layer_maddubs512, layer_vnni256,
                 layer_vnni512, layer_vnni512_fallback};
    for (uint32_t c = 0; c < n; c++) {
        if (fread(x, 1, 1024, fin) != 1024 ||
            fread(w, 1, 16384, fin) != 16384 ||
            fread(bias, 4, 16, fin) != 16) {
            fprintf(stderr, "truncated input at case %u\n", c);
            return 2;
        }
        for (Fn fn : fns) {
            fn(x, w, bias, out);
            if (fwrite(out, 4, 16, fout) != 16) { perror("fwrite"); return 2; }
        }
    }
    fclose(fin);
    fclose(fout);
    return 0;
}
"""

# (ビルド名, --target-features or None, 実行に要るCPUフラグ)
BUILDS = [
    ("native", None, {"avx2", "avx512bw", "avx512vl", "avx512_vnni"}),
    ("no-vnni", "+avx2,+avx512f,+avx512bw,+avx512vl",
     {"avx2", "avx512bw"}),
    ("avx2-only", "+avx2", {"avx2"}),
]


def cpu_flags():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("flags"):
                    return set(line.split(":", 1)[1].split())
    except OSError:
        pass
    return set()


def find_clang(explicit=None):
    for cand in (explicit, "/usr/lib/llvm-23/bin/clang++",
                 shutil.which("clang++")):
        if cand and os.path.exists(cand):
            return cand
    return None


def build_and_run(clang, td, blob, n_cases):
    """3ビルドをコンパイル・実行し {ビルド名: {カーネル: [ケース][16]}}。

    実行できないビルド（CPU非対応）は値が None。IR検査結果も返す。
    """
    flags = cpu_flags()
    harness = os.path.join(td, "golden_harness.cpp")
    with open(harness, "w") as f:
        f.write(HARNESS_CPP)
    in_bin = os.path.join(td, "cases.bin")
    with open(in_bin, "wb") as f:
        f.write(struct.pack("<I", n_cases))
        f.write(blob)
    results, ir_notes = {}, {}
    for name, features, need in BUILDS:
        ir_path = os.path.join(td, f"nn_int8.{name}.ll")
        cmd = [sys.executable, os.path.join(HERE, "dragster.py")]
        if features:
            cmd.append(f"--target-features={features}")
        cmd += [os.path.join(HERE, "examples", "nn_int8.dsr"), ir_path]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"dragster.py ({name}) 失敗:\n{r.stderr}")
        with open(ir_path) as f:
            ir = f.read()
        ir_notes[name] = {
            "vpdpbusd_intrinsic": "vpdpbusd" in ir,
            "pmaddubs_intrinsic": "pmaddubs" in ir or "pmadd.ub.sw" in ir,
        }
        if not need <= flags:
            results[name] = None
            continue
        exe = os.path.join(td, f"golden_harness.{name}")
        r = subprocess.run([clang, "-O2", "-march=native", harness, ir_path,
                            "-o", exe], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"clang++ ({name}) 失敗:\n{r.stderr}")
        out_bin = os.path.join(td, f"out.{name}.bin")
        r = subprocess.run([exe, in_bin, out_bin],
                           capture_output=True, text=True, timeout=600)
        if r.returncode != 0:
            raise RuntimeError(f"ハーネス ({name}) 失敗 rc={r.returncode}:\n"
                               f"{r.stdout}{r.stderr}")
        with open(out_bin, "rb") as f:
            raw = f.read()
        vals = struct.unpack(f"<{n_cases * len(KERNELS) * OUT_N}i", raw)
        per_kernel = {k: [] for k in KERNELS}
        pos = 0
        for _ in range(n_cases):
            for k in KERNELS:
                per_kernel[k].append(vals[pos:pos + OUT_N])
                pos += OUT_N
        results[name] = per_kernel
    return results, ir_notes


# ---------------------------------------------------------------------
# 照合本体
# ---------------------------------------------------------------------
ALIASES = {
    "x": ("x", "input", "act", "activation"),
    "w": ("w", "weight", "weights"),
    "bias": ("bias", "b"),
    "out": ("out", "output", "y"),
}


def _pick(tensors, role):
    for name in ALIASES[role]:
        if name in tensors:
            return tensors[name]
    return None


def extract_runnable(golden):
    """nn_int8.dsr の形状（x1024/w16384/bias16/out16）に合う層を抜く。

    戻り値: (rows, skipped_layers)
      rows: [(case_id, layer_name, x, w, bias, expected)]（x/w/bias は
            int 列、expected は Tensor）
    合わない層は数だけ数えて飛ばす（リーダーでは検証済み）。
    """
    rows, skipped = [], 0
    for case in golden.cases:
        for layer in case.layers:
            x = _pick(layer.inputs, "x")
            w = _pick(layer.inputs, "w")
            bias = _pick(layer.inputs, "bias")
            out = _pick(layer.expected, "out")
            if (x is None or w is None or bias is None or out is None
                    or len(x.data) != IN_N or len(w.data) != OUT_N * IN_N
                    or len(bias.data) != OUT_N or len(out.data) != OUT_N):
                skipped += 1
                continue
            _validate_values("u8", x.data, f"{case.id}.x")
            _validate_values("i8", w.data, f"{case.id}.w")
            rows.append((case.id, layer.name, x.data, w.data,
                         bias.data, out))
    return rows, skipped


def run_check(golden, clang, assert_expected_matches_reference):
    rows, skipped = extract_runnable(golden)
    if not rows:
        raise GoldenError("照合可能な層（x=1024, w=16x1024, bias=16, "
                          "out=16）が1つもない")
    xs = [r[2] for r in rows]
    ws = [r[3] for r in rows]
    biases = [r[4] for r in rows]
    # 参照モデル（numpy があれば高速版、なければ純Python）。
    # 先頭32件は両実装を突き合わせて参照自体の正しさも確認する。
    models = _numpy_models(xs, ws, biases)
    if models is not None:
        refs, sats = models
        for i in range(min(32, len(rows))):
            assert refs[i] == reference_layer(xs[i], ws[i], biases[i]), i
            assert sats[i] == saturated_layer(xs[i], ws[i], biases[i]), i
        ref_impl = f"numpy(int64) + 純Python突合{min(32, len(rows))}件"
    else:
        refs = [reference_layer(x, w, b) for x, w, b in zip(xs, ws, biases)]
        sats = [saturated_layer(x, w, b) for x, w, b in zip(xs, ws, biases)]
        ref_impl = "純Python"
    # golden 期待値 vs 真の内積（合成データでは一致が必須。
    # 外部データでは層の意味論が違う可能性もあるので情報として数える）
    exp_mismatch = sum(1 for i, r in enumerate(rows)
                       if compare_exact(r[5], refs[i])[0])
    restricted = [max(x) <= 127 and min(w) >= -127
                  for x, w in zip(xs, ws)]
    blob = b"".join(
        struct.pack(f"<{IN_N}B", *x)
        + struct.pack(f"<{OUT_N * IN_N}b", *w)
        + struct.pack(f"<{OUT_N}i", *bias)
        for x, w, bias in zip(xs, ws, biases))
    with tempfile.TemporaryDirectory() as td:
        results, ir_notes = build_and_run(clang, td, blob, len(rows))

    failures = []
    print(f"ケース {len(golden.cases)} 件 / 照合対象の層 {len(rows)} 件"
          f"（形状が合わず飛ばした層 {skipped} 件）")
    print(f"  内訳: maddubs厳密域（x<=127 かつ w>=-127）"
          f"{sum(restricted)} 件 / 全域のみ {len(rows) - sum(restricted)} 件")
    print(f"  参照モデル: {ref_impl}")
    print(f"  golden期待値と真の内積が食い違うケース: {exp_mismatch} 件"
          + ("（合成データでは0必須）"
             if assert_expected_matches_reference else "（情報のみ）"))
    if assert_expected_matches_reference and exp_mismatch:
        failures.append("golden期待値 != 真の内積")
    total_values = 0
    for build_name, _, _ in BUILDS:
        note = ir_notes[build_name]
        print(f"  [{build_name}] IR: vpdpbusd intrinsic="
              f"{'あり' if note['vpdpbusd_intrinsic'] else 'なし'}"
              f" / pmaddubs intrinsic="
              f"{'あり' if note['pmaddubs_intrinsic'] else 'なし'}")
        # IR検査: native は VNNI intrinsic 必須、他は無いことが必須
        if build_name == "native" and not note["vpdpbusd_intrinsic"]:
            failures.append("native IR に vpdpbusd intrinsic がない")
        if build_name != "native" and note["vpdpbusd_intrinsic"]:
            failures.append(f"{build_name} IR に vpdpbusd intrinsic が残る")
        per_kernel = results[build_name]
        if per_kernel is None:
            print(f"  [{build_name}] CPU非対応のため実行スキップ")
            continue
        for kernel in KERNELS:
            exact_cases = exact_bad = 0
            sat_cases = sat_bad = 0
            golden_diverge = 0
            first_bad = None
            for i, row in enumerate(rows):
                got = per_kernel[kernel][i]
                total_values += OUT_N
                if kernel.startswith("layer_maddubs") and not restricted[i]:
                    # 範囲外: 飽和モデルとの完全一致を検査する
                    sat_cases += 1
                    n_bad, detail = compare_exact(sats[i], got)
                    sat_bad += bool(n_bad)
                    if compare_exact(row[5], got)[0]:
                        golden_diverge += 1
                else:
                    exact_cases += 1
                    n_bad, detail = compare_exact(row[5], got)
                    exact_bad += bool(n_bad)
                if n_bad and first_bad is None:
                    first_bad = (row[0], detail)
            status = "OK" if not (exact_bad or sat_bad) else "FAIL"
            line = (f"  [{build_name}] {kernel}: golden完全一致 "
                    f"{exact_cases - exact_bad}/{exact_cases} 件")
            if sat_cases:
                line += (f" / 飽和モデル完全一致 "
                         f"{sat_cases - sat_bad}/{sat_cases} 件"
                         f"（goldenとの仕様差異 {golden_diverge} 件）")
            print(line + f"  {status}")
            if exact_bad or sat_bad:
                failures.append(f"{build_name}/{kernel}: "
                                f"exact_bad={exact_bad} sat_bad={sat_bad} "
                                f"first={first_bad}")
    print(f"  比較した出力値の総数: {total_values} 個（全て完全一致判定）")
    return failures


# ---------------------------------------------------------------------
# リーダーの自己テスト
# ---------------------------------------------------------------------
def selftest():
    n = 0

    def ok(cond, label):
        nonlocal n
        assert cond, f"selftest FAIL: {label}"
        n += 1

    def err(text, label):
        nonlocal n
        try:
            parse_golden_text(text)
        except GoldenError:
            n += 1
            return
        raise AssertionError(f"selftest FAIL（エラーになるはず）: {label}")

    # 基本形: ヘッダ + shared 参照 + base64 + layers
    w_blob = base64.b64encode(struct.pack("<4b", -128, -1, 0, 127)).decode()
    g = parse_golden_text("\n".join([
        "# コメント行",
        json.dumps({"kind": "header", "format": "golden-jsonl",
                    "version": 1, "shared": {
                        "w": {"dtype": "i8", "shape": [2, 2],
                              "encoding": "base64", "data": w_blob}}}),
        "",
        json.dumps({"kind": "case", "id": "c1", "unknown_field": 1,
                    "layers": [{"name": "l0",
                                "input": {"x": [1, 2],
                                          "w": {"ref": "w"}},
                                "expected": {"out": [3, -4]}}]}),
    ]))
    ok(g.cases[0].layers[0].inputs["w"].data == (-128, -1, 0, 127),
       "base64 + ref")
    ok(g.cases[0].layers[0].inputs["x"].shape == (2,), "list shape推定")
    # ヘッダなし + 別名キー + 入れ子配列 + 単一テンソル
    g = parse_golden_text(json.dumps(
        {"name": "a", "inputs": [[1, 2], [3, 4]], "outputs": [10, 20]}))
    layer = g.cases[0].layers[0]
    ok(g.cases[0].id == "a" and layer.inputs["x"].shape == (2, 2)
       and layer.expected["out"].data == (10, 20), "別名キー/入れ子/単一")
    # hex 符号化
    g = parse_golden_text(json.dumps(
        {"id": "h", "input": {"x": {"dtype": "i16", "shape": [2],
                                    "encoding": "hex",
                                    "data": struct.pack("<2h", -2, 300).hex()}},
         "expected": {"out": [0]}}))
    ok(g.cases[0].layers[0].inputs["x"].data == (-2, 300), "hex")
    # ID 省略時は自動採番
    g = parse_golden_text('{"input": {"x": [1]}, "expected": {"out": [1]}}\n'
                          '{"input": {"x": [2]}, "expected": {"out": [2]}}')
    ok([c.id for c in g.cases] == ["case-0", "case-1"], "ID自動採番")
    # 厳密さ: 浮動小数点・真偽値・範囲外・形不一致・ID重複・未知ref
    err('{"id":"a","input":{"x":[1.0]},"expected":{"out":[1]}}', "float拒否")
    err('{"id":"a","input":{"x":[true]},"expected":{"out":[1]}}', "bool拒否")
    err('{"id":"a","input":{"x":{"dtype":"u8","shape":[1],"data":[256]}},'
        '"expected":{"out":[1]}}', "dtype範囲外")
    err('{"id":"a","input":{"x":{"dtype":"u8","shape":[3],"data":[1,2]}},'
        '"expected":{"out":[1]}}', "shape不一致")
    err('{"id":"a","input":{"x":[[1],[2,3]]},"expected":{"out":[1]}}',
        "ragged拒否")
    err('{"id":"a","input":{"x":[1]},"expected":{"out":[1]}}\n'
        '{"id":"a","input":{"x":[2]},"expected":{"out":[2]}}', "ID重複")
    err('{"id":"a","input":{"x":{"ref":"nope"}},"expected":{"out":[1]}}',
        "未知ref")
    err('{"kind":"header","version":2}\n'
        '{"id":"a","input":{"x":[1]},"expected":{"out":[1]}}', "version")
    # 比較: ラップ正規化と不一致検出
    ok(compare_exact([4294967295, -2147483648], [-1, 2147483648])[0] == 0,
       "i32ラップ一致")
    ok(compare_exact([1, 2, 3], [1, 9, 3])[0] == 1, "不一致検出")
    # 参照モデル: 飽和が起きる例（255*127 + 255*127 = 64770 -> 32767）
    x = [255, 255] + [0] * (IN_N - 2)
    w = [127, 127] + [0] * (OUT_N * IN_N - 2)
    ok(reference_layer(x, w, [0] * OUT_N)[0] == 64770, "真の内積")
    ok(saturated_layer(x, w, [0] * OUT_N)[0] == 32767, "飽和モデル")
    print(f"selftest: {n} 件 OK")
    return n


def main():
    ap = argparse.ArgumentParser(
        description="整数完全一致 golden 照合（許容誤差なし）")
    ap.add_argument("--cases", type=int, default=1200,
                    help="合成ケース件数（既定1200）")
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--golden", help="既存 golden ファイル（JSON Lines）")
    ap.add_argument("--keep-golden", help="生成した合成データを保存する先")
    ap.add_argument("--clang", help="clang++ のパス")
    ap.add_argument("--selftest-only", action="store_true")
    args = ap.parse_args()

    selftest()
    if args.selftest_only:
        return 0
    clang = find_clang(args.clang)
    if clang is None:
        print("clang++ が見つからない（--clang で指定）", file=sys.stderr)
        return 2
    if args.golden:
        golden = read_golden(args.golden)
        print(f"golden 読み込み: {args.golden}（{len(golden.cases)} 件）")
        failures = run_check(golden, clang,
                             assert_expected_matches_reference=False)
    else:
        lines = generate_synthetic(args.cases, args.seed)
        if args.keep_golden:
            write_golden(args.keep_golden, lines)
            golden = read_golden(args.keep_golden)
            print(f"合成 golden 生成・保存: {args.keep_golden}"
                  f"（{len(golden.cases)} 件、seed={args.seed}）")
        else:
            text = "\n".join(json.dumps(o, ensure_ascii=False)
                             for o in lines)
            golden = parse_golden_text(text, source="<synthetic>")
            print(f"合成 golden 生成（{len(golden.cases)} 件、"
                  f"seed={args.seed}、書き出し→読み戻し往復済み）")
        failures = run_check(golden, clang,
                             assert_expected_matches_reference=True)
    if failures:
        print(f"\nFAIL: {len(failures)} 件")
        for f_ in failures:
            print(f"  - {f_}")
        return 1
    print("\nall exact-match checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
