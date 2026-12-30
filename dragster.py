#!/usr/bin/env python3
"""Dragster フロントエンド。

Dragsterソースを読んで LLVM IR を生成する。
対応: 複数関数・ユーザー定義関数呼び出し（前方参照・再帰可）/
範囲付き整数 int<lo..hi> / u64 / f32・f64（f32<fast> で fast-math 前提）/
前提付きポインタ ptr<elem, noalias, nonnull, align=N, mut> / 静的バッファ
（1次元・2次元）/ for（.. と ..=）/ if-else / ビット演算 / シフト /
キャリー付き加算 addcarry(a, b, carry) -> (sum, carry) / min / max / swap /
明示的SIMD vec<f32,16>（vec<f32> は --simd-bits 指定のネイティブ幅）/
整数SIMD vec<i8,N>/vec<u8,N>/vec<i16,N>/vec<u16,N>/vec<i32,N>/vec<u32,N> と
スカラー i8/u8/i16/u16/i32/u32（符号付きは符号拡張、符号なしはゼロ拡張）/
vload・vload16・vstore・vstore_nt・hsum・hmin・hmax・fma・prefetch 組み込み /
int8積和 maddubs(u8×i8→i16、飽和)・maddwd(i16×i16→i32)・
vpdpbusd(acc,u8,i8→i32、VNNI。--target-features を明示して VNNI が
無ければ汎用IRの厳密フォールバック。_fallback 明示版もある。
--target-features 未指定時はビルド機ネイティブ前提で intrinsic を出し、
IRは -march=native（同一マシン）か --target-features 明示でコンパイルする
こと。未指定のまま対象機能なしで clang に通すと clang が落ちうる）/
飽和変換 clamp_i8/clamp_u8/clamp_i16（スカラー・vec両対応）/
NaNを通す clamp(x, lo, hi)（f32・f16とそのvec。xがNaNならNaN）/
比較マスク vec<i1,N>（明示レーン数必須。ローカル変数・引数・戻り値の
値型として宣言でき、再利用できる。スカラー i1 / array<i1,N> / ptr<i1> /
structフィールド / static 格納は不可）・vmask(vec<i1,N>)->u64・
末尾ゼロ cttz(u64)->i32（SIMD探索用）/
圧縮ストア vcompress(p,i,cond,v)->i32（filter用、書いた個数を返す）/
展開ロード vexpand(p,i,cond,v)->(vec<T,N>,i32)（詰まった列を真レーンへ
散らし、偽レーンはvを残す。読んだ個数も返すので (v,c)=vexpand(...) で受ける）/
複合代入（+=, -=, *=, /=, &=, |=, ^=）/ 型注釈付き宣言（x: u64 = 0）/
キャスト u64(x), i32(x), f32(x), f64(x) /
@parallel for のマルチスレッド並列実行（スレッドプール内蔵、
スレッド数は DRAGSTER_THREADS 環境変数 > @parallel(N) > アフィニティCPU数）。
--check で前提検査モード（範囲・align・nonnull・noalias基底相異・
静的バッファ境界・ループ範囲・fast前提の有限性を実行時チェックに変えた
デバッグ版IRを生成。本番出力にはチェックを付けない）。
@tune(name=[候補,...]) で候補つまみを宣言し、本体では tune_<name> 定数として
参照できる。選択は --tune name=value（候補に無い値はエラー、未指定は先頭）。
--list-tunes はつまみ一覧をJSONで出す。実測選択は tune.py 担当。
const NAME = 式 でモジュール定数（ビルド時定数）を宣言できる。式は整数
リテラル・先行する const・四則/ビット演算のみ。本体では tune_ 定数と同じく
焼き込み定数として参照でき、書き込みはエラー。array<T,NAME> / vec<T,NAME> /
ptr の size=NAME・padded=NAME・ループ境界にも使える（形の決め打ち）。
ptr<elem, ..., size=N, padded=P> は形の前提: 実長 N 要素に加え、実長の
先に P 要素分の確保済みゼロ詰め物がある（SIMD幅分はみ出して読んでも
ゼロが返る前提。端数処理を消すため）。本番IRでは
dereferenceable((N+P)*要素バイト) になる。--check では前提属性を外し、
詰め物がゼロであることと size/padded 境界内のアクセスを実行時検査する
（確保自体は詰め物を読むことでしか確かめられない。未確保なら検査版でも
落ちうる）。書き込みは実長内のみ（詰め物は読み取り専用の前提）。
const を参照する定数回数ループ（回数<=64、入れ子の積<=512、@simd /
@unroll 明示なし）は完全展開メタデータ llvm.loop.unroll.full が付く。
リテラルだけのループには付けない（従来挙動の維持）。
--target-cpu / --target-features / --prefer-vector-width で対象CPUを
IRの関数属性に明示できる（既定は付けない＝現状維持）。

前提は !range / noalias / nonnull / range属性 / llvm.loop メタデータ /
fast-math フラグとして IRに直接付ける（C++では表現しにくい部分）。
fast-math は関数境界の型（引数・戻り値・宣言）に <fast> があるか
@fastmath 注釈がある関数全体に付く。前提: NaN/Infなし、結合則・再結合OK。
正しさは見ない。前提が嘘なら未定義動作。検証は照合テスト担当。
型の暗黙変換: 符号付き小整数は符号拡張、符号なし小整数と範囲付き整数はゼロ拡張。
整数->浮動小数点、f32<->f64 も暗黙変換する。ただし範囲が収まらない
整数の暗黙代入（宣言・代入・配列/ポインタへの格納・戻り値・引数）は
コンパイルエラー。切り捨てたい場合は明示キャスト u8(x) 等を書く
（キャストは切り捨て、飽和は clamp_*）。複合代入は対象型の幅で回る。
注釈は既知の一覧のみ（未知・配置違いは行番号付きエラー）。
@assume(式) は llvm.assume になり、--check では実行時検査になる
（関数・for・if・文の前に置け、if では @likely/@branchless と併用可）。
@likely / @likely(95) / @unlikely / @unlikely(95) は if の分岐重み
（!prof branch_weights）。数字は「高確率側」の百分率（51..99、既定99）。
嘘でも壊れないが遅くなる。@branchless は if の両側が同じ変数への
単一代入（else 省略可）のときだけ、両辺を常に評価して select にする
（分岐予測ミスなし。両辺が安全に評価できる前提は書き手の責任）。
三項演算子 cond ? a : b も両辺評価 + select である。
@acc(N)（既定4、1..16）は縮約ループのアキュムレータ分割:
本体が単一の sum += 式 / sum = sum + 式 / acc = fma(x, y, acc)
のとき、N本の部分和に分けて依存チェーンを断ち、最後に木状に
合算する。整数は正確（ラップ幅でも結合則が成り立つ）。浮動
小数点は足す順序が変わるので結果の丸めが変わりうる（fast前提
の有無によらず順序変更を明示的に選ぶ注釈）。端数は部分和0に
入れる。int<lo..hi> 型のアキュムレータには使えない（部分和が
範囲を出うるため）。@simd/@unroll/@interleave/@ivdep/@parallel
とは併用不可。
@multiple(N)（Nは2の冪、2..4096）はループ回数がNの倍数である
前提宣言。llvm.assume になり --check では実行時検査。端数
ループ・エピローグの削除を促進する（@assume(n % 16 == 0) の
ループ形。境界式から回数を直接宣言できる）。
ptr の readonly（mut無しも含む）への書き込みと writeonly から
の読み取りはコンパイルエラー。float の hsum/hmin/hmax を
fast-math 前提なしで使うと、順序保存のため逐次リダクション
（シャッフル多数）になる旨を警告する。
import "path.dsrh"; でヘッダ（.dsrh = DragsterHeader）を読み込める。
パスは import するファイルの場所からの相対解決（実行時のカレント
ディレクトリに依存しない）。絶対パスも可。import はトップレベル
（関数・const と同じ階層）でのみ書け、その位置にヘッダの中身が
展開される（const の宣言順は展開順。関数は前方参照可）。
同じファイルの重複 import は2回目以降を黙って飛ばす
（インクルードガード相当。実パスで判定するので ./ 経由や
シンボリックリンク経由でも同じファイルは1回だけ）。
循環 import は経路付きエラー。import できるのは .dsrh のみ
（拡張子で「ヘッダである」ことが見えるようにするため）。
名前空間はない: ヘッダの関数・const は読み込み側と同じ名前空間に
入る（同名関数の重複定義・同名 const はエラー）。
単体動作（第1段）: extern fn puts(s: ptr<u8>) -> i32 で C 関数の
宣言（.ll では declare。可変長は末尾 ... で printf 型）、
fn main() -> i32 / fn main(argc: i32, argv: ptr<ptr<u8>>) -> i32 が
入口、文字列リテラル "hello\\n" は終端0付き読み取り専用 u8 配列
（ptr<u8> として渡せる。import パスの文字列とは別物で、式の中で
使える）。実行時の肉抜きは保つ: GC・例外・実行時型情報・境界
チェックは入れず、文字列は静的定数、extern 呼び出しは素の call
（可変長の昇格は C の規則通り: f32->f64、小整数->i32）。
コンパイラドライバー: -o OUT FILE... で実行ファイルまで作る
（.dsr / .cpp / .c 混在可。.cpp/.c の #include <x.dsr> は x.dsr を
変換し、extern "C" 宣言ヘッダーを作業用フォルダに x.dsr の名前で
書き出して -I で渡す。既定は clang/clang++ -O3 -march=native -flto、
--cxx=g++ では .ll だけ clang -c で .o にして残りは g++。
Windows（MSVCターゲットの clang）では -flto 用に -fuse-ld=lld を
既定で付け（利用者の -fuse-ld= 指定が優先）、-pthread は付けず、
-o に拡張子が無ければ .exe を付ける。
--tune（値なし）は @tune 候補を実測選択してからビルドし、選択を
~/.cache/dragster/ にキャッシュする。clang が無い・18未満はエラー。
-o 無しの in.dsr out.ll 形式は従来通り）。
.ll の target triple は Linux 固定で書かない。ビルド用 clang の
-print-effective-triple（無ければ -print-target-triple）の値を書き、
datalayout は書かずに clang に任せる（-Woverride-module 警告を
出さないため。MSVC では版数付き triple でないと警告が出る）。
clang が見つからなければ triple も書かない。
--target-triple=XXX で明示指定、--target-triple= で省略もできる。
出力IRの対象LLVM版は --llvm-version=N で指定できる（既定は手元の
clang --version から判定。clang が見つからなければ対応下限の18互換）。
対応は clang/LLVM 18 以上。版で書き方が変わるものは切り替える:
captures(none) は LLVM 21 以降のみ（20以下は nocapture）、
引数・戻り値の range(i32 lo, hi+1) 属性は LLVM 19 以降のみ
（18では属性を出さず、引数は入口の llvm.assume、戻り値は
呼び出し直後の llvm.assume で範囲前提を渡す）。それ以外の出力
（opaque ptr、memory(read)（LLVM 16〜）、noundef、mustprogress、
!noundef / !range / !prof / !llvm.loop メタデータ、smin/smax 等の
intrinsic）は LLVM 18 で読める形だけを使っている。
"""
import copy
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field

# 同梱ファイル（stdlib.dsrh・tune.py）の置き場所。チェックアウトでは
# リポジトリ直下、pip install 後はパッケージのフォルダ
# （site-packages/dragster/）になる。どちらも dragster.py 本体の隣。
LIB_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------- 対象LLVM版 ----------
# 対応下限。18未満は未確認の書き方が混ざりうるため明示エラーにする
# （黙って読めないIRを出すより、生成時点で止める方が安全）。
MIN_LLVM_VERSION = 18
# captures(none) は LLVM 21 で nocapture を置き換えた書き方。
CAPTURES_MIN_LLVM_VERSION = 21
# range(i32 lo, hi) 属性は LLVM 19 で追加された書き方。
VNNI_I8_MIN_LLVM_VERSION = 20  # VNNI intrinsic の入力が <4M x i8> になった版
RANGE_ATTR_MIN_LLVM_VERSION = 19

_detected_llvm_version = None


def parse_clang_version(text):
    """`clang --version` 出力から LLVM メジャー版を取り出す。

    "Ubuntu clang version 23.1.8 ..." / "Debian clang version 18.1.3" /
    "clang version 18.1.8" 形式。取れなければ None。
    """
    m = re.search(r"clang version (\d+)", text or "")
    return int(m.group(1)) if m else None


def detect_llvm_version(clang=None):
    """手元の clang の LLVM メジャー版を判定する（結果はキャッシュ）。

    候補は明示指定 > DRAGSTER_CLANG / DRAGSTER_CLANGXX 環境変数 >
    PATH の clang / clang++ > /usr/lib/llvm-23/bin/clang の順。
    どれも見つからない・版が読めない場合は対応下限（18）互換の
    IRを出す（対応する全ての版で読める側に倒す）。
    """
    global _detected_llvm_version
    if clang is None and _detected_llvm_version is not None:
        return _detected_llvm_version
    candidates = [clang, os.environ.get("DRAGSTER_CLANG"),
                  os.environ.get("DRAGSTER_CLANGXX"),
                  shutil.which("clang"), shutil.which("clang++"),
                  "/usr/lib/llvm-23/bin/clang",
                  "/usr/lib/llvm-23/bin/clang++"]
    version = None
    for cand in candidates:
        if not cand or not os.path.exists(cand):
            continue
        try:
            r = subprocess.run([cand, "--version"], capture_output=True,
                               text=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            continue
        version = parse_clang_version(r.stdout + r.stderr)
        if version is not None:
            break
    if version is None:
        version = MIN_LLVM_VERSION
    if clang is None:
        _detected_llvm_version = version
    return version


def validate_llvm_version(version):
    """対象LLVM版の検証。対応下限未満・非整数はエラー。"""
    if isinstance(version, bool) or not isinstance(version, int):
        raise ValueError(
            f"bad --llvm-version {version!r} (want an integer, "
            f"e.g. --llvm-version=18)")
    if version < MIN_LLVM_VERSION:
        raise ValueError(
            f"unsupported --llvm-version={version} "
            f"(need clang/LLVM >= {MIN_LLVM_VERSION})")
    return version


# ---------- target triple ----------
# .ll の target triple は Linux 固定で書かない。ビルドする clang が
# 実際に使う triple を書かないと -Woverride-module 警告が出る
# （書かない場合も、clang が既定 triple で上書きする形になり警告が
# 出る）。MSVC ターゲットでは -print-target-triple の
# "x86_64-pc-windows-msvc" でも版数付きの実効 triple
# "x86_64-pc-windows-msvc19.33.0" と食い違って警告が出るため、
# -print-effective-triple を優先し、無ければ
# -print-target-triple に落とす。datalayout は書かず、triple から
# clang に決めさせる（Linux / Windows で m:e と m:w が違う）。
_TARGET_TRIPLE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\-]*-[A-Za-z0-9_.\-]+")
_detected_target_triples = {}


def validate_target_triple(triple):
    """target triple の検証。空文字列は「書かない」の明示指定。"""
    if triple == "":
        return ""
    if not isinstance(triple, str) \
            or not _TARGET_TRIPLE_RE.fullmatch(triple):
        raise ValueError(
            f"bad --target-triple {triple!r} (want e.g. "
            f"--target-triple=x86_64-pc-windows-msvc, or "
            f"--target-triple= to omit it)")
    return triple


def _clang_candidates(clang=None):
    return [clang, os.environ.get("DRAGSTER_CLANG"),
            os.environ.get("DRAGSTER_CLANGXX"),
            shutil.which("clang"), shutil.which("clang++"),
            "/usr/lib/llvm-23/bin/clang",
            "/usr/lib/llvm-23/bin/clang++"]


def detect_target_triple(clang=None, target=None):
    """clang が実際に使う target triple を聞く（結果はキャッシュ）。

    target は利用者が --target= で指定した値（あればそれを渡して
    実効 triple を聞く）。候補の探し方は detect_llvm_version と同じ。
    どの clang からも読めなければ None（.ll に triple を書かない）。
    """
    key = (clang, target)
    if key in _detected_target_triples:
        return _detected_target_triples[key]
    triple = None
    for cand in _clang_candidates(clang):
        if not cand or not os.path.exists(cand):
            continue
        for flag in ("-print-effective-triple",
                     "-print-target-triple"):
            cmd = [cand]
            if target:
                cmd.append(f"--target={target}")
            cmd.append(flag)
            try:
                r = subprocess.run(cmd, capture_output=True,
                                   text=True, timeout=10)
            except (OSError, subprocess.SubprocessError):
                continue
            if r.returncode != 0:
                continue
            lines = (r.stdout or "").strip().splitlines()
            value = lines[0].strip() if lines else ""
            if _TARGET_TRIPLE_RE.fullmatch(value):
                triple = value
                break
        if triple is not None:
            break
        if clang is not None:
            break    # 明示指定の clang で読めなければ代替しない
    _detected_target_triples[key] = triple
    return triple

# ---------- トークナイザ ----------
TOKEN_RE = re.compile(r"""
    (?P<comment>//[^\n]*)
  | (?P<ws>\s+)
  | (?P<op>\.\.\.|\.\.=|\.\.|->|&&|\|\||<<|>>|<=|>=|==|!=|\+=|-=|\*=|/=|&=|\|=|\^=|\+\+|--)
  | (?P<fnum>\d+\.\d+(?:[eE][+-]?\d+)?f?|\d+(?:[eE][+-]?\d+)f?)
  | (?P<num>\d+)
  | (?P<string>"(?:[^"\\\n]|\\.)*")
  | (?P<ident>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<punct>.)
""", re.X)


@dataclass
class Tok:
    kind: str
    text: str
    line: int = 1
    file: str = ""      # 由来ファイル（import 展開後のエラー表示用）


def tokenize(src, filename=""):
    toks = []
    line = 1
    for m in TOKEN_RE.finditer(src):
        kind = m.lastgroup
        text = m.group()
        tok_line = line
        line += text.count("\n")
        if kind in ("comment", "ws"):
            continue
        toks.append(Tok(kind, text, tok_line, filename))
    toks.append(Tok("eof", "", line, filename))
    return toks


def _loc(file, line):
    """エラー位置表示。ファイル名があれば付け、なければ従来形式。"""
    return f"{file}: line {line}" if file else f"line {line}"


# ---------- AST ----------
@dataclass
class Type:
    kind: str                      # 'int'|'u64'|'f32'|'f64'|'ptr'|'array'|'void'|'struct'|'soa'
    lo: int = 0
    hi: int = 0                    # int<lo..hi>（両端含む）
    attrs: list = field(default_factory=list)   # ptr<...>/f32<fast> の前提
    elem: object = None            # array<elem, N> / ptr<elem, ...>
    size: int = 0
    name: str = ""                 # struct 型名（kind == 'struct' のとき）


@dataclass
class Node:
    op: str
    args: list = field(default_factory=list)
    value: object = None
    line: int = 0
    file: str = ""      # 由来ファイル（import 展開後のエラー表示用）


# ---------- パーサー ----------
BUILTINS = ("min", "max", "clamp", "u64", "i32", "f16", "f32", "f64", "addcarry",
            "local_id", "group_id", "barrier", "wmma", "sqrt", "rsqrt",
            "dragster_pool_sleep",
            "i8", "u8", "i16", "u16", "u32",
            "fma", "hsum", "hmin", "hmax", "vload", "vstore", "vstore_nt",
            "prefetch", "prefetch_range", "maddubs", "maddubs_fallback",
            "maddwd", "vperm",
            "vpdpbusd", "vpdpbusd_fallback",
            "clamp_i8", "clamp_u8", "clamp_i16", "vmask", "cttz", "vcompress",
            "vexpand",
            "bitcast",
            "popcnt", "ctlz", "bswap", "bitrev", "pext", "pdep")


def is_builtin(name):
    return name in BUILTINS or re.fullmatch(r"vload\d+", name) is not None \
        or re.fullmatch(r"bmask(8|16|32|64)", name) is not None


class Program(list):
    """関数リスト + モジュール定数。list 互換なので既存の呼び出し側
    （collect_tunes / Codegen(fns)）はそのまま使える。"""

    def __init__(self, fns, consts, externs=(), structs=None):
        super().__init__(fns)
        self.consts = dict(consts)
        # extern fn 宣言（本体なし。定義済み関数リストには入れない
        # ので collect_tunes 等の既存走査はそのまま使える）
        self.externs = list(externs)
        # struct 定義: 名前 -> [(フィールド名, Type), ...]（宣言順）。
        # 値型なので LLVM の名前付き構造体型にそのまま落ちる
        # （ヒープ・GC・実行時型情報なし）。
        self.structs = dict(structs or {})


# ---------- import（.dsrh ヘッダ） ----------
def _import_path_value(tok):
    """import の文字列トークンをパス文字列にする。

    使えるエスケープは \\" と \\\\ のみ（パス区切りは / 推奨。
    Windows 形式の \\ 区切りを書くなら \\\\ と書く）。
    """
    body = tok.text[1:-1]
    out = []
    i = 0
    while i < len(body):
        c = body[i]
        if c == "\\":
            nxt = body[i + 1] if i + 1 < len(body) else ""
            if nxt not in ('"', "\\"):
                raise SyntaxError(
                    f"{_loc(tok.file, tok.line)}: bad escape "
                    f"\\{nxt} in import path (only \\\" and \\\\; "
                    "use / as the path separator)")
            out.append(nxt)
            i += 2
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _expand_imports(toks, importer_path, stack, done):
    """トークン列中のトップレベル import を展開する。

    importer_path: このトークン列の由来ファイル（相対解決の基準）。
    stack: 展開中のファイル（実パス）の列。循環検出用。
    done: 展開済みファイル（実パス）の集合。重複 import は飛ばす
    （ダイヤモンド import でも定義は1回だけ入る）。
    戻り値: eof を除いた展開済みトークン列。
    """
    out = []
    depth = 0
    i = 0
    while i < len(toks):
        t = toks[i]
        if t.kind == "eof":
            break
        if t.kind == "ident" and t.text == "import":
            if depth > 0:
                raise SyntaxError(
                    f"{_loc(t.file, t.line)}: import is only allowed "
                    "at the top level (outside functions)")
            nxt = toks[i + 1] if i + 1 < len(toks) else t
            if nxt.kind != "string":
                raise SyntaxError(
                    f"{_loc(t.file, t.line)}: import needs a string "
                    'path: import "name.dsrh";')
            rel = _import_path_value(nxt)
            if not rel.endswith(".dsrh"):
                raise SyntaxError(
                    f"{_loc(t.file, t.line)}: import target must be "
                    f"a .dsrh header, got {rel!r} "
                    "(rename the header to .dsrh)")
            # 相対パスは import するファイルの場所から解決する
            # （カレントディレクトリに依存しない）。
            target = rel if os.path.isabs(rel) else os.path.join(
                os.path.dirname(os.path.abspath(importer_path)), rel)
            target = os.path.normpath(target)
            looked = [target]
            if not os.path.isabs(rel) and not os.path.exists(target):
                # 見つからなければ同梱ヘッダ（stdlib.dsrh 等）を探す。
                # pip install 後でも import "stdlib.dsrh"; で読める。
                bundled = os.path.normpath(os.path.join(LIB_DIR, rel))
                looked.append(bundled)
                if os.path.exists(bundled):
                    target = bundled
            real = os.path.realpath(target)
            if real in stack:
                chain = " -> ".join(
                    [os.path.basename(p) for p in stack]
                    + [os.path.basename(real)])
                raise SyntaxError(
                    f"{_loc(t.file, t.line)}: circular import: {chain}")
            if real not in done:
                try:
                    with open(target, encoding="utf-8") as f:
                        src = f.read()
                except OSError as e:
                    raise SyntaxError(
                        f"{_loc(t.file, t.line)}: cannot import "
                        f"{rel!r} (looked for {', '.join(looked)}): "
                        f"{e.strerror or e}") from e
                # 表示名は解決後のパス（エラーで実ファイルが分かる）。
                sub = tokenize(src, filename=target)
                out.extend(_expand_imports(
                    sub, target, stack + [real], done))
                done.add(real)
            i += 2
            if i < len(toks) and toks[i].text == ";":
                i += 1      # import 文末のセミコロンは任意
            continue
        if t.text == "{":
            depth += 1
        elif t.text == "}":
            depth -= 1
        out.append(t)
        i += 1
    return out


def load_program(path):
    """ソースファイル（.dsr / .dsrh）を import 展開してパースする。

    import の相対解決・循環検出・重複防止はここが担当。
    文字列から直接パースする Parser(tokenize(src)) は import を
    解決できない（基準ディレクトリが無い）ので、import を含む
    ソースは必ずこちらを通すこと。
    """
    with open(path, encoding="utf-8") as f:
        src = f.read()
    toks = tokenize(src, filename=path)
    real = os.path.realpath(path)
    expanded = _expand_imports(toks, path, [real], set())
    eof_line = toks[-1].line if toks else 1
    expanded.append(Tok("eof", "", eof_line, path))
    return Parser(expanded).parse_program()


def _trunc_div(a, b):
    q = abs(a) // abs(b)
    return q if (a < 0) == (b < 0) else -q


def eval_const_expr(node, consts):
    """整数定数式を評価する。定数でなければ None。

    const 宣言の右辺とループ境界の回数判定に使う。除算はC準拠の
    切り捨て。0除算・不正なシフトは ValueError（黙って毒にしない）。
    """
    if not isinstance(node, Node):
        return None
    if node.op == "num":
        return node.value
    if node.op == "var":
        return consts.get(node.value)
    if node.op == "unary":
        v = eval_const_expr(node.args[0], consts)
        if v is None:
            return None
        return {"-": -v, "~": ~v}.get(node.value)
    if node.op == "binop":
        a = eval_const_expr(node.args[0], consts)
        b = eval_const_expr(node.args[1], consts)
        if a is None or b is None:
            return None
        oper = node.value
        if oper in ("/", "%"):
            if b == 0:
                raise ValueError("constant division by zero")
            q = _trunc_div(a, b)
            return q if oper == "/" else a - q * b
        if oper in ("<<", ">>"):
            if b < 0 or b >= 63:
                raise ValueError(f"bad constant shift amount {b}")
            return a << b if oper == "<<" else a >> b
        return {"+": a + b, "-": a - b, "*": a * b,
                "&": a & b, "|": a | b, "^": a ^ b}.get(oper)
    return None


def mentions_const(node, consts):
    """式がモジュール定数を参照しているか（自動完全展開の判定用）。"""
    if isinstance(node, Node):
        if node.op == "var" and node.value in consts:
            return True
        return any(mentions_const(a, consts) for a in node.args)
    if isinstance(node, (list, tuple)):
        return any(mentions_const(a, consts) for a in node)
    return False


def collect_tunes(fns):
    """全関数の注釈と for ループ注釈から @tune つまみを集める。

    つまみはモジュール全体で共有。同名で候補リストが食い違えばエラー。
    戻り値: {knob_name: [候補,...]}（宣言順）
    """
    knobs = {}

    def add(anns):
        for name, arg, *_ in anns or []:
            if name != "tune":
                continue
            if not isinstance(arg, dict) or not arg:
                raise ValueError("@tune needs knobs: @tune(name=[v,...])")
            for k, vals in arg.items():
                if k in knobs and knobs[k] != vals:
                    raise ValueError(
                        f"conflicting @tune candidates for {k}: "
                        f"{knobs[k]} vs {vals}")
                knobs[k] = list(vals)

    def walk(stmts):
        for s in stmts or []:
            if not isinstance(s, Node):
                continue
            if s.op == "for":
                add(s.value[1])
                walk(s.args[2])
            elif s.op == "while":
                walk(s.args[1])
            elif s.op == "if":
                walk(s.args[1])
                walk(s.args[2])
            elif s.op == "seq":
                walk(s.args[0])

    for fn in fns:
        add(fn.value[1])
        walk(fn.args[2])
    return knobs


# 使える注釈の一覧（未知の注釈はタイポとしてコンパイルエラー）。
# 配置: fn = 関数、for = forループ、if = if文、stmt = 文。
# @assume は文の前に置く前提宣言なので if の前でも使える
# （@likely/@branchless との併用も可。if の直前に評価される）。
ANNOTATIONS = {
    "hot": ("fn",), "cold": ("fn",), "pure": ("fn",),
    "inline": ("fn",), "fastmath": ("fn",),
    "simd": ("for",), "unroll": ("for", "while"), "interleave": ("for",),
    "ivdep": ("for",), "parallel": ("for",),
    "acc": ("for",), "multiple": ("for",),
    "tune": ("fn", "for"),
    "assume": ("fn", "for", "while", "if", "stmt"),
    "likely": ("if",), "unlikely": ("if",), "branchless": ("if",),
    "kernel": ("fn",), "group": ("fn",),
}
# 引数を取らない注釈 / 数値引数を取れる注釈
ANN_NO_ARG = ("hot", "cold", "pure", "inline", "fastmath", "ivdep",
              "branchless", "kernel")
ANN_NUM_ARG = ("simd", "parallel", "interleave",
               "likely", "unlikely", "acc", "multiple", "group")
# @acc は引数省略可（既定4）。@multiple は引数必須。


class Parser:
    def __init__(self, toks):
        self.toks = toks
        self.pos = 0
        # 関数名を事前に集める（前方参照可。文末の変数の次行にある
        # "(sum, carry) = ..." を関数呼び出しと誤認しないため、
        # 呼び出しは既知の関数名・組み込み名のみに限る）
        self.func_names = set()
        for i, t in enumerate(toks[:-1]):
            if t.text == "fn" and toks[i + 1].kind == "ident":
                self.func_names.add(toks[i + 1].text)
        self.consts = {}   # const NAME = 式（宣言順に評価）
        self.const_locs = {}   # const名 -> 定義位置（重複エラー用）
        # struct 名を事前に集める（定義より前の使用・相互参照可。
        # 値型の循環は生成側でエラーにする）
        self.struct_names = set()
        for i, t in enumerate(toks[:-2]):
            if t.text == "struct" and toks[i + 1].kind == "ident" \
                    and toks[i + 2].text == "{":
                self.struct_names.add(toks[i + 1].text)
        self.structs = {}      # 名前 -> [(フィールド名, Type), ...]
        self.struct_locs = {}  # struct名 -> 定義位置（重複エラー用）

    def peek(self, ahead=0):
        return self.toks[min(self.pos + ahead, len(self.toks) - 1)]

    def next(self):
        t = self.toks[self.pos]
        self.pos += 1
        return t

    def expect(self, text):
        t = self.next()
        if t.text != text:
            raise SyntaxError(
                f"{_loc(t.file, t.line)}: expected {text!r}, "
                f"got {t.text!r}")
        return t

    def error(self, msg, tok=None):
        tok = tok or self.peek()
        return SyntaxError(f"{_loc(tok.file, tok.line)}: {msg}")

    def accept(self, text):
        if self.peek().text == text:
            self.pos += 1
            return True
        return False

    def _split_gt(self):
        # bitcast<vec<u8,64>>(v) の >> はシフトではなく閉じ括弧2つ。
        # 型の閉じ位置でだけ >> を > > に割る（式中の >> は不変）。
        t = self.peek()
        if t.text == ">>":
            self.toks[self.pos] = Tok(t.kind, ">", t.line)
            self.toks.insert(self.pos + 1, Tok(t.kind, ">", t.line))

    def expect_gt(self):
        self._split_gt()
        return self.expect(">")

    def parse_annotations(self):
        anns = []
        while self.peek().text == "@":
            at = self.next()
            name_tok = self.next()
            name = name_tok.text
            if name not in ANNOTATIONS:
                raise self.error(
                    f"unknown annotation @{name} "
                    f"(known: {', '.join('@' + a for a in sorted(ANNOTATIONS))})",
                    name_tok)
            arg = None
            if name == "assume":
                # @assume(式): 複数トークンの式をそのまま読む
                self.expect("(")
                arg = self.parse_expr()
                self.expect(")")
            elif self.accept("("):
                if name == "tune":
                    arg = self.parse_tune_arg()
                elif name in ANN_NO_ARG:
                    raise self.error(
                        f"@{name} takes no argument", name_tok)
                else:
                    arg = self.next().text
                    if self.accept("="):
                        arg = self.next().text
                    self.expect(")")
                    if name == "parallel" and arg == "host":
                        pass   # @parallel(host): 呼ぶ側スレッドで実行
                    elif name in ANN_NUM_ARG and not arg.isdigit():
                        raise self.error(
                            f"@{name} argument must be a number"
                            + (" or 'host'" if name == "parallel"
                               else "")
                            + f", got {arg!r}", name_tok)
                    if name == "acc" and not 1 <= int(arg) <= 16:
                        raise self.error(
                            f"@acc argument is the accumulator count "
                            f"(1..16), got {arg!r}", name_tok)
                    if name == "multiple" and (
                            not 2 <= int(arg) <= 4096
                            or int(arg) & (int(arg) - 1)):
                        raise self.error(
                            f"@multiple argument must be a power of "
                            f"two (2..4096), got {arg!r}", name_tok)
                    if name == "group" and not 1 <= int(arg) <= 1024:
                        raise self.error(
                            "@group argument is the work-group size "
                            f"(1..1024), got {arg!r}", name_tok)
                    if name in ("likely", "unlikely") \
                            and not 51 <= int(arg) <= 99:
                        raise self.error(
                            f"@{name} argument is the percent of the "
                            f"probable side (51..99), got {arg!r}",
                            name_tok)
                    if name == "unroll" and arg != "full" \
                            and not arg.isdigit():
                        raise self.error(
                            f"@unroll argument must be a number or "
                            f"'full', got {arg!r}", name_tok)
            elif name == "tune":
                raise self.error(
                    "@tune needs knobs: @tune(name=[v,...])", name_tok)
            elif name == "multiple":
                raise self.error(
                    "@multiple needs a count: @multiple(16) declares "
                    "the trip count is a multiple of 16", name_tok)
            elif name == "group":
                raise self.error(
                    "@group needs a size: @group(256) declares "
                    "the work-group size", name_tok)
            anns.append((name, arg, at.line))
        return anns

    def check_annotation_placement(self, anns, where):
        for name, _arg, line in anns:
            if where not in ANNOTATIONS[name]:
                allowed = "/".join(ANNOTATIONS[name])
                raise SyntaxError(
                    f"line {line}: @{name} cannot be used on {where} "
                    f"(allowed: {allowed})")

    def parse_tune_arg(self):
        # @tune(block=[64,128,256], unroll=[2,4]) -> {"block": [64,128,256], ...}
        # つまみの値は当面整数のみ。候補は開発側が書いたものだけが正。
        knobs = {}
        while True:
            kname = self.next().text
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", kname):
                raise SyntaxError(f"bad @tune knob name {kname!r}")
            self.expect("=")
            self.expect("[")
            vals = []
            while True:
                sign = -1 if self.accept("-") else 1
                tok = self.next()
                if tok.kind != "num":
                    raise SyntaxError(
                        f"@tune values must be integers, got {tok.text!r}")
                vals.append(sign * int(tok.text))
                if not self.accept(","):
                    break
            self.expect("]")
            if not vals:
                raise SyntaxError(f"@tune {kname} has no candidates")
            if kname in knobs:
                raise SyntaxError(f"duplicate @tune knob {kname}")
            knobs[kname] = vals
            if not self.accept(","):
                break
        self.expect(")")
        return knobs

    def parse_const_bound(self):
        # int<lo..hi> の端: リテラル（符号可）か宣言済み const 名。
        # 型に埋め込むため、ここだけは宣言が先行している必要がある
        # （式中・array/vec/ptr の size= は順序不問でコード生成側解決）。
        sign = -1 if self.accept("-") else 1
        tok = self.next()
        if tok.kind == "num":
            return sign * int(tok.text)
        if sign == 1 and tok.text in self.consts:
            return self.consts[tok.text]
        raise SyntaxError(
            f"bad int range bound {tok.text!r} "
            "(literal or previously declared const)")

    def parse_size_expr(self, terminators):
        """サイズ式のトークン列を集める（size=MR*MC 等）。

        terminators（, や >）で止まる。括弧の入れ子は数える。
        単一の数値なら int、それ以外は式文字列（生成側で解決）。
        """
        toks = []
        depth = 0
        while True:
            t = self.peek()
            if t.kind == "eof":
                raise self.error("unterminated size expression", t)
            if depth == 0 and t.text in terminators:
                break
            if depth == 0 and t.text == ">>" and ">" in terminators \
                    and self.peek(1).text == "(":
                # bitcast<vec<u8,64>>(v): >> は閉じ括弧2つ。
                # サイズ式中のシフト（64>>2 等、次が数値/名前）は
                # ここでは割らない。
                self._split_gt()
                break
            if t.text == "(":
                depth += 1
            elif t.text == ")":
                depth -= 1
            toks.append(self.next().text)
        if not toks:
            raise self.error("empty size expression")
        if len(toks) == 1 and toks[0].isdigit():
            return int(toks[0])
        return "".join(toks)

    def parse_type(self):
        t = self.next()
        if t.text in self.struct_names:
            return Type("struct", name=t.text)
        if t.text == "int":
            self.expect("<")
            lo = self.parse_const_bound()
            self.expect("..")
            hi = self.parse_const_bound()
            self.expect_gt()
            if lo > hi:
                raise self.error(
                    f"empty int range int<{lo}..{hi}> "
                    "(lo must be <= hi; an empty premise makes "
                    "every value poison)", t)
            return Type("int", lo=lo, hi=hi)
        if t.text == "u64":
            return Type("u64")
        if t.text == "i1":
            # i1 は比較マスクの要素専用。スカラー型としては開けない
            # （array<i1,N> / ptr<i1> もここを通って同じ案内になる）。
            raise self.error(
                "i1 is not a scalar type; a comparison mask is "
                "vec<i1,N> with an explicit lane count, usable as a "
                "local variable, parameter, or return value "
                "(no scalar i1, array<i1,N>, or ptr<i1>)", t)
        if t.text in ("i8", "u8", "i16", "u16", "i32", "u32"):
            return Type(t.text)
        if t.text in ("f16", "f32", "f64"):
            attrs = []
            if self.accept("<"):
                while True:
                    attrs.append(self.next().text)
                    if not self.accept(","):
                        break
                self.expect_gt()
            return Type(t.text, attrs=attrs)
        if t.text == "vec":
            # vec<f32,16> 明示幅 / vec<f32> ネイティブ幅（--simd-bits）
            # vec<i1,16> 比較マスクの値型（明示レーン数必須。ネイティブ
            # 幅にすると 512 レーンになって比較結果と合わないため）
            self.expect("<")
            if self.peek().text == "i1":
                self.next()
                elem = Type("i1")
                if not self.accept(","):
                    raise self.error(
                        "vec<i1,N> needs an explicit lane count "
                        "(vec<i1> has no native width; write the "
                        "comparison's lane count, e.g. vec<i1,16>)", t)
                size = self.parse_size_expr((">",))
                self.expect_gt()
                return Type("vec", elem=elem, size=size)
            elem = self.parse_type()
            size = 0
            if self.accept(","):
                # vec<f32,16> 明示幅 / vec<f32,tune_vecwidth> つまみ幅 /
                # vec<f32,LANES> const幅 / vec<f32,LANES*2> 式幅
                size = self.parse_size_expr((">",))
                if size == 0:
                    # size=0 は「幅省略」の内部表現。明示の 0 を
                    # そのまま通すとネイティブ幅に化ける。
                    raise self.error(
                        "vec size must be positive, got 0 "
                        "(omit the lane count for native width, "
                        "e.g. vec<f32>)", t)
            self.expect_gt()
            return Type("vec", elem=elem, size=size)
        if t.text == "void":
            return Type("void")
        if t.text == "ptr":
            # ptr<noalias, nonnull>（要素はu8）/
            # ptr<f32, noalias, nonnull, align=64, mut>（要素型付き）
            attrs = []
            elem = None
            if self.accept("<"):
                if self.peek().text == "vec":
                    raise self.error(
                        "ptr element cannot be vec<...>; a mask "
                        "vec<i1,N> is a value, not storage "
                        "(keep it in a variable, parameter, or "
                        "return value)", t)
                if self.peek().text in ("int", "u64", "f16", "f32", "f64", "array",
                                        "i1", "i8", "u8", "i16", "u16",
                                        "i32", "u32", "ptr", "soa") \
                        or self.peek().text in self.struct_names:
                    elem = self.parse_type()
                    if self.peek().text in (">", ">>"):
                        self.expect_gt()
                        return Type("ptr", attrs=attrs, elem=elem)
                    self.expect(",")
                while True:
                    a = self.next().text
                    if self.accept("="):
                        # align=64 / size=MR*MC（式可）
                        v = self.parse_size_expr((",", ">"))
                        a = f"{a}={v}"
                    attrs.append(a)
                    if not self.accept(","):
                        break
                self.expect_gt()
            return Type("ptr", attrs=attrs, elem=elem)
        if t.text == "soa":
            # soa<Particle, 65536>: 構造体配列をフィールド別配列へ
            # 転置して格納する配置宣言。書き味は ps[i].x のまま。
            # 試作段階では static 格納専用（引数・戻り値・ローカル
            # 変数・ptr要素には置けない。生成側で案内付きエラー）。
            self.expect("<")
            elem = self.parse_type()
            if elem.kind != "struct":
                raise self.error(
                    "soa element must be a struct type "
                    f"(soa<Struct, N>), got {elem.kind}", t)
            self.expect(",")
            size = self.parse_size_expr((">",))
            self.expect_gt()
            return Type("soa", elem=elem, size=size)
        if t.text == "array":
            # array<f32,1024> / array<f32,IN>（const名、生成側で解決）
            self.expect("<")
            elem = self.parse_type()
            self.expect(",")
            size = self.parse_size_expr((">",))
            self.expect_gt()
            return Type("array", elem=elem, size=size)
        raise self.error(f"unknown type {t.text!r}", t)

    def parse_program(self):
        fns = []
        externs = []
        while self.peek().kind != "eof":
            t = self.peek()
            if t.kind == "ident" and t.text == "import":
                # import は load_program が展開済みのはず。ここに残る
                # のは文字列から直接パースした場合（基準パスが無い）。
                raise self.error(
                    "import cannot be resolved from a source string; "
                    "parse the file with load_program(path) instead", t)
            if t.text == "const":
                self.parse_const_decl()
            elif t.text == "struct":
                self.parse_struct_decl()
            elif t.text == "extern":
                externs.append(self.parse_extern())
            else:
                fns.append(self.parse_function())
        if not fns:
            raise SyntaxError("no function defined")
        return Program(fns, self.consts, externs, self.structs)

    def parse_struct_decl(self):
        # struct Point { x: i32, y: i32 }
        # 値型。フィールドはスカラー / ptr / vec / 他の struct
        # （array フィールドは当面なし。並びは書いた順のまま
        # LLVM 構造体型になる＝レイアウトは宣言通り）。
        struct_tok = self.expect("struct")
        name_tok = self.next()
        name = name_tok.text
        loc = _loc(struct_tok.file, struct_tok.line)
        if name_tok.kind != "ident" or is_builtin(name) \
                or name in ("soa", "array", "vec", "ptr"):
            raise self.error(f"bad struct name {name!r}", name_tok)
        if name in self.structs:
            raise SyntaxError(
                f"{loc}: duplicate struct {name} "
                f"(first defined at {self.struct_locs[name]})")
        if name in self.func_names:
            raise SyntaxError(
                f"{loc}: struct {name} collides with a function name")
        if name in self.consts:
            raise SyntaxError(
                f"{loc}: struct {name} collides with a const name")
        self.expect("{")
        fields = []
        seen = set()
        while self.peek().text != "}":
            fname_tok = self.next()
            fname = fname_tok.text
            if fname_tok.kind != "ident":
                raise self.error(
                    f"bad field name {fname!r} in struct {name}",
                    fname_tok)
            if fname in seen:
                raise self.error(
                    f"duplicate field {fname} in struct {name}",
                    fname_tok)
            seen.add(fname)
            self.expect(":")
            fields.append((fname, self.parse_type()))
            if not self.accept(","):
                break
        self.expect("}")
        self.accept(";")
        if not fields:
            raise SyntaxError(
                f"{loc}: struct {name} has no fields "
                "(empty structs are not supported)")
        self.structs[name] = fields
        self.struct_locs[name] = loc

    def parse_extern(self):
        # extern fn puts(s: ptr<u8>) -> i32
        # extern fn printf(fmt: ptr<u8>, ...) -> i32（可変長）
        # 本体は持たない。C ABI の境界なので型はスカラー/ptr/void
        # のみ（照合は生成側）。引数名は省略可。末尾セミコロン任意。
        ext_tok = self.expect("extern")
        self.expect("fn")
        name_tok = self.next()
        name = name_tok.text
        if name_tok.kind != "ident" or is_builtin(name):
            raise self.error(
                f"bad extern function name {name!r}", name_tok)
        if name == "main":
            raise self.error(
                "extern fn main is not allowed "
                "(define fn main() -> i32 as the entry point)",
                name_tok)
        self.expect("(")
        params = []
        variadic = False
        while self.peek().text != ")":
            if self.peek().text == "...":
                self.next()
                variadic = True
                if self.peek().text != ")":
                    raise self.error(
                        "... must be the last parameter of an "
                        "extern fn", name_tok)
                break
            if self.peek().kind == "ident" \
                    and self.peek(1).text == ":":
                pname_tok = self.next()
                pname = pname_tok.text
                self.expect(":")
            else:
                pname_tok = self.peek()
                pname = f"arg{len(params)}"
            if any(pname == p for p, _ in params):
                raise self.error(
                    f"duplicate parameter {pname!r} in extern fn "
                    f"{name}", pname_tok)
            params.append((pname, self.parse_type()))
            if not self.accept(","):
                break
        self.expect(")")
        if variadic and not params:
            raise self.error(
                "variadic extern fn needs at least one named "
                "parameter before ...", name_tok)
        self.expect("->")
        ret = self.parse_type()
        self.accept(";")
        return Node("extern", [params, ret], (name, variadic),
                    line=ext_tok.line, file=ext_tok.file)

    def parse_const_decl(self):
        # const IN = 1024 / const W = OUT * IN（先行 const のみ参照可）
        const_tok = self.expect("const")
        name = self.next().text
        loc = _loc(const_tok.file, const_tok.line)
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise SyntaxError(f"{loc}: bad const name {name!r}")
        if name.startswith("tune_"):
            raise SyntaxError(
                f"{loc}: const name {name!r} is reserved for "
                "@tune constants")
        if name in self.consts:
            raise SyntaxError(
                f"{loc}: duplicate const {name} "
                f"(first defined at {self.const_locs[name]})")
        if name in self.func_names or is_builtin(name) \
                or name in self.struct_names:
            raise SyntaxError(
                f"{loc}: const {name} collides with a function name")
        self.expect("=")
        expr = self.parse_expr()
        try:
            value = eval_const_expr(expr, self.consts)
        except ValueError as e:
            raise SyntaxError(f"const {name}: {e}") from e
        if value is None:
            raise SyntaxError(
                f"const {name} must be an integer constant expression "
                "(literals and previously declared consts only)")
        if not (-(1 << 31) <= value < (1 << 31)):
            raise SyntaxError(f"const {name}={value} does not fit i32")
        self.consts[name] = value
        self.const_locs[name] = loc

    def parse_function(self):
        anns = self.parse_annotations()
        self.check_annotation_placement(anns, "fn")
        fn_tok = self.expect("fn")
        name_tok = self.next()
        name = name_tok.text
        if is_builtin(name):
            raise self.error(
                f"function name {name!r} is reserved for a builtin",
                name_tok)
        if name in self.struct_names:
            raise self.error(
                f"function name {name!r} collides with a struct name",
                name_tok)
        self.expect("(")
        params = []
        while self.peek().text != ")":
            pname_tok = self.next()
            pname = pname_tok.text
            self.expect(":")
            if any(pname == p for p, _ in params):
                raise self.error(
                    f"duplicate parameter {pname!r} in fn {name} "
                    "(the second %name would redefine the first "
                    "in the emitted IR)", pname_tok)
            params.append((pname, self.parse_type()))
            if not self.accept(","):
                break
        self.expect(")")
        self.expect("->")
        ret = self.parse_type()
        self.expect("{")
        body = self.parse_block()
        self.expect("}")
        return Node("fn", [params, ret, body], (name, anns),
                    line=fn_tok.line, file=fn_tok.file)

    def parse_block(self):
        stmts = []
        while self.peek().text != "}":
            stmts.append(self.parse_stmt())
        return stmts

    def parse_stmt(self):
        anns = self.parse_annotations()
        start = self.peek()
        stmt = self._parse_stmt_inner(anns)
        stmt.line = anns[0][2] if anns else start.line
        stmt.file = start.file
        if anns and stmt.op == "if":
            self.check_annotation_placement(anns, "if")
            names = [a for a, _arg, _ln in anns]
            if "likely" in names and "unlikely" in names:
                raise SyntaxError(
                    f"line {anns[0][2]}: @likely and @unlikely "
                    "cannot be combined")
            if "branchless" in names and (
                    "likely" in names or "unlikely" in names):
                raise SyntaxError(
                    f"line {anns[0][2]}: @branchless removes the "
                    "branch, so @likely/@unlikely have nothing to weigh")
            # @assume は前提を複数並べられる（文の前と同じ）。
            # それ以外の if 注釈の重複はエラー。
            non_assume = [n for n in names if n != "assume"]
            if len(non_assume) != len(set(non_assume)):
                raise SyntaxError(
                    f"line {anns[0][2]}: duplicate if annotation")
            stmt.value = anns
            return stmt
        if anns and stmt.op not in ("for", "while"):
            # for / if 以外の文に付けられるのは @assume のみ。
            # @assume(cond) 文; の形で、前提を文の前に置く。
            self.check_annotation_placement(anns, "stmt")
            seq = [Node("assume", [arg], line=ln, file=stmt.file)
                   for _n, arg, ln in anns]
            seq.append(stmt)
            return Node("seq", [seq], line=stmt.line, file=stmt.file)
        if stmt.op == "for":
            self.check_annotation_placement(anns, "for")
        if stmt.op == "while":
            self.check_annotation_placement(anns, "while")
        return stmt

    def _parse_stmt_inner(self, anns):
        t = self.peek()
        if t.text == "static":
            self.next()
            name = self.next().text
            self.expect(":")
            return Node("static", [self.parse_type()], name)
        if t.text == "for":
            self.next()
            var = self.next().text
            self.expect("in")
            lo = self.parse_expr()
            if self.accept("..="):
                inclusive = True
            else:
                self.expect("..")
                inclusive = False
            hi = self.parse_expr()
            self.expect("{")
            body = self.parse_block()
            self.expect("}")
            return Node("for", [lo, hi, body], (var, anns, inclusive))
        if t.text == "while":
            self.next()
            cond = self.parse_expr()
            self.expect("{")
            body = self.parse_block()
            self.expect("}")
            return Node("while", [cond, body], anns)
        if t.text in ("break", "continue") and self.peek(1).text != "=" \
                and self.peek(1).text != ":":
            self.next()
            return Node(t.text, [])
        if t.text == "if":
            self.next()
            cond = self.parse_expr()
            self.expect("{")
            then = self.parse_block()
            self.expect("}")
            els = []
            if self.accept("else"):
                self.expect("{")
                els = self.parse_block()
                self.expect("}")
            return Node("if", [cond, then, els])
        if t.text == "return":
            self.next()
            if self.peek().text == "}":
                return Node("return", [])
            return Node("return", [self.parse_expr()])
        # 関数呼び出し文: foo(args)（戻り値は捨てる）
        if t.kind == "ident" and (t.text in self.func_names or is_builtin(t.text)) \
                and (self.peek(1).text == "("
                     or (t.text == "bitcast" and self.peek(1).text == "<")):
            return Node("expr_stmt", [self.parse_expr()])
        if t.text == "swap":
            self.next()
            self.expect("(")
            a = self.next().text
            self.expect(",")
            b = self.next().text
            self.expect(")")
            return Node("swap", [], (a, b))
        # タプル代入: (a, b) = expr / a, b = expr
        if t.text == "(" and self.peek(1).kind == "ident" and self.peek(2).text == ",":
            self.next()
            names = [self.next().text]
            while self.accept(","):
                names.append(self.next().text)
            self.expect(")")
            self.expect("=")
            return Node("tuple_assign", [self.parse_expr()], names)
        name = self.next().text
        if self.peek().text == ",":
            names = [name]
            while self.accept(","):
                names.append(self.next().text)
            self.expect("=")
            return Node("tuple_assign", [self.parse_expr()], names)
        # 型注釈付き宣言: x: u64 = 0
        if self.accept(":"):
            ty = self.parse_type()
            if ty.kind == "array" and self.peek().text != "=":
                return Node("decl", [ty, None], name)
            self.expect("=")
            return Node("decl", [ty, self.parse_expr()], name)
        # 左辺: name / name[idx] / name[i][j] / name.field /
        # name[i].field / name.inner.field
        lhs = Node("var", [], name)
        while True:
            if self.accept("["):
                idx = self.parse_expr()
                self.expect("]")
                lhs = Node("index", [lhs, idx])
            elif self.peek().text == ".":
                self.next()
                fname_tok = self.next()
                if fname_tok.kind != "ident":
                    raise self.error(
                        f"field name expected after '.', "
                        f"got {fname_tok.text!r}", fname_tok)
                lhs = Node("field", [lhs], fname_tok.text,
                           line=fname_tok.line, file=fname_tok.file)
            else:
                break
        if self.accept("="):
            rhs = self.parse_expr()
            if lhs.op == "var":
                return Node("assign", [rhs], name)
            if lhs.op == "field":
                return Node("field_assign", [lhs, rhs])
            return Node("store", [lhs, rhs])
        for cop in ("+=", "-=", "*=", "/=", "&=", "|=", "^="):
            if self.accept(cop):
                return Node("compound", [lhs, self.parse_expr()], cop[0])
        if self.accept("++"):
            return Node("compound", [lhs, Node("num", [], 1)], "+")
        if self.accept("--"):
            return Node("compound", [lhs, Node("num", [], 1)], "-")
        raise self.error(
            f"cannot parse statement at {self.peek().text!r}")

    # 式: 優先順位はC準拠（?: < | < ^ < & < == < 比較 < シフト < 加減 < 乗除 < 単項）
    def parse_expr(self):
        cond = self.parse_lor()
        if self.accept("?"):
            a = self.parse_expr()
            self.expect(":")
            b = self.parse_expr()
            return Node("ternary", [cond, a, b])
        return cond

    def _binlevel(self, sub, ops):
        left = sub()
        while self.peek().text in ops:
            op = self.next().text
            left = Node("binop", [left, sub()], op)
        return left

    # 短絡評価の && / ||（C と同じく | ^ & より弱く、三項演算子より強い）。
    # スカラー条件だけ。マスク vec<i1,N> は & | ^（両辺とも評価）を使う
    def parse_lor(self):
        left = self.parse_land()
        while self.peek().text == "||":
            self.next()
            left = Node("logic", [left, self.parse_land()], "||")
        return left

    def parse_land(self):
        left = self.parse_or()
        while self.peek().text == "&&":
            self.next()
            left = Node("logic", [left, self.parse_or()], "&&")
        return left

    def parse_or(self):
        return self._binlevel(self.parse_xor, ("|",))

    def parse_xor(self):
        return self._binlevel(self.parse_and, ("^",))

    def parse_and(self):
        return self._binlevel(self.parse_eq, ("&",))

    def parse_eq(self):
        return self._binlevel(self.parse_cmp, ("==", "!="))

    def parse_cmp(self):
        return self._binlevel(self.parse_shift, ("<", ">", "<=", ">="))

    def parse_shift(self):
        return self._binlevel(self.parse_add, ("<<", ">>"))

    def parse_add(self):
        return self._binlevel(self.parse_mul, ("+", "-"))

    def parse_mul(self):
        return self._binlevel(self.parse_unary, ("*", "/", "%"))

    def parse_unary(self):
        t = self.peek()
        if t.text in ("~", "-", "!"):
            self.next()
            return Node("unary", [self.parse_unary()], t.text)
        return self.parse_atom()

    def _string_literal_bytes(self, tok):
        """式中の文字列リテラルをバイト列にする（終端0は生成側）。

        エスケープ: \\n \\t \\r \\0 \\\\ \\" \\' \\xHH。
        それ以外は UTF-8 のまま。未知のエスケープは行番号付き
        エラー（黙って別のバイトにしない）。
        """
        body = tok.text[1:-1]
        out = bytearray()
        i = 0
        escapes = {"n": 10, "t": 9, "r": 13, "0": 0,
                   "\\": 92, '"': 34, "'": 39}
        while i < len(body):
            c = body[i]
            if c != "\\":
                out.extend(c.encode("utf-8"))
                i += 1
                continue
            nxt = body[i + 1] if i + 1 < len(body) else ""
            if nxt in escapes:
                out.append(escapes[nxt])
                i += 2
            elif nxt == "x" and i + 3 < len(body) + 1 \
                    and all(ch in "0123456789abcdefABCDEF"
                            for ch in body[i + 2:i + 4]) \
                    and len(body[i + 2:i + 4]) == 2:
                out.append(int(body[i + 2:i + 4], 16))
                i += 4
            else:
                raise self.error(
                    f"bad escape \\{nxt} in string literal "
                    "(\\n \\t \\r \\0 \\\\ \\\" \\' \\xHH)", tok)
        return bytes(out)

    def parse_atom(self):
        t = self.next()
        if t.kind == "string":
            # 終端0付き読み取り専用 u8 配列への ptr<u8>。
            # import パスの文字列とは別物（あちらは展開時に消費）。
            node = Node("str", [], self._string_literal_bytes(t),
                        line=t.line, file=t.file)
        elif t.kind == "ident" and t.text == "bitcast":
            # bitcast<vec<u8,64>>(v): 同ビット幅の読み替え。
            # 対象型は明示必須（推論しない）。幅の照合は生成側
            # （vec幅が const/tune/simd-bits で決まるため）。
            if self.peek().text != "<":
                raise self.error(
                    "bitcast needs an explicit target type: "
                    "bitcast<vec<u8,64>>(v)", t)
            self.next()
            ty = self.parse_type()
            self.expect_gt()
            self.expect("(")
            arg = self.parse_expr()
            self.expect(")")
            node = Node("bitcast", [arg], ty, line=t.line)
        elif t.kind == "num":
            return Node("num", [], int(t.text))
        elif t.kind == "fnum":
            return Node("fnum", [], float(t.text.rstrip("f")))
        elif t.text == "(":
            e = self.parse_expr()
            self.expect(")")
            node = e
        elif t.kind == "ident" and t.text in self.struct_names \
                and self.peek().text == "{":
            # 構造体リテラル: Point{1, 2} / Point{x: 1, y: 2} /
            # Point{}（全フィールド0）。名前付きと位置指定は混ぜない。
            self.next()
            args = []
            names = []
            if self.peek().text != "}":
                while True:
                    if self.peek().kind == "ident" \
                            and self.peek(1).text == ":":
                        names.append(self.next().text)
                        self.next()
                    else:
                        names.append(None)
                    args.append(self.parse_expr())
                    if not self.accept(","):
                        break
                    if self.peek().text == "}":
                        break   # 末尾カンマ可
            self.expect("}")
            if any(n is not None for n in names) \
                    and not all(n is not None for n in names):
                raise self.error(
                    f"struct literal {t.text}{{...}} cannot mix "
                    "named and positional fields", t)
            node = Node("struct_lit", args,
                        (t.text, names if names and names[0] else None),
                        line=t.line, file=t.file)
        elif t.kind == "ident" and (is_builtin(t.text) or t.text in self.func_names) \
                and self.peek().text == "(":
            self.next()
            args = []
            if self.peek().text != ")":
                args.append(self.parse_expr())
                while self.accept(","):
                    args.append(self.parse_expr())
            self.expect(")")
            node = Node("call", args, t.text, line=t.line, file=t.file)
        else:
            node = Node("var", [], t.text)
        while True:
            if self.accept("["):
                idx = self.parse_expr()
                self.expect("]")
                node = Node("index", [node, idx])
            elif self.peek().text == ".":
                self.next()
                fname_tok = self.next()
                if fname_tok.kind != "ident":
                    raise self.error(
                        f"field name expected after '.', "
                        f"got {fname_tok.text!r}", fname_tok)
                node = Node("field", [node], fname_tok.text,
                            line=fname_tok.line, file=fname_tok.file)
            else:
                break
        return node


# ---------- 型ユーティリティ ----------
def leaf_type(ty):
    while ty.kind == "array":
        ty = ty.elem
    return ty


# 整数kind: 符号付き i8/i16/i32、符号なし u8/u16/u32 と i64（u64）。
# LLVM型は符号なしも i8/i16/i32/i64。符号は拡張・比較・除算・min/max・
# シフトの選択にだけ効く。
INT_KINDS = {"i8": (8, True), "u8": (8, False), "i16": (16, True),
             "u16": (16, False), "i32": (32, True), "u32": (32, False),
             "i64": (64, False)}
LLVM_SCALAR = {"u8": "i8", "u16": "i16", "u32": "i32"}


def elem_bits(kind):
    if kind in INT_KINDS:
        return INT_KINDS[kind][0]
    return {"half": 16, "float": 32, "double": 64, "i1": 1}[kind]


def is_signed(kind):
    return kind in INT_KINDS and INT_KINDS[kind][1]


def resolve_size(size, tune_values=None, consts=None):
    """型のサイズ指定（数値 / tune_<knob> / const名 / 定数式）を解決する。

    size=MR*MC のような式も可（const と tune_<knob> と整数リテラルの
    四則・ビット演算のみ）。
    """
    if isinstance(size, str):
        if size.startswith("tune_") and size.isidentifier():
            knob = size[len("tune_"):]
            if not tune_values or knob not in tune_values:
                raise ValueError(f"size {size} needs @tune({knob}=[...])")
            return tune_values[knob]
        if consts and size in consts:
            return consts[size]
        # 定数式として評価を試みる
        env = dict(consts or {})
        for k, v in (tune_values or {}).items():
            env[f"tune_{k}"] = v
        try:
            expr = Parser(tokenize(size)).parse_expr()
            value = eval_const_expr(expr, env)
        except (SyntaxError, ValueError):
            value = None
        if value is None:
            raise ValueError(
                f"unknown const {size!r} used as a size "
                "(literal, const, tune_<knob>, or constant expression)")
        return value
    return size


def is_struct_kind(k):
    return isinstance(k, str) and k.startswith("struct:")


def struct_kind_name(k):
    return k[len("struct:"):]


def kind_of_type(ty, simd_bits=512, tune_values=None, consts=None):
    if ty.kind == "soa":
        raise ValueError(
            "soa<Struct, N> is a storage layout, not a value type; "
            "declare it as static (static ps: soa<Particle, N>) "
            "and access ps[i].field")
    if ty.kind == "struct":
        return f"struct:{ty.name}"
    if ty.kind == "vec":
        if ty.elem.kind == "struct":
            raise ValueError(
                f"vec element cannot be a struct ({ty.elem.name}); "
                "use array<Struct, N> or a struct with vec fields")
        if ty.elem.kind in ("ptr", "array", "soa", "vec", "void"):
            raise ValueError(
                f"vec element must be a numeric scalar, "
                f"got {ty.elem.kind}<...>")
        if ty.elem.kind == "i1":
            # 比較マスクの値型。レーン数は明示必須（パーサでも
            # 止めるが、内部生成の Type でも素通りさせない）。
            # 上限は置かない: 比較結果のレーン数をそのまま名前で
            # 持てることが目的で、vmask / vcompress / vexpand の
            # 64 レーン上限は各組み込み側で検査する。
            if not ty.size:
                raise ValueError(
                    "vec<i1,N> needs an explicit positive lane "
                    "count (vec<i1> has no native width)")
            n = resolve_size(ty.size, tune_values, consts)
            if n <= 0:
                raise ValueError(f"vec size must be positive, got {n}")
            return f"vec:i1:{n}"
        elem = kind_of_type(ty.elem, simd_bits, tune_values, consts)
        if isinstance(ty.size, str):   # vec<f32,tune_vecwidth> / const幅
            n = resolve_size(ty.size, tune_values, consts)
        else:
            n = ty.size or max(1, simd_bits // elem_bits(elem))
        if n <= 0:
            raise ValueError(f"vec size must be positive, got {n}")
        return f"vec:{elem}:{n}"
    if ty.kind == "ptr":
        # 要素型まで含めた kind（ptr_float 等）。汎用の "ptr" に
        # 潰すと要素型不一致が検査をすり抜ける。
        return ptr_kind_of(ty, simd_bits, tune_values, consts)
    if ty.kind == "array":
        raise ValueError(
            "array<T, N> is not a value type; declare it as static "
            "(static buf: array<T, N>, the name decays to ptr<T, "
            "mut>) or pass ptr<T, ...>")
    return {"int": "i32", "u64": "i64", "f16": "half", "f32": "float", "f64": "double",
            "void": "void"}.get(ty.kind, ty.kind if ty.kind in INT_KINDS
                                 else "ptr")


def llvm_type(ty, simd_bits=512, tune_values=None, consts=None):
    if ty.kind == "soa":
        raise ValueError(
            "soa<Struct, N> needs the struct definition to lay out "
            "field arrays; it is only supported as static storage")
    if ty.kind == "struct":
        return f"%struct.{ty.name}"
    if ty.kind == "array":
        n = resolve_size(ty.size, tune_values, consts)
        if n <= 0:
            raise ValueError(f"array size must be positive, got {n}")
        return (f"[{n} x "
                f"{llvm_type(ty.elem, simd_bits, tune_values, consts)}]")
    if ty.kind == "vec":
        return llvm_of_kind(
            kind_of_type(ty, simd_bits, tune_values, consts))
    return {"int": "i32", "u64": "i64", "f16": "half", "f32": "float", "f64": "double",
            "ptr": "ptr", "void": "void", "i1": "i1",
            **{k: LLVM_SCALAR.get(k, k) for k in INT_KINDS}}[ty.kind]


# kind: i1/i8/i32/i64/float/double/const/fconst/ptr_<elem>/pair_i64/void/
#       vec:<elem>:<n>（明示的SIMD）
def is_vec(k):
    return isinstance(k, str) and k.startswith("vec:")


def vec_parts(k):
    _, elem, n = k.split(":")
    return elem, int(n)


def is_mask_kind(k):
    """比較マスク vec<i1,N> の kind か。"""
    return is_vec(k) and vec_parts(k)[0] == "i1"


def llvm_of_kind(k):
    if is_struct_kind(k):
        return f"%struct.{struct_kind_name(k)}"
    if is_vec(k):
        elem, n = vec_parts(k)
        return f"<{n} x {LLVM_SCALAR.get(elem, elem)}>"
    if k.startswith("ptr"):
        return "ptr"
    return LLVM_SCALAR.get(k, k)


def intrinsic_suffix(k):
    if is_vec(k):
        elem, n = vec_parts(k)
        return f"v{n}" + {"half": "f16", "float": "f32", "double": "f64",
                           "i32": "i32", "u32": "i32", "i64": "i64",
                           "i16": "i16", "u16": "i16",
                           "i8": "i8", "u8": "i8"}[elem]
    return {"half": "f16", "float": "f32", "double": "f64"}.get(k, k)


def align_of(kind):
    if is_struct_kind(kind):
        # 正確な整列はフィールド次第（Codegen.align_of_kind）。
        # ここは過大申告しない安全側の 1。
        return 1
    if is_vec(kind):
        elem, n = vec_parts(kind)
        if elem == "i1":
            # <N x i1> の ABI 整列は詰めたバイト数の2の冪への
            # 切り上げ（<16 x i1> は2バイト・align 2、実測）。
            # @parallel のコンテキスト配置が LLVM レイアウトと
            # 食い違うと stride がずれるので正確に合わせる。
            return min(64, 1 << max(0, ((n + 7) // 8 - 1).bit_length()))
        return min(64, align_of(elem) * n)
    if isinstance(kind, str) and kind.startswith("ptr"):
        return 8
    return {"i1": 1, "i8": 1, "u8": 1, "i16": 2, "u16": 2, "i32": 4,
            "u32": 4, "i64": 8, "half": 2, "float": 4, "double": 8}[kind]


def is_ptr_kind(k):
    return isinstance(k, str) and k.startswith("ptr_")


def ptr_kind_of(ty, simd_bits=512, tune_values=None, consts=None):
    """ptr型の値kind: ptr_<要素kind>（ptr<ptr<u8>> は ptr_ptr_u8）。

    要素なし ptr は従来通り u8 要素として扱う。
    array / soa / void 要素は値としての置き場が無いので受けない
    （2次元 static バッファは葉要素へのフラット ptr に decay する。
    行へのポインタが要る形は ptr<ptr<...>> で書く）。
    """
    if ty.elem is None:
        return "ptr_u8"
    if ty.elem.kind in ("array", "soa", "void"):
        raise ValueError(
            f"ptr element cannot be {ty.elem.kind}<...>; "
            "use ptr<leaf element> (a 2-D static buffer decays to a "
            "flat leaf pointer) or ptr<ptr<...>>")
    if ty.elem.kind == "ptr":
        return "ptr_" + ptr_kind_of(ty.elem, simd_bits,
                                     tune_values, consts)
    return "ptr_" + kind_of_type(ty.elem, simd_bits,
                                  tune_values, consts)


def fmt_float(v, kind):
    """LLVM IRの浮動小数点リテラル。f32は単精度に丸めてから書く。"""
    if kind == "half":
        try:
            bits = struct.unpack("<H", struct.pack("<e", v))[0]
        except OverflowError:
            bits = 0x7C00 if v > 0 else 0xFC00
        return f"0xH{bits:04X}"
    if kind == "float":
        v = struct.unpack("f", struct.pack("f", v))[0]
    if v == 0.0:
        return "0.000000e+00"
    s = f"{v:.17g}"
    if "e" not in s and "." not in s:
        s += ".0"
    return s


# 値: (ssa, kind, scope)
# kind: i1/i8/i32/i64/float/double/const/fconst/ptr_<elem>/pair_i64/void
# scope: alias scope名（ポインタ値のみ意味を持つ）
class Block:
    def __init__(self, name):
        self.name = name
        self.lines = []
        self.term = None

    def emit(self, line):
        self.lines.append(line)


def _parallel_arg(anns):
    """for 注釈列から @parallel の引数を返す（無ければ False、
    引数なし @parallel は None、@parallel(N) は数字文字列、
    @parallel(host) は "host"）。"""
    for a, arg, *_ in anns:
        if a == "parallel":
            return arg
    return False


def _host_loops_in(body):
    """関数本体中の @parallel(host) ループと通常 @parallel ループを
    (host のリスト, 通常のリスト) で返す。入れ子の中も数える。"""
    hosts, plains = [], []
    def walk(x):
        if isinstance(x, Node):
            if x.op == "for":
                arg = _parallel_arg(x.value[1])
                if arg == "host":
                    hosts.append(x)
                elif arg is not False:
                    plains.append(x)
            for a in x.args:
                walk(a)
            if isinstance(x.value, (list, tuple)):
                walk(x.value)
        elif isinstance(x, (list, tuple)):
            for a in x:
                walk(a)
    walk(body)
    return hosts, plains


def _pool_add_sleep(pool, sleep_name):
    """プール IR に「眠らせる」仕掛けを足す。

    sleep_name があればその名前で export し（C から呼べる）、
    無ければ internal な @dragster.pool.sleep にする（Dragster 内
    組み込み参照用で、外には見せない）。要求フラグを立てると
    スピン中のワーカは次周で cond 待機に落ち、ジョブ実行中の
    ワーカは終わって待機に戻る時に眠る。次の @parallel（begin）が
    フラグを下ろして broadcast するので自動的に起きる。プール
    未生成・計算途中で呼んでも無害（フラグだけ立ち、次の begin が
    下ろす）。プールは .dsr ごとに別なので、眠るのはその .dsr の
    プールだけ。
    """
    def sub(old, new):
        nonlocal pool
        assert pool.count(old) == 1, old[:100]
        pool = pool.replace(old, new, 1)
    sub("@dragster.pool.sleeping = internal global i32 0, align 64\n",
        "@dragster.pool.sleeping = internal global i32 0, align 64\n"
        "; pool sleep の要求フラグ。スピン中のワーカはこれを見て\n"
        "; すぐ cond 待機に落ちる。次の begin が公開時に下ろす。\n"
        "@dragster.pool.sleep.requested = internal global i32 0, "
        "align 64\n")
    sub("  store atomic i32 0, ptr @dragster.pool.sleeping release, "
        "align 4\n  store i32 0, ptr @dragster.pool.threads, align 4",
        "  store atomic i32 0, ptr @dragster.pool.sleeping release, "
        "align 4\n"
        "  store atomic i32 0, ptr @dragster.pool.sleep.requested "
        "release, align 4\n"
        "  store i32 0, ptr @dragster.pool.threads, align 4")
    sub("  br i1 %changed, label %maybe.work, label %spin.check\n"
        "spin.check:\n  %spin.now",
        "  br i1 %changed, label %maybe.work, label %spin.check\n"
        "spin.check:\n"
        "  %sleep.req = load atomic i32, "
        "ptr @dragster.pool.sleep.requested acquire, align 4\n"
        "  %sleep.asked = icmp ne i32 %sleep.req, 0\n"
        "  br i1 %sleep.asked, label %sleep.lock, label %spin.time\n"
        "spin.time:\n  %spin.now")
    sub("  %sleep.seen = phi i64 [ %seen, %spin.check ], "
        "[ %work.gen, %skip ]",
        "  %sleep.seen = phi i64 [ %seen, %spin.check ], "
        "[ %seen, %spin.time ], [ %work.gen, %skip ]")
    sub("publish.go:\n  store ptr %fn, ptr @dragster.pool.job.fn, "
        "align 8",
        "publish.go:\n"
        "  store atomic i32 0, ptr @dragster.pool.sleep.requested "
        "release, align 4\n"
        "  store ptr %fn, ptr @dragster.pool.job.fn, align 8")
    if sleep_name:
        define = (f"define dso_local void @{sleep_name}() "
                  "local_unnamed_addr nounwind {")
    else:
        define = ("define internal void @dragster.pool.sleep() "
                  "local_unnamed_addr nounwind {")
    pool += (
        "\n\n; 待機中ワーカのスピンをやめて cond 待機に落とす。\n"
        + define + "\nentry:\n"
        "  store atomic i32 1, ptr @dragster.pool.sleep.requested "
        "release, align 4\n  ret void\n}")
    return pool


class Codegen:
    def __init__(self, fns, simd_bits=512, check=False,
                 target_cpu=None, target_features=None,
                 prefer_vector_width=None, tune_values=None,
                 llvm_version=None, target_triple=None,
                 export_pool_sleep=None):
        # --export-pool-sleep[=名前]: プールを眠らせる関数を C から
        # 呼べる名前で出す。None（既定）では何も出さず、既存の
        # @parallel プログラムの IR は従来と完全に同じ。Dragster 内
        # 組み込み dragster_pool_sleep() の参照だけなら internal で
        # 出し、外には見せない。
        if export_pool_sleep is not None and not re.fullmatch(
                r"[A-Za-z_][A-Za-z0-9_]*", export_pool_sleep):
            raise ValueError(
                f"bad --export-pool-sleep name {export_pool_sleep!r} "
                "(want a C identifier)")
        self.export_pool_sleep = export_pool_sleep
        self.pool_sleep_used = False   # 組み込み参照があったか
        self.has_parallel_loop = False  # 通常 @parallel があったか
        self.fns = fns
        self.simd_bits = simd_bits
        self.check = check
        # 対象LLVM版（既定None＝手元の clang --version から判定）。
        # 版で書き方が変わる属性だけを切り替える（captures / range）。
        self.llvm_version = validate_llvm_version(
            detect_llvm_version() if llvm_version is None
            else llvm_version)
        # target triple（既定None＝手元の clang の実効 triple を判定。
        # clang が無ければ書かない。"" は書かない明示指定）。
        # Linux 固定にはしない（Windows で警告・誤った datalayout に
        # なるため）。datalayout は書かず clang に決めさせる。
        self.target_triple = validate_target_triple(
            detect_target_triple() or "" if target_triple is None
            else target_triple)
        # 対象CPUの明示（既定None＝属性を付けない現状維持）。
        # フラグ無しで黙ってSSEに落ちる事故を防ぐための明示用。
        for label, val, pat in (
                ("target-cpu", target_cpu, r"[A-Za-z0-9_.\-]+"),
                ("target-features", target_features,
                 r"[+\-][A-Za-z0-9_.\-]+(,[+\-][A-Za-z0-9_.\-]+)*")):
            if val is not None and not re.fullmatch(pat, val):
                raise ValueError(f"bad --{label} value {val!r}")
        if prefer_vector_width is not None and (
                not isinstance(prefer_vector_width, int)
                or prefer_vector_width <= 0
                or prefer_vector_width % 32 != 0):
            raise ValueError(
                f"bad --prefer-vector-width {prefer_vector_width!r}")
        self.target_cpu = target_cpu
        self.gpu_kind = ("amdgpu" if self.target_triple.startswith("amdgcn-")
                         else "nvptx" if self.target_triple.startswith("nvptx")
                         else None)
        self.nvvm_annotations = []
        self.target_features = target_features
        self.prefer_vector_width = prefer_vector_width
        # @tune つまみ: 宣言を集め、選択値を解決する（未指定は候補の先頭）。
        # 候補リストに無い値・未宣言のつまみはエラー。
        self.tune_knobs = collect_tunes(fns)
        self.tune_values = {}
        for k, vals in self.tune_knobs.items():
            self.tune_values[k] = vals[0]
        for k, v in (tune_values or {}).items():
            if k not in self.tune_knobs:
                raise ValueError(f"unknown @tune knob {k!r} "
                                 f"(declared: {sorted(self.tune_knobs)})")
            if v not in self.tune_knobs[k]:
                raise ValueError(
                    f"@tune {k}={v} is not in candidates "
                    f"{self.tune_knobs[k]}")
            self.tune_values[k] = v
        # モジュール定数（const NAME = 式）。Program が運んでくる。
        self.consts = dict(getattr(fns, "consts", {}) or {})
        # struct 定義（Program が運んでくる）。値型として LLVM の
        # 名前付き構造体型に落ちる。検証はここで済ませる:
        # 未定義参照・array フィールド・値型の循環はエラー
        # （ptr 経由の自己参照は可。大きさが決まるため）。
        self.structs = dict(getattr(fns, "structs", {}) or {})
        for sname, fields in self.structs.items():
            for fname, fty in fields:
                self._validate_struct_field(sname, fname, fty)
        for sname in self.structs:
            self._check_struct_cycle(sname, [])
        self.check_counter = 0
        self.warnings = set()   # ビルド機前提などの注意（mainがstderrへ）
        self.var_types = {}      # name -> Type（--check の範囲検査用）
        self.declares = set()    # 使ったintrinsicのdeclare行
        # 関数シグネチャ登録（前方参照・再帰のため先に全部集める）
        self.signatures = {}
        fn_locs = {}
        for fn in fns:
            params, ret, _ = fn.args
            name, anns = fn.value
            if name in self.signatures:
                raise ValueError(
                    f"{_loc(getattr(fn, 'file', ''), fn.line)}: "
                    f"duplicate function {name} "
                    f"(first defined at {fn_locs[name]})")
            fn_locs[name] = _loc(getattr(fn, "file", ""), fn.line)
            self._validate_kernel(fn, name, anns, ret)
            self._prepare_host_parallel(fn, name, anns)
            self.signatures[name] = (params, ret, anns, False)
            if name == "main":
                self._validate_main(fn, params, ret)
        # extern fn 宣言（C関数の境界。本体なしで declare になる）
        self.externs = list(getattr(fns, "externs", []) or [])
        self.extern_names = set()
        for ext in self.externs:
            params, ret = ext.args
            name, variadic = ext.value
            if name in self.signatures:
                raise ValueError(
                    f"{_loc(getattr(ext, 'file', ''), ext.line)}: "
                    f"duplicate function {name} "
                    f"(first defined at {fn_locs[name]})")
            fn_locs[name] = _loc(getattr(ext, "file", ""), ext.line)
            self._validate_extern_type(ret, name, "return", ext,
                                       allow_void=True)
            for pname, pty in params:
                self._validate_extern_type(
                    pty, name, f"parameter {pname}", ext)
            self.signatures[name] = (params, ret, [], variadic)
            self.extern_names.add(name)
        # 文字列リテラルの静的定数（バイト列 -> シンボル。同内容は共有）
        self.string_globals = {}
        # @parallel 本体から（推移的に）呼ばれる関数の static は
        # thread_local にする（ワーカ間で共有して競合しないため）。
        # 並列と無関係な関数の static は従来通り共有グローバル
        # （TLSアクセスのコストを本番ホットパスに持ち込まない）。
        self.thread_local_fns = self._parallel_reachable_fns(fns)
        # willreturn / nounwind を付けてよい関数（嘘の属性を付けない）
        self.no_progress = set()
        self.may_not_return, self.may_unwind = self._fn_effects(fns)
        # モジュール全体で共有
        self.globals = []
        # 名前付き構造体型の定義（静的バッファ等のグローバルより
        # 先に置く。フィールドの並びは宣言通り＝レイアウト固定）
        for sname, fields in self.structs.items():
            inner = ", ".join(
                self.llvm_type_of(fty) for _fn, fty in fields)
            self.globals.append(f"%struct.{sname} = type {{ {inner} }}")
        self.metadata = []       # (id, text)
        self.meta_ids = {}
        self.range_by_scope = {} # scope -> (lo, hi) 値域（!range用）
        # 関数ごとにリセット
        self.fn = None
        self.fn_name = None
        self.blocks = []
        self.cur = None
        self.counter = 0
        self.env = {}            # name -> (ssa, kind, scope)
        self.statics = {}        # name -> Type
        self.static_symbols = {} # name -> グローバルシンボル名
        self.scope_names = []
        self.ret_kind = None
        self.fast_math = False
        # ptr の形前提: SSA -> (size, padded)（要素数）。--check の
        # 境界検査と呼び出し側の形照合に使う。派生ポインタは
        # 定数オフセットのときだけ残量で引き継ぐ。
        self.ptr_extents = {}
        # alias scope -> ptr属性名の集合（readonly/writeonly の
        # アクセス整合検査用。派生ポインタは scope を引き継ぐ）
        self.ptr_scope_attrs = {}
        # 合流 scope（merged:...）-> 元 scope の集合。三項演算子や
        # if 合流でどちらかの ptr になりうる値は、元 scope の
        # どちらとも alias しうるので noalias に含めない。
        self.scope_parents = {}
        # 自動完全展開の入れ子積（コード膨張の上限判定用）
        self._unroll_factor = 1
        # @parallel: アウトライン待ちのワーカジョブとプール使用フラグ
        self.pending_parallel = []
        self.parallel_counter = 0
        self.used_parallel = False
        self.in_parallel_worker = False
        self.in_host_parallel = False
        # @branchless の辺を評価中か（--check で、選ばれない側の
        # 危険演算も「反対側が安全でない」として止めるため）
        self.branchless_depth = 0
        self.in_kernel = False
        self.kernel_group_size = None
        self.local_arrays = {}  # name -> (Type, alloca_ssa)

    def _prepare_host_parallel(self, fn, name, anns):
        """@parallel(host) を持つ関数の検証と part/parts 引数の追加。

        host 形式はスレッドを作らず、呼ぶ側が part 番目の担当範囲だけを
        計算する。担当分けは関数の最後に自動で足す part: i32,
        parts: i32 で決まるので、署名（C 境界・Dragster 内呼び出し
        両方）にその2引数が現れる。ループの外のメモリ書き込み・
        関数呼び出しは part ごとに繰り返されてしまうのでエラー。
        ローカル変数への代入（準備計算）は各 part で再計算される
        だけなので許す。"""
        params, ret, body = fn.args
        hosts, plains = _host_loops_in(body)
        if not hosts:
            return
        loc = _loc(getattr(fn, "file", ""), fn.line)
        if len(hosts) > 1:
            h = hosts[1]
            raise ValueError(
                f"{_loc(getattr(h, 'file', ''), h.line)}: only one "
                f"@parallel(host) loop per function ({name} has "
                f"{len(hosts)}); split the function or merge the loops")
        if plains:
            h = plains[0]
            raise ValueError(
                f"{_loc(getattr(h, 'file', ''), h.line)}: @parallel "
                f"and @parallel(host) cannot be combined in one "
                f"function ({name}); the host form changes the "
                "signature (part/parts) and runs on the caller's "
                "thread, the plain form uses the thread pool")
        if any(a == "kernel" for a, *_ in anns):
            raise ValueError(
                f"{loc}: @parallel(host) cannot be used in a "
                f"@kernel function ({name})")
        if name == "main":
            raise ValueError(
                f"{loc}: @parallel(host) cannot be used in main "
                "(part/parts would change the entry signature); "
                "put the loop in a separate function")
        pnames = [pn for pn, _ in params]
        # 同じ Program への Codegen 再実行（@tune 候補生成等）で
        # part/parts を二重に足さない。利用者が自分で part/parts を
        # 宣言していた場合は下の衝突エラーになる（末尾2つが
        # part/parts の形は、追加済みの場合だけ許す）。
        already = pnames[-2:] == ["part", "parts"] and \
            getattr(fn, "_host_params_added", False)
        if not already:
            for pn in ("part", "parts"):
                if pn in pnames:
                    raise ValueError(
                        f"{loc}: parameter {pn} of {name} collides "
                        "with the part/parts parameters that "
                        "@parallel(host) appends; rename it")
            params.append(("part", Type("i32")))
            params.append(("parts", Type("i32")))
            fn._host_params_added = True
        self._validate_host_body(name, body, hosts[0])

    def _validate_host_body(self, name, body, host):
        """host ループの外の書き込みと、本体直下の break/return、
        ループ入れ子の中の host を弾く。"""
        def err(node, msg):
            raise ValueError(
                f"{_loc(getattr(node, 'file', ''), node.line)}: {msg}")
        def has_call(x):
            if isinstance(x, Node):
                if x.op == "call" and x.value not in (
                        "prefetch", "prefetch_range", "dragster_pool_sleep"):
                    return x
                for a in x.args:
                    r = has_call(a)
                    if r is not None:
                        return r
                if isinstance(x.value, (list, tuple)):
                    return has_call(x.value)
            elif isinstance(x, (list, tuple)):
                for a in x:
                    r = has_call(a)
                    if r is not None:
                        return r
            return None
        def check_expr_calls(node):
            c = has_call(node)
            if c is not None:
                err(c, f"call to {c.value}() outside the "
                       f"@parallel(host) loop in {name} would run "
                       "once per part; move it inside the loop or "
                       "to the caller")
        def walk_outside(stmts, in_loop):
            for s in stmts:
                if s is host:
                    if in_loop:
                        err(s, "@parallel(host) loop cannot be "
                               "nested inside another loop "
                               f"({name}); it would run its chunk "
                               "once per outer iteration")
                    continue
                if s.op == "store":
                    err(s, f"write outside the @parallel(host) loop "
                           f"in {name} would run once per part; "
                           "move it inside the loop or to the caller")
                if s.op in ("compound", "field_assign"):
                    lhs = s.args[0]
                    if lhs.op != "var":
                        err(s, f"write outside the @parallel(host) "
                               f"loop in {name} would run once per "
                               "part; move it inside the loop or "
                               "to the caller")
                check_expr_calls(s)
                if s.op == "for":
                    walk_outside(s.args[2], True)
                elif s.op == "while":
                    walk_outside(s.args[1], True)
                elif s.op == "if":
                    walk_outside(s.args[1], in_loop)
                    walk_outside(s.args[2], in_loop)
                elif s.op == "seq":
                    walk_outside(s.args[0], in_loop)
        walk_outside(body, False)
        # 本体直下の break/return は @parallel と同じく不可
        # （担当範囲の途中で抜けると part 間の分担が崩れる。
        # continue と入れ子ループの break は可）。
        def walk_inside(stmts, depth):
            for s in stmts:
                if s.op == "return":
                    err(s, "return inside @parallel(host) loop is "
                           "not supported")
                if s.op == "break" and depth == 0:
                    err(s, "break in a @parallel(host) loop: each "
                           "part owns a fixed range, so there is "
                           "no single point to stop; use continue "
                           "to skip an iteration")
                if s.op == "for":
                    if _parallel_arg(s.value[1]) is not False:
                        err(s, "nested @parallel inside "
                               "@parallel(host) is not supported")
                    walk_inside(s.args[2], depth + 1)
                elif s.op == "while":
                    walk_inside(s.args[1], depth + 1)
                elif s.op == "if":
                    walk_inside(s.args[1], depth)
                    walk_inside(s.args[2], depth)
                elif s.op == "seq":
                    walk_inside(s.args[0], depth)
        walk_inside(host.args[2], 0)

    def _validate_kernel(self, fn, name, anns, ret):
        kernels = [a for a in anns if a[0] == "kernel"]
        groups = [a for a in anns if a[0] == "group"]
        loc = _loc(getattr(fn, "file", ""), fn.line)
        if len(kernels) > 1:
            raise ValueError(f"{loc}: duplicate @kernel on {name}")
        if len(groups) > 1:
            raise ValueError(f"{loc}: duplicate @group on {name}")
        if groups and not kernels:
            raise ValueError(
                f"{_loc(getattr(fn, 'file', ''), groups[0][2])}: "
                f"@group on {name} needs @kernel")
        if not kernels:
            return
        if self.check:
            raise ValueError(
                f"{_loc(getattr(fn, 'file', ''), kernels[0][2])}: "
                "@kernel cannot be used with --check")
        if self.gpu_kind is None:
            raise ValueError(
                f"{_loc(getattr(fn, 'file', ''), kernels[0][2])}: "
                f"@kernel {name} needs a GPU target triple "
                "(amdgcn-amd-amdhsa or nvptx64-nvidia-cuda), "
                f"got {self.target_triple or '(none)'}")
        if ret.kind != "void":
            raise ValueError(
                f"{loc}: @kernel {name} must return void, "
                f"got {ret.kind}")

    def _validate_main(self, fn, params, ret):
        """fn main は入口。その名前のまま外に出すので形を固定する。

        fn main() -> i32 / fn main(argc: i32, argv: ptr<ptr<u8>>)
        -> i32 の2形のみ（argv の要素は ptr / ptr<u8> でも可）。
        """
        loc = _loc(getattr(fn, "file", ""), fn.line)
        ok_ret = ret.kind == "i32"
        ok_params = len(params) == 0 or (
            len(params) == 2
            and params[0][1].kind == "i32"
            and params[1][1].kind == "ptr"
            and params[1][1].elem is not None
            and params[1][1].elem.kind == "ptr"
            and (params[1][1].elem.elem is None
                 or params[1][1].elem.elem.kind == "u8"))
        if not (ok_ret and ok_params):
            raise ValueError(
                f"{loc}: fn main must be "
                "fn main() -> i32 or "
                "fn main(argc: i32, argv: ptr<ptr<u8>>) -> i32")

    def _validate_extern_type(self, ty, fname, what, ext,
                              allow_void=False):
        """extern の境界型はスカラー / ptr / void（戻り値のみ）。

        範囲型 int<lo..hi>・f32<fast>・vec・array は C ABI の
        境界では受けない（前提は Dragster 側の関数で宣言する）。
        ptr の前提属性は通常通り検証する（タイポ検出）。
        """
        loc = _loc(getattr(ext, "file", ""), ext.line)
        if ty.kind == "void" and allow_void:
            return
        if ty.kind == "ptr":
            self.ptr_premise(ty)
            if ty.elem is not None:
                self._validate_extern_type(
                    ty.elem, fname, what, ext)
            return
        if ty.kind in ("u64", "i8", "u8", "i16", "u16", "i32",
                       "u32"):
            return
        if ty.kind in ("f32", "f64") and not ty.attrs:
            return
        raise ValueError(
            f"{loc}: extern fn {fname} {what} type must be a "
            "scalar, ptr, or void (no int<lo..hi>, f32<fast>, "
            f"vec, or array at the C boundary), got {ty.kind}")

    def nocapture_attr(self):
        """ポインタ引数の非捕捉属性（版で書き方が変わる）。

        captures(none) は LLVM 21 以降のみ。20以下では旧名
        nocapture を出す（21以降は nocapture を読むときに
        captures(none) へ自動で読み替えるので、旧名でも通るが、
        対象版に合わせた書き方を出す）。
        """
        if self.llvm_version >= CAPTURES_MIN_LLVM_VERSION:
            return "captures(none)"
        return "nocapture"

    def range_attr(self, lo, hi):
        """int<lo..hi> の range 属性（先頭空白付き、無ければ空）。

        range(i32 lo, hi+1) 属性は LLVM 19 以降のみ。18では
        属性を出さず、範囲前提は llvm.assume で渡す
        （引数は入口、戻り値は呼び出し直後）。
        """
        if self.llvm_version >= RANGE_ATTR_MIN_LLVM_VERSION:
            return f" range(i32 {lo}, {hi + 1})"
        return ""

    def target_attrs(self):
        """関数属性としての target-cpu 等（未指定なら空リスト）。"""
        attrs = []
        if self.target_cpu:
            attrs.append(f'"target-cpu"="{self.target_cpu}"')
        if self.target_features:
            attrs.append(f'"target-features"="{self.target_features}"')
        if self.prefer_vector_width:
            attrs.append(
                f'"prefer-vector-width"="{self.prefer_vector_width}"')
        return attrs

    def inject_tunes(self):
        # tune_<name> を i32 定数として環境に入れる（定数焼き込み。
        # 実行時の分岐・読み出しは残らない）
        for k, v in self.tune_values.items():
            self.env[f"tune_{k}"] = (str(v), "const", None)

    def inject_consts(self):
        # const NAME も同じく焼き込み定数として環境に入れる
        for k, v in self.consts.items():
            self.env[k] = (str(v), "const", None)

    def kind_of(self, ty):
        return kind_of_type(ty, self.simd_bits, self.tune_values,
                            self.consts)

    def llvm_type_of(self, ty):
        if ty.kind == "soa":
            # { [Npad x x型], [Npad x y型], ... } フィールド別配列。
            # 各配列は64B境界まで詰める（先頭以外も64B整列を保ち、
            # ベクトル化と偽共有回避を配置側で保証する）。
            fields = self._soa_fields(ty)
            n = self.type_size(ty)
            inner = ", ".join(
                f"[{self._soa_padded(fty, n)} x "
                f"{self.llvm_type_of(fty)}]"
                for _fn, fty in fields)
            return "{ " + inner + " }"
        return llvm_type(ty, self.simd_bits, self.tune_values,
                         self.consts)

    # ----- soa<Struct, N>（配置宣言。static格納専用の試作） -----
    def _soa_fields(self, ty):
        """soa型の検証とフィールド一覧。スカラーフィールドのみ。"""
        if ty.elem is None or ty.elem.kind != "struct":
            raise ValueError("soa element must be a struct type")
        fields = self.struct_fields(ty.elem.name)
        n = self.type_size(ty)
        if n <= 0:
            raise ValueError(f"soa size must be positive, got {n}")
        for fname, fty in fields:
            if fty.kind not in ("int", "u64", "f32", "f64",
                                "i8", "u8", "i16", "u16", "i32", "u32"):
                raise ValueError(
                    f"soa<{ty.elem.name}, N> field {fname}: "
                    f"{fty.kind} fields are not supported yet "
                    "(scalar fields only; nested struct / vec / ptr "
                    "fields stay in array<Struct, N>)")
        return fields

    def _soa_padded(self, fty, n):
        """フィールド配列の要素数（64B境界まで詰めた長さ）。"""
        esz = self.size_of_type(fty)
        return ((n * esz + 63) // 64 * 64) // esz

    def _soa_static(self, node):
        """indexノードが static soa への添字なら (名前, Type, idxノード)。"""
        if node is None or node.op != "index":
            return None
        base = node.args[0]
        if base.op != "var" or base.value not in self.statics:
            return None
        ty = self.statics[base.value]
        if ty.kind != "soa":
            return None
        return base.value, ty, node.args[1]

    def _soa_field_addr(self, name, ty, idx_ssa, fname):
        """(addr, elem_kind, scope, field_type) フィールド配列の要素。"""
        fields = self._soa_fields(ty)
        for fi, (fn, fty) in enumerate(fields):
            if fn == fname:
                break
        else:
            known = ", ".join(fn for fn, _ in fields)
            raise ValueError(
                f"struct {ty.elem.name} has no field {fname!r} "
                f"(fields: {known})")
        gep = self.fresh("soa." + fname)
        self.cur.emit(
            f"  {gep} = {self.gep_kw} {self.llvm_type_of(ty)}, "
            f"ptr @{self.static_symbols[name]}, i64 0, i32 {fi}, "
            f"i32 {idx_ssa}")
        # フィールドごとに別alias scope: x配列とvx配列は重ならない
        # ことが型から分かるので、そのままnoalias宣言に落とす。
        return gep, self.kind_of(fty), f"{self.fn_name}:{name}.{fname}", fty

    def _soa_index(self, name, ty, idx_node):
        idx = self.coerce_checked(
            self.gen_expr(idx_node), "i32", idx_node, None,
            "index")[0]
        self.check_index(idx, self.type_size(ty), f"static {name}")
        return idx

    def type_size(self, ty):
        return resolve_size(ty.size, self.tune_values, self.consts)

    def _is_static_buffer(self, name):
        """static array / soa バッファ名か（代入・シャドウ禁止用）。

        バッファ名は decay ポインタ（array）か添字アクセス専用
        （soa）なので、同名のローカルで覆うと buf[i] と buf の
        指す先が食い違う。スカラー static の従来挙動は触らない。
        """
        ty = self.statics.get(name)
        return ty is not None and ty.kind in ("array", "soa")

    def _array_leaf_count(self, ty):
        """array 型の葉要素の総数（2次元なら行数×列数）。"""
        total = 1
        while ty.kind == "array":
            total *= self.type_size(ty)
            ty = ty.elem
        return total

    def _static_array_decay(self, name):
        """static array バッファ名そのものの値: 先頭要素への ptr。

        C の配列 decay と同じで、アドレスはグローバルそのもの
        （命令は増えない）。2次元バッファは行ポインタ buf[i] と
        同じく葉要素へのフラットな ptr になる。alias scope は
        直接添字 buf[i] と同じ fn:buf（同じメモリを指すので
        互いに noalias にはならない）。形前提の照合と --check の
        境界検査のため、葉要素の総数を extent として登録する
        （文字列リテラルと同じ扱い）。array でない static は None。
        """
        ty = self.statics.get(name)
        if ty is None or ty.kind != "array":
            return None
        ssa = f"@{self.static_symbols[name]}"
        self.ptr_extents[ssa] = (self._array_leaf_count(ty), 0)
        kind = ptr_kind_of(Type("ptr", elem=leaf_type(ty)),
                           self.simd_bits, self.tune_values,
                           self.consts)
        return (ssa, kind, f"{self.fn_name}:{name}")

    @staticmethod
    def _type_contains_mask(ty):
        """型のどこかに vec<i1,N> マスクが含まれるか（格納禁止判定）。"""
        if ty is None:
            return False
        if ty.kind == "vec":
            return ty.elem is not None and ty.elem.kind == "i1"
        if ty.kind in ("array", "ptr", "soa"):
            return Codegen._type_contains_mask(ty.elem)
        return False

    # ----- struct（値型。LLVM 名前付き構造体型にそのまま落ちる） -----
    def _validate_struct_field(self, sname, fname, fty):
        if fty.kind == "soa":
            raise ValueError(
                f"struct {sname} field {fname}: soa is a storage "
                "layout, not a field type; declare it as static")
        if fty.kind == "array":
            raise ValueError(
                f"struct {sname} field {fname}: array fields are "
                "not supported yet; use ptr<...> or a vec field")
        if fty.kind == "void":
            raise ValueError(
                f"struct {sname} field {fname}: void field")
        if fty.kind == "struct" and fty.name not in self.structs:
            raise ValueError(
                f"struct {sname} field {fname}: unknown struct "
                f"{fty.name}")
        if fty.kind == "ptr":
            self.ptr_premise(fty)
            # ptr<array<...>> 等の置き場の無い要素型をここで落とす
            ptr_kind_of(fty, self.simd_bits, self.tune_values,
                        self.consts)
            if fty.elem is not None and fty.elem.kind == "struct" \
                    and fty.elem.name not in self.structs:
                raise ValueError(
                    f"struct {sname} field {fname}: unknown struct "
                    f"{fty.elem.name}")
        if fty.kind == "vec" and fty.elem.kind == "struct":
            raise ValueError(
                f"struct {sname} field {fname}: vec element cannot "
                "be a struct")
        if fty.kind == "vec" and fty.elem.kind == "i1":
            raise ValueError(
                f"struct {sname} field {fname}: vec<i1,N> mask "
                "fields are not supported; keep the mask in a "
                "local variable, parameter, or return value "
                "(store vmask(m) as u64 if it must be kept)")

    def _check_struct_cycle(self, sname, stack):
        if sname in stack:
            chain = " -> ".join(stack + [sname])
            raise ValueError(
                f"struct value cycle: {chain} "
                "(a struct cannot contain itself by value; "
                "use ptr<...> for recursion)")
        for _fname, fty in self.structs.get(sname, []):
            if fty.kind == "struct":
                self._check_struct_cycle(fty.name, stack + [sname])

    def struct_fields(self, sname):
        fields = self.structs.get(sname)
        if fields is None:
            raise ValueError(f"unknown struct {sname}")
        return fields

    def struct_field(self, sname, fname):
        """(index, Type) を返す。無ければ分かるエラー。"""
        fields = self.struct_fields(sname)
        for i, (fn, fty) in enumerate(fields):
            if fn == fname:
                return i, fty
        known = ", ".join(fn for fn, _ in fields)
        raise ValueError(
            f"struct {sname} has no field {fname!r} "
            f"(fields: {known})")

    def align_of_kind(self, kind):
        """kind の正確な整列（struct はフィールド最大）。"""
        if is_struct_kind(kind):
            return max(
                (self.align_of_type(fty)
                 for _fn, fty in self.struct_fields(
                     struct_kind_name(kind))),
                default=1)
        return align_of(kind)

    def align_of_type(self, ty):
        if ty.kind == "soa":
            return 64
        if ty.kind == "struct":
            return self.align_of_kind(f"struct:{ty.name}")
        if ty.kind == "array":
            return self.align_of_type(ty.elem)
        return align_of(self.kind_of(ty))

    def size_of_kind(self, kind):
        """kind のバイトサイズ（レイアウトは宣言順・自然整列）。"""
        if is_struct_kind(kind):
            offset = 0
            for _fn, fty in self.struct_fields(struct_kind_name(kind)):
                a = self.align_of_type(fty)
                offset = (offset + a - 1) // a * a
                offset += self.size_of_type(fty)
            a = self.align_of_kind(kind)
            return (offset + a - 1) // a * a
        if is_vec(kind):
            elem, n = vec_parts(kind)
            if elem == "i1":
                # <N x i1> の alloc size（詰めたバイト数の2の冪
                # 切り上げ。<24 x i1> は3でなく4、実測）
                return 1 << max(0, ((n + 7) // 8 - 1).bit_length())
            return align_of(elem) * n
        if kind.startswith("ptr"):
            return 8
        return align_of(kind)

    def size_of_type(self, ty):
        if ty.kind == "soa":
            n = self.type_size(ty)
            return sum(self._soa_padded(fty, n)
                       * self.size_of_type(fty)
                       for _fn, fty in self._soa_fields(ty))
        if ty.kind == "array":
            return self.size_of_type(ty.elem) * self.type_size(ty)
        if ty.kind == "struct":
            return self.size_of_kind(f"struct:{ty.name}")
        return self.size_of_kind(self.kind_of(ty))

    def declare(self, line):
        self.declares.add(line)

    def fresh(self, hint="v"):
        self.counter += 1
        return f"%{hint}{self.counter}"

    def new_block(self, name):
        b = Block(f"{name}{len(self.blocks)}")
        self.blocks.append(b)
        return b

    def meta(self, text):
        if text not in self.meta_ids:
            mid = len(self.metadata)
            self.meta_ids[text] = mid
            self.metadata.append((mid, text))
        return self.meta_ids[text]

    # alias scope: アクセス元ごとにスコープを分け、他スコープと重ならないと宣言
    # 形式: domain/scopeはdistinctな自己参照ノード、alias.scope/noaliasはそのリスト
    def _distinct_meta(self, key, make_text):
        if not hasattr(self, "_distinct_cache"):
            self._distinct_cache = {}
        if key in self._distinct_cache:
            return self._distinct_cache[key]
        mid = self.meta(f"__distinct_{key}__")
        text = make_text(mid)
        self.metadata = [(i, text if i == mid else t) for i, t in self.metadata]
        self.meta_ids = {t: i for i, t in self.metadata}
        self._distinct_cache[key] = mid
        return mid

    def alias_meta(self, self_name):
        if self.check:
            empty = self.meta("!{}")
            return empty, empty
        domain = self._distinct_meta(
            "domain", lambda mid: f'distinct !{{!{mid}, !"DragsterDomain"}}')

        def scope(n):
            return self._distinct_meta(
                f"scope_{n}",
                lambda mid, n=n: f'distinct !{{!{mid}, !{domain}, !"{n}"}}')

        scope_list = self.meta(f"!{{!{scope(self_name)}}}")
        # 親子関係の scope（静的バッファ全体 fn:buf と行 fn:buf[0]、
        # soa 全体とフィールド fn:ps.x 等）は重なりうるので
        # noalias に含めない。兄弟（buf[0] と buf[1]、ps.x と
        # ps.y）は従来通り互いに noalias。
        def related(n, seen=None):
            if not isinstance(self_name, str):
                return n == self_name
            if n == self_name or n.startswith(
                    (self_name + "[", self_name + ".")) \
                    or self_name.startswith((n + "[", n + ".")):
                return True
            # 合流 scope は元 scope のどちらかそのものになりうる
            # （三項演算子・if 合流）。元とその親子は重なりうる。
            return _related_from(self_name, n, seen or set())

        def _related_from(origin, n, seen):
            for parent in self.scope_parents.get(origin, ()):
                if parent in seen:
                    continue
                seen.add(parent)
                if n == parent or n.startswith(
                        (parent + "[", parent + ".")) \
                        or parent.startswith((n + "[", n + ".")):
                    return True
                if _related_from(parent, n, seen):
                    return True
            return False
        others = [scope(n) for n in self.scope_names
                  if not related(n)]
        noalias = self.meta("!{" + ", ".join(f"!{o}" for o in others) + "}")
        return scope_list, noalias

    def range_meta(self, lo, hi_inclusive):
        return self.meta(f"!{{i32 {lo}, i32 {hi_inclusive + 1}}}")

    # ----- 型変換 -----
    @staticmethod
    def kind_range(kind):
        if kind == "i1":
            return (0, 1)
        if kind in INT_KINDS:
            bits, signed = INT_KINDS[kind]
            if signed:
                return (-(1 << (bits - 1)), (1 << (bits - 1)) - 1)
            return (0, (1 << bits) - 1)
        return None

    def type_range(self, ty):
        """Type の値域（整数のみ）。vec は要素の値域。"""
        if ty is None:
            return None
        if ty.kind == "int":
            return (ty.lo, ty.hi)
        if ty.kind == "vec":
            return self.type_range(ty.elem)
        return self.kind_range(self.kind_of(ty))

    def expr_type(self, node):
        """式の宣言型（分かる範囲で。struct フィールドの値域用）。"""
        if not isinstance(node, Node):
            return None
        if node.op == "var":
            ty = self.var_types.get(node.value)
            if ty is not None:
                return ty
            # static array バッファ名は先頭要素への書き込み可 ptr
            # （decay。readonly 前提の格下げ判定に使う）
            sty = self.statics.get(node.value)
            if sty is not None and sty.kind == "array":
                return Type("ptr", attrs=["mut"],
                            elem=leaf_type(sty))
            return None
        if node.op == "field":
            base_ty = self.expr_type(node.args[0])
            if base_ty is not None and base_ty.kind == "struct" \
                    and base_ty.name in self.structs:
                return self.struct_field(base_ty.name, node.value)[1]
            return None
        if node.op == "index":
            soa = self._soa_static(node)
            if soa is not None:
                return soa[1].elem
            base_ty = self.expr_type(node.args[0])
            if base_ty is not None and base_ty.kind in ("ptr", "array"):
                return base_ty.elem
            return None
        if node.op == "struct_lit":
            return Type("struct", name=node.value[0])
        if node.op == "call" and node.value in self.signatures:
            return self.signatures[node.value][1]
        return None

    def infer_range(self, node):
        """式ノードの値域を静的に見積もる（分からなければ None）。

        狭い型への暗黙代入の可否判定用。宣言された範囲
        （int<lo..hi>・clamp_*・キャスト・リテラル）を信頼する。
        """
        if not isinstance(node, Node):
            return None
        op = node.op
        if op == "num":
            return (node.value, node.value)
        if op == "unary" and node.value == "-":
            r = self.infer_range(node.args[0])
            return (-r[1], -r[0]) if r else None
        if op == "var":
            if node.value in self.consts:
                v = self.consts[node.value]
                return (v, v)
            if node.value.startswith("tune_") \
                    and node.value[5:] in self.tune_values:
                v = self.tune_values[node.value[5:]]
                return (v, v)
            ty = self.var_types.get(node.value)
            if ty is not None:
                return self.type_range(ty)
            v = self.env.get(node.value)
            return self.kind_range(v[1]) if v else None
        if op == "field":
            return self.type_range(self.expr_type(node))
        if op == "index":
            base = node.args[0]
            if base.op == "var":
                if base.value in self.statics:
                    if self.statics[base.value].kind == "soa":
                        return None
                    return self.type_range(
                        leaf_type(self.statics[base.value]))
                ty = self.var_types.get(base.value)
                if ty is not None and ty.kind == "ptr" and ty.elem:
                    return self.type_range(ty.elem)
            return None
        if op == "call":
            name = node.value
            if name in ("clamp_i8", "clamp_u8", "clamp_i16"):
                return self.kind_range(name[len("clamp_"):])
            if name in ("i8", "u8", "i16", "u16", "i32", "u32"):
                return self.kind_range(name)
            if name == "u64":
                return self.kind_range("i64")
            if name in ("cttz", "ctlz", "popcnt"):
                return (0, 64)
            if name == "vcompress":
                return (0, 64)
            if name in ("min", "max") and node.args:
                rs = [self.infer_range(a) for a in node.args]
                if all(rs):
                    if name == "min":
                        return (min(r[0] for r in rs),
                                min(r[1] for r in rs))
                    return (max(r[0] for r in rs),
                            max(r[1] for r in rs))
                # 片側だけでも上限/下限が決まる場合
                if name == "min":
                    his = [r[1] for r in rs if r]
                    return (None, min(his)) if his else None
                los = [r[0] for r in rs if r]
                return (max(los), None) if los else None
            if name in self.signatures:
                return self.type_range(self.signatures[name][1])
            return None
        if op == "bitcast":
            # 読み替え後の型の全域（ビット列は任意なので狭く見ない）
            try:
                k = self.kind_of(node.value)
            except Exception:  # noqa: BLE001
                return None
            elem = vec_parts(k)[0] if is_vec(k) else k
            return self.kind_range(elem)
        if op == "ternary":
            ra = self.infer_range(node.args[1])
            rb = self.infer_range(node.args[2])
            if ra and rb and None not in ra + rb:
                return (min(ra[0], rb[0]), max(ra[1], rb[1]))
            return None
        if op == "binop":
            oper = node.value
            ra = self.infer_range(node.args[0])
            rb = self.infer_range(node.args[1])
            if oper == "&":
                for r in (ra, rb):
                    if r and r[0] == r[1] and r[0] >= 0:
                        return (0, r[0])
                return None
            if not (ra and rb) or None in ra + rb:
                return None
            if oper == "+":
                return (ra[0] + rb[0], ra[1] + rb[1])
            if oper == "-":
                return (ra[0] - rb[1], ra[1] - rb[0])
            if oper == "*":
                vals = [ra[0] * rb[0], ra[0] * rb[1],
                        ra[1] * rb[0], ra[1] * rb[1]]
                return (min(vals), max(vals))
            if oper == "%" and rb[0] == rb[1] and rb[0] > 0:
                return (0, rb[0] - 1) if ra[0] >= 0 else \
                    (-(rb[0] - 1), rb[0] - 1)
            if oper == ">>" and rb[0] == rb[1] and 0 <= rb[0] < 63:
                return (ra[0] >> rb[0], ra[1] >> rb[0])
            if oper == "<<" and rb[0] == rb[1] and 0 <= rb[0] < 63:
                return (ra[0] << rb[0], ra[1] << rb[0])
            return None
        return None

    def coerce_checked(self, val, target_kind, node=None,
                       target_ty=None, what="assignment"):
        """暗黙変換。範囲が収まらない整数の切り捨てはエラー。

        明示キャスト u8(x) は coerce を直接使うので切り捨て可。
        宣言範囲で収まる場合は許可し、--check では実行時にも確かめる。
        """
        kind = val[1]
        if is_ptr_kind(target_kind) or is_ptr_kind(kind):
            if kind == target_kind:
                return val
            if is_ptr_kind(target_kind) and is_ptr_kind(kind):
                raise self._ptr_mismatch(kind, target_kind, what)
            raise ValueError(
                f"cannot assign {self._kind_desc(kind)} to "
                f"{self._kind_desc(target_kind)} in {what} "
                "(a ptr is not a number and a number is not a "
                "ptr; there is no null literal)")
        if is_struct_kind(target_kind) or is_struct_kind(kind):
            if kind == target_kind:
                return val
            raise ValueError(
                f"cannot assign {self._kind_desc(kind)} to "
                f"{self._kind_desc(target_kind)} in {what} "
                "(structs only assign to the same struct type)")
        if is_mask_kind(target_kind) or is_mask_kind(kind):
            # マスクは同レーン数のマスクへだけ代入できる。数値 vec /
            # スカラー / リテラルからの暗黙変換（broadcast 含む）や
            # マスクから数値変数への代入は、切り捨て・ゼロ拡張を
            # 黙って挟まないようエラーにする。数値が欲しければ
            # vmask(m) か m ? 1 : 0 と書く。
            if kind == target_kind:
                return val
            raise ValueError(
                f"cannot assign {self._kind_desc(kind)} to "
                f"{self._kind_desc(target_kind)} in {what} "
                "(a vec<i1,N> mask only assigns to a mask with "
                "the same lane count; make it by comparison, "
                "e.g. v > th, and read it with vmask(m) or "
                "m ? a : b)")
        # vec: 要素同士で判定
        if is_vec(target_kind) and is_vec(kind):
            te, _ = vec_parts(target_kind)
            se, _ = vec_parts(kind)
            if te in INT_KINDS and se in INT_KINDS and te != se:
                tr = self.type_range(target_ty) or self.kind_range(te)
                sr = self.infer_range(node) or self.kind_range(se)
                kr, trk = self.kind_range(se), self.kind_range(te)
                kind_fits = trk[0] <= kr[0] and kr[1] <= trk[1]
                if not kind_fits and not (
                        sr and tr and sr[0] is not None
                        and sr[1] is not None
                        and tr[0] <= sr[0] and sr[1] <= tr[1]):
                    raise ValueError(
                        f"implicit narrowing {kind} -> {target_kind} "
                        f"in {what} may truncate; use an explicit cast "
                        f"or clamp_* (saturating)")
            return self.coerce(val, target_kind)
        if is_vec(target_kind):
            # スカラーのスプラット: 要素型に対して判定
            te, _ = vec_parts(target_kind)
            return self.coerce(
                self.coerce_checked(val, te, node, target_ty, what),
                target_kind)
        if target_kind in INT_KINDS:
            if kind in ("half", "float", "double", "fconst"):
                raise ValueError(
                    f"implicit float -> {target_kind} conversion in "
                    f"{what}; use an explicit cast i32(x) etc.")
            if kind in INT_KINDS or kind == "const" or kind == "i1":
                tr = self.type_range(target_ty) \
                    or self.kind_range(target_kind)
                sr = self.infer_range(node)
                if sr is None and kind == "const":
                    sr = (int(val[0]), int(val[0]))
                if sr is None:
                    sr = self.kind_range(kind)
                # 同幅・拡幅でビットが失われない変換は範囲型の前提
                # （int<lo..hi> への代入等）として許可し、--check の
                # 範囲検査に任せる。切り捨てが起きる場合だけ、
                # 宣言範囲で収まることを要求する。
                kr = self.kind_range(kind) if kind != "const" else sr
                trk = self.kind_range(target_kind)
                kind_fits = kr and trk and trk[0] <= kr[0] \
                    and kr[1] <= trk[1]
                fits = kind_fits or (sr and tr and sr[0] is not None
                    and sr[1] is not None
                    and tr[0] <= sr[0] and sr[1] <= tr[1])
                if not fits:
                    src_desc = (f"range {sr[0]}..{sr[1]}"
                                if sr and None not in sr else kind)
                    raise ValueError(
                        f"implicit narrowing ({src_desc}) -> "
                        f"{target_kind} (range {tr[0]}..{tr[1]}) in "
                        f"{what} may truncate; use an explicit cast "
                        f"u8(x)/i8(x) etc. (truncating) or clamp_* "
                        f"(saturating)")
                # 宣言範囲に依存して収まる場合は --check で実値も見る
                if self.check and kind == "i32" and tr \
                        and not kind_fits:
                    self.check_range(val[0], tr[0], tr[1],
                                     f"{what} value")
        return self.coerce(val, target_kind)

    def coerce(self, val, target):
        ssa, kind, scope = val
        if kind in ("pair", "pair_i64"):
            raise ValueError(
                "tuple result (addcarry / vexpand) must be received "
                "with tuple assignment: (a, b) = ...")
        if kind == target:
            return val
        if is_mask_kind(target):
            # 数値・スカラー・リテラルからマスクへの変換は作らない
            # （複合代入やループ合流で数値 vec がマスク変数へ
            # 切り捨てで戻る経路もここで止める）。マスクから数値
            # vec への昇格は式の中だけ従来通り許す（代入は
            # coerce_checked が止める）。
            raise ValueError(
                f"cannot coerce {self._kind_desc(kind)} to "
                f"{self._kind_desc(target)} "
                "(a vec<i1,N> mask is made by comparison or "
                "mask logic (& | ^ !), not by conversion or "
                "broadcast)")
        if is_ptr_kind(kind) or is_ptr_kind(target):
            if is_ptr_kind(kind) and is_ptr_kind(target):
                raise self._ptr_mismatch(kind, target, "conversion")
            raise ValueError(
                f"cannot coerce {self._kind_desc(kind)} to "
                f"{self._kind_desc(target)} "
                "(a ptr is not a number and a number is not a "
                "ptr; there is no null literal)")
        if is_struct_kind(kind) or is_struct_kind(target):
            raise ValueError(
                f"cannot coerce {self._kind_desc(kind)} to "
                f"{self._kind_desc(target)} "
                "(structs only assign to the same struct type)")
        if is_vec(target):
            elem, n = vec_parts(target)
            if is_vec(kind):
                # 同レーン数の要素変換（拡張/縮小/符号変更/fp変換）。
                # レーン数が変わる変換は maddubs 等の組み込み担当。
                e0, n0 = vec_parts(kind)
                if n0 != n:
                    raise ValueError(f"cannot coerce {kind} to {target} "
                                     "(lane count differs)")
                if elem_bits(e0) == elem_bits(elem) \
                        and (e0 in INT_KINDS) == (elem in INT_KINDS):
                    return (ssa, target, scope)   # 同幅・符号変更のみ
                ins = self._convert_ins(e0, elem)
                r = self.fresh("vcvt")
                self.cur.emit(f"  {r} = {ins} {llvm_of_kind(kind)} {ssa} "
                              f"to {llvm_of_kind(target)}")
                return (r, target, scope)
            v = self.coerce(val, elem)
            if v[1] in ("const", "fconst") or re.fullmatch(
                    r"-?[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?", v[0]):
                # 定数スプラット（LLVM定数は符号付き表記に寄せる）
                if elem in ("half", "float", "double"):
                    lit = fmt_float(float(v[0]), elem)
                elif elem in INT_KINDS and not is_signed(elem):
                    bits = elem_bits(elem)
                    lit = str(((int(v[0]) + (1 << (bits - 1)))
                               % (1 << bits)) - (1 << (bits - 1)))
                else:
                    lit = v[0]
                const = ("<" + ", ".join(
                    f"{llvm_of_kind(elem)} {lit}" for _ in range(n)) + ">")
                return (const, target, scope)
            r1 = self.fresh("splat.ins")
            self.cur.emit(f"  {r1} = insertelement {llvm_of_kind(target)} poison, "
                          f"{llvm_of_kind(elem)} {v[0]}, i32 0")
            r2 = self.fresh("splat")
            self.cur.emit(f"  {r2} = shufflevector {llvm_of_kind(target)} {r1}, "
                          f"{llvm_of_kind(target)} poison, <{n} x i32> zeroinitializer")
            return (r2, target, scope)
        if is_vec(kind):
            raise ValueError(f"cannot coerce {kind} to {target} (hsum等を使う)")
        if kind == "const":
            if target in ("half", "float", "double"):
                return (fmt_float(float(ssa), target), target, scope)
            return (ssa, target, scope)
        if kind == "fconst":
            if target in ("half", "float", "double"):
                return (fmt_float(float(ssa), target), target, scope)
            if target in INT_KINDS:
                return (str(int(float(ssa))), target, scope)
            raise ValueError(f"cannot coerce fconst to {target}")
        if kind == "i1" and target in INT_KINDS:
            r = self.fresh("ext")
            self.cur.emit(f"  {r} = zext i1 {ssa} to {llvm_of_kind(target)}")
            return (r, target, scope)
        if kind in INT_KINDS and target in INT_KINDS:
            if elem_bits(kind) == elem_bits(target):
                return (ssa, target, scope)       # 符号変更のみ
            ins = self._convert_ins(kind, target)
            r = self.fresh("cvt")
            self.cur.emit(f"  {r} = {ins} {llvm_of_kind(kind)} {ssa} "
                          f"to {llvm_of_kind(target)}")
            return (r, target, scope)
        if target in ("half", "float", "double") or kind in ("half", "float", "double"):
            if kind in ("const", "fconst"):
                return (fmt_float(float(ssa), target), target, scope)
            if kind == "i1":
                return self.coerce(self.coerce(val, "i32"), target)
            ins = self._convert_ins(kind, target)
            r = self.fresh("fcvt")
            self.cur.emit(f"  {r} = {ins} {llvm_of_kind(kind)} {ssa} "
                          f"to {llvm_of_kind(target)}")
            return (r, target, scope)
        raise ValueError(f"cannot coerce {kind} to {target}")

    @staticmethod
    def _convert_ins(src, dst):
        """要素kind src->dst の変換命令名（スカラー・vec共通）。"""
        if src in ("half", "float", "double") and dst in ("half", "float", "double"):
            rank = {"half": 0, "float": 1, "double": 2}
            return "fpext" if rank[dst] > rank[src] else "fptrunc"
        if dst in ("half", "float", "double"):
            return "sitofp" if is_signed(src) else "uitofp"
        if src in ("half", "float", "double"):
            return "fptosi" if is_signed(dst) else "fptoui"
        if elem_bits(dst) > elem_bits(src):
            return "sext" if is_signed(src) else "zext"
        return "trunc"

    @staticmethod
    def common_kind(k1, k2, promote_i8=True):
        # void / タプルは値として演算に混ぜられない。ここで止めないと
        # 複合代入（x += g()）等が elem_bits の KeyError で落ちる。
        for k in (k1, k2):
            if k == "void":
                raise ValueError(
                    "void value cannot be used in an expression "
                    "(a void call has no result to combine)")
            if k in ("pair", "pair_i64"):
                raise ValueError(
                    "tuple result (addcarry / vexpand) must be "
                    "received with tuple assignment: (a, b) = ...")
        if is_ptr_kind(k1) or is_ptr_kind(k2):
            # ptr 同士は要素型が完全一致するときだけ共通型を持つ
            # （三項演算子・比較・min/max 等がここを通る）。
            # ptr と数値の混合（null リテラル含む）は受けない。
            # null との比較は a == 0 / !a の形だけ gen_binop /
            # to_bool が特別扱いする。
            if k1 == k2:
                return k1
            if is_ptr_kind(k1) and is_ptr_kind(k2):
                raise Codegen._ptr_mismatch(k1, k2, "ptr operation")
            raise ValueError(
                f"cannot mix {Codegen._kind_desc(k1)} and "
                f"{Codegen._kind_desc(k2)} "
                "(a ptr only combines with a ptr of the same "
                "element type; compare against 0 for null, "
                "p + i / p - i for pointer arithmetic)")
        if is_struct_kind(k1) or is_struct_kind(k2):
            if k1 == k2:
                return k1
            raise ValueError(
                f"struct type mismatch: {struct_kind_name(k1) if is_struct_kind(k1) else k1} "
                f"vs {struct_kind_name(k2) if is_struct_kind(k2) else k2}")
        # promote_i8=True はスカラー小整数のC風昇格（i32へ）。
        # vec要素は昇格させない（vec<i8,64> の演算は i8 のまま回る）。
        if is_vec(k1) or is_vec(k2):
            if is_vec(k1) and is_vec(k2):
                e1, n1 = vec_parts(k1)
                e2, n2 = vec_parts(k2)
                if n1 != n2:
                    raise ValueError(f"vec width mismatch {k1} vs {k2}")
                return (f"vec:{Codegen.common_kind(e1, e2, promote_i8=False)}"
                        f":{n1}")
            vec_k, other = (k1, k2) if is_vec(k1) else (k2, k1)
            elem, n = vec_parts(vec_k)
            if other in ("const", "fconst"):
                return vec_k
            return (f"vec:{Codegen.common_kind(elem, other, promote_i8=False)}"
                    f":{n}")
        floats = ("half", "float", "double")
        if k1 == "fconst" or k2 == "fconst":
            other = k2 if k1 == "fconst" else k1
            return other if other in floats else "float"
        if k1 in floats or k2 in floats:
            if "double" in (k1, k2):
                return "double"
            return "float" if "float" in (k1, k2) else "half"
        if k1 == "const" and k2 == "const":
            return "i32"
        if k1 == "const" or k2 == "const":
            k = k2 if k1 == "const" else k1
            if promote_i8 and k in INT_KINDS and elem_bits(k) < 32:
                return "i32"
            return k
        if k1 == "i1" or k2 == "i1":
            other = k2 if k1 == "i1" else k1
            return Codegen.common_kind("i32", other, promote_i8)
        w1, w2 = elem_bits(k1), elem_bits(k2)
        if promote_i8 and w1 < 32 and w2 < 32:
            return "i32"
        if w1 != w2:
            return k1 if w1 > w2 else k2
        if k1 == k2:
            return k1
        # 同幅で符号が違う: 32bit以上は符号なし（C準拠）、
        # それ未満は符号付きの次幅（u8+i8 -> i16）
        if w1 >= 32:
            return k1 if not is_signed(k1) else k2
        return {8: "i16", 16: "i32"}[w1]

    def fm(self):
        """fast-mathフラグ（前提宣言のある関数でのみ付く）"""
        if self.check:
            return ""
        return " fast" if self.fast_math else ""

    @property
    def gep_kw(self):
        # checkモードでは inbounds 前提を付けない（境界検査を消させない）
        return "getelementptr" if self.check else "getelementptr inbounds"

    def _parallel_reachable_fns(self, fns):
        """@parallel 本体から推移的に呼ばれるユーザー関数の集合。"""
        call_graph = {}
        seeds = set()

        def calls_in(x, out):
            if isinstance(x, Node):
                if x.op == "call" and x.value in self.signatures:
                    out.add(x.value)
                for a in x.args:
                    calls_in(a, out)
                # 注釈内の式（if/for/関数の前の @assume 等）にある
                # 呼び出しも到達可能として数える
                if isinstance(x.value, (list, tuple)):
                    calls_in(x.value, out)
            elif isinstance(x, (list, tuple)):
                for a in x:
                    calls_in(a, out)

        def find_parallel(x):
            if isinstance(x, Node):
                if x.op == "for" and _parallel_arg(x.value[1]) \
                        not in (False, "host"):
                    # host 形式は呼ぶ側スレッドで動くので static は
                    # 通常通り共有（thread_local にしない）
                    calls_in(x.args[2], seeds)
                for a in x.args:
                    find_parallel(a)
            elif isinstance(x, (list, tuple)):
                for a in x:
                    find_parallel(a)

        for fn in fns:
            name = fn.value[0]
            out = set()
            calls_in(fn.args[2], out)
            call_graph[name] = out
            find_parallel(fn.args[2])
        reachable = set(seeds)
        stack = list(seeds)
        while stack:
            for callee in call_graph.get(stack.pop(), ()):
                if callee not in reachable:
                    reachable.add(callee)
                    stack.append(callee)
        return reachable

    def _fn_effects(self, fns):
        """戻らないかもしれない関数と、例外が通るかもしれない関数の集合。

        Dragster の for は範囲ループなので必ず終わる。戻らない元は
        extern 呼び出し（C 側は exit/longjmp/無限待ちがありうる）、
        @parallel（スレッド待ち）、再帰。例外が通る元は extern
        呼び出し（C++ 側が投げうる）。呼び出し先から推移的に広げる。
        """
        graph = {}
        direct_nr, direct_uw = set(), set()

        def scan(x, name):
            if isinstance(x, Node):
                if x.op == "call" and x.value in self.signatures:
                    if x.value in self.extern_names:
                        direct_nr.add(name)
                        direct_uw.add(name)
                    else:
                        graph[name].add(x.value)
                if x.op == "for" and _parallel_arg(x.value[1]) \
                        not in (False, "host"):
                    direct_nr.add(name)
                if x.op == "while":
                    # while は終わらないかもしれない（willreturn を付けない）
                    direct_nr.add(name)
                    if x.args[0].op == "num":
                        # 条件が定数の while は意図した無限ループのことが
                        # ある（C11 と同じ扱い）。副作用のない空回りを
                        # 消されないよう、その関数には mustprogress を
                        # 付けない
                        self.no_progress.add(name)
                for a in x.args:
                    scan(a, name)
                if isinstance(x.value, (list, tuple)):
                    scan(x.value, name)
            elif isinstance(x, (list, tuple)):
                for a in x:
                    scan(a, name)

        for fn in fns:
            graph[fn.value[0]] = set()
        for fn in fns:
            scan(fn.args[2], fn.value[0])

        def reach(start):
            seen, stack = set(), list(graph.get(start, ()))
            while stack:
                f = stack.pop()
                if f not in seen:
                    seen.add(f)
                    stack.extend(graph.get(f, ()))
            return seen

        nr, uw = set(), set()
        for f in graph:
            r = reach(f)
            if f in r or f in direct_nr or r & direct_nr:
                nr.add(f)   # 再帰・extern・@parallel に届く
            if f in direct_uw or r & direct_uw:
                uw.add(f)
        return nr, uw

    # ----- 前提検査モード（--check） -----
    # 本番出力には一切付けない。検査版では前提違反で
    # "dragster check failed: ..." を出して abort する。
    def gen_check(self, cond_ssa, message):
        if not self.check:
            return
        if getattr(self, "branchless_depth", 0):
            # @branchless は両辺を常に評価するので、条件で選ばれ
            # ない側の前提違反・危険演算もここで止める。
            message = f"branchless：反対側が安全でない: {message}"
        self.check_counter += 1
        symbol = f"dragster.check.msg.{self.check_counter}"
        text = f"dragster check failed: {message}\n"
        escaped = text.replace("\\", "\\\\").replace('"', '\\"') \
            .replace("\n", "\\0A")
        self.globals.append(
            f'@{symbol} = private unnamed_addr constant '
            f'[{len(text.encode()) + 1} x i8] c"{escaped}\\00"')
        fail_b = self.new_block("check.fail")
        ok_b = self.new_block("check.ok")
        self.cur.term = (f"  br i1 {cond_ssa}, label %{ok_b.name}, "
                         f"label %{fail_b.name}")
        fail_b.emit(f"  call void @dragster.check.fail(ptr @{symbol}, "
                        f"i64 {len(text.encode())})")
        fail_b.term = "  unreachable"
        self.cur = ok_b

    def check_range(self, ssa, lo, hi, what):
        """i32値 ssa が lo..hi（両端含む）にあることを検査する。"""
        if not self.check:
            return
        c1 = self.fresh("check.lo")
        self.cur.emit(f"  {c1} = icmp sge i32 {ssa}, {lo}")
        self.gen_check(c1, f"{what} below {lo}")
        c2 = self.fresh("check.hi")
        self.cur.emit(f"  {c2} = icmp sle i32 {ssa}, {hi}")
        self.gen_check(c2, f"{what} above {hi}")

    def trust_range(self, ssa, lo, hi, what):
        """宣言範囲 int<lo..hi> への代入・return の値の扱い。

        --check では実行時に検査する。本番では宣言を事実として
        llvm.assume で渡す（clamp や境界の計算を LLVM が消せるように）。
        @branchless の辺は select 後にだけ呼ぶこと（選ばれない辺に
        付けると誤りになる）。
        """
        if self.check:
            self.check_range(ssa, lo, hi, what)
            return
        if not str(ssa).startswith("%"):
            return   # 定数はLLVMが値を知っている
        self.declare("declare void @llvm.assume(i1 noundef)")
        for pred, bound, limit in (("sge", lo, -(1 << 31)),
                                   ("sle", hi, (1 << 31) - 1)):
            if bound is None or (bound <= limit if pred == "sge"
                                 else bound >= limit):
                continue
            c = self.fresh("range.fact")
            self.cur.emit(f"  {c} = icmp {pred} i32 {ssa}, {bound}")
            self.cur.emit(f"  call void @llvm.assume(i1 {c})")

    def check_index(self, idx_ssa, size, what):
        # 通常モードは境界チェックなし（前提＋--check で検査）。
        # 定数添字の範囲外も通常モードでは止めない方針。
        if not self.check:
            return
        self.check_range(idx_ssa, 0, size - 1, f"index into {what}")

    def check_align(self, ptr_ssa, align, what):
        if not self.check or align <= 1:
            return
        addr = self.fresh("check.addr")
        self.cur.emit(f"  {addr} = ptrtoint ptr {ptr_ssa} to i64")
        rem = self.fresh("check.rem")
        self.cur.emit(f"  {rem} = and i64 {addr}, {align - 1}")
        ok = self.fresh("check.aligned")
        self.cur.emit(f"  {ok} = icmp eq i64 {rem}, 0")
        self.gen_check(ok, f"{what} not {align}-byte aligned")

    def check_finite(self, val, what):
        """fast前提: NaN/Infでないこと（パラメータのみ検査）。"""
        if not self.check:
            return
        ssa, kind, _scope = val
        if kind not in ("half", "float", "double"):
            return
        suffix = {"half": "f16", "float": "f32", "double": "f64"}[kind]
        self.declare(f"declare {kind} @llvm.fabs.{suffix}({kind})")
        r = self.fresh("check.fabs")
        self.cur.emit(f"  {r} = call {kind} @llvm.fabs.{suffix}({kind} {ssa})")
        inf = {"half": "0xH7C00", "float": "0x7FF0000000000000",
               "double": "0x7FF0000000000000"}[kind]
        ok = self.fresh("check.finite")
        self.cur.emit(f"  {ok} = fcmp olt {kind} {r}, {inf}")
        self.gen_check(ok, f"{what} is NaN or Inf (fast premise)")

    def gen_assume(self, expr):
        """@assume(式): 本番は llvm.assume、--check では実行時検査。"""
        cond = self.to_bool(self.gen_expr(expr))
        if self.check:
            self.gen_check(cond[0],
                           f"@assume premise in {self.fn_name} is false")
        else:
            self.declare("declare void @llvm.assume(i1 noundef)")
            self.cur.emit(f"  call void @llvm.assume(i1 {cond[0]})")

    # ----- ptr の形前提 size=N / padded=P -----
    # size: 実長（要素数）。padded: 実長の先にある確保済みゼロ詰め物の
    # 要素数。読み取りは size+padded 未満まで、書き込みは size 未満まで
    # が前提の範囲。値はリテラルか const 名。
    PTR_ATTRS = ("noalias", "nonnull", "mut", "write", "writeonly",
                 "readonly", "fast")

    def ptr_premise(self, pty):
        """ptr型の前提を検証して (size or None, padded) を返す。

        未知の属性はタイポとしてエラーにする（従来はそのままLLVM属性に
        流れて壊れたIRになっていた）。
        """
        size = None
        padded = 0
        seen = set()
        for a in pty.attrs:
            if "=" in a:
                key, val = a.split("=", 1)
                if key in seen:
                    raise ValueError(f"duplicate ptr attribute {key}=")
                seen.add(key)
                if key == "align":
                    n = resolve_size(val, self.tune_values, self.consts) \
                        if not val.isdigit() else int(val)
                    if n < 1 or n & (n - 1):
                        raise ValueError(
                            f"align must be a power of two, got {val!r}")
                elif key in ("size", "padded"):
                    n = resolve_size(val, self.tune_values, self.consts)
                    if n < 0:
                        raise ValueError(f"ptr {key} must be >= 0, got {n}")
                    if key == "size":
                        size = n
                    else:
                        padded = n
                else:
                    raise ValueError(f"unknown ptr attribute {a!r}")
            elif a not in self.PTR_ATTRS:
                raise ValueError(f"unknown ptr attribute {a!r}")
            elif a in seen:
                raise ValueError(f"duplicate ptr attribute {a}")
            else:
                seen.add(a)
        if padded and size is None:
            raise ValueError(
                "ptr padded=P needs size=N (padding is beyond the "
                "logical length)")
        if "readonly" in seen and seen & {"mut", "write", "writeonly"}:
            raise ValueError("ptr cannot be both readonly and mut/write")
        return size, padded

    def _ptr_attrs_for(self, base_node, scope):
        """アクセス元ポインタの属性名集合（型注釈 + scope由来）。

        struct の ptr フィールドも型注釈が効く（mut 無しフィールド
        経由の書き込みで readonly 前提を迂回できない）。
        """
        attrs = set(self.ptr_scope_attrs.get(scope) or ()) \
            if isinstance(scope, str) else set()
        if base_node is not None:
            ty = self.expr_type(base_node)
            if ty is not None and ty.kind == "ptr":
                attrs |= {a.split("=", 1)[0] for a in ty.attrs}
                if not attrs & {"mut", "write", "writeonly"}:
                    attrs.add("readonly")   # mut無し=読み取り専用
        return attrs

    def merge_scope(self, a, b):
        """分岐合流時の scope 合併（struct はフィールド単位）。

        readonly/writeonly 前提は合併後も残す（片側が readonly
        なら合流後の書き込みも止める）。
        """
        if a == b:
            return a
        if isinstance(a, dict) or isinstance(b, dict):
            a = a if isinstance(a, dict) else {}
            b = b if isinstance(b, dict) else {}
            out = {}
            for k in set(a) | set(b):
                merged = self.merge_scope(a.get(k), b.get(k))
                if merged is not None:
                    out[k] = merged
            return out
        attrs = set()
        for sc in (a, b):
            if isinstance(sc, str):
                attrs |= set(self.ptr_scope_attrs.get(sc) or ())
        # 両側とも既知の scope なら、属性が無くても合流 scope を
        # 作る（decay バッファ同士の三項演算子等。None にすると
        # 元バッファと noalias だという嘘の前提が付く）。
        # 片側だけ既知なら従来通り、残す前提（readonly 等）が
        # あるときだけ合流 scope にする。
        if not attrs and not (isinstance(a, str)
                              and isinstance(b, str)):
            return None
        self.check_counter += 1
        name = f"merged:{self.fn_name}:{self.check_counter}"
        self.ptr_scope_attrs[name] = attrs
        self.scope_parents[name] = {sc for sc in (a, b)
                                    if isinstance(sc, str)}
        return name

    def merge_extent(self, a_ssa, b_ssa):
        """合流値の形前提: どちらになっても成り立つ分だけ残す。

        書き込み上限は size、読み取り上限は size+padded なので、
        size は小さい方、読み取り上限も小さい方に合わせる。
        片側でも不明なら不明（検査しない側に倒す）。
        """
        ea = self.ptr_extents.get(a_ssa)
        eb = self.ptr_extents.get(b_ssa)
        if ea is None or eb is None:
            return None
        size = min(ea[0], eb[0])
        read_limit = min(ea[0] + ea[1], eb[0] + eb[1])
        return (size, read_limit - size)

    def check_ptr_access(self, base_node, scope, write, what):
        """readonly への書き込み / writeonly からの読み取りはエラー。

        mut 無しポインタは読み取り専用前提（readonly 属性が付く）な
        ので、明示 readonly と同じく書き込みを止める。派生ポインタ
        （w + r * cols 等）は alias scope を引き継ぐので、行頭経由の
        書き込みも捕まる。静的バッファは対象外（書き込み可）。
        """
        attrs = self._ptr_attrs_for(base_node, scope)
        if write and ("readonly" in attrs or (
                base_node is not None and base_node.op == "var"
                and (self.var_types.get(base_node.value) is not None
                     and self.var_types[base_node.value].kind == "ptr"
                     and not attrs & {"mut", "write", "writeonly"}))):
            raise ValueError(
                f"{what}: write through readonly pointer "
                "(declare ptr<..., mut> if it is writable)")
        if not write and "writeonly" in attrs:
            raise ValueError(
                f"{what}: read from writeonly pointer "
                "(writeonly is a write-only premise)")

    def check_ptr_index(self, ptr_ssa, idx_ssa, width, write, what):
        """--check: size/padded 前提のあるポインタの境界検査。

        width はアクセス要素数（スカラー1、vload/vstoreはレーン数）。
        形前提のないポインタ（派生で残量不明含む）は検査しない。
        通常モードは境界チェックなし（前提＋--check で検査）。
        """
        extent = self.ptr_extents.get(ptr_ssa)
        if extent is None:
            return
        size, padded = extent
        limit = size if write else size + padded
        if not self.check:
            return
        self.check_range(idx_ssa, 0, limit - width,
                         f"{what} index (size={size}, padded={padded})")

    def check_padding_zero(self, pname, pty, size, padded):
        """--check: 詰め物 [size, size+padded) が全てゼロか検査する。

        前提属性（dereferenceable）は付けず、実際に読んで確かめる。
        確保されていない領域は読んだ時点で落ちうる（確保自体は
        ポインタだけでは検証不能。それでもゼロ前提の嘘は捕まえられる）。
        """
        if not self.check or not padded:
            return
        elem_kind = self.kind_of(pty.elem) if pty.elem else "u8"
        llvm_elem = llvm_of_kind(elem_kind)
        pre = self.cur
        header = self.new_block("check.pad.header")
        body_b = self.new_block("check.pad.body")
        exit_b = self.new_block("check.pad.exit")
        pre.term = f"  br label %{header.name}"
        self.cur = header
        iv = self.fresh("check.pad.i")
        header.emit(f"  {iv} = phi i32 [ {size}, %{pre.name} ], "
                    f"[ %PADNEXT, %{body_b.name} ]")
        cond = self.fresh("check.pad.cond")
        header.emit(f"  {cond} = icmp slt i32 {iv}, {size + padded}")
        header.term = (f"  br i1 {cond}, label %{body_b.name}, "
                       f"label %{exit_b.name}")
        self.cur = body_b
        gep = self.fresh("check.pad.gep")
        body_b.emit(f"  {gep} = getelementptr {llvm_elem}, "
                    f"ptr %{pname}, i32 {iv}")
        val = self.fresh("check.pad.val")
        body_b.emit(f"  {val} = load {llvm_elem}, ptr {gep}, "
                    f"align {align_of(elem_kind)}")
        ok = self.fresh("check.pad.zero")
        if elem_kind in ("half", "float", "double"):
            body_b.emit(f"  {ok} = fcmp oeq {llvm_elem} {val}, "
                        f"0.000000e+00")
        else:
            body_b.emit(f"  {ok} = icmp eq {llvm_elem} {val}, 0")
        self.gen_check(ok, f"param {pname} of {self.fn_name} padding "
                           f"is not zero (size={size}, padded={padded})")
        # gen_check 後は ok ブロックが現在地。次イテレーションへ
        latch = self.cur
        iv_next = self.fresh("check.pad.next")
        latch.emit(f"  {iv_next} = add i32 {iv}, 1")
        latch.term = f"  br label %{header.name}"
        header.lines = [ln.replace("%PADNEXT", iv_next)
                        .replace(f"%{body_b.name}", f"%{latch.name}")
                        for ln in header.lines]
        self.cur = exit_b

    # ----- アドレス計算（添字アクセス） -----
    def gen_addr(self, node, write=False):
        """indexノードのアドレスを返す: (ptr_ssa, elem_kind, scope)"""
        base, idx_node = node.args
        idx = self.coerce_checked(self.gen_expr(idx_node), "i32", idx_node, None, "index")[0]
        if base.op == "var" and base.value in self.statics:
            ty = self.statics[base.value]
            self._addr_elem_ty = ty.elem
            self.check_index(idx, self.type_size(ty),
                             f"static {base.value}")
            gep = self.fresh("gep")
            self.cur.emit(
                f"  {gep} = {self.gep_kw} {self.llvm_type_of(ty)}, "
                f"ptr @{self.static_symbols[base.value]}, i64 0, i32 {idx}")
            return gep, self.kind_of(ty.elem), f"{self.fn_name}:{base.value}"
        # 静的2次元バッファの内側添字 buf[i][j]（外側は行ポインタ生成で検査）
        if base.op == "index" and base.args[0].op == "var" \
                and base.args[0].value in self.statics \
                and self.statics[base.args[0].value].elem.kind == "array":
            inner = self.statics[base.args[0].value].elem
            self.check_index(idx, self.type_size(inner),
                             f"static {base.args[0].value} row")
        if base.op == "var" and base.value in self.local_arrays:
            ty, alloca = self.local_arrays[base.value]
            self._addr_elem_ty = ty.elem
            self.check_index(idx, self.type_size(ty),
                             f"local {base.value}")
            elem = self.kind_of(ty.elem)
            gep = self.fresh("gep")
            self.cur.emit(
                f"  {gep} = getelementptr inbounds "
                f"[{self.type_size(ty)} x {llvm_of_kind(elem)}], "
                f"ptr addrspace(5) {alloca}, i64 0, i32 {idx}")
            cast = self.fresh("gep.generic")
            self.cur.emit(
                f"  {cast} = addrspacecast ptr addrspace(5) {gep} "
                "to ptr")
            return cast, elem, f"{self.fn_name}:{base.value}"
        base_val = self.gen_expr(base)
        if not is_ptr_kind(base_val[1]):
            raise ValueError(
                f"indexing {self._kind_desc(base_val[1])} value; "
                "only a ptr (or static array buffer) can be indexed")
        # 格納先の宣言型（ptr 要素への格納・範囲型要素の検査用）。
        # pp[0] = a のような入れ子でも宣言型が辿れる範囲で拾う。
        self._addr_elem_ty = self.expr_type(node)
        if base.op == "var":
            bty = self.var_types.get(base.value)
            if bty is not None and bty.kind == "ptr":
                self._addr_elem_ty = bty.elem
            elif base.op == "index":
                pass
        if base.op == "index" and base.args[0].op == "var" \
                and base.args[0].value in self.statics:
            self._addr_elem_ty = leaf_type(
                self.statics[base.args[0].value])
        self.check_ptr_access(base, base_val[2], write,
                              "ptr store" if write else "ptr load")
        self.check_ptr_index(base_val[0], idx, 1, write,
                             "ptr" if not write else "ptr write")
        elem = base_val[1].removeprefix("ptr_")
        gep = self.fresh("gep")
        self.cur.emit(
            f"  {gep} = {self.gep_kw} {llvm_of_kind(elem)}, "
            f"ptr {base_val[0]}, i32 {idx}")
        return gep, elem, base_val[2]

    def load_meta(self, elem, scope):
        if self.check:
            return f", align {self.align_of_kind(elem)}"
        extra = (f", align {self.align_of_kind(elem)}, "
                 f"!noundef !{self.meta('!{}')}")
        if elem == "i32" and scope in self.range_by_scope:
            lo, hi = self.range_by_scope[scope]
            extra += f", !range !{self.range_meta(lo, hi)}"
        sc, na = self.alias_meta(scope)
        extra += f", !alias.scope !{sc}, !noalias !{na}"
        return extra

    def to_bool(self, v):
        if v[1] == "i1":
            return v
        if v[1] == "void":
            # 止めないと icmp ne void None, 0 という不正IRが出る
            # （while / && / || / if / @assume / 三項の条件が全部ここ）。
            raise ValueError(
                "void value cannot be a condition "
                "(a void call has no result to test)")
        if is_struct_kind(v[1]):
            raise ValueError(
                f"struct {self._kind_desc(v[1])} cannot be a "
                "condition; compare a field instead")
        if is_vec(v[1]):
            # vec をスカラー条件にはできない（全レーンか一部か
            # 曖昧で、従来は不正IRになっていた）。
            raise ValueError(
                f"vec value {self._kind_desc(v[1])} cannot be a "
                "scalar condition; for a mask write "
                "vmask(m) != 0 (any lane) or compare a scalar")
        if is_ptr_kind(v[1]):
            # ptr を条件に使う = null でないこと
            r = self.fresh("tobool")
            self.cur.emit(f"  {r} = icmp ne ptr {v[0]}, null")
            return (r, "i1", None)
        k = self.common_kind(v[1], "const")
        v = self.coerce(v, k)
        r = self.fresh("tobool")
        if k in ("half", "float", "double"):
            self.cur.emit(f"  {r} = fcmp{self.fm()} one {k} {v[0]}, 0.000000e+00")
        else:
            self.cur.emit(f"  {r} = icmp ne {k} {v[0]}, 0")
        return (r, "i1", None)

    # ----- 式 -----
    def gen_expr(self, node):
        op = node.op
        if op == "num":
            return (str(node.value), "const", None)
        if op == "fnum":
            return (repr(node.value), "fconst", None)
        if op == "str":
            return self.gen_string_literal(node)
        if op == "var":
            if node.value not in self.env:
                # static array バッファ名は先頭要素への ptr に
                # decay する（ptr 引数・代入・return・vload 等へ
                # そのまま渡せる）
                decay = self._static_array_decay(node.value)
                if decay is not None:
                    return decay
                if node.value in self.statics:
                    if self.statics[node.value].kind == "soa":
                        raise ValueError(
                            f"soa static {node.value} has no value; "
                            f"access {node.value}[i].field")
                    raise ValueError(
                        f"static {node.value} has no value; only "
                        "static array<...> buffers decay to a "
                        "pointer")
                raise ValueError(f"unknown variable {node.value!r} "
                                 f"in {self.fn_name}")
            return self.env[node.value]
        if op == "index":
            base, idx_node = node.args
            soa = self._soa_static(node)
            if soa is not None:
                # ps[i] 全体読み: フィールド配列から集めて値型に戻す
                name, ty, _idx_node = soa
                idx = self._soa_index(name, ty, idx_node)
                kind = f"struct:{ty.elem.name}"
                cur = ("poison", kind, {})
                for fi, (fname, fty) in enumerate(
                        self._soa_fields(ty)):
                    addr, elem, scope, _fty = self._soa_field_addr(
                        name, ty, idx, fname)
                    val = self.fresh("soa.ld." + fname)
                    self.cur.emit(
                        f"  {val} = load {llvm_of_kind(elem)}, "
                        f"ptr {addr}{self.load_meta(elem, scope)}")
                    r = self.fresh(ty.elem.name.lower())
                    self.cur.emit(
                        f"  {r} = insertvalue {llvm_of_kind(kind)} "
                        f"{cur[0]}, {llvm_of_kind(elem)} {val}, {fi}")
                    cur = (r, kind, {})
                return cur
            # 静的2次元バッファの行ポインタ: buf[0] / Peq[txt[i]]
            if base.op == "var" and base.value in self.statics \
                    and self.statics[base.value].elem.kind == "array":
                ty = self.statics[base.value]
                idx = self.coerce_checked(self.gen_expr(idx_node), "i32", idx_node, None, "index")[0]
                self.check_index(idx, self.type_size(ty), f"static {base.value}")
                r = self.fresh("row")
                self.cur.emit(
                    f"  {r} = {self.gep_kw} {self.llvm_type_of(ty)}, "
                    f"ptr @{self.static_symbols[base.value]}, i64 0, i32 {idx}, i64 0")
                # リテラル行は行ごとに別スコープ（prev/curの非重なり宣言）
                if idx_node.op == "num":
                    scope = f"{self.fn_name}:{base.value}[{idx_node.value}]"
                else:
                    scope = f"{self.fn_name}:{base.value}"
                leaf = leaf_type(ty)
                if leaf.kind == "int":
                    self.range_by_scope[scope] = (leaf.lo, leaf.hi)
                # 行の残り要素数（size 前提の照合と --check の
                # 境界検査用。全体 decay の extent と同じ扱い）
                self.ptr_extents[r] = (
                    self._array_leaf_count(ty.elem), 0)
                return (r, ptr_kind_of(
                    Type("ptr", elem=leaf), self.simd_bits,
                    self.tune_values, self.consts), scope)
            _bv = None
            if base.op == "var" and base.value in self.env:
                _bv = self.env[base.value]
            elif (self.expr_type(base) is not None
                    and self.expr_type(base).kind == "vec"):
                _bv = self.gen_expr(base)
            if _bv is not None and is_vec(_bv[1]):
                _cenv = dict(self.consts)
                for _n, _v in self.env.items():
                    if _v[1] == "const":
                        try:
                            _cenv[_n] = int(_v[0])
                        except ValueError:
                            pass
                _i = eval_const_expr(idx_node, _cenv)
                _elem, _n = vec_parts(_bv[1])
                if _i is None or not (0 <= _i < _n):
                    raise ValueError(
                        f"{_loc(node.file, node.line)}: vec index "
                        f"must be a constant in 0..{_n - 1}, "
                        f"got {_i!r}")
                r = self.fresh("extract")
                self.cur.emit(
                    f"  {r} = extractelement {llvm_of_kind(_bv[1])} "
                    f"{_bv[0]}, i32 {_i}")
                return (r, _elem, None)
            addr, elem, scope = self.gen_addr(node)
            val = self.fresh("ld")
            self.cur.emit(f"  {val} = load {llvm_of_kind(elem)}, ptr {addr}"
                          f"{self.load_meta(elem, scope)}")
            return (val, elem, scope)
        if op == "field":
            soa = self._soa_static(node.args[0])
            if soa is not None:
                # ps[i].x: 転置先のx配列を直接読む（構造体を
                # 組み立てない。ベクトル化はSoAそのものになる）
                name, ty, idx_node = soa
                idx = self._soa_index(name, ty, idx_node)
                addr, elem, scope, _fty = self._soa_field_addr(
                    name, ty, idx, node.value)
                val = self.fresh("soa.ld." + node.value)
                self.cur.emit(
                    f"  {val} = load {llvm_of_kind(elem)}, "
                    f"ptr {addr}{self.load_meta(elem, scope)}")
                return (val, elem, scope)
            base = self.gen_expr(node.args[0])
            if base[1].startswith("ptr_") and is_struct_kind(
                    base[1][len("ptr_"):]):
                raise ValueError(
                    f"field access .{node.value} on a pointer to "
                    f"{struct_kind_name(base[1][len('ptr_'):])}; "
                    "index it first (p[0].field)")
            if not is_struct_kind(base[1]):
                raise ValueError(
                    f"field access .{node.value} on "
                    f"{self._kind_desc(base[1])}, not a struct")
            sname = struct_kind_name(base[1])
            idx, fty = self.struct_field(sname, node.value)
            fkind = self.kind_of(fty)
            if fty.kind == "ptr":
                fkind = ptr_kind_of(fty, self.simd_bits,
                                     self.tune_values, self.consts)
            r = self.fresh(node.value)
            self.cur.emit(
                f"  {r} = extractvalue {llvm_of_kind(base[1])} "
                f"{base[0]}, {idx}")
            # ptr/struct フィールドの scope は値に付いて回る
            # （readonly な文字列を入れたフィールド経由の
            # 書き込みを止めるため）
            scope = base[2].get(node.value) \
                if isinstance(base[2], dict) else None
            return (r, fkind, scope)
        if op == "struct_lit":
            return self.gen_struct_lit(node)
        if op == "unary":
            v = self.gen_expr(node.args[0])
            if v[1] == "const" and node.value in ("-", "~"):
                folded = -int(v[0]) if node.value == "-" else ~int(v[0])
                if -(1 << 31) <= folded < (1 << 31):
                    return (str(folded), "const", None)
            if node.value == "!":
                if v[1] == "void":
                    raise ValueError(
                        "void value cannot be a condition "
                        "(a void call has no result to test)")
                if is_struct_kind(v[1]):
                    raise ValueError(
                        f"struct {self._kind_desc(v[1])} cannot be "
                        "a condition; compare a field instead")
                if v[1] == "i1":
                    r = self.fresh("not")
                    self.cur.emit(f"  {r} = xor i1 {v[0]}, true")
                    return (r, "i1", None)
                if is_vec(v[1]) and vec_parts(v[1])[0] == "i1":
                    # マスクの反転。型は vec<i1,N> のまま保つので
                    # vcompress / vexpand / vmask / ?: の cond に
                    # そのまま渡せる。
                    n = vec_parts(v[1])[1]
                    true_v = "<" + ", ".join(["i1 true"] * n) + ">"
                    r = self.fresh("not")
                    self.cur.emit(
                        f"  {r} = xor {llvm_of_kind(v[1])} "
                        f"{v[0]}, {true_v}")
                    return (r, v[1], None)
                if is_ptr_kind(v[1]):
                    r = self.fresh("not")
                    self.cur.emit(f"  {r} = icmp eq ptr {v[0]}, null")
                    return (r, "i1", None)
                if is_vec(v[1]):
                    raise ValueError(
                        "! on a vec needs a comparison result "
                        f"(vec<i1,N>), got {self._kind_desc(v[1])}; "
                        "compare first, e.g. !(v > th)")
                k = self.common_kind(v[1], "const")
                v = self.coerce(v, k)
                r = self.fresh("not")
                if k in ("half", "float", "double"):
                    self.cur.emit(f"  {r} = fcmp{self.fm()} oeq {k} {v[0]}, 0.000000e+00")
                else:
                    self.cur.emit(f"  {r} = icmp eq {k} {v[0]}, 0")
                return (r, "i1", None)
            if node.value == "~":
                if is_vec(v[1]) and vec_parts(v[1])[0] == "i1":
                    # マスクの反転は !m と同じ（vec<i1,N> のまま保つ）。
                    # 汎用経路だと -1 の splat が vec<i1,N> へ変換
                    # できないという分かりにくいエラーになっていた。
                    n = vec_parts(v[1])[1]
                    true_v = "<" + ", ".join(["i1 true"] * n) + ">"
                    r = self.fresh("not")
                    self.cur.emit(
                        f"  {r} = xor {llvm_of_kind(v[1])} "
                        f"{v[0]}, {true_v}")
                    return (r, v[1], None)
                if v[1] in ("half", "float", "double", "fconst") \
                        or (is_vec(v[1]) and vec_parts(v[1])[0]
                            in ("half", "float", "double")):
                    # 二項の & | ^ と同じく float には通さない。
                    # 汎用経路は xor float という不正IRを出し、
                    # エラーが次段の clang で出ていた。
                    raise ValueError(
                        "bitwise ~ on float (to flip the bit "
                        "pattern, bitcast<T>(x) to an integer "
                        "type of the same width first)")
            if node.value == "-" and (v[1] in ("half", "float", "double", "fconst")
                                      or (is_vec(v[1]) and vec_parts(v[1])[0]
                                          in ("half", "float", "double"))):
                k = self.common_kind(v[1], "const")
                v = self.coerce(v, k)
                r = self.fresh("fneg")
                self.cur.emit(f"  {r} = fneg{self.fm()} {llvm_of_kind(k)} {v[0]}")
                return (r, k, None)
            k = self.common_kind(v[1], "const")
            v = self.coerce(v, k)
            r = self.fresh("un")
            if node.value == "~":
                neg1 = self.coerce(("-1", "const", None), k)[0]
                self.cur.emit(f"  {r} = xor {llvm_of_kind(k)} {v[0]}, {neg1}")
            else:  # 単項マイナス
                zero = self.coerce(("0", "const", None), k)[0]
                self.cur.emit(f"  {r} = sub {llvm_of_kind(k)} {zero}, {v[0]}")
            return (r, k, None)
        if op == "binop":
            return self.gen_binop(node)
        if op == "logic":
            return self.gen_logic(node)
        if op == "ternary":
            c = self.gen_expr(node.args[0])
            a = self.gen_expr(node.args[1])
            b = self.gen_expr(node.args[2])
            # ptr 同士は要素型が一致するときだけ選べる
            # （common_kind が不一致を案内付きエラーにする）。
            # マスク同士はマスク型のまま選ぶ（vec<i32,N> に昇格
            # して cond に渡せなくなるのを防ぐ）。const 同士等は
            # 従来通り共通型（i32 等）に落とす。
            k = a[1] if a[1] == b[1] and (
                is_mask_kind(a[1]) or a[1] == "i1") \
                else self.common_kind(a[1], b[1])
            if is_mask_kind(c[1]) and not is_vec(k) and (
                    k in INT_KINDS or k in ("half", "float", "double")):
                # マスク条件で両辺がスカラー数値なら、辺の共通型を
                # 条件のレーン数へ broadcast する（m ? 1 : 0 は
                # vec<i32,N>、m ? 1.0 : 0.0 は vec<f32,N>）。片辺だけ
                # スカラーの形は common_kind が既に vec を返すので、
                # ここは両辺スカラーの穴だけを埋める。ptr / struct /
                # i1（スカラー比較同士）の辺は対象外で従来通り
                # エラー: マスクを broadcast で作る経路は開けない。
                # 変換自体は coerce の splat に任せるので、定数
                # スプラットも実行時スカラーの複製も既存経路と同じ。
                k = f"vec:{k}:{vec_parts(c[1])[1]}"
            a = self.coerce(a, k)
            b = self.coerce(b, k)
            r = self.fresh("sel")
            if is_vec(c[1]):
                if not is_vec(k) or vec_parts(c[1])[0] != "i1" \
                        or vec_parts(c[1])[1] != vec_parts(k)[1]:
                    raise ValueError(
                        "vec condition in ?: needs a vec<i1,N> mask "
                        "condition and branches that are vec of the "
                        "same lane count or scalar numbers to "
                        f"broadcast, got condition {c[1]} and "
                        f"branches {self._kind_desc(k)}")
                self.cur.emit(f"  {r} = select {llvm_of_kind(c[1])} {c[0]}, "
                              f"{llvm_of_kind(k)} {a[0]}, {llvm_of_kind(k)} {b[0]}")
            else:
                c = self.to_bool(c)
                self.cur.emit(f"  {r} = select i1 {c[0]}, "
                              f"{llvm_of_kind(k)} {a[0]}, {llvm_of_kind(k)} {b[0]}")
            if is_ptr_kind(k):
                # どちらかになりうるので scope は合併し
                # （readonly 前提・alias 関係を落とさない）、
                # 形前提は両側で成り立つ分だけ残す。
                extent = self.merge_extent(a[0], b[0])
                if extent is not None:
                    self.ptr_extents[r] = extent
                return (r, k, self.merge_scope(a[2], b[2]))
            return (r, k, self.merge_scope(a[2], b[2])
                    if is_struct_kind(k) else None)
        if op == "call":
            return self.gen_call(node)
        if op == "bitcast":
            return self.gen_bitcast(node)
        raise ValueError(f"unknown expr {op}")

    def _check_all_lanes(self, cmp_ssa, cmp_kind, message):
        """i1 / vec<i1,N> の検査条件をスカラーに落として gen_check。"""
        if not is_vec(cmp_kind):
            self.gen_check(cmp_ssa, message)
            return
        _elem, n = vec_parts(cmp_kind)
        intr = f"llvm.vector.reduce.and.v{n}i1"
        self.declare(f"declare i1 @{intr}(<{n} x i1>)")
        r = self.fresh("check.reduce")
        self.cur.emit(f"  {r} = call i1 @{intr}"
                      f"(<{n} x i1> {cmp_ssa})")
        self.gen_check(r, message)

    def check_branchless_danger(self, oper, a, b, k):
        """--check の @branchless 辺で、落ちうる演算を事前に止める。

        両辺は条件によらず評価されるので、選ばれない側の
        整数除算ゼロ・符号付き除算オーバーフロー（INT_MIN / -1）・
        範囲外シフトも、実行して落ちる前に検査で止める。
        通常の分岐・通常コードには付けない（前提は書き手の責任）。
        """
        if not self.check or not getattr(self, "branchless_depth", 0):
            return
        elem = vec_parts(k)[0] if is_vec(k) else k
        if elem not in INT_KINDS:
            return
        ty = llvm_of_kind(k)
        cmp_kind = f"vec:i1:{vec_parts(k)[1]}" if is_vec(k) else "i1"
        if oper in ("/", "%"):
            zero = self.coerce(("0", "const", None), k)[0]
            ok = self.fresh("check.divzero")
            self.cur.emit(f"  {ok} = icmp ne {ty} {b[0]}, {zero}")
            self._check_all_lanes(
                ok, cmp_kind,
                f"integer {'division' if oper == '/' else 'remainder'}"
                f" by zero in @branchless side of {self.fn_name}")
            if is_signed(elem):
                bits = elem_bits(elem)
                lo = self.coerce((str(-(1 << (bits - 1))), "const", None),
                                 k)[0]
                neg1 = self.coerce(("-1", "const", None), k)[0]
                is_lo = self.fresh("check.divovf.lo")
                self.cur.emit(f"  {is_lo} = icmp eq {ty} {a[0]}, {lo}")
                is_neg1 = self.fresh("check.divovf.neg1")
                self.cur.emit(
                    f"  {is_neg1} = icmp eq {ty} {b[0]}, {neg1}")
                bad = self.fresh("check.divovf.bad")
                self.cur.emit(
                    f"  {bad} = and {llvm_of_kind(cmp_kind)} "
                    f"{is_lo}, {is_neg1}")
                true_v = ("<" + ", ".join(
                    ["i1 true"] * vec_parts(k)[1]) + ">"
                    if is_vec(k) else "true")
                ok = self.fresh("check.divovf")
                self.cur.emit(
                    f"  {ok} = xor {llvm_of_kind(cmp_kind)} "
                    f"{bad}, {true_v}")
                self._check_all_lanes(
                    ok, cmp_kind,
                    f"signed division overflow (INT_MIN / -1) "
                    f"in @branchless side of {self.fn_name}")
        elif oper in ("<<", ">>"):
            bits = self.coerce((str(elem_bits(elem)), "const", None),
                               k)[0]
            ok = self.fresh("check.shift")
            self.cur.emit(f"  {ok} = icmp ult {ty} {b[0]}, {bits}")
            self._check_all_lanes(
                ok, cmp_kind,
                f"shift amount out of range "
                f"in @branchless side of {self.fn_name}")

    def gen_ptr_binop(self, oper, a, b, node):
        """ptr が絡む二項演算。

        比較はアドレスの比較（== / != と符号なし順序）。
        要素型が違う ptr 同士は案内付きエラー。null との比較は
        p == 0 / p != 0 の形だけ受ける（null リテラルは無い）。
        加減算は p + i / i + p / p - i（要素単位）。
        ptr 同士の加減・乗除・ビット演算・シフトは受けない
        （内部エラーや不正IRにせず、書き方を案内する）。
        """
        if oper in ("==", "!=", "<", ">", "<=", ">="):
            # null 比較: 片側が整数リテラル 0
            for p, other in ((a, b), (b, a)):
                if is_ptr_kind(p[1]) and other[1] == "const":
                    if int(other[0]) != 0 or oper not in ("==", "!="):
                        raise ValueError(
                            f"cannot compare {self._kind_desc(p[1])} "
                            f"with integer {other[0]} using {oper}; "
                            "only p == 0 / p != 0 (null check) or a "
                            "ptr of the same element type")
                    r = self.fresh("cmp")
                    pred = "eq" if oper == "==" else "ne"
                    self.cur.emit(
                        f"  {r} = icmp {pred} ptr {p[0]}, null")
                    return (r, "i1", None)
            if not (is_ptr_kind(a[1]) and is_ptr_kind(b[1])):
                raise ValueError(
                    f"cannot compare {self._kind_desc(a[1])} and "
                    f"{self._kind_desc(b[1])} using {oper}; "
                    "compare ptrs of the same element type, or "
                    "p == 0 / p != 0 for null")
            if a[1] != b[1]:
                raise self._ptr_mismatch(a[1], b[1], "ptr comparison")
            pred = {"==": "eq", "!=": "ne", "<": "ult", ">": "ugt",
                    "<=": "ule", ">=": "uge"}[oper]
            r = self.fresh("cmp")
            self.cur.emit(f"  {r} = icmp {pred} ptr {a[0]}, {b[0]}")
            return (r, "i1", None)
        if oper in ("+", "-") and not (
                is_ptr_kind(a[1]) and is_ptr_kind(b[1])):
            # ポインタ加減算: p + i / i + p / p - i（要素単位、
            # 境界チェックなし）
            if oper == "-" and is_ptr_kind(b[1]):
                raise ValueError(
                    f"cannot subtract {self._kind_desc(b[1])} from "
                    f"{self._kind_desc(a[1])}; write p - i or track "
                    "the index")
            p, idx = (a, b) if is_ptr_kind(a[1]) else (b, a)
            idx_node = node.args[1] if is_ptr_kind(a[1]) \
                else node.args[0]
            elem = p[1].removeprefix("ptr_")
            idx_const = int(idx[0]) if idx[1] == "const" else None
            if idx_const is not None and oper == "-":
                idx_const = -idx_const
            idx = self.coerce_checked(idx, "i32", idx_node, None,
                                      "ptr offset")
            if oper == "-":
                if idx[1] == "const":
                    idx = (str(-int(idx[0])), "i32", None)
                else:
                    neg = self.fresh("gep.neg")
                    self.cur.emit(
                        f"  {neg} = sub i32 0, {idx[0]}")
                    idx = (neg, "i32", None)
            r = self.fresh("gep")
            self.cur.emit(
                f"  {r} = {self.gep_kw} {llvm_of_kind(elem)}, "
                f"ptr {p[0]}, i32 {idx[0]}")
            # 形前提の引き継ぎ: 定数オフセットなら残量が分かる。
            # 詰め物は実長の先にあるので、オフセット分だけ実長が減り、
            # 詰め物はそのまま（読み取り上限 size+padded は保存される）。
            # 負オフセットは手前の確保が分からないので引き継がない。
            if idx_const is not None and p[0] in self.ptr_extents \
                    and idx_const >= 0:
                size, padded = self.ptr_extents[p[0]]
                if idx_const <= size:
                    # 残りの実長は size-idx、その先のゼロ詰めは padded の
                    # まま（読み取り上限 size+padded-idx が保存される）
                    self.ptr_extents[r] = (size - idx_const, padded)
            return (r, p[1], p[2])
        if is_ptr_kind(a[1]) and is_ptr_kind(b[1]) and a[1] != b[1]:
            raise self._ptr_mismatch(a[1], b[1], f"operator {oper}")
        raise ValueError(
            f"operator {oper} on {self._kind_desc(a[1])} / "
            f"{self._kind_desc(b[1])} is not supported; ptrs "
            "support comparison, p + i / p - i, indexing, and "
            "cond ? p : q with the same element type")

    def gen_binop(self, node):
        oper = node.value
        a = self.gen_expr(node.args[0])
        b = self.gen_expr(node.args[1])
        if is_struct_kind(a[1]) or is_struct_kind(b[1]):
            raise ValueError(
                f"operator {oper} on struct "
                f"{self._kind_desc(a[1])} / {self._kind_desc(b[1])} "
                "is not supported; compare fields individually")
        if a[1] == "const" and b[1] == "const" and oper in (
                "+", "-", "*", "/", "%", "<<", ">>", "&", "|", "^"):
            # 定数畳み込み（const / tune_ 同士）。i32 に収まる場合のみ。
            # IN/64 のような形計算をリテラルにして展開・強度低減を助ける。
            av, bv = int(a[0]), int(b[0])
            if -(1 << 31) <= av < (1 << 31) \
                    and -(1 << 31) <= bv < (1 << 31) \
                    and not (oper in ("<<", ">>") and not 0 <= bv < 32):
                folded = eval_const_expr(
                    Node("binop", [Node("num", [], av),
                                   Node("num", [], bv)], oper), {})
                if folded is not None and \
                        -(1 << 31) <= folded < (1 << 31):
                    return (str(folded), "const", None)
        if is_ptr_kind(a[1]) or is_ptr_kind(b[1]):
            return self.gen_ptr_binop(oper, a, b, node)
        if oper in ("&", "|", "^") and is_vec(a[1]) and is_vec(b[1]) \
                and vec_parts(a[1])[0] == "i1" \
                and vec_parts(b[1])[0] == "i1":
            # マスク同士の論理演算。共通型経由だと vec<i32,N> に
            # 昇格して cond に渡せなくなるので、vec<i1,N> のまま
            # and/or/xor を出す。範囲 filter の
            # (v > lo) & (v < hi) がこれで書ける。
            if vec_parts(a[1])[1] != vec_parts(b[1])[1]:
                raise ValueError(
                    f"vec width mismatch {a[1]} vs {b[1]}")
            ins = {"&": "and", "|": "or", "^": "xor"}[oper]
            r = self.fresh("mask")
            self.cur.emit(f"  {r} = {ins} {llvm_of_kind(a[1])} "
                          f"{a[0]}, {b[0]}")
            return (r, a[1], None)
        if oper in ("<<", ">>"):
            if a[1] in ("half", "float", "double", "fconst") or b[1] in ("half", "float", "double", "fconst") \
                    or (is_vec(a[1]) and vec_parts(a[1])[0] in ("half", "float", "double")):
                raise ValueError("shift on float")
            if is_vec(a[1]) and vec_parts(a[1])[0] == "i1" \
                    and is_vec(b[1]) and vec_parts(b[1])[0] == "i1":
                # マスク同士のシフト。vec<i1,N> のまま shl/lshr を
                # 出すとシフト量1がビット幅1以上で poison になる。
                # マスク同士の + - * / % と同じく vec<i32,N> へ
                # 昇格してからシフトする（0/1 << 0/1 = 0/1/2）。
                # 片辺だけマスクの形（m << 1 / m << n）は従来通り
                # エラー（m + 1 がエラーなのと揃える）。
                if vec_parts(a[1])[1] != vec_parts(b[1])[1]:
                    raise ValueError(
                        f"vec width mismatch {a[1]} vs {b[1]}")
                k = f"vec:i32:{vec_parts(a[1])[1]}"
            elif is_vec(a[1]):
                k = a[1]
            elif a[1] == "const":
                k = self.common_kind(b[1], "const")
            else:
                k = a[1] if elem_bits(a[1]) >= 32 else "i32"
            a = self.coerce(a, k)
            b = self.coerce(b, k)
            elem = vec_parts(k)[0] if is_vec(k) else k
            self.check_branchless_danger(oper, a, b, k)
            ins = "shl" if oper == "<<" else (
                "ashr" if is_signed(elem) else "lshr")
            r = self.fresh("shift")
            self.cur.emit(f"  {r} = {ins} {llvm_of_kind(k)} {a[0]}, {b[0]}")
            return (r, k, None)
        if oper in ("==", "!=", "<", ">", "<=", ">="):
            # 小整数は符号拡張/ゼロ拡張してから比べる（定数の範囲問題回避）
            k = self.common_kind(a[1], b[1])
            if k == "i1":
                k = "i32"
            a = self.coerce(a, k)
            b = self.coerce(b, k)
            r = self.fresh("cmp")
            elem = vec_parts(k)[0] if is_vec(k) else k
            res_kind = f"vec:i1:{vec_parts(k)[1]}" if is_vec(k) else "i1"
            if elem in ("half", "float", "double"):
                pred = {"==": "oeq", "!=": "une", "<": "olt", ">": "ogt",
                        "<=": "ole", ">=": "oge"}[oper]
                self.cur.emit(f"  {r} = fcmp{self.fm()} {pred} "
                              f"{llvm_of_kind(k)} {a[0]}, {b[0]}")
                return (r, res_kind, None)
            pred = {"==": "eq", "!=": "ne"}.get(oper)
            if pred is None:
                sign = "s" if is_signed(elem) else "u"
                pred = sign + {"<": "lt", ">": "gt", "<=": "le", ">=": "ge"}[oper]
            self.cur.emit(f"  {r} = icmp {pred} {llvm_of_kind(k)} {a[0]}, {b[0]}")
            return (r, res_kind, None)
        k = self.common_kind(a[1], b[1])
        a = self.coerce(a, k)
        b = self.coerce(b, k)
        elem = vec_parts(k)[0] if is_vec(k) else k
        if elem in ("half", "float", "double"):
            if oper in ("&", "|", "^"):
                raise ValueError(f"bitwise {oper} on float")
            ins = {"+" : "fadd", "-": "fsub", "*": "fmul",
                   "/": "fdiv", "%": "frem"}[oper] + self.fm()
            r = self.fresh("farith")
            self.cur.emit(f"  {r} = {ins} {llvm_of_kind(k)} {a[0]}, {b[0]}")
            return (r, k, None)
        if oper in ("+", "*") and elem == "i32" and not self.check:
            # nsw は言語の前提（符号付きオーバーフローなし）。nuw は
            # 「符号なしで見て桁あふれしない」で、負の値が混じると
            # -5 + 5 のような普通の式でも破れる（LLVM が a + 5 == 0 を
            # 常に偽に畳む）。両辺の値域が非負と分かる時だけ付ける。
            # mul にも nsw を付けると、添字 k * 64 の符号拡張が
            # ループの外に出せる（毎回の movslq/sar が消える）。
            ra = self.infer_range(node.args[0])
            rb = self.infer_range(node.args[1])
            nonneg = all(r is not None and r[0] is not None and r[0] >= 0
                         for r in (ra, rb))
            base = "add" if oper == "+" else "mul"
            ins = f"{base} nuw nsw" if nonneg else f"{base} nsw"
        elif oper == "+":
            ins = "add"
        elif oper == "-":
            ins = "sub nsw" if elem == "i32" and not self.check else "sub"
        elif oper == "*":
            ins = "mul"
        elif oper == "/":
            ins = "sdiv" if is_signed(elem) else "udiv"
        elif oper == "%":
            ins = "srem" if is_signed(elem) else "urem"
        else:
            ins = {"&": "and", "|": "or", "^": "xor"}[oper]
        if oper in ("/", "%"):
            self.check_branchless_danger(oper, a, b, k)
        r = self.fresh("arith")
        self.cur.emit(f"  {r} = {ins} {llvm_of_kind(k)} {a[0]}, {b[0]}")
        return (r, k, None)


    # ----- int8積和（maddubs / maddwd / vpdpbusd）と飽和変換 -----
    # 意味論（整数は完全一致が標準。誤差は許さない）:
    #   maddubs(a: vec<u8,N>, b: vec<i8,N>) -> vec<i16,N/2>
    #     ペア積和 a[2i]*b[2i]+a[2i+1]*b[2i+1] を i16 に飽和
    #     （pmaddubsw と同じ。入力範囲が狭ければ飽和は起きない）
    #   maddwd(a: vec<i16,N>, b: vec<i16,N>) -> vec<i32,N/2>
    #     ペア積和（pmaddwd と同じく i32 でラップ）
    #   vpdpbusd(acc: vec<i32,M>, a: vec<u8,4M>, b: vec<i8,4M>)
    #     -> vec<i32,M>: 4要素積和を acc に加算（VNNI。ラップ、飽和なし）
    # 幅が 16/32/64 レーン（i8）で対象機能がある場合は x86 intrinsic を
    # 直接出し、それ以外（--target-features に機能が無い場合含む）は
    # shuffle+拡張の汎用IRで厳密に同じ結果を出すフォールバックにする。
    # target-features 未指定時はビルド機ネイティブ前提（従来の
    # -march=native 運用）として intrinsic を出す。
    def _u64_arg(self, name, val):
        """u64 引数の組み込み（popcnt/ctlz/cttz/bswap/bitrev/
        pext/pdep/bmaskN/addcarry）の引数変換。

        整数は暗黙変換の規則通り（符号付き小整数は符号拡張、
        符号なしはゼロ拡張）で u64 に広げる。浮動小数点は
        暗黙変換エラーにする: 素通しすると fptoui が挟まり、
        負値・NaN・範囲外では poison になる（float vec は
        _bit_unary_vec 側で既にエラーだったのに、スカラーだけ
        通っていた）。値変換なら u64(x)、ビット列なら
        bitcast 経由と明示する。"""
        if val[1] in ("half", "float", "double", "fconst"):
            raise ValueError(
                f"{name} needs u64, got {self._kind_desc(val[1])}; "
                "implicit float -> u64 conversion is not allowed "
                "(write u64(x) for value conversion, or bitcast "
                "for the bit pattern)")
        return self.coerce(val, "i64")

    def _bit_unary_vec(self, name, v):
        """整数 vec のレーンごとのビット演算（cttz/ctlz/popcnt/bswap/
        bitrev）。結果は入力と同じ vec 型（cttz/ctlz はゼロのレーンで
        要素のビット幅）。"""
        elem, n = vec_parts(v[1])
        if elem not in INT_KINDS or elem == "i1":
            raise ValueError(f"{name} needs an integer vec, got {v[1]}")
        bits = INT_KINDS[elem][0]
        if name == "bswap" and bits == 8:
            raise ValueError("bswap needs vec elements of 16 bits or more")
        lt = llvm_of_kind(v[1])
        sfx = f"v{n}i{bits}"
        intr = {"cttz": "cttz", "ctlz": "ctlz", "popcnt": "ctpop",
                "bswap": "bswap", "bitrev": "bitreverse"}[name]
        r = self.fresh(name)
        if name in ("cttz", "ctlz"):
            self.declare(f"declare {lt} @llvm.{intr}.{sfx}({lt}, i1 immarg)")
            self.cur.emit(f"  {r} = call {lt} @llvm.{intr}.{sfx}({lt} {v[0]}, i1 false)")
        else:
            self.declare(f"declare {lt} @llvm.{intr}.{sfx}({lt})")
            self.cur.emit(f"  {r} = call {lt} @llvm.{intr}.{sfx}({lt} {v[0]})")
        return (r, v[1], None)

    def _gen_pext_pdep(self, name, node):
        """pext(x, m) / pdep(x, m): u64 のビット抽出・ビット散布。
        BMI2 があれば pext/pdep 1命令。--target-features を明示して
        bmi2 が無い場合は、同じ結果を返すループ（private 関数）に切り
        替える。"""
        x = self._u64_arg(name, self.gen_expr(node.args[0]))
        m = self._u64_arg(name, self.gen_expr(node.args[1]))
        r = self.fresh(name)
        if self._has_feature("bmi2"):
            self.declare(f"declare i64 @llvm.x86.bmi.{name}.64(i64, i64)")
            self.cur.emit(f"  {r} = call i64 @llvm.x86.bmi.{name}.64(i64 {x[0]}, i64 {m[0]})")
            return (r, "i64", None)
        fn = f"@__dragster_{name}_fallback"
        if name == "pext":
            # m の立っているビットを下から順に見て、x のそのビットを
            # 結果の下から詰める
            hit = "%xm = and i64 %x, %low\n  %on = icmp ne i64 %xm, 0"
            put = "%add = select i1 %on, i64 %bb, i64 0"
        else:
            # x の下位ビットを順に、m の立っているビットの位置へ置く
            hit = "%xm = and i64 %x, %bb\n  %on = icmp ne i64 %xm, 0"
            put = "%add = select i1 %on, i64 %low, i64 0"
        body = (
            f"define private i64 {fn}(i64 %x, i64 %m) nounwind willreturn memory(none) {{\n"
            "entry:\n"
            "  br label %loop\n"
            "loop:\n"
            "  %res = phi i64 [ 0, %entry ], [ %res2, %body ]\n"
            "  %bb = phi i64 [ 1, %entry ], [ %bb2, %body ]\n"
            "  %mm = phi i64 [ %m, %entry ], [ %mm2, %body ]\n"
            "  %done = icmp eq i64 %mm, 0\n"
            "  br i1 %done, label %exit, label %body\n"
            "body:\n"
            "  %neg = sub i64 0, %mm\n"
            "  %low = and i64 %mm, %neg\n"
            f"  {hit}\n"
            f"  {put}\n"
            "  %res2 = or i64 %res, %add\n"
            "  %bb2 = shl i64 %bb, 1\n"
            "  %mm1 = sub i64 %mm, 1\n"
            "  %mm2 = and i64 %mm, %mm1\n"
            "  br label %loop\n"
            "exit:\n"
            "  ret i64 %res\n"
            "}")
        self.declare(body.replace("\\n", "\n"))
        self.cur.emit(f"  {r} = call i64 {fn}(i64 {x[0]}, i64 {m[0]})")
        return (r, "i64", None)

    def _has_feature(self, *names):
        if self.target_features is None:
            # 未指定 = ビルド機ネイティブ前提。intrinsic をそのまま
            # 出すので、IRは -march=native（同一マシン）か
            # --target-features 明示でコンパイルすること。対象機能の
            # ない環境で clang に通すと clang 自体が落ちうる。
            # フォールバックに切り替わるのは --target-features を
            # 明示して機能が無い場合（または _fallback 明示版）だけ。
            self.warnings.add(
                "--target-features unspecified: emitting x86 intrinsics "
                f"({', '.join(names)}) assuming the build machine has "
                "them; compile the IR with -march=native on the same "
                "machine, or pass --target-features=+... explicitly "
                "(without the feature it falls back to generic IR)")
            return True
        feats = set(self.target_features.split(","))
        return any(f"+{n}" in feats for n in names)

    def _shuffle(self, val, indices):
        elem, n = vec_parts(val[1])
        mask = ", ".join(f"i32 {i}" for i in indices)
        r = self.fresh("shuf")
        self.cur.emit(
            f"  {r} = shufflevector {llvm_of_kind(val[1])} {val[0]}, "
            f"{llvm_of_kind(val[1])} poison, <{len(indices)} x i32> "
            f"<{mask}>")
        return (r, f"vec:{elem}:{len(indices)}", None)

    def _vec_binop(self, oper, a, b):
        node = Node("binop", [Node("num", [], 0), Node("num", [], 0)], oper)
        saved = self.gen_expr
        vals = iter([a, b])
        self.gen_expr = lambda n: next(vals)
        try:
            return self.gen_binop(node)
        finally:
            self.gen_expr = saved

    def _maddubs_fallback(self, a, b):
        # i32 で正確に計算してから i16 に飽和（pmaddubsw と完全一致）
        n = vec_parts(a[1])[1]
        ae = self.coerce(self._shuffle(a, list(range(0, n, 2))), "vec:i32:%d" % (n // 2))
        ao = self.coerce(self._shuffle(a, list(range(1, n, 2))), "vec:i32:%d" % (n // 2))
        be = self.coerce(self._shuffle(b, list(range(0, n, 2))), "vec:i32:%d" % (n // 2))
        bo = self.coerce(self._shuffle(b, list(range(1, n, 2))), "vec:i32:%d" % (n // 2))
        ssum = self._vec_binop("+", self._vec_binop("*", ae, be),
                               self._vec_binop("*", ao, bo))
        return self._clamp_vec(ssum, "i16")

    def _maddwd_fallback(self, a, b):
        n = vec_parts(a[1])[1]
        ae = self.coerce(self._shuffle(a, list(range(0, n, 2))), "vec:i32:%d" % (n // 2))
        ao = self.coerce(self._shuffle(a, list(range(1, n, 2))), "vec:i32:%d" % (n // 2))
        be = self.coerce(self._shuffle(b, list(range(0, n, 2))), "vec:i32:%d" % (n // 2))
        bo = self.coerce(self._shuffle(b, list(range(1, n, 2))), "vec:i32:%d" % (n // 2))
        return self._vec_binop("+", self._vec_binop("*", ae, be),
                               self._vec_binop("*", ao, bo))

    def _vpdpbusd_fallback(self, acc, a, b):
        # 4要素ずつ i32 に拡張して積和。飽和なし・ラップで VNNI と一致
        m = vec_parts(acc[1])[1]
        out = acc
        for off in range(4):
            idx = [off + 4 * i for i in range(m)]
            av = self.coerce(self._shuffle(a, idx), f"vec:i32:{m}")
            bv = self.coerce(self._shuffle(b, idx), f"vec:i32:{m}")
            out = self._vec_binop("+", out, self._vec_binop("*", av, bv))
        return out

    def _clamp_vec(self, v, target_elem):
        """vec整数を target_elem の範囲に飽和して変換する。"""
        elem, n = vec_parts(v[1])
        if elem == target_elem:
            return v
        lo, hi = {"i8": (-128, 127), "u8": (0, 255),
                  "i16": (-32768, 32767)}[target_elem]
        work = v
        if elem_bits(elem) < 32:
            work = self.coerce(v, f"vec:i32:{n}")
        k = work[1]
        ty = llvm_of_kind(k)
        # u32 レーンを符号付きで挟むと大きな値が負に見えて0になる
        pairs = (("llvm.umin", hi),) if elem == "u32" else \
            (("llvm.smax", lo), ("llvm.smin", hi))
        for intr, bound in pairs:
            self.declare(f"declare {ty} @{intr}.{intrinsic_suffix(k)}"
                         f"({ty}, {ty})")
            bound_v = self.coerce((str(bound), "const", None), k)
            r = self.fresh("clamp")
            self.cur.emit(f"  {r} = call {ty} @{intr}.{intrinsic_suffix(k)}"
                          f"({ty} {work[0]}, {ty} {bound_v[0]})")
            work = (r, k, None)
        return self.coerce(work, f"vec:{target_elem}:{n}")

    def _clamp_scalar(self, v, target):
        lo, hi = {"i8": (-128, 127), "u8": (0, 255),
                  "i16": (-32768, 32767)}[target]
        work = self.coerce(v, "i64") if v[1] != "const" else v
        if work[1] == "const":
            return (str(max(lo, min(hi, int(work[0])))), target, None)
        for intr, bound in (("llvm.smax", lo), ("llvm.smin", hi)):
            self.declare(f"declare i64 @{intr}.i64(i64, i64)")
            r = self.fresh("clamp")
            self.cur.emit(f"  {r} = call i64 @{intr}.i64"
                          f"(i64 {work[0]}, i64 {bound})")
            work = (r, "i64", None)
        return self.coerce(work, target)

    def gen_int_dot(self, name, node):
        vals = [self.gen_expr(a) for a in node.args]
        if name in ("maddubs", "maddubs_fallback"):
            a, b = vals
            if not (is_vec(a[1]) and is_vec(b[1])):
                raise ValueError("maddubs needs vec<u8,N> and vec<i8,N>")
            ea, na = vec_parts(a[1])
            eb, nb = vec_parts(b[1])
            if ea != "u8" or eb != "i8" or na != nb or na % 2:
                raise ValueError(
                    f"maddubs needs vec<u8,N>/vec<i8,N> (even N), "
                    f"got {a[1]} and {b[1]}")
            intr = {16: ("llvm.x86.ssse3.pmadd.ub.sw.128", ("ssse3",)),
                    32: ("llvm.x86.avx2.pmadd.ub.sw", ("avx2",)),
                    64: ("llvm.x86.avx512.pmaddubs.w.512",
                         ("avx512bw",))}.get(na)
            if name == "maddubs" and intr and self._has_feature(*intr[1]):
                ty_in, ty_out = llvm_of_kind(a[1]), f"<{na // 2} x i16>"
                self.declare(f"declare {ty_out} @{intr[0]}"
                             f"({ty_in}, {ty_in})")
                r = self.fresh("maddubs")
                self.cur.emit(f"  {r} = call {ty_out} @{intr[0]}"
                              f"({ty_in} {a[0]}, {ty_in} {b[0]})")
                return (r, f"vec:i16:{na // 2}", None)
            return self._maddubs_fallback(a, b)
        if name == "vperm":
            # vperm(t, idx): レーン i に t[idx[i] mod N]（レーンをまたぐ
            # 可変並べ替え。下位 log2(N) ビットだけ見る）。符号帳の
            # 番号→値の引き当て用。x86 では vpermd / vpermps / vpermq /
            # vpermw / vpermb 1命令。機能が無い・x86 以外は同じ結果の
            # extractelement / insertelement 列
            t, ix = vals
            if not (is_vec(t[1]) and is_vec(ix[1])):
                raise ValueError(
                    "vperm needs vec<T,N> table and integer vec<_,N> index, "
                    f"got {self._kind_desc(t[1])} and {self._kind_desc(ix[1])}")
            et, nt = vec_parts(t[1])
            ei, ni = vec_parts(ix[1])
            ibits = {"i8": 8, "u8": 8, "i16": 16, "u16": 16, "i32": 32,
                     "u32": 32, "u64": 64, "i64": 64}
            bits = dict(ibits, float=32, double=64)
            if et not in bits or ei not in ibits:
                raise ValueError(
                    f"vperm: table must be an integer/f32/f64 vec and index "
                    f"an integer vec, got {self._kind_desc(t[1])} and "
                    f"{self._kind_desc(ix[1])}")
            if bits[et] != ibits[ei] or nt != ni:
                raise ValueError(
                    f"vperm: table and index need the same lane width and "
                    f"lane count, got {self._kind_desc(t[1])} and "
                    f"{self._kind_desc(ix[1])}")
            if nt & (nt - 1) or nt < 2:
                raise ValueError(f"vperm: lane count must be a power of 2 (>=2), got {nt}")
            fl = et in ("float", "double")
            key = (bits[et], nt, fl)
            intr = {
                (32, 16, False): ("llvm.x86.avx512.permvar.si.512", ("avx512f",)),
                (32, 16, True): ("llvm.x86.avx512.permvar.sf.512", ("avx512f",)),
                (32, 8, False): ("llvm.x86.avx2.permd", ("avx2",)),
                (32, 8, True): ("llvm.x86.avx2.permps", ("avx2",)),
                (64, 8, False): ("llvm.x86.avx512.permvar.di.512", ("avx512f",)),
                (64, 8, True): ("llvm.x86.avx512.permvar.df.512", ("avx512f",)),
                (16, 32, False): ("llvm.x86.avx512.permvar.hi.512", ("avx512bw",)),
                (16, 16, False): ("llvm.x86.avx512.permvar.hi.256", ("avx512bw", "avx512vl")),
                (16, 8, False): ("llvm.x86.avx512.permvar.hi.128", ("avx512bw", "avx512vl")),
                (8, 64, False): ("llvm.x86.avx512.permvar.qi.512", ("avx512vbmi",)),
                (8, 32, False): ("llvm.x86.avx512.permvar.qi.256", ("avx512vbmi", "avx512vl")),
                (8, 16, False): ("llvm.x86.avx512.permvar.qi.128", ("avx512vbmi", "avx512vl")),
            }.get(key)
            ty = llvm_of_kind(t[1])
            ity = llvm_of_kind(ix[1])
            if intr and self.gpu_kind is None \
                    and all(self._has_feature(f) for f in intr[1]):
                self.declare(f"declare {ty} @{intr[0]}({ty}, {ity})")
                r = self.fresh("vperm")
                self.cur.emit(f"  {r} = call {ty} @{intr[0]}"
                              f"({ty} {t[0]}, {ity} {ix[0]})")
                return (r, t[1], None)
            # 汎用IR: 各レーンで idx & (N-1) を取り出して並べる
            ie = f"i{ibits[ei]}"
            el = ty[ty.index("x ") + 2:-1]
            cur = "poison"
            for i in range(nt):
                a = self.fresh("vpi")
                self.cur.emit(f"  {a} = extractelement {ity} {ix[0]}, i32 {i}")
                m = self.fresh("vpm")
                self.cur.emit(f"  {m} = and {ie} {a}, {nt - 1}")
                v = self.fresh("vpv")
                self.cur.emit(f"  {v} = extractelement {ty} {t[0]}, {ie} {m}")
                nxt = self.fresh("vpo")
                self.cur.emit(f"  {nxt} = insertelement {ty} {cur}, {el} {v}, i32 {i}")
                cur = nxt
            return (cur, t[1], None)
        if name == "maddwd":
            a, b = vals
            if not (is_vec(a[1]) and is_vec(b[1])):
                raise ValueError("maddwd needs vec<i16,N> x2")
            ea, na = vec_parts(a[1])
            eb, nb = vec_parts(b[1])
            if ea != "i16" or eb != "i16" or na != nb or na % 2:
                raise ValueError(
                    f"maddwd needs vec<i16,N> x2 (even N), "
                    f"got {a[1]} and {b[1]}")
            intr = {8: ("llvm.x86.sse2.pmadd.wd", ("sse2",)),
                    16: ("llvm.x86.avx2.pmadd.wd", ("avx2",)),
                    32: ("llvm.x86.avx512.pmaddw.d.512",
                         ("avx512bw",))}.get(na)
            if intr and self._has_feature(*intr[1]):
                ty_in, ty_out = llvm_of_kind(a[1]), f"<{na // 2} x i32>"
                self.declare(f"declare {ty_out} @{intr[0]}"
                             f"({ty_in}, {ty_in})")
                r = self.fresh("maddwd")
                self.cur.emit(f"  {r} = call {ty_out} @{intr[0]}"
                              f"({ty_in} {a[0]}, {ty_in} {b[0]})")
                return (r, f"vec:i32:{na // 2}", None)
            return self._maddwd_fallback(a, b)
        if name in ("vpdpbusd", "vpdpbusd_fallback"):
            acc, a, b = vals
            if not all(is_vec(v[1]) for v in vals):
                raise ValueError(
                    "vpdpbusd needs vec<i32,M>, vec<u8,4M>, vec<i8,4M>")
            eacc, m = vec_parts(acc[1])
            ea, na = vec_parts(a[1])
            eb, nb = vec_parts(b[1])
            if eacc != "i32" or ea != "u8" or eb != "i8" \
                    or na != 4 * m or nb != 4 * m:
                raise ValueError(
                    f"vpdpbusd needs vec<i32,M>/vec<u8,4M>/vec<i8,4M>, "
                    f"got {acc[1]}, {a[1]}, {b[1]}")
            intr = {16: "llvm.x86.avx512.vpdpbusd.128",
                    32: "llvm.x86.avx512.vpdpbusd.256",
                    64: "llvm.x86.avx512.vpdpbusd.512"}.get(na)
            if name == "vpdpbusd" and intr and self._has_feature(
                    "avx512vnni", "avxvnni"):
                ty_acc = llvm_of_kind(acc[1])
                ty_in = llvm_of_kind(a[1])
                ia, ib = a[0], b[0]
                if self.llvm_version < VNNI_I8_MIN_LLVM_VERSION:
                    # LLVM 19 以前の VNNI intrinsic は入力も <M x i32>。
                    # 新しい形（<4M x i8>）で宣言すると、同じ LTO リンクで
                    # C/C++ 側が同じ intrinsic を使ったときに宣言が衝突し、
                    # 片方が「.renamed」の未定義シンボルになってリンクが落ちる。
                    ty_in = ty_acc
                    ia, ib = self.fresh("vnni.a"), self.fresh("vnni.b")
                    self.cur.emit(f"  {ia} = bitcast {llvm_of_kind(a[1])} {a[0]} to {ty_acc}")
                    self.cur.emit(f"  {ib} = bitcast {llvm_of_kind(b[1])} {b[0]} to {ty_acc}")
                self.declare(f"declare {ty_acc} @{intr}"
                             f"({ty_acc}, {ty_in}, {ty_in})")
                r = self.fresh("vpdpbusd")
                self.cur.emit(f"  {r} = call {ty_acc} @{intr}"
                              f"({ty_acc} {acc[0]}, {ty_in} {ia}, "
                              f"{ty_in} {ib})")
                return (r, acc[1], None)
            return self._vpdpbusd_fallback(acc, a, b)
        raise ValueError(f"unknown int dot {name}")

    # ----- bitcast（同ビット幅の読み替え） -----
    # Dragster自身では書けず、型検査をコンパイラが持つ必要がある
    # 汎用部品なので本体組み込み。値変換（キャスト）とは別物で、
    # ビット列はそのまま、型だけが変わる。同ビット幅のみ許可し、
    # 幅が違う場合は行番号付きエラー（拡幅・縮小はキャスト/clamp_*）。
    # broadcast は専用組み込みを持たない: スカラーの vec 代入
    # （kv: vec<i32,16> = key）が全レーン複製になり、機械語では
    # vpbroadcastd / vbroadcastss 1命令に畳まれるため。
    @staticmethod
    def _kind_desc(kind):
        if is_struct_kind(kind):
            return struct_kind_name(kind)
        if is_vec(kind):
            elem, n = vec_parts(kind)
            return f"vec<{Codegen._kind_desc(elem)},{n}>"
        if is_ptr_kind(kind):
            return f"ptr<{Codegen._kind_desc(kind[len('ptr_'):])}>"
        return {"i64": "u64", "half": "f16", "float": "f32", "double": "f64",
                "pair": "tuple", "pair_i64": "tuple",
                "const": "integer literal",
                "fconst": "float literal"}.get(kind, kind)

    @staticmethod
    def _ptr_mismatch(val_kind, target_kind, what):
        """ptr 要素型不一致の案内付きエラー（全経路共通の文面）。"""
        return ValueError(
            f"ptr element type mismatch in {what}: "
            f"{Codegen._kind_desc(val_kind)} vs "
            f"{Codegen._kind_desc(target_kind)} "
            "(ptr element types must match exactly; there is no "
            "implicit reinterpretation -- declare the matching "
            "ptr<elem> or copy through a matching buffer)")

    @staticmethod
    def _kind_total_bits(kind):
        if is_vec(kind):
            elem, n = vec_parts(kind)
            return elem_bits(elem) * n
        return elem_bits(kind)

    def gen_bitcast(self, node):
        ty = node.value
        line = node.line or 0
        scalar_kinds = ("i8", "u8", "i16", "u16", "i32", "u32",
                        "u64", "f16", "f32", "f64")
        if ty.kind == "vec":
            if ty.elem.kind not in scalar_kinds or ty.elem.attrs:
                raise ValueError(
                    f"line {line}: bitcast target element must be a "
                    f"numeric scalar type, got vec<{ty.elem.kind},...>")
        elif ty.kind not in scalar_kinds or ty.attrs:
            raise ValueError(
                f"line {line}: bitcast target must be a numeric scalar "
                f"or vec type, got {ty.kind} "
                "(range/ptr/array types are not bitcast targets; "
                "bitcast to i32 etc. first, then assign)")
        target = self.kind_of(ty)
        target_bits = self._kind_total_bits(target)
        v = self.gen_expr(node.args[0])
        kind = v[1]
        if kind in ("const", "fconst"):
            return self._bitcast_literal(v, target, target_bits, line)
        elem = vec_parts(kind)[0] if is_vec(kind) else kind
        if elem not in tuple(INT_KINDS) + ("half", "float", "double"):
            raise ValueError(
                f"line {line}: bitcast source must be a numeric scalar "
                f"or vec, got {self._kind_desc(kind)}")
        src_bits = self._kind_total_bits(kind)
        if src_bits != target_bits:
            raise ValueError(
                f"line {line}: bitcast width mismatch: "
                f"{self._kind_desc(kind)} is {src_bits} bits, "
                f"{self._kind_desc(target)} is {target_bits} bits "
                "(bitcast only reinterprets same-width bits; "
                "use a cast or clamp_* to change width)")
        if llvm_of_kind(kind) == llvm_of_kind(target):
            # 同幅・符号違いのみ: 命令なしの読み替え
            return (v[0], target, None)
        r = self.fresh("bitcast")
        self.cur.emit(f"  {r} = bitcast {llvm_of_kind(kind)} {v[0]} "
                      f"to {llvm_of_kind(target)}")
        return (r, target, None)

    def _bitcast_literal(self, v, target, target_bits, line):
        # リテラルは幅を持たないので対象幅で実体化する。
        # ただし対象幅に収まらない値は黙って切り捨てない。
        if v[1] == "const":
            val = int(v[0])
            if val == 0:
                return ("zeroinitializer", target, None)
            if target_bits not in (8, 16, 32, 64):
                raise ValueError(
                    f"line {line}: bitcast of an integer literal to "
                    f"{self._kind_desc(target)} ({target_bits} bits) "
                    "is not supported; bitcast a variable instead")
            if not (-(1 << (target_bits - 1)) <= val
                    < (1 << target_bits)):
                raise ValueError(
                    f"line {line}: integer literal {val} does not fit "
                    f"in {target_bits} bits for bitcast to "
                    f"{self._kind_desc(target)}")
            signed = ((val + (1 << (target_bits - 1)))
                      % (1 << target_bits)) - (1 << (target_bits - 1))
            src = {8: "i8", 16: "i16", 32: "i32", 64: "i64"}[target_bits]
            ssa = str(signed)
        else:
            val = float(v[0])
            if val == 0.0:
                return ("zeroinitializer", target, None)
            if target_bits not in (16, 32, 64):
                raise ValueError(
                    f"line {line}: bitcast of a float literal to "
                    f"{self._kind_desc(target)} ({target_bits} bits) "
                    "is not supported; bitcast a variable instead")
            src = {16: "half", 32: "float", 64: "double"}[target_bits]
            ssa = fmt_float(val, src)
        if llvm_of_kind(src) == llvm_of_kind(target):
            return (ssa, target, None)
        r = self.fresh("bitcast")
        self.cur.emit(f"  {r} = bitcast {llvm_of_kind(src)} {ssa} "
                      f"to {llvm_of_kind(target)}")
        return (r, target, None)

    def gen_string_literal(self, node):
        """文字列リテラル: 終端0付き読み取り専用 u8 配列の静的定数。

        実行時命令は増えない（アドレスが定数になるだけ）。
        同内容のリテラルは1つの定数を共有する。書き込みは
        readonly 前提でコンパイルエラー。--check では終端0を
        含む長さで境界検査する。
        """
        data = node.value + b"\x00"
        symbol = self.string_globals.get(data)
        if symbol is None:
            symbol = f".str.{len(self.string_globals)}"
            self.string_globals[data] = symbol
            esc = "".join(
                chr(b) if 0x20 <= b < 0x7f and chr(b) not in '"\\'
                else f"\\{b:02X}" for b in data)
            self.globals.append(
                f'@{symbol} = private unnamed_addr constant '
                f'[{len(data)} x i8] c"{esc}", align 1')
        scope = f"str:{symbol}"
        self.ptr_scope_attrs[scope] = {"readonly"}
        self.ptr_extents[f"@{symbol}"] = (len(data), 0)
        return (f"@{symbol}", "ptr_u8", scope)

    def gen_struct_lit(self, node):
        """Point{1, 2} / Point{x: 1, y: 2} / Point{}（全0）。

        insertvalue の連鎖になる（定数フィールドは LLVM が畳む。
        ヒープ確保・初期化ランタイムは無い）。
        """
        sname, names = node.value
        fields = self.struct_fields(sname)
        kind = f"struct:{sname}"
        if not node.args:
            return ("zeroinitializer", kind, {})
        if names is not None:
            if len(names) != len(set(names)):
                raise ValueError(
                    f"struct literal {sname}{{...}} has a duplicate "
                    "field")
            by_name = dict(zip(names, node.args))
            missing = [fn for fn, _ in fields if fn not in by_name]
            extra = [n for n in names
                     if n not in {fn for fn, _ in fields}]
            if extra:
                raise ValueError(
                    f"struct {sname} has no field {extra[0]!r} "
                    f"(fields: {', '.join(fn for fn, _ in fields)})")
            if missing:
                raise ValueError(
                    f"struct literal {sname}{{...}} is missing "
                    f"field(s): {', '.join(missing)} "
                    f"(use {sname}{{}} for all-zero)")
            arg_nodes = [by_name[fn] for fn, _ in fields]
        else:
            if len(node.args) != len(fields):
                raise ValueError(
                    f"struct literal {sname}{{...}} needs "
                    f"{len(fields)} values "
                    f"({', '.join(fn for fn, _ in fields)}), "
                    f"got {len(node.args)}")
            arg_nodes = node.args
        cur = ("poison", kind, {})
        for i, ((fname, fty), arg_node) in enumerate(
                zip(fields, arg_nodes)):
            v = self.gen_expr(arg_node)
            v = self.convert_for_assignment(
                f"{sname}.{fname}", v, arg_node, fty, decl=True)
            r = self.fresh(sname.lower())
            self.cur.emit(
                f"  {r} = insertvalue {llvm_of_kind(kind)} {cur[0]}, "
                f"{llvm_of_kind(v[1])} {v[0]}, {i}")
            scopes = dict(cur[2])
            if v[2] is not None:
                scopes[fname] = v[2]
            cur = (r, kind, scopes)
        return cur

    def assign_lvalue(self, lhs, val, rhs_node=None):
        """左辺（var / field / index）へ値 val を入れる。

        field は insertvalue で組み直して基底へ再帰代入する
        （値型なのでコピーはレジスタ上の組み立てだけ。
        pts[i].x = v は load -> insertvalue -> store）。
        """
        if lhs.op == "var":
            if lhs.value.startswith("tune_") \
                    and lhs.value[5:] in self.tune_knobs \
                    or lhs.value in self.consts:
                raise ValueError(
                    f"cannot write to constant {lhs.value}")
            if self._is_static_buffer(lhs.value):
                raise ValueError(
                    f"cannot assign to static buffer {lhs.value} "
                    f"(write elements with {lhs.value}[i] = ...; "
                    "the name itself is the decayed pointer)")
            val = self.convert_for_assignment(
                lhs.value, val, rhs_node,
                self.var_types.get(lhs.value))
            self.env[lhs.value] = val
            return
        if lhs.op == "field":
            soa = self._soa_static(lhs.args[0])
            if soa is not None:
                # ps[i].x = v: x配列へ直接store
                name, ty, idx_node = soa
                idx = self._soa_index(name, ty, idx_node)
                addr, elem, scope, fty = self._soa_field_addr(
                    name, ty, idx, lhs.value)
                val = self.convert_for_assignment(
                    f"{ty.elem.name}.{lhs.value}", val, rhs_node, fty)
                sc, na = self.alias_meta(scope)
                self.cur.emit(
                    f"  store {llvm_of_kind(elem)} {val[0]}, "
                    f"ptr {addr}, align {self.align_of_kind(elem)}, "
                    f"!alias.scope !{sc}, !noalias !{na}")
                return
            base = self.gen_expr(lhs.args[0])
            if not is_struct_kind(base[1]):
                raise ValueError(
                    f"field assignment .{lhs.value} on "
                    f"{self._kind_desc(base[1])}, not a struct")
            sname = struct_kind_name(base[1])
            idx, fty = self.struct_field(sname, lhs.value)
            val = self.convert_for_assignment(
                f"{sname}.{lhs.value}", val, rhs_node, fty)
            r = self.fresh(lhs.value + ".ins")
            self.cur.emit(
                f"  {r} = insertvalue {llvm_of_kind(base[1])} "
                f"{base[0]}, {llvm_of_kind(val[1])} {val[0]}, {idx}")
            scopes = dict(base[2]) if isinstance(base[2], dict) else {}
            if val[2] is not None:
                scopes[lhs.value] = val[2]
            else:
                scopes.pop(lhs.value, None)
            self.assign_lvalue(lhs.args[0], (r, base[1], scopes),
                               rhs_node)
            return
        if lhs.op == "index":
            soa = self._soa_static(lhs)
            if soa is not None:
                # ps[i] = Particle{...}: フィールド配列へ散らしてstore
                name, ty, idx_node = soa
                kind = f"struct:{ty.elem.name}"
                if val[1] != kind:
                    raise ValueError(
                        f"cannot assign {self._kind_desc(val[1])} to "
                        f"{name}[i] of type {ty.elem.name} "
                        "(structs only assign to the same struct type)")
                idx = self._soa_index(name, ty, idx_node)
                for fi, (fname, fty) in enumerate(
                        self._soa_fields(ty)):
                    addr, elem, scope, _fty = self._soa_field_addr(
                        name, ty, idx, fname)
                    fv = self.fresh("soa.st." + fname)
                    self.cur.emit(
                        f"  {fv} = extractvalue {llvm_of_kind(kind)} "
                        f"{val[0]}, {fi}")
                    sc, na = self.alias_meta(scope)
                    self.cur.emit(
                        f"  store {llvm_of_kind(elem)} {fv}, "
                        f"ptr {addr}, "
                        f"align {self.align_of_kind(elem)}, "
                        f"!alias.scope !{sc}, !noalias !{na}")
                return
            addr, elem, scope = self.gen_addr(lhs, write=True)
            elem_ty = getattr(self, "_addr_elem_ty", None)
            val = self.convert_for_assignment(
                "element of " + self._expr_name(lhs), val,
                rhs_node, elem_ty) if elem_ty is not None else \
                self.coerce_checked(val, elem, rhs_node, None,
                                    "store to array/pointer element")
            sc, na = self.alias_meta(scope)
            self.cur.emit(
                f"  store {llvm_of_kind(elem)} {val[0]}, ptr {addr}, "
                f"align {self.align_of_kind(elem)}, "
                f"!alias.scope !{sc}, !noalias !{na}")
            return
        raise ValueError(f"cannot assign to {lhs.op}")

    def _variadic_arg_str(self, name, v):
        """可変長引数の C 既定昇格後の IR 引数文字列。"""
        kind = v[1]
        if kind.startswith("ptr"):
            return f"ptr {v[0]}"
        if kind == "fconst" or kind == "float":
            v = self.coerce(v, "double")
            return f"double {v[0]}"
        if kind == "const":
            n = int(v[0])
            ty = "i32" if -(1 << 31) <= n < (1 << 31) else "i64"
            return f"{ty} {n}"
        if kind == "i1" or (kind in INT_KINDS
                            and elem_bits(kind) < 32):
            v = self.coerce(v, "i32")
            return f"i32 {v[0]}"
        if kind in INT_KINDS or kind == "double":
            return f"{llvm_of_kind(kind)} {v[0]}"
        raise ValueError(
            f"{name}: variadic argument must be a scalar or ptr, "
            f"got {kind}")

    def _gen_pack_args(self, name, node, write):
        """vcompress / vexpand 共通の引数検査（対で同じ作法にする）。

        (ptr, index, cond, vec) の形・要素型・レーン数・cond が比較
        結果であること・readonly/writeonly 前提をここで一括検査する。
        write=True は書き込み（vcompress）、False は読み取り（vexpand）。
        """
        if len(node.args) != 4:
            raise ValueError(f"{name} needs (ptr, index, cond, vec)")
        p = self.gen_expr(node.args[0])
        if not is_ptr_kind(p[1]):
            raise ValueError(
                f"{name} needs ptr, got {self._kind_desc(p[1])}")
        elem = p[1].removeprefix("ptr_")
        if elem not in tuple(INT_KINDS) + ("half", "float", "double"):
            raise ValueError(
                f"{name} needs a ptr to a numeric scalar, got "
                f"{self._kind_desc(p[1])}")
        idx = self.coerce_checked(self.gen_expr(node.args[1]), "i32",
                                  node.args[1], None, "index")[0]
        cond = self.gen_expr(node.args[2])
        if not is_vec(cond[1]) or vec_parts(cond[1])[0] != "i1":
            raise ValueError(
                f"{name} needs vec comparison result as cond, "
                f"got {cond[1]}")
        n = vec_parts(cond[1])[1]
        if n > 64:
            raise ValueError(f"{name} supports at most 64 lanes")
        v = self.gen_expr(node.args[3])
        if not is_vec(v[1]):
            raise ValueError(f"{name} needs vec value")
        if vec_parts(v[1]) != (elem, n):
            raise ValueError(
                f"{name} element/lane mismatch: ptr elem {elem} "
                f"and cond {n} lanes vs {v[1]} (implicit narrowing/"
                f"sign change is not allowed; convert the vector "
                f"explicitly first)")
        self.check_ptr_access(node.args[0], p[2], write, name)
        return p, elem, idx, cond, n, v

    def _mask_popcount_i32(self, name, cond, n):
        """cond の真レーン数（マスクの popcount）を i32 で返す SSA。"""
        mask = self.fresh(f"{name}.mask")
        self.cur.emit(f"  {mask} = bitcast <{n} x i1> {cond[0]} to i{n}")
        if n != 64:
            ext = self.fresh(f"{name}.mask.ext")
            self.cur.emit(f"  {ext} = zext i{n} {mask} to i64")
            mask = ext
        self.declare("declare i64 @llvm.ctpop.i64(i64)")
        cnt64 = self.fresh(f"{name}.cnt64")
        self.cur.emit(f"  {cnt64} = call i64 @llvm.ctpop.i64(i64 {mask})")
        cnt = self.fresh(f"{name}.cnt")
        self.cur.emit(f"  {cnt} = trunc i64 {cnt64} to i32")
        return cnt

    def _check_pack_extent(self, name, p, idx, cnt, write):
        """--check: extent が分かれば終端まで範囲内か検査する。

        書き込み（vcompress）は実長内のみ（詰め物への書き込みは前提
        違反）。読み取り（vexpand）は vload と同じく詰め物まで読める
        （確保済みゼロ領域。ただし詰まった列が詰め物に食い込む読みは
        ゼロを値として拾うので、意味的には書き手の責任）。
        """
        if not self.check:
            return
        extent = self.ptr_extents.get(p[0])
        if extent is None:
            return
        size, padded = extent
        limit = size if write else size + padded
        self.check_range(idx, 0, limit, f"{name} index")
        end = self.fresh(f"{name}.end")
        self.cur.emit(f"  {end} = add i32 {idx}, {cnt}")
        what = (f"{name} end (size={size})" if write else
                f"{name} end (size={size}, padded={padded})")
        self.check_range(end, 0, limit, what)

    def gen_call(self, node):
        name = node.value
        # 組み込みの引数個数はここで一括検査する。個数が違うと
        # node.args[0] 等で IndexError になる／余分な引数が黙って
        # 無視される経路があった（ユーザー関数は signatures 側で
        # 検査済み）。min/max だけ可変長（1個以上、1個は恒等）。
        _arity = {
            **{n: 1 for n in (
                "u64", "i32", "f16", "f32", "f64", "i8", "u8", "i16", "u16",
                "local_id", "group_id", "sqrt", "rsqrt",
                "u32", "hsum", "hmin", "hmax", "vmask", "cttz",
                "clamp_i8", "clamp_u8", "clamp_i16",
                "popcnt", "ctlz", "bswap", "bitrev")},
            **{n: 2 for n in (
                "vload", "prefetch", "maddubs", "maddubs_fallback",
                "maddwd", "vperm", "pext", "pdep")},
            **{n: 0 for n in ("barrier", "dragster_pool_sleep")},
            **{n: 3 for n in (
                "wmma",
                "clamp", "fma", "vstore", "vstore_nt", "vpdpbusd",
                "prefetch_range",
                "vpdpbusd_fallback", "addcarry")},
            **{n: 4 for n in ("vcompress", "vexpand")},
        }
        if re.fullmatch(r"vload\d+", name):
            _arity[name] = 2
        if re.fullmatch(r"bmask(8|16|32|64)", name):
            _arity[name] = 1
        if name in _arity and len(node.args) != _arity[name]:
            raise ValueError(
                f"{name}: expected {_arity[name]} args, "
                f"got {len(node.args)}")
        if name in ("min", "max") and not node.args:
            raise ValueError(f"{name}: expected at least 1 arg, got 0")
        if name in ("u64", "i32", "f16", "f32", "f64", "i8", "u8", "i16",
                    "u16", "u32"):
            target = {"u64": "i64", "i32": "i32", "f16": "half",
                      "f32": "float", "f64": "double"}.get(name, name)
            return self.coerce(self.gen_expr(node.args[0]), target)
        if name == "dragster_pool_sleep":
            loc = _loc(node.file, node.line)
            if self.gpu_kind is not None:
                raise ValueError(
                    f"{loc}: dragster_pool_sleep() is a host "
                    "thread-pool function, not available in GPU "
                    "kernels")
            if _is_windows_triple(self.target_triple):
                raise ValueError(
                    f"{loc}: dragster_pool_sleep() is not "
                    f"supported on Windows targets "
                    f"({self.target_triple}): the thread pool "
                    "needs pthread")
            # 既定では internal 関数を呼び、外には見せない。
            # --export-pool-sleep 指定時はその名前の export 関数を
            # 呼ぶ（実装は1つ）。@parallel が無いモジュールでも
            # 呼べるようプールを出す（フラグが立つだけで無害）。
            self.pool_sleep_used = True
            self.used_parallel = True
            _target = self.export_pool_sleep or "dragster.pool.sleep"
            self.cur.emit(f"  call void @{_target}()")
            return (None, "void", None)
        if name in ("local_id", "group_id", "barrier"):
            loc = _loc(node.file, node.line)
            if self.gpu_kind is None:
                raise ValueError(
                    f"{loc}: {name}() needs a GPU target triple "
                    "(amdgcn-amd-amdhsa or nvptx64-nvidia-cuda)")
            if name == "barrier":
                if self.gpu_kind == "amdgpu":
                    self.declare(
                        "declare void @llvm.amdgcn.s.barrier()")
                    self.cur.emit(
                        '  fence syncscope("workgroup") release')
                    self.cur.emit("  call void @llvm.amdgcn.s.barrier()")
                    self.cur.emit(
                        '  fence syncscope("workgroup") acquire')
                else:
                    self.declare("declare void @llvm.nvvm.barrier0()")
                    self.cur.emit("  call void @llvm.nvvm.barrier0()")
                return (None, "void", None)
            dim = eval_const_expr(node.args[0], dict(self.consts))
            if dim not in (0, 1, 2):
                raise ValueError(
                    f"{loc}: {name}(d) dimension must be a constant "
                    f"0, 1, or 2, got {dim!r}")
            axis = "xyz"[dim]
            if self.gpu_kind == "amdgpu":
                intr = ("llvm.amdgcn.workitem.id." if name == "local_id"
                        else "llvm.amdgcn.workgroup.id.") + axis
            else:
                intr = ("llvm.nvvm.read.ptx.sreg.tid."
                        if name == "local_id" else
                        "llvm.nvvm.read.ptx.sreg.ctaid.") + axis
            self.declare(f"declare i32 @{intr}()")
            r = self.fresh(name)
            self.cur.emit(f"  {r} = call i32 @{intr}()")
            return (r, "i32", None)
        if name == "wmma":
            loc = _loc(node.file, node.line)
            if self.gpu_kind != "amdgpu" or self.target_cpu != "gfx1201":
                raise ValueError(
                    f"{loc}: wmma needs AMD gfx1201 "
                    "(--target-triple=amdgcn-amd-amdhsa "
                    "--target-cpu=gfx1201), got "
                    f"{self.target_triple or '(none)'} / "
                    f"{self.target_cpu or '(none)'}")
            if not self.kernel_group_size or \
                    self.kernel_group_size % 32:
                raise ValueError(
                    f"{loc}: wmma needs @group(N) with N a multiple "
                    f"of 32 (wave32), got {self.kernel_group_size}")
            vals = [self.gen_expr(a) for a in node.args]
            want = ("vec:half:8", "vec:half:8", "vec:float:8")
            if tuple(v[1] for v in vals) != want:
                raise ValueError(
                    f"{loc}: wmma(a, b, c) needs vec<f16,8>, "
                    "vec<f16,8>, vec<f32,8>, got " +
                    ", ".join(self._kind_desc(v[1]) for v in vals))
            intr = ("llvm.amdgcn.wmma.f32.16x16x16.f16"
                    ".v8f32.v8f16")
            self.declare(
                f"declare <8 x float> @{intr}"
                "(<8 x half>, <8 x half>, <8 x float>)")
            r = self.fresh("wmma")
            self.cur.emit(
                f"  {r} = call <8 x float> @{intr}"
                f"(<8 x half> {vals[0][0]}, <8 x half> {vals[1][0]}, "
                f"<8 x float> {vals[2][0]})")
            return (r, "vec:float:8", None)
        if name in ("sqrt", "rsqrt"):
            loc = _loc(node.file, node.line)
            if name == "rsqrt" and not (
                    self.gpu_kind == "amdgpu"
                    and self.target_cpu == "gfx1201"):
                raise ValueError(
                    f"{loc}: rsqrt needs AMD gfx1201 "
                    "(--target-triple=amdgcn-amd-amdhsa "
                    "--target-cpu=gfx1201), got "
                    f"{self.target_triple or '(none)'} / "
                    f"{self.target_cpu or '(none)'}")
            v = self.gen_expr(node.args[0])
            if v[1] not in ("float", "fconst"):
                raise ValueError(
                    f"{loc}: {name}(x) needs f32, got "
                    f"{self._kind_desc(v[1])}")
            v = self.coerce(v, "float")
            intr = "llvm.sqrt.f32" if name == "sqrt" \
                else "llvm.amdgcn.rsq.f32"
            self.declare(f"declare float @{intr}(float)")
            r = self.fresh(name)
            self.cur.emit(f"  {r} = call{self.fm()} float @{intr}"
                          f"(float {v[0]})")
            return (r, "float", None)
        if name in ("min", "max"):
            vals = [self.gen_expr(a) for a in node.args]
            if any(is_ptr_kind(v[1]) for v in vals):
                raise ValueError(
                    f"{name} does not take ptrs; write "
                    f"a < b ? a : b (same element type) instead")
            k = vals[0][1]
            for v in vals[1:]:
                k = self.common_kind(k, v[1])
            if is_mask_kind(k):
                # min(m) 単独。min(m, m) が vec<i32,N> へ昇格する
                # のと揃える（そのまま intrinsic_suffix に渡すと
                # KeyError 'i1' で落ちていた）。
                k = f"vec:i32:{vec_parts(k)[1]}"
            vals = [self.coerce(v, k) for v in vals]
            elem = vec_parts(k)[0] if is_vec(k) else k
            if elem in ("half", "float", "double"):
                intrinsic = "llvm.minnum" if name == "min" else "llvm.maxnum"
            elif is_signed(elem):
                intrinsic = "llvm.smin" if name == "min" else "llvm.smax"
            else:
                intrinsic = "llvm.umin" if name == "min" else "llvm.umax"
            ty = llvm_of_kind(k)
            if len(vals) > 1:
                self.declare(f"declare {ty} @{intrinsic}.{intrinsic_suffix(k)}({ty}, {ty})")
            acc = vals[0][0]
            for v in vals[1:]:
                r = self.fresh(name)
                self.cur.emit(f"  {r} = call{self.fm() if elem in ('half', 'float', 'double') else ''} "
                              f"{ty} @{intrinsic}.{intrinsic_suffix(k)}"
                              f"({ty} {acc}, {ty} {v[0]})")
                acc = r
            return (acc, k, None)
        if name == "clamp":
            # NaN を通す float clamp。min/max (minnum/maxnum) の合成
            # だと NaN がもう一方に置き換わって消えるので、NaN 伝播
            # する llvm.maximum / llvm.minimum を使う（x が NaN なら
            # NaN、lo/hi が NaN でも NaN）。fast-math フラグは付け
            # ない（nnan 前提で NaN 伝播を消させないため）。
            loc = _loc(node.file, node.line)
            vals = [self.gen_expr(a) for a in node.args]
            # 負のリテラル (-128.0) は単項マイナスで f32 へ昇格して
            # いるが、リテラルとして相手の型 (f16 等) に合わせる
            # (宣言 y: f16 = -128.0 と同じ扱い。min/max の既存挙動は
            # 変えない)。
            kinds = []
            for a, v in zip(node.args, vals):
                if a.op == "unary" and a.value == "-" and \
                        a.args[0].op in ("fnum", "num"):
                    kinds.append("fconst" if a.args[0].op == "fnum"
                                 else "const")
                else:
                    kinds.append(v[1])
            for v, kind in zip(vals, kinds):
                elem = vec_parts(kind)[0] if is_vec(kind) else kind
                if elem not in ("half", "float", "const", "fconst"):
                    raise ValueError(
                        f"{loc}: clamp(x, lo, hi) needs f32/f16 "
                        f"(or vec of them), got "
                        f"{self._kind_desc(v[1])} (integer saturation "
                        "is clamp_i8/clamp_u8/clamp_i16)")
            try:
                k = kinds[0]
                for kind in kinds[1:]:
                    k = self.common_kind(k, kind)
            except ValueError as e:
                raise ValueError(f"{loc}: clamp: {e}") from None
            if k in ("const", "fconst"):
                k = "float"
            vals = [self.coerce(v, k) for v in vals]
            ty = llvm_of_kind(k)
            suffix = intrinsic_suffix(k)
            acc = vals[0][0]
            for intr, v in (("llvm.maximum", vals[1]),
                            ("llvm.minimum", vals[2])):
                self.declare(
                    f"declare {ty} @{intr}.{suffix}({ty}, {ty})")
                r = self.fresh("clamp")
                self.cur.emit(
                    f"  {r} = call {ty} @{intr}.{suffix}"
                    f"({ty} {acc}, {ty} {v[0]})")
                acc = r
            return (acc, k, None)
        if name == "fma":
            vals = [self.gen_expr(a) for a in node.args]
            k = vals[0][1]
            for v in vals[1:]:
                k = self.common_kind(k, v[1])
            elem = vec_parts(k)[0] if is_vec(k) else k
            if elem not in ("half", "float", "double"):
                raise ValueError("fma needs f16, f32, or f64")
            vals = [self.coerce(v, k) for v in vals]
            ty = llvm_of_kind(k)
            self.declare(f"declare {ty} @llvm.fma.{intrinsic_suffix(k)}"
                         f"({ty}, {ty}, {ty})")
            r = self.fresh("fma")
            self.cur.emit(f"  {r} = call{self.fm()} {ty} "
                          f"@llvm.fma.{intrinsic_suffix(k)}"
                          f"({ty} {vals[0][0]}, {ty} {vals[1][0]}, {ty} {vals[2][0]})")
            return (r, k, None)
        if name in ("hsum", "hmin", "hmax"):
            v = self.gen_expr(node.args[0])
            if not is_vec(v[1]):
                raise ValueError(f"{name} needs vec")
            elem, _n = vec_parts(v[1])
            if elem == "i1":
                raise ValueError(
                    f"{name} does not take a vec<i1,N> mask; "
                    "count true lanes with vmask(m) and popcount, "
                    "or select numbers first (m ? 1 : 0)")
            ty = llvm_of_kind(v[1])
            if elem in ("half", "float", "double") and not self.fast_math \
                    and not self.check:
                # fast前提なしの水平リダクションは順序保存が要り、
                # 逐次抽出+加算（シャッフル多数）になる。木状に
                # できるのは再結合前提があるときだけ。
                self.warnings.add(
                    f"{name} on float vec in {self.fn_name} without "
                    "fast-math premise is sequential (many shuffles); "
                    "add f32<fast>/@fastmath if the reassociation / "
                    "no-NaN premise holds, or keep a vec accumulator "
                    "and reduce once")
            if elem in ("half", "float", "double"):
                intr = {"hsum": "llvm.vector.reduce.fadd",
                        "hmin": "llvm.vector.reduce.fmin",
                        "hmax": "llvm.vector.reduce.fmax"}[name]
                start = "-0.000000e+00" if name == "hsum" else None
                self.declare(f"declare {elem} @{intr}.{intrinsic_suffix(v[1])}"
                             f"({elem}, {ty})")
                r = self.fresh(name)
                if name == "hsum":
                    # fast前提で木状リダクション（再結合許可が前提）
                    self.cur.emit(f"  {r} = call{self.fm()} {elem} "
                                  f"@{intr}.{intrinsic_suffix(v[1])}"
                                  f"({elem} {start}, {ty} {v[0]})")
                else:
                    self.cur.emit(f"  {r} = call{self.fm()} {elem} "
                                  f"@{intr}.{intrinsic_suffix(v[1])}"
                                  f"({ty} {v[0]})")
                    # fmin/fmax reduceは開始値なし版に差し替え
                    self.declares.discard(
                        f"declare {elem} @{intr}.{intrinsic_suffix(v[1])}({elem}, {ty})")
                    self.declare(f"declare {elem} @{intr}.{intrinsic_suffix(v[1])}({ty})")
                return (r, elem, None)
            intr = {"hsum": "llvm.vector.reduce.add",
                    "hmin": "llvm.vector.reduce." +
                    ("smin" if is_signed(elem) else "umin"),
                    "hmax": "llvm.vector.reduce." +
                    ("smax" if is_signed(elem) else "umax")}[name]
            lty = llvm_of_kind(elem)
            self.declare(f"declare {lty} @{intr}.{intrinsic_suffix(v[1])}({ty})")
            r = self.fresh(name)
            self.cur.emit(f"  {r} = call {lty} @{intr}.{intrinsic_suffix(v[1])}"
                          f"({ty} {v[0]})")
            return (r, elem, None)
        if name == "vload" or re.fullmatch(r"vload\d+", name):
            # vload(p, i): ネイティブ幅 / vload16(p, i): 明示幅。
            # 前提: p+i はベクトル幅に整列している。境界チェックなし。
            p = self.gen_expr(node.args[0])
            if not is_ptr_kind(p[1]):
                raise ValueError(
                    f"vload needs ptr, got {self._kind_desc(p[1])}")
            elem = p[1].removeprefix("ptr_")
            if elem not in tuple(INT_KINDS) + ("half", "float", "double"):
                raise ValueError(
                    f"vload needs a ptr to a numeric scalar, got "
                    f"{self._kind_desc(p[1])} (load elements with "
                    "p[i] instead)")
            if name == "vload":
                n = max(1, self.simd_bits // elem_bits(elem))
            else:
                n = int(name[5:])
            self.check_ptr_access(node.args[0], p[2], False, name)
            idx = self.coerce_checked(self.gen_expr(node.args[1]), "i32", node.args[1], None, "index")[0]
            # 詰め物前提があれば実長をはみ出す読み取りもここで許される
            self.check_ptr_index(p[0], idx, n, False, name)
            gep = self.fresh("vgep")
            self.cur.emit(f"  {gep} = {self.gep_kw} {llvm_of_kind(elem)}, "
                          f"ptr {p[0]}, i32 {idx}")
            k = f"vec:{elem}:{n}"
            self.check_align(gep, align_of(k), f"{name} address")
            sc, na = self.alias_meta(p[2])
            r = self.fresh("vld")
            self.cur.emit(f"  {r} = load {llvm_of_kind(k)}, ptr {gep}, "
                          f"align {align_of(k)}, !noundef !{self.meta('!{}')}, "
                          f"!alias.scope !{sc}, !noalias !{na}")
            return (r, k, p[2])
        if name in ("vstore", "vstore_nt"):
            # vstore(p, i, v) / vstore_nt: ノンテンポラル（ストリーミング）ストア
            p = self.gen_expr(node.args[0])
            if not is_ptr_kind(p[1]):
                raise ValueError(
                    f"{name} needs ptr, got {self._kind_desc(p[1])}")
            elem = p[1].removeprefix("ptr_")
            idx = self.coerce_checked(self.gen_expr(node.args[1]), "i32", node.args[1], None, "index")[0]
            v = self.gen_expr(node.args[2])
            if not is_vec(v[1]):
                raise ValueError("vstore needs vec value")
            if vec_parts(v[1])[0] != elem:
                raise ValueError(
                    f"vstore element mismatch: ptr elem {elem} vs {v[1]} "
                    f"(implicit narrowing/sign change is not allowed; "
                    f"convert the vector explicitly first)")
            self.check_ptr_access(node.args[0], p[2], True, name)
            # 書き込みは実長内のみ（詰め物への書き込みは前提違反）
            self.check_ptr_index(p[0], idx, vec_parts(v[1])[1], True, name)
            gep = self.fresh("vgep")
            self.cur.emit(f"  {gep} = {self.gep_kw} {llvm_of_kind(elem)}, "
                          f"ptr {p[0]}, i32 {idx}")
            self.check_align(gep, align_of(v[1]), f"{name} address")
            sc, na = self.alias_meta(p[2])
            nt = f", !nontemporal !{self.meta('!{i32 1}')}" if name == "vstore_nt" else ""
            self.cur.emit(f"  store {llvm_of_kind(v[1])} {v[0]}, ptr {gep}, "
                          f"align {align_of(v[1])}{nt}, "
                          f"!alias.scope !{sc}, !noalias !{na}")
            return (None, "void", None)
        if name in ("vcompress", "vexpand"):
            # vcompress(p, i, cond, v) -> i32: cond が真のレーンだけを
            # p+i から隙間なく詰めて書き、書いた個数を返す（filter用）。
            # vexpand(p, i, cond, v) -> (vec<T,N>, i32): p+i から詰まった
            # 列を読み、cond が真のレーンへ順に散らす。偽レーンは v の
            # 値を残す（expandload の passthru）。読んだ個数（= 真レーン
            # 数）も返すので (v, c) = vexpand(...) とタプルで受ける。
            # 個数を返さないと詰まった列を読み進められず、vmask からの
            # popcount を書き手に強いるため（popcount 組み込みはない）。
            # 位置は個数次第でずれるので整列前提は付けない（align=1 の
            # compressstoreu / expandloadu 相当）。AVX-512F/BW では
            # vpcompressd/q・vpcompressb / vpexpandd/q・vpexpandb 1命令、
            # 無い環境では LLVM がスカラー列に展開する（正しいが速くない）。
            write = name == "vcompress"
            p, elem, idx, cond, n, v = self._gen_pack_args(
                name, node, write)
            cnt = self._mask_popcount_i32(name, cond, n)
            self._check_pack_extent(name, p, idx, cnt, write)
            gep = self.fresh("vgep")
            self.cur.emit(f"  {gep} = {self.gep_kw} {llvm_of_kind(elem)}, "
                          f"ptr {p[0]}, i32 {idx}")
            sc, na = self.alias_meta(p[2])
            if write:
                intr = ("llvm.masked.compressstore."
                        f"{intrinsic_suffix(v[1])}")
                # intrinsic の引数順は (値, ptr, mask)。整列は引数属性
                # で、付けなければ align=1（LLVM 18 でも同じ形）。
                self.declare(f"declare void @{intr}({llvm_of_kind(v[1])}, "
                             f"ptr, <{n} x i1>)")
                self.cur.emit(f"  call void @{intr}({llvm_of_kind(v[1])} "
                              f"{v[0]}, ptr {gep}, "
                              f"<{n} x i1> {cond[0]}), "
                              f"!alias.scope !{sc}, !noalias !{na}")
                return (cnt, "i32", None)
            intr = f"llvm.masked.expandload.{intrinsic_suffix(v[1])}"
            # intrinsic の引数順は (ptr, mask, passthru)。偽レーンは
            # passthru（= v）がそのまま残る。
            self.declare(f"declare {llvm_of_kind(v[1])} @{intr}(ptr, "
                         f"<{n} x i1>, {llvm_of_kind(v[1])})")
            r = self.fresh("vexpand")
            self.cur.emit(f"  {r} = call {llvm_of_kind(v[1])} @{intr}"
                          f"(ptr {gep}, <{n} x i1> {cond[0]}, "
                          f"{llvm_of_kind(v[1])} {v[0]}), "
                          f"!alias.scope !{sc}, !noalias !{na}")
            return (((r, v[1], None), (cnt, "i32", None)), "pair", None)
        if name == "prefetch":
            # prefetch(p, i): 読み取り用・最高局所性ヒント
            p = self.gen_expr(node.args[0])
            if not is_ptr_kind(p[1]):
                raise ValueError(
                    f"prefetch needs ptr, got {self._kind_desc(p[1])}")
            elem = p[1].removeprefix("ptr_")
            self.check_ptr_access(node.args[0], p[2], False, name)
            idx = self.coerce_checked(self.gen_expr(node.args[1]), "i32", node.args[1], None, "index")[0]
            gep = self.fresh("pfgep")
            self.cur.emit(f"  {gep} = {self.gep_kw} {llvm_of_kind(elem)}, "
                          f"ptr {p[0]}, i32 {idx}")
            self.declare("declare void @llvm.prefetch(ptr, i32 immarg, "
                         "i32 immarg, i32 immarg)")
            self.cur.emit(f"  call void @llvm.prefetch(ptr {gep}, i32 0, i32 3, i32 1)")
            return (None, "void", None)
        if name == "prefetch_range":
            # prefetch_range(p, i, n): p+i から n 要素ぶんを、先頭から64バイト
            # おきに prefetch する（ceil(n*要素サイズ/64) 回。n は定数）。
            # p+i が64バイト境界なら範囲の全キャッシュ線をちょうど覆う。
            # 境界でないときは最後の1線が漏れうる（呼ぶ側で n を足す）
            p = self.gen_expr(node.args[0])
            if not is_ptr_kind(p[1]):
                raise ValueError(
                    f"prefetch_range needs ptr, got {self._kind_desc(p[1])}")
            elem = p[1].removeprefix("ptr_")
            cenv = dict(self.consts)
            cenv.update({f"tune_{k}": v for k, v in self.tune_values.items()})
            nv = eval_const_expr(node.args[2], cenv)
            if not isinstance(nv, int) or nv <= 0:
                raise ValueError(
                    "prefetch_range: n (3rd arg) must be a positive "
                    "compile-time constant")
            esz = self.size_of_kind(elem)
            nbytes = nv * esz
            nlines = (nbytes + 63) // 64
            if nlines > 64:
                raise ValueError(
                    f"prefetch_range: {nlines} lines (>64); split the range")
            self.check_ptr_access(node.args[0], p[2], False, "prefetch")
            idx = self.coerce_checked(self.gen_expr(node.args[1]), "i32",
                                      node.args[1], None, "index")[0]
            gep = self.fresh("pfgep")
            self.cur.emit(f"  {gep} = {self.gep_kw} {llvm_of_kind(elem)}, "
                          f"ptr {p[0]}, i32 {idx}")
            self.declare("declare void @llvm.prefetch(ptr, i32 immarg, "
                         "i32 immarg, i32 immarg)")
            for k in range(nlines):
                a = gep
                if k:
                    a = self.fresh("pfgep")
                    self.cur.emit(f"  {a} = {self.gep_kw} i8, ptr {gep}, "
                                  f"i64 {64 * k}")
                self.cur.emit(f"  call void @llvm.prefetch(ptr {a}, i32 0, "
                              f"i32 3, i32 1)")
            return (None, "void", None)
        if name in ("maddubs", "maddubs_fallback", "maddwd", "vperm",
                    "vpdpbusd", "vpdpbusd_fallback"):
            return self.gen_int_dot(name, node)
        if name == "vmask":
            # vmask(cond: vec<i1,N>) -> u64: 比較結果ベクトルを
            # ビットマスク化する（レーンiがビットi）。N<=64。
            # SIMD線形探索で一致位置を取り出すための組み込み。
            v = self.gen_expr(node.args[0])
            if not is_vec(v[1]) or vec_parts(v[1])[0] != "i1":
                raise ValueError(f"vmask needs vec comparison result, got {v[1]}")
            n = vec_parts(v[1])[1]
            if n > 64:
                raise ValueError("vmask supports at most 64 lanes")
            r = self.fresh("vmask")
            self.cur.emit(f"  {r} = bitcast <{n} x i1> {v[0]} to i{n}")
            if n == 64:
                return (r, "i64", None)
            r2 = self.fresh("vmask.ext")
            self.cur.emit(f"  {r2} = zext i{n} {r} to i64")
            return (r2, "i64", None)
        m_bm = re.fullmatch(r"bmask(8|16|32|64)", name)
        if m_bm:
            # bmaskN(x: u64) -> vec<i1,N>: vmask の逆。x の下位 N ビットの
            # ビット i をレーン i にしたマスク（ビットボードのマスを
            # vcompress / vexpand / 三項演算子の条件に直接使う）。
            # AVX-512 ではマスクレジスタへの kmov 1命令になる。
            n = int(m_bm.group(1))
            v = self._u64_arg(name, self.gen_expr(node.args[0]))
            src = v[0]
            if n < 64:
                src = self.fresh("bmask.trunc")
                self.cur.emit(f"  {src} = trunc i64 {v[0]} to i{n}")
            r = self.fresh("bmask")
            self.cur.emit(f"  {r} = bitcast i{n} {src} to <{n} x i1>")
            return (r, f"vec:i1:{n}", None)
        if name in ("cttz", "ctlz", "popcnt", "bswap", "bitrev"):
            v0 = self.gen_expr(node.args[0])
            if is_vec(v0[1]):
                return self._bit_unary_vec(name, v0)
        if name in ("ctlz", "popcnt"):
            # ctlz(x: u64) -> i32: 先頭ゼロの個数（x=0 なら64）。
            # popcnt(x: u64) -> i32: 立っているビットの数。
            # どちらも結果は 0..64（範囲は infer_range が返す）。
            v = self._u64_arg(name, v0)
            intr = {"ctlz": "ctlz", "popcnt": "ctpop"}[name]
            if name == "ctlz":
                self.declare("declare i64 @llvm.ctlz.i64(i64, i1 immarg)")
                r = self.fresh(name)
                self.cur.emit(f"  {r} = call i64 @llvm.ctlz.i64(i64 {v[0]}, i1 false)")
            else:
                self.declare("declare i64 @llvm.ctpop.i64(i64)")
                r = self.fresh(name)
                self.cur.emit(f"  {r} = call i64 @llvm.ctpop.i64(i64 {v[0]})")
            r2 = self.fresh(name + ".trunc")
            self.cur.emit(f"  {r2} = trunc i64 {r} to i32")
            return (r2, "i32", None)
        if name in ("bswap", "bitrev"):
            # bswap(x: u64) -> u64: バイト順の反転。
            # bitrev(x: u64) -> u64: ビット順の反転（ビット i がビット 63-i へ）。
            v = self._u64_arg(name, v0)
            intr = {"bswap": "bswap", "bitrev": "bitreverse"}[name]
            if name == "bitrev" and self._has_feature("gfni"):
                # スカラーの bitreverse は LLVM だとシフトとマスクの
                # 約15命令になる。GFNI があれば xmm に移して
                # バイト反転（pshufb）+ バイト内のビット反転
                # （gf2p8affineqb）の2命令で済む（実測で処理量2.2倍）。
                vi = self.fresh("bitrev.in")
                self.cur.emit(f"  {vi} = insertelement <2 x i64> poison, i64 {v[0]}, i64 0")
                self.declare("declare <2 x i64> @llvm.bitreverse.v2i64(<2 x i64>)")
                vr = self.fresh("bitrev.v")
                self.cur.emit(f"  {vr} = call <2 x i64> @llvm.bitreverse.v2i64(<2 x i64> {vi})")
                r = self.fresh(name)
                self.cur.emit(f"  {r} = extractelement <2 x i64> {vr}, i64 0")
                return (r, "i64", None)
            self.declare(f"declare i64 @llvm.{intr}.i64(i64)")
            r = self.fresh(name)
            self.cur.emit(f"  {r} = call i64 @llvm.{intr}.i64(i64 {v[0]})")
            return (r, "i64", None)
        if name in ("pext", "pdep"):
            return self._gen_pext_pdep(name, node)
        if name == "cttz":
            # cttz(x: u64) -> i32: 末尾ゼロの個数。x=0 なら64
            # （is_zero_poison=false。前提で x!=0 と分かっていれば
            #   LLVMが tzcnt に落とす）。
            v = self._u64_arg(name, v0)
            self.declare("declare i64 @llvm.cttz.i64(i64, i1 immarg)")
            r = self.fresh("cttz")
            self.cur.emit(f"  {r} = call i64 @llvm.cttz.i64(i64 {v[0]}, i1 false)")
            r2 = self.fresh("cttz.trunc")
            self.cur.emit(f"  {r2} = trunc i64 {r} to i32")
            return (r2, "i32", None)
        if name in ("clamp_i8", "clamp_u8", "clamp_i16"):
            target = name[len("clamp_"):]
            v = self.gen_expr(node.args[0])
            _ce = vec_parts(v[1])[0] if is_vec(v[1]) else v[1]
            if _ce in ("half", "float", "double", "fconst"):
                raise ValueError(
                    f"{name} takes an integer, got float; "
                    f"convert explicitly first (e.g. {name}(i32(x)))")
            if is_vec(v[1]):
                return self._clamp_vec(v, target)
            return self._clamp_scalar(v, target)
        if name == "addcarry":
            # (sum, carry) = addcarry(a, b, carry_in)  全てu64、carryは0/1
            # i128加算で表現する: LLVMが add/adc のキャリーチェーンに落とす
            # （uadd.with.overflow 2段だとキャリーが値化して setb/or が
            #   依存チェーンに入り、実測で約14%遅かった）
            a, b, cin = (self._u64_arg(name, self.gen_expr(x))
                         for x in node.args)
            ext = []
            for v in (a, b, cin):
                r = self.fresh("adc.ext")
                self.cur.emit(f"  {r} = zext i64 {v[0]} to i128")
                ext.append(r)
            s1 = self.fresh("adc.sum128")
            self.cur.emit(f"  {s1} = add i128 {ext[0]}, {ext[1]}")
            s2 = self.fresh("adc.sum128")
            self.cur.emit(f"  {s2} = add i128 {s1}, {ext[2]}")
            sum64 = self.fresh("adc.sum")
            self.cur.emit(f"  {sum64} = trunc i128 {s2} to i64")
            hi = self.fresh("adc.hi")
            self.cur.emit(f"  {hi} = lshr i128 {s2}, 64")
            cout = self.fresh("adc.cout")
            self.cur.emit(f"  {cout} = trunc i128 {hi} to i64")
            return ((sum64, cout), "pair_i64", None)
        if name in self.signatures:
            params, ret, _anns, variadic = self.signatures[name]
            if any(a == "kernel" for a, *_ in _anns):
                raise ValueError(
                    f"{_loc(node.file, node.line)}: @kernel {name} "
                    "cannot be called from Dragster code; launch it "
                    "from the host runtime")
            if variadic:
                if len(node.args) < len(params):
                    raise ValueError(
                        f"{name}: expected at least {len(params)} "
                        f"args, got {len(node.args)}")
            elif len(node.args) != len(params):
                raise ValueError(
                    f"{name}: expected {len(params)} args, got {len(node.args)}")
            arg_strs = []
            for arg_node, (_pname, pty) in zip(node.args, params):
                v = self.gen_expr(arg_node)
                if pty.kind == "ptr":
                    target_kind = ptr_kind_of(
                        pty, self.simd_bits, self.tune_values,
                        self.consts)
                    if not is_ptr_kind(v[1]):
                        raise ValueError(
                            f"{name}: argument {_pname} expects "
                            f"{self._kind_desc(target_kind)}, got "
                            f"{self._kind_desc(v[1])} "
                            "(there is no null literal)")
                    if v[1] != target_kind:
                        raise self._ptr_mismatch(
                            v[1], target_kind,
                            f"argument {_pname} of {name}")
                    # 形前提の照合: 呼び出し側の形が分かっていれば
                    # 要求を満たすかコンパイル時に確かめる。分からな
                    # ければ前提は呼び出し側へ移る（--check では
                    # 呼び出し先の詰め物ゼロ検査が捕まえる）。
                    # readonly を mut 引数へ / writeonly を読み取り
                    # 引数へ渡すのは前提の格下げでエラー。
                    have_attrs = self._ptr_attrs_for(arg_node, v[2])
                    callee_writable = any(
                        a in ("mut", "write", "writeonly")
                        for a in pty.attrs)
                    if callee_writable and "readonly" in have_attrs:
                        raise ValueError(
                            f"{name}: argument {_pname} is readonly "
                            "but the callee expects a writable pointer")
                    if not callee_writable and "writeonly" in have_attrs:
                        raise ValueError(
                            f"{name}: argument {_pname} is writeonly "
                            "but the callee reads through it")
                    req_size, req_padded = self.ptr_premise(pty)
                    have = self.ptr_extents.get(v[0])
                    if req_size is not None and have is not None:
                        have_size, have_padded = have
                        if req_padded:
                            # ゼロ詰めは実長の直後から始まる必要がある
                            ok = have_size == req_size \
                                and have_padded >= req_padded
                        else:
                            ok = have_size >= req_size
                        if not ok:
                            raise ValueError(
                                f"{name}: argument {_pname} needs "
                                f"size={req_size}, padded={req_padded}, "
                                f"got size={have_size}, "
                                f"padded={have_padded}")
                    arg_strs.append(f"ptr {v[0]}")
                else:
                    v = self.coerce_checked(
                        v, self.kind_of(pty), arg_node, pty,
                        f"argument {_pname} of {name}")
                    arg_strs.append(f"{llvm_of_kind(self.kind_of(pty))} {v[0]}")
            # 可変長部分は C の既定昇格（f32->f64、小整数->i32）。
            # 昇格は C 境界の規則そのものなので、書いた呼び出しに
            # 対して余分な命令は増えない。
            for arg_node in node.args[len(params):]:
                v = self.gen_expr(arg_node)
                arg_strs.append(self._variadic_arg_str(name, v))
            ret_kind = self.kind_of(ret)
            if ret.kind == "ptr":
                ret_kind = ptr_kind_of(ret, self.simd_bits,
                                       self.tune_values, self.consts)
            # 可変長呼び出しは LLVM IR で関数型の明示が必須
            fn_ty = ""
            if variadic:
                fixed = ", ".join(
                    llvm_of_kind(self.kind_of(pty))
                    for _pn, pty in params)
                fn_ty = (f"{llvm_of_kind(ret_kind)} ({fixed}, ...) ")
            if ret_kind == "void":
                self.cur.emit(
                    f"  call {fn_ty}void @{name}({', '.join(arg_strs)})"
                    if not variadic else
                    f"  call {fn_ty}@{name}({', '.join(arg_strs)})")
                return (None, "void", None)
            r = self.fresh("call")
            ret_elem = vec_parts(ret_kind)[0] if is_vec(ret_kind) else ret_kind
            if variadic:
                self.cur.emit(
                    f"  {r} = call {fn_ty}@{name}"
                    f"({', '.join(arg_strs)})")
            else:
                self.cur.emit(
                    f"  {r} = call{self.fm() if ret_elem in ('half', 'float', 'double') else ''} "
                    f"{llvm_of_kind(ret_kind)} @{name}({', '.join(arg_strs)})")
            if ret.kind == "int" and not self.check and \
                    self.llvm_version < RANGE_ATTR_MIN_LLVM_VERSION:
                # LLVM 18では戻り値の range 属性が出せないので、
                # 呼び出し直後の assume で範囲前提を渡す。
                self.declare("declare void @llvm.assume(i1 noundef)")
                for pred, bound in (("sge", ret.lo), ("sle", ret.hi)):
                    c = self.fresh("assume.cmp")
                    self.cur.emit(f"  {c} = icmp {pred} i32 {r}, {bound}")
                    self.cur.emit(f"  call void @llvm.assume(i1 {c})")
            return (r, ret_kind, None)
        raise ValueError(f"unknown call {name}")

    # ----- 文 -----
    # 第1引数のポインタを通して読み書きするだけの組み込み（取り込まない）
    _PTR_ACCESS_CALLS = ("vload", "vstore", "vstore_nt", "prefetch",
                         "prefetch_range", "vcompress", "vexpand")

    def ptr_param_captured(self, body, pname):
        """引数ポインタ pname を本体が取り込みうるか（保守的）。

        p[i] の読み書きと vload/vstore/prefetch の第1引数以外に
        p が現れたら（代入・return・格納・他関数への受け渡しなど）
        取り込みうるとみなす。nocapture はそうでない時だけ付ける。
        """
        def walk(x, ok_here):
            if isinstance(x, Node):
                if x.op == "var" and x.value == pname:
                    return not ok_here
                if x.op in ("assign", "decl", "compound") \
                        and x.value == pname:
                    return True
                if x.op in ("swap", "tuple_assign") \
                        and pname in x.value:
                    return True   # 別の変数へ移るので追い切らない
                for i, a in enumerate(x.args):
                    ok = (i == 0 and (
                        x.op == "index"
                        or (x.op == "call"
                            and x.value in self._PTR_ACCESS_CALLS)))
                    if walk(a, ok):
                        return True
                return False
            if isinstance(x, (list, tuple)):
                return any(walk(a, False) for a in x)
            return False
        return walk(body, False)

    def assigned_vars(self, stmts):
        out = set()
        for s in stmts:
            if s.op in ("assign", "decl"):
                out.add(s.value)
            elif s.op == "tuple_assign":
                out.update(s.value)
            elif s.op in ("compound", "field_assign"):
                # p.x += 1 / p.x = v は p 自体の再代入（値型）
                lhs = s.args[0]
                while lhs.op == "field":
                    lhs = lhs.args[0]
                if lhs.op == "var":
                    out.add(lhs.value)
            elif s.op == "swap":
                out.update(s.value)
            elif s.op == "seq":
                out |= self.assigned_vars(s.args[0])
            elif s.op == "for":
                out |= self.assigned_vars(s.args[2])
            elif s.op == "while":
                out |= self.assigned_vars(s.args[1])
            elif s.op == "if":
                out |= self.assigned_vars(s.args[1])
                out |= self.assigned_vars(s.args[2])
        return out

    def gen_block(self, stmts):
        for s in stmts:
            if self.cur.term is not None:
                self.cur = self.new_block("dead")
            try:
                self.gen_stmt(s)
            except (ValueError, SyntaxError) as e:
                if getattr(s, "line", 0) and "line " not in str(e):
                    raise type(e)(
                        f"{_loc(getattr(s, 'file', ''), s.line)}: {e}"
                    ) from e
                raise

    def _expr_name(self, node):
        base = node.args[0] if node.op == "index" else node
        return base.value if base.op == "var" else "pointer"

    def convert_for_assignment(self, name, val, node, ty=None,
                               decl=False, defer_range_check=False):
        """宣言・代入・@branchless の各辺で共通の型変換。

        型注釈がある変数は宣言型に収まること（int<lo..hi> は範囲
        検査、u8 等は暗黙切り捨て禁止）。ただし @branchless の各辺
        では defer_range_check で int<lo..hi> の範囲検査だけを
        select 後に回す（選ばれない側の値が範囲外でも止めない。
        clamp の形を書けるようにするため）。型注釈が無い既存変数は
        従来通り既存の型を維持するが、その変換でも範囲が収まら
        ない整数・浮動小数点→整数の暗黙変換はエラーにする
        （先に coerce してから検査すると、リテラル 300 が u8 に
        なった顔をして検査をすり抜けるため、変換前に判定する）。
        整数同士で既存より広い値の代入は昇格側を優先する
        （acc: i32 に i64 を代入したら i64 になる従来挙動）。
        """
        if ty is not None and ty.kind == "ptr":
            # ptr 変数への宣言・代入（文字列リテラルや argv[i] 等）。
            # 要素型は完全一致必須（decay・行ポインタ・ptr 引数・
            # 戻り値・構造体フィールド・ptr 要素への格納まで、
            # この経路を通るものは全部ここで照合する）。
            # readonly な値を mut 変数へ入れる格下げはエラー。
            target_kind = ptr_kind_of(ty, self.simd_bits,
                                      self.tune_values, self.consts)
            if not is_ptr_kind(val[1]):
                raise ValueError(
                    f"{'declaration of' if decl else 'assignment to'} "
                    f"{name}: {self._kind_desc(target_kind)} value "
                    f"expected, got {self._kind_desc(val[1])} "
                    "(there is no null literal)")
            if val[1] != target_kind:
                raise self._ptr_mismatch(
                    val[1], target_kind,
                    f"{'declaration of' if decl else 'assignment to'} "
                    f"{name}")
            self.ptr_premise(ty)
            have_attrs = self._ptr_attrs_for(node, val[2])
            writable = any(a in ("mut", "write", "writeonly")
                           for a in ty.attrs)
            if writable and "readonly" in have_attrs:
                raise ValueError(
                    f"{name} is declared writable but the value is "
                    "readonly (string literals are readonly)")
            if not writable and "writeonly" in have_attrs:
                raise ValueError(
                    f"{name} is declared readonly but the value is "
                    "writeonly")
            return (val[0], ptr_kind_of(ty, self.simd_bits,
                                         self.tune_values,
                                         self.consts), val[2])
        if ty is not None:
            what = (f"declaration of {name}" if decl
                    else f"assignment to {name}")
            if ty.kind == "int":
                val = self.coerce_checked(val, "i32", node, ty, what)
                if not defer_range_check:
                    self.trust_range(
                        val[0], ty.lo, ty.hi,
                        f"{'decl' if decl else 'assign'} {name} "
                        f"in {self.fn_name}")
                return val
            return self.coerce_checked(
                val, self.kind_of(ty), node, ty, what)
        if decl:
            return val
        old = self.env.get(name)
        if old is not None and (is_ptr_kind(old[1])
                                or is_ptr_kind(val[1])) \
                and old[1] != val[1]:
            # 型注釈なしでも既存の ptr 要素型は変えられない
            # （p = buf の後に p = 別要素型の ptr は素通りさせない）
            if is_ptr_kind(old[1]) and is_ptr_kind(val[1]):
                raise self._ptr_mismatch(
                    val[1], old[1], f"assignment to {name}")
            raise ValueError(
                f"cannot assign {self._kind_desc(val[1])} to "
                f"{name} of type {self._kind_desc(old[1])}")
        if old is not None and (is_struct_kind(old[1])
                                or is_struct_kind(val[1])) \
                and old[1] != val[1]:
            raise ValueError(
                f"cannot assign {self._kind_desc(val[1])} to "
                f"{name} of type {self._kind_desc(old[1])} "
                "(structs only assign to the same struct type)")
        if old is not None and val[1] != old[1] and (
                is_vec(old[1])
                or (old[1] in ("half", "float", "double") or old[1] in INT_KINDS)
                and (val[1] in ("const", "fconst", "float", "double")
                     or val[1] in INT_KINDS)):
            # 既存変数の型を維持（sum: f32 に整数やリテラルを代入等）
            if is_vec(old[1]) or old[1] in ("half", "float", "double") \
                    or val[1] in ("const", "fconst") \
                    or (old[1] in INT_KINDS and val[1] in INT_KINDS
                        and elem_bits(val[1]) <= elem_bits(old[1])):
                val = self.coerce_checked(
                    val, old[1], node, None, f"assignment to {name}")
        return val

    def gen_stmt(self, s):
        # tune_<name> は焼き込み定数。書き込みは全てエラー
        written = []
        if s.op in ("decl", "assign"):
            written = [s.value]
        elif s.op == "tuple_assign" or s.op == "swap":
            written = list(s.value)
        elif s.op == "compound" and s.args[0].op == "var":
            written = [s.args[0].value]
        for w in written:
            if w.startswith("tune_") and w[5:] in self.tune_knobs:
                raise ValueError(
                    f"cannot write to @tune constant {w} "
                    f"(selected at compile time)")
            if w in self.consts:
                raise ValueError(
                    f"cannot write to const {w} (compile-time constant)")
            if self._is_static_buffer(w):
                raise ValueError(
                    f"cannot assign to static buffer {w} "
                    f"(write elements with {w}[i] = ...; "
                    "the name itself is the decayed pointer)")
        if s.op == "static":
            # グローバルは gen_function 冒頭で宣言済み（関数名で名前空間を分ける）
            return
        if s.op == "seq":
            self.gen_block(s.args[0])
            return
        if s.op == "assume":
            self.gen_assume(s.args[0])
            return
        if s.op == "expr_stmt":
            self.gen_expr(s.args[0])
            return
        if s.op == "decl":
            ty, expr = s.args
            if expr is None:
                if not self.in_kernel:
                    raise ValueError(
                        f"{_loc(s.file, s.line)}: local array "
                        f"{s.value} is only for @kernel; use "
                        "static array<...> outside kernels")
                _elem_ty = ty.elem
                _ok = _elem_ty is not None and (
                    _elem_ty.kind in ("f32", "f16") or (
                        _elem_ty.kind == "vec"
                        and _elem_ty.elem is not None
                        and _elem_ty.elem.kind in ("f32", "f16")
                        and resolve_size(_elem_ty.size,
                                         self.tune_values,
                                         self.consts) == 8))
                if not _ok:
                    raise ValueError(
                        f"{_loc(s.file, s.line)}: kernel local "
                        "array element must be f32, f16, "
                        "vec<f32,8>, or vec<f16,8>")
                _n = self.type_size(ty)
                _elem_kind = self.kind_of(_elem_ty)
                _alloca = self.fresh(s.value + ".local")
                self.cur.emit(
                    f"  {_alloca} = alloca [{_n} x "
                    f"{llvm_of_kind(_elem_kind)}], "
                    f"align 16, addrspace(5)")
                self.local_arrays[s.value] = (ty, _alloca)
                self.var_types[s.value] = ty
                self.env[s.value] = (_alloca, f"ptr_{_elem_kind}",
                                     f"{self.fn_name}:{s.value}")
                self.ptr_extents[_alloca] = (_n, 0)
                return
            val = self.convert_for_assignment(
                s.value, self.gen_expr(expr), expr, ty, decl=True)
            self.var_types[s.value] = ty
            self.env[s.value] = val
            return
        if s.op == "assign":
            val = self.convert_for_assignment(
                s.value, self.gen_expr(s.args[0]), s.args[0],
                self.var_types.get(s.value))
            self.env[s.value] = val
            return
        if s.op == "field_assign":
            self.assign_lvalue(s.args[0], self.gen_expr(s.args[1]),
                               s.args[1])
            return
        if s.op == "tuple_assign":
            val = self.gen_expr(s.args[0])
            if val[1] not in ("pair", "pair_i64") or len(s.value) != 2:
                raise ValueError(
                    "tuple assignment needs a tuple result "
                    "(addcarry / vexpand)")
            if val[1] == "pair_i64":
                parts = [(val[0][0], "i64", None),
                         (val[0][1], "i64", None)]
            else:
                parts = list(val[0])
            for name_, part in zip(s.value, parts):
                ty = self.var_types.get(name_)
                if ty is not None:
                    # 宣言型がある変数は通常の代入と同じ変換・検査を
                    # 通す（vec のレーン数違い等を素通りさせない）
                    part = self.convert_for_assignment(
                        name_, part, s.args[0], ty)
                self.env[name_] = part
            return
        if s.op == "store":
            if self._soa_static(s.args[0]) is not None:
                self.assign_lvalue(s.args[0],
                                   self.gen_expr(s.args[1]), s.args[1])
                return
            addr, elem, scope = self.gen_addr(s.args[0], write=True)
            elem_ty = getattr(self, "_addr_elem_ty", None)
            if elem_ty is not None and elem_ty.kind == "ptr":
                # ポインタの置き場へ: readonly を mut の置き場に入れない
                val = self.convert_for_assignment(
                    "element of " + self._expr_name(s.args[0]),
                    self.gen_expr(s.args[1]), s.args[1], elem_ty)
            else:
                val = self.coerce_checked(
                    self.gen_expr(s.args[1]), elem, s.args[1], elem_ty,
                    "store to array/pointer element")
            if elem_ty is not None and elem_ty.kind == "int":
                self.trust_range(val[0], elem_ty.lo, elem_ty.hi,
                                 f"store to {self._expr_name(s.args[0])} "
                                 f"element in {self.fn_name}")
            align = self.align_of_kind(elem)
            sc, na = self.alias_meta(scope)
            self.cur.emit(
                f"  store {llvm_of_kind(elem)} {val[0]}, ptr {addr}, "
                f"align {align}, "
                f"!alias.scope !{sc}, !noalias !{na}")
            return
        if s.op == "compound":
            lhs, rhs = s.args
            cur_val = self.gen_expr(lhs)
            rhs_val = self.gen_expr(rhs)
            _ce = vec_parts(cur_val[1])[0] if is_vec(cur_val[1]) \
                else cur_val[1]
            _re = vec_parts(rhs_val[1])[0] if is_vec(rhs_val[1]) \
                else rhs_val[1]
            if _ce in INT_KINDS and _re in ("half", "float", "double",
                                             "fconst"):
                raise ValueError(
                    f"implicit float -> {_ce} conversion in compound "
                    f"assignment; use an explicit cast {_ce}(x) etc.")
            result = self.gen_binop_values(s.value, cur_val, rhs_val,
                                           lhs, rhs)
            if lhs.op == "var":
                # 変数の型は維持（carry: u64 に += 1、sum: f32 に += x 等）
                if lhs.value in self.env \
                        and self.env[lhs.value][1] not in ("const", "fconst"):
                    result = self.coerce(result, self.env[lhs.value][1])
                ty = self.var_types.get(lhs.value)
                if ty is not None and ty.kind == "int":
                    result = self.coerce(result, "i32")
                    # 複合代入の結果が宣言範囲に収まると証明できる
                    # 時だけ範囲前提を張り直す。x += -1 のような
                    # カウントダウンで範囲を出うる場合は前提を
                    # 落として素の i32 に広げる（張り直すと
                    # x < 0 の判定が -O2 で畳まれて狂う）。
                    rr = self.infer_range(
                        Node("binop", [lhs, rhs], s.value))
                    if rr is not None and None not in rr \
                            and ty.lo <= rr[0] and rr[1] <= ty.hi:
                        self.trust_range(
                            result[0], ty.lo, ty.hi,
                            f"assign {lhs.value} in {self.fn_name}")
                    else:
                        if self.check:
                            # 通常版は前提を落として広げるが、
                            # --check では範囲を出たことを止める
                            self.trust_range(
                                result[0], ty.lo, ty.hi,
                                f"assign {lhs.value} in "
                                f"{self.fn_name}")
                        del self.var_types[lhs.value]
                self.env[lhs.value] = result
            elif lhs.op == "field":
                # フィールドの型幅で回る（ラップ）。int<lo..hi>
                # フィールドは assign_lvalue 側で範囲前提になる
                result = self.coerce(result, cur_val[1])
                self.assign_lvalue(lhs, result, rhs)
            else:
                addr, elem, scope = self.gen_addr(lhs, write=True)
                result = self.coerce(result, elem)
                _ety = getattr(self, "_addr_elem_ty", None)
                if _ety is not None and _ety.kind == "int":
                    self.trust_range(
                        result[0], _ety.lo, _ety.hi,
                        f"store to {self._expr_name(lhs)} element "
                        f"in {self.fn_name}")
                align = self.align_of_kind(elem)
                sc, na = self.alias_meta(scope)
                self.cur.emit(
                    f"  store {llvm_of_kind(elem)} {result[0]}, ptr {addr}, "
                    f"align {align}, "
                    f"!alias.scope !{sc}, !noalias !{na}")
            return
        if s.op == "swap":
            a, b = s.value
            va, vb = self.env[a], self.env[b]
            if va[1] != vb[1] and "const" not in (va[1], vb[1]) \
                    and "fconst" not in (va[1], vb[1]):
                if is_ptr_kind(va[1]) and is_ptr_kind(vb[1]):
                    raise self._ptr_mismatch(
                        vb[1], va[1], f"swap({a}, {b})")
                raise ValueError(
                    f"swap({a}, {b}) needs matching types, got "
                    f"{self._kind_desc(va[1])} and "
                    f"{self._kind_desc(vb[1])}")
            self.env[a], self.env[b] = vb, va
            if self.check:
                for _n in (a, b):
                    _t = self.var_types.get(_n)
                    if _t is not None and _t.kind == "int":
                        self.trust_range(
                            self.env[_n][0], _t.lo, _t.hi,
                            f"assign {_n} in {self.fn_name}")
            return
        if s.op == "return":
            if self.ret_kind == "void":
                if s.args:
                    self.gen_expr(s.args[0])
                self.cur.term = "  ret void"
                return
            if not s.args:
                raise ValueError(
                    f"{_loc(s.file, s.line)}: return without a value in "
                    f"{self.fn_name}, which returns "
                    f"{llvm_of_kind(self.ret_kind)}; write return <value>")
            if getattr(self, "ret_type", None) is not None \
                    and self.ret_type.kind == "ptr":
                val = self.convert_for_assignment(
                    "return value", self.gen_expr(s.args[0]),
                    s.args[0], self.ret_type)
                self.cur.term = f"  ret ptr {val[0]}"
                return
            val = self.coerce_checked(
                self.gen_expr(s.args[0]), self.ret_kind, s.args[0],
                getattr(self, "ret_type", None),
                f"return from {self.fn_name}")
            if getattr(self, "ret_type", None) is not None \
                    and self.ret_type.kind == "int":
                self.trust_range(val[0], self.ret_type.lo, self.ret_type.hi,
                                 f"return value of {self.fn_name}")
            self.cur.term = f"  ret {llvm_of_kind(self.ret_kind)} {val[0]}"
            return
        if s.op == "for":
            self.gen_for(s)
            return
        if s.op == "while":
            self.gen_while(s)
            return
        if s.op in ("break", "continue"):
            self.gen_loop_jump(s.op)
            return
        if s.op == "if":
            self.gen_if(s)
            return
        raise ValueError(f"unknown stmt {s.op}")

    def gen_binop_values(self, oper, a, b, lhs_node=None, rhs_node=None):
        # 複合代入用: 既に評価済みの値同士の二項演算。値域推定
        # （add/mul の nuw 判定）には実ノードを使う。num 0 の
        # ダミーだと両辺非負と誤判定し、x += 負数 に nuw が付く。
        node = Node("binop",
                    [lhs_node or Node("num", [], 0),
                     rhs_node or Node("num", [], 0)], oper)
        saved = self.gen_expr
        vals = iter([a, b])
        self.gen_expr = lambda n: next(vals)
        try:
            return self.gen_binop(node)
        finally:
            self.gen_expr = saved

    def gen_if_branchless(self, s, cond_node, then_stmts, else_stmts):
        """@branchless: 両辺を常に評価して select（cmov）にする。

        形は「同じ変数への単一代入が両側」か「then 側だけ代入
        （else は現在の値）」のみ。それ以外（副作用・return・
        複数文）は分岐のまま書くこと。両辺は条件によらず評価
        されるので、範囲外読み・0除算などが片側で起きうる書き方は
        前提違反（書き手が両辺の安全性を保証する）。--check では
        選ばれない側の危険演算（0除算・範囲外シフト・配列の
        範囲外読み等）も実行前に止める。
        各辺の値は通常の宣言・代入と同じ型変換を通す（型注釈付き
        変数への暗黙切り捨てはコンパイルエラー、float 変数への
        整数リテラル代入は float に変換される）。ただし代入先が
        int<lo..hi> のとき、その範囲検査は各辺では行わず select
        で選んだ後の値に一度だけ行う（clamp の形
        if v > 127 { y = 127 } else { y = v } が v=200 で
        選ばれない側の v に止められないようにするため）。
        """
        def single_assign(stmts):
            if len(stmts) == 1 and stmts[0].op in ("assign", "decl"):
                return stmts[0]
            return None
        t = single_assign(then_stmts)
        e = single_assign(else_stmts) if else_stmts else None
        if t is None or (else_stmts and (e is None or e.value != t.value)):
            raise ValueError(
                "@branchless if must be a single assignment to the "
                "same variable on each side (else may be omitted); "
                "for a value choice use cond ? a : b, otherwise "
                "keep the branch (optionally @likely/@unlikely)")
        if t.value.startswith("tune_") and t.value[5:] in self.tune_knobs \
                or t.value in self.consts:
            raise ValueError(f"cannot write to constant {t.value}")
        if self._is_static_buffer(t.value):
            raise ValueError(
                f"cannot assign to static buffer {t.value} "
                f"(write elements with {t.value}[i] = ...; "
                "the name itself is the decayed pointer)")
        # 宣言型はどちらかの辺の decl、無ければ既存の型注釈。
        # 両辺とも decl で型が違うと変数の型が定まらないのでエラー。
        decl_tys = [st.args[0] for st in (t, e)
                    if st is not None and st.op == "decl"]
        if len(decl_tys) == 2 and decl_tys[0] != decl_tys[1]:
            raise ValueError(
                "@branchless if declarations on both sides must have "
                f"the same type, got {decl_tys[0].kind} and "
                f"{decl_tys[1].kind}")
        decl_ty = decl_tys[0] if decl_tys else None
        target_ty = decl_ty or self.var_types.get(t.value)
        if target_ty is not None and target_ty.kind in (
                "ptr", "vec", "array", "void"):
            raise ValueError(
                "@branchless if supports scalar values only; "
                "use cond ? a : b for ptr/vec values")
        if e is None and t.value not in self.env:
            raise ValueError(
                f"@branchless if without else needs {t.value} to "
                "already have a value")
        cond = self.to_bool(self.gen_expr(cond_node))

        def gen_side(st):
            # 辺の評価中であることを記録し、--check の検査
            # （除算ゼロ・範囲外シフト・配列境界など、辺の式内部の
            # 危険）に理由を付けさせる。代入先 int<lo..hi> の範囲
            # 検査だけは select 後に回す（defer_range_check）。
            self.branchless_depth += 1
            try:
                return self.convert_for_assignment(
                    t.value, self.gen_expr(st.args[-1]), st.args[-1],
                    target_ty, decl=(st.op == "decl"),
                    defer_range_check=True)
            finally:
                self.branchless_depth -= 1

        a = gen_side(t)
        if e is not None:
            b = gen_side(e)
        else:
            b = self.env[t.value]
            if target_ty is not None:
                # else 省略時は現在の値がもう一方の辺になる。
                # 型変換は同じく通すが、int<lo..hi> の範囲検査は
                # select 後に一度だけ行う。
                self.branchless_depth += 1
                try:
                    b = self.convert_for_assignment(
                        t.value, b, Node("var", [], t.value),
                        target_ty, defer_range_check=True)
                finally:
                    self.branchless_depth -= 1
        if a[1].startswith("ptr") or b[1].startswith("ptr") \
                or is_vec(a[1]) or is_vec(b[1]):
            raise ValueError(
                "@branchless if supports scalar values only; "
                "use cond ? a : b for ptr/vec values")
        if target_ty is not None:
            k = self.kind_of(target_ty)
        else:
            k = self.common_kind(a[1], b[1])
            # 既存変数の型を維持する（通常の代入と同じ規則）。
            # INT_KINDS は dict なので tuple 化してから連結する。
            old = self.env.get(t.value)
            if old is not None and old[1] in ("half", "float", "double") \
                    and k in tuple(INT_KINDS) + ("const", "fconst"):
                k = old[1]
        a = self.coerce(a, k)
        b = self.coerce(b, k)
        r = self.fresh(t.value + ".sel")
        self.cur.emit(f"  {r} = select i1 {cond[0]}, "
                      f"{llvm_of_kind(k)} {a[0]}, {llvm_of_kind(k)} {b[0]}")
        if target_ty is not None and target_ty.kind == "int":
            # 代入先 int<lo..hi> の範囲検査は選んだ後の値に一度だけ。
            # 辺の評価は終わっている（branchless_depth は戻っている）
            # ので、表示は通常の代入と同じ
            # 「assign y in <fn> above 127」になる。
            self.trust_range(r, target_ty.lo, target_ty.hi,
                             f"assign {t.value} in {self.fn_name}")
        if decl_ty is not None:
            self.var_types[t.value] = decl_ty
        self.env[t.value] = (r, k, self.merge_scope(a[2], b[2])
                             if is_struct_kind(k) else None)

    def gen_if(self, s):
        cond_node, then_stmts, else_stmts = s.args
        anns = s.value or []
        # if の前の @assume は文の前と同じ前提宣言。条件評価の前に
        # 置き、@likely/@branchless と併用できる。
        for a, arg, *_ in anns:
            if a == "assume":
                self.gen_assume(arg)
        if any(a == "branchless" for a, *_ in anns):
            self.gen_if_branchless(s, cond_node, then_stmts, else_stmts)
            return
        cond = self.to_bool(self.gen_expr(cond_node))
        pre = self.cur
        saved_env = dict(self.env)
        then_b = self.new_block("if.then")
        else_b = self.new_block("if.else")
        join_b = self.new_block("if.join")
        prof = ""
        for a, arg, *_ in anns:
            if a in ("likely", "unlikely"):
                pct = int(arg) if arg else 99
                w_then, w_else = (pct, 100 - pct) if a == "likely" \
                    else (100 - pct, pct)
                weights = self.meta(
                    f'!{{!"branch_weights", i32 {w_then}, i32 {w_else}}}')
                prof = f", !prof !{weights}"
        pre.term = (f"  br i1 {cond[0]}, label %{then_b.name}, "
                    f"label %{else_b.name}{prof}")

        self.cur = then_b
        self.env = dict(saved_env)
        self.gen_block(then_stmts)
        then_end, then_env = self.cur, self.env
        then_live = then_end.term is None

        self.cur = else_b
        self.env = dict(saved_env)
        self.gen_block(else_stmts)
        else_end, else_env = self.cur, self.env
        else_live = else_end.term is None

        if then_live and else_live:
            merged = {}
            for v in sorted(set(then_env) | set(else_env)):
                if v not in then_env or v not in else_env:
                    continue  # 片側でだけ定義された変数は持ち出さない
                tv, ev = then_env[v], else_env[v]
                if tv[0] == ev[0] and tv[1] == ev[1]:
                    merged[v] = (tv[0], tv[1],
                                 self.merge_scope(tv[2], ev[2]))
                    continue
                if is_ptr_kind(tv[1]) or is_ptr_kind(ev[1]):
                    if tv[1] != ev[1]:
                        if is_ptr_kind(tv[1]) and is_ptr_kind(ev[1]):
                            raise self._ptr_mismatch(
                                ev[1], tv[1],
                                f"if branches assigning {v}")
                        raise ValueError(
                            f"if branches assign different types to "
                            f"{v}: {self._kind_desc(tv[1])} vs "
                            f"{self._kind_desc(ev[1])}")
                    k = tv[1]
                    # 合流後はどちらかになりうる: scope は合併し
                    # （元 scope と noalias にはしない）、形前提は
                    # 両側で成り立つ分だけ残す。
                    scope = self.merge_scope(tv[2], ev[2])
                    p = self.fresh(v + ".phi")
                    join_b.emit(
                        f"  {p} = phi ptr [ {tv[0]}, %{then_end.name} ], "
                        f"[ {ev[0]}, %{else_end.name} ]")
                    extent = self.merge_extent(tv[0], ev[0])
                    if extent is not None:
                        self.ptr_extents[p] = extent
                    merged[v] = (p, k, scope)
                    continue
                # マスク同士の合流はマスク型のまま（vec<i32,N> に
                # 化けて cond に渡せなくなるのを防ぐ）。const 同士
                # 等は従来通り共通型に落とす。
                k = tv[1] if tv[1] == ev[1] and (
                    is_mask_kind(tv[1]) or tv[1] == "i1") \
                    else self.common_kind(tv[1], ev[1],
                                          promote_i8=False)
                self.cur = then_end
                tv = self.coerce(tv, k)
                self.cur = else_end
                ev = self.coerce(ev, k)
                scope = self.merge_scope(tv[2], ev[2]) \
                    if is_struct_kind(k) else (
                        tv[2] if tv[2] == ev[2]
                        else f"{self.fn_name}:{v}")
                p = self.fresh(v + ".phi")
                join_b.emit(
                    f"  {p} = phi {llvm_of_kind(k)} [ {tv[0]}, %{then_end.name} ], "
                    f"[ {ev[0]}, %{else_end.name} ]")
                merged[v] = (p, k, scope)
            then_end.term = f"  br label %{join_b.name}"
            else_end.term = f"  br label %{join_b.name}"
            self.env = merged
        elif then_live or else_live:
            end, env = (then_end, then_env) if then_live else (else_end, else_env)
            end.term = f"  br label %{join_b.name}"
            self.env = env
        else:
            # 両側return: 後続は到達不能。joinは未使用のまま残す
            join_b.term = "  unreachable"
            self.env = saved_env
        self.cur = join_b


    # ----- @acc(N) アキュムレータ分割 / @multiple(N) 回数前提 -----
    @staticmethod
    def _clone_expr(node, subst_var=None, offset=0):
        """式を複製する。subst_var 参照は offset 付きに置き換える。"""
        if node.op == "var" and node.value == subst_var and offset:
            return Node("binop",
                        [Node("var", [], subst_var),
                         Node("num", [], offset)], "+",
                        line=node.line, file=node.file)
        return Node(node.op,
                    [Codegen._clone_expr(a, subst_var, offset)
                     if isinstance(a, Node) else copy.deepcopy(a)
                     for a in node.args],
                    copy.deepcopy(node.value),
                    line=node.line, file=node.file)

    @staticmethod
    def _references_var(node, name):
        if isinstance(node, Node):
            if node.op == "var" and node.value == name:
                return True
            return any(Codegen._references_var(a, name)
                       for a in node.args) or \
                Codegen._references_var(node.value, name)
        if isinstance(node, (list, tuple)):
            return any(Codegen._references_var(a, name) for a in node)
        return False

    @staticmethod
    def _kind_to_type(kind):
        if is_vec(kind):
            elem, n = vec_parts(kind)
            return Type("vec", elem=Codegen._kind_to_type(elem), size=n)
        return {"const": Type("i32"), "fconst": Type("f32"),
                "half": Type("f16"), "float": Type("f32"),
                "double": Type("f64"),
                "i64": Type("u64")}.get(kind, Type(kind))

    def _gen_multiple_assume(self, trip_ssa, multiple):
        """@multiple(N): 回数がNの倍数という前提（assume/検査）。"""
        rem = self.fresh("multiple.rem")
        self.cur.emit(f"  {rem} = and i32 {trip_ssa}, {multiple - 1}")
        ok = self.fresh("multiple.ok")
        self.cur.emit(f"  {ok} = icmp eq i32 {rem}, 0")
        if self.check:
            self.gen_check(
                ok, f"@multiple({multiple}) trip count in "
                    f"{self.fn_name} is not a multiple of {multiple}")
        else:
            self.declare("declare void @llvm.assume(i1 noundef)")
            self.cur.emit(f"  call void @llvm.assume(i1 {ok})")

    def gen_acc_for(self, s, acc_n, multiple):
        """@acc(N): 縮約ループをN本の部分和に分けて依存を断つ。

        形は単一文の sum += 式 / sum = sum + 式 / sum = 式 + sum /
        acc = fma(x, y, acc) のみ。メインループはN回分を1周で
        回し、端数は部分和0へ入れる。最後に木状合算して元の
        変数へ戻す。整数は正確、浮動小数点は足す順序が変わる。
        式の評価順序は元のイテレーション順のまま（呼び出し等の
        副作用順序も保つ）。式がアキュムレータ自身を読む形は
        分割できないのでエラー。
        """
        var, anns, inclusive = s.value
        lo_node, hi_node, body = s.args
        for a, arg, *_ in anns:
            if a == "assume":
                self.gen_assume(arg)
        if len(body) != 1:
            raise ValueError(
                "@acc loop body must be a single reduction statement "
                "(sum += expr / sum = sum + expr / "
                "acc = fma(x, y, acc))")
        stmt = body[0]
        form = None        # "add" | "fma"
        acc = None
        expr = None        # add の右辺 / fma の (x, y)
        if stmt.op == "compound" and stmt.args[0].op == "var" \
                and stmt.value == "+":
            acc, expr, form = stmt.args[0].value, stmt.args[1], "add"
        elif stmt.op == "assign" and stmt.args[0].op == "binop" \
                and stmt.args[0].value == "+":
            lhs, rhs = stmt.args[0].args
            if lhs.op == "var" and lhs.value == stmt.value:
                acc, expr, form = stmt.value, rhs, "add"
            elif rhs.op == "var" and rhs.value == stmt.value:
                acc, expr, form = stmt.value, lhs, "add"
        elif stmt.op == "assign" and stmt.args[0].op == "call" \
                and stmt.args[0].value == "fma" \
                and len(stmt.args[0].args) == 3 \
                and stmt.args[0].args[2].op == "var" \
                and stmt.args[0].args[2].value == stmt.value:
            acc = stmt.value
            expr = (stmt.args[0].args[0], stmt.args[0].args[1])
            form = "fma"
        if form is None:
            raise ValueError(
                "@acc loop body must be a single reduction statement "
                "(sum += expr / sum = sum + expr / "
                "acc = fma(x, y, acc))")
        if acc == var:
            raise ValueError(
                "@acc accumulator cannot be the loop variable")
        if acc not in self.env or acc in self.statics \
                or acc in self.consts:
            raise ValueError(
                f"@acc accumulator {acc} must be declared before "
                "the loop")
        acc_ty = self.var_types.get(acc)
        if acc_ty is not None and acc_ty.kind == "int":
            raise ValueError(
                f"@acc cannot split int<lo..hi> accumulator {acc} "
                "(partial sums may leave the range); use i32/u64/"
                "f32/vec accumulator")
        if acc_ty is not None and acc_ty.kind in ("ptr", "array",
                                                  "void"):
            raise ValueError(f"@acc accumulator {acc} is not numeric")
        acc_kind = self.env[acc][1]
        if acc_kind.startswith("ptr") or acc_kind in ("i1", "void",
                                                      "pair_i64"):
            raise ValueError(f"@acc accumulator {acc} is not numeric")
        exprs = expr if form == "fma" else (expr,)
        if any(self._references_var(e, acc) for e in exprs):
            raise ValueError(
                f"@acc expression must not read accumulator {acc} "
                "itself (only the reduction form may)")

        # 一時変数・部分和の名前はドット入り（ソースから書けない
        # ので衝突しない）。宣言型はアキュムレータのkindから作る。
        pre = f"{acc}.acc"
        lo_t, end_t = f"{pre}.lo", f"{pre}.end"
        trip_t, main_t, k_t = f"{pre}.trip", f"{pre}.main", f"{pre}.k"
        parts = [f"{pre}.{j}" for j in range(acc_n)]
        part_ty = self._kind_to_type(acc_kind)
        zero = Node("fnum", [], 0.0) if (
            acc_kind in ("half", "float", "double", "fconst")
            or (is_vec(acc_kind)
                and vec_parts(acc_kind)[0] in ("half", "float", "double"))) \
            else Node("num", [], 0)

        def decl(name, ty, e):
            return Node("decl", [ty, e], name,
                        line=s.line, file=s.file)

        def var_node(name):
            return Node("var", [], name, line=s.line, file=s.file)

        def update(part, offset):
            if form == "add":
                return Node(
                    "compound",
                    [var_node(part),
                     self._clone_expr(expr, var, offset)], "+",
                    line=s.line, file=s.file)
            return Node(
                "assign",
                [Node("call",
                      [self._clone_expr(expr[0], var, offset),
                       self._clone_expr(expr[1], var, offset),
                       var_node(part)], "fma",
                      line=s.line, file=s.file)],
                part, line=s.line, file=s.file)

        end_expr = hi_node
        if inclusive:
            end_expr = Node("binop", [self._clone_expr(hi_node),
                                      Node("num", [], 1)], "+",
                            line=s.line, file=s.file)
        temps = [
            decl(lo_t, Type("i32"), self._clone_expr(lo_node)),
            decl(end_t, Type("i32"), end_expr),
            decl(trip_t, Type("i32"),
                 Node("binop", [var_node(end_t), var_node(lo_t)], "-")),
            decl(main_t, Type("i32"),
                 Node("binop",
                      [var_node(lo_t),
                       Node("binop",
                            [Node("binop",
                                  [var_node(trip_t),
                                   Node("num", [], acc_n)], "/"),
                             Node("num", [], acc_n)], "*")], "+")),
            decl(parts[0], part_ty, var_node(acc)),
        ]
        for part in parts[1:]:
            temps.append(decl(part, copy.deepcopy(part_ty),
                              copy.deepcopy(zero)))
        self.gen_block(temps)
        if multiple:
            self._gen_multiple_assume(self.env[trip_t][0], multiple)

        main_body = [Node(
            "assign",
            [Node("binop",
                  [var_node(lo_t),
                   Node("binop", [var_node(k_t),
                                  Node("num", [], acc_n)], "*")],
                  "+")],
            var, line=s.line, file=s.file)]
        main_body += [update(parts[j], j) for j in range(acc_n)]
        main_loop = Node(
            "for",
            [Node("num", [], 0),
             Node("binop", [var_node(trip_t),
                            Node("num", [], acc_n)], "/"),
             main_body],
            (k_t, [], False), line=s.line, file=s.file)
        rest_loop = Node(
            "for", [var_node(main_t), var_node(end_t),
                    [update(parts[0], 0)]],
            (var, [], False), line=s.line, file=s.file)
        if multiple and multiple % acc_n == 0:
            # 回数が分割数の倍数という前提があるので端数は無い。
            # 端数ループ自体を出さない（--check では前提違反を
            # 先に検査して止める）。
            self.gen_block([main_loop])
        else:
            self.gen_block([main_loop, rest_loop])

        # 木状合算して元のアキュムレータへ戻す
        level = [var_node(part) for part in parts]
        while len(level) > 1:
            nxt = []
            for j in range(0, len(level) - 1, 2):
                nxt.append(Node("binop", [level[j], level[j + 1]], "+"))
            if len(level) % 2:
                nxt.append(level[-1])
            level = nxt
        _sum = self.gen_expr(level[0])
        self.env[acc] = self.coerce(_sum, acc_kind)
        # 一時変数・部分和は外に持ち出さない
        for name in [lo_t, end_t, trip_t, main_t, k_t] + parts:
            self.env.pop(name, None)
            self.var_types.pop(name, None)

    def gen_for(self, s):
        var, anns, inclusive = s.value
        names = [a for a, _arg, *_ in anns]
        for dup in ("acc", "multiple"):
            if names.count(dup) > 1:
                raise ValueError(f"duplicate @{dup} on for loop")
        acc_arg = next((arg for a, arg, *_ in anns if a == "acc"),
                       None)
        has_acc = "acc" in names
        multiple = next((int(arg) for a, arg, *_ in anns
                         if a == "multiple"), None)
        if var in self.consts:
            raise ValueError(
                f"loop variable {var} collides with const {var}")
        if self._is_static_buffer(var):
            raise ValueError(
                f"loop variable {var} collides with "
                f"static buffer {var}")
        par_arg = _parallel_arg(anns)
        if par_arg is not False:
            if par_arg == "host":
                if multiple:
                    raise ValueError(
                        "@multiple cannot be combined with "
                        "@parallel(host) (the premise is about the "
                        "whole loop, but each part runs a chunk "
                        "whose length need not be a multiple)")
                for a, arg, *_ in anns:
                    if a == "assume":
                        self.gen_assume(arg)
                self.gen_host_parallel_for(s, has_acc, acc_arg)
                return
            if has_acc or multiple:
                raise ValueError(
                    "@acc/@multiple cannot be combined with "
                    "@parallel (use @assume for the trip-count "
                    "premise)")
            for a, arg, *_ in anns:
                if a == "assume":
                    self.gen_assume(arg)
            self.gen_parallel_for(s)
            return
        if has_acc:
            bad = [a for a in names if a in (
                "simd", "unroll", "interleave", "ivdep")]
            tune_bad = [k for a, arg, *_ in anns if a == "tune"
                        and isinstance(arg, dict)
                        for k in arg if k in ("simd", "unroll",
                                              "interleave")]
            if bad or tune_bad:
                raise ValueError(
                    "@acc cannot be combined with "
                    + "/".join("@" + a for a in bad)
                    + (" @tune(" + ",".join(tune_bad) + ")"
                       if tune_bad else "")
                    + " (accumulator splitting is the transform; "
                      "measure it against @simd instead)")
            self.gen_acc_for(s, int(acc_arg) if acc_arg else 4,
                             multiple)
            return
        for a, arg, *_ in anns:
            if a == "assume":
                self.gen_assume(arg)
        lo_node, hi_node, body = s.args
        # カーネル内 @unroll(full) はフロントエンドで展開する。
        # 添字が定数化し、ローカル配列がレジスタに載る
        # （vec の t[i] 定数添字もこの形で使える）
        if self.in_kernel and any(
                a == "unroll" and arg == "full"
                for a, arg, *_ in anns):
            _merged = dict(self.consts)
            _lo = eval_const_expr(lo_node, _merged)
            _hi = eval_const_expr(hi_node, _merged)
            def _has_jump(stmts):
                for st in stmts:
                    if st.op in ("break", "continue", "return"):
                        return True
                    for a in st.args:
                        if isinstance(a, list) and _has_jump(a):
                            return True
                return False
            if _lo is not None and _hi is not None \
                    and not _has_jump(body):
                _trip = _hi - _lo + (1 if inclusive else 0)
                if 0 <= _trip <= 64:
                    _saved = self.env.get(var)
                    for _i in range(_lo, _lo + _trip):
                        self.env[var] = (str(_i), "const", None)
                        self.gen_block(copy.deepcopy(body))
                    if _saved is None:
                        self.env.pop(var, None)
                    else:
                        self.env[var] = _saved
                    return
        # 形の決め打ちループ: 境界が const 参照の定数式で回数が小さ
        # ければ完全展開を指示する（端数処理なし・直線コード化）。
        # リテラルだけのループには付けない（従来挙動維持）。@simd /
        # @unroll 明示時はそちらを優先。入れ子の積で膨張を抑える。
        auto_unroll = False
        if not self.check and not any(
                a in ("simd", "unroll") for a, *_ in anns) \
                and (mentions_const(lo_node, self.consts)
                     or mentions_const(hi_node, self.consts)):
            merged = dict(self.consts)
            merged.update({f"tune_{k}": v
                           for k, v in self.tune_values.items()})
            lo_v = eval_const_expr(lo_node, merged)
            hi_v = eval_const_expr(hi_node, merged)
            if lo_v is not None and hi_v is not None:
                trip = hi_v - lo_v + (1 if inclusive else 0)
                auto_unroll = 1 <= trip <= 64 \
                    and self._unroll_factor * trip <= 512
                if auto_unroll:
                    auto_unroll = trip
        lo = self.coerce_checked(self.gen_expr(lo_node), "i32", lo_node, None, "loop bound")[0]
        hi = self.coerce_checked(self.gen_expr(hi_node), "i32", hi_node, None, "loop bound")[0]
        if self.check:
            # ループ範囲前提: 回数が負にならないこと
            end = hi
            if inclusive:
                end = self.fresh("check.loop.end")
                self.cur.emit(f"  {end} = add i32 {hi}, 1")
            ok = self.fresh("check.loop.range")
            self.cur.emit(f"  {ok} = icmp sge i32 {end}, {lo}")
            self.gen_check(ok, f"loop range in {self.fn_name} is negative")

        if multiple:
            trip = self.fresh("multiple.trip")
            end_ssa = hi
            if inclusive:
                end_ssa = self.fresh("multiple.end")
                self.cur.emit(f"  {end_ssa} = add i32 {hi}, 1")
            self.cur.emit(f"  {trip} = sub i32 {end_ssa}, {lo}")
            self._gen_multiple_assume(trip, multiple)

        pre = self.cur
        header = self.new_block("for.header")
        body_b = self.new_block("for.body")
        latch = self.new_block("for.latch")
        exit_b = self.new_block("for.exit")
        pre.term = f"  br label %{header.name}"

        # ループで変更される既存変数 + ループ変数にphiを張る
        modified = self.assigned_vars(body)
        phi_vars = [v for v in sorted(modified) if v in self.env]
        saved_env = dict(self.env)

        self.cur = header
        iv = self.fresh(var)
        header.emit(f"  {iv} = phi i32 [ {lo}, %{pre.name} ], [ %IVNEXT, %{latch.name} ]")
        phi_ssa = {}
        for v in phi_vars:
            old, kind, scope = saved_env[v]
            if kind.startswith("ptr"):
                ty = "ptr"
            elif kind == "const":
                ty, kind = "i32", "i32"
            elif kind == "fconst":
                ty, kind = "float", "float"
                old = fmt_float(float(old), "float")
            else:
                ty = llvm_of_kind(kind)
            p = self.fresh(v + ".phi")
            header.emit(f"  {p} = phi {ty} [ {old}, %{pre.name} ], [ %NEXT_{v}, %{latch.name} ]")
            phi_ssa[v] = (p, kind, scope)
            self.env[v] = phi_ssa[v]
        self.env[var] = (iv, "i32", None)
        cond = self.fresh("cond")
        pred = "sle" if inclusive else "slt"
        header.emit(f"  {cond} = icmp {pred} i32 {iv}, {hi}")
        weights = self.meta("!{!\"branch_weights\", i32 1000, i32 1}")
        header.term = (f"  br i1 {cond}, label %{body_b.name}, label %{exit_b.name}, "
                       f"!prof !{weights}")

        self.cur = body_b
        saved_factor = self._unroll_factor
        if auto_unroll:
            self._unroll_factor = saved_factor * auto_unroll
        ctx = self._push_loop("for", anns)
        self.gen_block(body)
        self._pop_loop(ctx)
        self._unroll_factor = saved_factor
        body_end = self.cur
        if ctx["conts"]:
            # continue がある: 本体の終わりと各 continue を latch で合流
            self._merge_loop_edges(latch, body_end, ctx["conts"],
                                   phi_vars, phi_ssa, saved_env)
        elif body_end.term is None:
            body_end.term = f"  br label %{latch.name}"

        self.cur = latch
        # phiの次イテレーション値を型に合わせてからプレースホルダを埋める
        next_vals = {}
        for v in phi_vars:
            kind = phi_ssa[v][1]
            if is_struct_kind(kind) or is_ptr_kind(kind):
                # 出口では初回値とループ後の値のどちらもありうる
                phi_ssa[v] = (phi_ssa[v][0], kind, self.merge_scope(
                    saved_env[v][2], self.env[v][2]))
            if is_ptr_kind(kind) or is_ptr_kind(self.env[v][1]):
                if self.env[v][1] != kind:
                    if is_ptr_kind(kind) \
                            and is_ptr_kind(self.env[v][1]):
                        raise self._ptr_mismatch(
                            self.env[v][1], kind,
                            f"loop assignment to {v}")
                    raise ValueError(
                        f"loop assigns {self._kind_desc(self.env[v][1])} "
                        f"to {v} of type {self._kind_desc(kind)}")
                next_vals[v] = self.env[v][0]
            else:
                # while の辺（_edge_value）と同じく代入の検査を通す
                # （型違い再宣言・型注釈なし変数への広い型の代入が
                # phi へ戻るときに黙って切り捨てられないように）。
                next_vals[v] = self.coerce_checked(
                    self.env[v], kind, None, None,
                    f"loop assignment to {v}")[0]
        iv_next = self.fresh(var + ".next")
        # nuw は開始値が負にならないと分かるときだけ（-1+1 が poison になる）
        if self.check:
            iv_flags = ""
        else:
            lo_r = self.infer_range(lo_node)
            iv_flags = " nuw nsw" if lo_r and lo_r[0] is not None \
                and lo_r[0] >= 0 else " nsw"
        latch.emit(f"  {iv_next} = add{iv_flags} i32 {iv}, 1")
        latch.term = f"  br label %{header.name}"

        header.lines = [ln.replace("%IVNEXT", iv_next) for ln in header.lines]
        # %NEXT_a は %NEXT_a2 の接頭辞になるため、長い名前から
        # 置換する（a を先に置換すると a2 の phi が壊れる）
        for v in sorted(phi_vars, key=len, reverse=True):
            header.lines = [ln.replace(f"%NEXT_{v}", next_vals[v]) for ln in header.lines]

        # ループメタデータ（@unroll等）
        loop_props = [f"!{{!\"llvm.loop.mustprogress\"}}"]
        if auto_unroll:
            # const 決め打ちの定数回数ループは完全展開
            loop_props.append(f"!{{!\"llvm.loop.unroll.enable\"}}")
            loop_props.append(f"!{{!\"llvm.loop.unroll.full\"}}")
        for name, arg, *_ in ([] if self.check else anns):
            if name == "tune" and isinstance(arg, dict):
                # @tune(unroll=[...]) 等は選択値をメタデータに焼き込む
                if "unroll" in arg:
                    loop_props.append(f"!{{!\"llvm.loop.unroll.enable\"}}")
                    loop_props.append(
                        f"!{{!\"llvm.loop.unroll.count\", "
                        f"i32 {self.tune_values['unroll']}}}")
                if "simd" in arg:
                    loop_props.append(
                        f"!{{!\"llvm.loop.vectorize.enable\", i1 true}}")
                    loop_props.append(
                        f"!{{!\"llvm.loop.vectorize.width\", "
                        f"i32 {self.tune_values['simd']}}}")
                if "interleave" in arg:
                    loop_props.append(
                        f"!{{!\"llvm.loop.interleave.count\", "
                        f"i32 {self.tune_values['interleave']}}}")
                continue
            if name == "unroll":
                loop_props.append(f"!{{!\"llvm.loop.unroll.enable\"}}")
                if arg and arg != "full":
                    loop_props.append(f"!{{!\"llvm.loop.unroll.count\", i32 {arg}}}")
                elif arg == "full":
                    loop_props.append(f"!{{!\"llvm.loop.unroll.full\"}}")
            if name == "simd":
                loop_props.append(f"!{{!\"llvm.loop.vectorize.enable\", i1 true}}")
                if arg and isinstance(arg, str) and arg.isdigit():
                    loop_props.append(
                        f"!{{!\"llvm.loop.vectorize.width\", i32 {arg}}}")
            if name == "interleave" and isinstance(arg, str) and arg.isdigit():
                loop_props.append(f"!{{!\"llvm.loop.interleave.count\", i32 {arg}}}")
            if name == "ivdep":
                # ivdep相当: 依存なし前提（parallel accessは付けず、
                # vectorize有効化とセットで使う）
                loop_props.append(f"!{{!\"llvm.loop.vectorize.enable\", i1 true}}")
        prop_ids = [self.meta(p) for p in loop_props]
        loop_id = self.meta("!{" + ", ".join(["!LOOPSELF"] + [f"!{i}" for i in prop_ids]) + "}")
        # 自己参照を実IDに置換
        self.metadata = [(i, t.replace("!LOOPSELF", f"!{loop_id}")) for i, t in self.metadata]
        self.meta_ids = {t: i for i, t in self.metadata}
        latch.term += f", !llvm.loop !{loop_id}"

        # ループ後はheader phiが値（0回実行でも正しい）
        for v in phi_vars:
            self.env[v] = phi_ssa[v]
        if ctx["breaks"]:
            # break がある: header（条件が偽）と各 break を出口で合流
            self._merge_exit_edges(exit_b, header, ctx["breaks"],
                                   phi_vars, phi_ssa, saved_env)
        self.env[var] = (iv, "i32", None)
        # ループ内で初めて定義された変数は外に持ち出さない
        for v in list(self.env):
            if v not in saved_env and v != var:
                del self.env[v]
        self.cur = exit_b

    # ----- while / break / continue -----
    # ループごとの文脈。break / continue は「辺のブロック」を1つ作って
    # そこへ飛び、その時点の変数の値（env）を覚える。ループの終わりで
    # latch（continue）と出口（break）にまとめて phi を張る。辺ごとに
    # 別ブロックにするのは、型合わせの命令を分岐の手前に置くため。
    def _push_loop(self, kind, anns):
        if not hasattr(self, "loop_stack"):
            self.loop_stack = []
        ctx = {"kind": kind, "anns": anns, "breaks": [], "conts": []}
        self.loop_stack.append(ctx)
        return ctx

    def _pop_loop(self, ctx):
        self.loop_stack.pop()

    def gen_loop_jump(self, op):
        stack = getattr(self, "loop_stack", [])
        if not stack:
            raise ValueError(f"{op} outside a loop (for / while)")
        ctx = stack[-1]
        if op == "break" and any(a == "simd" for a, *_ in ctx["anns"]):
            raise ValueError(
                "break in a @simd loop: a loop that can exit early is "
                "not vectorized; drop @simd or move the exit test out "
                "of the loop")
        edge = self.new_block(f"{op}.edge")
        self.cur.term = f"  br label %{edge.name}"
        ctx["breaks" if op == "break" else "conts"].append(
            (edge, dict(self.env)))
        # 後続の文は gen_block が到達不能ブロックへ置く（cur は終端済み）

    def _edge_value(self, env, v, kind, what):
        """辺の env の変数 v を、合流先の kind に合わせた値にする
        （self.cur が辺のブロックのときに呼ぶ）。latch と同じ規則。"""
        val = env[v]
        if is_ptr_kind(kind) or is_ptr_kind(val[1]):
            if val[1] != kind:
                if is_ptr_kind(kind) and is_ptr_kind(val[1]):
                    raise self._ptr_mismatch(val[1], kind, what)
                raise ValueError(
                    f"loop assigns {self._kind_desc(val[1])} "
                    f"to {v} of type {self._kind_desc(kind)}")
            return val[0], val[2]
        # 合流も代入と同じ検査を通す。ループ内で型違いに再宣言したり
        # 型注釈なし変数へ広い型・float を代入したりすると env の型が
        # phi の型と食い違うが、素の coerce だと黙って trunc / fptosi
        # されて「暗黙切り捨て・float->整数はエラー」をすり抜ける。
        return self.coerce_checked(val, kind, None, None, what)[0], val[2]

    def _phi_ty(self, kind):
        if is_ptr_kind(kind):
            return "ptr"
        return llvm_of_kind(kind)

    def _merge_loop_edges(self, latch, body_end, conts, phi_vars,
                          phi_ssa, saved_env):
        """continue の辺と本体の終わりを latch で合流し、self.env を
        latch での値にする（latch のあとの処理はそのまま使える）。"""
        edges = list(conts)
        if body_end.term is None:
            edges.append((body_end, dict(self.env)))
        incoming = {v: [] for v in phi_vars}
        for blk, env in edges:
            self.cur = blk
            for v in phi_vars:
                val, scope = self._edge_value(
                    env, v, phi_ssa[v][1], f"loop assignment to {v}")
                incoming[v].append((val, blk.name, scope))
            blk.term = f"  br label %{latch.name}"
        phis = []
        for v in phi_vars:
            kind = phi_ssa[v][1]
            vals = incoming[v]
            scope = saved_env[v][2]
            for _val, _b, sc in vals:
                scope = self.merge_scope(scope, sc) \
                    if (is_ptr_kind(kind) or is_struct_kind(kind)) \
                    else scope
            if len(vals) == 1 or all(x[0] == vals[0][0] for x in vals):
                self.env[v] = (vals[0][0], kind, scope)
                continue
            p = self.fresh(v + ".latch")
            phis.append(f"  {p} = phi {self._phi_ty(kind)} " + ", ".join(
                f"[ {val}, %{b} ]" for val, b, _sc in vals))
            self.env[v] = (p, kind, scope)
        latch.lines = phis + latch.lines

    def _merge_exit_edges(self, exit_b, header_end, breaks, phi_vars,
                          phi_ssa, saved_env):
        """break の辺と、条件が偽で抜ける header を出口で合流する。"""
        incoming = {v: [(phi_ssa[v][0], header_end.name, phi_ssa[v][2])]
                    for v in phi_vars}
        for blk, env in breaks:
            self.cur = blk
            for v in phi_vars:
                val, scope = self._edge_value(
                    env, v, phi_ssa[v][1], f"value of {v} at break")
                incoming[v].append((val, blk.name, scope))
            blk.term = f"  br label %{exit_b.name}"
        phis = []
        for v in phi_vars:
            kind = phi_ssa[v][1]
            vals = incoming[v]
            scope = phi_ssa[v][2]
            for _val, _b, sc in vals[1:]:
                scope = self.merge_scope(scope, sc) \
                    if (is_ptr_kind(kind) or is_struct_kind(kind)) \
                    else scope
            if all(x[0] == vals[0][0] for x in vals):
                self.env[v] = (vals[0][0], kind, scope)
                continue
            p = self.fresh(v + ".exit")
            phis.append(f"  {p} = phi {self._phi_ty(kind)} " + ", ".join(
                f"[ {val}, %{b} ]" for val, b, _sc in vals))
            self.env[v] = (p, kind, scope)
        exit_b.lines = phis + exit_b.lines

    def gen_while(self, s):
        cond_node, body = s.args
        anns = s.value or []
        for a, arg, *_ in anns:
            if a == "assume":
                self.gen_assume(arg)
        pre = self.cur
        header = self.new_block("while.header")
        body_b = self.new_block("while.body")
        latch = self.new_block("while.latch")
        exit_b = self.new_block("while.exit")
        pre.term = f"  br label %{header.name}"

        modified = self.assigned_vars(body)
        phi_vars = [v for v in sorted(modified) if v in self.env]
        saved_env = dict(self.env)
        self.cur = header
        phi_ssa = {}
        for v in phi_vars:
            old, kind, scope = saved_env[v]
            if kind.startswith("ptr"):
                ty = "ptr"
            elif kind == "const":
                ty, kind = "i32", "i32"
            elif kind == "fconst":
                ty, kind = "float", "float"
                old = fmt_float(float(old), "float")
            else:
                ty = llvm_of_kind(kind)
            p = self.fresh(v + ".phi")
            header.emit(f"  {p} = phi {ty} [ {old}, %{pre.name} ], [ %NEXT_{v}, %{latch.name} ]")
            phi_ssa[v] = (p, kind, scope)
            self.env[v] = phi_ssa[v]
        cond = self.to_bool(self.gen_expr(cond_node))
        header_end = self.cur   # 条件に && / || があるとブロックが増える
        header_end.term = (f"  br i1 {cond[0]}, label %{body_b.name}, "
                           f"label %{exit_b.name}")
        header_env = dict(self.env)

        self.cur = body_b
        ctx = self._push_loop("while", anns)
        self.gen_block(body)
        self._pop_loop(ctx)
        body_end = self.cur
        if ctx["conts"]:
            self._merge_loop_edges(latch, body_end, ctx["conts"],
                                   phi_vars, phi_ssa, saved_env)
        elif body_end.term is None:
            body_end.term = f"  br label %{latch.name}"
        self.cur = latch
        next_vals = {}
        for v in phi_vars:
            val, _scope = self._edge_value(
                self.env, v, phi_ssa[v][1], f"loop assignment to {v}")
            next_vals[v] = val
        latch.term = f"  br label %{header.name}"
        for v in sorted(phi_vars, key=len, reverse=True):
            header.lines = [ln.replace(f"%NEXT_{v}", next_vals[v])
                            for ln in header.lines]
        loop_props = ([] if cond_node.op == "num"
                      else ['!{!"llvm.loop.mustprogress"}'])
        for name, arg, *_ in ([] if self.check else anns):
            if name == "unroll":
                loop_props.append('!{!"llvm.loop.unroll.enable"}')
                if arg and arg != "full":
                    loop_props.append(f'!{{!"llvm.loop.unroll.count", i32 {arg}}}')
                elif arg == "full":
                    loop_props.append('!{!"llvm.loop.unroll.full"}')
        prop_ids = [self.meta(p) for p in loop_props]
        loop_id = self.meta("!{" + ", ".join(["!LOOPSELF"] + [f"!{i}" for i in prop_ids]) + "}")
        self.metadata = [(i, t.replace("!LOOPSELF", f"!{loop_id}")) for i, t in self.metadata]
        self.meta_ids = {t: i for i, t in self.metadata}
        latch.term += f", !llvm.loop !{loop_id}"

        self.env = dict(header_env)
        for v in phi_vars:
            self.env[v] = phi_ssa[v]
        if ctx["breaks"]:
            self._merge_exit_edges(exit_b, header_end, ctx["breaks"],
                                   phi_vars, phi_ssa, saved_env)
        for v in list(self.env):
            if v not in saved_env:
                del self.env[v]
        self.cur = exit_b

    # ----- 短絡評価の && / || -----
    def gen_logic(self, node):
        op = node.value
        a = self.gen_expr(node.args[0])
        if is_vec(a[1]):
            raise ValueError(
                f"{op} works on scalar conditions; for vec<i1,N> masks "
                "use & | ^ (both sides are evaluated, lane by lane)")
        a = self.to_bool(a)
        a_end = self.cur
        rhs_b = self.new_block("logic.rhs")
        join_b = self.new_block("logic.join")
        if op == "&&":
            a_end.term = f"  br i1 {a[0]}, label %{rhs_b.name}, label %{join_b.name}"
            short = "false"
        else:
            a_end.term = f"  br i1 {a[0]}, label %{join_b.name}, label %{rhs_b.name}"
            short = "true"
        self.cur = rhs_b
        b = self.gen_expr(node.args[1])
        if is_vec(b[1]):
            raise ValueError(
                f"{op} works on scalar conditions; for vec<i1,N> masks "
                "use & | ^ (both sides are evaluated, lane by lane)")
        b = self.to_bool(b)
        b_end = self.cur
        b_end.term = f"  br label %{join_b.name}"
        self.cur = join_b
        r = self.fresh("logic")
        join_b.emit(f"  {r} = phi i1 [ {short}, %{a_end.name} ], [ {b[0]}, %{b_end.name} ]")
        return (r, "i1", None)

    # ----- @parallel for（マルチスレッド並列実行） -----
    # 前提: イテレーション間に依存がないことをプログラマが宣言する。
    # チェックはしない。嘘なら未定義動作（データ競合）。
    # 実装: ループ本体をワーカ関数にアウトラインし、キャプチャ変数と
    # 担当範囲 [lo, hi) をコンテキスト構造体で渡す。スレッドは
    # 生成IR内蔵のプール（pthread + mutex/cond）を使い回す。
    # 静的分割: chunk = ceil(total / T)、メインスレッドが chunk 0 を実行。
    def _parallel_captures(self, var, body):
        # スコープを追跡しながら読み取り（キャプチャ）と書き込みを集める。
        # 外側変数への書き込みは、代入・複合代入・swapだけでなく
        # 型注釈付き宣言（sum: f32 = ...）とタプル代入
        # （(s, c) = addcarry(...)）でもコンパイルエラーにする。
        # 宣言が外側変数と同名なら、それはローカル宣言ではなく
        # キャプチャ変数の書き換えとして扱う（黙ってローカル化しない）。
        # 本体で先に宣言したローカルへの書き込み・再宣言は可。
        reads = set()
        outer = set(self.env)

        def fail_write(names):
            raise ValueError(
                "@parallel loop writes captured variable(s) "
                + ", ".join(sorted(names))
                + " (declare a differently-named local inside the loop; "
                  "reductions unsupported)")

        def walk_expr(x, locals_):
            if isinstance(x, Node):
                if x.op == "var":
                    if x.value in locals_ or x.value in self.statics \
                            or x.value in self.consts:
                        pass   # const は焼き込み済み。キャプチャ不要
                    elif x.value in outer:
                        reads.add(x.value)
                    else:
                        raise ValueError(
                            "unknown variable(s) in @parallel loop: "
                            + x.value)
                for a in x.args:
                    walk_expr(a, locals_)
            elif isinstance(x, (list, tuple)):
                for a in x:
                    walk_expr(a, locals_)

        loop_depth = [0]   # @parallel 本体の中の入れ子ループの深さ（break の可否）
        def walk_block(stmts, locals_):
            # locals_ はこのブロックで見えているローカル名の集合。
            # ブロック内で宣言した名前は呼び出し側に返して伝播させる
            # （for/if の内側で宣言したものは外に持ち出さない）。
            locals_ = set(locals_)
            for s in stmts:
                if s.op == "static":
                    raise ValueError(
                        "static declaration inside @parallel loop is not "
                        "supported (declare it in the enclosing function)")
                elif s.op == "decl":
                    walk_expr(s.args[1], locals_)
                    if (s.value in outer or s.value in self.statics) \
                            and s.value not in locals_:
                        fail_write([s.value])
                    locals_.add(s.value)
                elif s.op == "tuple_assign":
                    walk_expr(s.args[0], locals_)
                    bad = [n for n in s.value
                           if (n in outer or n in self.statics)
                           and n not in locals_]
                    if bad:
                        fail_write(bad)
                    locals_.update(s.value)
                elif s.op == "assign":
                    walk_expr(s.args[0], locals_)
                    if (s.value in outer or s.value in self.statics) \
                            and s.value not in locals_:
                        fail_write([s.value])
                    locals_.add(s.value)
                elif s.op in ("compound", "field_assign"):
                    lhs = s.args[0]
                    root = lhs
                    while root.op == "field":
                        root = root.args[0]
                    if root.op == "var":
                        # p.x += 1 / p.x = v は p への書き込み
                        if root.value in outer \
                                and root.value not in locals_:
                            fail_write([root.value])
                        if root.value not in locals_ \
                                and root.value not in self.statics:
                            raise ValueError(
                                "unknown variable(s) in @parallel loop: "
                                + root.value)
                        walk_expr(lhs, locals_ | {root.value})
                    else:
                        walk_expr(lhs, locals_)
                    walk_expr(s.args[1], locals_)
                elif s.op == "swap":
                    bad = [n for n in s.value
                           if n in outer and n not in locals_]
                    if bad:
                        fail_write(bad)
                    for n in s.value:
                        if n not in locals_:
                            raise ValueError(
                                "unknown variable(s) in @parallel loop: " + n)
                elif s.op == "seq":
                    locals_ = walk_block(s.args[0], locals_)
                elif s.op == "assume":
                    walk_expr(s.args[0], locals_)
                elif s.op == "store":
                    walk_expr(s.args[0], locals_)
                    walk_expr(s.args[1], locals_)
                elif s.op == "expr_stmt":
                    walk_expr(s.args[0], locals_)
                elif s.op == "return":
                    raise ValueError(
                        "return inside @parallel loop is not supported")
                elif s.op == "break":
                    if loop_depth[0] == 0:
                        raise ValueError(
                            "break in a @parallel loop: iterations run on "
                            "several threads at once, so there is no "
                            "single point to stop; use continue to skip "
                            "an iteration, or a plain for loop")
                elif s.op == "continue":
                    pass  # その回を飛ばすだけなのでどのスレッドでも成り立つ
                elif s.op == "while":
                    for a, arg, *_ in (s.value or []):
                        if a == "assume":
                            walk_expr(arg, locals_)
                    walk_expr(s.args[0], locals_)
                    loop_depth[0] += 1
                    walk_block(s.args[1], locals_)
                    loop_depth[0] -= 1
                elif s.op == "for":
                    if any(a == "parallel" for a, *_ in s.value[1]):
                        raise ValueError(
                            "nested @parallel is not supported")
                    for a, arg, *_ in s.value[1]:
                        if a == "assume":
                            walk_expr(arg, locals_)
                    walk_expr(s.args[0], locals_)
                    walk_expr(s.args[1], locals_)
                    loop_depth[0] += 1
                    walk_block(s.args[2], locals_ | {s.value[0]})
                    loop_depth[0] -= 1
                elif s.op == "if":
                    for a, arg, *_ in (s.value or []):
                        if a == "assume":
                            walk_expr(arg, locals_)
                    walk_expr(s.args[0], locals_)
                    then_locals = walk_block(s.args[1], locals_)
                    else_locals = walk_block(s.args[2], locals_)
                    # 両分岐で宣言された名前だけ後続で見える
                    locals_ |= (then_locals & else_locals)
                else:
                    walk_expr(s, locals_)
            return locals_

        walk_block(body, {var})
        captures = []
        for name in sorted(reads - {var}):
            ssa, kind, scope = self.env[name]
            if kind == "const":
                kind = "i32"
            elif kind == "fconst":
                ssa, kind = fmt_float(float(ssa), "float"), "float"
            if kind in ("pair_i64", "void"):
                raise ValueError(f"cannot capture {name} of kind {kind}")
            captures.append((name, ssa, kind, scope,
                             self.ptr_extents.get(ssa)))
        return captures

    def _ctx_layout(self, captures):
        """コンテキスト構造体の型文字列とサイズ（64バイト境界にパディング）。"""
        fields = [(kind, llvm_of_kind(kind))
                  for _n, _s, kind, _sc, _e in captures]
        fields += [("i32", "i32"), ("i32", "i32")]   # lo, hi（hiは排他的）
        offset, max_align = 0, 1
        for kind, _ty in fields:
            if kind.startswith("ptr"):
                size = align = 8
            elif is_vec(kind):
                # マスク <N x i1> は詰め格納でサイズがレーン数と
                # 違う。LLVM レイアウトと一致させるため size_of_kind
                # 経由にする（数値 vec では従来と同値）。
                size = self.size_of_kind(kind)
                align = align_of(kind)
            elif is_struct_kind(kind):
                size = self.size_of_kind(kind)
                align = self.align_of_kind(kind)
            else:
                size = align = align_of(kind)
            offset = (offset + align - 1) // align * align + size
            max_align = max(max_align, align)
        total = (offset + max_align - 1) // max_align * max_align
        padded = (total + 63) // 64 * 64
        tys = [ty for _k, ty in fields]
        if padded > total:
            tys.append(f"[{padded - total} x i8]")
        return "{ " + ", ".join(tys) + " }", padded

    def gen_host_parallel_for(self, s, has_acc=False, acc_arg=None):
        """@parallel(host): スレッドを作らず、part/parts 引数で決まる
        担当範囲だけを通常の for として実行する。

        範囲 [lo, end) を parts 個に分け、端数は前の part から
        1回ずつ配る（part < total % parts の part が1回多い）。
        parts が回数より多ければ余った part は空。part/parts が
        範囲外（parts <= 0、part < 0、part >= parts）なら何もしない。
        計算は i64 で行い、担当範囲の端は元の範囲内なので i32 に
        戻せる（inclusive で hi = i32 最大のときだけ end が範囲を
        超えるが、それは通常の inclusive ループでも溢れる形）。
        プール/pthread のコードは一切出さないので Windows でも使える。
        """
        var, anns, inclusive = s.value
        lo_node, hi_node, body = s.args
        if self.in_kernel:
            raise ValueError(
                "@parallel(host) cannot be used in a @kernel")
        if "part" not in self.env or "parts" not in self.env:
            raise ValueError(
                "@parallel(host) loop outside a function prepared "
                "for it (part/parts parameters missing)")
        lo = self.coerce_checked(
            self.gen_expr(lo_node), "i32", lo_node, None,
            "loop bound")[0]
        hi = self.coerce_checked(
            self.gen_expr(hi_node), "i32", hi_node, None,
            "loop bound")[0]
        part = self.env["part"][0]
        parts = self.env["parts"][0]
        emit = self.cur.emit
        lo64 = self.fresh("host.lo64")
        emit(f"  {lo64} = sext i32 {lo} to i64")
        hi64 = self.fresh("host.hi64")
        emit(f"  {hi64} = sext i32 {hi} to i64")
        end64 = hi64
        if inclusive:
            end64 = self.fresh("host.end64")
            emit(f"  {end64} = add i64 {hi64}, 1")
        total_raw = self.fresh("host.total.raw")
        emit(f"  {total_raw} = sub i64 {end64}, {lo64}")
        total = self.fresh("host.total")
        self.declare("declare i64 @llvm.smax.i64(i64, i64)")
        emit(f"  {total} = call i64 @llvm.smax.i64"
             f"(i64 {total_raw}, i64 0)")
        part64 = self.fresh("host.part64")
        emit(f"  {part64} = sext i32 {part} to i64")
        parts64 = self.fresh("host.parts64")
        emit(f"  {parts64} = sext i32 {parts} to i64")
        # 有効判定。無効なら担当範囲を空 [lo, lo) にする。
        # 除算は parts>=1 に寄せた値で行い、ゼロ除算を避ける。
        parts_safe = self.fresh("host.parts.safe")
        emit(f"  {parts_safe} = call i64 @llvm.smax.i64"
             f"(i64 {parts64}, i64 1)")
        base = self.fresh("host.base")
        emit(f"  {base} = udiv i64 {total}, {parts_safe}")
        rem = self.fresh("host.rem")
        emit(f"  {rem} = urem i64 {total}, {parts_safe}")
        extra = self.fresh("host.extra")
        emit(f"  {extra} = icmp ult i64 {part64}, {rem}")
        # part が負なら符号なしで巨大になり extra は偽、後段の
        # 有効判定でも落ちる
        len0 = self.fresh("host.len0")
        emit(f"  {len0} = select i1 {extra}, i64 1, i64 0")
        length = self.fresh("host.len")
        emit(f"  {length} = add i64 {base}, {len0}")
        # 開始オフセット = part*base + min(part, rem)
        self.declare("declare i64 @llvm.umin.i64(i64, i64)")
        min_pr = self.fresh("host.min.part.rem")
        emit(f"  {min_pr} = call i64 @llvm.umin.i64"
             f"(i64 {part64}, i64 {rem})")
        off_mul = self.fresh("host.off.mul")
        emit(f"  {off_mul} = mul i64 {part64}, {base}")
        off = self.fresh("host.off")
        emit(f"  {off} = add i64 {off_mul}, {min_pr}")
        start64 = self.fresh("host.start64")
        emit(f"  {start64} = add i64 {lo64}, {off}")
        stop64 = self.fresh("host.stop64")
        emit(f"  {stop64} = add i64 {start64}, {length}")
        ok_parts = self.fresh("host.ok.parts")
        emit(f"  {ok_parts} = icmp sgt i32 {parts}, 0")
        ok_lo = self.fresh("host.ok.lo")
        emit(f"  {ok_lo} = icmp sge i32 {part}, 0")
        ok_hi = self.fresh("host.ok.hi")
        emit(f"  {ok_hi} = icmp slt i32 {part}, {parts}")
        ok1 = self.fresh("host.ok1")
        emit(f"  {ok1} = and i1 {ok_parts}, {ok_lo}")
        ok = self.fresh("host.ok")
        emit(f"  {ok} = and i1 {ok1}, {ok_hi}")
        chunk_lo64 = self.fresh("host.chunk.lo64")
        emit(f"  {chunk_lo64} = select i1 {ok}, i64 {start64}, "
             f"i64 {lo64}")
        chunk_hi64 = self.fresh("host.chunk.hi64")
        emit(f"  {chunk_hi64} = select i1 {ok}, i64 {stop64}, "
             f"i64 {lo64}")
        chunk_lo = self.fresh("host.chunk.lo")
        emit(f"  {chunk_lo} = trunc i64 {chunk_lo64} to i32")
        chunk_hi = self.fresh("host.chunk.hi")
        emit(f"  {chunk_hi} = trunc i64 {chunk_hi64} to i32")
        self.env["__host.lo"] = (chunk_lo, "i32", None)
        self.env["__host.hi"] = (chunk_hi, "i32", None)
        sub_anns = [(a, arg, ln) for a, arg, ln in anns
                    if a not in ("parallel", "assume")]
        loop = Node("for",
                    [Node("var", [], "__host.lo"),
                     Node("var", [], "__host.hi"), body],
                    (var, sub_anns, False),
                    line=s.line, file=getattr(s, "file", ""))
        saved = self.in_host_parallel
        self.in_host_parallel = True
        try:
            self.gen_for(loop)
        finally:
            self.in_host_parallel = saved
            self.env.pop("__host.lo", None)
            self.env.pop("__host.hi", None)

    def gen_parallel_for(self, s):
        if _is_windows_triple(self.target_triple):
            # スレッドプールは pthread 前提。Windows ではリンクで
            # pthread_create 等が未定義になるので生成時に止める。
            _var, _anns, _inc = s.value
            _ln = next((ln for a, _arg, ln in _anns
                        if a == "parallel"), s.line)
            raise ValueError(
                f"{_loc(getattr(s, 'file', ''), _ln)}: @parallel is "
                f"not supported on Windows targets "
                f"({self.target_triple}): the thread pool needs "
                f"pthread (pthread_create etc. would be undefined "
                f"at link time)")
        if self.in_parallel_worker:
            raise ValueError("nested @parallel is not supported")
        var, anns, inclusive = s.value
        lo_node, hi_node, body = s.args
        hint = 0
        for a, arg, *_ in anns:
            if a == "parallel" and arg and arg.isdigit():
                hint = int(arg)
        for a, arg, *_ in anns:
            if a == "assume":
                self.gen_assume(arg)
        captures = self._parallel_captures(var, body)
        ctx_ty, ctx_size = self._ctx_layout(captures)
        self.parallel_counter += 1
        worker = f"dragster.par.{self.fn_name}.{self.parallel_counter}"
        self.used_parallel = True
        self.has_parallel_loop = True
        self.pending_parallel.append({
            "name": worker, "var": var, "body": body,
            "anns": [(a, arg, ln) for a, arg, ln in anns if a not in ("parallel", "assume")],
            "captures": [(n, kind, scope, ext)
                         for n, _ssa, kind, scope, ext in captures],
            "ctx_ty": ctx_ty, "statics": dict(self.statics),
            "static_symbols": dict(self.static_symbols),
            "scope_names": list(self.scope_names),
            # 合流 scope（三項演算子で選んだ ptr 等）の readonly
            # 前提と alias 関係をワーカ側でも落とさない
            "ptr_scope_attrs": {k: set(v) for k, v
                                in self.ptr_scope_attrs.items()},
            "scope_parents": {k: set(v) for k, v
                              in self.scope_parents.items()},
            "fast_math": self.fast_math, "fn_name": self.fn_name,
            "var_types": {n: self.var_types[n]
                          for n, *_ in captures
                          if n in self.var_types},
        })
        self.declare("declare ptr @llvm.stacksave.p0()")
        self.declare("declare void @llvm.stackrestore.p0(ptr)")

        lo = self.coerce_checked(self.gen_expr(lo_node), "i32", lo_node, None, "loop bound")[0]
        hi = self.coerce_checked(self.gen_expr(hi_node), "i32", hi_node, None, "loop bound")[0]
        end = hi
        if inclusive:
            end = self.fresh("par.end")
            self.cur.emit(f"  {end} = add i32 {hi}, 1")
        total = self.fresh("par.total")
        self.cur.emit(f"  {total} = sub i32 {end}, {lo}")
        if self.check:
            ok = self.fresh("check.par.range")
            self.cur.emit(f"  {ok} = icmp sge i32 {total}, 0")
            self.gen_check(ok, f"@parallel loop range in {self.fn_name} "
                               "is negative")
        pre = self.cur
        nonempty = self.fresh("par.nonempty")
        pre.emit(f"  {nonempty} = icmp sgt i32 {total}, 0")
        setup_b = self.new_block("par.setup")
        fill_header = self.new_block("par.fill.header")
        fill_body = self.new_block("par.fill.body")
        run_b = self.new_block("par.run")
        single_b = self.new_block("par.single")
        dispatch_b = self.new_block("par.dispatch")
        join_b = self.new_block("par.join")
        exit_b = self.new_block("par.exit")
        pre.term = (f"  br i1 {nonempty}, label %{setup_b.name}, "
                    f"label %{exit_b.name}")

        self.cur = setup_b
        nthreads = self.fresh("par.threads")
        setup_b.emit(f"  {nthreads} = call i32 @dragster.pool.ensure(i32 {hint})")
        tmp = self.fresh("par.chunk.tmp")
        setup_b.emit(f"  {tmp} = add i32 {total}, {nthreads}")
        tmp2 = self.fresh("par.chunk.tmp")
        setup_b.emit(f"  {tmp2} = sub i32 {tmp}, 1")
        chunk = self.fresh("par.chunk")
        setup_b.emit(f"  {chunk} = udiv i32 {tmp2}, {nthreads}")
        sp = self.fresh("par.sp")
        setup_b.emit(f"  {sp} = call ptr @llvm.stacksave.p0()")
        ctxs = self.fresh("par.ctxs")
        setup_b.emit(f"  {ctxs} = alloca {ctx_ty}, i32 {nthreads}, align 64")
        setup_b.term = f"  br label %{fill_header.name}"

        self.cur = fill_header
        t = self.fresh("par.t")
        fill_header.emit(
            f"  {t} = phi i32 [ 0, %{setup_b.name} ], [ %PAR_TNEXT, %{fill_body.name} ]")
        fill_cond = self.fresh("par.fill.cond")
        fill_header.emit(f"  {fill_cond} = icmp slt i32 {t}, {nthreads}")
        fill_header.term = (f"  br i1 {fill_cond}, label %{fill_body.name}, "
                            f"label %{run_b.name}")

        self.cur = fill_body
        ctx = self.fresh("par.ctx")
        fill_body.emit(f"  {ctx} = getelementptr inbounds {ctx_ty}, "
                       f"ptr {ctxs}, i32 {t}")
        for i, (_name, ssa, kind, _scope, _ext) in enumerate(captures):
            field = self.fresh("par.field")
            fill_body.emit(f"  {field} = getelementptr inbounds {ctx_ty}, "
                           f"ptr {ctx}, i32 0, i32 {i}")
            align = 8 if kind.startswith("ptr") else self.align_of_kind(kind)
            fill_body.emit(f"  store {llvm_of_kind(kind)} {ssa}, ptr {field}, "
                           f"align {align}")
        start_raw = self.fresh("par.start.raw")
        off = self.fresh("par.off")
        fill_body.emit(f"  {off} = mul i32 {t}, {chunk}")
        fill_body.emit(f"  {start_raw} = add i32 {lo}, {off}")
        start = self.fresh("par.start")
        fill_body.emit(f"  {start} = call i32 @llvm.smin.i32"
                       f"(i32 {start_raw}, i32 {end})")
        stop_raw = self.fresh("par.stop.raw")
        fill_body.emit(f"  {stop_raw} = add i32 {start}, {chunk}")
        stop = self.fresh("par.stop")
        fill_body.emit(f"  {stop} = call i32 @llvm.smin.i32"
                       f"(i32 {stop_raw}, i32 {end})")
        for j, val in enumerate((start, stop)):
            field = self.fresh("par.field")
            fill_body.emit(f"  {field} = getelementptr inbounds {ctx_ty}, "
                           f"ptr {ctx}, i32 0, i32 {len(captures) + j}")
            fill_body.emit(f"  store i32 {val}, ptr {field}, align 4")
        t_next = self.fresh("par.t.next")
        fill_body.emit(f"  {t_next} = add i32 {t}, 1")
        fill_body.term = f"  br label %{fill_header.name}"
        fill_header.lines = [ln.replace("%PAR_TNEXT", t_next)
                             for ln in fill_header.lines]

        self.cur = run_b
        ctx0 = self.fresh("par.ctx0")
        run_b.emit(f"  {ctx0} = getelementptr inbounds {ctx_ty}, "
                   f"ptr {ctxs}, i32 0")
        is_single = self.fresh("par.is.single")
        run_b.emit(f"  {is_single} = icmp eq i32 {nthreads}, 1")
        run_b.term = (f"  br i1 {is_single}, label %{single_b.name}, "
                      f"label %{dispatch_b.name}")

        self.cur = single_b
        single_b.emit(f"  call void @{worker}(ptr {ctx0})")
        single_b.term = f"  br label %{join_b.name}"

        self.cur = dispatch_b
        dispatch_b.emit(
            f"  call void @dragster.pool.begin(ptr @{worker}, ptr {ctxs}, "
            f"i64 {ctx_size}, i32 {nthreads})")
        dispatch_b.emit(f"  call void @{worker}(ptr {ctx0})")
        dispatch_b.emit("  call void @dragster.pool.end()")
        dispatch_b.term = f"  br label %{join_b.name}"

        self.cur = join_b
        join_b.emit(f"  call void @llvm.stackrestore.p0(ptr {sp})")
        join_b.term = f"  br label %{exit_b.name}"
        self.cur = exit_b

    def gen_parallel_worker(self, job):
        saved = (self.fn_name, self.blocks, self.cur, self.counter, self.env,
                 self.statics, self.static_symbols, self.scope_names,
                 self.ret_kind, self.fast_math, self.in_parallel_worker,
                 self.var_types, getattr(self, "ret_type", None),
                 self.ptr_extents, self._unroll_factor,
                 self.ptr_scope_attrs, self.scope_parents)
        self.fn_name = job["fn_name"]
        self.blocks = []
        self.counter = 0
        self.env = {}
        self.inject_tunes()
        self.inject_consts()
        self.ptr_extents = {}
        self.ptr_scope_attrs = {k: set(v) for k, v
                                in job["ptr_scope_attrs"].items()}
        self.scope_parents = {k: set(v) for k, v
                              in job["scope_parents"].items()}
        self._unroll_factor = 1
        self.statics = job["statics"]
        self.static_symbols = job["static_symbols"]
        self.scope_names = job["scope_names"]
        self.ret_kind = "void"
        self.ret_type = Type("void")
        self.var_types = dict(job.get("var_types", {}))
        self.fast_math = job["fast_math"]
        self.in_parallel_worker = True
        try:
            entry = self.new_block("entry")
            self.cur = entry
            ctx_ty = job["ctx_ty"]
            for i, (name, kind, scope, extent) in enumerate(job["captures"]):
                field = self.fresh("par.field")
                entry.emit(f"  {field} = getelementptr inbounds {ctx_ty}, "
                           f"ptr %ctx, i32 0, i32 {i}")
                align = 8 if kind.startswith("ptr") else self.align_of_kind(kind)
                val = self.fresh(name)
                entry.emit(f"  {val} = load {llvm_of_kind(kind)}, ptr {field}, "
                           f"align {align}")
                self.env[name] = (val, kind, scope)
                if extent is not None:
                    self.ptr_extents[val] = extent
            for j, key in enumerate(("__par.lo", "__par.hi")):
                field = self.fresh("par.field")
                entry.emit(f"  {field} = getelementptr inbounds {ctx_ty}, "
                           f"ptr %ctx, i32 0, i32 {len(job['captures']) + j}")
                val = self.fresh("par.range")
                entry.emit(f"  {val} = load i32, ptr {field}, align 4")
                self.env[key] = (val, "i32", None)
            loop = Node("for",
                        [Node("var", [], "__par.lo"),
                         Node("var", [], "__par.hi"), job["body"]],
                        (job["var"], job["anns"], False))
            self.gen_for(loop)
            if self.cur.term is None:
                self.cur.term = "  ret void"
            tattrs = " ".join(self.target_attrs())
            out = [f"define internal void @{job['name']}(ptr noundef %ctx) "
                   f"local_unnamed_addr nounwind"
                   f"{' ' + tattrs if tattrs else ''} {{"]
            for b in self.blocks:
                out.append(f"{b.name}:")
                out.extend(b.lines)
                if b.term:
                    out.append(b.term)
            out.append("}")
            return out
        finally:
            (self.fn_name, self.blocks, self.cur, self.counter, self.env,
             self.statics, self.static_symbols, self.scope_names,
             self.ret_kind, self.fast_math,
             self.in_parallel_worker, self.var_types,
             self.ret_type, self.ptr_extents,
             self._unroll_factor, self.ptr_scope_attrs,
             self.scope_parents) = saved

    # スピン待機の上限（タイムスタンプカウンタのサイクル数）。
    # 2^22 は TSC 2〜4GHz で約1〜2ms。回数（pause×N）で数えると
    # pause の重さがCPUで10倍違い（約10〜140サイクル）、速いCPUでは
    # 十数μsで眠ってしまう。眠ったワーカは起床待ちに加え、別コアで
    # 起きると担当chunkのキャッシュ（L2）を失う。
    POOL_SPIN_CYCLES = 1 << 22

    @staticmethod
    def pool_runtime(check=False, sleep_name=None, sleep_internal=False):
        # スレッドプール（pthread）。mutex/condはglibc x86_64の
        # PTHREAD_MUTEX_INITIALIZER / PTHREAD_COND_INITIALIZER（全ゼロ）。
        # check=True のときだけ、スレッド数がアフィニティCPU数を
        # 超えたら一度だけ stderr に警告するコードを足す（処理は止めない）。
        # sleep_name（--export-pool-sleep の名前）か sleep_internal
        # （Dragster 内組み込み参照）のときだけ、眠らせるための
        # フラグ・待機ループの確認・sleep 関数を足す。どちらも無い
        # 既定の出力は従来と1文字も変わらない。
        pool = r'''
@dragster.pool.mutex = internal global [40 x i8] zeroinitializer, align 8
@dragster.pool.cond.work = internal global [48 x i8] zeroinitializer, align 8
@dragster.pool.cond.done = internal global [48 x i8] zeroinitializer, align 8
@dragster.pool.job.fn = internal global ptr null, align 64
@dragster.pool.job.ctx = internal global ptr null, align 8
@dragster.pool.job.ctx.size = internal global i64 0, align 8
@dragster.pool.job.active = internal global i32 0, align 8
@dragster.pool.generation = internal global i64 0, align 64
@dragster.pool.remaining = internal global i32 0, align 64
@dragster.pool.busy = internal global i32 0, align 64
@dragster.pool.sleeping = internal global i32 0, align 64
@dragster.pool.threads = internal global i32 0
@dragster.pool.atfork.registered = internal global i32 0
@dragster.pool.threads.cap = internal global i32 64
; 各ワーカが処理済みの世代。begin は全ワーカが前世代を
; 見終わるまで次を公開しない（active 外のワーカは待たれ
; ないので、遅れたまま次ジョブの ctx を掴む事故を防ぐ）
@dragster.pool.ack = internal global [64 x i64] zeroinitializer, align 64
@dragster.pool.env.name = private unnamed_addr constant [17 x i8] c"DRAGSTER_THREADS\00"

declare i32 @pthread_mutex_lock(ptr)
declare i32 @pthread_mutex_unlock(ptr)
declare i32 @pthread_cond_wait(ptr, ptr)
declare i32 @pthread_cond_broadcast(ptr)
declare i32 @pthread_cond_signal(ptr)
declare i32 @pthread_create(ptr, ptr, ptr, ptr)
declare i32 @pthread_detach(i64)
declare i32 @pthread_atfork(ptr, ptr, ptr)
declare i32 @sched_getaffinity(i32, i64, ptr)
declare i64 @llvm.ctpop.i64(i64)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1 immarg)
declare ptr @getenv(ptr)
declare i32 @atoi(ptr)
declare i64 @sysconf(i64)
declare void @abort() noreturn
declare void @llvm.x86.sse2.pause()
declare i64 @llvm.readcyclecounter()

; fork後の子プロセス用: プールのスレッドは子に存在しないので
; 状態を初期化する（mutex/condもゼロ初期化に戻す）。
; atfork登録フラグは保持する（次のforkでもハンドラが効くため）。
define internal void @dragster.pool.atfork.child() {
entry:
  call void @llvm.memset.p0.i64(ptr @dragster.pool.mutex, i8 0, i64 40, i1 false)
  call void @llvm.memset.p0.i64(ptr @dragster.pool.cond.work, i8 0, i64 48, i1 false)
  call void @llvm.memset.p0.i64(ptr @dragster.pool.cond.done, i8 0, i64 48, i1 false)
  store ptr null, ptr @dragster.pool.job.fn, align 8
  store ptr null, ptr @dragster.pool.job.ctx, align 8
  store i64 0, ptr @dragster.pool.job.ctx.size, align 8
  store i32 0, ptr @dragster.pool.job.active, align 4
  store atomic i64 0, ptr @dragster.pool.generation release, align 8
  store atomic i32 0, ptr @dragster.pool.remaining release, align 4
  store atomic i32 0, ptr @dragster.pool.busy release, align 4
  store atomic i32 0, ptr @dragster.pool.sleeping release, align 4
  store i32 0, ptr @dragster.pool.threads, align 4
  store i32 64, ptr @dragster.pool.threads.cap, align 4
  call void @llvm.memset.p0.i64(ptr @dragster.pool.ack, i8 0, i64 512, i1 false)
  ret void
}

; アフィニティで使えるCPU数（コンテナのtaskset/cpuset制限を反映）。
; 取得失敗・0ならオンラインCPU数にフォールバック。
define internal i32 @dragster.pool.cpu.count() {
entry:
  %set = alloca [16 x i64], align 8
  call void @llvm.memset.p0.i64(ptr %set, i8 0, i64 128, i1 false)
  %r = call i32 @sched_getaffinity(i32 0, i64 128, ptr %set)
  %ok = icmp eq i32 %r, 0
  br i1 %ok, label %count.header, label %fallback
count.header:
  %i = phi i32 [ 0, %entry ], [ %i.next, %count.body ]
  %acc = phi i64 [ 0, %entry ], [ %acc.next, %count.body ]
  %more = icmp slt i32 %i, 16
  br i1 %more, label %count.body, label %count.done
count.body:
  %i64 = zext i32 %i to i64
  %word.ptr = getelementptr inbounds [16 x i64], ptr %set, i64 0, i64 %i64
  %word = load i64, ptr %word.ptr, align 8
  %bits = call i64 @llvm.ctpop.i64(i64 %word)
  %acc.next = add i64 %acc, %bits
  %i.next = add i32 %i, 1
  br label %count.header
count.done:
  %positive = icmp sgt i64 %acc, 0
  br i1 %positive, label %use.affinity, label %fallback
use.affinity:
  %n = trunc i64 %acc to i32
  ret i32 %n
fallback:
  %sys = call i64 @sysconf(i64 84)
  %sys.n = trunc i64 %sys to i32
  ret i32 %sys.n
}

; スレッド数を決めてプールを必要分まで拡張し、使う総スレッド数
; （メイン含む）を返す。優先順位: DRAGSTER_THREADS > hint(@parallel(N))
; > アフィニティCPU数。1..64にクランプ。
; pthread_create が失敗したら、作れた分だけで実行する（ハング回避。
; 失敗したtid以降は作らないのでchunkの欠番は生じない）。
define internal i32 @dragster.pool.ensure(i32 %hint) {
entry:
  %th = alloca i64, align 8
  %lock.r = call i32 @pthread_mutex_lock(ptr @dragster.pool.mutex)
  %registered = load i32, ptr @dragster.pool.atfork.registered, align 4
  %need.register = icmp eq i32 %registered, 0
  br i1 %need.register, label %register, label %decide
register:
  %atfork.r = call i32 @pthread_atfork(ptr null, ptr null, ptr @dragster.pool.atfork.child)
  store i32 1, ptr @dragster.pool.atfork.registered, align 4
  br label %decide
decide:
  %env = call ptr @getenv(ptr @dragster.pool.env.name)
  %has.env = icmp ne ptr %env, null
  br i1 %has.env, label %from.env, label %from.hint
from.env:
  %env.n = call i32 @atoi(ptr %env)
  br label %clamp
from.hint:
  %hint.pos = icmp sgt i32 %hint, 0
  br i1 %hint.pos, label %use.hint, label %from.cpu
use.hint:
  br label %clamp
from.cpu:
  %cpu.n = call i32 @dragster.pool.cpu.count()
  br label %clamp
clamp:
  %desired.raw = phi i32 [ %env.n, %from.env ], [ %hint, %use.hint ], [ %cpu.n, %from.cpu ]
  %d1 = call i32 @llvm.smax.i32(i32 %desired.raw, i32 1)
  %cap = load i32, ptr @dragster.pool.threads.cap, align 4
  %desired = call i32 @llvm.smin.i32(i32 %d1, i32 %cap)
  %cur = load i32, ptr @dragster.pool.threads, align 4
  %need = icmp sgt i32 %desired, %cur
  br i1 %need, label %expand, label %done
expand:
  ; 新規ワーカには「作成時点の世代」を渡す。0 から始めると
  ; 過去のジョブを新規と誤認して終わった ctx を再実行し、
  ; 起動時に現在世代を読むと公開直後のジョブを取りこぼす。
  %gen.snap = load atomic i64, ptr @dragster.pool.generation acquire, align 8
  %start0 = call i32 @llvm.smax.i32(i32 %cur, i32 1)
  br label %create.header
create.header:
  %tid = phi i32 [ %start0, %expand ], [ %tid.next, %create.ok ]
  %more = icmp slt i32 %tid, %desired
  br i1 %more, label %create.body, label %create.done
create.body:
  %tid64 = zext i32 %tid to i64
  %ack.ptr = getelementptr inbounds [64 x i64], ptr @dragster.pool.ack, i64 0, i64 %tid64
  store atomic i64 %gen.snap, ptr %ack.ptr release, align 8
  %gen.hi = shl i64 %gen.snap, 32
  %arg64 = or i64 %tid64, %gen.hi
  %arg = inttoptr i64 %arg64 to ptr
  %create.r = call i32 @pthread_create(ptr %th, ptr null, ptr @dragster.pool.worker, ptr %arg)
  %created = icmp eq i32 %create.r, 0
  br i1 %created, label %create.ok, label %create.fail
create.ok:
  %th.val = load i64, ptr %th, align 8
  %detach.r = call i32 @pthread_detach(i64 %th.val)
  %tid.next = add i32 %tid, 1
  br label %create.header
create.fail:
  ; tid番のワーカが作れなかった。存在するのはメイン+1..tid-1番で
  ; 総スレッド数は tid。ここで打ち切ってその分で実行し、
  ; 以後は tid を上限として再試行しない。
  store i32 %tid, ptr @dragster.pool.threads.cap, align 4
  br label %create.done
create.done:
  %actual = phi i32 [ %desired, %create.header ], [ %tid, %create.fail ]
  store i32 %actual, ptr @dragster.pool.threads, align 4
  br label %done.actual
done:
  br label %done.actual
done.actual:
  %result = phi i32 [ %desired, %done ], [ %actual, %create.done ]
  %unlock.r = call i32 @pthread_mutex_unlock(ptr @dragster.pool.mutex)
  ret i32 %result
}

; プールワーカ: 世代番号の変化でジョブを拾う。担当chunkは tid 番。
; tid >= active のワーカはそのジョブを飛ばして待機に戻る。
; 次ジョブがすぐ来る前提で短時間スピン（pause付き）してから
; cond 待機に落ちる。ジョブ公開はロックフリー（generation の
; release store + fence seq_cst）で、寝ているワーカがいる時だけ
; broadcast する。fence は起こし忘れ（Dekker型）防止に必須。
define internal ptr @dragster.pool.worker(ptr %arg) {
entry:
  %arg64 = ptrtoint ptr %arg to i64
  %tid = trunc i64 %arg64 to i32
  %tid64 = zext i32 %tid to i64
  ; 作成時点の世代（ensure が arg 上位32bit に詰めた）を
  ; 「見た」ことにして始める
  %gen.entry = lshr i64 %arg64, 32
  %spin.t.entry = call i64 @llvm.readcyclecounter()
  br label %spin
spin:
  %seen = phi i64 [ %gen.entry, %entry ], [ %seen, %spin.next ], [ %work.gen, %after ]
  %spin.start = phi i64 [ %spin.t.entry, %entry ], [ %spin.start, %spin.next ], [ %spin.t.after, %after ]
  %gen = load atomic i64, ptr @dragster.pool.generation acquire, align 8
  %changed = icmp ne i64 %gen, %seen
  br i1 %changed, label %maybe.work, label %spin.check
spin.check:
  %spin.now = call i64 @llvm.readcyclecounter()
  %spin.elapsed = sub i64 %spin.now, %spin.start
  %spin.timeout = icmp uge i64 %spin.elapsed, SPIN_CYCLES
  br i1 %spin.timeout, label %sleep.lock, label %spin.next
spin.next:
  call void @llvm.x86.sse2.pause()
  br label %spin
sleep.lock:
  %sleep.seen = phi i64 [ %seen, %spin.check ], [ %work.gen, %skip ]
  %lock.r = call i32 @pthread_mutex_lock(ptr @dragster.pool.mutex)
  %sleeping = load atomic i32, ptr @dragster.pool.sleeping acquire, align 4
  %sleeping.inc = add i32 %sleeping, 1
  store atomic i32 %sleeping.inc, ptr @dragster.pool.sleeping release, align 4
  ; Dekker型の起こし忘れ防止: sleeping の store と直後の generation の
  ; load の順序を保証する（本体側の generation store -> sleeping load と
  ; 対。x86でも store->load は入れ替わるため fence が要る）。
  fence seq_cst
  br label %sleep.check
sleep.check:
  %sleep.gen = load atomic i64, ptr @dragster.pool.generation acquire, align 8
  %sleep.changed = icmp ne i64 %sleep.gen, %sleep.seen
  br i1 %sleep.changed, label %sleep.wake, label %sleep.wait
sleep.wait:
  %wait.r = call i32 @pthread_cond_wait(ptr @dragster.pool.cond.work, ptr @dragster.pool.mutex)
  br label %sleep.check
sleep.wake:
  %sleeping2 = load atomic i32, ptr @dragster.pool.sleeping acquire, align 4
  %sleeping.dec = sub i32 %sleeping2, 1
  store atomic i32 %sleeping.dec, ptr @dragster.pool.sleeping release, align 4
  %unlock.r = call i32 @pthread_mutex_unlock(ptr @dragster.pool.mutex)
  br label %maybe.work
maybe.work:
  %work.gen = phi i64 [ %gen, %spin ], [ %sleep.gen, %sleep.wake ]
  %active = load i32, ptr @dragster.pool.job.active, align 4
  %mine = icmp slt i32 %tid, %active
  br i1 %mine, label %grab, label %skip
skip:
  %ack.ptr.skip = getelementptr inbounds [64 x i64], ptr @dragster.pool.ack, i64 0, i64 %tid64
  store atomic i64 %work.gen, ptr %ack.ptr.skip release, align 8
  br label %sleep.lock
grab:
  %fn = load ptr, ptr @dragster.pool.job.fn, align 8
  %base = load ptr, ptr @dragster.pool.job.ctx, align 8
  %size = load i64, ptr @dragster.pool.job.ctx.size, align 8
  %off = mul i64 %tid64, %size
  %ctx = getelementptr i8, ptr %base, i64 %off
  call void %fn(ptr %ctx)
  %rem.old = atomicrmw sub ptr @dragster.pool.remaining, i32 1 acq_rel, align 4
  %rem.new = sub i32 %rem.old, 1
  %last = icmp eq i32 %rem.new, 0
  br i1 %last, label %signal, label %after
signal:
  %lock2.r = call i32 @pthread_mutex_lock(ptr @dragster.pool.mutex)
  %signal.r = call i32 @pthread_cond_signal(ptr @dragster.pool.cond.done)
  %unlock2.r = call i32 @pthread_mutex_unlock(ptr @dragster.pool.mutex)
  br label %after
after:
  %ack.ptr.after = getelementptr inbounds [64 x i64], ptr @dragster.pool.ack, i64 0, i64 %tid64
  store atomic i64 %work.gen, ptr %ack.ptr.after release, align 8
  %spin.t.after = call i64 @llvm.readcyclecounter()
  br label %spin
}

; ジョブ公開。並列ループの再入（ネスト・複数スレッドからの同時呼び出し）は
; 未対応で abort する。公開はロックフリーで、cond 待機中のワーカが
; いる場合のみ broadcast する（スピン中のワーカは generation を見る）。
define internal void @dragster.pool.begin(ptr %fn, ptr %ctx, i64 %size, i32 %active) {
entry:
  %busy.old = atomicrmw xchg ptr @dragster.pool.busy, i32 1 acq_rel, align 4
  %is.busy = icmp ne i32 %busy.old, 0
  br i1 %is.busy, label %trap, label %publish
trap:
  call void @abort()
  unreachable
publish:
  ; 前世代を全ワーカが見終わるまで待つ。active 外だった
  ; ワーカが遅れて起き、終わったジョブの ctx を掴むのを防ぐ
  %gen.prev = load atomic i64, ptr @dragster.pool.generation acquire, align 8
  %pool.n = load i32, ptr @dragster.pool.threads, align 4
  br label %ack.header
ack.header:
  %ack.tid = phi i32 [ 1, %publish ], [ %ack.next, %ack.next.blk ]
  %ack.more = icmp slt i32 %ack.tid, %pool.n
  br i1 %ack.more, label %ack.body, label %publish.go
ack.body:
  %ack.tid64 = zext i32 %ack.tid to i64
  %ack.ptr = getelementptr inbounds [64 x i64], ptr @dragster.pool.ack, i64 0, i64 %ack.tid64
  br label %ack.spin
ack.spin:
  %ack.gen = load atomic i64, ptr %ack.ptr acquire, align 8
  %ack.done = icmp uge i64 %ack.gen, %gen.prev
  br i1 %ack.done, label %ack.next.blk, label %ack.pause
ack.pause:
  call void @llvm.x86.sse2.pause()
  br label %ack.spin
ack.next.blk:
  %ack.next = add i32 %ack.tid, 1
  br label %ack.header
publish.go:
  store ptr %fn, ptr @dragster.pool.job.fn, align 8
  store ptr %ctx, ptr @dragster.pool.job.ctx, align 8
  store i64 %size, ptr @dragster.pool.job.ctx.size, align 8
  store i32 %active, ptr @dragster.pool.job.active, align 4
  %rem = sub i32 %active, 1
  store atomic i32 %rem, ptr @dragster.pool.remaining release, align 4
  %gen = load atomic i64, ptr @dragster.pool.generation acquire, align 8
  %gen.next = add i64 %gen, 1
  store atomic i64 %gen.next, ptr @dragster.pool.generation release, align 8
  ; Dekker型の起こし忘れ防止（ワーカ側 sleeping store -> generation load
  ; と対）。これがないと両者が古い値を見て broadcast を省き、
  ; ワーカが cond_wait で眠ったまま固まる。
  fence seq_cst
  %sleeping = load atomic i32, ptr @dragster.pool.sleeping acquire, align 4
  %any.sleeping = icmp sgt i32 %sleeping, 0
  br i1 %any.sleeping, label %wake, label %done
wake:
  %lock.r = call i32 @pthread_mutex_lock(ptr @dragster.pool.mutex)
  %bcast.r = call i32 @pthread_cond_broadcast(ptr @dragster.pool.cond.work)
  %unlock.r = call i32 @pthread_mutex_unlock(ptr @dragster.pool.mutex)
  br label %done
done:
  ret void
}

define internal void @dragster.pool.end() {
entry:
  %spin.start = call i64 @llvm.readcyclecounter()
  br label %spin
; ワーカ完了が近い前提でスピンしてから cond 待機に落ちる（上限は時間）
spin:
  %spin.rem = load atomic i32, ptr @dragster.pool.remaining acquire, align 4
  %spin.done = icmp eq i32 %spin.rem, 0
  br i1 %spin.done, label %finish, label %spin.check
spin.check:
  %spin.now = call i64 @llvm.readcyclecounter()
  %spin.elapsed = sub i64 %spin.now, %spin.start
  %spin.timeout = icmp uge i64 %spin.elapsed, SPIN_CYCLES
  br i1 %spin.timeout, label %lock, label %spin.next
spin.next:
  call void @llvm.x86.sse2.pause()
  br label %spin
lock:
  %lock.r = call i32 @pthread_mutex_lock(ptr @dragster.pool.mutex)
  br label %check
check:
  %rem = load atomic i32, ptr @dragster.pool.remaining acquire, align 4
  %done = icmp eq i32 %rem, 0
  br i1 %done, label %finish.locked, label %wait
wait:
  %wait.r = call i32 @pthread_cond_wait(ptr @dragster.pool.cond.done, ptr @dragster.pool.mutex)
  br label %check
finish.locked:
  %unlock.r = call i32 @pthread_mutex_unlock(ptr @dragster.pool.mutex)
  br label %finish
finish:
  store atomic i32 0, ptr @dragster.pool.busy release, align 4
  ret void
}

'''.strip("\n").replace("SPIN_CYCLES", str(Codegen.POOL_SPIN_CYCLES))
        if sleep_name or sleep_internal:
            pool = _pool_add_sleep(pool, sleep_name)
        if not check:
            return pool
        # --check 版だけ: 警告済みフラグと書式を足し、ensure の出口で
        # 使うスレッド数とアフィニティCPU数を比べる。待機の仕組み
        # （スピン・cond・fence）には触らない。
        pool = pool.replace(
            "@dragster.pool.env.name =",
            "@dragster.pool.warned = internal global i32 0\n"
            "@dragster.pool.warn.fmt = private unnamed_addr constant "
            "[178 x i8] c\"dragster check warning: @parallel uses %d "
            "threads but only %d CPU(s) are available (affinity); "
            "oversubscription can be extremely slow. Set "
            "DRAGSTER_THREADS to leave cores free.\\0A\\00\"\n"
            "@dragster.pool.env.name =", 1)
        pool = pool.replace(
            "declare i64 @sysconf(i64)",
            "declare i64 @sysconf(i64)\n"
            "declare i32 @snprintf(ptr, i64, ptr, ...)", 1)
        pool = pool.replace(
            "  store i32 64, ptr @dragster.pool.threads.cap, align 4\n"
            "  ret void\n}\n\n; アフィニティ",
            "  store i32 64, ptr @dragster.pool.threads.cap, align 4\n"
            "  store i32 0, ptr @dragster.pool.warned, align 4\n"
            "  ret void\n}\n\n; アフィニティ", 1)
        old_exit = """done.actual:
  %result = phi i32 [ %desired, %done ], [ %actual, %create.done ]
  %unlock.r = call i32 @pthread_mutex_unlock(ptr @dragster.pool.mutex)
  ret i32 %result
}"""
        new_exit = """done.actual:
  %result = phi i32 [ %desired, %done ], [ %actual, %create.done ]
  %warned = load i32, ptr @dragster.pool.warned, align 4
  %already = icmp ne i32 %warned, 0
  br i1 %already, label %unlock.ret, label %check.cores
check.cores:
  %cores = call i32 @dragster.pool.cpu.count()
  %over = icmp sgt i32 %result, %cores
  br i1 %over, label %warn, label %unlock.ret
warn:
  store i32 1, ptr @dragster.pool.warned, align 4
  %warn.buf = alloca [256 x i8], align 1
  %warn.len = call i32 (ptr, i64, ptr, ...) @snprintf(ptr %warn.buf, i64 256, ptr @dragster.pool.warn.fmt, i32 %result, i32 %cores)
  %warn.len64 = sext i32 %warn.len to i64
  %warn.r = call i64 @write(i32 2, ptr %warn.buf, i64 %warn.len64)
  br label %unlock.ret
unlock.ret:
  %unlock.r = call i32 @pthread_mutex_unlock(ptr @dragster.pool.mutex)
  ret i32 %result
}"""
        assert pool.count(old_exit) == 1
        return pool.replace(old_exit, new_exit, 1)


    # ----- alias scope候補の事前収集 -----
    def collect_scopes(self, params, body):
        names = []

        def add(n):
            # scope名は関数名で名前空間を分ける（モジュール共有メタデータのため）
            n = f"{self.fn_name}:{n}"
            if n not in names:
                names.append(n)

        for pname, pty in params:
            if pty.kind == "ptr":
                add(pname)
        for s in body:
            if s.op == "static":
                add(s.value)
                ty = s.args[0]
                if ty.kind == "soa" and ty.elem is not None \
                        and ty.elem.name in self.structs:
                    # フィールド配列ごとに別scope（互いにnoalias）
                    for fname, _fty in self.structs[ty.elem.name]:
                        add(f"{s.value}.{fname}")

        def walk(x):
            if isinstance(x, Node):
                if x.op in ("assign", "decl"):
                    add(x.value)
                elif x.op == "tuple_assign":
                    for n in x.value:
                        add(n)
                elif x.op == "index" and x.args[0].op == "var" \
                        and x.args[0].value in self.statics \
                        and x.args[1].op == "num":
                    add(f"{x.args[0].value}[{x.args[1].value}]")
                for a in x.args:
                    walk(a)
            elif isinstance(x, (list, tuple)):
                for a in x:
                    walk(a)

        walk(body)
        return names

    # ----- 関数・モジュール全体 -----
    def _type_has_fast(self, ty, seen=None):
        if ty is None:
            return False
        if "fast" in ty.attrs:
            return True
        if ty.kind == "struct":
            seen = seen or set()
            if ty.name in seen:
                return False   # ptr 経由の自己参照で止まる
            seen.add(ty.name)
            return any(self._type_has_fast(fty, seen)
                       for _fn, fty in self.structs.get(ty.name, []))
        return self._type_has_fast(ty.elem, seen)

    def _body_has_fast(self, body):
        def walk(x):
            if isinstance(x, Type):
                return self._type_has_fast(x)
            if isinstance(x, Node):
                return any(walk(a) for a in x.args)
            if isinstance(x, (list, tuple)):
                return any(walk(a) for a in x)
            return False
        return walk(body)

    @staticmethod
    def _fn_from_header(fn):
        f = getattr(fn, "file", "") or ""
        return f.endswith(".dsrh")

    def gen_function(self, fn):
        params, ret, body = fn.args
        name, anns = fn.value
        self.fn = fn
        self.fn_name = name
        self.blocks = []
        self.counter = 0
        self.env = {}
        self.inject_tunes()
        self.inject_consts()
        self.ptr_extents = {}
        self._unroll_factor = 1
        self.branchless_depth = 0
        self.var_types = {}
        self.statics = {}
        self.static_symbols = {}
        self.ret_kind = self.kind_of(ret)
        self.ret_type = ret
        self.fast_math = any(a == "fastmath" for a, *_ in anns) \
            or any(self._type_has_fast(pty) for _n, pty in params) \
            or self._type_has_fast(ret) or self._body_has_fast(body)
        for s in body:
            if s.op == "static":
                ty = s.args[0]
                if s.value in self.statics:
                    raise ValueError(
                        f"duplicate static {s.value} in {name}")
                if self._type_contains_mask(ty):
                    raise ValueError(
                        f"static {s.value} in {name}: vec<i1,N> "
                        "masks are values, not storage; keep the "
                        "mask in a local variable, parameter, or "
                        "return value (store vmask(m) as u64 if it "
                        "must be kept)")
                if ty.kind in ("array", "soa") and (
                        s.value in self.consts
                        or s.value.startswith("tune_")
                        and s.value[5:] in self.tune_knobs):
                    raise ValueError(
                        f"static buffer {s.value} in {name} "
                        "collides with a compile-time constant")
                self.statics[s.value] = ty
                symbol = f"{name}.{s.value}"
                self.static_symbols[s.value] = symbol
                # @parallel から呼ばれる関数の static は thread_local
                # （ワーカ間で共有せず競合を避ける）。それ以外は共有。
                tls = "thread_local " if name in self.thread_local_fns else ""
                # ヘッダ（.dsrh）の関数の static は、同じヘッダを import
                # した別の .dsr と同じ1個を共有する（関数側と同じく
                # weak_odr で、リンク時に1つにまとまる）。
                link = "weak_odr dso_local" if self._fn_from_header(fn) \
                    else "internal"
                self.globals.append(
                    f"@{symbol} = {link} {tls}global {self.llvm_type_of(ty)} "
                    f"zeroinitializer, align 64")
                if ty.kind == "soa":
                    # 未使用でも型の誤り（非スカラーフィールド等）は
                    # ここで落とす。intフィールドは範囲前提を
                    # フィールドscopeへ付ける。
                    for fname, fty in self._soa_fields(ty):
                        if fty.kind == "int":
                            self.range_by_scope[
                                f"{name}:{s.value}.{fname}"] = \
                                (fty.lo, fty.hi)
                leaf = leaf_type(ty)
                if leaf.kind == "int":
                    self.range_by_scope[f"{name}:{s.value}"] = (leaf.lo, leaf.hi)
        self.scope_names = self.collect_scopes(params, body)
        is_kernel = any(a == "kernel" for a, *_ in anns)
        group_size = next((int(arg) for a, arg, *_ in anns
                           if a == "group"), None)
        self.in_kernel = is_kernel
        self.kernel_group_size = group_size
        self.local_arrays = {}
        kernel_ptr_params = []

        param_strs = []
        for pname, pty in params:
            if pname in self.consts:
                raise ValueError(
                    f"parameter {pname} of {name} collides with const")
            if self._is_static_buffer(pname):
                raise ValueError(
                    f"parameter {pname} of {name} collides with "
                    f"static buffer {pname}")
            self.var_types[pname] = pty
            if pty.kind == "ptr":
                # 形前提の検証は本番/検査の両方で行う（タイポ検出）
                size, padded = self.ptr_premise(pty)
                scope_attrs = {a.split("=", 1)[0] for a in pty.attrs}
                if not scope_attrs & {"mut", "write", "writeonly"}:
                    scope_attrs.add("readonly")   # mut無し=読み取り専用
                self.ptr_scope_attrs[f"{name}:{pname}"] = scope_attrs
                elem_kind = ptr_kind_of(
                    pty, self.simd_bits, self.tune_values,
                    self.consts).removeprefix("ptr_")
                if size is not None:
                    self.ptr_extents[f"%{pname}"] = (size, padded)
                attrs = []
                if self.check:
                    # 検査版では前提属性を一切付けない（検査を消させない）
                    param_strs.append(f"ptr %{pname}")
                    self.env[pname] = (f"%{pname}", f"ptr_{elem_kind}",
                                       f"{name}:{pname}")
                    if pty.elem is not None and pty.elem.kind == "int":
                        self.range_by_scope[f"{name}:{pname}"] = \
                            (pty.elem.lo, pty.elem.hi)
                    continue
                writable = any(a in ("mut", "write", "writeonly")
                               for a in pty.attrs)
                for a in pty.attrs:
                    if a.startswith("align="):
                        av = a.split("=", 1)[1]
                        attrs.append(
                            f"align {resolve_size(av, self.tune_values, self.consts) if not av.isdigit() else av}")
                    elif a in ("mut", "write", "fast") \
                            or a.startswith(("size=", "padded=")):
                        pass   # Dragster側の前提。LLVM属性に変換する
                    elif a not in attrs:
                        attrs.append(a)
                if size is not None and size + padded > 0:
                    # 実長+詰め物まで読める前提をそのまま渡す
                    nbytes = (size + padded) * self.size_of_kind(elem_kind)
                    if "nonnull" in pty.attrs:
                        attrs.append(f"dereferenceable({nbytes})")
                    else:
                        attrs.append(f"dereferenceable_or_null({nbytes})")
                attrs.append("noundef")
                if not writable and "readonly" not in attrs:
                    attrs.append("readonly")
                if not self.ptr_param_captured(body, pname):
                    attrs.append(self.nocapture_attr())
                ptr_ty = "ptr addrspace(1)" if is_kernel else "ptr"
                param_strs.append(
                    f"{ptr_ty} {' '.join(attrs)} %{pname}")
                self.env[pname] = (f"%{pname}", f"ptr_{elem_kind}",
                                   f"{name}:{pname}")
                if is_kernel:
                    kernel_ptr_params.append(pname)
                if pty.elem is not None and pty.elem.kind == "int":
                    self.range_by_scope[f"{name}:{pname}"] = \
                        (pty.elem.lo, pty.elem.hi)
            elif pty.kind == "int":
                if self.check:
                    param_strs.append(f"i32 %{pname}")
                else:
                    param_strs.append(
                        f"i32 noundef{self.range_attr(pty.lo, pty.hi)} %{pname}")
                self.env[pname] = (f"%{pname}", "i32", None)
            else:
                k = self.kind_of(pty)
                noundef = "" if self.check else " noundef"
                param_strs.append(f"{llvm_of_kind(k)}{noundef} %{pname}")
                self.env[pname] = (f"%{pname}", k, None)

        entry = self.new_block("entry")
        self.cur = entry
        for pname in kernel_ptr_params:
            # 入口の大域メモリ ptr addrspace(1) を汎用 ptr へ移す。
            # 以後の読み書き・添字・関数受け渡しは通常の ptr 経路を
            # そのまま使う（LLVM が大域由来を辿って最適化する）。
            cast = self.fresh(pname + ".global")
            self.cur.emit(
                f"  {cast} = addrspacecast ptr addrspace(1) "
                f"%{pname} to ptr")
            _ssa, kind, scope = self.env[pname]
            self.env[pname] = (cast, kind, scope)
            if f"%{pname}" in self.ptr_extents:
                self.ptr_extents[cast] = self.ptr_extents.pop(
                    f"%{pname}")
        if self.check:
            # 前提検査モード: 境界の前提を実行時チェックする
            noalias_ptrs = []
            for pname, pty in params:
                if pty.kind == "int":
                    self.check_range(f"%{pname}", pty.lo, pty.hi,
                                     f"param {pname} of {name}")
                elif pty.kind == "ptr":
                    if "nonnull" in pty.attrs:
                        ok = self.fresh("check.nonnull")
                        self.cur.emit(
                            f"  {ok} = icmp ne ptr %{pname}, null")
                        self.gen_check(
                            ok, f"param {pname} of {name} is null")
                    for a in pty.attrs:
                        if a.startswith("align="):
                            av = a.split("=", 1)[1]
                            self.check_align(
                                f"%{pname}",
                                resolve_size(av, self.tune_values,
                                             self.consts),
                                f"param {pname} of {name}")
                    if "noalias" in pty.attrs:
                        noalias_ptrs.append(pname)
                elif pty.kind in ("f16", "f32", "f64") and "fast" in pty.attrs:
                    self.check_finite(self.env[pname],
                                      f"param {pname} of {name}")
            # noalias は範囲（extent）が分からないため基底ポインタの
            # 相異だけ検査する（部分的な検査。重なり全体は見られない）。
            # ただし両方とも読み取り専用（mut/write なし）同士の重なりは
            # 害がないので許す（dot(x, x) のような使い方）。
            writable = {pname: any(a in ("mut", "write", "writeonly")
                                    for a in pty.attrs)
                        for pname, pty in params if pty.kind == "ptr"}
            for i in range(len(noalias_ptrs)):
                for j in range(i + 1, len(noalias_ptrs)):
                    if not writable.get(noalias_ptrs[i]) \
                            and not writable.get(noalias_ptrs[j]):
                        continue
                    ok = self.fresh("check.noalias")
                    self.cur.emit(
                        f"  {ok} = icmp ne ptr %{noalias_ptrs[i]}, "
                        f"%{noalias_ptrs[j]}")
                    self.gen_check(
                        ok, f"params {noalias_ptrs[i]} and "
                            f"{noalias_ptrs[j]} of {name} alias (noalias)")
            # 詰め物前提: 実長の先 padded 要素がゼロであることを読んで
            # 検査する（nonnull/align/noalias 検査の後）
            for pname, pty in params:
                if pty.kind == "ptr":
                    size, padded = self.ptr_premise(pty)
                    if size is not None:
                        self.check_padding_zero(pname, pty, size, padded)
        # @assume(式)（関数注釈）: 入口で前提を宣言する。
        # --check では実行時検査になる。
        for a, arg, *_ in anns:
            if a == "assume":
                self.gen_assume(arg)
        # 前提宣言: 範囲をllvm.assumeでも明示（range属性の二重化）。
        # checkモードでは検査を最適化で消させないため付けない。
        # LLVM 18では range 属性自体が出せないので、assume 側で
        # 下限・上限の両方を明示して前提を落とさない。
        for pname, pty in ([] if self.check else params):
            if pty.kind == "int":
                # ule の一本化は下限が 0 以上の時だけ正しい
                # （負の値は符号なしで巨大になり assume が偽になる）
                if self.llvm_version >= RANGE_ATTR_MIN_LLVM_VERSION \
                        and pty.lo >= 0:
                    c = self.fresh("assume.cmp")
                    self.cur.emit(
                        f"  {c} = icmp ule i32 %{pname}, {pty.hi}")
                    self.cur.emit(f"  call void @llvm.assume(i1 {c})")
                else:
                    for pred, bound in (("sge", pty.lo),
                                        ("sle", pty.hi)):
                        c = self.fresh("assume.cmp")
                        self.cur.emit(
                            f"  {c} = icmp {pred} i32 %{pname}, {bound}")
                        self.cur.emit(
                            f"  call void @llvm.assume(i1 {c})")
        self.gen_block(body)
        if self.cur.term is None:
            # 末尾returnなし: voidはret void、mainはC準拠で0を返す、
            # それ以外は未定義動作（unreachable）
            if self.ret_kind == "void":
                self.cur.term = "  ret void"
            elif name == "main":
                self.cur.term = "  ret i32 0"
            else:
                self.cur.term = "  unreachable"

        # 検査版は前提違反で abort するので willreturn は嘘になる
        fn_attrs = [] if name in self.may_unwind else ["nounwind"]
        if not self.check and name not in self.may_not_return:
            fn_attrs.append("willreturn")
        if name not in self.no_progress:
            fn_attrs.append("mustprogress")
        if any(a == "hot" for a, *_ in anns):
            fn_attrs.append("hot")
        if any(a == "cold" for a, *_ in anns):
            fn_attrs.append("cold")
        if any(a == "pure" for a, *_ in anns):
            # 副作用なし前提。メモリ読みはありうるので memory(read)。
            # 書き込み・static更新・並列実行をする関数に付けたら嘘になる。
            fn_attrs.append("memory(read)")
        if any(a == "inline" for a, *_ in anns):
            fn_attrs.append("alwaysinline")
        if is_kernel and self.gpu_kind == "amdgpu" \
                and group_size is not None:
            fn_attrs.append(
                f'"amdgpu-flat-work-group-size"='
                f'"{group_size},{group_size}"')
        fn_attrs.extend(self.target_attrs())
        if self.check or ret.kind == "void":
            ret_attr = ""
        elif ret.kind == "int":
            ret_attr = f"noundef{self.range_attr(ret.lo, ret.hi)} "
        else:
            ret_attr = "noundef "

        out = []
        # import したヘッダ（.dsrh）の関数は weak_odr にする（C++ の
        # inline 関数と同じ扱い）。同じヘッダを複数の .dsr が import
        # しても、リンク時に定義が1つにまとまる（多重定義で落ちない）。
        # 未使用でも捨てないので、C/C++ 側から直接呼べるのは変わらない。
        linkage = "weak_odr dso_local" if self._fn_from_header(self.fn) \
            else "dso_local"
        call_conv = ""
        meta_suffix = ""
        if is_kernel and self.gpu_kind == "amdgpu":
            call_conv = "amdgpu_kernel "
            if group_size is not None:
                mid = self.meta(
                    f"!{{i32 {group_size}, i32 1, i32 1}}")
                meta_suffix = f" !reqd_work_group_size !{mid}"
        elif is_kernel and self.gpu_kind == "nvptx":
            ann = f'!{{ptr @{name}, !"kernel", i32 1'
            if group_size is not None:
                ann += f', !"maxntidx", i32 {group_size}'
            ann += "}"
            self.nvvm_annotations.append(self.meta(ann))
        out.append(f"define {linkage} {call_conv}{ret_attr}{llvm_of_kind(self.ret_kind)} @{name}"
                   f"({', '.join(param_strs)}) "
                   f"local_unnamed_addr {' '.join(fn_attrs)}{meta_suffix} {{")
        for b in self.blocks:
            out.append(f"{b.name}:")
            out.extend(b.lines)
            if b.term:
                out.append(b.term)
        out.append("}")
        return out

    def extern_declare(self, ext):
        """extern fn の declare 行。前提属性は定義側と同じ規則で
        付ける（--check では付けない）。nounwind 等の関数属性は
        付けない（C側が何をするかは宣言だけでは分からないため）。
        """
        params, ret = ext.args
        name, variadic = ext.value
        param_strs = []
        for _pname, pty in params:
            if pty.kind != "ptr":
                param_strs.append(llvm_of_kind(self.kind_of(pty)))
                continue
            attrs = []
            if not self.check:
                size, padded = self.ptr_premise(pty)
                writable = any(a in ("mut", "write", "writeonly")
                               for a in pty.attrs)
                for a in pty.attrs:
                    if a.startswith("align="):
                        av = a.split("=", 1)[1]
                        attrs.append(
                            f"align {resolve_size(av, self.tune_values, self.consts) if not av.isdigit() else av}")
                    elif a in ("noalias", "nonnull", "readonly",
                               "writeonly") and a not in attrs:
                        attrs.append(a)
                if size is not None and size + padded > 0:
                    elem_kind = ptr_kind_of(
                        pty, self.simd_bits, self.tune_values,
                        self.consts).removeprefix("ptr_")
                    nbytes = (size + padded) * self.size_of_kind(elem_kind)
                    if "nonnull" in pty.attrs:
                        attrs.append(f"dereferenceable({nbytes})")
                    else:
                        attrs.append(
                            f"dereferenceable_or_null({nbytes})")
                if not writable and "readonly" not in attrs \
                        and "writeonly" not in attrs:
                    attrs.append("readonly")
            param_strs.append(
                "ptr" + (f" {' '.join(attrs)}" if attrs else ""))
        if variadic:
            param_strs.append("...")
        return (f"declare {llvm_of_kind(self.kind_of(ret))} "
                f"@{name}({', '.join(param_strs)})")

    def generate(self):
        fn_texts = [self.gen_function(fn) for fn in self.fns]
        # @parallel のワーカ関数を生成（ジョブは関数生成中に登録される）
        while self.pending_parallel:
            fn_texts.append(self.gen_parallel_worker(self.pending_parallel.pop(0)))
        out = []
        for w in sorted(self.warnings):
            out.append(f"; dragster warning: {w}")
        # datalayout は書かない（triple から clang が決める。
        # Linux の m:e と Windows の m:w を固定で書くと片方で誤る）。
        if self.target_triple:
            out.append(f'target triple = "{self.target_triple}"')
        out.append("")
        out.extend(self.globals)
        out.append("")
        out.append("declare void @llvm.assume(i1 noundef)")
        out.append("declare i32 @llvm.smin.i32(i32, i32)")
        out.append("declare i32 @llvm.smax.i32(i32, i32)")
        out.append("declare i64 @llvm.umin.i64(i64, i64)")
        out.append("declare i64 @llvm.umax.i64(i64, i64)")
        out.append("declare float @llvm.minnum.f32(float, float)")
        out.append("declare float @llvm.maxnum.f32(float, float)")
        out.append("declare double @llvm.minnum.f64(double, double)")
        out.append("declare double @llvm.maxnum.f64(double, double)")
        for line in sorted(self.declares):
            if self.used_parallel and \
                    line == "declare i64 @llvm.ctpop.i64(i64)":
                continue   # プールランタイム側でも宣言するため重複させない
            if line not in out:
                out.append(line)
        for ext in self.externs:
            out.append(self.extern_declare(ext))
        if self.check:
            if "write" not in self.extern_names:
                out.append("declare i64 @write(i32, ptr, i64)")
            if not self.used_parallel \
                    and "abort" not in self.extern_names:
                # プールランタイム側でも宣言するため重複させない
                out.append("declare void @abort() noreturn")
            out.append("")
            tattrs = " ".join(self.target_attrs())
            out.append("define internal void @dragster.check.fail"
                       "(ptr %msg, i64 %len)"
                       + (f" {tattrs}" if tattrs else "") + " {")
            out.append("entry:")
            out.append("  %r = call i64 @write(i32 2, ptr %msg, i64 %len)")
            out.append("  call void @abort()")
            out.append("  unreachable")
            out.append("}")
        if self.export_pool_sleep:
            if not self.has_parallel_loop:
                raise ValueError(
                    "--export-pool-sleep: this module has no "
                    "@parallel loop, so there is no thread pool "
                    "to sleep")
            fn_names = {fn.value[0] for fn in self.fns}
            if self.export_pool_sleep in fn_names | \
                    set(self.extern_names):
                raise ValueError(
                    f"--export-pool-sleep={self.export_pool_sleep}: "
                    "name collides with a function in this module")
        if self.used_parallel:
            out.append("")
            pool = self.pool_runtime(
                check=self.check,
                sleep_name=self.export_pool_sleep,
                sleep_internal=(self.pool_sleep_used
                                and not self.export_pool_sleep))
            tattrs = " ".join(self.target_attrs())
            if tattrs:
                # プール関数の define 行末 " {" の前に属性を挿入
                pool = re.sub(r"(?m)^(define internal [^\n]*?) \{$",
                              r"\1 " + tattrs.replace("\\", "\\\\") + " {",
                              pool)
            out.extend(pool.splitlines())
        for lines in fn_texts:
            out.append("")
            out.extend(lines)
        out.append("")
        if self.nvvm_annotations:
            ids = ", ".join(f"!{i}" for i in self.nvvm_annotations)
            out.append(f"!nvvm.annotations = !{{{ids}}}")
        for mid, text in sorted(self.metadata):
            out.append(f"!{mid} = {text}")
        return "\n".join(out) + "\n"


# ---------- コンパイラドライバー ----------
# `dragster -o OUT FILE...` で実行ファイルまで作る。FILE は .dsr /
# .cpp/.cc/.cxx/.c / .ll / .o / .a / .so を混ぜられる。.cpp/.c の中の
# `#include <x.dsr>`（引用符の "x.dsr" はエラー）は x.dsr を探して変換し、
# extern "C" 宣言ヘッダーを作業用フォルダに x.dsr の名前で書き出して
# -I で渡すので、C/C++ 側は .dsr を直接 include する形で書ける。
# 既定は clang/clang++ に -O3 -march=native -flto でまとめて渡す。
# Windows（ホストが Windows、またはビルド用 clang の triple が
# windows/mingw/msvc）では、-flto のリンクに lld が要るので
# -fuse-ld=lld を既定で付け（利用者の -fuse-ld= 指定が優先）、
# -pthread は付けない。-o に拡張子が無ければ .exe を付ける。
# .ll の target triple はビルド用 clang の実効 triple を書く
# （-Woverride-module 警告を出さないため。datalayout は書かない）。
# --cxx=g++ のような非 clang の C++ コンパイラ指定時は、.ll だけ
# clang -c で .o にし（LTO ビットコードは g++ が読めないため -flto
# なし）、残りのコンパイルとリンクは指定コンパイラで行う。
# --tune（値なし）は @tune 候補を tune.py の統計判定で実測選択して
# からビルドする（選択は ~/.cache/dragster/ にCPUキー付きで保存）。
# 計測は候補ごとの実行ファイルを繰り返し実行して時間を測る形なので、
# --tune はベンチマーク的なプログラム向け（実行の副作用も繰り返される）。
# 従来の `dragster in.dsr out.ll`（-o なし）はそのまま動く。


class DriverError(Exception):
    """ドライバーの利用者向けエラー（分かる言葉で出す）。"""


_DRIVER_CXX_EXTS = (".cpp", ".cc", ".cxx", ".c++", ".C")
_DRIVER_C_EXTS = (".c",)
_DRIVER_PASS_EXTS = (".ll", ".o", ".a", ".so", ".dylib")
_INCLUDE_DSR_RE = re.compile(
    r'^\s*#\s*include\s*<([^>]+\.dsr)>', re.M)
# 引用符の #include "x.dsr" は C/C++ コンパイラが include する
# ファイルの隣の x.dsr（Dragster ソースそのもの）を先に見つけて
# しまい、生成ヘッダーより先に読まれて分かりにくい構文エラーになる。
# なので <x.dsr> だけを受け付け、引用符は理由付きのエラーにする。
_INCLUDE_DSR_QUOTED_RE = re.compile(
    r'^\s*#\s*include\s*"([^"]+\.dsr)"', re.M)


def _resolve_tool(name):
    """コマンド名/パスを実在する実行ファイルパスに解決する。"""
    if not name:
        return None
    if os.sep in name:
        return name if os.path.exists(name) else None
    return shutil.which(name)


def _is_windows_host(platform=None):
    return (platform if platform is not None
            else sys.platform).startswith("win")


def _is_windows_triple(triple):
    if not triple:
        return False
    parts = re.split(r"[-_]", triple.lower())
    return any(p.startswith(("windows", "mingw", "msvc"))
               for p in parts)


def _driver_is_windows(triple=None, platform=None):
    """Windows 向けビルドか（ホストか、clang の triple か）。"""
    return _is_windows_host(platform) or _is_windows_triple(triple)


def _driver_output_path(out, windows):
    """-o の出力パス。Windows で拡張子が無ければ .exe を付ける。"""
    if not windows:
        return out
    _root, ext = os.path.splitext(out)
    if ext and ext != ".":
        return out
    return out.rstrip(".") + ".exe"


def _extra_target_arg(extra_flags):
    """素通しフラグから --target の値を取り出す（無ければ None）。"""
    it = iter(extra_flags or [])
    for flag in it:
        if flag.startswith("--target="):
            return flag[len("--target="):] or None
        if flag in ("--target", "-target"):
            return next(it, None)
        if flag.startswith("-target="):
            return flag[len("-target="):] or None
    return None


def _driver_link_flags(windows, extra_flags, link_is_clang):
    """リンク用コンパイラに渡す既定フラグ。

    clang は -flto。Windows ではそのリンクに lld が要るので
    -fuse-ld=lld を既定で付ける（利用者が -fuse-ld= を指定して
    いればそちらを優先し、二重に付けない）。-pthread は
    Windows（MSVC ターゲット）では付けない。
    """
    flags = ["-O3", "-march=native"]
    if link_is_clang:
        flags.append("-flto")
        user_ld = any(
            f == "-fuse-ld" or f.startswith(("-fuse-ld=", "--ld-path"))
            for f in (extra_flags or []))
        if windows and not user_ld:
            flags.append("-fuse-ld=lld")
    if not windows:
        flags.append("-pthread")
    return flags


def _find_clang(cxx=False):
    """ドライバー用 clang/clang++ を探し (path, version) を返す。

    環境変数 DRAGSTER_CLANG / DRAGSTER_CLANGXX が設定されていれば
    それだけを使う（見つからなければ黙って代替せずエラー）。
    無い・18未満は分かる言葉でエラーにする。
    """
    env = os.environ.get("DRAGSTER_CLANGXX" if cxx else "DRAGSTER_CLANG")
    label = "clang++" if cxx else "clang"
    if env:
        path = _resolve_tool(env)
        if path is None:
            raise DriverError(
                f"{label} not found: DRAGSTER_{'CLANGXX' if cxx else 'CLANG'}"
                f"={env!r} does not exist. Dragster needs "
                f"clang/LLVM >= {MIN_LLVM_VERSION} to build executables; "
                f"install clang or point the variable at it")
        candidates = [path]
    else:
        candidates = [shutil.which(label),
                      f"/usr/lib/llvm-23/bin/{label}"]
        candidates = [c for c in candidates if c and os.path.exists(c)]
        if not candidates:
            raise DriverError(
                f"{label} not found in PATH. Dragster needs "
                f"clang/LLVM >= {MIN_LLVM_VERSION} to build executables "
                f"(the .ll-only mode `dragster in.dsr out.ll` works "
                f"without it). Install clang, or set "
                f"DRAGSTER_{'CLANGXX' if cxx else 'CLANG'}=/path/to/{label}")
    path = candidates[0]
    try:
        r = subprocess.run([path, "--version"], capture_output=True,
                           text=True, timeout=10)
        version = parse_clang_version(r.stdout + r.stderr)
    except (OSError, subprocess.SubprocessError):
        version = None
    if version is None:
        raise DriverError(
            f"cannot tell the LLVM version of {path} "
            f"(`{label} --version` gave no version). Dragster needs "
            f"clang/LLVM >= {MIN_LLVM_VERSION}")
    if version < MIN_LLVM_VERSION:
        raise DriverError(
            f"{label} at {path} is LLVM {version}, too old: Dragster "
            f"needs clang/LLVM >= {MIN_LLVM_VERSION}. Install a newer "
            f"clang, or point DRAGSTER_{'CLANGXX' if cxx else 'CLANG'} "
            f"at one")
    return path, version


def _check_clang_tool(path, label):
    """明示指定された clang 系コンパイラの版を確認する。"""
    try:
        r = subprocess.run([path, "--version"], capture_output=True,
                           text=True, timeout=10)
        version = parse_clang_version(r.stdout + r.stderr)
    except (OSError, subprocess.SubprocessError):
        version = None
    if version is None:
        raise DriverError(
            f"cannot tell the LLVM version of {label}={path!r}. "
            f"Dragster needs clang/LLVM >= {MIN_LLVM_VERSION}")
    if version < MIN_LLVM_VERSION:
        raise DriverError(
            f"{label}={path} is LLVM {version}, too old: Dragster "
            f"needs clang/LLVM >= {MIN_LLVM_VERSION}")
    return version


_C_SCALAR = {"int": "int", "i8": "int8_t", "u8": "uint8_t",
             "i16": "int16_t", "u16": "uint16_t", "i32": "int32_t",
             "u32": "uint32_t", "u64": "uint64_t", "f32": "float",
             "f64": "double", "void": "void"}


def _c_type(ty):
    """Dragster 型 -> C 型文字列。C で書けない型は None。

    ptr は mut が無ければ const、noalias は __restrict__。
    要素型なし ptr<...> はバイト列として char* にする（lev の
    const char* 慣習に合わせる）。vec/array は C 宣言できない。
    """
    if ty.kind in _C_SCALAR:
        return _C_SCALAR[ty.kind]
    if ty.kind == "ptr":
        attrs = ty.attrs or []
        restrict = " __restrict__" if "noalias" in attrs else ""
        if ty.elem is None:
            base = "char"
            const = "" if "mut" in attrs else "const "
            return f"{const}{base}*{restrict}"
        inner = _c_type(ty.elem)
        if inner is None:
            return None
        if ty.elem.kind == "ptr":
            const = "" if "mut" in attrs else "const "
            return f"{inner} {const}*{restrict}"
        const = "" if "mut" in attrs else "const "
        return f"{const}{inner}*{restrict}"
    return None


def dsr_header_text(fns, src_name, export_pool_sleep=None):
    """変換した .dsr の extern "C" 宣言ヘッダーを作る。

    定義済み関数だけを宣言する（extern fn は C 側の関数なので出さない。
    main は入口なので出さない）。vec/array/struct を境界に持つ関数は
    C で宣言できないので、コメントで理由を残して飛ばす。
    """
    lines = [
        "#pragma once",
        f"/* generated by dragster from {src_name}; do not edit */",
        "#include <stdint.h>",
        "",
        "#ifdef __cplusplus",
        'extern "C" {',
        "#endif",
        "",
    ]
    for fn in fns:
        params, ret, _body = fn.args
        name, _anns = fn.value
        if name == "main":
            lines.append("/* main: entry point, not declared here */")
            continue
        ret_c = _c_type(ret)
        param_cs = []
        ok = ret_c is not None
        hosts, _plains = _host_loops_in(_body)
        eff_params = list(params)
        if hosts and [pn for pn, _ in eff_params[-2:]] != \
                ["part", "parts"]:
            # @parallel(host): part/parts が最後に自動で付く
            eff_params += [("part", Type("i32")),
                           ("parts", Type("i32"))]
        for pname, pty in eff_params:
            pc = _c_type(pty)
            if pc is None:
                ok = False
                break
            param_cs.append(f"{pc} {pname}")
        if not ok:
            lines.append(
                f"/* {name}: skipped (vec/array/struct at the boundary "
                f"cannot be declared in C) */")
            continue
        lines.append(
            f"{ret_c} {name}({', '.join(param_cs) or 'void'});")
    if export_pool_sleep:
        lines.append(
            "/* stop this module's pool workers spinning; next "
            "@parallel wakes them */")
        lines.append(f"void {export_pool_sleep}(void);")
    lines += ["", "#ifdef __cplusplus", "}", "#endif", ""]
    return "\n".join(lines)


def _scan_dsr_includes(path):
    try:
        with open(path, errors="replace") as f:
            text = f.read()
    except OSError as e:
        raise DriverError(f"{path}: error: {e}") from e
    m = _INCLUDE_DSR_QUOTED_RE.search(text)
    if m:
        line = text.count("\n", 0, m.start()) + 1
        inc = m.group(1)
        raise DriverError(
            f'{path}:{line}: #include "{inc}" is not supported; '
            f"write #include <{inc}> instead (with quotes the C/C++ "
            f"compiler reads the Dragster source {inc} itself instead "
            f"of the generated header)")
    return _INCLUDE_DSR_RE.findall(text)


def _driver_prepare(inputs, extra_flags):
    """入力を分類し、#include <x.dsr> 先を集めて .dsr を読み込む。"""
    search_dirs = []
    it = iter(extra_flags)
    for flag in it:
        if flag.startswith("-I") and len(flag) > 2:
            search_dirs.append(flag[2:])
        elif flag == "-I":
            nxt = next(it, None)
            if nxt:
                search_dirs.append(nxt)
    dsr_paths = []          # 実パス重複なし、順序保持
    dsr_seen = set()
    native_paths = []       # .cpp/.c/.ll/.o/.a/.so（入力順）

    def add_dsr(path):
        real = os.path.realpath(path)
        if real not in dsr_seen:
            dsr_seen.add(real)
            dsr_paths.append(path)

    for path in inputs:
        if not os.path.exists(path):
            raise DriverError(f"input file not found: {path}")
        ext = os.path.splitext(path)[1]
        if ext == ".dsr":
            add_dsr(path)
        elif ext in _DRIVER_CXX_EXTS + _DRIVER_C_EXTS + _DRIVER_PASS_EXTS:
            native_paths.append(path)
        else:
            raise DriverError(
                f"unknown input type {path!r} (want .dsr, .cpp, .c, "
                f".ll, .o, .a or .so)")
    # .cpp/.c の #include <x.dsr> を探して変換対象に足す。
    # 探索順: include するファイルの場所 > カレント > -I 指定 >
    # 明示入力 .dsr のある場所。
    explicit_dirs = [os.path.dirname(os.path.abspath(p))
                     for p in dsr_paths]
    for path in native_paths:
        if os.path.splitext(path)[1] not in \
                _DRIVER_CXX_EXTS + _DRIVER_C_EXTS:
            continue
        for inc in _scan_dsr_includes(path):
            if os.path.isabs(inc):
                candidates = [inc]
            else:
                candidates = [
                    os.path.join(os.path.dirname(
                        os.path.abspath(path)), inc),
                    os.path.join(os.getcwd(), inc)]
                candidates += [os.path.join(d, inc)
                               for d in search_dirs + explicit_dirs]
            found = next((c for c in candidates
                          if os.path.exists(c)), None)
            if found is None:
                raise DriverError(
                    f"{path}: #include <{inc}> not found "
                    f"(searched: {', '.join(candidates)}). "
                    f"Pass the .dsr file explicitly or add -I<dir>")
            add_dsr(found)
    # ヘッダーは x.dsr の名前で書き出すので、同名衝突は止める
    by_base = {}
    for path in dsr_paths:
        base = os.path.basename(path)
        if base in by_base:
            raise DriverError(
                f"two .dsr inputs share the name {base!r} "
                f"({by_base[base]} and {path}); the generated "
                f"header would collide. Rename one of them")
        by_base[base] = path
    programs = {}
    knobs = {}
    for path in dsr_paths:
        try:
            fns = load_program(path)
            declared = collect_tunes(fns)
        except OSError as e:
            raise DriverError(f"{path}: error: {e}") from e
        except (SyntaxError, ValueError) as e:
            raise DriverError(f"{path}: error: {e}") from e
        programs[path] = (fns, declared)
        for k, vals in declared.items():
            if k in knobs and knobs[k] != vals:
                raise DriverError(
                    f"conflicting @tune candidates for {k}: "
                    f"{knobs[k]} vs {vals} (in {path})")
            knobs[k] = list(vals)
    return {"inputs": inputs, "dsr_paths": dsr_paths,
            "native_paths": native_paths, "programs": programs,
            "knobs": knobs}


def _with_target(compilers, opts):
    """compilers に target_triple と windows を足す。

    triple は --target-triple 明示指定があればその値、無ければ
    ビルド用 clang に実効 triple を聞く（利用者の --target= も
    渡す）。聞けなければ ""（.ll に書かない）。
    """
    override = opts.get("target_triple")
    if override is not None:
        triple = override
    else:
        triple = detect_target_triple(
            compilers["clang"],
            _extra_target_arg(opts.get("extra_flags"))) or ""
    compilers["target_triple"] = triple
    compilers["windows"] = _driver_is_windows(triple)
    return compilers


def _driver_compilers(plan, opts):
    """使うコンパイラを決める。

    戻り値 dict: clang（.ll 用）, clang_version, link（リンク用）,
    link_is_clang, target_triple（ビルド用 clang の実効 triple。
    --target-triple 明示時はその値、"" は書かない指定）,
    windows（Windows 向けビルドか）。
    --cxx/--cc 明示時はそれを優先する。
    """
    has_cxx = any(os.path.splitext(p)[1] in _DRIVER_CXX_EXTS
                  for p in plan["native_paths"])
    cxx_opt, cc_opt = opts.get("cxx"), opts.get("cc")
    link = None
    link_is_clang = True
    for label, opt in (("--cxx", cxx_opt), ("--cc", cc_opt)):
        if opt and _resolve_tool(opt) is None:
            raise DriverError(
                f"{label} compiler not found: {opt!r} "
                f"(not in PATH and not an existing file)")
    if cxx_opt:
        link = _resolve_tool(cxx_opt)
        link_is_clang = "clang" in os.path.basename(link)
        if link_is_clang:
            clang, version = link, _check_clang_tool(link, "--cxx")
            return _with_target(
                {"clang": clang, "clang_version": version,
                 "link": link, "link_is_clang": True}, opts)
    elif has_cxx:
        link, version = _find_clang(cxx=True)
        return _with_target(
            {"clang": link, "clang_version": version,
             "link": link, "link_is_clang": True}, opts)
    if cc_opt and not cxx_opt:
        link = _resolve_tool(cc_opt)
        link_is_clang = "clang" in os.path.basename(link)
        if link_is_clang:
            return _with_target(
                {"clang": link,
                 "clang_version": _check_clang_tool(link, "--cc"),
                 "link": link, "link_is_clang": True}, opts)
    # 非 clang リンク（g++ 等）か、.dsr/.c のみ: .ll 用 clang が要る
    clang, version = _find_clang(cxx=False)
    if link is None:
        link, link_is_clang = clang, True
    return _with_target(
        {"clang": clang, "clang_version": version,
         "link": link, "link_is_clang": link_is_clang}, opts)


def _run_driver_cmd(cmd, verbose):
    if verbose:
        print("+ " + " ".join(cmd), file=sys.stderr)
    r = subprocess.run(cmd)
    if r.returncode != 0:
        raise DriverError(
            f"compiler failed (exit {r.returncode}): "
            f"{' '.join(cmd)}")


def _driver_build(plan, out, opts, tune_values, compilers=None):
    """plan を実行ファイル out にビルドし、実際の出力パスを返す。

    Windows で out に拡張子が無ければ .exe を付けたパスになる。
    """
    if compilers is None:
        compilers = _driver_compilers(plan, opts)
    if "windows" not in compilers:
        compilers = _with_target(dict(compilers), opts)
    windows = compilers["windows"]
    out = _driver_output_path(out, windows)
    llvm_version = opts.get("llvm_version")
    if llvm_version is not None \
            and llvm_version > compilers["clang_version"]:
        raise DriverError(
            f"--llvm-version={llvm_version} is newer than the clang "
            f"used for building (LLVM {compilers['clang_version']} "
            f"at {compilers['clang']}); the generated IR might not "
            f"compile. Drop --llvm-version or use a newer clang")
    if llvm_version is None:
        llvm_version = compilers["clang_version"]
    with tempfile.TemporaryDirectory(prefix="dragster-") as work:
        ll_paths = []
        for i, path in enumerate(plan["dsr_paths"]):
            fns, declared = plan["programs"][path]
            values = {k: v for k, v in tune_values.items()
                      if k in declared}
            simd_bits = opts.get("simd_bits") \
                or tune_values.get("simd_bits") or 512
            try:
                cg = Codegen(
                    fns, simd_bits=simd_bits, check=opts["check"],
                    target_cpu=opts.get("target_cpu"),
                    target_features=opts.get("target_features"),
                    prefer_vector_width=opts.get(
                        "prefer_vector_width"),
                    tune_values=values, llvm_version=llvm_version,
                    target_triple=compilers.get("target_triple") or "",
                    export_pool_sleep=opts.get(
                        "export_pool_sleep"))
                ir = cg.generate()
            except (SyntaxError, ValueError) as e:
                raise DriverError(f"{path}: error: {e}") from e
            for w in sorted(getattr(cg, "warnings", ())):
                print(f"warning: {w}", file=sys.stderr)
            stem = os.path.splitext(os.path.basename(path))[0]
            ll_path = os.path.join(work, f"{i}-{stem}.ll")
            with open(ll_path, "w") as f:
                f.write(ir)
            ll_paths.append(ll_path)
            header_path = os.path.join(work, os.path.basename(path))
            with open(header_path, "w") as f:
                f.write(dsr_header_text(
                    fns, os.path.basename(path),
                    export_pool_sleep=opts.get(
                        "export_pool_sleep")))
        native = plan["native_paths"]
        extra = opts.get("extra_flags") or []
        verbose = opts.get("verbose")
        # 生成ヘッダーの -I は C/C++ 入力があるときだけ付ける
        # （.dsr 単体だと clang が未使用引数警告を出す）
        include_flag = [f"-I{work}"] if any(
            os.path.splitext(p)[1] in _DRIVER_CXX_EXTS + _DRIVER_C_EXTS
            for p in native) else []
        link_flags = _driver_link_flags(
            windows, extra, compilers["link_is_clang"])
        if compilers["link_is_clang"]:
            cmd = [compilers["link"]] + link_flags + include_flag \
                + ll_paths + native + extra + ["-o", out]
            _run_driver_cmd(cmd, verbose)
        else:
            # g++ 等: .ll は clang -c で .o にし、残りは指定
            # コンパイラ。-flto のビットコード .o は g++ が読めない
            # ので .ll 側には付けない。利用者の --target= は .ll 側
            # にも渡す（triple と食い違わせないため）。
            target_arg = _extra_target_arg(extra)
            target_flag = [f"--target={target_arg}"] \
                if target_arg else []
            obj_paths = []
            for ll_path in ll_paths:
                obj = ll_path[:-3] + ".o"
                _run_driver_cmd(
                    [compilers["clang"], "-O3", "-march=native"]
                    + target_flag + ["-c", ll_path, "-o", obj],
                    verbose)
                obj_paths.append(obj)
            cmd = [compilers["link"]] + link_flags + include_flag \
                + native + obj_paths + extra + ["-o", out]
            _run_driver_cmd(cmd, verbose)
    return out


def _driver_tune(plan, opts, base_values, compilers):
    """--tune: @tune 候補を tune.py の統計判定で実測選択する。

    候補ごとの実行ファイルを作って繰り返し実行し、既定候補との
    対差が有意に速い候補だけ採用する（tune.py の paired_decision）。
    選択は ~/.cache/dragster/driver-tune-<hash>.json にCPUキー付きで
    保存し、同じ入力・同じCPUでは再実測しない。
    戻り値: (tune_values, opts)（target 属性を補った opts）。
    """
    knobs = {k: v for k, v in plan["knobs"].items()
             if k not in base_values}
    if not knobs:
        print("--tune: no @tune knobs to measure "
              "(building the default)", file=sys.stderr)
        return dict(base_values), opts
    try:
        if __package__:
            # pip install 後: dragster パッケージ内の dragster.tune
            from . import tune as tune_mod
        else:
            # チェックアウトから python3 dragster.py で実行: 隣の tune.py
            if LIB_DIR not in sys.path:
                sys.path.insert(0, LIB_DIR)
            import tune as tune_mod
    except ImportError as e:
        raise DriverError(
            f"--tune needs tune.py next to dragster.py ({e})") from e
    info = tune_mod.cpu_info()
    opts = dict(opts)
    target = tune_mod.target_options(info)
    for key in ("target_cpu", "target_features",
                "prefer_vector_width"):
        if opts.get(key) is None:
            opts[key] = target.get(key)
    combos = tune_mod.make_combos(knobs) or [{}]
    if len(combos) > 64:
        raise DriverError(
            f"--tune: {len(combos)} candidates is too many "
            f"(limit 64; trim @tune candidates)")
    # キャッシュキー: CPU + 入力内容 + つまみ + ビルド条件
    digest = hashlib.sha256()
    digest.update(info["cpu_key"].encode())
    digest.update(json.dumps(
        {"knobs": knobs, "base": base_values,
         "check": opts["check"], "simd_bits": opts.get("simd_bits"),
         "cxx": opts.get("cxx"), "cc": opts.get("cc"),
         "extra": opts.get("extra_flags") or [],
         "target_triple": opts.get("target_triple"),
             "export_pool_sleep": opts.get("export_pool_sleep"),
         "target": [opts.get("target_cpu"),
                    opts.get("target_features"),
                    opts.get("prefer_vector_width")]},
        sort_keys=True).encode())
    for path in plan["dsr_paths"] + plan["native_paths"]:
        digest.update(os.path.basename(path).encode())
        with open(path, "rb") as f:
            digest.update(f.read())
    cache_dir = opts.get("cache_dir") or os.path.expanduser(
        "~/.cache/dragster")
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(
        cache_dir, f"driver-tune-{digest.hexdigest()[:16]}.json")
    if os.path.exists(cache_path):
        try:
            with open(cache_path) as f:
                cached = json.load(f)
            sel = cached.get("selected", {})
            if cached.get("cpu_key") == info["cpu_key"] and all(
                    sel.get(k) in vals for k, vals in knobs.items()):
                print(f"--tune: cached selection {sel} "
                      f"({cache_path})", file=sys.stderr)
                return {**base_values, **sel}, opts
        except (OSError, ValueError):
            pass    # 壊れたキャッシュは実測し直す
    default_combo = {k: vals[0] for k, vals in knobs.items()}
    print(f"--tune: {len(combos)} candidates, knobs={knobs}, "
          f"default={default_combo} (measuring by running the "
          f"program repeatedly)", file=sys.stderr)
    min_rounds, max_rounds = 3, 7
    with tempfile.TemporaryDirectory(prefix="dragster-tune-") as tmp:
        built = []
        for i, combo in enumerate(combos):
            exe = os.path.join(tmp, f"cand{i}")
            entry = {"tune": combo, "exe": exe, "scores": [],
                     "diffs": [], "decision": None, "verified": False}
            try:
                exe = _driver_build(plan, exe, opts,
                                    {**base_values, **combo},
                                    compilers)
                entry["exe"] = exe
            except DriverError as e:
                print(f"  {combo}: build failed: {e}",
                      file=sys.stderr)
                built.append(entry)
                continue
            ok, _ms = _time_driver_exe(exe)
            entry["verified"] = ok
            if not ok:
                print(f"  {combo}: run failed verification",
                      file=sys.stderr)
            built.append(entry)
        default_entry = next(
            (b for b in built if b["tune"] == default_combo), None)
        if default_entry is None or not default_entry["verified"]:
            raise DriverError(
                "--tune: the default candidate failed to build or "
                "run; fix the program first, then tune")
        challengers = [b for b in built
                       if b["tune"] != default_combo and b["verified"]]
        alpha_each = tune_mod.alpha_per_look(
            0.05 / max(1, len(challengers)), min_rounds, max_rounds)
        pending = list(challengers)
        default_scores = []
        for rnd in range(max_rounds):
            if not pending and rnd >= min_rounds:
                break
            for cand in list(pending):
                pair = [(default_entry, "d"), (cand, "c")] \
                    if rnd % 2 == 0 else [(cand, "c"),
                                          (default_entry, "d")]
                times = {}
                for entry, tag in pair:
                    ok, ms = _time_driver_exe(entry["exe"])
                    times[tag] = ms if ok else None
                if times["d"] is None or times["c"] is None:
                    cand["verified"] = False
                    pending.remove(cand)
                    continue
                default_scores.append(times["d"])
                cand["scores"].append(times["c"])
                cand["diffs"].append(times["c"] - times["d"])
                if len(cand["diffs"]) >= min_rounds:
                    d = tune_mod.paired_decision(
                        cand["diffs"],
                        sum(default_scores) / len(default_scores),
                        alpha=alpha_each, min_effect=0.01)
                    cand["decision"] = d
                    if d["decision"] != "continue":
                        pending.remove(cand)
        for cand in challengers:
            if cand["decision"] is None and cand["diffs"]:
                cand["decision"] = tune_mod.paired_decision(
                    cand["diffs"],
                    sum(default_scores) / max(1, len(default_scores)),
                    alpha=alpha_each, min_effect=0.01)
            d = cand["decision"] or {}
            print(f"  {cand['tune']}: {d.get('decision')} "
                  f"n={d.get('n')} improvement={d.get('improvement')}",
                  file=sys.stderr)
        adopted = [c for c in challengers
                   if (c["decision"] or {}).get("decision") == "adopt"]
        if adopted:
            chosen = min(
                adopted,
                key=lambda c: sum(c["scores"]) / len(c["scores"]))
            selected = chosen["tune"]
            selection = "adopted (significantly faster than default)"
        else:
            selected = default_combo
            selection = "default (no candidate significantly faster)"
    print(f"--tune: selected {selected}: {selection}",
          file=sys.stderr)
    record = {"cpu_key": info["cpu_key"], "knobs": knobs,
              "base": base_values, "selected": selected,
              "selection": selection,
              "inputs": [os.path.basename(p) for p in
                         plan["dsr_paths"] + plan["native_paths"]],
              "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
              "cached": False}
    with open(cache_path, "w") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
    return {**base_values, **selected}, opts


def _time_driver_exe(exe):
    """実行ファイルを1回走らせ (成功か, 所要ms) を返す。"""
    t0 = time.perf_counter()
    try:
        r = subprocess.run([exe], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=600)
    except (OSError, subprocess.SubprocessError):
        return False, None
    ms = (time.perf_counter() - t0) * 1000.0
    return r.returncode == 0, ms


def _parse_driver_args(args):
    """-o 付きドライバーモードの引数を解釈する。"""
    opts = {"check": False, "simd_bits": None, "target_cpu": None,
            "target_features": None, "prefer_vector_width": None,
            "llvm_version": None, "target_triple": None,
            "cxx": None, "cc": None,
            "tune": False, "cache_dir": None, "verbose": False,
            "hsaco": False, "export_pool_sleep": None,
            "extra_flags": []}
    tune_values = {}
    inputs = []
    out = None
    i = 0
    while i < len(args):
        a = args[i]
        i += 1

        def value(prefix):
            nonlocal i
            v = a[len(prefix):].lstrip("=")
            if not v:
                if i >= len(args):
                    raise DriverError(f"{prefix} needs a value")
                v = args[i]
                i += 1
            return v

        if a == "-o" or a.startswith("-o"):
            out = value("-o")
        elif a == "--check":
            opts["check"] = True
        elif a == "--export-pool-sleep" or \
                a.startswith("--export-pool-sleep="):
            if opts["export_pool_sleep"] is not None:
                raise DriverError(
                    "--export-pool-sleep given twice (one name "
                    "per build; compile .dsr files separately to "
                    "give each pool its own name)")
            name = a[len("--export-pool-sleep"):]
            name = name[1:] if name.startswith("=") else \
                "dragster_pool_sleep"
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                raise DriverError(
                    f"bad --export-pool-sleep name {name!r} "
                    "(want a C identifier)")
            opts["export_pool_sleep"] = name
        elif a == "--hsaco":
            opts["hsaco"] = True
        elif a in ("-v", "--verbose"):
            opts["verbose"] = True
        elif a.startswith("--simd-bits"):
            opts["simd_bits"] = int(value("--simd-bits"))
        elif a.startswith("--target-cpu"):
            opts["target_cpu"] = value("--target-cpu")
        elif a.startswith("--target-features"):
            opts["target_features"] = value("--target-features")
        elif a.startswith("--prefer-vector-width"):
            opts["prefer_vector_width"] = int(
                value("--prefer-vector-width"))
        elif a == "--target-triple=":
            opts["target_triple"] = ""
        elif a.startswith("--target-triple"):
            try:
                opts["target_triple"] = validate_target_triple(
                    value("--target-triple"))
            except ValueError as e:
                raise DriverError(str(e)) from e
        elif a.startswith("--llvm-version"):
            v = value("--llvm-version")
            try:
                opts["llvm_version"] = validate_llvm_version(int(v))
            except ValueError as e:
                raise DriverError(str(e)) from e
        elif a.startswith("--cxx"):
            opts["cxx"] = value("--cxx")
        elif a.startswith("--cc"):
            opts["cc"] = value("--cc")
        elif a.startswith("--cache-dir"):
            opts["cache_dir"] = value("--cache-dir")
        elif a == "--tune":
            # 値なし --tune は実測選択。--tune name=value は従来通り
            # つまみ値の明示指定（次が name=value 形ならそちら）。
            if i < len(args) and re.fullmatch(
                    r"[A-Za-z_][A-Za-z0-9_]*=-?\d+", args[i]):
                k, v = args[i].split("=", 1)
                tune_values[k] = int(v)
                i += 1
            else:
                opts["tune"] = True
        elif a.startswith("--tune="):
            kv = a[len("--tune="):]
            if "=" not in kv:
                raise DriverError(
                    f"bad --tune {a!r} (want --tune for measured "
                    f"selection, or --tune name=value)")
            k, v = kv.split("=", 1)
            tune_values[k] = int(v)
        elif a == "--":
            inputs.extend(args[i:])
            break
        elif a.startswith("-") and a != "-":
            # -I / -L / -l / -D / -std= 等はコンパイラへ素通し
            opts["extra_flags"].append(a)
            if a in ("-I", "-L", "-l", "-D", "-isystem", "-include",
                     "-framework") and i < len(args):
                opts["extra_flags"].append(args[i])
                i += 1
        else:
            inputs.append(a)
    if out is None:
        raise DriverError("driver mode needs -o OUT")
    if not inputs:
        raise DriverError(
            "no input files (want e.g. dragster -o hello hello.dsr)")
    return out, inputs, opts, tune_values


def _driver_build_hsaco(plan, out, opts, tune_values):
    """--hsaco: .dsr から .hsaco まで1コマンドで作る。

    既定は amdgcn-amd-amdhsa / gfx1201。--target-triple /
    --target-cpu で変えられる。private segment（scratch）が
    残っていたら警告する（ローカル配列がレジスタに載らな
    かった合図）。
    """
    if len(plan["dsr_paths"]) != 1 or plan["native_paths"]:
        raise DriverError(
            "--hsaco needs exactly one .dsr input")
    if opts["check"] or opts["tune"]:
        raise DriverError("--hsaco cannot be combined with "
                          "--check / --tune")
    if opts.get("export_pool_sleep"):
        raise DriverError("--hsaco cannot be combined with "
                          "--export-pool-sleep (GPU kernels have "
                          "no thread pool)")
    triple = opts.get("target_triple") or "amdgcn-amd-amdhsa"
    cpu = opts.get("target_cpu") or "gfx1201"
    clang, version = _find_clang(cxx=False)
    llvm_version = opts.get("llvm_version") or version
    if llvm_version > version:
        raise DriverError(
            f"--llvm-version={llvm_version} is newer than clang "
            f"{version}")
    path = plan["dsr_paths"][0]
    fns, declared = plan["programs"][path]
    values = {k: v for k, v in tune_values.items() if k in declared}
    try:
        cg = Codegen(
            fns, simd_bits=opts.get("simd_bits") or 512,
            target_cpu=cpu,
            target_features=opts.get("target_features"),
            tune_values=values, llvm_version=llvm_version,
            target_triple=triple)
        ir = cg.generate()
    except (SyntaxError, ValueError) as e:
        raise DriverError(f"{path}: error: {e}") from e
    for w in sorted(getattr(cg, "warnings", ())):
        print(f"warning: {w}", file=sys.stderr)
    with tempfile.TemporaryDirectory(prefix="dragster-hsaco-") as work:
        ll_path = os.path.join(work, "kernel.ll")
        with open(ll_path, "w") as f:
            f.write(ir)
        asm_path = os.path.join(work, "kernel.s")
        _run_driver_cmd(
            [clang, "-O2", "-target", triple, f"-mcpu={cpu}",
             "-nogpulib", "-S", ll_path, "-o", asm_path],
            opts.get("verbose"))
        with open(asm_path) as f:
            asm = f.read()
        scratch = [int(m) for m in re.findall(
            r"private_segment_fixed_size\s+(\d+)", asm)]
        if scratch and max(scratch) > 0:
            print(f"warning: kernel uses {max(scratch)} bytes of "
                  "scratch (private segment); local arrays did "
                  "not stay in registers", file=sys.stderr)
        _run_driver_cmd(
            [clang, "-O2", "-target", triple, f"-mcpu={cpu}",
             "-nogpulib", ll_path, "-o", out],
            opts.get("verbose"))
    return out


def driver_main(args):
    try:
        out, inputs, opts, tune_values = _parse_driver_args(args)
        # 明示つまみ値の検証（未宣言・候補外はここで止める）
        plan = _driver_prepare(inputs, opts["extra_flags"])
        for k, v in tune_values.items():
            if k not in plan["knobs"]:
                raise DriverError(
                    f"unknown @tune knob {k!r} "
                    f"(declared: {sorted(plan['knobs'])})")
            if v not in plan["knobs"][k]:
                raise DriverError(
                    f"@tune {k}={v} is not in candidates "
                    f"{plan['knobs'][k]}")
        if opts.get("hsaco"):
            out = _driver_build_hsaco(plan, out, opts, tune_values)
            print(f"{', '.join(os.path.basename(p) for p in inputs)}"
                  f" -> {out}")
            return
        compilers = _driver_compilers(plan, opts)
        if opts["tune"]:
            tune_values, opts = _driver_tune(
                plan, opts, tune_values, compilers)
        out = _driver_build(plan, out, opts, tune_values, compilers)
    except DriverError as e:
        raise SystemExit(f"error: {e}") from e
    print(f"{', '.join(os.path.basename(p) for p in inputs)} -> {out}")



def _dragster_version():
    """Dragster 自体の版。pip install 後はパッケージ情報（タグ由来）、
    チェックアウトから直接実行した場合は版が決まらないのでそう言う。
    インストール済みの別版の数字を、チェックアウトの版として
    誤って出さないため、パッケージとして読まれているときだけ引く。"""
    if __package__:
        try:
            from importlib.metadata import version
            return version("dragster")
        except Exception:
            pass
    return "unknown (source checkout)"


_USAGE = """\
usage: dragster -o OUT FILE...   build an executable (.dsr/.cpp/.c)
       dragster --hsaco -o OUT.hsaco IN.dsr
                                 build an AMD GPU code object
       dragster IN.dsr OUT.ll    emit LLVM IR only
       dragster --version        print the Dragster version
       dragster --help           print this help

options:
  --check                    check premises at run time
  --export-pool-sleep[=NAME] export a C function that stops this
                             module's pool workers spinning
                             (default name: dragster_pool_sleep)
  --hsaco                    build .hsaco (default gfx1201)
  --tune                     measure @tune candidates, then build
  --tune NAME=VALUE          pin a @tune knob to a value
  --simd-bits=N              SIMD width for vec<T> (default 512)
  --target-cpu=CPU           LLVM target CPU
  --target-features=FEATS    LLVM target features
  --prefer-vector-width=N    preferred vector width
  --target-triple=TRIPLE     target triple (empty: omit)
  --llvm-version=N           LLVM version of the clang that reads
                             the IR (default: detected, minimum 18)
  --list-tunes               list @tune knobs as JSON
  --cxx=CMD / --cc=CMD       driver compilers (with -o)
  -I/-L/-l/-D/-std=...       passed through to the compiler (with -o)

needs clang/LLVM 18 or newer to build."""


def main():
    args = sys.argv[1:]
    if args in (["--version"], ["-V"]):
        print(f"dragster {_dragster_version()}")
        return
    if args in (["--help"], ["-h"]):
        print(_USAGE)
        return
    if "--hsaco" in args or any(
            a == "-o" or (a.startswith("-o") and len(a) > 2)
            for a in args):
        driver_main(args)
        return
    simd_bits = 512
    check = False
    export_pool_sleep = None
    list_tunes = False
    target_cpu = None
    target_features = None
    prefer_vector_width = None
    llvm_version = None
    target_triple = None
    tune_values = {}
    rest = []
    args_iter = iter(args)
    for a in args_iter:
        if a.startswith("--simd-bits="):
            simd_bits = int(a.split("=", 1)[1])
        elif a == "--check":
            check = True
        elif a == "--export-pool-sleep" or \
                a.startswith("--export-pool-sleep="):
            if export_pool_sleep is not None:
                raise SystemExit(
                    "--export-pool-sleep given twice")
            _name = a[len("--export-pool-sleep"):]
            _name = _name[1:] if _name.startswith("=") else \
                "dragster_pool_sleep"
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", _name):
                raise SystemExit(
                    f"bad --export-pool-sleep name {_name!r} "
                    "(want a C identifier)")
            export_pool_sleep = _name
        elif a == "--list-tunes":
            list_tunes = True
        elif a.startswith("--target-cpu="):
            target_cpu = a.split("=", 1)[1]
        elif a.startswith("--target-features="):
            target_features = a.split("=", 1)[1]
        elif a.startswith("--prefer-vector-width="):
            prefer_vector_width = int(a.split("=", 1)[1])
        elif a == "--target-triple=":
            target_triple = ""
        elif a == "--target-triple" \
                or a.startswith("--target-triple="):
            # --target-triple=XXX / --target-triple XXX。未指定なら
            # Codegen 側で手元の clang の実効 triple を判定する。
            v = a[len("--target-triple"):].lstrip("=") \
                or next(args_iter, "")
            try:
                target_triple = validate_target_triple(v)
            except ValueError as e:
                raise SystemExit(str(e)) from e
        elif a == "--llvm-version" or a.startswith("--llvm-version="):
            # --llvm-version=N / --llvm-version N の両形式。
            # 未指定なら Codegen 側で手元の clang --version から判定。
            v = a[len("--llvm-version"):].lstrip("=") \
                or next(args_iter, "")
            try:
                parsed = int(v)
            except ValueError:
                raise SystemExit(
                    f"bad --llvm-version {v!r} (want an integer, "
                    f"e.g. --llvm-version=18)") from None
            try:
                llvm_version = validate_llvm_version(parsed)
            except ValueError as e:
                raise SystemExit(str(e)) from e
        elif a == "--tune" or a.startswith("--tune="):
            # --tune name=value / --tune=name=value の両形式
            kv = a[len("--tune"):].lstrip("=") or next(args_iter, "")
            if "=" not in kv:
                raise SystemExit(f"bad --tune {a!r} (want --tune name=value)")
            k, v = kv.split("=", 1)
            tune_values[k] = int(v)
        elif a.startswith("--"):
            raise SystemExit(f"unknown option {a!r}")
        else:
            rest.append(a)
    src_path = rest[0] if len(rest) > 0 else "lev.dsr"
    try:
        fns = load_program(src_path)
    except OSError as e:
        raise SystemExit(f"{src_path}: error: {e}") from e
    except (SyntaxError, ValueError) as e:
        raise SystemExit(f"{src_path}: error: {e}") from e
    if list_tunes:
        print(json.dumps(collect_tunes(fns), ensure_ascii=False))
        return
    out_path = rest[1] if len(rest) > 1 else "lev.ll"
    try:
        cg = Codegen(fns, simd_bits=simd_bits, check=check,
                     target_cpu=target_cpu,
                     target_features=target_features,
                     prefer_vector_width=prefer_vector_width,
                     tune_values=tune_values,
                     llvm_version=llvm_version,
                     target_triple=target_triple,
                     export_pool_sleep=export_pool_sleep)
        ir = cg.generate()
    except (SyntaxError, ValueError) as e:
        raise SystemExit(f"{src_path}: error: {e}") from e
    for w in sorted(getattr(cg, "warnings", ())):
        print(f"warning: {w}", file=sys.stderr)
    with open(out_path, "w") as f:
        f.write(ir)
    print(f"{src_path} -> {out_path}")


if __name__ == "__main__":
    main()
