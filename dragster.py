#!/usr/bin/env python3
"""Dragster フロントエンド。

Dragsterソースを読んで LLVM IR を生成する。
対応: 複数関数・ユーザー定義関数呼び出し（前方参照・再帰可）/
範囲付き整数 int<lo..hi> / u64 / f32・f64（f32<fast> で fast-math 前提）/
前提付きポインタ ptr<elem, noalias, nonnull, align=N, mut> / 静的バッファ
（1次元・2次元）/ for（.. と ..=）/ if-else / ビット演算 / シフト /
キャリー付き加算 addcarry(a, b, carry) -> (sum, carry) / min / max / swap /
明示的SIMD vec<f32,16>（vec<f32> は --simd-bits 指定のネイティブ幅）/
vload・vload16・vstore・vstore_nt・hsum・hmax・fma・prefetch 組み込み /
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
--target-cpu / --target-features / --prefer-vector-width で対象CPUを
IRの関数属性に明示できる（既定は付けない＝現状維持）。

前提は !range / noalias / nonnull / range属性 / llvm.loop メタデータ /
fast-math フラグとして IRに直接付ける（C++では表現しにくい部分）。
fast-math は関数境界の型（引数・戻り値・宣言）に <fast> があるか
@fastmath 注釈がある関数全体に付く。前提: NaN/Infなし、結合則・再結合OK。
正しさは見ない。前提が嘘なら未定義動作。検証は照合テスト担当。
型の暗黙変換: i8->i32->i64 はゼロ拡張（範囲付き整数は非負前提）。
整数->浮動小数点、f32<->f64 も暗黙変換する。
"""
import json
import re
import struct
import sys
from dataclasses import dataclass, field

# ---------- トークナイザ ----------
TOKEN_RE = re.compile(r"""
    (?P<comment>//[^\n]*)
  | (?P<ws>\s+)
  | (?P<op>\.\.=|\.\.|->|<<|>>|<=|>=|==|!=|\+=|-=|\*=|/=|&=|\|=|\^=|\+\+|--)
  | (?P<fnum>\d+\.\d+(?:[eE][+-]?\d+)?f?|\d+(?:[eE][+-]?\d+)f?)
  | (?P<num>\d+)
  | (?P<ident>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<punct>.)
""", re.X)


@dataclass
class Tok:
    kind: str
    text: str


def tokenize(src):
    toks = []
    for m in TOKEN_RE.finditer(src):
        kind = m.lastgroup
        if kind in ("comment", "ws"):
            continue
        toks.append(Tok(kind, m.group()))
    toks.append(Tok("eof", ""))
    return toks


# ---------- AST ----------
@dataclass
class Type:
    kind: str                      # 'int'|'u64'|'f32'|'f64'|'ptr'|'array'|'void'
    lo: int = 0
    hi: int = 0                    # int<lo..hi>（両端含む）
    attrs: list = field(default_factory=list)   # ptr<...>/f32<fast> の前提
    elem: object = None            # array<elem, N> / ptr<elem, ...>
    size: int = 0


@dataclass
class Node:
    op: str
    args: list = field(default_factory=list)
    value: object = None


# ---------- パーサー ----------
BUILTINS = ("min", "max", "u64", "i32", "f32", "f64", "addcarry",
            "fma", "hsum", "hmin", "hmax", "vload", "vstore", "vstore_nt",
            "prefetch")


def is_builtin(name):
    return name in BUILTINS or re.fullmatch(r"vload\d+", name) is not None


def collect_tunes(fns):
    """全関数の注釈と for ループ注釈から @tune つまみを集める。

    つまみはモジュール全体で共有。同名で候補リストが食い違えばエラー。
    戻り値: {knob_name: [候補,...]}（宣言順）
    """
    knobs = {}

    def add(anns):
        for name, arg in anns or []:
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
            elif s.op == "if":
                walk(s.args[1])
                walk(s.args[2])

    for fn in fns:
        add(fn.value[1])
        walk(fn.args[2])
    return knobs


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

    def peek(self, ahead=0):
        return self.toks[min(self.pos + ahead, len(self.toks) - 1)]

    def next(self):
        t = self.toks[self.pos]
        self.pos += 1
        return t

    def expect(self, text):
        t = self.next()
        if t.text != text:
            raise SyntaxError(f"expected {text!r}, got {t.text!r}")
        return t

    def accept(self, text):
        if self.peek().text == text:
            self.pos += 1
            return True
        return False

    def parse_annotations(self):
        anns = []
        while self.peek().text == "@":
            self.next()
            name = self.next().text
            arg = None
            if self.accept("("):
                if name == "tune":
                    arg = self.parse_tune_arg()
                else:
                    arg = self.next().text
                    if self.accept("="):
                        arg = self.next().text
                    self.expect(")")
            anns.append((name, arg))
        return anns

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

    def parse_type(self):
        t = self.next()
        if t.text == "int":
            self.expect("<")
            lo = int(self.next().text)
            self.expect("..")
            hi = int(self.next().text)
            self.expect(">")
            return Type("int", lo=lo, hi=hi)
        if t.text == "u64":
            return Type("u64")
        if t.text in ("f32", "f64"):
            attrs = []
            if self.accept("<"):
                while True:
                    attrs.append(self.next().text)
                    if not self.accept(","):
                        break
                self.expect(">")
            return Type(t.text, attrs=attrs)
        if t.text == "vec":
            # vec<f32,16> 明示幅 / vec<f32> ネイティブ幅（--simd-bits）
            self.expect("<")
            elem = self.parse_type()
            size = 0
            if self.accept(","):
                size = int(self.next().text)
            self.expect(">")
            return Type("vec", elem=elem, size=size)
        if t.text == "void":
            return Type("void")
        if t.text == "ptr":
            # ptr<noalias, nonnull>（要素はi8）/
            # ptr<f32, noalias, nonnull, align=64, mut>（要素型付き）
            attrs = []
            elem = None
            if self.accept("<"):
                if self.peek().text in ("int", "u64", "f32", "f64", "array"):
                    elem = self.parse_type()
                    if self.peek().text == ">":
                        self.next()
                        return Type("ptr", attrs=attrs, elem=elem)
                    self.expect(",")
                while True:
                    a = self.next().text
                    if self.accept("="):
                        a = f"{a}={self.next().text}"
                    attrs.append(a)
                    if not self.accept(","):
                        break
                self.expect(">")
            return Type("ptr", attrs=attrs, elem=elem)
        if t.text == "array":
            self.expect("<")
            elem = self.parse_type()
            self.expect(",")
            size = int(self.next().text)
            self.expect(">")
            return Type("array", elem=elem, size=size)
        raise SyntaxError(f"unknown type {t.text!r}")

    def parse_program(self):
        fns = []
        while self.peek().kind != "eof":
            fns.append(self.parse_function())
        if not fns:
            raise SyntaxError("no function defined")
        return fns

    def parse_function(self):
        anns = self.parse_annotations()
        self.expect("fn")
        name = self.next().text
        self.expect("(")
        params = []
        while self.peek().text != ")":
            pname = self.next().text
            self.expect(":")
            params.append((pname, self.parse_type()))
            if not self.accept(","):
                break
        self.expect(")")
        self.expect("->")
        ret = self.parse_type()
        self.expect("{")
        body = self.parse_block()
        self.expect("}")
        return Node("fn", [params, ret, body], (name, anns))

    def parse_block(self):
        stmts = []
        while self.peek().text != "}":
            stmts.append(self.parse_stmt())
        return stmts

    def parse_stmt(self):
        anns = self.parse_annotations()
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
                and self.peek(1).text == "(":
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
            self.expect("=")
            return Node("decl", [ty, self.parse_expr()], name)
        # 左辺: name / name[idx] / name[i][j]
        lhs = Node("var", [], name)
        while self.accept("["):
            idx = self.parse_expr()
            self.expect("]")
            lhs = Node("index", [lhs, idx])
        if self.accept("="):
            rhs = self.parse_expr()
            if lhs.op == "var":
                return Node("assign", [rhs], name)
            return Node("store", [lhs, rhs])
        for cop in ("+=", "-=", "*=", "/=", "&=", "|=", "^="):
            if self.accept(cop):
                return Node("compound", [lhs, self.parse_expr()], cop[0])
        if self.accept("++"):
            return Node("compound", [lhs, Node("num", [], 1)], "+")
        if self.accept("--"):
            return Node("compound", [lhs, Node("num", [], 1)], "-")
        raise SyntaxError(f"cannot parse statement at {self.peek().text!r}")

    # 式: 優先順位はC準拠（?: < | < ^ < & < == < 比較 < シフト < 加減 < 乗除 < 単項）
    def parse_expr(self):
        cond = self.parse_or()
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

    def parse_atom(self):
        t = self.next()
        if t.kind == "num":
            return Node("num", [], int(t.text))
        if t.kind == "fnum":
            return Node("fnum", [], float(t.text.rstrip("f")))
        if t.text == "(":
            e = self.parse_expr()
            self.expect(")")
            node = e
        elif t.kind == "ident" and (is_builtin(t.text) or t.text in self.func_names) \
                and self.peek().text == "(":
            self.next()
            args = []
            if self.peek().text != ")":
                args.append(self.parse_expr())
                while self.accept(","):
                    args.append(self.parse_expr())
            self.expect(")")
            node = Node("call", args, t.text)
        else:
            node = Node("var", [], t.text)
        while self.accept("["):
            idx = self.parse_expr()
            self.expect("]")
            node = Node("index", [node, idx])
        return node


# ---------- 型ユーティリティ ----------
def leaf_type(ty):
    while ty.kind == "array":
        ty = ty.elem
    return ty


def kind_of_type(ty, simd_bits=512):
    if ty.kind == "vec":
        elem = kind_of_type(ty.elem, simd_bits)
        n = ty.size or max(1, simd_bits // (64 if elem in ("i64", "double") else 32))
        return f"vec:{elem}:{n}"
    return {"int": "i32", "u64": "i64", "f32": "float", "f64": "double",
            "void": "void"}.get(ty.kind, "ptr")


def llvm_type(ty, simd_bits=512):
    if ty.kind == "array":
        return f"[{ty.size} x {llvm_type(ty.elem, simd_bits)}]"
    if ty.kind == "vec":
        return llvm_of_kind(kind_of_type(ty, simd_bits))
    return {"int": "i32", "u64": "i64", "f32": "float", "f64": "double",
            "ptr": "ptr", "void": "void"}[ty.kind]


# kind: i1/i8/i32/i64/float/double/const/fconst/ptr_<elem>/pair_i64/void/
#       vec:<elem>:<n>（明示的SIMD）
def is_vec(k):
    return isinstance(k, str) and k.startswith("vec:")


def vec_parts(k):
    _, elem, n = k.split(":")
    return elem, int(n)


def llvm_of_kind(k):
    if is_vec(k):
        elem, n = vec_parts(k)
        return f"<{n} x {elem}>"
    if k.startswith("ptr"):
        return "ptr"
    return k


def intrinsic_suffix(k):
    if is_vec(k):
        elem, n = vec_parts(k)
        return f"v{n}" + {"float": "f32", "double": "f64",
                           "i32": "i32", "i64": "i64", "i8": "i8"}[elem]
    return {"float": "f32", "double": "f64"}.get(k, k)


def align_of(kind):
    if is_vec(kind):
        elem, n = vec_parts(kind)
        return min(64, align_of(elem) * n)
    return {"i8": 1, "i32": 4, "i64": 8, "float": 4, "double": 8}[kind]


def fmt_float(v, kind):
    """LLVM IRの浮動小数点リテラル。f32は単精度に丸めてから書く。"""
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


class Codegen:
    def __init__(self, fns, simd_bits=512, check=False,
                 target_cpu=None, target_features=None,
                 prefer_vector_width=None, tune_values=None):
        self.fns = fns
        self.simd_bits = simd_bits
        self.check = check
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
        self.check_counter = 0
        self.var_types = {}      # name -> Type（--check の範囲検査用）
        self.declares = set()    # 使ったintrinsicのdeclare行
        # 関数シグネチャ登録（前方参照・再帰のため先に全部集める）
        self.signatures = {}
        for fn in fns:
            params, ret, _ = fn.args
            name, anns = fn.value
            if name in self.signatures:
                raise ValueError(f"duplicate function {name}")
            self.signatures[name] = (params, ret, anns)
        # @parallel 本体から（推移的に）呼ばれる関数の static は
        # thread_local にする（ワーカ間で共有して競合しないため）。
        # 並列と無関係な関数の static は従来通り共有グローバル
        # （TLSアクセスのコストを本番ホットパスに持ち込まない）。
        self.thread_local_fns = self._parallel_reachable_fns(fns)
        # モジュール全体で共有
        self.globals = []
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
        # @parallel: アウトライン待ちのワーカジョブとプール使用フラグ
        self.pending_parallel = []
        self.parallel_counter = 0
        self.used_parallel = False
        self.in_parallel_worker = False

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

    def kind_of(self, ty):
        return kind_of_type(ty, self.simd_bits)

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
        others = [scope(n) for n in self.scope_names if n != self_name]
        noalias = self.meta("!{" + ", ".join(f"!{o}" for o in others) + "}")
        return scope_list, noalias

    def range_meta(self, lo, hi_inclusive):
        return self.meta(f"!{{i32 {lo}, i32 {hi_inclusive + 1}}}")

    # ----- 型変換 -----
    def coerce(self, val, target):
        ssa, kind, scope = val
        if kind == target:
            return val
        if is_vec(target):
            elem, n = vec_parts(target)
            if is_vec(kind):
                raise ValueError(f"cannot coerce {kind} to {target}")
            v = self.coerce(val, elem)
            if v[0].lstrip("-").replace(".", "").replace("e", "").replace("+", "").isdigit() \
                    or v[1] in ("const", "fconst"):
                # 定数スプラット
                lit = fmt_float(float(v[0]), elem) if elem in ("float", "double") else v[0]
                const = "<" + ", ".join(f"{elem} {lit}" for _ in range(n)) + ">"
                return (const, target, scope)
            r1 = self.fresh("splat.ins")
            self.cur.emit(f"  {r1} = insertelement {llvm_of_kind(target)} poison, "
                          f"{elem} {v[0]}, i32 0")
            r2 = self.fresh("splat")
            self.cur.emit(f"  {r2} = shufflevector {llvm_of_kind(target)} {r1}, "
                          f"{llvm_of_kind(target)} poison, <{n} x i32> zeroinitializer")
            return (r2, target, scope)
        if is_vec(kind):
            raise ValueError(f"cannot coerce {kind} to {target} (hsum等を使う)")
        if kind == "const":
            if target in ("float", "double"):
                return (fmt_float(float(ssa), target), target, scope)
            return (ssa, target, scope)
        if kind == "fconst":
            if target in ("float", "double"):
                return (fmt_float(float(ssa), target), target, scope)
            if target in ("i8", "i32", "i64"):
                return (str(int(float(ssa))), target, scope)
            raise ValueError(f"cannot coerce fconst to {target}")
        if target in ("float", "double"):
            if kind in ("float", "double"):
                ins = "fpext" if target == "double" else "fptrunc"
            elif kind in ("i8", "i64"):   # u8/u64は符号なし
                ins = "uitofp"
            elif kind == "i1":
                v = self.coerce(val, "i32")
                return self.coerce(v, target)
            elif kind == "i32":
                ins = "sitofp"
            else:
                raise ValueError(f"cannot coerce {kind} to {target}")
            r = self.fresh("fcvt")
            self.cur.emit(f"  {r} = {ins} {kind} {ssa} to {target}")
            return (r, target, scope)
        if kind in ("float", "double"):
            if target == "i32":
                ins = "fptosi"
            elif target in ("i8", "i64"):
                ins = "fptoui"
            else:
                raise ValueError(f"cannot coerce {kind} to {target}")
            r = self.fresh("fcvt")
            self.cur.emit(f"  {r} = {ins} {kind} {ssa} to {target}")
            return (r, target, scope)
        if kind in ("i1", "i8", "i32") and target in ("i32", "i64"):
            r = self.fresh("ext")
            self.cur.emit(f"  {r} = zext {kind} {ssa} to {target}")
            return (r, target, scope)
        if kind in ("i32", "i64") and target in ("i8", "i32"):
            r = self.fresh("trunc")
            self.cur.emit(f"  {r} = trunc {kind} {ssa} to {target}")
            return (r, target, scope)
        raise ValueError(f"cannot coerce {kind} to {target}")

    @staticmethod
    def common_kind(k1, k2, promote_i8=True):
        if is_vec(k1) or is_vec(k2):
            if is_vec(k1) and is_vec(k2):
                e1, n1 = vec_parts(k1)
                e2, n2 = vec_parts(k2)
                if n1 != n2:
                    raise ValueError(f"vec width mismatch {k1} vs {k2}")
                return f"vec:{Codegen.common_kind(e1, e2, promote_i8)}:{n1}"
            vec_k, other = (k1, k2) if is_vec(k1) else (k2, k1)
            elem, n = vec_parts(vec_k)
            return f"vec:{Codegen.common_kind(elem, other, promote_i8)}:{n}"
        floats = ("float", "double")
        if k1 == "fconst" or k2 == "fconst":
            other = k2 if k1 == "fconst" else k1
            return other if other in floats else "float"
        if k1 in floats or k2 in floats:
            if "double" in (k1, k2):
                return "double"
            return "float"
        if k1 == "const":
            k = k2
        elif k2 == "const":
            k = k1
        else:
            order = {"i1": 0, "i8": 1, "i32": 2, "i64": 3}
            k = k1 if order[k1] >= order[k2] else k2
        if k == "const":
            return "i32"
        if promote_i8 and k in ("i1", "i8"):
            return "i32"
        return k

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
            elif isinstance(x, (list, tuple)):
                for a in x:
                    calls_in(a, out)

        def find_parallel(x):
            if isinstance(x, Node):
                if x.op == "for" and any(a == "parallel" for a, _ in x.value[1]):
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

    # ----- 前提検査モード（--check） -----
    # 本番出力には一切付けない。検査版では前提違反で
    # "dragster check failed: ..." を出して abort する。
    def gen_check(self, cond_ssa, message):
        if not self.check:
            return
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

    def check_index(self, idx_ssa, size, what):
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
        if kind not in ("float", "double"):
            return
        suffix = "f32" if kind == "float" else "f64"
        self.declare(f"declare {kind} @llvm.fabs.{suffix}({kind})")
        r = self.fresh("check.fabs")
        self.cur.emit(f"  {r} = call {kind} @llvm.fabs.{suffix}({kind} {ssa})")
        inf = "0x7FF0000000000000"
        ok = self.fresh("check.finite")
        self.cur.emit(f"  {ok} = fcmp olt {kind} {r}, {inf}")
        self.gen_check(ok, f"{what} is NaN or Inf (fast premise)")

    # ----- アドレス計算（添字アクセス） -----
    def gen_addr(self, node):
        """indexノードのアドレスを返す: (ptr_ssa, elem_kind, scope)"""
        base, idx_node = node.args
        idx = self.coerce(self.gen_expr(idx_node), "i32")[0]
        if base.op == "var" and base.value in self.statics:
            ty = self.statics[base.value]
            self.check_index(idx, ty.size, f"static {base.value}")
            gep = self.fresh("gep")
            self.cur.emit(
                f"  {gep} = {self.gep_kw} {llvm_type(ty)}, "
                f"ptr @{self.static_symbols[base.value]}, i64 0, i32 {idx}")
            return gep, kind_of_type(ty.elem), f"{self.fn_name}:{base.value}"
        # 静的2次元バッファの内側添字 buf[i][j]（外側は行ポインタ生成で検査）
        if base.op == "index" and base.args[0].op == "var" \
                and base.args[0].value in self.statics \
                and self.statics[base.args[0].value].elem.kind == "array":
            inner = self.statics[base.args[0].value].elem
            self.check_index(idx, inner.size,
                             f"static {base.args[0].value} row")
        base_val = self.gen_expr(base)
        elem = base_val[1].removeprefix("ptr_")
        gep = self.fresh("gep")
        self.cur.emit(
            f"  {gep} = {self.gep_kw} {elem}, ptr {base_val[0]}, i32 {idx}")
        return gep, elem, base_val[2]

    def load_meta(self, elem, scope):
        if self.check:
            return f", align {align_of(elem)}"
        extra = f", align {align_of(elem)}, !noundef !{self.meta('!{}')}"
        if elem == "i32" and scope in self.range_by_scope:
            lo, hi = self.range_by_scope[scope]
            extra += f", !range !{self.range_meta(lo, hi)}"
        sc, na = self.alias_meta(scope)
        extra += f", !alias.scope !{sc}, !noalias !{na}"
        return extra

    def to_bool(self, v):
        if v[1] == "i1":
            return v
        k = self.common_kind(v[1], "const")
        v = self.coerce(v, k)
        r = self.fresh("tobool")
        if k in ("float", "double"):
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
        if op == "var":
            return self.env[node.value]
        if op == "index":
            base, idx_node = node.args
            # 静的2次元バッファの行ポインタ: buf[0] / Peq[txt[i]]
            if base.op == "var" and base.value in self.statics \
                    and self.statics[base.value].elem.kind == "array":
                ty = self.statics[base.value]
                idx = self.coerce(self.gen_expr(idx_node), "i32")[0]
                self.check_index(idx, ty.size, f"static {base.value}")
                r = self.fresh("row")
                self.cur.emit(
                    f"  {r} = {self.gep_kw} {llvm_type(ty)}, "
                    f"ptr @{self.static_symbols[base.value]}, i64 0, i32 {idx}, i64 0")
                # リテラル行は行ごとに別スコープ（prev/curの非重なり宣言）
                if idx_node.op == "num":
                    scope = f"{self.fn_name}:{base.value}[{idx_node.value}]"
                else:
                    scope = f"{self.fn_name}:{base.value}"
                leaf = leaf_type(ty)
                if leaf.kind == "int":
                    self.range_by_scope[scope] = (leaf.lo, leaf.hi)
                return (r, f"ptr_{kind_of_type(leaf)}", scope)
            addr, elem, scope = self.gen_addr(node)
            val = self.fresh("ld")
            self.cur.emit(f"  {val} = load {elem}, ptr {addr}{self.load_meta(elem, scope)}")
            return (val, elem, scope)
        if op == "unary":
            v = self.gen_expr(node.args[0])
            if node.value == "!":
                if v[1] == "i1":
                    r = self.fresh("not")
                    self.cur.emit(f"  {r} = xor i1 {v[0]}, true")
                    return (r, "i1", None)
                k = self.common_kind(v[1], "const")
                v = self.coerce(v, k)
                r = self.fresh("not")
                if k in ("float", "double"):
                    self.cur.emit(f"  {r} = fcmp{self.fm()} oeq {k} {v[0]}, 0.000000e+00")
                else:
                    self.cur.emit(f"  {r} = icmp eq {k} {v[0]}, 0")
                return (r, "i1", None)
            if node.value == "-" and (v[1] in ("float", "double", "fconst")
                                      or (is_vec(v[1]) and vec_parts(v[1])[0]
                                          in ("float", "double"))):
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
        if op == "ternary":
            c = self.gen_expr(node.args[0])
            a = self.gen_expr(node.args[1])
            b = self.gen_expr(node.args[2])
            k = self.common_kind(a[1], b[1])
            a = self.coerce(a, k)
            b = self.coerce(b, k)
            r = self.fresh("sel")
            if is_vec(c[1]):
                self.cur.emit(f"  {r} = select {llvm_of_kind(c[1])} {c[0]}, "
                              f"{llvm_of_kind(k)} {a[0]}, {llvm_of_kind(k)} {b[0]}")
            else:
                c = self.to_bool(c)
                self.cur.emit(f"  {r} = select i1 {c[0]}, "
                              f"{llvm_of_kind(k)} {a[0]}, {llvm_of_kind(k)} {b[0]}")
            return (r, k, None)
        if op == "call":
            return self.gen_call(node)
        raise ValueError(f"unknown expr {op}")

    def gen_binop(self, node):
        oper = node.value
        a = self.gen_expr(node.args[0])
        b = self.gen_expr(node.args[1])
        if oper == "+" and (a[1].startswith("ptr") or b[1].startswith("ptr")):
            # ポインタ加算: p + i（要素単位、境界チェックなし）
            p, idx = (a, b) if a[1].startswith("ptr") else (b, a)
            elem = p[1].removeprefix("ptr_")
            idx = self.coerce(idx, "i32")
            r = self.fresh("gep")
            self.cur.emit(
                f"  {r} = {self.gep_kw} {elem}, ptr {p[0]}, i32 {idx[0]}")
            return (r, p[1], p[2])
        if oper in ("<<", ">>"):
            if a[1] in ("float", "double", "fconst") or b[1] in ("float", "double", "fconst") \
                    or (is_vec(a[1]) and vec_parts(a[1])[0] in ("float", "double")):
                raise ValueError("shift on float")
            k = a[1] if a[1] != "const" else self.common_kind(b[1], "const")
            if k in ("i1", "i8"):
                k = "i32"
            a = self.coerce(a, k)
            b = self.coerce(b, k)
            elem = vec_parts(k)[0] if is_vec(k) else k
            ins = "shl" if oper == "<<" else ("lshr" if elem == "i64" else "ashr")
            r = self.fresh("shift")
            self.cur.emit(f"  {r} = {ins} {llvm_of_kind(k)} {a[0]}, {b[0]}")
            return (r, k, None)
        if oper in ("==", "!=", "<", ">", "<=", ">="):
            k = self.common_kind(a[1], b[1], promote_i8=False)
            if k == "i1":
                k = "i32"
            a = self.coerce(a, k)
            b = self.coerce(b, k)
            r = self.fresh("cmp")
            elem = vec_parts(k)[0] if is_vec(k) else k
            res_kind = f"vec:i1:{vec_parts(k)[1]}" if is_vec(k) else "i1"
            if elem in ("float", "double"):
                pred = {"==": "oeq", "!=": "one", "<": "olt", ">": "ogt",
                        "<=": "ole", ">=": "oge"}[oper]
                self.cur.emit(f"  {r} = fcmp{self.fm()} {pred} "
                              f"{llvm_of_kind(k)} {a[0]}, {b[0]}")
                return (r, res_kind, None)
            pred = {"==": "eq", "!=": "ne"}.get(oper)
            if pred is None:
                # i64は符号なし（u64）、それ以外は符号付き
                sign = "u" if elem == "i64" else "s"
                pred = sign + {"<": "lt", ">": "gt", "<=": "le", ">=": "ge"}[oper]
            self.cur.emit(f"  {r} = icmp {pred} {llvm_of_kind(k)} {a[0]}, {b[0]}")
            return (r, res_kind, None)
        k = self.common_kind(a[1], b[1])
        a = self.coerce(a, k)
        b = self.coerce(b, k)
        elem = vec_parts(k)[0] if is_vec(k) else k
        if elem in ("float", "double"):
            if oper in ("&", "|", "^"):
                raise ValueError(f"bitwise {oper} on float")
            ins = {"+" : "fadd", "-": "fsub", "*": "fmul",
                   "/": "fdiv", "%": "frem"}[oper] + self.fm()
            r = self.fresh("farith")
            self.cur.emit(f"  {r} = {ins} {llvm_of_kind(k)} {a[0]}, {b[0]}")
            return (r, k, None)
        if oper == "+":
            ins = "add nuw nsw" if elem == "i32" and not self.check else "add"
        elif oper == "-":
            ins = "sub nsw" if elem == "i32" and not self.check else "sub"
        elif oper == "*":
            ins = "mul"
        elif oper == "/":
            ins = "udiv" if elem == "i64" else "sdiv"
        elif oper == "%":
            ins = "urem" if elem == "i64" else "srem"
        else:
            ins = {"&": "and", "|": "or", "^": "xor"}[oper]
        r = self.fresh("arith")
        self.cur.emit(f"  {r} = {ins} {llvm_of_kind(k)} {a[0]}, {b[0]}")
        return (r, k, None)

    def gen_call(self, node):
        name = node.value
        if name in ("u64", "i32", "f32", "f64"):
            target = {"u64": "i64", "i32": "i32",
                      "f32": "float", "f64": "double"}[name]
            return self.coerce(self.gen_expr(node.args[0]), target)
        if name in ("min", "max"):
            vals = [self.gen_expr(a) for a in node.args]
            k = vals[0][1]
            for v in vals[1:]:
                k = self.common_kind(k, v[1])
            vals = [self.coerce(v, k) for v in vals]
            elem = vec_parts(k)[0] if is_vec(k) else k
            if elem in ("float", "double"):
                intrinsic = "llvm.minnum" if name == "min" else "llvm.maxnum"
            elif elem == "i64":
                intrinsic = "llvm.umin" if name == "min" else "llvm.umax"
            else:
                intrinsic = "llvm.smin" if name == "min" else "llvm.smax"
            ty = llvm_of_kind(k)
            self.declare(f"declare {ty} @{intrinsic}.{intrinsic_suffix(k)}({ty}, {ty})")
            acc = vals[0][0]
            for v in vals[1:]:
                r = self.fresh(name)
                self.cur.emit(f"  {r} = call{self.fm() if elem in ('float', 'double') else ''} "
                              f"{ty} @{intrinsic}.{intrinsic_suffix(k)}"
                              f"({ty} {acc}, {ty} {v[0]})")
                acc = r
            return (acc, k, None)
        if name == "fma":
            vals = [self.gen_expr(a) for a in node.args]
            k = vals[0][1]
            for v in vals[1:]:
                k = self.common_kind(k, v[1])
            elem = vec_parts(k)[0] if is_vec(k) else k
            if elem not in ("float", "double"):
                raise ValueError("fma needs float")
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
            ty = llvm_of_kind(v[1])
            if elem in ("float", "double"):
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
            if name != "hsum":
                raise ValueError(f"{name} on int vec not supported")
            intr = "llvm.vector.reduce.add"
            self.declare(f"declare {elem} @{intr}.{intrinsic_suffix(v[1])}({ty})")
            r = self.fresh(name)
            self.cur.emit(f"  {r} = call {elem} @{intr}.{intrinsic_suffix(v[1])}"
                          f"({ty} {v[0]})")
            return (r, elem, None)
        if name == "vload" or re.fullmatch(r"vload\d+", name):
            # vload(p, i): ネイティブ幅 / vload16(p, i): 明示幅。
            # 前提: p+i はベクトル幅に整列している。境界チェックなし。
            p = self.gen_expr(node.args[0])
            if not p[1].startswith("ptr_"):
                raise ValueError("vload needs ptr")
            elem = p[1].removeprefix("ptr_")
            if name == "vload":
                n = max(1, self.simd_bits // (64 if elem in ("i64", "double") else 32))
            else:
                n = int(name[5:])
            idx = self.coerce(self.gen_expr(node.args[1]), "i32")[0]
            gep = self.fresh("vgep")
            self.cur.emit(f"  {gep} = {self.gep_kw} {elem}, "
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
            elem = p[1].removeprefix("ptr_")
            idx = self.coerce(self.gen_expr(node.args[1]), "i32")[0]
            v = self.gen_expr(node.args[2])
            if not is_vec(v[1]):
                raise ValueError("vstore needs vec value")
            gep = self.fresh("vgep")
            self.cur.emit(f"  {gep} = {self.gep_kw} {elem}, "
                          f"ptr {p[0]}, i32 {idx}")
            self.check_align(gep, align_of(v[1]), f"{name} address")
            sc, na = self.alias_meta(p[2])
            nt = f", !nontemporal !{self.meta('!{i32 1}')}" if name == "vstore_nt" else ""
            self.cur.emit(f"  store {llvm_of_kind(v[1])} {v[0]}, ptr {gep}, "
                          f"align {align_of(v[1])}{nt}, "
                          f"!alias.scope !{sc}, !noalias !{na}")
            return (None, "void", None)
        if name == "prefetch":
            # prefetch(p, i): 読み取り用・最高局所性ヒント
            p = self.gen_expr(node.args[0])
            elem = p[1].removeprefix("ptr_")
            idx = self.coerce(self.gen_expr(node.args[1]), "i32")[0]
            gep = self.fresh("pfgep")
            self.cur.emit(f"  {gep} = {self.gep_kw} {elem}, "
                          f"ptr {p[0]}, i32 {idx}")
            self.declare("declare void @llvm.prefetch(ptr, i32 immarg, "
                         "i32 immarg, i32 immarg)")
            self.cur.emit(f"  call void @llvm.prefetch(ptr {gep}, i32 0, i32 3, i32 1)")
            return (None, "void", None)
        if name == "addcarry":
            # (sum, carry) = addcarry(a, b, carry_in)  全てu64、carryは0/1
            # i128加算で表現する: LLVMが add/adc のキャリーチェーンに落とす
            # （uadd.with.overflow 2段だとキャリーが値化して setb/or が
            #   依存チェーンに入り、実測で約14%遅かった）
            a, b, cin = (self.coerce(self.gen_expr(x), "i64") for x in node.args)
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
            params, ret, _anns = self.signatures[name]
            if len(node.args) != len(params):
                raise ValueError(
                    f"{name}: expected {len(params)} args, got {len(node.args)}")
            arg_strs = []
            for arg_node, (_pname, pty) in zip(node.args, params):
                v = self.gen_expr(arg_node)
                if pty.kind == "ptr":
                    if not v[1].startswith("ptr"):
                        raise ValueError(f"{name}: ptr argument expected")
                    arg_strs.append(f"ptr {v[0]}")
                else:
                    v = self.coerce(v, self.kind_of(pty))
                    arg_strs.append(f"{llvm_of_kind(self.kind_of(pty))} {v[0]}")
            ret_kind = self.kind_of(ret)
            if ret_kind == "void":
                self.cur.emit(f"  call void @{name}({', '.join(arg_strs)})")
                return (None, "void", None)
            r = self.fresh("call")
            ret_elem = vec_parts(ret_kind)[0] if is_vec(ret_kind) else ret_kind
            self.cur.emit(
                f"  {r} = call{self.fm() if ret_elem in ('float', 'double') else ''} "
                f"{llvm_of_kind(ret_kind)} @{name}({', '.join(arg_strs)})")
            return (r, ret_kind, None)
        raise ValueError(f"unknown call {name}")

    # ----- 文 -----
    def assigned_vars(self, stmts):
        out = set()
        for s in stmts:
            if s.op in ("assign", "decl"):
                out.add(s.value)
            elif s.op == "tuple_assign":
                out.update(s.value)
            elif s.op == "compound" and s.args[0].op == "var":
                out.add(s.args[0].value)
            elif s.op == "swap":
                out.update(s.value)
            elif s.op == "for":
                out |= self.assigned_vars(s.args[2])
            elif s.op == "if":
                out |= self.assigned_vars(s.args[1])
                out |= self.assigned_vars(s.args[2])
        return out

    def gen_block(self, stmts):
        for s in stmts:
            if self.cur.term is not None:
                self.cur = self.new_block("dead")
            self.gen_stmt(s)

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
        if s.op == "static":
            # グローバルは gen_function 冒頭で宣言済み（関数名で名前空間を分ける）
            return
        if s.op == "expr_stmt":
            self.gen_expr(s.args[0])
            return
        if s.op == "decl":
            ty, expr = s.args
            val = self.coerce(self.gen_expr(expr), self.kind_of(ty))
            if ty.kind == "int":
                self.check_range(val[0], ty.lo, ty.hi,
                                 f"decl {s.value} in {self.fn_name}")
            self.var_types[s.value] = ty
            self.env[s.value] = val
            return
        if s.op == "assign":
            val = self.gen_expr(s.args[0])
            old = self.env.get(s.value)
            if old is not None and val[1] != old[1] and (
                    is_vec(old[1])
                    or (old[1] in ("float", "double", "i32", "i64")
                        and val[1] in ("const", "fconst", "float", "double",
                                       "i32", "i64"))):
                # 既存変数の型を維持（sum: f32 に整数やリテラルを代入等）
                if is_vec(old[1]) or old[1] in ("float", "double") \
                        or val[1] in ("const", "fconst"):
                    val = self.coerce(val, old[1])
            ty = self.var_types.get(s.value)
            if ty is not None and ty.kind == "int":
                val = self.coerce(val, "i32")
                self.check_range(val[0], ty.lo, ty.hi,
                                 f"assign {s.value} in {self.fn_name}")
            self.env[s.value] = val
            return
        if s.op == "tuple_assign":
            val = self.gen_expr(s.args[0])
            if val[1] != "pair_i64" or len(s.value) != 2:
                raise ValueError("tuple_assign needs addcarry result")
            self.env[s.value[0]] = (val[0][0], "i64", None)
            self.env[s.value[1]] = (val[0][1], "i64", None)
            return
        if s.op == "store":
            addr, elem, scope = self.gen_addr(s.args[0])
            val = self.coerce(self.gen_expr(s.args[1]), elem)
            align = align_of(elem)
            sc, na = self.alias_meta(scope)
            self.cur.emit(
                f"  store {elem} {val[0]}, ptr {addr}, align {align}, "
                f"!alias.scope !{sc}, !noalias !{na}")
            return
        if s.op == "compound":
            lhs, rhs = s.args
            cur_val = self.gen_expr(lhs)
            rhs_val = self.gen_expr(rhs)
            result = self.gen_binop_values(s.value, cur_val, rhs_val)
            if lhs.op == "var":
                # 変数の型は維持（carry: u64 に += 1、sum: f32 に += x 等）
                if lhs.value in self.env \
                        and self.env[lhs.value][1] not in ("const", "fconst"):
                    result = self.coerce(result, self.env[lhs.value][1])
                ty = self.var_types.get(lhs.value)
                if ty is not None and ty.kind == "int":
                    result = self.coerce(result, "i32")
                    self.check_range(result[0], ty.lo, ty.hi,
                                     f"assign {lhs.value} in {self.fn_name}")
                self.env[lhs.value] = result
            else:
                addr, elem, scope = self.gen_addr(lhs)
                result = self.coerce(result, elem)
                align = align_of(elem)
                sc, na = self.alias_meta(scope)
                self.cur.emit(
                    f"  store {elem} {result[0]}, ptr {addr}, align {align}, "
                    f"!alias.scope !{sc}, !noalias !{na}")
            return
        if s.op == "swap":
            a, b = s.value
            self.env[a], self.env[b] = self.env[b], self.env[a]
            return
        if s.op == "return":
            if self.ret_kind == "void":
                if s.args:
                    self.gen_expr(s.args[0])
                self.cur.term = "  ret void"
                return
            val = self.coerce(self.gen_expr(s.args[0]), self.ret_kind)
            if getattr(self, "ret_type", None) is not None \
                    and self.ret_type.kind == "int":
                self.check_range(val[0], self.ret_type.lo, self.ret_type.hi,
                                 f"return value of {self.fn_name}")
            self.cur.term = f"  ret {llvm_of_kind(self.ret_kind)} {val[0]}"
            return
        if s.op == "for":
            self.gen_for(s)
            return
        if s.op == "if":
            self.gen_if(s)
            return
        raise ValueError(f"unknown stmt {s.op}")

    def gen_binop_values(self, oper, a, b):
        # 複合代入用: 既に評価済みの値同士の二項演算
        node = Node("binop", [Node("num", [], 0), Node("num", [], 0)], oper)
        saved = self.gen_expr
        vals = iter([a, b])
        self.gen_expr = lambda n: next(vals)
        try:
            return self.gen_binop(node)
        finally:
            self.gen_expr = saved

    def gen_if(self, s):
        cond_node, then_stmts, else_stmts = s.args
        cond = self.to_bool(self.gen_expr(cond_node))
        pre = self.cur
        saved_env = dict(self.env)
        then_b = self.new_block("if.then")
        else_b = self.new_block("if.else")
        join_b = self.new_block("if.join")
        pre.term = f"  br i1 {cond[0]}, label %{then_b.name}, label %{else_b.name}"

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
            for v in set(then_env) | set(else_env):
                if v not in then_env or v not in else_env:
                    continue  # 片側でだけ定義された変数は持ち出さない
                tv, ev = then_env[v], else_env[v]
                if tv[0] == ev[0] and tv[1] == ev[1]:
                    merged[v] = tv
                    continue
                if tv[1].startswith("ptr") or ev[1].startswith("ptr"):
                    k = tv[1]
                    scope = tv[2] if tv[2] == ev[2] else f"{self.fn_name}:{v}"
                    p = self.fresh(v + ".phi")
                    join_b.emit(
                        f"  {p} = phi ptr [ {tv[0]}, %{then_end.name} ], "
                        f"[ {ev[0]}, %{else_end.name} ]")
                    merged[v] = (p, k, scope)
                    continue
                k = self.common_kind(tv[1], ev[1], promote_i8=False)
                self.cur = then_end
                tv = self.coerce(tv, k)
                self.cur = else_end
                ev = self.coerce(ev, k)
                scope = tv[2] if tv[2] == ev[2] else f"{self.fn_name}:{v}"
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

    def gen_for(self, s):
        var, anns, inclusive = s.value
        if any(a == "parallel" for a, _ in anns):
            self.gen_parallel_for(s)
            return
        lo_node, hi_node, body = s.args
        lo = self.coerce(self.gen_expr(lo_node), "i32")[0]
        hi = self.coerce(self.gen_expr(hi_node), "i32")[0]
        if self.check:
            # ループ範囲前提: 回数が負にならないこと
            end = hi
            if inclusive:
                end = self.fresh("check.loop.end")
                self.cur.emit(f"  {end} = add i32 {hi}, 1")
            ok = self.fresh("check.loop.range")
            self.cur.emit(f"  {ok} = icmp sge i32 {end}, {lo}")
            self.gen_check(ok, f"loop range in {self.fn_name} is negative")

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
        self.gen_block(body)
        body_end = self.cur
        if body_end.term is None:
            body_end.term = f"  br label %{latch.name}"

        self.cur = latch
        # phiの次イテレーション値を型に合わせてからプレースホルダを埋める
        next_vals = {}
        for v in phi_vars:
            kind = phi_ssa[v][1]
            if kind.startswith("ptr"):
                next_vals[v] = self.env[v][0]
            else:
                next_vals[v] = self.coerce(self.env[v], kind)[0]
        iv_next = self.fresh(var + ".next")
        latch.emit(f"  {iv_next} = add{'' if self.check else ' nuw nsw'} i32 {iv}, 1")
        latch.term = f"  br label %{header.name}"

        header.lines = [ln.replace("%IVNEXT", iv_next) for ln in header.lines]
        for v in phi_vars:
            header.lines = [ln.replace(f"%NEXT_{v}", next_vals[v]) for ln in header.lines]

        # ループメタデータ（@unroll等）
        loop_props = [f"!{{!\"llvm.loop.mustprogress\"}}"]
        for name, arg in ([] if self.check else anns):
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
        self.env[var] = (iv, "i32", None)
        # ループ内で初めて定義された変数は外に持ち出さない
        for v in list(self.env):
            if v not in saved_env and v != var:
                del self.env[v]
        self.cur = exit_b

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
                    if x.value in locals_ or x.value in self.statics:
                        pass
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
                elif s.op == "compound":
                    lhs = s.args[0]
                    if lhs.op == "var":
                        if lhs.value in outer and lhs.value not in locals_:
                            fail_write([lhs.value])
                        if lhs.value not in locals_:
                            raise ValueError(
                                "unknown variable(s) in @parallel loop: "
                                + lhs.value)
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
                elif s.op == "store":
                    walk_expr(s.args[0], locals_)
                    walk_expr(s.args[1], locals_)
                elif s.op == "expr_stmt":
                    walk_expr(s.args[0], locals_)
                elif s.op == "return":
                    raise ValueError(
                        "return inside @parallel loop is not supported")
                elif s.op == "for":
                    if any(a == "parallel" for a, _ in s.value[1]):
                        raise ValueError(
                            "nested @parallel is not supported")
                    walk_expr(s.args[0], locals_)
                    walk_expr(s.args[1], locals_)
                    walk_block(s.args[2], locals_ | {s.value[0]})
                elif s.op == "if":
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
            captures.append((name, ssa, kind, scope))
        return captures

    @staticmethod
    def _ctx_layout(captures):
        """コンテキスト構造体の型文字列とサイズ（64バイト境界にパディング）。"""
        fields = [(kind, llvm_of_kind(kind)) for _n, _s, kind, _sc in captures]
        fields += [("i32", "i32"), ("i32", "i32")]   # lo, hi（hiは排他的）
        offset, max_align = 0, 1
        for kind, _ty in fields:
            if kind.startswith("ptr"):
                size = align = 8
            elif is_vec(kind):
                elem, n = vec_parts(kind)
                size = align_of(elem) * n
                align = align_of(kind)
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

    def gen_parallel_for(self, s):
        if self.in_parallel_worker:
            raise ValueError("nested @parallel is not supported")
        var, anns, inclusive = s.value
        lo_node, hi_node, body = s.args
        hint = 0
        for a, arg in anns:
            if a == "parallel" and arg and arg.isdigit():
                hint = int(arg)
        captures = self._parallel_captures(var, body)
        ctx_ty, ctx_size = self._ctx_layout(captures)
        self.parallel_counter += 1
        worker = f"dragster.par.{self.fn_name}.{self.parallel_counter}"
        self.used_parallel = True
        self.pending_parallel.append({
            "name": worker, "var": var, "body": body,
            "anns": [(a, arg) for a, arg in anns if a != "parallel"],
            "captures": [(n, kind, scope) for n, _ssa, kind, scope in captures],
            "ctx_ty": ctx_ty, "statics": dict(self.statics),
            "static_symbols": dict(self.static_symbols),
            "scope_names": list(self.scope_names),
            "fast_math": self.fast_math, "fn_name": self.fn_name,
        })
        self.declare("declare ptr @llvm.stacksave.p0()")
        self.declare("declare void @llvm.stackrestore.p0(ptr)")

        lo = self.coerce(self.gen_expr(lo_node), "i32")[0]
        hi = self.coerce(self.gen_expr(hi_node), "i32")[0]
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
        for i, (_name, ssa, kind, _scope) in enumerate(captures):
            field = self.fresh("par.field")
            fill_body.emit(f"  {field} = getelementptr inbounds {ctx_ty}, "
                           f"ptr {ctx}, i32 0, i32 {i}")
            align = 8 if kind.startswith("ptr") else align_of(kind)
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
                 self.var_types, getattr(self, "ret_type", None))
        self.fn_name = job["fn_name"]
        self.blocks = []
        self.counter = 0
        self.env = {}
        self.inject_tunes()
        self.statics = job["statics"]
        self.static_symbols = job["static_symbols"]
        self.scope_names = job["scope_names"]
        self.ret_kind = "void"
        self.ret_type = Type("void")
        self.var_types = {}
        self.fast_math = job["fast_math"]
        self.in_parallel_worker = True
        try:
            entry = self.new_block("entry")
            self.cur = entry
            ctx_ty = job["ctx_ty"]
            for i, (name, kind, scope) in enumerate(job["captures"]):
                field = self.fresh("par.field")
                entry.emit(f"  {field} = getelementptr inbounds {ctx_ty}, "
                           f"ptr %ctx, i32 0, i32 {i}")
                align = 8 if kind.startswith("ptr") else align_of(kind)
                val = self.fresh(name)
                entry.emit(f"  {val} = load {llvm_of_kind(kind)}, ptr {field}, "
                           f"align {align}")
                self.env[name] = (val, kind, scope)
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
             self.ret_type) = saved

    @staticmethod
    def pool_runtime():
        # スレッドプール（pthread）。mutex/condはglibc x86_64の
        # PTHREAD_MUTEX_INITIALIZER / PTHREAD_COND_INITIALIZER（全ゼロ）。
        return r'''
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
  %start0 = call i32 @llvm.smax.i32(i32 %cur, i32 1)
  br label %create.header
create.header:
  %tid = phi i32 [ %start0, %expand ], [ %tid.next, %create.ok ]
  %more = icmp slt i32 %tid, %desired
  br i1 %more, label %create.body, label %create.done
create.body:
  %tid64 = zext i32 %tid to i64
  %arg = inttoptr i64 %tid64 to ptr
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
  %tid64 = ptrtoint ptr %arg to i64
  %tid = trunc i64 %tid64 to i32
  br label %spin
spin:
  %seen = phi i64 [ 0, %entry ], [ %seen, %spin.next ], [ %work.gen, %after ]
  %spin.count = phi i32 [ 0, %entry ], [ %spin.next.count, %spin.next ], [ 0, %after ]
  %gen = load atomic i64, ptr @dragster.pool.generation acquire, align 8
  %changed = icmp ne i64 %gen, %seen
  br i1 %changed, label %maybe.work, label %spin.check
spin.check:
  %spin.timeout = icmp sge i32 %spin.count, 1000
  br i1 %spin.timeout, label %sleep.lock, label %spin.next
spin.next:
  call void @llvm.x86.sse2.pause()
  %spin.next.count = add i32 %spin.count, 1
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
  br label %spin
; ワーカ完了が近い前提で短時間スピンしてから cond 待機に落ちる
spin:
  %spin.count = phi i32 [ 0, %entry ], [ %spin.next.count, %spin.next ]
  %spin.rem = load atomic i32, ptr @dragster.pool.remaining acquire, align 4
  %spin.done = icmp eq i32 %spin.rem, 0
  br i1 %spin.done, label %finish, label %spin.check
spin.check:
  %spin.timeout = icmp sge i32 %spin.count, 1000
  br i1 %spin.timeout, label %lock, label %spin.next
spin.next:
  call void @llvm.x86.sse2.pause()
  %spin.next.count = add i32 %spin.count, 1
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
'''.strip("\n")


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
    @staticmethod
    def _type_has_fast(ty):
        if ty is None:
            return False
        if "fast" in ty.attrs:
            return True
        return Codegen._type_has_fast(ty.elem)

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

    def gen_function(self, fn):
        params, ret, body = fn.args
        name, anns = fn.value
        self.fn = fn
        self.fn_name = name
        self.blocks = []
        self.counter = 0
        self.env = {}
        self.inject_tunes()
        self.var_types = {}
        self.statics = {}
        self.static_symbols = {}
        self.ret_kind = self.kind_of(ret)
        self.ret_type = ret
        self.fast_math = any(a == "fastmath" for a, _ in anns) \
            or any(self._type_has_fast(pty) for _n, pty in params) \
            or self._type_has_fast(ret) or self._body_has_fast(body)
        for s in body:
            if s.op == "static":
                ty = s.args[0]
                self.statics[s.value] = ty
                symbol = f"{name}.{s.value}"
                self.static_symbols[s.value] = symbol
                # @parallel から呼ばれる関数の static は thread_local
                # （ワーカ間で共有せず競合を避ける）。それ以外は共有。
                tls = "thread_local " if name in self.thread_local_fns else ""
                self.globals.append(
                    f"@{symbol} = internal {tls}global {llvm_type(ty)} "
                    f"zeroinitializer, align 64")
                leaf = leaf_type(ty)
                if leaf.kind == "int":
                    self.range_by_scope[f"{name}:{s.value}"] = (leaf.lo, leaf.hi)
        self.scope_names = self.collect_scopes(params, body)

        param_strs = []
        for pname, pty in params:
            self.var_types[pname] = pty
            if pty.kind == "ptr":
                attrs = []
                if self.check:
                    param_strs.append(f"ptr %{pname}")
                    elem_kind = kind_of_type(pty.elem) if pty.elem else "i8"
                    self.env[pname] = (f"%{pname}", f"ptr_{elem_kind}",
                                       f"{name}:{pname}")
                    continue
                writable = any(a in ("mut", "write", "writeonly")
                               for a in pty.attrs)
                for a in pty.attrs:
                    if a.startswith("align="):
                        attrs.append(f"align {a.split('=')[1]}")
                    elif a in ("mut", "write", "fast"):
                        pass
                    else:
                        attrs.append(a)
                attrs.append("noundef")
                if not writable:
                    attrs.append("readonly")
                attrs.append("captures(none)")
                param_strs.append(f"ptr {' '.join(attrs)} %{pname}")
                elem_kind = kind_of_type(pty.elem) if pty.elem else "i8"
                self.env[pname] = (f"%{pname}", f"ptr_{elem_kind}",
                                   f"{name}:{pname}")
                if pty.elem is not None and pty.elem.kind == "int":
                    self.range_by_scope[f"{name}:{pname}"] = \
                        (pty.elem.lo, pty.elem.hi)
            elif pty.kind == "int":
                if self.check:
                    param_strs.append(f"i32 %{pname}")
                else:
                    param_strs.append(
                        f"i32 noundef range(i32 {pty.lo}, {pty.hi + 1}) %{pname}")
                self.env[pname] = (f"%{pname}", "i32", None)
            else:
                k = self.kind_of(pty)
                noundef = "" if self.check else " noundef"
                param_strs.append(f"{llvm_of_kind(k)}{noundef} %{pname}")
                self.env[pname] = (f"%{pname}", k, None)

        entry = self.new_block("entry")
        self.cur = entry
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
                            self.check_align(
                                f"%{pname}", int(a.split("=")[1]),
                                f"param {pname} of {name}")
                    if "noalias" in pty.attrs:
                        noalias_ptrs.append(pname)
                elif pty.kind in ("f32", "f64") and "fast" in pty.attrs:
                    self.check_finite(self.env[pname],
                                      f"param {pname} of {name}")
            # noalias は範囲（extent）が分からないため基底ポインタの
            # 相異だけ検査する（部分的な検査。重なり全体は見られない）
            for i in range(len(noalias_ptrs)):
                for j in range(i + 1, len(noalias_ptrs)):
                    ok = self.fresh("check.noalias")
                    self.cur.emit(
                        f"  {ok} = icmp ne ptr %{noalias_ptrs[i]}, "
                        f"%{noalias_ptrs[j]}")
                    self.gen_check(
                        ok, f"params {noalias_ptrs[i]} and "
                            f"{noalias_ptrs[j]} of {name} alias (noalias)")
        # 前提宣言: 範囲をllvm.assumeでも明示（range属性の二重化）。
        # checkモードでは検査を最適化で消させないため付けない。
        for pname, pty in ([] if self.check else params):
            if pty.kind == "int":
                c = self.fresh("assume.cmp")
                self.cur.emit(f"  {c} = icmp ule i32 %{pname}, {pty.hi}")
                self.cur.emit(f"  call void @llvm.assume(i1 {c})")
        self.gen_block(body)
        if self.cur.term is None:
            # 末尾returnなし: voidはret void、それ以外は未定義動作（unreachable）
            self.cur.term = "  ret void" if self.ret_kind == "void" \
                else "  unreachable"

        fn_attrs = ["nounwind", "willreturn", "mustprogress"]
        if any(a == "hot" for a, _ in anns):
            fn_attrs.append("hot")
        if any(a == "inline" for a, _ in anns):
            fn_attrs.append("alwaysinline")
        fn_attrs.extend(self.target_attrs())
        if self.check or ret.kind == "void":
            ret_attr = ""
        elif ret.kind == "int":
            ret_attr = f"noundef range(i32 {ret.lo}, {ret.hi + 1}) "
        else:
            ret_attr = "noundef "

        out = []
        out.append(f"define dso_local {ret_attr}{llvm_of_kind(self.ret_kind)} @{name}"
                   f"({', '.join(param_strs)}) "
                   f"local_unnamed_addr {' '.join(fn_attrs)} {{")
        for b in self.blocks:
            out.append(f"{b.name}:")
            out.extend(b.lines)
            if b.term:
                out.append(b.term)
        out.append("}")
        return out

    def generate(self):
        fn_texts = [self.gen_function(fn) for fn in self.fns]
        # @parallel のワーカ関数を生成（ジョブは関数生成中に登録される）
        while self.pending_parallel:
            fn_texts.append(self.gen_parallel_worker(self.pending_parallel.pop(0)))
        out = []
        out.append('target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-'
                   'i64:64-i128:128-f80:128-n8:16:32:64-S128"')
        out.append('target triple = "x86_64-pc-linux-gnu"')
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
            if line not in out:
                out.append(line)
        if self.check:
            out.append("declare i64 @write(i32, ptr, i64)")
            if not self.used_parallel:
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
        if self.used_parallel:
            out.append("")
            pool = self.pool_runtime()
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
        for mid, text in sorted(self.metadata):
            out.append(f"!{mid} = {text}")
        return "\n".join(out) + "\n"


def main():
    args = sys.argv[1:]
    simd_bits = 512
    check = False
    list_tunes = False
    target_cpu = None
    target_features = None
    prefer_vector_width = None
    tune_values = {}
    rest = []
    for a in args:
        if a.startswith("--simd-bits="):
            simd_bits = int(a.split("=", 1)[1])
        elif a == "--check":
            check = True
        elif a == "--list-tunes":
            list_tunes = True
        elif a.startswith("--target-cpu="):
            target_cpu = a.split("=", 1)[1]
        elif a.startswith("--target-features="):
            target_features = a.split("=", 1)[1]
        elif a.startswith("--prefer-vector-width="):
            prefer_vector_width = int(a.split("=", 1)[1])
        elif a.startswith("--tune=") or a.startswith("--tune"):
            # --tune name=value / --tune=name=value の両形式
            kv = a[len("--tune"):].lstrip("=")
            if "=" not in kv:
                raise SystemExit(f"bad --tune {a!r} (want --tune name=value)")
            k, v = kv.split("=", 1)
            tune_values[k] = int(v)
        elif a.startswith("--"):
            raise SystemExit(f"unknown option {a!r}")
        else:
            rest.append(a)
    src_path = rest[0] if len(rest) > 0 else "lev.dsr"
    with open(src_path) as f:
        src = f.read()
    fns = Parser(tokenize(src)).parse_program()
    if list_tunes:
        print(json.dumps(collect_tunes(fns), ensure_ascii=False))
        return
    out_path = rest[1] if len(rest) > 1 else "lev.ll"
    ir = Codegen(fns, simd_bits=simd_bits, check=check,
                 target_cpu=target_cpu, target_features=target_features,
                 prefer_vector_width=prefer_vector_width,
                 tune_values=tune_values).generate()
    with open(out_path, "w") as f:
        f.write(ir)
    print(f"{src_path} -> {out_path}")


if __name__ == "__main__":
    main()
