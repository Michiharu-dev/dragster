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
キャスト u64(x), i32(x), f32(x), f64(x)。

前提は !range / noalias / nonnull / range属性 / llvm.loop メタデータ /
fast-math フラグとして IRに直接付ける（C++では表現しにくい部分）。
fast-math は関数境界の型（引数・戻り値・宣言）に <fast> があるか
@fastmath 注釈がある関数全体に付く。前提: NaN/Infなし、結合則・再結合OK。
正しさは見ない。前提が嘘なら未定義動作。検証は照合テスト担当。
型の暗黙変換: i8->i32->i64 はゼロ拡張（範囲付き整数は非負前提）。
整数->浮動小数点、f32<->f64 も暗黙変換する。
"""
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
                arg = self.next().text
                if self.accept("="):
                    arg = self.next().text
                self.expect(")")
            anns.append((name, arg))
        return anns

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
    def __init__(self, fns, simd_bits=512):
        self.fns = fns
        self.simd_bits = simd_bits
        self.declares = set()    # 使ったintrinsicのdeclare行
        # 関数シグネチャ登録（前方参照・再帰のため先に全部集める）
        self.signatures = {}
        for fn in fns:
            params, ret, _ = fn.args
            name, anns = fn.value
            if name in self.signatures:
                raise ValueError(f"duplicate function {name}")
            self.signatures[name] = (params, ret, anns)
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
        return " fast" if self.fast_math else ""

    # ----- アドレス計算（添字アクセス） -----
    def gen_addr(self, node):
        """indexノードのアドレスを返す: (ptr_ssa, elem_kind, scope)"""
        base, idx_node = node.args
        idx = self.coerce(self.gen_expr(idx_node), "i32")[0]
        if base.op == "var" and base.value in self.statics:
            ty = self.statics[base.value]
            gep = self.fresh("gep")
            self.cur.emit(
                f"  {gep} = getelementptr inbounds {llvm_type(ty)}, "
                f"ptr @{self.static_symbols[base.value]}, i64 0, i32 {idx}")
            return gep, kind_of_type(ty.elem), f"{self.fn_name}:{base.value}"
        base_val = self.gen_expr(base)
        elem = base_val[1].removeprefix("ptr_")
        gep = self.fresh("gep")
        self.cur.emit(
            f"  {gep} = getelementptr inbounds {elem}, ptr {base_val[0]}, i32 {idx}")
        return gep, elem, base_val[2]

    def load_meta(self, elem, scope):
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
                r = self.fresh("row")
                self.cur.emit(
                    f"  {r} = getelementptr inbounds {llvm_type(ty)}, "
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
                f"  {r} = getelementptr inbounds {elem}, ptr {p[0]}, i32 {idx[0]}")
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
            ins = "add nuw nsw" if elem == "i32" else "add"
        elif oper == "-":
            ins = "sub nsw" if elem == "i32" else "sub"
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
            self.cur.emit(f"  {gep} = getelementptr inbounds {elem}, "
                          f"ptr {p[0]}, i32 {idx}")
            k = f"vec:{elem}:{n}"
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
            self.cur.emit(f"  {gep} = getelementptr inbounds {elem}, "
                          f"ptr {p[0]}, i32 {idx}")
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
            self.cur.emit(f"  {gep} = getelementptr inbounds {elem}, "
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
        if s.op == "static":
            # グローバルは gen_function 冒頭で宣言済み（関数名で名前空間を分ける）
            return
        if s.op == "expr_stmt":
            self.gen_expr(s.args[0])
            return
        if s.op == "decl":
            ty, expr = s.args
            val = self.coerce(self.gen_expr(expr), self.kind_of(ty))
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
        lo_node, hi_node, body = s.args
        lo = self.coerce(self.gen_expr(lo_node), "i32")[0]
        hi = self.coerce(self.gen_expr(hi_node), "i32")[0]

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
        latch.emit(f"  {iv_next} = add nuw nsw i32 {iv}, 1")
        latch.term = f"  br label %{header.name}"

        header.lines = [ln.replace("%IVNEXT", iv_next) for ln in header.lines]
        for v in phi_vars:
            header.lines = [ln.replace(f"%NEXT_{v}", next_vals[v]) for ln in header.lines]

        # ループメタデータ（@unroll等）
        loop_props = [f"!{{!\"llvm.loop.mustprogress\"}}"]
        for name, arg in anns:
            if name == "unroll":
                loop_props.append(f"!{{!\"llvm.loop.unroll.enable\"}}")
                if arg and arg != "full":
                    loop_props.append(f"!{{!\"llvm.loop.unroll.count\", i32 {arg}}}")
                elif arg == "full":
                    loop_props.append(f"!{{!\"llvm.loop.unroll.full\"}}")
            if name == "simd":
                loop_props.append(f"!{{!\"llvm.loop.vectorize.enable\", i1 true}}")
                if arg and arg.isdigit():
                    loop_props.append(
                        f"!{{!\"llvm.loop.vectorize.width\", i32 {arg}}}")
            if name == "interleave" and arg and arg.isdigit():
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
        self.statics = {}
        self.static_symbols = {}
        self.ret_kind = self.kind_of(ret)
        self.fast_math = any(a == "fastmath" for a, _ in anns) \
            or any(self._type_has_fast(pty) for _n, pty in params) \
            or self._type_has_fast(ret) or self._body_has_fast(body)
        for s in body:
            if s.op == "static":
                ty = s.args[0]
                self.statics[s.value] = ty
                symbol = f"{name}.{s.value}"
                self.static_symbols[s.value] = symbol
                self.globals.append(
                    f"@{symbol} = internal global {llvm_type(ty)} "
                    f"zeroinitializer, align 64")
                leaf = leaf_type(ty)
                if leaf.kind == "int":
                    self.range_by_scope[f"{name}:{s.value}"] = (leaf.lo, leaf.hi)
        self.scope_names = self.collect_scopes(params, body)

        param_strs = []
        for pname, pty in params:
            if pty.kind == "ptr":
                attrs = []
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
                param_strs.append(
                    f"i32 noundef range(i32 {pty.lo}, {pty.hi + 1}) %{pname}")
                self.env[pname] = (f"%{pname}", "i32", None)
            else:
                k = self.kind_of(pty)
                param_strs.append(f"{llvm_of_kind(k)} noundef %{pname}")
                self.env[pname] = (f"%{pname}", k, None)

        entry = self.new_block("entry")
        self.cur = entry
        # 前提宣言: 範囲をllvm.assumeでも明示（range属性の二重化）
        for pname, pty in params:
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
        if ret.kind == "int":
            ret_attr = f"noundef range(i32 {ret.lo}, {ret.hi + 1}) "
        elif ret.kind == "void":
            ret_attr = ""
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
    rest = []
    for a in args:
        if a.startswith("--simd-bits="):
            simd_bits = int(a.split("=", 1)[1])
        else:
            rest.append(a)
    src_path = rest[0] if len(rest) > 0 else "lev.dsr"
    out_path = rest[1] if len(rest) > 1 else "lev.ll"
    with open(src_path) as f:
        src = f.read()
    fns = Parser(tokenize(src)).parse_program()
    ir = Codegen(fns, simd_bits=simd_bits).generate()
    with open(out_path, "w") as f:
        f.write(ir)
    print(f"{src_path} -> {out_path}")


if __name__ == "__main__":
    main()
