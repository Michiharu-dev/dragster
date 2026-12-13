#!/usr/bin/env python3
"""Dragster フロントエンド。

Dragsterソースを読んで LLVM IR を生成する。
対応: 範囲付き整数 int<lo..hi> / u64 / 前提付きポインタ / 静的バッファ
（1次元・2次元）/ for（.. と ..=）/ if-else / ビット演算 / シフト /
キャリー付き加算 addcarry(a, b, carry) -> (sum, carry) / min / swap /
複合代入（+=, -=, &=, |=, ^=）/ 型注釈付き宣言（x: u64 = 0）/ キャスト u64(x), i32(x)。

前提は !range / noalias / nonnull / range属性 / llvm.loop メタデータとして
IRに直接付ける（C++では表現しにくい部分）。
正しさは見ない。前提が嘘なら未定義動作。検証は照合テスト担当。
型の暗黙変換: i8->i32->i64 はゼロ拡張（範囲付き整数は非負前提）。
"""
import re
import sys
from dataclasses import dataclass, field

# ---------- トークナイザ ----------
TOKEN_RE = re.compile(r"""
    (?P<comment>//[^\n]*)
  | (?P<ws>\s+)
  | (?P<op>\.\.=|\.\.|->|<<|>>|<=|>=|==|!=|\+=|-=|&=|\|=|\^=|\+\+|--)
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
    kind: str                      # 'int' | 'u64' | 'ptr' | 'array'
    lo: int = 0
    hi: int = 0                    # int<lo..hi>（両端含む）
    attrs: list = field(default_factory=list)   # ptr<noalias, nonnull, align=64>
    elem: object = None            # array<elem, N>
    size: int = 0


@dataclass
class Node:
    op: str
    args: list = field(default_factory=list)
    value: object = None


# ---------- パーサー ----------
class Parser:
    def __init__(self, toks):
        self.toks = toks
        self.pos = 0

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
        if t.text == "ptr":
            attrs = []
            if self.accept("<"):
                while True:
                    a = self.next().text
                    if self.accept("="):
                        a = f"{a}={self.next().text}"
                    attrs.append(a)
                    if not self.accept(","):
                        break
                self.expect(">")
            return Type("ptr", attrs=attrs)
        if t.text == "array":
            self.expect("<")
            elem = self.parse_type()
            self.expect(",")
            size = int(self.next().text)
            self.expect(">")
            return Type("array", elem=elem, size=size)
        raise SyntaxError(f"unknown type {t.text!r}")

    def parse_program(self):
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
            return Node("return", [self.parse_expr()])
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
        for cop in ("+=", "-=", "&=", "|=", "^="):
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
        if t.text == "(":
            e = self.parse_expr()
            self.expect(")")
            node = e
        elif t.kind == "ident" and t.text in ("min", "u64", "i32", "addcarry") \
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


def kind_of_type(ty):
    return {"int": "i32", "u64": "i64"}.get(ty.kind, "ptr")


def llvm_type(ty):
    if ty.kind == "array":
        return f"[{ty.size} x {llvm_type(ty.elem)}]"
    return {"int": "i32", "u64": "i64", "ptr": "ptr"}[ty.kind]


# 値: (ssa, kind, scope)  kind: i1/i8/i32/i64/const/ptr_i8/ptr_i32/ptr_i64
# scope: alias scope名（ポインタ値のみ意味を持つ）
class Block:
    def __init__(self, name):
        self.name = name
        self.lines = []
        self.term = None

    def emit(self, line):
        self.lines.append(line)


class Codegen:
    def __init__(self, fn):
        self.fn = fn
        self.blocks = []
        self.cur = None
        self.counter = 0
        self.env = {}            # name -> (ssa, kind, scope)
        self.statics = {}        # name -> Type
        self.range_by_scope = {} # scope -> (lo, hi) 値域（!range用）
        self.globals = []
        self.metadata = []       # (id, text)
        self.meta_ids = {}
        self.scope_names = []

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
        if kind == target or kind == "const":
            return (ssa, target, scope)
        if kind in ("i1", "i8", "i32") and target in ("i32", "i64") \
                and (kind, target) != ("i32", "i32"):
            r = self.fresh("ext")
            self.cur.emit(f"  {r} = zext {kind} {ssa} to {target}")
            return (r, target, scope)
        if kind == "i64" and target in ("i32", "i8"):
            r = self.fresh("trunc")
            self.cur.emit(f"  {r} = trunc i64 {ssa} to {target}")
            return (r, target, scope)
        if kind == "i32" and target == "i8":
            r = self.fresh("trunc")
            self.cur.emit(f"  {r} = trunc i32 {ssa} to i8")
            return (r, target, scope)
        raise ValueError(f"cannot coerce {kind} to {target}")

    @staticmethod
    def common_kind(k1, k2, promote_i8=True):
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
                f"ptr @{base.value}, i64 0, i32 {idx}")
            return gep, kind_of_type(ty.elem), base.value
        base_val = self.gen_expr(base)
        elem = base_val[1].removeprefix("ptr_")
        gep = self.fresh("gep")
        self.cur.emit(
            f"  {gep} = getelementptr inbounds {elem}, ptr {base_val[0]}, i32 {idx}")
        return gep, elem, base_val[2]

    def load_meta(self, elem, scope):
        align = {"i8": 1, "i32": 4, "i64": 8}[elem]
        extra = f", align {align}, !noundef !{self.meta('!{}')}"
        if elem == "i32" and scope in self.range_by_scope:
            lo, hi = self.range_by_scope[scope]
            extra += f", !range !{self.range_meta(lo, hi)}"
        sc, na = self.alias_meta(scope)
        extra += f", !alias.scope !{sc}, !noalias !{na}"
        return extra

    # ----- 式 -----
    def gen_expr(self, node):
        op = node.op
        if op == "num":
            return (str(node.value), "const", None)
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
                    f"ptr @{base.value}, i64 0, i32 {idx}, i64 0")
                # リテラル行は行ごとに別スコープ（prev/curの非重なり宣言）
                if idx_node.op == "num":
                    scope = f"{base.value}[{idx_node.value}]"
                else:
                    scope = base.value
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
                self.cur.emit(f"  {r} = icmp eq {k} {v[0]}, 0")
                return (r, "i1", None)
            k = self.common_kind(v[1], "const")
            v = self.coerce(v, k)
            r = self.fresh("un")
            if node.value == "~":
                self.cur.emit(f"  {r} = xor {k} {v[0]}, -1")
            else:  # 単項マイナス
                self.cur.emit(f"  {r} = sub {k} 0, {v[0]}")
            return (r, k, None)
        if op == "binop":
            return self.gen_binop(node)
        if op == "ternary":
            c = self.gen_expr(node.args[0])
            if c[1] != "i1":
                k = self.common_kind(c[1], "const")
                c = self.coerce(c, k)
                r = self.fresh("tobool")
                self.cur.emit(f"  {r} = icmp ne {k} {c[0]}, 0")
                c = (r, "i1", None)
            a = self.gen_expr(node.args[1])
            b = self.gen_expr(node.args[2])
            k = self.common_kind(a[1], b[1])
            a = self.coerce(a, k)
            b = self.coerce(b, k)
            r = self.fresh("sel")
            self.cur.emit(f"  {r} = select i1 {c[0]}, {k} {a[0]}, {k} {b[0]}")
            return (r, k, None)
        if op == "call":
            return self.gen_call(node)
        raise ValueError(f"unknown expr {op}")

    def gen_binop(self, node):
        oper = node.value
        a = self.gen_expr(node.args[0])
        b = self.gen_expr(node.args[1])
        if oper in ("<<", ">>"):
            k = a[1] if a[1] != "const" else self.common_kind(b[1], "const")
            if k in ("i1", "i8"):
                k = "i32"
            a = self.coerce(a, k)
            b = self.coerce(b, k)
            ins = "shl" if oper == "<<" else ("lshr" if k == "i64" else "ashr")
            r = self.fresh("shift")
            self.cur.emit(f"  {r} = {ins} {k} {a[0]}, {b[0]}")
            return (r, k, None)
        if oper in ("==", "!=", "<", ">", "<=", ">="):
            k = self.common_kind(a[1], b[1], promote_i8=False)
            if k == "i1":
                k = "i32"
            a = self.coerce(a, k)
            b = self.coerce(b, k)
            pred = {"==": "eq", "!=": "ne"}.get(oper)
            if pred is None:
                # i64は符号なし（u64）、それ以外は符号付き
                sign = "u" if k == "i64" else "s"
                pred = sign + {"<": "lt", ">": "gt", "<=": "le", ">=": "ge"}[oper]
            r = self.fresh("cmp")
            self.cur.emit(f"  {r} = icmp {pred} {k} {a[0]}, {b[0]}")
            return (r, "i1", None)
        k = self.common_kind(a[1], b[1])
        a = self.coerce(a, k)
        b = self.coerce(b, k)
        if oper == "+":
            ins = "add nuw nsw" if k == "i32" else "add"
        elif oper == "-":
            ins = "sub nsw" if k == "i32" else "sub"
        elif oper == "*":
            ins = "mul"
        elif oper == "/":
            ins = "udiv" if k == "i64" else "sdiv"
        elif oper == "%":
            ins = "urem" if k == "i64" else "srem"
        else:
            ins = {"&": "and", "|": "or", "^": "xor"}[oper]
        r = self.fresh("arith")
        self.cur.emit(f"  {r} = {ins} {k} {a[0]}, {b[0]}")
        return (r, k, None)

    def gen_call(self, node):
        name = node.value
        if name in ("u64", "i32"):
            target = "i64" if name == "u64" else "i32"
            return self.coerce(self.gen_expr(node.args[0]), target)
        if name == "min":
            vals = [self.gen_expr(a) for a in node.args]
            k = vals[0][1]
            for v in vals[1:]:
                k = self.common_kind(k, v[1])
            vals = [self.coerce(v, k) for v in vals]
            intrinsic = "llvm.umin" if k == "i64" else "llvm.smin"
            acc = vals[0][0]
            for v in vals[1:]:
                r = self.fresh("min")
                self.cur.emit(f"  {r} = call {k} @{intrinsic}.{k}({k} {acc}, {k} {v[0]})")
                acc = r
            return (acc, k, None)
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
            ty = s.args[0]
            self.globals.append(
                f"@{s.value} = internal global {llvm_type(ty)} zeroinitializer, align 64")
            leaf = leaf_type(ty)
            if leaf.kind == "int":
                self.range_by_scope[s.value] = (leaf.lo, leaf.hi)
            return
        if s.op == "decl":
            ty, expr = s.args
            val = self.coerce(self.gen_expr(expr), kind_of_type(ty))
            self.env[s.value] = val
            return
        if s.op == "assign":
            self.env[s.value] = self.gen_expr(s.args[0])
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
            align = {"i8": 1, "i32": 4, "i64": 8}[elem]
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
                # 変数の型は維持（carry: u64 に += 1 等）
                if lhs.value in self.env and self.env[lhs.value][1] != "const":
                    result = self.coerce(result, self.env[lhs.value][1])
                self.env[lhs.value] = result
            else:
                addr, elem, scope = self.gen_addr(lhs)
                result = self.coerce(result, elem)
                align = {"i8": 1, "i32": 4, "i64": 8}[elem]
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
            val = self.coerce(self.gen_expr(s.args[0]), self.ret_kind)
            self.cur.term = f"  ret {self.ret_kind} {val[0]}"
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
        cond = self.gen_expr(cond_node)
        if cond[1] != "i1":
            k = self.common_kind(cond[1], "const")
            cond = self.coerce(cond, k)
            r = self.fresh("tobool")
            self.cur.emit(f"  {r} = icmp ne {k} {cond[0]}, 0")
            cond = (r, "i1", None)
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
                    scope = tv[2] if tv[2] == ev[2] else v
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
                scope = tv[2] if tv[2] == ev[2] else v
                p = self.fresh(v + ".phi")
                join_b.emit(
                    f"  {p} = phi {k} [ {tv[0]}, %{then_end.name} ], "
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
            ty = "ptr" if kind.startswith("ptr") else kind
            if ty == "const":
                ty = "i32"
            p = self.fresh(v + ".phi")
            header.emit(f"  {p} = phi {ty} [ {old}, %{pre.name} ], [ %NEXT_{v}, %{latch.name} ]")
            phi_ssa[v] = (p, ty if not kind.startswith("ptr") else kind, scope)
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
            if n and n not in names:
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

    # ----- 関数全体 -----
    def generate(self):
        params, ret, body = self.fn.args
        name, anns = self.fn.value
        self.ret_kind = kind_of_type(ret)
        for s in body:
            if s.op == "static":
                self.statics[s.value] = s.args[0]
        self.scope_names = self.collect_scopes(params, body)

        param_strs = []
        for pname, pty in params:
            if pty.kind == "ptr":
                attrs = []
                for a in pty.attrs:
                    if a.startswith("align="):
                        attrs.append(f"align {a.split('=')[1]}")
                    else:
                        attrs.append(a)
                attrs += ["noundef", "readonly", "captures(none)"]
                param_strs.append(f"ptr {' '.join(attrs)} %{pname}")
                self.env[pname] = (f"%{pname}", "ptr_i8", pname)
            elif pty.kind == "u64":
                param_strs.append(f"i64 noundef %{pname}")
                self.env[pname] = (f"%{pname}", "i64", None)
            else:
                param_strs.append(
                    f"i32 noundef range(i32 {pty.lo}, {pty.hi + 1}) %{pname}")
                self.env[pname] = (f"%{pname}", "i32", None)

        entry = self.new_block("entry")
        self.cur = entry
        # 前提宣言: 範囲をllvm.assumeでも明示（range属性の二重化）
        for pname, pty in params:
            if pty.kind == "int":
                c = self.fresh("assume.cmp")
                self.cur.emit(f"  {c} = icmp ule i32 %{pname}, {pty.hi}")
                self.cur.emit(f"  call void @llvm.assume(i1 {c})")
        self.gen_block(body)

        fn_attrs = ["nounwind", "willreturn", "mustprogress"]
        if any(a == "hot" for a, _ in anns):
            fn_attrs.append("hot")
        if ret.kind == "int":
            ret_attr = f"noundef range(i32 {ret.lo}, {ret.hi + 1})"
        else:
            ret_attr = "noundef"

        out = []
        out.append('target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-'
                   'i64:64-i128:128-f80:128-n8:16:32:64-S128"')
        out.append('target triple = "x86_64-pc-linux-gnu"')
        out.append("")
        out.extend(self.globals)
        out.append("")
        out.append("declare void @llvm.assume(i1 noundef)")
        out.append("declare i32 @llvm.smin.i32(i32, i32)")
        out.append("declare i64 @llvm.umin.i64(i64, i64)")
        out.append("")
        out.append(f"define dso_local {ret_attr} {self.ret_kind} @{name}"
                   f"({', '.join(param_strs)}) "
                   f"local_unnamed_addr {' '.join(fn_attrs)} {{")
        for b in self.blocks:
            out.append(f"{b.name}:")
            out.extend(b.lines)
            if b.term:
                out.append(b.term)
        out.append("}")
        out.append("")
        for mid, text in sorted(self.metadata):
            out.append(f"!{mid} = {text}")
        return "\n".join(out) + "\n"


def main():
    src_path = sys.argv[1] if len(sys.argv) > 1 else "lev.dsr"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "lev.ll"
    with open(src_path) as f:
        src = f.read()
    fn = Parser(tokenize(src)).parse_program()
    ir = Codegen(fn).generate()
    with open(out_path, "w") as f:
        f.write(ir)
    print(f"{src_path} -> {out_path}")


if __name__ == "__main__":
    main()
