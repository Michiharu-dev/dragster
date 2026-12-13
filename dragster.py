#!/usr/bin/env python3
"""Dragster 最小フロントエンド。

Dragsterソース（範囲付き整数・前提付きポインタ・@hot/@unroll・forループ・
min・swap・静的バッファ）を読んで LLVM IR を生成する。
前提は !range / noalias / nonnull / range属性 / llvm.loop メタデータとして
IRに直接付ける（C++では表現しにくい部分）。
正しさは見ない。前提が嘘なら未定義動作。検証は照合テスト担当。
"""
import re
import sys
from dataclasses import dataclass, field

# ---------- トークナイザ ----------
TOKEN_RE = re.compile(r"""
    (?P<comment>//[^\n]*)
  | (?P<ws>\s+)
  | (?P<range>\.\.=)
  | (?P<dots>\.\.)
  | (?P<arrow>->)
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
    kind: str                      # 'int' | 'ptr' | 'array'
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

    def peek(self):
        return self.toks[self.pos]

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
            self.expect("..=")
            hi = self.parse_expr()
            self.expect("{")
            body = self.parse_block()
            self.expect("}")
            return Node("for", [lo, hi, body], (var, anns))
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
        # 代入: name = expr / name[idx] = expr
        name = self.next().text
        if self.accept("["):
            idx = self.parse_expr()
            self.expect("]")
            self.expect("=")
            return Node("store", [idx, self.parse_expr()], name)
        self.expect("=")
        return Node("assign", [self.parse_expr()], name)

    def parse_expr(self):
        cond = self.parse_cmp()
        if self.accept("?"):
            a = self.parse_expr()
            self.expect(":")
            b = self.parse_expr()
            return Node("ternary", [cond, a, b])
        return cond

    def parse_cmp(self):
        left = self.parse_add()
        if self.peek().text == "=" and self.toks[self.pos + 1].text == "=":
            self.next(); self.next()
            return Node("eq", [left, self.parse_add()])
        return left

    def parse_add(self):
        left = self.parse_atom()
        while self.peek().text in ("+", "-"):
            op = self.next().text
            left = Node("add" if op == "+" else "sub", [left, self.parse_atom()])
        return left

    def parse_atom(self):
        t = self.next()
        if t.kind == "num":
            return Node("num", [], int(t.text))
        if t.text == "(":
            e = self.parse_expr()
            self.expect(")")
            return e
        if t.text == "min":
            self.expect("(")
            args = [self.parse_expr()]
            while self.accept(","):
                args.append(self.parse_expr())
            self.expect(")")
            return Node("min", args)
        if self.accept("["):
            idx = self.parse_expr()
            self.expect("]")
            return Node("load", [idx], t.text)
        return Node("var", [], t.text)


# ---------- IR生成 ----------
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
        self.env = {}          # name -> (ssa, kind)  kind: i32/i8/ptr_i8/ptr_i32
        self.ranges = {}       # name -> (lo, hi) 値域（!range用）
        self.globals = []
        self.metadata = []     # (id, text)
        self.meta_ids = {}
        self.loop_meta_count = 0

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

    def alias_meta(self, self_name, all_names):
        domain = self._distinct_meta(
            "domain", lambda mid: f'distinct !{{!{mid}, !"DragsterDomain"}}')
        def scope(n):
            return self._distinct_meta(
                f"scope_{n}",
                lambda mid, n=n: f'distinct !{{!{mid}, !{domain}, !"{n}"}}')
        scope_list = self.meta(f"!{{!{scope(self_name)}}}")
        others = [scope(n) for n in all_names if n != self_name]
        noalias = self.meta("!{" + ", ".join(f"!{o}" for o in others) + "}")
        return scope_list, noalias

    def range_meta(self, lo, hi_inclusive):
        return self.meta(f"!{{i32 {lo}, i32 {hi_inclusive + 1}}}")

    # ----- 式 -----
    def gen_expr(self, node):
        op = node.op
        if op == "num":
            return (str(node.value), "i32")
        if op == "var":
            return self.env[node.value]
        if op == "load":
            base, kind = self.env[node.value]
            idx, _ = self.gen_expr(node.args[0])
            elem = "i8" if kind == "ptr_i8" else "i32"
            align = 1 if elem == "i8" else 4
            gep = self.fresh("gep")
            self.cur.emit(f"  {gep} = getelementptr inbounds {elem}, ptr {base}, i32 {idx}")
            val = self.fresh("ld")
            extra = f", align {align}, !noundef !{self.meta('!{}')}"
            if node.value in self.ranges:
                lo, hi = self.ranges[node.value]
                extra += f", !range !{self.range_meta(lo, hi)}"
            sc, na = self.alias_meta(node.value, self.scope_names)
            extra += f", !alias.scope !{sc}, !noalias !{na}"
            self.cur.emit(f"  {val} = load {elem}, ptr {gep}{extra}")
            return (val, elem)
        if op in ("add", "sub"):
            a, _ = self.gen_expr(node.args[0])
            b, _ = self.gen_expr(node.args[1])
            r = self.fresh("arith")
            ins = "add nuw nsw" if op == "add" else "sub nsw"
            self.cur.emit(f"  {r} = {ins} i32 {a}, {b}")
            return (r, "i32")
        if op == "eq":
            a, ka = self.gen_expr(node.args[0])
            b, kb = self.gen_expr(node.args[1])
            ty = ka if ka == kb else "i32"
            r = self.fresh("cmp")
            self.cur.emit(f"  {r} = icmp eq {ty} {a}, {b}")
            return (r, "i1")
        if op == "ternary":
            c, _ = self.gen_expr(node.args[0])
            a, _ = self.gen_expr(node.args[1])
            b, _ = self.gen_expr(node.args[2])
            r = self.fresh("sel")
            self.cur.emit(f"  {r} = select i1 {c}, i32 {a}, i32 {b}")
            return (r, "i32")
        if op == "min":
            vals = [self.gen_expr(a)[0] for a in node.args]
            acc = vals[0]
            for v in vals[1:]:
                r = self.fresh("min")
                self.cur.emit(f"  {r} = call i32 @llvm.smin.i32(i32 {acc}, i32 {v})")
                acc = r
            return (acc, "i32")
        raise ValueError(f"unknown expr {op}")

    # ----- 文 -----
    def assigned_vars(self, stmts):
        out = set()
        for s in stmts:
            if s.op == "assign":
                out.add(s.value)
            elif s.op == "swap":
                out.update(s.value)
            elif s.op == "for":
                out |= self.assigned_vars(s.args[2])
        return out

    def gen_block(self, stmts):
        for s in stmts:
            self.gen_stmt(s)

    def gen_stmt(self, s):
        if s.op == "static":
            ty = s.args[0]
            # array<array<int<lo..hi>, N>, M> -> [M x [N x i32]]
            inner = ty.elem
            self.globals.append(
                f"@{s.value} = internal global [{ty.size} x [{inner.size} x i32]] "
                f"zeroinitializer, align 64")
            self.buf_name = s.value
            self.buf_type = ty
            self.ranges[s.value] = (inner.elem.lo, inner.elem.hi)
            return
        if s.op == "assign":
            # buf[k] 形式（静的バッファの行ポインタ）
            e = s.args[0]
            if e.op == "load" and e.value == getattr(self, "buf_name", None):
                idx = e.args[0].value
                ty = self.buf_type
                r = self.fresh(s.value)
                self.cur.emit(
                    f"  {r} = getelementptr inbounds [{ty.size} x [{ty.elem.size} x i32]], "
                    f"ptr @{self.buf_name}, i64 0, i64 {idx}, i64 0")
                self.env[s.value] = (r, "ptr_i32")
                lo, hi = self.ranges[self.buf_name]
                self.ranges[s.value] = (lo, hi)
                return
            self.env[s.value] = self.gen_expr(e)
            return
        if s.op == "store":
            base, kind = self.env[s.value]
            idx, _ = self.gen_expr(s.args[0])
            val, _ = self.gen_expr(s.args[1])
            elem = "i8" if kind == "ptr_i8" else "i32"
            align = 1 if elem == "i8" else 4
            gep = self.fresh("gep")
            self.cur.emit(f"  {gep} = getelementptr inbounds {elem}, ptr {base}, i32 {idx}")
            sc, na = self.alias_meta(s.value, self.scope_names)
            self.cur.emit(
                f"  store {elem} {val}, ptr {gep}, align {align}, "
                f"!alias.scope !{sc}, !noalias !{na}")
            return
        if s.op == "swap":
            a, b = s.value
            self.env[a], self.env[b] = self.env[b], self.env[a]
            return
        if s.op == "return":
            val, _ = self.gen_expr(s.args[0])
            self.cur.term = f"  ret i32 {val}"
            return
        if s.op == "for":
            self.gen_for(s)
            return
        raise ValueError(f"unknown stmt {s.op}")

    def gen_for(self, s):
        var, anns = s.value
        lo_node, hi_node, body = s.args
        lo, _ = self.gen_expr(lo_node)
        hi, _ = self.gen_expr(hi_node)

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
            old, kind = saved_env[v]
            ty = "ptr" if kind.startswith("ptr") else kind
            p = self.fresh(v + ".phi")
            header.emit(f"  {p} = phi {ty} [ {old}, %{pre.name} ], [ %NEXT_{v}, %{latch.name} ]")
            phi_ssa[v] = p
            self.env[v] = (p, kind)
        self.env[var] = (iv, "i32")
        cond = self.fresh("cond")
        header.emit(f"  {cond} = icmp sle i32 {iv}, {hi}")
        weights = self.meta("!{!\"branch_weights\", i32 1000, i32 1}")
        header.term = (f"  br i1 {cond}, label %{body_b.name}, label %{exit_b.name}, "
                       f"!prof !{weights}")

        self.cur = body_b
        self.gen_block(body)
        body_end = self.cur
        if body_end.term is None:
            body_end.term = f"  br label %{latch.name}"

        self.cur = latch
        iv_next = self.fresh(var + ".next")
        latch.emit(f"  {iv_next} = add nuw nsw i32 {iv}, 1")
        latch.term = f"  br label %{header.name}"

        # phiのプレースホルダを実際の値で埋める
        header.lines = [ln.replace("%IVNEXT", iv_next) for ln in header.lines]
        for v in phi_vars:
            nxt = self.env[v][0]
            header.lines = [ln.replace(f"%NEXT_{v}", nxt) for ln in header.lines]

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
            self.env[v] = (phi_ssa[v], saved_env[v][1])
        self.env[var] = (iv, "i32")
        # ループ内で初めて定義された変数は外に持ち出さない
        for v in list(self.env):
            if v not in saved_env and v != var:
                del self.env[v]
        self.cur = exit_b

    # ----- 関数全体 -----
    def generate(self):
        params, ret, body = self.fn.args
        name, anns = self.fn.value
        # alias scope対象: ptr引数 + 静的バッファ行（prev/cur等の代入先は後で判明するため
        # ここでは引数名と、本文中のbuf行代入先を集める）
        self.scope_names = [p for p, t in params if t.kind == "ptr"]
        for s in body:
            if s.op == "assign" and s.args[0].op == "load":
                self.scope_names.append(s.value)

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
                self.env[pname] = (f"%{pname}", "ptr_i8")
            else:
                param_strs.append(
                    f"i32 noundef range(i32 {pty.lo}, {pty.hi + 1}) %{pname}")
                self.env[pname] = (f"%{pname}", "i32")
                self.ranges[pname] = (pty.lo, pty.hi)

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
        ret_attr = f"noundef range(i32 {ret.lo}, {ret.hi + 1})"

        out = []
        out.append('target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-'
                   'i64:64-i128:128-f80:128-n8:16:32:64-S128"')
        out.append('target triple = "x86_64-pc-linux-gnu"')
        out.append("")
        out.extend(self.globals)
        out.append("")
        out.append("declare void @llvm.assume(i1 noundef)")
        out.append("declare i32 @llvm.smin.i32(i32, i32)")
        out.append("")
        out.append(f"define dso_local {ret_attr} i32 @{name}({', '.join(param_strs)}) "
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
    src_path = sys.argv[1] if len(sys.argv) > 1 else "lev.fc"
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
