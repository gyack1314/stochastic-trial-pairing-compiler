""".rand 模型的词法与语法分析。

语句可以用分号或换行结束，块用花括号。行注释以 # 开头。
标识符按上下文识别关键字，因此变量也可以叫 step、trial 等。
"""
from .errors import CompileError
from .model import (
    Assign,
    BinOp,
    Call,
    Emit,
    ExtendDecl,
    If,
    Let,
    Model,
    Num,
    ProcDecl,
    Repeat,
    RunProc,
    SampleExpr,
    SampleStmt,
    SourceDecl,
    StopIf,
    TrialDecl,
    Var,
)

KEYWORDS = {
    "shared", "independent", "key", "name", "proc", "allows",
    "trial", "let", "if", "else", "repeat", "as", "stop",
    "emit", "run", "sample", "extend", "optional", "at", "start",
    "until",
}

OPS = {"(": "(", ")": ")", "{": "{", "}": "}", ",": ",", ":": ":",
       "=": "=", ";": ";", "+": "+", "-": "-", "*": "*", "/": "/",
       ">": ">", "<": "<", ">=": ">=", "<=": "<=", "==": "==",
       "!=": "!="}


def tokenize(text):
    tokens = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in " \t\r":
            i += 1
        elif ch == "\n":
            tokens.append(("NL", "\n"))
            i += 1
        elif ch == "#":
            while i < n and text[i] != "\n":
                i += 1
        elif ch == '"':
            j = i + 1
            buf = []
            while j < n and text[j] != '"':
                buf.append(text[j])
                j += 1
            if j >= n:
                raise CompileError("字符串缺少右引号")
            tokens.append(("STRING", "".join(buf)))
            i = j + 1
        elif ch.isdigit():
            j = i
            while j < n and text[j].isdigit():
                j += 1
            tokens.append(("NUM", int(text[i:j])))
            i = j
        elif ch.isalpha() or ch == "_":
            j = i
            while j < n and (text[j].isalnum() or text[j] == "_"):
                j += 1
            word = text[i:j]
            tokens.append((word if word in KEYWORDS else "IDENT", word))
            i = j
        elif text[i:i + 2] in (">=", "<=", "==", "!="):
            tokens.append((OPS[text[i:i + 2]], text[i:i + 2]))
            i += 2
        elif ch in OPS:
            tokens.append((OPS[ch], ch))
            i += 1
        else:
            raise CompileError(f"无法识别的字符：{ch!r}")
    tokens.append(("EOF", ""))
    return tokens


class Parser:
    def __init__(self, text):
        self.tokens = tokenize(text)
        self.pos = 0

    # ------------------------------------------------------------ 基础
    def peek(self):
        return self.tokens[self.pos]

    def next(self):
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def at(self, kind):
        return self.peek()[0] == kind

    def eat(self, kind):
        if not self.at(kind):
            raise CompileError(f"期望 {kind}，实际为 {self.peek()[1]!r}")
        return self.next()

    def skip_terminators(self):
        while self.at("NL") or self.at(";"):
            self.next()

    def end_of_stmt(self):
        if self.at("NL") or self.at(";") or self.at("}") or self.at("EOF"):
            return
        raise CompileError(f"语句未结束，多余记号：{self.peek()[1]!r}")

    def _eat_name(self):
        """接受普通标识符，也接受 trial/group/step/name 这类上下文中的名字。"""
        kind, val = self.next()
        if kind == "IDENT" or val in {"trial", "group", "step", "name"}:
            return val
        raise CompileError(f"期望名称，实际为 {val!r}")
    # ------------------------------------------------------------ 表达式
    def parse_expr(self):
        return self.parse_comparison()

    def parse_comparison(self):
        left = self.parse_add()
        if self.peek()[0] in (">", "<", ">=", "<=", "==", "!="):
            op = self.next()[1]
            right = self.parse_add()
            return BinOp(op, left, right)
        return left

    def parse_add(self):
        node = self.parse_mul()
        while self.peek()[0] in ("+", "-"):
            op = self.next()[1]
            node = BinOp(op, node, self.parse_mul())
        return node

    def parse_mul(self):
        node = self.parse_atom()
        while self.peek()[0] in ("*", "/"):
            op = self.next()[1]
            node = BinOp(op, node, self.parse_atom())
        return node

    def parse_atom(self):
        kind, val = self.peek()
        if kind == "NUM":
            self.next()
            return Num(val)
        if kind == "(":
            self.next()
            node = self.parse_expr()
            self.eat(")")
            return node
        if kind == "sample":
            return self.parse_sample_expr()
        if kind == "IDENT":
            self.next()
            if self.at("("):
                self.next()
                args = []
                if not self.at(")"):
                    args.append(self.parse_expr())
                    while self.at(","):
                        self.next()
                        args.append(self.parse_expr())
                self.eat(")")
                return Call(val, tuple(args))
            return Var(val)
        raise CompileError(f"无法解析的表达式记号：{val!r}")

    def parse_sample_expr(self):
        self.eat("sample")
        kind, source = self.next()
        if kind != "IDENT":
            raise CompileError("sample 后必须是来源名称")
        label = None
        if self.at("as"):
            self.next()
            label = self.eat("IDENT")[1]
        return SampleExpr(source, label)

    # ------------------------------------------------------------ 语句
    def parse_block(self):
        self.eat("{")
        stmts = []
        self.skip_terminators()
        while not self.at("}") and not self.at("EOF"):
            stmts.append(self.parse_stmt())
            self.skip_terminators()
        self.eat("}")
        return tuple(stmts)

    def parse_stmt(self):
        kind = self.peek()[0]
        if kind == "let":
            self.next()
            name = self.eat("IDENT")[1]
            self.eat("=")
            if self.at("sample"):
                expr = self.parse_sample_expr()
            else:
                expr = self.parse_expr()
            self.end_of_stmt()
            return Let(name, expr)
        if kind == "IDENT" and self.tokens[self.pos + 1][0] == "=":
            name = self.next()[1]
            self.next()  # =
            expr = self.parse_expr()
            self.end_of_stmt()
            return Assign(name, expr)
        if kind == "sample":
            sample = self.parse_sample_expr()
            self.end_of_stmt()
            return SampleStmt(sample)
        if kind == "emit":
            self.next()
            name = self.eat("IDENT")[1]
            self.eat("(")
            args = []
            if not self.at(")"):
                args.append(self.parse_expr())
                while self.at(","):
                    self.next()
                    args.append(self.parse_expr())
            self.eat(")")
            self.end_of_stmt()
            return Emit(name, tuple(args))
        if kind == "stop":
            self.next()
            self.eat("if")
            cond = self.parse_expr()
            self.end_of_stmt()
            return StopIf(cond)
        if kind == "if":
            return self.parse_if()
        if kind == "repeat":
            return self.parse_repeat()
        if kind == "run":
            self.next()
            name = self.eat("IDENT")[1]
            self.end_of_stmt()
            return RunProc(name)
        raise CompileError(f"无法解析的语句：{self.peek()[1]!r}")

    def parse_if(self):
        self.eat("if")
        cond = self.parse_expr()
        body = self.parse_block()
        otherwise = ()
        self.skip_terminators()
        if self.at("else"):
            self.next()
            self.skip_terminators()
            if self.at("if"):
                otherwise = (self.parse_if(),)
            else:
                otherwise = self.parse_block()
        return If(cond, body, otherwise)

    def parse_repeat(self):
        self.eat("repeat")
        bound = self.parse_expr()
        self.eat("as")
        var = self.eat("IDENT")[1]
        body = self.parse_block()
        return Repeat(bound, var, body)

    # ------------------------------------------------------------ 顶层
    def parse_model(self):
        model = Model(raw_text="")
        self.skip_terminators()
        while not self.at("EOF"):
            kind = self.peek()[0]
            if kind in ("shared", "independent"):
                self.parse_source(model)
            elif kind == "proc":
                self.parse_proc(model)
            elif kind == "trial":
                self.parse_trial(model)
            elif kind == "extend":
                self.parse_extend(model)
            else:
                raise CompileError(f"无法识别的顶层声明：{self.peek()[1]!r}")
            self.skip_terminators()
        return model

    def parse_source(self, model):
        kind = self.next()[1]
        name = self.eat("IDENT")[1]
        self.eat(":")
        dist_name = self.eat("IDENT")[1]
        self.eat("(")
        params = []
        if not self.at(")"):
            params.append(self.parse_expr())
            while self.at(","):
                self.next()
                params.append(self.parse_expr())
        self.eat(")")
        self.eat("key")
        keys = [self._eat_name()]
        while self.at(",") and self.tokens[self.pos + 1][0] != "name":
            self.next()
            keys.append(self._eat_name())
        share_name = None
        if self.at(",") and self.tokens[self.pos + 1][0] == "name":
            self.next()  # 跳过 name 前的逗号
        if self.at("name"):
            self.next()
            share_name = self.eat("STRING")[1]
        self.end_of_stmt()
        decl = SourceDecl(kind, name, Call(dist_name, tuple(params)),
                          tuple(keys), share_name)
        if name in model.sources:
            raise CompileError(f"来源重复声明：{name}")
        model.sources[name] = decl

    def parse_proc(self, model):
        self.eat("proc")
        name = self.eat("IDENT")[1]
        self.eat("allows")
        allowed = [self.eat("IDENT")[1]]
        while self.at(","):
            self.next()
            allowed.append(self.eat("IDENT")[1])
        body = self.parse_block()
        if name in model.procs:
            raise CompileError(f"过程重复声明：{name}")
        model.procs[name] = ProcDecl(name, frozenset(allowed), body)

    def parse_trial(self, model):
        self.eat("trial")
        name = self.eat("IDENT")[1]
        body = self.parse_block()
        if name in model.trials:
            raise CompileError(f"试次组重复声明：{name}")
        model.trials[name] = TrialDecl(name, body)

    def parse_extend(self, model):
        self.eat("extend")
        arm = self.eat("IDENT")[1]
        self.eat("{")
        self.skip_terminators()
        optional = []
        inspect_until = None
        while not self.at("}"):
            if self.at("optional"):
                self.next()
                optional.append(self.eat("IDENT")[1])
                self.eat("at")
                self.eat("start")
                self.end_of_stmt()
            elif self.at("IDENT") and self.peek()[1] == "inspect":
                self.next()
                self.eat("until")
                # 可选的 step 关键字
                if self.peek() == ("IDENT", "step") or self.peek()[0] == "step":
                    self.next()
                bound = self.eat("NUM")[1]
                inspect_until = bound
                self.end_of_stmt()
            else:
                raise CompileError("extend 块只支持 optional ... at start 与 inspect until")
            self.skip_terminators()
        self.eat("}")
        model.extends = model.extends + (
            ExtendDecl(arm, tuple(optional), inspect_until),)


def parse_model(text):
    """把 .rand 文本解析为 Model。"""
    model = Parser(text).parse_model()
    model.raw_text = text
    return model
