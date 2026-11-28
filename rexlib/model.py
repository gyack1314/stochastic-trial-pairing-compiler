"""语法树节点定义。

刻意不保存源码行号：抽样身份必须由声明与结构性路径决定，行号变化
（增删一行）不能影响试次之间的可比性。
"""
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------- 表达式
@dataclass(frozen=True)
class Expr:
    pass


@dataclass(frozen=True)
class Num(Expr):
    value: int


@dataclass(frozen=True)
class Var(Expr):
    name: str


@dataclass(frozen=True)
class BinOp(Expr):
    op: str
    left: Expr
    right: Expr


@dataclass(frozen=True)
class Call(Expr):
    name: str
    args: tuple[Expr, ...]


@dataclass(frozen=True)
class SampleExpr(Expr):
    """sample 来源 [as 标签]。"""
    source: str
    label: Optional[str] = None


# ---------------------------------------------------------------- 语句
@dataclass(frozen=True)
class Stmt:
    pass


@dataclass(frozen=True)
class SampleStmt(Stmt):
    """单独出现的 sample 语句（不带 let）。"""
    sample: SampleExpr


@dataclass(frozen=True)
class Let(Stmt):
    name: str
    expr: Expr


@dataclass(frozen=True)
class Assign(Stmt):
    name: str
    expr: Expr


@dataclass(frozen=True)
class Emit(Stmt):
    name: str
    args: tuple[Expr, ...]


@dataclass(frozen=True)
class StopIf(Stmt):
    cond: Expr


@dataclass(frozen=True)
class If(Stmt):
    cond: Expr
    body: tuple[Stmt, ...]
    otherwise: tuple[Stmt, ...] = ()


@dataclass(frozen=True)
class Repeat(Stmt):
    bound: Expr
    var: str
    body: tuple[Stmt, ...]


@dataclass(frozen=True)
class RunProc(Stmt):
    proc: str


# ---------------------------------------------------------------- 顶层声明
@dataclass
class SourceDecl:
    kind: str  # "shared" | "independent"
    name: str
    distribution: Call
    keys: tuple[str, ...]
    share_name: Optional[str] = None


@dataclass
class ProcDecl:
    name: str
    allowed_sources: frozenset[str]
    body: tuple[Stmt, ...]


@dataclass
class TrialDecl:
    name: str
    body: tuple[Stmt, ...]


@dataclass
class ExtendDecl:
    arm: str
    optional_sources: tuple[str, ...]
    inspect_until: Optional[int] = None


@dataclass
class Model:
    sources: dict[str, SourceDecl] = field(default_factory=dict)
    procs: dict[str, ProcDecl] = field(default_factory=dict)
    trials: dict[str, TrialDecl] = field(default_factory=dict)
    extends: tuple[ExtendDecl, ...] = ()
    raw_text: str = ""
