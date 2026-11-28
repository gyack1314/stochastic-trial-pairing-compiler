"""解释执行器。

执行器严格按静态结构路径定位抽样站点：
* 未选中的 if 分支根本不进入，因此不会消耗任何样本；
* stop 条件成立时立即离开当前循环，后续迭代的抽样站点不存在；
* 共享来源的身份不含组名，两个试次组同结构站点取到同一份样本；
* 一个样本被多个表达式复用只是变量读取，不产生新抽样。
"""
from dataclasses import dataclass, field
from typing import Optional

from .compiler import CompiledModel
from .errors import RunError
from .model import (
    Assign,
    BinOp,
    Call,
    Emit,
    If,
    Let,
    Num,
    Repeat,
    RunProc,
    SampleExpr,
    SampleStmt,
    StopIf,
    Var,
)


class _Stop(Exception):
    """stop if 触发，跳出最近一层当前过程的循环。"""


@dataclass
class SampleRecord:
    identity: str
    source: str
    kind: str
    value: int
    trial: int
    group: Optional[str]
    step: Optional[int]
    path: list
    share_namespace: Optional[str]
    occurrence: int
    reference: bool


@dataclass
class Emission:
    name: str
    value: int
    args: list
    step: Optional[int]


@dataclass
class ArmRun:
    group: str
    stopped: bool
    stop_step: Optional[int]
    stop_reason: Optional[str]
    completed_steps: int
    samples: list = field(default_factory=list)
    emissions: list = field(default_factory=list)
    trace: list = field(default_factory=list)


@dataclass
class TrialRun:
    trial: int
    arms: dict = field(default_factory=dict)
    batch_index: int = 0
    reference: bool = False
    reference_unused: dict = field(default_factory=dict)


@dataclass
class RunReport:
    seed: str
    model_id: str
    mode: str                       # seed / reference
    trials: list
    batches: list
    identity_origin: dict           # 身份 -> 共享声明（来源/命名空间/分布）

    def find_identity(self, identity):
        for trial in self.trials:
            for arm in trial.arms.values():
                for rec in arm.samples:
                    if rec.identity == identity:
                        return trial.trial, arm.group, rec
        return None


class _Interpreter:
    def __init__(self, compiled: CompiledModel, sampler, trial: int,
                 group: str, reference: bool):
        self.compiled = compiled
        self.sampler = sampler
        self.trial = trial
        self.group = group
        self.reference = reference
        self.path: list[str] = []
        self.vars: dict[str, int] = {}
        self.arm = ArmRun(group=group, stopped=False, stop_step=None,
                          stop_reason=None, completed_steps=0)
        self._last_value = None
        self._path_visits: dict = {}
        self._scope_values: list = []

    # ------------------------------------------------------------ 表达式
    def eval(self, expr):
        if isinstance(expr, Num):
            return expr.value
        if isinstance(expr, Var):
            if expr.name not in self.vars:
                raise RunError(f"未定义的变量：{expr.name}")
            return self.vars[expr.name]
        if isinstance(expr, BinOp):
            left = self.eval(expr.left)
            right = self.eval(expr.right)
            return self._binop(expr.op, left, right)
        if isinstance(expr, Call):
            if expr.name == "risk":
                return self._risk([self.eval(a) for a in expr.args])
            raise RunError(f"未支持的函数：{expr.name}")
        if isinstance(expr, SampleExpr):
            raise RunError("内部错误：sample 表达式应在语句层处理")
        raise RunError(f"无法求值的表达式：{expr!r}")

    @staticmethod
    def _binop(op, left, right):
        if op == "+":
            return left + right
        if op == "-":
            return left - right
        if op == "*":
            return left * right
        if op == "/":
            return left // right
        if op == ">":
            return int(left > right)
        if op == "<":
            return int(left < right)
        if op == ">=":
            return int(left >= right)
        if op == "<=":
            return int(left <= right)
        if op == "==":
            return int(left == right)
        if op == "!=":
            return int(left != right)
        raise RunError(f"未支持的运算符：{op}")

    @staticmethod
    def _risk(args):
        # 演练模型的风险量：初值与磨损之和（纯计算，可安全推迟到采样后）
        return sum(args)

    # ------------------------------------------------------------ 语句
    def run_block(self, stmts):
        for stmt in stmts:
            self.run_stmt(stmt)

    def run_stmt(self, stmt):
        if isinstance(stmt, (Let, Assign, SampleStmt)):
            sample = stmt.sample if isinstance(stmt, SampleStmt) else (
                stmt.expr if isinstance(stmt.expr, SampleExpr) else None)
            if sample is not None:
                candidates = self.compiled.site_at_path(self.path, sample.source)
                site = self._select_site(candidates, sample.source)
                step = self.vars.get(site.loop["var"]) if site.loop else (
                    0 if site.optional else None)
                self._draw(site, step, sample.label)
                if isinstance(stmt, Let):
                    self.vars[stmt.name] = self._last_value
            else:
                self.vars[stmt.name] = self.eval(stmt.expr)
        elif isinstance(stmt, Emit):
            value = self.eval(Call(stmt.name, stmt.args))
            step = self.vars.get("step")
            emission = Emission(stmt.name, value,
                                [self.eval(a) for a in stmt.args], step)
            self.arm.emissions.append(emission)
            self.arm.trace.append({"event": "emit", "name": stmt.name,
                                   "value": value, "step": step})
        elif isinstance(stmt, StopIf):
            if self.eval(stmt.cond):
                self.arm.stopped = True
                self.arm.stop_step = self.vars.get("step")
                self.arm.stop_reason = _expr_text(stmt.cond)
                self.arm.trace.append(
                    {"event": "stop", "step": self.arm.stop_step,
                     "reason": self.arm.stop_reason})
                raise _Stop()
            self.arm.trace.append(
                {"event": "stop_check", "step": self.vars.get("step"),
                 "reason": _expr_text(stmt.cond), "fired": False})
        elif isinstance(stmt, If):
            chosen = bool(self.eval(stmt.cond))
            self.arm.trace.append(
                {"event": "branch", "condition": _expr_text(stmt.cond),
                 "taken": "then" if chosen else "else"})
            if chosen:
                self.path.append("if:then")
                self.run_block(stmt.body)
                self.path.pop()
            elif stmt.otherwise:
                self.path.append("if:else")
                self.run_block(stmt.otherwise)
                self.path.pop()
            # 未选分支不执行：不消耗任何样本
        elif isinstance(stmt, Repeat):
            # 编译期可能已被 extend 的 inspect until 覆盖上界
            bound = self._repeat_bound(stmt)
            self.path.append(f"repeat:{stmt.var}")
            for i in range(bound):
                self.vars[stmt.var] = i
                self._scope_values.append(i)
                try:
                    self.run_block(stmt.body)
                except _Stop:
                    self._scope_values.pop()
                    self.path.pop()
                    self.arm.completed_steps = i
                    return
                self._scope_values.pop()
            self.arm.completed_steps = bound
            self.path.pop()
        elif isinstance(stmt, RunProc):
            proc = self.compiled.procs[stmt.proc]
            self.path.append(f"call:{stmt.proc}")
            self._scope_values.append(len([p for p in self.path if p.startswith("call:")]))
            saved = dict(self.vars)
            try:
                # optional at start 注入站点
                for src in self.compiled.injected.get(self.group, []):
                    self._draw_optional(src)
                self.run_block(proc.body)
            except _Stop:
                self.vars = saved
                self._scope_values.pop()
                self.path.pop()
                return
            self.vars = saved
            self._scope_values.pop()
            self.path.pop()
        else:
            raise RunError(f"执行器不支持的语句：{type(stmt).__name__}")

    def _repeat_bound(self, stmt):
        """返回循环上界：优先编译期覆盖（inspect until），否则求值字面量。"""
        proc_name = next((p.split(":", 1)[1] for p in reversed(self.path)
                          if p.startswith("call:")), None)
        override = self.compiled.bound_overrides.get((self.group, proc_name))
        if override is not None:
            return override
        return self.eval(stmt.bound)

    def _select_site(self, candidates, source):
        """同结构路径下存在多个站点（同一来源连续抽多次）时，按运行时在
        当前（循环迭代，过程调用）作用域内的访问次序选择；进入下一轮迭代
        或下一次过程调用时计数归零，因此同位置站点在每轮都从 occ=0 开始。
        """
        if len(candidates) == 1:
            return candidates[0]
        scope = self._site_scope()
        key = (source, tuple(self.path), scope)
        idx = self._path_visits.get(key, 0)
        self._path_visits[key] = idx + 1
        if idx >= len(candidates):
            raise RunError(
                f"路径 {'/'.join(self.path)} 的 {source} 抽样次数超过静态站点数")
        return candidates[idx]

    def _site_scope(self):
        """当前抽样所在的循环迭代/过程调用作用域，用于区分不同迭代的重入。"""
        return tuple(self._scope_values)

    def _draw_optional(self, source):
        # 找到注入站点：路径以 call:<proc>/optional:start/sample:<src>/src#/0 结尾
        for site in self.compiled.sites:
            if (site.source == source and site.group == self.group
                    and site.optional and self._site_matches(site)):
                extra = list(site.path[len(self.path):-2])
                self.path.extend(extra)
                try:
                    self._draw(site, 0, f"optional_{source}")
                finally:
                    del self.path[len(self.path) - len(extra):]
                return
        raise RunError(f"找不到 {self.group} 的 optional 注入站点：{source}")

    def _site_matches(self, site):
        actual = list(site.path[:-2])
        return tuple(actual[:len(self.path)]) == tuple(self.path)

    def _draw(self, site, step, label):
        # 校验运行时结构路径与编译器登记一致
        if tuple(site.path[:-2]) != tuple(self.path):
            raise RunError(
                f"运行路径 {'/'.join(self.path)} 与站点结构路径 "
                f"{'/'.join(site.path[:-2])} 不一致")
        decl = self.compiled.sources[site.source]
        if site.kind == "shared":
            identity = self.compiled.shared_identity(site, self.trial)
        else:
            identity = self.compiled.independent_identity(
                site, self.trial, self.group, step if step is not None else 0)
        values = [arg.value for arg in decl.distribution.args]
        value = self.sampler.draw(identity, decl.distribution, values)
        self._last_value = value
        rec = SampleRecord(
            identity=identity, source=site.source, kind=site.kind,
            value=value, trial=self.trial, group=site.group, step=step,
            path=list(site.path), share_namespace=site.share_name,
            occurrence=site.occurrence, reference=self.reference)
        self.arm.samples.append(rec)
        self.arm.trace.append({
            "event": "sample", "source": site.source, "value": value,
            "step": step, "identity": identity,
            "conditional": site.conditional,
            "condition": site.condition_text,
            "stop_guards": list(site.stop_guards),
            "label": label,
        })


def _expr_text(expr) -> str:
    if isinstance(expr, Num):
        return str(expr.value)
    if isinstance(expr, Var):
        return expr.name
    if isinstance(expr, BinOp):
        return f"({_expr_text(expr.left)} {expr.op} {_expr_text(expr.right)})"
    if isinstance(expr, Call):
        return f"{expr.name}({', '.join(_expr_text(a) for a in expr.args)})"
    if isinstance(expr, SampleExpr):
        return f"sample {expr.source}"
    return str(expr)


# ---------------------------------------------------------------- 批量执行
def execute(compiled: CompiledModel, trials, sampler_factory, *,
            batch_size=1, reference_config=None) -> RunReport:
    """执行一批试次。

    sampler_factory(trial) -> 采样器；reference_config 非空时进入固定记录
    模式。每个试次内按声明顺序运行各试次组，批大小只影响分组与汇报，
    不影响任何抽样身份与取值。
    """
    if batch_size < 1:
        raise RunError("batch 必须 >= 1")
    trial_runs = []
    batches = []
    ordered_groups = list(compiled.trials.keys())
    mode = "reference" if reference_config else "seed"
    for idx, trial in enumerate(trials):
        batch_index = idx // batch_size
        trial_run = TrialRun(trial=trial, batch_index=batch_index,
                             reference=bool(reference_config))
        sampler = sampler_factory(trial)
        for group in ordered_groups:
            interp = _Interpreter(compiled, sampler, trial, group,
                                  bool(reference_config))
            if hasattr(sampler, "bind_group"):
                sampler.bind_group(group)
            interp.path = [f"arm:{group}"]
            arm_node = compiled.trials[group]
            interp.run_block(arm_node.body)
            trial_run.arms[group] = interp.arm
        if reference_config is not None:
            unused = sampler.unused()
            # 提前退出导致部分固定记录未消耗是合法语义：登记到报告而非报错
            stopped_any = any(arm.stopped for arm in trial_run.arms.values())
            if unused and not stopped_any:
                raise RunError(
                    f"reference 记录在试次 {trial} 有未消耗样本且无提前退出：{unused}")
            trial_run.reference_unused = unused
        trial_runs.append(trial_run)
        batches.append({"trial": trial, "batch_index": batch_index})
    identity_origin = _identity_origin(compiled)
    seed = reference_config.get("seed", "<reference>") if reference_config \
        else _sampler_seed(sampler_factory)
    return RunReport(seed=seed, model_id=compiled.model_id, mode=mode,
                     trials=trial_runs, batches=batches,
                     identity_origin=identity_origin)


def _sampler_seed(factory):
    probe = factory(0)
    return getattr(probe, "seed", "<unknown>")


def _identity_origin(compiled: CompiledModel):
    """每个身份前缀对应的共享/独立声明，供工作台查询。"""
    origin = {}
    for name, decl in compiled.sources.items():
        if decl.kind == "shared":
            origin[f"shared/{decl.share_name}"] = {
                "source": name, "kind": "shared",
                "share_namespace": decl.share_name,
                "distribution": decl.distribution.name
                                 + "(" + ",".join(str(a.value) for a in decl.distribution.args) + ")",
                "keys": list(decl.keys),
                "declaration_text": f"shared {name} ... name \"{decl.share_name}\"",
            }
        else:
            origin[f"indep/{name}"] = {
                "source": name, "kind": "independent",
                "share_namespace": None,
                "distribution": decl.distribution.name
                                 + "(" + ",".join(str(a.value) for a in decl.distribution.args) + ")",
                "keys": list(decl.keys),
                "declaration_text": f"independent {name} ...",
            }
    return origin
