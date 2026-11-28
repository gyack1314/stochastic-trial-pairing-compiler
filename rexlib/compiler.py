"""模型编译器：静态检查、抽样身份与存在性解释。

身份设计要点
------------
每个抽样点拿到一个与具体执行无关的*结构性路径*（块/循环/分支/过程段，
配合来源内的出现序号）。身份里不出现源码行号，因此增删代码行不会让
旧试次"看起来"仍可比较。

* 共享来源：身份与试次组（group）无关，两个试次组在同一声明命名空间下
  的同名抽样在结构上是同一个抽样，必须解析到同一份样本。
* 独立来源：身份带组名，同名抽样各自独立。
* 同一来源连续抽两次由"来源内出现序号"区分；一个样本被多个表达式复用
  不产生新抽样（只有 sample 节点才登记站点）。
"""
import hashlib
from dataclasses import dataclass, field
from typing import Optional

from .errors import CompileError
from .model import (
    Call,
    ExtendDecl,
    If,
    Let,
    Model,
    Repeat,
    RunProc,
    SampleExpr,
    SampleStmt,
    SourceDecl,
    StopIf,
)


def canon_dist(call: Call) -> str:
    """分布的规范文本，用于判断两个声明是否要求同一分布。"""
    parts = [call.name]
    for arg in call.args:
        parts.append(_expr_text(arg))
    return " ".join(parts)


def _expr_text(expr) -> str:
    from .model import BinOp, Num, Var
    if isinstance(expr, Num):
        return str(expr.value)
    if isinstance(expr, Var):
        return expr.name
    if isinstance(expr, BinOp):
        return f"({_expr_text(expr.left)}{expr.op}{_expr_text(expr.right)})"
    if isinstance(expr, Call):
        return canon_dist(expr)
    if isinstance(expr, SampleExpr):
        return f"sample {expr.source}"
    raise CompileError(f"不支持的常量表达式：{expr!r}")


@dataclass
class Site:
    """一个静态抽样站点。"""
    source: str
    kind: str                       # shared / independent
    path: tuple[str, ...]           # 结构性路径段
    occurrence: int                 # 来源内出现序号（按结构顺序）
    keys: tuple[str, ...]           # 来源声明的键
    distribution: str               # 规范分布
    share_name: Optional[str]
    group: Optional[str]            # 所在试次组；共享来源为 None
    in_proc: Optional[str]
    conditional: bool               # 是否位于未选分支不抽样的条件块内
    condition_text: Optional[str]
    loop: Optional[dict]            # 所在循环的静态说明
    bound_value: Optional[int]      # 可静态确定的循环上界
    stop_guards: tuple[str, ...]    # 作用于该站点的停止条件文本
    optional: bool = False          # 修订注入的 optional at start 站点


@dataclass
class CompiledModel:
    model_id: str
    sources: dict[str, SourceDecl]
    share_namespaces: dict[str, list[str]]   # 共享命名空间 -> 来源名
    sites: list[Site]
    procs: dict
    trials: dict
    extends: tuple[ExtendDecl, ...]
    text_hashes: dict[str, str]              # 来源名 -> 声明文本哈希
    bound_overrides: dict[tuple[str, str], int]
    injected: dict[str, list[str]]           # arm -> 注入的 optional 来源
    raw_text: str = ""

    # ------------------------------------------------------------ 查询
    def site_at_path(self, path, source):
        """返回运行时结构路径下来源 source 的全部站点（同路径可能有多次抽样）。"""
        target = tuple(path)
        candidates = [site for site in self.sites
                      if site.source == source
                      and tuple(site.path[:-2]) == target]
        if not candidates:
            raise KeyError(f"路径 {list(path)} 下没有来源 {source} 的站点")
        return candidates

    def shared_identity(self, site: Site, trial: int) -> str:
        """共享抽样的运行身份：不含组名。"""
        return (f"shared/{site.share_name}/trial={trial}/"
                f"{site.source}#occ={site.occurrence}")

    def independent_identity(self, site: Site, trial: int,
                             group: str, step: int) -> str:
        return (f"indep/{site.source}/group={group}/trial={trial}/"
                f"step={step}/{site.source}#occ={site.occurrence}")

    def explain_existence(self) -> list[dict]:
        """逐站点解释循环中哪些抽样在停止前实际可能存在。"""
        out = []
        for site in self.sites:
            entry = {
                "source": site.source,
                "kind": site.kind,
                "path": list(site.path),
                "group": site.group,
                "in_proc": site.in_proc,
                "conditional": site.conditional,
                "condition": site.condition_text,
                "optional": site.optional,
                "loop": site.loop,
                "stop_guards": list(site.stop_guards),
                "existence": self._existence_text(site),
            }
            out.append(entry)
        return out

    @staticmethod
    def _existence_text(site: Site) -> str:
        where = "过程外" if not site.in_proc else f"过程 {site.in_proc} 内"
        if site.optional:
            text = (f"{where}开始处的一次 {site.source} 抽样"
                    f"（修订 optional at start，step 作用域固定为 0）")
        elif site.loop:
            bound = site.bound_value
            text = (f"{where}循环 {site.loop['var']}=0..{bound - 1} 的每次迭代"
                    f"各有一次 {site.source} 抽样（静态上界 {bound}）")
            if site.stop_guards:
                text += "；停止条件 " + " 且 ".join(site.stop_guards) + " 成立后后续迭代不再存在"
        else:
            text = f"{where}的一次 {site.source} 抽样"
        if site.conditional:
            text += f"；仅当条件 {site.condition_text} 成立的分支被选中时才实际消耗样本"
        else:
            text += "；该站点不在条件分支内，只要执行到达即消耗样本"
        return text


# ---------------------------------------------------------------- 编译
def compile_model(model: Model) -> CompiledModel:
    return _Compiler(model).compile()


def compile_revision(base: Model, revision: Model) -> CompiledModel:
    """把修订声明叠加到基线模型上编译。"""
    import dataclasses
    merged = Model(
        sources=dict(base.sources),
        procs={name: dataclasses.replace(decl)
               for name, decl in base.procs.items()},
        trials=dict(base.trials),
        extends=base.extends + revision.extends,
    )
    # optional 来源进入对应过程的随机白名单（在遍历 extends 前生效）
    optional_by_arm = {}
    for ext in revision.extends:
        optional_by_arm.setdefault(ext.arm, set()).update(ext.optional_sources)
    for ext in revision.extends:
        for arm in (ext.arm,):
            for src in optional_by_arm.get(arm, ()):  # 由 _apply_extends 校验来源
                proc = merged.procs.get("inspect")
                if proc is not None and src not in proc.allowed_sources:
                    merged.procs["inspect"] = dataclasses.replace(
                        proc,
                        allowed_sources=proc.allowed_sources | frozenset({src}))
    for name, decl in revision.sources.items():
        if name in merged.sources:
            base_decl = merged.sources[name]
            if (_source_text(decl) == _source_text(base_decl)):
                # 修订文件中重复的基线声明：允许且忽略，不产生新来源
                continue
            raise CompileError(
                f"修订中的来源 {name} 与基线重名且声明不一致；"
                f"新增独立观测请使用新名称")
        merged.sources[name] = decl
    return _Compiler(merged, revision_sources=set(revision.sources)).compile()


class _Compiler:
    def __init__(self, model: Model, revision_sources: Optional[set] = None):
        self.model = model
        self.revision_sources = revision_sources or set()
        self.sites: list[Site] = []
        self._shared_occ: dict[tuple[str, tuple], int] = {}
        # (组, 来源, 结构路径) -> 该路径上已登记的站点数
        self._indep_path_count: dict[tuple[str, str, tuple], int] = {}
        self.bound_overrides: dict[tuple[str, str], int] = {}
        self.injected: dict[str, list[str]] = {}

    # ------------------------------------------------------------ 入口
    def compile(self) -> CompiledModel:
        self._check_distributions()
        self._check_share_conflicts()
        self._apply_extends()
        for arm_name, arm in self.model.trials.items():
            self._walk_block(arm.body, (f"arm:{arm_name}",), arm_name,
                             None, (), False, None, None)
        text_hashes = {
            name: hashlib.sha256(
                _source_text(decl).encode("utf-8")).hexdigest()
            for name, decl in self.model.sources.items()
        }
        model_id = hashlib.sha256(
            "\n".join(f"{h}:{n}" for n, h in sorted(text_hashes.items())
                      ).encode("utf-8")).hexdigest()[:16]
        namespaces: dict[str, list[str]] = {}
        for name, decl in self.model.sources.items():
            if decl.kind == "shared":
                namespaces.setdefault(decl.share_name, []).append(name)
        return CompiledModel(
            model_id=model_id,
            sources=self.model.sources,
            share_namespaces=namespaces,
            sites=self.sites,
            procs=self.model.procs,
            trials=self.model.trials,
            extends=self.model.extends,
            text_hashes=text_hashes,
            bound_overrides=self.bound_overrides,
            injected=self.injected,
            raw_text=self.model.raw_text,
        )

    # ------------------------------------------------------------ 静态检查
    def _check_distributions(self):
        for name, decl in self.model.sources.items():
            if decl.distribution.name != "uniform":
                raise CompileError(f"来源 {name} 使用了未支持的分布：{decl.distribution.name}")
            if not decl.distribution.args:
                raise CompileError(f"来源 {name} 的 uniform 至少需要一个取值")
            for arg in decl.distribution.args:
                from .model import Num
                if not isinstance(arg, Num):
                    raise CompileError(f"来源 {name} 的分布取值必须是有限离散常量")
            if "trial" not in decl.keys:
                raise CompileError(f"来源 {name} 的 key 必须包含 trial")
            if decl.kind == "shared":
                extra = set(decl.keys) - {"trial", "name"}
                if extra:
                    raise CompileError(
                        f"共享来源 {name} 的键只能含 trial/name，发现：{sorted(extra)}")
                if not decl.share_name:
                    raise CompileError(f"共享来源 {name} 必须用 name 指明共享命名空间")
            else:
                extra = set(decl.keys) - {"group", "trial", "step"}
                if extra:
                    raise CompileError(
                        f"独立来源 {name} 的键只能含 group/trial/step，发现：{sorted(extra)}")

    def _check_share_conflicts(self):
        """同一共享命名空间在两个作用域要求不同分布即编译失败。"""
        seen: dict[str, tuple[str, str]] = {}
        for name, decl in self.model.sources.items():
            if decl.kind != "shared":
                continue
            dist = canon_dist(decl.distribution)
            if decl.share_name in seen:
                prev_name, prev_dist = seen[decl.share_name]
                if prev_dist != dist:
                    raise CompileError(
                        f"共享声明冲突：命名空间 {decl.share_name!r} 中 {prev_name} "
                        f"要求 {prev_dist}，而 {name} 要求 {dist}")
            else:
                seen[decl.share_name] = (name, dist)

    def _apply_extends(self):
        """把 extend 声明落实为 AST 调整（注入 optional、改循环上界）。"""
        from .model import SampleStmt as _S
        for ext in self.model.extends:
            if ext.arm not in self.model.trials:
                raise CompileError(f"extend 指向未知试次组：{ext.arm}")
            for src in ext.optional_sources:
                if src not in self.model.sources:
                    raise CompileError(f"optional 来源未声明：{src}")
                if self.model.sources[src].kind != "independent":
                    raise CompileError(f"optional at start 仅支持独立来源：{src}")
                self.injected.setdefault(ext.arm, []).append(src)
            if ext.inspect_until is not None:
                if "inspect" not in self.model.procs:
                    raise CompileError("inspect until 需要名为 inspect 的过程")
                self.bound_overrides[(ext.arm, "inspect")] = ext.inspect_until

    def _shared_occurrence(self, source, relative_path):
        """共享来源按去掉组段的相对路径分配出现序号。"""
        key = (source, relative_path)
        if key not in self._shared_occ:
            n = sum(1 for k in self._shared_occ if k[0] == source)
            self._shared_occ[key] = n
        return self._shared_occ[key]

    # ------------------------------------------------------------ 遍历
    def _walk_block(self, stmts, path, group, in_proc, stop_guards,
                    conditional, condition_text, loop_info):
        for stmt in stmts:
            self._walk_stmt(stmt, path, group, in_proc, stop_guards,
                            conditional, condition_text, loop_info)

    def _walk_stmt(self, stmt, path, group, in_proc, stop_guards,
                   conditional, condition_text, loop_info):
        from .model import Assign, Emit, StopIf
        if isinstance(stmt, (Let, Assign, SampleStmt)):
            expr = stmt.sample if isinstance(stmt, SampleStmt) else stmt.expr
            if isinstance(expr, SampleExpr):
                self._register_site(expr, path, group, in_proc, stop_guards,
                                    conditional, condition_text, loop_info, stmt)
        elif isinstance(stmt, Emit):
            for arg in stmt.args:
                self._assert_no_sample(arg, "emit 参数")
        elif isinstance(stmt, StopIf):
            self._assert_no_sample(stmt.cond, "stop 条件")
        elif isinstance(stmt, If):
            self._assert_no_sample(stmt.cond, "if 条件")
            then_path = path + ("if:then",)
            self._walk_block(stmt.body, then_path, group, in_proc, stop_guards,
                             True, _expr_text(stmt.cond), loop_info)
            if stmt.otherwise:
                else_path = path + ("if:else",)
                self._walk_block(stmt.otherwise, else_path, group, in_proc,
                                 stop_guards, True,
                                 f"not ({_expr_text(stmt.cond)})", loop_info)
        elif isinstance(stmt, Repeat):
            bound = self._static_bound(stmt, group, in_proc)
            info = {"var": stmt.var, "bound_expr": _expr_text(stmt.bound),
                    "bound": bound}
            self._assert_no_sample(stmt.bound, "repeat 上界")
            rep_path = path + (f"repeat:{stmt.var}",)
            guards = stop_guards + self._collect_guards(stmt.body)
            self._walk_block(stmt.body, rep_path, group, in_proc, guards,
                             conditional, condition_text, info)
        elif isinstance(stmt, RunProc):
            proc = self.model.procs.get(stmt.proc)
            if proc is None:
                raise CompileError(f"调用未声明的过程：{stmt.proc}")
            call_path = path + (f"call:{stmt.proc}",)
            self._walk_proc(proc, call_path, group, stmt.proc, stop_guards,
                            conditional, condition_text, loop_info)
        else:
            raise CompileError(f"编译器不支持的语句：{type(stmt).__name__}")

    @staticmethod
    def _collect_guards(stmts):
        """收集循环体内按顺序出现的停止条件（解释器中它们在同一次迭代依次判断）。"""
        guards = []
        for stmt in stmts:
            if isinstance(stmt, StopIf):
                guards.append(_expr_text(stmt.cond))
        return tuple(guards)

    def _walk_proc(self, proc, path, group, proc_name, stop_guards,
                   conditional, condition_text, outer_loop):
        # optional at start 注入站点（step 作用域为 0）
        for src in self.injected.get(group, []):
            injected_expr = SampleExpr(src, label=f"optional_{src}")
            injected_stmt = SampleStmt(injected_expr)
            inj_path = path + ("optional:start", f"sample:{src}")
            self._register_site(injected_expr, inj_path, group, proc_name,
                                stop_guards, True,
                                "optional at start（修订声明）",
                                {"var": "step", "bound_expr": "0", "bound": 0},
                                injected_stmt, optional=True)
        self._walk_block(proc.body, path, group, proc_name, stop_guards,
                         conditional, condition_text, outer_loop)

    def _register_site(self, sample: SampleExpr, path, group, in_proc,
                       stop_guards, conditional, condition_text, loop_info,
                       stmt, optional=False):
        name = sample.source
        decl = self.model.sources.get(name)
        if decl is None:
            raise CompileError(f"抽样使用了未声明的来源：{name}")
        if in_proc is not None:
            allowed = self.model.procs[in_proc].allowed_sources
            if name not in allowed:
                raise CompileError(
                    f"过程 {in_proc} 的随机白名单不允许来源 {name}；"
                    f"白名单：{sorted(allowed)}")
            if decl.kind == "shared":
                raise CompileError(
                    f"共享来源 {name} 不能在局部过程 {in_proc} 内抽样："
                    f"共享键不含 group，过程内抽样无法按组关联")
        else:
            if decl.kind == "independent" and "group" not in decl.keys:
                raise CompileError(f"独立来源 {name} 的键缺少 group")
        # 键作用域检查：声明的每个键必须在当前站点可解析；
        # 同时循环/optional 作用域内的独立来源必须把 step 写进键里，
        # 否则不同迭代的抽样会坍缩成同一身份。
        available = {"trial"}
        if group is not None:
            available.add("group")
        in_step_scope = loop_info is not None or optional
        if in_step_scope:
            available.add("step")
        missing = set(decl.keys) - available
        if missing:
            raise CompileError(
                f"来源 {name} 的键 {sorted(missing)} 在该抽样点无法解析"
                f"（路径 {'/'.join(path)}）")
        if decl.kind == "independent" and in_step_scope and "step" not in decl.keys:
            raise CompileError(
                f"独立来源 {name} 在循环/optional 作用域内抽样，键必须包含 step，"
                f"否则不同迭代无法区分身份（路径 {'/'.join(path)}）")
        if decl.kind == "independent" and group is not None and "group" not in decl.keys:
            raise CompileError(f"独立来源 {name} 在试次组内抽样，键必须包含 group")
        if decl.kind == "shared":
            # 共享来源跨试次组合并计数：两个组结构上同名的抽样是同一份样本，
            # 因此同一结构相对位置必须拿到同一个出现序号。
            relative = tuple(seg for seg in path
                             if not seg.startswith("arm:")) + ("src#",)
            occ = self._shared_occurrence(name, relative)
        else:
            # 独立来源按结构路径分配*稳定*序号：
            #  - 同一循环不同迭代的同位置站点序号相同，靠 step 键区分；
            #  - 同一路径连续两次抽样序号不同，靠该路径上的登记次序区分；
            #  - 循环延长/缩短不改变既有迭代站点的序号。
            pkey = (group, name, tuple(path))
            occ = self._indep_path_count.get(pkey, 0)
            self._indep_path_count[pkey] = occ + 1
        full_path = path + ("src#", str(occ))
        bound_value = loop_info["bound"] if loop_info else None
        site = Site(
            source=name,
            kind=decl.kind,
            path=tuple(full_path),
            occurrence=occ,
            keys=decl.keys,
            distribution=canon_dist(decl.distribution),
            share_name=decl.share_name,
            group=None if decl.kind == "shared" else group,
            in_proc=in_proc,
            conditional=conditional,
            condition_text=condition_text,
            loop=loop_info,
            bound_value=bound_value,
            stop_guards=tuple(stop_guards),
            optional=optional,
        )
        self.sites.append(site)

    def _static_bound(self, repeat: Repeat, group, in_proc) -> int:
        from .model import Num
        override = self.bound_overrides.get((group, in_proc)) if in_proc else None
        if override is not None:
            return override
        if isinstance(repeat.bound, Num):
            return repeat.bound.value
        raise CompileError(
            f"循环上界 {_expr_text(repeat.bound)} 无法静态确定；"
            f"定界循环需要常量上界或 extend 中的 inspect until 覆盖")

    @staticmethod
    def _assert_no_sample(expr, where):
        if isinstance(expr, SampleExpr):
            raise CompileError(f"{where} 中不允许直接抽样；请先用 let 绑定样本")
        for child in getattr(expr, "args", ()) or ():
            _Compiler._assert_no_sample(child, where)
        for attr in ("left", "right"):
            child = getattr(expr, attr, None)
            if child is not None:
                _Compiler._assert_no_sample(child, where)


def _source_text(decl: SourceDecl) -> str:
    return f"{decl.kind} {decl.name} {canon_dist(decl.distribution)} keys={list(decl.keys)} name={decl.share_name}"
