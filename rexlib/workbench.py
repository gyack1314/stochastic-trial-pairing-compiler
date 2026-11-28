"""分析工作台：同一环境下核验不同批大小、重试与局部模型变更。"""
import json
from pathlib import Path

from .analysis import (
    analyze_pair,
    compare_versions,
    trace_difference,
    verify_sharing,
)
from .compiler import compile_model, compile_revision
from .errors import RunError
from .parser import parse_model
from .runtime import execute
from .sampler import ReferenceSampler, SeedSampler


class Workbench:
    def __init__(self, seed=None):
        self.seed = seed
        self.compiled = {}          # 标签 -> CompiledModel
        self.reports = {}           # 标签 -> RunReport

    # ------------------------------------------------------------ 模型
    def load_model(self, path, label="base", revision_path=None):
        path = Path(path)
        text = path.read_text(encoding="utf-8")
        base = parse_model(text)
        if revision_path is not None:
            rev_text = Path(revision_path).read_text(encoding="utf-8")
            compiled = compile_revision(base, parse_model(rev_text))
        else:
            compiled = compile_model(base)
        self.compiled[label] = compiled
        return compiled

    def use_model(self, model_text, label, revision_text=None):
        base = parse_model(model_text)
        if revision_text is not None:
            compiled = compile_revision(base, parse_model(revision_text))
        else:
            compiled = compile_model(base)
        self.compiled[label] = compiled
        return compiled

    # ------------------------------------------------------------ 执行
    def run(self, label, trials, *, batch_size=1, reference=None):
        compiled = self._require(label)
        if reference is None:
            if not self.seed:
                raise RunError("种子模式需要先提供 seed")
            factory = lambda trial: SeedSampler(self.seed)  # noqa: E731
            report = execute(compiled, list(trials), factory,
                             batch_size=batch_size)
        else:
            factory = self._reference_factory(reference)
            report = execute(compiled, [reference["trial"]], factory,
                             batch_size=batch_size, reference_config=reference)
        self.reports[label] = report
        return report

    def retry(self, label, *, completed, resend, batch_size=1, reference=None):
        """短批/中断后的重试。

        runs.json 允许同一试次同时出现在 completed 与 resend（短批边界：
        已发出但结果未确认）。这类重叠试次按原身份重新派生并与首次运行
        逐身份核对，不产生重复统计；只在 completed 中的试次完全不重抽。
        """
        completed = list(completed)
        resend = list(resend)
        overlap = sorted(set(completed) & set(resend))
        verified_only = sorted(set(completed) - set(resend))
        original = self.reports.get(label)
        report = self.run(label, resend, batch_size=batch_size,
                          reference=reference)
        if original is not None and original.mode == report.mode:
            self._check_retry_stability(original, report)
        report.retried_resend = resend
        report.retry_completed = verified_only
        report.retry_overlap_verified = overlap
        return report

    @staticmethod
    def _check_retry_stability(original, retried):
        first = {}
        for tr in original.trials:
            for arm in tr.arms.values():
                for rec in arm.samples:
                    first[rec.identity] = rec.value
        for tr in retried.trials:
            for arm in tr.arms.values():
                for rec in arm.samples:
                    if rec.identity in first and first[rec.identity] != rec.value:
                        raise RunError(
                            f"重试改变了共享/既有样本：{rec.identity} "
                            f"{first[rec.identity]} -> {rec.value}")

    @staticmethod
    def _reference_factory(reference):
        trial = reference["trial"]
        per_group = {
            "baseline": list(reference["baseline_wear"]),
            "candidate": list(reference["candidate_wear"]),
        }
        ambient = reference["ambient"]

        def factory(t):
            return _GroupReference(trial, per_group, ambient,
                                   reference.get("seed", "reference"))

        return factory

    # ------------------------------------------------------------ 分析
    def compare(self, label_a="base", label_b="base",
                arm_a="baseline", arm_b="candidate"):
        return analyze_pair(self._require_report(label_a),
                            self._require_report(label_b), arm_a, arm_b)

    def trace(self, analysis, trial, step, metric="risk",
              labels=("base", "base")):
        reports = [(labels[0], self._require_report(labels[0])),
                   (labels[1], self._require_report(labels[1]))]
        return trace_difference(analysis, trial, step, metric, reports)

    def versions(self, base_label, revised_label):
        return compare_versions(self._require_report(base_label),
                                self._require_report(revised_label))

    def shares(self, label):
        report = self._require_report(label)
        return verify_sharing(report, self._require(label))

    def existence(self, label):
        return self._require(label).explain_existence()

    # ------------------------------------------------------------ 辅助
    def _require(self, label):
        if label not in self.compiled:
            raise RunError(f"工作台中没有模型：{label}")
        return self.compiled[label]

    def _require_report(self, label):
        if label not in self.reports:
            raise RunError(f"工作台中没有运行结果：{label}")
        return self.reports[label]


class _GroupReference(ReferenceSampler):
    """reference 模式：ambient 全试次共享一份，wear 按当前组取序列。"""
    def __init__(self, trial, per_group, ambient_value, seed):
        super().__init__(trial, {}, seed)
        self.per_group = per_group
        self.ambient_value = ambient_value
        self.group_cursor = {}

    def bind_group(self, group):
        self.group_cursor.setdefault(group, 0)

    def draw(self, identity, distribution_call, values=None):
        parts = identity.split("/")
        source = next(p.split("#occ=", 1)[0] for p in parts if "#occ=" in p)
        if source == "ambient":
            if values is not None and self.ambient_value not in values:
                raise RunError(
                    f"reference 的 ambient={self.ambient_value} 不在声明分布 {values} 内")
            return self.ambient_value
        group = next((p.split("=", 1)[1] for p in parts
                      if p.startswith("group=")), None)
        if group is None:
            raise RunError(f"reference 采样器无法解析独立来源身份：{identity}")
        seq = self.per_group.get(group)
        if seq is None:
            raise RunError(f"reference 没有组 {group} 的固定记录")
        idx = self.group_cursor.get(group, 0)
        if idx >= len(seq):
            raise RunError(f"reference 中 {group} 的 wear 记录已用完")
        value = seq[idx]
        if values is not None and value not in values:
            raise RunError(f"reference 的 wear={value} 不在声明分布 {values} 内")
        self.group_cursor[group] = idx + 1
        return value

    def unused(self):
        out = {}
        for group, seq in self.per_group.items():
            left = len(seq) - self.group_cursor.get(group, 0)
            if left > 0:
                out[f"wear:{group}"] = left
        return out
