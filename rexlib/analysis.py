"""对照分析：配对统计、停止点解释、来源追溯与跨修订比较。"""
from dataclasses import dataclass

from .errors import RunError


def _emission_index(arm):
    """按 step 建索引；同一步多个 emit 再按名称区分。"""
    index = {}
    for em in arm.emissions:
        index.setdefault((em.step, em.name), em)
    return index


def analyze_pair(report_a, report_b, arm_a="baseline", arm_b="candidate"):
    """两个（或同一报告两侧的）试次组逐试次配对分析。

    配对规则：
    * 只有两侧在同一试次、同一步都实际 emit 的风险点才计入配对统计；
    * 一侧因 stop if 提前退出后，另一侧仍产生的风险点只计入单组统计，
      并记录"未配对原因"；
    * 提前退出的试次绝不混入后续批次的风险统计（试次编号显式校验）。
    """
    trials_a = {t.trial: t for t in report_a.trials}
    trials_b = {t.trial: t for t in report_b.trials}
    common = sorted(set(trials_a) & set(trials_b))
    paired_diffs = []
    single_a, single_b = [], []
    trial_summaries = []
    for trial in common:
        arm_run_a = trials_a[trial].arms[arm_a]
        arm_run_b = trials_b[trial].arms[arm_b]
        idx_a = _emission_index(arm_run_a)
        idx_b = _emission_index(arm_run_b)
        keys = sorted(set(idx_a) | set(idx_b))
        t_pairs, t_single_a, t_single_b = [], [], []
        for key in keys:
            in_a, in_b = key in idx_a, key in idx_b
            if in_a and in_b:
                diff = idx_b[key].value - idx_a[key].value
                rec = {"trial": trial, "step": key[0], "metric": key[1],
                       "baseline": idx_a[key].value,
                       "candidate": idx_b[key].value,
                       "difference": diff,
                       "paired": True,
                       "unpaired_reason": None}
                paired_diffs.append(rec)
                t_pairs.append(rec)
            else:
                side = arm_a if in_a else arm_b
                em = idx_a[key] if in_a else idx_b[key]
                reason = _unpaired_reason(key, arm_run_a, arm_run_b, in_a)
                rec = {"trial": trial, "step": key[0], "metric": key[1],
                       "side": side, "value": em.value,
                       "unpaired_reason": reason}
                if in_a:
                    single_a.append(rec)
                    t_single_a.append(rec)
                else:
                    single_b.append(rec)
                    t_single_b.append(rec)
        trial_summaries.append({
            "trial": trial,
            "baseline_stopped": arm_run_a.stopped,
            "baseline_stop_step": arm_run_a.stop_step,
            "candidate_stopped": arm_run_b.stopped,
            "candidate_stop_step": arm_run_b.stop_step,
            "paired_points": len(t_pairs),
            "baseline_only_points": len(t_single_a),
            "candidate_only_points": len(t_single_b),
            "mean_paired_difference":
                (sum(p["difference"] for p in t_pairs) / len(t_pairs)
                 if t_pairs else None),
        })
    stats = _statistics(paired_diffs, single_a, single_b)
    return {
        "trials": common,
        "arms": {"baseline": arm_a, "candidate": arm_b},
        "paired_points": paired_diffs,
        "baseline_only": single_a,
        "candidate_only": single_b,
        "trial_summaries": trial_summaries,
        "statistics": stats,
    }


def _unpaired_reason(key, arm_a, arm_b, in_a):
    step = key[0]
    if in_a:
        if arm_b.stopped and arm_b.stop_step is not None and step >= arm_b.stop_step:
            return (f"candidate 在 step {arm_b.stop_step} 因 "
                    f"{arm_b.stop_reason} 提前退出：step {step} 的抽样/风险点"
                    f"在停止前不存在")
        return "candidate 未产生该风险点（分支未选中或循环未到达）"
    if arm_a.stopped and arm_a.stop_step is not None and step >= arm_a.stop_step:
        return (f"baseline 在 step {arm_a.stop_step} 因 "
                f"{arm_a.stop_reason} 提前退出：step {step} 的抽样/风险点"
                f"在停止前不存在")
    return "baseline 未产生该风险点（分支未选中或循环未到达）"


def _statistics(paired, single_a, single_b):
    diffs = [p["difference"] for p in paired]
    paired_stats = None
    if diffs:
        mean = sum(diffs) / len(diffs)
        var = sum((d - mean) ** 2 for d in diffs) / len(diffs)
        paired_stats = {
            "count": len(diffs),
            "mean_difference": mean,
            "min_difference": min(diffs),
            "max_difference": max(diffs),
            "mean_abs_difference": sum(abs(d) for d in diffs) / len(diffs),
            "variance": var,
            "note": "仅包含两侧同试次同一步的配对风险点",
        }
    return {
        "paired": paired_stats,
        "baseline_only_count": len(single_a),
        "candidate_only_count": len(single_b),
        "single_group_note": "单侧风险点不进入配对差异，只适用于对应试次组的单组描述统计",
    }


# ---------------------------------------------------------------- 追溯
def trace_difference(analysis, trial, step, metric="risk", reports=None):
    """从一条风险差异查到贡献来源、未配对原因与实际停止点。"""
    for point in analysis["paired_points"]:
        if point["trial"] == trial and point["step"] == step and point["metric"] == metric:
            out = dict(point)
            out["contributors"] = _contributors(trial, step, reports)
            out["stops"] = _stops(trial, reports)
            return out
    for bucket in ("baseline_only", "candidate_only"):
        for point in analysis[bucket]:
            if point["trial"] == trial and point["step"] == step and point["metric"] == metric:
                out = dict(point)
                out["contributors"] = _contributors(trial, step, reports)
                out["stops"] = _stops(trial, reports)
                return out
    raise RunError(f"找不到试次 {trial} step {step} 的 {metric} 记录")


def _contributors(trial, step, reports):
    if not reports:
        return []
    out = []
    seen = set()
    for label, report in reports:
        for tr in report.trials:
            if tr.trial != trial:
                continue
            for group, arm in tr.arms.items():
                for rec in arm.samples:
                    # 同一步的抽样，以及参与该试次所有风险点初值的共享样本
                    if not (rec.step == step
                            or (rec.step is None and step is None)
                            or (rec.kind == "shared" and rec.step is None)):
                        continue
                    key = (label, rec.identity)
                    if key in seen:
                        continue
                    seen.add(key)
                    out.append({
                        "side": label, "group": group,
                        "source": rec.source, "identity": rec.identity,
                        "value": rec.value, "step": rec.step,
                        "share_namespace": rec.share_namespace,
                        "kind": rec.kind,
                    })
    return out


def _stops(trial, reports):
    out = {}
    if not reports:
        return out
    for label, report in reports:
        for tr in report.trials:
            if tr.trial != trial:
                continue
            for group, arm in tr.arms.items():
                out[f"{label}:{group}"] = {
                    "stopped": arm.stopped,
                    "stop_step": arm.stop_step,
                    "stop_reason": arm.stop_reason,
                    "completed_steps": arm.completed_steps,
                }
    return out


# ---------------------------------------------------------------- 跨修订
def compare_versions(report_base, report_revised):
    """跨模型修订比较样本身份。

    匹配只按结构性身份进行（无行号）。来源声明文本哈希变化时，即使身份
    字符串相同也标记为声明漂移，禁止把两侧样本当作同一抽样比较。
    """
    base_ids = _all_identities(report_base)
    rev_ids = _all_identities(report_revised)
    same, changed, added, removed = [], [], [], []
    base_decl = report_base.identity_origin
    rev_decl = report_revised.identity_origin
    for identity in sorted(set(base_ids) | set(rev_ids)):
        in_base, in_rev = identity in base_ids, identity in rev_ids
        prefix = _origin_prefix(identity)
        if in_base and in_rev:
            drift = base_decl.get(prefix) != rev_decl.get(prefix)
            entry = {"identity": identity,
                     "base_value": base_ids[identity].value,
                     "revised_value": rev_ids[identity].value,
                     "value_unchanged": base_ids[identity].value == rev_ids[identity].value,
                     "declaration_drift": drift,
                     "comparable": not drift}
            (changed if drift or not entry["value_unchanged"] else same).append(entry)
        elif in_rev:
            added.append({"identity": identity,
                          "value": rev_ids[identity].value,
                          "reason": "修订新增的独立观测或新站点"})
        else:
            removed.append({"identity": identity,
                            "value": base_ids[identity].value,
                            "reason": "修订后该结构站点不存在（循环缩短/分支变化/来源移除）"})
    return {
        "base_model_id": report_base.model_id,
        "revised_model_id": report_revised.model_id,
        "stable_identities": same,
        "changed_identities": changed,
        "added_identities": added,
        "removed_identities": removed,
        "matching_rule": "结构性身份匹配（来源/共享命名空间/试次/组/步骤/来源内出现序号），不使用源码行号",
    }


def _origin_prefix(identity):
    """身份回链共享/独立声明所用的前缀：indep/<来源> 或 shared/<命名空间>。"""
    parts = identity.split("/")
    return "/".join(parts[:2])


def _all_identities(report):
    out = {}
    for tr in report.trials:
        for arm in tr.arms.values():
            for rec in arm.samples:
                out.setdefault(rec.identity, rec)
    return out


def verify_sharing(report, compiled):
    """核对报告中每个共享身份确实只对应一个取值，并回链其共享声明。"""
    values = {}
    for tr in report.trials:
        for arm in tr.arms.values():
            for rec in arm.samples:
                if rec.kind != "shared":
                    continue
                if rec.identity in values and values[rec.identity] != rec.value:
                    raise RunError(
                        f"共享身份 {rec.identity} 出现两个取值："
                        f"{values[rec.identity]} != {rec.value}")
                values[rec.identity] = rec.value
    origins = {}
    for identity, value in sorted(values.items()):
        prefix = _origin_prefix(identity)
        origins[identity] = {
            "value": value,
            "declaration": report.identity_origin.get(prefix),
            "satisfied_share": prefix,
        }
    return origins
