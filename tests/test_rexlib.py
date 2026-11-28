"""rexlib 的端到端性质测试。

覆盖：解析与编译、共享冲突、随机白名单、抽样身份稳定性、连续抽样与复用
区分、条件采样不消耗未选分支、停止条件存在性、批大小/重试不变性、
reference 回放、配对统计与提前退出、跨修订身份比较与声明漂移。
"""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rexlib import (
    CompileError,
    RunError,
    Workbench,
    compile_model,
    compile_revision,
    parse_model,
)
from rexlib.analysis import analyze_pair, compare_versions, verify_sharing

INPUTS = ROOT / "inputs"
RUNS = json.loads((INPUTS / "runs.json").read_text(encoding="utf-8"))
SEED = RUNS["seed"]
TRIALS = RUNS["trials"]


def read(name):
    return (INPUTS / "models" / name).read_text(encoding="utf-8")


def identity_map(report):
    out = {}
    for tr in report.trials:
        for arm in tr.arms.values():
            for rec in arm.samples:
                out.setdefault(rec.identity, set()).add(rec.value)
    return out


class CompileTests(unittest.TestCase):
    def test_given_models_parse(self):
        for name in ("comparison.rand", "conflict.rand", "revised.rand"):
            parse_model(read(name))

    def test_shared_distribution_conflict_rejected(self):
        with self.assertRaisesRegex(CompileError, "共享声明冲突"):
            compile_model(parse_model(read("conflict.rand")))

    def test_proc_whitelist_rejects_undeclared_source(self):
        text = (
            'shared ambient : uniform(0,1,2) key trial, name "w"\n'
            "independent wear : uniform(0,1) key group, trial, step\n"
            "independent probe : uniform(0,1) key group, trial, step\n"
            "proc inspect allows wear {\n"
            "  repeat 2 as step { let p = sample probe; emit risk(p) }\n}\n"
            "trial baseline { let a = sample ambient; run inspect }\n")
        with self.assertRaisesRegex(CompileError, "白名单"):
            compile_model(parse_model(text))

    def test_shared_source_inside_proc_rejected(self):
        text = (
            'shared ambient : uniform(0,1) key trial, name "w"\n'
            "proc inspect allows ambient {\n"
            "  repeat 2 as step { let a = sample ambient; emit risk(a) }\n}\n"
            "trial baseline { run inspect }\n")
        with self.assertRaisesRegex(CompileError, "不能在局部过程"):
            compile_model(parse_model(text))

    def test_independent_source_in_loop_requires_step_key(self):
        text = (
            'shared ambient : uniform(0,1) key trial, name "w"\n'
            "independent wear : uniform(0,1) key group, trial\n"
            "proc inspect allows wear {\n"
            "  repeat 2 as step { let w = sample wear; emit risk(w) }\n}\n"
            "trial baseline { let a = sample ambient; run inspect }\n")
        with self.assertRaisesRegex(CompileError, "键必须包含 step"):
            compile_model(parse_model(text))

    def test_existence_explains_stop_guard_and_loop_bound(self):
        compiled = compile_model(parse_model(read("comparison.rand")))
        wear_sites = [s for s in compiled.explain_existence() if s["source"] == "wear"]
        self.assertTrue(wear_sites)
        for site in wear_sites:
            self.assertIn("循环", site["existence"])
            self.assertTrue(any("startup" in g for g in site["stop_guards"]))


class IdentityTests(unittest.TestCase):
    def setUp(self):
        self.wb = Workbench(seed=SEED)
        self.wb.load_model(INPUTS / "models" / "comparison.rand", "base")

    def test_batch_size_does_not_change_any_sample(self):
        maps = [identity_map(self.wb.run("base", TRIALS, batch_size=bs))
                for bs in (1, 3, 8)]
        self.assertEqual(maps[0], maps[1])
        self.assertEqual(maps[1], maps[2])

    def test_shared_ambient_is_one_identity_per_trial_across_groups(self):
        report = self.wb.run("base", TRIALS, batch_size=8)
        shared = {}
        for tr in report.trials:
            for arm in tr.arms.values():
                for rec in arm.samples:
                    if rec.kind != "shared":
                        continue
                    self.assertNotIn("group=", rec.identity)
                    shared.setdefault(rec.identity, set()).add(rec.value)
        self.assertEqual(len(shared), len(TRIALS))
        self.assertTrue(all(len(v) == 1 for v in shared.values()))

    def test_independent_wear_identities_carry_group_and_step(self):
        report = self.wb.run("base", [0], batch_size=1)
        ids = {rec.identity for arm in report.trials[0].arms.values()
               for rec in arm.samples if rec.source == "wear"}
        self.assertTrue(all("group=" in i and "step=" in i for i in ids))
        base = {i for i in ids if "group=baseline" in i}
        cand = {i for i in ids if "group=candidate" in i}
        self.assertTrue(base.isdisjoint(cand))

    def test_double_draw_distinct_from_variable_reuse(self):
        self.wb.load_model(ROOT / "examples" / "double_draw.rand", "dd")
        report = self.wb.run("dd", [0])
        arm = report.trials[0].arms["baseline"]
        wear = [s.identity for s in arm.samples if s.source == "wear"]
        self.assertEqual(len(wear), 4)          # 2 步 * 连续两次
        self.assertEqual(len(set(wear)), 4)     # 身份互不相同
        # 两次 emit（含 risk(w1,w1) 复用）不产生新抽样
        self.assertEqual(len(arm.emissions), 4)

    def test_adding_independent_observation_keeps_existing_identities(self):
        # 条件模型去掉了 stop，因此会多跑若干迭代；这里只断言：
        # 两个模型都实际抽到的共有身份，其取值逐身份一致，且新增来源仅 probe。
        self.wb.load_model(ROOT / "examples" / "conditional.rand", "cond")
        base_report = self.wb.run("base", TRIALS, batch_size=4)
        cond_report = self.wb.run("cond", TRIALS, batch_size=2)
        base_values = {rec.identity: rec.value
                       for tr in base_report.trials for arm in tr.arms.values()
                       for rec in arm.samples}
        cond_values = {rec.identity: rec.value
                       for tr in cond_report.trials for arm in tr.arms.values()
                       for rec in arm.samples}
        common = set(base_values) & set(cond_values)
        self.assertTrue(common)
        for identity in common:
            self.assertEqual(base_values[identity], cond_values[identity],
                             identity)
        new_sources = {i.split("/")[1] for i in cond_values if i not in base_values}
        # 条件模型无停止条件会多跑 wear 迭代，但不会引入 wear 之外的新来源结构
        self.assertTrue(new_sources <= {"probe", "wear"})
        self.assertIn("probe", new_sources)
        probe_only = {i for i in cond_values if i not in base_values
                      and i.split("/")[1] == "probe"}
        self.assertTrue(probe_only)

    def test_unselected_branch_consumes_no_sample(self):
        self.wb.load_model(ROOT / "examples" / "conditional.rand", "cond")
        report = self.wb.run("cond", TRIALS, batch_size=3)
        probes = sum(1 for tr in report.trials for arm in tr.arms.values()
                     for ev in arm.trace
                     if ev.get("event") == "sample" and ev["source"] == "probe")
        taken = sum(1 for tr in report.trials for arm in tr.arms.values()
                    for ev in arm.trace
                    if ev.get("event") == "branch" and ev["taken"] == "then")
        self.assertEqual(probes, taken)


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.wb = Workbench(seed=SEED)
        self.wb.load_model(INPUTS / "models" / "comparison.rand", "base")

    def test_reference_replay_matches_fixed_records(self):
        ref = RUNS["reference"]
        report = self.wb.run("base", [ref["trial"]], reference=ref)
        trial = next(t for t in report.trials if t.trial == ref["trial"])
        baseline, candidate = trial.arms["baseline"], trial.arms["candidate"]
        self.assertEqual(
            [s.value for s in baseline.samples if s.source == "wear"],
            ref["baseline_wear"])
        self.assertEqual(
            [s.value for s in candidate.samples if s.source == "wear"],
            ref["candidate_wear"][:3])     # step0/1/2 抽样存在，step2 的 stop 成立后不再迭代
        self.assertFalse(baseline.stopped)
        self.assertTrue(candidate.stopped)
        self.assertEqual(candidate.stop_step, 2)
        self.assertEqual(
            [(e.step, e.value) for e in baseline.emissions],
            [(0, 2), (1, 3), (2, 3), (3, 2)])
        self.assertEqual(
            [(e.step, e.value) for e in candidate.emissions],
            [(0, 2), (1, 3)])

    def test_reference_outside_distribution_rejected(self):
        ref = dict(RUNS["reference"], ambient=9)
        with self.assertRaisesRegex(RunError, "ambient"):
            self.wb.run("base", [ref["trial"]], reference=ref)

    def test_retry_keeps_shared_samples_stable(self):
        first = self.wb.run("base", TRIALS, batch_size=8)
        retry_cfg = RUNS["retry"]
        retried = self.wb.retry("base", completed=retry_cfg["completed"],
                                resend=retry_cfg["resend"], batch_size=3)
        first_values = {
            rec.identity: rec.value
            for tr in first.trials for arm in tr.arms.values()
            for rec in arm.samples}
        for tr in retried.trials:
            for arm in tr.arms.values():
                for rec in arm.samples:
                    self.assertEqual(first_values[rec.identity], rec.value)
        self.assertEqual(retried.retry_overlap_verified, [2])

    def test_early_stopped_trials_not_mixed_into_later_statistics(self):
        ref = RUNS["reference"]
        report = self.wb.run("base", [ref["trial"]], reference=ref)
        analysis = analyze_pair(report, report)
        for point in analysis["paired_points"] + analysis["baseline_only"]:
            self.assertEqual(point["trial"], ref["trial"])


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.wb = Workbench(seed=SEED)
        self.wb.load_model(INPUTS / "models" / "comparison.rand", "base")
        self.wb.load_model(INPUTS / "models" / "comparison.rand", "rev",
                           revision_path=INPUTS / "models" / "revised.rand")

    def test_revision_preserves_base_identities_and_adds_new_ones(self):
        self.wb.run("base", TRIALS, batch_size=8)
        self.wb.run("rev", TRIALS, batch_size=8)
        diff = compare_versions(self.wb.reports["base"], self.wb.reports["rev"])
        base_identities = set()
        for tr in self.wb.reports["base"].trials:
            for arm in tr.arms.values():
                base_identities.update(s.identity for s in arm.samples)
        self.assertEqual(
            {e["identity"] for e in diff["stable_identities"]},
            base_identities)
        self.assertEqual(len(diff["changed_identities"]), 0)
        added_sources = {e["identity"].split("/")[1]
                         for e in diff["added_identities"]}
        self.assertIn("calibration", added_sources)

    def test_declaration_drift_marks_same_identity_non_comparable(self):
        changed = read("comparison.rand").replace(
            "independent wear : uniform(0,1,2,3)",
            "independent wear : uniform(0,1,2,3,4)")
        self.wb.use_model(changed, "changed")
        self.wb.run("base", TRIALS, batch_size=8)
        self.wb.run("changed", TRIALS, batch_size=8)
        diff = compare_versions(self.wb.reports["base"],
                                self.wb.reports["changed"])
        drifted = [e for e in diff["changed_identities"]
                   if e["declaration_drift"]]
        self.assertTrue(drifted)
        self.assertTrue(all(not e["comparable"] for e in drifted))
        self.assertNotEqual(diff["base_model_id"], diff["revised_model_id"])

    def test_paired_vs_single_group_points_with_early_exit(self):
        report = self.wb.run("base", [RUNS["reference"]["trial"]],
                             reference=RUNS["reference"])
        analysis = analyze_pair(report, report)
        self.assertEqual(analysis["statistics"]["paired"]["count"], 2)
        self.assertEqual(analysis["statistics"]["baseline_only_count"], 2)
        self.assertEqual(analysis["statistics"]["candidate_only_count"], 0)
        reason = analysis["baseline_only"][-1]["unpaired_reason"]
        self.assertIn("提前退出", reason)

    def test_share_query_links_identity_to_declaration(self):
        report = self.wb.run("base", TRIALS, batch_size=8)
        origins = verify_sharing(report, self.wb.compiled["base"])
        self.assertEqual(len(origins), len(TRIALS))
        for entry in origins.values():
            self.assertEqual(entry["declaration"]["share_namespace"], "weather")
            self.assertEqual(entry["satisfied_share"], "shared/weather")


if __name__ == "__main__":
    unittest.main()
