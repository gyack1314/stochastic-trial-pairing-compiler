"""命令行入口：编译、执行、对照分析、共享查询与跨修订核验。"""
import argparse
import json
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path

from .errors import CompileError, RunError
from .workbench import Workbench


def _json_default(obj):
    if is_dataclass(obj):
        return asdict(obj)
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    if isinstance(obj, tuple):
        return list(obj)
    return str(obj)


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, indent=2,
                      default=_json_default)


def _load_runs(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def cmd_compile(args):
    wb = Workbench()
    compiled = wb.load_model(args.model, "base", args.revision)
    payload = {
        "model_id": compiled.model_id,
        "share_namespaces": {
            ns: [{"source": s,
                  "distribution": compiled.sources[s].distribution.name
                    + "(" + ",".join(str(a.value) for a in compiled.sources[s].distribution.args) + ")",
                  "keys": list(compiled.sources[s].keys)}
                for s in srcs]
            for ns, srcs in compiled.share_namespaces.items()},
        "independent_sources": [
            {"source": name, "keys": list(decl.keys)}
            for name, decl in compiled.sources.items() if decl.kind == "independent"],
        "sites": [
            {"source": s.source, "kind": s.kind, "group": s.group,
             "path": list(s.path), "occurrence": s.occurrence,
             "in_proc": s.in_proc, "conditional": s.conditional,
             "condition": s.condition_text, "optional": s.optional,
             "loop": s.loop, "stop_guards": list(s.stop_guards)}
            for s in compiled.sites],
        "existence": compiled.explain_existence(),
        "source_text_hashes": compiled.text_hashes,
        "bound_overrides": {f"{k[0]}:{k[1]}": v
                            for k, v in compiled.bound_overrides.items()},
        "injected_optional": compiled.injected,
    }
    if args.text:
        return _compile_text(payload)
    print(dump(payload))
    return 0


def _compile_text(payload):
    lines = [f"模型标识 model_id={payload['model_id']}"]
    for ns, srcs in sorted(payload["share_namespaces"].items()):
        for src in srcs:
            lines.append(f"共享命名空间 {ns!r} <- {src['source']} "
                         f"{src['distribution']} keys={src['keys']}")
    for src in payload["independent_sources"]:
        lines.append(f"独立来源 {src['source']} keys={src['keys']}")
    lines.append("—— 抽样存在性解释 ——")
    for item in payload["existence"]:
        lines.append(f"* {item['source']}（{item['kind']}，组={item['group']}）：{item['existence']}")
    print("\n".join(lines))
    return 0


def cmd_run(args):
    runs = _load_runs(args.runs)
    wb = Workbench(seed=runs["seed"])
    wb.load_model(args.model, "base", args.revision)
    trials = runs["trials"]
    batch = runs["profiles"][args.profile]["batch"]
    reference = runs["reference"] if args.reference else None
    report = wb.run("base", trials, batch_size=batch, reference=reference)
    print(dump(_report_payload(report)))
    return 0


def _report_payload(report):
    return {
        "seed": report.seed,
        "model_id": report.model_id,
        "mode": report.mode,
        "batches": report.batches,
        "trials": [
            {"trial": tr.trial, "batch_index": tr.batch_index,
             "arms": {
                 group: {
                     "stopped": arm.stopped,
                     "stop_step": arm.stop_step,
                     "stop_reason": arm.stop_reason,
                     "completed_steps": arm.completed_steps,
                     "samples": [asdict(r) for r in arm.samples],
                     "emissions": [asdict(e) for e in arm.emissions],
                 }
                 for group, arm in tr.arms.items()}}
            for tr in report.trials],
    }


def cmd_retry(args):
    runs = _load_runs(args.runs)
    wb = Workbench(seed=runs["seed"])
    wb.load_model(args.model, "base", args.revision)
    cfg = runs["retry"]
    batch = runs["profiles"][cfg["profile"]]["batch"]
    report = wb.retry("base", completed=cfg["completed"],
                      resend=cfg["resend"], batch_size=batch)
    payload = _report_payload(report)
    payload["retry"] = {
        "resend": report.retried_resend,
        "completed_not_resampled": report.retry_completed,
        "overlap_verified": getattr(report, "retry_overlap_verified", []),
        "stability": "重发试次的身份与取值和首次运行逐身份一致，否则命令报错",
    }
    print(dump(payload))
    return 0


def cmd_compare(args):
    runs = _load_runs(args.runs)
    wb = Workbench(seed=runs["seed"])
    wb.load_model(args.model, "base", args.revision)
    batch = runs["profiles"][args.profile]["batch"]
    reference = runs["reference"] if args.reference else None
    wb.run("base", runs["trials"], batch_size=batch, reference=reference)
    analysis = wb.compare()
    if args.trial is not None and args.step is not None:
        analysis["trace_example"] = wb.trace(
            analysis, args.trial, args.step,
            labels=("base", "base"))
    print(dump(analysis))
    return 0


def cmd_share(args):
    runs = _load_runs(args.runs)
    wb = Workbench(seed=runs["seed"])
    wb.load_model(args.model, "base", args.revision)
    wb.run("base", runs["trials"],
           batch_size=runs["profiles"][args.profile]["batch"])
    origins = wb.shares("base")
    print(dump(origins))
    return 0


def cmd_versions(args):
    runs = _load_runs(args.runs)
    wb = Workbench(seed=runs["seed"])
    wb.load_model(args.base_model, "base")
    wb.load_model(args.base_model, "revised", revision_path=args.revision)
    wb.run("base", runs["trials"],
           batch_size=runs["profiles"]["wide"]["batch"])
    wb.run("revised", runs["trials"],
           batch_size=runs["profiles"]["wide"]["batch"])
    print(dump(wb.versions("base", "revised")))
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        prog="runrex", description="随机实验语言的编译、执行与对照分析入口")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("compile", help="编译模型并输出站点、共享声明与存在性解释")
    p.add_argument("model", type=Path)
    p.add_argument("--revision", type=Path, default=None)
    p.add_argument("--text", action="store_true", help="输出中文文本而非 JSON")
    p.set_defaults(func=cmd_compile)

    p = sub.add_parser("run", help="按 runs.json 执行实验")
    p.add_argument("model", type=Path)
    p.add_argument("runs", type=Path)
    p.add_argument("--profile", choices=["step", "block", "wide"], default="block")
    p.add_argument("--revision", type=Path, default=None)
    p.add_argument("--reference", action="store_true", help="使用固定抽样记录模式")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("retry", help="按重试配置重发试次并复核样本稳定性")
    p.add_argument("model", type=Path)
    p.add_argument("runs", type=Path)
    p.add_argument("--revision", type=Path, default=None)
    p.set_defaults(func=cmd_retry)

    p = sub.add_parser("compare", help="对照组与替换组的配对分析")
    p.add_argument("model", type=Path)
    p.add_argument("runs", type=Path)
    p.add_argument("--profile", choices=["step", "block", "wide"], default="block")
    p.add_argument("--revision", type=Path, default=None)
    p.add_argument("--reference", action="store_true")
    p.add_argument("--trial", type=int, default=None)
    p.add_argument("--step", type=int, default=None)
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("share", help="查询共享样本实际满足的共享声明")
    p.add_argument("model", type=Path)
    p.add_argument("runs", type=Path)
    p.add_argument("--profile", choices=["step", "block", "wide"], default="block")
    p.add_argument("--revision", type=Path, default=None)
    p.set_defaults(func=cmd_share)

    p = sub.add_parser("versions", help="基线模型与修订模型的身份级比较")
    p.add_argument("base_model", type=Path)
    p.add_argument("revision", type=Path)
    p.add_argument("runs", type=Path)
    p.set_defaults(func=cmd_versions)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (CompileError, RunError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
