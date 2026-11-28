"""确定性采样器。

种子模式下每个抽样身份通过带域分隔的 SHA-256 派生取值：身份本身已经
编码来源、试次、组、步骤与结构出现序号，因此取值与分组、批大小、执行
顺序、重试都无关——重跑同一身份必然得到同一样本。

reference 模式按本地固定抽样记录回放，与种子模式严格分开。
"""
import hashlib

from .errors import RunError


class SeedSampler:
    def __init__(self, seed: str):
        if not isinstance(seed, str) or not seed:
            raise RunError("seed 必须是非空字符串")
        self.seed = seed

    def draw(self, identity: str, distribution_call, values=None):
        if values is None:
            values = [arg.value for arg in distribution_call.args]
        digest = hashlib.sha256(
            f"rexlib/v1|seed={self.seed}|id={identity}".encode("utf-8")
        ).digest()
        index = int.from_bytes(digest[:8], "big") % len(values)
        return values[index]


class ReferenceSampler:
    """按试次回放固定抽样记录。

    mapping: {来源名: 按结构出现顺序排列的取值序列}，序列在整个试次内
    按来源计数，与运行时实际执行到第几次无关——未选分支不消耗记录。
    """
    def __init__(self, trial: int, mapping: dict[str, list[int]], seed: str = "<reference>"):
        self.trial = trial
        self.mapping = {name: list(vals) for name, vals in mapping.items()}
        self.cursor = {name: 0 for name in self.mapping}
        self.seed = seed

    def draw(self, identity: str, distribution_call, values=None):
        # 身份形如 indep/wear/group=.../trial=3/step=0/wear#occ=0
        parts = identity.split("/")
        source = next(p.split("#occ=", 1)[0] for p in parts if "#occ=" in p)
        if source not in self.mapping:
            raise RunError(
                f"reference 记录缺少来源 {source}（试次 {self.trial}）；"
                f"可用来源：{sorted(self.mapping)}")
        idx = self.cursor[source]
        seq = self.mapping[source]
        if idx >= len(seq):
            raise RunError(
                f"reference 记录中来源 {source} 的样本不足：已用完 {len(seq)} 个，"
                f"试次 {self.trial} 又请求第 {idx + 1} 个")
        value = seq[idx]
        if values is not None and value not in values:
            raise RunError(
                f"reference 记录的 {source}={value} 不在声明分布 {values} 内")
        self.cursor[source] = idx + 1
        return value

    def unused(self):
        """执行结束后仍未被消耗的记录（多出的固定样本视为配置错误）。"""
        return {name: len(vals) - self.cursor[name]
                for name, vals in self.mapping.items()
                if self.cursor[name] < len(vals)}
