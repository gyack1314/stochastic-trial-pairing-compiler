"""随机实验语言（rexlib）。

支持共享/独立随机来源、随机白名单局部过程、条件采样、定界循环与
停止条件的编译、确定性执行与对照分析。所有抽样身份由结构性路径派生，
不依赖源码行号。
"""

from .errors import CompileError, RunError
from .parser import parse_model
from .compiler import compile_model, compile_revision
from .sampler import ReferenceSampler, SeedSampler
from .runtime import execute
from .workbench import Workbench

__all__ = [
    "CompileError",
    "RunError",
    "parse_model",
    "compile_model",
    "compile_revision",
    "SeedSampler",
    "ReferenceSampler",
    "execute",
    "Workbench",
]
