"""rexlib 的错误类型。"""


class CompileError(Exception):
    """模型静态检查失败（共享冲突、白名单越界、键作用域缺失等）。"""


class RunError(Exception):
    """执行或复现配置失败。"""
