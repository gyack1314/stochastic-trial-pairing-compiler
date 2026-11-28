#!/usr/bin/env python3
"""工作台启动脚本。

可在隔离模式下运行，避免不可信输入目录中的同名模块被导入：
    python3 -I runrex.py compile inputs/models/comparison.rand --text
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rexlib.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
