#!/usr/bin/env python
"""记忆助手启动入口：双击或 `python studio.py` 即可。

会打开本机浏览器进入可视化界面（无需安装任何额外 Web 框架）。
"""
from __future__ import annotations

import sys

from memory_studio.web import main

if __name__ == "__main__":
    sys.exit(main())
