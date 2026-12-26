"""D.I.V.E. Memory Studio —— 面向非程序员的记忆助手用户层（低耦合）。

边界约定
--------
这个包**不修改** `memory_sys/` 下的任何代码，也不改提示词与缓存键：
- 记忆读写全部通过公开门面 `Memory` 与对话层 `ConversationalMemory`；
- 持久化通过「原始会话落盘 + 启动重放（命中 LLM 缓存）」实现；
- 后台写入用「写前日志（先落会话文件）+ 单后台线程 + 锁」实现，不阻塞聊天；
- 所有状态默认存在用户目录 `~/.dive_studio`（可用环境变量 `DIVE_STUDIO_HOME` 覆盖），
  **绝不写进代码仓库**，API Key 也不会经接口返回完整明文。
"""
from __future__ import annotations

__all__ = ["StudioAgent", "AgentConfig"]

from typing import NamedTuple


class AgentConfig(NamedTuple):
    base_url: str
    api_key: str
    model: str


def __getattr__(name: str):
    if name == "StudioAgent":
        from .agent import StudioAgent
        return StudioAgent
    raise AttributeError(name)
