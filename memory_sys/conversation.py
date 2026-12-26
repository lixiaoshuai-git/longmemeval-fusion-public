"""对话层包装：把短期上下文用于“追问改写”，不污染记忆核心。

为什么单独一层
--------------
`Memory.recall(question, date)` 是无状态的：它只看到当前这一问。LongMemEval 的
题目自包含，所以评测不需要历史；真实对话里“以前呢”“那它呢”必须先把指代补全，
否则查询计划没有实体，检索不到正确事实。

这个包装器只做一件事：用最近 N 轮把追问改写成独立问题，再交给 `Memory`。
- 记忆核心、解析提示词、缓存键都不变 → 500 题评测与冻结结果零影响；
- 改写只用于检索与作答，用户的原始问题仍保留在 history 里；
- 改写失败（空串、超长、异常）自动回退原问题，不阻断对话。
"""
from __future__ import annotations

from typing import Any, Iterable, Mapping

REWRITE_PROMPT = """Rewrite the user's last question into a standalone question for retrieval.
Rules:
- Resolve pronouns and ellipsis using the recent conversation (e.g. "what about before?"
  -> "how many coins did I have before?").
- Keep the user's language and intent. Do not answer the question.
- If it is already standalone, output it unchanged.
- Output ONLY the rewritten question, one line.

Recent conversation:
{history}

Last question: {question}
Standalone question:"""


def rewrite_question(llm: Any, question: str, history: Iterable[Mapping[str, str]],
                     *, max_turns: int = 6, max_chars: int = 2000) -> str:
    """用最近 N 轮把追问改写成独立问题；不需要改写时原样返回。

    单独抽成函数，是因为 CLI 也要同一套改写逻辑——两份实现迟早会漂移。
    `history` 形如 ``[{"role": "user", "content": ...}, ...]``；为空直接返回原问题，
    不消耗模型调用。
    """
    turns = list(history)[-max_turns * 2:]
    if not turns:
        return question
    text = "\n".join(f"{t['role']}: {t['content']}" for t in turns)[-max_chars:]
    prompt = REWRITE_PROMPT.format(history=text, question=question)
    try:
        out = llm.chat(prompt, max_tokens=80)
    except Exception:  # noqa: BLE001 - 改写失败不应阻断对话
        return question
    lines = str(out or "").strip().splitlines()
    resolved = lines[0].strip().strip('"“”') if lines else ""
    # 空串、明显复读、超长（模型没按指令输出）都回退原问题
    if not resolved or len(resolved) > 200 or resolved == question:
        return question
    return resolved


class ConversationalMemory:
    """在 `Memory` 外面加一层短期上下文（最近 N 轮）。

    典型用法::

        conv = ConversationalMemory(mem, llm=client)
        conv.ask("How many coins do I have now?", "2023-06-10")
        conv.ask("What about before?", "2023-06-10")   # 自动改写成独立问题
    """

    def __init__(self, memory: Any, llm: Any, *, max_turns: int = 6,
                 max_chars: int = 2000):
        if llm is None:
            raise ValueError("ConversationalMemory 需要 llm 来做追问改写")
        self.memory = memory
        self.llm = llm
        self.max_turns = max_turns
        self.max_chars = max_chars
        self.history: list[dict[str, str]] = []
        self.last_resolved: str | None = None

    # -- 对外动作 -----------------------------------------------------

    def ask(self, question: str, question_date: str, *,
            rewrite: bool = True) -> Any:
        """检索 + 作答；把这一问一答记入短期历史。返回 `Answer`。"""
        resolved = self._resolve(question) if (rewrite and self.history) else question
        ans = self.memory.answer(resolved, question_date)
        self.last_resolved = resolved if resolved != question else None
        self.history.append({"role": "user", "content": question})
        self.history.append({"role": "assistant", "content": str(ans.text)})
        self._trim()
        return ans

    def recall(self, question: str, question_date: str, *,
               rewrite: bool = True) -> Any:
        """只检索、不作答；不写短期历史（由调用方决定是否记录）。"""
        resolved = self._resolve(question) if (rewrite and self.history) else question
        self.last_resolved = resolved if resolved != question else None
        return self.memory.recall(resolved, question_date)

    def resolve(self, question: str) -> str:
        """把追问改写成独立问题；可单独调用来观察改写结果。"""
        return self._resolve(question)

    def clear_history(self) -> None:
        self.history.clear()
        self.last_resolved = None

    # -- 内部 ---------------------------------------------------------

    def _resolve(self, question: str) -> str:
        return rewrite_question(self.llm, question, self.history,
                                max_turns=self.max_turns, max_chars=self.max_chars)

    def _trim(self) -> None:
        keep = self.max_turns * 2
        if len(self.history) > keep:
            del self.history[:-keep]
