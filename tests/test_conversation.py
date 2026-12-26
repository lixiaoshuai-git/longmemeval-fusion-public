"""对话层包装单测：追问改写、历史窗口、失败回退。

不依赖真实 Memory 或模型：用 StubMemory 记录收到的查询，用 StubLLM 返回
固定的改写结果。核心要锁住三件事：
1. 第一轮不改写（没有历史）；
2. 第二轮把最近一轮的问答带进改写 prompt，并用改写后的问题去检索；
3. 改写为空/超长/异常时回退原问题，不阻断对话。
"""
from types import SimpleNamespace

from memory_sys import ConversationalMemory


class StubMemory:
    def __init__(self):
        self.queries = []

    def answer(self, question, question_date):
        self.queries.append(question)
        return SimpleNamespace(text=f"answer:{question}",
                               recall=SimpleNamespace(context="CTX"))

    def recall(self, question, question_date):
        self.queries.append(question)
        return SimpleNamespace(context="CTX")


class StubLLM:
    def __init__(self, output="以前我有多少枚硬币？"):
        self.output = output
        self.prompts = []
        self.calls = 0

    def chat(self, prompt, max_tokens=80):
        self.prompts.append(prompt)
        self.calls += 1
        if isinstance(self.output, Exception):
            raise self.output
        return self.output


def _conv(output="以前我有多少枚硬币？"):
    mem, llm = StubMemory(), StubLLM(output)
    return ConversationalMemory(mem, llm), mem, llm


def test_first_turn_skips_rewrite():
    conv, mem, llm = _conv()
    conv.ask("How many coins do I have now?", "2023-06-10")
    assert mem.queries == ["How many coins do I have now?"]
    assert llm.calls == 0
    assert len(conv.history) == 2


def test_follow_up_uses_history_and_rewrites():
    conv, mem, llm = _conv()
    conv.ask("How many coins do I have now?", "2023-06-10")
    conv.ask("以前呢？", "2023-06-10")

    assert mem.queries[1] == "以前我有多少枚硬币？"
    assert conv.last_resolved == "以前我有多少枚硬币？"
    prompt = llm.prompts[0]
    assert "How many coins do I have now?" in prompt
    assert "answer:How many coins do I have now?" in prompt
    assert "以前呢？" in prompt
    assert len(conv.history) == 4          # 记录原问题，不记录改写版


def test_recall_rewrites_without_recording():
    conv, mem, llm = _conv()
    conv.ask("How many coins do I have now?", "2023-06-10")
    before = len(conv.history)
    conv.recall("以前呢？", "2023-06-10")
    assert mem.queries[-1] == "以前我有多少枚硬币？"
    assert len(conv.history) == before     # recall 不写历史


def test_bad_rewrite_falls_back_to_original():
    for bad in ["", "   ", "x" * 300, RuntimeError("boom")]:
        conv, mem, _ = _conv(bad)
        conv.ask("How many coins do I have now?", "2023-06-10")
        conv.ask("以前呢？", "2023-06-10")
        assert mem.queries[-1] == "以前呢？"
        assert conv.last_resolved is None
