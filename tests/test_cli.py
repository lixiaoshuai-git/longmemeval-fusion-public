"""CLI 逻辑单测（不启动 REPL、不联网）。

此前交互入口只有 17 例手工用例，两个真实缺陷都是手工用例覆盖不到的：
1. `/load` 第二道题时不清空记忆库，两道题的事实会混在一起；
2. `/ask` 写死英文答题模板，绕过了评测流水线与 Memory 门面用的 build_prompt，
   中文提问会走错分支。

这里用假记忆库 / 假客户端直接调用命令方法，锁住这两条行为。
"""
from types import SimpleNamespace

import cli
from lme_core import ANSWER_TEMPLATE, ANSWER_TEMPLATE_ZH

DATE = "2023/05/28 (Sun) 09:22"


class FakeMemory:
    def __init__(self, events=0):
        self.events = events
        self.resets = 0
        self.writes = []
        self.reads = []

    def stats(self):
        return {"events": self.events}

    def reset(self):
        self.resets += 1
        self.events = 0

    def write(self, session, date):
        self.writes.append(date)
        self.events += 1

    def read(self, question, date):
        self.reads.append(question)
        return "CTX"


class FakeClient:
    def __init__(self):
        self.prompts = []

    def chat(self, prompt, max_tokens=500):
        self.prompts.append(prompt)
        return "ans"


class RewriteClient(FakeClient):
    """改写提示词返回固定问题，其余返回答案占位符。"""

    def chat(self, prompt, max_tokens=500):
        self.prompts.append(prompt)
        return "How many coins did I have before?" if "Standalone question" in prompt else "ans"


def _shell(memory, client):
    """绕过 __init__（它会读 .env 并建真实客户端），只装配命令方法用到的属性。"""
    sh = object.__new__(cli.Shell)
    sh.memory = memory
    sh.client = client
    sh.instances = {"q1": SimpleNamespace(
        sessions=["s1", "s2"],
        session_dates=["2023-05-01", "2023-05-02"],
        question_date=DATE)}
    sh.oracle_path = None
    sh.cur_date = DATE
    sh.history = []
    return sh


def test_load_new_question_clears_previous_memory():
    mem = FakeMemory(events=5)
    sh = _shell(mem, FakeClient())
    sh.cmd_load("q1")
    assert mem.resets == 1                  # 先清空上一道题
    assert mem.events == 2 and len(mem.writes) == 2
    assert sh.cur_date == DATE              # 当前日期切到该题的问题日期


def test_load_unknown_question_keeps_memory():
    mem = FakeMemory(events=5)
    _shell(mem, FakeClient()).cmd_load("nope")
    assert mem.resets == 0 and mem.writes == []   # 题号不存在时不动记忆库


def test_ask_uses_same_prompt_builder_as_eval():
    c = FakeClient()
    sh = _shell(FakeMemory(), c)
    sh.cmd_ask("我总共买了几棵植物？")
    assert c.prompts == [ANSWER_TEMPLATE_ZH.format("CTX", DATE, "我总共买了几棵植物？")]
    sh.history.clear()                      # 第二问当独立问题，避免触发追问改写
    sh.cmd_ask("How many plants did I acquire?")
    assert c.prompts[1] == ANSWER_TEMPLATE.format(
        "CTX", DATE, "How many plants did I acquire?")


def test_ask_rewrites_follow_up_and_records_original_question():
    mem, c = FakeMemory(), RewriteClient()
    sh = _shell(mem, c)
    sh.cmd_ask("How many coins do I have now?")

    sh.cmd_ask("以前呢？")

    assert mem.reads[-1] == "How many coins did I have before?"   # 检索用改写版
    rewrite = [p for p in c.prompts if "Standalone question" in p]
    assert len(rewrite) == 1
    assert "How many coins do I have now?" in rewrite[0]          # 历史进改写 prompt
    assert sh.history[0]["content"] == "How many coins do I have now?"
    assert sh.history[-2]["content"] == "以前呢？"                 # 历史存原问题
    assert len(sh.history) == 4


def test_ask_history_is_trimmed_to_six_turns():
    sh = _shell(FakeMemory(), FakeClient())
    for i in range(8):
        sh.cmd_ask(f"question {i}")
    assert len(sh.history) == cli.MAX_HISTORY_TURNS * 2


def test_load_clears_conversation_history():
    sh = _shell(FakeMemory(), FakeClient())
    sh.history = [{"role": "user", "content": "上一题的话"}]
    sh.cmd_load("q1")
    assert sh.history == []
