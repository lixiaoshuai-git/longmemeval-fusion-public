"""Memory Studio（用户层）离线单测：不联网、不调真实模型、不碰评测集。

用一个“懂格式”的假模型驱动真实的 Memory 写入与缓存链路：
- 验证后台写入不阻塞入队、写完落盘；
- 验证重启后从原始会话 + 缓存重放，**零模型调用**恢复同样的记忆库；
- 验证追问改写、工具循环、自动记忆与 Web/SSE 接口。
"""
from __future__ import annotations

import json
import re
import threading
import time
import urllib.error
import urllib.request

import pytest

from memory_studio.agent import StudioAgent
from memory_studio.config import LocalStore
from memory_studio.tools import calc, date_calc, extract_tool_call
from memory_studio.web import make_server


class SmartFakeLLM:
    """按提示词协议返回合法 JSON 的假模型。"""

    def __init__(self):
        self.calls = 0

    def chat(self, prompt: str, max_tokens: int = 512) -> str:
        self.calls += 1
        # 追问改写
        if prompt.startswith("Rewrite the user's last question"):
            m = re.search(r"Last question: (.*)\n", prompt)
            return "我的通勤预算以前是多少？"
        # 关系分类（user/assistant 中英文同一套块结构）
        if "EXISTING ACTIVE MEMORIES:" in prompt or "已有记忆：" in prompt:
            return self._relation(prompt)
        # 抽取（用户轮，中英两套提示词）
        if ("Output ONLY a JSON array" in prompt or "只输出 JSON 数组" in prompt) \
                and ("USER MESSAGE:" in prompt or "用户消息：" in prompt):
            return self._extract(prompt)
        if "ASSISTANT REPLY" in prompt and "extract ONLY concrete" in prompt:
            return "[]"
        # 查询解析
        if "retrieval plan" in prompt:
            return json.dumps({"intent": "fact_current", "topic": "commute budget",
                               "category": None, "count_kind": "stated_total",
                               "window_days": None, "month": None, "at_text": None,
                               "before_text": None, "entities": []})
        # 工具循环
        if "帮我算" in prompt and "工具返回：" not in prompt:
            return '<tool>{"name":"calc","args":{"expr":"128*45"}}</tool>'
        if "工具返回：" in prompt:
            m = re.search(r"工具返回：([^\n]+)", prompt)
            return f"算好了，{m.group(1)}。" if m else "算好了。"
        m = re.search(r"用户：([^\n]+)\n助手：$", prompt)
        q = m.group(1) if m else prompt[-30:]
        if "通勤预算" in q and "以前" in q:
            return "你以前的通勤预算是每月 300 元。"
        return "我记得你的事，放心。"

    def _extract(self, prompt: str) -> str:
        m = re.search(r"USER MESSAGE:\n(.*?)\n\nASSISTANT REPLY", prompt, re.S)
        d = re.search(r"Session date: (\S+)", prompt)
        if not m:
            m = re.search(r"用户消息：\n(.*?)\n\n紧随其后的助手回复", prompt, re.S)
            d = re.search(r"会话日期：([0-9/-]+)", prompt)
        msg = (m.group(1) if m else "").strip()
        date = d.group(1) if d else "2026-01-01"
        if not msg or "?" in msg or "？" in msg:
            return "[]"
        return json.dumps([{"fact": msg, "when_raw": "", "when": date,
                            "category": "other", "kind": "state"}], ensure_ascii=False)

    def _relation(self, prompt: str) -> str:
        prompt = prompt.replace("已有记忆：", "EXISTING ACTIVE MEMORIES:") \
                       .replace("新候选：", "NEW CANDIDATES:")
        ex_block = prompt.split("EXISTING ACTIVE MEMORIES:")[1].split("NEW CANDIDATES:")[0]
        cd_block = prompt.split("NEW CANDIDATES:")[1]
        cands, cur = [], None
        for line in cd_block.splitlines():
            s = line.strip()
            if s.startswith("[c") and "]" in s:
                m = re.match(r"\[c(\d+)\][^|]*\|\s*(.+)", s)
                cur = [f"c{m.group(1)}", m.group(2).strip(), ""] if m else None
                if cur:
                    cands.append(cur)
            elif cur is not None and "similar existing:" in s:
                cur[2] += ";" + s.split("similar existing:")[1]
        out = []
        for cid, fact, sim in cands:
            nums = re.findall(r"\d+", fact)
            n = nums[-1] if nums else None
            action, target = "new", None
            if n is not None:
                for seg in sim.split(";"):
                    m = re.match(r"\s*(e\d+) \| (.+)", seg)
                    if not m:
                        continue
                    old_nums = re.findall(r"\d+", m.group(2))
                    if old_nums and old_nums[-1] != n:
                        action, target = "evolve", m.group(1)
                        break
            out.append({"id": cid, "action": action, "target": target, "anchor": None})
        return json.dumps(out, ensure_ascii=False)


def test_safe_tools_and_parser():
    assert calc("12*8") == "12*8 = 96"
    assert calc("128×45") == "128*45 = 5760"
    with pytest.raises(ValueError):
        calc("__import__('os').system('dir')")
    assert "2026-01-11" in date_calc(date="2026-01-01", days=10)
    call = extract_tool_call('<tool>{"name":"calc","args":{"expr":"1+1"}}</tool>')
    assert call == {"name": "calc", "args": {"expr": "1+1"}}
    assert extract_tool_call("普通回答，不用工具") is None


def test_key_masking_never_reveals_secret():
    key = "sk-test-1234567890abcdef"
    masked = LocalStore.mask_key(key)
    assert "****" in masked and key not in masked


def test_enqueue_never_waits_for_slow_extraction(tmp_path):
    """后台正在慢速抽取时，继续发消息入队仍必须毫秒级返回。"""
    class SlowLLM(SmartFakeLLM):
        def chat(self, prompt: str, max_tokens: int = 512) -> str:
            if "用户消息：" in prompt or "USER MESSAGE:" in prompt:
                time.sleep(0.8)
            return super().chat(prompt, max_tokens)

    agent = StudioAgent(llm=SlowLLM(), home=tmp_path, background=True)
    try:
        agent.add_user_session([{"role": "user", "content": "我的预算是 100 元"}], date="2026-01-01")
        time.sleep(0.2)   # 第一条已进入慢速抽取
        for i in range(4):
            t = time.perf_counter()
            agent.add_user_session([{"role": "user", "content": f"第 {i} 条新消息 {200 + i} 元"}],
                                   date="2026-01-02")
            assert (time.perf_counter() - t) < 0.2   # 绝不被抽取锁卡住
        assert agent.wait_idle(timeout=60)
    finally:
        agent.close()


def test_enqueue_is_nonblocking_and_restart_replays_without_model(tmp_path):
    fake = SmartFakeLLM()
    a1 = StudioAgent(llm=fake, home=tmp_path, background=True)
    t0 = time.perf_counter()
    a1.add_user_session([{"role": "user", "content": "我的通勤预算现在是 300 元"}],
                        date="2026-01-01", label="一月预算")
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0                     # 入队立即返回，不等抽取
    assert a1.wait_idle(timeout=60)
    a1.add_user_session([{"role": "user", "content": "我的通勤预算改成 500 元了"}],
                        date="2026-02-01", label="二月预算")
    assert a1.wait_idle(timeout=60)

    snap1 = a1.snapshot()
    assert snap1["stats"]["events"] >= 2
    assert snap1["stats"]["history"] >= 1    # 旧值被封存留档
    assert any(len(c["versions"]) >= 2 for c in snap1["chains"])
    a1.close()

    calls_before = fake.calls
    a2 = StudioAgent(llm=fake, home=tmp_path, background=False)
    assert fake.calls == calls_before        # 重放全部命中缓存，零模型调用
    assert a2.snapshot()["stats"]["events"] == snap1["stats"]["events"]
    # 持久化目录确实在 tmp_path 下，不在仓库目录
    assert (tmp_path / "sessions.json").exists()
    assert (tmp_path / "cache.json").exists()
    a2.close()


def test_chat_tool_loop_followup_and_auto_memorize(tmp_path):
    fake = SmartFakeLLM()
    agent = StudioAgent(llm=fake, home=tmp_path, background=True)
    evs = []
    r1 = agent.chat("帮我算一下 128*45 是多少", emit=evs.append)
    assert "5760" in r1["answer"]
    assert any(e.get("type") == "tool" and e["name"] == "calc" for e in evs)
    assert agent.wait_idle(timeout=60)
    assert len(agent.sessions) == 1           # 问答自动作为会话排进记忆

    evs2 = []
    agent.chat("通勤预算现在是多少？", emit=evs2.append)
    agent.wait_idle(timeout=60)
    # 助手的回答（“我记得你的事，放心。”）不得被当成用户事实写入记忆库
    facts = [e.fact for e in agent.mem._mem.store.events]
    assert not any("我记得你的事" in f for f in facts)
    evs3 = []
    agent.chat("以前呢？", emit=evs3.append)
    rec_ev = next(e for e in evs3 if e["type"] == "recall")
    assert rec_ev["data"]["rewritten"]         # 追问被改写成了独立问题
    agent.close()


def test_local_only_key_config_and_mask(tmp_path):
    store = LocalStore(tmp_path)
    store.save_config({"base_url": "https://api.example.com/v1",
                       "api_key": "sk-supersecret-123456", "model": "m"})
    assert LocalStore.mask_key(store.load_config()["api_key"]).find("supersecret") == -1


def test_web_server_static_status_and_sse(tmp_path):
    fake = SmartFakeLLM()
    agent = StudioAgent(llm=fake, home=tmp_path, background=True)
    server = make_server(agent, host="127.0.0.1", port=0)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        html = urllib.request.urlopen(base + "/", timeout=10).read().decode("utf-8")
        assert "记忆助手" in html
        st = json.loads(urllib.request.urlopen(base + "/api/status", timeout=10).read().decode("utf-8"))
        assert "stats" in st and "api_key" not in st      # 状态接口不含完整 key 字段

        # 未确认时拒绝清空
        req = urllib.request.Request(base + "/api/reset", data=b'{"confirm":false}',
                                     headers={"Content-Type": "application/json",
                                              "X-DIVE-Studio": "1"})
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req, timeout=10)
        assert e.value.code == 400

        # SSE 聊天流式事件
        req = urllib.request.Request(base + "/api/chat",
                                     data=json.dumps({"message": "帮我算一下 12*8"}).encode("utf-8"),
                                     headers={"Content-Type": "application/json",
                                              "Accept": "text/event-stream",
                                              "X-DIVE-Studio": "1"})
        raw = urllib.request.urlopen(req, timeout=60).read().decode("utf-8")
        types = [json.loads(line[6:])["type"] for line in raw.splitlines() if line.startswith("data:")]
        assert "recall" in types and "answer" in types and "done" in types
        agent.wait_idle(timeout=60)
    finally:
        server.shutdown()
        server.server_close()
        agent.close()
