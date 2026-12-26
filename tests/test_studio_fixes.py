"""针对外部实测报告的专项回归测试（全部离线，不联网、不调真实模型）。

覆盖报告指出的问题：
1. thinking 参数被严格 OpenAI 端点拒绝 → 自动去掉重试并记住，后续请求不再发送；
2. 换模型/换端点自动隔离缓存（不依赖 os.environ，.env 里的 FUSION_CACHE_NAMESPACE 也有效）；
3. cache.json 丢失 + 重启时模型未就绪导致重放失败 → 配好模型后按原顺序自动补回，不乱序；
4. 召回正确但 PREMISE CHECK 硬拒答话术误导模型 → 用户层剥离该段 + 拒答兜底复核；
5. compact 跨槽位误删无关历史版本（按 slot_id 分组）；
6. 记忆整理参数透传与持久化（重启后归档状态不复原）；
7. Web 服务 CSRF / DNS Rebinding 防护。
"""
from __future__ import annotations

import datetime as dt
import json
import pathlib
import threading
import time
import types
import urllib.error
import urllib.request

import pytest

from memory_studio import agent as agent_mod
from memory_studio.agent import StudioAgent, _strip_guard_blocks
from memory_studio.llm import StudioLLMClient
from memory_studio.web import make_server
from memory_sys.lifecycle import apply_lifecycle

from test_memory_studio import SmartFakeLLM


# ---------------------------------------------------------------- 1. thinking 参数

class _FakeHTTPError(Exception):
    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code


class _FakeCompletions:
    def __init__(self, mode: str = "reject_thinking"):
        self.mode = mode
        self.seen_extra: list = []
        self.seen_max_tokens: list = []

    def create(self, **kw):
        extra = kw.get("extra_body")
        self.seen_extra.append(extra)
        self.seen_max_tokens.append(kw["max_tokens"])
        if self.mode == "reject_thinking" and extra and "thinking" in extra:
            raise _FakeHTTPError(400, "Unrecognized request argument supplied: thinking")
        if self.mode == "reasoning_burn" and kw["max_tokens"] < 1000:
            # 推理模型烧光了小 max_tokens，返回空 content
            return types.SimpleNamespace(
                choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=""),
                                               finish_reason="length")], usage=None)
        return types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=types.SimpleNamespace(content="OK"),
                                           finish_reason="stop")], usage=None)


class _FakeOpenAI:
    last_completions: _FakeCompletions | None = None

    def __init__(self, **kw):
        self.chat = types.SimpleNamespace(completions=_FakeCompletions(self.mode))
        _FakeOpenAI.last_completions = self.chat.completions

    mode = "reject_thinking"


def test_thinking_param_auto_dropped_on_strict_openai_endpoint(monkeypatch):
    import openai
    _FakeOpenAI.mode = "reject_thinking"
    monkeypatch.setattr(openai, "OpenAI", _FakeOpenAI)

    c = StudioLLMClient("https://api.openai.com/v1", "sk-fake", "gpt-4o-mini")
    assert c.chat("hi", max_tokens=64) == "OK"
    comp = _FakeOpenAI.last_completions
    # 第一次试探带 thinking 被拒，第二次去掉后成功；第三次（后续调用）直接不带 thinking
    assert comp.seen_extra[0] == {"thinking": {"type": "disabled"}}
    assert comp.seen_extra[1] is None
    assert c.chat("hi again", max_tokens=64) == "OK"
    assert comp.seen_extra[-1] is None   # 后续请求不再重复撞 400


def test_reasoning_model_empty_reply_gets_headroom_retry(monkeypatch):
    import openai
    _FakeOpenAI.mode = "reasoning_burn"
    monkeypatch.setattr(openai, "OpenAI", _FakeOpenAI)

    c = StudioLLMClient("https://api.example.com/v1", "sk-fake", "deepseek-r1")
    assert c.chat("2+2=?", max_tokens=32) == "OK"
    comp = _FakeOpenAI.last_completions
    assert len(comp.seen_max_tokens) >= 2
    assert comp.seen_max_tokens[-1] > comp.seen_max_tokens[0]   # 预算已自动放大


# ---------------------------------------------------------------- 2. 缓存隔离

def test_cache_namespace_isolated_per_model_and_dotenv_read(tmp_path, monkeypatch):
    monkeypatch.delenv("FUSION_CACHE_NAMESPACE", raising=False)
    fake_a = SmartFakeLLM()
    fake_a.model = "model-A"
    fake_a.base_url = "https://a.example.com/v1"
    a = StudioAgent(llm=fake_a, home=tmp_path, background=False,
                    base_url="https://a.example.com/v1", model="model-A")
    try:
        ns_a = a.mem._mem.options.cache_namespace
        assert "model-A" in ns_a and "a.example.com" in ns_a
        # 用模型 A 写一条缓存条目
        key_probe = "same prompt text"
        out_a = a.mem._mem._cached(key_probe, lambda: "from-model-A", scope="parse")
        assert out_a == "from-model-A"

        fake_b = SmartFakeLLM()
        a.set_llm(fake_b, base_url="https://b.example.com/v1", model="model-B")
        ns_b = a.mem._mem.options.cache_namespace
        assert "model-B" in ns_b and ns_b != ns_a
        # 同一 prompt、同一 cache dict，B 不会命中 A 的缓存（会执行自己的 fn）
        called = []
        out_b = a.mem._mem._cached(key_probe, lambda: called.append(1) or "from-model-B", scope="parse")
        assert called == [1] and out_b == "from-model-B"
    finally:
        a.close()

    # .env 文件里写 FUSION_CACHE_NAMESPACE 也能生效（核心 load_env 不写 os.environ）
    (tmp_path / ".env").write_text("FUSION_CACHE_NAMESPACE=my-custom-ns\n", encoding="utf-8")
    monkeypatch.setattr(agent_mod, "ROOT", tmp_path)
    a2 = StudioAgent(llm=SmartFakeLLM(), home=tmp_path / "h2", background=False)
    try:
        assert "my-custom-ns" in a2.mem._mem.options.cache_namespace
    finally:
        a2.close()


# ---------------------------------------------------------------- 3. 重启重放失败可恢复

def test_replay_failure_recovers_in_order_after_set_llm(tmp_path):
    fake = SmartFakeLLM()
    a1 = StudioAgent(llm=fake, home=tmp_path, background=True)
    a1.add_user_session([{"role": "user", "content": "我的房租预算是 100 元"}], date="2026-01-01")
    a1.add_user_session([{"role": "user", "content": "我的房租预算是 200 元"}], date="2026-02-01")
    a1.add_user_session([{"role": "user", "content": "我的房租预算是 300 元"}], date="2026-03-01")
    assert a1.wait_idle(timeout=60)
    n_ev = a1.mem.stats()["events"]
    assert n_ev >= 3
    a1.close()

    # 模拟 cache.json 丢失
    (tmp_path / "cache.json").unlink()
    a2 = StudioAgent(llm=None, home=tmp_path, background=True)
    try:
        # 内存里没重放进去，但 sessions.json 完好
        assert a2.mem.stats()["events"] == 0
        assert len(a2.sessions) == 3
        time.sleep(0.3)
        assert a2.mem.stats()["events"] == 0   # 无模型时不空转乱写

        # 之后修好模型（不重启进程）
        a2.set_llm(SmartFakeLLM(), base_url="https://c.example.com/v1", model="m-c")
        assert a2.wait_idle(timeout=60), "配好模型后必须自动补写之前重放失败的会话"
        events = [e.fact for e in a2.mem._mem.store.events if e.status == "active"]
        assert any("300" in f for f in events), f"应补回全部历史会话，实际 active={events}"
        assert a2.snapshot()["stats"]["pending"] == 0
    finally:
        a2.close()


# ---------------------------------------------------------------- 4. 抗误拒

def test_strip_guard_blocks_removes_premise_check_keeps_ledger():
    ctx = ("[FACT MEMORY] all active facts:\n- 通勤预算 500 元\n\n"
           "[PREMISE CHECK] The following specific terms NEVER appear: budget.\n"
           "answer that the information provided is not enough\n\n"
           "[CURRENT-STATE LEDGER] slots:\n- 通勤预算 = 500 元")
    out = _strip_guard_blocks(ctx)
    assert "PREMISE CHECK" not in out and "not enough" not in out
    assert "通勤预算 500 元" in out and "CURRENT-STATE LEDGER" in out


class _PremiseSensitiveLLM(SmartFakeLLM):
    """模拟真实模型：只要上下文里出现 PREMISE CHECK 的硬拒答话术，就回答信息不足。"""

    def chat(self, prompt: str, max_tokens: int = 512) -> str:
        if "【长期记忆】" in prompt:
            if "information provided is not enough" in prompt or "NEVER appear" in prompt:
                return "抱歉，信息不足，我这边还没记录到。"
            return "你的通勤预算是 300 元。"
        return super().chat(prompt, max_tokens)


def test_premise_check_no_longer_fools_chat_model(tmp_path, monkeypatch):
    fake = _PremiseSensitiveLLM()
    a = StudioAgent(llm=fake, home=tmp_path, background=False)
    try:
        # 模拟检索上下文里带出了正确事实，但守卫段同时误判了前提
        real_recall = a.mem.recall

        def fake_recall(q, d):
            import dataclasses
            r = real_recall(q, d)
            return dataclasses.replace(
                r,
                context=("[FACT MEMORY]\n- 我的通勤预算是 300 元\n\n"
                         "[PREMISE CHECK] The following specific terms NEVER appear: 通勤预算.\n"
                         "answer that the information provided is not enough."),
                sections=["[FACT MEMORY]", "[PREMISE CHECK]"])

        monkeypatch.setattr(a.mem, "recall", fake_recall)
        out = a.chat("我的通勤预算多少？")
        assert "300" in out["answer"] and not a._is_non_answer(out["answer"])
    finally:
        a.close()


def test_non_answer_fallback_reviews_with_recalled_facts(tmp_path):
    class _FirstMissLLM(SmartFakeLLM):
        def chat(self, prompt: str, max_tokens: int = 512) -> str:
            if "【查到的记忆记录】" in prompt:
                assert "通勤预算" in prompt
                return "根据记录，你的通勤预算是 300 元。"
            if "【长期记忆】" in prompt:
                return "我这边还没记录到。"
            return super().chat(prompt, max_tokens)

    a = StudioAgent(llm=_FirstMissLLM(), home=tmp_path, background=False)
    try:
        a.add_user_session([{"role": "user", "content": "我的通勤预算是 300 元"}], date="2026-01-01")
        out = a.chat("我的通勤预算是多少？")
        assert "300" in out["answer"] and not a._is_non_answer(out["answer"])
    finally:
        a.close()


# ---------------------------------------------------------------- 5. compact 按槽位

def test_compact_does_not_archive_other_slot_history():
    base = dt.datetime(2026, 1, 1)
    def ev(tx, slot_id, fact, days):
        return types.SimpleNamespace(
            tx_seq=tx, slot_id=slot_id, subject="user", predicate="state",
            fact=fact, value=fact, amount=None, evidence=[1], status="superseded",
            stated_at=base + dt.timedelta(days=days),
            valid_from=base + dt.timedelta(days=days), valid_to=None,
        )
    e1 = ev(1, 10, "预算 100", 10)
    e2 = ev(2, 10, "预算 200", 20)
    other = ev(3, 20, "咖啡预算 30", 5)   # 同 subject/predicate，但属于另一个槽位，且时间更早
    cur1 = ev(4, 10, "预算 300", 30); cur1.status = "active"
    cur2 = ev(5, 20, "咖啡预算 50", 35); cur2.status = "active"
    store = types.SimpleNamespace(events=[e1, e2, other, cur1, cur2])

    rep = apply_lifecycle(store, now=dt.datetime(2026, 6, 1), compact_days=10)
    assert other.status == "superseded", "另一个槽位唯一的历史版本不能被 compact 误归档"
    assert e1.status == "archived", "同槽位较早的老版本应归档"
    assert e2.status == "superseded", "同槽位最近的一个老版本应保留供查历史"
    assert rep["counts"]["compact"] == 1


# ---------------------------------------------------------------- 6. 整理持久化

def test_forget_policy_persists_across_restart(tmp_path):
    fake = SmartFakeLLM()
    a1 = StudioAgent(llm=fake, home=tmp_path, background=False)
    for i, d in enumerate(["2026-01-01", "2026-02-01", "2026-03-01"]):
        a1.add_user_session([{"role": "user", "content": f"我的预算现在是 {100 + i * 100} 元"}], date=d)
    # 预算 100→200→300 产生至少 2 个 superseded 历史版本；capacity=2 也会归档超出当前有效数的低分记忆
    rep = a1.run_forget(compact_days=0, capacity=1)
    assert (tmp_path / "forget_policy.json").exists()
    arch_before = sum(1 for e in a1.mem._mem.store.events if e.status == "archived")
    act_before = sum(1 for e in a1.mem._mem.store.events if e.status == "active")
    assert arch_before >= 1 and act_before == 1
    a1.close()

    a2 = StudioAgent(llm=SmartFakeLLM(), home=tmp_path, background=False)
    try:
        arch_after = sum(1 for e in a2.mem._mem.store.events if e.status == "archived")
        act_after = sum(1 for e in a2.mem._mem.store.events if e.status == "active")
        assert (arch_after, act_after) == (arch_before, act_before), "重启后整理结果不能复原"
    finally:
        a2.close()


# ---------------------------------------------------------------- 7. CSRF / Host 防护

def test_web_csrf_and_dns_rebinding_protection(tmp_path):
    agent = StudioAgent(llm=SmartFakeLLM(), home=tmp_path, background=False)
    server = make_server(agent, host="127.0.0.1", port=0)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"

    def post(path, data=b"{}", headers=None, host=None):
        h = {"Content-Type": "application/json", "X-DIVE-Studio": "1"}
        h.update(headers or {})
        if host is not None:
            h["Host"] = host
        req = urllib.request.Request(base + path, data=data, headers=h)
        try:
            r = urllib.request.urlopen(req, timeout=10)
            return r.status, r.headers
        except urllib.error.HTTPError as e:
            return e.code, e.headers

    try:
        # 1) 不带自定义头 → 403
        code, _ = post("/api/reset", headers={"X-DIVE-Studio": ""})
        assert code == 403
        # 2) 跨站简单请求 content-type text/plain → 415
        code, _ = post("/api/reset", headers={"Content-Type": "text/plain"})
        assert code == 415
        # 3) 跨站 Origin → 403
        code, _ = post("/api/reset", headers={"Origin": "https://evil.example.com"})
        assert code == 403
        # 4) 跨站 Origin（端口不同）→ 403
        code, _ = post("/api/chat", data=b'{"message":"hi"}', headers={"Origin": "http://127.0.0.1:9999"})
        assert code == 403
        # 5) 伪造 Host（DNS Rebinding）→ GET/POST 都 403
        code, _ = post("/api/reset", host="evil.example.com")
        assert code == 403
        req_get = urllib.request.Request(base + "/api/memory", headers={"Host": "evil.example.com"})
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req_get, timeout=10)
        assert e.value.code == 403
        # 6) 合法同源请求 → 200，并带安全响应头
        code, hdrs = post("/api/demo", b"{}",
                          headers={"Origin": f"http://127.0.0.1:{port}"})
        assert code == 200
        assert hdrs.get("X-Frame-Options") == "DENY"
        assert hdrs.get("X-Content-Type-Options") == "nosniff"
    finally:
        server.shutdown()
        server.server_close()
        agent.close()
