"""StudioAgent —— 面向用户的“记忆智能体”编排层（只调用核心公开接口）。

做四件核心门面不替你做的事：
1. 重启不忘：原始会话**写前落盘**（sessions.json），重启**按原始顺序**重放（命中缓存则零调用）；
   缓存丢失或模型暂不可用时停住等待，`set_llm` 配好模型后自动按序补写，绝不丢记忆；
2. 聊天不卡：抽取/关系判定放到**后台单线程**里跑，元数据锁与记忆库锁分离，发消息毫秒级入队；
3. 多轮与智能体感：追问改写 + 自动召回长期记忆 + 本地小工具多步执行 + 日常对话抗误拒；
4. 可视化数据：`snapshot()` 把版本链、时间线、统计整理成前端好画的结构。

缓存隔离：按「端点 host + 模型名」自动生成 cache_namespace（并叠加用户在环境变量或 .env 里
设置的 FUSION_CACHE_NAMESPACE），换模型/换端点不会串用旧抽取缓存。
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import os
import pathlib
import re
import threading
import time
from typing import Any, Callable
from urllib.parse import urlparse

from .config import LocalStore
from .demo_data import DEMO_SESSIONS
from .tools import TOOLS, extract_tool_call, run_tool

ROOT = pathlib.Path(__file__).resolve().parent.parent

SYSTEM_PROMPT = """你是一个有长期记忆的个人 AI 助手，说话自然、简洁、像朋友一样。
规则：
1. 回答时参考下面的「长期记忆」。里面可能已经包含事实算好的结果与台账（CURRENT VALUE 为当前有效值）。问“现在”用当前有效值，问“以前”用历史值，不要把旧值当成现在的值。
2. **以长期记忆里列出的具体事实、状态台账和用户原话为准**：只要里面有相关事实或对话原话，就基于它直接、如实地回答（可以自然转述，不要求字面一模一样）。只有完全找不到任何相关事实时，才坦诚说“我这边还没记录到”并引导用户补充，不要编造。
3. 用户告诉你新事实、喜好或计划时，不需要你手动保存，系统会自动在后台记入长期记忆；你可以简短自然地确认一句。
4. 你可以使用本地小工具。需要时只输出一行（不要任何其他文字）：
   <tool>{{"name": "工具名", "args": {{...}}}}</tool>
   可用工具：
{tools_desc}
   非必要不调用工具；算数请用 calc 而不是心算，日期推算用 date_calc。

{context_block}"""

# 看起来像“拒答 / 信息不足”的回答特征（用于触发一次基于候选事实的复核重答）
_NON_ANSWER_HINTS = (
    "还没记录", "没有记录", "未记录", "信息不足", "信息不够", "资料不足", "资料里没",
    "没有提到", "未提及", "没提到", "无法确定", "无法从", "查不到", "找不到相关",
    "不知道你的", "not enough", "not mentioned", "no information", "don't have any",
    "do not have any", "no record", "couldn't find", "could not find",
)


def _today() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d")


def _fmt(dt_obj) -> str:
    if dt_obj is None:
        return ""
    return dt_obj.strftime("%Y-%m-%d") if hasattr(dt_obj, "strftime") else str(dt_obj)[:10]


def _strip_guard_blocks(ctx: str) -> str:
    """面向日常对话净化检索上下文：只去掉评测专用的硬拒答段 [PREMISE CHECK]。

    该段末尾硬编码了「answer that the information provided is not enough」，且按词面是否
    逐字出现来判假前提——日常口语转述时极易误伤（事实已在上下文里仍让模型拒答）。
    核心 read_path / 评测路径完全不动，这里只处理传给对话模型的字符串。
    """
    if not ctx:
        return ""
    parts = [p for p in ctx.split("\n\n") if p.strip()]
    kept = [p for p in parts if not p.lstrip().startswith("[PREMISE CHECK]")]
    return "\n\n".join(kept)


def _candidate_texts(rec) -> list[str]:
    out: list[str] = []
    for c in (getattr(rec, "candidates", None) or [])[:12]:
        txt = getattr(c, "fact", None) or (c.get("fact") if isinstance(c, dict) else None)
        if txt is None and isinstance(c, (tuple, list)) and c:
            txt = getattr(c[0], "fact", None) or str(c[0])
        if txt:
            out.append(str(txt))
    return out


class StudioAgent:
    def __init__(self, llm: Any = None, *, home: pathlib.Path | str | None = None,
                 background: bool = True, cache_namespace: str = "",
                 base_url: str = "", model: str = ""):
        self.store_fs = LocalStore(pathlib.Path(home) if home else None)
        self.llm = llm
        self._lock = threading.RLock()       # 只保护记忆库 store 读写
        self._meta_lock = threading.RLock()  # 保护会话登记与载入游标（不被抽取阻塞）
        self._cond = threading.Condition(self._meta_lock)
        self._closed = False
        self._gen = 0   # 记忆代次：reset_all 自增，作废在途的旧写入任务

        cfg = self.store_fs.load_config()
        self._base_url = base_url or getattr(llm, "base_url", "") or cfg.get("base_url", "")
        self._model = model or getattr(llm, "model", "") or cfg.get("model", "")
        self._ns_extra = (cache_namespace or "").strip()
        self._forget_policy: dict = dict(self.store_fs.load_forget_policy() or {})

        self._loaded: set[int] = set()   # 已写入“当前内存记忆库”的会话下标（绝不落盘！）
        self._next_to_load = 0           # 保序游标：严格按会话顺序写库，避免旧值后写盖新值

        from memory_sys import Memory
        self.mem = Memory(llm=llm, cache=self.store_fs.load_cache(),
                          cache_path=str(self.store_fs.cache_path),
                          options=self._runtime_options())
        self.conv = None
        self.sessions: list[dict] = self.store_fs.load_sessions()
        self.chat_log: list[dict] = self.store_fs.load_chat()

        # 启动先做同步快速重放：缓存命中时零模型调用秒恢复；
        # 一旦遇到缓存未命中/模型未配好立即停下，留给后台或 set_llm 按原顺序补写。
        for i in range(len(self.sessions)):
            if not self._write_one(i):
                break

        self._sync_conv_history()
        self._bg_enabled = background
        self._last_snapshot = None
        self._thread = (threading.Thread(target=self._worker, name="dive-memory-writer",
                                         daemon=True) if background else None)
        self.snapshot()   # 预热一帧快照缓存，后台写进行中也能立即响应界面刷新
        if self._thread is not None:
            self._thread.start()

    # ------------------------------------------------------------------
    # 配置与生命周期
    # ------------------------------------------------------------------

    @staticmethod
    def _dotenv_cache_ns() -> str:
        """让用户写在项目 .env 里的 FUSION_CACHE_NAMESPACE 也能生效（核心 load_env 不写 os.environ）。"""
        p = ROOT / ".env"
        try:
            if p.exists():
                for line in p.read_text(encoding="utf-8").splitlines():
                    s = line.strip()
                    if s.startswith("FUSION_CACHE_NAMESPACE="):
                        return s.split("=", 1)[1].strip().strip('"').strip("'")
        except OSError:
            pass
        return ""

    def _cache_namespace(self) -> str:
        user_ns = os.environ.get("FUSION_CACHE_NAMESPACE", "").strip() or self._dotenv_cache_ns()
        host = urlparse(self._base_url).netloc if self._base_url else ""
        if not host and self._base_url:
            host = self._base_url.split("/")[0]
        auto = f"studio|{host or 'local'}|{self._model or 'default'}"
        return "|".join(x for x in (user_ns, self._ns_extra, auto) if x)

    def _runtime_options(self):
        from memory_sys.options import RuntimeOptions
        base = RuntimeOptions.from_env()
        return dataclasses.replace(base, cache_namespace=self._cache_namespace())

    def set_llm(self, llm: Any, *, base_url: str = "", model: str = "") -> None:
        """运行时换模型 / 换 key：不丢已有记忆；切换缓存命名空间隔离旧模型缓存，并唤醒补写缺失记忆。"""
        with self._lock:
            self.llm = llm
            self._base_url = base_url or self._base_url or getattr(llm, "base_url", "") or ""
            self._model = model or self._model or getattr(llm, "model", "") or ""
            self.mem._llm = llm
            self.mem._mem.client = llm
            self.mem._mem.options = self._runtime_options()
            self._sync_conv_history()
            cfg = self.store_fs.load_config()
            if llm is not None:
                cfg["has_key"] = True
            if self._base_url:
                cfg["base_url"] = self._base_url
            if self._model:
                cfg["model"] = self._model
            self.store_fs.save_config(cfg)
        # 唤醒后台 worker：从卡住的下标开始按序补写所有尚未载入内存的会话
        self._wake()

    def _sync_conv_history(self) -> None:
        from memory_sys import ConversationalMemory
        if self.llm is None:
            self.conv = None
            return
        self.conv = ConversationalMemory(self.mem, self.llm)
        for turn in self.chat_log[-6:]:
            self.conv.history.append({"role": "user", "content": turn["user"]})
            self.conv.history.append({"role": "assistant", "content": turn["assistant"]})

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=10)

    def _wake(self) -> None:
        with self._cond:
            self._cond.notify_all()

    def _pending_count(self) -> int:
        with self._meta_lock:
            return len(self.sessions) - len(self._loaded)

    def wait_idle(self, timeout: float = 120.0) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self._pending_count() == 0:
                # 再确认后台没有正卡在 add_session 里的写入
                if self._lock.acquire(blocking=False):
                    try:
                        if self._pending_count() == 0:
                            return True
                    finally:
                        self._lock.release()
            time.sleep(0.05)
        return False

    # ------------------------------------------------------------------
    # 后台写入与持久化（严格保序 + 缓存丢失/模型缺失后可恢复）
    # ------------------------------------------------------------------

    def add_user_session(self, turns: list[dict], date: str | None = None,
                         label: str = "", user_only: bool = False) -> int:
        """把一段会话写前落盘并排队整理。只操作 `_meta_lock`，不被后台抽取阻塞。

        `user_only=True` 时只把用户的话交给抽取，避免助手复述回流污染版本链。
        """
        stamp = date or _today()
        clean_turns = ([t for t in turns if t.get("role") == "user"] or turns) if user_only else turns
        with self._meta_lock:
            entry = {"date": stamp, "label": label or f"记录 {_today()}",
                     "turns": clean_turns, "stored": True}   # stored=True 仅表示已落盘持久化
            self.sessions.append(entry)
            self.store_fs.save_sessions(self.sessions)
            idx = len(self.sessions) - 1
        if self._bg_enabled:
            self._wake()
        else:
            # 同步模式也严格按 _next_to_load 顺序写，不跳过前面尚未写入的会话
            while self._next_to_load < len(self.sessions):
                if not self._write_one(self._next_to_load):
                    break
        return idx

    def load_demo(self) -> int:
        added = 0
        for item in DEMO_SESSIONS:
            self.add_user_session(item["turns"], date=item["date"],
                                  label=item["label"], user_only=True)
            added += 1
        return added

    def _worker(self) -> None:
        backoff = 15.0
        while True:
            with self._cond:
                if self._closed:
                    return
                idx = self._next_to_load
                if idx >= len(self.sessions):
                    self._cond.wait(timeout=60.0)
                    continue
            ok = self._write_one(idx)
            if ok:
                backoff = 15.0
                continue
            # 失败（模型未配 / 限流 / 网络异常）：按序停在当前下标，绝不跳过它写后面的会话
            with self._cond:
                if self._closed:
                    return
                self._cond.wait(timeout=backoff)
            backoff = min(backoff * 2, 120.0)   # 15s → 30s → 60s → 120s 封顶

    def _write_one(self, idx: int) -> bool:
        with self._meta_lock:
            if idx in self._loaded:
                return True
            if idx >= len(self.sessions):
                return True
            g = self._gen
            entry = self.sessions[idx]
            turns = entry["turns"]
            date = entry["date"]
        with self._lock:
            # 拿到记忆库锁后再核对一次代次：若期间执行过 reset_all，本次结果作废不写回
            with self._meta_lock:
                if g != self._gen or idx >= len(self.sessions) or self.sessions[idx] is not entry:
                    return True
            try:
                before = self.mem.stats()["events"]
                self.mem.add_session(turns, date)
                self._apply_forget_policy_locked()
                self.mem.save_cache()
                added = self.mem.stats()["events"] - before
            except Exception:  # noqa: BLE001 - 模型未配置、401/402、限流或缓存未命中
                return False
        with self._meta_lock:
            if g != self._gen:
                return True
            self._loaded.add(idx)
            entry["added_events"] = added
            while self._next_to_load in self._loaded:
                self._next_to_load += 1
            return True

    # ------------------------------------------------------------------
    # 智能体对话（供 Web SSE 或脚本调用）
    # ------------------------------------------------------------------

    def chat(self, message: str, emit: Callable[[dict], None] | None = None,
             *, today: str | None = None) -> dict:
        message = (message or "").strip()
        if not message:
            raise ValueError("消息不能为空")
        if self.llm is None:
            raise RuntimeError("还没配置模型 Key，请先在右上角「模型设置」里填入 Key")

        emit = emit or (lambda e: None)
        day = today or _today()

        emit({"type": "status", "text": "正在回想和你有关的记忆…"})
        resolved = message
        if self.conv is not None and self.conv.history and self._looks_like_followup(message):
            try:
                cand_res = self.conv.resolve(message)
                # 过滤退化改写（例如思考挤占预算后只剩「以前的」这类不完整残句）
                if len(cand_res) >= 4 and not cand_res.endswith(("的", "呢", "了")):
                    resolved = cand_res
            except Exception:  # noqa: BLE001 - 改写失败就按原问题查，不影响回答
                resolved = message
        if resolved != message:
            emit({"type": "status", "text": f"我把这句追问理解成了：「{resolved}」"})

        rec = self.mem.recall(resolved, day)
        facts = self._recall_highlights(resolved, rec)
        emit({"type": "recall", "data": {
            "rewritten": resolved if resolved != message else "",
            "matched": len(rec.candidates),
            "sections": self._human_sections(rec.sections),
            "highlights": facts,
        }})

        tools_desc = "\n".join(f"   - {n}: {d}" for n, (_, d) in TOOLS.items())
        ctx_clean = _strip_guard_blocks(rec.context)
        context_block = (f"今天日期：{day}\n\n【长期记忆】\n{ctx_clean}"
                         if ctx_clean.strip() else f"今天日期：{day}\n\n（长期记忆暂时为空）")
        sys_prompt = SYSTEM_PROMPT.format(tools_desc=tools_desc,
                                          context_block=context_block)
        with self._meta_lock:
            recent_turns = list(self.chat_log[-4:])
        recent = "\n".join(f"用户：{t['user']}\n助手：{t['assistant']}" for t in recent_turns)
        conv_block = f"\n【最近对话】\n{recent}\n" if recent else ""
        prompt = f"{sys_prompt}{conv_block}\n用户：{message}\n助手："

        answer = ""
        for step in range(4):
            raw = str(self.llm.chat(prompt, max_tokens=600) or "").strip()
            call = extract_tool_call(raw)
            if not call or step == 3:
                answer = self._clean_answer(raw)
                break
            emit({"type": "tool", "name": call["name"],
                  "label": self._tool_label(call["name"]), "args": call["args"]})
            result = run_tool(call["name"], call["args"], agent=self)
            emit({"type": "tool_result", "name": call["name"], "result": result})
            prompt += (f"{raw}\n工具返回：{result}\n"
                       f"请基于工具返回继续回答用户（需要另一个工具时可再次输出 <tool>）。\n助手：")

        # 抗误拒兜底：明明库里有记忆/召回到了候选，模型却回了“信息不足/没记录到” → 复核一次
        if self._is_non_answer(answer) and (facts or _candidate_texts(rec)):
            backup = self._review_with_facts(message, resolved, facts, rec)
            if backup and not self._is_non_answer(backup):
                answer = backup

        if not answer:
            answer = "抱歉，我刚刚没能组织好回答，你可以再问一次吗？"

        with self._meta_lock:
            self.chat_log.append({"user": message, "assistant": answer, "date": day})
            self.store_fs.save_chat(self.chat_log)
        self._sync_conv_history_tail()
        # 只把用户这一轮的话写前落盘（不写助手复述，避免回声污染版本链）
        self.add_user_session(
            [{"role": "user", "content": message}],
            date=day, label=f"对话 · {message[:16]}", user_only=True)

        result = {"answer": answer, "resolved": resolved, "highlights": facts,
                  "stats": self.snapshot()["stats"]}
        emit({"type": "answer", "data": result})
        emit({"type": "done", "stats": result["stats"]})
        return result

    @staticmethod
    def _is_non_answer(text: str) -> bool:
        low = (text or "").lower()
        return any(h in low for h in _NON_ANSWER_HINTS)

    def _review_with_facts(self, message: str, resolved: str,
                           facts: list[str], rec) -> str:
        """第一次回答像误拒时，把命中的原始事实/候选直接摆给模型复核一次（不再带守卫话术）。"""
        cand = _candidate_texts(rec)
        merged = list(dict.fromkeys(list(facts) + cand))[:10]
        lines = "\n".join(f"- {f}" for f in merged if f)
        if not lines.strip():
            return ""
        prompt = (
            "下面是从我的长期记忆里查到的相关记录。请直接根据这些记录回答用户的问题"
            "（问现在用最新值，问以前用历史值；可以结合常识把口语问题理解到位）。"
            "只有当这些记录确实和问题完全无关时，才回答“我这边还没记录到”。\n\n"
            f"【查到的记忆记录】\n{lines}\n\n"
            f"【用户问题】{message}" + (f"（检索理解：{resolved}）" if resolved != message else "") + "\n"
            "【你的回答】")
        try:
            return self._clean_answer(str(self.llm.chat(prompt, max_tokens=500) or ""))
        except Exception:  # noqa: BLE001
            return ""

    @staticmethod
    def _looks_like_followup(message: str) -> bool:
        """只有像追问/指代的话才额外花一次模型调用做改写，自包含的问题直接查（省 3–5 秒）。"""
        s = (message or "").strip()
        if len(s) > 20:
            return False
        return any(m in s for m in ("呢", "它", "他", "她", "这个", "那个", "这", "那",
                                    "之前", "以前", "后来", "还有"))

    def _sync_conv_history_tail(self) -> None:
        with self._meta_lock:
            log = list(self.chat_log)
        if self.conv is not None and log:
            last = log[-1]
            self.conv.history.append({"role": "user", "content": last["user"]})
            self.conv.history.append({"role": "assistant", "content": last["assistant"]})
            if len(self.conv.history) > 24:
                del self.conv.history[:-24]

    @staticmethod
    def _clean_answer(text: str) -> str:
        return re.sub(r"<tool>.*?</tool>", "", text, flags=re.S).strip()

    @staticmethod
    def _tool_label(name: str) -> str:
        return {"calc": "算了一下数", "now": "查了一下时间",
                "date_calc": "推算了日期", "memory_lookup": "翻了翻长期记忆"}.get(name, name)

    @staticmethod
    def _human_sections(sections) -> list[str]:
        labels = []
        for s in sections or ():
            head = str(s).split("]")[0].strip("[ ")
            mapping = {"DETERMINISTIC QUERY RESULT": "直接计算结果",
                       "RELEVANT EXCERPTS": "相关对话原话",
                       "CURRENT-STATE LEDGER": "最新状态台账",
                       "PREFERENCES & OPINIONS": "你的喜好",
                       "FACT MEMORY": "事实记忆",
                       "USER STATEMENTS": "你说过的原话",
                       "PREMISE CHECK": "前提核查"}
            labels.append(mapping.get(head, head))
        return labels

    def _recall_highlights(self, question: str, rec) -> list[str]:
        """挑最多 5 条真正和本次问题相关的事实，用普通人看得懂的话展示。"""
        events = list(self.mem._mem.store.events)
        active = [e for e in events if e.status == "active"]
        tokens = [w.lower() for w in re.findall(r"[A-Za-z0-9]{3,}", question.lower())]
        stop = {"what", "the", "and", "did", "how", "many", "much", "are", "was", "were",
                "have", "has", "had", "for", "with", "you", "your", "now", "before", "when"}
        tokens = [t for t in tokens if t not in stop]
        zh = re.findall(r"[一-龥]{2,}", question)
        for seg in zh:
            for i in range(len(seg) - 1):
                tokens.append(seg[i:i + 2])

        def score(e):
            f = (e.fact + " " + str(e.subject)).lower()
            return sum(1 for t in set(tokens) if t in f)

        ranked = sorted(active, key=lambda e: (score(e), -e.tx_seq), reverse=True)
        picked = []
        for e in ranked:
            if tokens and score(e) == 0 and len(picked) >= 1:
                continue
            picked.append(e.fact)
            if len(picked) >= 5:
                break
        ledger_cur = [e for e in active if e.slot_id is not None]
        cur_texts = {e.fact for e in ledger_cur[:20]}
        return list(dict.fromkeys(picked))[:5] or list(dict.fromkeys(list(cur_texts)[:3]))

    def lookup_facts(self, query: str) -> str:
        with self._lock:
            events = [e for e in self.mem._mem.store.events]
        toks = [t.lower() for t in re.findall(r"[A-Za-z0-9]{3,}|[一-龥]{2,}", query or "")]
        if not toks:
            return "没给出有效的检索关键词"
        scored = []
        for e in events:
            if e.status not in ("active", "superseded"):
                continue
            hay = e.fact.lower()
            s = sum(1 for t in toks if t in hay)
            if s:
                scored.append((s, e.status == "active", e.tx_seq, e))
        scored.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
        if not scored:
            return "长期记忆里没找到和这些关键词相关的事实"
        lines = []
        for _s, _act, _tx, e in scored[:8]:
            tag = "现行" if e.status == "active" else "历史"
            lines.append(f"[{tag} | 生效 {_fmt(e.valid_from)}] {e.fact}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # 记忆可视化快照（不含模型原文提示词，只给人看的数据）
    # ------------------------------------------------------------------

    def snapshot(self) -> dict:
        locked = self._lock.acquire(blocking=False)
        if not locked:
            if getattr(self, "_last_snapshot", None) is not None:
                return self._last_snapshot
            self._lock.acquire()
        try:
            store = self.mem._mem.store
            st = dict(self.mem.stats())
            events = list(store.events)
            pending = self._pending_count()
            active_n = sum(1 for e in events if e.status == "active")
            categories: dict[str, int] = {}
            by_slot: dict[int, list] = {}
            for e in events:
                categories[e.category or "other"] = categories.get(e.category or "other", 0) + 1
                by_slot.setdefault(e.slot_id if e.slot_id is not None else -e.tx_seq, []).append(e)

            chains = []
            for sid, evs in by_slot.items():
                evs = sorted(evs, key=lambda x: (x.valid_from or x.stated_at, x.tx_seq))
                chains.append({
                    "slot_id": sid,
                    "current": next((v.fact for v in reversed(evs) if v.status == "active"), evs[-1].fact),
                    "has_history": len({v.fact for v in evs}) > 1 or any(v.status != "active" for v in evs),
                    "versions": [{
                        "tx_seq": v.tx_seq, "status": v.status, "fact": v.fact,
                        "valid_from": _fmt(v.valid_from), "valid_to": _fmt(v.valid_to),
                        "stated_at": _fmt(v.stated_at),
                    } for v in evs],
                })
            evolving = [c for c in chains if c["has_history"]]
            evolving.sort(key=lambda c: (-len(c["versions"]), c["slot_id"]))

            timeline = sorted(({
                "slot_id": e.slot_id, "fact": e.fact, "status": e.status,
                "valid_from": _fmt(e.valid_from), "valid_to": _fmt(e.valid_to),
                "stated_at": _fmt(e.stated_at),
            } for e in events), key=lambda x: (x["valid_from"] or x["stated_at"], x["stated_at"]),
                              reverse=True)

            with self._meta_lock:
                recent_sessions = [{"label": s.get("label", ""), "date": s["date"],
                                    "stored": i in self._loaded}
                                   for i, s in list(enumerate(self.sessions))[-8:]][::-1]
            out = {
                "stats": {
                    "events": st["events"], "active": active_n,
                    "history": max(0, st["events"] - active_n),
                    "evidence": st["evidence"], "sessions": len(self.sessions),
                    "superseded": st.get("superseded", 0),
                    "merged": st.get("merged", 0), "pending": pending,
                    "backend_sessions": st.get("sessions", 0),
                },
                "chains": evolving[:10],
                "all_chains": sorted(chains, key=lambda c: -c["slot_id"])[:60],
                "timeline": timeline[:200],
                "categories": categories,
                "recent_sessions": recent_sessions,
            }
            self._last_snapshot = out
            return out
        finally:
            self._lock.release()

    # ------------------------------------------------------------------
    # 记忆整理（软归档 + 策略持久化：重启后不复原）
    # ------------------------------------------------------------------

    def _apply_forget_policy_locked(self) -> None:
        """在持有 `self._lock` 时调用：重放用户保存过的整理策略（幂等）。"""
        if not self._forget_policy:
            return
        try:
            self.mem.forget(**self._forget_policy)
        except Exception:  # noqa: BLE001 - 整理失败不影响记忆写入本身
            pass

    def run_forget(self, ttl_days: int | None = None,
                   capacity: int | None = None,
                   compact_days: int | None = None) -> dict:
        """执行一次软归档，并把生效策略持久化（重启重放后自动再次应用，不会复原）。"""
        policy: dict[str, int] = {}
        if ttl_days is not None:
            policy["ttl_days"] = max(0, int(ttl_days))
        if capacity is not None:
            policy["capacity"] = max(1, int(capacity))
        if compact_days is not None:
            policy["compact_days"] = max(0, int(compact_days))
        with self._lock:
            rep = self.mem.forget(**policy) if policy else {"archived": [], "counts": {}}
            if policy:
                # 持久化最新选择的策略集合（与用户本次选择一致）
                self._forget_policy = dict(policy)
                self.store_fs.save_forget_policy(self._forget_policy)
        facts = [str(a.get("fact", "")) for a in rep.get("archived", [])[:8]]
        return {"archived": len(rep.get("archived", [])),
                "archived_facts": facts,
                "policy": dict(policy),
                "counts": rep.get("counts", {}), "stats": self.snapshot()["stats"]}

    def reset_all(self) -> None:
        """清空当前记忆与对话。采用代次自增作废在途任务，后台线程继续服务下一轮记忆。"""
        with self._cond:
            self._gen += 1
            self.sessions = []
            self.chat_log = []
            self._loaded = set()
            self._next_to_load = 0
            self._forget_policy = {}
            self.store_fs.clear_memory_files()
            if self.conv is not None:
                self.conv.clear_history()
            self._last_snapshot = None
            self._cond.notify_all()
        with self._lock:
            # 与正在执行的写库互斥；代次已先加一，旧任务醒来后不会再写入
            self.mem.reset()
        self._last_snapshot = None
        self.snapshot()
