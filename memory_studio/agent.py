"""StudioAgent —— 面向用户的“记忆智能体”编排层（不改核心一行代码）。

做四件核心门面不替你做的事：
1. 重启不忘：原始会话**写前落盘**（sessions.json），重启按序重放（命中缓存则零调用）；
2. 聊天不卡：抽取/关系判定放到**后台单线程**队列里跑，用户发消息立刻得到回答；
3. 多轮与智能体感：追问改写（ConversationalMemory）+ 自动召回长期记忆 + 本地小工具多步执行；
4. 可视化数据：`snapshot()` 把版本链、时间线、统计整理成前端好画的结构。
"""
from __future__ import annotations

import datetime as dt
import json
import pathlib
import queue
import threading
import time
from typing import Any, Callable

from .config import LocalStore
from .demo_data import DEMO_SESSIONS
from .tools import TOOLS, extract_tool_call, run_tool

SYSTEM_PROMPT = """你是一个有长期记忆的个人 AI 助手，说话自然、简洁、像朋友一样。
规则：
1. 回答时参考下面的「长期记忆」。里面可能已经包含事实算好的结果（如现值、某时刻值）与台账（CURRENT VALUE 为当前有效值）。问“现在”用当前有效值，问“以前”用历史值，不要把旧值当成现在的值。
2. 如果记忆不足以回答私人问题，坦诚说“我这边还没记录到”，并引导用户告诉你，不要编造。
3. 用户告诉你新事实、喜好或计划时，不需要你手动保存，系统会自动在后台记入长期记忆；你可以简短自然地确认一句。
4. 你可以使用本地小工具。需要时只输出一行（不要任何其他文字）：
   <tool>{{"name": "工具名", "args": {{...}}}}</tool>
   可用工具：
{tools_desc}
   非必要不调用工具；算数请用 calc 而不是心算，日期推算用 date_calc。

{context_block}"""


def _today() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d")


def _fmt(dt_obj) -> str:
    if dt_obj is None:
        return ""
    return dt_obj.strftime("%Y-%m-%d") if hasattr(dt_obj, "strftime") else str(dt_obj)[:10]


class StudioAgent:
    def __init__(self, llm: Any = None, *, home: pathlib.Path | str | None = None,
                 background: bool = True):
        self.store_fs = LocalStore(pathlib.Path(home) if home else None)
        self.llm = llm
        self._lock = threading.RLock()       # 只保护记忆库 store 读写
        self._meta_lock = threading.RLock()  # 只保护队列/会话登记元数据（不被抽取阻塞）
        self._q: queue.Queue = queue.Queue()
        self._queued: set[int] = set()
        self._closed = False

        from memory_sys import Memory  # 只经公开门面
        self.mem = Memory(llm=llm, cache=self.store_fs.load_cache(),
                          cache_path=str(self.store_fs.cache_path))
        self.conv = None
        self.sessions: list[dict] = self.store_fs.load_sessions()
        self.chat_log: list[dict] = self.store_fs.load_chat()

        # 启动重放：已落盘的原始会话按序写回内存（命中缓存 → 零模型调用）
        for i in range(len(self.sessions)):
            if self.sessions[i].get("stored"):
                # 上次正常写完的会话，重放时仍会再次调用 write()，所以直接重放即可
                pass
            ok = self._write_session(i, from_replay=True)
            if not ok:
                break

        self._sync_conv_history()
        self._thread = threading.Thread(target=self._worker, name="dive-memory-writer",
                                        daemon=True) if background else None
        self._bg_enabled = background
        self.snapshot()   # 预热一帧快照缓存，后台写进行中也能立即响应界面刷新
        if self._thread is not None:
            self._thread.start()
            self._enqueue_unstored()

    # ------------------------------------------------------------------
    # 配置与生命周期
    # ------------------------------------------------------------------

    def set_llm(self, llm: Any, *, base_url: str = "", model: str = "") -> None:
        """运行时换模型 / 换 key：不丢已有记忆，也不用重建记忆库。"""
        with self._lock:
            self.llm = llm
            self.mem._llm = llm
            self.mem._mem.client = llm
            self._sync_conv_history()
            cfg = self.store_fs.load_config()
            cfg.update({"has_key": True})
            if base_url:
                cfg["base_url"] = base_url
            if model:
                cfg["model"] = model
            self.store_fs.save_config(cfg)
        self._enqueue_unstored()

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
        self._closed = True
        if self._thread is not None:
            self._q.put(None)
            self._thread.join(timeout=10)

    def wait_idle(self, timeout: float = 120.0) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self._meta_lock:
                pending = sum(1 for s in self.sessions if not s.get("stored"))
            if pending == 0 and self._q.empty():
                # 再确认后台没有正卡在 add_session 里的写入
                if self._lock.acquire(blocking=False):
                    try:
                        with self._meta_lock:
                            still = sum(1 for s in self.sessions if not s.get("stored"))
                        if still == 0 and self._q.empty():
                            return True
                    finally:
                        self._lock.release()
            time.sleep(0.05)
        return False

    # ------------------------------------------------------------------
    # 后台写入与持久化
    # ------------------------------------------------------------------

    def add_user_session(self, turns: list[dict], date: str | None = None,
                         label: str = "", user_only: bool = False) -> int:
        """把一段会话登记进持久化队列（立即落盘，后台写进记忆库）。

        `user_only=True`（默认聊天与示例走这条）时只把用户的话交给抽取，
        不把助手自己的复述写进长期记忆——避免助手说过的旧值“回声污染”版本链。
        """
        stamp = date or _today()
        clean_turns = ([t for t in turns if t.get("role") == "user"] or turns) if user_only else turns
        with self._meta_lock:
            entry = {"date": stamp, "label": label or f"记录 {_today()}",
                     "turns": clean_turns, "stored": False}
            self.sessions.append(entry)
            self.store_fs.save_sessions(self.sessions)
            idx = len(self.sessions) - 1
        if self._bg_enabled:
            self._enqueue(idx)
        else:
            self._write_session(idx)
        return idx

    def load_demo(self) -> int:
        added = 0
        for item in DEMO_SESSIONS:
            self.add_user_session(item["turns"], date=item["date"],
                                  label=item["label"], user_only=True)
            added += 1
        return added

    def _enqueue(self, idx: int) -> None:
        with self._meta_lock:
            if self._closed or idx in self._queued:
                return
            self._queued.add(idx)
        self._q.put(idx)

    def _enqueue_unstored(self) -> None:
        with self._meta_lock:
            targets = [i for i, s in enumerate(self.sessions) if not s.get("stored")]
        for i in targets:
            self._enqueue(i)

    def _worker(self) -> None:
        while True:
            idx = self._q.get()
            try:
                if idx is None:
                    return
                self._write_session(idx)
            finally:
                with self._meta_lock:
                    self._queued.discard(idx)
                self._q.task_done()

    def _write_session(self, idx: int, *, from_replay: bool = False) -> bool:
        with self._meta_lock:
            if idx >= len(self.sessions):
                return True
            entry = self.sessions[idx]
            if entry.get("stored") and not from_replay:
                return True
            turns = entry["turns"]
            date = entry["date"]
        with self._lock:          # 只有真正写记忆库时占用这把锁
            try:
                before = self.mem.stats()["events"]
                self.mem.add_session(turns, date)
                self.mem.save_cache()
                added = self.mem.stats()["events"] - before
            except Exception:  # noqa: BLE001 - 多半是未配置模型且缓存未命中
                return False
        with self._meta_lock:
            entry["stored"] = True
            entry["added_events"] = added
            self.store_fs.save_sessions(self.sessions)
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
            resolved = self.conv.resolve(message)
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
        context_block = (f"今天日期：{day}\n\n【长期记忆】\n{rec.context}"
                         if rec.context.strip() else f"今天日期：{day}\n\n（长期记忆暂时为空）")
        sys_prompt = SYSTEM_PROMPT.format(tools_desc=tools_desc,
                                          context_block=context_block)
        recent = "\n".join(f"用户：{t['user']}\n助手：{t['assistant']}"
                           for t in self.chat_log[-4:])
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

        if not answer:
            answer = "抱歉，我刚刚没能组织好回答，你可以再问一次吗？"

        with self._meta_lock:
            self.chat_log.append({"user": message, "assistant": answer, "date": day})
            self.store_fs.save_chat(self.chat_log)
        self._sync_conv_history_tail()
        # 只把用户这一轮的话作为原始会话写前落盘（不写助手复述，避免回声污染版本链）
        self.add_user_session(
            [{"role": "user", "content": message}],
            date=day, label=f"对话 · {message[:16]}", user_only=True)

        result = {"answer": answer, "resolved": resolved, "highlights": facts,
                  "stats": self.snapshot()["stats"]}
        emit({"type": "answer", "data": result})
        emit({"type": "done", "stats": result["stats"]})
        return result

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
        import re
        text = re.sub(r"<tool>.*?</tool>", "", text, flags=re.S)
        return text.strip()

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
        tokens = [w.lower() for w in __import__("re").findall(r"[A-Za-z0-9]{3,}", question.lower())]
        stop = {"what", "the", "and", "did", "how", "many", "much", "are", "was", "were",
                "have", "has", "had", "for", "with", "you", "your", "now", "before", "when"}
        tokens = [t for t in tokens if t not in stop]
        # 中文按二字滑窗切词
        zh = __import__("re").findall(r"[一-龥]{2,}", question)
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
        # 追问/时间题若台账里有当前有效值，把它放最前
        ledger_cur = [e for e in active if e.slot_id is not None]
        cur_texts = {e.fact for e in ledger_cur[:20]}
        return list(dict.fromkeys(picked))[:5] or list(dict.fromkeys(list(cur_texts)[:3]))

    def lookup_facts(self, query: str) -> str:
        with self._lock:
            events = [e for e in self.mem._mem.store.events]
        toks = [t.lower() for t in __import__("re").findall(r"[A-Za-z0-9]{3,}|[一-龥]{2,}",
                                                           query or "")]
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
            # 后台正在写记忆库：立即返回上一帧快照，绝不让界面卡住
            if getattr(self, "_last_snapshot", None) is not None:
                return self._last_snapshot
            self._lock.acquire()   # 首次还没有缓存快照，只能等这一次
        try:
            store = self.mem._mem.store
            st = dict(self.mem.stats())
            events = list(store.events)
            pending = sum(1 for s in self.sessions if not s.get("stored"))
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

            recent_sessions = [{"label": s.get("label", ""), "date": s["date"],
                                "stored": bool(s.get("stored"))}
                               for s in self.sessions[-8:]][::-1]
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
            self._lock.release()   # locked=False 但首次补拿锁的分支同样持有锁

    def run_forget(self, ttl_days: int | None = None,
                   capacity: int | None = None) -> dict:
        with self._lock:
            kw = {}
            if ttl_days is not None:
                kw["ttl_days"] = int(ttl_days)
            if capacity is not None:
                kw["capacity"] = int(capacity)
            rep = self.mem.forget(**kw) if kw else {"archived": [], "counts": {}}
        return {"archived": len(rep.get("archived", [])),
                "counts": rep.get("counts", {}), "stats": self.snapshot()["stats"]}

    def reset_all(self) -> None:
        # 先排空队列并丢弃排队任务，再清记忆库
        with self._meta_lock:
            try:
                while True:
                    self._q.get_nowait()
                    self._q.task_done()
            except queue.Empty:
                pass
            self._queued.clear()
        with self._lock:
            self.mem.reset()
        with self._meta_lock:
            self.sessions = []
            self.chat_log = []
            self.store_fs.clear_memory_files()
            if self.conv is not None:
                self.conv.clear_history()
