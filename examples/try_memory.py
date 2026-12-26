"""真实模型的最小试用：写入 3 个会话，问 3 个问题。

    cd dive
    python examples/try_memory.py

前置：dive/.env 里有 LLM_BASE_URL / LLM_API_KEY / LLM_MODEL。
成本：约 60–70 次模型调用（3 个会话的抽取 + 4 次解析 + 4 次作答 + 1 次改写）。

小样本说明：这几段对话很短，槽位主语会被抽成通用的 `user`，所以 `fact_current`
偶尔会打印 "No matching memory slot"；当前值仍由 CURRENT-STATE LEDGER 提供给
reader，答案不受影响。真实 500 题上由时间线、台账与算子共同兜底。
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from lme_core import LLMClient, load_env  # noqa: E402
from memory_sys import ConversationalMemory, Memory  # noqa: E402


def main() -> None:
    env = load_env()
    llm = LLMClient(
        env["LLM_BASE_URL"], env["LLM_API_KEY"], env["LLM_MODEL"],
        timeout=int(env.get("LLM_TIMEOUT", 180)),
        max_retry=int(env.get("LLM_MAX_RETRY", 4)),
        thinking=False,
    )
    mem = Memory(llm=llm)

    # 1) 写入：一个会话一段对话，date 是这段对话发生的时间
    sessions = [
        ([{"role": "user", "content": "I have 30 coins in my coin collection."},
          {"role": "assistant", "content": "Nice start."}], "2023-05-01"),
        ([{"role": "user", "content": "I now have 38 coins in my coin collection "
                                      "after buying 8 more."},
          {"role": "assistant", "content": "Updated."}], "2023-05-20"),
        ([{"role": "user", "content": "I prefer dark roast coffee."},
          {"role": "assistant", "content": "Got it."}], "2023-06-02"),
    ]
    for turns, date in sessions:
        added = mem.add_session(turns, date)
        print(f"[write] {date}  +{added} 条事件，当前共 {mem.stats()['events']} 条")

    # 2) 提问：recall 只给上下文；answer 会再调一次模型写答案
    questions = [
        ("我有几枚硬币", "现在值"),
        ("我之前有几枚硬币", "历史值"),
        ("我更喜欢什么咖啡", "偏好"),
    ]
    for question, label in questions:
        rec = mem.recall(question, "2023-06-10")
        print(f"\n[recall] {label}：{question}")
        print(f"  plan    : {dict(rec.plan)}")
        print(f"  sections: {list(rec.sections)}")
        print(f"  context : {rec.context[:200].replace(chr(10), ' ')}…")

        ans = mem.answer(question, "2023-06-10")
        print(f"  answer  : {ans.text}")

    # 3) 多轮追问：ConversationalMemory 用最近几轮补全指代
    conv = ConversationalMemory(mem, llm=llm)
    conv.ask("How many coins do I have now?", "2023-06-10")
    follow = conv.ask("以前呢？", "2023-06-10")
    print(f"\n[follow-up] 原问题：以前呢？")
    print(f"  改写    : {conv.last_resolved}")
    print(f"  answer  : {follow.text}")

    # 4) 观测与缓存
    stats = mem.stats()
    print(f"\n[stats] sessions={stats['sessions']} events={stats['events']} "
          f"evidence={stats['evidence']} superseded={stats.get('superseded', 0)}")
    mem.save_cache(str(ROOT / "results" / "try-memory-cache.json"))
    print("[cache] results/try-memory-cache.json（下次重跑可复用，不再计费）")


if __name__ == "__main__":
    main()
