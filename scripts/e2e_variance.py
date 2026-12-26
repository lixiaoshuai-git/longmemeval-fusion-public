"""端到端方差：同一份抽取 vs 重新抽取（只读判分与明细，不调用模型）。

前面的多轮方差（`variance.py`）只重答、不重建，测到的是**答案采样**。
本脚本补另一半：把「重新抽取一遍」得到的分数与写侧规模放在一起，回答

1. 换一次抽取，总分会不会动？动多少？
2. 动的是哪一类题？
3. 两次抽取的记忆库规模（events / evidence）差多少？

用法::

    python e2e_variance.py --warm v320 r2 r3 r4 --cold cold1 cold2 cold3

约定：`--warm` 是共用同一份抽取缓存的若干轮；`--cold` 是各自冷启动重建的
单轮。脚本只读 `results/<tag>-judged.jsonl` 与 `<tag>-detail.jsonl`。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys
from collections import defaultdict

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(HERE), str(ROOT), str(ROOT / "memory_sys")):
    if p not in sys.path:
        sys.path.insert(0, p)

from lme_core import load_instances  # noqa: E402
from splits import assign  # noqa: E402

RESULTS = ROOT / "results"
DEFAULT_DATA = ROOT / "ref" / "LongMemEval" / "data" / "longmemeval_oracle.json"


def load_judged(tag: str) -> dict[str, dict]:
    path = RESULTS / f"{tag}-judged.jsonl"
    out: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["question_id"]] = r
    return out


def load_detail(tag: str) -> dict[str, dict]:
    path = RESULTS / f"{tag}-detail.jsonl"
    if not path.exists():
        return {}
    out: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["question_id"]] = r
    return out


def acc(rows: dict[str, dict], ids: list[str]) -> float:
    return 100.0 * sum(1 for i in ids if rows[i].get("label")) / len(ids)


def pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return float("nan")
    mx, my = statistics.mean(xs), statistics.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = sum((x - mx) ** 2 for x in xs) ** 0.5
    dy = sum((y - my) ** 2 for y in ys) ** 0.5
    return num / (dx * dy) if dx and dy else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--warm", nargs="+", required=True,
                    help="共享同一份抽取的若干轮（≥2）")
    ap.add_argument("--cold", nargs="+", default=[],
                    help="各自重新抽取的单轮")
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    insts = load_instances(args.data)
    split_of = assign(insts)
    warm = {t: load_judged(t) for t in args.warm}
    cold = {t: load_judged(t) for t in args.cold}
    common = set.intersection(*[set(d) for d in list(warm.values()) + list(cold.values())])
    ids = sorted(common)
    if not ids:
        sys.exit("没有共同题")

    print(f"题目 {len(ids)}  热轮 {len(warm)}  冷轮 {len(cold)}")
    print()

    w_scores = [acc(warm[t], ids) for t in args.warm]
    c_scores = [acc(cold[t], ids) for t in args.cold]
    print(f"同一份抽取（{len(w_scores)} 轮）："
          f"{statistics.mean(w_scores):.2f} ± {statistics.stdev(w_scores):.2f}  "
          f"[{min(w_scores):.2f}–{max(w_scores):.2f}]")
    if c_scores:
        print(f"重新抽取（{len(c_scores)} 次）："
              f"{statistics.mean(c_scores):.2f} ± "
              f"{statistics.stdev(c_scores) if len(c_scores) > 1 else 0:.2f}  "
              f"[{min(c_scores):.2f}–{max(c_scores):.2f}]")
        print(f"两次抽取之间：{statistics.mean(c_scores) - statistics.mean(w_scores):+.2f}pp")
        print(f"单次冷启动相对热轮均值的偏移："
              + ", ".join(f"{x - statistics.mean(w_scores):+.2f}" for x in c_scores))

    print()
    print("| 运行 | 类型 | Overall | test | dev | events/题 | evidence/题 |")
    print("|---|---|---|---|---|---|---|")
    detail = {t: load_detail(t) for t in list(warm) + list(cold)}
    stats_by_run: dict[str, dict] = {}
    for tag, rows in list(warm.items()) + list(cold.items()):
        tst = [i for i in ids if split_of.get(i) == "test"]
        dev = [i for i in ids if split_of.get(i) == "dev"]
        d = detail.get(tag) or {}
        ev = [d[i]["mem_stats"].get("events", 0) for i in ids if i in d]
        ec = [d[i]["mem_stats"].get("evidence", 0) for i in ids if i in d]
        stats_by_run[tag] = {"overall": round(acc(rows, ids), 2),
                             "test": round(acc(rows, tst), 2),
                             "dev": round(acc(rows, dev), 2),
                             "events": round(statistics.mean(ev), 1) if ev else None,
                             "evidence": round(statistics.mean(ec), 1) if ec else None}
        print(f"| {tag} | {'热' if tag in warm else '冷'} | "
              f"{stats_by_run[tag]['overall']:.2f} | {stats_by_run[tag]['test']:.2f} | "
              f"{stats_by_run[tag]['dev']:.2f} | "
              f"{stats_by_run[tag]['events'] if ev else '—'} | "
              f"{stats_by_run[tag]['evidence'] if ec else '—'} |")

    # 写侧规模的一致性：与热轮的首个 tag 对比
    base_tag = args.warm[0]
    base_detail = detail.get(base_tag) or {}
    if base_detail and cold:
        print()
        print("| 冷轮 | events 均值差 | evidence 均值差 | events 相关 | 逐题事件数相同率 |")
        print("|---|---|---|---|---|")
        bx = [float(base_detail[i]["mem_stats"].get("events", 0))
              for i in ids if i in base_detail]
        be = [float(base_detail[i]["mem_stats"].get("evidence", 0))
              for i in ids if i in base_detail]
        for tag in cold:
            d = detail.get(tag) or {}
            if not d:
                continue
            cx = [float(d[i]["mem_stats"].get("events", 0)) for i in ids if i in d]
            ce = [float(d[i]["mem_stats"].get("evidence", 0)) for i in ids if i in d]
            same = sum(1 for a, b in zip(bx, cx) if a == b)
            print(f"| {tag} | {statistics.mean(cx) - statistics.mean(bx):+.1f} | "
                  f"{statistics.mean(ce) - statistics.mean(be):+.1f} | "
                  f"{pearson(bx, cx):.3f} | {100 * same / len(bx):.1f}% |")

    # 逐题标签：热轮多数票 vs 每个冷轮
    def majority(rows: dict[str, dict], i: str) -> int:
        return 1 if 2 * sum(rows[t][i].get("label", 0) for t in rows) > len(rows) else 0

    if cold:
        wm = {i: majority(warm, i) for i in ids}
        print()
        print("| 冷轮 | 与热轮多数票同判 | 冷对热错 | 冷错热对 | 翻转题数 |")
        print("|---|---|---|---|---|")
        for tag in cold:
            cm = {i: 1 if cold[tag][i].get("label") else 0 for i in ids}
            same = sum(1 for i in ids if cm[i] == wm[i])
            up = sum(1 for i in ids if cm[i] == 1 and wm[i] == 0)
            down = sum(1 for i in ids if cm[i] == 0 and wm[i] == 1)
            print(f"| {tag} | {100 * same / len(ids):.2f}% | {up} | {down} | {up + down} |")

    if args.json:
        blob = {"n": len(ids), "warm_tags": args.warm, "cold_tags": args.cold,
                "warm_scores": [round(x, 2) for x in w_scores],
                "cold_scores": [round(x, 2) for x in c_scores],
                "warm_mean": round(statistics.mean(w_scores), 2),
                "warm_sd": round(statistics.stdev(w_scores), 2),
                "cold_mean": round(statistics.mean(c_scores), 2) if c_scores else None,
                "runs": stats_by_run,
                "note": "热轮共享同一份抽取缓存；冷轮各自重建。sd 为样本标准差。"}
        p = pathlib.Path(args.json)
        p.write_text(json.dumps(blob, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nJSON: {p}")


if __name__ == "__main__":
    main()
