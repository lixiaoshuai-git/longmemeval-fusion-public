"""Agent 层的内置小工具（纯本地、零网络、可测试）。

不依赖模型端点的 tool-calling 协议：模型只需输出
`<tool>{"name": "...", "args": {...}}</tool>`，由本层解析执行。
"""
from __future__ import annotations

import ast
import datetime as dt
import operator
import re
from typing import Any, Callable

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow, ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _safe_eval(node: ast.AST, depth: int = 0) -> float:
    if depth > 20:
        raise ValueError("表达式太复杂")
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body, depth + 1)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
            and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        a = _safe_eval(node.left, depth + 1)
        b = _safe_eval(node.right, depth + 1)
        if isinstance(node.op, ast.Pow) and abs(b) > 20:
            raise ValueError("指数过大")
        return _OPS[type(node.op)](a, b)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand, depth + 1))
    raise ValueError("只支持数字与 + - * / // % ** 运算")


def calc(expr: str, **_kw) -> str:
    expr = str(expr).replace("×", "*").replace("÷", "/").strip()
    if not expr or len(expr) > 120:
        raise ValueError("表达式为空或过长")
    val = _safe_eval(ast.parse(expr, mode="eval"))
    out = int(val) if float(val).is_integer() else round(val, 6)
    return f"{expr} = {out}"


def now(_: Any = None, **__kw) -> str:
    t = dt.datetime.now()
    return t.strftime(f"%Y-%m-%d %H:%M（周{'一二三四五六日'[t.weekday()]}）")


def date_calc(date: str = "", days: int = 0, weeks: int = 0, **kw) -> str:
    try:
        d = dt.date.fromisoformat(str(date).strip()[:10]) if date else dt.date.today()
    except ValueError:
        raise ValueError("日期格式应为 YYYY-MM-DD")
    n = int(days) + int(weeks) * 7
    target = d + dt.timedelta(days=n)
    return f"从 {d.isoformat()} 起往后推 {n} 天是 {target.isoformat()}" \
           f"（周{'一二三四五六日'[target.weekday()]}）"


def memory_lookup(query: str = "", _agent: Any = None, **_kw) -> str:
    if _agent is None:
        return "记忆检索暂不可用"
    return _agent.lookup_facts(query)


TOOLS: dict[str, tuple[Callable[..., str], str]] = {
    "calc": (calc, '算术计算，args={"expr": "12*8"}'),
    "now": (now, '查看当前日期时间，args={}'),
    "date_calc": (date_calc, '日期加减，args={"date": "YYYY-MM-DD", "days": 整数}'),
    "memory_lookup": (memory_lookup, '主动查长期记忆，args={"query": "关键词"}'),
}

_TOOL_RE = re.compile(r"<tool>\s*(\{.*?\})\s*</tool>", re.S)


def extract_tool_call(text: str) -> dict | None:
    m = _TOOL_RE.search(text or "")
    candidate = m.group(1) if m else None
    if candidate is None:
        stripped = (text or "").strip()
        if stripped.startswith("{") and stripped.endswith("}") and '"tool"' in stripped:
            candidate = stripped
    if not candidate:
        return None
    try:
        import json
        obj = json.loads(candidate)
    except ValueError:
        return None
    name = obj.get("name") or obj.get("tool")
    if name not in TOOLS:
        return None
    args = obj.get("args") if isinstance(obj.get("args"), dict) else {}
    return {"name": name, "args": args}


def run_tool(name: str, args: dict, agent: Any = None) -> str:
    fn, _ = TOOLS[name]
    try:
        if name == "memory_lookup":
            return fn(_agent=agent, **args)
        return fn(**args)
    except TypeError as e:
        return f"工具参数不正确：{e}"
    except Exception as e:  # noqa: BLE001
        return f"工具执行失败：{e}"
