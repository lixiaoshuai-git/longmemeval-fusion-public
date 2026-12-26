"""面向真实用户的 OpenAI 兼容客户端（只放在用户层，不改动 scripts/lme_core.py）。

解决评测客户端在实际接入时的三个坑：
1. 智谱专用 ``thinking`` 参数会让严格遵循 OpenAI 规范的端点直接 400 —— 本客户端
   首次请求发现 400 参数拒绝时，自动去掉 ``thinking`` 重试并记住，后续请求不再发送；
2. 推理模型（DeepSeek-R1 / Qwen3 思考版 / o1 等）会把小 ``max_tokens`` 全烧在思考上，
   返回空字符串导致“抽取 0 条、静默失忆”——遇到 ``finish_reason='length'`` 或空回复时
   自动追加思考预算并重试，同时抬高后续调用的最小预算；
3. 429 / 5xx / 网络抖动自动指数退避重试；401 / 402 / 404 等明确错误直接给出人话提示。
"""
from __future__ import annotations

import re
import time
from typing import Any

# 错误文本里出现这些词，说明 400 很可能就是 extra 参数不被接受
_PARAM_ERR_HINTS = ("thinking", "extra_body", "extra", "unrecognized", "unknown field",
                    "unexpected", "additional propert", "not permitted", "unsupported param",
                    "invalid parameter", "unknown parameter", "参数")


class StudioLLMClient:
    """实现 Memory 约定的鸭子接口：``.chat(prompt, max_tokens=...) -> str``。"""

    REASONING_HEADROOM = 2048

    def __init__(self, base_url: str, api_key: str, model: str,
                 timeout: int = 120, max_retry: int = 4):
        from openai import OpenAI

        self.base_url = base_url.strip().rstrip("/")
        self.model = model.strip()
        self.max_retry = max(1, int(max_retry))
        self._force_reasoning = "glm-5.3" in self.model.lower()
        # "disabled"：先发 thinking=disabled（GLM 系列不思考、输出干净）；
        # "none"：探测到端点拒绝 thinking 参数后，永远不发这个字段。
        self._thinking_mode = "disabled"
        # 最小预算 768：端点若忽略/不支持关闭思考，默认思考链会先吃掉一部分 token；
        # max_tokens 只是上限（模型说完就停），给足上限可避免 JSON/改写被思考挤成残句。
        self._min_tokens = 768
        self.calls = 0
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "retries": 0}
        self._cli = OpenAI(api_key=api_key, base_url=self.base_url, timeout=timeout)

    def _extra_body(self) -> dict | None:
        if self._force_reasoning:
            return {"thinking": {"type": "enabled"}}
        if self._thinking_mode == "disabled":
            return {"thinking": {"type": "disabled"}}
        return None

    def chat(self, prompt: str, max_tokens: int = 512, temperature: float = 0.0) -> str:
        floor = max(self._min_tokens, 1024) if self._thinking_mode == "none" else self._min_tokens
        budget = max(int(max_tokens), floor)
        if self._force_reasoning:
            budget += self.REASONING_HEADROOM

        last_err: Exception | None = None
        retried_empty = False
        attempt = 0
        while attempt < self.max_retry:
            extra = self._extra_body()
            try:
                r = self._cli.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=temperature,
                    max_tokens=budget,
                    **({"extra_body": extra} if extra else {}),
                )
                self.calls += 1
                u = getattr(r, "usage", None)
                if u is not None:
                    self.usage["prompt_tokens"] += int(getattr(u, "prompt_tokens", 0) or 0)
                    self.usage["completion_tokens"] += int(getattr(u, "completion_tokens", 0) or 0)
                choice = r.choices[0]
                text = (choice.message.content or "").strip()
                finish = getattr(choice, "finish_reason", None)
                if text:
                    return text
                # 空回复：多半是 thinking 参数被忽略（模型默认思考）或推理预算不够
                if not retried_empty and attempt + 1 < self.max_retry:
                    retried_empty = True
                    if self._thinking_mode == "disabled":
                        self._thinking_mode = "none"
                    self._min_tokens = max(self._min_tokens, budget + 1024)
                    budget = max(budget * 2, self._min_tokens + (self.REASONING_HEADROOM if finish == "length" else 0))
                    continue
                return ""
            except Exception as e:  # noqa: BLE001
                last_err = e
                status = getattr(e, "status_code", None)
                msg = str(e)
                if status is None:
                    m = re.search(r"HTTP\s+(\d{3})", msg) or re.search(r"Error code:\s*(\d{3})", msg)
                    if m:
                        status = int(m.group(1))

                # thinking 参数被严格端点拒绝 → 立即降级重试（不算失败重试次数）
                low = msg.lower()
                if status == 400 and self._thinking_mode != "none" and (
                        "thinking" in low or any(h in low for h in _PARAM_ERR_HINTS)):
                    self._thinking_mode = "none"
                    self.usage["retries"] += 1
                    continue

                retryable = (status is None) or status in (408, 409, 425, 429) or (status >= 500)
                if not retryable:
                    raise RuntimeError(self._friendly_http_error(status, msg)) from e

                self.usage["retries"] += 1
                if attempt + 1 >= self.max_retry:
                    break
                time.sleep(min(2 ** attempt, 20))
                attempt += 1
        raise RuntimeError(f"模型接口调用失败（已重试 {self.max_retry} 次）：{str(last_err)[:200]}")

    def ping(self) -> tuple[str, int]:
        """测试连接用：返回 (回复文本, 毫秒耗时)。"""
        t0 = time.perf_counter()
        out = self.chat("Reply with exactly: OK", max_tokens=64)
        ms = round((time.perf_counter() - t0) * 1000)
        return out, ms

    @staticmethod
    def _friendly_http_error(status: int | None, msg: str) -> str:
        short = re.sub(r"\s+", " ", msg).strip()[:220]
        tips = {
            400: "请求参数或模型名不被该接口接受（若是小模型请确认支持该任务）",
            401: "API Key 无效或未授权，请检查 Key 是否填对",
            402: "账户余额不足或套餐不可用（402），请检查账户额度",
            403: "没有访问该模型的权限（403）",
            404: "接口地址或模型名不存在（404），请确认 Base URL 以 /v1 结尾、模型名正确",
            429: "请求太频繁或触发限流（429），请稍后再试",
        }
        tip = tips.get(status, "")
        return f"HTTP {status} {tip}｜{short}" if tip else f"模型接口错误（{short}）"
