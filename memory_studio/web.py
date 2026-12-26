"""本地 Web 服务（只用 Python 标准库，零新增依赖）。

安全约定：
- 默认只监听 `127.0.0.1`（本机），不对外暴露；
- 校验 Host 头（防 DNS Rebinding）与同源 Origin + 自定义头 X-DIVE-Studio（防 CSRF）；
- API 永远**不回传完整 API Key**，只回传掩码；
- Key 保存在用户目录 `~/.dive_studio/config.json`，不写进代码目录。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import socket
import sys
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = pathlib.Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from memory_studio.agent import StudioAgent  # noqa: E402
from memory_studio.config import LocalStore  # noqa: E402

STATIC_DIR = pathlib.Path(__file__).resolve().parent / "static"


def build_llm(base_url: str, api_key: str, model: str):
    from memory_studio.llm import StudioLLMClient
    return StudioLLMClient(base_url, api_key, model, timeout=120, max_retry=3)


def make_server(agent: StudioAgent, host: str = "127.0.0.1", port: int = 0) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # 静音访问日志
            pass

        # -- 安全与响应工具 -------------------------------------------
        def _sec_headers(self) -> None:
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")

        @staticmethod
        def _host_ok(value: str) -> bool:
            h = (value or "").strip().lower()
            if h.startswith("["):
                h = h[1:].split("]", 1)[0]
            else:
                h = h.split(":", 1)[0]
            return h in ("127.0.0.1", "localhost", "::1")

        def _check_host(self) -> bool:
            if not self._host_ok(self.headers.get("Host", "")):
                self._send_json({"error": "拒绝非本机 Host 请求"}, status=403)
                return False
            return True

        def _check_post_csrf(self) -> bool:
            if not self._check_host():
                return False
            ctype = (self.headers.get("Content-Type") or "").lower()
            if not ctype.startswith("application/json"):
                self._send_json({"error": "POST 仅接受 application/json"}, status=415)
                return False
            if self.headers.get("X-DIVE-Studio") != "1":
                self._send_json({"error": "缺少 X-DIVE-Studio 请求头（跨站防护）"}, status=403)
                return False
            origin = self.headers.get("Origin")
            if origin:
                from urllib.parse import urlparse
                u = urlparse(origin)
                port = self.server.server_address[1]
                if u.scheme not in ("http", "https") or not self._host_ok(u.hostname or ""):
                    self._send_json({"error": "拒绝跨站 Origin 请求"}, status=403)
                    return False
                oport = u.port or (443 if u.scheme == "https" else 80)
                if oport != port:
                    self._send_json({"error": "Origin 端口与服务不一致"}, status=403)
                    return False
            return True

        def _send_json(self, obj, status: int = 200) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self._sec_headers()
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, path: pathlib.Path, content_type: str) -> None:
            data = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self._sec_headers()
            self.end_headers()
            self.wfile.write(data)

        def _body(self) -> dict:
            length = int(self.headers.get("Content-Length") or 0)
            if not length:
                return {}
            raw = self.rfile.read(length).decode("utf-8")
            return json.loads(raw or "{}")

        # -- GET ------------------------------------------------------
        def do_GET(self):  # noqa: N802
            path = self.path.split("?", 1)[0]
            if not self._check_host():
                return
            try:
                if path in ("/", "/index.html"):
                    return self._send_file(STATIC_DIR / "index.html",
                                           "text/html; charset=utf-8")
                if path == "/api/status":
                    return self._send_json(self._status())
                if path == "/api/memory":
                    return self._send_json(agent.snapshot())
                if path == "/api/chat_history":
                    return self._send_json({"chat": agent.store_fs.load_chat()})
                return self._send_json({"error": "not found"}, status=404)
            except Exception as e:  # noqa: BLE001
                return self._send_json({"error": str(e)}, status=500)

        def _status(self) -> dict:
            cfg = agent.store_fs.load_config()
            key = cfg.get("api_key") or ""
            snap = agent.snapshot()
            return {
                "configured": bool(agent.llm is not None and key),
                "base_url": cfg.get("base_url", ""),
                "model": cfg.get("model", ""),
                "masked_key": LocalStore.mask_key(key),
                "stats": snap["stats"],
                "recent_sessions": snap["recent_sessions"],
                "home": str(agent.store_fs.home),
            }

        # -- POST -----------------------------------------------------
        def do_POST(self):  # noqa: N802
            path = self.path.split("?", 1)[0]
            if not self._check_post_csrf():
                return
            try:
                body = self._body()
                if path == "/api/config":
                    return self._save_config(body)
                if path == "/api/config/test":
                    return self._test_config(body)
                if path == "/api/chat":
                    return self._chat_sse(body)
                if path == "/api/demo":
                    n = agent.load_demo()
                    return self._send_json({"ok": True, "queued": n,
                                           "stats": agent.snapshot()["stats"]})
                if path == "/api/forget":
                    rep = agent.run_forget(ttl_days=body.get("ttl_days"),
                                           capacity=body.get("capacity"),
                                           compact_days=body.get("compact_days"))
                    return self._send_json({"ok": True, **rep})
                if path == "/api/reset":
                    if body.get("confirm") is not True:
                        return self._send_json({"error": "需要 confirm=true"}, status=400)
                    agent.reset_all()
                    return self._send_json({"ok": True,
                                           "stats": agent.snapshot()["stats"]})
                return self._send_json({"error": "not found"}, status=404)
            except Exception as e:  # noqa: BLE001
                if path == "/api/chat" and self.headers.get("Accept") == "text/event-stream":
                    return self._sse({"type": "error", "text": f"{type(e).__name__}: {e}"})
                return self._send_json({"error": f"{type(e).__name__}: {e}"}, status=500)

        def _resolve_key(self, body: dict) -> tuple[str, str, str]:
            cfg = agent.store_fs.load_config()
            base = (body.get("base_url") or cfg.get("base_url") or "").strip()
            key = (body.get("api_key") or "").strip()
            if not key or "****" in key or key == "__keep__":
                key = cfg.get("api_key") or ""
            model = (body.get("model") or cfg.get("model") or "").strip()
            return base, key, model

        def _save_config(self, body: dict):
            base, key, model = self._resolve_key(body)
            if not (base and key and model):
                return self._send_json({"error": "请把接口地址、API Key、模型名都填完整"}, status=400)
            cfg = agent.store_fs.load_config()
            cfg.update({"base_url": base, "api_key": key, "model": model})
            agent.store_fs.save_config(cfg)
            llm = build_llm(base, key, model)
            agent.set_llm(llm, base_url=base, model=model)
            return self._send_json({"ok": True, "model": model,
                                   "masked_key": LocalStore.mask_key(key)})

        def _test_config(self, body: dict):
            base, key, model = self._resolve_key(body)
            if not (base and key and model):
                return self._send_json({"ok": False, "error": "请先把三项填完整再测试"})
            try:
                llm = build_llm(base, key, model)
                out, ms = llm.ping()
                return self._send_json({"ok": True, "reply": str(out).strip() or "(连接成功，模型返回空内容，建议换非推理模型或更大预算)", "latency_ms": ms})
            except Exception as e:  # noqa: BLE001
                return self._send_json({"ok": False, "error": f"{type(e).__name__}: {str(e)[:240]}"})

        # -- SSE ------------------------------------------------------
        def _sse(self, obj: dict) -> None:
            chunk = f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
            self.wfile.write(chunk)
            self.wfile.flush()

        def _chat_sse(self, body: dict):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self._sec_headers()
            self.end_headers()
            self.close_connection = True
            try:
                agent.chat(str(body.get("message") or ""), emit=self._sse)
            except Exception as e:  # noqa: BLE001
                self._sse({"type": "error", "text": f"{type(e).__name__}: {str(e)[:300]}"})

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server


def find_free_port(preferred: int = 8765) -> int:
    for p in range(preferred, preferred + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="D.I.V.E. 记忆助手 —— 本地可视化界面")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--home", default=None, help="数据保存目录（默认 ~/.dive_studio）")
    ap.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    args = ap.parse_args(argv)

    # 先读配置建好模型再启动 Agent —— 启动重放一开始就持有正确模型，避免“先失败再补写”
    from memory_studio.config import default_home
    home = pathlib.Path(args.home) if args.home else default_home()
    cfg = LocalStore(home).load_config()
    llm = None
    if cfg.get("api_key") and cfg.get("base_url") and cfg.get("model"):
        try:
            llm = build_llm(cfg["base_url"], cfg["api_key"], cfg["model"])
            print(f"已加载上次保存的模型配置：{cfg['model']}")
        except Exception as e:  # noqa: BLE001
            print(f"加载模型配置失败：{e}（可在界面里重新设置）")
    agent = StudioAgent(llm=llm, home=home, base_url=cfg.get("base_url", ""),
                        model=cfg.get("model", ""))

    port = find_free_port(args.port)
    server = make_server(agent, host="127.0.0.1", port=port)
    url = f"http://127.0.0.1:{port}/"
    print("=" * 56)
    print("  D.I.V.E. 记忆助手已启动（仅本机可访问）")
    print(f"  请在浏览器打开：{url}")
    print("  关闭此窗口即停止服务；数据保存在：", agent.store_fs.home)
    print("=" * 56)
    if not args.no_browser:
        try:
            webbrowser.open(url)
        except Exception:  # noqa: BLE001
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n正在关闭…")
    finally:
        server.shutdown()
        agent.close()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
