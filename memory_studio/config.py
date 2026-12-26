"""本地配置与会话/聊天日志的存取（原子写，避免半截文件）。"""
from __future__ import annotations

import json
import os
import pathlib
import threading

_FILE_LOCK = threading.Lock()


def default_home() -> pathlib.Path:
    raw = os.environ.get("DIVE_STUDIO_HOME", "").strip()
    p = pathlib.Path(raw) if raw else (pathlib.Path.home() / ".dive_studio")
    p.mkdir(parents=True, exist_ok=True)
    return p


def atomic_write_json(path: pathlib.Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: pathlib.Path, default):
    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        pass
    return default


class LocalStore:
    """一个 `home` 目录下的四类小文件：config / sessions / cache / chat_history。"""

    def __init__(self, home: pathlib.Path | None = None):
        self.home = pathlib.Path(home) if home else default_home()
        self.home.mkdir(parents=True, exist_ok=True)
        self.config_path = self.home / "config.json"
        self.sessions_path = self.home / "sessions.json"
        self.cache_path = self.home / "cache.json"
        self.chat_path = self.home / "chat_history.json"
        self.forget_path = self.home / "forget_policy.json"

    def load_forget_policy(self) -> dict:
        d = read_json(self.forget_path, {})
        return d if isinstance(d, dict) else {}

    def save_forget_policy(self, policy: dict) -> None:
        atomic_write_json(self.forget_path, policy)

    def load_config(self) -> dict:
        d = read_json(self.config_path, {})
        return d if isinstance(d, dict) else {}

    def save_config(self, cfg: dict) -> None:
        atomic_write_json(self.config_path, cfg)
        if os.name == "posix":
            try:
                self.config_path.chmod(0o600)
            except OSError:
                pass

    def load_sessions(self) -> list[dict]:
        d = read_json(self.sessions_path, [])
        return d if isinstance(d, list) else []

    def save_sessions(self, sessions: list[dict]) -> None:
        with _FILE_LOCK:
            atomic_write_json(self.sessions_path, sessions)

    def load_cache(self) -> dict:
        d = read_json(self.cache_path, {})
        return d if isinstance(d, dict) else {}

    def load_chat(self) -> list[dict]:
        d = read_json(self.chat_path, [])
        return d if isinstance(d, list) else []

    def save_chat(self, chat: list[dict]) -> None:
        atomic_write_json(self.chat_path, chat[-200:])

    def clear_memory_files(self) -> None:
        """清空记忆与对话记录（保留 config 与 LLM 缓存），同时清除整理策略以免误归档新记忆。"""
        self.save_sessions([])
        self.save_chat([])
        self.save_forget_policy({})

    @staticmethod
    def mask_key(key: str) -> str:
        if not key:
            return ""
        if len(key) <= 8:
            return key[:2] + "****"
        return key[:5] + "****" + key[-3:]
