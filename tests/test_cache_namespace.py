"""缓存命名空间单测。

锁住两件事：
1. 默认（命名空间为空）时缓存哈希与历史缓存**逐位兼容**——冻结的评测缓存、
   golden 指纹不能因为加了这个开关而失效。
2. 设置命名空间后旧结果不会被复用：同一份输入必须 cache miss 并落到新键上。
   这是给「换模型 / 换端点」用的：缓存键原本不含模型名。
"""
import hashlib

from memory_sys.fusion import PROMPT_VERSIONS, FusionMemory
from memory_sys.options import RuntimeOptions

KEY = "parse|example-input"


def _legacy_key(scope: str, key: str) -> str:
    """v3.21 及之前的哈希公式：version + "|" + key。"""
    raw = PROMPT_VERSIONS[scope] + "|" + key
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def test_default_namespace_keeps_legacy_hash():
    m = FusionMemory(client=object())
    assert m._cached(KEY, lambda: "v", scope="parse") == "v"
    assert list(m.cache) == [_legacy_key("parse", KEY)]


def test_namespace_forces_miss_and_separate_key():
    legacy = _legacy_key("parse", KEY)
    calls = []
    m = FusionMemory(client=object(), cache={legacy: "old"},
                     options=RuntimeOptions(cache_namespace="glm-new-endpoint"))
    assert m._cached(KEY, lambda: calls.append(1) or "new", scope="parse") == "new"
    assert calls == [1]                      # 旧值没有被静默复用
    assert legacy in m.cache                 # 旧键原样保留
    assert len(m.cache) == 2                 # 新结果落在另一个键上


def test_env_var_sets_namespace(monkeypatch):
    monkeypatch.setenv("FUSION_CACHE_NAMESPACE", "endpoint-b")
    assert RuntimeOptions.from_env().cache_namespace == "endpoint-b"
    monkeypatch.delenv("FUSION_CACHE_NAMESPACE")
    assert RuntimeOptions.from_env().cache_namespace == ""
