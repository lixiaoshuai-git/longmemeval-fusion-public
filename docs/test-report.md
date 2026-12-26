# 测试报告（fusion v3.21）

2026-11-29 · 对应代码 `v3.21`（含 CLI 修复、缓存命名空间与对话层）
测试范围：`tests/` 下的离线单测 + 回归指纹 + 干净检出验证 + 手工 CLI 用例

---

## 1. 摘要

| 项 | 结果 |
|---|---|
| 自动化用例 | **136 例，23 个文件**，全部离线（不调 LLM、不联网） |
| 本地执行（golden 夹具在本地） | `136 passed` |
| 干净检出 / CI（无 `ref/`、无 `results/`，golden 夹具不入 `main`） | **133 passed, 3 skipped** |
| CI | Python **3.10 / 3.11 矩阵**跑 pytest，另加 `audit_leakage.py --strict` 门禁；运行记录见仓库 Actions |
| 回归指纹 | 500 题回放 **0 语义漂移 / 0 cache-miss** |
| 泄漏审计 | `--strict` 退出码 0，结论“提示词无评测集原句” |
| 手工 CLI 用例 | 17 例（`tests/cli-test-cases.md`），另有 6 例自动化锁住换题、模板与追问行为 |
| 运行依赖 | 仅 `openai`、`tiktoken`；测试另需 `pytest`。无检索/数值库依赖 |

跳过项说明：干净检出 / CI 共跳过 3 例——`test_splits.py` 1 例（缺 `ref/` 数据集）与
`test_golden_context.py` 2 例（golden 夹具含题库原文与抽取缓存，结项后移出版本控制，
不随公开代码仓库分发）。本机保留了夹具，故本地为 136 例全过。

## 2. 如何复现

```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest tests/ -q            # 119 例，约 3 s
python scripts/audit_leakage.py --strict
python scripts/regress.py \
    --cache results/v320-fusion-cache.json \
    --golden results/golden-oracle500.json --check   # 需本地缓存与基线
```

CI 配置：`.github/workflows/tests.yml`。两个任务——`test`（3.10 / 3.11 矩阵）
与 `leakage-audit`（提示词不得含评测集原句，命中即红）。

## 3. 用例分布与覆盖点

| 测试文件 | 用例 | 覆盖的行为 | 对应要求 |
|---|---|---|---|
| `test_timeparse.py` | 14 | 相对时间规则解析、±400 天合法性、规则优先于模型 | B.1 时间归一化 |
| `test_guards.py` | 14 | PREMISE CHECK、序数直取、建议类问句豁免、拒答措辞 | B.1 / B.3 守卫 |
| `test_api.py` | 10 | `Memory` 五个动作：写入/召回/作答/遗忘/统计；`datetime` / `date` 入参（保留时分） | B.3 交互入口 |
| `test_options.py` | 8 | 实例级 `RuntimeOptions` 隔离，避免模块全局串味 | B.5 模块边界 |
| `test_plan.py` | 6 | 查询计划契约与静态审计（零 LLM） | B.5 可追踪 |
| `test_ood_chinese.py` | 6 | 中文 / 真实对话 OOD，读路径不依赖英文分词 | B.5 可移植 |
| `test_lifecycle.py` | 6 | TTL / 容量 / 历史压缩三策略，软归档幂等 | B.1 遗忘 |
| `test_executor.py` | 6 | 双时间轴执行器、`value_at(t)`、槽位版本链 | B.1 更新与冲突 |
| `test_splits.py` | 5 | dev/test 切分的确定性、分层、不重叠 | P8 防过拟合 |
| `test_reliability.py` | 5 | 重试分类、致命 4xx 不重试、配对报告计算 | B.5 工程质量 |
| `test_read_state.py` | 5 | 派生索引不陈旧、相对时间锚点取问题日期 | B.1 查询期正确性 |
| `test_read_stages.py` | 5 | `read()` 拆分后的 plan / render / guard 边界 | B.5 模块边界 |
| `test_bm25.py` | 5 | BM25 打分、分词、阈值与空候选边界 | B.2 检索 |
| `test_cache_namespace.py` | 3 | 默认命名空间与历史缓存哈希逐位兼容；设命名空间后强制 miss；环境变量生效 | 可复现性 |
| `test_cli.py` | 6 | `/load` 换题清空记忆库与问答历史、题号不存在时不动；`/ask` 与评测共用 `build_prompt`；追问改写、历史保留原问题、6 轮裁剪 | B.3 交互入口 |
| `test_conversation.py` | 4 | 对话层包装：首轮不改写、追问带历史改写、recall 不写历史、改写失败回退 | 产品式多轮 |
| `test_trace.py` | 3 | 执行轨迹字段、JSON 安全、缓存版本按边界拆分 | B.5 日志可追踪 |
| `test_store_construction.py` | 3 | 事件只能经 `append_event` 构造（单一构造点） | B.5 架构约束 |
| `test_golden_context.py` | 2 | 15 题代表性样本的上下文逐字段对 golden | B.5 回归门禁 |
| `test_evolve_time.py` | 2 | `evolve` 必须保留规则解析出的时间 | B.1 时间几何 |
| `test_quickstart_example.py` | 1 | 文档引用的 `examples/quickstart.py` 真能跑 | 文档质量 |
| `test_memory_studio.py` | 7 | 用户层（Memory Studio）：慢抽取下入队仍毫秒级、重启重放零模型调用、助手复述不写入记忆、追问改写、工具循环、Key 掩码、SSE/HTTP 接口 | 用户层低耦合 |
| `test_studio_fixes.py` | 10 | 外部实测问题专项回归：`thinking` 参数 400 自动降级、推理模型空回复加预算、按模型/端点隔离缓存、删缓存+模型未就绪后自动按序补写、剥离 PREMISE CHECK 防误拒与兜底复核、compact 按 slot_id 分组、整理策略持久化、CSRF/DNS Rebinding 防护 | 用户层稳定性 |

合计：**136 例**。覆盖写入五步（抽取后的时间/关系/落库为确定性部分）、
查询七步（计划/算子/召回/守卫/渲染）、遗忘、接口门面、交互入口、
可靠性与回归基线。

## 4. 单测之外的验证

1. **干净检出 + 全新环境**：`git archive` 解包到临时目录，在只装
   `requirements.txt` + `requirements-dev.txt` 的新虚拟环境里跑 pytest：
   结项时点（夹具入库）为 **118 passed / 1 skipped**；当前 `main`（golden
   夹具移出版本控制）为 **116 passed / 3 skipped**（不含后续新增用户层 7 例与回归 10 例时；含用户层则为 **133 passed / 3 skipped**），`audit_leakage.py --strict`
   退出 0，`examples/quickstart.py` 正常输出——测试不依赖本地缓存、`ref/`
   或任何未声明的依赖。
2. **回归指纹**：用 500 题抽取缓存回放，`语义漂移 0 / 仅格式漂移 0 /
   缺失 0 / 新增 0`——本轮 CLI 修复与缓存命名空间（默认空）不改变任何
   既有行为，历史缓存键逐位兼容。
3. **CI**：改为 3.10 / 3.11 双版本矩阵后，README 声称的“Python 3.10+”
   有了机械验证；泄漏审计作为独立门禁，对应迭代原则 P5。
4. **手工 CLI**：17 例覆盖 `load / ingest / ask / context / stats / forget`、
   未知命令、空输入、缓存缺失等边界，执行记录见 `tests/cli-test-cases.md`。
5. **文档示例防腐烂**：`examples/quickstart.py` 由子进程单测执行。

## 5. 未覆盖与已知边界

| 项 | 说明 |
|---|---|
| 真实 LLM 调用 | 单测不调用模型（成本与不确定性）；LLM 边界由缓存回放 + 端到端评测覆盖 |
| REPL 循环本身 | 命令方法有自动化测试，`input()` 循环与终端交互仍靠手工用例 |
| S 档规模 | 48 题试点只做评测，没有针对 122k haystack 的单测 |
| 生命周期参数 | 只有性质测试（幂等、软归档可审计），参数未在 S 档调优 |
| 并发/吞吐 | 8 并发为实测结论，没有压测用例；16/32 并发未验证 |
| 包导入规范化 | 核心模块经两条导入路径会加载成两份（`memory_sys.fusion` 与顶层 `fusion`）；现无混用，留作答辩后的重构 |
| 长枚举 | >12 项的抽取覆盖不足，无专门用例（已知抽取边界） |
| 平台 | CI 为 Linux、本地为 Windows；日期格式化已单测跨平台，但未做 macOS 验证 |

## 6. 结论

- 119 例离线单测覆盖了记忆系统的关键路径与四条硬约束（时间几何、单一
  构造点、模块边界、可追踪性），满足手册 B.5“关键路径具备基本测试”。
- 相较 105 例基线累计新增 14 例：缓存命名空间 3、CLI 逻辑 6（换题清空、
  模板一致性、追问改写）、对话层 4、`datetime` 入参 1。此前只有手工用例的
  三个缺口——交互入口换题、答题模板一致性、多轮指代——现在都有自动化。
- 回归指纹与干净检出两道独立验证，排除了“测试依赖本地状态”的可能。
- 剩余风险集中在 LLM 行为、规模效应与包结构，前两者由
  `docs/evaluation-report.md` 承担，第三项已如实列为本报告的已知边界。
