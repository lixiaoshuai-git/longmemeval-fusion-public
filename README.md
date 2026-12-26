# LongMemEval 记忆系统 · fusion v3.21

![tests](https://github.com/lixiaoshuai-git/longmemeval-fusion-public/actions/workflows/tests.yml/badge.svg)
Python 3.10+ · 136 例离线单测 · 零第三方检索依赖 · MIT License

把非结构化对话历史编译成「自由文本事实 + 确定性时间结构」的双层记忆。
LLM 只在**抽取、关系分类、解析、作答**四个边界出现，中间全部是
可单测、可回放、可审计的确定性算子。

**答辩速览（2026-11-14/15，glm-5.2，judge 代跑）**

- **问题**：长对话里事实会变、会被更正、时间关系散落在多轮；长上下文不维护
  "当前有效值"，RAG 只取原文、不会算。
- **做法**：写入期编译成事实层（版本链 + 双时间轴）与证据层（原文）；查询期用
  确定性算子算计数/现值/时刻，LLM 只做四件事。
- **结果**：Oracle 500 四轮 **89.80 ± 0.23**（冷重建 89.90 ± 0.42）；held-out
  249 题 **88.65 ± 0.38** 与上界**统计打平**（配对 +0.20pp，p=0.50），时序题
  **+7.20pp**；S 档 122k 规模 **89.58%**（n=48）。
- **边界**：助手侧事实 −10.71 是信息压缩的代价；judge 为代跑，正式成绩以项目组
  复跑为准；包结构还有两处技术债（答辩后重构）。

[快速开始](#快速开始) · [架构](#架构) · [评测结果](#评测结果) ·
[交付物](#交付物) · [目录结构](#目录结构) · [文档索引](#文档索引) · [已知边界](#已知边界)

> 本仓库为精简代码版：核心记忆库、可视化记忆助手、评测脚本、测试与文档。演示材料与评测产物不随本仓库分发。

---

## 快速开始

### 0. 不想写代码？直接用可视化记忆助手（最推荐）

只要一个模型 API Key，三步就能拥有一个“有长期记忆的 AI 助手”：

1. **启动**：双击 `start_studio.bat`，或执行 `py studio.py`（浏览器自动打开本机网页）；
2. **填 Key**：点右上角「模型设置」，填接口地址 / Key / 模型名，先「测试连接」再「保存并使用」；
   Key 只存在你自己电脑的用户目录，不会写进仓库。
3. **开聊**：左边像微信一样聊天，右边看记忆**演化图 / 时间线 / 记忆列表**。
   首次使用可点「一键体验示例」自动录入 5 段虚构中文生活对话。

这个界面基于独立的 `memory_studio/` 层：**自动后台整理记忆（聊天不卡）+ 重启后仍记得你 +
支持追问（“以前呢”）与本地小工具**。详见 **[docs/memory-studio.md](docs/memory-studio.md)**。

> **模型兼容与门槛**：支持任意 OpenAI 兼容接口（`thinking` 参数被严格端点拒绝时会自动去掉重试；换模型/换端点自动隔离缓存；支持 DeepSeek-R1 等推理模型的思考预算）。**效果依赖模型能力**：官方指标基于 glm-5.2；1.5B–3B 等小模型抽取与意图解析容易出错，建议用 glm-5.2 / GPT-4o 同级或以上模型。


### 1. 安装与数据

```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest tests/ -q          # 136 例离线单测，约 9 秒；不需要 API
```

- **凭证**：复制 `.env.example` 为 `.env`，填 `LLM_BASE_URL` / `LLM_API_KEY` /
  `LLM_MODEL`。`.env` 已被 gitignore，**不要提交**；GitHub Secret 只在将来
  给 CI 联网跑模型时才需要，mentor 本地复现用自己的 key。
- **数据**：从 LongMemEval 官方仓库下载 `longmemeval_oracle.json`
  （S 档另需 `longmemeval_s_cleaned.json`），放到 `ref/LongMemEval/data/`。
  数据与 `results/` 不入库。

### 2. 作为库使用

```python
from memory_sys import Memory

mem = Memory(llm=client)                       # client 只需 .chat(prompt, max_tokens=...)
mem.add_session(turns, "2023-05-01")          # → 新增事件数
r = mem.recall("How many tanks do I have?", "2023-06-01")   # Recall(context, plan, candidates)
a = mem.answer("How many tanks do I have?", "2023-06-01")   # Answer(text, recall, latency_s)
```

不联网示例：`python examples/quickstart.py`（假模型，跑通写入→检索→作答）。
真实模型：`python examples/try_memory.py`（读 `.env`，写 3 个会话、问 3 个问题）。
接口细节见 **[docs/api.md](docs/api.md)**。

多轮追问用 `ConversationalMemory`：它用最近 6 轮把“以前呢”改写成独立问题，
再交给 `Memory`；改写失败自动回退，不影响主路径。

```python
from memory_sys import ConversationalMemory

conv = ConversationalMemory(mem, llm=client)
conv.ask("How many tanks do I have?", "2023-06-01")
conv.ask("What about before?", "2023-06-01")   # 自动补全指代
```

### 3. 交互入口（CLI）

```bash
python cli.py                                        # 直接启动；/load 会实时抽取（调模型）
python cli.py --cache results/<tag>-fusion-cache.json   # 已有评测缓存时复用：载入零成本
```

用 `--cache` 时请指向缓存的**副本**：CLI 会把新抽取写回这个文件。

| 命令 | 作用 |
|---|---|
| `/load <qid>` | 载入一道题的全部证据会话并 ingest（**先清空上一道题的记忆库与问答历史**），当前日期设为该题问题日期 |
| `/ingest <file> <YYYY-MM-DD>` | 把文本文件当一个会话写入（行前缀 `U:` / `A:`），并把“当前日期”移到该会话日期 |
| `/context <q>` | 只打印确定性检索上下文，不生成答案；解析缓存命中时零调用；不做追问改写 |
| `/ask <q>` | 检索 + 生成答案，并打印 `[trace]`；有上文时先把追问改写成独立问题（多一次调用），改写过会打印 `[rewrite]` |
| `/stats` | 事件 / 证据 / 合并 / 演化计数 |
| `/forget --capacity 30 --compact 180` | 软归档：退出当前召回，`value_at` 历史仍可查 |
| `/quit` | 退出；不带 `/` 的输入等价于 `/ask` |

一道题对应一座记忆库：换题时自动清空，LLM 缓存保留。`/context` 的问句要和
评测时**完全一致**才会命中解析缓存；换个问法会调用一次解析模型。

CLI 支持追问：先 `/ask How many coins do I have now?`，再 `/ask 以前呢？`，
会打印 `[rewrite] 以前我有多少硬币？` 并基于改写后的问题检索。

### 4. 复现评测

```bash
cd scripts
python run_eval.py --strategy fusion --tag myrun --workers 6     # Oracle 全量 500 题
python judge.py ../results/myrun-hyp.jsonl --tag myrun           # 需官方仓库 src/evaluation 在路径上
```

成本：冷重建约 45 分钟 / 10.2M token（8 并发）；改读取或答题提示词只需重答，
约 2.5 分钟；改抽取提示词则该层缓存失效，需冷重建。

缓存键不含模型名。**换模型或换网关时**，设 `FUSION_CACHE_NAMESPACE=<新标签>`
并换一个 `--tag`，否则会静默复用旧端点的抽取结果；留空则与历史缓存兼容。

---

## 架构

![写入五步 → 记忆库 → 查询七步](docs/figures/framework-flow.svg)

*琥珀色是 LLM 调用，青色是确定性代码。全系统只有四处调用 LLM。*

```
写入期（每会话）
  user 轮次 → 逐轮聚焦抽取（事实=自由文本句子，数字/专名逐字保留）
  assistant 专名 → 专项抽取（教学型事实必抽，选项列表不抽）
  相对时间 → 规则解析优先，模型回退，±400 天合法性校验
  新事实 vs 已有记忆（BM25 top-3）→ LLM 关系分类
    new / merge / evolve / correct / supplement + 时间锚点
  → 确定性执行器（演化只封 τ_v，更正连 τ_t 一起封）
  → 槽位语义聚类（slot_id 写入期继承，不依赖词面相等）

查询期（每题）
  解析（intent / topic / window / entities）
  → 确定性执行（聚合计数/求和、版本链、时刻查询、argmax、序数查找）
  → BM25 模糊召回（事实句 / 槽位代表句 / 句子级摘录）
  → 近逐字证据层：lookup/unknown 意图引用最强命中源轮次全文
  → 三道守卫：MEMORY SCOPE NOTE / RECOMMENDATION HINT / PREMISE CHECK
  → 组装：CURRENT-STATE LEDGER + 事实清单 + PREFERENCES 段
      + ONE-HOP RELATED（仅 store>100 的 S 档，Oracle 零行为）+ user 轮次地板
  → 作答
```

**记忆分两层**：事实层负责算，证据层负责回查。

![双层记忆](docs/figures/memory-layers.svg)

**同一主谓的多个事实组成版本链**，演进与纠正封闭不同的时间轴：

![版本链与双时间轴](docs/figures/version-chain.svg)

**遗忘与生命周期**（`memory_sys/lifecycle.py`，独立模块，评测默认关闭）：

| 策略 | 参数 | 语义 |
|---|---|---|
| 时效 TTL | `ttl_days` | 事实已失效且失效已久 → 归档 |
| 容量 | `capacity` | active 超上限，按重要性分从低到高归档 |
| 历史压缩 | `compact_days` | 同槽位老版本陈述久远且已有新值 → 归档 |

遗忘 = 软归档：`status → archived`，退出当前召回，但 `Slot.value_at(t)`
不过滤状态，历史时刻仍可审计；策略幂等，报告含逐条原因。

---

## 评测结果

### 主表（glm-5.2 全链路，2026-11-14/15）

| 系统 | 轮数 | Overall | 备注 |
|---|---|---|---|
| 全上下文基线（上界探针，F.1 禁作交付） | 4 | 87.90 ± 0.84 | test 88.45 ± 1.72 |
| **fusion v3.21（当前代码）** | 4 | **89.80 ± 0.23** | **test 88.65 ± 0.38**；配对 +0.20pp（p=0.50）⇒ 打平 |
| fusion v3.21（独立冷重建 ×2） | 2 | 89.90 ± 0.42 | 90.20 / 89.60；test 均 88.76；events 逐题相关 0.998 |
| S 档 v3.9.1（122k tok/题，n=48） | 1 | **89.58%** | 配对 8 修 0 坏；四题型满分 |

口径要点：

- **只能说“打平 + 时序领先”，不能说“超过上界”**。全体 +1.90pp 的增量几乎
  都在调参用过的 dev（+3.59），test 上只剩 +0.20pp。
- **更稳**：四轮 sd 0.23，小于基线的 0.84；两次冷重建偏移 ≤0.4pp，
  说明结论不依赖某一次抽取。
- **分题型**：TR 89.66（+7.71；test +7.20）、SS-P 89.17（+1.67）、MS 82.89
  （+3.01）；欠账是 SS-A −7.14（test −10.71）与 KU −0.96（test −5.13），
  属于信息压缩的设计代价。
- **消融（当前代码）**：关证据地板 **−3.6pp（−18 题）**，是最大单机制；
  关摘录 −1.6、宽口径前提校验 −1.0、关算术注记 −0.6。
- 完整分题型、消融矩阵、G3 配对与方差见
  **[docs/evaluation-report.md](docs/evaluation-report.md)** 与
  **[docs/evidence/](docs/evidence/README.md)**。

<details>
<summary>历史版本分数（v2.6 → v3.20）</summary>

| 系统 | 运行数 | Overall | 备注 |
|---|---|---|---|
| fusion v2.6 | 3 | 85.73 ± 1.36 | 句子级摘录 + 序数查找 |
| fusion v3.4.5 | 3 | 85.67 ± 0.31 | 方差最小的守卫层版本 |
| fusion v3.6 | 3 | 86.80 ± 1.11 | 近逐字证据层 |
| fusion v3.7 / v3.7.1 | 各 3 | 86.53 / 85.67 | verbatim 扩展，**均已回滚** |
| fusion v3.8（上一生产基线） | 3 | 86.80 ± 0.72 | SS-P 结构性突破 |
| fusion v3.10（单轮） | 1 | 88.40 | 修 `evolve` 丢时间；因果 +2 |
| fusion v3.11（单轮） | 1 | 87.40 | 收窄前提校验；总分不可比，以配对为准 |
| fusion v3.12 | 子集 24 | 16 → 23 | SCOPE NOTE 不再强制拒答；7 修 0 坏 |
| fusion v3.13 | 1 | 88.80 | 解析提示词去题库示例；只主张“不掉分” |
| fusion v3.14–v3.19 | — | 无新分数 | 结构重构与可移植性，500 题指纹均 0 漂移 |
| fusion v3.20（单轮） | 1 | 90.00 | 抽取去题库原句 + 助手事实数字规则；配对 +6 |

</details>

### S 档试点（longmemeval_s_cleaned，122k tok/题，n=48）

| 版本 | Overall | 关键变化 |
|---|---|---|
| v3.6（试点基线） | 72.92%（35/48） | 零架构改动直跑 |
| v3.9 | 79.17%（38/48） | +实体倒排 one-hop |
| **v3.9.1（当前）** | **89.58%（43/48）** | one-hop 路由收支修正 |

- 全程配对 **8 修 / 0 坏**（McNemar p≈0.008）；KU / SS-A / SS-P / SS-U 满分。
- 样本量：请求 50 题，同一批 2 题因端点故障未完成，有效 n=48（95% CI ±9pp）。
- 规模：单题 723 events / 550 轮，检索 86ms，122k haystack → 14.6k tok（8.4 倍压缩）。
- 公开对照（口径警告：judge/reader 各异）：超第三方可复现协议系
  （TiMem 76.9 / MemOS 77.8 / memobase 72.4），近 Hindsight 91.4 /
  Supermemory 85.2；与自报系头部 94–96 不可直接比。
- Hindsight 引擎复现（项目树外）同基准同 judge 全量 500 = 82.80%：
  对照当时 v3.8（86.80）为 +4.0pp，对照当前 v3.21（89.80）为 +7.0pp。

---

## 交付物

| 材料 | 位置 |
|---|---|
| 可运行代码 + 交互入口 | `memory_sys/`、`cli.py`、`examples/` |
| README 复现步骤 | 本文件「快速开始」 |
| 架构设计文档 | `docs/architecture-brief.txt`、`docs/framework-explained.md`、`docs/layer2-data-structure.md` |
| **Oracle JSONL**（500 行，仅 `question_id` + `hypothesis`） | 按上文「复现评测」自行生成（不随代码仓库分发） |
| 评估报告 | `docs/evaluation-report.md` |
| 测试报告 | `docs/test-report.md` |
| 答辩与讲解材料 | `docs/defense-outline.md` |

---

## 目录结构

> 108 个受控文件，0.96 MB。这棵树随仓库维护：增删目录或改变用途时同步更新。

```
dive/
├─ README.md                      本文件：定位、快速开始、架构、结果、索引
├─ studio.py / start_studio.bat   可视化记忆助手启动入口（双击即可）
├─ cli.py                         交互入口（load / ingest / ask / context / stats / forget）
├─ requirements.txt               运行依赖（openai / tiktoken）
├─ requirements-dev.txt           测试依赖（pytest）
├─ .env.example                   凭证模板（真实 .env 不入库）
├─ .gitignore / .mailmap          忽略规则 / 作者身份归并
├─ LICENSE                        MIT 开源许可
├─ .github/workflows/tests.yml    CI：Python 3.10/3.11 矩阵 + 泄漏审计
│
├─ memory_sys/                    核心库：18 个 py，约 3.3k 行
│  ├─ api.py                      对外门面 Memory / Recall / Answer
│  ├─ fusion.py                   组合根：三个 mixin + 缓存 + 生命周期
│  ├─ write_path.py               写入五步（抽取→定时→相似→关系→落库）
│  ├─ read_path.py                查询编排：_plan / _render / _guard_sections
│  ├─ render.py                   渲染与三道守卫
│  ├─ schema.py                   Event / Slot / MemoryStore（唯一构造点）
│  ├─ temporal.py                 相对时间解析与双时间轴
│  ├─ plan.py                     查询计划契约 + 静态审计
│  ├─ bm25.py                     纯 Python BM25 与分词
│  ├─ lifecycle.py                遗忘：TTL / 容量 / 历史压缩
│  ├─ llm_io.py                   四个 LLM 边界的提示词与 JSON 解析
│  └─ options / lexicon / config / textutil / structured
│
├─ scripts/                       评测与实验：18 个 py + 1 个 md
│  ├─ run_eval.py                 跑题、断点续跑、缓存、trace
│  ├─ judge.py                    官方提示词判分
│  ├─ splits.py                   固定 dev/test 切分（251/249）
│  ├─ variance.py                 多轮方差与题级稳定度
│  ├─ g3_report.py                切分配对（bootstrap CI + McNemar）
│  ├─ e2e_variance.py             热轮 vs 冷重建
│  ├─ regress.py                  500 题上下文指纹
│  ├─ replay_trace.py             零 LLM 回放
│  ├─ audit_leakage.py            提示词泄漏审计（CI 门禁）
│  ├─ pair_report.py / report_split.py / compare_extraction.py
│  └─ lme_core.py / memory.py / check_zh_ood.py / analyze_oracle.py
│
├─ memory_studio/                 用户层（独立于核心）：agent.py 编排 / llm.py 通用模型客户端 / web.py 本地服务（含 CSRF 防护）/ tools.py / config.py / demo_data.py / static/index.html
├─ tests/                         28 个文件：23 个 test_*.py，136 例
│  ├─ fixtures/                   中文 OOD 样本（golden 夹具本地保留、不入 main，缺则跳过 2 例）
│  ├─ cli-test-cases.md           17 例手工 CLI 用例
│  └─ audit-after-forget.py       软归档可审计性脚本
│
├─ docs/                          22 个文件
│  ├─ evaluation-report.md        评估报告（四轮 + 冷重建 + G3 + 消融）
│  ├─ test-report.md              测试报告（本地 136 例、CI 133 例 + 3 跳过）
│  ├─ mentor-brief.md             导师简报（1–2 页）
│  ├─ defense-outline.md          答辩材料（数据速查 + Q&A）
│  ├─ api.md                      接口文档
│  ├─ architecture-brief.txt      纯文本架构说明
│  ├─ framework-explained.md      框架完全讲解（零基础）
│  ├─ layer2-data-structure.md    数据模型设计（历史设计文档）
│  ├─ iteration-principles.md     迭代原则 P1–P10
│  ├─ exit-criteria.md            结项判据 G1/G2/G3
│  ├─ iteration-log.md            完整迭代日志（v1→v3.21）
│  ├─ evidence/                   4 份冻结聚合 JSON + 复现命令
│  ├─ figures/                    framework-flow、memory-layers、version-chain
│  └─ 历史设计/摸底文档：phase1-findings.md、layer2 设计文档
└─ examples/                     quickstart（离线假模型）+ try_memory（真实模型）

（ref/ 评测集与 results/ 运行产物不入库：前者不再分发，后者体积大且含题库原文。）
```

<details>
<summary>模块与脚本清单（逐项说明）</summary>

| 路径 | 说明 |
|---|---|
| `memory_sys/fusion.py` | 组合根：`FusionMemory` = 三个 mixin + 缓存 + 生命周期（151 行，原 1521 行） |
| `memory_sys/write_path.py` | 写入：抽取 → 定时 → BM25 找相似 → 关系分类 → 确定性落库 |
| `memory_sys/read_path.py` | 读取：`read()` 只编排 → `_plan()` / `_render()` / `_guard_sections()` |
| `memory_sys/render.py` | 渲染：事实清单 / 台账 / 偏好段 / 摘录 / 证据地板 / 守卫 |
| `memory_sys/temporal.py` | 时间：相对/绝对表达规则解析、粒度与合法性校验（±400 天） |
| `memory_sys/config.py` | 可调常量：强匹配阈值、摘录/事实/地板上限 |
| `memory_sys/api.py` | 对外门面：`Memory` / `Recall` / `Answer` |
| `memory_sys/lexicon.py` | 词表分层：`LANGUAGE_GENERIC` 与可注入领域词 |
| `memory_sys/options.py` | `RuntimeOptions`：开关随实例、不随模块，环境变量可覆盖 |
| `memory_sys/plan.py` | 查询计划契约 + 静态审计（不调用模型） |
| `memory_sys/bm25.py` | 纯 Python BM25 与分词（英文原逻辑 + 中文兜底） |
| `memory_sys/schema.py` | Event / Slot / MemoryStore；唯一事件构造点 `append_event` |
| `memory_sys/lifecycle.py` | 遗忘：TTL / 容量 / 历史压缩，软归档 |
| `memory_sys/llm_io.py` | LLM 边界提示词与稳健 JSON 解析 |
| `memory_sys/structured.py` | v1 结构化策略（消融对照） |
| `cli.py` | 交互入口：load / ingest / ask / context / stats / forget |
| `scripts/run_eval.py` | 评测流水线：分层抽样、断点续跑、缓存、`--trace`、`--ids` |
| `scripts/judge.py` | 评分：直接 import 官方 `get_anscheck_prompt`，不重写提示词 |
| `scripts/splits.py` | 固定 dev/test 切分（251/249） |
| `scripts/variance.py` | 多轮方差、分题型极差、题级稳定度、两两一致率 |
| `scripts/g3_report.py` | 切分配对：题级正确率差 + bootstrap CI + McNemar |
| `scripts/e2e_variance.py` | 端到端方差：热轮 vs 冷重建的分数与写侧规模 |
| `scripts/regress.py` | 500 题上下文指纹；`--check` 漂移即非零退出 |
| `scripts/replay_trace.py` | 零 LLM 回放器；cache miss 立即报错 |
| `scripts/pair_report.py` | 配对报告：修好/修坏题号、分题型变化 |
| `scripts/report_split.py` | 读判分明细，按 dev/test 汇总 |
| `scripts/compare_extraction.py` | 抽取提示词 A/B（含 `--control` 噪声下界） |
| `scripts/audit_leakage.py` | 泄漏审计：提示词/词表中的题库原句与领域词 |
| `scripts/check_zh_ood.py` | 中文 OOD 小样本确定性判定 |
| `scripts/lme_core.py` / `memory.py` | 数据加载、LLM 客户端、策略注册 |
| `tests/fixtures/zh_ood_e2e.json` | 7 题中文端到端样本 |

</details>

---

## 文档索引

| 目的 | 文档 |
|---|---|
| **先读这个（评审 / 导师）** | `docs/mentor-brief.md`（1–2 页）→ `docs/evaluation-report.md` → `docs/test-report.md` |
| 理解接口 | `docs/api.md` |
| **可视化界面 / 智能体层** | **`docs/memory-studio.md`（面向非程序员）** |
| 理解机制 | `docs/architecture-brief.txt`（纯文本）、`docs/framework-explained.md`（零基础）、`docs/layer2-data-structure.md`（历史设计文档） |
| 答辩 | `docs/defense-outline.md` |
| 方法与纪律 | `docs/iteration-principles.md`（P1–P10）、`docs/exit-criteria.md`（G1/G2/G3） |
| 证据 | `docs/evidence/`：方差 / G3 / 消融 / 端到端四份聚合 JSON + 复现命令 |
| 完整历史 | `docs/iteration-log.md`（v1→v3.21，含失败与回滚） |
| 历史快照（勿引用分数） | `docs/phase1-findings.md` |

---

## 已知边界

- **只在 Oracle 档验证**。Oracle 架空了会话级检索；S/M 档需在确定性执行器
  前插入混合召回（接口已预留，未评测）。
- **judge 为 glm-5.2 代跑**。同一批答案重复判分两次逐题 500/500 一致
  （可复现），但与官方 GPT-4o 的口径差未知，正式成绩以项目组复跑为准。
- **包结构有两处技术债**（不影响结果与复现，留作答辩后重构）：核心模块经
  `memory_sys.fusion` 与顶层 `fusion` 两条路径会加载成两份，目前没有混用；
  `memory_sys` 反向依赖 `scripts/lme_core` 的答题模板与日期解析，尚不是
  自包含的包。详见 `docs/test-report.md` §5。
- **压缩代价是结构性的**：SS-A −10.71（test）、KU −5.13。要补需提高助手轮
  原文保留比例，写入成本会上升。
- **S 档剩余软肋**：MS 9/12、TR 12/14，已定位为 BM25 词面检索对语义关联
  事件的局限，不是窗口问题（动态 top-30 标定证伪）。
- **长枚举（>12 项）**抽取覆盖不全，序数查找只覆盖点查询。
- **遗忘**已实现并经 CLI 验证，但 Oracle 无记忆损失实验，参数未在 S 档调优。

<details>
<summary>迭代史（v1 → v3.21）</summary>

v1 封闭谓词（60%）→ v2 自由文本 + 写入期对齐 → v2.6 句子级摘录 + 序数查找
（85.7）→ v3.1 三层计数（**回滚**：锚定效应）→ v3.2 批内 LLM 去重（**回滚**：
过/漏合并）→ v3.3 拒答措辞 + 时间线 + argmax → v3.4.5 PREMISE CHECK
（`_abs` +20pp）→ v3.5 序数升级 + 窗口锚（**回滚**：无正证据）→
**v3.6 近逐字证据层**（86.80±1.11）→ v3.7/v3.7.1 verbatim 扩展（**回滚**）→
**v3.8 LEDGER + 偏好分段 + 建议形态守卫**（SS-P +8.89）→ v3.9 实体倒排
one-hop → **v3.9.1 路由收支修正**（S 档 89.58%，8 修 0 坏）→ v3.10 `evolve`
丢时间修复（88.40）→ v3.11–v3.19 守卫 / 结构 / 可移植性（500 题指纹零漂移）→
**v3.20 抽取去泄漏 + 全量重建**（90.00 单轮）→ **v3.21 对外接口 +
四轮/冷重建冻结**（89.80±0.23，test 88.65，G3 配对 +0.20 打平）。

</details>

---

## 开源许可

MIT License，见 [LICENSE](LICENSE)。
