# 酒店 VOC 智能分析 Agent — 项目规划

> 课程《大模型技术原理与商业应用》期末项目 · 算法方向
> 定位：面向酒店总部/区域运营的 **B 端 VOC（Voice of Customer）多 Agent 分析系统**

---

## 0. 一句话定位

> 在不需要标注输出的酒店评论场景上，用「自写 Leader/Worker 编排 + 有状态代码执行 harness + MCP 工具层」构建一个能识别意图、自主规划、并行取数分析、逐结论挂证据、信息不足主动弃答的 VOC 分析 Agent；并用其评估 harness 当 reward，把本地小模型蒸馏（L1）/ Agentic RL（L3 stretch）接进同一条管线。

**双重目标**：
- **课程**：满足算法方向「2-3 个优化方向」要求 + 技术报告 + 关键提示词 + 组内分工（你做 Agent 后端，组员做前端/看板）。
- **简历**：作为「Agent 开发」岗位的旗舰项目，与 PPTAgent（后训练）形成双线。

---

## 1. 技术决策记录（ADR — 已锁定，新项目不要重新推翻）

| # | 决策 | 选择 | 理由 |
|---|---|---|---|
| ADR-1 | 工具/数据访问层 | **MCP 协议 + mock server** | 课程用 mock，生产换真 server 零改动；可插拔接口 = MCP 的天然能力；简历关键词 |
| ADR-2 | 编排框架 | **自写 orchestrator**（Python 状态机 + asyncio） | 最大可控；需自实现 memory/并发/重试/tracing（本文档已给骨架） |
| ADR-3 | LLM 后端 | **混合**：3090 本地 9B（vLLM）跑路由/规划/廉价 worker，API（DeepSeek/GPT）跑最终综合 + Judge | 延迟 + 角色专业化 |
| ADR-4 | Calculator harness | **有状态 kernel + 限次自修复** | 类 Jupyter 持久变量 + 报错回灌 LLM 重写；最接近工业 Code Interpreter |
| ADR-5 | 后训练力度 | **L1 蒸馏 Worker 做地板 + L3 Agentic RL 做 stretch**；trace/eval 按「可训练」设计 | 数据复用零额外采集成本；L1 稳拿、L3 时间门控 |
| ADR-6 | Business Expert Worker | **折叠**，保留为 MCP tool `lookup_business_kb`（stub） | 去人设、留接口；生产接公司业务知识 |

**硬约束（do-it-once）**：tracing/日志 schema 必须从第一天就「可训练 + 可 replay」（每次 LLM 调用记录 `role / system / input / output / model`），否则后期重建轨迹要额外花时间。

---

## 2. 系统架构

```
                          ┌──────────────── Leader (Orchestrator) ────────────────┐
   用户 Query ──▶ load memory ──▶ route ──▶ simple?  ──▶ plan_simple ──▶ dispatch(串行, 1-2 worker)
                          │                  complex? ──▶ research(data profiling) ──▶ plan_complex ──▶ dispatch(DAG, 并行 fan-out)
                          │                  out_of_scope / clarify ──▶ 直接回复 / 反问
                          │
                          └─ aggregate ──▶ 逐结论挂 evidence ──▶ abstention 检查 ──▶ synthesize(强模型) ──▶ persist memory + emit trace
                                                          │
        ┌──────────────┬───────────────┬─────────────────┴────────────┬──────────────────┐
   Retriever        ABSA/Tagging     Calculator                    Analyst          (MCP tool:
    Worker            Worker          Worker                        Worker          lookup_business_kb
  混合检索ES+向量    蒸馏小模型       有状态沙箱kernel               数字+证据→洞察      —— stub)
  LTR/MMR重排       aspect情感       +自修复 (Code Interpreter)
        │                │                │                              │
        └────────────────┴────────────────┴──────────── MCP Client ──────┘
                                                  │
                                          ┌───────┴────────┐
                                          │  MCP Server     │  query_reviews / query_hotel_attrs /
                                          │  (mock→生产可换) │  get_aspect_timeseries / get_anomalies /
                                          └────────────────┘  lookup_business_kb(stub)

   ────────────────────────── FastAPI 边界（组内接口契约）──────────────────────────
        前端 Web 应用（组员）          数据看板 Dashboard（组员）
        消费 /analyze 流式             消费 /aspects/timeseries + /anomalies
        渲染报告 + 高亮证据 + trace面板  点击异常点 → 模板化复杂 query → /analyze
```

**职责边界**：你做 FastAPI 后面的全部（orchestrator + workers + harness + MCP + eval + training）；组员做 FastAPI 前面的（前端 + 看板）。

---

## 3. 核心模块设计

### 3.1 Orchestrator（自写）

**状态对象**（pydantic / dataclass）：
```python
@dataclass
class AgentState:
    query: str
    conversation_id: str
    turn_history: list[Turn]          # 短期 memory
    user_profile: dict                # 长期 memory（经 MCP/store 加载）
    data_ref: str | None              # bring-your-own-data 的数据句柄
    intent: Literal["simple","complex","out_of_scope","clarify"] | None
    data_profile: dict | None         # research 步产出
    plan: list[SubTask] | None        # 子任务 DAG
    worker_results: dict[str, WorkerResult]
    evidence: list[Evidence]
    final_report: Report | None
    abstained: bool
    trace: list[TraceEvent]           # 训练就绪
```

**节点（每个都是纯函数 + tracing 包裹）**：
- `route(state)`：意图分类（few-shot/本地小模型）→ 写 `intent`
- `research(state)`：仅 complex；调 MCP/Calculator 做 data profiling（schema、行数、时间范围、可用 aspect、缺失率）→ 写 `data_profile`，**产出 artifact 而非闲聊**
- `plan(state)`：把 query 拆成 `SubTask` 列表（含依赖关系 → DAG）
- `dispatch(state)`：解析 DAG，独立子任务用 `asyncio.gather` 并行；每个 worker 调用带超时 + 限次重试
- `aggregate(state)`：合并 worker 结果，**逐结论绑定 evidence_id**，对证据不足的结论标 `abstained`
- `synthesize(state)`：强模型生成结构化报告
- `persist(state)`：写回 memory + flush trace

**Worker 统一接口**：
```python
class Worker(Protocol):
    name: str
    async def run(self, task: SubTask, ctx: WorkerContext) -> WorkerResult: ...
```

**为什么多 Agent 而非单 ReAct（报告/面试必答）**：①上下文隔离（Retriever 不看 pandas，Calculator 不看原文）②并行 fan-out（因子分布/节假日/各因子差异相互独立）③专业化（路由用本地小模型、综合用强模型）。简单任务不动多 Agent，正是路由的价值。

### 3.2 Workers

| Worker | 输入 → 输出 | 算法实质（防 toy） | 用的模型 |
|---|---|---|---|
| **Retriever** | query/filter → 证据评论 + id | ES 倒排 + 向量混合检索；LTR(LightGBM-LambdaRank) 或 MMR 重排；"脏"→ LLM 生成结构化过滤(aspect=卫生,senti=neg)（PDF 方向10） | 本地小模型生成过滤式 |
| **ABSA/Tagging** | 评论 → {aspect: sentiment}[] | BERTopic 自发现 aspect 簇 + LLM 命名；多标签 RoBERTa（PDF 方向3/4）；**L1 蒸馏目标** | 蒸馏小模型 |
| **Calculator** | 任务 + DataFrame → 定量结果 + artifact | 有状态沙箱 kernel（见 3.3）；数据质量/分布/组间差异(卡方/Mann-Whitney)/节假日时序异常(STL/Prophet 残差) | 本地/API 写码 |
| **Analyst** | 数字 + 证据 → 洞察文本 | 合成 + 逐条挂 evidence_id | 强模型 |

> Business Expert 已折叠 → 需要外部业务知识时调 MCP tool `lookup_business_kb`（当前 stub）。

### 3.3 Calculator Harness（ADR-4：有状态 kernel + 自修复）

```
组件                  作用
─────────────────────────────────────────────────────────────
KernelSession         持久命名空间（dict 或 子进程 IPython kernel），变量跨步骤复用
ExecContract          代码注入 `df`(数据) + pandas/numpy/scipy/statsmodels；
                      约定 `RESULT = {...}` 回传结构化结果；图存 artifact
Sandbox               子进程执行；受限 builtins；禁网络/越界 IO；RLIMIT + 超时
SelfRepairLoop        捕获 traceback → 回喂 LLM(原代码+错误) → 重写 → 重试(MAX=3)；每次记日志
Reproducibility       固定随机种子；记录库版本；结论可重跑
```
- **repair-rate（触发率/成功率）= 评估指标**，喂给评估层。
- 自修复必须限次（防烂 codegen 烧 token），且 log 每次修复（防掩盖"模型不会写"）。

### 3.4 MCP 工具层（ADR-1）

**Mock MCP Server 暴露的 tool**（生产换实现，Agent 端零改动）：
```
query_reviews(filters{hotel_id,aspect,sentiment,date_range,...}, limit) -> Review[]
query_hotel_attrs(hotel_id | filters)                                   -> Attrs
get_aspect_timeseries(hotel_id, aspect, granularity)                    -> Series   # 看板复用
get_anomalies(scope)                                                    -> AnomalyEvent[]
lookup_business_kb(query)                                               -> []       # STUB；生产接公司KB
```
- Mock server 后端：DuckDB/SQLite（结构化）+ 向量索引（评论）。
- **数据获取走 MCP；分析在 Calculator**。bring-your-own-data：上传 → 注册临时数据源 → Calculator 加载。

### 3.5 Memory（抽取 → 召回 → 固化）

借鉴 Claude Code 记忆设计（实测对应：会话级偏好抽取 + 按需召回；后台自动整理为前沿能力）。

- **短期**：`turn_history` 进 prompt，支持多轮追问（PDF 方向19）。
- **长期**：`user_profile`（运营角色偏好：关注的 aspect、酒店范围、汇报口径），经 store/MCP 按 conversation/user 加载；落 Redis 或本地 KV。
- **抽取（会话结束触发）**：对话收尾时用 LLM 从 `turn_history` 抽取稳定偏好/事实 → 写入长期 store（结构化条目，带来源 conversation_id）。
- **召回（按需）**：新会话 `route` 前用 query/profile 检索相关记忆条目注入 prompt（不是全量灌）。
- **人工固化**：抽取出的条目先入「候选区」，经规则/人工确认后才晋升为长期记忆（防噪声污染）。
- **（Stretch）后台自动整理**：定期去重/合并/失效冲突条目；不阻塞核心里程碑。

### 3.6 Context Engineering（Claude Code 源码泄漏后的 learning）

实测确认的 trick，纳入工程规范：

- **分层 Prompt 组织**：稳定规则（system 角色、ADR 约束、输出 schema）放**前缀**且逐字稳定 → 命中后端 prefix cache；动态内容（query、检索证据、turn_history）放**后部**；工具定义放**独立字段**（不拼进 system 文本）。
- **后端缓存适配**：前缀逐字稳定是 vLLM **automatic prefix caching** / DeepSeek context caching 命中的前提；变动内容一律后置，避免缓存失效。把「prompt 拼装」抽成统一函数，强制「稳定段在前」不可被业务代码打乱。
- **对话历史 compaction**：`turn_history` 超阈值时，对早期轮次做摘要压缩（保留结论 + evidence_id，丢弃中间推理），控制上下文长度与成本。架构本身的上下文隔离（各 worker 不互看）已覆盖大部分 compaction 需求，故只补这一层。

---

## 4. 评估体系（PDF 方向17 + 简历命门）

| 层 | 评什么 | 数据 | 指标 |
|---|---|---|---|
| L1 路由 | simple/complex/越界 分类对不对 | 80-120 条标注 query | accuracy、per-class F1、混淆矩阵 |
| L2 工具选择 | Leader 派单对不对 | 每 query 标注「应调哪些 worker/tool」 | worker 选择 precision/recall/F1、plan 合法率 |
| L3 端到端 | 报告质量 + 忠实度 + 弃答 | golden set（复杂 query + 参考关键结论） | Faithfulness(结论挂到真证据的比例)、LLM-as-Judge(Factuality/Coverage/Actionability)、**abstention 测试集** → false-confidence rate / 正确弃答率 |
| 运营 | 系统开销 | — | 延迟 P50/P95、tokens/query、self-repair rate、cost/query |

- **abstention 测试集**：故意灌「数据不足」case，测它会不会假装有结论 —— 直接呼应「信息不足就说不足」的设计。
- 评估 harness 的复合分 = L3 Agentic RL 的 reward function。

---

## 5. 后训练管线（ADR-5：L1 地板 + L3 stretch）

### 数据复用（零额外采集）

| 项目本就要做的事 | 顺带产出的训练数据 |
|---|---|
| teacher 给全语料打 ABSA 标（看板 aspect 时序需要） | L1 `(评论→aspect+情感)` SFT 对 |
| tracing 记录路由/规划/工具调用 | L1 router 蒸馏对 / L2 行为蒸馏轨迹 |
| 评估 query 池 | L3 RL prompt 池 |
| 评估 harness | L3 reward function（无需标注输出） |
| 人工 Golden Set（PDF 强制） | 训练数据质量过滤 + 验证集 |

### L1（承诺交付）：SFT 蒸馏一个 Worker
- 目标：ABSA tagger（首选，效果清晰）或 query-router。
- 流程：teacher 打标 → 双层过滤（规则 + judge，同 PPTAgent）→ LoRA SFT（本地模型；tagger 可用更小模型）→ 对 golden set 评估 → 在线 A/B vs API（成本/延迟/质量）。
- 卖点：「SFT 蒸馏专用小模型替代 agent loop 中的 API 调用，降本提速」。

### L3（stretch）：Agentic RL 优化 planner/router
- prompt 池 = 评估 query 池；reward = harness 复合分（规则门控 + judge + faithfulness）。
- GRPO/GSPO，KL 锚点 to SFT ref；**3090 单卡建议用 1.7B 级小模型**（9B 放 policy+ref+rollout 太挤）。
- 评估 base / SFT / RL 三档。
- 与 PPTAgent 差异化：**多步策略 RL > 单轮生成 RL**。

### 自我改进 / Skill 蒸馏（Stretch — 离线半自动，对应 ACE / Voyager / Reflexion 范式）

> 核心里程碑**不依赖**它；但 trace schema 从第一天预留字段（成功标记 + 反馈信号），做不做都零额外采集成本。**绝不在线全自动闭环**（坏 skill 比没 skill 更糟），降级为离线批处理 + 人工/eval 门控。

- **反馈信号**：直接复用 eval harness 复合分 + 一个「用户采纳」布尔埋点（直接反馈）；可选 implicit（用户未追问/复制了产物）。**不单独建复杂 implicit 模型**。
- **离线蒸馏流程**：攒一批 trace → 取高分成功轨迹 → query-embedding KMeans 聚相似任务簇 → LLM 把每簇**草拟**成 SKILL.md（参数化模板/few-shot exemplar） → 入库前用 golden set 跑回归确认有增益 → **人工 review 后晋升**。
- **两种落地（对应简历双层叙事）**：
  - 轻：skill = prompt 模板 / few-shot，注入上下文（= §3.6 上下文工程路线）。
  - 重：高分轨迹簇直接喂 **L1 SFT 蒸馏 worker** —— 此时「蒸馏 skill」与「蒸馏小模型」是同一动作两种表述。
- **一句话价值**：trace → feedback → 离线蒸馏闭环，实现 Agent 持续自我改进。

---

## 6. PDF 算法方向对照（主攻 3 个 + 顺带）

- **主攻 1｜方向(3)(4)**：ABSA 蒸馏小模型 + 聚类自发现 aspect + 多标签
- **主攻 2｜方向(18)(19)**：Agentic 自适应（调研→评估→重派）+ 多轮 memory
- **主攻 3｜方向(17)**：评估三件套
- 顺带：(10) LLM 生成过滤条件、(14)/(15) LTR/MMR 重排、(16) 结构化回复 —— 报告各给一段

---

## 7. 组内接口契约（小组作业成败头号变量）

**首要动作：尽早冻结 API + JSON schema，先发 mock backend，让组员第一天对着假数据开工。**

### API 端点
```
POST /analyze            (SSE 流式) body:{query, conversation_id, data_ref?}
     stream events: routing | plan | worker_start | worker_result | tool_call | token | final
GET  /conversations/{id}                         -> 历史
GET  /aspects/timeseries ?hotel_id&aspect&granularity   -> 看板数据
GET  /anomalies          ?scope                  -> 异常事件
POST /data/upload                                -> data_ref（bring-your-own-data）
GET  /health
```

### 响应 Schema（核心）
```python
class Evidence(BaseModel):
    review_id: str; span: tuple[int,int] | None; quote: str   # 支撑前端「高亮引用」

class Conclusion(BaseModel):
    text: str; evidence: list[Evidence]; confidence: float; abstained: bool

class Report(BaseModel):
    summary: str; conclusions: list[Conclusion]; charts: list[dict] | None

class TraceEvent(BaseModel):      # 训练就绪 + 前端观测面板
    ts: float; node: str; type: str; model: str | None
    input: Any; output: Any; latency_ms: float; tokens: int | None
```

### 分工
- **你（算法）**：FastAPI 后面全部。
- **组员 A（开发/前端）**：消费 `/analyze` 流式，渲染报告 + 高亮证据 + trace 观测面板。
- **组员 B（数据/看板）**：消费 `/aspects/timeseries` + `/anomalies`；**点击异常点 → 模板化（bounded）复杂 query → `/analyze`**（PDF 数据方向1，跨团队闭环杀手级功能）。
- **协同**：OpenAPI spec + JSON schema 先冻结并版本化；mock backend 返回 canned 响应解阻塞。

---

## 8. 技术栈

```
语言/运行      Python 3.11, asyncio
编排           自写 orchestrator（状态机 + DAG + 并行 + 重试 + tracing）
LLM 服务       vLLM（本地 9B / 1.7B）; DeepSeek/GPT API
工具层         MCP（server + client）; DuckDB/SQLite; 向量库(FAISS/Chroma)
检索           Elasticsearch; LightGBM-LambdaRank(LTR) / MMR
ABSA           BERTopic; RoBERTa 多标签; transformers
Harness        子进程沙箱 + IPython kernel; pandas/numpy/scipy/statsmodels; Prophet/STL
后端           FastAPI + SSE
训练           TRL + PEFT(LoRA/QLoRA); GRPO/GSPO（L3）
评估           自建 golden set; RAGAS(参考); LLM-as-Judge
```

---

## 9. 里程碑与 cut line

| 里程碑 | 内容 | 估时 | 解阻塞 |
|---|---|---|---|
| **M0 薄脊柱** | 仓库骨架 + **冻结 API 契约 + 发 mock backend** + MCP mock server + 1 个 Retriever worker + 串行派单跑通 simple query | 3-4d | 组员可开工 |
| **M1 ABSA** | 蒸馏数据生成 + ABSA 小模型 + `/aspects/timeseries` | 5-7d | 看板可取数 |
| **M2 Calculator** | 有状态 harness（kernel+沙箱+自修复）+ 异常检测 + `/anomalies` | 5-6d | 看板异常点 |
| **M3 复杂路径** | research + 并行 fan-out + 逐结论证据 + abstention + memory | 4-5d | — |
| **M4 评估** | 三层评估 + golden set + abstention 测试集 | 4-5d | — |
| **M5 L1 蒸馏** | 训练脚本 + LoRA + A/B | 2-3d | — |
| **M6 L3（stretch）** | Agentic RL（reward 复用 harness） | 1-1.5w | — |
| **M7 交付** | 技术报告 + 关键提示词 + 2min 视频 | 2d | — |

**Cut line（时间不够按此顺序砍）**：① 砍 L3 → ② business-kb 维持 stub（已是）→ ③ MCP 降级为纯 Python 接口 → ④ 评估保留 L1+L3 两层。

---

## 10. 风险与缓解

| 风险 | 缓解 |
|---|---|
| 范围蔓延（编排吃光时间，算法变浅） | 薄脊柱先行 + cut line；时间砸 2-3 个深 worker |
| 多 Agent 延迟/成本 | 本地小模型跑路由；bounded fan-out；缓存 |
| LLM 生成代码不安全 | 子进程沙箱 + 受限 builtins + 超时 |
| L3 RL 不稳 | 小模型 + KL 锚点 + reward 复用 harness；仅 stretch |
| 组员被阻塞 | schema 冻结 + mock backend day 1 |
| 证据幻觉 | 校验 evidence_id 真实存在 + faithfulness 评估 |

---

## 11. 新仓库目录结构

```
voc-agent/
  CLAUDE.md                 # 项目上下文 + ADR + 约定（见 §12）
  PLAN.md                   # 本文档
  pyproject.toml
  config/default.yaml
  src/voc_agent/
    orchestrator/           # state, router, planner, dispatcher, aggregator, tracing
    workers/                # base, retriever, absa, calculator, analyst
    harness/                # kernel, sandbox, repair, artifacts
    mcp/                    # server, client, tools
    memory/                 # short_term, long_term
    api/                    # fastapi app, schemas, sse
    eval/                   # routing, tool_selection, e2e, golden_sets, metrics
    training/               # distill_l1, agentic_rl_l3, data_pipeline, reward
    data/                   # loaders, indexing
  mock_backend/             # 给组员的 canned 响应服务
  data/                     # 课程数据集 + golden sets
  prompts/                  # 关键提示词（课程交付物）
  scripts/  tests/  notebooks/
```

---

## 12. 启动新 Claude Code 项目

1. 新建 `voc-agent/`，把本文件放为 `PLAN.md`。
2. 写 `CLAUDE.md`，至少包含：
   - 项目定位（§0）+ ADR 表（§1，**告诉 Claude 不要重新推翻**）
   - 技术栈（§8）、目录结构（§11）、运行/测试命令
   - 两条铁律：**① tracing schema 必须训练就绪可 replay；② API 契约先冻结再写实现**
   - **Prompt 分层规则**：所有 prompt 经统一拼装函数生成，稳定段（system/ADR/schema）在前且逐字稳定以命中 prefix cache，动态内容（query/证据/历史）后置，工具走独立字段 —— 业务代码不得打乱此顺序（§3.6）
   - eval-first 原则：评估 harness 早做（它也是 L3 的 reward）
3. 第一批任务（对应 M0）：
   - [ ] 搭仓库骨架 + pyproject + config
   - [ ] 定义并冻结 `api/schemas.py`（Report/Conclusion/Evidence/TraceEvent）+ OpenAPI
   - [ ] `mock_backend/` 返回 canned 响应（解阻塞组员）
   - [ ] MCP mock server：`query_reviews` + `query_hotel_attrs`
   - [ ] orchestrator 最小版：route → plan_simple → dispatch（串行）→ aggregate
   - [ ] Retriever worker（先向量召回，LTR/MMR 后置）
   - [ ] `/analyze` 串行跑通 simple query 端到端

---

## 13. 简历产出（做完后填实际数字）

本项目支撑的 bullet（与 PPTAgent 后训练并列）：
- **多 Agent 编排**：自写 Leader/Worker orchestrator，意图路由（simple/complex/越界）+ complex 走 research→plan→并行 fan-out；上下文隔离 + 专业化
- **Code Interpreter Harness**：有状态沙箱 kernel + 限次错误回灌自修复，把 LLM 定量分析从"猜数"变可靠引擎
- **MCP 工具层**：数据/工具访问基于 MCP，生产数据工具可插拔接入
- **证据溯源 + 弃答**：逐结论挂证据，数据不足主动弃答，faithfulness/abstention 可量化
- **Agent 评估**：路由/工具选择/端到端忠实度三层评估 + abstention 测试集
- **后训练**：SFT 蒸馏小模型替代 agent loop 中 API 调用降本（L1）；(stretch) 以评估 harness 为 reward 的 Agentic RL 优化 planner（L3）
- **上下文工程 + 自我改进**：分层 Prompt 设计（稳定前缀命中 prefix cache）+ 记忆抽取/按需召回 + 对话历史 compaction；(stretch) trace→feedback→离线 Skill 蒸馏闭环，高分轨迹经 eval 门控后沉淀为可复用模板或 SFT 语料
```
