# 酒店 VOC 智能分析 Agent

> 《大模型技术原理与商业应用》期末项目 · 算法方向
> 面向酒店总部/区域运营的 **B 端 VOC（Voice of Customer）多 Agent 分析系统**

一个能**识别意图、自主规划、Agentic 检索、逐结论挂证据、信息不足主动弃答**的酒店评论分析 Agent。
自写 Leader/Worker 编排 + 有状态代码执行 harness + MCP 工具层 + 蒸馏小模型。

---

## 核心亮点

| 能力 | 实现 | 量化结果 |
|------|------|---------|
| **多 Agent 编排** | 自写状态机：route→research→plan→并行 dispatch→aggregate | L1 路由 100% · L2 工具选择 F1 0.955 |
| **Agentic RAG** | retrieve→自评→不满意则升级策略(关键词→放宽→向量)→MMR 重排 | 检索覆盖按需自适应 |
| **证据溯源 + 弃答** | 逐结论挂 review_id，证据真实性校验，数据不足主动弃答 | 忠实度 1.0 · 弃答正确率 100% · 假自信 0% |
| **ABSA 蒸馏** | RoBERTa 多标签细粒度情感，全语料 41 万条标注 | macro-F1 0.92 |
| **三层评估** | 路由 / 工具选择 / 端到端(忠实度+Judge+弃答) | 复合分可复用为 RL reward |
| **上下文工程** | 分层 prompt（稳定前缀命中缓存）+ 记忆抽取/召回 | — |

**评估驱动的质量优化**（全靠架构，模型始终用最便宜的 deepseek-v4-flash）：
报告质量 Judge **2.38 → 3.83（+61%）**，证据覆盖 **0.42 → 0.80（+92%）**。

---

## 架构

```
用户 Query
   │
   ▼  ┌──────────────── Leader (Orchestrator, 自写状态机) ─────────────────┐
   memory.recall → route ─┬─ simple   → plan → dispatch(串行)
                          ├─ complex  → research(数据画像) → plan(并行DAG) → dispatch(fan-out)
                          ├─ out_of_scope / clarify → 直接回复
                          ▼
                   aggregate(证据校验 + 弃答) → 报告 → persist memory + emit trace
   │
   ├── Retriever(Agentic RAG)  ── ABSA(蒸馏RoBERTa)  ── Calculator(沙箱+自修复)  ── Analyst(综合挂证据)
   │         └──────────────────────── MCP Client ───────────────────────────┘
   │                                        │
   │                              MCP Server (mock→生产可换)
   │            query_reviews / search_reviews_semantic / get_review_aspects /
   │            get_aspect_timeseries / get_anomalies / lookup_business_kb
   │
   ─────────────── FastAPI 边界（组内接口契约）───────────────
        前端 Web(消费 /analyze SSE)      数据看板(消费 /aspects/timeseries + /anomalies)
```

详见 [docs/technical_report.md](docs/technical_report.md)（技术报告）与 [docs/HANDOFF.md](docs/HANDOFF.md)（分工与交接）。

---

## 快速开始

### 1. 环境

```bash
conda create -n voc-agent python=3.11 -y
conda activate voc-agent
pip install -e ".[dev]"
# 本地推理(可选)：ABSA / 向量检索
pip install torch transformers sentence-transformers faiss-cpu
```

### 2. 配置

```bash
cp .env.example .env       # 填入 DASHSCOPE_API_KEY
```
`config/default.yaml` 默认用 DashScope 的 `deepseek-v4-flash`（OpenAI 兼容端点）。

### 3. 数据

```bash
python scripts/setup_data.py      # CSV → DuckDB（41 万条评论）
```
> 生成的 `data/voc.duckdb`、ABSA 标注、向量索引、模型权重等大文件不入库（见 `.gitignore`）。
> 完整复现 ABSA/向量能力需在服务器跑 `scripts/build_absa_index.py`、`scripts/build_vector_index.py`（见 docs/HANDOFF.md）。

### 4. 跑 Demo（端到端）

```bash
EMBED_MODEL=models/bge-small-zh-v1.5 python scripts/demo.py "广州花园酒店的卫生有什么问题"
python scripts/demo.py --tour     # simple/complex/越界/弃答 四种路径巡演
```

### 5. 启动服务 & 前端页面

```bash
# 启动后端 API
uvicorn voc_agent.api.app:app --reload --port 8000

# （可选）mock backend，canned 响应解阻塞前端开发
python -m mock_backend.main                          # :8002
```

启动后浏览器访问：

| 地址 | 页面 | 说明 |
|------|------|------|
| `http://localhost:8000` | **主界面** | 对话式 VOC 分析，输入问题 → SSE 流式渲染报告 |
| `http://localhost:8000/dashboard` | **数据看板** | 情感趋势图 + 异常事件表 + 点击触发根因分析 |

**主界面功能**：左侧对话历史（localStorage 持久化）、中间 SSE 进度（意图识别 → 任务规划 → Worker 执行 → 报告渲染）、结论置信度进度条 + 可展开证据列表（quote + 酒店 + 日期 + review_id）。

**数据看板功能**：8 维度侧边栏切换、酒店搜索/筛选、统计卡片（评论数/情感均值/环比变化/异常数）、ECharts 情感趋势图（双 Y 轴 + 中性线 + 渐变填充）、异常事件表格（z-score 跌幅 + 样例弹窗）、**杀手级闭环**：点击异常行 → 右侧滑入面板 → 模板化 query → SSE 流式根因分析（置信度 + 证据溯源 + 弃答提示）。

前端文件位于 `static/` 目录（纯 HTML + Vanilla JS，零构建依赖）：
```
static/
  index.html       # 主界面
  app.js           # 主界面逻辑（SSE 消费、报告渲染、历史管理）
  dashboard.html   # 数据看板
  dashboard.js     # 看板逻辑（ECharts、异常表格、分析面板）
  style.css        # 共用样式
```

### 6. 测试 & 评估

```bash
pytest tests/ -v                                     # 87 个测试
python -m voc_agent.eval.runner                      # 三层评估 + 复合分
```

---

## 目录结构

```
src/voc_agent/
  orchestrator/   state, router, planner, research, dispatcher, aggregator, tracing
  workers/        retriever(Agentic RAG), absa, calculator, analyst, rerank, retrieval_assess
  harness/        kernel, sandbox, repair, artifacts   (Calculator 有状态执行)
  mcp/            server, client, tools                (7 个工具)
  memory/         short_term(compaction), long_term(recall/persist)
  api/            schemas(FROZEN契约), app(FastAPI), sse
  eval/           routing(L1), tool_selection(L2), e2e(L3), metrics, runner(复合分)
  training/       data_pipeline, router_infer          (蒸馏)
  data/           loader, vector_store
mock_backend/     给组员的 canned 响应服务
scripts/          setup_data, label_absa, train_absa, build_absa_index,
                  build_vector_index, train_router_lora, eval_router_ab, demo
prompts/          router, planner, planner_complex, analyst（关键提示词交付物）
docs/             technical_report.md, HANDOFF.md
```

---

## 分工

- **算法后端（已完成，本仓库）**：orchestrator + workers + harness + MCP + eval + 蒸馏 + Agentic RAG
- **前端（已完成）**：`static/` 目录 — 对话主界面 + 数据看板，消费 `/analyze` SSE 流 + `/aspects/timeseries` + `/anomalies`
- **看板（已完成）**：情感趋势图 + 异常事件表 + 滑入根因分析面板，异常点 → 模板化 query → `/analyze` 闭环
