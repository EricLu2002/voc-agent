# VOC Agent — 项目上下文（Claude Code 专用）

## 项目定位
酒店 VOC（Voice of Customer）多 Agent 分析系统。面向酒店总部/区域运营的 B 端系统。
Leader/Worker 编排 + 有状态代码执行 harness + MCP 工具层。

数据集：`data/comments.csv`，约 65 万条酒店评论（携程格式）。
字段：`_id, comment, hotel_id, hotel_name, images, publish_date, publish_location, review_count, room_type, score, stay_date, total, travel_type, useful_count, user_name`

---

## ADR（技术决策记录）— 已锁定，不要重新推翻

| # | 决策 | 选择 |
|---|---|---|
| ADR-1 | 工具/数据访问层 | MCP 协议 + mock server（课程用 mock，生产换真 server 零改动） |
| ADR-2 | 编排框架 | 自写 orchestrator（Python 状态机 + asyncio），见 `src/voc_agent/orchestrator/` |
| ADR-3 | LLM 后端 | 混合：本地 9B（vLLM, 服务器 3090）跑路由/规划；DeepSeek/GPT API 跑综合+Judge |
| ADR-4 | Calculator harness | 有状态 kernel + 限次自修复（`src/voc_agent/harness/`） |
| ADR-5 | 后训练 | L1 蒸馏 Worker（ABSA tagger）做地板；L3 Agentic RL 做 stretch |
| ADR-6 | Business Expert | 折叠为 MCP tool `lookup_business_kb`（stub） |

---

## 目录结构
```
src/voc_agent/
  orchestrator/   state.py, router.py, planner.py, dispatcher.py, aggregator.py, tracing.py
  workers/        base.py, retriever.py, absa.py, calculator.py, analyst.py
  harness/        kernel.py, sandbox.py, repair.py, artifacts.py
  mcp/            server.py, client.py, tools.py
  memory/         short_term.py, long_term.py
  api/            schemas.py (FROZEN), app.py, sse.py
  eval/           routing.py, e2e.py, metrics.py
  training/       distill_l1.py, data_pipeline.py
  data/           loader.py, indexing.py
mock_backend/     main.py, canned_responses.py
config/           default.yaml
prompts/          router.md, planner.md, analyst.md
data/             comments.csv, voc.duckdb (generated), golden_sets/
```

---

## 两条铁律

1. **Tracing schema 必须训练就绪可 replay**：每次 LLM 调用必须记录 `ts, node, type, model, input, output, latency_ms, tokens`，写入 `TraceEvent`。见 `orchestrator/tracing.py`。

2. **API 契约先冻结再写实现**：`api/schemas.py` 是前后端契约，不得在实现中随意修改 schema 字段名/类型。加字段可以，改字段名/删字段须在文档中说明。

---

## Prompt 分层规则（ADR-2 上下文工程）
所有 prompt 经 `orchestrator/tracing.py` 的 `build_prompt()` 统一生成：
- **稳定段**（system 角色、ADR 约束、输出 schema）放**前缀**，逐字稳定 → 命中 prefix cache
- **动态内容**（query、检索证据、turn_history）放**后部**
- **工具定义**放独立字段，不拼进 system 文本
- 业务代码不得打乱此顺序

---

## 运行命令

```bash
# 安装
conda activate voc-agent
pip install -e ".[dev]"

# 初始化数据库（加载 CSV → DuckDB）
python scripts/setup_data.py

# 启动 MCP mock server（端口 8001）
python -m voc_agent.mcp.server

# 启动主 API server（端口 8000）
uvicorn voc_agent.api.app:app --reload --port 8000

# 启动 mock backend（端口 8002，给组员用）
python -m mock_backend.main

# 运行测试
pytest tests/ -v
```

---

## 环境变量（.env）
```
DEEPSEEK_API_KEY=sk-xxx
VOC_CONFIG=config/default.yaml
```

---

## 分工
- **你（算法后端）**：FastAPI 后面全部（orchestrator + workers + harness + MCP + eval + training）
- **组员 A（前端）**：消费 `/analyze` SSE 流，渲染报告 + 高亮证据 + trace 面板
- **组员 B（看板）**：消费 `/aspects/timeseries` + `/anomalies`；异常点 → 复杂 query → `/analyze`

---

## 里程碑
- **M0（当前）**：骨架 + API 契约 + MCP mock + Retriever + 串行 simple query 跑通
- **M1**：ABSA 蒸馏数据 + 小模型 + `/aspects/timeseries`
- **M2**：Calculator harness（有状态 + 自修复）+ 异常检测
- **M3**：complex 路径（research + 并行 fan-out + abstention + memory）
- **M4**：评估三层 + golden set
- **M5**：L1 LoRA 蒸馏
- **M6（stretch）**：L3 Agentic RL
