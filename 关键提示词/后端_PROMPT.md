# 后端 — Orchestrator / Workers / MCP / Eval

---

## 第 1 轮（讨论）

我在做一个酒店评论分析系统，数据是携程的 41 万条酒店评论，存在 DuckDB 里。我想做一个能回答自然语言问题的 Agent，比如"广州花园酒店的卫生有什么问题"或者"对比上海和广州五星酒店在服务方面的差异"。

这两类问题复杂度差别很大，第一种只需要检索一家酒店的评论再总结，第二种需要跨酒店检索、统计计算、对比分析多个步骤。我想做一个能自动区分这两类问题并选择不同处理路径的系统。

你觉得用什么样的 Agent 架构比较合适？我不想直接用 LangChain，想自己写核心逻辑，方便后续做评估和 RL。

---

## 第 2 轮（讨论）

Router → Planner → Dispatcher → Workers → Aggregator 这个状态机流程几个细节想确认：

1. Router 用 few-shot LLM 分类，那 prompt 怎么设计？有没有什么 prefix cache 的考虑？
2. Planner 对 simple 和 complex 两类路径用不同 prompt，complex 路径需要先做一个"数据画像"（research 节点），这个数据画像具体包含什么？
3. Dispatcher 做并行任务调度，依赖关系怎么表示？用 Kahn 拓扑排序吗？
4. Aggregator 需要做防幻觉校验，具体怎么验证 `review_id` 是否真实存在？

---

## 第 3 轮（plan）

请帮我规划一下后端的完整实现方案，包括：

1. 目录结构（`src/voc_agent/` 下各子模块的划分）
2. 核心数据结构 `AgentState`、`SubTask`、`WorkerResult`、`Evidence` 的字段定义
3. 状态机的节点流转逻辑（route → research → plan → dispatch → aggregate 的条件分支）
4. 四类 Worker 的职责边界（Retriever、ABSA、Calculator、Analyst）
5. MCP 工具层的设计思路（为什么要用 MCP，Mock backend 怎么解阻塞）
6. Tracing 机制：所有 LLM 调用怎么统一记录到 `AgentState.trace`？

请给出可直接落地的方案，不需要写代码，先列出设计决策和关键接口。

---

## 第 4 轮（执行）

请帮我实现 `orchestrator/state.py`，包含 `AgentState`、`SubTask`、`WorkerResult`、`Evidence`、`Turn` 这几个 dataclass，以及 `AgentState.add_trace()` 方法。

要求：
- 用 Python dataclass，类型注解完整
- `AgentState` 的 `intent` 字段是枚举，值为 `simple | complex | out_of_scope | clarify`
- `Evidence` 包含 `review_id, quote, hotel_id, hotel_name, score, publish_date`
- `add_trace()` 向 `self.trace` 追加一条 `TraceEvent`，字段包含 `ts, node, type, model, input, output, latency_ms, tokens`

---

## 第 5 轮（执行）

实现 `orchestrator/router.py`。

需求：
- 从 `prompts/router.md` 加载 system prompt，文件不存在时用内置 fallback
- 使用 `build_messages(system_prefix, dynamic_user, turn_history)` 构建消息，确保 stable prefix 在前
- 调用 `llm_call(state, node="router", messages, model, response_format={"type":"json_object"}, temperature=0.1)`
- 返回的 JSON 格式为 `{"intent": "...", "reason": "..."}`，需要鲁棒解析（JSON 解析失败时用正则提取 `{...}`）
- 写入 `state.intent` 和 `state.intent_reason`

---

## 第 6 轮（执行）

实现 Agentic RAG，对应 `workers/retriever.py`。

核心逻辑是三级升级检索：
1. `keyword`：直接用 planner 提供的参数调用 `client.query_reviews(**params)`
2. `broaden`：去掉 `sentiment, score_min, score_max, date_from, date_to` 等限制条件后再检索
3. `vector`：调用 `client.search_reviews_semantic(query, hotel_id, limit)`

每轮检索后调用 `assess_retrieval(query, pool, absa_rows, focus)` 评估是否充足（`verdict.sufficient`）。

关键：当 pool 中已有 `ENOUGH_RECALL = 15` 条时，停止升级，即使评估未通过。这是为了防止向量召回对聚合查询的稀释。

最后用 `mmr_rerank(query, candidates, k=20, lambda_=0.7)` 重排。

---

## 第 7 轮（执行）

实现 `orchestrator/aggregator.py`，两层安全机制：

1. 收集所有 `state.worker_results` 中成功任务的 `evidence`
2. 对每个 `review_id` 向 DuckDB 的 `reviews` 表做 SQL 查询校验真实存在（用 `IN (?, ?, ...)` 批量查），不存在的丢掉并计数为 `hallucinated`
3. 如果有效证据数 < `MIN_EVIDENCE_FOR_CONFIDENCE = 3`，设 `state.abstained = True`
4. 调用 `state.add_trace()` 记录结果

注意：如果 DB 连接失败，应该 fail open（不丢弃证据），而不是 fail closed。

---

## 第 8 轮（执行）

实现三层评估体系，`eval/runner.py` 中的 `composite_reward()` 函数。

5 个分量及权重：
- `routing_acc`: 0.20
- `tool_f1`: 0.20
- `faithfulness`: 0.25
- `judge_norm`: 0.20（avg_judge_score / 5，judge 有三个子维度：事实性/覆盖性/可执行性，满分各 5 分）
- `abstention_correct`: 0.15

`FALSE_CONFIDENCE_PENALTY = 0.5`，最终 `reward = max(0, base - 0.5 * false_confidence_rate)`

同时帮我设计 `eval/runner.py` 的 CLI 接口，支持 `--no-judge`（跳过 LLM Judge）和 `--layer routing/tools/e2e` 参数。
