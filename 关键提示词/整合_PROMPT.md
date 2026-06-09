# 整合 — FastAPI 接口 / SSE 协议 / Mock Backend / 联调

---

## 第 1 轮（讨论）

后端 Agent 核心和前端都基本做好了，现在需要把它们整合起来。我需要一个 FastAPI 应用作为入口，主要做几件事：

1. `POST /analyze`：接收查询，跑完整 Pipeline，用 SSE 流式推送中间事件和最终报告
2. `GET /aspects/timeseries` 和 `GET /anomalies`：供看板调用，转发给 MCP client
3. 提供 `static/` 目录的静态文件服务，`GET /` 重定向到主界面，`GET /dashboard` 重定向到看板
4. 多轮对话：`conversation_id` 关联历史，存在内存 dict 里（生产可换 Redis）

SSE 这块有几个问题：前端用 `fetch + ReadableStream` 消费，后端怎么保证 event 格式正确？sse-starlette 的 `EventSourceResponse` 怎么用？

---

## 第 2 轮（讨论）

还有一个协作问题。前端和看板开发同学需要在后端还没跑起来的时候就能测试，我想做一个 Mock backend，在 `:8002` 上提供所有端点的 canned 响应，包含真实的 SSE 流格式。

Mock 的 `/analyze` 需要模拟出完整的事件序列（routing → plan → worker_start × N → worker_result × N → final），并且 `final.report` 里要有真实结构的结论和证据字段，让前端能测试到所有渲染路径（包括弃答路径）。

应该怎么设计这个 mock？用 FastAPI 还是 Flask？

---

## 第 3 轮（plan）

请规划整合层的完整实现：

1. `api/app.py` 的结构（中间件、静态文件挂载、各端点实现）
2. `POST /analyze` 端点的实现细节：如何把 `run_pipeline` 的 async generator 包装成 SSE 流，保证 finally 块里持久化会话
3. `api/sse.py` 的辅助函数设计
4. `api/schemas.py` 的请求/响应 pydantic 模型（`AnalyzeRequest`、`ConversationHistory`、`DataUploadResponse` 等），以及为什么这个文件要冻结（FROZEN）
5. Mock backend 的设计：目录结构、SSE 模拟的实现方式（用 `asyncio.sleep` 模拟延迟，yield 各类事件）

---

## 第 4 轮（执行）

实现 `api/app.py`，重点是 `POST /analyze` 端点：

```python
@app.post("/analyze")
async def analyze(request: AnalyzeRequest):
    # 1. 从 _conversations 恢复历史 turns
    # 2. 构建 AgentState
    # 3. 定义 async def event_generator()：
    #    - async for event in run_pipeline(state, workers, cfg): yield json.dumps(event)
    #    - except: yield error event
    #    - finally: 持久化 user turn 和 assistant turn（用 state.final_report.summary）
    # 4. return EventSourceResponse(event_generator())
```

另外实现静态文件挂载：用 `app.mount("/static", StaticFiles(directory="static"), name="static")`，`GET /` 重定向 `/static/index.html`，`GET /dashboard` 重定向 `/static/dashboard.html`。

CORS 配置从 config.yaml 读取 `api.cors_origins`，文件加载失败时默认 `["*"]`。

---

## 第 5 轮（执行）

实现 Mock backend。

在 `mock_backend/main.py` 里用 FastAPI，端口 `:8002`，包含：

1. `POST /analyze`：模拟完整 SSE 事件序列，用 `asyncio.sleep(0.3~0.5)` 模拟各步骤延迟，依次 yield：
   - `{"type":"routing","intent":"complex","reason":"跨酒店对比分析"}`
   - `{"type":"plan","tasks":[{"task_id":"t1","worker":"retriever"},{"task_id":"t2","worker":"analyst","depends_on":["t1"]}]}`
   - `{"type":"worker_start","task_id":"t1","worker":"retriever"}`
   - `{"type":"worker_result","task_id":"t1","worker":"retriever","success":true,"summary":"检索到 18 条评论"}`
   - `{"type":"worker_start","task_id":"t2","worker":"analyst"}`
   - `{"type":"worker_result","task_id":"t2","worker":"analyst","success":true}`
   - `{"type":"final","report":{...}}` — report 里要有真实结构的 conclusions（包含至少1条正常结论和1条 abstained 结论）

2. `GET /aspects/timeseries`：返回 12 个月的假数据，`avg_sentiment` 在 0.3~0.8 之间波动
3. `GET /anomalies`：返回 3~5 条假异常事件，包含 `sample_comments`
4. `GET /health`、`GET /hotels`、`GET /conversations/{id}`

---

## 第 6 轮（执行）

端到端联调遇到了一个问题：前端调 `/analyze` 时，SSE 数据解析不稳定，有时候第一条事件能收到，后续的全丢了。

我排查了一下，发现后端 `EventSourceResponse` 发出的 SSE 格式是 `data: {...}\r\n\r\n`，而前端 buffer 切割用的是 `split(/\r?\n\r?\n/)` 理论上应该能匹配，但在某些情况下 buffer 里剩余的不完整 chunk 没有被正确处理。

帮我看看前端 SSE 解析这段代码，找出 bug：

```javascript
const parts = buffer.split(/\r?\n\r?\n/);
buffer = parts.pop();
for (const part of parts) {
  const dataLine = part.split(/\r?\n/).find(l => l.startsWith('data:'));
  // ...
}
```

另外有没有可能是 Chrome 的流式读取有 buffer 延迟，需要设置某个 header？
