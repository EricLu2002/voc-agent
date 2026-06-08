# 交接文档 (HANDOFF)

本仓库是**算法后端**部分。本文档说明：① 已完成什么 ② 接口契约（前端/看板对接）
③ 下游待做 ④ 如何复现重型产物（模型/索引）。

---

## 1. 已完成（算法后端，本仓库）

| 模块 | 状态 | 说明 |
|------|------|------|
| Orchestrator | ✅ | route→research→plan→dispatch(并行)→aggregate(弃答)→persist |
| Retriever (Agentic RAG) | ✅ | 自适应多轮检索 + MMR + 向量召回（需索引） |
| ABSA Worker | ✅ | 蒸馏 RoBERTa，全语料标注入库 |
| Calculator harness | ✅ | 有状态 kernel + 沙箱 + 限次自修复 |
| Analyst | ✅ | 综合 + 逐结论挂证据 + ABSA 结构化输入 |
| MCP server/client | ✅ | 7 个工具 |
| Memory | ✅ | 短期 compaction + 长期 recall/抽取 |
| 三层评估 | ✅ | routing/tool_selection/e2e + 复合分 |
| FastAPI | ✅ | /analyze SSE + 看板端点 |
| Mock backend | ✅ | canned 响应（解阻塞组员） |
| **前端（主界面 + 看板）** | ✅ | `static/` — 纯 HTML/JS，SSE 流式渲染 + 证据溯源 + 根因分析面板 |

**测试**：87 个单元/集成测试全过（`pytest tests/ -v`）。

---

## 2. 接口契约（FROZEN）

> 字段定义见 `src/voc_agent/api/schemas.py`。**改字段名/删字段须通知前端**，加字段兼容。

### POST /analyze （SSE 流式）
请求：`{query: str, conversation_id: str, data_ref?: str}`
流事件 `type`：`routing` → `research`(complex) → `plan` → `worker_start`/`worker_result` → `abstention`(可选) → `final`

`final.report`：
```json
{
  "summary": "...",
  "conclusions": [
    {"text": "...", "evidence": [{"review_id","quote","hotel_id","hotel_name","score","publish_date"}],
     "confidence": 0.9, "abstained": false, "abstain_reason": null}
  ],
  "query": "...", "conversation_id": "..."
}
```
`final.trace`：`[{ts,node,type,model,input,output,latency_ms,tokens}]`（前端可做观测面板）

### 其他端点
- `GET /conversations/{id}` → 历史
- `GET /aspects/timeseries?hotel_id&aspect&granularity` → 看板时序（真实 ABSA 数据，含 `source` 字段）
- `GET /anomalies?scope&top_n` → 异常事件（z-score 检测，含 `sample_comments`）
- `GET /hotels?hotel_name&hotel_id` → 酒店检索
- `POST /data/upload` → bring-your-own-data
- `GET /health`

**Mock backend**（`python -m mock_backend.main`，:8002）返回以上所有端点的 canned 响应，前端可零依赖开工。

---

## 3. 下游待做

### 前端（消费 /analyze）— 已完成
- [x] 接 SSE 流，逐事件渲染：路由徽章 → 计划步骤 → worker 进度 → 最终报告
- [x] **证据高亮**：结论下的 evidence 用 `review_id` + `quote` 渲染可点击引用
- [x] 弃答态提示（`abstained` 结论 / `abstention` 事件）
- [ ] trace 观测面板（消费 `final.trace`）— 待后续迭代

### 看板（消费 /aspects/timeseries + /anomalies）— 已完成
- [x] 维度情感时序图（8 维度可选，ECharts 双 Y 轴 + 中性线 + 渐变填充）
- [x] 异常点列表 + 详情（sample_comments 弹窗）
- [x] **杀手级闭环**：点击异常点 → 模板化复杂 query → 滑入面板 SSE 流式根因分析

### 前端文件
```
static/
  index.html       # 主界面 — 对话式 VOC 分析
  app.js           # SSE 流消费 + 报告渲染 + localStorage 历史
  dashboard.html   # 数据看板 — 趋势图 + 异常表 + 分析面板
  dashboard.js     # ECharts 图表 + 异常表格 + 面板 SSE 分析
  style.css        # 共用样式（主界面 + 看板）
```
启动后端后访问 `http://localhost:8000`（主界面）和 `http://localhost:8000/dashboard`（看板）。

### 算法侧可选增强
- [ ] 扩 L3 golden set（当前 8 条偏小）
- [ ] LTR 重排（方向14）/ HyDE（方向11）
- [ ] Agentic RL（reward 已就绪 `eval/runner.composite_reward`）

---

## 4. 复现重型产物（不入 git，需在服务器/GPU 跑）

大文件（DuckDB、模型权重、向量索引、标注 jsonl）已 `.gitignore`。复现步骤：

```bash
# (1) 数据库：CSV → DuckDB
python scripts/setup_data.py

# (2) ABSA 标注 + 训练 + 全量入库
python scripts/label_absa.py --full                 # 教师打标(本地,~¥121)
#   → scp 到服务器，下 hfl/chinese-roberta-wwm-ext，跑：
python scripts/train_absa.py                         # LoRA/全量微调(3090)
python scripts/build_absa_index.py --rebuild         # 全量推理入库 absa_labels

# (3) 向量索引(服务器 GPU)
python -c "from modelscope import snapshot_download; snapshot_download('BAAI/bge-small-zh-v1.5', local_dir='/root/models/bge-small-zh-v1.5')"
EMBED_MODEL=/root/models/bge-small-zh-v1.5 python scripts/build_vector_index.py
#   → 回传 data/vector_index/，本地用 EMBED_MODEL=models/bge-small-zh-v1.5

# (4) (可选)router 蒸馏实验
python scripts/build_router_distill_data.py --n-per-intent 150 --teacher-model deepseek-v4-pro
python scripts/train_router_lora.py                  # 服务器，基座 Qwen3-1.7B
python scripts/eval_router_ab.py                     # base/SFT/teacher 三档
```

> **结论备忘**：router 蒸馏实测 base 已够用（SFT 无增益），生产可直接用 API 路由或 base 小模型。

---

## 5. 环境

- conda `voc-agent`（Python 3.11），`pip install -e ".[dev]"`
- `.env`：`DASHSCOPE_API_KEY`（DashScope OpenAI 兼容端点，模型 deepseek-v4-flash）
- 本地推理依赖：`torch transformers sentence-transformers faiss-cpu`（CPU 可跑）
- 带向量的运行需设 `EMBED_MODEL=models/bge-small-zh-v1.5`
