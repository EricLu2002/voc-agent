# 前端 — 对话主界面

---

## 第 1 轮（讨论）

后端 API 已经设计好了，`POST /analyze` 返回 SSE 流，事件类型包括：
- `routing`：意图识别结果，包含 `intent` 和 `reason`
- `plan`：任务列表，包含每个 task 的 `task_id` 和 `worker`
- `worker_start` / `worker_result`：单个任务开始/完成
- `abstention`：全局弃答事件
- `final`：最终报告，包含 `summary` 和 `conclusions`（每条结论有 `text, confidence, evidence[], abstained`）

我想做一个对话式的前端界面，用户输入问题，实时展示上面这些事件，最后渲染报告。界面上要有左侧历史记录（localStorage 持久化）。

技术选型上，我想用纯 HTML + Vanilla JS，不引入 React/Vue，尽量简单。你觉得整体布局和交互流程应该怎么设计？

---

## 第 2 轮（讨论）

SSE 消费这块我想确认一下：

浏览器的 `EventSource` 和用 `fetch` + `ReadableStream` 手动解析，哪种更合适？后端用的是 `sse-starlette`，事件格式是标准 SSE（`data: {...}\n\n`）。

另外，对于 `final` 事件里的 conclusions，我想做成可点击展开的证据列表，每条结论上面显示置信度进度条，颜色根据置信度高低变化（绿/黄/红）。这个交互用原生 JS 怎么实现比较干净？

---

## 第 3 轮（plan）

请规划前端的完整实现，包括：

1. `index.html` 的整体 DOM 结构（左侧历史栏、右侧主区域、底部输入框）
2. `app.js` 的核心模块划分：SSE 消费逻辑、事件处理分发（`handleEvent`）、报告渲染（`renderReport`、`buildConclusion`）、历史记录管理
3. `style.css` 的关键样式类（`.card`, `.conclusion`, `.evidence-list`, `.confidence-bar`, `.step-dot` 状态动画）
4. 历史记录的数据结构和 localStorage key
5. 从 dashboard 跳转过来时如何通过 URL 参数 `?q=...` 自动填入并触发查询

---

## 第 4 轮（执行）

请实现 `app.js` 中的 SSE 消费核心逻辑。

用 `fetch` + `ReadableStream` 方式，不用 `EventSource`。需要处理：
- buffer 拼接（`\r\n\r\n` 分割，最后一个可能不完整的 chunk 留在 buffer）
- 从每个 SSE block 中找到 `data:` 开头的行，截取后 JSON.parse
- 解析失败的 block 跳过，不抛出异常

解析出来的 event 传给 `handleEvent(event, context)` 处理。

---

## 第 5 轮（执行）

实现 `buildConclusion(c)` 函数，要求：

- 置信度进度条：`confidence * 100` 作为宽度百分比，颜色：≥70% 绿色、40-70% 橙色、<40% 红色
- 弃答状态：`c.abstained = true` 时显示"数据不足"标签，并展示 `c.abstain_reason`
- 证据列表默认收起（`class="evidence-list"`），点击结论 header 切换展开/收起，箭头符号 ▾/▴ 同步变化
- 每条 evidence 显示：`ev.quote`（引用文本），`ev.hotel_name`、`ev.publish_date`、`ev.score`、`ev.review_id`

注意 `ev.quote` 和其他字段都需要做 HTML 转义（`escHtml`）。

---

## 第 6 轮（执行）

实现历史记录模块：

- `STORAGE_KEY = 'voc_sessions'`，从 localStorage 读取 `[{id, query}]`
- `addHistoryItem(id, query)`：插入到头部，只保留最近 30 条，写回 localStorage，重新渲染历史列表
- `renderHistory()`：遍历渲染为 `.history-item` div，当前会话高亮（`active` 类），点击调用 `loadSession(id)`
- `loadSession(id)`：切换 `conversationId`，调用 `GET /conversations/{id}` 恢复历史，user 轮和 assistant 轮用不同样式卡片展示
