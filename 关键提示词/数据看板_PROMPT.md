# 数据看板

---

## 第 1 轮（讨论）

后端有两个看板相关端点：
- `GET /aspects/timeseries?hotel_id&aspect&granularity=month`：返回月度情感趋势，每个时间点包含 `month, avg_sentiment, review_count`
- `GET /anomalies?scope&top_n`：返回 z-score 异常事件，每条包含 `hotel_name, aspect, date, score_drop, z_score, review_count, sample_comments`

我想做一个数据看板，左侧有 8 个情感维度的切换按钮（卫生/服务/位置/设施/餐饮/性价比/噪音/停车），右侧展示：
1. ECharts 折线图，显示选中维度的月度情感趋势，双 Y 轴（左：情感值 -1~1，右：评论数）
2. 异常事件表格，z-score 跌幅标红，可以点击某行样例评论展开弹窗
3. 一个"杀手级"功能：点击异常行，右侧滑入分析面板，自动构造查询语句，调用 `/analyze` SSE，流式渲染根因分析结果

技术栈还是纯 HTML + Vanilla JS，引入 ECharts CDN。你觉得布局和交互细节怎么设计？

---

## 第 2 轮（讨论）

滑入面板这个我想再想想。当用户点击某条异常行时，需要自动构造一个自然语言查询，比如"XX酒店的卫生方面在2024-03出现了显著下降（跌幅3.2），请分析根本原因"。

面板里要消费 `/analyze` 的 SSE 流，显示事件徽章序列（routing → plan → worker_start/result → final），最后渲染结论（置信度 + 证据引用）。

有个问题：如果用户连续点击多条异常行，新分析应该中止前一次未完成的请求，怎么实现？另外面板关闭时也要中止。用 `AbortController` 吗？

---

## 第 3 轮（plan）

请规划数据看板的完整实现方案：

1. `dashboard.html` 的整体布局（侧边栏维度列表、顶部酒店筛选、主内容区含图表+异常表，滑入面板 overlay）
2. `dashboard.js` 的模块划分：API 请求层、ECharts 初始化和更新、异常表渲染、滑入面板 SSE 逻辑
3. ECharts option 的关键配置：双 Y 轴、渐变 areaStyle、中性线 markLine、tooltip 格式化
4. 异常表的样例评论弹窗：绝对定位，点击外部关闭，多个弹窗只显示一个
5. SSE 事件徽章的渲染方式（`updateStatusBadges`，逐步累积显示）

---

## 第 4 轮（执行）

实现 `renderChart(series)` 函数，用 ECharts：

- 双 Y 轴：左轴情感值（-1 到 1），右轴评论数
- 情感折线：`smooth: true`，`areaStyle` 用 `LinearGradient`（颜色来自 `ASPECT_COLORS[currentAspect]`，上方 40% 透明度，下方 5%）
- 评论数柱状图：浅灰色，`barMaxWidth: 20`，`borderRadius: [2,2,0,0]`
- 中性线：`markLine` 在 `yAxis=0` 处画一条虚线，label 显示"中性"
- tooltip：`axisPointer: {type:'cross'}`，formatter 显示月份 + 情感均值（保留3位小数）+ 评论数

图表实例要复用（`chartInstance`），用 `chartInstance.setOption(option, true)` 更新。

---

## 第 5 轮（执行）

实现 `analyzeAnomaly(index)` 和 `openPanel(query)`，以及面板内的 SSE 消费 `streamAnalysis(query)`：

- `analyzeAnomaly`：从 `anomaliesData[index]` 取 hotel_name、aspect、date、score_drop，构造模板化中文查询
- `openPanel`：给 `mainLayout` 加 `panel-open` 类，显示面板，调用 `streamAnalysis`
- `streamAnalysis`：用 `AbortController` 管理，将全局控制器存在 `window._abortController`；调用前先 abort 上一个；SSE 解析逻辑同主界面；事件累积后调 `updateStatusBadges`；收到 `final` 后调 `renderReport`
- 面板关闭时（`closePanel`）调用 `window._abortController.abort()`

---

## 第 6 轮（执行）

统计卡片和酒店筛选这两块：

`updateStats(series)`：取 `series` 最后一个时间点作为"最新"，与倒数第二个比较算环比变化（change > 0.01 显示绿色 up，< -0.01 显示红色 down）。4 张卡片显示：当月评论数、情感均值（±环比）、活跃异常数、数据月份数。

酒店搜索：input 事件用 `debounce(300ms)` 调 `loadHotels(searchText)`，请求 `GET /hotels?hotel_name=xxx`，结果渲染为 `<select>` 的 option 列表，第一项为"全部酒店"（value=""）。切换酒店时重新调 `loadDashboard()`。
