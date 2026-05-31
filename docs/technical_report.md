# 酒店 VOC 智能分析 Agent — 技术报告

> 算法方向 · 自写多 Agent 编排 + Agentic RAG + 蒸馏 + 三层评估
> 数据集：携程酒店评论 41.4 万条 / 694 家酒店

---

## 1. 系统概述

构建一个 B 端 VOC 分析 Agent：用户用自然语言提问（单酒店分析 / 跨酒店对比 / 趋势异常），
系统自主识别意图、规划任务、Agentic 检索取证、逐结论绑定证据生成报告，**信息不足时主动弃答**。

技术决策（ADR，已锁定）：
1. **MCP 协议**做工具/数据访问层（mock→生产零改动）
2. **自写 orchestrator**（Python 状态机 + asyncio），非框架
3. **混合 LLM**：API（DashScope deepseek-v4-flash）跑路由/规划/综合
4. **有状态 Calculator harness**（kernel + 沙箱 + 限次自修复）
5. **后训练**：ABSA tagger 蒸馏（交付）+ router 蒸馏（实验）

---

## 2. 三个主攻方向

### 2.1 方向(3)(4)：ABSA 细粒度情感蒸馏

- **教师打标**：deepseek-v4-flash 对评论标 8 维度情感（卫生/服务/位置/设施/餐饮/性价比/噪音/停车），
  `enable_thinking=False` 把输出从 37→16 token，全量 41 万条仅 ¥121。
- **双层过滤**：规则（维度合法 + JSON 格式）+ 教师一致性，去噪。
- **学生模型**：`hfl/chinese-roberta-wwm-ext` + 8×3 分类头，类别加权对抗"未提及"主导。
- **结果**：macro-F1 **0.92**（服务 neg-F1 0.88、噪音 0.90），3090 上 2 epoch。
- **落地**：全语料推理入库 `absa_labels`（147 万标注），供看板时序、异常检测、analyst 结构化输入复用。

### 2.2 方向(18)(10)(15)(8)：Agentic RAG

把"检索一次"升级为**自适应检索环**（PDF 方向18）：
```
retrieve(关键词) → 自评(数量 + ABSA维度覆盖 + 该有负面却没捞到?)
  → 不满意 → 升级策略: 放宽过滤 / LLM生成结构化filter(方向10) / 向量召回(方向8)
  → 合并去重 → MMR多样性重排(方向15) → 限3轮(权衡延迟)
```
- 检索自评复用 ABSA 信号：检查关注维度在召回评论中的覆盖度。
- **关键发现（详见 §3）**：向量召回是双刃剑，需门控。

### 2.3 方向(17)：三层评估 + 弃答测试集

| 层 | 评什么 | 指标 | 结果 |
|----|--------|------|------|
| L1 路由 | 意图分类 | accuracy / per-class F1 | **100%** |
| L2 工具选择 | 派单对不对 | worker P/R/F1 / plan 合法率 | **F1 0.955 / 100%** |
| L3 端到端 | 报告质量+忠实度+弃答 | faithfulness / LLM-Judge / abstention | **忠实度 1.0 / 弃答正确 100% / 假自信 0%** |

复合分 = 加权组合，假自信硬惩罚，**可直接复用为 Agentic RL 的 reward function**。

顺带覆盖：方向(19) 多轮 memory（recall/抽取/compaction）。

---

## 3. 方法论亮点：评估驱动的优化（不盲目堆模型/训练）

本项目最有价值的部分，是**每一步优化都先试便宜方案、用评估数据定位真因、避免过度工程化**。
四个连续的"评估驱动决策"：

| # | 实验 | 结论 | 启示 |
|---|------|------|------|
| 1 | router base vs SFT | base(Qwen3-1.7B 裸跑)已 97.6% 匹配教师，SFT 零增益且更慢 | **知道何时不该蒸馏** |
| 2 | analyst 换 v4-pro | 仅 +0.33 judge，coverage 完全不动 | **数据定位真因：瓶颈在输入非模型** |
| 3 | ABSA 信号注入 analyst | +0.41 judge，coverage +30%，免费 | **架构修复 > 堆模型** |
| 4 | 向量召回 | 对单酒店稀疏查询有效，对聚合查询稀释好池子 → 加门控 | **测量→反例→机理→精修** |

**质量优化全程曲线**（模型始终是最便宜的 flash）：

| 阶段 | Coverage | Judge |
|------|----------|-------|
| 基线 | 0.42 | 2.38 |
| 换 v4-pro（弃，贵且无效） | 0.42 | 2.71 |
| + ABSA 注入 | 0.54 | 2.79 |
| + Agentic RAG（关键词/放宽/MMR） | 0.58 | 3.00 |
| + 向量未门控（**反而稀释**） | 0.50 | 2.50 |
| + 向量门控 | 0.71 | 3.71 |
| + 证据链修复（对比查询分解） | **0.80** | **3.83** |

### 3.1 关键 bug 修复记录

- **向量召回稀释聚合查询**：聚合 query（"哪些酒店X最严重"）是元问题，向量召回拉回无关评论污染关键词好池子（coverage 1.0→0）。修法：`ENOUGH_RECALL=15` 门控，池子已大就停止升级。
- **复杂路径证据链断裂**：对比查询的 analyst 只依赖 calculator（输出 dict 非评论列表）→ 拿不到证据 → 弃答。修法：analyst 从完整 run state 兜底收集所有 retriever 评论（coverage 0→0.75）。
- **Calculator trace 丢失**：dispatcher 未注入 `_state`，Calculator 的 LLM 调用 trace 进了临时 state（违反"trace 可 replay"铁律）。已修。
- **中文日期排序**：`SUBSTR(date,1,7)` 对个/双位月份排序错乱，改 regexp 提取为 `YYYY-MM`。

---

## 4. 工程要点

- **Tracing 训练就绪**：每次 LLM 调用记录 `ts/node/type/model/input/output/latency/tokens`，可 replay、可作 RL 数据。
- **分层 Prompt**：稳定段（system/schema）前缀逐字稳定命中 prefix cache，动态内容后置；统一 `build_messages()` 强制顺序。
- **沙箱安全**：Calculator 子进程执行 + 受限 builtins + RLIMIT + 超时 + 限次自修复（repair-rate 入评估）。
- **DashScope 适配**：`enable_thinking=False` 经 `thinking_extra_body()` 注入所有调用（2x 快、5x 省）；实测 DashScope 不自动 prefix caching。
- **DuckDB 批量写**：列式库 `executemany` 逐行插入极慢，改 pandas DataFrame 零拷贝摄入（147 万行 <1s）。

---

## 5. 标注数据生成与质量评估（课程要求说明）

- **ABSA 标注**：教师 deepseek-v4-flash，模板无关随机采样，`temperature=0`。质量评估：①规则过滤（8 维度合法、JSON 可解析）②评分-情感一致性抽检（低分评论 93% 负面、5 星 97% 正面）③去重（同维度冲突取负面优先）。最终 35 万条训练集，train/val/test 按评分分层 80/10/10。
- **Router 蒸馏数据**：模板生成 query（intent 由模板结构决定）+ 教师标注 + 双层过滤（模板↔教师一致），576/600 保留（96% 一致率）。

---

## 6. 局限与后续

- 评估集偏小（L3 仅 8 条），小 delta 受 analyst 随机性影响；可扩 golden set + 固定 temperature。
- Calculator harness 已实现但复杂 query 触发率低，repair-rate 尚未充分实测。
- Agentic RL（方向，stretch）：reward 已就绪，但前述实验表明当前架构下策略 RL 边际收益有限，rollout 成本高，未实施。
- 检索可进一步上 LTR 重排（方向14）、HyDE（方向11）。

---

## 附：复现实验命令

```bash
python -m voc_agent.eval.runner                              # 三层评估 + 复合分
python scripts/eval_router_ab.py --tiers base sft teacher    # router 三档对比(服务器)
EMBED_MODEL=models/bge-small-zh-v1.5 python scripts/demo.py --tour   # 端到端巡演
```
