# Week08 ｜ Advanced RAG：混合检索、重排与消融评估

> 《AI → 智能体》24周系统学习路线 · 第2阶段第4周（总第8周）
> 实验目标：在 week07 的完整 RAG 上逐项加入 **BM25、Hybrid Search、Rerank、Query Rewrite、Multi Query、Parent-Child Retrieval**，用同一问题集验证收益与负收益。
> 实测：**33 passed（含真实 pgvector 集成测试）**；Mock 消融为 baseline 94%、BM25 94%、Hybrid 98%、Hybrid+Rerank 100%；真实 Kimi + 百炼 + pgvector 的 Hybrid+Rerank 单次评估为 **50/50**，Citation Precision 94.05%，并完成定向人工复核。

## 一、本周交付

| 实验 | 内容 | 结果 |
|---|---|---|
| 实验8-A | jieba 中文分词、BM25 参数与词法检索 | ✅ |
| 实验8-B | Vector / BM25 / Hybrid+RRF 对照 | ✅ |
| 实验8-C | 扩大候选后 Rerank，记录名次变化 | ✅ |
| 实验8-D | Query Rewrite、Multi Query、保留原始问法 | ✅ |
| 实验8-E | Child 精准召回、Parent 去重补上下文 | ✅ 3 文档 → 10 Parent → 41 Child |
| 实验8-F | 50 题四策略消融、数字归一化、引用双口径 | ✅ |
| **应用** | `advanced_policy_qa.py`，五种检索模式、检索轨迹、可选真实 LLM 增强 | ✅ |
| 数据库 | pgvector + JSONB 保存 Parent 元数据；重启后恢复 BM25 | ✅ 14 Chunk |
| 测试 | BM25/RRF/Rerank/Multi Query/Parent-Child/评估/PG | ✅ 33 passed |

## 二、架构图

```text
                         原始 Query
                            │
              ┌─────────────┴──────────────┐
              │ Query Rewrite（可选）      │
              │ Multi Query（可选，最多3路）│
              └─────────────┬──────────────┘
                            │
          ┌─────────────────┴─────────────────┐
          │                                   │
┌─────────▼─────────┐              ┌──────────▼─────────┐
│ Vector Candidates │              │ BM25 Candidates    │
│ cosine + Top-N    │              │ jieba + k1/b       │
└─────────┬─────────┘              │ + query coverage   │
          │                        └──────────┬─────────┘
          └─────────────────┬─────────────────┘
                            ▼
              Reciprocal Rank Fusion（RRF）
              Σ 1/(60 + rank)，保留来源轨迹
                            │
                ┌───────────┴────────────┐
                ▼                        ▼
        Rerank（可选）             Parent-Child 模式
        候选 N → 最终 K            Child 命中 → Parent 去重
                │                        │
                └───────────┬────────────┘
                            ▼
                week07 Generation + Citation
                            │
                            ▼
            Retrieval Recall / Answer / Citation / Refusal
                            │
                   同题集消融与失败分析
```

## 三、目录结构

```text
week08/
├── llm/
│   ├── retrieval.py       # BM25、查询覆盖率、HybridSearch、RRF
│   ├── rerank.py          # 离线 HeuristicReranker + 真实 LLMReranker
│   ├── query.py           # 规则/LLM Query Rewrite 与 Multi Query
│   ├── parent_child.py    # 父子索引与 Parent 去重
│   ├── advanced_rag.py    # 五种模式统一服务与检索轨迹
│   ├── normalization.py   # 中文/阿拉伯数字、Markdown 归一化
│   ├── evaluation.py      # 消融、引用召回/精确率/旧口径、checkpoint
│   └── rag.py             # week07 的生成、拒答与引用闭环
├── apps/advanced_policy_qa.py
├── experiments/exp01~exp06
├── scripts/real_evaluate.py
├── data/
│   ├── docs/policies.md          # 50 题对应的 14 份制度
│   ├── docs/long_policy.md       # Parent-Child 长文档
│   ├── bm25_demo.json
│   ├── hybrid_comparison.json
│   ├── rerank_comparison.json
│   ├── multi_query_demo.json
│   ├── parent_child_demo.json
│   ├── evaluation_comparison.json
│   ├── evaluation_real.json      # 真实 Kimi + 百炼 + pgvector 50 题
│   ├── evaluation_real_manual_review.md # 定向人工复核
│   └── bm25_coverage_ablation.json # 覆盖率门槛前后的负面/正面结果
├── db/init.sql                 # vector(1024) + JSONB metadata
├── docker-compose.yml          # 独立端口 5435
└── tests/                      # 33 个测试
```

## 四、运行

### 4.1 离线实验

```powershell
cd D:\ai-agent-lab\week08
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:LLM_USE_MOCK="true"

.venv\Scripts\python.exe -m experiments.exp01_bm25_basics
.venv\Scripts\python.exe -m experiments.exp02_hybrid_rrf
.venv\Scripts\python.exe -m experiments.exp03_rerank
.venv\Scripts\python.exe -m experiments.exp04_query_multi
.venv\Scripts\python.exe -m experiments.exp05_parent_child
.venv\Scripts\python.exe -m experiments.exp06_evaluation
.venv\Scripts\python.exe -m pytest -q
```

### 4.2 主应用

```powershell
# Hybrid + 词项覆盖 Rerank
.venv\Scripts\python.exe -m apps.advanced_policy_qa "远程访问内网必须使用什么？" --mode hybrid --rerank

# Multi Query + Rewrite
.venv\Scripts\python.exe -m apps.advanced_policy_qa "密码多久得换？" --mode multi_query --rewrite

# Parent-Child 长文档
.venv\Scripts\python.exe -m apps.advanced_policy_qa "连续三天以上年假谁审批？" --mode parent_child --docs data/docs/long_policy.md --rebuild
```

### 4.3 pgvector

```powershell
docker compose up -d --wait
$env:LLM_USE_MOCK="true"
$env:EMBEDDING_DIMENSIONS="1024"  # Mock 与本周表结构对齐
.venv\Scripts\python.exe -m apps.advanced_policy_qa --store pg --mode hybrid --rerank --rebuild
.venv\Scripts\python.exe -m apps.advanced_policy_qa "会议纪要如何保存？" --store pg --mode bm25
.venv\Scripts\python.exe -m pytest -q
```

week01/06/07 的数据库继续使用原端口；week08 独立使用 `localhost:5435/ai_agent_lab_advanced_rag`。PG 集成测试使用并删除独立测试表，不清空主表。

### 4.4 真实模型（已完成一轮）

本次复用 week07 的 Kimi/百炼配置，仅把数据库改为 week08 的 5435；`.env` 不提交 Git。

```powershell
# 检查真实连接与实际维度
.venv\Scripts\python.exe -m scripts.smoke_real_models

# 切换 Embedding 模型后必须 --rebuild；checkpoint 支持中断续跑
.venv\Scripts\python.exe -m scripts.real_evaluate --mode hybrid --rerank --rebuild --output data/evaluation_real.json --resume
```

- 实际组合：`kimi-for-coding` + `text-embedding-v4` 1024 维 + pgvector。
- `--llm-enhance` 会让 Query Rewrite 和 Rerank 也调用真实 LLM；本轮**未开启**，因此 Rerank 与离线实验使用同一词项覆盖算法。
- 本轮真实 50 题已执行并保存结果；temperature=1 的单次结果不代表重复运行必然相同。
- `HeuristicReranker` 是词项覆盖教学实现，不是跨编码器；`LLMReranker` 是逐候选相关度打分，也不等同于专用 Cross-Encoder。

## 五、核心概念

### 5.1 BM25：词法精确匹配的强项与边界

本周实现：k1=1.5、b=0.75，IDF 使用 `log(1 + (N-df+0.5)/(df+0.5))`。

- 适合：制度编号、专有名词、VPN、数字、明确术语。
- 弱点：同义改写、语义泛化，以及“公司”这类泛词造成的假命中。
- **BM25 正分不等于问题被回答**。因此除分数外，还计算：

```text
query_coverage = 命中的去重查询词数 / 全部去重查询词数
```

默认要求 coverage ≥ 0.5，避免只命中一个泛词就把无关问题送进生成器。

### 5.2 为什么不能直接相加 cosine 与 BM25 原始分

cosine 常在 -1~1，BM25 随语料、长度和 IDF 变化。直接加权会让一种分数淹没另一种。RRF 只使用名次：

```text
score(d) = Σ 1 / (60 + rank_i(d))
```

实测「密码多少天更换一次」：vector 为 P09 > P08，BM25 为 P08 第一，RRF 融合后 P08 第一；来源轨迹为 `vector#2 + bm25#1`。

### 5.3 Rerank：先扩大候选，再缩小上下文

正确顺序是 `candidate_k` 召回 → Rerank → 最终 `top_k`，不是先截断到 3 条再指望重排找回漏掉的文档。

「远程访问内网必须使用什么」：重排前 P06 远程办公在前，词项覆盖重排后 P09 VPN 升为 Top-1。

### 5.4 Multi Query 与 Query Rewrite 不是免费收益

- 必须保留原始 Query，改写只能增加一路候选，不能替换用户原意。
- 多路结果用 RRF 融合，不能把各 query 的 Top-1 全塞给模型。
- 本周实测「密码多久得换」某路改写会让 P09 暂时靠前，说明扩展也可能引入歧义；需要 Rerank 和评估，而不是默认 Multi Query 更好。

### 5.5 Parent-Child：精准度与完整性的折中

- Child 小：向量和词法匹配更精准。
- Parent 大：保留审批条件、例外、数字上下文。
- 同一 Parent 被多个 Child 命中时只返回一次，并记录 `matched_child_ids`。

长文档实测：3 份文档形成 10 个 Parent、41 个 Child；Parent 文本随 JSONB 元数据持久化，重启后仍可组装。

### 5.6 引用评估要拆指标

- `citation_recall`：目标文档是否至少被引用一次。
- `citation_precision`：引用中目标文档所占比例。
- `citation_strict`：week07 旧口径，引用集合必须完全属于目标集合。

这能区分“漏引目标证据”和“额外引用其它证据”，但仍不是逐句 entailment；是否真正支持每个陈述，仍需人工抽样或独立 Judge。

## 六、50 题消融结果

### 6.1 四策略离线对照

结果文件：`data/evaluation_comparison.json`。四种策略使用相同语料、Mock 生成器、Top-3 和拒答规则。

| 策略 | Retrieval Recall | Answer Keyword | Citation Recall | Refusal | Overall |
|---|---:|---:|---:|---:|---:|
| baseline vector | 95.24% | 92.86% | 92.86% | 100% | **94%** |
| BM25 + coverage | 92.86% | 92.86% | 92.86% | 100% | **94%** |
| Hybrid + RRF | **100%** | 97.62% | 97.62% | 100% | **98%** |
| Hybrid + Rerank | **100%** | **100%** | **100%** | **100%** | **100%** |

- baseline 失败：Q06、Q22、Q25。
- BM25 失败：Q03、Q07、Q27，说明词法检索也会漏掉措辞变化。
- Hybrid 只剩 Q25；加入 Rerank 后，本套 Mock 问题全部通过。
- **Mock 100% 只说明这套小语料和规则生成器下通过，不代表真实企业语料已解决。**真实模型结果单独报告，不与 Mock 混用。

### 6.2 覆盖率门槛：必须保留的负面实验

`data/bm25_coverage_ablation.json` 保存了第一次实验的负面结果：

| 配置 | BM25 Overall | Hybrid Overall | 无关问题拒答率 |
|---|---:|---:|---:|
| 无覆盖率门槛 | 90% | 88% | **37.5%** |
| coverage ≥ 0.5 | 94% | 98% | **100%** |

最初 BM25/Hybrid 虽让可答题召回达到 100%，却因“公司”等泛词把 8 个无关问题中的 5 个送去硬答。这个案例说明：**召回提升可能以拒答和幻觉风险上升为代价，必须同时看 Overall 和 Refusal。**

### 6.3 真实模型复跑

`data/evaluation_real.json` 保存了真实 Kimi + 百炼 + pgvector 的 50 条原始结果；`data/evaluation_real_manual_review.md` 保存定向人工复核。

| 指标 | 真实 Hybrid + Rerank |
|---|---:|
| Retrieval Recall | **100%（42/42）** |
| Answer Keyword Accuracy | **100%（42/42）** |
| Citation Recall | **100%（42/42）** |
| Citation Precision | **94.05%** |
| week07 旧 Citation Strict | **88.10%** |
| Refusal Accuracy | **100%（8/8）** |
| Overall（本周召回口径） | **100%（50/50）** |

定向复核确认：

- Q22 正确回答“九十天”；Q25 正确回答“公司 VPN”。
- 上周真实失败的 Q39 本次正确回答“纪要并归档保存”，且没有编造保存系统或期限。
- Q47 虽误召回 P08，生成层仍正确拒答，说明 Trace 能区分检索误召回与最终行为。
- Q01 等仍有合法的额外引用，因此 Precision/Strict 不为 100%。

**口径警告**：week07 Overall 使用旧 Citation Strict；本周 Overall 使用 Citation Recall 并拆分 Precision。两周 Overall 不能直接宣称净提升。此次真实结果也是 temperature=1 下的单次运行，仍需多次回归验证稳定性。

## 七、本周问题清单

1. **不同原始分直接相加**：改为 RRF 按名次融合，并保留每路来源。
2. **BM25 泛词假命中**：增加查询词覆盖率门槛，同时记录 BM25 单用召回下降。
3. **先截断再 Rerank**：改为 candidate_k 扩大候选后再取最终 top_k。
4. **Multi Query 重复改写**：保留原始 Query，改写只作为候选，避免扩展两遍。
5. **Parent 重复占用上下文**：按 parent_id 去重，并保存 matched_child_ids。
6. **应用重启 BM25 消失**：从 pgvector JSONB 记录调用 `load_retrieval_state()` 恢复。
7. **数字与 Markdown 误判**：评估前归一化“90天/九十天”、`5个工作日/五个工作日` 和 Markdown。
8. **引用集合过严**：同时报告 citation recall、precision 和 week07 strict，不偷换指标含义。
9. **测试污染主索引**：PG 测试使用独立表并在 teardown 删除。
10. **把调参后结果当成全部真相**：保留覆盖率门槛前的负面结果和 Multi Query 反例。

## 八、自测题

1. BM25 的 k1、b 分别控制什么？为什么中文分词会影响结果？
2. 为什么查询覆盖率与 BM25 分数都需要，而不能只设一个很大的分数阈值？
3. 为什么不能直接相加 cosine 与 BM25 原始分？RRF 的 60 起什么作用？
4. Rerank 前为什么必须扩大 candidate_k？它增加了什么成本？
5. Multi Query 为什么可能降低 Top-1 质量？怎样避免改变用户原意？
6. Parent-Child 相比单纯缩小 Chunk 解决了什么，又引入了什么冗余？
7. Citation Recall、Precision、Strict 分别能发现什么问题？为什么仍不等于逐句支持？
8. 为什么必须同时报告 Retrieval Recall、Refusal 和 Overall？
9. 如果 Hybrid 的 Recall 提升而 Overall 下降，你会优先检查哪三类问题？
10. 为什么 Mock 100% 不能推出真实模型 100%？真实验收应怎样设计？

## 九、验收自查

- [x] 能手写并测试 BM25，不把零命中文档返回
- [x] 能实现 Vector + BM25 + RRF，并保留来源轨迹
- [x] 能在扩大候选后 Rerank，并记录名次变化
- [x] 能实现规则/LLM Query Rewrite 与 Multi Query
- [x] 能实现 Parent-Child 索引、Parent 去重与元数据持久化
- [x] 能运行 50 题四策略消融并展示正收益和负收益
- [x] 能区分数字归一化、引用召回、引用精确率与旧严格口径
- [x] pgvector 与 JSONB 集成、重启恢复 BM25、33 个测试全过
- [x] 真实 Kimi + 百炼 + pgvector 已完成 50 题复跑：Overall 50/50、Recall/Refusal 100%
- [x] 已完成定向人工复核；单独保留 Citation Precision 94.05%、Strict 88.10% 和单次运行限制

## 十、下周预告（week09～10）

- 企业知识库工程：上传、解析、索引、版本、删除与重建
- 文档/Chunk 权限与用户权限隔离
- Citation 与 Evidence 的完整追踪
- 防止用户通过 Prompt 绕过知识库权限
