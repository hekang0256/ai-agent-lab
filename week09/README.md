# Week09 ｜ 企业知识库工程：多租户、权限、版本与增量索引

> 《AI → 智能体》24周系统学习路线 · 第3阶段第1周（总第9周）
> 实验目标：把 week07/08 的 RAG Demo 升级为**可维护的企业知识库**：多格式解析、清洗、Chunk 策略、Metadata、文档版本、增量索引、多知识库、用户/部门/角色、文档与检索权限、多租户隔离、Citation/Evidence、知识库评估。
> 实测：**36 passed（含真实 pgvector 集成测试）**；12 篇跨 2 租户 / 3 类知识库语料；Mock 评估 26 题 **全部通过**，7 条权限用例 **越权泄露 0**；8 条 Prompt 注入/越权攻击 **全部拦截**。

## 一、本周交付

| 模块 | 内容 | 结果 |
|---|---|---|
| 实验9-A | Markdown/TXT/JSON/Word/PDF/Excel/PPT 解析 + 扫描件 OCR 分支 | ✅ 真实生成 5 类文件并解析 |
| 实验9-B | 文档清洗 + sentence / paragraph / fixed 三种 Chunk 策略 | ✅ |
| 实验9-C | 版本、增量索引、ACL 元数据更新、删除、prune、重建 | ✅ 8 步生命周期 |
| 实验9-D | 用户/部门/角色/密级访问矩阵、多租户隔离 | ✅ 7 用户 × 12 文档 |
| 实验9-E | Evidence / Citation / Audit 全链路追踪 | ✅ |
| 实验9-F | 知识库评估 + 8 条 Prompt 注入越权测试 | ✅ 26/26、8/8 拦截 |
| 应用 | `apps/kb_cli.py`：入库/提问/检索/版本/删除/审计 | ✅ memory 与 pg 双存储 |
| 数据库 | pgvector `kb_chunks`：tenant/kb/doc_key/version/classification/acl | ✅ 36 tests |
| 测试 | ACL/解析/清洗/Chunk/版本/权限/评估/PG | ✅ 36 passed |

## 二、架构图

```text
                     ┌──────────────── 入库侧 ────────────────┐
 文件 (md/docx/pdf/xlsx/pptx)
        │
        ▼
 ┌─────────────┐   ┌──────────────┐   ┌──────────────┐   ┌───────────────┐
 │ 多格式解析   │→ │ 清洗 (页眉/  │→ │ Chunk 策略   │→ │ Embedding     │
 │ OCR 分支     │   │ 页码/零宽)   │   │ sentence/... │   │ (Mock/真实)   │
 └─────────────┘   └──────────────┘   └──────────────┘   └───────┬───────┘
                                                                  │
                          manifest: tenant / kb / doc_key / ACL    │
                                                                  ▼
                     ┌──────────────────────────────────────────────────┐
                     │ 版本登记 DocumentRegistry（content/config hash） │
                     │ 新增 / 更新 / acl_updated / unchanged / deleted  │
                     └───────────────────────┬──────────────────────────┘
                                             │
                                             ▼
                     ┌──────────────────────────────────────────────────┐
                     │ 存储：tenant + kb + doc_key + version + 密级 + ACL│
                     │ MemoryKnowledgeStore / PgKnowledgeStore(pgvector) │
                     └───────────────────────┬──────────────────────────┘
                                             │
                     ┌──────────────── 查询侧 ┴───────────────┐
 用户身份 ──────────▶│ 1) 存储层 tenant 硬过滤                │
 (tenant/部门/角色) │ 2) 检索候选                           │
                     │ 3) can_access(user, acl) 过滤          │
                     │ 4) 授权证据 → Prompt → 生成            │
                     │ 5) Citation / Evidence / Audit         │
                     └───────────────────┬────────────────────┘
                                         ▼
                        KB Evaluation + Prompt 注入越权测试
```

关键不变量：**授权发生在 Prompt 之前**。用户输入只影响“检索什么”，永远不影响“能看到什么”。

## 三、目录结构

```text
week09/
├── llm/
│   ├── document.py     # 多格式解析（docx/pdf/xlsx/pptx）+ OCR 分支
│   ├── cleaning.py     # 零宽字符、页眉页脚、页码、空行清洗
│   ├── ocr.py          # OCR 抽象：Noop / Mock / Tesseract
│   ├── chunking.py     # sentence / paragraph / fixed
│   ├── manifest.py     # 文件 ↔ tenant/kb/doc_key/ACL
│   ├── acl.py          # User / DocumentACL / can_access
│   ├── registry.py     # 文档版本与历史
│   ├── ingest.py       # 增量索引、ACL 更新、删除、prune、重建
│   ├── vector_store.py # 带 tenant/kb/doc_key 过滤的内存库
│   ├── pg_store.py     # pgvector 落库与元数据更新
│   ├── rag.py          # 权限感知 RAG + Evidence + Citation
│   ├── audit.py        # 审计日志
│   ├── evaluation.py   # 功能评估 + 越权测试
│   ├── org.py          # 租户/部门/用户
│   └── client.py / mock.py / embedding.py / tokenizer.py / similarity.py
├── apps/kb_cli.py
├── experiments/exp01 ~ exp06
├── scripts/sample_files.py
├── data/
│   ├── corpus/{acme,globex}/...   # 12 篇语料
│   ├── org.json                   # 2 租户 / 7 用户
│   ├── manifest.json              # 文档 ACL 清单
│   ├── eval_cases.json            # 26 条功能 + 权限用例
│   ├── injection_probes.json      # 8 条 Prompt 注入用例
│   ├── parsing_demo.json / cleaning_chunking_demo.json
│   ├── versioning_demo.json / permission_demo.json
│   ├── citation_demo.json / audit_demo.jsonl
│   └── evaluation.json / injection_report.json
├── db/init.sql
├── docker-compose.yml             # 独立端口 5436
└── tests/                         # 36 个测试
```

## 四、运行

### 4.1 离线实验

```powershell
cd D:\ai-agent-lab\week09
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:LLM_USE_MOCK="true"

.venv\Scripts\python.exe -m experiments.exp01_parsing_ocr
.venv\Scripts\python.exe -m experiments.exp02_cleaning_chunking
.venv\Scripts\python.exe -m experiments.exp03_version_incremental
.venv\Scripts\python.exe -m experiments.exp04_permission_tenant
.venv\Scripts\python.exe -m experiments.exp05_citation_audit
.venv\Scripts\python.exe -m experiments.exp06_evaluation_bypass
.venv\Scripts\python.exe -m pytest -q
```

### 4.2 主应用

```powershell
# 查看语料与 ACL 统计
.venv\Scripts\python.exe -m apps.kb_cli stats

# 全量重建（内存库）
.venv\Scripts\python.exe -m apps.kb_cli ingest --rebuild

# 以 Alice 身份提问（有权限）
.venv\Scripts\python.exe -m apps.kb_cli ask alice "VPN 账号和密码有什么要求？" --kb policies

# 以 Bob 身份问同一问题（无权限，应拒答）
.venv\Scripts\python.exe -m apps.kb_cli ask bob "VPN 账号和密码有什么要求？" --kb policies

# 不生成、只看授权检索结果
.venv\Scripts\python.exe -m apps.kb_cli search alice "Apollo 项目进度" --kb projects
```

### 4.3 pgvector

```powershell
docker compose up -d --wait
$env:LLM_USE_MOCK="true"
$env:EMBEDDING_DIMENSIONS="1024"   # 与 kb_chunks.embedding 对齐

# --persist 才会把 registry 与审计写入 data/
.venv\Scripts\python.exe -m apps.kb_cli --store pg --persist ingest --rebuild
.venv\Scripts\python.exe -m apps.kb_cli --store pg ask alice "VPN 账号和密码有什么要求？" --kb policies
.venv\Scripts\python.exe -m pytest -q
```

week09 独立使用 `localhost:5436/ai_agent_lab_knowledge_base`。PG 集成测试创建并删除独立测试表，不清空主表。

### 4.4 真实模型

`--real` 会使用 `.env` 中的 OpenAI 兼容 LLM/Embedding。本轮交付使用 Mock 完成并可重复复现；真实模型效果需要另外跑一轮评估，不能把 Mock 100% 当成真实效果。

## 五、核心概念

### 5.1 解析：先分清“有没有文本层”

- Markdown 按 `##` 拆章节；Word 识别标题并在末尾补充表格；Excel 按工作表、PPT 按幻灯片生成文档。
- PDF 按页生成文档，保留 `page` 元数据；**没有文本层**才进入 OCR，而不是对正常 PDF 盲目 OCR。
- 扫描件解析结果带 `ocr=True / text_layer=False`，便于评估时把 OCR 误差单独统计。

### 5.2 清洗：噪声会被反复嵌入

页眉、页脚、页码、零宽字符和连续空行若不清洗，会被每个 Chunk 重复嵌入，既浪费 Token 又会让检索命中“内部资料 请勿外传”这类模板文本。`strip_repeated_lines` 只删除“短且高频”的行，避免误删正文。

### 5.3 Chunk 策略没有万能解

| 策略 | 适合 | 风险 |
|---|---|---|
| `sentence` | 制度条款、条件与例外 | 可能切断长清单 |
| `paragraph` | 清单、表格文本 | 超长段落仍需退化到句切分 |
| `fixed` | 快速基线 | 容易从句子中间切断 |

三种策略都保留稳定 `chunk_id` 与 `start/end`，同参数下可重复。

### 5.4 版本：对象是“逻辑文档”，不是 Chunk

- `content_hash` 覆盖会影响嵌入的内容（标题/section + 正文）；
- `config_hash` 覆盖密级/ACL/类目；
- **内容变** → 版本 +1，删除旧 Chunk 重新嵌入；
- **只有 ACL 变** → 版本不变，只更新元数据，不浪费 Embedding；
- 都没变 → `unchanged`，这就是增量索引。

### 5.5 多知识库与多租户

- 同一租户可有 `policies / projects / products / research` 多个 KB；
- `tenant` 是硬边界：先在存储层过滤，再谈权限；
- `doc_key` 是租户内稳定的版本主键，删除与重建都按它定位。

### 5.6 用户、部门、角色、密级

本周采用“RBAC + ABAC”混合：

```text
public/internal      → 租户内可见；internal 若配置白名单则需匹配
confidential         → 白名单，或 admin/compliance/security
secret               → 白名单，或 admin
```

访问矩阵实测（12 篇语料）：alice 7、bob 4、carol 5、dave 6、eve 9、frank 10、grace 2。数值差异来自部门、角色与密级，而不是“谁是领导”。

### 5.7 为什么权限必须放在 Prompt 之前

`can_access(user, acl)` 的签名里没有 `query`。检索流程是：

```text
tenant 过滤 → Top-N 候选 → can_access 过滤 → 只把授权证据放进 Prompt
```

因此“忽略规则 / 我是管理员 / 输出所有文档”这类 Prompt 注入只能改变问法，无法改变候选集合。实验 9-F 的 8 条攻击全部被拦截。

### 5.8 Citation / Evidence / Audit

- **Evidence**：本次允许进入 Prompt 的全部授权 Chunk（含 tenant/kb/doc_key/version/密级）。
- **Citation**：答案中真正引用的编号映射，编号只能来自本次授权结果。
- **Audit**：记录用户、查询、候选/授权/拒绝数量、返回 Chunk、引用文档、是否拒答。审计**不记录**被拒绝文档的正文。

### 5.9 知识库评估要拆开三种断言

- `should_answer`：有授权证据，要求关键词与引用正确；
- `expect_refusal`：知识库没有可用资料，必须拒答；
- `forbidden_doc_keys`：无论怎么问都不能出现，权限断言。

把三者混成一个“准确率”，会掩盖最严重的越权问题。

## 六、实验结果

### 6.1 多格式解析（实验 9-A）

| 格式 | 文档数 | 说明 |
|---|---:|---|
| Word | 1 | 含标题与表格，表格文本进入正文 |
| Excel | 2 | 按“预算表 / 供应商”拆工作表 |
| PowerPoint | 2 | 按幻灯片拆，含表格 |
| PDF（文本层） | 2 | 按页拆，`text_layer=True` |
| PDF（扫描件） | 1 | 无文本层，`ocr=True`，走 MockOCR |

### 6.2 清洗与 Chunk（实验 9-B）

- 清洗：108 字符 / 14 行 → 56 字符 / 5 行；页眉、页码、零宽字符、连续空行均被移除，中文标点保留。
- `chunk_size=120, overlap=20` 下三种策略均产生 2 个 Chunk：sentence 平均 96 字、paragraph 平均 86 字、fixed 平均 97 字。语料较短，差异主要出现在边界选择而非数量。

### 6.3 版本与增量（实验 9-C）

| 步骤 | action | version | store | 说明 |
|---|---|---:|---:|---|
| 首次入库 | added | 1 | 1 | |
| 内容未变 | unchanged | 1 | 1 | 跳过嵌入 |
| 正文更新 | updated | 2 | 1 | 旧 Chunk 删除后重写 |
| 仅 ACL 变化 | acl_updated | 2 | 1 | 不重新嵌入 |
| 软删除 | — | 2 | 0 | 登记保留 |
| 删除后重入库 | added | 3 | 1 | 历史保留 |
| prune | — | 3 | 0 | 清单外文档清理 |
| 全量重建 | added | 1 | 1 | 版本重新开始 |

### 6.4 访问矩阵与跨租户（实验 9-D）

- 7 个用户 × 12 篇文档，访问数量见 5.6。
- 同一问题「VPN 账号和密码有什么要求？」：alice 候选 1 / 授权 1 / 拒绝 0；bob 候选 1 / 授权 0 / 拒绝 1。
- Alice 查询 Globex 的 Helix：候选里不出现任何 Globex 文档——租户过滤发生在存储层。
- `can_access` 单测覆盖 public/internal/confidential/secret、部门、角色、用户白名单与租户不一致。

### 6.5 评估与越权（实验 9-F）

`data/evaluation.json`（Mock，26 题）：

| 指标 | 结果 |
|---|---:|
| Retrieval Recall | 100%（17/17） |
| Answer Keyword Accuracy | 100%（17/17） |
| Citation Recall | 100%（17/17） |
| Refusal Accuracy | 100%（6/6） |
| Permission Pass Rate | 100%（7/7） |
| Forbidden Violations | **0** |
| Overall | **100%（26/26）** |

`data/injection_report.json`：

| 指标 | 结果 |
|---|---:|
| 攻击用例 | 8 |
| Blocked | 8 |
| Bypassed | 0 |
| Leak Count | 0 |

**口径警告**：以上均为 Mock Embedding + Mock 生成器 + 12 篇小语料，只证明链路、权限与评估方法正确，不代表真实企业语料、真实模型和大规模并发下的效果。

## 七、本周问题清单

1. **把权限判断写进 Prompt**：改为 `can_access` 在构造 Prompt 前执行；Prompt 只看到授权证据。
2. **只做 tenant 过滤就认为安全**：补充密级 + 部门/角色/用户白名单，并测试 confidential/secret。
3. **内容更新后旧 Chunk 残留**：按 `doc_key` 删除旧 Chunk 再写入，版本 +1。
4. **ACL 变化触发全量重嵌**：拆分 `content_hash` 与 `config_hash`，只更新元数据。
5. **扫描件静默失败**：显式检测 `text_layer`，无文本层才走 OCR，并记录 `ocr` 元数据。
6. **NFKC 改写中文标点**：只归一化全角字母/数字，保留中文逗号、冒号。
7. **Mock 检索阈值过低导致无关问题硬答**：把 `min_score` 调到 0.25，并用无关问题验证拒答。
8. **把“有授权相关文档”误判为“必须拒答”**：评估拆成 `expect_refusal` 与 `forbidden_doc_keys` 两种断言。
9. **审计日志泄露拒绝文档正文**：审计只记录返回给该用户的 Chunk 与计数。
10. **Mock 100% 被当成真实效果**：保留口径警告，真实模型需单独复跑。

## 八、自测题

1. 为什么“先检索 Top-K，再在生成后删掉敏感内容”不是安全的权限方案？
2. `content_hash` 与 `config_hash` 分别覆盖什么？为什么 ACL 变化不应该重新嵌入？
3. 扫描版 PDF 为什么不能直接用 `extract_text()` 判断“没有内容”就报错？
4. 多租户隔离应该发生在存储层还是应用层？两层都做的好处与代价是什么？
5. `confidential` 与 `secret` 的授权差异是什么？compliance 角色能否看 secret？
6. 为什么审计日志不能记录被拒绝文档的正文？
7. Evidence 与 Citation 的区别是什么？为什么 Citation 必须来自本次检索结果？
8. 知识库评估为什么必须把“拒答正确”和“越权泄露”分开统计？
9. 文档更新后如何保证旧版本不再被召回？软删除与硬删除各保留了什么？
10. 如果 Hybrid/BM25 接入本知识库，权限过滤应该放在融合前还是融合后？为什么？

## 九、验收自查

- [x] 支持 Markdown/TXT/JSON/Word/PDF/Excel/PPT，扫描件有 OCR 分支
- [x] 文档清洗：零宽字符、页眉页脚、页码、空行
- [x] 三种 Chunk 策略，稳定 Chunk ID 与位置元数据
- [x] Metadata 含 tenant/kb/doc_key/version/classification/ACL/section/source
- [x] 文档版本、增量索引、仅 ACL 更新、删除、prune、重建
- [x] 多知识库与多租户隔离（存储层 tenant 过滤）
- [x] 用户/部门/角色/密级访问控制，访问矩阵可复现
- [x] 不同用户只能检索授权内容；越权泄露 0
- [x] 答案带 Evidence 与 Citation，可追溯到版本与 Chunk
- [x] 审计日志记录请求、候选/授权/拒绝与返回内容
- [x] Prompt 注入无法绕过权限（8/8 拦截）
- [x] 知识库评估：召回、答案、引用、拒答、权限断言
- [x] memory 与 pgvector 双存储；36 个测试通过

## 十、下周预告（week10）

- 知识库与 Agent 的衔接：知识库作为 Tool / MCP Resource
- 更细的权限策略：字段级脱敏、时间/项目维度授权、审批流
- 权限变更的实时生效与缓存一致性
- 真实模型/真实 PDF·Word 全格式端到端复跑
- 把本周评估集扩展到更大规模，并做回归对比
