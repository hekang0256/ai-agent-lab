# Week09 自查报告：企业知识库工程（第3阶段第1周）

> 自查时间：2026-12-08
> 范围：多格式解析/OCR、清洗、Chunk 策略、Metadata、版本、增量索引、多知识库、多租户、用户/部门/角色、文档与检索权限、Citation/Evidence、知识库评估
> 方式：真实生成 docx/xlsx/pptx/pdf 后解析；memory 与 pgvector 双存储；36 条 pytest 实跑；6 个实验产物；26 题功能/权限评估；8 条 Prompt 注入测试
> 结论：**第3阶段上半段（week09）核心内容完成，36 条测试通过（含真实 pgvector）；权限泄露 0，注入拦截 8/8。真实模型复跑与真实 OCR 仍是未完成项，已如实记录。**

## 一、测试与数据

| 测试文件 | 覆盖内容 | 结果 |
|---|---|---:|
| test_acl.py | 租户、public/internal/confidential/secret、部门/角色/用户白名单 | 9 passed |
| test_cleaning_parsing.py | 清洗、真实 docx/xlsx/pptx/pdf、扫描件 OCR、Chunk 策略 | 10 passed |
| test_versioning.py | 新增/未变/更新/仅ACL/删除/重入库/prune/重建 | 4 passed |
| test_rag_permission.py | 授权检索、拒答、密级、跨租户、注入、审计 | 6 passed |
| test_evaluation.py | 指标、越权检测、拒答断言 | 6 passed |
| test_pg_store.py | tenant 过滤、update_metadata、非法过滤/表名 | 3 passed |
| **合计** | | **36 passed** |

- Docker 未启动时：`33 passed, 3 skipped`（PG 测试自动跳过）。
- Docker 启动后：`36 passed`，测试使用 `kb_chunks_test` 独立表并在 teardown 删除，主表未受影响。
- 主表 `kb_chunks`：12 篇语料 / 12 Chunk / 1024 维（Mock Embedding 对齐表结构）。

## 二、实验产物

| 实验 | 产物 | 关键结果 |
|---|---|---|
| exp01 | `data/parsing_demo.json` + `data/generated/` | Word/Excel/PPT/PDF/扫描件均真实解析 |
| exp02 | `data/cleaning_chunking_demo.json` | 清洗 108→56 字符；三种 Chunk 策略对照 |
| exp03 | `data/versioning_demo.json` | added→unchanged→updated→acl_updated→deleted→added→prune→rebuild |
| exp04 | `data/permission_demo.json` | 7 用户访问矩阵；跨租户文档存储层不可见 |
| exp05 | `data/citation_demo.json` + `audit_demo.jsonl` | Evidence/Citation/Audit 可追溯 |
| exp06 | `data/evaluation.json` + `injection_report.json` | 26/26 通过，越权 0，注入拦截 8/8 |

## 三、对照路线图（第9~10周前半）

| 路线图要求 | 状态 | 证据 |
|---|---|---|
| PDF/Word/Excel/PPT 解析 | ✅ | exp01 真实文件；pytest test_cleaning_parsing |
| OCR 基本原理 | ⚠️ 部分 | 有 OCR 抽象、扫描件检测与 MockOCR 测试；未接真实 Tesseract |
| 文档清洗 | ✅ | cleaning.py + 单测 |
| Chunk 策略 | ✅ | sentence/paragraph/fixed + 单测 |
| Metadata | ✅ | tenant/kb/doc_key/version/classification/ACL/section/page/sheet/slide |
| 文档版本 | ✅ | registry + versioning_demo |
| 增量索引 | ✅ | content_hash/config_hash 分流 |
| 删除与重建索引 | ✅ | delete/prune/rebuild + 单测 |
| 多知识库 | ✅ | policies/projects/products/research |
| 用户、部门、角色 | ✅ | org.json + acl.py |
| 文档权限和检索权限 | ✅ | 检索后、Prompt 前过滤；7 条权限用例 |
| 多租户隔离 | ✅ | 存储层 tenant 过滤 + 跨租户测试 |
| Citation 和 Evidence | ✅ | citation_demo + audit |
| 知识库评估 | ✅ | evaluation.py + 26 题 |
| 测试“Prompt 绕过知识权限” | ✅ | 8 条注入全部拦截 |

## 四、未完成项与边界（如实记录）

1. **本轮全部为 Mock**：Mock Embedding + Mock 生成器。真实模型（DeepSeek/百炼）未在本周复跑，不能把 100% 当作真实企业效果。
2. **真实 OCR 未接入**：`OCR_PROVIDER=tesseract` 的代码路径存在，但本机未安装 Tesseract，实验使用 MockOCR。真实扫描件的中文识别率、版面顺序未验证。
3. **ACL 过滤在应用层**：租户/kb/doc_key 过滤进入存储层 SQL，但部门/角色/密级白名单在 Python `can_access` 中执行。大规模数据下应先做 SQL 预过滤再 Python 精过滤，否则候选集可能不足。
4. **语料规模小**：12 篇、2 租户，不能代表大规模企业知识库、并发、缓存与索引维护成本。
5. **版本并发未验证**：同一 doc_key 并发入库、registry 持久化与多实例一致性尚未测试。
6. **Chunk 策略评估有限**：只在短文档上比较数量与长度，没有用问题集比较不同策略的召回收益。
7. **审计为本地 JSONL**：没有接入集中式日志、脱敏策略与保留周期。

## 五、结论

- week09 已完成“从 RAG Demo 到企业知识库”的关键跨越：入库生命周期、多租户、ACL、证据、审计与评估都能跑通并被测试覆盖。
- **36 条测试通过，权限越权泄露 0，Prompt 注入拦截 8/8。**
- 可以进入 week10：把知识库接入 Agent/Tool/MCP，并补真实模型与真实 OCR 的端到端复跑。
