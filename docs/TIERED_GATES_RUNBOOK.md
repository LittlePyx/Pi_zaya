# Pi_zaya 分层门禁与证据漏斗诊断操作手册 (`Tiered Gates & Evidence Funnel`)

本文档定义了日常开发迭代与候选版本封版（Release Candidate）的双层门禁标准，以及当某张证据卡或引用未出现在最终回答时的 1 秒级归因命令。

---

## 1. 分层门禁策略（`tools/run_tiered_gates.py`）

为避免每次小改动都重跑耗时数分钟的全量前端浏览器矩阵，同时防止候选版本遗漏跨层契约回归，仓库门禁划分为两层：

### Tier 1：`pr-fast`（日常提交与快速回归，约 15–35 秒）

覆盖架构行数棘轮、Ruff 静态检查、黄金意图路由契约，以及检索作用域、回答核验、并发配置原子写、SQLite 治理、生成限流与证据漏斗等高信号单测：

```powershell
.\.venv\Scripts\python.exe tools/run_tiered_gates.py --tier tier1
```

仅预览命令清单（不实际执行）：

```powershell
.\.venv\Scripts\python.exe tools/run_tiered_gates.py --tier tier1 --dry-run
```

### Tier 2：`rc-full`（候选发布 / 封版全量门禁）

在 Tier 1 静态门禁基础上，完整运行后端 `tests/unit` + `tests/sanity`、前端 `eslint` + `tsc/vite build`，以及 Playwright `smoke`、`core`、`public-surface` 三套端到端回归套件：

```powershell
.\.venv\Scripts\python.exe tools/run_tiered_gates.py --tier tier2 --json-out artifacts/rc_gate_summary.json
```

> 若涉及引用渲染协议或回答合成策略变更，还应在真实模型密钥可用时补跑鲜活回放验收（参见 `tools/research_qa/run_pi_zaya_6q_acceptance.py` 与 `docs/CANDIDATE_ACCEPTANCE_RUNBOOK.md`）。

---

## 2. 一键证据漏斗归因工具（`tools/research_qa/diagnose_evidence_funnel.py`）

当发现某篇论文、某个章节或某行表格指标没有进入回答引用卡时，无需手工逐文件排查，直接运行 5 阶段漏斗诊断 CLI：

1. `corpus_chunks`：检查目标切块是否存在于 `db/chunks`，以及是否因 `docs.json` 状态或 `meta.evidence_ready=False` 被质量门禁隔离（`corpus_missing` / `quality_excluded`）。
2. `raw_retrieval` 检查目标切块是否被检索范围拦截（`scope_filtered`）。如果匹配项全是临时文件或转换产物（`temporary_source_filtered`），请核对 Markdown 文库目录并为转换完成的原文建索引。若只是排在候选条数之外（`retrieval_topk_miss`），可对照全库与当前范围内的 BM25 排名。
3. `scope_and_confidence_gate`：检查是否被 `_filter_hits_by_scope` 或 `_assess_retrieval_confidence` 判为低置信过滤（`low_confidence_filtered`）。
4. `answer_citation_usage`：传入回答文本（或加 `--run-agent`）时，检查目标切块对应的 `[n]` 编号是否被模型写入回答（`uncited_in_answer`）。
5. `claim_verification_retention`：检查 `verify_answer_citations` 是否认可引用该 `[n]` 的断言具备词面支撑（`verification_rejected` vs `none`）。

### 常用命令示例

仅诊断检索与置信门禁（阶段 1–3）：

```powershell
.\.venv\Scripts\python.exe tools/research_qa/diagnose_evidence_funnel.py `
  --db-dir db `
  --query "What sampling ratio achieves the highest PSNR?" `
  --expected-source "PaperA" `
  --expected-term "34.12"
```

连同回答引用与断言核验一起诊断（阶段 1–5）：

```powershell
.\.venv\Scripts\python.exe tools/research_qa/diagnose_evidence_funnel.py `
  --db-dir db `
  --query "Compare the reconstruction PSNR of PaperA" `
  --query-scope current_paper `
  --current-source-path "F:/papers/PaperA.en.md" `
  --expected-source "PaperA" `
  --answer-file artifacts/sample_answer.md `
  --fail-on-drop
```
