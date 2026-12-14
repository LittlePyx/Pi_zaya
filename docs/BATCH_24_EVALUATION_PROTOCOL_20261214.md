# 第二十四批验证方案 · 2026-12-14

比较起点为 `3f4fb664`。先登记样本、取题方法和指标，再修改产品代码。开发期间可以查看旧题集和压力测试结果。候选实现提交后再读取新题集的新旧得分。若根据新题集结果继续调参，另列为开发结果，不再称为留出验证。

## 已知回归样本

沿用[第二十三批的分库、混合库与指定来源](BATCH_23_EVIDENCE_REVIEW_20261214.md)。默认 6 条候选、至多 4 条展示摘录。每个范围的 43 题共 115 组。分别核对候选、连续引文和回答展示的来源、物理页、全部组内词项。前 10 名另测，记录新增与损失组号。标注不参与检索。优先保住原有命中，指定来源不越界，原文和数值可回查。目标为混合库全库至少命中 100 个候选目标、85 个可见目标和 22 道完整题，指定来源至少 95 个可见目标。完整题表示所有预定目标都可见，无法据此判定综合结论正确。

## 外部标注的段落检索

使用 Dasigi 等人发布的 [QASPER](https://aclanthology.org/2021.naacl-main.365/) [v0.3 原始压缩包](https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz)（[数据说明](https://huggingface.co/datasets/allenai/qasper)）。压缩包 SHA-256 为 `a28fdf966db827bcee3d873107d6b6669864fb7ca8fbf73a192f5e39191bdb5a`。仓库只保存评分程序和统计，用户自行提供未改动的 JSON。程序校验开发集与训练集各自的摘要，不读取个人文库。

开发集 281 篇论文、1,005 个原始问题。只接受没有不可回答标记且能在同文正文中唯一匹配到至少一个长度大于 40 个字符的证据段落的问题。折叠空白，按问题 ID 排序，每篇取第一个证据集合互不相交的题对。原始提问及段落来自外部标注，配对由本项目完成。仅用原问文字及选中的论文检索。段落无物理页，不填虚构页码。固定 209 篇、418 问，选题及目标段落 ID 摘要为 `a5fc191f3eea91dab17cffa5485ce6e4046a62e6147573e04cc9fd2308bd191e`。

在本文范围分别单问和合问。每个原问命中任一标注段落计 1 组，候选与展示分别计算，同时记录两组均命中的篇数。单问的两次请求有各自的名额，合问共享 6 条候选和 4 条展示名额。该检查只衡量原文段落的选择，不作生成答案、精确句段或 PDF 页码评分。运行时使用仓库根目录。

```powershell
python tools/research_qa/audit_qasper_holdout.py tmp/qasper-dev-v0.3.json --register-only
python tools/research_qa/audit_qasper_holdout.py tmp/qasper-dev-v0.3.json
```

## 新的真实 PDF 跨领域样本

[清单](multi_evidence_cross_domain_v1.json)包含天文、气象、微分方程和图像压缩研究，共 8 篇、293 个物理页、20 道中英文复合题、48 个目标组。每篇在清单中给出原始网址、PDF 摘要和物理页数。由本次开发者查看原文后出题，已验证各目标组存在于原始片段，尚未观察问答结果。这个样本与外部标注分开。切换索引范围后单独计分，规则同已知回归样本。以下目录使用按 arXiv ID 命名的 PDF。

```powershell
python tools/research_qa/audit_multi_evidence.py --collection heldout --pdf-dir tmp/pdfs/evaluation/heldout --validate-only
python tools/research_qa/audit_default_local_turns.py --collection heldout --pdf-dir tmp/pdfs/evaluation/heldout
```

## 大文库压力

在已有 25 篇混合库中按稳定的论文 ID 顺序逐步加入 QASPER **训练集**中的其他非空论文，每段一个片段，跳过已有来源和重复正文。仅将正文作为干扰材料，不读训练问题或答案。按规模记录文献和片段数、冷启动、热查询延迟、内存、召回与展示变化。压力测试使用本机硬件，不能外推到其他机器。两个新增验证集不参与调参。默认与全库仍用 BM25。本次不启用可选的本地语义检索，该功能需显式开启，仅限所选单篇或文献篮。

## 首轮评估后的追加对照

首轮候选已固定在 `9a857fd5`。开发集的合问展示由 184 降至 180 组，单问不变。跨领域 PDF 的两个范围展示均净增 3 组，但都丢失 1 组。保留首轮读数，不使用这两套题调参。为独立排查回退，再登记一组有明确来源的段落对照。

训练集此前仅将正文用作压力干扰。现在对原始训练文件的论文 ID 计算 UTF-8 SHA-256，在选题前按首字节奇偶分区。取题与评分沿用上文规则。偶数组用于开发排查，432 篇中入选 268 篇，摘要 `1dd98c8fbe69dd5032d440002cc8201d2737dd45fe7053b9b9faa65fd7d4cac1`。奇数组只作最后复验，456 篇中入选 281 篇，摘要 `62dae40c0b537e6d9bdb0f0fd5277879b1b866c8d8aebcb6241d3c5979cbb985`。两组任务没有交集。单独报告每组的候选、展示、同时命中和逐问得失，不与首轮得分相加。若调整检索，须在已知回归与开发排查上核实改进，保留首轮结果并提交修改后再看奇数组分数。

```powershell
python tools/research_qa/audit_qasper_holdout.py tmp/qasper-train-v0.3.json --split train-study
python tools/research_qa/audit_qasper_holdout.py tmp/qasper-train-v0.3.json --split train-check
```
