# 第二十三批复查记录 · 2026-12-14

本次从 `d6bf75f8` 开始复查第二十二批。保留分问检索、补充材料关联、转换修复、入库提示和故障恢复的设计，先验证来源边界和原文，再比较用户最终能看到、能打开的证据。分支开发不改变安装包版本和发布标签。

## 从失败场景到修复

| 原有风险 | 现在的行为 | 核验入口 |
|---|---|---|
| 本文或文献篮自动放入未选补充材料，题录关联查询与实际表结构不符 | 本文和锁定来源的追问保持单源。文献篮仅使用已选且符合锚点的材料。通过配置的文库读取题录，先查整库是否有同名或多版本歧义 | [模拟生成并重开会话](../tests/unit/test_scoped_evidence_generation.py)、[关联规则](../tests/unit/test_supplement_sources.py) |
| 用系统 B 的否定句推翻系统 A 的结论，含反斜杠的术语让无关核验中断 | 主体、操作、角色与条件一致且没有相反的支持证据时才自动反驳。提示、引文复查和定稿共用库内词表，按字面替换 | [前提对齐](../tests/unit/test_premise_alignment.py) |
| 重试沿用当前输入区，可能扩大范围或带上下一问图片 | 验证原对话相邻消息、设置、上下文、原图和指定来源的内容指纹。缺记录、来源被替换或消息改动时明确提示。新草稿和新选择保留 | [后端重试](../tests/unit/test_generation_retry.py)、[故障恢复](../web/tests/e2e/citation-shelf-context-pack.spec.ts) |
| 筛选隐藏笔记时无法复核，输入法选字会误存快照 | 按笔记 ID 打开并检查删除状态与未保存草稿。输入法组字时跳过 Enter 和 Escape | [笔记交互](../web/tests/e2e/batch19-recovery.spec.ts)、[快照交互](../web/tests/e2e/citation-shelf-context-pack.spec.ts) |
| 默认规则会把缩写、邮编、减法改成上下标 | 保留歧义写法，结合上下文识别材料和单位。新转换与安全修复保留可回查的同页修改示例，保留 `kb_page` | [符号保真](../tests/unit/test_prose_notation_context.py) |
| 同名同大小文件复用错误缓存，单条损坏阻断入库 | 校验缓存版本、相对路径与内容摘要，按条重建。过滤刊头，利用首页边缘的 arXiv 版本标记。只提示疑似重复，合并和删除均不自动执行 | [入库回归](../tests/unit/test_pdf_intake_cache.py) |
| 后半问即使补检到也可能挤出候选，数字与条件被拆开 | 复用 BM25，保留不同来源及子问的名额，优先同页连续原文。相同指标的成对测量可共同展示，保留否定和转折边界。预览省略处用 `[…]` 标识，引用卡与阅读器保留对应的连续原文 | [分问竞争](../tests/unit/test_subquestion_scope.py)、[摘录边界](../tests/unit/test_local_passages.py) |
| 长论文定位超时，跳转动画经过的页码抢占首次 PDF 请求 | 每篇复用文本特征。只在原页唯一命中时做整段高亮，保留显式锚点优先级。跨页长跳直接落在目标页，近距离滚动保留动效 | [阅读器回归](../web/tests/e2e/reader-regression.spec.ts)、[浏览器逐卡检查](../tools/research_qa/check_local_reader.mjs) |

## 真实论文的免 Key 复测

[阅读](multi_evidence_reading_tasks_v1.json)、[光学](multi_evidence_optics_tasks_v1.json)、[视觉](multi_evidence_vision_tasks_v1.json)分别建库 8、6、4 篇，共 308 个物理页、977 个片段。按清单核验 PDF 的 SHA-256 和页数，提取文本层并按页分块。全库指每道题所属的独立小库。指定来源用单篇或文献篮。BM25 是默认及全库检索方式。可选本地语义检索需显式开启，仅限所选单篇或文献篮，本次未开启。

每个范围各有 43 题、115 个目标组。计分要求同一片段或同一条可见摘录同时满足来源、物理页和组内全部词项。完整题要求覆盖所有目标组。目标页和判据只参与评分。候选和展示均按默认请求上限 6 条候选、4 条可见摘录统计。另跑前 10 名用于诊断，不能与默认请求混算。

| 各范围使用相同题目，基线 → 本批 | 全库 | 指定来源 |
|---|---:|---:|
| 候选覆盖组数 / 115 | 82 → 94 | 93 → 99 |
| 候选完整题 / 43 | 19 → 25 | 25 → 29 |
| 候选中截取的连续引文覆盖组数 / 115 | 51 → 78 | 60 → 80 |
| 可见摘录覆盖组数 / 115 | 45 → 75 | 58 → 79 |
| 展示完整题 / 43 | 5 → 16 | 8 → 19 |
| 没有任何目标组可见的题数 | 11 → 1 | 5 → 2 |
| 前 10 名覆盖组数 / 115 | 93 → 100 | 103 → 109 |
| 43 题 BM25 调用合计 | 240 → 202 | 390 → 197 |
| 本地问答中位数，毫秒 | 77.47 → 92.90 | 118.31 → 111.94 |
| 本地问答 P95，毫秒 | 98.16 → 115.61 | 175.23 → 160.49 |

按题和组逐一比较，两个范围在候选、可见摘录和前 10 名中均保留了原有命中。分别有 22 题、15 题新增可见组。指定来源未见越界。18 组原句与改写对照中，原句获支持 18 组，改变事实后的句子获支持 0 组。

全库未展示的 40 组中，21 组未进候选，16 组在候选里但截取的连续引文没覆盖全，3 组引文齐全却未出现在回答中。指定来源未展示的 36 组依次为 16、19、1 组。仅增加展示条数能触及的遗漏很少，下一步优先检查如何选取同页原文和实验条件。

调用次数减少后，全库中位耗时仍增加约 15 毫秒。计时在同一台机器、同一组索引上调用 `run_research_agent`，每题运行三次取中位数，再按 43 题计算中位数和第 41 个有序值。结果包含排序与摘录处理，不含建库、网络、模型或浏览器。小库计时不能外推到大库并发。

## 可见证据与原页定位分开验收

本批最终回放 43 题 × 2 个范围 × 4 条引用，344 次实际点击全部通过。按来源、物理页和引文 SHA-256 去重后有 213 段不同引文，分布在 18 篇论文的 120 个物理页上。此前检查中出现的长文超时和两次错页都进入回归复查。

默认 API 用临时数据库保存并重开每轮问答，分页大小分别为 1 和 24，复查消息归属、引用序号、来源、页码、摘录与卡片。阅读器使用 Chromium 逐卡打开，核验 Markdown 页内的高亮文本、首次 PDF 请求的文件名和物理页、返回的摘录匹配、图像解码及可见高亮框数量。定位成功只说明能回到展示的文字，不能证明该段足以回答问题。高亮框位置未独立逐像素标注。

- 62 页长文原先出现 15 秒定位超时。18 篇论文的 5809 个渲染节点在新旧匹配器中得到相同的块标识或空值。该长文 438 个节点的独立匹配耗时中位数由 12709 毫秒降至 221 毫秒，三次取中。此数仅度量匹配函数。
- 用固定 165 毫秒间隔复现定位后立即切换 PDF。修复前 `schedule` 首次请求第 1 页，目标为第 8 页。修复后该题与 `pulsed_video` 分别首次打开第 8 和第 6 页。保留原来的超时上限。

## 其他对照与局限

- 三个 `research_qa_independent_*.json` 题集合建 8 篇、102 页、356 片段的小库，其中一篇与主集重合。48 题中 3 道无支持题单列。其余 45 题只核对 53 组来源及允许页。全库可见 32 → 37 组，指定来源 38 → 41 组。此处未判断词项覆盖或结论正误。
- 主集逐页运行文本修复，新增数学标记由 287 减至 285，减少两处邮编误改。扩展集由 72 减至 0，保住 N2N、N2S、CONV、S2S。再次运行无变化。该检查限于 PDF 文本层，未评定全量版面转换和 OCR。
- 同论文不同版本的 8 对 PDF 从 7 对提示提升至 8 对，反向也命中。主集 153 个跨论文组合未误报。样本没有充分覆盖同名近题、扫描件和出版商重排版本。
- 主集全库有 9 题、指定来源有 10 题候选齐全但未展示全，其中 8 题两边共有。两种范围的 `photon_depth`、指定来源的 `binary_patterns` 尚无可见目标组。后续宜在新留出集上检查方法段、跨句条件和数值证据分配，继续逐组核对新增与丢失情况。
- 测试过程中查看过开发与验证样本，结果属于回归检查。未做盲评、付费模型实测或 Windows 安装包签名验收。#70 仍需正式发布者证书和签名实物验证。

## 复测默认 API 和浏览器

本机 Python 测试 7864 项通过、44 项跳过。前端五组浏览器测试 424 项通过、3 项跳过。98 项质量检查、Ruff、前端 lint 和构建通过。24 个受保护文件相对 `d6bf75f8` 均无行数增长。以上统计与单独运行的真实论文回放分开计算。

准备仓库依赖、Playwright Chromium 和对应版本的公开 PDF。按题集将文件命名为 `<来源 ID>.pdf`，分别置于 `tmp/pdfs/evaluation/reading`、`optics` 和 `vision` 子目录。以下命令在仓库根目录、已激活的 Python 环境中运行。脚本核验文件哈希，使用临时库及本机回环地址。前 10 名检查与默认 API 分开输出，默认结果读取 `library.totals` 及 `selected.totals`。

```powershell
npm --prefix web run build
if ($LASTEXITCODE) { throw "Build failed" }
foreach ($group in 'reading', 'optics', 'vision') {
    $pdfDir = "tmp/pdfs/evaluation/$group"
    $options = @('--collection', $group, '--pdf-dir', $pdfDir)
    python tools/research_qa/audit_multi_evidence.py @options --ranks --offline-turns
    if ($LASTEXITCODE) { throw "Rank check failed" }
    python tools/research_qa/audit_default_local_turns.py @options
    if ($LASTEXITCODE) { throw "API check failed" }
    $plan = Get-Content "docs/multi_evidence_${group}_tasks_v1.json" -Raw -Encoding utf8 | ConvertFrom-Json
    $cases = foreach ($item in $plan.cases) { '--reader-case'; $item.id }
    foreach ($scope in 'library', 'selected') {
        python tools/research_qa/audit_default_local_turns.py @options --reader-only $scope @cases
        if ($LASTEXITCODE) { throw "Reader check failed" }
    }
}
```

可用 `--reader-only selected --reader-case schedule` 只复测阅读题中的一次远距离定位。省略 `--reader-case` 时，阅读器默认只检查所选题集的首题。
