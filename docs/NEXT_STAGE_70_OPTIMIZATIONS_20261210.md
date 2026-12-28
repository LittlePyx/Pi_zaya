# Pi_zaya 下一阶段 7 大维度 × 10 条（共 70 条）优化路线与推进台账（2026-12-10）

截至第四十批，按逐项标记统计已完成 **69 / 70**。[第二十五批](BATCH_25_EVIDENCE_REVIEW_20261215.md)复查了选句、分问、书目与并发表格。[第二十六批](BATCH_26_EVIDENCE_REVIEW_20261216.md)补充陌生论文、原页字形和阅读器回查对照。[第二十七批](BATCH_27_EVIDENCE_REVIEW_20261217.md)补充大库候选、原句保留、图号定位和开销复测。[第二十八批](BATCH_28_VISIBLE_QUANTITIES_20261219.md)复查分项核对中的参数、数值、单位和实验条件。[第二十九批](BATCH_29_EVIDENCE_REVIEW_20261220.md)复查新论文多问覆盖、原文编号和引用入口。[第三十批](BATCH_30_CHINESE_TRIPLES_20261220.md)复查中文跨语言检索、三问证据分配和六种问序。[第三十一批](BATCH_31_METHOD_EVIDENCE_20261220.md)复查中文方法原句的召回与展示，另用独立出题的新论文盲测。[第三十二批](BATCH_32_CHINESE_ANSWER_SLOTS_20261220.md)复查中文三问的证据分配、问序与方法原句覆盖，分别报告已见回归和独立盲测。[第三十三批](BATCH_33_METHOD_RECALL_20261228.md)复查方法候选、末问竞争和完整展示。已见论文覆盖增加，两组新论文均未观察到提升。[第三十四批](BATCH_34_COMPLETE_QUESTIONS_20261228.md)复查完整问句召回、原句选择与展示名额。独立盲测方法句召回增加，三问全覆盖未变。[第三十五批](BATCH_35_EVIDENCE_RETENTION_20261228.md)复查证据替换、同段原句、问序与查找成本。已见论文六序均齐从 44 篇增至 48 篇，新论文正序三问齐全仍为 1/18。[第三十六批](BATCH_36_DIRECT_EVIDENCE_20261228.md)复核直接证据合并、表格混合检索、同段选句及展示。已见 144 篇正序三问齐全从 49 篇增至 50 篇，新论文两版均为 1/18。[第三十七批](BATCH_37_QUESTION_RANKING_20261228.md)复查内部深度、逐问选句、同段原句与展示分配。已见 162 篇正序三问齐全从 51 篇增至 53 篇，独立新组两版均为 0/18。本地计时中位数增加约 67 毫秒。[第三十八批](BATCH_38_DIRECT_SUPPORT_20261228.md)复核补句、按需查找、跨语言原句和评价预览。已见 180 篇正序三问齐全从 53 篇增至 56 篇，独立盲测两版均为 1/18。[第三十九批](BATCH_39_QUESTION_INDEPENDENCE_20261228.md)复核三问独立性、单问原句保留、跨语言关系及同轮排名复用。已见 198 篇正序齐全 57 → 62 篇，新组完整展示 24 → 25 条，齐全仍为 1/18。实际 BM25 搜索次数减少约 11.3%。[第四十批](BATCH_40_MISSING_QUESTION_20261228.md)检查限定条件、逐问原句提议、多对象数值和末问顺序。已见 216 篇中，原来只差一问的 80 篇补齐 6 篇，六序均齐 61 → 69 篇。独立盲测 18 篇两版均为 22/54 条展示、0 篇齐全，未见泛化增益。这些改进沿用原条目，未重复计数。#70 已实现签名检查，仍需接入正式发布者证书并验收签名安装包。详见[第二十四批证据与转换复验](BATCH_24_EVIDENCE_REVIEW_20261214.md)、[第二十三批复测](BATCH_23_EVIDENCE_REVIEW_20261214.md)、[多证据与 Windows 复查](MULTI_EVIDENCE_AND_RELEASE_REVIEW_20261212.md)和[证据可靠性复查](EVIDENCE_RELIABILITY_REVIEW_20261212.md)。

> **产品边界声明**：所有规划严格限定在 **辅助阅读本地文献库已有论文，以及查找、定位、对比、核验、组织可溯源证据** 的产品边界内；绝不引入论文代写、段落润色/改写或投稿导出等写作流。关于稀疏+稠密混合检索的描述保持精确：它是可选的、本地运行的、需用户显式开启，且仅限所选单篇或文献篮范围生效；BM25 始终是默认与全库检索模式。

---

## 一、检索精度与跨学科召回（Retrieval & Indexing）— 10 条

1. **[已完成 · 第十一批 #43] 表格“表头 + 单元格 + 题注”联合结构化索引**：在 `table_index.py` 与 `chunking.py` 中自动绑定紧邻上/下方未挂载题注，为 `table_row`/`table_metric` 注入完整列名元数据，并在超长原始表格切分时逐片重复表头行；在 `library_dual_anchor.py` 自动附带同章节讨论该表的正文上下文。
2. **[已完成 · 第十一批 #43] 文献库自建缩写词典（Corpus-Derived Acronym Glossary）**：新增 `kb/acronym_glossary.py`，从入库语料实时扫描 `Full Phrase (ACRONYM)` 与 `ACRONYM (Full Phrase)` 定义对并惰性缓存于 `BM25Retriever`，在 `product_query_policy.py` RRF 扩展中自动执行双向无损同义替换。
3. **[已完成 · 第十一批 #43] 父子块（Parent-Child Window）上下文聚合**：在 `library_dual_anchor.py` 保持子块（公式/短实验段/指代段/图表）精准定位锚点为首位的同时，向生成上下文补入紧邻同节前置定义或变量说明段。
4. **[已完成 · 第十六批 #67] 数学符号与物理量纲归一化索引**：新增 `kb/followup_and_unit_policy.py` 并接入 `product_query_policy.py`，对 `$l_1$/$l_2$`、`μm/um`、`nm`、`μs`、`$\lambda$` 等符号与量纲按需生成等价词项扩展，提升公式与物理量纲指标检索召回且保持冻结 BM25 基线零偏移。
5. **[已完成 · 第十八批 #75] 所选文献范围可选本地语义组件增量更新提速**：新增 `kb/embedding_corpus_snapshot.py`（同时将受保护 `kb/embedding_index.py` 由 `838` 行瘦身至 `710` 行）并优化 `kb/local_semantic_window_index.py`，在用户显式启用本地可选语义组件且限定所选单篇/文献篮范围时，按文档 `(path, mtime_ns, size)` 缓存哈希并对未改动块跳过分词与向量重算，保持全库默认 BM25 零额外开销。
6. **[已完成 · 第十六批 #65] 参考文献双向引文图谱（库内互引识别）**：新增 `kb/in_library_citation_graph.py` 与 `LibraryCitationGraphModal.tsx`，基于 `references_index.json` + 年份时序校验自动识别库内论文 A 引用库内论文 B 的有向链路、施引正文原句及物理 PDF 页码，支持一键精读溯源。
7. **[已完成 · 第十七批 #71] 否定证据、实验结论与入门综述意图章节专项路由**：在 `kb/library_dual_anchor.py` 与 `kb/product_query_policy.py` 中针对局限/瓶颈、实验结论/推荐条件与初学者入门导读三类意图，分别优先补入 `Conclusion / Discussion / Experiments / Limitations` 互补证据段并将权威综述与奠基论文前置。
8. **[已完成 · 第十九批 #79] 附录与补充材料主文联动检索**：识别 Supplementary Note 2、Fig. S3 等指针，按同名系列和目标编号补入唯一匹配的在库补充切片，保留独立来源，尊重单篇和文献篮范围。
9. **[已完成 · 第十八批 #75] 多模态图注与视觉面板关键词反哺索引**：新增 `kb/figure_subpanels_and_visual_tags.py` 并接入 `kb/figure_inspection.py` 与 `kb/library_dual_anchor.py`，对已经过 `qwen4-max` 读图核验的插图缓存结构化视觉要素标签（`visual_figure_tags.json`，含坐标轴物理量、器件名与子图主题），反哺后续图表定位检索。
10. **[已完成 · 第二十批 #83] 用户自定义学科术语对照表**。在高级设置中按文库维护专有译名、别称与缩写。仅在本地扩展候选检索，保留内置翻译、选定来源及原文引用，保存时检查修订号。

---

## 二、RAG 问答质量、证据核验与防幻觉（Grounded Q&A & Verification）— 10 条

11. **[已完成 · 第十一批 #44] 数值—单位—实验前提同源核验器**：新增 `kb/numeric_condition_guard.py` 并接入 `kb/agent/verifier.py`，核验带角标主张中的显式物理量/指标数值（兼容同量纲换算与差值汇总），并拦截把数据集 A / 采样率 A 的数值张冠李戴到条件 B 的跨条件拼接（`numeric_value_mismatch` / `numeric_condition_mismatch`）。
12. **[已完成 · 第十一批 #44] 跨文献对比“证据不对称”显式披露**：在 `numeric_condition_guard.py`、`rag.py` 与 `task_runtime.py` 自动检测多篇对比中“论文 A 有该指标、论文 B 当前检出片段未报告该指标”的不对称维度，注入防脑补护栏并在 `verifier.py` 准确识别无角标证据边界声明。
13. **[已完成 · 第十六批 #67] 多跳追问（Multi-Turn）指代消解增强**：在 `kb/followup_and_unit_policy.py` 与 `kb/task_runtime.py` 结合上一轮引用命中序列，按 `[n]` 引用编号、序数（第一/二/三篇、前者/后者）、年份与综述/期刊线索精准锁定追问所指代的目标文献。
14. **[已完成 · 第十九批 #79] 同义复述与原文直引粒度区分**：在核验面板按连续原文匹配和命中证据数标注直引、非逐字复述与跨段归纳，不改变原有支持判定。
15. **[已完成 · 第十二批 #48] 公式变量符号表（Symbol Legend）自动抽取**：新增 `kb/table_math_grounding.py` 并在 `rag.py` / `task_runtime.py` 接入，解释论文核心公式时自动从公式前后文及本地 `.md` 邻域行抽取 `($symbol$, 物理含义, [cite, p.N])` 符号表注入生成上下文。
16. **[已完成 · 第十八批 #76] 长对话历史证据防串染**：在 `kb/followup_and_unit_policy.py` 新增 `isolate_history_for_active_scope` 并接入 `kb/task_runtime.py`，同一会话中途切换单篇阅读对象或文献篮范围时，自动隔离历史轮次中范围外论文的指标上下文。
17. **[已完成 · 第二十一批 #94] 自适应思考预算**　深度模式下，支持的 DashScope Qwen4 主文本生成按命中文献数和问题复杂度设定思考上限，预留最终回答空间。快答、独立读图与不支持的模型沿用原参数。
18. **[已完成 · 第十九批 #79] 假前提反驳证据直达**：对可确定的同一命题正反冲突，首句呈现反例和绑定角标，继续经过主张核验。
19. **[已完成 · 第十二批 #48] 大表格逐行聚合统计零算术幻觉**：在 `kb/table_math_grounding.py` 对命中的结构化 `table_metric` 序列与 Markdown 原始管道表自动推断指标升降方向，先在 Python 侧确定性预计算最优、次优、精确差值 `Δ` 与百分比，再连同原始证据块交给模型组织回答。
20. **[已完成 · 第十二批 #50] 证据核验未通过主张的一键定位复核**：在 `AgentUnsupportedClaims.tsx` 与 `AgentSourceSummaryPanel.tsx` 为待核对主张补齐 `定位复核` 按钮，一键在侧栏阅读器高亮打开对应引用原文段供人工裁定。

---

## 三、PDF 转 Markdown 转换质量与版面修复（Conversion & Quality Center）— 10 条

21. **[已完成 · 第十一批 #45] 跨页长表格（Continued Table）表头延续与自动缝合**：在 `kb/converter/tables.py`、`kb/source_blocks.py` 与 `kb/table_index.py` 中严守 `<!-- kb_page: N -->` 页码锚点不丢失，修复跨页题注误抢，自动为跨页无表头续表补齐父表头并在结构化表格索引中合并为单一跨页逻辑表。
22. **[已完成 · 第十一批 #45] 质量中心“原 PDF 问题页 vs Markdown”同屏可视化验收台**：新增 `LibraryQualityPageCompareModal.tsx`，在文献库支持一键切换待核查问题页标签（`P7`/`P8`）、同屏对照提取 Markdown 切片与原 PDF 高清渲染页，并可原位触发单页定点修复。
23. **[已完成 · 第十九批 #78] 双栏跨页段落断句智能缝合**：基于连续页码、未完句与小写续行判定，保留独立的 `<!-- kb_page: N -->` 标记与页内文本，分块时合并续句并标记起止页，隔离相邻段落。
24. **[已完成 · 第二十一批 #90] 复杂多行合并表头校准**　根据同页跨行跨列网格和三线表的列坐标恢复分组。已有 qwen4-max 全量视觉修复模式对候选表头和首行做局部复核，歧义或数值不一致则保留原表。
25. **[已完成 · 第十八批 #75] 多子图（a/b/c/d）子面板级裁剪与坐标索引**：在 `kb/figure_subpanels_and_visual_tags.py`、`kb/figure_inspection.py` 与 `ReaderBlockInspectorModal.tsx` 中基于 PyMuPDF 文本层提取 `(a)(b)(c)(d)` 子图局部坐标框与题注分段，读图时支持一键点击子图胶囊放大检视子面板。
26. **[已完成 · 第二十一批 #91] 图内矢量文字和坐标**　仅在原页裁剪与待核验位图像素吻合时，将图内可见短标签和归一化坐标附在原有读图请求里。缺失或不一致时只读原图。
27. **[已完成 · 第十九批 #78] 内联上下标与化学式/同位素保真修复**：对带科学计数上下文的 10-4、常见化学式和有同位素上下文的标记恢复内联 LaTeX，保护现有数学、代码、链接和参考文献。
28. **[已完成 · 第二十一批 #92] 扫描页 DPI 和对比度**　低清灰度文字页经过版面探针后，在像素预算内提高识别分辨率并锐化。数字文字层、彩色图和高质量扫描保留原路径。
29. **[已完成 · 第十九批 #78] 伪标题与页眉残片二次清洗**：将匹配坐标轴单位、基金编号与页眉格式的二三级伪标题降为原文，接入质量中心检测与安全回退。
30. **[已完成 · 第二十一批 #95] 批量转换并发调节**　按可用内存、渲染尺寸与原并发上限控制待处理页数。遇到 429 或超时后退，冷却后按成功次数恢复，保持页序和缓存语义。

---

## 四、阅读器与原页溯源交互体验（Reader & Visual Provenance）— 10 条

31. **[已完成 · 第十一批 #42] 原 PDF 页预览自动绘制“证据几何高亮框”**：在 `kb/figure_inspection.py` 利用 PyMuPDF `search_for` + 词块覆盖回退 + 图表结构化锚点计算归一化高亮坐标框（`highlight_boxes`），在 `ReaderBlockInspectorModal.tsx` 原 PDF 页面上叠加半透明琥珀色证据高亮框并支持开关切换与 `160/240 DPI` 精准缩放。
32. **[已完成 · 第十一批 #42] 阅读器内“图表/公式钉住（Pin）对照读正文”**：新增 `ReaderPinnedBlockDock.tsx` 与结构化块钉住动作（并对克隆 DOM 节点净化 `id`/`data-testid`/`data-kb-*` 防止定位冲突），支持把 `Fig. 1` / `Table 2` / 核心公式吸顶钉在阅读器上方边滑正文边对照。
33. **[已完成 · 第十二批 #50] 阅读器章节大纲（TOC）证据热度标记**：在 `useReaderOutline.ts` 与 `ReaderOutlinePanel.tsx` 自动匹配当前回答引用候选及会话高亮片段，在目录树章节旁展示引用命中热度徽章。
34. **[已完成 · 第十二批 #47] 文内引用 `[12]` 悬停即看文末参考文献条目**：新增 `useReaderInlineCitationHover.ts` 并扩展 `api/routers/references.py` 批量预加载在库匹配契约，悬停正文角标 `[12]` 即浮层展示题录、标记“已在本地文献库”并支持一键切入该篇全文。
35. **[已完成 · 第十二批 #47] 阅读器划词即追问 / 加入证据笔记 / 核对原 PDF 页**：在阅读器划词与高亮浮动气泡补齐“原 PDF 页”直达动作，连同“针对此段追问”“摘录至研究笔记”形成三合一极速核验条，点击直开所选文本在原 PDF 页上的几何高亮框。
36. **[已完成 · 第十二批 #50] 阅读器页码直达与物理页码双向同步**：新增 `useReaderPageSync.ts` 与 `ReaderPageSyncWidget.tsx`，滚动阅读器时实时同步显示 `P{N} / {M}` 物理 PDF 页码并支持输入页码秒跳。
37. **[已完成 · 第十九批 #81] 公式与宽表全屏检视**：原位打开宽屏检视，支持横向滚动、复制 LaTeX 或 TSV 以及 Esc 返回。
38. **[已完成 · 第十八批 #75] 原 PDF 页双页并排对照（跨页图表联读）**：在 `ReaderBlockInspectorModal.tsx` 新增 `双页并排` 开关，针对左页是图、右页是详细图注或实验分析的排版支持开启 `P_n | P_{n+1}` 双页原稿并排视图。
39. **[已完成 · 第十九批 #81] 引用定位脉冲与阅读位置回退栈**：引用定位支持平滑滚动与脉冲反馈，保留最近 20 处阅读位置，遵循减少动态效果偏好。
40. **[已完成 · 第十六批 #66] 键盘全流程无鼠标快捷键体系**：新增 `useReaderKeyboardShortcuts.ts` 并接入阅读器，支持 `j/k` 切换引用证据、`p` 切换原 PDF 页视图、`s` 切换同屏对照、`o` 开关章节目录、`r` 回跳定位证据的科研高频快捷键。

---

## 五、文献篮、多篇证据对比与笔记组织（Evidence Organization）— 10 条

41. **[已完成 · 第十二批 #49] 证据对比矩阵支持自定义列（研究关注维度模板）**：新增 `evidenceMatrixTemplates.ts` 并扩展 `kb/evidence_matrix.py` 按列焦点词定向检索抽槽，内置通用、光学与计算成像、机器学习/计算机视觉、生物医学四套学科维度模板并支持保存自定义列模板。
42. **[已完成 · 第十二批 #49] 证据对比矩阵单元格直连“原 PDF 页高亮”**：在 `EvidenceMatrixWorkspace.tsx` 任意已支撑单元格内新增一键“原 PDF”核验入口，直接唤起 `ReaderBlockInspectorModal` 高亮展示该证据摘录所在的原 PDF 页面几何框。
43. **[已完成 · 第十八批 #74] 跨论文指标单位统一换算视图（保留原文原始值）**：新增 `kb/evidence_organization_insights.py` 并在 `EvidenceMatrixWorkspace.tsx` 接入一键开关的“统一量纲参考（保留原值）”，在不触碰 `rows`/`evidence` 血缘指纹的前提下并列展示原文报告值与标准量纲折算参考胶囊（`ms` / `μm` / `kHz` / `%`）。
44. **[已完成 · 第十八批 #74] 多篇研究简报（Research Brief）冲突与共识分组视图**：在 `kb/evidence_organization_insights.py`、`api/routers/research_briefs.py` 与 `ResearchBriefWorkspace.tsx` 新增“共识与分歧”标签页，将已支撑证据按“共识证据”“条件差异与实验边界”“直接分歧与优劣差距”三栏清晰归组，严守证据整理边界。
45. **[已完成 · 第十九批 #80] 研究笔记失效锚点批量重绑定**：复用转换成功后的自动扫描与证据健康接口，新增按选择批量重绑定，逐篇检查修订号，歧义保留人工核验。
46. **[已完成 · 第十六批 #68] 文献库多维组合筛选与保存视图（Saved Views）**：新增 `LibrarySavedViewsBar.tsx`，支持将“分类 + 标签 + 阅读状态 + 未读/未分类 + 关键词”组合保存为持久化快捷筛选视图胶囊，一键切换与管理。
47. **[已完成 · 第十九批 #80] PDF 入库疑似重复提示**：本地提取 PDF 标题、DOI 和首段指纹，提示疑似版本并可打开原件比对，允许分别保存。
48. **[已完成 · 第十九批 #80] 文献篮命名证据集快照**：项目内按名称保存本机快照，记录来源会话，恢复集合并为当前会话重建可用的文献篮对比范围。
49. **[已完成 · 第十八批 #74] 研究笔记反向链接面板（Backlinks）**：新增 `api/routers/backlinks.py`（`GET /api/references/reader/backlinks`）与 `ReaderBacklinksModal.tsx`，在阅读器工具栏直接展示 `反向链接 ({n})` 并列出所有引用本篇论文的研究笔记与证据对比矩阵及一键页码跳转。
50. **[已完成 · 第十八批 #74] 结构化核验数据导出增强（CSV / JSON 附完整页码与原文摘录哈希）**：升级 `kb/evidence_matrix.py` CSV 导出并新增 `format=json` 核验包导出，每个条目携带 `source_pdf + 页码 + 章节 + 原文摘录 SHA-1 哈希 + 统一量纲参考`，方便团队交叉复核。

---

## 六、前端性能、架构模块化与交互打磨（Frontend & UX）— 10 条

51. **[已完成 · 第十一批 #46] 三大零余量受保护 CSS 文件模块化拆解**：将 `index.css`（`6591 -> 6047` 行）、`citeShelf.css`（`2713 -> 2218` 行）、`library.css`（`2479 -> 1811` 行）按级联顺序无损拆出 `evidenceWorkspaces.css`、`citeShelfItems.css` 与 `settingsAndLibraryResponsive.css`，释放 500–660+ 行架构预算余量。
52. **[已完成 · 第十八批 #76] 超长对话消息流虚拟化或折叠渲染**：新增 `useLongMessageWindow.ts` 与 `MessageHistoryFoldBar.tsx` 并接入 `MessageList.tsx` 与 `chatMessages.css`，超过 42 行的长对话自动折叠早期历史消息并对视口外历史消息启用 `content-visibility: auto` 懒渲染，保持输入零卡顿。
53. **[已完成 · 第十八批 #76] 百篇级文献库列表流畅虚拟滚动与即时搜索**：在 `useLibraryFileFilters.ts` 与 `LibraryFileList.tsx` 中引入 `WeakMap` 检索词面缓存、空关键词短路、`useDeferredValue` 非阻塞筛选输入与 `>=60` 篇虚拟滚动列表。
54. **[已完成 · 第十二批 #51] 流式生成期间 KaTeX 未闭合公式平滑占位**：新增 `streamingMathStabilizer.ts` 并接入 `AssistantStreamingMessage.tsx`，对流式未闭合 `$$...` / `\[...` / `$...` 自动做源码预览占位，闭合瞬间无闪烁无缝切换完整 KaTeX 排版。
55. **[已完成 · 第十六批 #66] 深色模式（Dark Mode）原 PDF 页护眼反色开关**：在内嵌原 PDF 面板与原页检视弹窗同步提供持久化“护眼反色”开关，在降低白底强光的同时保持琥珀色几何证据高亮框原色不失真。
56. **[已完成 · 第十七批 #72] 窄屏/分屏窗口与同屏对照自适应宽屏布局打磨**：在 `useReaderDock.ts`、`PaperGuideReaderDrawer.tsx`、`chat.css` 与 `chatMessages.css` 中支持 `同屏对照` 自动扩展阅读器宽度（`52vw` / `max 880px`，切回单栏平滑恢复），并为底部输入工具栏启用弹性换行防截断。
57. **[已完成 · 第十八批 #76] 后台任务中心统一进度浮层**：新增 `UnifiedTaskCapsule.tsx` 并挂载于 `AppSider.tsx`，将“PDF 转换/重转进度”“参考文献题录同步”“文献篮题录自动补全”统一收敛到清晰无打扰的侧栏状态胶囊中。
58. **[已完成 · 第十九批 #81] 离线与模型超时诊断引导**：区分超时、网络和额度问题，可切换极速模式、测试文本模型连接、打开设置，或在当前范围免 Key 重检原问题。
59. **[已完成 · 第二十一批 #96] 前端状态细粒度订阅**　聊天流式增量与文库任务进度由局部组件订阅。页面仅观察会影响整页的切换、列表和配置。
60. **[已完成 · 第二十一批 #97] 键盘焦点与无障碍语义**　给固定引文卡、图片预览、访问弹窗及证据和阅读抽屉设置可访问名称与 Tab 循环。悬停预览不抢焦点，关闭交互浮层可返回触发位置。

---

## 七、桌面打包、本地安全、运维与评测基建（Desktop, Security & Infra）— 10 条

61. **[已完成 · 第十一批 #46] 本地 API Key 的 Windows DPAPI 加密存储**：新增 `kb/dpapi_secrets.py` 并在 `kb/prefs.py` 接入 Windows 系统级 `CryptProtectData`（`dpapi:v1:<base64>`），对 `user_prefs.json` 落盘凭据自动加密、读取透明解密并无感兼容旧版明文与 Linux CI。
62. **[已完成 · 第十一批 #46] GitHub Actions 工件上传升级至 Node 24 原生版本**：将 `.github/workflows/ci.yml` 与 `.github/workflows/release-windows.yml` 中的 `actions/upload-artifact` 升级至 `@v7`（Node 24 运行时），消除 Runner Node 20 弃用警告。
63. **[已完成 · 第十二批 #51 / 第十三批 #56] 一键本地工作区备份与迁移包（Backup & Restore）**：新增 `kb/workspace_backup.py` 与 `/api/settings/workspace-backup` 并在设置抽屉开放“导出安全备份 (.zip)”，采用 SQLite 在线备份 API 安全快照 `chat.sqlite3` / `library.sqlite3`、默认在临时快照剥离可重建 UI 渲染缓存并 `VACUUM` 瘦身，同时 100% 剔除 API Key 与本机 DPAPI 密文。
64. **[已完成 · 第十三批 #56] SQLite WAL 检查点、渲染缓存清理与空间回收维护**：升级 `kb/sqlite_maintenance.py` 并开放 `/api/settings/storage-stats` 与 `/api/settings/storage-compact` 及设置抽屉一键“清理缓存并瘦身”，支持剥离 `message_refs.rendered_payload_json` 与 `messages.meta_json$.render_cache` 后执行 `wal_checkpoint(TRUNCATE)` + `VACUUM`，并为对话历史读取补充跳过大字段的 `include_meta=False` 轻量通道。
65. **[已完成 · 第二十一批 #98] Windows 托盘快捷操作**　保留日志和本地数据目录入口。复制诊断摘要仅含白名单字段，路径、文献内容、密钥与原始错误不会写入剪贴板。
66. **[已完成 · 第二十一批 #93] 分段耗时和用量**　在本地追踪中分列检索、重排、独立读图和主生成的耗时、调用次数、失败与服务端报告的用量。无用量回报时显示缺失。
67. **[已完成 · 第十二批 #51] 损坏/加密 PDF 入库前置友好拦截**：新增 `kb/pdf_guard.py` 并升级 `api/upload_limits.py` 与前端 `uploadPdfValidation.ts`，毫秒级拦截用户密码加密（放行出版商仅权限限制 PDF）或截断损坏无可读页的 PDF，防止占满转换队列。
68. **[已完成 · 第十七批 #73] 多角色端到端呈现质量与检索打包黄金回归集（Golden Benchmark）扩充**：新增 `test_batch17_golden_qa_presentation.py` 与 `batch17-citations-tables-splitlayout.spec.ts`，锁死多文献互异角标预算、整表原子打包、题录与互引图谱防污染校验、证据地图净化及同屏对照自适应宽屏契约。
69. **[已完成 · 第二十一批 #99] 安装前 SQLite 回滚点**　安装程序在写入前生成带时间戳的 SQLite 快照，检查库结构及 SHA-256。失败则中止覆盖，可将已校验的元数据恢复到新目录。
70. **[待正式证书 · 第二十一批 #100] Windows 发布者签名**　已实现有效期、用途、信任链、时间戳和签名身份一致性检查。需要正式证书才能验证签名产物。即使签名有效，SmartScreen 仍可能提示新文件信誉不足。
