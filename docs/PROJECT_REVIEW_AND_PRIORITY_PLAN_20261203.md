# Pi_zaya 项目全景评审、七十问深度诊断与优先级行动方案

日期：`2026-12-03`  
状态：`全景诊断基线 + 分阶段实施指南（首批高优问题已启动修复）`

---

## 一、项目定位总结：Pi_zaya 是做什么的？

**Pi_zaya**（仓库目录 `kb_chat`）是一个**本地优先（Local-first）、强证据可追溯（Evidence-grounded）的学术 PDF 深度阅读与核验助手**，基于 **FastAPI + React + SQLite + 本地混合索引** 构建，并提供零环境依赖的 Windows 桌面安装器与便携版。

### 1.1 解决的核心科研痛点
通用“上传 PDF 聊天”工具在严肃学术阅读中普遍存在四大缺陷：
1. **引用无法精确定位原文**：回答流畅但无法回到具体页面、段落、公式或表格验证真伪。
2. **库内事实与模型先验混淆**：模型用预训练记忆暗中填补论文未提及的细节，造成归属幻觉。
3. **复杂学术排版转换失真**：双栏跨页、行内/行间公式、参考文献列表转换损坏，直接污染下游分块与检索。
4. **检索范围与推理过程黑盒化**：用户无法确认结论来自当前论文、项目文献篮还是外部知识。

### 1.2 核心设计准则与产品边界
- **无证据不立论，有结论必可回溯**：每条库内主张均绑定文档、页码、标题层级与块级锚点，支持阅读器一键定位。
- **来源隔离与显式披露**：默认 `Library only`（仅文献库），证据不足时诚实说明；仅在用户按会话显式选择 `Model supplement` 或 `Web supplement` 且本地证据不足时启用外部补充，网页检索失败绝不静默退回模型幻觉。
- **克制的产品边界**：专注**库内论文阅读、证据查找、跨文对比、引用溯源、主张核验与证据笔记整理**；明确不做论文代写、段落改写润色或投稿准备工具。

---

## 二、核心功能全景矩阵

| 功能板块 | 核心能力说明 | 关键模块路径 |
|---|---|---|
| **1. 带锚点的 PDF 转换与质量中心** | 本地解析 + 可选视觉模型（如 Qwen-VL）转为保留 `<!-- kb_page: N -->` 页码标记、章节、图表、公式与双栏参考文献的 Markdown；SQLite 持久化断点续传（重启不自动扣费，复用校验缓存）；支持质量门禁扫描、页级安全修复与失败自动回滚，问答自动排除不可靠页面。 | `kb/converter/pipeline.py`、`kb/conversion_job_store.py`、`kb/converter/quality_center.py`、`kb/converter/quality_repair.py` |
| **2. 多作用域混合检索** | 支持 `current_paper`（本文）、`basket`（项目文献篮）、`library`（全库）三级范围；默认与全库采用 BM25 + 查询翻译/扩展 + RRF + 结构化索引（章节/表格/公式/图片/参考文献）；用户显式授权安装本地组件后，在单篇或文献篮范围内启用 BM25 + 本地精确余弦向量融合（不上传文库，故障自动回退 BM25）。 | `kb/retrieval_engine.py`、`kb/product_query_policy.py`、`kb/local_semantic_component_service.py`、`kb/hybrid_retriever.py`、`kb/embedding_index.py` |
| **3. Research Agent 运行时** | 默认问答运行时，自动识别单篇问答、多篇对比、阅读路线指南、上游参考文献追查四类意图并调度工具链；内置前置临时证据矩阵、会话级三级补充来源策略、无 API Key 降级模式，以及默认收起的可折叠轨迹审计面板（`AgentTracePanel`）。 | `kb/agent/runner.py`、`kb/agent/planner.py`、`kb/agent/tools.py`、`kb/agent/source_policy.py`、`web/src/components/chat/AgentTracePanel.tsx` |
| **4. 逐句核验与阅读器精确定位** | 多层定稿守卫：覆盖逐句引用覆盖率、动作极性冲突拦截、数值/单位/公式字面量及实验前提作用域校验，支持单次修复与保守纯证据回退；高保真引用卡片一键跳转分屏/独立阅读器，支持 Crossref 参考文献元数据后台同步。 | `kb/agent/verifier.py`、`kb/claim_polarity_guard.py`、`kb/generation_answer_finalize_runtime.py`、`api/reference_ui.py`、`web/src/pages/ReaderPage.tsx` |
| **5. 文献篮、研究笔记与内部工作流** | 项目文献篮（带 CAS 409 并发冲突保护）支持跨会话收集与选定追问；研究笔记支持划选文字/表格/公式/图片带精确锚点入库、防重检测、标签/置顶/归档、回到原文、证据大纲编排及 Markdown/Word 备份导出；内部构建保留持久化证据矩阵、研究简报与研究空白模块。 | `web/src/components/chat/CiteShelf.tsx`、`kb/citation_shelf_concurrency.py`、`web/src/pages/ResearchNotesPage.tsx`、`kb/research_note.py`、`kb/evidence_matrix.py` |
| **6. 桌面打包、安全鉴权与评估门禁** | Windows 原生托盘启动器（`Pi_zaya.exe`）与免管理员安装器，内置 Python/前端资产、自动避让端口、`%LOCALAPPDATA%\Pi_zaya` 数据隔离与首用示例论文；支持公开只读 + 管理写令牌鉴权、请求体大小守卫、超大文件行数棘轮及 7400+ 单测与回放基准。 | `packaging/windows/PiZayaLauncher.cs`、`packaging/windows/Pi_zaya.iss`、`api/main.py`、`tools/check_architecture_budgets.py`、`docs/EVAL_DASHBOARD.md` |

---

## 三、七大视角 × 各十个关键问题（共 70 问）

### 3.1 产品定位与用户价值视角（10 问）
1. **“不写作”边界与下游工具衔接**：用户整理完研究笔记和证据大纲后，进入 Zotero / Overleaf / Word 写作时，当前导出在 BibTeX citekey 映射与结构化引用格式上是否足以无缝衔接，而不突破“不代写”红线？
2. **隐藏高阶工作区的回归条件**：持久化证据矩阵、研究简报与研究空白自 `beta.11` 起对普通下载版隐藏，距离重新开放最核心的“合成质量契约”卡点是什么？能否以更轻量的单表最小形态先行回归？
3. **核心“Aha Moment”与竞品差异化**：面对 NotebookLM、Zotero 插件、SciSpace、Elicit，Pi_zaya 最不可替代的单一高频价值点是什么？新用户前 5 分钟内能否稳定感知？
4. **BYOK（自备 API Key）首用流失率**：首次使用需配置文本模型 Key（且复杂 PDF 推荐单独配置视觉模型 Key），目标科研用户因密钥申请与计费配置导致的流失比例如何降低？
5. **研究笔记与既有个人知识库的边界**：`ResearchNotesPage` 已具备标签、归档、大纲、Word 导出等能力，它是定位为替代 Obsidian/Notion，还是阅读期的“高保真证据中转站”？
6. **跨学科泛化能力**：当前打磨高度聚焦计算成像/去噪领域；扩展到生物医学（超大补充材料图表）、计算机系统（架构与吞吐图）或人文社科（百页长文档与脚注）时，现有产品假设是否依然成立？
7. **网页补充（Web Supplement）的学术信源约束**：触发联网补充时，是否应将外部源严格限制在学术数据库（Crossref、Semantic Scholar、arXiv、PubMed），避免混入非同行评议内容？
8. **个人单机版 vs. 课题组协作版主航道**：仓库同时维护 Windows 个人桌面包与带管理令牌的 Web 部署能力，中长期主航道是深耕单人桌面端，还是演进为实验室共享文献库？
9. **百篇级文库的长期记忆召回**：当用户半年积累数百篇论文与上百条会话后，如何高效支持“我之前读过的哪篇论文提到了某个特定假设/负面结论”这类跨时间记忆检索？
10. **无 Key 降级模式的独立价值**：无文本模型 Key 时的检索证据直出模式，是否值得从“防崩溃兜底”升级为“零 Token 成本的纯本地精准原文检索引擎”工作模式？

### 3.2 代码架构与工程可维护性视角（10 问）
1. **万行级巨型文件解耦**：`api/chat_render.py`（17.3k 行）、`api/reference_ui.py`（11.2k 行）、`kb/generation_answer_finalize_runtime.py`（10.7k 行）、`kb/task_runtime.py`（10.5k 行）以及零余量的 `web/src/stores/chatStore.ts`、`api/routers/library.py`、`kb/reference_index.py` 如何按清晰领域边界逐步拆解？
2. **特定论文硬编码规则渗透风险**：`kb/` 中存在若干直接匹配 Noise2Noise / Noise2Void / J-invariance 原文句式的正则模块（如 `n2n_target_condition.py`、`denoising_quality_boundary.py`），如何防止引擎对测试语料过拟合，并抽象为通用语义/结构校验层？
3. **多套问答与偏好基础设施重复**：`paper_guide_*`、传统 `rag.py` 与 `kb/agent/*` 多轨并存，同时 `user_prefs.json` 在 `kb/prefs.py`、`api/deps.py`、`kb/user_issue_remote.py` 存在三套分叉读写实现，如何收敛单一事实源？
4. **手工维护双缓存版本号的脆弱性**：定稿与卡片渲染每次规则微调都需手工递增缓存版本（如 `164/138`），能否改为基于模块/规则内容摘要自动派生？
5. **SQLite 单库体积膨胀（>1 GB）与并发锁**：本地 `chat.sqlite3` 已超 1 GB，消息 `meta` 中的大轨迹载荷与历史快照如何分级压缩/归档，避免 WAL 锁竞争与冷加载变慢？
6. **胖 API 渲染层导致的评测分裂**：`api/chat_render.py` 与 `api/reference_ui.py` 承载了大量业务裁剪与证据重绑定逻辑，是否导致离线评测与真实 HTTP 冷接口易产生行为偏差？
7. **源文件重命名/迁移的跨表事务一致性**：重命名或恢复文献时，文库、文献篮、历史引用、研究笔记与向量索引通过回调同步，部分失败时如何保证幂等补偿与零悬空锚点？
8. **进程内线程队列的扩展边界**：`task_runtime.py` 依赖单进程线程锁与内存态同步，未来若将重度 PDF 转换隔离为独立 Worker 进程，状态协议如何平滑演进？
9. **弱类型嵌套字典传递成本**：内部广泛使用多层 `dict` 兜底读取（`meta` / `ui_meta` / `primary_evidence`），是否在检索命中与引用卡核心边界引入强类型不可变契约？
10. **异常静默吞没与静态检查债务**：多处启动与持久化路径存在 `except Exception: pass`（如 `api/main.py` lifespan），且 Ruff 仅开启基础规则，如何分批补齐可观测日志与静态门禁？

### 3.3 PDF 转换、解析与数据底座视角（10 问）
1. **无视觉模型时的转换质量落差**：未配置视觉模型时，纯本地解析在双栏公式与复杂表格上的退化程度如何？能否在导入预检时自动给出“建议启用视觉模型”分级提示？
2. **长文档转换吞吐与限流恢复**：默认 8 路视觉并发下，百页综述或教材的转换耗时、费用预估及上游 429 断路器触发后的恢复体验如何优化？
3. **跨页结构与 `<!-- kb_page: N -->` 边界**：跨页段落、跨页长表与跨页推导在页锚点切分时，如何避免语义截断并保证 `page_start`/`page_end` 跨页定位完整？
4. **LaTeX 重写文本与原 PDF 物理字形对齐**：视觉模型规范化后的公式符号与原 PDF 底层字符流不完全一致时，如何提升 PDF 原页高亮框的几何对齐命中率？
5. **单页定向修复的上下文缝合**：仅重转问题页并拼回缓存健康页时，如何防止跨页断句连字符丢失、章节层级错位或邻页图表重复？
6. **质量降级强制入库后的问答透明度**：当核心实验表恰好位于被自动排除的“不可靠页”时，回答界面是否明确提示“第 X 页因转换质量受限未纳入证据”，而非笼统提示无证据？
7. **作者-年份制与非标引文解析**：相比 `[12]` 数字标号，`reference_index.py` 在 `(Author et al., 2020)`、脚注引文及混排参考文献上的绑定准确率是否存在短板？
8. **图像内部文字与子图信息召回**：当关键对比结论仅出现在架构框图或曲线图图例中而正文未详述时，转换期是否需要可选的图内结构化摘要索引？
9. **离线环境与无 DOI 预印本元数据补全**：Crossref 超时或面对无 DOI 的 arXiv/Workshop 文献时，本地解析标题/作者/年份的准确率如何兜底？
10. **同篇论文版本迭代（预印本 → 正式版）锚点迁移**：用户用正式版替换预印本 PDF 后，已有研究笔记与文献篮摘录如何通过文本指纹自动重定位到新页码与新块 ID？

### 3.4 检索、RAG 与 Research Agent 算法视角（10 问）
1. **意图路由误判与单篇作用域召回饥饿**：`planner.py` 中 `benchmark`/`different` 等泛化词易将单篇提问误判为 `multi_paper_comparison`，且 `runner.py` 在 `current_paper` 模式下未向 `retrieve_evidence` 前置传入 `current_source_path`，全库 Top-K 截断后过滤易导致本文命中归零——如何立即根治？
2. **全库范围禁用本地稠密检索的长期演进**：全库探索恰是最易出现术语不一致的场景；未来在控制跨文误召回（wrong-source rate）的前提下，能否通过高阈值 Cross-Encoder 重排探索全库语义召回？
3. **规则定稿剪枝 vs. 语义蕴含模型**：确定性正则守卫在候选 55–74 中频繁出现“严则误删正确复合句、宽则漏放错误绑定”的拉锯，何时引入轻量本地 NLI / Cross-Encoder 接管细粒度语义蕴含判断？
4. **中英跨语言学术术语对齐**：中文提问检索英文 PDF 时，新兴缩写与数学概念在翻译失败或词表未覆盖时的召回兜底率如何量化提升？
5. **千篇级文库下精确余弦与 BM25 内存曲线**：当文库扩展至数千篇 PDF（数十万 chunks）时，全量 chunk 载入内存与精确矩阵扫描的延迟/内存拐点在哪？何时引入按需分片或 ANN 索引？
6. **多轮追问的指代消解与范围继承**：多轮对话中追问“第二种方法在低信噪比下呢”，如何精准锁定上一轮涉及的目标论文子集而不引入无关噪声文档？
7. **“原文未做某实验”等否定性问题核验**：基于 Top-K 局部片段如何区分“论文确实没有该消融实验”与“检索未召回附录对应段落”，防止虚假否定结论？
8. **前置临时证据矩阵的信息损耗**：生成回答前先压缩为 `method/result/limitation` 矩阵行，若提取阶段漏掉关键限定条件，主回答生成阶段能否从原始片段自动补齐？
9. **定稿单次修复失败退回纯证据摘要的可读性**：线上触发保守纯证据摘要兜底的真实比例是多少？回退格式能否优化为结构化分点证据卡而非生硬拼接？
10. **多厂商基座模型的引用契约鲁棒性**：不同模型（Qwen / DeepSeek / OpenAI / 本地小模型）的角标位置与改写习惯差异显著，如何降低后处理门禁对特定模型输出风格的敏感度？

### 3.5 前端交互、阅读器与用户体验视角（10 问）
1. **首屏与首次流程加载性能**：首次使用流程在多进程测试中曾逼近 30 秒预算（单轮产生上千请求），如何进一步收敛首屏并发请求数与重型组件懒加载粒度？
2. **懒加载边界与初始化期间切换语言竞态**：`App.tsx` 引入页面级 `Suspense` 后，`ChatPage` 尚未挂载完时切换语言会导致 `useConversationLocaleRefresh` 将变更后的语言键误记为初始值而漏刷消息（候选 74 核心失败项）——如何从架构上根治？
3. **提问框三组正交开关的认知减负**：查询范围、检索模式（词法/混合语义）、补充来源（仅库内/模型/网页）并列展示，如何通过场景预设或渐进披露避免普通用户混淆“本地语义”与“模型知识补充”？
4. **阅读器 PDF 原页与 Markdown 双视图同步精度**：复杂跨栏表格或长公式在双视图对照时，滚动同步与高亮框落点的视觉一致性如何持续打磨？
5. **密集引用回答的核验交互心流**：单条回答含十余处角标时，如何通过行内悬停预览与卡片联动减少用户在聊天流、引用栏、阅读器三栏间的视线往返？
6. **Agent 轨迹术语面向科研人员的可解释性**：如何将 `needs_review`、`unsupported_reason` 等工程审计字段转化为非计算机学科用户一眼能懂的核查建议？
7. **文献篮并发冲突（409）的无损合并体验**：多标签页或阅读器独立窗口同时操作文献篮触发 409 时，前端能否自动合并非冲突增删项而非仅提示刷新重试？
8. **阅读器复杂选区转研究笔记的源码还原**：跨行内公式、上下标与正文混合划选时，DOM 选区映射回原始 Markdown/LaTeX 的边界保真度如何保障？
9. **本地语义组件安装的磁盘与进度预期**：解压约 514 MiB 组件并构建向量索引时，磁盘余量检查、耗时预估与后台非阻塞体验是否完备？
10. **动态切换界面语言（i18n）的无闪烁一致性**：切换中英文后，侧边栏、当前会话消息包、引用卡片说明与系统状态徽章能否同步平滑刷新且不残留旧语言缓存？

### 3.6 测试、基准评估与发布门禁视角（10 问）
1. **串联重型门禁导致长期无法合入 `main` 的治理**：候选 55–74 因“7456 单测 + 608 回放 + 4 套 e2e + 76 新生成 + 全量人工核读”任一微瑕即整轮停摆，如何拆分为“快速 PR 必过门禁（Tier 1）”与“发版候选科学验收门禁（Tier 2）”？
2. **沉淀真实可复现基准至 `EVAL_DASHBOARD.md`**：仪表盘目前坚持诚实留白（`TBD`），何时将候选迭代中已严格核实的检索与引用指标正式固化为带环境指纹的基准版本？
3. **跨学科未见语料（Unseen Domain）盲测**：引入完全不写特定规则的生物医学、NLP 系统、经济学盲测集时，系统的真实零样本泛化基线是多少？
4. **区分模型采样随机性与代码回归**：新生成门禁受远端 API 采样微小波动影响，如何通过录制确定性回放夹具与统计置信区间分离“代码退化”和“模型抖动”？
5. **并发负载下 E2E 硬超时抖动**：4 Worker 并行跑 Playwright 时，固定 5s/8s/30s 断言易受本机瞬时 I/O 影响，如何分离功能正确性断言与独立性能基准测试？
6. **历史负例集（158+ 错误对）的定期审计**：如何防止历史负例积累出过窄的词法禁区，误伤合理的学术同义表达？
7. **Token 消耗与端到端延迟自动画像**：每次版本迭代能否自动输出单题平均输入/输出 Token、视觉转换单页成本与各阶段 P50/P95 延迟对比表？
8. **全链路证据漏斗自动归因**：当某题最终缺卡时，评测脚本能否直接定位损耗发生在“分块 → 召回 → 融合 → 生成引用 → 定稿剪枝”哪一环？
9. **跨多个历史版本的升级迁移回归**：从早期 `beta` 覆盖升级至新版时，旧版 SQLite、页面缓存与偏好文件的自动迁移是否有专职回归套件？
10. **工作区临时产物与脏目录治理**：根目录下散落的调试日志及因路径转义异常残留的嵌套目录（如含全角/私有区冒号的脏目录）如何通过清理工具与 `.gitignore` 彻底收口？

### 3.7 安全、桌面分发、性能运维与未来演进视角（10 问）
1. **Windows 代码签名与安装信任链**：未签名安装包易触发 SmartScreen 警告拦截，何时引入 Authenticode 证书签名或包管理器渠道？
2. **安装包体积分层策略**：内置 286 MiB 本地语义离线包后体积显著增大，正式发布是否提供“标准轻量包 + 离线语义完整包”双版本选择？
3. **macOS / Linux 科研用户覆盖**：面对高校大量 Mac（Apple Silicon）与 Linux 用户，跨平台桌面端封装的技术选型与时间表是什么？
4. **本地静态 API Key 安全加固**：`user_prefs.json` 保存了模型 API Key，如何先保证原子写入与最小文件权限（`0o600`），并逐步演进至系统凭据库（如 Windows DPAPI）加密？
5. **公开部署模式下的配额保护与会话隔离**：开启公开免登录访问 + 管理写鉴权时，如何增加单 IP 限流与访客会话隔离，防止共享会话泄露或耗尽主人 API 额度？
6. **本地存储膨胀与自动垃圾回收**：针对转换切图缓存、历史向量快照与大于 1 GB 的 `chat.sqlite3`，维护中心是否提供一键孤立资产清理与数据库 `VACUUM` 瘦身？
7. **轻量版本更新提醒**：在不做静默自动更新的前提下，如何完善非侵入式的 Release 新版校验提醒与校验和指引？
8. **问题上报（Remote Outbox）的零泄露红线审计**：如何持续通过自动化模糊测试确保远程反馈绝不夹带未发表论文标题、本地路径、原文片段或密钥？
9. **MCP Server 本地工具生态开放**：将锚点检索、原文读取与参考文献解析暴露为标准本地 MCP Server，能否低成本撬动 Claude Desktop / Cursor 等外部科研工作流？
10. **涉密/未发表稿件的全离线端侧大模型闭环**：对接本地 Ollama / vLLM 小参数文本与视觉模型时，Prompt 与定稿门禁如何适配以实现真正 100% 断网可用？

---

## 四、优先级排序：哪些问题最应该最先解决？

按照**“阻塞当前发布门禁 > 导致核心证据漏召回/竞态损坏 > 可维护性与安全底座 > 中长期演进”**的原则，将上述问题收敛为三批行动序列：

### 第一优先级（P0 — 立即解决：直接阻塞门禁与核心功能正确性）
1. **[P0-1] 修复初始化/懒加载期间切换语言导致消息刷新丢失的竞态（对应 3.5-Q2 & 候选 74 唯一阻塞项）**
   - **根因**：`App.tsx` 为 `ChatPage` 增加独立 `Suspense` 后，`AppLayout` 先挂载并触发会话加载与设置水合；若在 `ChatPage` 懒加载完成前（或处于 `/library`、`/notes` 页面时）发生语言切换，`ChatPage` 内的 `useConversationLocaleRefresh` 首次挂载会将变更后的语言键当作初始状态吞掉，导致 `messages_page` 漏发第二次请求。
   - **方案**：在 `settingsStore` 记录初始水合语言基线 `hydratedLocaleKey`，升级 `useConversationLocaleRefresh` 对比水合基线，并将该 Hook 提升至同步挂载的 `AppLayout`（`AppSider.tsx`）。
2. **[P0-2] 修复 Research Agent 单篇锁定（`current_paper`）召回饥饿与意图误判（对应 3.4-Q1）**
   - **根因**：`kb/agent/runner.py` 在 `basket` 模式下前置传入 `source_paths`，但在 `current_paper` 模式下漏传 `current_source_path`，导致先跑全库 Top-K 再按单篇后置过滤，极易因其他高分论文挤占 Top-K 而使当前论文命中归零；同时 `kb/agent/planner.py` 中孤立的 `benchmark`、`different` 等词会将单篇内部提问误路由至 `multi_paper_comparison`。
   - **方案**：`current_paper` 作用域前置传入 `source_paths=[current_source_path]`（保留后置过滤双重保险）；收紧 `planner.py` 跨文对比词法触发条件并支持单篇作用域下的意图收敛。

### 第二优先级（P1 — 紧随解决：消除并发写损坏、启动黑盒与架构预算卡死）
3. **[P1-1] 收敛三套分叉的 `user_prefs.json` 读写实现并加固锁与文件权限（对应 3.2-Q3 & 3.7-Q4）**
   - **根因**：`kb/prefs.py`（非原子直写）、`api/deps.py`（无锁原子写）与 `kb/user_issue_remote.py`（私有锁原子写）三处各自读写同一份含 API Key 的 `user_prefs.json`，跨模块并发更新存在覆盖与损坏隐患。
   - **方案**：在 `kb/prefs.py` 建立进程级可重入锁 + `mkstemp`/`fsync`/`os.replace` 原子落盘 + `0o600` 权限收敛，`api/deps.py` 与 `kb/user_issue_remote.py` 统一委托调用。
4. **[P1-2] 消除 FastAPI `lifespan` 启动期静默吞没异常的黑盒隐患（对应 3.2-Q10）**
   - **根因**：`api/main.py` 启动时对持久化转换任务恢复对账、问题上报 Worker 与检索器预热使用裸 `except Exception: pass`，故障时毫无日志痕迹。
   - **方案**：保持 fail-open 不中断服务启动，同时记录结构化 `logger.warning` 告警堆栈。
5. **[P1-3] 释放零余量核心文件的架构预算压力并清理工作区脏目录（对应 3.2-Q1 & 3.6-Q10）**
   - **根因**：`web/src/stores/chatStore.ts` 已达 `3148/3149` 行（仅 1 行余量），任何修复都会触碰门禁红线；同时工作区根目录存在因路径转义错误生成的残留 `.tmp_mamba` 脏目录。
   - **方案**：从 `chatStore.ts` 抽离内聚的引用加载生命周期辅助模块 `chatStoreRefsLifecycle.ts`，清理根目录路径转义脏目录并完善 `.gitignore` 防护。

### 第三优先级（P2 — 下一阶段规划：系统性演进）
6. **门禁分层改革**：将确定性单测/契约回放/核心 smoke 设为日常合入门禁，将 76 题全量新生成与人工 PDF 核读作为 Release Candidate 门禁。
7. **去领域化语义核验**：逐步用轻量本地蕴含/重排契约替换 `kb/` 中针对特定去噪论文句式的硬编码正则守卫，并建立跨学科盲测集。
8. **大文件持续拆解与 SQLite 瘦身**：分阶段拆解 `api/chat_render.py`、`api/reference_ui.py`、`kb/task_runtime.py`，并为 `chat.sqlite3` 增加大轨迹归档压缩与 `VACUUM` 维护工具。

---

## 五、首批高优问题修复实施记录与验证结果（2026-12-03）

本轮已按上述优先级完成 **P0-1、P0-2、P1-1、P1-2、P1-3** 共五组实质性修复，并通过全套门禁校验：

| 编号 | 对应问题 | 修改文件 | 核心改动与效果 | 验证结果 |
|---|---|---|---|---|
| **1. P0-1** | 3.5-Q2：懒加载与初始化期间切换语言漏刷消息竞态 | `web/src/stores/settingsStore.ts`、`web/src/components/chat/useConversationLocaleRefresh.ts`、`web/src/components/layout/AppSider.tsx`、`web/src/pages/ChatPage.tsx`、`web/tests/e2e/citation-shelf-context-pack.spec.ts` | 在 `settingsStore` 记录初始服务端水合基线 `hydratedLocaleKey`；升级 `useConversationLocaleRefresh` 识别挂载前已发生的语言变更；将该 Hook 从懒加载 `ChatPage` 提升至同步外壳 `AppLayout`，彻底消除候选 74 的 `messages_page` 漏刷阻塞。 | Playwright `citation-shelf-context-pack.spec.ts`（含新增 `ChatPage` 挂起期间切换语言用例）与 `first-run-route-loading.spec.ts` 全部通过。 |
| **2. P0-2** | 3.4-Q1：Research Agent 单篇范围召回饥饿、微语料负 IDF 与路由误判 | `kb/agent/runner.py`、`kb/agent/planner.py`、`kb/agent/tools.py`、`kb/retriever.py`、`tests/unit/test_agent_planner.py`、`tests/unit/test_agent_scope.py` | `current_paper` 作用域前置传入 `source_paths=[current_source_path]`；为 `BM25Retriever` 增加 `average_idf <= 0`（1–2 块微语料）时的非负 IDF 兜底；修复 `_balanced_scoped_hits` 在单源块数不足时提前截断 `top_k` 的缺陷；收紧 `planner.py` 对 `benchmark`/`different` 的跨文对比误触发并收敛单篇内部对比意图。 | Agent 与检索全套单测（400+ 用例）及 `validate_research_agent_golden.py` 黄金集校验全部通过。 |
| **3. P1-1** | 3.2-Q3 & 3.7-Q4：三处分叉的 `user_prefs.json` 读写竞态与权限收紧 | `kb/prefs.py`、`api/deps.py`、`kb/user_issue_remote.py`、`kb/config.py`、`api/routers/settings.py`、`tests/unit/test_prefs_atomic_concurrency.py` | 将分散在多模块的非原子/独立锁读写统一到 `kb/prefs.py` 的共享 `PREFS_LOCK`（`RLock`）+ `mkstemp`/`fsync`/`os.replace` 原子替换 + POSIX `0o600` 属主权限保护；`update_settings` 与后台客户端 ID 生成共享同一互斥锁。 | `test_prefs_atomic_concurrency.py`、`test_settings_api.py`、`test_user_issue_store.py` 共 104 项测试全部通过。 |
| **4. P1-2** | 3.2-Q10：FastAPI `lifespan` 启动异常静默吞没黑盒 | `api/main.py`、`tests/unit/test_main_lifespan_logging.py` | 对持久化转换任务对账、远程问题发件箱 Worker 与检索器预热的启动异常补充不含敏感路径/凭据的结构化 `logger.warning` 告警，同时保持 fail-open 启动韧性。 | `test_main_lifespan_logging.py` 单测通过。 |
| **5. P1-3** | 3.2-Q1 & 3.6-Q10：`chatStore.ts` 零余量行数门禁压力与根目录脏产物 | `web/src/stores/chatStoreRefsLifecycle.ts`、`web/src/stores/chatStore.ts`、`.gitignore` | 抽离内聚的引用加载请求序号与语言键生命周期模块，使 `chatStore.ts` 从 `3148/3149` 行降至 `3061/3149` 行（释放 88 行安全余量）；清理根目录下路径转义残留的 `.tmp_mamba` 脏目录并加固 `.gitignore`。 | `check_architecture_budgets.py`、全仓 `ruff check .`、前端 `npm run lint` 与 `npm run build` 全部零错误通过。 |

---

## 六、第二批存储维护、公开限流与零余量模块解耦记录（2026-12-03）

承接首批修复，本轮继续推进了 **SQLite 存储治理、公开部署付费接口限流保护、前后端四大零余量/准零余量核心模块解耦**，全部通过门禁验证：

| 编号 | 对应问题 | 修改/新增文件 | 核心改动与效果 | 验证结果 |
|---|---|---|---|---|
| **6. P1-4** | 3.2-Q5 & 3.7-Q6：SQLite 空间膨胀诊断与安全 `VACUUM` 维护 | `kb/sqlite_maintenance.py`、`kb/maintenance.py`、`api/routers/maintenance.py`、`tests/unit/test_sqlite_maintenance.py` | 新增只读空间碎片画像（`page_size`、`page_count`、`freelist_count`、WAL 旁路与 `reclaimable_bytes` 汇总）并接入 `maintenance_status`；新增 `/api/maintenance/storage` 与 `/api/maintenance/databases/compact`，支持活跃任务阻塞拦截、`dry_run` 预估、可选压缩前快照及 `wal_checkpoint(TRUNCATE)` + `VACUUM` 空间回收。 | `test_sqlite_maintenance.py`、`test_maintenance.py`、`test_maintenance_api.py` 共 24 项通过。 |
| **7. P1-5** | 3.7-Q5：公开免登录部署下付费生成接口防刷限流 | `api/rate_limit.py`、`api/routers/generate.py`、`api/routers/chat.py`、`api/main.py`、`tests/unit/test_generation_rate_limit.py` | 新增线程安全且内存有界（LRU 上限 4096 桶）的客户端 IP 滑动窗口限流器，保护 `/api/generate` 与 `/api/chat/research-agent`；默认豁免已认证管理员与本机回环请求（未显式开启 `KB_TRUST_PROXY_HEADERS` 时忽略伪造 `X-Forwarded-For`），超限返回 `429` 与 `Retry-After` 响应头。 | `test_generation_rate_limit.py`、`test_chat_upload_and_generate_api.py`、`test_api_auth_guard.py` 共 88 项通过。 |
| **8. P2-1** | 3.2-Q1：后端两大零余量核心模块拆解 | `api/library_router_helpers.py`、`api/routers/library.py`、`kb/reference_index_fs.py`、`kb/reference_index.py` | 抽离题录建议标签、安全删除、修复任务归并与参考文献尾部读取/作者年份回退解析逻辑，保持模块属性向后兼容既有测试桩；`library.py` 降至 `8976/9156`（释放 180 行），`reference_index.py` 降至 `4682/4928`（释放 246 行）。 | `test_reference_index.py`、`test_reference_index_quality_gate.py`、`test_library_phase1_api.py` 共 184 项通过。 |
| **9. P2-2** | 3.2-Q1：前端两大准零余量工作区组件拆解 | `web/src/pages/researchNoteEvidenceHealth.tsx`、`web/src/pages/ResearchNotesPage.tsx`、`web/src/components/chat/citeShelfCardModel.ts`、`web/src/components/chat/CiteShelf.tsx` | 抽离研究笔记证据健康状态/差异高亮/基线合并纯函数与文献篮卡片表面/来源轨迹视图模型；`ResearchNotesPage.tsx` 降至 `2693/3003`（释放 310 行），`CiteShelf.tsx` 降至 `2223/2424`（释放 201 行）。 | `check_architecture_budgets.py`、全仓 `ruff check .`、前端 `eslint`/`tsc`/`vite build` 及 Playwright 工作区回归通过。 |

---

## 七、第三批证据漏斗诊断、分层门禁、任务运行时拆解与全量双套件验收记录（2026-12-03）

承接前两批修复，本轮按序完成了 **5 阶段证据漏斗归因工具、双层发布门禁治理、后台任务运行时解耦、降级/回退回答可读性升级，以及全量 Playwright 三套件端到端验收**：

| 编号 | 对应问题 | 修改/新增文件 | 核心改动与效果 | 验证结果 |
|---|---|---|---|---|
| **10. P2-3** | 3.6-Q1 & 3.6-Q8：证据漏斗秒级归因与分层门禁治理 | `kb/evidence_funnel.py`、`tools/research_qa/diagnose_evidence_funnel.py`、`tools/run_tiered_gates.py`、`docs/TIERED_GATES_RUNBOOK.md`、`tests/unit/test_evidence_funnel_and_tiered_gates.py` | 构建覆盖 `corpus_chunks -> raw_retrieval -> scope_and_confidence_gate -> answer_citation_usage -> claim_verification_retention` 的 5 阶段归因引擎与 CLI，精准定位 8 类掉落原因（含全库/作用域 BM25 真实排名）；落地 Tier 1（`pr-fast`，约 21 秒）与 Tier 2（`rc-full`）双层门禁执行器与操作手册。 | `test_evidence_funnel_and_tiered_gates.py` 全部通过，`run_tiered_gates.py --tier tier1` 4/4 步骤 20.68s 绿灯通过。 |
| **11. P2-4** | 3.2-Q1、3.1-Q10 & 3.4-Q9：`task_runtime.py` 解耦与降级/质量回退回答升级 | `kb/task_runtime_refs_precompute.py`、`kb/task_runtime.py`、`kb/agent/tools.py`、`tests/unit/test_agent_answer_presentation.py` | 从 `kb/task_runtime.py` 抽离研究切面均衡、文献篮合成卡片与引用预计算模块，`task_runtime.py` 从 `10491/10529` 降至 `10004/10529`（释放 487 行余量，且零破坏既有测试桩）；重构 `_fallback_grounded_answer` 与 `_fallback_quality_gate_answer`，彻底消除无模型降级时原始 `agent_notes` JSON 泄漏，补齐中英双语边界提示、多源均衡抽样与 `**论文**（章节）` 前缀，并保持断言核验 100% `grounded`（`unsupported_claims = 0`）。 | Agent、研究简报、任务运行时与转换恢复共 226 项单测通过；`check_architecture_budgets.py` 与 `ruff check .` 全部零错误通过。 |
| **12. P0/RC 全量验收** | 3.5-Q2 & 3.6-Q3：候选 74 曾阻塞的前端 `core` 套件与全量回归闭环 | `web/tests/e2e/*`（全量执行验证） | 在合入 `Suspense` 语言刷新竞态修复与前后端大模块解耦后，顺序执行前端静态门禁、生产构建与 Playwright 三套完整回归矩阵，验证引用架、阅读器精确定位、研究笔记、证据矩阵与普通用户公开表面零回归。 | `npm run lint`、`npm run build` 零错误；Playwright `test:e2e:core` **149 passed (2.2m)**、`test:e2e:smoke` **216 passed, 3 skipped (4.0m)**、`test:e2e:public-surface` **4 passed (17.3s)**（总计 **369 passed, 0 failed**）。 |

---

## 八、第四批深层功能盲区挖掘与前后端全栈联动推进记录（2026-12-08）

围绕用户在真实长期科研使用中极易遇到、但此前前后端存在“有能力无入口”或“静默黑盒”的四处高价值盲区，本轮完成了端到端功能、API 与前端交互闭环：

| 编号 | 挖掘出的关键盲区 | 修改/新增文件 | 核心改动与全栈效果 | 验证结果 |
|---|---|---|---|---|
| **13. 跨会话全文与论文记忆检索** | 3.1-Q9：侧边栏搜索此前仅在前端内存过滤最近 80 条未归档会话标题；当积累上百条会话或自动归档后，按历史回答中的指标、术语或绑定论文检索完全命中不到 | `kb/conversation_search.py`、`kb/chat_store.py`、`api/routers/chat.py`、`web/src/api/conversationSearch.ts`、`web/src/components/layout/SidebarConversationSearchPanel.tsx`、`web/src/components/layout/AppSider.tsx` | 后端新增基于 `INSTR(LOWER(...), ?)`（防 `%`/`_` 通配符误匹配、自动跳过在线占位消息、清理内部引用标记）的跨会话检索，覆盖会话标题、绑定论文名与历史消息正文（含自动归档会话），按 `title > source > message` 排序并返回上下文片段；前端侧边栏新增 220ms 防抖记忆命中面板，一键跳转目标历史对话。 | 后端契约单测与 Playwright `fullstack-phase4-features.spec.ts` 通过。 |
| **14. 转换质量隔离页问答期透明披露** | 3.3-Q6：`quality_gate.py` 生成 `docs.json` 字段时漏存 `evidence_unreliable_pages`，且问答命中或锁定 `quality_degraded` 文献时前后端均不提示哪些页因转换损坏被隔离（`evidence_ready=False`），易让用户误以为原文无相关实验 | `kb/converter/quality_gate.py`、`kb/quarantined_page_disclosure.py`、`kb/agent/runner.py`、`kb/agent/source_summary.py`、`kb/task_runtime.py`、`web/src/components/chat/quarantinedPagesNotice.ts`、`web/src/components/chat/AssistantMessageNotices.tsx` | 修复 `index_quality_document_fields` 持久化 `evidence_unreliable_pages`；新增 `collect_excluded_page_sources` 并在 Agent 运行时及 `agent_source_summary` 中透传 `excluded_page_sources`（即使检索 0 命中也对当前锁定文献生效）；前端回答顶部渲染琥珀色透明提示条，列出受影响论文与隔离页码并提供一键前往文献库修复链接。 | `test_ingest_quality_gate.py`、`test_agent_source_summary.py`、新增单测与 E2E 用例全部通过。 |
| **15. 研究笔记一键 BibTeX（`.bib`）配套引文导出** | 3.1-Q1：公开版核心笔记工作区 `ResearchNotesPage` 仅支持导出 Markdown 与 Word，缺少关联论文的 BibTeX 导出，用户在 Overleaf / Zotero 衔接时需手工回溯补齐引文 | `kb/research_note_bibtex.py`、`api/routers/chat.py`、`web/src/pages/researchNoteExportActions.ts`、`web/src/pages/ResearchNotesPage.tsx` | 新增遵守“不代写”产品边界的纯题录导出接口 `/api/chat/research-note/export-bibtex`，自动关联 `LibraryStore` 题录元数据、解析规范文件名兜底、转义特殊字符并生成防冲突确定性 citekey；在单篇笔记底部导出栏与组合证据大纲弹窗同步上线“导出 BibTeX”按钮。 | 新增后端单测、既有 `research-notes-workspace.spec.ts` 与新增 E2E 导出测试全部通过。 |
| **16. 设置页 SQLite 存储健康压缩面板与前端 `429 Retry-After` 友好提示** | 3.7-Q5 & 3.7-Q6：第二批后端已实现 SQLite 空间诊断/安全压缩与生成接口 429 限流，但前端设置面板缺少可视化入口，且 `client.ts` 丢弃了 `Retry-After` 等待秒数响应头 | `web/src/api/client.ts`、`web/src/api/maintenance.ts`、`web/src/components/layout/SettingsStorageMaintenanceCard.tsx`、`web/src/components/layout/SettingsDrawer.tsx`、`web/src/i18n/zh.ts`、`web/src/i18n/en.ts` | `responseError` 自动提取 `429` 的 `Retry-After` 秒数并附加 `(retry after Ns)` 提示；在内部维护设置区新增 `SettingsStorageMaintenanceCard`，零额外挂载请求展示各 SQLite 库磁盘占用与可回收空间，支持一键预估与先快照备份再 `VACUUM` 回收，普通公开构建保持隐藏不泄漏内部接口。 | `api-client.spec.ts`、`settings-api-guidance.spec.ts`、`fullstack-phase4-features.spec.ts` 与 `test:e2e:public-surface` 共 60+ 项 E2E 测试全部通过。 |

---

## 九、第五批导入排版预检、Citekey 证据附录、免 Key 原文直出与门禁可读性推进记录（2026-12-08）

针对学术 PDF 导入前转换退化风险无预警、研究笔记导出正文与 `.bib` 缺少 Citekey 映射、无 API Key/断网状态下无法在对话中检索已建库文献，以及 Agent 质量门禁直接暴露英文下划线错误码四项深层科研痛点，本轮继续完成了全栈端到端落地：

| 编号 | 挖掘出的深层痛点 | 修改/新增文件 | 核心改动与全栈效果 | 验证结果 |
|---|---|---|---|---|
| **17. PDF 导入前排版复杂度毫秒级预检与视觉模型预警** | 3.3-Q1 & 3.3-Q4：此前用户只有耗时转换完双栏/密集公式/扫描版 PDF 后，才在质量中心发现公式或表格退化，导入工作台在未配置独立视觉模型（VL）时无任何前置风险提示 | `kb/pdf_layout_complexity.py`、`api/routers/library.py`、`web/src/api/library.ts`、`web/src/pages/library/libraryPageUtils.ts`、`web/src/pages/library/useLibraryUploadDraftActions.ts`、`web/src/pages/library/LibraryUploadDraftWorkbench.tsx` | 新增基于 PyMuPDF 版面分栏重叠、数学字体/符号密度、图表标题与低文本图像页的毫秒级探针 `inspect_pdf_layout_complexity` 并接入 `/api/library/upload/inspect`；导入工作台即时展示版面特征标签（多栏排版/密集公式/扫描页），当检测到复杂版面且未配置视觉模型时弹出预警条与一键“配置视觉模型”跳转按钮。 | `test_fullstack_phase5_enhancements.py`、`library-metadata-draft.spec.ts` 与 `fullstack-phase5-features.spec.ts` 全部通过。 |
| **18. 研究笔记导出 Markdown/Word 与 `.bib` 1:1 Citekey 证据索引打通** | 3.1-Q1 深化：第四批支持导出 `.bib` 后，导出的 Markdown / Word 笔记仍不含各条摘录对应的 `@citekey` 与定位索引，用户在 Pandoc / Quarto / LaTeX 整理证据时仍需人工逐篇核对哪个摘录对应哪个 citekey | `kb/research_note_bibtex.py`、`api/routers/chat.py`、`web/src/pages/researchNoteExportActions.ts`、`web/src/pages/ResearchNotesPage.tsx` | 抽离共享文献消解核心 `collect_resolved_research_note_sources`，新增 `build_research_note_sources_appendix` 与 `/api/chat/research-note/export-markdown` 并扩展 Word 导出接口，保证附录中的 `[@citekey]` 与 `.bib` 条目 100% 一一对应（仅输出客观文献元数据与原文定位摘录，严守不代写边界）；前端笔记导出栏新增“附带来源与 Citekey 索引”勾选项，覆盖复制、导出 Markdown 与导出 Word。 | 后端 `.bib` / Markdown / `.docx` XML 一致性单测、`research-notes-workspace.spec.ts` 与 `fullstack-phase5-features.spec.ts` 全部通过。 |
| **19. 零 Token / 免 API Key 纯本地原文直出检索对话通道** | 3.4-Q9 & 3.7-Q9：未配置大模型 API Key、Key 额度耗尽或处于纯离线环境时，对话发送按钮此前会被完全拦截跳转设置页，导致本地已转换入库的 PDF 知识库无法在主对话流中直接检索与留痕 | `api/routers/chat.py`、`web/src/api/localEvidenceTurn.ts`、`web/src/components/chat/ChatInput.tsx`、`web/src/pages/ChatPage.tsx` | 新增 `/api/conversations/{conv_id}/local-evidence-turn`，在服务端剥离一切外部模型/联网凭据执行纯本地 BM25/结构化证据检索、多源均衡摘录排版、引用角标校验、隔离页透明披露与 `message_refs` 落库（零外部 Token 消耗）；前端在未配置文本 API Key 时于主发送按钮旁展示“免 Key 检索原文”次级按钮，同时保持主发送按钮引导配置 API Key 的既有交互契约。 | 后端强制拦截 `DeepSeekChat.chat` 零调用单测、`settings-api-guidance.spec.ts` 与 `fullstack-phase5-features.spec.ts` 全部通过。 |
| **20. Agent 质量门禁原因码科研可读性本地化** | 3.4-Q7：Agent 轨迹面板回答质量标签的悬停详情此前直接拼接后端内部 snake_case 原因码（如 `missing_local_citation`、`unsupported_local_claim`、`trace_debug_removed`），对科研用户不够直观 | `web/src/components/chat/agentTraceQualityGate.ts`、`web/src/components/chat/agentTraceSourceStatus.ts`、`web/src/i18n/zh.ts`、`web/src/i18n/en.ts` | 在不传 `labels` 时保留原始透传行为以兼容底层单元测试契约；在传入 `labels` 的 UI 渲染链路中将全部内部质量门禁与引用核验码映射为清晰的中英双语科研提示（如“部分结论超出已检出原文片段支持范围”、“已自动清理内部调试文本”），未知自由文本保持无损回退。 | `agent-trace-actions.spec.ts` 与 `fullstack-phase5-features.spec.ts` 全部通过。 |

---

## 十、第六批真实 31 篇文献语料与在线浏览器端到端评测缺陷清零记录（2026-12-08）

在脱离 Mock 环境、直接针对本地真实 31 篇已转换论文（2,251 个 chunk）/ 33 个真实学术 PDF 与在线 Chromium 浏览器开展多场景端到端实测后，共挖掘并一次性清零 12 项真实长尾缺陷（严守候选 74 四个冻结引用模块不改动与架构行数预算红线）：

| 编号 | 真实语料暴露问题 | 修改文件 | 核心修复与前后量化对比 | 验证结果 |
|---|---|---|---|---|
| **21. 免 Key / 离线跨语种召回与 System-A 角标契约闭合** | 中文免 Key 提问对英文文献库 `0` 命中（RRF 分数与跨语种词项重叠被 `_assess_retrieval_confidence` 误杀）；`local-evidence-turn` 未写 `citation_plan` 导致 `[2]` 误路由为 `[R2]`、篇名硬切、外露 `[Source passage]` 与 `(ref` | `kb/tokenize.py`、`kb/product_query_policy.py`、`kb/agent/runner.py`、`kb/agent/tools.py`、`api/routers/chat.py` | 分词器加入非 ASCII `NFKC` 合字拆解（`light-ﬁeld` -> `light`/`field`）；拆分离线领域词表与泛化词表；`_assess_retrieval_confidence` 纳入 `query_variants` 译后词项并兼容 RRF 正分数；`local-evidence-turn` 注入 `system_b_enabled: False` 的 System-A 引用计划与干净句级摘录。中文跨语种免 Key 检索从 `0` 命中提升至 **`6` 命中（`0.37s`，`support_ratio = 1.0`）**，角标 100% 绑定为 `[1]`。 | 真实 31 篇语料复测、实机浏览器浮窗巡检与 `test_fullstack_phase5_enhancements.py` 全部通过。 |
| **22. 主问答 `401` 熔断、空壳断头恢复、超纲拒答与隔离页竞态消除** | 上游 Key `401` 时重复无意义重试；`evidence_final_gate` 过滤噪声后留下 22 字空标题；问库外 `CRISPR-Cas9` 强塞高光谱论文；`SciAdv-2017` 因 SSE 结束早于 `agent_trace` 落库漏报第 8–9 页隔离提示 | `kb/llm.py`、`kb/source_grounded_fallback.py`、`kb/task_runtime.py`、`kb/agent/runner.py`、`web/src/components/chat/quarantinedPagesNotice.ts`、`web/src/pages/ChatPage.tsx` | `kb/llm.py` 新增真实 SDK `401/403` 45s 熔断缓存并跳过非流式重试与 self-heal；`build_provider_failure_grounded_fallback` 增加显式锚点词重叠门禁（`CRISPR-Cas9` 零重叠时诚实拒答并清空无关 `message_refs`）及空壳后置原文要点恢复；将 `agent_trace` 与 `excluded_page_sources` 提前至 `answer_published` 前落库，并在 `api.text.blocked` 时开放“免 Key 检索原文”按钮。 | `test_task_runtime_answer_contract.py`（85 项）、Tier-1 门禁与真实语料 11 组问答全绿。 |
| **23. 文献列表持久化缓存提速与 PDF 版面探针重标定** | `/api/library/files` 冷进程重扫 31 篇 Markdown 耗时 `2,625ms`；PDF 版面探针对 `32/33`（97%）真实双栏论文建议启用视觉模型，平均耗时 `91.4ms` | `api/library_router_helpers.py`、`api/routers/library.py`、`kb/pdf_layout_complexity.py` | 新增基于 `(md_mtime_ns, md_size, report_mtime_ns, report_size, rules_version)` 自失效的持久化磁盘缓存与并行构建，冷进程缓存命中降至 **`463.7ms`**（热请求 `209.6ms`）；探针改为 6 页跨度抽样并聚焦扫描页/多页高密公式，真实 33 篇 PDF 视觉预警率从 `97%` 精准收敛至 **`18%`（6/33）**，平均耗时降至 **`43.3ms`**。 | 33 篇真实 PDF 基准测试与 `test_fullstack_phase5_enhancements.py` 通过。 |
| **24. BibTeX 复合题录、合字/连字符跨会话检索与跨块重定位** | `["Song K, Bian Y, et al"]` 生成 `k_2025_advances`；截断文件名带 `...`；跨会话搜 `light-field` / `Single-Pixel` 漏检 `ﬁ` 与 `U+2010`；跨标题摘录重定位 `no_match` | `kb/research_note_bibtex.py`、`kb/conversation_search.py`、`kb/research_note_evidence.py` | 拆分复合字符串作者并转写 `others`（生成 `song_2025_advances`），支持无年份 `arXiv` 文件名与回读 Markdown `# H1` 还原完整标题；SQLite 注册 `kb_search_norm` 实现 NFKC + Unicode 连字符检索（4/4 边界用例与实机侧栏检索全中）；重定位器支持剥离前导 Markdown 标题与分段精确重定位。 | 31 篇全库 `.bib` 校验、跨会话检索与实机研究笔记 2/2 准确核查通过。 |
| **25. 存量库引导条自动折叠、防裁切与角标浮窗中文化** | 180px 三步首次引导条在已有 31 篇文献时仍全站霸屏；首条消息顶部裁切；证据胶囊泄漏 `### 证据`；中文界面角标浮窗残留英文句式与 `formi...` 断词 | `web/src/components/layout/FirstRunApiGuide.tsx`、`web/src/components/chat/reader/messageStructuredProvenance.ts`、`web/src/components/chat/citationPopoverLocalization.ts`、`web/src/components/chat/citationPopoverStatusModel.ts`、`kb/evidence_binding.py`、`web/src/styles/chatMessages.css` | 已就绪文献 `>= 2` 或已有有据回答时默认折叠引导条为单行（释放 142px 视口空间且保持新用户首次引导 E2E 100% 兼容）；剥离胶囊标题/列表前缀并按词边界截断；补齐角标浮窗支撑说明中文映射。 | `npm run lint`、`npm run build`、7 套 Playwright E2E（**126 passed**）及 `public-surface`（**4 passed**）全部通过。 |

---

## 十一、第七批接入真实百炼双模型（`qwen-plus` + `qwen3-vl-plus`）后的 33/33 全量转换入库与跨语种综合解答精修记录（2026-12-08）

在接入有效百炼工作空间凭据并同时跑通文本生成（`qwen-plus`）与视觉转换（`qwen3-vl-plus`）后，针对剩余 2 篇待转换经典论文及全量 **33 篇已入库文献（`2,369` 个检索切片）** 执行了 12 组真实大模型 RAG 综合解答与实机浏览器巡检，继续挖掘并清零 6 项仅在真实视觉转换与中英跨语种生成链路中出现的深层缺陷：

| 编号 | 真实双模型实测暴露问题 | 修改文件 | 核心修复与量化效果 | 验证结果 |
|---|---|---|---|---|
| **26. 百炼 `sk-ws-` 前缀识别、UI 保存 Key 优先级与视觉转换 `401` 首错熔断** | 百炼按量工作空间 Key 前缀 `sk-ws-` 未被自动归入 `qwen` provider；`load_settings()` 先读 `.env`/OS 环境变量导致旧失效 Key 覆盖用户在设置页保存的新 Key；视觉转换遇到 `401` 仍连续重试 3 页才开路 | `kb/model_catalog.py`、`kb/config.py`、`api/routers/settings.py`、`kb/converter/vision_circuit_breaker.py` | 支持 `sk-ws-` 自动识别并默认绑定百炼 `compatible-mode/v1`；`user_prefs.json` 中显式保存的文本/视觉 Key 优先于环境变量；`PATCH /api/settings` 即时清理 `401` 熔断缓存；视觉转换 `auth_failed` 首错即熔断。 | `test_settings_api.py`、`test_config_model_selection.py`（共 61 项）及 `/api/settings/test-llm` 文本/视觉双通道实测通过。 |
| **27. 期刊页眉/跨页裸序号与无编号 `APPENDIX:` 后处理修复（达成 `33/33` 全量入库）** | `OE-2020` 第 17 页 OSA 运行页眉与单独成行的 `8.` 粘连导致第 `[8]` 条参考文献丢失（`82/83` 触发质量门禁阻断入库）；`Duarte 2008` 第 9 页 IEEE 杂志方括号页码页眉 `[91] MARCH 2008` 被拆为伪参考文献 `[91]` 导致页锚错位且无编号 `APPENDIX: ...` 被裁除 | `kb/converter/post_processing.py`、`kb/converter/post_references.py` | 识别并清理 OSA/Optica 与 IEEE 杂志方括号页码运行页眉；段落重排对单独成行的裸序号 `8.` / `[8]` 及附录标题前向断段；支持无字母编号的 `APPENDIX: ...` 章节保留并剔除 `[91] MARCH 2008` 伪参考文献。两篇论文 100% 保留全部参考文献（`83/83` 与 `31/31` + 第 9 页完整泊松噪声附录），文献库达成 **`33/33` 转换与索引全就绪（`pending: 0`、`index_ready: 33`）**。 | 166 项 `test_post_processing_*.py` 单测与真实视觉转换入库通过。 |
| **28. 真实中文综合解答的跨语种角标绑定、深读片段对齐与公式列表保护** | 真实 `qwen-plus` 中文回答引用英文文献时：① PDF 连字 `light-ﬁeld`（`U+FB01`）及通用物理/硬件缩写 `DOF`/`MSE`/`APD`/`SLM`/`GAN` 触发跨方法冲突误判；② `verifier.py` 仅做字面词交集且未纳入 `ref_show_snippets`/`ref_snippets` 深读片段，导致 Case 3 中文对比回答被整段降级为 `### 证据`；③ 尾部 `其中 ... [1]` 闭合公式列表中间项被删、`（[1]）` 残留 `（）`、库外拒答首句被删 | `kb/evidence_term_mapping.py`、`kb/evidence_binding.py`、`kb/claim_evidence_runtime.py`、`kb/quoted_source_detail.py`、`kb/agent/verifier.py`、`kb/task_runtime.py` | 全链路接入 `NFKC` + Unicode 连字符归一化与免 Key 页码前缀剥离；扩充通用物理/硬件缩写白名单与中英光学对齐词表；将 `ref_show_snippets`/`ref_snippets` 同步纳入 `_hit_payload`、`evidence_body_surface` 与 `verifier.py`；保护尾部闭合引用的公式枚举项与中英库外缺失声明，自动解包 `（[1]）` 消除空括号。 | 190 项证据绑定/断言校验单测、Tier-1 门禁（4/4，18.07s）、12 组真实大模型 RAG 评测及实机浏览器 `0` 报错验收通过。 |

---

## 十二、第八批转换质量隔离真因清零、百炼思考旗舰适配与跨章节方法深读推进记录（2026-12-09）

围绕真实问答页面暴露的历史转换隔离横幅串扰、增量入库切片状态脱节、百炼 2026 新一代思考模型（`qwen4-max` / `deepseek-v4.1-flash`）接入以及单篇阅读指导停留在图注未追入 `Methods` 正文四大关键点，本轮完成全链路闭环：

| 编号 | 关键问题 | 修改文件 | 核心修复与量化效果 | 验证结果 |
|---|---|---|---|---|
| **29. 增量入库切片质量状态同步与质量扫描器两处误报修复** | ① `ingest.py --incremental` 在 `.en.md` 的 `sha1` 未变时直接复用旧 `db/chunks/<doc_id>.jsonl`，导致质量门禁恢复 `ready` 后切片内旧 `evidence_ready: False` 永久残留；② `_source_page_wrapped_word_damage` 未做 `NFKC` 连字归一化，将 PDF 跨行 `ﬂuores-\ncence`/`ﬁla-\nmentous` 误判为断词缺失；③ `_reference_layout` 未识别 Nature 子刊 `Discussion -> References -> Methods -> References` 标准版式 | `ingest.py`、`kb/converter/quality_repair.py` | `_incremental_chunks_are_usable` 校验 `quality_fields` 与切片 `evidence_ready` 一致性，不一致时强制重写 `.jsonl`；跨行断词检测统一 `NFKC` + 连字符归一化；识别收盘章节后的 `Methods` 后置版式并升级 `CONVERSION_QUALITY_RULES_VERSION = 20`。全库 **33/33 篇论文全部达成 `quality_ready: 33`、`index_ready: 33`、`excluded_chunks: 0`**。 | `test_ingest_quality_gate.py`、`test_converter_quality_gate.py` 与全库 33 篇重索引验证通过。 |
| **30. 全库检索隔离横幅按实际引用文献精准披露 & 显式综述标题防劫持** | 全库检索模式在生成前对 Top-K 全部后台候选切片预填 `excluded_page_sources` 且生成后不重算，导致未被回答引用的后台候选文献污染警告横幅；复合中英提问超过 8 个英文词被截断且遇 `单像素 + 综述` 无条件注入 `NatPhoton-2019` 篇名；转置对比表列切片压制完整指标行 | `kb/quarantined_page_disclosure.py`、`kb/agent/runner.py`、`kb/task_runtime.py`、`kb/product_query_policy.py`、`kb/retrieval_engine.py` | 单篇阅读指导/文献篮范围始终披露所选文献隔离页，全库开放检索仅披露**回答实际引用（或无角标时显式点名）**的文献；复合句保留完整双篇名且显式点名具体综述（如 `12 years on` / `Optics Express`）时不再注入 `NatPhoton-2019`；转置对比表（列为方案、行为指标）优先提升匹配指标的完整 `table_row`。 | `test_fullstack_phase4_enhancements.py`、`test_retrieval_engine_refs_pack.py` 与实机重跑验证通过。 |
| **31. 千问多模态旗舰 `qwen4-max` + 文本 `deepseek-v4.1-flash` 接入与百炼思考链控制** | 百炼通道的 `deepseek-v4.1-flash`、`qwen4-max`、`qwen3.8-max` 默认开启思考链（`reasoning_content`），短辅助调用（翻译/连接测试）易耗尽 `max_tokens` 返回空串，长思考易误触流式首字可见超时，且视觉模型发现列表未纳入原生多模态的 `qwen4-max`/`qwen3.8-max` | `kb/model_catalog.py`、`kb/llm.py`、`kb/converter/llm_worker.py`、`api/routers/settings.py`、`tests/unit/test_llm_multimodal_stream.py` | 目录补齐 `qwen4-max`（多模态视觉首选）、`qwen3.8-max`、`deepseek-v4.1-flash`、`deepseek-v4-pro` 等；百炼视觉调用、短辅助调用（`max_tokens <= 600`）与 `-flash` 档默认发送 `enable_thinking: False`，开启思考的模型接入 `reasoning_content` 流式心跳保活与 `4096` Token 保底。 | 140 项相关单测与 `/api/settings/test-llm` 文本/视觉双通道实测通过。 |
| **32. 单篇阅读指导跨图注追入 `Materials and Methods / Experimental setup` 正文** | 论文将 `## Experimental setup` 作为 `## MATERIALS AND METHODS` 同级兄弟标题时被目标章节过滤误筛，且图注 `"More details are given in Materials and Methods"` 占满槽位未继续追踪方法正文 | `kb/paper_guide_prompting.py`、`kb/paper_guide_retrieval_runtime.py`、`kb/paper_guide_answer_selection.py`、`kb/paper_guide_message_builder.py` | 顺序扫描识别 `Materials and Methods` 物理区间内的同级兄弟小节、消除重复图注占槽，并在命中图注指向 `Materials and Methods` 时自动补入对应方法正文段；`SciAdv-2017` 实验装置问答耗时降至 **`7.22s`** 并一次性答全 DMD/镜头/APD 全部具体型号。 | 新增回归单测、Tier-1 门禁（4/4）与实机浏览器验收通过。 |

---

## 十三、第九批五项深度优化全栈逐个落地记录（2026-12-09）

承接第八批模型与转换质量闭环，本轮按序完成了 **全库同源跨章节双锚点打包、对话极速/深度推演双档模型切换、论文插图内联原图预览与 `qwen4-max` 按需多模态读图、文献篮多篇证据对比矩阵与研究简报真实语料打磨，以及百炼 `qwen3.7-text-rerank` 可选跨术语语义重排** 五项全栈升级：

| 编号 | 落地事项 | 修改/新增文件 | 核心实现与量化效果 | 验证结果 |
|---|---|---|---|---|
| **33. 全库问答同源跨章节双锚点打包** | 复合全库提问（如“某综述如何总结优缺点”或“原理 + 定量指标”）此前每篇论文仅取单一最佳块，易只命中 `Abstract` 优势而漏掉 `Conclusions`/`Limitations` 中的瓶颈论述 | `kb/library_dual_anchor.py`、`kb/task_runtime.py`、`tests/unit/test_library_dual_anchor_and_reasoning_router.py` | 新增 `enrich_library_hits_with_complementary_passages`，在不触碰 4 个冻结引用模块的前提下，对复合提问为 Top 文档自动配对经隔离页校验的互补原文块（`source_passages` + `ref_show_snippets` 同步双锚点），`OE-2020` 实测同时绑定 `Abstract`（第 1 页）与 `9. Conclusions`（第 16 页采集/重建时间瓶颈与无图像传感方向）。 | 单测与真实 33 篇语料 E2E（`14.29s`，5 处精准角标）验证通过。 |
| **34. 对话输入栏“极速直答 / 深度推演”双档模型路由** | 常规检索问答需要低延迟直答（`deepseek-v4.1-flash`），复杂跨文献方法权衡则需要开启思维链深度核对证据（`qwen4-max` / `deepseek-v4-pro`），此前必须在全局设置来回手改模型 | `kb/reasoning_router.py`、`kb/llm.py`、`api/routers/generate.py`、`kb/task_runtime.py`、`web/src/components/chat/useReasoningMode.ts`、`web/src/components/chat/ReasoningModeControl.tsx`、`web/src/components/chat/ChatInput.tsx`、`web/src/components/chat/AssistantStreamingMessage.tsx` | 输入工具栏新增 `极速直答`（`fast`）与 `深度推演`（`deep`）切换按钮（按会话持久化）；`deep` 档保持检索翻译等辅助调用在极速模型上（`< 0.5s`），仅将主回答路由至旗舰思考模型（百炼优先升级 `qwen4-max` + `thinking_budget: 1024`，原生 DeepSeek 升级 `deepseek-v4-pro`）并实时反馈“正在深度推演证据链…”状态。 | 单测、前端 ESLint/构建与真实跨文献对比 E2E（`38.6s` 深度推演严谨区分单方/双方证据）通过。 |
| **35. 论文插图“图文同屏核验”与 `qwen4-max` 按需多模态读图** | 引用气泡命中插图/图注时此前仅显示文字摘录，且单百炼密钥配置不同文本/视觉模型时 `_select_model` 因 `auto_route=False` 未切换到 `vision_model` | `kb/figure_inspection.py`、`api/routers/figures.py`、`api/main.py`、`kb/llm.py`、`kb/task_runtime.py`、`web/src/api/figures.ts`、`web/src/components/chat/CitationFigurePreviewPanel.tsx`、`web/src/components/chat/CitationPopover.tsx` | 融合 `assets/figure_index.json` 与 Markdown 图资产索引实现精确插图消解（`/api/figures/resolve`）与按需多模态核验（`/api/figures/inspect`），修复 `kb/llm.py` `_has_vision_route` 使单密钥下多模态请求 100% 路由至 `qwen4-max`；引用浮窗直接展示论文提取原图缩略图（支持点击放大）与“AI 读图核验”按钮，严格区分【原图视觉结构】与【图注原文核对】。 | `test_figure_inspection.py` 与 `SciAdv-2017` `Fig. 1` 实测（`8.5s` 准确识别 3D 光路全部中继镜与透镜流向）通过。 |
| **36. 文献篮“多篇证据对比矩阵”与“研究简报”真实语料打磨** | 真实光学论文在 `Experimental setup` 小节下描述物理装置时缺少 CS 数据集关键词导致 `dataset_or_experiment` 漏抽，综述 `Challenges` 标题及乱码正则导致 `limitation` 漏抽，中文研究简报混出英文小标题，且 `run_new.ps1` 未默认暴露工作区开关 | `kb/evidence_matrix.py`、`kb/research_brief.py`、`run_new.ps1`、`tests/unit/test_evidence_matrix_optical_and_zh_brief.py` | 补齐光学/物理实验装置信号词与 `Challenges`/`Perspectives` 局限标题识别（清理历史乱码正则），中文简报对齐 `verifier.py` 原生中文小标题契约，`run_new.ps1` 默认开启本地工作区入口；真实 4 篇 SPI 论文实测 **`20/20` 矩阵单元格 100% 填充（`0.69s`）**，中文研究简报 **`8/8` 主张 100% 验证通过（`support_ratio = 1.0`，`6.6s`）**，7 种导出格式全绿。 | 49 项矩阵/简报单测与真实 4 篇文献篮全流程 E2E 通过。 |
| **37. 可选接入百炼 `qwen3.7-text-rerank` 跨术语重排（Fail-Open 无感回退）** | 中英跨术语概念查询（如“无图像目标分类”对应 `"fast 'image-free' detection and classification"`）在纯词面匹配下排序靠后，同时必须严守默认零外部依赖 BM25 基线不变 | `kb/dashscope_reranker.py`、`api/routers/settings.py`、`api/routers/generate.py`、`kb/task_runtime.py`、`tests/unit/test_dashscope_reranker.py` | 基于 `CrossEncoderReranker` 实现显式可选（`dashscope_rerank_enabled` / `KB_DASHSCOPE_RERANK_ENABLED`）的百炼 `/compatible-api/v1/reranks` 适配器：保护顶部精确锚点、自动降权 `References` 参考文献列表块、保序映射原始 BM25 分值包络，且在任何超时/断网/异常时 100% Fail-Open 回退至默认 BM25 顺序。 | 4 项重排契约单测与 33 篇真实语料百炼 `qwen3.7-text-rerank` 在线调用验证通过。 |

---

## 十四、第十批（`v0.1.0-beta.14` 收官）跨学科检索问答压力实测、阅读器原页对照与发版瘦身记录（2026-12-09）

围绕 `v0.1.0-beta.14` 正式发版前的四项重点工程与跨学科检索/问答质量把关，完成了全库压力基准实测与全栈闭环：

| 编号 | 落地事项 | 修改/新增文件 | 核心实现与量化效果 | 验证结果 |
|---|---|---|---|---|
| **38. 解耦 `quality_repair.py` 架构预算并清零弃用/转义警告** | `kb/converter/quality_repair.py` 逼近预算红线（`6,358 / 6,362` 行），且存在 Pillow `getdata()` 弃用警告与 `pdf_to_md.py` `\s` 转义警告 | `kb/converter/quality_repair_planning.py`、`kb/converter/quality_repair.py`、`kb/converter/figure_assets.py`、`pdf_to_md.py` | 抽离转换修复策略与版本规划模块 `quality_repair_planning.py` 并保持原符号兼容导出，`quality_repair.py` 降至 **`5,638 / 6,362` 行**（释放 724 行预算余量）；统一 `get_flattened_data()` 兼容辅助函数与正则双反斜杠转义，全仓 `py_compile` 编译警告清零。 | `111` 项转换质量与图资产单测、`ruff check` 与架构预算门禁全绿。 |
| **39. 全库跨学科检索与在线 RAG 问答压力实测及五类根因精修** | 33 篇跨学科语料（光学/计算机视觉/医学 CT/细胞显微/视觉感知，2,381 块）18 题压力基准暴露：①“非线性激活函数”误触代码意图绕过导致零检索；②“图像/无需重建图像”子串误译；③`single-pixel` 泛化连字符词触发 18 篇伪精确篇名匹配及副标题（`: a review`）失配；④多级 `heading_path` 下 `References` 尾块与短署名头漏网；⑤单篇/双篇点名问答混入无关文献尾块且综述优缺点仅单向命中 | `kb/retrieval_heuristics.py`、`kb/product_query_policy.py`、`kb/retrieval_engine.py`、`kb/library_dual_anchor.py`、`kb/dashscope_reranker.py`、`tests/unit/test_cross_disciplinary_retrieval_precision.py` | 逐一修复上述五处检索与聚焦根因并放开 `qwen3.7-text-rerank` 顶部候选重排：18 题跨学科压力集上 **纯 BM25 `Top-1` 由 `66.67%` 跃升至 `94.44%`（`MRR 0.7427 -> 0.9722`，文档召回率与核心证据词覆盖率均达 `100.00%`）**；**开启 `qwen3.7-text-rerank` 后 `Top-1` 达 `100.00%`（`18/18`，`MRR = 1.0000`）**；8 组真实 `deepseek-v4.1-flash` 端到端问答全部消除零命中、参考文献尾块污染与假前提干扰项。 | 新增 6 项跨学科检索精度单测、既有 47 项检索单测及冻结 BM25 用户旅程基线门禁全绿。 |
| **40. 设置页开放 `qwen3.7-text-rerank` 开关与前端重组件按需拆包** | 跨术语语义重排此前仅支持环境变量/API 切换，且 `ChatPage` 静态打入设置抽屉与多模态工作区弹窗导致主包偏大 | `web/src/api/settings.ts`、`web/src/stores/settingsStore.ts`、`web/src/components/layout/SettingsDrawer.tsx`、`web/src/components/layout/AppSider.tsx`、`web/src/pages/ChatPage.tsx`、`web/src/components/chat/MessageList.tsx`、`web/vite.config.ts` | 设置抽屉检索增强区新增“百炼语义重排（`qwen3.7-text-rerank`）”持久化开关（清楚标注默认 BM25 与异常无感回退）；将 `SettingsDrawer`、`PaperGuideReaderDrawer` 及各工作区弹窗全部改为 `lazy()` 按需分包并拆分 `@ant-design/icons-svg`，`ChatPage.js` 缩减 **`77.0 kB`**（`477.11 -> 400.10 kB`），`index.js` 缩减 **`38.3 kB`**，零循环分包警告。 | `npm run lint`（0 警告 0 错误）与 `npm run build` 验证通过。 |
| **41. 阅读器结构化块一键追问/`qwen4-max` 读图与原 PDF 页对照预览** | 阅读器内插图、表格、公式块此前仅支持加入文献篮/笔记，缺少一键追问与直接核对原 PDF 排版/矢量图细节的能力，且受保护 CSS 与 `MarkdownRenderer.tsx` 预算严苛 | `kb/figure_inspection.py`、`api/routers/figures.py`、`web/src/api/figures.ts`、`web/src/styles/readerPagePreview.css`、`web/src/components/chat/reader/ReaderBlockInspectorModal.tsx`、`web/src/components/chat/useReaderStructuredBlockActions.ts`、`web/src/components/chat/reader/PaperGuideReaderPanel.tsx`、`web/src/components/chat/PaperGuideReaderDrawer.tsx`、`tests/unit/test_pdf_page_preview_api.py`、`web/tests/e2e/reader-regression.spec.ts` | 后端新增带根目录安全边界与 LRU 缓存的 `/api/figures/page-info` 与 `/api/figures/page-render`（PyMuPDF 原页渲染）；前端在不改动受保护 CSS 与 `MarkdownRenderer.tsx` 的前提下，为阅读器插图/表格/公式块注入“AI 读图/追问”与“原 PDF 页”动作条及顶部工具栏入口，支持 **原 PDF 页（`160/240 DPI` 缩放 + 键盘/按钮翻页）与提取 Markdown 同屏对照**、按需 `qwen4-max` 读图核验与一键送入对话追问。 | 25 项后端接口与鉴权单测 + 32 项 `reader-regression.spec.ts` Playwright E2E 全绿。 |

---

## 十五、第十一批五大高杠杆建议全栈逐个落地记录（2026-12-10）

对照《[Pi_zaya 下一阶段 7 大维度 × 10 条（共 70 条）优化路线与推进台账](NEXT_STAGE_70_OPTIMIZATIONS_20261210.md)》中的 Top 5 最高杠杆优先组合，本轮按序完成了 **原 PDF 页证据几何高亮与图表钉住对照、表格表头联合索引 + 自建缩写词典 + 父子块上下文聚合、数值—实验前提同源核验与跨文献证据不对称披露、质量中心原 PDF 问题页同屏验收台与跨页长表格缝合、三大零余量 CSS 模块化拆解 + Windows DPAPI 密钥加密 + CI Node 24 升级** 五大闭环：

| 编号 | 落地事项 | 修改/新增文件 | 核心实现与量化效果 | 验证结果 |
|---|---|---|---|---|
| **42. 原 PDF 页“证据几何高亮框”与阅读器“图表/公式钉住（Pin）对照”** | 原 PDF 页预览此前仅能翻到整页位图，双栏高密度排版下仍需肉眼寻找证据行；阅读器看正文讨论 `Fig. 1` / `Table 2` 时需反复上下滚动 | `kb/figure_inspection.py`、`api/routers/figures.py`、`web/src/api/figures.ts`、`web/src/components/chat/reader/ReaderBlockInspectorModal.tsx`、`web/src/components/chat/reader/ReaderPinnedBlockDock.tsx`、`web/src/components/chat/useReaderStructuredBlockActions.ts`、`web/src/components/chat/reader/PaperGuideReaderPanel.tsx`、`web/src/components/chat/PaperGuideReaderDrawer.tsx`、`web/src/styles/readerPagePreview.css`、`tests/unit/test_pdf_page_preview_api.py`、`web/tests/e2e/reader-regression.spec.ts` | 后端基于 PyMuPDF `search_for` + 词块覆盖回退 + `Fig./Table/Eq.` 结构锚点返回 `[0..1]` 归一化 `highlight_boxes` 及按 `<!-- kb_page: N -->` 切片的当前页 Markdown；前端在原 PDF 页叠加可开关的琥珀色几何高亮层（`160/240 DPI` 自适应对齐），并在阅读器顶部新增吸顶 `ReaderPinnedBlockDock`（克隆预览净化 `id`/`data-testid`/`data-kb-*` 保持定位器 100% 唯一）。 | `test_pdf_page_preview_api.py` 与 `reader-regression.spec.ts` Playwright E2E 全绿。 |
| **43. 表格表头联合索引、文献库自建缩写词典与父子上下文聚合** | 题注位于表格下方或未挂载时易丢失表义，超长表格硬切丢失表头；跨学科缩写（`FLIM`/`OCTA`/`CS-MRI`）缺乏自动展开；短公式/指代子块脱离前置变量定义段 | `kb/acronym_glossary.py`、`kb/table_index.py`、`kb/chunking.py`、`kb/retriever.py`、`kb/product_query_policy.py`、`kb/library_dual_anchor.py`、`tests/unit/test_table_acronym_parent_context.py` | 非回溯扫描全库 2,381 块实时发现 **200 组学术缩写定义对（耗时 `104.3ms`）** 并接入 RRF 双向同义扩展（严守 `product_query_policy` 模块边界）；`table_index` 自动推断紧邻题注并携带 `table_headers`，`chunking` 超长表格分片逐块重复表头；`library_dual_anchor` 为表格补入同节讨论段、为短/指代/公式子块聚合前置定义段。 | 40 项检索/分块/边界单测与 `run_retrieval_eval.py --dry-run --fail-on-quality` 全绿。 |
| **44. 数值—实验前提同源核验器与跨文献证据不对称披露** | 传统词项重叠核验难以拦截篡改数值或把数据集 A / 采样率 A 的指标张冠李戴到条件 B；跨论文对比当一方检出片段未报告某指标时需防止模型凭记忆脑补 | `kb/numeric_condition_guard.py`、`kb/agent/verifier.py`、`kb/rag.py`、`kb/task_runtime.py`、`web/src/components/chat/agentTraceQualityGate.ts`、`web/src/i18n/zh.ts`、`web/src/i18n/en.ts`、`tests/unit/test_numeric_condition_and_asymmetry.py` | `check_claim_numeric_and_condition_support` 核验带角标主张的显式测量值（支持同量纲换算如 `0.12 μm <-> 120 nm`、`0.039 s <-> 39 ms` 与成对差值汇总）并检测跨数据集/采样率子句错配（`numeric_value_mismatch` / `numeric_condition_mismatch`）；`build_cross_paper_evidence_asymmetry_block` 自动识别 11 类核心指标跨文献覆盖不对称并注入诚实披露护栏。 | 45 项核验器单测、`research_qa_grounded_replay_v1`（`6/6`）与 `reviewed_replay`（`5/5`）全部 `1.0` 通过。 |
| **45. 跨页长表格自动缝合与文献库质量中心原 PDF 页同屏验收台** | 跨页续表在次页缺失表头时首行数据易被误作伪表头且拆成孤立无编号表，次页顶新表题注还易跨页反向误绑；质量中心问题页缺少原 PDF 与提取 Markdown 的同屏核查入口 | `kb/converter/tables.py`、`kb/source_blocks.py`、`kb/table_index.py`、`web/src/pages/library/LibraryQualityPageCompareModal.tsx`、`web/src/pages/library/LibraryQualityPageCompareModal.css`、`web/src/pages/library/LibraryFileQualityLine.tsx`、`web/src/pages/library/LibraryFileActions.tsx`、`web/src/pages/library/LibraryFileRow.tsx`、`web/src/pages/LibraryPage.tsx`、`tests/unit/test_cross_page_table_stitching.py`、`web/tests/e2e/library-quality-hidden.spec.ts` | 在 100% 保留 `<!-- kb_page: N -->` 页码标记的前提下，阻断跨页题注误绑、自动为无表头续表补齐父表头并在 `build_table_index_payload` 缝合为单一跨页逻辑表（同时兼容存量未重转 `.md` 重索引救援）；文献库新增“原页对照”同屏验收弹窗，支持问题页快捷芯片跳转、`160/240 DPI` 缩放与原位触发定点修复。 | 36 项表格后处理与拼接单测 + `library-quality-hidden.spec.ts` Playwright E2E 全绿。 |
| **46. 三大零余量 CSS 模块化拆解、Windows DPAPI 本地密钥加密与 CI 告警清零** | `index.css`、`citeShelf.css`、`library.css` 均处于 `0` 行预算余量锁死状态；`user_prefs.json` 中 API Key 为明文落盘；GitHub Actions `upload-artifact@v4` 触发 Node 20 弃用告警 | `web/src/styles/index.css`、`web/src/styles/evidenceWorkspaces.css`、`web/src/styles/citeShelf.css`、`web/src/styles/citeShelfItems.css`、`web/src/styles/library.css`、`web/src/styles/settingsAndLibraryResponsive.css`、`web/src/main.tsx`、`kb/dpapi_secrets.py`、`kb/prefs.py`、`.github/workflows/ci.yml`、`.github/workflows/release-windows.yml`、`tests/unit/test_dpapi_prefs.py` | 按原始级联顺序无损拆出 3 个独立样式模块，使 `index.css`（`6047/6591`）、`citeShelf.css`（`2218/2713`）、`library.css`（`1811/2479`）分别释放 **544、495、668 行**预算余量；`kb/prefs.py` 接入零第三方依赖 Windows `Crypt32` DPAPI 加密（`dpapi:v1:<base64>`，兼容旧明文与 Linux CI）；CI 与 Windows 发版流水线升级至 `actions/upload-artifact@v7`（Node 24）。 | 18 项凭据/发版基建单测、架构预算门禁与 Vite 生产打包全部通过。 |

---

## 十六、第十二批（`v0.1.0-beta.15` 正式发版）五大工程闭环落地记录（2026-12-10）

承接第十一批高杠杆基建并推进 `v0.1.0-beta.15` 正式发版，本轮按序完成了 **阅读器沉浸式划词原页直达与文内 `[12]` 悬停在库跳读、大表格确定性极值差值预计算与公式变量符号表抽取、证据对比矩阵学科维度模板与单元格原 PDF 页几何高亮、阅读器目录引用热度 + 实时物理 PDF 页码同步 + 待核对主张一键定位复核、以及流式未闭合公式防闪烁 + 损坏/加密 PDF 毫秒级拦截 + 本地脱敏工作区安全备份** 五大工程闭环（至此《70 条优化路线》已累计落地 **23 条核心项**）：

| 编号 | 落地事项 | 修改/新增文件 | 核心实现与量化效果 | 验证结果 |
|---|---|---|---|---|
| **47. 阅读器划词直达原 PDF 页与文内 `[12]` 参考文献悬停预览跳读** | 阅读器划选文本后此前无法一键核对原 PDF 页，且阅读正文角标 `[12]` 时需滚到文末查参考文献且不知该文是否已在本地库内 | `api/routers/references.py`、`web/src/components/chat/reader/useReaderInlineCitationHover.ts`、`web/src/components/chat/citationPopoverFrameModel.ts`、`web/src/components/chat/reader/PaperGuideReaderPanel.tsx`、`web/src/components/chat/PaperGuideReaderDrawer.tsx`、`tests/unit/test_reader_reference_library_match.py` | `references.py` 单次批量预加载 `list_citation_records` 为所有文内引用附加 `library_match_status` / `library_match_path`；前端在不增加 `MarkdownRenderer.tsx` 行数的前提下实现 130ms 意图悬停浮窗（显示“已在本地文献库”徽章与一键切入该篇全文）及划词/高亮气泡“原 PDF 页”几何高亮直达。 | `test_reader_reference_library_match.py` 与 `reader-regression.spec.ts` Playwright E2E 全绿。 |
| **48. 大表格确定性极值差值预计算与公式变量符号表抽取** | 大模型直接心算多行实验表差值/排名偶发算术失误；公式块单独检出时缺少紧邻前后文的符号物理含义说明 | `kb/table_math_grounding.py`、`kb/rag.py`、`kb/task_runtime.py`、`tests/unit/test_table_math_grounding.py` | `build_deterministic_table_stats_block` 解析 `table_metric` 与原始管道表、推断升降方向（`↑/↓`）并在 Python 侧确定性算出 `1st`、`2nd`、精确 `Δ` 与百分比；`build_equation_symbol_legend_block` 从检出块与本地 `.md` 邻域（`±12` 行）抽取中英文 `($symbol$, 含义, [cite, p.N])` 图例并写入 `AgentTrace`。 | 8 项表格算术/符号抽取与 RAG 提示词质量单测全部通过。 |
| **49. 证据对比矩阵学科维度模板与单元格原 PDF 页几何高亮直达** | 不同学科关注的对比列差异大（如光学关注波长/调制器/采样率/探测器，生物医学关注样本队列/成像模态/特异性），且矩阵单元格缺少原 PDF 页几何复核 | `kb/evidence_matrix.py`、`web/src/components/chat/evidenceMatrixTemplates.ts`、`web/src/components/chat/EvidenceMatrixWorkspace.tsx`、`web/src/styles/evidenceMatrixEnhancements.css`、`tests/unit/test_evidence_matrix_optical_and_zh_brief.py`、`web/tests/e2e/evidence-matrix-workspace.spec.ts` | 零 SQLite Schema 改动支持按列焦点词（`[维度焦点 \| field: ...]`）定向 BM25 检索与抽槽打分；前端内置通用、光学成像、机器学习/视觉、生物医学四套模板并支持保存自定义 5 列模板，每个单元格支持一键打开对应原 PDF 页琥珀框高亮复核（普通下载版继续按发版契约隐藏该内部工作区）。 | 3 项学科矩阵单测 + `evidence-matrix-workspace.spec.ts` Playwright E2E 全绿。 |
| **50. 阅读器目录引用热度、实时物理 PDF 页码同步与待核对主张跳转** | 长论文阅读缺少章节证据分布视图与当前物理 PDF 页码感知；`AgentTrace` 待核对主张缺少一键回跳原文入口，且 `MessageList.tsx` 仅剩 7 行预算余量 | `web/src/components/chat/reader/useReaderPageSync.ts`、`web/src/components/chat/reader/ReaderPageSyncWidget.tsx`、`web/src/components/chat/reader/useReaderOutline.ts`、`web/src/components/chat/reader/ReaderOutlinePanel.tsx`、`web/src/components/chat/AgentUnsupportedClaims.tsx`、`web/src/components/chat/AgentSourceSummaryPanel.tsx`、`web/src/styles/readerToolbarSync.css` | 零改动 `MessageList.tsx`：目录大纲自动统计并展示当前回答与高亮片段的章节引用热度角标；阅读器工具栏实时同步滚动所处的物理 PDF 页码 `P{N} / {M}` 并支持输入秒跳；`AgentUnsupportedClaims` 新增“定位复核”按钮一键打开对应引用原文段。 | `reader-regression.spec.ts` 与 `agent-trace-actions.spec.ts` Playwright E2E 全绿。 |
| **51. 流式未闭合公式防闪烁、损坏/加密 PDF 毫秒级拦截与本地脱敏安全备份** | 流式输出半截 `$$...` 时易闪烁报错；加密或半截损坏 PDF 入队浪费后台算力；普通用户需要一键安全备份工作区且不能泄露本机 DPAPI 密钥 | `web/src/components/chat/streamingMathStabilizer.ts`、`web/src/components/chat/AssistantStreamingMessage.tsx`、`kb/pdf_guard.py`、`api/upload_limits.py`、`web/src/pages/library/uploadPdfValidation.ts`、`kb/workspace_backup.py`、`api/routers/settings.py`、`web/src/components/layout/SettingsDrawer.tsx`、`tests/unit/test_workspace_backup_and_pdf_guard.py`、`web/tests/e2e/batch12-stability-and-backup.spec.ts` | `stabilizeStreamingMarkdownMath` 对未闭合 `$$`/`\[`/`$` 平滑占位、闭合瞬间无闪烁渲染；前后端双层毫秒级拦截密码锁死与截断损坏 PDF（放行出版商仅所有者权限 PDF）；设置页新增“导出安全备份 (.zip)”，基于 SQLite 在线备份快照数据库并 100% 剥离 API Key 与 `dpapi:v1:*` 密文。 | `test_workspace_backup_and_pdf_guard.py` 与 `batch12-stability-and-backup.spec.ts` 全绿。 |

---

## 十七、第十三批检索去噪 · 公式定向深读 · 并列极值 · 约束守护 · 存储瘦身五项深水区收口记录（2026-12-10）

基于本地真实 **33 篇跨学科文献库（2,381 块）** 与真实累积 **`1.01 GB` `chat.sqlite3`** 的实测深挖诊断，本轮按序攻克了检索、问答约束与长期存储稳定性的五项深水区边界问题（默认及全库检索继续保持 BM25；可选本地稀疏+稠密混合检索仅在显式开启且限定选中论文/文献篮范围时生效）：

| 编号 | 落地事项 | 修改/新增文件 | 核心实现与量化效果 | 验证结果 |
|---|---|---|---|---|
| **52. 非指标与排除性能类问句的 `table_metric` 短块抑制与章节纠偏** | `table_metric` 合成短块（~18 词）同时命中多个模型缩写时 BM25 长度归一化得分虚高，在问“方法原理/场景表示/不展开性能”时反客为主挤占正文 | `kb/retriever.py`、`kb/product_query_policy.py`、`kb/retrieval_engine.py`、`tests/unit/test_answer_constraint_guard.py` | 区分定量指标/极值问句与概念/公式/显式排除性能问句（`query_prefers_prose_over_table_metrics` / `query_excludes_table_metrics`），自动对 `table_metric`/`table_row` 降权、解除非表格意图下的 `structured_evidence_locked` 锁定并将 `Abstract/Method` 正文排在实验结果节之前；拆分 `SCINeRF`/`SCIGS` 单篇扩展避免单篇提问误拉另一篇。 | 103 项检索单测与 33 篇实测 `SCINeRF vs SCIGS` 正文场景表示召回全绿。 |
| **53. 无编号公式问句定向深读合并与跨论文符号字典防串扰** | 用户不记公式编号直接问“某论文前向成像公式与变量物理含义”时此前只命中摘要块，且符号字典无差别扫描低分尾部文献导致异源符号串扰 | `kb/retrieval_engine.py`、`kb/table_math_grounding.py`、`tests/unit/test_table_math_grounding.py` | `_deep_read_md_for_context` 对无编号公式问句定向提权含 `$$`/`\tag` 的 `Method/Formation` 块并自动拼接紧邻 `where / 其中` 变量定义段；`build_equation_symbol_legend_block` 过滤 `<18%` 顶部分值的尾部文献并锁定点名目标论文，同时支持含义中嵌套 `$i^{th}$` 等行内数学表达。 | 实测 `SCINeRF` 自动定位第 4 页 `3.2 Image Formation Model` 并精准提取 9 个核心符号、零跨篇污染。 |
| **54. 表格确定性极值预计算支持 `Tied 1st` 并列识别与真实次高值差值** | 原表中存在并列第一（如 SIDD `Baseline` 与 `NAFNet` 同为 `40.30 dB`）时，按排序下标取第 2 项会误把并列冠军当成次高（`Δ = 0`），掩盖真实第二梯队模型 | `kb/table_math_grounding.py`、`tests/unit/test_table_math_grounding.py` | `_summarize_metric_entries` 对 `higher`/`lower` 双向支持 `1e-9` 容差并列聚合（`Tied 1st = A & B`）并自动向下寻找第一个不同数值的 `next-highest / next-lowest (runner-up)` 计算真实 `Δ` 与相对百分比。 | 实测 `ECCV-2022` SIDD 表精准输出 `Tied 1st = Baseline & NAFNet (40.30)` 及真实次高 `Restormer (40.02, Δ = +0.28 dB)`。 |
| **55. 严格篇幅上限与负向排除话题的双端约束守护** | 用户设定“压缩成两句 / 100 字以内 / 不展开位姿或性能”时，术语规范化前置套话（含悬空指代“该方法将…”）与后置 `已核对的原文要点：` 摘录易打破篇幅与禁谈约束 | `kb/answer_constraint_guard.py`、`kb/rag.py`、`kb/task_runtime.py`、`kb/generation_answer_finalize_runtime.py`、`tests/unit/test_answer_constraint_guard.py` | 在不增长任何冻结文件（`generation_answer_finalize_runtime.py` 保持 `10704/10721`）的前提下：提示词侧在排除性能时跳过 `TableStats` 注入并附加 `STRICT USER OUTPUT CONSTRAINTS`；终态收口侧在激活强约束时剥离冗余前置套话与违禁指标尾巴、消除跨方法悬空“该方法”指代并守住句数上限与角标完整性。 | 230 项终态单测全绿；`deepseek-v4.1-flash` 实测两句约束问答输出 **58 字**、双角标精准且零违禁内容。 |
| **56. `chat.sqlite3` 渲染缓存安全清理、紧凑备份与历史消息轻量读取** | 长期累积后 `chat.sqlite3` 达 `1.01 GB`（其中约 `410 MB` 为可按需重建的 `render_cache` 与 `rendered_payload_json`），拖慢每轮历史加载、容量体检与备份导出 | `kb/sqlite_maintenance.py`、`kb/workspace_backup.py`、`kb/chat_store.py`、`kb/task_runtime.py`、`api/routers/settings.py`、`api/routers/maintenance.py`、`web/src/api/settings.ts`、`web/src/components/layout/SettingsDrawer.tsx`、`tests/unit/test_workspace_backup_and_pdf_guard.py` | ① `ChatStore.get_messages(..., include_meta=False)` 供对话历史构建跳过大字段解析，实测大体积会话读取提速 **`5.3x`**（`22.7ms -> 4.3ms`）；② 容量体检采用有界采样 + 文件签名缓存，在 `1.01 GB` 库上从 `5.26s` 降至 **冷启动 `262.8ms` / 热缓存 `14.1ms`**；③ 工作区安全备份默认在临时快照上剥离临时渲染缓存并 `VACUUM` 流式入包；④ 设置抽屉开放一键“清理缓存并瘦身”入口。 | 后端存储单测与 `batch12-stability-and-backup.spec.ts` Playwright E2E 全绿。 |

---

## 十八、第十四批全项目用户界面“去管线化与去冗余展示”专项清理记录（2026-12-10）

围绕普通科研用户真实阅读与问答体验，对对话气泡通知条、回答正文/复制文本、参考来源抽屉（`RefsPanel`）、引用悬停浮窗（`CitationPopover`）、阅读器顶部工具栏及侧栏检索预览进行了全项目逐屏审计，将不应暴露给用户的内部管线诊断、误报横幅、机械拼接尾巴与乱码全部从前台展示中剥离，同时 100% 保留可追溯证据核对能力：

| 编号 | 清理界面与痛点 | 修改/新增文件 | 核心清理措施与用户体验改进 | 验证结果 |
|---|---|---|---|---|
| **57. 消除全文库问答误报“隔离页黄色警告”与内部“检索置信度较低”诊断框** | 全文库（`library`）提问时，`collect_excluded_page_sources` 此前无条件并入文献篮持久化条目（`selected_research_context`）及回答生成前的候选池，导致问 `Duarte 2008` + `OE 2020` 时误弹 `NatPhoton-2019` / `SciAdv-2017` 黄色隔离警告；同时回答上方直接弹出“检索置信度较低 / 原因：…”内部引擎诊断框 | `kb/quarantined_page_disclosure.py`、`kb/agent/runner.py`、`web/src/components/chat/AssistantMessageNotices.tsx`、`tests/unit/test_fullstack_phase4_enhancements.py` | 仅在显式单篇（`current_paper`）或显式限定文献篮范围（`selected_sources` 等）时纳入对应上下文文献，全文库模式严格只对**已完成回答实际引用的文献**（或显式点名且零引用的目标文献）披露隔离页；普通用户界面隐藏 `showLowConfidence` 内部诊断框，并将兜底错误提示中的 `See agent_trace.errors for details.` 替换为自然中英文提示。 | `test_fullstack_phase4_enhancements.py` 新增持久化文献篮与候选池隔离回归单测全绿。 |
| **58. 剥离回答末尾机械拼接 `已核对的原文要点：` / `Source-grounded detail:` 尾巴、重复前置摘要壳与原始内部标记** | 历史及部分兜底回答末尾机械拼接英文原文摘录 `已核对的原文要点：...` / `Source-grounded detail:...`（与角标卡片重复甚至混入指标表短块），偶发叠加 `论文摘要的核心主张是：...` 重复前置壳、英文 `**Limits：**` 标签或未解析 `[[CITE:s...:4]]` / `<!-- kb_page: N -->` | `web/src/components/chat/userFacingAnswerClean.ts`、`web/src/components/chat/messageRenderPacket.ts` | 在渲染与复制统一出口 `cleanAssistantAnswerPresentationText` 接入呈现层净化器：自动剥离机械拼接的 `已核对的原文要点` / `Source-grounded detail` 段落及前置分隔线，**智能抢救仅出现在尾巴或冗余前置壳中的唯一引用角标**并精准挂载回对应正文段落/列表项；自动折叠重复单句前置壳、转化未解析 `[[CITE:...]]`、剔除 `kb_page` 注释并将中文语境下的 `**Limits：**` 统一为 `**证据边界：**`。 | 后端 11 组既有 Python 终态单测零改动全绿，`public-surface.spec.ts` 生产构建 E2E 验证通过。 |
| **59. 隐藏 `RefsPanel` 空状态后端过滤术语与 `CitationPopover` 内部绑定诊断条** | 当参考定位卡片被过滤为空时，普通用户仍会看到一个空的“参考来源”折叠框，点开后显示“后端在焦点过滤/语义筛选后没有保留…”等内部管线术语；引用悬停卡片偶发渲染 `citation-popover-flow` 流程套话、分词重叠词（`bindingOverlapText`）与绑定原因 | `web/src/components/refs/RefsPanel.tsx`、`web/src/components/chat/CitationPopover.tsx`、`web/src/i18n/zh.ts`、`web/src/i18n/en.ts` | 普通用户构建下若 `RefsPanel` 无可展示卡片且非加载中则直接不渲染空折叠栏，同时将中英文文案去管线化；`CitationPopover` 将流程条、绑定状态/重叠词及内部卡片评分统一收敛至 `internalDebugBrowserEnabled()`，普通用户悬停直达标题、位置、原文摘录与“打开核对 / 加入文献篮”。 | `public-surface.spec.ts`、`refs-panel-regression.spec.ts` 与 `agent-trace-actions.spec.ts` 全绿。 |
| **60. 精简阅读器顶部工具栏内部定位胶囊并修复上下文/侧栏预览乱码与内部后缀** | 阅读器抽屉顶部工具栏对普通用户展示了 `证据定位 / 短语精确命中 / 已找到锚点 / 回退证据` 等内部定位引擎状态胶囊与冗余 `{n} 字符` 徽标；`messageTraceUtils.ts` 存在 `' 路 '` 分隔符乱码，侧栏全文检索摘要可能透出 `.en.md` 后缀与原始标记 | `web/src/components/chat/reader/PaperGuideReaderPanel.tsx`、`web/src/components/chat/messageTraceUtils.ts`、`web/src/components/layout/SidebarConversationSearchPanel.tsx` | 普通用户界面隐藏阅读器定位诊断胶囊、状态码、回退决策条与工具栏选区字符计数，仅保留章节位置、`定位证据`、`原 PDF 页`、`P{N}/{M}` 页码同步、`目录`、`标记` 等清爽阅读控件；修复 `' 路 '` -> `' · '` 分隔符并净化侧栏会话检索结果的 `.en.md` 后缀与原始标记。 | `public-surface.spec.ts` 与 `reader-regression.spec.ts` 全绿。 |

---

## 十九、第十五批阅读器内嵌原 PDF / 同屏对照 · 跨论文图表并排对比板 · 文献题录元数据巡检补全 · 双层缓存提速四大升级落地记录（2026-12-11）

严守“本地文献精读 + 可追溯证据查找、定位、对比、核验与整理”产品边界（默认及全库检索保持 BM25，可选本地稀疏+稠密混合检索继续保持显式开启且仅限选中论文/文献篮范围），本轮按序完成了第十四批总结提出的四大高价值全栈升级：

| 编号 | 落地事项 | 修改/新增文件 | 核心实现与量化效果 | 验证结果 |
|---|---|---|---|---|
| **61. 阅读器内嵌“Markdown / 原 PDF / 同屏对照”三视图切换** | 阅读器抽屉/页面此前以 Markdown 为单一主视图、需弹窗核对原 PDF 页，连续精读多页推导公式与复杂光路图时不够顺滑 | `web/src/components/chat/reader/ReaderInlinePdfPane.tsx`、`web/src/styles/readerInlinePdfView.css`、`web/src/components/chat/reader/PaperGuideReaderPanel.tsx`、`web/src/components/chat/PaperGuideReaderDrawer.tsx` | 在不改动受保护 `MarkdownRenderer.tsx`（保持 `2625/2643` 行）的前提下，阅读器工具栏新增 **Markdown / 原 PDF / 同屏对照** 一键切换：内嵌原 PDF 面板内置 `6` 页 Blob LRU 翻页缓存、`160/240 DPI` 高清缩放、与当前定位页双向同步及琥珀色几何证据高亮框（切至纯 PDF 模式时后台保持 `contentRef` DOM 挂载以确保定位与大纲索引零中断）。 | `batch15-reader-pinboard-metadata.spec.ts` 与 `reader-regression.spec.ts` Playwright E2E 全绿。 |
| **62. 跨论文图表与公式并排比对板（Cross-Paper Figure / Table / Equation Pinboard）** | 原有“钉住对照”仅限单篇阅读会话内临时吸顶，跨论文对比光路图、消融实验表或前向成像公式时缺少并排对照与一键带入对话追问的工作台 | `web/src/stores/compareBoardStore.ts`、`web/src/components/chat/reader/CrossPaperCompareBoardModal.tsx`、`web/src/components/chat/useReaderStructuredBlockActions.ts`、`web/src/components/chat/reader/PaperGuideReaderPanel.tsx`、`web/src/components/chat/PaperGuideReaderDrawer.tsx` | 新增 `localStorage` 持久化的跨论文对比板 Store：阅读器内每个 `Fig.`/`Table`/`Eq.` 均支持一键“加入对比板 / 已在对比板”，工具栏实时显示 `对比板 (N)` 入口；工作台支持按类型筛选（插图/表格/公式）、双列并排/单列宽幅切换、每张卡片直达各自**原 PDF 页几何高亮**或定位原文，并可勾选多篇卡片一键生成带完整溯源头部的跨论文对比追问送入对话框。 | `batch15-reader-pinboard-metadata.spec.ts` E2E 全链路通过。 |
| **63. 文献库题录元数据健康巡检与一键批量补全工作台** | 部分本地 PDF 缺少 `DOI / 作者 / 年份 / 期刊会议` 或残留 `[Unknown Authors]` 占位符，影响文献篮与研究笔记导出 BibTeX 的完整性；且 `api/routers/library.py` 逼近行数预算 | `kb/library_metadata_audit.py`、`api/routers/library_metadata.py`、`api/main.py`、`web/src/api/libraryMetadata.ts`、`web/src/pages/library/LibraryMetadataAuditModal.tsx`、`web/src/pages/LibraryPage.tsx` | 独立挂载 `/api/library/metadata/{audit,enrich,save}`（零增长 `api/routers/library.py`）：自动识别缺失字段与无效占位符，从文件名模式（支持 30+ 顶刊顶会缩写展开）、Markdown 首页标题/署名行（自动剥离角标与机构干扰行）、`arXiv` 编号及内联 DOI 秒级提取本地建议，同时支持有界耗时的联网 Crossref 批量非破坏补全与行内手工修订保存。 | `test_batch15_metadata_and_caches.py` 与 `batch15-reader-pinboard-metadata.spec.ts` 全绿。 |
| **64. 全库分块内存直读复用与阅读器文档双层 LRU 秒开加速** | `agent/tools`、`evidence_matrix`、`research_gap` 等路径此前重复从磁盘读取全部 JSONL 重建 BM25；`/api/references/reader/doc` 每次打开均重解析整篇 Markdown 与参考文献在库匹配，且前端同篇切定位点会卸载重绘整棵 DOM | `kb/retriever_cache.py`、`kb/agent/tools.py`、`kb/evidence_matrix.py`、`kb/research_gap.py`、`api/routers/research_gaps.py`、`kb/reader_doc_cache.py`、`api/routers/references.py`、`web/src/components/chat/reader/useReaderDocument.ts` | ① 新增隔离元数据的 `get_cached_corpus_chunks` 并打通各模块内存复用（保留单测 `monkeypatch` 兼容），33 篇（2,381 块）实测分块获取由 **`887.47ms` 降至 `7.79ms`（提速 `113.9x`）**；② 后端 `reader/doc` 增加基于 `(md, library.sqlite3, references_index)` 文件签名自动失效的 24 篇 LRU 缓存，实测解析响应由 **`880.09ms` 降至 `7.88ms`（提速 `111.7x`）**；③ 前端 `useReaderDocument` 增加 8 篇热缓存，同篇切换引用定位点零 `<Spin />` 闪烁秒跳。 | `test_batch15_metadata_and_caches.py`、`test_agent_scope.py`、`test_evidence_matrix.py` 与 `reader-regression.spec.ts` 全绿。 |

---

## 二十、第十六批（`v0.1.0-beta.16` 正式发版）库内互引图谱 · 全键盘与护眼反色 · 多跳指代与量纲归一化 · 快捷筛选视图落地记录（2026-12-11）

继续对照《[70 条优化路线](NEXT_STAGE_70_OPTIMIZATIONS_20261210.md)》推进深水区能力并正式打包发布 **`v0.1.0-beta.16`**（至此《70 条优化路线》已累计完成 **30 条核心项**）：

| 编号 | 落地事项 | 修改/新增文件 | 核心实现与量化效果 | 验证结果 |
|---|---|---|---|---|
| **65. 本地文献库双向互引溯源图谱与施引原句定位（路线 #6）** | 用户文献库内多篇论文之间存在上下游演进关系（如 `SCIGS 2025 -> SCINeRF 2024`、`LPR 2025 -> OE 2020 / NatPhoton 2019`），此前缺乏库内互引全貌与施引原句定位视图 | `kb/in_library_citation_graph.py`、`api/routers/library_metadata.py`、`web/src/api/libraryMetadata.ts`、`web/src/pages/library/LibraryCitationGraphModal.tsx`、`web/src/pages/LibraryPage.tsx` | 基于 `references_index.json` + `LibraryStore` 执行 DOI 精确匹配与标题相似度匹配，内置**发表年份时序合理性守卫**（阻断老论文误匹配晚年论文）并扫描施引论文 `.en.md` 正文提取首次引用该编号（含 `[2-4]` 区间）的**施引原句、章节标题与物理 PDF 页码**；33 篇真实语料检出 **21 篇关联文献、33 条有向互引链**（热缓存 `6.89ms`），支持点击基石文献筛选与一键进入施引/被引精读。 | `test_batch16_citation_graph_and_followup.py` 与 `batch16-graph-shortcuts-views.spec.ts` 全绿。 |
| **66. 阅读器全键盘科研快捷键与原 PDF 页深色护眼反色（路线 #40、#55）** | 高频核验多处引用证据与连续阅读白底原 PDF 页时，纯鼠标点击与夜间高亮白底容易造成操作疲劳与视觉刺眼 | `web/src/components/chat/reader/useReaderKeyboardShortcuts.ts`、`web/src/components/chat/reader/ReaderInlinePdfPane.tsx`、`web/src/components/chat/reader/ReaderBlockInspectorModal.tsx`、`web/src/components/chat/PaperGuideReaderDrawer.tsx`、`web/src/styles/readerInlinePdfView.css` | 新增自动规避输入框与模态弹窗焦点的阅读器快捷键：`j/k` 上/下一处定位证据、`p` 切换原 PDF 视图、`s` 切换同屏对照、`o` 展开/收起目录、`r` 回跳定位点；内嵌原 PDF 面板与原页检视弹窗同步新增持久化的 **“护眼反色”** 开关，仅对 PDF 页面位图执行 `invert(0.9) hue-rotate(180deg)`，保持同层琥珀色几何证据高亮框原色不失真。 | `batch16-graph-shortcuts-views.spec.ts` Playwright E2E 全绿。 |
| **67. 多跳追问序数/角标/年份指代消解与数学量纲等价扩展（路线 #4、#13）** | 多篇文献回答后的追问（如“刚才那篇 2025 综述”“第二篇文献”“上一轮的 `[3]`”）此前仅盲取上一轮第 1 条命中；带 `$l_1$`/`μm`/`nm`/`\lambda` 的问句存在中英量纲词形隔阂 | `kb/followup_and_unit_policy.py`、`kb/product_query_policy.py`、`kb/task_runtime.py` | `resolve_conversational_followup_hint` 按 `[n]` 引用编号、中英序数（第一/二/三篇、前者/后者）、年份与综述/期刊线索精准消解上一轮去重文献列表；`expand_math_and_unit_equivalents` 对 `$l_1$/$l_2$`、`μm/nm/μs`、`\lambda` 按需补充标准英文/符号等价检索变体，同时保持全部冻结 BM25 基线零偏移。 | `test_batch16_citation_graph_and_followup.py`、`test_product_query_policy_boundary.py` 与冻结 BM25 基线门禁全绿。 |
| **68. 文献库多维组合快捷筛选视图与 `v0.1.0-beta.16` 双语发版（路线 #46）** | 按分类、标签、阅读状态与关键词组合筛选后缺少一键保存复用能力；Batch 13–16 累计成果需打包交付桌面正式版 | `web/src/pages/library/LibrarySavedViewsBar.tsx`、`web/src/pages/LibraryPage.tsx`、`VERSION`、`web/package.json`、`README.md`、`README.zh-CN.md`、`docs/releases/v0.1.0-beta.16.md`、`tests/unit/test_release_foundation.py` | 文献库筛选栏下方新增 `localStorage` 持久化的快捷筛选视图胶囊条（智能预填组合视图名、一键激活切换与删除）；同步升级全仓版本号至 **`0.1.0-beta.16`** 并编写完整中英双语发版说明。 | `test_release_foundation.py`、`batch16-graph-shortcuts-views.spec.ts` 与 `public-surface` 套件全部通过。 |

---

## 二十一、第十七批万行巨石模块拆解 · 多文献角标与题录/互引防污染 · 整表原子召回与意图章节路由 · 同屏对照宽屏布局落地记录（2026-12-11）

针对 4 角色 7 张实况端到端截图暴露的深水区短板与架构预算瓶颈，一次性落地五大核心修复与黄金回归集（《70 条优化路线》累计完成 **33 / 70 项**）：

| 编号 | 落地事项 | 修改/新增文件 | 核心实现与量化效果 | 验证结果 |
|---|---|---|---|---|
| **69. 6 个核心巨石文件零依赖叶模块拆解（释放 2,600+ 行架构预算）** | `chat_render.py`、`reference_ui.py`、`generation_answer_finalize_runtime.py`、`citation_plan.py`、`paper_guide_provenance.py` 与 `MessageList.tsx` 仅剩 3–17 行预算余量 | `api/chat_render_leaf_helpers.py`、`api/reference_ui_public_projection.py`、`kb/generation_answer_finalize_leaf.py`、`kb/citation_plan_leaf.py`、`kb/paper_guide_provenance_leaf.py`、`web/src/components/chat/MessageListOverlays.tsx` 及 6 个原模块 | 提取零环形依赖、零单测 `monkeypatch` 破坏的纯叶模块并原名重导出：`chat_render.py` `17367 -> 16757`、`reference_ui.py` `11204 -> 10953`、`generation_answer_finalize_runtime.py` `10704 -> 10046`、`citation_plan.py` `6086 -> 5874`、`paper_guide_provenance.py` `5991 -> 5222`、`MessageList.tsx` `2725 -> 2694`。 | `check_architecture_budgets.py` 全绿。 |
| **70. 多文献引文角标坍缩、证据地图脏数据、题录缓存污染与互引图谱编号修复** | 多文献综述提问因偶含“演进”误入单篇 `origin_lookup`（`system_a: 1`）导致角标全坍缩为 `[1]`；证据地图暴露 `.en.md`、孤立 `Table 2.` 复制与英文兜底串；`crossref_cache` 脏条目污染 `LSA-2025` 发表期刊；互引图谱被 `reference_order` 错位题录干扰 | `kb/citation_plan.py`、`kb/agent/research_run.py`、`api/reference_local_source_meta.py`、`api/reference_source_citation_meta.py`、`kb/in_library_citation_graph.py`、`web/src/components/chat/AgentEvidenceMatrix.tsx`、`citationPopoverFrameModel.ts`、`evidenceCardViewModel.ts` | 多文献综述/范式归纳自动识别为多源对比并按命中论文数扩容 `system_a` 槽位；证据地图按论文聚合多段提取互异方法/结果/局限并净化 `.en.md`、`[Source passage]` 与英文兜底；离线题录优先读取 `library.sqlite3` 并校验标题相似度与期刊 DOI 前缀；互引图谱拒绝年份/标题失配的污染 DOI 并支持从 `raw` 原文精确子串恢复真实引用（`SCIGS -> SCINeRF` 精准定位至 `[14] · p.2 · 2. Related Work`）。 | `test_batch17_golden_qa_presentation.py`、`test_agent_research_run.py` 与 `batch17` E2E 全绿。 |
| **71. 整表原子级打包召回与“入门综述 / 实验结论”意图章节路由（路线 #7）** | 表格类提问仅召回单行 `table_metric` 或孤立 `Table 2.` 标题导致漏列；实验推荐条件提问被理论章节占满；初学者通识提问易命中窄领域消融实验块 | `kb/library_dual_anchor.py`、`kb/product_query_policy.py` | 命中任意 `table_metric`/`table_row`/孤立表题或定量表格意图时自动回溯打包完整父级 Markdown 表格（含全部列与基线行）；实验结论/推荐条件意图自动补入同篇 `Conclusion / Discussion / Experiments` 互补段；初学者通识导读自动将权威综述与奠基论文前置。 | 冻结 BM25 用户旅程与 `run_retrieval_eval.py --dry-run --fail-on-quality` 全绿。 |
| **72. `1280px–1440px` 阅读器“同屏对照”自适应宽屏与输入底栏防挤压（路线 #56）** | 标准分辨率下阅读器固定 `392px` 导致 `同屏对照` 双栏过窄，且底部工具栏 `范围 本文 全库` 被挤压截断 | `web/src/components/chat/useReaderDock.ts`、`PaperGuideReaderDrawer.tsx`、`reader/PaperGuideReaderShell.tsx`、`web/src/styles/chat.css`、`web/src/styles/chatMessages.css` | 切换 `同屏对照` 时右侧阅读器自动平滑扩展至 `52vw`（`1440px` 下约 `749px`，切回单栏自动恢复用户宽度），抽屉模式同步支持宽幅；底部输入工具栏改为弹性多行包裹，彻底消除胶囊截断。 | `batch17-citations-tables-splitlayout.spec.ts` E2E 全绿。 |
| **73. 多角色呈现质量与检索打包黄金回归集（路线 #68）** | 此前缺少针对多文献角标预算、整表打包、题录防污染、证据地图净化与分屏宽度的端到端回归契约 | `tests/unit/test_batch17_golden_qa_presentation.py`、`web/tests/e2e/batch17-citations-tables-splitlayout.spec.ts` | 新增 5 组后端黄金契约测试与完整前端 Playwright 视觉/交互回归测试，锁死上述全部修复不回退。 | 后端单测与 Playwright E2E 全部通过。 |

---

## 二十二、第十八批（`v0.1.0-beta.17` 正式发版）证据组织深化 · 阅读器子图/双页与视觉标签反哺 · 可选语义增量索引 · 性能与统一任务胶囊落地记录（2026-12-11）

继续对照《[70 条优化路线](NEXT_STAGE_70_OPTIMIZATIONS_20261210.md)》按序推进四大里程碑共 12 项核心能力并正式打包发布 **`v0.1.0-beta.17`**（至此《70 条优化路线》已累计完成 **46 / 70 项**）：

| 编号 | 落地事项 | 修改/新增文件 | 核心实现与量化效果 | 验证结果 |
|---|---|---|---|---|
| **74. 证据对比矩阵统一量纲参考、带 SHA-1 核验包导出、研究简报共识/分歧视图与阅读器反向链接（路线 #43、#44、#49、#50）** | 跨文献指标常混用 `s/ms/μs`、`nm/μm`、`Hz/kHz` 增加人工折算负担；CSV 导出缺物理页码与摘录哈希；多篇简报缺少共识/条件差异/直接分歧分栏；阅读单篇时难以反查哪些笔记或矩阵引用了它 | `kb/evidence_organization_insights.py`、`kb/evidence_matrix.py`、`api/routers/evidence_matrices.py`、`api/routers/research_briefs.py`、`api/routers/backlinks.py`、`api/main.py`、`web/src/api/evidenceInsights.ts`、`web/src/api/projectStatusTypes.ts`（将 `web/src/api/chat.ts` 瘦身至 `2090/2199`）、`EvidenceMatrixWorkspace.tsx`、`ResearchBriefWorkspace.tsx`、`ReaderBacklinksModal.tsx`、`PaperGuideReaderPanel.tsx`、`PaperGuideReaderDrawer.tsx` | 顶层非破坏挂载 `unit_conversions_by_row` 与 `evidence_sha1_by_id`（保持 `matrix_contract_fingerprint` 100% 零偏移），在保留原文值前提下提供一键开关的 `≈ ms / μm / kHz / %` 参考胶囊；CSV 补齐 `source_pdf`、物理页码、章节与摘录 SHA-1 并新增 JSON 核验包导出；简报新增“共识证据 / 条件差异与实验边界 / 直接分歧与优劣差距”三栏标签页；阅读器新增 `反向链接 (N)` 浮层并支持一键跳页。 | `test_batch18_evidence_organization.py`、`evidence-matrix-workspace.spec.ts`、`research-brief-workspace.spec.ts` 与 `batch18` E2E 全绿。 |
| **75. 原 PDF 页子图 `(a)(b)(c)` 面板聚焦、双页并排联读、多模态视觉标签反哺检索与所选范围可选本地语义增量索引（路线 #5、#9、#25、#38）** | 多子图复合插图缺少局部放大聚焦；跨页图表与右侧正文缺乏双页并排视图；多模态读图要素未反哺后续检索；可选本地语义组件重建时未改动块仍重复执行分词计算，且 `kb/embedding_index.py` 接近预算上限 | `kb/figure_subpanels_and_visual_tags.py`、`kb/figure_inspection.py`、`kb/library_dual_anchor.py`、`kb/embedding_corpus_snapshot.py`、`kb/embedding_index.py`（由 `838/840` 瘦身至 `710/840`）、`kb/local_semantic_window_index.py`、`web/src/api/figures.ts`、`ReaderBlockInspectorModal.tsx` | 基于 PyMuPDF 文本层提取 `(a)(b)(c)(d)` 子图局部坐标框与题注分段，在检视器支持一键子面板局部放大；新增 `双页并排`（`P_n \| P_{n+1}`）跨页原稿联读；`qwen4-max` 读图结果自动抽取物理量/器件标签持久化至 `visual_figure_tags.json` 反哺图表检索；可选单篇/文献篮本地语义组件按 `(path, mtime_ns, size)` 缓存文档哈希并对未改动块跳过分词与向量计算（默认与全库始终保持 BM25）。 | `test_local_semantic_window_index.py`、`test_embedding_index.py`、`test_batch18_evidence_organization.py` 与 `batch18` E2E 全绿。 |
| **76. 会话中途切范围防串染、30+ 轮长对话折叠懒渲染、大规模文献库虚拟列表即时检索与统一后台任务胶囊（路线 #16、#52、#53、#57）** | 同一会话中途切换单篇/文献篮范围时历史轮次易带入范围外论文指标；30+ 轮长对话及百篇级文献库存在 DOM 重绘开销；多类后台任务分散缺少统一轻量入口 | `kb/followup_and_unit_policy.py`、`kb/task_runtime.py`、`web/src/components/chat/useLongMessageWindow.ts`、`MessageHistoryFoldBar.tsx`、`MessageList.tsx`、`chatMessages.css`、`useLibraryFileFilters.ts`、`LibraryFileList.tsx`、`web/src/components/layout/UnifiedTaskCapsule.tsx`、`AppSider.tsx` | `isolate_history_for_active_scope` 在显式单篇/文献篮模式下自动剥离历史轮次中范围外论文的指标上下文；超过 42 行消息流自动折叠早期历史并启用视口外 `content-visibility: auto`；文献库采用 `WeakMap` 检索词面缓存 + `useDeferredValue` + 虚拟列表（`>=60` 篇自动启用）；侧栏新增无打扰统一后台任务状态胶囊聚合转换、题录同步与补全进度。 | `test_batch18_evidence_organization.py` 与 `batch18-workspaces-subpanels-perf-capsule.spec.ts` 全绿。 |
| **77. 全量架构门禁、黄金基准回归与 `v0.1.0-beta.17` 双语正式发版** | 汇总第十七批实况修复与第十八批 12 项路线成果交付可校验 Windows 安装版与便携版 | `VERSION`、`web/package.json`、`web/package-lock.json`、`README.md`、`README.zh-CN.md`、`docs/releases/v0.1.0-beta.17.md`、`tests/unit/test_release_foundation.py`、`docs/NEXT_STAGE_70_OPTIMIZATIONS_20261210.md` | 24 个受保护模块全部严守行数预算，同步升级全仓版本契约至 `0.1.0-beta.17` 并接入 GitHub Actions CI 与 Windows Release 双流水线。 | `ruff`、架构预算、冻结 BM25 基准、`pytest`、`eslint`、`vite build` 与 Playwright 套件全部通过。 |

---

## 二十三、第十九批（v0.1.0-beta.18）转换保真、证据核验、文库组织与阅读容错（2026-12-12）

按[路线图](NEXT_STAGE_70_OPTIMIZATIONS_20261210.md)逐条复核，第十八批结束时有 46 条标记完成，本批新增 12 条，累计 **58 / 70**。

| 批次编号 | 路线 | 实现与边界 |
|---|---|---|
| 78 | #23、#27、#29 | prose_fidelity 接入转换质量检测、计划与事务回退。保留独立页标记和原始页内文字，对高置信英文续行生成双页分块。仅在明确语境恢复科学记号，伪标题降级保留正文。 |
| 79 | #8、#14、#18 | 按主文指针、文件名和目标编号补入唯一的补充材料来源。核验粒度在生成完成后的追踪数据上附加，不改变冻结验证器。对条件相同的明确否定关系引用反例，仍经过最终引文门禁。 |
| 80 | #45、#47、#48 | 复用转换恢复队列与逐篇修订检查，支持批量重绑定和保留待核查项。入库对疑似版本提示比对，不覆盖文件。项目级本机快照记录名称、来源会话和文献集合，恢复时重建当前会话的对比范围。 |
| 81 | #37、#39、#58 | 阅读器增加宽表和公式全屏复制、定位脉冲与 20 处回退。模型故障时可测试连接、切换极速模式或免 Key 检索当前范围。 |
| 82 | 验收与版本 | 更新版本契约和双语说明，新增转换、检索、核验、重复识别、阅读器与恢复交互回归。 |

BM25 仍是默认和全库检索模式。可选的本地混合检索需要显式启用，仅限所选单篇或文献篮。

---

## 二十四、第二十批（开发分支）证据可靠性复查与本地检索术语表（2026-12-12）

在第十九批的 58 项基础上新增路线 #10，累计 **59 / 70**。本轮仅同步源码，保留 `v0.1.0-beta.18` 标签及版本号。复现步骤、指标定义和剩余风险见[证据可靠性复查](EVIDENCE_RELIABILITY_REVIEW_20261212.md)。

| 批次编号 | 问题 | 实现与边界 |
|---|---|---|
| 83 | #10 学科术语、离线片段遗漏 | 在本地按文库配置中英译名与缩写，管理接口检查版本冲突。免密钥检索按匹配句选取原文，单独查词时须有完整术语或别名。角标保留命中序号，定位计划使用同一段引文。 |
| 84 | 来源混淆、补图误配、跨页污染 | 按来源和片段标识合并，排除同名歧义与空范围。补充材料核对类型和编号，跳过被隔离的内容。跨页分块只合并断句，保留独立页标，保护有歧义的减号与文件名。 |
| 85 | 主张关键词重合但证据相反或不足 | 修正共用的计量单位换算。在冻结词项核验器之后复核实际引用的片段，检查否定、数值与条件错配。仅对原先通过的主张追加复核，前端展示原因、证据和定位入口。 |
| 86 | 命名快照丢失范围、重绑定排序变化、设置请求乱序 | 快照记录选中键及顺序，读取旧版时沿用整篮语义，持久化失败不提示成功。批量重绑定检查修订和编辑状态，测试按稳定标识选择笔记。设置页忽略过期发现请求。 |
| 87 | 本地评估复现 | 新增离线汇总脚本，分别报告已知主张样例、页标与配置术语命中。仅在临时目录试用词表，不写回原文库。 |
| 88 | 验收时序与架构行数回涨 | Windows 组件卸载验收在原时限内等到终态事件，再核对计数。缺失和重复事件仍会失败。架构检查可对照 Git 基线的实际行数，24 项上限保持不变。 |

BM25 是默认和全库检索模式。可选的本地语义检索需显式启用，仅限所选单篇或文献篮。

## 二十五、第二十一批（开发分支）多证据检索、原页校准与升级保护（2026-12-12）

本批沿用 beta.18 之后的源码，路线新增 10 项，累计 **69 / 70**。标签和公开下载保持不变。#70 仍需发布者证书和签名实物验收。评估口径、保留集回退与回滚步骤见[本批复查](MULTI_EVIDENCE_AND_RELEASE_REVIEW_20261212.md)。

| 批次编号 | 问题 | 处理与核验范围 |
|---|---|---|
| 89 | 多个子问题只命中其中一项 | 保留首条候选，按子问题分配后续位置。以公开论文的物理页和联合词项验收全库与选区，单列开发和验证结果。增加光学和视觉模型样本，复查数值替换的误支持。按桌面默认条数分别检查候选与显示的摘录，重开会话核对引用。 |
| 90 | #24 合并表头父级丢失 | 用同页网格和表体数字对齐表头，多解时跳过。已启用的全量视觉修复可复核局部裁剪。 |
| 91 | #26 图内小字误读 | 精确比对图像像素后附可见短标签和坐标，显式区分图内候选与正文引文。 |
| 92 | #28 扫描小字与灰底 | 对分辨率、颜色、行带及可见正文做探针，只处理 OCR 输入。 |
| 93 | #66 无法分辨哪一步慢 | 按请求隔离四个阶段的数字汇总，区分无调用、未返回用量和真实零值。 |
| 94 | #17 简单与复杂问题预算相同 | 仅在支持的深度主文本路由按所需推理、问题长度和来源数分档。 |
| 95 | #30 内存和限流压力 | 控制尚未完成的页数，合并同一波限流，成功后逐步恢复。 |
| 96 | #59 增量刷新整页 | 让流式回答和任务进度组件直接订阅高频字段，用开发态页面函数调用计数检查。 |
| 97 | #60 引文和抽屉焦点丢失 | 复用 Markdown 标签组件身份，补齐弹层命名、首尾键盘循环、精确回焦及悬停行为。 |
| 98 | #65 托盘缺少诊断摘要 | 只复制经校验的版本、运行环境、状态与端口，编译独立测试程序验证脱敏。 |
| 99 | #69 升级前缺少可验证的元数据备份 | 使用新安装包内的隔离运行时先建快照，支持只读校验和恢复到新目录。安装验收覆盖损坏库拒绝、成功升级和卸载保留。修正空值目录、深层安装目录和模型 SDK 过早加载的问题。 |
| 100 | #70 缺少发布者证书 | 预检和产物核验已补齐。证书与密码均缺失时明确记录未签名，强制签名或配置不完整时拒绝打包。 |

**12 月 13 日复查。** 用 18 篇公开论文重开 86 次免密钥回答，在不同分页下核对 344 条可见摘录。修复会话重开后角标丢失、卡片原文被缩短、元数据更新覆盖页码和切换 PDF 跳错页的问题。阅读器优先采用连续的 `kb_page` 标记，在缺标区域保留文本块定位。同页连续原文可以跨段高亮，长片段的回退选句限于保存的原文范围。临时目录中的显式文库可以检索，文库内的上传暂存和转换缓存仍被排除。12 条浏览器抽查与 39 题分项检索对照见[本批复查](MULTI_EVIDENCE_AND_RELEASE_REVIEW_20261212.md)。

BM25 是默认和全库检索模式。可选的本地语义检索需显式开启，仅限所选单篇或文献篮。

---

## 二十六、`v0.1.0-beta.19` 汇总正式打包发版记录（2026-12-13）

基于已全量通过 `CI` 与 `Windows release` 分支打包验收的提交 `875541d3`，统一升级全仓版本契约至 **`0.1.0-beta.19`**（`VERSION`、`web/package.json`、`web/package-lock.json`、`README.md`、`README.zh-CN.md`、`docs/releases/v0.1.0-beta.19.md`、`tests/unit/test_release_foundation.py`），将第 19～21 批全部实质改进（《70 条优化路线》累计 `69 / 70` 项）正式打标发布为公开可下载的 Windows Setup 安装器与便携 ZIP。

---

## 二十七、第二十二批（开发分支）检索深水区打通、转换/去重泛化、跨语种核验与恢复交互精修（2026-12-13）

针对第 19～21 批部分规则过于局限于离线逐字匹配及前端补丁交互偏简的短板，在不破坏任何既有契约与 24 个受保护文件预算（`--base-ref 13fccc5c` 零增长）的前提下完成六大实战泛化补强：

| 编号 | 优化事项 | 修改/新增文件 | 核心改进与效果 |
|---|---|---|---|
| **101. 复合多子问题分路候选召回与保留上下文的术语表扩展** | 单次长查询固定窗口易漏掉后半问句证据；自定义术语扩展此前丢弃原问句锚点词 | `kb/multi_evidence_retrieval.py`、`kb/retrieval_terms.py`、`kb/product_query_policy.py` | 识别 2～4 个独立子问句执行分路本地候选补召回（不越界、不改原分值、不重复）；新增 `local_contextual_term_queries` 在保留 `SPAD / 弱光` 等锚点词的同时生成原位术语替换查询。 |
| **102. 单篇精读自动关联补充材料、出版商 MOESM/SM 命名兼容与多块 Note 择优** | 单篇精读模式此前直接跳过 `supplement_hits`，且不支持 Nature `MOESM` 命名与多块 `Supplementary Note` | `kb/evidence_precision.py`、`kb/task_runtime.py` | 单篇精读/追问/文献篮开启 `allow_scoped_companion` 并自动解除单源角标锁，兼容 `MOESM1_ESM` / `_sm` / `-s001` 与 `library.sqlite3` 题录关联，支持多块同节 `Supplementary Note` 首块择优。 |
| **103. 通用化学式与物理单位负指数语法并接入新 PDF 默认转换后处理** | 原 `_FORMULA` 仅硬编码 9 个化学式且未接入新 PDF 转换流水线 | `kb/converter/prose_fidelity.py`、`kb/converter/post_processing.py` | 升级为元素周期表语法 + 同核双原子气体语境守卫 + 物理单位负指数（`cm-2`、`s-1`）与正指数科学记号（零误伤 `BM25/FP16/INT8/ResNet50`），并自动接入 `postprocess_markdown`。 |
| **104. PDF 入库疑似重复模糊匹配与持久化信号缓存** | 标题与首段仅精确全等匹配易漏检 arXiv/期刊版，且重启后同步遍历打开全部 PDF | `kb/pdf_duplicates.py` | 剥离首页期刊刊头，引入去停用词标题词元 Jaccard 相似度（`>=0.75`）、摘要 4-gram Shingle 重叠度与 `.kb_pdf_intake_signals.json` 磁盘缓存。 |
| **105. 跨语种假前提 RAG 护栏与术语表/内联缩写驱动的极性复审** | 假前提反驳此前要求提问与原文逐字全等，极性复审仅靠 20 个硬编码中文词 | `kb/claim_polarity_guard.py`、`kb/agent/claim_review.py`、`kb/evidence_precision.py`、`kb/rag.py` | `rag.build_messages` 自动检测前提极性冲突并注入 `[前提核查提示]`，`counterexample` 支持跨语种反例直达，极性核验实时联动用户 `retrieval_terms.json` 与引文内联缩写定义。 |
| **106. 模型恢复条一键重试、紧凑弹性快照胶囊与笔记并发重绑诊断浮层** | 故障条缺“重试”按钮；快照输入框常驻占宽；笔记批量重绑串行且无待核对清单 | `ModelRecovery.tsx`、`ChatPage.tsx`、`ShelfSnapshotSave.tsx`、`CiteShelf.tsx`、`NoteBatchRebind.tsx` | 故障条补齐“重试原问题”；快照输入框聚焦弹性伸缩并支持回车保存与一键展开快照面板；笔记重绑升级为 3 路有界并发并新增“核对结果”浮层直跳待人工确认笔记。 |

---

## 二十八、第二十三批（开发分支）证据边界、真实论文检索与引用定位复测（2026-12-14）

本批以 `d6bf75f8` 为起点。第二十二批 #102 的自动扩展行为已收紧，单篇与单源追问保持来源锁，文献篮只关联明确选中的补充材料。详见[逐项复查、对照数据与复测命令](BATCH_23_EVIDENCE_REVIEW_20261214.md)。

| 编号 | 问题 | 改进与验收 |
|---|---|---|
| **107. 补充材料与前提核验** | 目录同名、题录歧义或不同主体容易造成错误引用 | 接入真实题录接口，检查允许来源。同一主体、操作与条件下才考虑直接反驳，统一词表字面替换 |
| **108. 失败重试与草稿** | 重试可能使用新范围和新附件，笔记筛选与输入法影响操作 | 绑定原消息和来源内容，保留草稿。重绑结果按 ID 打开，快照名称支持输入法选字 |
| **109. 符号保真与重复提示** | 自动上下标会改写缩写，重复检查易混淆同名文件 | 增加同页变更示例与语境检查，缓存按内容和相对路径校验。8 组版本对均提示，153 个跨论文组合未误报 |
| **110. 复合问题展示** | 分问补检后证据仍会被挤出，数字与条件分离 | 在默认 6 条候选和 4 条可见摘录下，115 个目标组的展示覆盖由分库全库 45 组增至 77 组、混合库全库 41 组增至 66 组、指定来源 58 组增至 79 组 |
| **111. 阅读器与 PDF** | 长文逐块匹配超时，快速切换 PDF 可能取到过渡页 | 按文档复用匹配特征，验证页内唯一原文。远距离跳转直达物理页，浏览器按题重开已保存的会话并核对引用 |
| **112. 混合库复核与执行耗时** | 学科干扰和重复核验在小题集上不易发现 | 25 篇论文按内容去重合库。逐组检查候选、连续引文与展示的差异。正常问答复用本轮完整核验结果，工具异常时保留独立复核路径 |
| **113. PDF 选区覆盖和缩放** | 短语框漏掉数字，高清视图中框与图片的宽度不同 | 按同页唯一原文和旋转后的字形定位，区分局部、重复和未命中。240 段引文中，框住全部目标字母和数字的由 48 段增至 240 段 |
| **114. 本地引用的题录读取** | 打开引用会在后台按题名联网检索，影响离线阅读和退出 | 打开本地来源卡片时只读本地题录，保留文库主动补全。回放时清除代理设置并检查网络调用 |
| **115. 摘录的数值保真** | 清理标点或截短长句时可能丢掉负号、小数点和指数 | 原文窗口和展示层同时保护数值边界，复查重开后的卡片。验收时单独核对页码和正文 |
| **116. 行内公式与原句定位** | KaTeX 可见文本与读屏内容重复，整句只能定位到页首 | 按完整行内公式的 TeX 注释比对原句，检查同页唯一性、显示状态和幂次。取消高亮时保留原公式 |
| **117. 小库零分检索** | 添加无关附页后，命中词恰好在半数片段中出现，原有 4 条记录全部消失 | 仅在已知词权重全为零时对同一片段的完整词项匹配补分。双页样本 4 条均可回到原页，保留指名论文的排序 |

BM25 仍为默认和全库检索模式。可选本地语义检索须显式开启，仅限所选单篇或文献篮。此次无版本变更，#70 仍待正式签名验收。

## 二十九、第二十四批（开发分支）分项核对、表格与正文回查、大文库复验（2026-12-14）

本轮从 `3f4fb664` 开始。先[登记验证方案](BATCH_24_EVALUATION_PROTOCOL_20261214.md)，再按[复测记录](BATCH_24_EVIDENCE_REVIEW_20261214.md)逐组检查。编号延续本计划，与原 70 项路线分开。

追加整篇转换复验后，修复了参考文献清洗误吞附录和图像、双栏正文被拼成表格、指数及断词丢失、换字体造成局部高亮等问题。阅读器能核对同页小节标题及紧邻首段，转换时对照 PDF 原页处理分图生成的重复说明。保留原固定文字层成绩，另列 8 篇原始 PDF 转换、分块、检索、展示及原页核验各阶段的结果。

| 项目 | 问题 | 改动与验收 |
|---|---|---|
| **118. 复合问题拆解** | 省略主体或带有答复要求的子句误当新任务 | 中英文共享分问规则，保留原问顺序，歧义时不续用前一主体，范围字段不进入解析 |
| **119. 四条可见摘录** | 相关证据已进入候选，重复摘录仍挤掉其他子问 | 保留首条证据和来源约束，优先补足缺少的主题、条件与数值。混合库 115 组可见由 66 增至 95，完整题由 10 增至 27 |
| **120. 同页连续原文** | 实验设置、参数和例外条件被分到不同句子 | 核实同页后才扩到相邻原句，限制跨标题、数据集和阶段的拼接。省略处明示，阅读器回到连续引文 |
| **121. 论文辨别** | 同名模型、缩写或作者名把证据引向另一篇 | 在既有检索范围内参考标题和开头定义，平分时不锁定来源。保留实验编号、精确词及用户词表优先级 |
| **122. 实验条件与单位** | 训练、微调、标称与实际值混用 | 在同一文本窗口核对字段、单位及取值距离，保护最后一条符合条件的证据。不会用不同句子里的主体和数值拼成命中 |
| **123. 同篇补查与排序** | 短追问、方法或对照组难以从整段提问中找回 | 仅在现有 BM25 范围内有上限地补查，保留来源配额。针对同篇方法、数据集和指标核对研究主体，外部单问结果不变 |
| **124. 分项核对** | 用户无法分辨哪一问缺证据 | 在已展示摘录上区分词项匹配、部分匹配和缺失，列出原因并回到原文。修复有序列表、静态引用、完整邮件和 PDF 连写字母定位 |
| **125. 表格与正文核对** | 相同模型名下有不同训练条件，并发转换还可能串页或吞掉末页正文 | 同页核对表头、数据行、注释和引用该表的正文。隔离原页单元格，保留参考文献前的结果，按坐标恢复不等宽分组。实际整篇转换和常规回放共验证 850 个引用位置 |
| **126. 跨领域和外部验证** | 已知题上升可能掩盖回退 | 新增 8 篇、20 题，跨领域全库展示 25 → 28 / 48，新增 4 组、失去 1 组。外部独立分区可见 232 → 242 / 562，两问均可见仍为 48 / 281 篇 |
| **127. 大文库代价** | 全量计分在文库增长后变慢 | 紧凑倒排表与限定范围的特征复用。912 篇、48,171 个片段本机热查询中位数 1,786 → 203 毫秒，额外峰值 7.5 MiB。保留小库波动与冷启动开销 |

BM25 仍为默认和全库检索模式。可选本地语义检索需显式开启，仅限所选单篇或文献篮。本批不改版本与发布标签，#70 未完成。

## 三十、第二十五批（开发分支）选句遗漏、分问检索、目录边界和表格稳定性（2026-12-15）

从 `a4900cd1` 出发，按[事前登记](BATCH_25_EVALUATION_PROTOCOL_20261215.md)先固定旧转换、索引和候选，再逐项调整。完整数据与复测命令见[第二十五批证据核验记录](BATCH_25_EVIDENCE_REVIEW_20261215.md)。以下编号延续本计划，与原 70 项路线分开。

| 项目 | 发现的问题 | 改动与验证 |
|---|---|---|
| **128. 选句遗漏** | 已检索到的条件、实验步骤和例外没有进入引文，图例或下一张表又混入正文 | 同页保留相邻限定语与连续阶段，跨页各自引用，保护指数和脚注。固定原候选时全库可见 22 → 30 / 48，指定来源 23 → 32 / 48 |
| **129. 分问检索与展示** | 同一主题的重复摘录、无关主体和不对应的量占用有限位置 | 区分共享证据和独立分问，保留来源配额，明确指向同一实验的追问优先核对该文献。旧索引两种范围均到 43 / 48，重新转换后均为 45 / 48、17 / 20 题完整。912 篇规模的可见目标由 72 增至 84 / 115。外部 QASPER 测试集两问同时展示 79 → 88 / 298，新增 18 对，失去 9 对 |
| **130. 参考文献和补充材料边界** | 分裂的目录标题、无编号列表、跨页续行和重复编号引起漏收或误链 | 对照 PDF 恢复 8 篇共 9 段、802 条，799 条通过首尾检查，795 条能整条连续回查。旧文修复与新转换的 802 条文本一致。区分主文与补充材料，内部编号不生成数字链接，不挤占后续真实编号的配额 |
| **131. 并发表格与可复核定位** | 处理器竞争、字高变化和图号写回导致缺表、错列和重复转换差异 | 7 个困难页、3 轮通过 21 / 21，两组整篇串并行比较均为 293 页零差异。单独核对原页表格、正负号与上下限，保存会话后 160 张卡片均通过真实阅读器和 PDF 字形位置检查 |

BM25 仍为默认和全库检索模式。可选本地语义检索须显式开启，仅限所选单篇或文献篮。保留外部题的退步记录、3 组严格未命中、7 条书目差异、热查询开销和转换质量告警。本轮只同步分支，不改版本与发布标签，#70 仍待正式 Windows 签名验收。

## 三十一、第二十六批（开发分支）陌生论文的选句、原页核验、图表和阅读器定位（2026-12-16）

从 `4b1300a1` 出发。沿用[登记方案](BATCH_26_EVALUATION_PROTOCOL_20261216.md)里的检索范围、问题和分母。详细得失、反例、原始与复测结果见[第二十六批证据核验记录](BATCH_26_EVIDENCE_REVIEW_20261216.md)。下表编号延续本计划，未增加 70 项路线的完成数。

| 项目 | 发现的问题 | 改动与验证 |
|---|---|---|
| **132. 复合问题的候选与选句** | 不同分问挤占名额，已入选的原句在截取或展示时丢失 | 保留强匹配，检查变化量、研究对象和分句关系。QASPER 首组 788 对的可见目标段 777 → 791 / 1,576。完整标注原句 293 → 313 / 1,487，新增 32、丢失 12。两问完整仍只有 28 / 703 对 |
| **133. 误引和同篇回查** | 参考文献当作正文，同页同一句占两张卡，文献篮的保留位挡住更有用的原文 | 先区分正文与查书目意图。只允许有明确依据的同篇替换。保留引用编号，手动打开的候选页另计。PeerQA、QASA 与 396 对追加组合分别核对。固定输入的 652 个分项判定未退步 |
| **134. 章节、公式和表行** | 页内图例或公式进入目录，跨字体的上下标和负号分离，空表头数据行无法回查 | 逐页核对目录、坐标、字形和表头。核查 77 处带符号上标。GraphCast 的 39 行和 GW190521 的 16 行在指定单篇与全库中分别复查，保留原表和物理页 |
| **135. 图片、图题与标号** | 共享图题把不同图片指向同一张，查找图号还可能跨过页标 | 补回 12 张图。可跳转到题注的图片从 152 / 197 增至 192 / 209。核查 68 处、另加 10 处和 4 个旧链接位置。GraphCast 图 44 右图裁剪仍不全，核对时需打开 PDF |
| **136. 阅读器和计算成本** | 长文重复逐块比较或测量标题，手动跳转被迟到的定位覆盖 | 保留重复词计数与并列项，限制每次操作的标题遍历并保护手动跳转。两组分别对照 35,532 和 35,246 次块匹配，结果摘要相同。128 次真实浏览器点击中，两篇长文的中位数下降，两篇短文在真实接口下的用时上升 |

在 25、100、400、912 篇混合库中，按相同规模对照，两版各项目标的判定相同。25 篇扩至 912 篇后，115 个目标中少展示 24 个，16 个在前六中已找不到。热查询用时波动，未测出稳定提速。两轮转换的 293 页逐页对照相同，书目 795 / 802 条整条回查通过。浏览器重开 40 个会话，160 张引文与 51 个手动候选均能回到原文。仍需原页复核 37 个未识别字形占位和复杂嵌套公式。

BM25 仍为默认与全库检索模式。可选本地语义检索须显式开启，仅限所选单篇或文献篮。本轮使用临时文库，不改版本，不推发布标签。正式 Windows 签名仍待证书和安装包验收，#70 保持未完成。

## 三十二、第二十七批（开发分支）大库候选、原句保留和原页定位（2026-12-17）

对应[验证方案](BATCH_27_EVALUATION_PROTOCOL_20261216.md)和[逐项对照](BATCH_27_EVIDENCE_REVIEW_20261217.md)。基线 `20ecb944`。各阶段使用隔离文库，不启用模型或外部补充。

| 项目 | 修复与核验 | 保留的限制 |
|---|---|---|
| 137. 大库召回 | 按子问保留明确来源、实验条件和不同结果。912 篇前六 93 → 115 组，默认可见 84 → 115 组 | 已用固定题排查。1,723 篇仍缺 4 / 163 组 |
| 138. 完整原句 | 同段追溯动作主体、条件和相邻限定。合问完整展示 313 → 438 / 1,487，两问同时完整 28 → 56 / 703 | 展示的标注段净少 5 问。超长目标仍计入分母 |
| 139. 转换和图片 | 8 篇 293 页串并行摘要一致。恢复被公式隔开的图注和表格数值，166 张编号图均可按单篇回查 | 公式原图只供定位，保留旧索引时需要重建 |
| 140. 引用和阅读器 | 按页核验 159 / 160 张引文，另有 1 条跨页分别核对。无页码的唯一段落按原文回看 | 不能把展开、附加入口或相似段落计为默认可见原句 |
| 141. 索引与开销 | 复用一次加载中的检索数据，保留路径重验和原顺序。912 篇性能阶段峰值内存中位数 524.5 → 321.0 MiB | 测量单列，不推断生成模型耗时 |

BM25 为默认和全库模式。可选本地语义检索须显式启用，仅限所选单篇或文献篮。本批不发版，正式证书验收仍待完成。

## 三十三、第二十八批（开发分支）分项核对中的数值和条件（2026-12-19）

对应[对照记录](BATCH_28_VISIBLE_QUANTITIES_20261219.md)。基线 `afc49435`。本批只核对展示给读者的原句。

| 项目 | 修复与核验 | 保留的限制 |
|---|---|---|
| 142. 数值与参数归属 | 分开核对参数、单位、正负号和相邻条件。15 篇本地文献的 39 组英文提问正例匹配 28 → 38，反例误标 29 → 0。同组改用中文提问，正例 27 → 38，反例误标 21 → 0 | 两轮原句均参与调试。并列赋值仍有 1 组待人工核对 |
| 143. 数量提示和引文回看 | 摘要分列词项匹配、待核对、未见线索。交换摘录顺序后仍只链接正确原句的合成样例 1 → 22 / 22 | 词项匹配不代表论文支持相应结论 |

本批不发版。Windows 正式签名仍需证书和签名安装包验收。

## 三十四、第二十九批（开发分支）多问完整原句与引用回查（2026-12-20）

对应[盲测方案](BATCH_29_EVALUATION_PROTOCOL_20261219.md)和[复测记录](BATCH_29_EVIDENCE_REVIEW_20261220.md)。基线 `2ab9c1b0`。A 组 18 篇用于诊断，以下结果来自实现冻结后首次评分的 B 组 18 篇。

| 项目 | 修复与核验 | 保留的限制 |
|---|---|---|
| 144. 论文编号与应用角标 | 单页直接摘录保留原文编号，72 次中英文三问的 278 个展示入口通过渲染回查 | 入口一致不代表问题已获回答 |
| 145. 中文子问召回 | 每个子问保留自己的实验术语。中文三问的目标进入前六 26 → 30 / 54 | 仍有 24 条未召回，其中 22 条用相应英文问题能召回 |
| 146. 数据集与分组证据 | 优先同句出现的名称和划分细节。综合各项改动，英文正序三问全覆盖 2 → 10 / 18，中文完整原句 10 → 19 / 54 | 中文正序三问全覆盖仍为 0 / 18，反序 1 / 18。未使用 B 组继续调参 |

本批不发版。Windows 正式签名仍需证书和签名安装包验收。


## 三十五、第三十批（开发分支）中文三问与六种问序（2026-12-20）

对应[预登记](BATCH_30_BLIND_PROTOCOL_20261220.md)和[分组结果](BATCH_30_CHINESE_TRIPLES_20261220.md)。基线 `8d6f4867`。两次盲测各 18 篇，每篇 3 个中文问题，单篇离线 BM25。C 组盲测三问全覆盖 2 → 2 篇，D 组 3 → 5 篇。下列合计为已见样本的最终回归。

| 项目 | 修复与核验 | 保留的限制 |
|---|---|---|
| 147. 中文跨语言召回 | 同题内扩充常见英文词形，目标进入前六由 81 增至 84/108 | 方法证据仍有 17 条未进入前六 |
| 148. 合问分配 | 同页独立原句可占用重复位置。完整展示 56 → 62/108，单问命中而合问遗漏 17 → 14 条 | 仍有 29 篇未能展示全部三条目标 |
| 149. 问序稳定性 | 独立问句保留句内限定条件，候选、预览和引用选择复用内部问序。六序均完整 4 → 7/36 | C11 仍有变化，未强制重排指代和显式顺序请求 |

本批不发版。正式 Windows 签名仍需发布者证书与签名安装包验收。


## 三十六、第三十一批（开发分支）中文方法原句与独立出题（2026-12-20）

基线 `62ebfa77`，实现 `292568d8`。参见[预登记](BATCH_31_METHOD_PROTOCOL_20261220.md)与[盲测及回归报告](BATCH_31_METHOD_EVIDENCE_20261220.md)。下表为独立出题的 E 组结果，18 篇 184 页，单篇离线 BM25。

| 项目 | 修复与核验 | 保留的限制 |
|---|---|---|
| 150. 中文方法问召回 | 同句动作、主题、实验阶段与专名共同计分。方法原句进入前六 7 → 11/18 | 仍有 7 条未进入前六 |
| 151. 完整方法证据 | 预览保护直接声明，展示保留同页原句和印刷编号。方法原句展示 4 → 9/18，三问全覆盖 2 → 5/18 | 还有 13 篇未完整覆盖 |
| 152. 问序与证据边界 | 省略主体的追问保序，指标需有对应的列举关系。六序原有可见目标均保留 | 换序后命中发生变化由 1 增至 2 篇 |

本批不发版。正式 Windows 签名仍需发布者证书与签名安装包验收。

## 三十七、第三十二批（开发分支）多问分配、问序与方法证据（2026-12-20）

产品基线 `be923113`，首轮实现 `dc9e519d`，最终实现 `bbf34730`。详见[预登记](BATCH_32_FAIR_PROTOCOL_20261220.md)和[分组核验报告](BATCH_32_CHINESE_ANSWER_SLOTS_20261220.md)。F 组为 18 篇新论文，C、D、E 共 54 篇为已见回归，均使用单篇离线 BM25。

| 项目 | 修复与独立核验 | 保留的限制 |
|---|---|---|
| 153. 多问证据分配 | 保护不同子问已命中的强证据，同段原句分别定位。F 组合问流失 10 → 8 条，三问全覆盖 3 → 4 篇 | 正序仍有 14 篇缺少至少一条指定原句 |
| 154. 问序一致性 | 处理三问拆为四至六个子句时的同分竞争，保留显式指代和顺序。已见组换序变化 3 → 0 篇 | 新组仍有 2 篇变化，六序均完整仍为 3 篇 |
| 155. 方法召回 | 保留同问前置条件，区分初始化与初始设置。F 组方法原句展示 6 → 8 条 | 进入前六仍为 11 条，F04 的方法候选出现回退 |

本批不发版。正式 Windows 签名仍待发布者证书及签名安装包验收。

## 三十八、第三十三批（开发分支）方法候选、末问与展示（2026-12-28）

产品基线 `d48a64b5`，冻结实现 `f554a493`。详见[主检验](BATCH_33_RECALL_PROTOCOL_20261220.md)、[追加复验](BATCH_33_REPLICATION_PROTOCOL_20261228.md)及[逐组核验](BATCH_33_METHOD_RECALL_20261228.md)。均为单篇离线 BM25。

| 项目 | 已见 72 篇的回归结果 | 两组新论文及限制 |
|---|---|---|
| 156. 方法候选 | 同句核对动作和主题，保护带有明确对象的测量句。方法目标进入前六 54 → 64 篇 | G、H 分别保持 12、6 篇。F04 有三个问序失去评价候选 |
| 157. 末问竞争 | 对可独立理解的三问最多覆盖六个片段。F03 方法置末也能命中 | H04 的设置句仍随问序变化。两组共 24 条单问能见的原句在合问中丢失 |
| 158. 展示遗漏 | 保护具体比较和同一主体的设备计数。F14 补回两次，三问全覆盖 31 → 38 篇 | G 组仍为 3/18，H 组仍为 1/18。本批未证实泛化提升 |

本批不发版。正式 Windows 签名仍待发布者证书及签名安装包验收。

## 三十九、第三十四批（开发分支）完整问题召回与引用分配（2026-12-28）

基线 `b79ee4f5`，冻结实现 `6759fcc6`。详见[独立盲测预登记](BATCH_34_INDEPENDENT_QUESTIONS_PROTOCOL_20261228.md)和[阶段对照及回退记录](BATCH_34_COMPLETE_QUESTIONS_20261228.md)。C 至 H 共 108 篇为已见回归，I 组是另选的 18 篇 WACV 2023 新论文。

| 项目 | 已见样本 | 独立盲测与限制 |
|---|---|---|
| 159. 独立召回与合并 | 保留完整问句的条件与主体，按同篇同块去重。候选命中 257 → 268 | I 组方法句进入前六 7 → 9。新增查询带来耗时，F01 仍有候选回退 |
| 160. 同块预览 | 只选同页唯一完整原句。G、H 原有六处单问转合问的预览遗漏补回 | I 组预览 24 → 25。仍有 13 条进入前六却未保留完整预览 |
| 161. 按问题分配展示位 | 三问全覆盖 42 → 46 篇，换序敏感 1 → 4 篇 | I16 方法句补回，I04 评价句退出展示，三问全覆盖仍为 1/18 |

本批不发版。正式 Windows 签名仍待发布者证书及签名安装包验收。

## 四十、第三十五批（开发分支）中文三问的证据保留与开销复测（2026-12-28）

基线 `c83db32a`，首次冻结 `c52dd1e7`，独立反例保护 `83ff7bb4`。详见[独立盲测预登记](BATCH_35_REPLACEMENT_PROTOCOL_20261228.md)与[逐项结果](BATCH_35_EVIDENCE_RETENTION_20261228.md)。C 至 I 为已见 126 篇，J 组为 18 篇新论文。

| 项目 | 已见样本 | 独立盲测与限制 |
|---|---|---|
| 162. 证据替换 | I04 的评价原句六序均恢复。逐项对照工具分别记录新增与损失 | J 组有 4 条单问原句在独立查找中出现，仍未进入合问前六 |
| 163. 同段原句 | I11 三条原句六序均完整展示，保留原页和标题边界 | J 组正序展示仍为 18/54，三问齐全仍为 1/18 |
| 164. 问序一致性 | 换序后可见目标有变化的从 6 篇降至 0 篇，六序均齐从 44 篇增至 48 篇 | J04 与 J11 仍有变化，六序均齐仍为 0 篇 |
| 165. 独立召回开销 | 同机 126 次对照，额外查找从 252 次降至 224 次，展示逐项相同 | 主要减少已无名额时的重复工作，未在新样本上评测性能 |

本批不发版。正式 Windows 签名仍待发布者证书及签名安装包验收。

## 四十一、第三十六批（开发分支）直接证据合并和三问展示（2026-12-28）

基线 `09e8d8fb`，产品冻结 `3f0d7b61`，独立题单 `40fa4355`。见[预登记方案](BATCH_36_ADMISSION_PROTOCOL_20261228.md)与[逐项结果](BATCH_36_DIRECT_EVIDENCE_20261228.md)。C 至 J 是已见的 144 篇，K 组是未参与调试的 18 篇。

| 项目 | 已见样本 | 独立盲测与限制 |
|---|---|---|
| 166. 候选合并 | J10、J12、J13、J15 已召回的四个直接回答均在六种问序中显示 | K 组 19 条未进合问前六，其中 12 条为方法证据 |
| 167. 表格与普通问题 | J05、J09 保留表格，补回设置句 | 限于单篇、一问有明确数字表号且只有一个可独立判断的设置问 |
| 168. 同段选句 | J14 六序均齐，J17 恢复两个目标 | K 组进入候选后有 8 条在预览阶段遗漏 |
| 169. 展示分配 | 正序展示从 275/432 增至 287/432，六序逐题未失去已有目标。J01 新增方法句仅四序可见 | K 组还有一条在展示阶段遗漏。两版正序均为 26/54，三问齐全均为 1/18 |

旧样本的增益集中在 J 组。新样本未见增益。下一轮优先比较候选深度与实际回答问题的整句排序，维持六个候选、四条展示，单列额外开销。本批不发版。

## 四十二、第三十七批（开发分支）逐问选句与展示复核（2026-12-28）

基线 `54aa48c8`，产品冻结 `490fd73b`，独立题单 `3c3765a1`。见[预登记](BATCH_37_DEPTH_PROTOCOL_20261228.md)与[逐项结果](BATCH_37_QUESTION_RANKING_20261228.md)。C 至 K 为已见的 162 篇，L 组为未参与调试的 18 篇。

| 项目 | 已见样本 | 独立盲测与限制 |
|---|---|---|
| 170. 内部候选深度 | 已有各路先看前 12 位，必要时到第 20 位，普通分问查找均为 295 次 | 正序 21 条未进前六，其中 11 条在本问或合问内部列表里 |
| 171. 逐问原句评分 | 正序方法原句展示 91 → 94 条，K03、K07、K14 六序都找回 | 11 条中仅 2 条成为本问首选提议。L06 被后续补句替换，L10 与已有句同分 |
| 172. 同段保留 | 预览完整 327 → 337 条，保持同页连续原文 | 12 条目标有原块但缺完整预览，8 条是评价 |
| 173. 展示分配 | 正序展示 313 → 321 条，三问齐全 51 → 53 篇，六序均齐 50 → 52 篇 | 两版均为 17/54 条、0/18 篇齐全。另有 4 条预览完整未展示 |

已见样本未损失已登记原句。调用次数不变，正序耗时中位数约 337 → 403 ms。下一批先检查同页补句对已有唯一直接证据的替换，再单列分问查找、方法和评价句的效果与开销。本批不发版。

## 四十三、第三十八批（开发分支）直接证据保留与评价句复核（2026-12-28）

基线 `a1a78fa4`，产品冻结 `ac90735f`，独立题单 `9f5f9411`。见[预登记](BATCH_38_DIRECT_SUPPORT_PROTOCOL_20261228.md)与[逐项结果](BATCH_38_DIRECT_SUPPORT_20261228.md)。C 至 L 为已见的 180 篇，M 组为未参与调试的 18 篇。维持六个候选和四条展示。

| 项目 | 已见样本 | 独立盲测与限制 |
|---|---|---|
| 174. 唯一直接证据 | 补句和展示共用可见原句判定。找回 L06 的方法句，六种问序未丢失原有展示目标 | 补句前后各问原块状态相同，新组没有重现 L06 |
| 175. 按需延后补查 | 仅 19 篇各补查一次，正序方法原块入选 119 → 125 条 | 新增三次补查。21 条未进前六，其中 8 条来自未通过三问独立性判定的三篇 |
| 176. 跨语言原句判断 | 核对操作对象、实验条件与指标。正序方法原句展示 96 → 102 条，设置保持 125 条 | 10 条有原块却未完整预览，均能切出原句，只有 1 条进入本问直接回答提议 |
| 177. 评价原句 | 正序评价预览 123 → 131 条，展示 117 → 125 条。三类合计展示 338 → 352 条，三问齐全 53 → 56 篇 | 两版均为 22/54 条、1/18 篇齐全。单问能展示但合问遗漏 12 条 |

底层 BM25 搜索次数增加约 2.3%。低负载一轮正序中位数 351 → 341 ms，P95 为 629 → 653 ms。独立盲测未见增益。下轮先检验句内修饰与跨问依赖能否分开判断，再核对原句中的动作、数值和条件。本批不发版。

## 四十四、第三十九批（开发分支）中文三问的独立性与单问证据保留（2026-12-28）

基线 `d6179cb6`，产品冻结 `a52e0ea4`，独立题单 `f43c0f15`。见[预登记](BATCH_39_QUESTION_INDEPENDENCE_PROTOCOL_20261228.md)与[逐项结果](BATCH_39_QUESTION_INDEPENDENCE_20261228.md)。C 至 M 共 198 篇为已见回归，N 组 18 篇为独立盲测。

| 项目 | 已见样本 | 独立盲测与限制 |
|---|---|---|
| 178. 句内修饰与跨问依赖 | 12 组受限问句中 9 组恢复独立判断资格，仅改变解析未增加完整展示 | 18 篇均能识别三问，N02 的设置题置末仍漏原块 |
| 179. 单问原句保留 | 保留原预览后按条件补入同块原句。单问命中、合问遗漏 49 → 41 条 | 两版均漏 8 条，4 条发生在预览，3 条在入选，1 条在展示 |
| 180. 跨语言关系和展示 | 正序完整展示 374 → 385 条，三问齐全 57 → 62 篇，六序均齐 56 → 61 篇 | N04 方法句六序新增命中，正序完整展示 24 → 25 条，齐全仍为 1/18 |
| 181. 同轮查询复用 | 普通分问查找 362 → 382 次，实际 BM25 搜索 2,577 → 2,286 次 | 仅复用相同查询的稳定前缀。单机计时有波动，未验证全库性能 |

六种排列都没有失去原有完整展示。G08 方法原块退出展示，K14 的新增预览受问序影响。陌生论文的三问全覆盖未提高。下轮优先处理已找齐两问的剩余缺口。本批不发版。

## 四十五、第四十批（开发分支）中文三问缺一的原句恢复（2026-12-28）

基线 `1a84b293`，检索实现冻结 `8832a95b`，独立题单 `869f6b8b`。见[预登记](BATCH_40_MISSING_QUESTION_PROTOCOL_20261228.md)和[逐项结果](BATCH_40_MISSING_QUESTION_20261228.md)。C 至 N 共 216 篇为已见回归，O 组 18 篇独立盲测。

| 项目 | 已见样本 | 独立盲测与限制 |
|---|---|---|
| 182. 原句切分和限定保留 | 恢复独立小标题后的正文和带例外、对照或开销限定的整句 | 54 条均有可追溯原块，分块完整仍可能漏选 |
| 183. 逐问证据提议 | 同段无法安全合并时检查后续提议。原本恰好命中两问的 80 篇补齐 6 篇，其余均保住原两句 | 6 篇均未补齐，3 篇漏原块、2 篇缺预览、1 篇未展示 |
| 184. 多对象及数值绑定 | 保留两项指标的各自读数、编码器与解码器的共享数量，恢复被省略的指标句 | 22/54 条完整展示，三问齐全 0/18 篇，两版相同。方法题仅 3/18 |
| 185. 末问稳定与开销 | 正序齐全 63 → 69 篇，六序均齐 61 → 69 篇。换序后展示有变化的论文 4 → 0 篇。实际 BM25 搜索 2,507 → 2,502 次 | O01 展示仍有顺序差异。单问首条优先的事后对照丢失 11 条，仅新增 3 条 |

本机 `qwen3:8b` 在已见 N 组的定向选句对照中命中 18/24，未执行四席展示。原块不含指定句的 5 题均未弃选。保留离线 BM25 默认路径。下一批优先检验单问靠后位置的直接证据与方法动作关系，另取新组验证。本批不发版。
