# 第三十三批 · 冻结实现的第二次独立核验

首次盲测 G 组未观察到改进，故在 2026-12-28 追加 H 组。G 组仍是[原先预登记](BATCH_33_RECALL_PROTOCOL_20261220.md)的主检验。H 组是得知 G 组结果后决定的复验，单列报告，不替代 G 组。无论 H 组结果如何均不据此调整本批产品或追加其他组。

产品保持 `d48a64b5` 对照 `f554a493`。在 [WACV 2024 公开目录](https://openaccess.thecvf.com/WACV2024?day=all)中，选取成像复原、去噪、去模糊、增强、超分、去雨雾等低层视觉论文。排除人脸、医学、已见论文和无法提取连续正文者。站内相对 PDF 路径（含开头斜杠）按 SHA-256 升序，取前 18 篇。若不足，按同样方法从 WACV 2023 补足。由未接触检索代码和测量结果的另一名代理完成选文及标注，逐篇核对唯一原句、原页及文件摘要。

沿用单篇离线 BM25、原分块、六条候选和四条可见引用。每篇依次问方法、设置、评价三个中文问题，以同篇、同物理页、同一完整目标原句为命中标准。主指标为正序三条目标均展示的篇数，另记录方法入选、完整预览、展示、问题置末及六序差异。单问单独统计，六次排列不作独立样本。

选文在 WACV 2024 的 846 个相对路径中，按区分大小写的文件名正则 `Super-Resolution|Image_Restoration|Image_Denoising|Denoising_Transformer|Image_Enhancement|Document_Enhancement|Image_Inpainting|Noise_Removal|Exposure_Correction|Shadow_Removal|Haze_Removal|Reflection_Removal|Deblurring|Low-Light|Deraining|Restoring_Degraded|Restoration_of_Digitized` 匹配，剔除 `Face|NeRF|Flow_Field|SupeRVol|MRI` 后有 33 篇备选。

前 18 篇均有可提取正文，共 188 页，见[论文清单](zh_coverage_wacv24_v1.json)。排除人脸专用任务，通用复原中同时使用人脸和其他场景的 UGPNet、CVSA 仍保留。评分参数为 `--replication 题单文件的SHA256`。
