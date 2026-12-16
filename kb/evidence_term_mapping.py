from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from typing import Iterable


_UNICODE_HYPHEN_RE = re.compile(r"[\u2010-\u2015\u2212]")


def _normalize_surface_unicode(value: object) -> str:
    s = str(value or "")
    if not s:
        return ""
    if not s.isascii():
        s = unicodedata.normalize("NFKC", s)
        s = _UNICODE_HYPHEN_RE.sub("-", s)
    return s


_ASCII_STOPWORDS = {
    "about", "after", "also", "and", "are", "based", "because", "between",
    "does", "from", "have", "into", "more", "paper", "results", "that",
    "their", "there", "these", "this", "through", "using", "which", "with",
}


_GENERIC_METHOD_IDENTITIES = {
    "2d",
    "3d",
    "3dgs",
    "ai",
    "apd",
    "ber",
    "ccd",
    "cmos",
    "cnn",
    "cnr",
    "cpu",
    "cvpr",
    "daq",
    "dcnn",
    "dl",
    "dmd",
    "dnn",
    "dof",
    "doi",
    "emccd",
    "fid",
    "flops",
    "fov",
    "fpa",
    "fpga",
    "fps",
    "gan",
    "gpu",
    "iccv",
    "icip",
    "ieee",
    "iou",
    "ir",
    "laser",
    "led",
    "lidar",
    "lpips",
    "lpr",
    "lsa",
    "lstm",
    "lwir",
    "macs",
    "mae",
    "mlp",
    "moem",
    "mri",
    "mse",
    "natphoton",
    "nerf",
    "nir",
    "oe",
    "oled",
    "pdf",
    "peled",
    "pmt",
    "pnsr",
    "psnr",
    "rgb",
    "rmse",
    "rnn",
    "sci",
    "slm",
    "snr",
    "sota",
    "spad",
    "spi",
    "spie",
    "ssim",
    "swir",
    "thz",
    "unet",
    "uv",
    "vae",
    "vit",
}
_METHOD_IDENTITY_EQUIVALENTS = (
    frozenset({"piln", "ilnet"}),
    frozenset({"n2n", "noise2noise"}),
    frozenset({"n2v", "noise2void"}),
    frozenset({"n2s", "noise2self"}),
)


def specific_method_identities(value: object) -> set[str]:
    """Extract distinctive mixed-case/acronym method or paper identifiers."""

    identities: set[str] = set()
    # Split on hyphens instead of treating an entire bibliographic filename
    # prefix (for example ``OE-2007-Single-shot``) as one mixed-case method
    # identifier. Distinctive model names such as SCIGS, SCINeRF and NAFNet
    # remain single alphanumeric tokens and are still protected.
    surface = _normalize_surface_unicode(value)
    for token in re.findall(r"\b[A-Za-z][A-Za-z0-9]{2,}\b", surface):
        if sum(1 for char in token if char.isupper()) < 2:
            continue
        normalized = token.lower().strip("-")
        if normalized and normalized not in _GENERIC_METHOD_IDENTITIES:
            identities.add(normalized)
    # Comparison tables commonly spell out the basis name while answer prose
    # uses HSI/FSI. Treat those as the same method identity only in explicit
    # single-pixel-imaging context; plain Fourier/Hadamard mathematics remains
    # too broad to act as a paper/method identifier.
    surface_low = surface.lower()
    single_pixel_context = bool(
        re.search(r"\bsingle[-\s]?pixel\s+imaging\b|\bspi\b", surface_low)
    )
    if single_pixel_context and "hadamard" in surface_low:
        identities.add("hsi")
    if single_pixel_context and "fourier" in surface_low:
        identities.add("fsi")
    if re.search(r"\binterferometric\s+image\s+scanning\s+microscopy\b", surface_low):
        identities.add("iism")
    if re.search(
        r"\bquantum\s+correlation\s+light[-\s]?field\s+microscope\b",
        surface_low,
    ):
        identities.add("qclfm")
    return identities


def method_identity_conflicts(claim: object, evidence: object) -> bool:
    """Return true when both sides name disjoint distinctive methods/papers."""

    claim_ids = specific_method_identities(claim)
    evidence_ids = specific_method_identities(evidence)
    if not claim_ids or not evidence_ids:
        return False
    if claim_ids & evidence_ids:
        return False
    return not any(
        bool(claim_ids & equivalents) and bool(evidence_ids & equivalents)
        for equivalents in _METHOD_IDENTITY_EQUIVALENTS
    )


# Conservative aliases used only to align Chinese questions and summaries with
# English academic source passages. Values intentionally mirror terms commonly
# written verbatim in papers; they are never used to generate user-facing prose.
_CJK_EVIDENCE_HINTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (r"信号", ("signal",)),
    (r"逐像素", ("pixel", "wise")),
    (r"(?:不是|并非|不)逐像素独立", ("not",)),
    (r"\binvariance\b", ("invariant",)),
    (r"\bheld[- ]out\s+coordinates?\b", ("subset", "dimensions")),
    (r"空间相关噪声", ("spatially", "correlated", "noise")),
    (r"从噪声分布中?采样", ("sample", "noise", "distribution")),
    (r"已知(?:的)?噪声分布", ("known", "noise", "distribution")),
    (r"已知(?:的)?噪声模型", ("known", "noise", "model")),
    (r"已知(?:的)?[、，]?(?:且)?(?:可(?:以)?|能(?:够)?)从中采样的噪声分布", ("known", "noise", "distribution", "sample")),
    (r"已知(?:的)?[、，]?(?:且)?可采样的噪声分布", ("known", "noise", "distribution", "sample")),
    (r"从(?:该|此)分布中?采样", ("sample", "distribution")),
    (r"\bi\.\s*i\.\s*d\.|\biid\b|独立同分布", ("independent", "identically", "distributed")),
    (r"有限(?:数据|样本)", ("finite", "data")),
    (r"方差", ("variance",)),
    (r"估计(?:量|值)?", ("estimate", "estimator")),
    (r"污染|损坏", ("corruptions", "corrupted")),
    (r"目标", ("targets", "target")),
    (r"噪声|带噪|含噪", ("noise", "noisy")),
    (r"(?:一次|单次|单个|一个)(?:含噪|带噪)(?:实现|观测)", ("single", "noisy", "realization")),
    (r"条件期望|条件均值", ("conditional", "expected", "expectation")),
    (r"零均值", ("zero", "mean")),
    (r"干净(?:标签|目标|图像|信号)", ("clean", "target", "image", "signal")),
    (r"(?:带噪)?图像对|配对(?:数据|图像)", ("image", "pairs")),
    (r"(?:一|单)张带噪(?:图|图像)", ("single", "noisy", "image")),
    (r"平均", ("average", "mean")),
    (r"样本", ("samples",)),
    (r"像素邻域", ("pixel", "neighborhood")),
    (r"条件独立", ("conditional", "independent", "independence")),
    (r"独立", ("independent", "independence")),
    (r"信号(?:(?:中|具有|有|存在|的|统计|一定)\s*){0,4}(?:相关|依赖)", ("signal", "statistical", "dependencies")),
    (r"真实信号", ("true", "signal")),
    (r"特征组", ("groups", "features")),
    (r"预测", ("predict", "predictions")),
    (r"损失", ("loss",)),
    (r"监督", ("supervised",)),
    (r"最小化", ("minimizing", "minimize")),
    (r"去噪器", ("denoiser",)),
    (r"高斯去噪", ("gaussian", "denoising")),
    (r"超分辨(?:率)?", ("super", "resolution", "sisr")),
    (r"(?:JPEG\s*)?去块", ("jpeg", "deblocking")),
    (r"池化", ("pooling",)),
    (r"卷积核|卷积滤波器", ("convolutional", "filters", "kernel")),
    (r"感受野", ("receptive", "field")),
    (r"网络深度|深度为", ("depth",)),
    (r"移除|去掉", ("remove", "removed")),
    (r"最优", ("optimal",)),
    (r"中值|中位", ("median",)),
    (r"非局部均值", ("non", "local", "means")),
    (
        r"(?:传统|去噪|方法|算法).{0,12}校准|校准.{0,12}(?:传统|去噪|方法|算法)",
        ("calibrate", "calibration"),
    ),
    (r"照片|摄影", ("photographic", "photography")),
    (r"磁共振", ("mri", "magnetic", "resonance")),
    (r"不变(?:性|函数)", ("invariant", "functions")),
    (r"虚拟(?:帧|图像)", ("virtual", "image")),
    (r"压缩(?:图像|测量)", ("compressed", "image", "measurement")),
    (r"掩模|掩码", ("mask", "masks")),
    (r"曝光时间", ("exposure", "time")),
    (r"求和", ("sum",)),
    (r"调制", ("modulation", "modulated")),
    (r"逐元素相乘|按元素相乘|对应掩模调制", ("multiplication",)),
    (
        r"\u7a00\u758f(?:\u5316)?\u6b63\u5219(?:\u5316)?",
        ("sparsity", "sparse", "regularization"),
    ),
    (r"\u526a\u679d", ("pruning", "pruned", "prune")),
    (
        r"\u8282\u70b9(?:\u7ea7|.{0,6}\u7c92\u5ea6)",
        ("node", "level"),
    ),
    (
        r"\u8fb9(?:\u7ea7|.{0,6}\u7c92\u5ea6)",
        ("edge", "level"),
    ),
    (r"\u53ef\u89e3\u91ca", ("interpretability", "interpretable")),
    (r"边界框|框提示", ("bounding", "boxes", "prompt")),
    (r"提示编码器|提示编码", ("prompt", "encoder", "encoding")),
    (r"位置编码", ("positional", "encoding")),
    (r"交叉注意力", ("cross", "attention")),
    (r"医学(?:目标|图像)", ("medical", "image")),
    (
        r"\u65f6\u95f4\u6233\s*token|\u65f6\u95f4\s*token|\u65f6\u5e8f\s*token",
        ("temporal", "timestamp", "token"),
    ),
    (
        r"(?:\u53d8\u91cf|\u53d8\u4f53)(?:\u7ea7)?\s*(?:\u4f5c\u4e3a|\u4e3a)?\s*token",
        ("variate", "variable", "token"),
    ),
    (r"\u901a\u9053\u72ec\u7acb", ("channel", "independent", "independence")),
    (r"\u81ea\u6ce8\u610f\u529b", ("self", "attention")),
    (r"\u957f\u671f\u4f9d\u8d56|\u957f\u7a0b\u4f9d\u8d56", ("long", "dependency", "dependencies")),
    (r"\u5206\u89e3", ("decomposition", "decomposed")),
    (r"\u5168\u5c40\u8f6e\u5ed3|\u5168\u5c40\u8d8b\u52bf", ("global", "profile", "trend")),
    (r"\u7ec6\u8282\u7ed3\u6784", ("detailed", "structures")),
    (
        r"\u957f\u671f(?:\u5e8f\u5217|\u65f6\u95f4\u5e8f\u5217)?\u9884\u6d4b|\u957f\u5e8f\u5217\u9884\u6d4b",
        ("long", "term", "series", "forecasting"),
    ),
    (r"\u591a\u53d8\u91cf\u957f\u671f\u9884\u6d4b", ("multivariate", "long", "term", "forecasting")),
    (r"\u591a\u53d8\u91cf", ("multivariate",)),
    (r"\u5355\u53d8\u91cf", ("univariate",)),
    (r"\u9891\u7387(?:\u57df|\u589e\u5f3a)", ("frequency", "domain", "enhanced")),
    (r"\u5085\u91cc\u53f6", ("fourier", "transform")),
    (r"\u7a00\u758f\u8868\u793a", ("sparse", "representation")),
    (r"\u8f93\u5165\u957f\u5ea6", ("input", "length")),
    (r"\u9884\u6d4b\u957f\u5ea6", ("prediction", "length")),
    (r"\u57fa\u51c6\u6570\u636e\u96c6", ("benchmark", "datasets")),
    (r"\u5c40\u90e8\u8bed\u4e49\u4fe1\u606f", ("local", "semantic", "information")),
    (
        r"\u6ce8\u610f\u529b\u56fe.{0,24}(?:\u8ba1\u7b97|\u5185\u5b58).{0,24}\u4e8c\u6b21\u65b9\u51cf\u5c11",
        ("attention", "maps", "computation", "memory", "quadratically", "reduced"),
    ),
    (r"\u5173\u6ce8.{0,8}\u66f4\u957f.{0,8}\u5386\u53f2", ("attend", "longer", "history")),
    (r"\u53d8\u91cf\u4e2d\u5fc3|\u53d8\u4f53\u4e2d\u5fc3", ("variate", "centric", "representations")),
    (r"\u65e0\u610f\u4e49.{0,8}\u6ce8\u610f\u529b\u56fe", ("meaningless", "attention", "maps")),
    (r"\u5012\u7f6e(?:\u67b6\u6784|\u7ed3\u6784)?", ("inverted", "architecture")),
    (r"\u53d8\u91cf\u76f8\u5173\u6027", ("multivariate", "correlations")),
    (r"\u5e8f\u5217\u8868\u793a", ("series", "representations")),
    (
        r"\u672a\u6765.{0,20}\u63a2\u7d22.{0,20}\u9884\u8bad\u7ec3",
        ("future", "explore", "pretraining"),
    ),
    (r"\u81ea\u76d1\u7763\u8868\u793a\u5b66\u4e60", ("self", "supervised", "representation", "learning")),
    (r"\u591a\u5468\u671f", ("multi", "periodicity")),
    (r"\u5468\u671f\u5185", ("intraperiod",)),
    (r"\u5468\u671f\u95f4", ("interperiod",)),
    (r"\u63d2\u8865", ("imputation",)),
    (r"\u5206\u7c7b", ("classification",)),
    (r"\u5f02\u5e38\u68c0\u6d4b", ("anomaly", "detection")),
    (r"各类(?:单光子)?探测器|探测器类型", ("detector", "detectors")),
    (r"物理原理|工作原理|技术原理", ("physical", "principles")),
    (
        r"制造难度|制造挑战|制造工艺(?:复杂|困难)",
        ("complexity", "manufacturing", "challenges"),
    ),
    (r"适用场景|应用场景|推广应用", ("applications", "adoption")),
    (r"深度学习|神经网络", ("deep", "learning", "neural", "network")),
    (r"物理信息|物理先验|物理约束", ("physics", "informed", "physical")),
    (r"重建", ("reconstruction", "reconstruct", "reconstructed")),
    (r"图像质量|重建质量|画质|保真", ("image", "quality", "fidelity")),
    (r"成像效率", ("imaging", "efficiency")),
    (r"噪声鲁棒性|抗噪(?:能力|性能)?", ("noise", "robustness")),
    (r"制造(?:工艺)?复杂|复杂.{0,6}制造", ("complexity", "complex", "manufacturing", "craft")),
    (r"成本高|高成本", ("high", "cost")),
    (r"低温|特殊(?:工作)?条件", ("low", "temperature", "special", "conditions")),
    (r"重建速度|采集速度|速度|加速|更快", ("speed", "fast", "faster", "acquisition")),
    (r"泛化", ("generalization", "generalize")),
    (r"训练", ("training", "train")),
    (r"(?:更多|额外)(?:的)?训练信息", ("additional", "information")),
    (r"胜过|优于", ("outperform", "outperforms", "outperforming")),
    (r"过拟合", ("overfitting", "overfit")),
    (r"可解释", ("interpretability", "interpretable")),
    (r"测量次数|测量", ("measurement", "measurements")),
    (r"采样率|采样比例|欠采样", ("sampling", "ratio", "undersampling")),
    (r"信噪比|信号噪声比", ("signal", "noise", "ratio", "snr")),
    (r"分辨率|超分辨", ("resolution", "super", "spatial")),
    (r"光学切片|光学层切", ("optical", "sectioning")),
    (r"厚样本", ("thick", "samples")),
    (r"探测器尺寸", ("detector", "size")),
    (r"探测器积分时间|积分时间", ("detector", "integration", "time")),
    (r"位置.{0,8}角度|角度.{0,8}位置", ("position", "angular", "information")),
    (r"独立(?:的)?相机|不同(?:的)?相机|分别.{0,10}相机", ("separate", "cameras", "measured")),
    (r"景深", ("depth", "field", "dof")),
    (r"重聚焦|重新对焦|离焦", ("digital", "refocusing", "focus")),
    (r"光线追迹|光线追踪", ("ray", "tracing")),
    (r"波传播|波动传播", ("wave", "propagation")),
    (r"两步|两个步骤", ("two", "steps")),
    (r"相位步进|相移", ("phase", "stepping")),
    (r"拍频|差频", ("beat", "frequency")),
    (r"奈奎斯特", ("nyquist", "sampling", "criterion")),
    (
        r"整数个(?:拍频|差频)周期|(?:拍频|差频)周期.{0,8}整数个",
        ("integer", "number", "beating", "cycles", "displayed", "pattern"),
    ),
    (r"反射光(?:场|电场)?", ("reflected", "electric", "fields")),
    (r"散射光(?:场|电场)?", ("scattered", "electric", "fields")),
    (r"折射率", ("refractive", "index", "medium")),
    (r"轴向位置", ("axial", "position", "scatterer")),
    (r"照明波长|波长", ("illumination", "wavelength")),
    (r"外差全息|异频全息", ("heterodyne", "holography")),
    (r"频分复用|频率复用", ("frequency", "division", "multiplexed", "multiplexing")),
    (r"多方向照明|不同照明方向", ("multiple", "illumination", "directions")),
    (r"并行化|并行编码|并行", ("parallelize", "parallel", "encoding")),
    (r"载波|子载波", ("carrier", "subcarrier", "frequencies")),
    (r"单张压缩图|单幅压缩图|一次压缩观测", ("single", "compressed", "image")),
    (r"动态.{0,4}(?:3d|三维).{0,4}场景|动态场景", ("dynamic", "scenes", "3d")),
    (r"显式.{0,4}(?:3d|三维)|显式场景", ("explicit", "scene", "3d")),
    (r"变体|适配|改进|核心新意|3DGS\s*本身", ("variant", "adapt", "propose")),
    (r"整个视场|全视场|视场其余区域", ("entire", "field", "view")),
    (r"普通\s*zoom|简单变焦|局部放大", ("unlike", "simple", "zoom", "every", "frame")),
    (r"中央凹(?:区域)?|中央区|焦点区域|焦区|运动区域|高分辨率区", ("foveal", "region", "fovea")),
    (r"快速变化|快速记录|快变(?:特征|区域)?", ("rapidly", "records", "quickly", "changing", "features")),
    (
        r"连续多帧|连续帧|慢变化区域|缓慢(?:变化|演变)|慢变(?:区域)?|"
        r"多帧累积|跨(?:连续)?多帧|累积细节",
        ("accumulating", "detail", "consecutive", "frames", "slowly", "evolving"),
    ),
    (r"动态超采样", ("dynamic", "supersampling")),
    (r"顺序自适应|序贯自适应", ("sequential", "adaptive")),
    (r"压缩感知", ("compressed", "compressive", "sensing")),
    (r"支撑集恢复|稀疏支撑恢复|主要保证恢复", ("signal", "support", "recovery")),
    (r"蒸馏感知", ("distilled", "sensing")),
    (
        r"自监督|不依赖成对真值|无需成对真值|"
        r"无需真实图像标签|不需要.{0,18}成对.{0,18}(?:图像|训练)?标签",
        ("self", "supervised", "labels"),
    ),
    (
        r"(?:物理采集的?)?\s*(?:1\s*D|一维)\s*信号|"
        r"单像素探测器.{0,12}(?:采集|采样).{0,8}信号",
        ("1d", "signals", "collected", "single", "pixel", "detector"),
    ),
    (
        r"作为.{0,10}(?:监督信号|训练标签|标签)|"
        r"用于.{0,12}(?:自适应)?优化.{0,12}重建",
        ("used", "labels", "adaptively", "optimizing", "reconstructing"),
    ),
    (r"图像循环|图像闭环|image-loop", ("image", "loop", "iteration")),
    (
        r"循环回.{0,24}(?:网络)?输入|半成品.{0,24}输入",
        ("input", "subsequent", "iteration"),
    ),
    (r"原始随机信号", ("randomly", "signal")),
    (r"分块|基于部件|特征分块|part-based", ("part", "based", "finer", "grained", "details")),
    (r"入射照明功率|照明功率", ("incident", "illumination", "power")),
    (r"降低约?(?:10|十)倍|低十倍|十分之一", ("tenfold", "lower")),
    (r"光损伤|光毒性", ("photodamage", "phototoxicity")),
    (r"活细胞", ("live", "cells", "photodamage")),
    (r"波长|波段|非可见光|红外|太赫兹", ("wavelengths", "outside", "fpa", "technology")),
    (r"高帧率", ("high", "frame", "rates")),
    (r"光度立体", ("photometric", "stereo")),
    (
        r"(?:四个|四路|多个).{0,18}(?:空间(?:上)?分离.{0,12})?(?:单像素)?探测器",
        ("four", "spatially", "separated", "single", "pixel", "detectors"),
    ),
    (
        r"(?:约\s*)?8\s*帧(?:/|每)?秒|每秒\s*(?:约\s*)?8\s*帧",
        ("frames", "per", "second"),
    ),
    (r"危险气体泄漏|气体泄漏", ("hazardous", "gas", "leaks", "visualization")),
    (r"自动驾驶|三维态势感知|3D\s*态势感知", ("autonomous", "vehicles", "3d", "situation", "awareness")),
    (r"空间域", ("spatial", "domain")),
    (r"变换域", ("transform", "domain")),
    (r"暗计数", ("dark", "count")),
    (r"探测效率", ("detection", "efficiency")),
    (r"时间抖动|时序抖动", ("time", "jitter")),
    (r"后脉冲", ("afterpulsing", "afterpulse")),
    (r"串扰", ("crosstalk",)),
    (r"死区时间", ("dead", "time")),
    (r"银(?:层|膜|掩模)?|银质|\bAg\b", ("silver", "ag")),
    (r"铬(?:层|膜|掩模)?|铬质|\bCr\b", ("chromium", "cr")),
    (r"反射率|反光率", ("reflectivity", "reflectance")),
    (r"透射率|透光率", ("transmissivity", "transmittance")),
    (r"互补(?:图案|模式)", ("complementary", "patterns")),
    (r"对比度", ("contrast",)),
    (r"泊松", ("poisson",)),
    (
        r"(?:照明图案|投影端).{0,24}(?:散射|非理想聚焦|模糊)|非理想聚焦",
        ("illumination", "patterns", "scattering", "non", "ideal", "focus", "blur"),
    ),
    (r"空间下采样|图案分辨率有限", ("spatial", "downsampling", "limited", "resolution", "patterns")),
    (
        r"机械抖动|相对错位|乘性波动",
        ("mechanical", "jitters", "relative", "misalignment", "multiplicative", "fluctuations"),
    ),
    (
        r"探测路径.{0,24}(?:散射|模糊)|散射缺陷",
        ("detection", "path", "scattering", "imperfections", "further", "blur"),
    ),
    (r"光子散粒噪声|散粒噪声", ("photon", "shot", "noise", "poisson")),
    (r"电子噪声", ("electronic", "noise")),
    (
        r"整个场景.{0,16}(?:光强|积分)|全局测量",
        ("single", "pixel", "detector", "integrates", "light", "intensities", "entire", "scene", "readout"),
    ),
    (
        r"传播到整幅图像|扩散到整幅图像|全局污染",
        ("propagate", "spread", "entire", "image", "reconstruction"),
    ),
    (r"单像素(?:成像|相机)?", ("single", "pixel")),
    (r"鬼成像|关联成像", ("ghost", "correlated", "imaging")),
    (r"光场(?:显微(?:镜)?)?", ("light", "field", "microscope", "microscopy")),
    (r"量子关联|光子对", ("quantum", "correlation", "photon", "pairs")),
    (r"体积重建|三维重建", ("volumetric", "3d", "reconstruction")),
    (r"微米", ("micron", "microns")),
    (r"像素阵列", ("pixel", "array")),
    (r"光栅扫描", ("raster", "scan")),
    (r"基函数扫描|基扫描", ("basis", "scan")),
    (r"压缩采样", ("compressive", "sampling")),
    (r"均方误差", ("mse", "mean", "squared", "error")),
    (r"光子计数", ("photon", "counting")),
    (r"哈达玛", ("hadamard",)),
    (r"空间光调制器", ("spatial", "light", "modulator", "slm")),
    (r"数字微镜(?:器件)?", ("digital", "micromirror", "device", "dmd")),
    (r"雪崩光电二极管", ("avalanche", "photodiode", "apd")),
    (r"数据依赖|样本稀缺|标注数据", ("data", "datasets", "reliance", "labeled", "training")),
    (r"抗干扰|散射介质|湍流|散斑", ("scattering", "media", "turbulence", "interference", "speckle")),
    (r"伪影|失真", ("artifacts", "distortion")),
    (r"低光|弱光|光子级", ("photon", "level", "low", "light")),
    (r"无监督|小样本|半监督", ("unsupervised", "few", "shot", "semi", "supervised")),
    (r"低频|高频|空间频率|能量集中", ("low", "high", "frequency", "frequencies", "spectrum", "energy")),
    (r"激光雷达", ("lidar", "radar")),
    (r"图像无关|免成像", ("image", "free", "classification")),
    (r"钙钛矿", ("perovskite",)),
    (r"双腔|微腔|谐振腔", ("dual", "cavity", "microcavity")),
    (r"激射阈值|低阈值", ("lasing", "threshold", "low")),
    (r"电驱动|脉冲电激发", ("electrically", "driven", "pulsed", "electrical", "excitation")),
)


_COMPILED_CJK_EVIDENCE_HINTS = tuple(
    (re.compile(pattern, re.IGNORECASE), aliases)
    for pattern, aliases in _CJK_EVIDENCE_HINTS
)


# For a negative shortcut every alternative must start with a mandatory
# Han literal, escaped or plain. Keep grouped, optional and English terms
# on both paths. Splitting inside a group can only retain extra candidates.
_HAS_HAN = re.compile(r"[\u3400-\u9fff]")
_HAN_START = re.compile(r"(?:[\u3400-\u9fff]|\\u[4-9][A-Fa-f0-9]{3})(?![*?{])")
_NON_HAN_HINTS = tuple(
    (pattern, aliases) for pattern, aliases in _COMPILED_CJK_EVIDENCE_HINTS
    if any(not _HAN_START.match(branch) for branch in pattern.pattern.split("|"))
)


def canonical_evidence_term(term: str) -> str:
    return {'unbiasedness': 'unbiased', 'invariance': 'invariant'}.get(term.lower(), term.lower())


@lru_cache(maxsize=512)
def _alignment_token_snapshot(text: str, extra_stopwords: frozenset[str]) -> frozenset[str]:
    """Share only immutable tokenization results; support checks still run."""
    stopwords = set(_ASCII_STOPWORDS)
    stopwords.update(extra_stopwords)
    tokens = {
        canonical_evidence_term(token)
        for token in re.findall(r"[a-z0-9]+", text.lower())
        if (len(token) >= 3 or token in {"2d", "3d"}) and token not in stopwords
    }
    hints = _COMPILED_CJK_EVIDENCE_HINTS if _HAS_HAN.search(text) else _NON_HAN_HINTS
    for pattern, aliases in hints:
        if pattern.search(text):
            tokens.update(aliases)
    # One converted HSI/FSI benchmark table carries the obvious OCR/header
    # transposition ``PNSR`` even though the surrounding prose defines PSNR.
    # Treat it as the canonical metric for evidence alignment only; the source
    # text itself remains untouched.
    if "pnsr" in tokens:
        tokens.add("psnr")
    return frozenset(tokens)


def evidence_alignment_tokens(
    value: object,
    *,
    extra_stopwords: Iterable[str] | None = None,
) -> set[str]:
    """Return English evidence tokens and deterministic Chinese aliases.

    Callers receive their own mutable set. Locale, evidence coordinates and
    support decisions are not cached, and different stopword sets stay apart.
    """
    stopwords = frozenset(str(item or "").strip().lower() for item in (extra_stopwords or ()))
    return set(_alignment_token_snapshot(_normalize_surface_unicode(value), stopwords))


__all__ = [
    "evidence_alignment_tokens",
    "method_identity_conflicts",
    "specific_method_identities",
]
