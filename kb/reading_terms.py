"""Local Chinese reading terms. Only the bounded subquestion probe uses inflections."""
from __future__ import annotations

# Short phrases are kept together for scoring. Do not derive answers, model
# names, units or numerical values from a translation.
READING_TERMS = (
    (r"归一化", "normalization"), (r"激活函数", "activation function"),
    (r"损失", "loss"), (r"正则化", "regularization"), (r"约束", "constraint"),
    (r"目标函数", "objective function"), (r"梯度", "gradient"), (r"收敛", "convergence"),
    (r"编码器", "encoder"), (r"解码器", "decoder"), (r"主干", "backbone"),
    (r"分支", "branch"), (r"残差", "residual"), (r"跳跃连接|跳连", "skip connection"),
    (r"上采样", "upsampling"), (r"下采样", "downsampling"), (r"池化", "pooling"),
    (r"控制", "control"), (r"信号", "signal"), (r"语义", "semantic"), (r"交互", "interact"),
    (r"适配器", "adapter"), (r"连接器|连接组件", "connector"), (r"预测", "prediction"),
    (r"视角|视点", "view"), (r"细化|精化", "refine"), (r"增强", "enhance"), (r"泛化", "generalization"),
    (r"图结构|图神经|图(?=中.{0,3}边)|图算法", "graph"), (r"图中.{0,3}边", "edge"),
    (r"镜头|透镜", "lens"), (r"光学", "optical"), (r"陀螺仪", "gyro gyroscope"),
    (r"抖动", "shake"), (r"频带|子带", "subband"), (r"事件", "event"), (r"生成(?!器)", "generate"),
    (r"自训练", "self training"), (r"伪标签", "pseudo label"), (r"教师", "teacher"), (r"学生", "student"),
    (r"重建", "reconstruction"), (r"对齐|配准", "alignment"), (r"校准|标定", "calibration"),
    (r"插值", "interpolation"), (r"重采样", "resampling"), (r"偏移", "offset"),
    (r"变换", "transform"), (r"矩阵", "matrix"), (r"分解", "decomposition"),
    (r"掩码|掩膜", "mask"), (r"遮挡", "occlusion"), (r"相关性", "correlation"),
    (r"噪声", "noise"), (r"细节", "detail"), (r"伪影", "artifact"), (r"失真", "distortion"),
    (r"结构", "structure"), (r"阶段", "stage"), (r"自适应", "adaptive"),
    (r"动态", "dynamic"), (r"局部", "local"), (r"全局", "global"),
    (r"融合", "fusion"), (r"映射", "mapping"), (r"转换", "convert"),
    (r"属性", "attribute"), (r"表征", "representation"), (r"提取", "extract"),
    (r"判别器?", "discriminator"), (r"生成器", "generator"), (r"潜在空间|潜空间", "latent space"),
    (r"引导", "guidance"), (r"先验", "prior"), (r"反向传播", "backpropagation"),
    (r"对称", "symmetric"), (r"视频", "video"), (r"帧(?!率)", "frame"), (r"光流", "optical flow"),
    (r"区域", "region"), (r"深度图", "depth map"), (r"宽度", "width"), (r"高度", "height"),
    (r"运动", "motion"), (r"颜色|色彩", "color"), (r"纹理", "texture"),
    (r"通道", "channel"), (r"传感器", "sensor"), (r"相机", "camera"),
    (r"曝光", "exposure"), (r"光谱", "spectral"), (r"空间分辨率", "spatial resolution"),
    (r"像素", "pixel"), (r"裁剪|裁切", "crop"), (r"边界|边缘", "boundary"),
    (r"计算前", "compute measure"), (r"处理图像", "processing"),
    (r"场景", "scene"), (r"室内", "indoor"), (r"室外", "outdoor"),
    (r"输入", "input"), (r"输出", "output"), (r"随机", "random"), (r"配对|成对", "pair"),
    (r"划分", "split"), (r"验证集", "validation"), (r"轮数|训练轮", "epoch"),
    (r"运行时间|执行时间|推理用时", "runtime"), (r"计算量", "computation flop"), (r"参数量|参数个数", "parameter"),
    (r"推理速度|运行速度", "speed"), (r"硬件", "hardware"),
    (r"增益", "gain"), (r"消耗|占用", "consumption"), (r"提高|提升", "improvement"),
    (r"越高|越大", "higher"), (r"越低|越小", "lower"), (r"越好", "better"),
    (r"对比|比较", "comparison"), (r"基线", "baseline"), (r"消除|移除", "remove"),
    (r"不足|局限|限制", "limitation"), (r"失败", "failure"), (r"鲁棒", "robust"),
)

# The BM25 index stores word forms, while the evidence scorer uses concepts.
# Bridge frequent inflections without issuing another index request.
_FORMS = {
    "flop": "flops", "dataset": "datasets", "image": "images", "metric": "metrics", "sample": "samples",
    "component": "components", "module": "modules", "feature": "features", "frame": "frames",
    "iteration": "iterations", "epoch": "epochs", "step": "steps", "benchmark": "benchmarks",
    "kernel": "kernels", "patch": "patches", "parameter": "parameters", "loss": "losses",
    "training": "trained", "pretraining": "pretrained", "evaluation": "evaluate",
    "adapter": "adaptor", "view": "views", "refine": "refinement", "signal": "signals",
    "interact": "interaction", "event": "events", "edge": "edges", "shake": "shakes",
    "reconstruction": "reconstruct", "alignment": "align", "transform": "transformation",
    "artifact": "artifacts", "detail": "details", "stage": "stages", "offset": "offsets",
    "reduce": "reduced", "crop": "cropped", "embedding": "embeddings", "attribute": "attributes",
}


def probe_forms(terms: list[str]) -> list[str]:
    extra = dict.fromkeys(_FORMS[t] for t in terms if t in _FORMS and _FORMS[t] not in terms)
    return [*terms, *list(extra)[:6]]
