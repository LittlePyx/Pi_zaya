"""Bounded, bilingual subquestion analysis shared by retrieval, excerpt selection and the reader."""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from kb.reading_terms import READING_TERMS
from kb.render_computation_cache import memoize_render_computation
from kb.retrieval_query_terms import DATA_ORIGIN, DIRECT_PROMPT_STOP_TOKENS

_SPLIT = re.compile(
    r"[?？；;！。\n]+|(?<!\d)\.\s+(?=[A-Z])|"
    r"\s+(?:and|while|but|whereas)\s+(?=(?i:what|how|which|when|where|why|who|did|is|are|can|does)\b)"
    r"|，(?=[^。？！]{1,72}(?:什么|怎样|如何|多少|哪|是否))", re.I,
)
_STOP = DIRECT_PROMPT_STOP_TOKENS | {
    "was", "were", "being", "did", "they", "these", "those", "this", "them", "their", "then", "than",
    "use", "uses", "using", "used", "based", "compare", "comparison", "contrast", "between", "also", "both",
    "different", "each", "such", "through", "many", "much", "other", "during", "across", "far", "supply",
    "provide", "provides", "do", "away", "there", "under", "may", "its", "can", "been", "could", "result", "results",
}
# Small local vocabulary for measurements and experimental settings.
# These aliases never enter a translation or generation prompt.
_ROLES = tuple((re.compile(pattern, re.I), tokens) for pattern, tokens in (
    (r"多少|数值|取值|大小|多大|多久|多远|频率|温度|不确定度|尺寸|评估结果|得分|\b(?:how (?:many|much|far|fast|long)|(?:bit|frame)?rates?|interval|fraction|accuracy|size|inferred|estimated|measured|value|magnitude|error|delay|width|duration|distance)\b", "quantity"),
    (r"步数|步长|迭代步", "step"), (r"预热", "warmup"), (r"预训练", "pretraining"), (r"训练", "training"),
    (r"微调训练", "finetuning"), (r"(?<=\d)轮|训练轮数", "epoch"),
    (r"温度", "temperature"), (r"电压", "voltage"), (r"功率", "power"),
    (r"中心区", "central"), (r"全局", "global"), (r"局部", "local"),
    (r"时间(?!一致性)|时刻|日期", "time date"), (r"时长|多久|(?<!应)用时", "duration time"), (r"延迟|时延", "delay latency"),
    (r"不确定|误差|精度", "uncertainty error accuracy"), (r"振幅|幅度", "amplitude"),
    (r"\bhow far\b|距离|多远", "distance"), (r"偏差|偏置", "bias"), (r"频率|频段", "frequency"),
    (r"测量|测得", "measurement"), (r"波长", "wavelength"), (r"光源", "light source"),
    (r"图案", "pattern"), (r"互补", "complementary"), (r"调制", "modulation"), (r"采样", "sampling"),
    (r"投影", "projection"), (r"重建", "reconstruction"), (r"帧率|\bframerates?\b", "frame rate"),
    (r"采样率", "sampling rate"), (r"比特率|(?<![误错编解])码率|\bbitrates?\b", "bit rate"),
    (r"分辨率", "resolution"), (r"微镜阵列|微镜器件", "digital micromirror device dmd"),
    (r"位置", "position"), (r"向量", "vector"), (r"卷积", "convolution"), (r"噪声", "noise"),
    (r"批量|批次", "batch size"), (r"权重", "weight"), (r"衰减", "decay"), (r"动量", "momentum"),
    (r"迭代", "iteration"), (r"初始化", "initialization"), (r"优化器", "optimizer"), (r"默认", "default"),
    (r"统计|方差|均值", "statistics variance mean"), (r"估计|估算", "estimate"),
    # Keep the subject of a Chinese follow-up when the paper uses English.
    # Share these noun phrases between the bounded probe and the sentence scorer.
    (r"数据集|训练集|测试集|验证集|评估集", "dataset"), (r"基准", "benchmark"),
    (r"指标", "metric"), (r"保真度", "fidelity"), (r"感知", "perceptual"), (r"质量", "quality"),
    (r"时间一致性|时序一致性", "temporal consistency"), (r"真实", "real"), (r"合成", "synthetic"),
    (r"参考图", "reference"), (r"查询图", "query"), (r"图像|(?:参考|查询)图(?!块)", "image"),
    (r"匹配", "matching"), (r"图块|补丁", "patch"), (r"标注", "annotation"),
    (r"组件", "component"), (r"模块", "module"), (r"架构|框架", "architecture framework"), (r"网络", "network"),
    (r"注意力", "attention"), (r"窗口", "window"), (r"特征", "feature"), (r"嵌入", "embedding"),
    (r"预处理", "preprocessing"), (r"数据增强", "augmentation"), (r"调度", "scheduler"),
    (r"学习策略", "learning strategy"), (r"近似", "approximation"),
    (r"子集", "subset"), (r"频域", "frequency domain"), (r"时域", "time domain"), (r"空间域", "spatial domain"),
    (r"降低|减少", "reduce"), (r"推理", "inference"), (r"显存|内存", "memory"),
    (r"假设", "assumption"), (r"高斯", "gaussian"), (r"扩散", "diffusion"), (r"退化", "degradation"),
    (r"前向算子", "forward operator"), (r"滤波器", "filter"), (r"高通", "high pass"),
    (r"模糊核|卷积核", "kernel"), (r"(?<!去)模糊", "blur"), (r"超分辨率", "super resolution"),
    (r"复原|图像恢复", "restoration"), (r"去雾", "dehazing"), (r"去噪", "denoising"),
    (r"去模糊", "deblurring"), (r"低光|弱光", "low light"),
    *READING_TERMS,
    (r"学习率", "learning rate"), (r"消融", "ablation"), (r"实验|测试|评估", "experiment test evaluation"),
))
_MEASUREMENT = re.compile(
    r"(?:^|[^\w])\d+(?:\.\d+)?\s*(?:[%°±]|(?:[kKMGmunpμ]?(?:Hz|m|s|g|eV|W|V|Pa|J|pc|h)|dB|[hH]ours?|steps?|epochs?|years?)\b)"
    r"|[A-Za-zα-ω]\s*=\s*\d"
)
_RANGE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:to\b|[-–—]|至|到)\s*\d+(?:\.\d+)?", re.I)
DIMENSIONS = frozenset({"frequency", "duration", "latency", "distance", "wavelength", "temperature", "delay",
                        "percentage", "fraction", "percent", "频率", "温度", "距离", "时延", "波长"})
_MEASURE_TYPES = (
    ({"frequency", "频率", "频段"}, re.compile(r"\d\s*[mMkKGT]?Hz\b", re.I)),
    ({"length", "distance", "wavelength", "距离", "长度", "波长"}, re.compile(r"\d\s*(?:[a-zA-Zμµ]?m|[kMG]?pc|ly|AU)\b(?!\s*(?:\^?\{?[−+-]\d|⁻))")),
    ({"duration", "elapsed", "latency", "delay", "用时", "时延"}, re.compile(r"\d\s*(?:[fpnμµum]?s|seconds?|minutes?|hours?)\b")),
    ({"accuracy", "error", "fraction", "percent", "percentage"}, re.compile(r"\d\s*%")),
    ({"repetition", "modulation"}, re.compile(r"\d\s*[mMkKGT]?Hz\b", re.I)),
    ({"temperature", "温度"}, re.compile(r"\d\s*(?:°[CF]|K|kelvin|摄氏度)\b")),
)
_EXPERIMENT_ID = re.compile(r"(?<![A-Za-z0-9])[A-Z]{2,9}\d{3,10}(?![A-Za-z0-9])")
_ESTIMATE = re.compile(r"\d\s*(?:±|\+/-)\s*\d")
_WORD_DROP = frozenset(t for t in _STOP if t.isascii()) | frozenset("abcdefghijklmnopqrstuvwxyz")
_WORD = re.compile(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]+")
_JOINED_TERM = re.compile(r"\b(?:crowd[ -]sourc(?:ing|ed|e)|pre[ -]train(?:ing)?|warm[ -]up|fine[ -]tun(?:ing|e))\b")
_CJK_STOP = re.compile(r"什么|多少|分别|如何|为何|怎么|怎样|哪些|哪个|是否|为什么|什么样|[的与和及是为在了]")
_INSTRUCTION = re.compile(
    r"^(?:请(?:核对|注意|区分|勿)|不要|不能用|若无|如果没有|"
    r"(?:do not|don't|keep the|avoid|use only|if (?:not|missing)|cite the|give (?:the )?sources?)\b)", re.I,
)


def _parts(query: str) -> list[str]:
    parts = [part.strip() for part in _SPLIT.split(query) if part.strip()]
    return [p for i, p in enumerate(parts) if not i or not _INSTRUCTION.match(p)]


def _split_mixed_tokens(tokens: list[str]) -> Iterator[str]:
    for token in tokens:
        if token.isascii():
            yield token
        else:
            for unit in _CJK_STOP.split(token):
                for start in range(len(unit) - 1):
                    yield unit[start:start + 2]


def _words(text: str) -> list[str]:
    value = unicodedata.normalize("NFKC", text).casefold()
    if ("pre-" in value or "pre " in value or "warm-" in value or "warm " in value or "crowd" in value
            or "fine-" in value or "fine " in value):
        value = _JOINED_TERM.sub(lambda m: m[0].replace(" ", "").replace("-", ""), value)
    tokens = _WORD.findall(value)
    # Keep single digits. Chinese bigrams use their own stop rules, even
    # when a whole bigram also appears in the direct-prompt exclusions.
    units = _split_mixed_tokens(tokens) if not value.isascii() and _CJK.search(value) else tokens
    return [
        t[:-1] if t[-1] == "s" and len(t) >= 5 and t[-2] not in "sui"
        and t not in {"minibatches", "matrices", "approaches", "classes"} else t
        for t in units if t not in _WORD_DROP
    ]


def _roles(part: str) -> tuple[list[str], bool]:
    roles = [tokens for pattern, tokens in _ROLES if pattern.search(part)]
    return [w for role in roles if role != "quantity" for w in role.split()], "quantity" in roles


# A word can name overlapping conditions ("fine-tuned" and "tuned").
# Look ahead at word boundaries so no previously matched phase hides another.
_PHASES = {
    "pretraining": (r"pre[ -]?train(?:ing|ed)?", r"预训练"),
    "finetuning": (r"fine[ -]?tun(?:e[ds]?|ing)", r"微调"),
    "training": (r"(?<!pre[ -])train(?:ing|ed)?", r"(?<!预)(?<!微调)训练"),
    "inference": (r"inference", r"推理阶段"),
    "validation": (r"validation", r"验证集"),
    "test": (r"test(?:ing)?", r"测试集"),
    "rated": (r"theoretical|nominal|rated|maximum|up to|peak", r"理论|标称|额定|最高|峰值"),
    "actual": (r"actual|observed|measured|operat(?:e[ds]?|ing)|in this experiment", r"实际|实测|运行"),
    "initial": (r"initial(?:ly)?|original(?:ly)?|baseline", r"最初|初始|基线"),
    "optimized": (r"optimi[sz]ed|tuned", r"优化后|调优后"),
}
_PHASE_WORDS = re.compile(
    r"\b(?=[a-z])(?=(?:" + "|".join(f"(?P<{k}>{en})" for k, (en, _) in _PHASES.items()) + r")\b)", re.I,
)
_PHASE_ZH = {key: re.compile(zh) for key, (_, zh) in _PHASES.items()}
_CJK = re.compile(r"[\u4e00-\u9fff]")
_NAME = re.compile(r"(?<![a-zA-Z0-9])[A-Z][A-Za-z0-9]+(?:[-‐][A-Za-z0-9]+)*")
_GENERIC = frozenset("compare contrast describe explain according given using give show experiment what why how where "
                     "which when who in on if at under for did during the and this use is was were are does do can "
                     "from after before with table figure section model training data learning".split())
_NAME_STOP = _GENERIC | _STOP
_CASE_UNIT = re.compile(r"[mkKMGT]?(?:Hz|[WV])")
_NUMERIC_DISTINCTIONS = re.compile(r"[+-](?=\d)|[%‰]|(?<=\d)\s*" + _CASE_UNIT.pattern + r"(?![a-zA-Z0-9_])")
_SETTING = re.compile(
    r"\b(?:steps?|epochs?|batch|size|weights?|ratio|count|delay|error|width|scale|values?|default|decay|"
    r"momentum|warm[ -]?up|lr|limit|speed|resolution|dimension(?:s|ality)?|heads?|channels?|gain|threshold|pairs?|how large)\b"
    r"|维度|取值|多远|设置|初始|频率|批量|衰减|几个|多少|阈值|比例|多大|步数|速率|迭代步|迭代次数", re.I,
)
# Additional local cues do not alter the literal query, prompt, or private glossary.
_CUES = tuple((re.compile(pattern), phrase) for pattern, phrase in (
    (DATA_ORIGIN, "dataset collected extracted obtained"),
    (r"(?i:\bcrowd[ -]?sourc(?:ing|ed|e)\b)|众包", "crowdsource annotator worker"),
    (r"教程", "tutorial"), (r"综述", "survey review"), (r"手册", "handbook manual"),
    (r"微调", "finetuning"), (r"负例|负样本", "negative random"), (r"高强度", "high intensity"),
    (r"最高|最大", "maximum higher"), (r"速率", "rate"), (r"核大小", "kernel size"),
    (r"投影|投射", "projection"), (r"顺序|交替", "alternate order"),
    (r"正负|正和负", "positive negative"), (r"哪种|类型", "type"),
    (r"掩码", "mask"), (r"稳定", "stable"),
    (r"尺寸", "size"), (r"训练集", "training data dataset"),
    (r"验证集", "validation dataset"), (r"测试集", "test dataset"), (r"数据", "data"),
    (r"年份|哪一年|多少年|哪些年|时间划分", "year"), (r"何时|结束", "end"),
    (r"加权", "weighted"), (r"目标", "objective"), (r"样本外", "sample"),
    (r"量化", "quantizer"), (r"应用时|应用阶段", "apply"),
    (r"失真", "distortion"), (r"衡量", "measure quantify"),
    (r"总时长", "total time"), (r"衰减|降低", "decay reduce"), (r"默认", "default"),
    (r"阶段", "stage"), (r"两种|三种", "different"), (r"限制", "limit"),
    (r"总步数", "total step"), (r"调整", "adjust"),
    (r"初始化", "initial"), (r"(?<!应)用时|总时长", "duration"), (r"参数", "parameter"),
    (r"准确率", "accuracy"), (r"改进|提升", "improvement"),
    (r"第一|首次", "first"), (r"相邻", "adjacent neighboring"),
    (r"上下文", "context"),
    (r"(?i:\bclass (?:scores?|probabilities|predictions?)\b)|类别(?:得分|概率|分数)", "classifier softmax logit"),
    (r"\b(?:removed|removal|remove)\b|去除|移除", "mitigation mitigate subtracted"),
    (r"一阶矩|二阶矩", "moment"), (r"正负|有符号|\bsigned\b", "negative positive"),
    (r"(\b(?:extra|additional)\s+measurements?\b|额外测量)", "additional require more"),
    (r"实验设置|训练设置", "setup configuration"), (r"负例|标签|标注", "label"),
    (r"光照|\billumination\b", "illuminate light"),
    (r"比较|对比|\bcompared\b", "comparison"),
    (r"文集|语料库", "corpus"), (r"峰值|\bpeak\b", "maximum"),
    (r"基线|最初", "baseline"), (r"最优|优化后", "optimized"),
))
# Group only close morphological variants. Do not edit source text, numbers or identifiers.
_FORMS = (
    ("crowdsource", "crowdsourcing", "crowdsourced"), ("transfer", "transferring", "transferred"),
    ("train", "training", "trained", "trainable"),
    ("pretraining", "pretrain", "pretrained"), ("finetuning", "finetune", "finetuned"),
    ("saturation", "saturate", "saturated", "saturates"), ("alternate", "alternating", "alternately"),
    ("concentrate", "concentration", "concentrated"), ("robust", "robustness"),
    ("illumination", "illuminate", "illuminated", "illuminating"),
    ("correction", "corrected", "correcting"), ("convolution", "convolutional"),
    ("merge", "merging", "merged"), ("shift", "shifting", "shifted"),
    ("cyclic", "cyclically"), ("mask", "masking", "masked"), ("stability", "stable", "stabilize"),
    ("achieve", "achieved"), ("estimate", "estimation", "estimated"), ("improvement", "improve", "improved"),
    ("measure", "measured", "measurement", "measuring"), ("scale", "scaling", "scaled"),
    ("projection", "projected", "projecting", "project"), ("inference", "inferred"),
    ("removal", "remove", "removed", "removing"), ("reduce", "reducing", "reduction", "reduced"),
    ("reconstruction", "reconstructed", "reconstruct"), ("classification", "classify", "classifier"),
    ("sample", "sampling", "sampled"), ("select", "selected", "selection"),
    ("default", "defaults"), ("initial", "initialization", "initialize", "initialized"),
    ("position", "positional"), ("representation", "represent", "represented", "representational"),
    ("replace", "replacement", "replacing", "replaced"),
    ("minibatch", "minibatches"), ("matrix", "matrices"), ("validation", "validate", "validated"),
    ("test", "testing", "tested"), ("quantizer", "quantization", "quantize", "quantized"),
    ("approximation", "approximate", "approximated", "approximating"), ("apply", "applied", "applying"),
    ("quantify", "quantified", "quantifies", "quantifying"), ("weighted", "weighting"),
    ("corpus", "corpora"), ("ad", "ads"), ("score", "scoring"),
    ("class", "classes"), ("require", "requiring", "required"), ("pair", "paired"),
    ("recover", "recovering", "recovered", "recovery"), ("compare", "compared", "comparing", "comparison"),
    ("optimized", "optimize", "optimizing", "optimised", "optimise", "optimising"),
)
_ROOT = {form: group[0] for group in _FORMS for form in group}


@memoize_render_computation
def excerpt_words(text: str) -> tuple[str, ...]:
    """Reuse only identical text within this turn. Never cache a citation or its support."""
    return tuple(_words(text))


def concepts(words: Sequence[str]) -> list[str]:
    return [_ROOT.get(w, w) for w in words]


def settings(text: str) -> frozenset[str]:
    found = {m.lastgroup for m in _PHASE_WORDS.finditer(text)}
    if not text.isascii() and _CJK.search(text):
        found.update(key for key, pattern in _PHASE_ZH.items() if pattern.search(text))
    return frozenset(found)


_NEW_SUBJECT = re.compile(
    r"\b(?:contrast|compare|compared|comparison|other|another|versus|vs|the (?:former|latter)|"
    r"(?:separate|different) (?:study|paper|experiment|source))\b"
    r"|对比|比较|前者|后者|另一|另篇|另外|(?:其他|不同)(?:实验|论文|文献)", re.I,
)


_WHOLE_NAME = re.compile(r"(?<![a-zA-Z0-9])[A-Z](?:[A-Za-z0-9]+)?(?:[-‐][A-Za-z0-9]+)+|" + _NAME.pattern)


def _names(text: str, *, whole: bool = False) -> tuple[str, ...]:
    return tuple(dict.fromkeys(
        m[0].casefold() for m in (_WHOLE_NAME if whole else _NAME).finditer(text)
        # A unit must not become the subject of the next question.
        if not (_CASE_UNIT.fullmatch(m[0]) and re.search(r"\d\s*$", text[:m.start()]))
        if m[0].casefold() not in _NAME_STOP and (m.start() or not m[0].istitle() or
            re.match(r"(?:['’]s|[ \t]*[\u4e00-\u9fff]| [A-Z])", text[m.end():]))
    ))


@dataclass(frozen=True)
class QuestionPart:
    text: str
    terms: tuple[str, ...]
    quantity: bool
    names: tuple[str, ...]
    context: tuple[str, ...]
    conditions: frozenset[str]
    keywords: frozenset[str]
    direct: tuple[str, ...]
    numeric: bool

    @property
    def asks_for_value(self) -> bool:
        dimensions = DIMENSIONS & self.keywords
        if "domain" in self.keywords and "频域" in self.text and "频率" not in self.text:
            dimensions = dimensions - {"frequency"}
        return self.numeric or bool(dimensions)


@memoize_render_computation
def local_concepts(part: QuestionPart) -> tuple[frozenset[str], ...]:
    """Count an English expansion such as 'learning rate' only once."""
    generic = {"test", "time", "date", "data", "evaluation", "experiment", "model", "size", "train", "source"}
    groups: list[set[str]] = []
    covered = set()
    for pattern, value in (*_ROLES, *_CUES):
        if value == "quantity" or not (match := pattern.search(part.text)):
            continue
        letters = set(range(*match.span()))
        terms = set(concepts(value.split())) - generic
        if not terms or covered.intersection(letters) or any(terms & g for g in groups):
            continue
        covered.update(letters)
        groups.append(terms)
    return tuple(map(frozenset, groups))


def question_parts(query: str) -> list[QuestionPart]:
    """Use only the user's question. Never infer scope or eligibility from a term match."""
    query = re.split(r"(?im)^QUERY SCOPE:", query, maxsplit=1)[0].strip()
    return list(_analyze(query)) if len(query) <= 1600 else []


def mentions_name(part: QuestionPart, sentence: str) -> bool:
    """Use literal identifiers: stemming can truncate Atlas or conflate it with Atlas-X."""
    return any(re.search(r"(?<![\w-])" + re.escape(name) + r"(?![\w-])", sentence, re.I)
               for name in part.names)


_DEPENDENT = re.compile(
    r"按.{0,6}(?:顺序|次序)|依次|优先|先问|再问|前者|后者|上述|上面|前述|上文|上一(?:问|个问题|条|段)"
    r"|接下来|其余|它的|该(?:模型|方法|参数)|依序|按序|同一篇"
)
_CONTINUATION = re.compile(r"先|再|那|还|又|并|而|此|其|它|该|这些|这个|分别|然后|接着|第[一二三123]")


def _independent_clause(text: str) -> bool:
    """Test references within one clause. Keep the unmodified text for retrieval."""
    if (not _CJK.search(text) or text.endswith("呢")
            or any(_INSTRUCTION.match(p.strip()) for p in re.split("[，,]", text))):
        return False
    if not _DEPENDENT.search(text) and not _CONTINUATION.match(text):
        return True
    # Require a local antecedent of the same kind for a remaining subset.
    # A different question cannot supply it, even after a permutation.
    guard = re.sub(r"([\u4e00-\u9fff]{2,6})([^？]{0,40}?)其余(?=[一二三四五六七八九十\d]+[个种组张幅条]?\1)",
                   r"\1\2", text)
    guard = re.sub(r"按(?:什么|哪种|怎样的)顺序(?=执行|划分|处理|训练|采样|排列)", "", guard)
    if _DEPENDENT.search(guard):
        return False
    if not _CONTINUATION.match(text):
        return True
    # A stage, a compound noun or a condition may begin with an apparent
    # ordering cue. Never infer that a bare pronoun names a particular model.
    if re.match(r"第[一二三123]阶段(?:训练|搜索|微调|推理|使用|采用)|再(?:模糊|采样|编码|训练)(?:损失|模块|策略|过程)", text):
        return True
    if re.match(r"先(?:用|使用|将|训练|对|把)[^，,]{3,48}[，,](?:再|会|对|能|是否)", text):
        return bool(re.search(r"训练|网络|模型|图像|信号|样本|数据|特征|输入|输出|实验", text)
                    and not re.search(r"它|该|这个|这些|其(?:中|他)|那(?:些|个)|上一步|这一步|前一|回答|说明|给出", text))
    return bool(re.match(r"这个[^，,的]{3,18}(?:模型|网络|方法|系统)的\s*[A-Z][A-Za-z0-9-]+", text))


@memoize_render_computation
def complete_questions(query: str) -> tuple[QuestionPart, ...]:
    """Keep conditions before a comma with their question, never inherit another subject."""
    if len(query) > 1600 or query.count("？") != 3 or not query.endswith("？"):
        return ()
    if re.search(r"""[?"“”「」『』‘’'`！!；;。\n\r]""", query):
        return ()
    clauses = [s.strip() for s in query[:-1].split("？")]
    if len(set(clauses)) != 3 or not all(map(_independent_clause, clauses)):
        return ()
    parts = _analyze(query, whole=True)
    return parts if len(parts) == 3 else ()


@memoize_render_computation
def _analyze(query: str, *, whole: bool = False) -> tuple[QuestionPart, ...]:
    """Share frozen parts within one search. Each caller gets independent lists."""
    if not re.search(r"[?？；;]|(?:如何|多少|怎样|什么)|\b(?:how|what|which|where|why|compare|contrast)\b", query, re.I):
        return ()
    parts = [q.strip() for q in query[:-1].split("？")] if whole else _parts(query)
    if len(parts) < 2 or len(parts) > 6:
        return ()
    result = []
    previous: tuple[str, ...] = ()
    seen = set()
    for part in parts:
        words = _words(part)
        if not words:
            continue
        labels, quantity = _roles(part)
        terms = tuple(dict.fromkeys([*words, *labels]))[:26]
        # Word tokens alone collapse -3 and +3, or mHz and MHz.
        key = terms, quantity, tuple(t.strip() for t in _NUMERIC_DISTINCTIONS.findall(part.replace("−", "-")))
        if key in seen:
            continue
        seen.add(key)
        names = _names(part, whole=whole)
        # Carry an unambiguous subject over an ellipsis. A new name or
        # comparison ends that hint. It never becomes a mandatory paper filter.
        context = () if whole or names or _NEW_SUBJECT.search(part) else previous
        previous = names if names and " ".join(names) in part.casefold() else context
        cues = [w for pattern, phrase in _CUES if pattern.search(part) for w in phrase.split()]
        # The retrieval cap must not erase translated objects at the end of
        # long Chinese questions. Only the local sentence scorer sees these.
        if whole and len(terms) == 26 and (
            {"encoder", "decoder"} <= set(labels)
            or ("training" in labels and "crop" in labels and ("patch" in labels or "augmentation" in labels))
        ):
            cues.extend(labels)
        result.append(QuestionPart(
            part, terms, quantity, names, context, settings(part),
            frozenset(concepts([*terms, *cues])), tuple(concepts(words[:26])),
            quantity or bool(_SETTING.search(part)) or "year" in cues,
        ))
    return tuple(result) if len(result) > 1 else ()


def _facets(query: str) -> list[tuple[list[str], bool]]:
    return [(list(part.terms), part.quantity) for part in question_parts(query)]
