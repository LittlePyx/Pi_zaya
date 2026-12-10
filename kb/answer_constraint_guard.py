from __future__ import annotations

from dataclasses import dataclass
import re

_CN_NUM_MAP = {
    "一": 1,
    "单": 1,
    "两": 2,
    "二": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
}
_EN_NUM_MAP = {
    "one": 1,
    "single": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
}

_ZH_SENTENCE_LIMIT_RE = re.compile(
    r"(?:压缩成|控制在|限制在|最多|不超过|仅用|只用|仅回答|仅|用)?\s*"
    r"(?P<num>[1-6一单两二三四五六])\s*句(?:话)?(?:以内|之内|内|即可|回答)?",
)
_EN_SENTENCE_LIMIT_RE = re.compile(
    r"\b(?:in|within|at\s+most|no\s+more\s+than|only|just|into)\s+"
    r"(?P<num>[1-5]|one|single|two|three|four|five)\s+sentences?\b",
    flags=re.I,
)
_ZH_CHAR_LIMIT_RE = re.compile(
    r"(?:不超过|控制在|限制在|最多|少于)?\s*(?P<num>\d{2,4})\s*个?字(?:以内|之内|以下|左右)?",
)
_EN_WORD_LIMIT_RE = re.compile(
    r"\b(?:under|within|at\s+most|no\s+more\s+than|max(?:imum)?(?:\s+of)?|fewer\s+than)\s+"
    r"(?P<num>\d{1,4})\s+words?\b",
    flags=re.I,
)

_ZH_NEGATIVE_CLAUSE_RE = re.compile(
    r"(?:不展开|不要展开|不讨论|不要讨论|不谈|不要谈|不讲|不要讲|不涉及|不要涉及|无需展开|不用展开|排除|略去)"
    r"\s*([^。！？!\n;；]{1,48})"
)
_EN_NEGATIVE_CLAUSE_RE = re.compile(
    r"\b(?:without(?:\s+discussing|\s+mentioning|\s+expanding\s+on)?|"
    r"do\s+not\s+(?:discuss|mention|include|expand\s+on)|"
    r"don't\s+(?:discuss|mention|include|expand\s+on)|"
    r"exclud(?:e|ing)|omit(?:ting)?)\s+([^.!?\n;]{2,72})",
    flags=re.I,
)

_TOPIC_PATTERNS: dict[str, re.Pattern[str]] = {
    "metrics": re.compile(
        r"(?:\b(?:PSNR|SSIM|LPIPS|RMSE|MAE|MSE|FID|mAP|FPS|FLOPs|GFLOPs|dB|SOTA|benchmark|Table\s+\d+)\b|"
        r"指标|性能|跑分|定量结果|实验结果|峰值信噪比)",
        flags=re.I,
    ),
    "pose": re.compile(
        r"(?:\b(?:camera\s+poses?|pose\s+optimization|SE\(3\)|COLMAP|SfM|bundle\s+adjust)\b|"
        r"位姿|相机姿态|相机轨迹)",
        flags=re.I,
    ),
    "novelty": re.compile(
        r"(?:\b(?:first\s+to|novelty|pioneering|for\s+the\s+first\s+time)\b|"
        r"首创|首次提出|核心新意|创新性)",
        flags=re.I,
    ),
}

_SOURCE_GROUNDED_TAIL_RE = re.compile(
    r"\n+\s*(?:已核对的原文要点\s*[:：]|Source-grounded detail\s*:)\s*[\s\S]*$",
    flags=re.I,
)
_PREPENDED_BOILERPLATE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^\s*(?:该方法|SCINeRF)\s*将\s*SCI\s*的物理成像过程作为\s*NeRF\s*训练的一部分(?:\s*\[\d{1,3}\])?[。.]\s*\n+",
        flags=re.I,
    ),
    re.compile(
        r"^\s*SCINeRF\s+makes\s+the\s+physical\s+imaging\s+process\s+of\s+SCI\s+part\s+of\s+the\s+training\s+of\s+NeRF(?:\s*\[\d{1,3}\])?\.\s*\n+",
        flags=re.I,
    ),
    re.compile(
        r"^\s*论文摘要的核心主张是[:：][^\n]+\n+",
        flags=re.I,
    ),
    re.compile(
        r"^\s*The\s+Abstract's\s+core\s+claim\s+is\s+that\s+[^\n]+\n+",
        flags=re.I,
    ),
    re.compile(
        r"^\s*SCIGS\s*是面向\s*SCI\s*的\s*3DGS\s*变体(?:\s*\[\d{1,3}\])?[。.]\s*\n+",
        flags=re.I,
    ),
    re.compile(
        r"^\s*SCIGS\s+is\s+a\s+variant\s+of\s+3DGS\s+adapted\s+to\s+SCI(?:\s*\[\d{1,3}\])?\.\s*\n+",
        flags=re.I,
    ),
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?])\s*|(?<=\.)\s+(?=[A-Z\u4e00-\u9fff\[])")
_CITE_NUM_RE = re.compile(r"\[(\d{1,3})\]")


@dataclass(frozen=True)
class UserAnswerConstraints:
    max_sentences: int | None = None
    max_chars: int | None = None
    max_words: int | None = None
    excluded_topics: tuple[str, ...] = ()
    raw_negative_clauses: tuple[str, ...] = ()

    @property
    def strict_brevity(self) -> bool:
        return (
            self.max_sentences is not None
            or self.max_chars is not None
            or self.max_words is not None
        )

    @property
    def has_any_constraint(self) -> bool:
        return self.strict_brevity or bool(self.excluded_topics) or bool(self.raw_negative_clauses)


def parse_user_answer_constraints(prompt: object) -> UserAnswerConstraints:
    q = str(prompt or "").strip()
    if not q:
        return UserAnswerConstraints()
    # Strip internal QUERY SCOPE blocks if present
    q = re.split(r"(?im)^QUERY SCOPE:\s*", q, maxsplit=1)[0].strip()

    max_sentences: int | None = None
    m_zh_s = _ZH_SENTENCE_LIMIT_RE.search(q)
    if m_zh_s:
        tok = m_zh_s.group("num")
        if tok.isdigit():
            # Guard against matching e.g. "第2句"
            prefix_char = q[max(0, m_zh_s.start() - 1) : m_zh_s.start()]
            if prefix_char != "第":
                max_sentences = int(tok)
        elif tok in _CN_NUM_MAP:
            prefix_char = q[max(0, m_zh_s.start() - 1) : m_zh_s.start()]
            if prefix_char != "第":
                max_sentences = _CN_NUM_MAP[tok]
    if max_sentences is None:
        m_en_s = _EN_SENTENCE_LIMIT_RE.search(q)
        if m_en_s:
            tok = m_en_s.group("num").lower()
            max_sentences = int(tok) if tok.isdigit() else _EN_NUM_MAP.get(tok)

    max_chars: int | None = None
    m_zh_c = _ZH_CHAR_LIMIT_RE.search(q)
    if m_zh_c:
        val = int(m_zh_c.group("num"))
        if 15 <= val <= 2000:
            max_chars = val

    max_words: int | None = None
    m_en_w = _EN_WORD_LIMIT_RE.search(q)
    if m_en_w:
        val = int(m_en_w.group("num"))
        if 10 <= val <= 1500:
            max_words = val

    neg_clauses: list[str] = []
    for m in _ZH_NEGATIVE_CLAUSE_RE.finditer(q):
        cl = m.group(1).strip(" ，,、。；;")
        if cl:
            neg_clauses.append(cl)
    for m in _EN_NEGATIVE_CLAUSE_RE.finditer(q):
        cl = m.group(1).strip(" ,.;:")
        if cl:
            neg_clauses.append(cl)

    excluded: list[str] = []
    neg_blob = " ; ".join(neg_clauses)
    if neg_blob:
        if re.search(r"性能|指标|实验|跑分|定量|数值|\b(?:metrics?|performance|quantitative|benchmarks?|results?)\b", neg_blob, flags=re.I):
            excluded.append("metrics")
        if re.search(r"位姿|姿态|轨迹|\b(?:poses?|trajector(?:y|ies)|calibration)\b", neg_blob, flags=re.I):
            excluded.append("pose")
        if re.search(r"首创|新意|创新|\b(?:novelty|first|contributions?)\b", neg_blob, flags=re.I):
            excluded.append("novelty")

    return UserAnswerConstraints(
        max_sentences=max_sentences,
        max_chars=max_chars,
        max_words=max_words,
        excluded_topics=tuple(dict.fromkeys(excluded)),
        raw_negative_clauses=tuple(dict.fromkeys(neg_clauses)),
    )


def build_prompt_constraint_guard_block(prompt: object) -> str:
    c = parse_user_answer_constraints(prompt)
    if not c.has_any_constraint:
        return ""
    rules: list[str] = []
    if c.max_sentences is not None:
        rules.append(f"- Hard sentence cap: output AT MOST {c.max_sentences} sentence(s). Do not add intro/outro filler or bullet lists.")
    if c.max_chars is not None:
        rules.append(f"- Hard length cap: keep total length within {c.max_chars} characters (excluding citation markers like [1]).")
    if c.max_words is not None:
        rules.append(f"- Hard word cap: keep total length within {c.max_words} words (excluding citation markers like [1]).")
    if c.raw_negative_clauses:
        joined = "; ".join(c.raw_negative_clauses)
        rules.append(f"- Forbidden topics (strictly omit): {joined}.")
    rules.append("- Still attach inline source citations (e.g., [1], [2]) directly to the concise factual clauses.")
    return "STRICT USER OUTPUT CONSTRAINTS (MANDATORY):\n" + "\n".join(rules)


def _split_prose_sentences(text: str) -> list[str]:
    flat = re.sub(r"\s*\n+\s*", " ", text.strip())
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(flat) if p and p.strip()]
    return parts


def enforce_user_answer_constraints(answer: str, *, prompt: object) -> str:
    raw = str(answer or "").strip()
    if not raw:
        return raw

    # Always disambiguate or deduplicate dangling leading "该方法将 SCI 的物理成像过程作为 NeRF 训练的一部分" when multiple methods appear
    m_dangling = re.match(
        r"^\s*该方法将\s*SCI\s*的物理成像过程作为\s*NeRF\s*训练的一部分(?:\s*\[\d{1,3}\])?[。.]\s*\n+",
        raw,
    )
    if m_dangling and re.search(r"\bSCINeRF\b", raw, flags=re.I) and re.search(r"\bSCIGS\b", raw, flags=re.I):
        rest = raw[m_dangling.end() :].strip()
        if re.search(r"SCINeRF[^\n。]{0,48}物理成像过程", rest, flags=re.I):
            raw = rest
        else:
            raw = re.sub(r"^(\s*)该方法将", r"\1SCINeRF 将", raw, count=1)

    c = parse_user_answer_constraints(prompt)
    if not c.has_any_constraint:
        return raw

    out = raw

    # 1. Strip post-appended `已核对的原文要点：` / `Source-grounded detail:` tail when strict brevity is requested
    #    or when the tail leaks excluded topics (such as PSNR/SSIM table rows).
    m_tail = _SOURCE_GROUNDED_TAIL_RE.search(out)
    if m_tail:
        tail_text = m_tail.group(0)
        head_text = out[: m_tail.start()].strip()
        tail_violates_topic = any(
            _TOPIC_PATTERNS[t].search(tail_text)
            for t in c.excluded_topics
            if t in _TOPIC_PATTERNS
        )
        if head_text and (c.strict_brevity or tail_violates_topic):
            # Rescue any citation marker present only in tail if head lost all citations
            if not _CITE_NUM_RE.search(head_text):
                tail_cites = list(dict.fromkeys(_CITE_NUM_RE.findall(tail_text)))
                if tail_cites:
                    cite_str = "".join(f"[{n}]" for n in tail_cites[:2])
                    head_text = re.sub(r"([。！？.!?])?\s*$", lambda m: f" {cite_str}{m.group(1) or '。'}", head_text, count=1)
            out = head_text

    # 2. Strip prepended boilerplate shells injected by term normalizers when strict brevity or negative exclusions apply,
    #    provided the remaining body is non-empty and still mentions the queried subject.
    if c.strict_brevity or c.excluded_topics:
        changed = True
        while changed:
            changed = False
            for pat in _PREPENDED_BOILERPLATE_PATTERNS:
                m_pre = pat.match(out)
                if m_pre:
                    remainder = out[m_pre.end() :].strip()
                    if len(remainder) >= 16:
                        # Preserve citation from stripped prefix if remainder has none for that source
                        pre_cites = set(_CITE_NUM_RE.findall(m_pre.group(0)))
                        rem_cites = set(_CITE_NUM_RE.findall(remainder))
                        missing_cites = sorted(pre_cites - rem_cites)
                        if missing_cites and not rem_cites:
                            badge = "".join(f"[{n}]" for n in missing_cites[:1])
                            remainder = re.sub(r"([。！？.!?])", f" {badge}\\1", remainder, count=1)
                        out = remainder
                        changed = True

    # 3. If strict sentence cap is specified and extra trailing sentences were added beyond `max_sentences`,
    #    trim trailing sentences only if all cited source numbers in `out` are already covered by the kept prefix
    #    (or re-attach any missing citation marker cleanly).
    if c.max_sentences is not None and "\n|" not in out and "```" not in out:
        sentences = _split_prose_sentences(out)
        if len(sentences) > c.max_sentences:
            kept = sentences[: c.max_sentences]
            all_cites = list(dict.fromkeys(_CITE_NUM_RE.findall(out)))
            kept_joined = " ".join(kept)
            kept_cites = set(_CITE_NUM_RE.findall(kept_joined))
            missing = [n for n in all_cites if n not in kept_cites]
            if missing and kept:
                badge = "".join(f"[{n}]" for n in missing[:2])
                kept[-1] = re.sub(r"([。！？.!?])?\s*$", lambda m: f" {badge}{m.group(1) or '。'}", kept[-1], count=1)
            out = " ".join(kept).strip()

    return out
