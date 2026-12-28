"""Revisit the six existing excerpts one question at a time, without another retrieval."""
from __future__ import annotations

import re

from kb.evidence_excerpt_cues import excerpt_cues, fixed_selection, ranking_body
from kb.evidence_questions import QuestionPart, complete_questions, settings
from kb.excerpt_boundaries import (
    MAX_BINDING, MAX_PAIRED_PREVIEW, displayed_excerpt, numbered_labels, safe_gap, single_page,
)
from kb.render_computation_cache import with_render_computation_cache

from .question_relations import _METRIC, requested_metrics, result_matches
from .question_sentences import _sentences


_REVIEW = re.compile("迭代|训练轮|步数|多少轮|指标|平均|计算|通道|得分|编码器.*解码器|解码器.*编码器")
_TRAINING = re.compile(r"\b\d+(?:\.\d+)?[mk]?\s+(?:iterations?|epochs?|steps?)\b", re.I)
_SCORE = re.compile(r"\b([A-Za-z]) score (?:of|to) \d+(?:\.\d+)?\b", re.I)


_SHARED = re.compile(
    r"\b(?:encoders? and (?:the )?decoders?|decoders? and (?:the )?encoders?)\b"
    r"[^.;:]{0,115}?\beach (?:employ|use|contain|include|have|comprise)s? "
    r"(?:\d{1,3}|one|two|three|four|five|six|seven|eight|nine|ten) "
    r"(?:[A-Za-z][\w-]* ){0,2}(blocks?|modules?|layers?)\b", re.I,
)
_SWITCH = re.compile(r"\b(?:another|instead|unlike|rather than|versus|replaced?|prior|baseline|different model)\b", re.I)


def _mentions(name: str, text: str) -> bool:
    return bool(re.search(r"(?<![\w-])" + re.escape(name) + r"(?![\w-])", text, re.I))


def _shared_count(part: QuestionPart, sentence: str, anchor: str) -> bool:
    """Only an explicit distributive count can apply to both components."""
    match = _SHARED.search(sentence)
    if (not match or _SWITCH.search(sentence) or "编码器" not in part.text or "解码器" not in part.text
            or re.search(r"\b(?:but|while|whereas|or|except|other|only|not)\b|[,;:]", match[0], re.I)):
        return False
    if not re.search("各|分别|每个", part.text) or _SWITCH.search(anchor):
        return False
    for zh, en in (("高频", r"high[ -]frequency"), ("低频", r"low[ -]frequency"),
                   ("分支", r"branch(?:es)?"), ("模块", r"(?:modules?|blocks?)"), ("层数|几层", r"layers?")):
        if re.search(zh, part.text) and not re.search(r"\b" + en + r"\b", match[0], re.I):
            return False
    # Keep the named architecture visible, not just somewhere in the chunk.
    missing = [n for n in part.names if not _mentions(n, sentence)]
    return not missing or bool(
        len(missing) == 1 and _mentions(missing[0], anchor)
        and re.search(r"\bencoder\b", anchor, re.I) and re.search(r"\bdecoder\b", anchor, re.I)
        and safe_gap(anchor)
    )


def _restore_metrics(parts, query, hit):
    """Undo an unnecessary elision when the entire three-sentence quote fits."""
    meta = hit["meta"]
    raw = meta.get("local_evidence_excerpt")
    gaps = meta.get("local_excerpt_gaps")
    if (not gaps or not raw or not meta.get("chunk_id") or meta.get("structured_kind")
            or not displayed_excerpt(raw, meta) or not _METRIC.search(raw)
            or ranking_body(hit, query).count(raw) != 1):
        return hit
    if not any("指标" in p.text and all(_mentions(n, raw[:b]) for n in p.names)
               and _metric_list(p, raw[a:b].strip(), restore=True)
               for a, b in gaps for p in parts):
        return hit
    full = dict(meta)
    full.pop("local_excerpt_gaps")
    if displayed_excerpt(raw, full) != raw:
        return hit
    return {**hit, "meta": full}


def _metric_list(part: QuestionPart, sentence: str, *, restore: bool = False) -> bool:
    prompt = part.text
    metrics = {m.lower() for m in _METRIC.findall(sentence)}
    if "指标" in prompt and len(metrics) >= 2:
        count = re.search(r"([两二三四五\d])(?:个|项|种)?(?:评价|评估|质量)?指标", prompt)
        if count and len(metrics) != int(count[1].translate(str.maketrans("两二三四五", "22345"))):
            return False
        if restore:
            return result_matches(prompt, sentence) and bool(re.search(r"\bmetrics?\b", sentence, re.I))
        return bool(re.search(r"\b(?:evaluat\w*|measur\w*|us(?:e|ing)|report\w*)\b", sentence, re.I))
    return False


def _matches(part: QuestionPart, sentence: str, text: str) -> bool:
    """Bind a requested value or metric to an explicit predicate in this sentence."""
    prompt = part.text
    if not result_matches(prompt, sentence):
        return False
    for name in part.names:
        subject = re.compile(r"(?<![\w-])" + re.escape(name) + r"(?![\w-])", re.I)
        if subject.search(sentence):
            continue
        # A passive training continuation may refer to a locally named model.
        start = text.index(sentence)
        context = text[max(0, start - 340):start].rsplit("\n", 1)[-1]
        if not (len(part.names) == 1 and sentence.startswith("The model is trained ")
                and subject.search(context) and safe_gap(context) and not re.search(
                    r"\b(?:compar\w*|replac\w*|rather than|versus|vs|substitut\w*|alternative|baseline)\b",
                    context, re.I)):
            return False
    if re.search("迭代|训练轮|步数|多少轮", prompt):
        units = _TRAINING.search(sentence)
        if not units or not re.search(r"\btrain\w*", sentence, re.I):
            return False
        if (part.conditions & {"pretraining", "finetuning", "training", "inference"}) - settings(sentence):
            return False
        unit = "epoch" if "轮" in prompt else "step" if "步数" in prompt else "iteration"
        return unit in units[0].lower()
    if "指标" in prompt and len({m.lower() for m in _METRIC.findall(sentence)}) >= 2:
        return _metric_list(part, sentence)
    if requested_metrics(prompt) and re.search("平均|计算|通道", prompt):
        return bool(re.search(r"\b(?:average|channel|comput\w*|calculat\w*)\b", sentence, re.I))
    if "得分" in prompt:
        names = re.findall(r"(?<![A-Za-z])[A-Z](?![A-Za-z])", prompt)
        return len(set(names)) >= 2 and set(names) <= set(_SCORE.findall(sentence))
    return False


def _pair(hit: dict, text: str, anchor: str, new: str) -> dict | None:
    if text.count(new) != 1:
        return None
    first, last = sorted((anchor, new), key=text.index)
    a, b = text.index(first), text.index(last)
    gap = text[a + len(first):b]
    raw = text[a:b + len(last)]
    if (b <= a + len(first) or len(raw) > MAX_BINDING or not safe_gap(gap)
            or re.search(r"\n\s*\n|\||<!--|!\[", raw)):
        return None
    meta = {**hit["meta"], "local_evidence_excerpt": raw, "local_excerpt_joined": True}
    if not displayed_excerpt(raw, meta) and gap.strip():
        meta["local_excerpt_gaps"] = [[len(first), b - a]]
    visible = displayed_excerpt(raw, meta)
    if not visible or anchor not in visible or new not in visible:
        return None
    return {**hit, "meta": meta}


@with_render_computation_cache
def retain_single_answers(query: str, hits: list[dict]) -> list[dict]:
    """Only extend an existing visible sentence. Never create a seventh candidate."""
    parts = complete_questions(query)
    if (not parts or not 4 <= len(hits) <= 6 or numbered_labels(query)
            or re.search("原文|引用编号|参考文献", query) or any(fixed_selection(h) for h in hits)):
        return hits
    sources = {(h.get("meta") or {}).get("source_path") for h in hits}
    if not all(sources) or len(sources) != 1:
        return hits
    review = [(j, p) for j, p in enumerate(parts) if _REVIEW.search(p.text)]
    if not review:
        return hits
    shared_counts = any("编码器" in p.text and "解码器" in p.text for _, p in review)
    if any("指标" in p.text for _, p in review):
        hits = [_restore_metrics(parts, query, h) for h in hits]
    visible = []
    for hit in hits:
        meta = hit["meta"]
        raw = str(meta.get("local_evidence_excerpt") or "")
        visible.append(displayed_excerpt(raw, meta) if meta.get("local_excerpt_joined") else raw)
    rows = [excerpt_cues(parts, shown) for shown in visible]
    peaks = [max(row[j].score for row in rows) for j in range(3)]
    best = [[] for _ in parts]
    for i, hit in enumerate(hits):
        meta = hit["meta"]
        anchor = visible[i]
        if (not single_page(meta) or not meta.get("chunk_id") or not isinstance(hit.get("score"), (int, float))
                or not hit["score"] > 0
                or not anchor.endswith(".") or any(meta.get(k) for k in (
                    "excerpt_left_clipped", "excerpt_right_clipped", "local_excerpt_joined",
                    "local_excerpt_gaps", "local_excerpt_sentence", "structured_kind",
                ))):
            continue
        text = ranking_body(hit, query)
        if (text.count(anchor) != 1 or not (
                _TRAINING.search(text) or _METRIC.search(text) or _SCORE.search(text)
                or (shared_counts and _SHARED.search(text)))):
            continue
        for sentence, _ in _sentences(text):
            if (len(sentence) + len(anchor) >= MAX_PAIRED_PREVIEW
                    or not (_TRAINING.search(sentence) or _METRIC.search(sentence) or _SCORE.search(sentence)
                            or (shared_counts and _SHARED.search(sentence)))
                    or any(sentence in shown for shown in visible)):
                continue
            for j, part in review:
                shared = "编码器" in part.text and _shared_count(part, sentence, anchor)
                if shared:
                    a, b = sorted((text.index(anchor), text.index(sentence)))
                    if _SWITCH.search(text[a:b]):
                        continue
                elif ("编码器" in part.text and "解码器" in part.text) or not _matches(part, sentence, text):
                    continue
                cue = excerpt_cues([part], sentence)[0]
                if cue.score >= 2 and (shared or cue.score > peaks[j] or "得分" in part.text):
                    best[j].append((cue.score, i, sentence, anchor))
    result = hits.copy()
    for j in sorted(range(3), key=lambda n: parts[n].text):
        candidates = sorted(best[j], reverse=True)
        if not candidates or len(candidates) > 1 and candidates[0][0] == candidates[1][0]:
            continue
        _, i, sentence, anchor = candidates[0]
        if result[i] is not hits[i]:
            continue
        pair = _pair(hits[i], ranking_body(hits[i], query), anchor, sentence)
        if pair:
            result[i] = pair
    return result
