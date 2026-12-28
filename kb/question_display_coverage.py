"""Allocate redundant citation slots to complete answers for distinct Chinese questions."""
from __future__ import annotations

import re
from typing import Callable

from kb.chinese_method_evidence import _DECLARE, _EXCLUDE
from kb.evidence_excerpt_cues import Cue, _GRID, bibliography_fragment, excerpt_cues, fixed_selection
from kb.evidence_method_statements import asks_direction_roles, states_direction_roles
from kb.evidence_questions import question_parts, QuestionPart, _MEASUREMENT, complete_questions, settings
from kb.question_operation import answers_operation, implementation_setting, source_statement
from kb.excerpt_boundaries import BLOCK_BOUNDARY, MAX_PREVIEW, SENTENCE_SPLIT, single_page

_ACTION = re.compile(
    r"\b(?:we (?:exploit|implement|apply|compute|extract|learn|generate)|"
    r"(?:is|are|was|were) (?:\w+ly )?(?:introduced|used|applied|combined|refined|computed|selected))\b", re.I,
)
_QUALIFIER = re.compile(
    r"\b(?:if|may|cannot|never|unless|only|except|neither|but|however|et al|"
    r"(?:previous|prior|earlier) (?:research|works?|studies|methods?))\b", re.I,
)


def _answer(part: QuestionPart, cue: Cue, hit: dict) -> int:
    """Require one source sentence with the requested subject, action and any paired detail."""
    meta = hit["meta"]
    if meta.get("excerpt_left_clipped") or meta.get("excerpt_right_clipped") or len(cue.terms) < 2:
        return 0
    text = str(hit.get("text") or "")[:32_000]
    sentence = cue.sentence.strip()
    if not sentence.endswith("."):
        sentence += "."
    if (not 30 <= len(sentence) <= MAX_PREVIEW or _EXCLUDE.search(sentence)
            or _QUALIFIER.search(sentence) or BLOCK_BOUNDARY.search(sentence)
            or bibliography_fragment(sentence) or not part.conditions <= settings(sentence)):
        return 0
    if sentence not in {" ".join(s.split()) for s in SENTENCE_SPLIT.split(text)}:
        return 0
    if any(not re.search(r"(?<![\w-])" + re.escape(n) + r"(?![\w-])", sentence, re.I) for n in part.names):
        return 0
    if asks_direction_roles(part.text) and states_direction_roles(sentence):
        return 2
    if not (_DECLARE.search(sentence) or _ACTION.search(sentence)):
        return 0
    paired = "分别" in part.text
    if part.numeric:
        return int(paired and cue.value and "尺寸" in part.text and len(_GRID.findall(sentence)) >= 2)
    identifiers = {t for t in part.direct if t.isascii() and t.isalpha() and len(t) >= 2}
    if len(cue.terms) < 3 or not (part.names or len(identifiers) >= 2 and identifiers <= cue.terms):
        return 0
    return 1 + int(paired and "respectively" in sentence.casefold())


def _explicit_operation(part: QuestionPart, cue: Cue, hit: dict, context: list[str]) -> bool:
    """Require literal support in the rendered sentence and its original chunk."""
    if len(cue.terms) < 2 or len(part.names) > 1:
        return False
    meta = hit["meta"]
    if meta.get("excerpt_left_clipped") or meta.get("excerpt_right_clipped"):
        return False
    sentence = cue.sentence.strip().rstrip(".") + "."
    text = str(hit.get("text") or "")[:6000]
    if not answers_operation(part, cue, sentence) or not source_statement(sentence, text):
        return False
    if not part.names:
        return True
    subject = re.escape(part.names[0])
    if re.search(r"(?<![\w-])" + subject + r"(?![\w-])", sentence, re.I):
        return True
    # An unnamed training configuration needs a retained method description.
    return implementation_setting(part, sentence, text) and any(
        re.search(r"^" + subject + r"\s+(?:first\s+)?(?:transforms|takes|uses|consists|extracts|maps)\b", q, re.I)
        for q in context
    )


def _incidental(quote: str, part: QuestionPart, parts: list[QuestionPart]) -> bool:
    """Distinguish a proposed interpretation or dataset inventory from a requested procedure."""
    if re.search(r"\b(?:unless|except|not|never|cannot|only|previously|prior|however)\b", quote, re.I):
        return False
    if re.search(r"(?:取样|抽取|采样|选取)", part.text):
        return (bool(re.search(r"\b(?:suggests?|indicates?) that [^.;]{0,64}\bmay\b", quote, re.I))
                and not re.search(r"(?<!\w)\d", quote) and not _MEASUREMENT.search(quote))
    if "批" not in part.text or not re.search(r"裁[剪切取]|截取|图块", part.text):
        return False
    if any(re.search(r"训练集|测试集|验证集|数据集|多少对|多少张|划分|总数", p.text) for p in parts):
        return False
    return (bool(re.search(r"\bdataset\b[^.;]*\b\d[\d,]* (?:image pairs|images|samples|frames)\b", quote, re.I))
            and not _GRID.search(quote) and not _MEASUREMENT.search(quote)
            and not re.search(r"\b(?:crop\w*|batch|epochs?|iterations?|patch\w*)\b", quote, re.I))


def reserve_question_displays(
    query: str, hits: list[dict], selected: list[tuple[int, dict]], preview: Callable[[dict], str],
) -> list[tuple[int, dict]]:
    """Keep the lead and every question's strongest clue. Reuse only an unneeded position."""
    parts = list(complete_questions(query))
    if (not parts or len(selected) != 4 or not 4 < len(hits) <= 6
            or any(fixed_selection(h) or not single_page(h.get("meta") or {}) for h in hits)):
        return selected
    quotes = {i: preview(h) for i, h in enumerate(hits, 1)}
    rows = {i: excerpt_cues(parts, quote) for i, quote in quotes.items()}
    answers = {i: [_answer(p, c, hits[i-1]) for p, c in zip(parts, row)] for i, row in rows.items()}
    context = [quotes[i] for i, _ in selected]
    for i, row in rows.items():
        for j, (part, cue) in enumerate(zip(parts, row)):
            if _explicit_operation(part, cue, hits[i - 1], context):
                answers[i][j] = 3
    if not question_parts(query):
        # A dense three-question prompt may exhaust the clause budget.
        # Keep one strong complete-question preview per otherwise uncovered question.
        for i, row in rows.items():
            for j, (part, cue) in enumerate(zip(parts, row)):
                hit = hits[i - 1]
                sentence = cue.sentence.strip().rstrip(".") + "."
                meta = hit.get("meta") or {}
                if (cue.score >= 3 and len(cue.terms) >= 2 and 30 <= len(sentence) <= MAX_PREVIEW
                        and not meta.get("excerpt_left_clipped") and not meta.get("excerpt_right_clipped")
                        and sentence in {" ".join(s.split()) for s in SENTENCE_SPLIT.split(hit["text"])}
                        and not _QUALIFIER.search(cue.sentence)
                        and not _EXCLUDE.search(cue.sentence) and not (part.conditions - settings(cue.sentence))
                        and (not part.names or set(part.names) <= cue.terms)
                        and cue.score > max(rows[k][j].score for k, _ in selected)):
                    answers[i][j] = max(1, answers[i][j])
    result = selected.copy()
    for j in sorted(range(3), key=lambda column: parts[column].text):
        shown = {i for i, _ in result}
        prior = max(answers[i][j] for i in shown)
        options = [i for i in rows if i not in shown and answers[i][j] > prior]
        if not options:
            continue
        new = max(options, key=lambda i: (answers[i][j], rows[i][j].score, -i))
        swaps = []
        for pos, (i, _) in enumerate(result[1:], 1):
            incidental = answers[new][j] == 3 and _incidental(quotes[i], parts[j], parts)
            if any(answers[i]) or re.search(
                r"\b\d+(?:\.\d+)?\s+(?:frames|samples|images|tokens|queries)\s+per\s+\w+", quotes[i], re.I,
            ):
                continue
            if not incidental and (
                    any(c.value or c.number and p.numeric and c.score >= 2 for c, p in zip(rows[i], parts))
                    or _MEASUREMENT.search(quotes[i])
                    or _QUALIFIER.search(quotes[i]) or _EXCLUDE.search(quotes[i])):
                continue
            peers = shown - {i} | {new}
            if any(c.score >= 2 and not (incidental and col == j)
                   and not any(rows[k][col].score >= c.score for k in peers)
                   for col, c in enumerate(rows[i])):
                continue
            swaps.append((incidental, max(c.score for c in rows[i]), -pos))
        if swaps:
            _, _, negative_position = min(swaps)
            result[-negative_position] = new, hits[new - 1]
    return result
