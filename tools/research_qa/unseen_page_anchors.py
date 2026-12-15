"""Location controls for fixed PDF editions. An anchor is not an answer judgment."""
from __future__ import annotations

import unicodedata
from collections.abc import Iterable, Iterator

from tools.research_qa.visible_evidence_control import LocalTurn, visible_fragments

ANCHOR_LENGTH = 64
Anchors = dict[int, set[str]]


def _grams(text: str) -> Iterator[str]:
    for part in visible_fragments(text):
        normalized = unicodedata.normalize("NFKC", part).casefold()
        chars = "".join(c for c in normalized if c.isalnum())
        for i in range(len(chars) - ANCHOR_LENGTH + 1):
            yield chars[i:i + ANCHOR_LENGTH]


def page_anchors(pages: list[str], contexts: dict[int, Iterable[str]]) -> dict[int, Anchors]:
    """Index only wanted substrings. Repetition within one page is fine, across pages is ambiguous."""
    wanted: dict[str, set[int]] = {}
    for uid, passages in contexts.items():
        for text in passages:
            for gram in _grams(text):
                wanted.setdefault(gram, set()).add(uid)
    owners = {}
    for page, text in enumerate(pages, 1):
        for gram in _grams(text):
            if gram in wanted:
                owners[gram] = page if owners.get(gram, page) == page else 0
    targets: dict[int, Anchors] = {uid: {} for uid in contexts}
    for gram, page in owners.items():
        if page:
            for uid in wanted[gram]:
                targets[uid].setdefault(page, set()).add(gram)
    return targets


def page_scores(turn: LocalTurn, source: str, targets: Anchors) -> dict[str, int]:
    """Require the same page and anchor in the bound hit and its actual displayed text."""
    found = shown = visible = 0
    for i, hit in enumerate(turn.hits):
        meta = hit["meta"]
        page = meta.get("page_start")
        if (meta.get("source_path") != source or type(page) is not int or page != meta.get("page_end")
                or page not in targets):
            continue
        anchors = targets[page].intersection(_grams(hit["text"]))
        if not anchors:
            continue
        found = 1
        if i in turn.displayed:
            shown = 1
            if not anchors.isdisjoint(_grams(turn.displayed[i])):
                visible = 1
                break
    return {"found": found, "shown": shown, "visible": visible}
