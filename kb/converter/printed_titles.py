"""Read first-page typography without inserting spaces at every font change."""

from __future__ import annotations

import re


def _same_line(spans: list[dict], size: float) -> bool:
    baseline = spans[0]["origin"][1]
    return (all(abs(s["origin"][1] - baseline) < 0.2 and not (s.get("flags", 0) & 1) for s in spans)
            and all(abs(a["bbox"][2] - b["bbox"][0]) <= 0.08 * size
                    for a, b in zip(spans, spans[1:])))


def _title_block(lines: list[dict], height: float, body_size: float) -> list[str]:
    """Require one large block with two sizes of capitals on shared baselines."""
    if not 1 <= len(lines) <= 8 or any(
        line["bbox"][3] > .29 * height or tuple(line["dir"]) != (1, 0) or not line["spans"]
        for line in lines
    ):
        return []
    spans = [s for line in lines for s in line["spans"]]
    size = max(s["size"] for s in spans)
    if not (body_size > 0 and size >= max(12, 1.25 * body_size)):
        return []
    fonts = {s["font"] for s in spans if s["text"].strip() not in ("<", ">")}
    if not all(fonts) or len(fonts) != 1:
        return []
    if not all(_same_line(line["spans"], size) for line in lines):
        return []
    rendered = []
    for line in lines:
        parts = []
        for s in line["spans"]:
            text = s["text"]
            if abs(s["size"] - size) <= .05 and re.fullmatch(r"[A-Z0-9 .,():<>-]+", text):
                parts.append(text)
            elif .78 <= s["size"] / size <= .82 and re.fullmatch(r"[A-Z ]+", text):
                parts.append(text.lower())
            else:
                return []
        rendered.append("".join(parts).strip())
    title = " ".join(rendered)
    if (not re.fullmatch(r"[A-Z].{14,239}", title) or len(title.split()) < 3
            or not re.search(r"[A-Z][a-z]{2,}", title) or not re.search(r"[a-z]{4}", title)
            or len(re.findall(r"[a-z]{2,}", title)) < 2):
        return []
    return rendered


def printed_title(lines: list[dict], height: float, body_size: float) -> list[str]:
    try:
        return _title_block(lines, height, body_size)
    except (TypeError, KeyError, ValueError, IndexError):
        return []


def _emphasis(spans: list[dict], spellings: frozenset[str]) -> str:
    """Acronym expansions can emphasize just the letters inside each word."""
    if len(spans) < 5 or not spellings:
        return ""
    fonts = {s["font"] for s in spans}
    size = spans[0]["size"]
    text = "".join(s["text"] for s in spans)
    if (len(fonts) != 2 or not re.fullmatch(r"[A-Za-z ,'.:-]+", text)
            or len(text.split()) < 5 or not _same_line(spans, size)
            or any(abs(s["size"] - size) > .05 for s in spans)):
        return ""
    words = set()
    pos = 0
    for left, right in zip(spans, spans[1:]):
        pos += len(left["text"])
        if text[pos - 1] == " " or text[pos] == " ":
            continue
        if (not (left["flags"] ^ right["flags"]) & (2 | 16)
                or not (a := re.search("[A-Za-z]+$", text[:pos]))
                or not (b := re.match("[a-zA-Z]+", text[pos:]))):
            return ""
        word = a[0] + b[0]
        if len(word) < 6 or word not in spellings:
            return ""
        words.add(word)
    return text if len(words) >= 2 else ""


def printed_emphasis(line: dict, height: float, spellings: frozenset[str] | None) -> str:
    spans = line.get("spans") or []
    if len(spans) < 2 or tuple(line.get("dir") or ()) != (1, 0):
        return ""
    try:
        if line["bbox"][1] <= .29 * height:
            # Single-word small-cap labels need not be document titles.
            if (len(spans) == 2 and re.fullmatch(r"(?:A )?[A-Z]", spans[0]["text"])
                    and re.fullmatch(r"[A-Z]{5,}", spans[1]["text"])
                    and spans[0]["font"] == spans[1]["font"] and spans[0]["size"] >= 9
                    and .78 <= spans[1]["size"] / spans[0]["size"] <= .82
                    and _same_line(spans, spans[0]["size"])):
                return spans[0]["text"] + spans[1]["text"].lower()
            return ""
        if spellings and all(s["text"] for s in spans):
            return _emphasis(spans, spellings)
    except (TypeError, KeyError, ValueError, IndexError):
        pass
    return ""


def front_matter_line(text: str) -> bool:
    return bool(re.fullmatch(
        r"(?:a )?preprint"
        r"|(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|"
        r"Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?) \d{1,2}, (?:19|20)\d{2}"
        r"|arXiv:\d{4}\.\d{4,5}(?:v\d+)?\s+\[[\w.-]+\]\s+\d{1,2} [A-Za-z]{3} (?:19|20)\d{2}",
        text, re.I,
    ))
