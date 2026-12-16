from __future__ import annotations

import re
import unicodedata

_RE_WORD = re.compile(
    r"[A-Za-z0-9_]+|[\u4e00-\u9fff]",  # English/number tokens OR single CJK char
    flags=re.UNICODE,
)


def tokenize(text: str, *, bigram_cjk: bool = False) -> list[str]:
    raw = str(text or "")
    if raw and not raw.isascii():
        # Expand LaTeX ligatures (ﬁ -> fi, ﬂ -> fl, ﬀ -> ff) before word splitting.
        raw = unicodedata.normalize("NFKC", raw)
    # Lowercasing the entire string is equivalent only for ASCII.
    # For example, lowercasing İ before splitting would introduce an i.
    if raw.isascii():
        return _RE_WORD.findall(raw.lower())
    out = [t.lower() for t in _RE_WORD.findall(raw)]
    # Optionally append CJK bigrams for better phrase-level matching.
    if bigram_cjk:
        cjk_region: list[str] = []
        for t in out:
            if len(t) == 1 and "\u4e00" <= t <= "\u9fff":
                cjk_region.append(t)
            else:
                if len(cjk_region) >= 2:
                    out.extend(cjk_region[i] + cjk_region[i + 1] for i in range(len(cjk_region) - 1))
                cjk_region.clear()
        if len(cjk_region) >= 2:
            out.extend(cjk_region[i] + cjk_region[i + 1] for i in range(len(cjk_region) - 1))
    return out
