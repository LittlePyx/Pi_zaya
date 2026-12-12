"""Conservative prose repairs shared by conversion, diagnostics and indexing."""
from __future__ import annotations

import re

_PAGE = re.compile(r"<!--\s*kb_page\s*:\s*(\d+)\s*-->", re.I)
_AXIS = re.compile(r"(?:wavelength|intensity|frequency|time|distance|voltage|power|position|amplitude|temperature|波长|强度|频率)\s*[\[(](?:[mkμuGn]?Hz|[mkμun]?m|[mμun]?s|dB|K|°C|m?V|m?W|a\.?\s*u\.?)[\])]", re.I)
_GRANT = re.compile(r"(?:grant|award|project|基金项目|资助编号)\s*(?:nos?\.?|numbers?|#|:|：)?\s*[\w/-]*\d{5,}[\w/ -]*", re.I)
_RUNNING = re.compile(r"(?:downloaded from https?://\S+.*|(?:.{2,80}\s+)?(?:vol\.?\s*\d+[, ]+\s*no\.?\s*\d+.*|page\s+\d+\s+of\s+\d+))", re.I)
_PROTECTED = re.compile(r"(\$[^$]*\$|\x60[^\x60]*\x60|!?\[[^\]]*\]\([^)]*\)|https?://\S+|10\.\d{4,}/\S+|<[^>]*>)")
_FORMULA = re.compile(r"(?<![\w/])(?:CO2|H2O|CsPbBr3|SiO2|TiO2|Al2O3|CH4|H2SO4|C6H12O6)(?![\w/-])")
_POWER = re.compile(r"(?<![\w./-])10[−-](\d{1,2})(?![\w/-])")
_ISOTOPE = re.compile(r"(?<!\w)(13C|14C|15N|18O|2H)(?=\s+(?:NMR|isotope|labelled|labeled)\b)")


def _notation(text: str) -> str:
    def power(match: re.Match) -> str:
        # A bare 10-4 may equally be a range, score or subtraction.
        if (re.search(r"(?:[×·≈=<>]|[0-9]\s*[xX])\s*$", text[:match.start()])
                or re.match(r"\s+(?:[mnpμuk]?(?:m|s|Hz|V|W|A|M)|mol|Pa)\b", text[match.end():])):
            return "$10^{-" + match[1] + "}$"
        return match[0]

    text = _POWER.sub(power, text)
    text = _ISOTOPE.sub(lambda m: "${}^{" + m[1][:-1] + r"}\mathrm{" + m[1][-1] + "}$", text)
    return _FORMULA.sub(lambda m: r"$\mathrm{" + re.sub(r"(\d+)", r"_{\1}", m[0]) + "}$", text)


def continues(left: str, right: str) -> bool:
    return bool(
        len(left.split()) >= 4 and re.match(r"[A-Za-z]", left)
        and re.search(r"[a-z](?:,|-)?$", left) and re.match(r"[a-z]{2,}\b", right)
        and not re.match(r"(?:fig(?:ure)?|table|doi|copyright|page)\b", left, re.I)
        and not re.match(r"(?:https?|www|doi|copyright|page|vol|fig|table|references)\b", right, re.I)
        and "|" not in left + right
    )


def repair_prose_fidelity(text: str) -> tuple[str, bool]:
    lines = text.split("\n")
    protected = ""
    page = 0
    skip: set[int] = set()
    for i, line in enumerate(lines):
        st = line.strip()
        if protected:
            if st.startswith(protected):
                protected = ""
            continue
        if st.startswith(("\x60\x60\x60", "~~~", "$$", r"\[")):
            if st[:2] in ("$$", r"\["):
                if not st[2:].endswith(("$$", r"\]")):
                    protected = "$$" if st.startswith("$$") else r"\]"
            else:
                protected = st[:3]
            continue
        if re.match(r"^#+\s+(?:\d+\.?\s+)?(?:references|bibliography|参考文献)\s*$", st, re.I):
            break
        marker = _PAGE.fullmatch(st)
        if marker:
            previous, page = page, int(marker[1])
            if previous and page == previous + 1:
                a, b = i - 1, i + 1
                while a >= 0 and not lines[a].strip():
                    a -= 1
                while b < len(lines) and not lines[b].strip():
                    b += 1
                if a >= 0 and b < len(lines) and continues(lines[a], lines[b]):
                    skip.update(range(a + 1, i))
                    skip.update(range(i + 1, b))
            continue
        if not st or line.startswith(("    ", "\t")) or st.startswith(("<", "!", "|")):
            continue
        heading = re.fullmatch(r"#{2,3}\s+(.+)", st)
        if heading and any(rx.fullmatch(heading[1]) for rx in (_AXIS, _GRANT, _RUNNING)):
            line = heading[1]
        if line.startswith("#") or line.count("$") % 2 or r"\(" in line or r"\[" in line:
            continue
        parts = _PROTECTED.split(line)
        parts[::2] = [_notation(p) for p in parts[::2]]
        lines[i] = "".join(parts)
    result = "\n".join(line for i, line in enumerate(lines) if i not in skip)
    return result, result != text
