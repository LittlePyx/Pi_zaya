"""Conservative prose repairs shared by conversion, diagnostics and indexing."""
from __future__ import annotations

import re
from collections.abc import Iterator

_PAGE = re.compile(r"<!--\s*kb_page\s*:\s*(\d+)\s*-->", re.I)
_AXIS = re.compile(r"(?:wavelength|intensity|frequency|time|distance|voltage|power|position|amplitude|temperature|波长|强度|频率)\s*[\[(](?:[mkμuGn]?Hz|[mkμun]?m|[mμun]?s|dB|K|°C|m?V|m?W|a\.?\s*u\.?)[\])]", re.I)
_GRANT = re.compile(r"(?:grant|award|project|基金项目|资助编号)\s*(?:nos?\.?|numbers?|#|:|：)?\s*[\w/-]*\d{5,}[\w/ -]*", re.I)
_RUNNING = re.compile(r"(?:downloaded from https?://\S+.*|(?:.{2,80}\s+)?(?:vol\.?\s*\d+[, ]+\s*no\.?\s*\d+.*|page\s+\d+\s+of\s+\d+))", re.I)
_PROTECTED = re.compile(
    r"(\$[^$]*\$|\x60[^\x60]*\x60|!?\[[^\]]*\]\([^)]*\)|https?://\S+|10\.\d{4,}/\S+|<[^>]*>"
    r"|(?:[\w.-]+[\\/])+[\w.-]+|[\w.+-]+@[\w.-]+|[\w-]+\.[A-Za-z][A-Za-z0-9]{1,9}\b)"
)
_SENTENCE_END = re.compile(r"""[.!?。！？]+["”’')]*(?:\s*\[\d+(?:[-, ]+\d+)*\])*(?=\s|$)""")
_ABBREVIATION = re.compile(
    r"(?:\b(?:e\.g|i\.e|et\s+al|eqs?|figs?|refs?|no|vol|dr|mr|vs|sec|approx|cf)|\b[A-Z])\.$", re.I
)
_COMPOUND = re.compile(
    r"\b(?:high|low|multi|single|double|cross|non|self|real|time|state|well|two|three|long|short|first|second|near|far|sub|pre|post)-$", re.I
)
# General chemical formula grammar: cation/element prefix + stoichiometric digits (2..12) + anion/element tail,
# covering semiconductors, 2D materials, nonlinear crystals, perovskites, oxides, nitrides, acids, and organics
# without matching CS/ML tokens (BM25, FP16, INT8, GPT4, ResNet50, H264, L1, S2).
_ELEM = (
    r"(?:MA|FA|He|Li|Be|Ne|Na|Mg|Al|Si|Cl|Ar|Ca|Sc|Ti|Cr|Mn|Fe|Co|Ni|Cu|Zn|Ga|Ge|As|Se|Br|Kr|"
    r"Rb|Sr|Zr|Nb|Mo|Tc|Ru|Rh|Pd|Ag|Cd|In|Sn|Sb|Te|Xe|Cs|Ba|La|Ce|Pr|Nd|Sm|Eu|Gd|Tb|Dy|Er|Yb|"
    r"Hf|Ta|Re|Os|Ir|Pt|Au|Hg|Tl|Pb|Bi|H|B|C|N|O|F|P|S|K|V|Y|W|I|U)"
)
_ANION = r"(?:O|S|Se|Te|N|P|As|Sb|F|Cl|Br|I|H|C|B|Si)"
_SUB_NUM = r"(?:1[0-2]|[2-9])"
_FORMULA = re.compile(
    rf"(?<![\w/.-])(?:"
    rf"(?:{_ELEM}{_SUB_NUM}?)*{_ELEM}{_SUB_NUM}{_ANION}{_SUB_NUM}?"
    rf"|(?:{_ELEM}{_SUB_NUM}?)+{_ANION}{_SUB_NUM}"
    rf"|CH3NH3Pb(?:I|Br|Cl)3"
    rf")(?![\w/-]|\.[A-Za-z0-9])"
)
_DIATOMIC_GAS = re.compile(
    r"(?<![\w/.-])(N2|O2|H2|Cl2|Ar2)(?=\s+(?:gas|flow|atmosphere|ambient|purge|purged|pressure|laser|plasma|environment|chamber|气体|气氛|流量|激光)\b)"
)
_UNIT_EXP = re.compile(
    r"(?:(?<=\s)|(?<=[·/]))(cm|mm|μm|nm|km|m|ms|μs|ns|ps|s|Hz|kHz|MHz|K|mol|kg|g|eV|sr)[−-]([1-4])(?![\w/-]|\.[A-Za-z0-9])"
)
_POWER = re.compile(r"(?<![\w./-])10([+−-])(\d{1,2})(?![\w/-])")
_ISOTOPE = re.compile(r"(?<!\w)(13C|14C|15N|18O|2H|1H|31P|19F)(?=\s+(?:NMR|isotope|labelled|labeled)\b)")


def _format_formula(token: str) -> str:
    # Ensure at least 2 distinct element/cation tokens so single-letter codes like S2, F2, C4 never trigger.
    parts = re.findall(rf"{_ELEM}", re.sub(r"\d+", "", token))
    if len(parts) < 2:
        return token
    return r"$\mathrm{" + re.sub(r"(\d+)", r"_{\1}", token) + "}$"


def _notation(text: str) -> str:
    def power(match: re.Match) -> str:
        # A bare 10-4 may equally be a range, score or subtraction.
        if re.search(r"\d\s*[×·xX]\s*$", text[:match.start()]):
            sign = "-" if match[1] in ("-", "−") else ""
            return "$10^{" + sign + match[2] + "}$"
        return match[0]

    text = _POWER.sub(power, text)
    text = _ISOTOPE.sub(lambda m: "${}^{" + m[1][:-1] + r"}\mathrm{" + m[1][-1] + "}$", text)
    text = _DIATOMIC_GAS.sub(lambda m: r"$\mathrm{" + m[1][:-1] + "_{" + m[1][-1] + "}}$", text)
    text = _UNIT_EXP.sub(lambda m: r"$\mathrm{" + m[1] + "}^{-" + m[2] + "}$", text)
    return _FORMULA.sub(lambda m: _format_formula(m[0]), text)


def continues(left: str, right: str) -> bool:
    return bool(
        len(left.split()) >= 4 and re.match(r"[A-Za-z]", left)
        and re.search(r"[a-z][,\-\u00ad]?$", left) and re.match(r"[a-z]{2,}\b", right)
        and not re.match(r"(?:fig(?:ure)?|table|doi|copyright|page)\b", left, re.I)
        and not re.match(r"(?:https?|www|doi|copyright|page|vol|fig|table|references)\b", right, re.I)
        and "|" not in left + right
        and not re.search(r"\b(\w+(?:[ \t]+\w+){2,5})\s*\n\1\b", left[-80:] + "\n" + right[:80], re.I)
    )


def _boundaries(text: str) -> Iterator[int]:
    # Index source sentences, not answer clauses. Never split a formula, URL or link.
    protected = iter(_PROTECTED.finditer(text))
    span = next(protected, None)
    for match in _SENTENCE_END.finditer(text):
        while span and span.end() <= match.start():
            span = next(protected, None)
        if span and span.start() <= match.start():
            continue
        if match[0] == "." and _ABBREVIATION.search(text[max(0, match.start() - 16):match.end()]):
            continue
        yield match.end()


def cross_page_sentence(left: str, right: str) -> tuple[str, str, str]:
    """Return separate page-local text around the one sentence crossing the marker."""
    start = max(_boundaries(left), default=0)
    end = next(_boundaries(right), len(right))
    prefix, first = left[:start].rstrip(), left[start:].lstrip()
    last, suffix = right[:end].rstrip(), right[end:].lstrip()
    if first.endswith(("-", "\u00ad")):
        if first.endswith("\u00ad") or not (_COMPOUND.search(first) or re.match(
            r"(?:based|specific|dependent|independent|free|level|order|scale|like|sensitive|induced|related)\b", last
        )):
            first = first[:-1]
    else:
        first += " "
    return prefix, first + last, suffix


def repair_prose_fidelity(text: str, *, preserve_page_marker_spacing: bool = False) -> tuple[str, bool]:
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
            if not preserve_page_marker_spacing and previous and page == previous + 1:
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
