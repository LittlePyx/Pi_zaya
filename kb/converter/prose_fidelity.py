"""Conservative prose repairs shared by conversion, diagnostics and indexing."""
from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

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
# A syntactically plausible formula is only a candidate. Codes in addresses,
# method names and indices often use the same letters as chemical elements.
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


_CHEMISTRY = re.compile(
    r"\b(?:stoichiometr\w*|molecules?|compounds?|oxides?|sulfides?|nitride[s]?|"
    r"perovskites?|nanoparticles?|crystals?|films?|layers?|doped|aqueous|electrolyte|gas)\b"
    r"|化学式|晶体|材料|分子|掺杂|薄膜|溶液", re.I,
)
_CODE = re.compile(
    r"\b(?:denois\w*|algorithms?|networks?|models?|methods?|architectures?|baselines?|"
    r"datasets?|protocols?|postcodes?|addresses?|university|department)\b|算法|模型|网络|基线|邮编", re.I,
)
_POSTCODE_TAIL = re.compile(r"\s+\d[A-Z]{2}\b")
_QUANTITY = re.compile(
    r"(?<![\w.-])(?:\d+(?:\.\d+)?(?:[eE][+−-]?\d+)?|\.\d+)"
    r"(?:\s*[×·xX]\s*(?:10[+−-]\d{1,2}|\$10\^\{[−-]?\d+\}\$))?"
    r"(?:[\s·/]+(?:[munμkMG]?(?:[AWVJKgms]|Hz|eV|mol|cd)|cm|sr|counts?|photons?|electrons?|cycles?)"
    r"(?:[−-][1-4])?){0,6}[\s·/]+$"
)
_INDEX = re.compile(r"\b(?:step|order|index|iteration|epoch|layer|sample|fold|stage|size|offset|neighbor)s?\b", re.I)
_UNIT_LABEL = re.compile(r"(?:\b(?:units? of|measured in|expressed in|rate in)|单位为)\s*$", re.I)
_COMMON_FORMULAS = {"H2O", "CO2", "NH3", "CH4", "H2S", "N2O", "SO2", "NO2", "H2O2"}
_NOTATION = re.compile("|".join(
    f"(?P<{key}>{rule.pattern})"
    for key, rule in (("power", _POWER), ("isotope", _ISOTOPE), ("gas", _DIATOMIC_GAS),
                      ("unit", _UNIT_EXP), ("formula", _FORMULA))
))


def _chemical(token: str, before: str, after: str) -> bool:
    if _POSTCODE_TAIL.match(after):
        return False
    parts = re.findall(_ELEM, token)
    if len(set(parts)) < 2:
        return False
    if token in _COMMON_FORMULAS or any(len(p) > 1 for p in parts):
        return True
    # Two single-letter symbols separated by a digit are especially ambiguous.
    context = before[-55:] + " " + after[:55]
    return bool(_CHEMISTRY.search(context) and not _CODE.search(context))


def _notation(text: str, *, prefix: str = "", page: int = 0, events: list[dict] | None = None) -> str:
    def format_token(match: re.Match) -> str:
        raw = match[0]
        before = (prefix[-100:] + text[max(0, match.start() - 100):match.start()])[-100:]
        after = text[match.end():match.end() + 60]
        display = raw
        if match["power"]:
            if re.search(r"\d\s*[×·xX]\s*$", before):
                sign = "-" if raw[2] in ("-", "−") else ""
                display = "$10^{" + sign + raw[3:] + "}$"
        elif match["isotope"]:
            display = "${}^{" + raw[:-1] + r"}\mathrm{" + raw[-1] + "}$"
        elif match["gas"]:
            display = r"$\mathrm{" + raw[:-1] + "_{" + raw[-1] + "}}$"
        elif match["unit"]:
            measured = _QUANTITY.search(before) or _UNIT_LABEL.search(before)
            if measured and not _INDEX.match(after.lstrip()) and not _INDEX.search(before[-16:]):
                display = r"$\mathrm{" + raw[:-2] + "}^{-" + raw[-1] + "}$"
        elif _chemical(raw, before, after):
            display = r"$\mathrm{" + re.sub(r"(\d+)", r"_{\1}", raw) + "}$"
        if events is not None and len(events) < 100:
            event = {"page": page, "raw": raw, "display": display,
                     "decision": "preserved" if raw == display else "formatted"}
            if event not in events:
                events.append(event)
        return display

    return _NOTATION.sub(format_token, text)


def notation_review(text: str, events: list[dict]) -> list[dict]:
    """Retain bounded token pairs only on pages where the accepted Markdown contains them."""
    if not isinstance(events, list) or not events:
        return []
    pages: dict[int, list[str]] = {}
    page = 0
    for line in text.splitlines():
        if marker := _PAGE.fullmatch(line.strip()):
            page = int(marker[1])
        else:
            pages.setdefault(page, []).append(line)
    review = []
    for item in events:
        if not isinstance(item, dict) or not isinstance(item.get("page"), int) or item in review:
            continue
        token = item.get("display")
        if isinstance(token, str) and token and any(token in line for line in pages.get(item["page"], [])):
            review.append(item)
            if len(review) >= 100:
                break
    return review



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


def repair_prose_fidelity(
    text: str, *, preserve_page_marker_spacing: bool = False, notation_events: list[dict] | None = None,
    source_pdf: Path | str | None = None,
) -> tuple[str, bool]:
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
        offset = 0
        for index in range(0, len(parts), 2):
            part = parts[index]
            parts[index] = _notation(part, prefix=line[max(0, offset - 100):offset], page=page, events=notation_events)
            offset += len(part) + (len(parts[index + 1]) if index + 1 < len(parts) else 0)
        lines[i] = "".join(parts)
    result = "\n".join(line for i, line in enumerate(lines) if i not in skip)
    # Explicit repair of previously imported Markdown. Fresh conversions
    # reuse the open document once all pages have been assembled.
    if source_pdf:
        from .pdf_figure_captions import finalize_pdf_prose

        try:
            import fitz

            with fitz.open(str(source_pdf)) as document:
                result = finalize_pdf_prose(result, document)
        except Exception:
            # The existing source-independent repairs are still applicable.
            pass
    return result, result != text
