"""Reopen the saved Planck prose citation and check every nonblank glyph against the PDF paint stream."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.research_qa import audit_default_local_turns as turns
from tools.research_qa.audit_grouped_table_turns import _prepare
from tools.research_qa.audit_pdf_glyphs import check_cards


_PAPER = "1807.06209"
_QUESTION = "How does the mass constraint compare with PCP15 without high multipole polarization?"
_TEX = r"$C_{\ell} \propto A_{s}e^{-2\tau}$"
_INK = "Cℓ∝Ase−2τ"
# From the original paint stream between sentence boundaries, spaces excluded.
_SENTENCE = "8b2c32bcdeb004e6577397d47836e6950efbfe8b64a9a7a4ab217e2e18f5cb4f"
_CHANGES = [(r"\ell", "l"), ("-2", "+2"), ("-2", "-3"), ("propto", "approx"),
            ("_{s}", ""), ("_{s}", "^{s}"), ("tau", "alpha"), ("e^", "e_")]


def _selection(page, quote: str, boxes: list[dict]) -> dict:
    plain = "".join(quote.replace(_TEX, _INK).split())
    if quote.count(_TEX) != 1 or sha256(plain.encode()).hexdigest() != _SENTENCE:
        raise ValueError("Expected the entire printed sentence, including the relation and exponent")
    if page.rotation or not boxes or any(not (0 <= b["x"] < b["x"] + b["w"] <= 1
            and 0 <= b["y"] < b["y"] + b["h"] <= 1) for b in boxes):
        raise ValueError("Expected in-frame boxes on the unrotated fixture")
    ink = []
    marked = set()
    for run in page.get_texttrace():
        for code, _, (_, y), (x0, y0, x1, y1) in run["chars"]:
            if chr(code).isspace():
                continue
            cx = (x0 + x1) / (2 * page.rect.width)
            cy = (y0 + y1) / (2 * page.rect.height)
            if any(b["x"] <= cx <= b["x"] + b["w"] and b["y"] <= cy <= b["y"] + b["h"] for b in boxes):
                marked.add(len(ink))
            ink.append((chr(code), y, run["size"]))
    source = "".join(c for c, _, _ in ink)
    start = source.find(plain)
    if start < 0 or source.find(plain, start + 1) >= 0 or marked != set(range(start, start + len(plain))):
        raise ValueError("Selection differs from the unique physical passage")
    offset = start + plain.index(_INK)
    _, baseline, size = ink[offset]
    for i, (_, y, font_size) in enumerate(ink[offset:offset + len(_INK)]):
        if i in (1, 4):
            valid = .10 <= (y - baseline) / size <= .40 and font_size < .9 * size
        elif i >= 6:
            valid = .20 <= (baseline - y) / size <= .70 and font_size < .9 * size and abs(y - ink[offset + 6][1]) < .2
        else:
            valid = abs(y - baseline) < .2 and abs(font_size - size) < .2
        if not valid:
            raise ValueError("The formula's script direction, baseline or size has changed")
    return dict(nonblank=len(plain), digits=sum(c.isdigit() for c in plain),
                subscripts=2, raised_glyphs=3, sha256=_SENTENCE, verified=True)


def audit(root: Path, pdf_dir: Path, converted_dir: Path) -> dict:
    import fitz
    from fastapi.testclient import TestClient
    from api.main import app
    from api.routers import chat as router
    from kb.llm import DeepSeekChat

    if router.get_settings().db_dir != root / "db" or router.get_settings().chat_db_path != root / "chat.sqlite3":
        raise ValueError("Expected an isolated library")
    paths, signatures = _prepare(root, pdf_dir, converted_dir)
    path = paths[_PAPER]
    client = TestClient(app)
    try:
        with patch.object(DeepSeekChat, "__init__", side_effect=AssertionError("Unexpected model call")):
            body = dict(prompt=_QUESTION, query_scope="current_paper", source_lock_path=path)
            limit = router.LocalEvidenceTurnBody(prompt="probe").top_k
            conv, _, hits = turns._ask(client, router, "1", body, {path}, limit)
            cards = check_cards(client, conv, hits, root / "pdfs")
            response = client.get(f"/api/conversations/{conv}/messages_page")
            response.raise_for_status()
            packet = response.json()["messages"][-1]["meta"]["paper_guide_contracts"]["render_packet"]
            if [c["rank"] for c in cards] != [1, 2, 5, 4] or not all(c["verified"] for c in cards[:3]):
                raise ValueError("Missing or repeated visible evidence")
            quote = packet["cite_details"][-1]["reader_evidence_quote"]

            def locate(text: str) -> dict:
                info = client.get("/api/figures/page-info", params={
                    "source_path": path, "page": 48, "highlight_text": text,
                })
                info.raise_for_status()
                return info.json()

            actual = locate(quote)
            if (cards[-1]["page"] != 48 or cards[-1]["match"] != actual["highlight_match_kind"]
                    or cards[-1]["match"] != "passage"):
                raise ValueError("The saved card did not land on the entire passage")
            with fitz.open(root / "pdfs" / f"{_PAPER}.pdf") as document:
                boxes = actual["highlight_boxes"]
                proof = _selection(document[47], quote, boxes)
                for changed in (boxes[1:], boxes[:-1], [dict(x=0, y=0, w=1, h=1)]):
                    try:
                        _selection(document[47], quote, changed)
                    except ValueError:
                        continue
                    raise ValueError("Truncated or whole-page highlights are not proof")
            for old, new in _CHANGES:
                if old not in quote or locate(quote.replace(old, new))["highlight_match_kind"] == "passage":
                    raise ValueError("Changed notation must not verify")
            return dict(paper=_PAPER, source=signatures[_PAPER], ordinary_text_checks=cards,
                        independent_paint_check=proof, rejected_changes=len(_CHANGES), rejected_selections=3)
    finally:
        client.close()
        router.get_chat_store.cache_clear()
        router.get_settings.cache_clear()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", required=True, type=Path)
    parser.add_argument("--converted-dir", required=True, type=Path)
    args = parser.parse_args()
    if "api.main" in sys.modules or "kb.config" in sys.modules:
        raise RuntimeError("Start this audit in a fresh process")
    with TemporaryDirectory(prefix="pi-zaya-inline-") as folder:
        root = Path(folder).resolve()
        with patch.dict(os.environ, turns._environment(root), clear=True), turns._local_network():
            with patch("dotenv.load_dotenv", return_value=False):
                result = audit(root, args.pdf_dir.resolve(strict=True), args.converted_dir.resolve(strict=True))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
