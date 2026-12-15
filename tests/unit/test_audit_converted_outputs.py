from __future__ import annotations

from hashlib import sha256
import json

import pytest

from tools.research_qa import audit_converted_outputs as audit


_SOURCE = {"paper": {"pages": 2, "sha256": "fixed-pdf"}}
_PAGE = "<!-- kb_page: 1 -->\n\n| row | 3 |\n\n![Figure](./assets/page_1_fig_1.png)\n\n<!-- kb_page: 2 -->\n\nBody."


def _make(root, *, text=_PAGE, picture=b"image", raw=b"original", cache_hit=False):
    directory = root / "paper"
    cache = directory / ".conversion_cache"
    (directory / "assets").mkdir(parents=True)
    (directory / "output.md").write_text(text, encoding="utf-8")
    if picture:
        (directory / "assets/page_1_fig_1.png").write_bytes(b"\x89PNG\r\n\x1a\n" + picture)
    meta = dict(page_output_fingerprint="version", config_fingerprint="config", status="ready")
    manifest = dict(**meta, source_fingerprint="fixed-pdf", total_pages=2, stored=[1, 2], hits=[1] if cache_hit else [])
    for n in (1, 2):
        target = cache / "pages" / f"{n:05d}"
        target.mkdir(parents=True)
        value = raw if n == 1 else b"second"
        (target / "page.txt").write_bytes(value)
        item = dict(**meta, page_number=n, markdown_sha256=sha256(value).hexdigest())
        (target / "entry.json").write_text(json.dumps(item), encoding="utf8")
    (cache / "manifest.json").write_text(json.dumps(manifest), encoding="utf8")
    return root


def test_every_page_and_referenced_asset_count_even_if_markdown_is_identical(tmp_path):
    a = _make(tmp_path / "a")
    b = _make(tmp_path / "b")
    stat = audit.compare(a, b, _SOURCE)
    assert stat["totals"]["pages"] == 2 and stat["totals"]["stable_papers"] == 1
    assert "Body." not in json.dumps(stat)
    c = _make(tmp_path / "c", picture=b"changed pixels", raw=b"changed run")
    changed = audit.compare(a, c, _SOURCE)["papers"]["paper"]["changed"]
    assert changed == {"md": [], "raw": [1], "tables": [], "figures": [1], "table_images": []}
    d = _make(tmp_path / "d", text=_PAGE.replace("| 3 |", "| 4 |"))
    diff = audit.compare(a, d, _SOURCE)
    assert diff["totals"]["stable_papers"] == 0 and diff["papers"]["paper"]["changed"]["tables"] == [1]


@pytest.mark.parametrize("kwargs", [
    {"cache_hit": True}, {"picture": b""}, {"text": _PAGE.replace("page: 2", "page: 1")},
    {"text": _PAGE.replace("page_1_fig", "page_2_fig")}, {"text": _PAGE.replace("./assets/", "../assets/")},
])
def test_same_defect_on_both_sides_is_not_a_successful_repeat(tmp_path, kwargs):
    with pytest.raises((ValueError, FileNotFoundError)):
        audit.compare(_make(tmp_path / "a", **kwargs), _make(tmp_path / "b", **kwargs), _SOURCE)


def test_independent_work_and_matching_edition_are_required(tmp_path):
    a, b = _make(tmp_path / "a"), _make(tmp_path / "b")
    with pytest.raises(ValueError, match="different directories"):
        audit.compare(a, a, _SOURCE)
    with pytest.raises(ValueError, match="pinned edition"):
        audit.compare(a, b, {"paper": {"sha256": "other", "pages": 2}})
    (b / "paper/.conversion_cache/pages/00001/page.txt").write_text("overwritten", encoding="utf8")
    with pytest.raises(ValueError, match="stale"):
        audit.compare(a, b, _SOURCE)
