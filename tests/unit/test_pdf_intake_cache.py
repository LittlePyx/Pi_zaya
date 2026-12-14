from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import fitz
import pytest

from kb import pdf_duplicates as intake


def _pdf(path: Path, title: str = "", *, text: str = "Sample.", margin: str = "") -> Path:
    path.parent.mkdir(exist_ok=True, parents=True)
    with fitz.open() as doc:
        if title:
            doc.set_metadata({"title": title})
        page = doc.new_page()
        page.insert_text((80, 75), text, fontsize=10)
        if margin:
            page.insert_text((32, 600), margin, fontsize=12, rotate=90)
        doc.save(path)
    return path


def _same_stats(*files):
    size = max(path.stat().st_size for path in files)
    for path in files:
        with path.open("ab") as stream:
            stream.write(b" " * (size - path.stat().st_size))
        os.utime(path, ns=(1777777700000000000,) * 2)


def _record(path):
    return {"path": path, "sha1": hashlib.sha1(path.read_bytes()).hexdigest()}


def test_relative_cache_keys_and_sha1_invalidation_for_same_size_and_mtime(tmp_path):
    title = "Quantum imaging under varying illumination"
    different = "Atmospheric sensor characteristics over a decade"
    a = _pdf(tmp_path / "a" / "sample.pdf", title)
    b = _pdf(tmp_path / "b" / "sample.pdf", different)
    upload = _pdf(tmp_path / "incoming.pdf", title)
    _same_stats(a, b)
    expected = [{"name": "sample.pdf", "signals": ["title"]}]
    for paths in ((a, b), (b, a)):
        result = intake.inspect_duplicates(upload, tmp_path, [{"path": p} for p in paths])
        assert result["possible_duplicates"] == expected
    assert set(json.loads((tmp_path / intake._CACHE_FILE).read_text(encoding="utf-8"))) == {"a/sample.pdf", "b/sample.pdf"}
    assert intake.inspect_duplicates(upload, tmp_path, [_record(a)])["possible_duplicates"] == expected
    a.write_bytes(b.read_bytes())
    _same_stats(a, b)
    assert intake.inspect_duplicates(upload, tmp_path, [_record(a)])["possible_duplicates"] == []
    intake._signals.cache_clear()
    assert intake.inspect_duplicates(upload, tmp_path, [_record(a)])["possible_duplicates"] == []
    assert intake._signals.cache_info().misses == 1


@pytest.mark.parametrize(("field", "bad"), [
    ("shingles", 42), ("shingles", [["nested"]]), ("shingles", ["xyz"]),
    ("title", {}), ("digest", "bad"), ("version", 0), ("arxiv", []), ("doi", False),
])
def test_only_bad_cache_row_is_rebuilt(tmp_path, field, bad):
    title = "Quantum imaging under varying illumination"
    a = _pdf(tmp_path / "a.pdf", title)
    b = _pdf(tmp_path / "b.pdf", "Atmospheric sensor characteristics over a decade")
    upload = _pdf(tmp_path / "incoming.pdf", title)
    records = [_record(a), _record(b)]
    expected = intake.inspect_duplicates(upload, tmp_path, records)
    cache = tmp_path / intake._CACHE_FILE
    before = json.loads(cache.read_text(encoding="utf-8"))
    damaged = {**before, a.name: {**before[a.name], field: bad}}
    cache.write_text(json.dumps(damaged), encoding="utf-8")
    intake._signals.cache_clear()
    assert intake.inspect_duplicates(upload, tmp_path, records) == expected
    assert intake._signals.cache_info().misses == 2  # upload and one invalid row
    assert json.loads(cache.read_text(encoding="utf-8")) == before
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("header", [
    "Under review as a conference paper at ICLR 2027",
    "Published as a conference paper at ICLR 2026",
    "Provided proper attribution is provided, the owner grants permission to reproduce.",
    "Preprint. Under review.",
])
def test_conference_and_license_banners_are_not_titles(tmp_path, header):
    title = "Optical transfer functions for wide field microscopy"
    original = _pdf(tmp_path / "a.pdf", title)
    with fitz.open() as doc:
        page = doc.new_page()
        page.insert_text((60, 40), header, fontsize=9)
        page.insert_text((60, 90), title, fontsize=12)
        doc.save(tmp_path / "b.pdf")
    result = intake.inspect_duplicates(tmp_path / "b.pdf", tmp_path, [_record(original)])
    assert result["local_title"] == title
    assert result["possible_duplicates"] == [{"name": "a.pdf", "signals": ["title"]}]


def test_only_margin_arxiv_notice_links_versions_and_cited_doi_does_not_match(tmp_path):
    notice = "arXiv:2312.01234v1  [cs.CV]  18 Dec 2023"
    source = _pdf(tmp_path / "paper.pdf", "A study of optical microscopy", margin=notice, text="doi:10.1234/shared")
    version = _pdf(tmp_path / "version.pdf", "Different title after revision", margin=notice.replace("v1", "v2"))
    cited = _pdf(tmp_path / "cited.pdf", "Extracts in image classification",
                 text=notice + "\nAbstract\nWe compare with doi:10.1234/shared.")
    assert intake.inspect_duplicates(version, tmp_path, [_record(source)])["possible_duplicates"] == [
        {"name": "paper.pdf", "signals": ["arXiv"]},
    ]
    result = intake.inspect_duplicates(cited, tmp_path, [_record(source)])
    assert result["possible_duplicates"] == [] and result["local_doi"] == ""
