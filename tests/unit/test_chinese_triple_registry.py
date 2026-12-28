"""A new audit registry must never fall back to development examples on a missing digest."""
from __future__ import annotations

import hashlib

import pytest

from tools.research_qa import audit_chinese_triples as audit


@pytest.mark.parametrize(("mode", "prefix"), [
    ("holdout", "c"), ("repeat", "d"), ("methods", "e"),
    ("fair", "f"), ("recall", "g"), ("replication", "h"), ("whole", "i"), ("retention", "j"),
    ("admission", "k"), ("depth", "l"), ("support", "m"), ("independence", "n"), ("recovery", "o"),
])
def test_registered_triples_require_their_own_questions(mode, prefix):
    stem, expected = audit.REGISTRIES[mode]
    labels = (audit.ROOT / "docs" / f"zh_coverage_{stem}_questions_v1.json").read_bytes()
    digest = hashlib.sha256(labels.replace(b"\r\n", b"\n")).hexdigest()
    papers, sources = audit._papers(mode, digest)
    assert sources == expected
    assert set(papers) == {f"{prefix}{i:02}" for i in range(1, 19)}
    assert all(len(paper["questions"]) == 3 for paper in papers.values())
    for invalid in (None, "", "0" * 64):
        with pytest.raises(ValueError, match="Invalid registered digest"):
            audit._papers(mode, invalid)


def test_development_requires_explicit_selection():
    papers, digest = audit._papers("dev", None)
    assert digest == audit.DIGEST
    assert set(papers) == {f"a{i:02}" for i in range(1, 19)}
