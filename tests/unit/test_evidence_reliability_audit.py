from __future__ import annotations

import json
from pathlib import Path

from kb.retrieval_terms import read_terms, save_terms
from kb.store import save_docs_index, write_doc_chunks
from tools.research_qa.audit_evidence_reliability import _bound_sources, source_probe, terminology_probe


def test_local_regression_is_read_only_and_aggregates_over_eligible_queries(tmp_path: Path):
    root = tmp_path / "db"
    root.mkdir()
    paper = root / "private-paper.md"
    paper.write_text(
        "<!-- kb_page: 1 -->\nThe detector exhibits a measured\n<!-- kb_page: 2 -->\ntiming jitter of 14 ps.",
        encoding="utf-8",
    )
    outside = tmp_path / "outside.md"
    outside.write_text("<!-- kb_page: 99 -->", encoding="utf-8")
    write_doc_chunks(root, "detector", [{
        "text": "The detector exhibits a measured timing jitter of 14 ps.",
        "meta": {"source_path": "papers/private-paper.md", "page_start": 1, "page_end": 2},
    }])
    save_docs_index(root, {
        "detector": {"path": str(paper), "index_status": "ready", "num_chunks": 1},
        "outside": {"path": str(outside), "index_status": "failed", "num_chunks": 0},
    })
    save_terms(root, [["未公开术语", "private user term"]], read_terms(root)["revision"])

    def snapshot():
        return {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}

    before = snapshot()
    sources = source_probe(root)
    terms = terminology_probe(root)
    assert snapshot() == before
    assert sources["read"] == sources["skipped"] == sources["joins"] == 1
    assert sources["markers"] == 2 and sources["marker_drift"] == sources["non_idempotent"] == 0
    assert terms["eligible_pairs"] == terms["indexed_chunks"] == 1
    assert terms["with_glossary"]["top1"] == terms["with_glossary"]["answer_with_bound_phrase"] == 1
    output = json.dumps([sources, terms])
    assert "private" not in output and "timing jitter" not in output and str(tmp_path.name) not in output


def test_phrase_credit_requires_its_own_valid_citation_with_matching_original():
    correct = {"text": "Reported timing jitter was stable.", "meta": {"source_path": "example.md"}}
    other = {"text": "Different metric."}
    result = {"hits": [correct, other], "answer": "The timing jitter was stable [2].\nOther result [1]."}
    assert not _bound_sources(result, "timing jitter")
    result["answer"] = "The timing jitter was stable [1]."
    assert _bound_sources(result, "timing jitter")
    correct["meta"]["local_evidence_excerpt"] = "invented timing jitter"
    assert not _bound_sources(result, "timing jitter")


def test_term_probe_counts_partial_word_distractors_separately(tmp_path: Path):
    rows = [
        {"id": str(i), "text": "The sensor has dark current. A count was obtained at each rate.",
         "meta": {"source_path": f"other-{i}.md", "chunk_id": str(i)}}
        for i in range(4)
    ]
    rows.append({"id": "4", "text": "Measured dark count rate was stable.",
                 "meta": {"source_path": "target.md", "chunk_id": "4"}})
    write_doc_chunks(tmp_path, "detector", rows)
    save_docs_index(tmp_path, {"detector": {"index_status": "ready", "num_chunks": len(rows)}})
    result = terminology_probe(tmp_path)
    assert result["with_glossary"]["answer_with_bound_phrase"] == 1
    for scope in ("current_paper", "basket"):
        assert result["missing_glossary_phrases"][scope] == {
            "cases": 1, "with_citations": 0, "with_hits": 0, "out_of_scope_hits": 0, "agent_errors": 0,
        }
