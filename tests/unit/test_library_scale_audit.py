from __future__ import annotations

from tools.research_qa import audit_library_scale as scale


def test_distractors_are_unique_nonempty_and_do_not_use_annotations():
    def doc(title, body):
        return {"title": title, "full_text": [{"paragraphs": [body]}], "qas": object()}

    sources = {
        "2209.0107": doc("Last", "Last paragraph."),
        "2209.0103": doc("Prior", "Same   passage."),
        "2209.0102": doc("Source", "Same passage."),
        "2209.0104": doc("Source", "Different edition."),
        "2209.0105": doc("Empty", "  "),
        "2209.0106": doc("New", "Existing."),
        "2209.0101": doc("Earlier", "Earlier article."),
    }
    original = {"2209.0101"}
    keys = {scale._digest([{"text": "existing."}])}
    papers = list(scale._distractors(sources, original, keys))
    assert [key for key, _ in papers] == ["2209.0102", "2209.0107"]
    assert all("page_start" not in row["meta"] for _, rows in papers for row in rows)
    assert scale._peak_mb() > 0


def test_distractors_share_ids_titles_and_bodies_across_splits():
    def doc(label, text):
        return {"title": label, "full_text": [{"paragraphs": [text]}], "qas": object()}

    digests, titles = set(), set()
    rows = dict(scale._distractors({"2209.0102": doc("ONE  title", "First.")}, set(), digests, titles))
    candidates = {
        "2209.0101": doc("Another", "First."),
        "2209.0102": doc("Old ID", "Other edition."),
        "2209.0103": doc("One title", "Updated."),
        "2209.0104": doc("New", "Distinct."),
    }
    assert list(dict(scale._distractors(candidates, set(rows), digests, titles))) == ["2209.0104"]


def test_result_digest_excludes_only_diagnostics_and_tracks_order_scores_and_quote_text():
    hits = [{"id": "a", "score": 1.23, "meta": {"local_evidence_excerpt": "Fine."}}, {"id": "b"}]
    turn = {"answer": "Two sources.", "hits": hits, "agent_trace": {"elapsed_ms": 3}}
    digest = scale._result_digest(turn)
    assert digest == scale._result_digest(dict(turn, agent_trace={"elapsed_ms": 12}))
    assert digest != scale._result_digest(dict(turn, hits=hits[::-1]))
    assert digest != scale._result_digest(dict(turn, answer="One source."))
    assert digest != scale._result_digest(dict(turn, hits=[dict(hits[0], score=1.230001), hits[1]]))
    hits[0]["meta"]["local_evidence_excerpt"] = "Changed."
    assert digest != scale._result_digest(turn)


def test_source_and_position_scores_do_not_depend_on_page_coverage_or_hidden_hits():
    groups = [{"paper": k} for k in ("north", "south", "south")]
    turn = {
        "agent_trace": {"status": "done"},
        "hits": [{"meta": {"source_path": k + ".md"}} for k in ("east", "north", "north", "south")],
        "answer": "- Body A [2].\n- Body B [3].\n- Body C [1].",
    }
    assert scale._source_slots(turn, groups) == {
        "first_candidate": 0, "first_visible": 1, "candidate_count": 4, "matching_candidates": 3,
        "visible_count": 3, "matching_visible": 2, "all_targets_visible": 0,
    }
    turn["answer"] += "\n- Body D [4]."
    assert scale._source_slots(turn, groups)["all_targets_visible"] == 1
    turn["answer"] = ""
    assert scale._source_slots(turn, groups)["first_visible"] == 0
