from __future__ import annotations

import copy

import pytest

from kb.multi_evidence_retrieval import diversify_evidence, search_hits_with_fallback
from tools.research_qa.audit_multi_evidence import OPTICS_FIXTURE, VISION_FIXTURE, _pages, covers, load_plan


def _hit(i: int, text: str, source: str = "a.md", page: int = 1) -> dict:
    return {"id": str(i), "text": text, "score": 30.0 - i,
            "meta": {"source_path": source, "page_start": page, "page_end": page}}


def test_multiple_questions_keep_original_top_and_find_a_different_measurement():
    rows = [_hit(i, f"Microscope resolution and aperture constraint at position {i}") for i in range(9)]
    rows.append(_hit(9, "The measured frame interval and sensor latency were 16 ms and 100 µs.", "b.md", 4))
    before = copy.deepcopy(rows)
    order = diversify_evidence("What limits microscope resolution? How long was sensor latency?", rows, top_k=4)
    assert order[0] == 0 and 9 in order[:3]
    assert sorted(order) == list(range(len(rows))) and rows == before
    assert diversify_evidence("What limits microscope resolution?", rows, top_k=4) == list(range(len(rows)))


def test_bilingual_ranking_keeps_score_and_scope_on_the_same_hit():
    rows = [_hit(i, f"The matrix size is measured at location {i}") for i in range(7)]
    rows.append(_hit(7, "实测中心波长 850 nm，光束直径 2 mm。", page=8))
    class Pool:
        def search(self, query, top_k=6):
            return copy.deepcopy(rows[:top_k])
    hits, scores, used, translated, variants = search_hits_with_fallback(
        "Which matrix size is measured? 中心波长是多少？", Pool(), 4, None, allow_translate=False,
    )
    assert rows[7] in hits[:3]
    assert scores == [row["score"] for row in hits]
    assert len(rows) == len(hits)
    assert not translated and variants[0] == used


def test_irrelevant_or_unavailable_facet_must_not_promote_a_hit():
    rows = [_hit(i, "Calibration uncertainty was recorded.") for i in range(5)]
    rows.append(_hit(5, "Redshift and temperature were measured at 10 K."))
    rows[-1]["meta"]["evidence_ready"] = False
    assert diversify_evidence("How was calibration done? What was the temperature?", rows, top_k=3) == list(range(6))
    assert diversify_evidence("How was calibration done?\nQUERY SCOPE: Current paper.\nWhat was the temperature?",
                              rows, top_k=3) == list(range(6))


def test_assessment_matches_source_physical_page_and_joint_terms(tmp_path):
    plan = load_plan()
    assert sum(len(row["groups"]) for row in plan["cases"]) == 46
    assert len(plan["contrasts"]) == len(plan["sources"]) == 8
    papers = {s: {g["paper"] for c in plan["cases"] if c["split"] == s for g in c["groups"]}
              for s in ("development", "validation")}
    assert not papers["development"] & papers["validation"]
    group = {"paper": "a", "page": 3, "terms": ["scale factor", "5.5"]}
    assert covers(_hit(1, "Scale\nfactor is 5.5", page=3), group)
    assert not covers(_hit(1, "Scale factor", page=3), group)
    assert not covers(_hit(1, "Scale factor 5.5", source="b.md", page=3), group)
    assert not covers(_hit(1, "Scale factor 5.5", page=2), group)
    assert covers(_hit(1, "Scale factor is 5.5.", page=3), group)
    for number in ("15.5", "5.53", "45.55", "0.5.5"):
        assert not covers(_hit(1, f"Scale factor is {number}", page=3), group)
    assert not covers(_hit(1, "Scale factor: 40.25", page=3), {**group, "terms": ["factor", "40"]})
    changed = tmp_path / "paper.pdf"
    changed.write_bytes(b"incorrect edition")
    with pytest.raises(ValueError, match="edition"):
        _pages(changed, next(iter(plan["sources"].values())))


def test_multiple_facets_cannot_promote_an_ineligible_second_hit():
    parts = ["sensor latency", "lens aperture", "storage bandwidth"]
    question = " ".join(f"What was the {part}?" for part in parts)
    rows = [_hit(0, "Original top result."), _hit(1, "A sensor is mentioned.")]
    rows += [_hit(i + 2, "Detailed measurement of " + part) for i, part in enumerate(parts)]
    order = diversify_evidence(question, rows, top_k=4)
    assert order[:4] == [0, 2, 3, 4]
    assert sorted(order) == list(range(len(rows)))
    assert diversify_evidence(question, rows, top_k=3)[:3] == [0, 2, 3]
    rows[1]["meta"]["evidence_ready"] = False
    assert diversify_evidence(question, rows, top_k=4)[:4] == [0, 2, 3, 4]
    rows[1] = _hit(1, "Unrelated material.")
    assert diversify_evidence(question, rows, top_k=4)[:4] == [0, 2, 3, 4]


def test_optics_controls_have_separate_sources_and_only_validation_tasks():
    optics = load_plan(OPTICS_FIXTURE)
    assert len(optics["sources"]) == 6
    assert not set(load_plan()["sources"]).intersection(optics["sources"])
    assert len(optics["cases"]) == 15
    assert sum(len(row["groups"]) for row in optics["cases"]) == 39
    assert all(row["split"] == "validation" for row in optics["cases"])
    assert {row["paper"] for row in optics["contrasts"]} == set(optics["sources"])


def test_vision_transfer_collection_is_disjoint_and_includes_cross_paper_questions():
    vision = load_plan(VISION_FIXTURE)
    assert len(vision["sources"]) == 4
    assert set(vision["sources"]).isdisjoint(set(load_plan()["sources"]) | set(load_plan(OPTICS_FIXTURE)["sources"]))
    assert len(vision["cases"]) == 12
    assert sum(len(row["groups"]) for row in vision["cases"]) == 30
    assert sum(len({g["paper"] for g in c["groups"]}) > 1 for c in vision["cases"]) == 4
    assert all(row["split"] == "validation" for row in vision["cases"])
    assert {row["paper"] for row in vision["contrasts"]} == set(vision["sources"])


def test_offline_preview_prioritizes_an_answer_in_one_real_sentence():
    from kb.agent.local_passage import prepare_local_passages
    from kb.evidence_precision import cited_passage

    query = "What is the cutoff frequency? How was the filter manufactured?"
    intro = "The nominal cutoff frequency depends on the calibration conditions, as discussed in the next section."
    target = "The cutoff frequency was 850 kHz."
    text = intro + " " + target
    hit = _hit(0, text)
    selected, = prepare_local_passages([hit], query, [], [])
    assert cited_passage(selected) == target and target in text
    assert "local_evidence_excerpt" not in hit["meta"]
    hit["meta"]["citation_plan_evidence_quote"] = intro
    locked, = prepare_local_passages([hit], query, [], [])
    assert cited_passage(locked) == intro


def test_offline_probe_requires_the_answer_to_show_the_right_cited_source_and_value():
    from tools.research_qa.offline_turn_audit import visible_groups

    hits = [_hit(1, "A reference measurement of 23 kHz."), _hit(2, "The cutoff frequency was 850 kHz.", page=2)]
    groups = [{"paper": "a", "page": 2, "terms": ["cutoff", "850 kHz"]}]
    answer = "- **Paper A** (page 2) — The cutoff frequency was 850 kHz [2]."
    assert visible_groups(answer, hits, groups, covers) == (1, 1)
    assert visible_groups("- **850 kHz cutoff** (page 2) — The cutoff frequency [2].", hits, groups, covers) == (1, 0)
    for bad in ("[1]", "[3]", "[0]"):
        with pytest.raises(ValueError):
            visible_groups(answer.replace("[2]", bad), hits, groups, covers)
    with pytest.raises(ValueError):
        visible_groups(answer.replace("850", "580"), hits, groups, covers)


def test_offline_audit_handles_a_repeated_title_without_awarding_page_label_tokens():
    from tools.research_qa.offline_turn_audit import visible_groups

    text = "DataLite measured a response of -5.2 mV and a delay of .75 ms in 10$^{3}$ trials."
    hits = [_hit(1, text, "DataLite.md", 3)]
    groups = [{"paper": "DataLite", "page": 3, "terms": [word]} for word in ("response", "page", "第")]
    for label in ("(page 3) ", "（第 3 页）", "**Source** (Methods, page 3) — ", "**测试**（方法, 第 3 页）——"):
        answer = f"- {label}{text} [1]."
        assert visible_groups(answer, hits, groups, covers) == (1, 1)
        with pytest.raises(ValueError, match="page label"):
            visible_groups(answer.replace("3", "4", 1), hits, groups, covers)
        for wrong in (text.replace("-5.2", "5.2"), text.replace(".75", "75"), text.replace("$^{3}$", "")):
            with pytest.raises(ValueError, match="bound citation"):
                visible_groups(f"- {label}{wrong} [1].", hits, groups, covers)


def test_mixed_library_reuses_scored_questions_and_deduplicates_by_edition():
    from tools.research_qa.audit_default_local_turns import _fixture

    combined, folders = _fixture("mixed")
    singles = [_fixture(group) for group in ("reading", "optics", "vision")]
    assert all(not subfolders for _, subfolders in singles)
    assert combined["cases"] == [case for plan, _ in singles for case in plan["cases"]]
    assert len(combined["cases"]) == 43
    sources = combined["sources"]
    assert len(set(s["sha256"] for s in sources.values())) == len(sources) == 25
    assert sum(s["pages"] for s in sources.values()) == 395
    assert set(folders) == set(sources) and list(folders.values()).count("independent") == 7
    assert "adam" not in sources and folders["1412.6980"] == "reading"
    assert all(folders[g["paper"]] != "independent" for c in combined["cases"] for g in c["groups"])


def test_audit_distinguishes_candidate_quote_and_visible_group_positions():
    from tools.research_qa.audit_default_local_turns import _matched_groups

    hits = [_hit(1, "An exposure was 14 ms. The load was 45 mW.", "private/a.md"),
            _hit(2, "The period was 36 ms.", "b.md", 2)]
    hits[0]["meta"]["local_evidence_excerpt"] = "An exposure was 14 ms."
    groups = [
        {"paper": "a", "page": 1, "terms": ["exposure", "14 ms"]},
        {"paper": "a", "page": 1, "terms": ["load", "45 mW"]},
        {"paper": "b", "page": 2, "terms": ["period", "36 ms"]},
        {"paper": "b", "page": 3, "terms": ["period", "36 ms"]},
    ]
    assert _matched_groups("- The period was 36 ms [2].", hits, groups) == {
        "found": [1, 2, 3], "quoted": [1, 3], "shown": [3],
    }


def test_offline_audit_drops_proxy_settings_and_rejects_swallowed_requests(monkeypatch, tmp_path):
    import socket

    import requests

    from tools.research_qa.audit_default_local_turns import _environment, _local_network

    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:12345")
    monkeypatch.setenv("all_proxy", "http://localhost:12345")
    env = {k.lower(): v for k, v in _environment(tmp_path).items()}
    assert "https_proxy" not in env and "all_proxy" not in env and env["no_proxy"] == "*"
    # The outer sentinels never touch the system network even on regression.
    called = []
    monkeypatch.setattr(requests.Session, "send", lambda *_a, **_kw: called.append("HTTP"))
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_kw: called.append("DNS"))
    with pytest.raises(RuntimeError, match="offline audit"):
        with _local_network():
            with pytest.raises(AssertionError, match="Unexpected network"):
                requests.Session().send(requests.Request("GET", "https://example.invalid/").prepare())
            with pytest.raises(AssertionError, match="Unexpected network"):
                socket.getaddrinfo("example.invalid", 443)
    assert not called
