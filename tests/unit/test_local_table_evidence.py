from __future__ import annotations

from copy import deepcopy

import pytest

from api.local_evidence_render import build_local_evidence_system_a_plan, render_local_excerpts
from kb.agent.local_passage import prepare_local_passages
from kb.agent.table_passages import bind_table_passages
from kb.agent.tools import _fallback_grounded_answer
from kb.chunking import chunk_markdown
from kb.evidence_tables import joint_table_request
from kb.multi_evidence_retrieval import search_hits_with_fallback
from kb.retriever import BM25Retriever

QUESTION = "What latency does Table 2 report for Delta? What does the text say?"
PROSE = "As shown in Table 2, Delta has lower latency at the same power level."
PAPER = """<!-- kb_page: 3 -->

# Results

The authors measured the latency under various operating conditions.

Table 2: Detector measurements.

| Sensor | Latency (ms) | Frequency (Hz) |
|:---|---:|---:|
| Delta | 3.1 | 120 |
| Gamma | 7.3 | 65 |

Note: All times include preprocessing.

""" + PROSE


def _rows(md=PAPER, q=QUESTION):
    chunks = chunk_markdown(md, "Detector.md")
    for i, c in enumerate(chunks):
        c["id"] = f"Detector:{i}"
    original = deepcopy(chunks)
    hits = search_hits_with_fallback(q, BM25Retriever(chunks), 6, None, allow_translate=False, allow_expand=False)[0]
    bound = bind_table_passages(q, hits)
    assert chunks == original
    assert {r["id"] for r in bound} <= {r["id"] for r in chunks}
    return prepare_local_passages(bound[:6], q, [], [])


def _reopen(rows, q=QUESTION, *, corrupt=None):
    hits, plan, paths = build_local_evidence_system_a_plan(rows)
    refs = {"hits": hits, "prompt": q}
    record = {"role": "assistant", "id": 7, "content": _fallback_grounded_answer(q, rows), "meta": {
        "local_evidence_only": True, "refs_user_msg_id": 6, "local_evidence_tables": ["untrusted"],
        "canonical_hit_paths": paths, "answer_quality": {"minimum_ok": True, "has_hits": True, "citation_plan": plan},
    }}
    if corrupt:
        corrupt(record, hits)
    render_local_excerpts(record, refs, 7, 6, "en", {"id": 6, "role": "user", "content": q})
    return record["meta"], record["content"]


@pytest.mark.parametrize("question", [QUESTION, "请核对表 2 中 Delta 的延迟和正文说明。"])
def test_table_and_text_are_independent_original_occurrences(question):
    rows = _rows(q=question)
    meta, answer = _reopen(rows, question)
    assert len(rows) == 2
    assert "| Delta | 3.1 | 120 |" in answer and "7.3" not in answer and "Latency =" not in answer
    first, second = meta["paper_guide_contracts"]["render_packet"]["cite_details"]
    assert first["reader_evidence_quote"] == "| Delta | 3.1 | 120 |"
    assert second["reader_evidence_quote"] == PROSE
    assert first["num"] == second["num"] and first["anchor"] != second["anchor"]
    table, = meta["local_evidence_tables"]
    assert table == {
        "anchor": first["anchor"], "prose_anchor": second["anchor"], "caption": "Table 2: Detector measurements.",
        "headers": ["Sensor", "Latency (ms)", "Frequency (Hz)"], "values": ["Delta", "3.1", "120"],
        "check_columns": False, "note": "Note: All times include preprocessing.",
    }


@pytest.mark.parametrize("change", ["source", "page", "caption", "hidden", "number", "note", "multiple"])
def test_same_number_does_not_authorize_cross_document_or_unverified_prose(change):
    passage = {
        "caption": "Table 2: A reference to the measurements.",
        "note": "Note: For all measurements in Table 2 the same power is used.",
        "number": PROSE.replace("Table 2", "Table 20"),
        "multiple": PROSE.replace("Table 2", "Table 2 and 4"),
    }.get(change, PROSE)
    chunks = chunk_markdown(PAPER.replace(PROSE, ""), "Detector.md")
    row = {"text": passage, "meta": {"source_path": "Detector.md", "page_start": 3, "page_end": 3}}
    if change == "source":
        row["meta"]["source_path"] = "supplement/Detector.md"
    if change == "page":
        row["meta"].update(page_start=4, page_end=4)
    if change == "hidden":
        row["meta"]["evidence_ready"] = False
    bound = bind_table_passages(QUESTION, [*chunks, row])
    assert not any(h["meta"].get("local_table_prose") for h in bound)
    meta, _ = _reopen(bound)
    assert not meta["local_evidence_tables"][0]["prose_anchor"]


def test_converter_emphasis_on_label_matches_only_the_same_caption_and_cells():
    rows = _rows(PAPER.replace("Table 2:", "**Table 2.**"))
    meta, _ = _reopen(rows)
    table, = meta["local_evidence_tables"]
    assert table["caption"] == "Table 2. Detector measurements."
    assert table["values"] == ["Delta", "3.1", "120"] and table["prose_anchor"]

    def alter(_record, hits):
        hits[0]["text"] = hits[0]["text"].replace("measurements.", "measurements in seconds.")
    assert "local_evidence_tables" not in _reopen(rows, corrupt=alter)[0]


def test_replay_rejects_altered_headers_notes_numbers_and_hidden_bullets():
    rows = _rows()
    for old, new in [("Latency (ms)", "Latency (s)"), ("include", "exclude"), ("3.1", "5.2")]:
        def corrupt(record, hits):
            hits[0]["text"] = hits[0]["text"].replace(old, new)
        meta, _ = _reopen(deepcopy(rows), corrupt=corrupt)
        assert "local_evidence_tables" not in meta

    def corrupt_text(record, hits):
        record["content"] = record["content"].replace("lower latency", "higher latency")

    meta, _ = _reopen(rows, corrupt=corrupt_text)
    assert not meta["local_evidence_tables"][0]["prose_anchor"]


def test_ambiguous_or_missing_raw_cells_never_turn_metric_summaries_into_rows():
    chunks = chunk_markdown(PAPER, "Detector.md")
    structured = [c for c in chunks if c["meta"].get("structured_kind")]
    assert not bind_table_passages(QUESTION, structured)
    for text in [PAPER.replace("| 3.1 |", "|"), PAPER.replace("3.1", "3<br>1"), PAPER.replace("Table 2:", "Table S2:")]:
        raw = {"text": text, "meta": {"source_path": "Detector.md", "page_start": 3, "page_end": 3}}
        assert bind_table_passages(QUESTION, [*structured, raw]) == [raw]
    assert not joint_table_request("What is in Table 2 and Table 3 according to the text?")
    assert bind_table_passages("Compare the values in Table 2.", chunks) is chunks
    near = chunk_markdown(PAPER.replace("Delta", "XR-750"), "Detector.md")
    for query in [QUESTION.replace("Delta", "XR-75"), QUESTION.replace("Table 2", "Table S2")]:
        assert not any(r["meta"].get("local_table_row") for r in bind_table_passages(query, near))


def test_merged_column_warning_keeps_the_entire_literal_cell():
    rows = _rows(PAPER.replace("3.1", "3.1 4.2"))
    meta, _ = _reopen(rows)
    table, = meta["local_evidence_tables"]
    assert table["check_columns"] and table["values"][1] == "3.1 4.2"


def test_qualifying_field_disambiguates_two_measurements_for_the_same_row_name():
    paper = PAPER.replace("Sensor | Latency", "Sensor | Training | Latency").replace(
        "|:---|", "|:---|:---|").replace("| Delta |", "| Delta | supervised |").replace("| Gamma |", "| Delta | unsupervised |")
    q = QUESTION.replace("Delta?", "Delta with unsupervised training?")
    meta, answer = _reopen(_rows(paper, q), q)
    table, = meta["local_evidence_tables"]
    assert table["values"] == ["Delta", "unsupervised", "7.3", "65"]
    assert "3.1" not in answer


def test_a_prose_mention_on_a_previous_page_cannot_steal_the_authored_table_caption():
    before = "<!-- kb_page: 1 -->\n\nTable 1 summarizes an older comparison.\n\n"
    before += "\n\n".join(f"Prior observation {n}." for n in range(4)) + "\n\n"
    rows = chunk_markdown(before + PAPER, "Detector.md")
    item = next(r["meta"] for r in rows if r["meta"].get("structured_kind") == "table_row")
    assert item["table_caption"] == "Table 2: Detector measurements." and item["table_number"] == 2


_PAIR_QUERY = "Which response times does Table 2 list for indoor and outdoor? What does the text say?"
_PAIR_NAME = "Response time (indoor t ${}_{1}$/outdoor t ${}_{2}$)"
_PAIR_VALUE = "3 × $10^{-4}$/2.5 × $10^{-6}$"
_PAIR_GRID = """<!-- kb_page: 3 -->

## Timing

The two settings are described in Table 2.

Table 2: Timing results.

| Parameter | Value |
| --- | --- |
| Gain | 18 |
| %s | %s |
| Delay | 45 |
""" % (_PAIR_NAME, _PAIR_VALUE)


def test_all_named_conditions_open_one_literal_row_in_original_order():
    for query in (_PAIR_QUERY, _PAIR_QUERY.replace("indoor and outdoor", "outdoor and indoor")):
        rows = _rows(_PAIR_GRID, query)
        meta, answer = _reopen(rows, query)
        table, = meta["local_evidence_tables"]
        assert table["values"] == [_PAIR_NAME, _PAIR_VALUE] and table["prose_anchor"]
        assert f"| {_PAIR_NAME} | {_PAIR_VALUE} |" in answer


@pytest.mark.parametrize(("edited", "q"), [
    (_PAIR_GRID, _PAIR_QUERY.replace(" and outdoor", "")),
    (_PAIR_GRID, _PAIR_QUERY.replace("response times", "recovery time")),
    (_PAIR_GRID, _PAIR_QUERY.replace("indoor", "non-indoor")),
    (_PAIR_GRID.replace("outdoor", "indoor"), _PAIR_QUERY),
    (_PAIR_GRID.replace("t ${}_{1}$", "t ${}_{2}$"), _PAIR_QUERY),
    (_PAIR_GRID.replace("t ${}_{2}$", "b ${}_{2}$"), _PAIR_QUERY),
    (_PAIR_GRID.replace(_PAIR_VALUE, "1/2/3"), _PAIR_QUERY),
    (_PAIR_GRID.replace(_PAIR_VALUE, "1/unknown"), _PAIR_QUERY),
    (_PAIR_GRID.replace("| Delay | 45 |", "| Response time (indoor/outdoor) | 5/6 |"), _PAIR_QUERY),
])
def test_missing_or_ambiguous_qualifiers_cannot_assign_a_list_of_values(edited, q):
    chunks = chunk_markdown(edited, "trial.md")
    assert not any(h["meta"].get("local_table_row") for h in bind_table_passages(q, chunks))


_TWO_ROWS = "In Table 2 what delay is reported for Gamma and Delta? What are the respective rates per trial?"
_BY_TRIAL = PAPER.replace("| Sensor | Latency (ms) | Frequency (Hz) |", "| Metric | Gamma | Delta |").replace(
    "| Delta | 3.1", "| Delay | 3.1").replace("| Gamma | 7.3", "| Rate(Hz)/trial | 7.3")


def test_two_metric_questions_keep_literal_units_headers_and_separate_reader_targets():
    rows = _rows(_BY_TRIAL, _TWO_ROWS)
    meta, answer = _reopen(rows, _TWO_ROWS)
    assert "| Metric | Gamma | Delta |" in answer
    assert "| Delay | 3.1 | 120 |" in answer and "| Rate(Hz)/trial | 7.3 | 65 |" in answer
    assert ":---" not in answer
    a, b = meta["local_evidence_tables"]
    assert a["headers"] == b["headers"] == ["Metric", "Gamma", "Delta"]
    assert a["values"] == ["Delay", "3.1", "120"]
    assert b["values"] == ["Rate(Hz)/trial", "7.3", "65"]
    assert not a["prose_anchor"] and not b["prose_anchor"] and a["anchor"] != b["anchor"]
    cards = meta["paper_guide_contracts"]["render_packet"]["cite_details"]
    assert all(c["reader_evidence_quote"] in _BY_TRIAL for c in cards[:2])
    assert cards[0]["reader_evidence_quote"].count("\n") == 2
    assert cards[1]["reader_evidence_quote"] == "| Rate(Hz)/trial | 7.3 | 65 |"

    def alter(record, hits):
        hits[0]["text"] = hits[0]["text"].replace("| Gamma | Delta |", "| Delta | Gamma |")
    changed, _ = _reopen(deepcopy(rows), _TWO_ROWS, corrupt=alter)
    assert [t["values"][0] for t in changed["local_evidence_tables"]] == ["Rate(Hz)/trial"]


def test_two_named_rows_can_share_a_question_with_a_follow_up():
    query = "In Table 2, compare Gamma and Delta for latency. What about their frequencies?"
    meta, answer = _reopen(_rows(PAPER, query), query)
    assert [t["values"][0] for t in meta["local_evidence_tables"]] == ["Delta", "Gamma"]
    assert "| Delta | 3.1 | 120 |" in answer and "| Gamma | 7.3 | 65 |" in answer


@pytest.mark.parametrize("change", ["page", "hidden", "header", "units", "index", "ambiguous", "block"])
def test_metric_pair_requires_one_block_on_the_same_page_with_matching_metadata(change):
    hits = chunk_markdown(_BY_TRIAL, "Detector.md")
    rows = [h for h in hits if h["meta"].get("structured_kind") == "table_row"]
    ordinary = [h for h in hits if not h["meta"].get("structured_kind")]
    meta = rows[1]["meta"]
    if change == "page":
        meta.update(page_start=35, page_end=35)
    elif change == "hidden":
        meta["evidence_ready"] = False
    elif change == "header":
        meta["table_headers"] = ["Metric", "Delta", "Gamma"]
    elif change == "units":
        meta["table_row_label"] = "Rate(seconds)/trial"
    elif change == "index":
        meta["table_row_index"] = 1
    elif change == "ambiguous":
        rows.append(deepcopy(rows[0]))
    else:
        meta["table_block_id"] = "other"
    assert bind_table_passages(_TWO_ROWS, [*rows, *ordinary]) == ordinary


_IMPLICIT = "Which sensors were evaluated? What was the latency and sampling frequency of Delta?"


def test_implicit_compound_table_values_reopen_from_the_printed_row_only():
    chunks = chunk_markdown(PAPER, "Detector.md")
    original = deepcopy(chunks)
    bound = bind_table_passages(_IMPLICIT, chunks)
    assert chunks == original
    rows = [h for h in bound if h["meta"].get("local_table_row")]
    assert len(rows) == 2 and not any(h["meta"].get("structured_kind") == "table_metric" for h in bound)
    assert rows[0]["meta"]["citation_plan_evidence_quote"] == "| Delta | 3.1 | 120 |"
    assert rows[0]["meta"]["citation_plan_evidence_quote"] in rows[0]["text"]
    meta, text = _reopen(rows, _IMPLICIT)
    assert "Latency (ms) = " not in text
    table = meta["local_evidence_tables"][0]
    assert table["values"] == ["Delta", "3.1", "120"] and not table["prose_anchor"]
    assert table["headers"] == ["Sensor", "Latency (ms)", "Frequency (Hz)"]

    def changed(_record, hits):
        hits[0]["text"] = hits[0]["text"].replace("Latency (ms)", "Latency (s)")
    tampered, _ = _reopen(rows, _IMPLICIT, corrupt=changed)
    assert not any(t["values"][0] == "Delta" for t in tampered.get("local_evidence_tables", []))


@pytest.mark.parametrize("reason", ["page", "paper", "heading", "candidate", "conflict", "multiple", "missing"])
def test_implicit_row_cannot_borrow_a_value_from_another_table_or_paper(reason):
    chunks = chunk_markdown(PAPER, "Detector.md")
    ordinary = [h for h in chunks if not h["meta"].get("structured_kind")]
    lookup = [h for h in chunks if h["meta"].get("structured_kind")]
    if reason == "page":
        for hit in ordinary:
            hit["meta"].update(page_start=4, page_end=4)
    elif reason == "paper":
        for hit in ordinary:
            hit["meta"]["source_path"] = "Elsewhere.md"
    elif reason == "heading":
        for hit in ordinary:
            hit["text"] = hit["text"].replace("Latency (ms)", "Latency (s)")
    elif reason == "candidate":
        for hit in lookup:
            hit["meta"]["evidence_ready"] = False
    elif reason == "conflict":
        second = deepcopy(next(h for h in lookup if h["meta"].get("structured_kind") == "table_row"))
        second["meta"]["table_block_id"] += "-another"
        lookup.append(second)
    elif reason == "multiple":
        for hit in ordinary.copy():
            ordinary.append({**hit, "text": hit["text"].replace("3.1", "5.9").replace("7.3", "8.5")})
    else:
        ordinary = []
    assert bind_table_passages(_IMPLICIT, [*lookup, *ordinary]) == ordinary


def test_single_question_and_multiple_named_tables_keep_their_existing_lookup_mode():
    chunks = chunk_markdown(PAPER, "Detector.md")
    for q in ("What was Delta's latency?", "What is in Table 1? What is in Table 2?"):
        assert bind_table_passages(q, chunks) is chunks


@pytest.mark.parametrize("other", ["U-Net", "X-Net", "Wing-Net-S", "Wing-Net-V2"])
def test_names_with_a_short_component_do_not_match_a_different_model_in_another_paper(other):
    query = "In Table 2, compare Gamma and Wing-Net for latency. What about their frequencies?"
    source = PAPER.replace("Delta", "Wing-Net")
    correct = chunk_markdown(source, "Detector.md")
    competing = chunk_markdown(PAPER.replace("Delta", other), "Other.md")
    for hits in (competing + correct, correct + competing):
        rows = [h for h in bind_table_passages(query, hits) if h["meta"].get("local_table_row")]
        assert [r["meta"]["table_row_label"] for r in rows] == ["Wing-Net", "Gamma"]
        assert all(r["meta"]["source_path"] == "Detector.md" for r in rows)
    assert not any(h["meta"].get("local_table_row") for h in bind_table_passages(query, competing))
    twin = chunk_markdown(source, "Another.md")
    assert not any(h["meta"].get("local_table_row") for h in bind_table_passages(query, correct + twin))


def test_two_part_lookup_requires_the_exact_hyphenated_model_in_its_own_question():
    query = "What latency does Table 2 report for R-Lens? What is the frequency of Gamma?"
    hits = chunk_markdown(PAPER.replace("Delta", "R-Lens"), "Detector.md")
    bound = bind_table_passages(query, hits)
    assert [h["meta"]["table_row_label"] for h in bound if h["meta"].get("local_table_row")] == ["R-Lens", "Gamma"]
    for other in ["S-Lens", "R-Lens-Z", "Red Lens", "X-R-Lens"]:
        assert not any(h["meta"].get("local_table_row")
                       for h in bind_table_passages(query.replace("R-Lens", other), hits))


@pytest.mark.parametrize("damage", ["", "paper", "page", "header", "another", "ambiguous", "followup", "different", "basket", "earlier"])
def test_comparison_context_uses_the_same_table_subject_and_metric_as_the_two_original_rows(damage):
    from kb.agent.table_passages import prioritize_table_pairs

    head = "**Table 2.** Latency measured on night shifts at the Reactor station."
    detail = "Table 2 reports the latency at different sampling frequencies."
    prompt = "In Table 2 at Reactor, compare Gamma and Delta for latency. What are their frequencies?"
    if damage == "followup":
        prompt = "In Table 2 at Reactor, compare Gamma and Delta for latency. What is the temperature at Hanford?"
    if damage == "different":
        prompt = prompt.replace("frequencies", "manufacturing costs")
    if damage == "earlier":
        prompt = "How did rainfall change? " + prompt
    rows = chunk_markdown(PAPER.replace("Table 2: Detector measurements.", head).replace(PROSE, ""), "Detector.md")

    def block(name, page, text):
        return {"text": text, "meta": {"source_path": name, "page_start": page, "page_end": page}}

    unrelated = block("Other.md", 3, "Delta and Gamma were used to examine the mean latency.")
    distractor = block("Detector.md", 7, "Table 4 reports the error and throughput of Gamma.")
    match = block("Other.md" if damage == "paper" else "Detector.md", 7 if damage == "page" else 3,
                  detail.replace("latency", "error").replace("frequencies", "densities") if damage == "header"
                  else detail.replace("Table 2", "Table 3") if damage == "another" else detail)
    hits = [distractor, unrelated, match, *rows]
    if damage == "ambiguous":
        hits.append(block("Detector.md", 3, "Table 2 reports the latency under a different condition."))
    original = deepcopy(hits)
    ranked = bind_table_passages(prompt, hits, comparison_context=damage != "basket")
    assert hits == original
    assert all(h["meta"].get("local_table_row") for h in ranked[:2])
    if damage:
        assert not any(h["meta"].get("local_table_prose") for h in ranked)
        return
    chosen = [(ranked.index(h) + 1, h) for h in (distractor, unrelated, *ranked[:2])]
    shown = prioritize_table_pairs(prompt, ranked, chosen)
    assert len(shown) == len({i for i, _ in shown}) == 4
    assert [h["meta"].get("citation_plan_evidence_quote") for _, h in shown[2:]] == [detail, head]
    assert all(h["meta"]["source_path"] == "Detector.md" and h["meta"]["page_start"] == 3 for _, h in shown)
    assert all(h["meta"]["citation_plan_evidence_quote"] in h["text"] for _, h in shown)
