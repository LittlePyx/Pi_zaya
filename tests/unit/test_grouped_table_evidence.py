from __future__ import annotations

from copy import deepcopy

import pytest

from kb.chunking import chunk_markdown
from kb.evidence_tables import verified_table_row
from kb.grouped_table_evidence import bind_grouped_row, grouped_request

CAPTION = "Table 4. Measured detector performance."
HEADER = "| Chip | 2 hours / t | 2 hours / n | 8 hours / t | 8 hours / n |"
RULE = "| --- | ---: | ---: | ---: | ---: |"
QUERY = "What are the sample size and test statistic for A17 at 8 hours in Table 4?"


def _row(i):
    return f"| A{i} | {i}.1 | {i + 90} | {i}.8 | {i + 100} |"


def _paper(below=False):
    grid = "\n".join([HEADER, RULE, *(_row(i) for i in range(1, 30))])
    table = [grid, CAPTION] if below else [CAPTION, grid]
    return "\n\n".join(["<!-- kb_page: 6 -->", "## Results", *table])


def _chunks(text=None, source="Calibration.md"):
    rows = chunk_markdown(text or _paper(), source, chunk_size=320, overlap=0)
    return [{**r, "id": f"{source}-{i}"} for i, r in enumerate(rows)]


def _target(chunks):
    return next(h for h in chunks if h["meta"].get("table_row_label") == "A17")


@pytest.mark.parametrize("below", [True, False])
@pytest.mark.parametrize("query", [QUERY, "表4中 A17 在8小时的统计量是多少？", "Table 4 中 A17 在 8 hours 对应的样本量？",
                                  "示例的 Table 4 中，A17 在 8 hours 时的统计量和样本量是多少？"])
def test_split_table_with_adjacent_caption_returns_one_whole_source_row(below, query):
    chunks = _chunks(_paper(below))
    original = deepcopy(chunks)
    target = _target(chunks)
    bound, = bind_grouped_row(query, [chunks[0], target], chunks)
    assert chunks == original and bound["id"] == target["id"]
    assert CAPTION not in bound["text"]
    assert bound["text"] in [c["text"] for c in chunks if not c["meta"].get("structured_kind")]
    assert bound["meta"]["local_grouped_column"] == "8 hours"
    assert bound["meta"]["citation_plan_evidence_quote"] == _row(17)
    row = verified_table_row(bound, _row(17))
    assert row.index == 17 and row.header == HEADER and row.caption == CAPTION
    assert row.display()["values"] == ["A17", "17.1", "107", "17.8", "117"]


@pytest.mark.parametrize("query", [
    QUERY.replace("8 hours", "18 hours"), QUERY.replace("8 hours", "0.8 hours"),
    QUERY.replace("8 hours", "2 hours and 8 hours"), QUERY.replace("8 hours", "8 hours and 6 hours"),
    QUERY.replace("A17", "A17 and A19"), QUERY.replace("8 hours", "other times"),
    QUERY.replace("A17", "A170"), QUERY.replace("A17", "A17.5"), QUERY.replace("A17", "A17-b"),
    QUERY.replace("A17", "chip-A17"), QUERY.replace("A17", "XA17"),
])
def test_no_fuzzy_numeric_prefixes_or_unverified_groups(query):
    chunks = _chunks()
    assert bind_grouped_row(query, [_target(chunks)], chunks) == []


@pytest.mark.parametrize("query", [
    "Summarize the paper.", "Compare A17 and A19 at 8 hours in Table 4.",
    "表4中 A17 在8小时的统计量？正文如何解释？", QUERY + " What is the method?",
    QUERY.replace("Table 4", "Table 4 and Table 3"), QUERY.replace("Table 4", "Table 4.3"),
    "What is discussed in Table 4?",
])
def test_regular_requests_do_not_change(query):
    chunks = _chunks()
    assert bind_grouped_row(query, chunks, chunks) is None


def test_scope_and_retrieval_window_must_each_support_a_unique_candidate():
    chunks = _chunks()
    target = _target(chunks)
    other = _chunks(source="Supplement/Calibration.md")
    assert not bind_grouped_row(QUERY, [], chunks)
    assert not bind_grouped_row(QUERY, [chunks[0]] * 160 + [target], chunks)
    assert bind_grouped_row(QUERY, [target], chunks + other) == []
    assert bind_grouped_row(QUERY, [target], [target, *other]) == []
    assert bind_grouped_row(QUERY, [target], [target, *[h for h in other if not h["meta"].get("structured_kind")]]) == []
    assert bind_grouped_row(QUERY, [target], [target]) == []
    assert bind_grouped_row(QUERY + "\nQUERY SCOPE: Table 8 A19 at 2 hours", [target], chunks)
    assert not grouped_request("No request.\nQUERY SCOPE: " + QUERY)


@pytest.mark.parametrize("mutation", ["index", "page", "header", "hidden", "digest", "block", "caption", "name", "number"])
def test_old_or_changed_index_is_never_a_verified_hit(mutation):
    chunks = _chunks()
    target = _target(chunks)
    meta = target["meta"]
    assert meta.get("table_group_digest")
    meta.update({
        "index": {"table_row_index": 18}, "page": {"page_start": 7, "page_end": 7},
        "header": {"table_headers": ["Chip", "2 hours / t", "2 hours / n", "8 hours / p", "8 hours / n"]},
        "hidden": {"evidence_ready": False}, "digest": {"table_group_digest": ""},
        "block": {"table_block_id": "other"}, "caption": {"table_caption": "Table 4. Other caption."},
        "name": {"table_row_label": "A15"}, "number": {"table_number": 5},
    }[mutation])
    assert not bind_grouped_row(QUERY, [target], chunks)


@pytest.mark.parametrize(("before", "after"), [
    (RULE, "| x | --- | --- | --- | --- |"), ("8 hours / n", "8 hours / t"),
    (_row(17), _row(19)), (_row(17), _row(17) + "\n" + _row(17)),
    (_row(17), "| A17 | 17.1 | 107 | 117 | 17.8 |"),
    (_row(16) + "\n" + _row(17), _row(17) + "\n" + _row(16)),
])
def test_source_edits_rejected_on_lookup_and_saved_message_replay(before, after):
    chunks = _chunks()
    target = _target(chunks)
    hit, = bind_grouped_row(QUERY, [target], chunks)
    assert before in hit["text"]
    assert not verified_table_row(hit, _row(18))
    for record in [*chunks, hit]:
        record["text"] = record["text"].replace(before, after)
    assert not verified_table_row(hit, _row(17))
    assert bind_grouped_row(QUERY, [target], chunks) == []


@pytest.mark.parametrize("source", [
    _paper() + "\n\n<!-- kb_page: 6 -->", _paper() + "\n\nNote: Additional data.",
    _paper().replace("8 hours / n", "8 hours / x"), _paper().replace("2 hours / n", "2 hours / t"),
    _paper().replace(_row(17), "| A17 | 17.1 | 107 | 17.8 117 | |"),
    _paper().replace("## Results", "~~~md") + "\n~~~",
    _paper().replace(CAPTION, "Table 4 shows the detector results."),
    _paper().replace(RULE, "| --- | --- | --- |"),
])
def test_unverified_source_cannot_get_a_row_digest(source):
    assert not any(h["meta"].get("table_group_digest") for h in _chunks(source)
                   if h["meta"].get("table_row_label") == "A17")


def test_row_replay_checks_the_bound_question_and_strips_stale_cards():
    from api.local_evidence_render import build_local_evidence_system_a_plan, render_local_excerpts
    from kb.agent.tools import _fallback_grounded_answer

    chunks = _chunks()
    rows = bind_grouped_row(QUERY, [_target(chunks)], chunks)
    for question, valid in [(QUERY, True), (QUERY.replace("A17", "A18"), False),
                            (QUERY.replace("8 hours", "18 hours"), False), (QUERY.replace("8 hours", "2 hours"), False)]:
        hits, plan, paths = build_local_evidence_system_a_plan(rows)
        rec = {"id": 7, "role": "assistant", "content": _fallback_grounded_answer(QUERY, rows), "meta": {
            "local_evidence_only": True, "refs_user_msg_id": 6, "local_evidence_tables": ["old"],
            "canonical_hit_paths": paths, "answer_quality": {"minimum_ok": True, "has_hits": True, "citation_plan": plan},
        }}
        render_local_excerpts(rec, {"hits": hits, "prompt": question}, 7, 6, "en",
                              {"id": 6, "role": "user", "content": question})
        tables = rec["meta"].get("local_evidence_tables")
        assert bool(tables) == valid
        if valid:
            assert tables[0]["column_group"] == "8 hours"
            assert tables[0]["values"] == ["A17", "17.1", "107", "17.8", "117"]
            assert _row(17) in rec["content"] and _row(16) not in rec["content"]


@pytest.mark.parametrize("mode", ["direct", "prior_schema", "model", "alias", "exact", "multiple"])
def test_product_uses_one_existing_window_and_never_changes_other_lookup_modes(monkeypatch, tmp_path, mode):
    from types import SimpleNamespace
    from kb.agent import tools

    chunks = _chunks()
    target = _target(chunks)
    paths = None
    if mode == "prior_schema":
        target["meta"].pop("table_group_digest")
    if mode == "multiple":
        paths = ["Calibration.md", "Secondary.md"]
        chunks.extend(_chunks(source=paths[1]))
        monkeypatch.setattr(tools, "_balanced_scoped_hits", lambda groups, hits, **kw: hits)
    before = deepcopy(chunks)
    calls = []

    def search(query, retriever, limit, settings, **opts):
        calls.append((query, limit))
        return [target], [1.0], query, False, []

    monkeypatch.setattr(tools, "local_term_expansion", lambda *args: (["sample"] if mode == "alias" else [], mode == "exact"))
    monkeypatch.setattr(tools, "load_all_chunks", lambda directory: chunks)
    monkeypatch.setattr(tools, "search_hits_with_fallback", search)
    settings = SimpleNamespace(text_api_key="test" if mode == "model" else None)
    result = tools._retrieve_evidence_impl(QUERY, db_dir=tmp_path, settings=settings, source_paths=paths)
    assert calls == [(QUERY, 6)] and chunks == before
    if mode == "direct":
        assert result["hits"][0]["meta"]["citation_plan_evidence_quote"] == _row(17)
    elif mode == "prior_schema":
        assert result["grouped_row_unavailable"] and result["hits"] == result["scores"] == []
        answer = tools._fallback_grounded_answer(QUERY, [], agent_notes={"evidence_gate": {
            "reasons": ["unverified_table_row"]}})
        assert "Reindex" in answer and _row(17) not in answer
    else:
        assert result["hits"] == [target] and not result.get("grouped_row_unavailable")
