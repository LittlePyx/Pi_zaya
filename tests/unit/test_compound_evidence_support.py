"""Compound answers must keep experimental conditions, source identity, and citation limits."""
from __future__ import annotations

import re
from copy import deepcopy

import pytest

from api.local_evidence_render import build_local_evidence_system_a_plan, render_local_excerpts
from kb.agent import runner
from kb.agent.companion_passages import companion_passages, visible_companions
from kb.agent.excerpt_context import prose_ranges
from kb.agent.local_passage import bilingual_overlap, prepare_local_passages
from kb.agent.tools import _fallback_grounded_answer
from kb.evidence_coverage import _paired_limits, bibliography_fragment, excerpt_cues
from kb.evidence_fields import detail_bonus, period_phases, without_references
from kb.evidence_method_balance import balance_methods
from kb.evidence_methods import method_requests
from kb.evidence_precision import cited_passage
from kb.evidence_priorities import reorder
from kb.evidence_questions import _MEASURE_TYPES, question_parts

_PERIOD_Q = "光谱实验的训练集覆盖哪些年份？验证集与测试集的时间划分是什么？"
_PERIODS = (
    "Our training dataset contains scans from the years 1994 to 2001. "
    "The validation dataset includes scans from 2002 through 2006. "
    "The testing dataset covers the years 2007 and 2008."
)


def _hit(key: int, text: str, *, path="ocean.md", **extra):
    return {"text": text, "id": str(key), "score": 12 - key, "meta": {
        "chunk_id": f"key-{key}", "source_path": path, "page_start": 3, "page_end": 3, **extra,
    }}


def test_periods_and_citations_do_not_exchange_roles():
    text = "We used a training set from 2002 to 2006 (Yin, 2012), as shown in Figure 5."
    cleaned = without_references(re.compile(r"\b(?:19|20)\d{2}\b|Figure \d+"), text, " ")
    assert "2002 to 2006" in cleaned and "2012" not in cleaned and "Figure" not in cleaned
    assert period_phases(text) == {"training"}
    assert not period_phases("Training was described by Lee (2004) and Reed [2005–2006].")
    assert not period_phases("We calibrated from 2003 to 2008. We then developed our test dataset.")
    assert period_phases("We calculated new validation scores for the 1996–2001 data.") == {"validation"}
    assert period_phases("训练集覆盖2019年至2021年。") == {"training"}


def test_local_period_series_keeps_all_three_splits_and_same_page():
    lead = "A training set is discussed in Table 2 with additional test data (Smith, 2014). "
    rows = [_hit(1, lead + _PERIODS)]
    original = deepcopy(rows)
    passage, = prepare_local_passages(rows, _PERIOD_Q, [], [])
    assert cited_passage(passage) == _PERIODS and not passage["meta"].get("local_excerpt_gaps")
    assert rows == original
    for hit in (_hit(1, _PERIODS, page_end=4), _hit(1, _PERIODS.replace(" The validation", "\n\n## Other\nThe validation"))):
        result, = prepare_local_passages([hit], _PERIOD_Q, [], [])
        assert not ("1994" in cited_passage(result) and "2008" in cited_passage(result))


def test_a_scientific_exponent_can_be_followed_by_a_pdf_footnote_marker():
    text = "We set the tolerance above 4e-6.2 This bound was tested in a pilot study."
    assert [text[a:b] for a, b in prose_ranges(text)] == [
        "We set the tolerance above 4e-6.", "2 This bound was tested in a pilot study.",
    ]
    decimal = "Section 1.2 This threshold was 4.2 for all runs."
    assert list(prose_ranges(decimal)) == [(0, len(decimal))]


_PRIMARY = "The sampling fraction of oxygen sensors in our field study was 63% at low tide."
_SECONDARY = "Assuming fixed salinity, the pressure constant was 108.6 ± 0.2 Pa."
_QUERY = "Which sampling fraction of oxygen sensors was used? What pressure constant and uncertainty were reported?"


def _passages():
    body = _PRIMARY + " Only the corrected station used a different reference value. " + _SECONDARY
    texts = [body, "Coastal oxygen observations are described in Section 2.",
             "The station was built ten years before the pilot measurements.",
             "Introduction to pressure and temperature measurements.",
             "The oxygen experiment was repeated.", "Weather during the study was mild."]
    return [_hit(i, s, local_evidence_excerpt=s if i else _PRIMARY) for i, s in enumerate(texts)]


def test_independent_slot_respects_the_same_exact_chunk_and_reopens_both_bullets():
    hits = _passages()
    initial = deepcopy(hits)
    packed = companion_passages(_QUERY, hits)
    assert hits == initial and len(packed) == len(hits)
    companions = [h for h in packed if h["meta"].get("local_companion_of")]
    second, = companions
    assert second["id"] == hits[0]["id"] and second["meta"]["chunk_id"] == hits[0]["meta"]["chunk_id"]
    assert second["meta"]["source_path"] == hits[0]["meta"]["source_path"]
    assert second["text"] == hits[0]["text"] and cited_passage(second) == _SECONDARY
    assert cited_passage(packed[0]) == _PRIMARY and "local_excerpt_gaps" not in second["meta"]
    answer = _fallback_grounded_answer(_QUERY, packed)
    assert _PRIMARY.rstrip(".") in answer and _SECONDARY.rstrip(".") in answer and answer.count("\n- ") == 4
    numbered, plan, paths = build_local_evidence_system_a_plan(packed)
    rec = {"id": 8, "role": "assistant", "content": answer, "meta": {
        "local_evidence_only": True, "refs_user_msg_id": 7, "canonical_hit_paths": paths,
        "answer_quality": {"minimum_ok": True, "has_hits": True, "citation_plan": plan},
    }}
    render_local_excerpts(rec, {"hits": numbered, "prompt": _QUERY}, 8, 7, "en", {"id": 7, "role": "user", "content": _QUERY})
    cards = rec["meta"]["paper_guide_contracts"]["render_packet"]["cite_details"]
    anchors = {c["reader_evidence_quote"]: c["anchor"] for c in cards}
    assert anchors[_PRIMARY] != anchors[_SECONDARY]


@pytest.mark.parametrize("reason", ["multi_page", "phrase", "other_source", "hidden", "structured", "duplicate", "fixed",
                                    "not_measured", "other_variable", "code", "numbered"])
def test_no_extra_support_from_unavailable_or_incompatible_evidence(reason):
    hits = _passages()
    query = _QUERY
    if reason == "other_source":
        for hit in hits[1:]:
            hit["meta"]["source_path"] = "unrelated.md"
    elif reason == "duplicate":
        hits[-1] = _hit(7, _SECONDARY, local_evidence_excerpt=_SECONDARY)
    elif reason == "not_measured":
        hits[0]["text"] = hits[0]["text"].replace("108.6 ± 0.2 Pa", "unknown")
    elif reason == "other_variable":
        hits[0]["text"] = hits[0]["text"].replace("pressure constant was", "pressure constant was unknown; salinity was")
    elif reason == "code":
        hits[0]["text"] = hits[0]["text"].replace(_SECONDARY, "~~~\n" + _SECONDARY + "\n~~~")
    elif reason == "numbered":
        query += " See Theorem 2."
    else:
        hits[0]["meta"].update({
            "multi_page": {"page_end": 5}, "hidden": {"evidence_ready": False},
            "structured": {"structured_kind": "table_row"}, "phrase": {"local_phrase_match": True},
            "fixed": {"citation_plan_evidence_quote": _PRIMARY},
        }[reason])
    assert companion_passages(query, hits) == hits


def test_companion_slots_cannot_promote_a_forged_cross_source_pointer():
    rows = _passages()
    rows[-1] = _hit(0, rows[0]["text"], path="other.md", local_evidence_excerpt=_SECONDARY, local_companion_of=1)
    visible = list(enumerate(rows[:4], 1))
    assert visible_companions(_QUERY, rows, visible) == visible


def test_glossary_and_model_turns_never_allocate_a_new_local_slot(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "companion_passages", lambda *args: pytest.fail("must not run"))
    for aliases, exact, cfg in [(["sensor"], False, None), ([], True, None), ([], False, type("S", (), {"text_api_key": "stub"})())]:
        monkeypatch.setattr(runner, "local_term_expansion", lambda *_, a=aliases, e=exact: (a, e))
        runner._prepare_scoped_evidence(_QUERY, _passages(), {}, {"query_scope": "library"}, tmp_path, cfg)


def test_single_paper_method_slots_keep_original_lead_and_cover_both_requests():
    q = "Which dataset is used? What evaluation metrics are reported?"
    texts = ["The paper surveys metrics and datasets for detection."] + [
        f"Dataset availability is discussed in Section {n}." for n in range(1, 6)
    ] + ["We evaluate on the Aurora dataset with 2000 images in the training and test sets.",
         "We report evaluation metrics including precision, recall and F1 for all detectors."]
    rows = [_hit(i, t) for i, t in enumerate(texts)]
    original = deepcopy(rows)
    order = list(range(len(rows)))
    def rank(limit=6, question=q):
        return balance_methods(question_parts(question), method_requests(question), rows, order, limit)
    ranked = rank()
    assert ranked[0] == 0 and {6, 7} <= set(ranked[:4]) and sorted(ranked) == order
    assert rows == original and rank(3) == order and rank(question="Which dataset is used?") == order
    assert rank(question="When did training begin? What is the initial learning rate?") == order
    assert rank(question="Which dataset is used? Which metrics are cited by other papers?") == order
    rows[-1]["meta"]["evidence_ready"] = False
    assert rank() == order


def test_bilingual_evidence_requires_independent_cues_in_one_visible_sentence():
    query = "互补图案的投影是否稳定？延迟如何计算？"
    match = "The complementary patterns were projected in order."
    h = _hit(1, match, local_evidence_excerpt=match)
    h["score"] = 0.02
    assert bilingual_overlap(query, h) == 3
    assert runner._assess_retrieval_confidence(query, [h], local_passages=True)["usable_hits"] == [h]
    assert not runner._assess_retrieval_confidence(query, [h])["usable_hits"]
    assert not runner._assess_retrieval_confidence(query, [dict(h, score=0)], local_passages=True)["usable_hits"]
    for extra in ({"page_end": 4}, {"local_phrase_match": True}, {"evidence_ready": False},
                  {"citation_plan_evidence_quote": match}, {"local_evidence_excerpt": "projection"}):
        assert not bilingual_overlap(query, dict(h, meta={**h["meta"], **extra}))
    assert not bilingual_overlap(query, dict(h, meta="invalid"))
    split = "The patterns were complementary. A beam was projected."
    assert bilingual_overlap(query, _hit(1, split, local_evidence_excerpt=split)) == 2
    joined = "We used LEDs. " + match + " We took measurements."
    gap = [len("We used LEDs."), joined.index("We took")]
    assert not bilingual_overlap(query, _hit(
        1, joined, local_evidence_excerpt=joined, local_excerpt_joined=True, local_excerpt_gaps=[gap],
    ))
    aliases = "The digital micromirror device (DMD) was attached to the arm."
    assert bilingual_overlap("微镜阵列有多少？如何校准？", _hit(1, aliases, local_evidence_excerpt=aliases)) == 1


def test_measurement_requires_the_requested_setting_and_quantity():
    parts = question_parts("Orion 训练时的 batch size 是多少？动量如何设置？")
    wrong = "Orion was trained for 180 epochs."
    assert not excerpt_cues(parts, wrong)[0].value
    assert not excerpt_cues(parts, "Orion varied the batch size and trained for 180 epochs.")[0].value
    units = question_parts("How many devices use batch parallelism? What is the latency?")
    assert excerpt_cues(units, "We use batch parallelism across 14 devices.")[0].value
    assert excerpt_cues(parts, "Orion was trained with a batch size of 64.")[0].value
    length = next(rx for words, rx in _MEASURE_TYPES if "length" in words)
    assert length.search("The distance was 7.3 km.")
    for inverse in ("7 m−1", "7 cm^{-1}", "7 m⁻²"):
        assert not length.search(inverse)


def test_repeated_labels_need_two_different_bounds_in_the_same_excerpt():
    p = question_parts("Which density thresholds apply? Which data were included?")[0]
    assert _paired_limits(p, "Low density threshold ≤0.18 High density threshold ≤0.81")
    assert not _paired_limits(p, "Low density threshold ≤0.18 High energy threshold ≤0.81")
    assert not _paired_limits(p, "Low density threshold ≤0.18 High density threshold ≤0.18")


def test_operations_and_bibliographic_numbers_are_not_transferred_to_other_subjects():
    p = question_parts("How is the filter output computed? What is the size?")[0]
    words = frozenset({"filter", "output"})
    assert detail_bonus(p, words, "The filter output is the sum of x and y.") > detail_bonus(
        p, words, "We plot the filter output. The cost is the sum of x and y."
    )
    assert bibliography_fragment("A. Author. Lett. 3, 17–24 (2018). B. Author. J. Test 12(2), 12–18 (2022).")
    assert not bibliography_fragment("The frequency was 14–22 Hz in 2018 and 12–18 Hz in 2022.")


def test_multiple_answers_can_move_together_without_crossing_a_selected_source_quota():
    sources = ["a", "b", "b", "c", "c", "d"]
    rows = [_hit(i, "A procedure was tested.", path=s) for i, s in enumerate(sources)]
    parts = question_parts("What is the duration? What is the delay? How was the device calibrated?")
    scores = [[2, 2, 2] for _ in rows]
    scores[3], scores[4] = [13, 11, 1], [2, 3, 9]
    order = list(range(6))
    assert reorder(parts, rows, scores, order, 6, {}) == [0, 3, 4, 1, 2, 5]
    assert reorder(parts, rows, scores, order, 6, {"c": (1, 2)}) == order
    assert reorder(parts, rows, scores, order, 6, {"b": (1, 2)}) == order


def test_repeated_background_does_not_displace_a_missing_measurement_or_procedure():
    from kb.multi_evidence_retrieval import complementary_excerpts

    prompt = (
        "Why does the acoustic imaging tutorial require additional measurements for Walsh patterns? "
        "How does the receiver alternate its complementary pulses? "
        "What sampling rate was used for the comparison in that receiver experiment?"
    )
    evidence = [
        ("setup", "The third experiment uses a receiver to detect patterns projected by the transmitter."),
        ("setup", "For acoustic imaging the basis patterns are generated by an array of transducers."),
        ("basis", "Separating the positive and negative Walsh patterns requires twice the number of measurements."),
        ("device", "The receiver transmits the complementary pulses alternately to suppress noise."),
        ("setup", "Walsh acoustic imaging and phase coded acoustic imaging are common techniques."),
        ("device", "For comparison the receiver used a sampling rate of 40 % during calibration."),
    ]

    def visible(*, full=True, changes=None):
        hits = []
        for i, (source, text) in enumerate(evidence, 1):
            quote = (changes or {}).get(i, text)
            hits.append(_hit(i, "The model uses the default calibration settings. " + quote,
                             path=source + ".md", local_evidence_excerpt=quote))
        original = deepcopy(hits)
        chosen = [(n, hits[n - 1]) for n in (1, 3, 4, 2)]
        shown = complementary_excerpts(prompt, hits, chosen, full_library=full)
        assert hits == original and all(h is hits[n - 1] for n, h in shown)
        return [n for n, _ in shown]

    # Three setup candidates versus two device candidates. Both sources
    # remain visible and the fourth slot can now answer the rate question.
    assert visible() == [1, 3, 4, 6]
    swapped = {4: evidence[5][1], 6: evidence[3][1]}
    assert visible(changes=swapped) == [1, 3, 4, 6]
    unchanged = [1, 3, 4, 2]
    assert visible(changes=swapped, full=False) == unchanged
    assert visible(changes={**swapped, 6: "The receiver is connected to the computer."}) == unchanged
    assert visible(full=False) == unchanged
    assert visible(changes={2: "Acoustic imaging used a 12 kHz clock for illumination."}) == unchanged
    assert visible(changes={2: "The receiver used a sampling rate of 60 % for acoustic imaging."}) == unchanged
    assert visible(changes={6: "The receiver used a bit rate of 55 kbps."}) == unchanged
    assert visible(changes={6: "The sampling rate was used for comparison with the receiver experiment."}) == unchanged


@pytest.mark.parametrize(("sentence", "bonus"), [
    ("The new learner yielded a 0.042 AUC gain over SimpleTree.", 3),
    ("AUC improved by 3.6% compared with SimpleTree.", 6),
    ("AUC improved by 3.6% over SimpleTree-XL.", 3),
    ("AUC and SimpleTree were evaluated. Gain over SimpleTree was 0.042.", 0),
    ("AUC improved by 0.042 over OtherTree and SimpleTree was also tested.", 0),
    ("AUC improved over SimpleTree and by 0.042 over Tree.", 0),
    ("AUC improved over SimpleTree (Figure 7).", 0),
    ("The AUC gain over SimpleTree was noticeable.", 0),
    ("AUC gain over SimpleTree: 0.5 0.6 0.7 0.8 0.9 1.0", 0),
    ("The AUC of 0.75 was plotted over SimpleTree.", 0),
    ("AUC比SimpleTree提高了0.034。", 3),
])
def test_measured_improvement_names_the_asked_baseline_in_this_sentence(sentence, bonus):
    part = question_parts("What benchmark was used? What was the AUC improvement over SimpleTree?")[-1]
    # A percentage still gets its ordinary credit. Only the reported
    # difference gets additional credit, even if all keywords are nearby.
    assert detail_bonus(part, part.keywords, sentence) == bonus


def test_actual_named_gain_competes_with_a_repeated_description_without_expanding_gain():
    from kb.evidence_priorities import regional_scores

    query = "What benchmark was used? What was the AUC improvement over SimpleTree?"
    parts = question_parts(query)
    rows = [
        _hit(0, "We use an external benchmark and an independent test set."),
        _hit(1, "The benchmark has many categories."),
        _hit(2, "The plot shows the AUC over SimpleTree."),
        _hit(3, "AUC comparison with SimpleTree and Root on our benchmark."),
        _hit(4, "AUC was also reported for SimpleTree on the validation set."),
        _hit(5, "The benchmark table follows this section."),
        _hit(6, "We achieved a 0.019 AUC gain and 4.2% relative gain over SimpleTree."),
    ]
    scores = regional_scores(parts, rows, [{}, {}])
    order = list(range(7))
    assert scores[6][1] > max(v[1] for v in scores[:6])
    ranked = reorder(parts, rows, scores, order, 6, {})
    assert ranked[0] == 0 and 6 in ranked[:6] and sorted(ranked) == order
    instrument = question_parts("What benchmark was used? What was the amplifier gain over SimpleTree?")[-1]
    assert detail_bonus(instrument, instrument.keywords, "The amplifier gain over SimpleTree was 1.6.") == 0
