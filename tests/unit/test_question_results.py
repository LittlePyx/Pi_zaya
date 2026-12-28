"""An on-page measurement can displace background, never another direct answer."""
from __future__ import annotations

from copy import deepcopy
from itertools import permutations

import pytest

from kb.agent.question_results import result_previews
from kb.agent.tools import _extract_readable_evidence_sentence

_ASK = ("TIDE 如何使用注意力模块融合空间特征？", "训练 TIDE 的初始学习率是多少？", "TIDE 的 PSNR 提高了多少分贝？")
_METRIC = "Our TIDE improves PSNR by 2.37dB over the baseline."
_BACKGROUND = "This paragraph introduces the experiments used for evaluation."
_SETUP = "We train TIDE with an initial learning rate of 0.005."
_FILLER = " The following figures provide further illustrations." * 8


def _hit(n, preview=_BACKGROUND, more=""):
    return {"score": 1.0 / n, "text": (preview + " " + more).strip(),
            "meta": {"source_path": "sample.md", "page_start": n, "page_end": n,
                     "chunk_id": str(n), "local_evidence_excerpt": preview}}


def _rows(preview=_BACKGROUND, target=_METRIC):
    return [_hit(i) for i in range(1, 5)] + [_hit(5, preview, _FILLER + " " + target)]


def test_target_on_page_replaces_only_the_irrelevant_preview():
    for order in permutations(_ASK):
        rows = _rows()
        before = deepcopy(rows)
        result = result_previews("".join(order), rows)
        assert rows == before
        assert result[:4] == rows[:4] and result[4]["text"] == rows[4]["text"]
        assert result[4]["meta"] == {**rows[4]["meta"], "local_evidence_excerpt": _METRIC}
        assert _extract_readable_evidence_sentence(result[4]) == _METRIC.rstrip(".")


def test_neighbors_preserve_the_original_literal_context():
    rows = _rows()
    rows[-1] = _hit(5, _BACKGROUND, _METRIC)
    result = result_previews("".join(_ASK), rows)
    assert result[-1]["meta"]["local_excerpt_joined"]
    assert result[-1]["meta"]["local_evidence_excerpt"] == rows[-1]["text"]


@pytest.mark.parametrize("sentence", [
    _METRIC.replace("TIDE", "TIDE-X"), _METRIC.replace("improves", "might improve"),
    _METRIC.replace("PSNR", "SSIM"), _METRIC.replace("2.37dB", "two points"),
    _METRIC + " " + _METRIC, _METRIC + " " + _METRIC.replace("2.37", "3.27"),
    "We compute the PSNR for TIDE and include it in the table.",
])
def test_ambiguous_claims_and_incomplete_matches_do_not_displace_the_preview(sentence):
    rows = _rows(target=sentence)
    assert result_previews("".join(_ASK), rows) == rows


@pytest.mark.parametrize("preview", [_SETUP, "Our TIDE never achieves that result in the full evaluation."])
def test_other_questions_and_qualifications_keep_their_slot(preview):
    rows = _rows(preview)
    assert result_previews("".join(_ASK), rows) == rows


@pytest.mark.parametrize("meta", [
    {"page_end": 6}, {"local_phrase_match": True}, {"local_table_row": True}, {"evidence_ready": False},
    {"source_path": "another.md"}, {"local_evidence_excerpt": "No source for this excerpt."},
])
def test_scope_and_binding_are_mandatory(meta):
    rows = _rows()
    rows[-1]["meta"].update(meta)
    assert result_previews("".join(_ASK), rows) == rows
