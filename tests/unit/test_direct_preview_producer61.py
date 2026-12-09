from __future__ import annotations

from kb.direct_question_evidence import direct_question_evidence_hits
from test_requested_literal_scope61 import PREFIX,TRAIN,PROMPT
from context_data61 import EQUATION


def test_the_real_training_preview_producer_keeps_the_noisy_observation_premise(tmp_path):
    source=tmp_path/'self2self.md'
    source.write_text('# Abstract\n\n<!-- kb_page: 1 -->\n\n'+PREFIX+' '+TRAIN,encoding='utf8')
    hits=direct_question_evidence_hits(source,PROMPT)
    assert any(PREFIX in h['text'] and TRAIN in h['text'] for h in hits)


def test_the_real_correction_preview_producer_supplies_the_actual_formula(tmp_path):
    source=tmp_path/'noisier2noise.md'
    source.write_text('# Method\n\n<!-- kb_page: 3 -->\n\n'+EQUATION['raw_text'],encoding='utf8')
    hits=direct_question_evidence_hits(source,'In standard Noisier2Noise, why must the output be doubled and its input subtracted?')
    assert any('E [ X | Z ] = 2 E [ Y | Z ] - Z' in h['text'] and h['meta']['block_id'] for h in hits)
