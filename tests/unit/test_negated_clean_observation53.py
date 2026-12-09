from __future__ import annotations

from api.claim_passage_plan import _supports
from kb.explicit_training_assignments import _positive_clean_supervision


CLAIM = '- **Noise2Void 的观测要求：** N2V 同样利用"无需干净真值即可训练高质量去噪模型"这一观察，但与 N2N 或传统训练不同，N2V 可应用于既无噪声图像对、也无干净目标图像的数据 [10002]。'
QUOTE = 'Just as N2N, also N2V leverages on the observation that high quality denoising models can be trained without the availability of clean ground truth data. However, unlike N2N or traditional training, N2V can also be applied to data for which neither noisy image pairs nor clean target images are available.'


def test_a_negated_clean_target_is_not_positive_clean_supervision():
    assert not _positive_clean_supervision(CLAIM)


def test_the_own_method_observation_statement_keeps_its_actual_support():
    assert _supports(CLAIM, QUOTE, '', 'noise2void.pdf')


def test_actual_clean_supervision_is_still_an_affirmative_claim():
    assert _positive_clean_supervision('The method trains a network using clean targets.')


def test_no_clean_targets_cannot_prove_clean_supervised_training():
    assert not _supports('N2V trains a network using clean targets.', QUOTE, '', 'noise2void.pdf')
