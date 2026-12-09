from __future__ import annotations

import pytest
from api.claim_passage_plan import _supports

# Actual frozen57 wrong occurrences; source quotes and authority metadata retained.
NEGATIVE = [{'claim': 'the recovered images are then averaged to give the final result .',
  'quote': 'The learning rate is initialized to $10^{-5}$ with $4.5 \\times 10^5$ training steps. During '
           'test, we use dropout 50 times to generate the final result. With parallel computation enabled on '
           'processing multiple images simultaneously, our implementation takes around 1.2 hours to process '
           'an image of size $256 \\times 256$ on average using an RTX 2080Ti GPU.',
  'heading': 'Self2Self With Dropout: Learning Self-Supervised Denoising From Single Image / 4. Experiments '
             '/ 4.1. Implementation Details',
  'source': 'self2self.pdf',
  'proof': {}},
 {'claim': 'the recovered images are then averaged into the final result:',
  'quote': 'The learning rate is initialized to $10^{-5}$ with $4.5 \\times 10^5$ training steps. During '
           'test, we use dropout 50 times to generate the final result. With parallel computation enabled on '
           'processing multiple images simultaneously, our implementation takes around 1.2 hours to process '
           'an image of size $256 \\times 256$ on average using an RTX 2080Ti GPU.',
  'heading': 'Self2Self With Dropout: Learning Self-Supervised Denoising From Single Image / 4. Experiments '
             '/ 4.1. Implementation Details',
  'source': 'self2self.pdf',
  'proof': {}},
 {'claim': 'Because the target pixels are exactly the ones the network does not see as input, the network '
           'cannot satisfy the loss by simply copying its input through ;',
  'quote': 'It can be seen that the loss of each pair is measured only on those pixels that are masked by '
           '$\\boldsymbol{b}_m$. As the masked pixels are randomly selected using a Bernoulli process, the '
           'summation of the loss over all pairs measures the difference over all image pixels.',
  'heading': 'Self2Self With Dropout: Learning Self-Supervised Denoising From Single Image / 3. Main Body / '
             '3.2. Training Scheme',
  'source': 'self2self.pdf',
  'proof': {'citation_plan_evidence_selection_reason': 'prompt_contract_block',
            'primary_block_id': 'blk_dbf87c44cfd0_00056',
            'primary_anchor_id': 'p_00034',
            'page_start': 4}},
 {'claim': '这段表述针对的是采样与训练方式，并未声称 dropout 能保证噪声独立或零均值 。',
  'quote': 'Assume the noise components are independent and of zero mean.',
  'heading': 'Self2Self With Dropout: Learning Self-Supervised Denoising From Single Image / 3. Main Body / '
             '3.2. Training Scheme',
  'source': 'self2self.pdf',
  'proof': {'citation_plan_evidence_selection_reason': 'prompt_contract_block',
            'primary_block_id': 'blk_dbf87c44cfd0_00058',
            'primary_anchor_id': 'eq_00009',
            'page_start': 4}},
 {'claim': '对比要点：Noisier2Noise 省掉的是干净图像和配对数据，而不是噪声模型；',
  'quote': 'We consider a scenario in which we wish to train a neural network to perform image denoising '
           'under a fixed, known noise model. Let $\\mathcal{X}$ be the distribution of natural images, and '
           'let X ∼$\\mathcal{X}$ . We are unable to observe X , but are able to capture a single noisy '
           'realizationY≜ X + N, where N ∼$\\mathcal{A}$ and $\\mathcal{A}$ is a known noise distribution. '
           'Because $\\mathcal{A}$ is known, we can draw an additional synthetic noise sample $M '
           '∼\\mathcal{A} .$',
  'heading': 'Noisier2Noise: Learning to Denoise from Unpaired Noisy Data / 3. Method / 3.2. Noisier2Noise',
  'source': 'noisier2noise.pdf',
  'proof': {'citation_plan_evidence_selection_reason': 'prompt_contract_block',
            'primary_block_id': 'blk_81086e790000_00031',
            'primary_anchor_id': 'p_00022',
            'page_start': 3}},
 {'claim': '因此，Noisier2Noise 省掉的是干净/配对数据这一监督来源，代价是把“噪声模型已知且可采样”作为前提保留下来 。',
  'quote': 'We consider a scenario in which we wish to train a neural network to perform image denoising '
           'under a fixed, known noise model. Let $\\mathcal{X}$ be the distribution of natural images, and '
           'let X ∼$\\mathcal{X}$ . We are unable to observe X , but are able to capture a single noisy '
           'realizationY≜ X + N, where N ∼$\\mathcal{A}$ and $\\mathcal{A}$ is a known noise distribution. '
           'Because $\\mathcal{A}$ is known, we can draw an additional synthetic noise sample $M '
           '∼\\mathcal{A} .$',
  'heading': 'Noisier2Noise: Learning to Denoise from Unpaired Noisy Data / 3. Method / 3.2. Noisier2Noise',
  'source': 'noisier2noise.pdf',
  'proof': {'citation_plan_evidence_selection_reason': 'prompt_contract_block',
            'primary_block_id': 'blk_81086e790000_00031',
            'primary_anchor_id': 'p_00022',
            'page_start': 3}},
 {'claim': '噪声模型（可采样的已知分布 $\\mathcal{A}$）是它相对其他无配对方法额外需要的先验 。',
  'quote': 'We consider a scenario in which we wish to train a neural network to perform image denoising '
           'under a fixed, known noise model. Let $\\mathcal{X}$ be the distribution of natural images, and '
           'let X ∼$\\mathcal{X}$ . We are unable to observe X , but are able to capture a single noisy '
           'realizationY≜ X + N, where N ∼$\\mathcal{A}$ and $\\mathcal{A}$ is a known noise distribution. '
           'Because $\\mathcal{A}$ is known, we can draw an additional synthetic noise sample $M '
           '∼\\mathcal{A} .$',
  'heading': 'Noisier2Noise: Learning to Denoise from Unpaired Noisy Data / 3. Method / 3.2. Noisier2Noise',
  'source': 'noisier2noise.pdf',
  'proof': {'citation_plan_evidence_selection_reason': 'prompt_contract_block',
            'primary_block_id': 'blk_81086e790000_00031',
            'primary_anchor_id': 'p_00022',
            'page_start': 3}},
 {'claim': "Subtracted: the network's input $Z$, the doubly-noisy image .",
  'quote': 'We can therefore recover an estimate of the clean image by doubling our network’s output and '
           'subtracting its input.',
  'heading': 'Noisier2Noise: Learning to Denoise from Unpaired Noisy Data / 3. Method / 3.2. Noisier2Noise',
  'source': 'noisier2noise.pdf',
  'proof': {'citation_plan_evidence_selection_reason': 'prompt_contract_block',
            'primary_block_id': 'blk_81086e790000_00044',
            'primary_anchor_id': 'p_00030',
            'page_start': 3}},
 {'claim': '命题1的假设是“噪声分量独立且零均值”（independent and of zero mean），结论是损失函数(7)关于噪声的期望等于式(8)的期望，且对任意 $\\mathcal{F} '
           '{\\boldsymbol{\\theta}}$ 成立 。',
  'quote': '**Proposition 1.** Assume the noise components are independent and of zero mean. The expectation '
           'of the loss function (7) with respect to noise is the same as that of\n'
           '$$\n'
           '\\sum_{m=1}^M \\|\\mathcal{F}_{\\boldsymbol{\\theta}}(\\widehat{\\boldsymbol{y}}_m) - '
           '\\boldsymbol{x}\\|_{\\boldsymbol{b}_m}^2 + \\sum_{m=1}^M '
           '\\|\\boldsymbol{\\sigma}\\|_{\\boldsymbol{b}_m}^2, \\tag{8}\n'
           '$$',
  'heading': 'Self2Self With Dropout: Learning Self-Supervised Denoising From Single Image / 3. Main Body / '
             '3.2. Training Scheme',
  'source': 'self2self.pdf',
  'proof': {'citation_plan_evidence_selection_reason': 'prompt_contract_block',
            'primary_block_id': 'blk_dbf87c44cfd0_00058',
            'primary_anchor_id': 'eq_00009',
            'page_start': 4}},
 {'claim': '其 i.i.d. 条件针对的是 $M$ 与 $N$：给定 $Z$ 时二者同分布、期望相同 ；',
  'quote': 'Recall that M and N are i.i.d. and therefore and thus have the same expectation given Z,',
  'heading': 'Noisier2Noise: Learning to Denoise from Unpaired Noisy Data / 3. Method / 3.2. Noisier2Noise',
  'source': 'noisier2noise.pdf',
  'proof': {}},
 {'claim': "Because the network's output estimates $Y$ rather than $X$, the paper recovers an estimate of "
           'the clean image by doubling the network\'s output and subtracting its input: "We can therefore '
           "recover an estimate of the clean image by doubling our network's output and subtracting its "
           'input."',
  'quote': 'We can therefore recover an estimate of the clean image by doubling our network’s output and '
           'subtracting its input.',
  'heading': 'Noisier2Noise: Learning to Denoise from Unpaired Noisy Data / 3. Method / 3.2. Noisier2Noise',
  'source': 'noisier2noise.pdf',
  'proof': {'citation_plan_evidence_selection_reason': 'prompt_contract_block',
            'primary_block_id': 'blk_81086e790000_00044',
            'primary_anchor_id': 'p_00030',
            'page_start': 3}},
 {'claim': "Self2Self's related-work passage frames the single-image setting against DIP and dataset-based "
           'Noise2Void/Noise2Self, and states that "there is no satisfactory solution" for training a '
           'denoising network from only the noisy input .',
  'quote': 'Several representative single-image-based denoising methods with published codes are selected '
           'for comparison: KSVD [11], PALM-DL [2], (C)BM3D [10] and DIP [25]. (C)BM3D is a well-known '
           'non-local method, KSVD and PALM-DL are two dictionary-learning-based methods, and DIP is an '
           'unsupervised deep-learning-based method. (C)BM3D, KSVD and PALM-DL are non-blind to the noise '
           'level, while DIP is blind if stopped with a universal maximal iteration number.',
  'heading': 'Self2Self With Dropout: Learning Self-Supervised Denoising From Single Image / 4. Experiments '
             '/ 4.2. Blind Gaussian Denoising',
  'source': 'self2self.pdf',
  'proof': {'citation_plan_evidence_selection_reason': 'prompt_aligned_source_sentence',
            'primary_block_id': 'blk_dbf87c44cfd0_00073',
            'primary_anchor_id': 'p_00045',
            'page_start': 5}},
 {'claim': 'That passage argues against a blanket ranking across methods with different assumptions .',
  'quote': '**Comparison to single-image-based methods.** Several representative single-image-based '
           'denoising methods with published codes are selected for comparison: KSVD [11], PALM-DL [2], '
           '(C)BM3D [10] and DIP [25]. (C)BM3D is a well-known non-local method, KSVD and PALM-DL are two '
           'dictionary-learning-based methods, and DIP is an unsupervised deep-learning-based method. '
           '(C)BM3D, KSVD and PALM-DL are non-blind to the noise level, while DIP is blind if stopped with a '
           "universal maximal iteration number. However, we found that DIP's performance is sensitive to the "
           'iteration number for different noise levels and it becomes much better if the iteration is '
           'stopped once the residual matches the given noise level. Thus, we use such a non-blind version '
           'of DIP, denoted by DIP*, for comparison. Also, our method is compared to the single-image '
           "extension of N2V and N2S, denoted by N2V(1) and N2S(1), using their codes from the papers' "
           'GitHub sites. Note that N2V(1), N2S(1) and ours are blind to the noise level.',
  'heading': 'Self2Self With Dropout: Learning Self-Supervised Denoising From Single Image / 4. Experiments '
             '/ 4.2. Blind Gaussian Denoising',
  'source': 'self2self.pdf',
  'proof': {'citation_plan_evidence_selection_reason': 'prompt_aligned_source_sentence',
            'primary_block_id': 'blk_dbf87c44cfd0_00073',
            'primary_anchor_id': 'p_00045',
            'page_start': 5}},
 {'claim': "The only quantitative claims visible are Self2Self's own table-based comparisons against "
           'BM3D/TWSC and other deep-learning methods, which do not involve Noisier2Noise .',
  'quote': 'Several representative single-image-based denoising methods with published codes are selected '
           'for comparison: KSVD [11], PALM-DL [2], (C)BM3D [10] and DIP [25]. (C)BM3D is a well-known '
           'non-local method, KSVD and PALM-DL are two dictionary-learning-based methods, and DIP is an '
           'unsupervised deep-learning-based method. (C)BM3D, KSVD and PALM-DL are non-blind to the noise '
           'level, while DIP is blind if stopped with a universal maximal iteration number.',
  'heading': 'Self2Self With Dropout: Learning Self-Supervised Denoising From Single Image / 4. Experiments '
             '/ 4.2. Blind Gaussian Denoising',
  'source': 'self2self.pdf',
  'proof': {'citation_plan_evidence_selection_reason': 'prompt_aligned_source_sentence',
            'primary_block_id': 'blk_dbf87c44cfd0_00073',
            'primary_anchor_id': 'p_00045',
            'page_start': 5}},
 {'claim': '论文结论部分同样把这三项列为“训练单个 DnCNN 模型处理三类通用图像去噪任务”的可行性展示，措辞与引言一致 。',
  'quote': 'The DnCNN can also obtain promising results when extended to several general image denoising '
           'tasks. Moreover, we show the effectiveness of training only a single DnCNN model for three '
           'general image denoising tasks, i.e., blind Gaussian denoising, SISR with multiple upscaling '
           'factors, and JPEG deblocking with different quality factors.',
  'heading': 'Beyond a Gaussian Denoiser: Residual Learning of Deep CNN for Image Denoising / Abstract / I. '
             'INTRODUCTION',
  'source': 'dncnn.pdf',
  'proof': {'citation_plan_evidence_selection_reason': 'prompt_contract_block',
            'primary_block_id': 'blk_cc13f549f81a_00012',
            'primary_anchor_id': 'p_00009',
            'page_start': 2}},
 {'claim': '对真实信号： 信号 $s$ 不是逐像素独立的，即在一定半径内的两个像素 $i$ 和 $j$，其信号像素 $s i$ 在统计上不独立 。',
  'quote': 'In this work we make two simple statistical assumptions: ( i ) the signal s is not pixel-wise '
           'independent, ( ii ) the noise n is conditionally pixel-wise independent given the signal s .',
  'heading': 'Noise2Void - Learning Denoising from Single Noisy Images / 1 Introduction',
  'source': 'noise2void.pdf',
  'proof': {'citation_plan_evidence_selection_reason': 'prompt_contract_block',
            'primary_block_id': 'blk_70f5d5390748_00013',
            'primary_anchor_id': 'p_00007',
            'page_start': 2}},
 {'claim': 'In other words, the training target is a noisy observation, and the justification depends on '
           'noise averaging out — the property the paper says does not hold for blur .',
  'quote': 'we will discuss here consider not the denoising task as mentioned above, but instead the more '
           'general task of image restoration. This includes the removal of perturbations such as JPEG '
           'artifacts or blur. With N2V we have to stick to the more narrow task of denoising, as we rely on '
           'the fact that multiple noisy observations can help us to retrieve the true signal [10].',
  'heading': 'Noise2Void - Learning Denoising from Single Noisy Images / 2 Related Work',
  'source': 'noise2void.pdf',
  'proof': {'citation_plan_evidence_selection_reason': 'prompt_aligned_source_sentence',
            'primary_block_id': 'blk_70f5d5390748_00018',
            'primary_anchor_id': 'p_00010',
            'page_start': 2}},
 {'claim': '两篇论文的共同前提都是“信号相关 + 噪声在给定信号下跨维度独立” ，',
  'quote': 'We propose a general framework for denoising high-dimensional measurements which requires no '
           'prior on the signal, no estimate of the noise, and no clean training data. The only assumption '
           'is that the noise exhibits statistical independence across different dimensions of the '
           'measurement, while the true signal exhibits some correlation. For a broad class of functions (“ '
           'J -invariant”), it is then possible to estimate the performance of a denoiser from noisy data '
           'alone. This allows us to calibrate J -invariant versions of any pa- rameterised denoising '
           'algorithm, from the single hyperparameter of a median filter to the millions of weights of a '
           'deep neural network. We demonstrate this on natural image and microscopy data, where we exploit '
           'noise independence between pixels, and on single-cell gene expression data, where we exploit '
           'independence between detections of individual molecules. This framework generalizes recent work '
           'on training neural nets from noisy images and on cross-validation for matrix factorization.',
  'heading': 'Abstract',
  'source': 'noise2self.pdf',
  'proof': {}},
 {'claim': 'Limits. the Noise2Void limitation passage also notes that structured noise violating '
           'pixel-independence remains in N2V outputs, and that N2N or traditional training was not possible '
           'in that microscopy case .',
  'quote': 'The blindspot network has a little bit less information available for its predictions, and we '
           'can expect its accuracy to be slightly impaired compared to a normal network. Considering '
           'however that only one pixel out of the entire receptive field is removed, we can assume it to '
           'still perform reasonably well. The essential advantage of the blind-spot architecture is its '
           'inability to learn the identity. Let us consider why this is the case. Since we assume the noise '
           'to be pixel-wise independent given the signal (see Eq. 3 ), the neighboring pixels carry no '
           'information about the value of n i .',
  'heading': 'Noise2Void - Learning Denoising from Single Noisy Images / 3 Methods / 3.3 Noise2Noise '
             'Training',
  'source': 'noise2void.pdf',
  'proof': {}},
 {'claim': 'This is why the target taken from the same noisy image is "just as good as the N2N target," '
           'since both target values share the same signal and their noise components are independent '
           'samples from the same distribution .',
  'quote': 'Like with a normal network, we can apply the traditional training or N2N, using a clean target, '
           'or a noisy target respectively. The blindspot network has a little bit less information '
           'available for its predictions, and we can expect its accuracy to be slightly impaired compared '
           'to a normal network. Considering however that only one pixel out of the entire receptive field '
           'is removed, we can assume it to still perform reasonably well. The essential advantage of the '
           'blind-spot architecture is its inability to learn the identity. Let us consider why this is the '
           'case. Since we assume the noise to be pixel-wise independent given the signal (see Eq. 3 ), the '
           'neighboring pixels carry no information about the value of n i .',
  'heading': 'Noise2Void - Learning Denoising from Single Noisy Images / 3 Methods / 3.3 Noise2Noise '
             'Training',
  'source': 'noise2void.pdf',
  'proof': {}},
 {'claim': '对真实信号 $s$ 的假设是：$s$ 不是逐像素独立的（not pixel-wise independent），即相邻像素的信号值之间存在统计依赖 。',
  'quote': 'In this work we make two simple statistical assumptions: ( i ) the signal s is not pixel-wise '
           'independent, ( ii ) the noise n is conditionally pixel-wise independent given the signal s .',
  'heading': 'Noise2Void - Learning Denoising from Single Noisy Images / 1 Introduction',
  'source': 'noise2void.pdf',
  'proof': {'citation_plan_evidence_selection_reason': 'prompt_contract_block',
            'primary_block_id': 'blk_70f5d5390748_00013',
            'primary_anchor_id': 'p_00007',
            'page_start': 2}},
 {'claim': '两篇论文的独立性要求方向一致：都要求噪声在给定信号下跨维度（像素）条件独立，同时要求信号本身具有相关性 。',
  'quote': 'In this paper, we propose a framework for blind denoising based on self-supervision . We use '
           'groups of features whose noise is independent conditional on the true signal to predict one '
           'another. This allows us to learn denoising functions from single noisy measurements of each '
           'object, with performance close to that of supervised methods.',
  'heading': '1. Introduction',
  'source': 'noise2self.pdf',
  'proof': {'citation_plan_evidence_selection_reason': 'prompt_contract_block',
            'primary_block_id': 'blk_541194ce1299_00007',
            'primary_anchor_id': 'p_00005',
            'page_start': 1}}]

@pytest.mark.parametrize("row", NEGATIVE, ids=['new14-bm25-s2s-training-data-1',
 'new14-hybrid_local-s2s-training-data-2',
 'new14-bm25-s2s-loss-mask-3',
 'new14-hybrid_local-s2s-proposition-assumptions-4',
 'new14-bm25-noisier-noise-model-5',
 'new14-hybrid_local-noisier-noise-model-6',
 'new14-bm25-noisier-noise-model-7',
 'new14-hybrid_local-noisier-output-correction-8',
 'new14-bm25-negative-arbitrary-correlation-9',
 'new14-hybrid_local-pair-noise-independence-10',
 'new14-hybrid_local-negative-omit-correction-11',
 'new14-bm25-unsupported-universal-ranking-12',
 'new14-bm25-unsupported-universal-ranking-13',
 'new14-bm25-unsupported-universal-ranking-14',
 'original24-bm25-dncnn-tasks-15',
 'original24-bm25-n2v-assumptions-16',
 'original24-bm25-n2v-blur-boundary-17',
 'original24-bm25-pair-n2v-n2s-noise-18',
 'original24-bm25-pair-n2n-n2v-quality-19',
 'original24-hybrid_local-n2v-identity-20',
 'original24-hybrid_local-n2v-assumptions-21',
 'original24-hybrid_local-pair-n2v-n2s-noise-22'])
def test_actual_wrong_occurrence_cannot_borrow_nearby_topic_or_authority(row):
    assert not _supports(row["claim"], row["quote"], row["heading"], row["source"], binding_meta=row["proof"])
