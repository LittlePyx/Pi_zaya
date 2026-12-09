from __future__ import annotations

# Immutable actual source70 excerpts/locators; tests rebind only temporary paths.
QUESTION = 'Self2Self 命题1将自监督损失联系到干净图像损失时，对噪声分量和均值分别要求什么？它们是 dropout 自动保证的吗？'

PREMISE = ('**Proposition 1.** Assume the noise components are independent and of zero mean. The expectation of the loss '
 'function (7) with respect to noise is the same as that of\n'
 '$$\n'
 '\\sum_{m=1}^M \\|\\mathcal{F}_{\\boldsymbol{\\theta}}(\\widehat{\\boldsymbol{y}}_m) - '
 '\\boldsymbol{x}\\|_{\\boldsymbol{b}_m}^2 + \\sum_{m=1}^M \\|\\boldsymbol{\\sigma}\\|_{\\boldsymbol{b}_m}^2, '
 '\\tag{8}\n'
 '$$')

PREDICTION = ('would be to simply subtract M from the input, Z , this is not possible. The best achievable strategy is instead to '
 'predict E [ Y | Z ] . We now argue that it is possible to extract an estimate of the clean image, E [ X | Z ] , from '
 'an estimate of E [ Y | Z ] . We first note that')

METHOD = ('Our training procedure is as follows. Given Y , we create a noisier version, Z ≜ Y + M = X + N + M . We then train '
 'the network to predict Y given Z as input, using a pixel-wise L 2 loss function and standard stochastic gradient '
 'descent. Let f ( · ; θ ) be the neural network parameterized by θ . Our training process seeks to perform the '
 'following minimization:')

CAPTION = ('**Figure 2.** The steps of our method with σ = 0. 1. Top Row: Original clean image (unseen by our method), a '
 'singly-noisy realization (which is our training target), a doubly-noisy realization (which is the input to our '
 'network). Bottom Row: The raw output of our network, the implicit estimate of the remaining noise, and the final '
 'reconstruction after our correction step.')

RAW_NOISE = 'Note that without our correction step, the raw output of the network is still noisy.'

PAIR = {'body': '**结论：不矛盾。Noisier2Noise 的“可处理空间相关噪声”并不要求同一幅图内的噪声分量独立，因此两者可以并存 [1](#kb-cite-61325b1999-2 "source: '
         'noisier2noise.pdf | ref 1 | Noisier2Noise: Learning to Denoise from Unpaired Noisy Data / 2. Related '
         'Work")。\n'
         '\n'
         '**Self2Self 一侧：同一幅图内分量的关系**\n'
         '- 命题1的前提是“噪声分量独立且零均值”，在此前提下损失函数(7)对噪声的期望等于式(8)的期望 [2](#kb-cite-ceabd75888-1 "source: self2self.pdf | ref 2 | '
         'Self2Self With Dropout: Learning Self-Supervised Denoising From Single Image / 3. Main Body / 3.2. Training '
         'Scheme")。\n'
         '\n'
         '- 因此这里的“独立”是**同一幅含噪图像 $\\widehat{\\boldsymbol{y}}_m$ 内部各噪声分量**之间的独立性假设，是推导该期望等价性的前提条件 '
         '[2](#kb-cite-ceabd75888-1 "source: self2self.pdf | ref 2 | Self2Self With Dropout: Learning Self-Supervised '
         'Denoising From Single Image / 3. Main Body / 3.2. Training Scheme")。\n'
         '\n'
         '**关键区分**\n'
         '- Noisier2Noise 的独立性针对“原始噪声样本与额外合成噪声样本”，且后者还额外要求能够从噪声分布中采样。\n'
         '\n'
         '再对照 Noisier2Noise 第2节 Related Work 的适用性声明与第3.1节动机、第3.2节中 $M$、$N$ 的 i.i.d. 表述，确认两处“独立”的指代范围不同。\n'
         '\n'
         '## self2self.en.md\n'
         '\n'
         '已核对的原文要点：命题假设噪声分量独立且零均值 [2](#kb-cite-41271e77d0-1 "source: self2self.pdf | ref 2 | Self2Self With Dropout: '
         'Learning Self-Supervised Denoising From Single Image / 3. Main Body / 3.2. Training Scheme")。"Assume the '
         'noise components are independent and of zero mean." [2](#kb-cite-41271e77d0-1 "source: self2self.pdf | ref 2 '
         '| Self2Self With Dropout: Learning Self-Supervised Denoising From Single Image / 3. Main Body / 3.2. '
         'Training Scheme").\n'
         '\n'
         '## noisier2noise.en.md\n'
         '\n'
         '已核对的原文要点：方法适用于逐像素独立同分布的白噪声和空间相关噪声 [1](#kb-cite-61325b1999-2 "source: noisier2noise.pdf | ref 1 | '
         'Noisier2Noise: Learning to Denoise from Unpaired Noisy Data / 2. Related Work")。"• Our method is applicable '
         'to both pixel-wise i.i.d. white noise and spatially correlated noise." [1](#kb-cite-61325b1999-2 "source: '
         'noisier2noise.pdf | ref 1 | Noisier2Noise: Learning to Denoise from Unpaired Noisy Data / 2. Related '
         'Work").\n'
         '\n'
         '已核对的原文要点："Our method of augmenting training images with additional noise is similar to the method of, who '
         'propose to learn to a network which can be iteratively applied to a noisy image, each time moving it closer '
         'to the manifold of clean images. also make use of additional synthetic noise for their network inputs, but '
         'propose to train a new network for every image to be denoised [1](#kb-cite-8bd0e32aad-2 "source: '
         'noisier2noise.pdf | ref 1 | Noisier2Noise: Learning to Denoise from Unpaired Noisy Data / 2. Related Work"). '
         'Our work builds most directly upon the approaches of Noise2Noise, Noise2Void and Noise2Self. Like Noise2Void '
         'and Noise2Self, we remove the requirement of paired noisy training data (as is needed in Noise2Noise) '
         '[1](#kb-cite-145b99b5a6-1 "source: noisier2noise.pdf | ref 1 | Noisier2Noise: Learning to Denoise from '
         'Unpaired Noisy Data / 2. Related Work"). We also allow spatially correlated noise models, which are '
         'problematic for Noise2Void and Noise2Self [1](#kb-cite-145b99b5a6-1 "source: noisier2noise.pdf | ref 1 | '
         'Noisier2Noise: Learning to Denoise from Unpaired Noisy Data / 2. Related Work"). On the other hand, we '
         'require the ability to sample from the noise distribution, which the three aforementioned methods do not '
         '[1](#kb-cite-145b99b5a6-1 "source: noisier2noise.pdf | ref 1 | Noisier2Noise: Learning to Denoise from '
         'Unpaired Noisy Data / 2. Related Work"). The main contributions of our paper are as follows:" '
         '[1](#kb-cite-145b99b5a6-1 "source: noisier2noise.pdf | ref 1 | Noisier2Noise: Learning to Denoise from '
         'Unpaired Noisy Data / 2. Related Work").\n'
         '\n'
         '已核对的原文要点："Recall that M and N are i.i.d. and therefore and thus have the same expectation given Z," '
         '[1](#kb-cite-d4bd72a2cb-2 "source: noisier2noise.pdf | ref 1 | Noisier2Noise: Learning to Denoise from '
         'Unpaired Noisy Data / 3. Method / 3.2. Noisier2Noise").',
 'rows': [{'num': 2,
           'anchor': 'kb-cite-ceabd75888-1',
           'source_name': 'self2self.pdf',
           'source_path': 'F:\\research-papers\\2026\\Jan\\else\\kb_chat\\.tmp\\independent-source26\\markdown\\self2self\\self2self.en.md',
           'block_id': 'blk_dbf87c44cfd0_00058',
           'anchor_id': 'eq_00009',
           'anchor_kind': 'equation',
           'heading_path': 'Self2Self With Dropout: Learning Self-Supervised Denoising From Single Image / 3. Main '
                           'Body / 3.2. Training Scheme',
           'page_start': 4,
           'page_end': 4,
           'evidence_quote': '**Proposition 1.** Assume the noise components are independent and of zero mean. The '
                             'expectation of the loss function (7) with respect to noise is the same as that of\n'
                             '$$\n'
                             '\\sum_{m=1}^M \\|\\mathcal{F}_{\\boldsymbol{\\theta}}(\\widehat{\\boldsymbol{y}}_m) - '
                             '\\boldsymbol{x}\\|_{\\boldsymbol{b}_m}^2 + \\sum_{m=1}^M '
                             '\\|\\boldsymbol{\\sigma}\\|_{\\boldsymbol{b}_m}^2, \\tag{8}\n'
                             '$$',
           'evidence_source': 'verified_source_excerpt',
           'binding_status': 'grounded',
           'citation_route': 'system_a',
           'answer_claim': '命题1的前提是“噪声分量独立且零均值”，在此前提下损失函数(7)对噪声的期望等于式(8)的期望 。',
           'citation_plan_slot': True},
          {'num': 2,
           'anchor': 'kb-cite-41271e77d0-1',
           'source_name': 'self2self.pdf',
           'source_path': 'F:\\research-papers\\2026\\Jan\\else\\kb_chat\\.tmp\\independent-source26\\markdown\\self2self\\self2self.en.md',
           'block_id': 'blk_dbf87c44cfd0_00058',
           'anchor_id': 'eq_00009',
           'anchor_kind': 'equation',
           'heading_path': 'Self2Self With Dropout: Learning Self-Supervised Denoising From Single Image / 3. Main '
                           'Body / 3.2. Training Scheme',
           'page_start': 4,
           'page_end': 4,
           'evidence_quote': 'Assume the noise components are independent and of zero mean.',
           'evidence_source': 'verified_source_excerpt',
           'binding_status': 'grounded',
           'citation_route': 'system_a',
           'answer_claim': '已核对的原文要点：命题假设噪声分量独立且零均值 。"',
           'citation_plan_slot': True,
           'citation_plan_evidence_selection_reason': 'prompt_contract_block'},
          {'num': 1,
           'anchor': 'kb-cite-61325b1999-2',
           'source_name': 'noisier2noise.pdf',
           'source_path': 'F:\\research-papers\\2026\\Jan\\else\\kb_chat\\.tmp\\independent-source26\\markdown\\noisier2noise\\noisier2noise.en.md',
           'block_id': 'blk_81086e790000_00016',
           'anchor_id': 'p_00011',
           'anchor_kind': 'paragraph',
           'heading_path': 'Noisier2Noise: Learning to Denoise from Unpaired Noisy Data / 2. Related Work',
           'page_start': 2,
           'page_end': 2,
           'evidence_quote': '• Our method is applicable to both pixel-wise i.i.d. white noise and spatially '
                             'correlated noise.',
           'evidence_source': 'verified_source_excerpt',
           'binding_status': 'grounded',
           'citation_route': 'system_a',
           'answer_claim': 'Noisier2Noise 的“可处理空间相关噪声”并不要求同一幅图内的噪声分量独立，因此两者可以并存 。',
           'citation_plan_slot': True,
           'citation_plan_evidence_selection_reason': 'prompt_contract_block'},
          {'num': 1,
           'anchor': 'kb-cite-145b99b5a6-1',
           'source_name': 'noisier2noise.pdf',
           'source_path': 'F:\\research-papers\\2026\\Jan\\else\\kb_chat\\.tmp\\independent-source26\\markdown\\noisier2noise\\noisier2noise.en.md',
           'block_id': 'blk_81086e790000_00013',
           'anchor_id': 'p_00008',
           'anchor_kind': 'paragraph',
           'heading_path': 'Noisier2Noise: Learning to Denoise from Unpaired Noisy Data / 2. Related Work',
           'page_start': 2,
           'page_end': 2,
           'evidence_quote': 'Our method of augmenting training images with additional noise is similar to the method '
                             'of [6], who propose to learn to a network which can be iteratively applied to a noisy '
                             'image, each time moving it closer to the manifold of clean images. [17] also make use of '
                             'additional synthetic noise for their network inputs, but propose to train a new network '
                             'for every image to be denoised. Our work builds most directly upon the approaches of '
                             'Noise2Noise, Noise2Void and Noise2Self. Like Noise2Void and Noise2Self, we remove the '
                             'requirement of paired noisy training data (as is needed in Noise2Noise). We also allow '
                             'spatially correlated noise models, which are problematic for Noise2Void and Noise2Self. '
                             'On the other hand, we require the ability to sample from the noise distribution, which '
                             'the three aforementioned methods do not. The main contributions of our paper are as '
                             'follows:',
           'evidence_source': 'verified_source_excerpt',
           'binding_status': 'grounded',
           'citation_route': 'system_a',
           'answer_claim': 'Like Noise2Void and Noise2Self, we remove the requirement of paired noisy training data '
                           '(as is needed in Noise2Noise) .',
           'citation_plan_slot': True},
          {'num': 1,
           'anchor': 'kb-cite-8bd0e32aad-2',
           'source_name': 'noisier2noise.pdf',
           'source_path': 'F:\\research-papers\\2026\\Jan\\else\\kb_chat\\.tmp\\independent-source26\\markdown\\noisier2noise\\noisier2noise.en.md',
           'block_id': 'blk_81086e790000_00013',
           'anchor_id': 'p_00008',
           'anchor_kind': 'paragraph',
           'heading_path': 'Noisier2Noise: Learning to Denoise from Unpaired Noisy Data / 2. Related Work',
           'page_start': 2,
           'page_end': 2,
           'evidence_quote': 'Our method of augmenting training images with additional noise is similar to the method '
                             'of [6], who propose to learn to a network which can be iteratively applied to a noisy '
                             'image, each time moving it closer to the manifold of clean images. [17] also make use of '
                             'additional synthetic noise for their network inputs, but propose to train a new network '
                             'for every image to be denoised. Our work builds most directly upon the approaches of '
                             'Noise2Noise, Noise2Void and Noise2Self.',
           'evidence_source': 'verified_source_excerpt',
           'binding_status': 'grounded',
           'citation_route': 'system_a',
           'answer_claim': 'also make use of additional synthetic noise for their network inputs, but propose to train '
                           'a new network for every image to be denoised .',
           'citation_plan_slot': True},
          {'num': 1,
           'anchor': 'kb-cite-d4bd72a2cb-2',
           'source_name': 'noisier2noise.pdf',
           'source_path': 'F:\\research-papers\\2026\\Jan\\else\\kb_chat\\.tmp\\independent-source26\\markdown\\noisier2noise\\noisier2noise.en.md',
           'block_id': 'blk_81086e790000_00038',
           'anchor_id': 'p_00028',
           'anchor_kind': 'paragraph',
           'heading_path': 'Noisier2Noise: Learning to Denoise from Unpaired Noisy Data / 3. Method / 3.2. '
                           'Noisier2Noise',
           'page_start': 3,
           'page_end': 3,
           'evidence_quote': 'Recall that M and N are i.i.d. and therefore and thus have the same expectation given Z,',
           'evidence_source': 'verified_source_excerpt',
           'binding_status': 'grounded',
           'citation_route': 'system_a',
           'answer_claim': '已核对的原文要点："Recall that M and N are i.i.d. and therefore and thus have the same expectation '
                           'given Z," .',
           'citation_plan_slot': True}]}


NOISE_ROLES = 'In the context of image denoising, this means that we can recover an estimate of a clean image given a noisy one by an analogous process in which X + N is the original noisy image, and M is a synthetic sample from the same noise distribution.'
PAIR_QUESTION = '比较两篇自己的理论条件：Self2Self 命题1要求噪声分量独立且零均值，而 Noisier2Noise 可处理空间相关噪声，这是否矛盾？请区分同一幅图内分量的关系与额外生成噪声的关系，分别给出原文依据。'
