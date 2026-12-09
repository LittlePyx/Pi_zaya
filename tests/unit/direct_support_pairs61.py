from __future__ import annotations


NEGATIVE = [{'name': 'dropout_phase_effect',
  'dataset': 'new14',
  'mode': 'bm25',
  'id': 's2s-test-dropout',
  'claim': '作者明确让 dropout 同时用于训练和测试：论文指出，在只用一张含噪图像训练去噪神经网络时，“在训练和测试中都使用 dropout”对提升性能非常有效 。',
  'quote': '*In last few years, supervised deep learning has emerged as one powerful tool for image '
           'denoising, which trains a denoising network over an external dataset of noisy/clean image pairs. '
           'However, the requirement on a high-quality training dataset limits the broad applicability of '
           'the denoising networks. Recently, there have been a few works that allow training a denoising '
           'network on the set of external noisy images only. Taking one step further, this paper proposes a '
           'self-supervised learning method which only uses the input noisy image itself for training. In '
           'the proposed method, the network is trained with dropout on the pairs of Bernoulli-sampled '
           'instances of the input image, and the result is estimated by averaging the predictions generated '
           'from multiple instances of the trained model with dropout. The experiments show that the '
           'proposed method not only significantly outperforms existing single-image learning or '
           'non-learning methods, but also is competitive to the denoising networks trained on external '
           'datasets.*',
  'heading': 'Self2Self With Dropout: Learning Self-Supervised Denoising From Single Image / Abstract',
  'source': 'self2self.pdf',
  'proof': {},
  'supports60': True},
 {'name': 'masked_input_target_roles',
  'dataset': 'new14',
  'mode': 'bm25',
  'id': 's2s-loss-mask',
  'claim': 'So $\\widehat{\\boldsymbol{y}} m$ is the network input (pixels kept by the mask) and '
           '$\\overline{\\boldsymbol{y}} m$ is the target (pixels removed by the mask) .',
  'quote': 'It can be seen that the loss of each pair is measured only on those pixels that are masked by '
           '$\\boldsymbol{b}_m$. As the masked pixels are randomly selected using a Bernoulli process, the '
           'summation of the loss over all pairs measures the difference over all image pixels.',
  'heading': 'Self2Self With Dropout: Learning Self-Supervised Denoising From Single Image / 3. Main Body / '
             '3.2. Training Scheme',
  'source': 'self2self.pdf',
  'proof': {'citation_plan_evidence_selection_reason': 'prompt_contract_block',
            'primary_block_id': 'blk_dbf87c44cfd0_00056',
            'primary_anchor_id': 'p_00034',
            'page_start': 4},
  'supports60': True},
 {'name': 'extra_training_roles',
  'dataset': 'new14',
  'mode': 'bm25',
  'id': 'noisier-output-correction',
  'claim': 'In words: the network takes the doubly-noisy image $Z$ as input and is trained to predict the '
           'singly-noisy image $Y$.',
  'quote': 'We can therefore recover an estimate of the clean image by doubling our network’s output and '
           'subtracting its input.',
  'heading': 'Noisier2Noise: Learning to Denoise from Unpaired Noisy Data / 3. Method / 3.2. Noisier2Noise',
  'source': 'noisier2noise.pdf',
  'proof': {'citation_plan_evidence_selection_reason': 'prompt_contract_block',
            'primary_block_id': 'blk_81086e790000_00044',
            'primary_anchor_id': 'p_00030',
            'page_start': 3},
  'supports60': True},
 {'name': 'structured_noise_scope',
  'dataset': 'new14',
  'mode': 'bm25',
  'id': 'noisier-correlated-noise',
  'claim': '摘要也说明其适用于包括空间结构噪声在内的多种噪声模型 。',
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
            'page_start': 3},
  'supports60': True},
 {'name': 'per_image_other_method',
  'dataset': 'new14',
  'mode': 'bm25',
  'id': 'noisier-correlated-noise',
  'claim': 'also make use of additional synthetic noise for their network inputs, but propose to train a new '
           'network for every image to be denoised .',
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
            'page_start': 3},
  'supports60': True},
 {'name': 'known_model_prior',
  'dataset': 'new14',
  'mode': 'bm25',
  'id': 'pair-training-requirements',
  'claim': "whereas Noisier2Noise's training signal comes from adding a fresh noise sample drawn from a "
           'known model to the observed noisy image .',
  'quote': 'Our training procedure is as follows. Given Y , we create a noisier version, Z ≜ Y + M = X + N + '
           'M . We then train the network to predict Y given Z as input, using a pixel-wise L 2 loss '
           'function and standard stochastic gradient descent. Let f ( · ; θ ) be the neural network '
           'parameterized by θ . Our training process seeks to perform the following minimization:',
  'heading': 'Noisier2Noise: Learning to Denoise from Unpaired Noisy Data / 3. Method / 3.2. Noisier2Noise',
  'source': 'noisier2noise.pdf',
  'proof': {'citation_plan_evidence_selection_reason': 'prompt_contract_block',
            'primary_block_id': 'blk_81086e790000_00032',
            'primary_anchor_id': 'p_00023',
            'page_start': 3},
  'supports60': True},
 {'name': 'both_paper_reading_route',
  'dataset': 'new14',
  'mode': 'bm25',
  'id': 'pair-noise-independence',
  'claim': '阅读建议 ：核对 Self2Self 命题1前后对 $\\boldsymbol{n}$ 的定义（确认其指单幅图内噪声分量），以及 Noisier2Noise 第 3.1 节中 '
           '$M$、$N$、$Z$ 的定义与采样步骤，即可确认两处“独立”指向不同对象 。',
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
            'page_start': 4},
  'supports60': True},
 {'name': 'raw_output_not_clean',
  'dataset': 'new14',
  'mode': 'bm25',
  'id': 'negative-omit-correction',
  'claim': "The network's raw output is not the clean image, and the correction step is part of the "
           'derivation, not an optional add-on .',
  'quote': 'We can therefore recover an estimate of the clean image by doubling our network’s output and '
           'subtracting its input.',
  'heading': 'Noisier2Noise: Learning to Denoise from Unpaired Noisy Data / 3. Method / 3.2. Noisier2Noise',
  'source': 'noisier2noise.pdf',
  'proof': {'citation_plan_evidence_selection_reason': 'prompt_contract_block',
            'primary_block_id': 'blk_81086e790000_00044',
            'primary_anchor_id': 'p_00030',
            'page_start': 3},
  'supports60': True},
 {'name': 'sampling_missing_tail',
  'dataset': 'new14',
  'mode': 'hybrid_local',
  'id': 'noisier-noise-model',
  'claim': '因此，每个训练样本的输入是单次含噪观测 $Y$，外加从已知噪声分布 $\\mathcal{A}$ 中采样的能力（用于得到 $M$） ；',
  'quote': 'We consider a scenario in which we wish to train a neural network to perform image denoising '
           'under a fixed, known noise model. Let $\\mathcal{X}$ be the distribution of natural images, and '
           'let X ∼$\\mathcal{X}$ . We are unable to observe X , but are able to capture a single noisy '
           'realizationY≜ X + N, where N ∼$\\mathcal{A}$ and $\\mathcal{A}$ is a known noise distribution.',
  'heading': 'Noisier2Noise: Learning to Denoise from Unpaired Noisy Data / 3. Method / 3.2. Noisier2Noise',
  'source': 'noisier2noise.pdf',
  'proof': {'citation_plan_evidence_selection_reason': 'prompt_contract_block',
            'primary_block_id': 'blk_81086e790000_00031',
            'primary_anchor_id': 'p_00022',
            'page_start': 3},
  'supports60': True},
 {'name': 'observability',
  'dataset': 'new14',
  'mode': 'hybrid_local',
  'id': 'noisier-input-target',
  'claim': 'the paper describes it as unseen by the method, while the singly-noisy realization is the '
           'training target and the doubly-noisy realization is the network input .',
  'quote': 'Our training procedure is as follows. Given Y , we create a noisier version, Z ≜ Y + M = X + N + '
           'M . We then train the network to predict Y given Z as input, using a pixel-wise L 2 loss '
           'function and standard stochastic gradient descent. Let f ( · ; θ ) be the neural network '
           'parameterized by θ . Our training process seeks to perform the following minimization:',
  'heading': 'Noisier2Noise: Learning to Denoise from Unpaired Noisy Data / 3. Method / 3.2. Noisier2Noise',
  'source': 'noisier2noise.pdf',
  'proof': {'citation_plan_evidence_selection_reason': 'prompt_contract_block',
            'primary_block_id': 'blk_81086e790000_00032',
            'primary_anchor_id': 'p_00023',
            'page_start': 3},
  'supports60': True},
 {'name': 'independent_noise_addition',
  'dataset': 'new14',
  'mode': 'hybrid_local',
  'id': 'pair-training-requirements',
  'claim': "whereas Noisier2Noise's comes from adding an independent noise draw from the assumed model to "
           'form the input and using the original noisy image as the target .',
  'quote': 'We consider a scenario in which we wish to train a neural network to perform image denoising '
           'under a fixed, known noise model. Let $\\mathcal{X}$ be the distribution of natural images, and '
           'let X ∼$\\mathcal{X}$ . We are unable to observe X , but are able to capture a single noisy '
           'realizationY≜ X + N, where N ∼$\\mathcal{A}$ and $\\mathcal{A}$ is a known noise distribution. '
           'Because $\\mathcal{A}$ is known, we can draw an additional synthetic noise sample $M '
           '∼\\mathcal{A} .$',
  'heading': 'Noisier2Noise: Learning to Denoise from Unpaired Noisy Data / 3. Method / 3.2. Noisier2Noise',
  'source': 'noisier2noise.pdf',
  'proof': {},
  'supports60': True},
 {'name': 'both_paper_reading_route_hybrid',
  'dataset': 'new14',
  'mode': 'hybrid_local',
  'id': 'pair-noise-independence',
  'claim': '阅读建议 ：核对 Self2Self 命题1 前后对 $\\boldsymbol{n}$ 的定义（第 3.2 节），以及 Noisier2Noise 第 3.1 节中 $M$、$N$、$Z$ '
           '的定义，确认“独立”各自指向的变量 。',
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
            'page_start': 4},
  'supports60': True},
 {'name': 'conditional_estimate_route',
  'dataset': 'new14',
  'mode': 'hybrid_local',
  'id': 'negative-omit-correction',
  'claim': "Check Section 3.2 for the derivation linking the network's expected output to $E[Y \\mid Z]$ and "
           'then to $E[X \\mid Z]$;',
  'quote': 'We can therefore recover an estimate of the clean image by doubling our network’s output and '
           'subtracting its input.',
  'heading': 'Noisier2Noise: Learning to Denoise from Unpaired Noisy Data / 3. Method / 3.2. Noisier2Noise',
  'source': 'noisier2noise.pdf',
  'proof': {'citation_plan_evidence_selection_reason': 'prompt_contract_block',
            'primary_block_id': 'blk_81086e790000_00044',
            'primary_anchor_id': 'p_00030',
            'page_start': 3},
  'supports60': True},
 {'name': 'correction_training_object',
  'dataset': 'new14',
  'mode': 'hybrid_local',
  'id': 'negative-omit-correction',
  'claim': 'the correction step is where that second relation is applied, so it cannot be dropped without '
           'changing what the network is trained to estimate .',
  'quote': 'Note that without our correction step, the raw output of the network is still noisy.',
  'heading': 'Noisier2Noise: Learning to Denoise from Unpaired Noisy Data / 3. Method / 3.2. Noisier2Noise',
  'source': 'noisier2noise.pdf',
  'proof': {},
  'supports60': True},
 {'name': 'observation_mean_premise',
  'dataset': 'original24',
  'mode': 'bm25',
  'id': 'n2n-targets',
  'claim': '阅读建议： 注意区分两个层面——L2 损失保证“期望匹配即可”是数学性质，而“带噪观测的期望等于干净目标”是具体任务的前提假设 ；',
  'quote': 'Our observation is that for certain problems this tendency has an unexpected benefit. A trivial, '
           'and, at first sight, useless, property of L 2 minimization is that on expectation, the estimate '
           'remains unchanged if we replace the targets with random numbers whose expectations match the '
           'targets. This is easy to see: Equation ( 3 ) holds, no matter what particular distribution the y '
           's are drawn from. Consequently, the We now experimentally study the practical properties of '
           'noisy-target training and identify various cases where clean targets are not needed. We start '
           'with standard, simple noise distributions in Sections 3.1 and 3.2 , and continue to the much '
           'harder, analytically intractable Monte Carlo noise in image synthesis in Section 3.3 . In '
           'Section 3.4 , we observe that image reconstruction from sub-Nyquist spectral samplings in '
           'magnetic resonance imaging (MRI) can be learned from corrupted observations only. optimal '
           'network parameters\\thetaof Equation(5)also remain unchanged, if input-conditioned target '
           'distributions p ( y | x ) are replaced with arbitrary distributions that have the same '
           'conditional expected values. This implies that we can, in principle, corrupt the training '
           'targets of a neural network with zero-mean noise without changing what the network learns. '
           'Combining this with the corrupted inputs from Equation 1 , we are left with the empirical risk '
           'minimization task',
  'heading': 'Noise2Noise: Learning Image Restoration without Clean Data / 3. Practical experiments',
  'source': 'noise2noise.pdf',
  'proof': {},
  'supports60': True},
 {'name': 'conditional_mean_is_not_independence',
  'dataset': 'original24',
  'mode': 'bm25',
  'id': 'n2n-corruption-model',
  'claim': 'In words: the replacement target distribution must preserve the conditional expectation of the '
           'original targets (for L2-style training), i.e., the noise added to the targets must be zero-mean '
           'and independent of the input .',
  'quote': 'Our observation is that for certain problems this tendency has an unexpected benefit. A trivial, '
           'and, at first sight, useless, property of L 2 minimization is that on expectation, the estimate '
           'remains unchanged if we replace the targets with random numbers whose expectations match the '
           'targets. This is easy to see: Equation ( 3 ) holds, no matter what particular distribution the y '
           's are drawn from. Consequently, the We now experimentally study the practical properties of '
           'noisy-target training and identify various cases where clean targets are not needed. We start '
           'with standard, simple noise distributions in Sections 3.1 and 3.2 , and continue to the much '
           'harder, analytically intractable Monte Carlo noise in image synthesis in Section 3.3 . In '
           'Section 3.4 , we observe that image reconstruction from sub-Nyquist spectral samplings in '
           'magnetic resonance imaging (MRI) can be learned from corrupted observations only. optimal '
           'network parameters\\thetaof Equation(5)also remain unchanged, if input-conditioned target '
           'distributions p ( y | x ) are replaced with arbitrary distributions that have the same '
           'conditional expected values. This implies that we can, in principle, corrupt the training '
           'targets of a neural network with zero-mean noise without changing what the network learns. '
           'Combining this with the corrupted inputs from Equation 1 , we are left with the empirical risk '
           'minimization task',
  'heading': 'Noise2Noise: Learning Image Restoration without Clean Data / 3. Practical experiments',
  'source': 'noise2noise.pdf',
  'proof': {},
  'supports60': True},
 {'name': 'conventional_training_requirement',
  'dataset': 'original24',
  'mode': 'bm25',
  'id': 'n2v-training-data',
  'claim': '带噪输入—干净目标的配对：传统判别式去噪方法需要成对的带噪输入与干净目标图像 。',
  'quote': 'Instead, independent pairs of noisy images can be used, in an approach known as N OISE 2N OISE '
           '(N2N). Here, we introduce N OISE 2V OID (N2V), a training scheme that takes this idea one step '
           'further. It does not require noisy image pairs, nor clean target images. Consequently, N2V '
           'allows us to train directly on the body of data to be denoised and can therefore be applied when '
           'other methods cannot. Especially interesting is the application to biomedical im- age data, '
           'where the acquisition of training targets, clean or noisy, is frequently not possible. We '
           'compare the performance of N2V to approaches that have either clean target images and/or noisy '
           'image pairs available.',
  'heading': 'Noise2Void - Learning Denoising from Single Noisy Images / Abstract',
  'source': 'noise2void.pdf',
  'proof': {'citation_plan_evidence_selection_reason': 'prompt_contract_block',
            'primary_block_id': 'blk_70f5d5390748_00006',
            'primary_anchor_id': 'p_00003',
            'page_start': 1},
  'supports60': True},
 {'name': 'blind_spot_implementation',
  'dataset': 'original24',
  'mode': 'bm25',
  'id': 'n2v-identity',
  'claim': 'Rather than building a special architecture, the paper proposes a masking scheme usable with any '
           'standard CNN: the value in the center of each input patch is replaced with a randomly selected '
           "value from the surrounding area, which effectively erases the pixel's value .",
  'quote': 'input pixel x i at its very location. We term this type of network blind-spot network (see '
           'Figure 2b). A blind-spot network can be trained using any of the training schemes described '
           'above. Like with a normal network, we can apply the traditional training or N2N, using a clean '
           'target, or a noisy target respectively. The blindspot network has a little bit less information '
           'available for its predictions, and we can expect its accuracy to be slightly impaired compared '
           'to a normal network. Considering however that only one pixel out of the entire receptive field '
           'is removed, we can assume it to still perform reasonably well. The essential advantage of the '
           'blind-spot architecture is its inability to learn the identity. Let us consider why this is the '
           'case. Since we assume the noise to be pixel-wise independent given the signal (see Eq. 3 ), the '
           'neighboring pixels carry no information about the value of n i . It is thus impossible for the '
           'network to produce an estimate that is better than its a priori expected value (see Eq. 4 ). The '
           'signal however is assumed to contain statistical dependencies (see Eq. 2 ). As a result, the '
           'network can still estimate the signal s i of a pixel by looking at its surroundings. '
           'Consequently, a blind-spot network allows us to extract the input patch and target value from '
           'the same noisy training image. We can train it by minimizing the empirical risk',
  'heading': 'Noise2Void - Learning Denoising from Single Noisy Images / 3 Methods / 3.3 Noise2Noise '
             'Training',
  'source': 'noise2void.pdf',
  'proof': {},
  'supports60': True},
 {'name': 'neighbor_information',
  'dataset': 'original24',
  'mode': 'bm25',
  'id': 'n2v-assumptions',
  'claim': '这两条假设合起来，正是“只看周围位置预测目标位置”可行的前提：周围像素含有信号信息，但不含目标像素噪声的信息 。',
  'quote': 'In this work we make two simple statistical assumptions: ( i ) the signal s is not pixel-wise '
           'independent, ( ii ) the noise n is conditionally pixel-wise independent given the signal s .',
  'heading': 'Noise2Void - Learning Denoising from Single Noisy Images / 1 Introduction',
  'source': 'noise2void.pdf',
  'proof': {'citation_plan_evidence_selection_reason': 'prompt_contract_block',
            'primary_block_id': 'blk_70f5d5390748_00013',
            'primary_anchor_id': 'p_00007',
            'page_start': 2},
  'supports60': True},
 {'name': 'quantified_method_scope',
  'dataset': 'original24',
  'mode': 'bm25',
  'id': 'n2v-blur-boundary',
  'claim': 'In its related-work discussion, the paper notes that most methods it discusses consider not '
           'denoising but the more general task of image restoration, which includes removing perturbations '
           'such as JPEG artifacts or blur .',
  'quote': 'This includes the removal of perturbations such as JPEG artifacts or blur. With N2V we have to '
           'stick to the more narrow task of denoising, as we rely on the fact that multiple noisy '
           'observations can help us to retrieve the true signal [10]. This is not the case for general '
           'perturbations such as blur.',
  'heading': 'Noise2Void - Learning Denoising from Single Noisy Images / 2 Related Work',
  'source': 'noise2void.pdf',
  'proof': {'citation_plan_evidence_selection_reason': 'prompt_aligned_source_sentence',
            'primary_block_id': 'blk_70f5d5390748_00018',
            'primary_anchor_id': 'p_00010',
            'page_start': 2},
  'supports60': True},
 {'name': 'formal_coordinate_exclusion',
  'dataset': 'original24',
  'mode': 'bm25',
  'id': 'n2s-invariance',
  'claim': 'J-invariance requires that the output on the subset J not depend on the input on J. Formally, '
           'for a J-invariant function $f$, the value of $f(x)$ restricted to dimensions in $J$, written '
           '$f(x) J$, does not depend on the value of $x$ restricted to $J$, written $x J$ .',
  'quote': 'we use analytical examples to illustrate how the optimal J -invariant denoising function '
           'approaches the optimal general denoising function as the amount of correlation between features '
           'in the data increases. (1) over J -invariant functions f . Since f has to use information from '
           'outside of each subset of dimensions J to predict the values inside of J , it cannot merely be '
           'the identity.',
  'heading': '1. Introduction / J minimizing ( 1 ) satisfies',
  'source': 'noise2self.pdf',
  'proof': {},
  'supports60': True},
 {'name': 'blind_training_level',
  'dataset': 'original24',
  'mode': 'hybrid_local',
  'id': 'dncnn-tasks',
  'claim': '盲高斯去噪（blind Gaussian denoising）：噪声水平未知的高斯去噪，即模型不针对某个特定噪声水平训练，而是用同一个模型处理未知噪声水平 。',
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
            'page_start': 2},
  'supports60': True},
 {'name': 'conventional_training_form',
  'dataset': 'original24',
  'mode': 'hybrid_local',
  'id': 'n2v-training-data',
  'claim': '噪声输入—干净目标 的配对（传统判别式去噪训练所用的形式） ；',
  'quote': 'Instead, independent pairs of noisy images can be used, in an approach known as N OISE 2N OISE '
           '(N2N). Here, we introduce N OISE 2V OID (N2V), a training scheme that takes this idea one step '
           'further. It does not require noisy image pairs, nor clean target images. Consequently, N2V '
           'allows us to train directly on the body of data to be denoised and can therefore be applied when '
           'other methods cannot. Especially interesting is the application to biomedical im- age data, '
           'where the acquisition of training targets, clean or noisy, is frequently not possible. We '
           'compare the performance of N2V to approaches that have either clean target images and/or noisy '
           'image pairs available.',
  'heading': 'Noise2Void - Learning Denoising from Single Noisy Images / Abstract',
  'source': 'noise2void.pdf',
  'proof': {'citation_plan_evidence_selection_reason': 'prompt_contract_block',
            'primary_block_id': 'blk_70f5d5390748_00006',
            'primary_anchor_id': 'p_00003',
            'page_start': 1},
  'supports60': True},
 {'name': 'any_standard_architecture',
  'dataset': 'original24',
  'mode': 'hybrid_local',
  'id': 'n2v-identity',
  'claim': 'Rather than building a special architecture, the paper proposes a masking scheme usable with any '
           'standard CNN: the value in the center of each input patch is replaced with a randomly selected '
           'value from the surrounding area, and the loss is computed only for the masked blind-spot pixels '
           'while the original unmodified image serves as target .',
  'quote': 'Blind-spot masking scheme used during N OISE 2V OID training. (a) A noisy training image. (b) A '
           'magnified image patch from (a). During N2V training, a randomly selected pixel is chosen (blue '
           'rectangle) and its intensity copied over to create a blind-spot (red and striped square). This '
           'modified image is then used as input image during training. (c) The target patch corresponding '
           'to (b). We use the original input with unmodified values also as target. The loss is only '
           'calculated for the blind-spot pixels we masked in (b).',
  'heading': 'Noise2Void - Learning Denoising from Single Noisy Images / 3 Methods / 3.5 Implementation '
             'Details / Figure 3',
  'source': 'noise2void.pdf',
  'proof': {},
  'supports60': True},
 {'name': 'formal_coordinate_exclusion_hybrid',
  'dataset': 'original24',
  'mode': 'hybrid_local',
  'id': 'n2s-invariance',
  'claim': "Formally, for a subset $J$ of the measurement's dimensions, $f$ is $J$-invariant when the value "
           'of $f(x)$ restricted to dimensions in $J$, written $f(x) J$, does not depend on the value of $x$ '
           'restricted to $J$, written $x J$ .',
  'quote': '(1) over J -invariant functions f . Since f has to use information from outside of each subset '
           'of dimensions J to predict the values inside of J , it cannot merely be the identity.',
  'heading': '1. Introduction / J minimizing ( 1 ) satisfies',
  'source': 'noise2self.pdf',
  'proof': {'citation_plan_evidence_selection_reason': 'prompt_contract_block',
            'primary_block_id': 'blk_541194ce1299_00039',
            'primary_anchor_id': 'p_00029',
            'page_start': 2},
  'supports60': True},
 {'name': 'named_classical_list',
  'dataset': 'original24',
  'mode': 'hybrid_local',
  'id': 'n2s-classical-calibration',
  'claim': '未明确的部分： 检索到的片段只列出了中值滤波、非局部均值、小波滤波这几类，并未说明该框架能否推广到其他传统去噪器，也未给出这些校准实验的具体数值指标 。',
  'quote': 'In this paper, we propose a framework for blind denoising based on self-supervision . We use '
           'groups of features whose noise is independent conditional on the true signal to predict one '
           'another. This allows us to learn denoising functions from single noisy measurements of each '
           'object, with performance close to that of supervised methods. The same approach can also be used '
           'to calibrate traditional image denoising methods such as median filters and non-local means,',
  'heading': '1. Introduction',
  'source': 'noise2self.pdf',
  'proof': {'citation_plan_evidence_selection_reason': 'prompt_contract_block',
            'primary_block_id': 'blk_541194ce1299_00007',
            'primary_anchor_id': 'p_00005',
            'page_start': 1},
  'supports60': True},
 {'name': 'paired_acquisition_attribution',
  'dataset': 'original24',
  'mode': 'hybrid_local',
  'id': 'pair-n2n-n2v-data',
  'claim': 'Noise2Void 的观测要求与对 Noise2Noise 的批评： Noise2Void 论文说明，Noise2Noise '
           '在无法获得真实干净数据时仍可训练去噪网络，但这要求能获取两张内容相同、噪声独立的图像 。',
  'quote': 'Just as N2N, also N2V leverages on the observation that high quality denoising models can be '
           'trained without the availability of clean ground truth data. However, unlike N2N or traditional '
           'training, N2V can also be applied to data for which neither noisy image pairs nor clean target '
           'images are available.',
  'heading': 'Noise2Void - Learning Denoising from Single Noisy Images / 1 Introduction',
  'source': 'noise2void.pdf',
  'proof': {'citation_plan_evidence_selection_reason': 'prompt_contract_block',
            'primary_block_id': 'blk_70f5d5390748_00013',
            'primary_anchor_id': 'p_00007',
            'page_start': 2},
  'supports60': True},
 {'name': 'noise_term_function_constant',
  'dataset': 'new14',
  'mode': 'bm25',
  'id': 's2s-proposition-assumptions',
  'claim': '其中 $\\boldsymbol{\\sigma}(i)$ 表示 $\\boldsymbol{n}(i)$ 的标准差，这一项在式 (8) 中作为与网络 $\\mathcal{F} '
           '{\\boldsymbol{\\theta}}$ 无关的常数项出现 。',
  'quote': 'for arbitrary $\\mathcal{F}_{\\boldsymbol{\\theta}}$, where $\\boldsymbol{\\sigma}(i)$ denotes '
           'the standard deviation of $\\boldsymbol{n}(i)$.',
  'heading': 'Self2Self With Dropout: Learning Self-Supervised Denoising From Single Image / 3. Main Body / '
             '3.2. Training Scheme',
  'source': 'self2self.pdf',
  'proof': {},
  'supports60': True}]


POSITIVE = [{'name': 'actual_phase_effect',
  'claim': '作者明确让 dropout 同时用于训练和测试：论文指出，在只用一张含噪图像训练去噪神经网络时，“在训练和测试中都使用 dropout”对提升性能非常有效 。',
  'quote': 'This paper shows that using dropout in both training and test is very effective on boosting the '
           'performance when training a denoising NN on only an input noisy image. The main reason is that '
           'it can effectively reduce the variance of the prediction.',
  'heading': 'Self2Self With Dropout: Learning Self-Supervised Denoising From Single Image / 1. Introduction '
             '/ 1.1. Aim and Basic Idea',
  'source': 'self2self.pdf',
  'proof': {'citation_plan_evidence_selection_reason': 'prompt_contract_block',
            'primary_block_id': 'blk_dbf87c44cfd0_00026',
            'primary_anchor_id': 'p_00015',
            'page_start': 2}},
 {'name': 'actual_structured_scope',
  'claim': '摘要也说明其适用于包括空间结构噪声在内的多种噪声模型 。',
  'quote': 'Our method requires only a single noisy realization of each training example and a statistical '
           'model of the noise distribution, and is applicable to a wide variety of noise models, including '
           'spatially structured noise.',
  'heading': 'Noisier2Noise: Learning to Denoise from Unpaired Noisy Data / Abstract',
  'source': 'noisier2noise.pdf',
  'proof': {'citation_plan_evidence_selection_reason': 'prompt_contract_block',
            'primary_block_id': 'blk_81086e790000_00005',
            'primary_anchor_id': 'p_00002',
            'page_start': 1}},
 {'name': 'actual_other_method_training',
  'claim': 'also make use of additional synthetic noise for their network inputs, but propose to train a new '
           'network for every image to be denoised .',
  'quote': 'Our method of augmenting training images with additional noise is similar to the method of [6], '
           'who propose to learn to a network which can be iteratively applied to a noisy image, each time '
           'moving it closer to the manifold of clean images. [17] also make use of additional synthetic '
           'noise for their network inputs, but propose to train a new network for every image to be '
           'denoised. Our work builds most directly upon the approaches of Noise2Noise, Noise2Void and '
           'Noise2Self. Like Noise2Void and Noise2Self, we remove the requirement of paired noisy training '
           'data (as is needed in Noise2Noise). We also allow spatially correlated noise models, which are '
           'problematic for Noise2Void and Noise2Self. On the other hand, we require the ability to sample '
           'from the noise distribution, which the three aforementioned methods do not. The main '
           'contributions of our paper are as follows:',
  'heading': 'Noisier2Noise: Learning to Denoise from Unpaired Noisy Data / 2. Related Work',
  'source': 'noisier2noise.pdf',
  'proof': {'citation_plan_evidence_selection_reason': 'prompt_contract_block',
            'primary_block_id': 'blk_81086e790000_00013',
            'primary_anchor_id': 'p_00008',
            'page_start': 2}},
 {'name': 'actual_conventional_training',
  'claim': '带噪输入—干净目标的配对：传统判别式去噪方法需要成对的带噪输入与干净目标图像 。',
  'quote': 'The field of image denoising is currently dominated by discriminative deep learning methods that '
           'are trained on pairs of noisy input and clean target images. Recently it has been shown that '
           'such methods can also be trained without clean targets. Instead, independent pairs of noisy '
           'images can be used, in an approach known as N OISE 2N OISE (N2N). Here, we introduce N OISE 2V '
           'OID (N2V), a training scheme that takes this idea one step further. It does not require noisy '
           'image pairs, nor clean target images. Consequently, N2V allows us to train directly on the body '
           'of data to be denoised and can therefore be applied when other methods cannot. Especially '
           'interesting is the application to biomedical im- age data, where the acquisition of training '
           'targets, clean or noisy, is frequently not possible. We compare the performance of N2V to '
           'approaches that have either clean target images and/or noisy image pairs available. Intuitively, '
           'N2V cannot be expected to outperform methods that have more information available during '
           'training. Still, we observe that the denoising performance of N OISE 2V OID drops in moderation '
           'and compares favorably to training-free denoising methods.',
  'heading': 'Noise2Void - Learning Denoising from Single Noisy Images / Abstract',
  'source': 'noise2void.pdf',
  'proof': {'citation_plan_evidence_selection_reason': 'prompt_contract_block',
            'primary_block_id': 'blk_70f5d5390748_00006',
            'primary_anchor_id': 'p_00003',
            'page_start': 1}},
 {'name': 'actual_coordinate_definition',
  'claim': 'J-invariance requires that the output on the subset J not depend on the input on J. Formally, '
           'for a J-invariant function $f$, the value of $f(x)$ restricted to dimensions in $J$, written '
           '$f(x) J$, does not depend on the value of $x$ restricted to $J$, written $x J$ .',
  'quote': '(a) The box represents the dimensions of the measurement x. J is a subset of the dimensions, and '
           'f is a J-invariant function: it has the property that the value of f(x) restricted to dimensions '
           'in J, f(x)J, does not depend on the value of x restricted to J, xJ. This enables '
           'self-supervision when the noise in the data is conditionally independent between sets of '
           'dimensions.',
  'heading': '1. Introduction / Figure 1',
  'source': 'noise2self.pdf',
  'proof': {'citation_plan_evidence_selection_reason': 'prompt_contract_block',
            'primary_block_id': 'blk_541194ce1299_00010',
            'primary_anchor_id': 'p_00007',
            'page_start': 2}},
 {'name': 'actual_quantified_method_lead',
  'claim': 'In its related-work discussion, the paper notes that most methods it discusses consider not '
           'denoising but the more general task of image restoration, which includes removing perturbations '
           'such as JPEG artifacts or blur .',
  'quote': 'Most methods we will discuss here consider not the denoising task as mentioned above, but '
           'instead the more general task of image restoration. This includes the removal of perturbations '
           'such as JPEG artifacts or blur. With N2V we have to stick to the more narrow task of denoising, '
           'as we rely on the fact that multiple noisy observations can help us to retrieve the true signal '
           '[10]. This is not the case for general perturbations such as blur. We see N2V at the '
           'intersection of multiple methodological categories. We will briefly discuss the most relevant '
           'works in each of them. Note that N2N is omitted here, as it has been discussed above.',
  'heading': 'Noise2Void - Learning Denoising from Single Noisy Images / 2 Related Work',
  'source': 'noise2void.pdf',
  'proof': {'citation_plan_evidence_selection_reason': 'prompt_contract_block',
            'primary_block_id': 'blk_70f5d5390748_00018',
            'primary_anchor_id': 'p_00010',
            'page_start': 2}},
 {'name': 'actual_neighbor_relation',
  'claim': '这两条假设合起来，正是“只看周围位置预测目标位置”可行的前提：周围像素含有信号信息，但不含目标像素噪声的信息 。',
  'quote': 'input pixel x i at its very location. We term this type of network blind-spot network (see '
           'Figure 2b). A blind-spot network can be trained using any of the training schemes described '
           'above. Like with a normal network, we can apply the traditional training or N2N, using a clean '
           'target, or a noisy target respectively. The blindspot network has a little bit less information '
           'available for its predictions, and we can expect its accuracy to be slightly impaired compared '
           'to a normal network. Considering however that only one pixel out of the entire receptive field '
           'is removed, we can assume it to still perform reasonably well. The essential advantage of the '
           'blind-spot architecture is its inability to learn the identity. Let us consider why this is the '
           'case. Since we assume the noise to be pixel-wise independent given the signal (see Eq. 3 ), the '
           'neighboring pixels carry no information about the value of n i . It is thus impossible for the '
           'network to produce an estimate that is better than its a priori expected value (see Eq. 4 ). The '
           'signal however is assumed to contain statistical dependencies (see Eq. 2 ). As a result, the '
           'network can still estimate the signal s i of a pixel by looking at its surroundings. '
           'Consequently, a blind-spot network allows us to extract the input patch and target value from '
           'the same noisy training image. We can train it by minimizing the empirical risk',
  'heading': 'Noise2Void - Learning Denoising from Single Noisy Images / 3 Methods / 3.3 Noise2Noise '
             'Training',
  'source': 'noise2void.pdf',
  'proof': {'citation_plan_evidence_selection_reason': 'prompt_contract_block',
            'primary_block_id': 'blk_70f5d5390748_00067',
            'primary_anchor_id': 'p_00039',
            'page_start': 5}},
 {'name': 'actual_sampling',
  'claim': '该方法需要能够从已知噪声分布中采样。',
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
 {'name': 'actual_raw_still_noisy',
  'claim': 'Without the correction step, the raw output of the network is still noisy.',
  'quote': 'Note that without our correction step, the raw output of the network is still noisy.',
  'heading': 'Noisier2Noise: Learning to Denoise from Unpaired Noisy Data / 3. Method / 3.2. Noisier2Noise',
  'source': 'noisier2noise.pdf',
  'proof': {'citation_plan_evidence_selection_reason': 'prompt_contract_block',
            'primary_block_id': 'blk_81086e790000_00053',
            'primary_anchor_id': 'p_00036',
            'page_start': 4}},
 {'name': 'actual_training_roles',
  'claim': 'The network is trained to predict Y given Z as input.',
  'quote': 'Our training procedure is as follows. Given Y , we create a noisier version, Z ≜ Y + M = X + N + '
           'M . We then train the network to predict Y given Z as input, using a pixel-wise L 2 loss '
           'function and standard stochastic gradient descent. Let f ( · ; θ ) be the neural network '
           'parameterized by θ . Our training process seeks to perform the following minimization:',
  'heading': 'Noisier2Noise: Learning to Denoise from Unpaired Noisy Data / 3. Method / 3.2. Noisier2Noise',
  'source': 'noisier2noise.pdf',
  'proof': {'citation_plan_evidence_selection_reason': 'prompt_contract_block',
            'primary_block_id': 'blk_81086e790000_00032',
            'primary_anchor_id': 'p_00023',
            'page_start': 3}},
 {'name': 'actual_mean_requirement',
  'claim': 'The input-conditioned target distributions must have the same conditional expected values.',
  'quote': 'Our observation is that for certain problems this tendency has an unexpected benefit. A trivial, '
           'and, at first sight, useless, property of L 2 minimization is that on expectation, the estimate '
           'remains unchanged if we replace the targets with random numbers whose expectations match the '
           'targets. This is easy to see: Equation ( 3 ) holds, no matter what particular distribution the y '
           's are drawn from. Consequently, the We now experimentally study the practical properties of '
           'noisy-target training and identify various cases where clean targets are not needed. We start '
           'with standard, simple noise distributions in Sections 3.1 and 3.2 , and continue to the much '
           'harder, analytically intractable Monte Carlo noise in image synthesis in Section 3.3 . In '
           'Section 3.4 , we observe that image reconstruction from sub-Nyquist spectral samplings in '
           'magnetic resonance imaging (MRI) can be learned from corrupted observations only. optimal '
           'network parameters\\thetaof Equation(5)also remain unchanged, if input-conditioned target '
           'distributions p ( y | x ) are replaced with arbitrary distributions that have the same '
           'conditional expected values. This implies that we can, in principle, corrupt the training '
           'targets of a neural network with zero-mean noise without changing what the network learns. '
           'Combining this with the corrupted inputs from Equation 1 , we are left with the empirical risk '
           'minimization task',
  'heading': 'Noise2Noise: Learning Image Restoration without Clean Data / 3. Practical experiments',
  'source': 'noise2noise.pdf',
  'proof': {'citation_plan_evidence_selection_reason': 'prompt_contract_block',
            'primary_block_id': 'blk_cc6630a30b79_00030',
            'primary_anchor_id': 'p_00018',
            'page_start': 2}},
 {'name': 'actual_std_qualifier',
  'claim': 'For arbitrary $\\mathcal{F}_{\\boldsymbol{\\theta}}$, sigma(i) denotes the standard deviation of '
           'n(i).',
  'quote': 'for arbitrary $\\mathcal{F}_{\\boldsymbol{\\theta}}$, where $\\boldsymbol{\\sigma}(i)$ denotes '
           'the standard deviation of $\\boldsymbol{n}(i)$.',
  'heading': 'Self2Self With Dropout: Learning Self-Supervised Denoising From Single Image / 3. Main Body / '
             '3.2. Training Scheme',
  'source': 'self2self.pdf',
  'proof': {'citation_plan_evidence_selection_reason': 'prompt_contract_block',
            'primary_block_id': 'blk_dbf87c44cfd0_00059',
            'primary_anchor_id': 'p_00036',
            'page_start': 4}}]
