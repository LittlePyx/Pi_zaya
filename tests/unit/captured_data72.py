from __future__ import annotations

RAW_CORRECTION = 'In standard Noisier2Noise, the clean estimate is recovered by **doubling the raw network output and subtracting the network input**: the network output (an estimate of $E[Y|Z]$) is doubled, and the input $Z$ is subtracted.\n\nThe paper states the relation as:\n\n$$E[X|Z] = 2E[Y|Z] - Z$$\n\n[[SUPPORT:DOC-1]]\n\nThe paper\'s own summary is that "we can therefore recover an estimate of the clean image by doubling our network\'s output and subtracting its input" [[SUPPORT:DOC-1]]. Here $Z$ is the doubly-noisy input, $Y$ is the singly-noisy training target, and $X$ is the clean image.\n\nThe paper also notes that without this correction step, the raw output of the network is still noisy [[SUPPORT:DOC-1]].'

CORRECTION_QUESTION = 'In standard Noisier2Noise with identically distributed additive noise samples, how is the clean estimate recovered from the raw network output and input? State which quantity is doubled and which is subtracted.'

RECOVERY = 'We can therefore recover an estimate of the clean image by doubling our network’s output and subtracting its input.'

PREDICTION = 'would be to simply subtract M from the input, Z , this is not possible. The best achievable strategy is instead to predict E [ Y | Z ] . We now argue that it is possible to extract an estimate of the clean image, E [ X | Z ] , from an estimate of E [ Y | Z ] . We first note that'

LOSS = 'where $\\|\\cdot\\|_{\\boldsymbol{b}}^2 = \\|(1 - \\boldsymbol{b}) \\odot \\cdot\\|_2^2$. It can be seen that the loss of each pair is measured only on those pixels that are masked by $\\boldsymbol{b}_m$. As the masked pixels are randomly selected using a Bernoulli process, the summation of the loss over all pairs measures the difference over all image pixels.'

IDENTITY = 'Clearly, the Bernoulli sampling we adopt can avoid the convergence of the NN to an identity mapping. Furthermore, training with the pairs of Bernoulli sampled instances $\\{\\widehat{\\boldsymbol{y}}_m, \\overline{\\boldsymbol{y}}_m\\}$ is very related to training with the pairs of a Bernoulli sampled instance $\\widehat{\\boldsymbol{y}}_m$ and the ground truth $\\boldsymbol{x}$, especially when many such pairs are used for training. See the following proposition.'

KNOWN = 'We consider a scenario in which we wish to train a neural network to perform image denoising under a fixed, known noise model. Let $\\mathcal{X}$ be the distribution of natural images, and let X ∼$\\mathcal{X}$ . We are unable to observe X , but are able to capture a single noisy realizationY≜ X + N, where N ∼$\\mathcal{A}$ and $\\mathcal{A}$ is a known noise distribution. Because $\\mathcal{A}$ is known, we can draw an additional synthetic noise sample $M ∼\\mathcal{A} .$'

IID = 'Recall that M and N are i.i.d. and therefore and thus have the same expectation given Z,'

ROLES = 'we can use it to estimate X from X + Z . In the context of image denoising, this means that we can recover an estimate of a clean image given a noisy one by an analogous process in which X + N is the original noisy image, and M is a synthetic sample from the same noise distribution.'

RELATED = 'Our method of augmenting training images with additional noise is similar to the method of [6], who propose to learn to a network which can be iteratively applied to a noisy image, each time moving it closer to the manifold of clean images. [17] also make use of additional synthetic noise for their network inputs, but propose to train a new network for every image to be denoised. Our work builds most directly upon the approaches of Noise2Noise, Noise2Void and Noise2Self. Like Noise2Void and Noise2Self, we remove the requirement of paired noisy training data (as is needed in Noise2Noise). We also allow spatially correlated noise models, which are problematic for Noise2Void and Noise2Self. On the other hand, we require the ability to sample from the noise distribution, which the three aforementioned methods do not. The main contributions of our paper are as follows:'

