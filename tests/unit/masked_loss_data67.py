from __future__ import annotations

CAPTURED = {'answer': 'On the pixels excluded by the Bernoulli mask. In Equation (6), the input is '
           '$\\widehat{\\boldsymbol{y}}_m:= \\boldsymbol{b}_m \\odot \\boldsymbol{y}$ (the kept '
           'pixels) and the target is $\\overline{\\boldsymbol{y}}_m:= (\\mathbf{1} - '
           '\\boldsymbol{b}_m) \\odot \\boldsymbol{y}$ (the masked-out pixels) [1]. The loss in '
           'Equation (7) is then restricted by the weighted norm $\\|\\cdot\\|_{\\boldsymbol{b}}^2 '
           '= \\|(1 - \\boldsymbol{b}) \\odot \\cdot\\|_2^2$, so "the loss of each pair is '
           'measured only on those pixels that are masked by $\\boldsymbol{b}_m$" [1]. Because the '
           'masked pixels are chosen randomly by a Bernoulli process, summing the loss over all '
           'pairs covers all image pixels [1].\n'
           '\n'
           'The paper states that "the Bernoulli sampling we adopt can avoid the convergence of '
           'the NN to an identity mapping" [1].',
 'question': 'In Self2Self Equations (6) and (7), is the training loss measured on visible input '
             'pixels or on pixels excluded by the Bernoulli mask? Explain why this avoids the '
             'identity mapping.',
 'rows': [{'evidence_quote': 'where $\\|\\cdot\\|_{\\boldsymbol{b}}^2 = \\|(1 - \\boldsymbol{b}) '
                             '\\odot \\cdot\\|_2^2$. It can be seen that the loss of each pair is '
                             'measured only on those pixels that are masked by '
                             '$\\boldsymbol{b}_m$. As the masked pixels are randomly selected '
                             'using a Bernoulli process, the summation of the loss over all pairs '
                             'measures the difference over all image pixels.',
           'source_name': 'self2self.pdf',
           'heading_path': 'Self2Self With Dropout: Learning Self-Supervised Denoising From Single '
                           'Image / 3. Main Body / 3.2. Training Scheme',
           'page_start': 4,
           'captured_key': '0'},
          {'evidence_quote': 'where $\\odot$ denotes the element-wise multiplication and '
                             '$\\boldsymbol{b}$ denotes one instance of binary Bernoulli vector '
                             'whose entries are independently sampled from a Bernoulli '
                             'distribution with probability $p \\in (0, 1)$. Then, a set of image '
                             'pairs $\\{(\\widehat{\\boldsymbol{y}}_m, '
                             '\\overline{\\boldsymbol{y}}_m)\\}_{m=1}^M$ is defined as: for each '
                             '$m$,\n'
                             '$$\n'
                             '\\widehat{\\boldsymbol{y}}_m := \\boldsymbol{b}_m \\odot '
                             '\\boldsymbol{y}; \\quad \\overline{\\boldsymbol{y}}_m := '
                             '(\\mathbf{1} - \\boldsymbol{b}_m) \\odot \\boldsymbol{y}. \\tag{6}\n'
                             '$$',
           'source_name': 'self2self.pdf',
           'heading_path': 'Self2Self With Dropout: Learning Self-Supervised Denoising From Single '
                           'Image / 3. Main Body / 3.2. Training Scheme',
           'page_start': 4,
           'captured_key': '1'},
          {'evidence_quote': 'Given such a set of image pairs, the NN '
                             '$\\mathcal{F}_{\\boldsymbol{\\theta}}(\\cdot)$, is trained by '
                             'minimizing the following loss function:\n'
                             '$$\n'
                             '\\min_{\\boldsymbol{\\theta}} \\sum_{m=1}^M '
                             '\\|\\mathcal{F}_{\\boldsymbol{\\theta}}(\\widehat{\\boldsymbol{y}}_m) '
                             '- \\overline{\\boldsymbol{y}}_m\\|_{\\boldsymbol{b}_m}^2, \\tag{7}\n'
                             '$$',
           'source_name': 'self2self.pdf',
           'heading_path': 'Self2Self With Dropout: Learning Self-Supervised Denoising From Single '
                           'Image / 3. Main Body / 3.2. Training Scheme',
           'page_start': 4,
           'captured_key': '2'},
          {'evidence_quote': 'Clearly, the Bernoulli sampling we adopt can avoid the convergence '
                             'of the NN to an identity mapping. Furthermore, training with the '
                             'pairs of Bernoulli sampled instances '
                             '$\\{\\widehat{\\boldsymbol{y}}_m, \\overline{\\boldsymbol{y}}_m\\}$ '
                             'is very related to training with the pairs of a Bernoulli sampled '
                             'instance $\\widehat{\\boldsymbol{y}}_m$ and the ground truth '
                             '$\\boldsymbol{x}$, especially when many such pairs are used for '
                             'training. See the following proposition.',
           'source_name': 'self2self.pdf',
           'heading_path': 'Self2Self With Dropout: Learning Self-Supervised Denoising From Single '
                           'Image / 3. Main Body / 3.2. Training Scheme',
           'page_start': 4,
           'captured_key': '3'}]}
