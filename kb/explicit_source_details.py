from __future__ import annotations

from kb.render_computation_cache import memoize_render_computation
import re
from kb.explicit_source_predicates import explicit_source_predicates_covered,coordinate_input_independence_covered
from kb.explicit_premise_relations import explicit_premises_covered


@memoize_render_computation
def explicit_source_details_covered(claim: str, evidence: str) -> bool:
    """Veto extra operations/statistics that a nearby topic cannot establish."""
    from kb.explicit_recovery_relations import network_recovery_operations_covered
    from kb.explicit_noise_relations import conditional_noise_relation_covered
    if not explicit_premises_covered(claim,evidence) or not conditional_noise_relation_covered(claim, evidence) or not network_recovery_operations_covered(claim, evidence) or not explicit_source_predicates_covered(claim, evidence):
        return False
    if '$$' in claim:
        from kb.theory_evidence import normalized_equation
        displays=re.findall(r'\$\$(.*?)\$\$',claim,re.S)
        if any('=' in math and normalized_equation(math) not in normalized_equation(evidence) for math in displays):
            return False
    phase = r'dropout[^。；;\n]{0,100}(?:训练和测试|训练与测试|both\s+training\s+and\s+test)'
    if re.search(phase, claim, re.I) and re.search(r'有效|提升|boost|effective', claim, re.I):
        if not re.search(r'dropout\s+in\s+both\s+training\s+and\s+test[^.;\n]{0,60}(?:effective|boost)|训练和测试[^。；\n]{0,50}(?:有效|提升)', evidence, re.I):
            return False
    each_image = r'train\w*\s+a\s+new\s+network\s+for\s+every\s+image|每(?:一|个|幅|张)[^。；\n]{0,12}图像[^。；\n]{0,25}(?:单独|重新)训练'
    unseen = r'\bunseen\b|\bunobserved\b|\bunable\s+to\s+observe\b|\bnever\s+sees?\b|无法观测'
    most_methods = r'\bmost\s+(?:of\s+(?:the\s+)?)?methods\b|大多数方法'
    any_cnn = r'\bany\s+standard\s+CNN\b|任意标准卷积网络'
    for relation in (each_image, unseen, most_methods, any_cnn, r'\bwavelet\w*\b|小波'):
        if re.search(relation, claim, re.I) and not re.search(relation, evidence, re.I):
            return False
    neighbor_information = r'周围像素[^。；\n]{0,50}(?:信号信息|噪声的信息)|neighbor\w*\s+pixels[^.;\n]{0,65}(?:carry|contain)[^.;\n]{0,35}information'
    if re.search(neighbor_information, claim, re.I) and not re.search(r'neighbor\w*\s+pixels[^.;\n]{0,65}(?:carry|contain)[^.;\n]{0,35}information|周围像素[^。；\n]{0,50}信息', evidence, re.I):
        return False
    independent_input = r'independent\s+of\s+(?:the\s+)?input|独立于输入|与输入独立'
    if re.search(independent_input, claim, re.I) and not re.search(independent_input, evidence, re.I) and not coordinate_input_independence_covered(claim,evidence):
        return False
    blind_training = r'不针对某个特定噪声水平训练|not\s+train\w*\s+for\s+(?:a\s+)?particular\s+noise\s+level'
    if re.search(blind_training, claim, re.I) and not re.search(r'(?:wide|range|various)[^.;\n]{0,70}noise\s+levels?|noise\s+levels?[^.;\n]{0,70}(?:range|uniform)|不同噪声水平[^。；\n]{0,25}训练', evidence, re.I):
        return False
    conditional_route = r'(?:expected\s+output|estimate)[^.;\n]{0,100}E\s*\[|E\s*\[[^\]]+\][^.;\n]{0,50}E\s*\['
    if re.search(conditional_route, claim.replace('$', ''), re.I) and not re.search(r'(?:E|\\mathbb\{E\})\s*\[', evidence):
        return False
    if re.search(r'correction\s+step[^.;\n]{0,160}what\s+the\s+network\s+is\s+trained\s+to\s+estimate', claim, re.I):
        if not re.search(r'\btrain\w*\b[^.;\n]{0,100}(?:predict|estimate)', evidence, re.I):
            return False
    caution = r'(?:argu\w*|warn\w*|caution\w*)[^.;\n]{0,70}(?:blanket\s+ranking|universal\s+ranking|different\s+assumptions)'
    if re.search(caution,claim,re.I) and not re.search(r'different\s+assumptions|comparison[^.;\n]{0,70}misleading|cannot\s+be\s+expected\s+to\s+outperform',evidence,re.I):
        return False
    if re.search(r'quantitative|table[- ]based|定量|表格',claim,re.I):
        comparison = re.search(r'compar\w*\s+(?:against|with|to)\s+([^.;\n]+)',claim,re.I)
        if comparison:
            names = re.findall(r'\b[A-Z][A-Z0-9]{1,10}\b',comparison[1])
            if any(not re.search(rf'\b{re.escape(name)}\b',evidence) for name in names):
                return False
    structured = r'structured\s+noise|spatially\s+correlated\s+noise|空间(?:相关|结构化?)噪声'
    if re.search(structured,claim,re.I) and not re.search(structured,evidence,re.I):
        return False
    stable_training = r'\bstabl\w*[^.;\n]{0,35}\btrain\w*|\bstabili[sz]\w*[^.;\n]{0,35}\btrain\w*|训练[^。；\n]{0,20}稳定|稳定[^。；\n]{0,20}训练'
    if re.search(stable_training, claim, re.I) and not re.search(stable_training, evidence, re.I):
        return False
    for number, statistic in ((1, r'median|中位数'), (2, r'mean|average|均值|平均')):
        loss = rf'(?<![A-Za-z])L\s*_?\s*\{{?{number}\}}?(?!\d)'
        if re.search(loss, claim, re.I) and re.search(statistic, claim, re.I):
            if not (re.search(loss, evidence, re.I) and re.search(statistic, evidence, re.I)):
                return False
    growth = re.search(r'每(?:增加|增添)一层[^。；\n]{0,50}每边(?:扩大|增加)\s*(\d+)\s*(?:个)?像素', claim)
    if growth:
        slope = re.search(r'\(\s*(\d+)\s*d\s*\+\s*\d+\s*\)', evidence, re.I)
        if slope and int(growth[1]) != int(slope[1]):
            return False
        if not slope and not re.search(re.escape(growth[0]), evidence):
            return False
    twice = r'observe\s+each\s+source\s+image\s+twice|对每个源图像观测两次|每个源图像能被观测两次'
    if re.search(twice, claim, re.I) and not re.search(r'observe\s+each\s+source\s+image\s+twice|观测两次', evidence, re.I):
        return False
    expected_clean = r'(?:expected\s+value\s+of\s+(?:the\s+)?(?:noisy|corrupted)\s+input|(?:the\s+)?(?:noisy|corrupted)\s+input\s*[’\x27]s\s+expected\s+value)[^.;\n]{0,25}(?:equals?|is|equaling)\s+(?:the\s+)?clean\s+(?:signal|target)|(?:带噪|含噪|噪声)输入的期望(?:等于|正是)[^。；\n]{0,15}干净(?:目标|信号)'
    if re.search(expected_clean, claim, re.I) and not re.search(expected_clean + r'|expectation\s+of\s+the\s+corrupted\s+input\s+data\s+is\s+the\s+clean\s+target|unbiased\s+estimator', evidence, re.I):
        return False
    mask_loss = r'loss[^.;\n]{0,65}(?:only|exclusively)[^.;\n]{0,45}masked|损失只在[^。；\n]{0,35}(?:掩蔽|遮蔽|盲点)'
    if re.search(mask_loss, claim, re.I) and not re.search(mask_loss + r'|loss[^.;\n]{0,70}measured\s+only[^.;\n]{0,60}masked', evidence, re.I):
        return False
    replacement = r'replac\w*[^.;\n]{0,60}(?:pixel|intensit|input\s+patch)|(?:pixel|intensity|value\s+(?:at|in)\s+the\s+center)[^.;\n]{0,55}(?:is\s+)?replaced\s+with|(?:强度|像素值)[^。；\n]{0,12}(?:复制|替换)|把[^。；\n]{0,15}(?:强度|像素)[^。；\n]{0,10}(?:复制|替换)'
    positive_replacement = False
    for match in re.finditer(replacement, claim, re.I):
        prefix = re.split(r'[.;。；\n]', claim[:match.start()])[-1][-40:]
        prefix += re.split(r'复制|替换|replac\w*', match[0], maxsplit=1, flags=re.I)[0]
        if not re.search(r'\b(?:not|never|cannot)(?:\s+(?:be|directly|simply)){0,2}\s*$|(?:不能|不会|无法|不可|无需)(?:被|直接|简单地){0,2}\s*$', prefix, re.I):
            positive_replacement = True
    if positive_replacement:
        neighbor = r'neighbor\w*|surrounding|another\s+pixel|other\s+pixel|邻域|邻近|周围|其他像素'
        if not (re.search(neighbor, claim, re.I) and re.search(neighbor, evidence, re.I) and re.search(r'cop\w*|replac\w*|复制|替换', evidence, re.I)):
            return False
    concepts = (r'gene\s+expression|基因表达', r'individual\s+molecules|RNA\s+molecules|单个分子', r'hyperparameters?|超参数', r'numerical\s+issues|数值问题', r'\(?quasi\)?[- ]?\s*static\s+scenes|[（(]?准[）)]?静态')
    if any(re.search(p, claim, re.I) and not re.search(p, evidence, re.I) for p in concepts):
        return False
    # A dependence claim about the loss gap needs that objective, not a
    # nearby figure that merely defines the input/output coordinate subsets.
    gap = r'(?:second\s+term|variance\s+term|噪声方差项|第二项)[^.;。；\n]{0,90}(?:depend|independent|不随|无关|不依赖)'
    gap += r'|\bminimiz\w*[^.;。；\n]{0,90}\b(?:loss|objective)\b|最小化[^。；\n]{0,40}(?:损失|目标函数)'
    gap += r'|\b(?:proposition|theorem|lemma)[^.;。；\n]{0,45}\b(?:yields?|gives?|implies?|establishes?|concludes?)\b[^.;。；\n]{0,35}\b(?:identity|equality)\b|\b(?:term|项)[^.;。；\n]{0,90}\bdoes\s+not\s+depend\s+on\b'
    gap += r'|常数项|\bconstant\s+term\b'
    if re.search(gap, claim, re.I) and not re.search(r'loss|objective|损失|目标函数|E\s*[∥|]|\\(?:sum|min)', evidence, re.I):
        return False
    correspondence = r'(?:sampling|采样)[^.;。；\n]{0,50}(?:dropout|丢弃)[^.;。；\n]{0,30}(?:对应|correspond)|(?:dropout|丢弃)[^.;。；\n]{0,50}(?:sampling|采样)[^.;。；\n]{0,30}(?:对应|correspond)'
    if re.search(correspondence, claim, re.I) and not (re.search(r'Bernoulli|伯努利|sampling|采样', evidence, re.I) and re.search(r'dropout|丢弃', evidence, re.I)):
        return False
    intuition = r'halfway|中间位置|一半位置'
    if re.search(intuition, claim, re.I) and re.search(r'paper|intuit|原文|论文|文中', claim, re.I) and not re.search(intuition, evidence, re.I):
        return False
    if re.search(r'J\s*[- ]?\s*(?:invariant|不变)', claim.replace('$',''), re.I):
        denied = re.search(r'(?:does\s+not\s+depend|不依赖)[^。；;\n]{0,65}(?:complement|补集)[^。；;\n]{0,15}J\s*\^?\s*\{?c', claim, re.I)
        if denied and not re.search(re.escape(denied[0]), evidence):
            return False
    return True
