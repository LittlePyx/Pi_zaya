from __future__ import annotations

import re
from kb.citation_sentences import citation_sentence_spans
from kb.explicit_premise_relations import mislabeled_noisy_target


def prune_unverified_scope_assertions(answer: str, citation_plan: dict | None) -> str:
    """Discard unsafe extra scope claims; never supply a missing source premise."""
    sources=' '.join(str(s.get(k) or '') for s in (citation_plan or {}).get('slots',[]) if isinstance(s,dict) for k in ('source_name','source_path'))
    self_scope=bool(re.search(r'\bNoise2Self\b',sources,re.I))
    noisier_scope=bool(re.search(r'\bNoisier2Noise\b',sources,re.I))
    dropout_scope=bool(re.search(r'\bSelf2Self\b',sources,re.I))
    pair_scope=bool(re.search(r'\bNoise2Noise\b',sources,re.I) and re.search(r'\bNoise2Void\b',sources,re.I))
    if not (self_scope or noisier_scope or dropout_scope or pair_scope):
        return answer
    kept=[]
    for a,b in citation_sentence_spans(answer):
        part=answer[a:b]
        wrong_measurement=self_scope and re.search(r'not\s+independence\s+of\s+(?:the\s+)?components\s+within\s+(?:a\s+)?single\s+measurement',part,re.I)
        target_change=noisier_scope and re.search(r'remov\w*[^.;\n]{0,60}correction[^.;\n]{0,240}chang\w*[^.;\n]{0,160}(?:training\s+target|network[^.;\n]{0,45}asked\s+to\s+output)',part,re.I)
        orphan_target=noisier_scope and re.match(r'\s*it\s+is\s+the\s+singly[- ]noisy\s+realization',part,re.I) and not re.search(r'\btraining\s+target\b',answer[:a].split('\n')[-1],re.I)
        unconditional_correlation=self_scope and re.search(r'若噪声[^。；\n]{0,50}存在相关[^。；\n]{0,35}前提就不满足',part) and not re.search(r'给定|条件|conditional|given',part,re.I)
        constant_content=pair_scope and re.search(r'单张噪声图像[^。；\n]{0,150}也不满足其内容恒定假设',part)
        unsupported_dropout=False
        if dropout_scope and re.search(r'Bernoulli|伯努利',part,re.I) and re.search(r'dropout',part,re.I) and re.search(r'可视为|看作|viewed\s+as|equivalent',part,re.I):
            from kb.n2n_target_condition import _verified_block
            from kb.explicit_source_predicates import _specific_relation_covered
            supplied=[]
            for slot in (citation_plan or {}).get('slots',[]):
                if not isinstance(slot,dict) or not re.search(r'\bSelf2Self\b',str(slot.get('source_name') or slot.get('source_path') or ''),re.I):
                    continue
                for row in [slot,*(slot.get('direct_source_evidence') or [])]:
                    quote=str(row.get('evidence_quote') or row.get('text') or '')
                    if quote and _verified_block(str(slot.get('source_path') or ''),{**row,'text':quote}):
                        supplied.append(quote)
            unsupported_dropout=not any(_specific_relation_covered(part,quote) for quote in supplied)
        if not (wrong_measurement or target_change or unsupported_dropout or orphan_target or unconditional_correlation or constant_content or (noisier_scope and mislabeled_noisy_target(part))):
            kept.append(part)
    answer=''.join(kept)
    if not self_scope or re.search(r'J\s*[- ]?\s*(?:invariant|不变)',answer.replace('$',''),re.I):
        return answer
    def identity(part: str) -> bool:
        compact=re.sub(r'\s+','',part)
        return '$$' in part and all(term in compact for term in ('f(x)-x','f(x)-y','x-y'))
    parts=re.split(r'\n\s*\n',answer)
    asserted=any(re.search(r'under\s+these\s+conditions[^.\n]{0,100}identity|minimiz\w*[^.\n]{0,150}equivalent|最小化[^。\n]{0,80}等价',p,re.I) for p in parts)
    if not asserted or not any(identity(p) for p in parts):
        return answer
    result=[];dropped_math=False
    for part in parts:
        if identity(part):
            dropped_math=True;continue
        if dropped_math and re.match(r'\s*(?:原文等式\s*/\s*)?Source\s+equation\b',part,re.I):
            dropped_math=False;continue
        dropped_math=False
        if re.search(r'under\s+these\s+conditions[^.\n]{0,100}identity|minimiz\w*[^.\n]{0,150}equivalent|最小化[^。\n]{0,80}等价',part,re.I):
            continue
        result.append(part)
    return '\n\n'.join(result).strip()
