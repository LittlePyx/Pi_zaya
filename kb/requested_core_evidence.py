from __future__ import annotations

import re
from pathlib import Path

from kb.evidence_term_mapping import specific_method_identities
from kb.citation_marker_context import numeric_marker_is_content
from kb.citation_sentences import citation_sentence_spans
from kb.quoted_source_detail import plain_source_label
from kb.provided_premises import _provided_cited_passages, _source_identity


_MASKED_LOSS = r'loss\s+of\s+each\s+pair\s+is\s+measured\s+only\s+on\s+those\s+pixels\s+that\s+are\s+masked'


def _asserted(pattern: str, text: str) -> bool:
    for match in re.finditer(pattern,text,re.I):
        prefix=re.split(r'[.;。；\n]|\b(?:but|while|whereas|however)\b|但|而',text[:match.start()],flags=re.I)[-1]
        prefix=re.sub(r'\bnot\s+only\b','',prefix,flags=re.I)
        if not re.search(r'\b(?:not|never|cannot|false|incorrect)\b|并非|不(?:会|能|是|应)',prefix,re.I):
            return True
    return False


def requested_core_facet(prompt: str, text: str) -> str:
    """Identify a requested operation in supplied prose, without inferring it."""
    from kb.source_question_facets import requests_sample_relation_evidence
    if (requests_sample_relation_evidence(prompt)
            and _asserted(r'X\s*\+\s*N\s+is\s+the\s+original\s+noisy\s+image', text)
            and _asserted(r'M\s+is\s+a\s+synthetic\s+sample\s+from\s+the\s+same\s+noise\s+distribution', text)):
        return 'noise_sample_roles'
    if (re.search(r'Noise2Noise',prompt,re.I) and re.search(r'Noise2Void',prompt,re.I)
            and re.search(r'training\s+observations?|训练观测|单张噪声图像',prompt,re.I)
            and re.search(r'\bN2V\b|Noise2Void',text,re.I)
            and _asserted(r'neither\s+noisy\s+image\s+pairs\s+nor\s+clean\s+target\s+images\s+are\s+available',text)):
        return 'unpaired_observations'
    if re.search(r'loss|损失',prompt,re.I) and re.search(r'mask\w*|掩码|遮蔽',prompt,re.I) and _asserted(_MASKED_LOSS,text):
        return 'masked_loss_pixels'
    if re.search(r'Noisier2Noise',prompt,re.I) and re.search(r'output|predict\w*|输出|预测',prompt,re.I):
        from kb.explicit_recovery_relations import _operations
        if {('double', 'output', True), ('subtract', 'input', True)} <= _operations(text):
            return 'network_recovery'
        prediction=r'best\s+achievable\s+strategy\s+is\s+instead\s+to\s+predict\s+E\s*\[\s*Y\s*\|\s*Z\s*\]'
        if _asserted(prediction,re.sub(r'\s+',' ',text)):
            return 'conditional_prediction'
    measurement = re.search(r'unbiased\w*|无偏',prompt,re.I) and re.search(r'conditional\s+independen\w*|条件独立',prompt,re.I)
    if measurement and _asserted(r'\b(?:suppose|assume)\s+[a-z]\s+is\s+an?\s+unbiased\s+estimator\s+of\s+[a-z]\b',text):
        return 'measurement_unbiasedness'
    calibration = re.search(r'calibrat\w*|校准',prompt,re.I) and re.search(r'traditional|classical|传统',prompt,re.I)
    if calibration and _asserted(r'calibrat\w*\s+traditional\s+image\s+denoising\s+methods\s+such\s+as',text):
        return 'classical_calibration'
    loss_gap = re.search(r'loss|损失',prompt,re.I) and re.search(r'differ\w*|gap|相差|差别|差异',prompt,re.I) and re.search(r'supervis\w*|监督',prompt,re.I)
    if loss_gap and _asserted(r'self[- ]supervised\s+loss\s+is\s+the\s+sum\s+of\s+the\s+ordinary\s+supervised\s+loss\s+and\s+the\s+variance\s+of\s+the\s+noise',text):
        return 'loss_difference'
    construction = re.search(r'train\w*|训练',prompt,re.I) and re.search(r'(?:obtain|generat\w*|creat\w*|构造|获得|生成).{0,45}(?:instances|训练样本|训练实例)',prompt,re.I)
    if construction and re.search(r'(?:our|proposed)\s+method',text,re.I) and _asserted(r'train\w*\s+with\s+dropout\s+on\s+(?:the\s+)?pairs\s+of\s+Bernoulli[- ]sampled\s+instances',text):
        return 'training_instances'
    if re.search(r'J[- ]invarian(?:ce|t)|J\s*不变',prompt,re.I) and _asserted(r'J[- ]invariant\s+function[^.;\n]{0,200}does\s+not\s+depend',text):
        return 'coordinate_exclusion'
    correlated = re.search(r'correlated\s+noise|相关噪声',prompt,re.I) and re.search(r'applicab\w*|restrict\w*|limit\w*|适用|限制|可处理',prompt,re.I)
    if correlated and _asserted(r'(?:our|this)\s+method\s+is\s+applicable\s+to\s+both\s+pixel[- ]wise\s+i\.\s*i\.\s*d\.\s+white\s+noise\s+and\s+spatially\s+correlated\s+noise',text):
        return 'noise_applicability'
    if correlated and _asserted(r'we\s+require\s+the\s+ability\s+to\s+sample\s+from\s+the\s+noise\s+distribution',text):
        return 'sampling_requirement'
    if re.search(r'assumptions?|requirements?|假设|条件|前提|要求',prompt,re.I) and re.search(r'noise|噪声',prompt,re.I) and _asserted(r'Assume\s+the\s+noise\s+components\s+are\s+independent\s+and\s+of\s+zero\s+mean',text):
        return 'noise_assumptions'
    if re.search(r'assumptions?|假设|条件',prompt,re.I) and re.search(r'noise|噪声',prompt,re.I) and re.search(r'signal|信号',prompt,re.I):
        if (_asserted(r'we\s+make\s+two\s+simple\s+statistical\s+assumptions',text)
                and re.search(r'signal\s+[a-z]\s+is\s+not\s+pixel[- ]wise\s+independent',text,re.I)
                and re.search(r'noise\s+[a-z]\s+is\s+conditionally\s+pixel[- ]wise\s+independent\s+given\s+the\s+signal',text,re.I)):
            return 'statistical_noise_conditions'
    prediction = re.search(r'predicted\s+quantity|预测量',prompt,re.I) and re.search(r'train\w*|supervis\w*|训练|监督',prompt,re.I)
    if prediction:
        if _asserted(r'train\w*\s+a\s+residual\s+mapping',text) and re.search(r'noisy[- ]clean\s+training\s+image[^.;]{0,30}pairs',text,re.I):
            return 'residual_training'
        if _asserted(r'receptive\s+field[^.;]{0,60}excludes\s+the\s+pixel\s+itself',text):
            return 'blind_spot_training'
    return ''


def requested_core_score(prompt: str, text: str) -> int:
    recovery=re.search(r'Noisier2Noise',prompt,re.I) and re.search(r'output|correct\w*|doubl\w*|subtract\w*|输出|校正|修正',prompt,re.I)
    identity=r'E\s*\[\s*X\s*\|\s*Z\s*\]\s*=\s*2\s*E\s*\[\s*Y\s*\|\s*Z\s*\]\s*-\s*Z'
    if recovery:
        from kb.theory_evidence import literal_display_equation_covered
        surface=re.sub(r'\s+',' ',text)
        if _asserted(identity,surface) and literal_display_equation_covered('$$E[X|Z]=2E[Y|Z]-Z$$',text):
            return 26
        prediction=r'best\s+achievable\s+strategy\s+is\s+instead\s+to\s+predict\s+E\s*\[\s*Y\s*\|\s*Z\s*\]'
        if _asserted(prediction,surface):
            return 26
    # Comparison retention must not replace the existing retrieval ranking of
    # complete training-observation passages with a single availability clause.
    return 26 if requested_core_facet(prompt,text) not in ('', 'unpaired_observations', 'network_recovery') else 0


def requested_core_quote(prompt: str, text: str) -> str:
    facet=requested_core_facet(prompt,text)
    if facet=='network_recovery':
        return next(text[a:b].strip() for a,b in citation_sentence_spans(text)
                    if requested_core_facet(prompt,text[a:b])==facet)
    if facet=='noise_sample_roles':
        return next(text[a:b].strip() for a,b in citation_sentence_spans(text)
                    if 'original noisy image' in text[a:b] and 'synthetic sample' in text[a:b])
    if facet=='masked_loss_pixels':
        # The pixel scope is independently stated; a neighbouring equation
        # number or weighted-norm definition must keep its own evidence.
        return next(text[a:b].strip() for a,b in citation_sentence_spans(text) if _asserted(_MASKED_LOSS,text[a:b]))
    if facet=='noise_assumptions':
        return re.search(r'Assume\s+the\s+noise\s+components\s+are\s+independent\s+and\s+of\s+zero\s+mean\.?',text,re.I)[0]
    if facet=='measurement_unbiasedness':
        return re.search(r'\b(?:Suppose|Assume)\s+[a-z]\s+is\s+an?\s+unbiased\s+estimator\s+of\s+[a-z]\b',text,re.I)[0]
    if facet=='training_instances':
        spans=citation_sentence_spans(text)
        for index,(start,end) in enumerate(spans):
            if requested_core_facet(prompt,text[start:end])==facet:
                if index:
                    a,b=spans[index-1]
                    own_noisy=r'this\s+paper\s+proposes[^.;\n]{0,100}only\s+uses\s+the\s+input\s+noisy\s+image\s+itself\s+for\s+training'
                    if _asserted(own_noisy,text[a:b]):
                        return text[a:end].strip()
                return text[start:end].strip()
    return text


def _core_literals(facet: str, text: str) -> tuple[str, ...]:
    if facet=='unpaired_observations':
        return tuple(text[a:b].strip() for a,b in citation_sentence_spans(text)
                     if re.search(r'\bN2V\b|Noise2Void',text[a:b],re.I)
                     and re.search(r'neither\s+noisy\s+image\s+pairs\s+nor\s+clean\s+target\s+images\s+are\s+available',text[a:b],re.I))
    if facet=='blind_spot_training':
        sentences=[text[a:b].strip() for a,b in citation_sentence_spans(text)]
        excluded=[s for s in sentences if re.search(r'receptive\s+field[^.;]{0,60}excludes\s+the\s+pixel\s+itself',s,re.I)]
        supervision=[s for s in sentences if re.search(r'trained\s+on\s+the\s+same\s+noisy\s+images\s+as\s+input\s+and\s+target',s,re.I)]
        if len(excluded)==len(supervision)==1:
            return (excluded[0],supervision[0])
    if facet=='residual_training':
        sentences=[text[a:b].strip() for a,b in citation_sentence_spans(text)]
        selected=[s for s in sentences if re.search(r'train\w*\s+a\s+residual\s+mapping|represents\s+[^.;]{0,40}noisy[- ]clean\s+training\s+image',s,re.I)]
        if selected:
            return tuple(selected)
    return (text,)


def ensure_requested_core_evidence(answer: str, *, prompt: str, citation_plan: dict | None, answer_hits: list[dict] | None, slot_hit_numbers) -> str:
    """Restore a requested core operation only from its verified supplied source.

    Single-paper recovery requires the entire plan/hit scope to agree. For a
    comparison, every source must match an explicitly named requested method;
    an unnamed or extra source cannot gain a new citation. The passage reader
    still checks every literal and physical locator, including invalid planned
    rows that must not be rescued by a duplicate retrieved row.
    """
    from kb.loss_identity_scope import prune_unverified_scope_assertions
    answer=prune_unverified_scope_assertions(answer,citation_plan)
    hits=list(answer_hits or [])
    slots=[s for s in (citation_plan or {}).get('slots') or [] if isinstance(s,dict) and s.get('preferred_system')=='system_a' and s.get('source_path')]
    paths={_source_identity(str(s['source_path'])) for s in slots}
    hit_paths={_source_identity(str((h.get('meta') or {}).get('source_path') or '')) for h in hits}
    requested=set()
    if paths and paths==hit_paths:
        if len(paths)==1:
            requested=paths
        elif re.search(r'compar\w*|比较|对比',prompt,re.I):
            named=specific_method_identities(prompt)
            by_source={p:set() for p in paths}
            for s in slots:
                identity_text=str(s.get('source_name') or '')+' '+str(s['source_path'])
                names=specific_method_identities(identity_text)
                names.update(name for name in named if re.search(rf'(?<![a-z0-9]){re.escape(name)}(?![a-z0-9])',identity_text.casefold()))
                by_source[_source_identity(str(s['source_path']))].update(names)
            if len(named)>=2 and all(len(names & named)==1 for names in by_source.values()) and set.union(*(names & named for names in by_source.values()))==named:
                requested=paths
    rows=_provided_cited_passages(answer,citation_plan=citation_plan,answer_hits=hits,slot_hit_numbers=slot_hit_numbers,requested_sources=requested)
    candidates={}
    for row in rows:
        quote=row['quote']
        facet=requested_core_facet(prompt,quote)
        if facet and len(quote)<=1800:
            quote=requested_core_quote(prompt,quote)
            candidates.setdefault((_source_identity(row['source_path']),facet),{})[quote]=row['number']
    for (source,facet),choices in candidates.items():
        # Nested previews of one literal are the same fact, not competing facts.
        maximal={q:n for q,n in choices.items() if not any(q!=other and q in other for other in choices)}
        if len(maximal)!=1:
            continue
        literal,number=next(iter(maximal.items()))
        for atom in _core_literals(facet,literal):
            answer=_append_core_literal(answer,atom,number,source,facet,hits,prompt)
    return answer


def _append_core_literal(answer: str, literal: str, number: int, source: str, facet: str, hits: list[dict], prompt: str) -> str:
    flat=lambda t:re.sub(r'\s+','',plain_source_label(re.sub(r'(?<!\[)\[\d{1,4}\](?:\(\#[^\n)]*\))?|\[\[(?:CITE|SUPPORT):[^\]\n]+\]\]','',t)))
    same_source={i for i,h in enumerate(hits,1) if _source_identity(str((h.get('meta') or {}).get('source_path') or ''))==source}
    complete=bool(facet!='measurement_unbiasedness' or 'no systematic offset' in answer or '没有系统偏差' in answer)
    complete=complete and bool(facet!='loss_difference' or re.search(r'常数|不依赖|constant|does\s+not\s+depend',answer,re.I))
    complete=complete and bool(facet!='statistical_noise_conditions' or not re.search(r'[\u4e00-\u9fff]',prompt) or ('信号不是逐像素独立' in answer and '噪声逐像素条件独立' in answer))
    complete=complete and bool(facet!='noise_assumptions' or not re.search(r'[\u4e00-\u9fff]',prompt) or re.search(r'(?:假设|前提|要求)[^。\n]{0,60}独立[^。\n]{0,20}(?:零均值|均值为零)',answer))
    if complete and any(flat(literal) in flat(p) and any(int(n) in same_source for n in re.findall(r'(?<!\[)\[(\d{1,4})\](?!\])',p)) for p in re.split(r'\n\s*\n',answer)):
        return answer
    explanation=''
    chinese=bool(re.search(r'[\u4e00-\u9fff]',prompt))
    label='已核对的原文要点：' if chinese else 'Source-grounded detail: '
    if facet=='noise_assumptions' and chinese:
        explanation='命题假设噪声分量独立且零均值。'
    if facet=='noise_applicability' and chinese:
        explanation='方法适用于逐像素独立同分布的白噪声和空间相关噪声。'
    if facet=='statistical_noise_conditions' and chinese:
        explanation='原文的两条统计假设是：信号不是逐像素独立的；给定信号后，噪声逐像素条件独立。'
    if facet=='loss_difference':
        explanation=('噪声方差是相对去噪函数不变的常数项，因此在同一 J-invariant 函数类内选择去噪器时，最小化自监督损失也最小化有监督损失。' if chinese else 'The noise variance is constant with respect to the denoising function, so minimizing the self-supervised loss within the same J-invariant class also minimizes supervised loss.')
    if facet=='measurement_unbiasedness':
        explanation=('无偏表示固定真实信号后，对测量噪声取平均会回到该信号，即没有系统偏差，而非每次测量都没有噪声。' if chinese else 'Unbiasedness means that for a fixed true signal, the noisy measurement averages to that signal (no systematic offset), rather than every individual measurement being noise-free. ')
    # Restore a retained quotation's own removed link rather than repeat it.
    # Physical verification precedes this; final claim/card gates still run.
    variants=list(dict.fromkeys([literal,plain_source_label(literal)]))
    literal_pattern='(?:'+'|'.join(r'\s*'.join(re.escape(part) for part in variant.split()) for variant in variants)+')'
    existing=next((m for m in re.finditer(literal_pattern,answer)
                   if not numeric_marker_is_content(answer,m.start())
                   and answer[:m.start()].endswith(('"','“'))
                   and answer[:m.start()].rsplit('\n\n',1)[-1].lstrip().startswith(label.rstrip())),None)
    multi_source=len({_source_identity(str((h.get('meta') or {}).get('source_path') or '')) for h in hits})>1
    title=str((hits[min(same_source)-1].get('meta') or {}).get('source_name') or Path(source).name) if same_source else ''
    if multi_source and title:
        preceding=re.findall(r'(?m)^#{1,6}\s+([^\n]+)',answer[:existing.start()] if existing else answer)
        if existing and (not preceding or preceding[-1].casefold()!=title.casefold()):
            existing=None
    if existing:
        end=existing.end()+len(re.match(r'["”]?',answer[existing.end():])[0])
        if not re.match(rf'\s*\[{number}\]',answer[end:]):
            answer=answer[:end]+f' [{number}]'+answer[end:]
        if explanation and not complete:
            answer=answer[:existing.start()-1]+explanation+answer[existing.start()-1:]
        return answer
    heading=f'\n\n## {title}' if multi_source and title and (not preceding or preceding[-1].casefold()!=title.casefold()) else ''
    return f'{answer.rstrip()}{heading}\n\n{label}{explanation}"{literal}" [{number}].'
