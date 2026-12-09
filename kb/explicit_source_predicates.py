from __future__ import annotations

import re

from kb.explicit_noise_relations import sampling_ability_covered, _positive_scoped
from kb.explicit_experiment_relations import observation_and_experiment_details_covered

_COORDINATE_HEAD=(r'(?P<f>[A-Za-z])\s*\(\s*(?P<x>[A-Za-z])\s*\)\s*_?\s*\{?\s*(?P<j>[A-Za-z])\s*\}?\s*,?\s*'
                  r'(?i:(?:does|must|shall|should|can)\s*not\s+depend\s+on)\s*')
_COORDINATE_RELATION=(_COORDINATE_HEAD+r'(?i:(?:the\s+)?(?:input\s+)?(?:values?\s+of\s+)?)'
                      r'(?:(?P<px>[A-Za-z])\s+(?i:restricted\s+to)\s+\$?\s*(?P<pj>[A-Za-z])\s*,?\s*(?i:written\s+)?)?'
                      r'(?P<rx>[A-Za-z])\s*_?\s*\{?\s*(?P<rj>[A-Za-z])\s*\}?(?![A-Za-z])')


def _coordinate_exclusions(text: str) -> dict[int, tuple[str, ...]]:
    text=text.replace('$','')
    result={}
    for match in re.finditer(_COORDINATE_RELATION,text):
        prefix=re.split(r'[.;。；\n]',text[:match.start()])[-1]
        if re.search(r'\b(?:false|incorrect|untrue|if|unless|assuming|suppose)\b|\bnot\s+true\b|并非|不成立',prefix,re.I):
            continue
        if match['px'] and (match['px'],match['pj'])!=(match['rx'],match['rj']):
            continue
        result[match.start()]=tuple(match[k] for k in ('f','x','j','rx','rj'))
    return result


def _anonymous_coordinate_exclusion_covered(claim: str, evidence: str) -> bool:
    """Require the same explicit function/argument/subsets without a topic name."""
    heads=list(re.finditer(_COORDINATE_HEAD,claim))
    if not heads:
        return True
    required=_coordinate_exclusions(claim)
    provided=set(_coordinate_exclusions(evidence).values())
    return all(m.start() in required and required[m.start()] in provided for m in heads)


def coordinate_input_independence_covered(claim: str, evidence: str) -> bool:
    """A same-subset function dependency is not global input independence."""
    surface=claim.replace('$','').replace('**','')
    topic=re.search(r'\b([A-Za-z])[- ]invarian(?:ce|t)\b',surface,re.I)
    if not topic:
        return False
    subset=topic[1]
    scoped=list(re.finditer(r'\boutput\s+restricted\s+to\s+([A-Za-z])\s+(?:be|is)\s+independent\s+of\s+(?:the\s+)?input\s+restricted\s+to\s+([A-Za-z])\b',surface,re.I))
    occurrences=list(re.finditer(r'independent\s+of\s+(?:the\s+)?input',surface,re.I))
    if not scoped or any(m[1]!=subset or m[2]!=subset for m in scoped):
        return False
    if not all(any(m.start()<=n.start()<n.end()<=m.end() for m in scoped) for n in occurrences):
        return False
    compact=re.sub(r'\s+|[$_{}]','',evidence)
    j=re.escape(subset)
    pattern=(r'(?P<f>[A-Za-z])\((?P<x>[A-Za-z])\)'+j+r',?(?i:doesnotdependonthevalueof)'
             r'(?:(?P=x)(?i:restrictedto)'+j+r',?)?(?P=x)'+j+r'(?![A-Za-z])')
    relations=list(re.finditer(pattern,compact))
    functions=set(re.findall(r'([A-Za-z])\(([A-Za-z])\)',surface))
    return any(not functions or functions=={(m['f'],m['x'])} for m in relations)


def _positive_identity_statement(text: str) -> bool:
    identity = r'\b(?:degenerat\w*|learn\w*)\b[^.;。；\n]{0,65}\bidentity\b|(?:退化|学到|学习)[^。；\n]{0,25}恒等'
    for match in re.finditer(identity, text, re.I):
        prefix = text[max(0, match.start()-55):match.start()]
        if not re.search(r'(?:prevent\w*|avoid\w*|cannot|can.t|never|not|无法|避免|阻止|不能)[^.;。；\n]{0,45}$', prefix, re.I):
            return True
    return False


def _formal_dependency_covered(claim: str, evidence: str) -> bool:
    surface = claim.replace('$', '')
    # A stated condition of a proposition is not its asserted conclusion.
    conditional = re.match(r'\s*(?:given|assuming|under)\b.*?\b(?:the\s+)?proposition\s+(?:yields?|implies?|gives?)\b', surface, re.I)
    if conditional:
        surface = surface[conditional.end():]
    if not re.search(r'\b[a-z]\s*[- ]\s*invarian(?:ce|t)\b', surface, re.I):
        return _anonymous_coordinate_exclusion_covered(surface,evidence)
    dependency = r'depend\w*|without\s+looking|不依赖|不取决'
    output_dependency = (r'(?:\b(?:output|value|restriction|prediction)\b|输出|值)[^.;。；\n]{0,130}(?:' + dependency + r')|'
                         r'\b[a-z]\s*\([^)]{1,20}\)\s*_\s*\{?\s*[a-z][^.;\n]{0,45}(?:' + dependency + r')')
    if not re.search(output_dependency, surface, re.I):
        return True
    if (re.search(r'\bdepend\w*\s+(?:directly\s+)?on\b', surface, re.I)
            and not re.search(r'\b(?:not|never|without|outside|complement)\b|不依赖|不取决', surface, re.I)):
        return False
    proof = evidence.replace('$', '')
    return bool(re.search(r'\b[a-z]\s*[- ]\s*invariant\b', proof, re.I)
                and re.search(r'does\s+not\s+depend|不依赖', proof, re.I))


def _specific_relation_covered(claim: str, evidence: str) -> bool:
    topic = r'(?:这段|该段|文中|原文)(?:表述|文字|证据)?[^。；\n]{0,12}(?:针对|描述|说明)[^。；\n]{0,15}(?:采样|训练方式)'
    if re.search(topic,claim) and not re.search(r'Bernoulli|sampl\w*|dropout|train\w*|采样|训练',evidence,re.I):
        return False
    arbitrary = r'[“\"]任意[”\"]限定[^。；\n]{0,55}\\mathcal\{F\}|对任意[^。；\n]{0,50}\\mathcal\{F\}|for\s+(?:any|arbitrary)\s+(?:\$?\\mathcal\{F\}|functions?|denoisers?)'
    if re.search(arbitrary,claim.replace('\\\\','\\'),re.I) and not re.search(arbitrary,evidence.replace('\\\\','\\'),re.I):
        return False
    if not _formal_dependency_covered(claim, evidence):
        return False
    if _positive_identity_statement(claim) and not _positive_identity_statement(evidence):
        return False
    avoidance = r'(?:avoid\w*|prevent\w*)[^.;。；\n]{0,90}identity\s+mapping|(?:避免|阻止)[^。；\n]{0,35}恒等映射'
    if re.search(r'\b(?:asserts?|states?|says?|notes?)\b|(?:原文|论文|证据)[^。；\n]{0,20}(?:声明|指出|说明)', claim, re.I) and re.search(avoidance, claim, re.I):
        if not any(_positive_scoped(evidence, m) for m in re.finditer(avoidance, evidence, re.I)):
            return False
    equivalence = r'等价|可视为|看作|视角|\bequivalen\w*\b|\bview(?:ed)?\s+as\b|\bviewpoint\b'
    sampling = r'\b(?:Bernoulli|sampl\w*)\b|采样'
    if re.search(r'\bdropout\b', claim, re.I) and re.search(sampling, claim, re.I) and re.search(equivalence, claim, re.I):
        if not (re.search(r'\bdropout\b', evidence, re.I) and re.search(sampling, evidence, re.I)
                and re.search(equivalence, evidence, re.I)):
            return False
    conventional = r'\b(?:conventional|ordinary|standard)\s+(?:CNN|network)\b|(?:普通|传统)(?:网络|卷积网络)'
    if re.search(conventional, claim, re.I) and _positive_identity_statement(claim):
        if not re.search(conventional, evidence, re.I) or not _positive_identity_statement(evidence):
            return False
    # A general conditional-independence caption does not name what is held
    # fixed. Do not infer a conditioning variable from shared J/x symbols.
    given = re.search(r'\bgiven\s+(?:\$([A-Za-z])\$|([A-Za-z])(?=\s*[,.;:]|\s*$))', claim, re.I)
    if given and re.search(r'\bnoise\b', claim, re.I) and re.search(r'\bindependen\w*\b', claim, re.I):
        variable = next(x for x in given.groups() if x)
        condition = r'(?i:given|conditional\s+on)\s+(?:the\s+)?\$?' + re.escape(variable) + r'(?![A-Za-z0-9_])'
        if not re.search(condition, evidence):
            return False
    return True


def explicit_source_predicates_covered(claim: str, evidence: str) -> bool:
    """Require an explicit predicate, rather than merely its topic or symbol.

    These are vetoes only. A successful predicate check still needs the normal
    lexical, polarity, physical-source and citation-occurrence checks.
    """
    fields = (r'\bsquare\s+(?:input\s+)?(?:patch|neighborhood)\b|方形(?:输入)?(?:邻域|窗口)', r'median\s+filters?|中值滤波|中位数滤波', r'\bdonut\s+median\b', r'\bradius\b|滤波半径')
    if any(re.search(field,claim,re.I) and not re.search(field,evidence,re.I) for field in fields):
        return False
    if not _specific_relation_covered(claim, evidence):
        return False
    if not observation_and_experiment_details_covered(claim, evidence):
        return False
    role_only = r'(?:文中|论文中?)[^。；;\n]{0,20}(?:只|仅)(?:被)?(?:用来|用于|起到|承担)|\bonly\s+(?:role|function|purpose)\b|\b(?:used|serves?)\s+(?:only|solely)\s+(?:to|for)\b'
    pairing_only = r'(?:无配对|unpaired)[^。；;\n]{0,25}(?:只针对|仅针对|only\s+(?:concerns?|refers?\s+to))'
    for predicate in (role_only, pairing_only, r'\bunbiased(?:ness)?\b|无偏', r'standard\s+deviation|标准差'):
        if re.search(predicate, claim, re.I) and not re.search(predicate, evidence, re.I):
            return False
    residual = r'predict\w*[^.;。\n]{0,45}(?:the\s+)?residual(?:\s+image)?|预测[^。；\n]{0,15}残差'
    residual += r'|(?:training\s+)?target\s+(?:is|=)\s+(?:(?:therefore|thus|the)\s+){0,3}residual\b'
    if re.search(residual, claim, re.I) and not re.search(residual + r'|residual\s+mapping\s+R\s*\(', evidence, re.I):
        return False
    paired = r'noisy\s*[-−–—]\s*clean|含噪\s*[—–−-]\s*干净|带噪\s*[—–−-]\s*干净'
    if re.search(paired, claim, re.I) and re.search(r'supervis\w*|train\w*|监督|训练', claim, re.I):
        if not re.search(paired, evidence, re.I):
            return False
    return sampling_ability_covered(claim, evidence)
