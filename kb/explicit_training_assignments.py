from __future__ import annotations

import re


def _positive_clean_supervision(text: str) -> bool:
    conventional_pair = r'(?:traditional|conventional|传统)[^.;。；\n]{0,65}(?:train\w*|训练|需要成对)[^.;。；\n]{0,70}(?:clean\s+(?:targets?|images?)|干净目标)|(?:噪声|带噪)输入[^。；\n]{0,20}干净目标[^。；\n]{0,35}传统[^。；\n]{0,25}训练'
    if re.search(conventional_pair, text, re.I) and not re.search(r'\b(?:not|never|without|neither)\b|无需|不需要', text, re.I):
        return True
    pattern = r'(?:supervis\w*|train\w*|target\s+(?:is\s+)?defined\s+against|监督|训练)[^.;。；\n]{0,95}?(?:clean\s+(?:targets?|ground[- ]truth(?:\s+data)?)|干净(?:目标|参照))'
    for match in re.finditer(pattern, text, re.I):
        clause = re.split(r'[.;。；，\n]', text[:match.end()])[-1]
        if not re.search(r'\b(?:not|never|without|neither)\b|rather\s+than|无需|不用|不(?:再)?(?:需要|要求|使用)|(?:既无|也无)[^。；，\n]{0,35}干净(?:目标|真值|图像|数据)', clause, re.I):
            return True
    return False


def _training_supervision_covered(claim: str, evidence: str) -> bool:
    # Defining a masked pair does not establish its relation to training on
    # clean ground truth; that comparison needs the actual explanatory span.
    pairing_removed = r'\b(?:remov\w*|eliminat\w*)\s+(?:the\s+)?pairing\s+requirement\b|(?:移除|消除|取消)配对要求'
    if re.search(pairing_removed,claim,re.I) and not re.search(r'\b(?:does\s+not|neither)\s+require\s+noisy\s+image\s+pairs|不需要(?:带噪|噪声)图像对',evidence,re.I):
        return False
    clean_relation = r'\btrain\w*[^.;。；\n]*\b(?:is|are)\s+(?:(?:described|characteri[sz]ed|presented)\s+as\s+)?(?:(?:very|closely)\s+)?related\s+to\s+train\w*[^.;。；\n]*\bground[- ]truth\b'
    if re.search(clean_relation, claim, re.I) and not re.search(clean_relation, evidence, re.I):
        return False
    residual_loss = r'(?:desired|estimated)\s+residual\s+images?|(?:期望|估计|真实)残差'
    if re.search(residual_loss, claim, re.I) and re.search(r'loss|error|损失|误差', claim, re.I):
        if not (re.search(r'residual|残差', evidence, re.I) and re.search(r'loss|squared\s+error|损失|平方误差', evidence, re.I)):
            return False
    synthetic_target = re.search(r'(?:synthetic\s+noise|noise\s+sample|合成噪声)[^.;。；\n]{0,90}(?:construct\w*\s+(?:the\s+)?training\s+targets?|构造训练目标)', claim, re.I)
    if synthetic_target:
        direct = r'corrupt\w*[^.;\n]{0,50}training\s+targets?|(?:synthetic\s+noise|noise\s+samples?)[^.;\n]{0,45}(?:is|are)\s+(?:the\s+)?training\s+targets?|合成噪声[^。；\n]{0,25}(?:是|作为)训练目标'
        if not any(not re.search(r'\b(?:not|never|without)\b|不(?:会|是|作为)', evidence[max(0,m.start()-35):m.start()], re.I) for m in re.finditer(direct, evidence, re.I)):
            return False
    if _positive_clean_supervision(claim):
        parts = re.split(r'[.;。；\n]', evidence)
        prior = r'\b(?:traditionally|traditional|previous|other|recent|methods)\b|传统|其他方法'
        prior_claim = bool(re.search(prior, claim, re.I) and not re.search(r'\b(?:our|we|this\s+method)\b|本方法|我们', claim, re.I))
        proof = any((prior_claim or not re.search(prior, part, re.I))
                    and (_positive_clean_supervision(part) or (re.search(r'noisy[- ]clean\s+training\s+image[^.;]{0,30}pairs', part, re.I) and not re.search(r'\b(?:not|without|neither)\b|无需|不需要', part, re.I)))
                    for part in parts)
        if not proof:
            return False
    repeat = re.search(r'(?:train\w*|network|训练|网络)[^.;。；\n]{0,160}(?:second\s+noisy\s+observation|第二次[^。；\n]{0,12}(?:噪声|带噪)观测)', claim, re.I)
    if repeat and not re.search(r'\b(?:not|never|without)\b|不|没有', repeat[0], re.I):
        if not re.search(r'independent\s+pairs?\s+of\s+noisy\s+(?:images?|observations?)|source\s+image\s+twice|second\s+noisy\s+observation|独立[^。；]{0,15}噪声图像对', evidence, re.I):
            return False
    return True


def _named_training_roles_covered(claim: str, evidence: str) -> bool:
    # Prediction of E[Y|Z] alone does not define the noise levels of Y and Z.
    surface = re.sub(r'\$|\\(?:left|right)\b', '', evidence).replace('\\triangleq', '≜')
    additive_pair = bool(re.search(r'Z\s*[≜=:]+\s*Y\s*\+\s*M', surface)
                         and re.search(r'create\s+a\s+noisier\s+version', surface, re.I)
                         and re.search(r'predict\s+Y\s+given\s+Z\s+as\s+input', surface, re.I))
    for level in re.findall(r'\b(singly|doubly)[- ]noisy\b', claim, re.I):
        if not additive_pair and not re.search(r'\b'+level+r'[- ]noisy\b', evidence, re.I):
            return False
    noisy_target = r'(?:training\s+)?target\s+(?:is|are)\s+(?:(?:an?|the|original)\s+)?(?:(?:singly[- ])?noisy)\s+(?:image|observation|pixel)'
    if re.search(noisy_target,claim,re.I) and not (re.search(r'\btarget\b|\bpredict\b',evidence,re.I) and re.search(r'\bnois\w*',evidence,re.I)):
        return False
    description = r'(?:(?i:the|a|an|observed|noisy|singly[- ]noisy|doubly[- ]noisy|unseen|clean|image|observation|input|target)\s+){0,7}'
    variable = r'\$?([A-Z])(?![A-Za-z0-9_])\$?'
    def roles(text: str, role: str) -> set[str]:
        prefix = rf'(?i:(?:(?:training|network|regression)\s+)?{role}\s+(?:is|are|=)\s+(?:(?:therefore|thus|actually|indeed)\s+)?)'
        found = set(re.findall(prefix + description + variable, text))
        found.update(re.findall(r'(?<![A-Za-z0-9_])' + variable + r'\s+(?i:is|denotes|represents)\s+(?i:the\s+|a\s+)?' + description + rf'(?i:{role})\b', text))
        if role == 'target':
            found.update(re.findall(r'(?i:(?:trained\s+to\s+)?predict)\s+' + description + variable, text))
        else:
            found.update(re.findall(r'(?i:(?:takes?|given))\s+' + description + variable + r'\s+(?i:as\s+input)', text))
        return found
    def predictions(text: str) -> set[tuple[str, str]]:
        return {(m[1], m[2]) for m in re.finditer(r'(?i:predicts?)\s+'+description+variable+r'\s+(?i:given|from)\s+'+description+variable, text)}
    wanted_maps = predictions(claim)
    if re.search(r'\b(?:train\w*|network|learn\w*|mapping)\b|训练|网络|映射', claim, re.I):
        wanted_maps |= {(m[2], m[1]) for m in re.finditer(variable+r'\s*\\+mapsto\s*'+variable, claim)}
    source_maps = predictions(evidence)
    if wanted_maps and not wanted_maps <= source_maps:
        return False
    wanted_targets = roles(claim,'target')
    source_targets = roles(evidence,'target') | set(re.findall(r'(?i:predict)\s+'+variable+r'\s+(?i:given|from)\b',evidence))
    if wanted_targets and not wanted_targets <= source_targets:
        return False
    wanted_inputs = roles(claim,'input')
    source_inputs = roles(evidence,'input') | set(re.findall(r'(?i:given)\s+'+variable+r'\s+(?i:as\s+input)\b',evidence))
    if wanted_inputs and not wanted_inputs <= source_inputs:
        return False
    estimated = set(re.findall(r'(?i:(?:network\s+)?output\s+(?:is\s+(?:an?\s+)?estimate\s+of|estimates?)\s+)' + variable + r'(?!\s*\[)', claim))
    if estimated and not estimated <= source_targets:
        return False
    expectations = re.findall(r'(?i:estimate\s+of\s+)\$?\s*(?:\\mathbb\{E\}|E)\s*\[\s*'+variable+r'\s*(?:\||\\mid)\s*'+variable+r'\s*\]', claim)
    for target, conditioning in expectations:
        literal = rf'(?:\\mathbb\{{E\}}|E)\s*\[\s*\$?{target}\$?\s*(?:\||\\mid)\s*\$?{conditioning}\$?\s*\]'
        if not re.search(literal, evidence) and not ((target, conditioning) in source_maps and re.search(r'\bL\s*_?\s*2\b|squared\s+(?:error|loss)', evidence, re.I)):
            return False
    target_use = variable + r'\s+(?i:enters?\s+(?:the\s+)?training\s+target)|(?:如何)?用\s*'+variable+r'\s*构造训练目标'
    for match in re.finditer(target_use, claim):
        if next(v for v in match.groups() if v) not in source_targets:
            return False
    descriptive_map = re.search(r'(?i:train\w*\s+to\s+map\s+(?:a\s+)?doubly[- ]noisy\s+input\s+to\s+(?:a\s+)?singly[- ]noisy\s+output)', claim)
    if descriptive_map and not (source_maps or (re.search(r'singly[- ]noisy[^.;\n]{0,70}training\s+target', evidence, re.I) and re.search(r'doubly[- ]noisy[^.;\n]{0,70}input', evidence, re.I))):
        return False
    descriptive_input = re.search(r'(?i:(?:network[’\x27]s?\s+)?input[^.;\n]{0,65}(?:doubly[- ]noisy|noisier)\s+image)',claim)
    return not descriptive_input or bool(re.search(r'\binput\b',evidence,re.I) and re.search(r'doubly[- ]noisy|noisier\s+version',evidence,re.I))


def named_equation_covered(claim: str, evidence: str) -> bool:
    """Do not borrow a numbered equation from a different source paragraph."""
    # A figure/table/equation number used merely to locate a numeric result
    # remains a locator. This veto covers the stated training/definition itself.
    if not re.search(r'\b(?:train\w*|loss|input|target|split\w*|decompos\w*)\b|训练|损失|输入|目标|划分|分解', claim, re.I):
        return True
    numbers = re.findall(r'\b(?:equations?|eqs?\.?)\s*[（(]?\s*(\d+)\s*[)）]?|(?:公式|等式|式)\s*[（(]\s*(\d+)\s*[)）]', claim, re.I)
    return all(re.search(rf'\\tag\s*\{{\s*{number}\s*\}}|\b(?:equations?|eqs?\.?|loss\s+function)\s*[（(]?\s*{number}(?!\d)\s*[)）]?|(?:公式|等式|式)\s*[（(]\s*{number}\s*[)）]', evidence, re.I) for pair in numbers for number in pair if number)


def explicit_training_assignments_covered(claim: str, evidence: str) -> bool:
    """Veto an explicit input/target formula absent from the cited passage.

    Shared mask symbols in a loss do not define the training pair. This only
    checks already written definitions; it supplies no positive entailment.
    """
    if re.search(r'\btraining\s+target\b',claim,re.I):
        role = r'\btraining\s+target\b|train\w*[^.;\n]{0,130}(?:\btarget\b|\bpairs?\b|predict\w*|residual\s+mapping)'
        if not re.search(role,evidence,re.I):
            return False
    if not _named_training_roles_covered(claim,evidence) or not _training_supervision_covered(claim,evidence):
        return False
    # A loss-only explanation of masking does not identify its two operands.
    # Retain the actual variable (including hat/bar and index) and check its
    # input/target position in the displayed loss, without solving an equation.
    compact = lambda t: re.sub(r'\s+|_|\$|\\(?:left|right)\b', '', t)
    role_variable = r'(\\(?:widehat|overline)\{\\boldsymbol\{[a-z]\}\}\s*_?\s*\{?[a-z]\}?)'
    for variable, role in re.findall(role_variable + r'\s*\$?\s+is\s+the\s+(?:network\s+)?(input|target)', claim, re.I):
        wanted = compact(variable)
        actual = compact(evidence)
        operand = rf'\({re.escape(wanted)}\)' if role.lower() == 'input' else rf'-{re.escape(wanted)}'
        if not re.search(operand, actual):
            return False
    hidden_input = r'target\s+pixels?[^.;\n]{0,90}(?:not\s+see\s+as\s+input|(?:never|not)\s+(?:visible|contained)[^.;\n]{0,20}input)'
    if re.search(hidden_input,claim,re.I):
        direct = re.search(r'receptive\s+field[^.;\n]{0,70}exclud\w*[^.;\n]{0,30}pixel\s+itself',evidence,re.I)
        masked_pair = re.search(r':=\s*\\boldsymbol\{b\}',evidence) and re.search(r':=\s*\([^)]*1\s*-\s*\\boldsymbol\{b\}',evidence)
        if not direct and not masked_pair:
            return False
    target_equivalence = r'\btarget[^.;\n]{0,100}just\s+as\s+good\s+as\s+(?:the\s+)?N2N\s+target'
    if re.search(target_equivalence,claim,re.I) and not re.search(target_equivalence,evidence,re.I):
        return False
    feeding = r'(?:feed\w*|fed|receiv\w*)[^.;。\n]{0,50}Bernoulli[- ]sampled|Bernoulli[- ]sampled[^.;。\n]{0,80}(?:fed|feeding)|伯努利采样[^。；\n]{0,30}(?:送入|输入网络)'
    if re.search(feeding, claim, re.I) and not re.search(feeding, evidence, re.I):
        return False
    if re.search(r'\bloss\b|损失', claim, re.I):
        compact = lambda text: re.sub(r'\s+|_|\\(?:left|right)\b', '', text)
        factors = [compact(m[1]) for m in re.finditer(r'\$([^$\n]+)\$', claim) if re.search(r'1\s*-', m[1]) and not re.search(r':=|=', m[1])]
        if factors and not all(factor in compact(evidence) for factor in factors):
            return False
    split = re.search(r'\b(?:equation|eq\.?)\s*\(?([0-9]+)\)?', claim, re.I)
    if split and re.search(r'splits?|decompos\w*|划分|分解', claim, re.I) and re.search(r'visible|可见', claim, re.I) and re.search(r'held[- ]out|留出', claim, re.I):
        def symbols(text: str) -> str:
            text = re.sub(r'\\(?:boldsymbol|mathbf|mathcal)\{([A-Za-z0-9]+)\}', r'\1', text)
            return re.sub(r'\s+|_|\\(?:left|right)\b', '', text)
        raw = symbols(evidence)
        names = {symbols(m[1]) for m in re.finditer(r'\$([^$\n]+)\$', claim)}
        assignments = list(re.finditer(r':=([A-Za-z][A-Za-z0-9]*)\\odot([A-Za-z][A-Za-z0-9]*)', raw))
        if not re.search(rf'\\tag\{{{split[1]}\}}', raw) or not any(
            a[1] in names and a[2] in names and f':=(1-{a[1]})\\odot{a[2]}' in raw for a in assignments
        ):
            return False
    training_roles = bool(re.search(r'\b(?:input|target)\b|输入|目标', claim, re.I))

    def normalized(text: str) -> str:
        # The shared claim surface removes Markdown underscores. Keep the
        # subscript variable itself on both sides, including its actual index.
        text = re.sub(r'\\triangleq\b|≜|:=', '=', text).replace('−', '-')
        return re.sub(r'\s+', '', re.sub(r'\\(?:left|right)\b', '', text)).replace('_', '')

    definitions = []
    for match in re.finditer(r'(?<!\$)\$([^$\n]+)\$(?!\$)', claim):
        expression = match[1]
        operator = re.search(r':=|\\triangleq\b|≜|(?<!=)=(?!=)', expression)
        if operator is None:
            continue
        subject = re.sub(r'\\(?:boldsymbol|mathbf|mathcal)\{([^{}]+)\}', r'\1', expression[:operator.start()])
        # A declared observation/variable is still a definition without an
        # "input" or "target" label. Do not treat arbitrary equalities as
        # definitions or invent algebraic equivalents.
        if training_roles or operator[0] != '=' or re.fullmatch(r'\s*[A-Za-z](?:_[A-Za-z0-9{}]+)?\s*', subject):
            definitions.append(normalized(expression))
    definitions.extend(normalized(m[0]) for m in re.finditer(r'\b[A-Z]\s*(?:≜|:=|=)\s*[A-Z](?:\s*[+-]\s*[A-Z])+', claim))
    if not definitions:
        return True
    source = normalized(evidence)
    return all(definition in source for definition in definitions)


def prediction_average_covered(claim: str, evidence: str) -> bool:
    """Training with dropout does not itself state how predictions combine."""
    average = r'averag(?:e|es|ed|ing)\b(?!\s+pooling)'
    result = r'predictions?|outputs?|(?:recovered|restored|denoised)\s+images?'
    relation = rf'(?:{average}|mean\s+of)[^.;。\n]{{0,100}}(?:{result})|(?:{result})[^.;。\n]{{0,100}}{average}|(?:预测|输出|恢复图像)[^。；\n]{{0,60}}(?:取平均|平均)|(?:取平均|平均)[^。；\n]{{0,60}}(?:预测|输出|恢复图像)'
    return not re.search(relation, claim, re.I) or bool(re.search(relation, evidence, re.I))


def noise_augmentation_training_covered(claim: str, evidence: str) -> bool:
    """An experiment's noise level is not an additional-noise training recipe."""
    training_scope=r'\btrain\w*\b|\bnetwork\b|训练|合成噪声|(?:synthetic|additional|sampled|sampling|samples?|new|fresh)\s+(?:synthetic\s+)?noise|\bnoise\s+draws?\b'
    if not re.search(training_scope,claim,re.I):
        return True
    addition = r'\b(?:adds?|added|adding|augment\w*|inject\w*)\b[^.;。\n]{0,65}noise|noise[^.;。\n]{0,65}\b(?:adds?|adding)\s+it\s+to\b|(?:再|额外|进一步)(?:加入|添加|叠加)(?:合成)?噪声|(?:加入|添加|叠加)合成噪声'
    # "The added term M is ..." defines an already named variable. Its
    # identity/distribution still needs evidence, but the noun modifier is
    # not a new assertion of the training augmentation operation.
    action_claim = re.sub(r'\b((?:the|an?|this|that)\s+)added(?=\s+term\b)', r'\1', claim, flags=re.I)
    # The identity exception cannot hide a second augmentation operation.
    if action_claim != claim and re.search(r'\b(?:adds?|added|adding|augment\w*|inject\w*)\b', action_claim, re.I):
        action_claim = claim
    if not re.search(addition, action_claim, re.I):
        return True
    operation = (addition + r'|(?:create|form)\w*[^.;\n]{0,45}noisier\s+version[^.;\n]{0,55}[A-Z]\s*(?:≜|:=|=)\s*[A-Z]\s*\+\s*[A-Z]')
    if not re.search(operation, evidence, re.I):
        return False
    predicts_original = r'predict\w*[^.;\n]{0,30}original\s+noisy\s+image|预测原(?:始)?(?:噪声|带噪|含噪)图像'
    return not re.search(predicts_original, claim, re.I) or bool(re.search(r'predict\s+Y\s+given\s+Z|predict\w*[^.;\n]{0,30}original\s+noisy\s+image|预测原(?:始)?(?:噪声|带噪|含噪)图像', evidence, re.I))
