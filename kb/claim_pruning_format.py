from __future__ import annotations

import re
import unicodedata

from kb.evidence_term_mapping import specific_method_identities


def remove_new_unpaired_bold(original: str, retained: str) -> str:
    """Do not leave half of an originally paired emphasis after claim pruning."""
    token = re.compile(r'(?P<protected>\$\$[\s\S]*?\$\$|\$(?:\\.|[^$\n])+\$|`+[^`\n]*`+)|(?P<bold>(?<![\\*])\*\*(?!\*))')
    def markers(text: str) -> list[re.Match[str]]:
        return [match for match in token.finditer(text) if match.lastgroup == 'bold']
    if len(markers(original)) % 2:
        return retained
    stack: list[re.Match[str]] = []
    unmatched = []
    for match in markers(retained):
        left = retained[match.start()-1] if match.start() else ' '
        right = retained[match.end()] if match.end() < len(retained) else ' '
        left_punct = unicodedata.category(left).startswith('P')
        right_punct = unicodedata.category(right).startswith('P')
        opens = not right.isspace() and (not right_punct or left.isspace() or left_punct)
        closes = not left.isspace() and (not left_punct or right.isspace() or right_punct)
        if closes and stack:
            stack.pop()
        elif opens:
            stack.append(match)
        else:
            unmatched.append(match)
    for match in sorted([*stack, *unmatched], key=lambda m: m.start(), reverse=True):
        retained = retained[:match.start()] + retained[match.end():]
    return retained


def repair_pruned_line_emphasis(original: str, retained: str) -> str:
    """Keep pruning on one line from consuming another paragraph's emphasis."""
    originals = original.splitlines()
    result = []
    fenced = False
    for line in retained.splitlines():
        if line.strip().startswith(('```', '~~~', '$$')):
            fenced = not fenced
            result.append(line)
            continue
        prefix = re.sub(r'\*\*', '', line).lstrip()[:16]
        matches = [raw for raw in originals if prefix and re.sub(r'\*\*', '', raw).lstrip().startswith(prefix)]
        if not matches and re.match(r'\s*(?:[-*+]\s+)?(?:It\b|The\s+paper\b|它|该论文)',line,re.I):
            tail=re.sub(r'^\s*(?:[-*+]\s+)?','',line)
            labels=[]
            for raw in originals:
                label=re.match(r'^(\s*(?:[-*+]\s+)?\*\*([^*\n]+)\*\*\s*)',raw)
                if label and len(specific_method_identities(label[2]))==1 and raw[label.end():].endswith(tail):
                    labels.append(label[1])
            if len(labels)==1:
                line=labels[0]+tail
        fixed=remove_new_unpaired_bold(matches[0], line) if not fenced and len(matches) == 1 else line
        if not fenced and len(matches)==1 and matches[0]!=line:
            fixed=re.sub(r'[,，]\s*(\[\d{1,4}\])\s*\1(?=[。.!?]|$)',r'\1',fixed)
        result.append(fixed)
    return '\n'.join(result)
