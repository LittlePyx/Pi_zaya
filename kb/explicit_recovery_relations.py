from __future__ import annotations

import re
from kb.explicit_noise_relations import _positive_scoped

_OBJECTS = {
    'output': r'(?:(?:raw\s+)?network[’\x27]?s?\s+(?:raw\s+)?(?:output|prediction)|(?:raw\s+)?output\s+of\s+(?:the|our)\s+network)',
    'input': r'(?:network[’\x27]?s?\s+input|its\s+input|input(?:\s+\$?Z\$?)?)',
}
_OPERATIONS = {'double': r'doubl(?:e[sd]?|ing)', 'subtract': r'subtract(?:s|ed|ing)?'}


def _operations(text: str) -> set[tuple[str, str, bool]]:
    result = set()
    for operation, verb in _OPERATIONS.items():
        for role, obj in _OBJECTS.items():
            active = rf'\b{verb}\s+(?:(?:the|our|a)\s+){{0,2}}{obj}\b'
            passive = rf'\b{obj}(?:\s*\([^()\n]{{0,90}}\))?\s+(?:is|was|will\s+be|must\s+be)\s+{verb}\b'
            for match in re.finditer(active+'|'+passive,text,re.I):
                result.add((operation,role,_positive_scoped(text,match)))
    return result


def network_recovery_operations_covered(claim: str, evidence: str) -> bool:
    """A predicted quantity alone does not state how output/input are transformed."""
    return _operations(claim) <= _operations(evidence)
