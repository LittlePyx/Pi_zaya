"""Compare two frozen Chinese triple audits by paper, order, stage and original question."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.research_qa.audit_chinese_triples import ORDERS, STAGES, summarize


def _checked(report: dict) -> dict:
    rows = report["details"]
    if len(rows) != report["papers"] or not rows:
        raise ValueError("Require complete scored audits, not registration records")
    for key in ("source_digest", "questions_digest"):
        if not re.fullmatch("[0-9a-f]{64}", report[key]):
            raise ValueError(f"Missing or invalid {key}")
    for paper, row in rows.items():
        if set(row) != {"single", *ORDERS}:
            raise ValueError(f"Incomplete orders for {paper}")
        for order, scores in row.items():
            if set(scores) != set(STAGES) or any(
                not isinstance(v, list) or len(v) != 3 or any(type(x) is not int or x not in (0, 1) for x in v)
                for v in scores.values()
            ):
                raise ValueError(f"Invalid stage record for {paper} {order}")
    if report["totals"] != {stage: summarize(rows, stage) for stage in STAGES}:
        raise ValueError("Totals disagree with evidence traces")
    return rows


def compare(before: dict, after: dict) -> dict:
    """Avoid cancelling a lost goal with a different gained goal, including across orders."""
    old, new = _checked(before), _checked(after)
    fields = ("papers", "pages", "source_digest", "questions_digest")
    if old.keys() != new.keys() or any(before[k] != after[k] for k in fields):
        raise ValueError("Require the same PDFs, questions and paper IDs")
    changes = {stage: {"gained": [], "lost": []} for stage in STAGES}
    for paper in sorted(old):
        for order in ("single", *ORDERS):
            for stage, delta in changes.items():
                # _trace always uses the original target order, even when the query was permuted.
                for i, (a, b) in enumerate(zip(old[paper][order][stage], new[paper][order][stage]), 1):
                    if a != b:
                        delta["lost" if a else "gained"].append([paper, order, i])
    return {**{k: before[k] for k in fields}, "before": before["totals"], "after": after["totals"],
            "changes": changes}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--fail-on-shown-loss", action="store_true", help="Exit 1 for any lost visible goal")
    args = parser.parse_args()
    result = compare(json.loads(args.before.read_bytes()), json.loads(args.after.read_bytes()))
    print(json.dumps(result, indent=2))
    if args.fail_on_shown_loss and result["changes"]["shown"]["lost"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
