"""Compare the exact same questions, counting gains and losses at each stage.

Accept the JSON output of audit_qasper_holdout or audit_unseen_questions.
No question, excerpt, file path or paper ID is included in the summary.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

_QUESTIONS = ("found", "shown")
_SENTENCES = ("sentence_found", "sentence_preview", "sentence_shown")


def _targets(run: dict, mode: str) -> dict:
    rows = {}
    for paper, detail in run["details"].items():
        scores = detail.get(mode, {})
        if "pair_ids" in run:
            scores = {str(key): value for key, value in scores.items()}
            ids = sorted(scores) if mode == "all" else [str(i) for i in run["pair_ids"].get(paper, ())]
            if set(ids) != set(scores) or (mode != "all" and ids and (len(ids) != 2 or ids[0] == ids[1])):
                raise ValueError("Unexpected paper or question in a pair")
            for uid in ids:
                rows[paper, uid] = scores[uid]
        else:
            if not scores or any(len(values) != 2 for values in scores.values()):
                raise ValueError("Each paper needs two questions")
            for i in range(2):
                rows[paper, i] = {k: v[i] for k, v in scores.items()}
    expected = run["questions"] if mode == "all" else 2 * run.get("pairs", run["papers"])
    if not rows or len(rows) != expected:
        raise ValueError("Missing measured questions or registration only")
    return rows


def _positions(rows: dict, field: str) -> tuple[dict, dict]:
    questions, by_paper = {}, {}
    for key, row in rows.items():
        value = row[field]
        if type(value) is not int or value not in (0, 1):
            raise ValueError("Expected a binary indicator")
        if field.startswith("sentence_") and not row["sentence_eligible"]:
            if value:
                raise ValueError("Ineligible question scored as a hit")
            continue
        questions[key] = value
        by_paper.setdefault(key[0], []).append(value)
    return questions, {k: int(all(v)) for k, v in by_paper.items() if len(v) == 2}


def _delta(left: dict, right: dict) -> dict:
    if left.keys() != right.keys():
        raise ValueError("Question identities or eligibility changed")
    return dict(total=len(left), before=sum(left.values()), after=sum(right.values()),
                gained=sum(right[k] > v for k, v in left.items()), lost=sum(right[k] < v for k, v in left.items()))


def _misses(before: dict, after: dict, new_rows: dict, stages: tuple[str, ...]) -> dict:
    # Count each target once at the first stage that misses it. These are
    # locations in the pipeline, not an assertion that the answers are wrong.
    losses, missed = Counter(), Counter()
    for key, hit in after.items():
        if hit:
            continue
        where = next(field for field in stages if not new_rows[key][field])
        missed[where] += 1
        if before[key]:
            losses[where] += 1
    return {"missed_at": dict(missed), "lost_at": dict(losses)}


def compare(left: dict, right: dict) -> dict:
    for key in ("dataset", "second_pair", "third_pair", "corpus_sha256", "selection_sha256", "sentence_sha256", "papers",
                "eligible_papers", "pairs", "questions", "chunks", "excluded", "pair_ids", "eligible_questions",
                "eligible_pairs"):
        if left.get(key) != right.get(key):
            raise ValueError(f"Different registrations ({key})")
    digests = ["selection_sha256"]
    if "dataset" in left:
        digests.append("corpus_sha256")
    if "sentence_sha256" in left:
        digests.append("sentence_sha256")
    if any(not re.fullmatch(r"[0-9a-f]{64}", left.get(key) or "") for key in digests):
        raise ValueError("Missing input digest")
    chains = [(*_QUESTIONS, "visible")] if left.get("dataset") == "qasa" else [_QUESTIONS]
    if "sentence_sha256" in left:
        chains.append(_SENTENCES)
    if "pair_ids" in left:
        if any(len(run["pair_ids"]) != run["pairs"] or len(run["details"]) != run["eligible_papers"]
               for run in (left, right)):
            raise ValueError("Inconsistent paper or pair count")
    result = {}
    for mode in (("all", "paired", "single") if "pair_ids" in left else ("paired", "single")):
        a, b = _targets(left, mode), _targets(right, mode)
        for scores in (a, b):
            for row in scores.values():
                if (any(row[s] > row[p] for chain in chains for p, s in zip(chain, chain[1:]))
                        or row.get("sentence_found", 0) > row["found"] or row.get("sentence_shown", 0) > row["shown"]):
                    raise ValueError("Later hits must also match their corresponding earlier stages")
        metrics = {}
        for stages in chains:
            for field in stages:
                x, xx = _positions(a, field)
                y, yy = _positions(b, field)
                questions = _delta(x, y)
                if field == stages[-1]:
                    questions.update(_misses(x, y, b, stages))
                metrics[field] = {"questions": questions}
                if mode != "all":
                    metrics[field]["pairs"] = _delta(xx, yy)
                for run, scores, pairs in ((left, x, xx), (right, y, yy)):
                    totals = run["results"][mode][field]
                    if sum(scores.values()) != totals["groups"] or (mode != "all" and sum(pairs.values()) != totals["both"]):
                        raise ValueError("Detail and headline counts differ")
                    if field in _SENTENCES and (len(scores), len(pairs)) != (run["eligible_questions"], run["eligible_pairs"]):
                        raise ValueError("Different sentence eligibility")
        result[mode] = metrics
    return {"dataset": left.get("dataset", "qasper"), "second_pair": left.get("second_pair", False),
            **({"third_pair": True} if left.get("third_pair") else {}),
            **{key: left[key] for key in digests}, "changes": result}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    reports = [json.loads(path.read_text(encoding="utf-8-sig")) for path in (args.before, args.after)]
    print(json.dumps(compare(*reports), indent=2))


if __name__ == "__main__":
    main()
