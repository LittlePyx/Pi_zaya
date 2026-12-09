from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kb.config import load_settings
from kb.evidence_funnel import diagnose_evidence_funnel


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Diagnose stage-by-stage retention across Pi_zaya's 5-stage evidence funnel "
            "(corpus -> raw BM25 -> scope/confidence gate -> answer citation -> claim verification)."
        )
    )
    parser.add_argument("--query", required=True, help="Research question or retrieval query to diagnose.")
    parser.add_argument("--db-dir", default="db", help="Knowledge base directory containing docs.json and chunks/.")
    parser.add_argument("--expected-source", default="", help="Expected paper path, filename, stem, title, or DOI.")
    parser.add_argument(
        "--expected-term",
        action="append",
        default=[],
        help="Substring expected inside the target chunk/heading (repeatable).",
    )
    parser.add_argument("--expected-block-id", default="", help="Expected Markdown/PDF block_id or anchor_id.")
    parser.add_argument("--expected-chunk-id", default="", help="Exact chunk id (e.g., '<doc_id>:3').")
    parser.add_argument(
        "--query-scope",
        default="",
        choices=["", "library", "current_paper", "basket"],
        help="Optional query scope to emulate.",
    )
    parser.add_argument(
        "--source-path",
        action="append",
        default=[],
        help="Explicit source_path filter (repeatable; also populates basket scope if --query-scope=basket).",
    )
    parser.add_argument("--current-source-path", default="", help="Current reader paper source_path.")
    parser.add_argument("--current-source-name", default="", help="Current reader paper source_name.")
    parser.add_argument("--top-k", type=int, default=6, help="Retrieval top_k (1-20).")
    parser.add_argument("--answer", default=None, help="Optional assistant answer text to evaluate citation/verifier stages.")
    parser.add_argument("--answer-file", default="", help="UTF-8 file path containing assistant answer text.")
    parser.add_argument("--answer-mode", default="", help="Optional answer_mode (e.g., evidence_grounded, hybrid_local_external).")
    parser.add_argument(
        "--run-agent",
        action="store_true",
        help="Run run_research_agent against --db-dir when --answer is not supplied.",
    )
    parser.add_argument("--out", default="", help="Optional path to write the JSON diagnosis report.")
    parser.add_argument(
        "--fail-on-drop",
        action="store_true",
        help="Exit with status 1 if first_drop_stage != 'none'.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    answer_text = args.answer
    if args.answer_file:
        answer_text = Path(args.answer_file).read_text(encoding="utf-8")

    settings = None
    if args.run_agent:
        try:
            settings = load_settings()
        except Exception:
            settings = None

    report = diagnose_evidence_funnel(
        args.query,
        db_dir=Path(args.db_dir),
        expected_source=args.expected_source,
        expected_terms=list(args.expected_term or []),
        expected_block_id=args.expected_block_id,
        expected_chunk_id=args.expected_chunk_id,
        query_scope=args.query_scope,
        source_paths=list(args.source_path or []) or None,
        current_source_path=args.current_source_path,
        current_source_name=args.current_source_name,
        top_k=args.top_k,
        answer=answer_text,
        answer_mode=args.answer_mode,
        run_agent=bool(args.run_agent),
        settings=settings,
    )

    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    if args.fail_on_drop and report.get("first_drop_stage") != "none":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
