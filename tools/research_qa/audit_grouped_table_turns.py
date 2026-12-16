"""Replay single-row lookups on eight fresh, pinned conversions without model calls."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.research_qa import audit_default_local_turns as turns

_INITIAL = {
    "z50": "In GraphCast Table 5 what are the p-value, test statistic and effective sample size for z50 at 12 hours?",
    "z100": "What does Table 5 report for z100 at 2 days?",
    "q100": "What are the significance test results for q100 at 10 days in Table 5?",
    "msl": "GraphCast 的 Table 5 中，msl 在 10 days 时的统计量和有效样本量是多少？",
    "u100": "Table 5 中 u100 在 12 hours 对应的 p 值是多少？",
}
_GROUPS = ("12 hours", "2 days", "10 days")


def _question(index: int, name: str) -> tuple[str, str]:
    if name in _INITIAL:
        return "initial", _INITIAL[name]
    group = _GROUPS[(index - 1) % 3]
    if index % 2:
        return "remaining", f"What are the significance test results for {name} at {group} in GraphCast Table 5?"
    return "remaining", f"GraphCast 的表 5 中，{name} 在 {group} 的显著性检验结果是多少？"


def _cases(page: str, subset: str) -> list[dict]:
    lines = [s.strip() for s in page.splitlines() if s.strip().startswith("|") and s.strip().endswith("|")]
    cells = [[v.strip() for v in s[1:-1].split("|")] for s in lines]
    if (len(lines) != 41 or any(len(row) != 10 for row in cells) or cells[1] != ["---"] * 10
            or [h.partition(" / ")[0] for h in cells[0][1:]] != [group for group in _GROUPS for _ in range(3)]):
        raise ValueError("Unexpected grid or order of the column groups")
    names = {row[0] for row in cells[2:]}
    if len(names) != 39 or not names.issuperset(_INITIAL):
        raise ValueError("Missing or duplicated row label")
    result = []
    for i, row in enumerate(cells[2:], 1):
        part, prompt = _question(i, row[0])
        if subset in ("all", part):
            group, = [g for g in _GROUPS if g in prompt]
            result.append(dict(index=i, part=part, prompt=prompt, group=group, row=lines[i + 1],
                               headers=cells[0], values=row))
    return result


def _parameter_cases(page: str) -> list[dict]:
    names = (
        "Primary mass", "Secondary mass", "Primary spin magnitude", "Secondary spin magnitude",
        "Total mass", "Mass ratio", "Effective inspiral spin parameter", "Effective precession spin parameter",
        "Luminosity Distance", "Redshift", "Final mass", "Final spin", "P (m1 < 65 M⊙)",
        "log Bayes factor for orbital precession", "log Bayes factor for nonzero spins",
        "log Bayes factor for higher harmonics",
    )
    lines = [s.strip() for s in page.splitlines() if s.strip().startswith("|") and s.strip().endswith("|")]
    cells = [[v.strip() for v in s[1:-1].split("|")] for s in lines]
    if (len(lines) != len(names) + 2 or any(len(row) != 2 for row in cells)
            or cells[:2] != [["Parameter", ""], ["---", "---"]]):
        raise ValueError("Expected the independently verified parameter grid")
    result = []
    for i, name in enumerate(names, 1):
        prompt = (f"In GW190521 Table I, what is the reported value for {name}?" if i % 2
                  else f"GW190521 的表 I 中，{name} 的数值是多少？")
        result.append(dict(index=i, part="parameter", prompt=prompt, row=lines[i + 1],
                           headers=cells[0], values=cells[i + 1]))
    return result


def _check(case: dict, path: str, hits: list[dict], answer: str, saved: dict, cards: list[dict]) -> dict:
    """The row, values and labels have already passed the independent PDF grid check."""
    reply = saved.get("meta") or {}
    details = reply.get("paper_guide_contracts", {}).get("render_packet", {}).get("cite_details", [])
    tables = reply.get("local_evidence_tables") or []
    card = details[0] if len(details) == 1 else {}
    table = tables[0] if len(tables) == 1 else {}
    hit = hits[0] if len(hits) == 1 else {}
    meta = hit.get("meta") or {}
    parameter = case["part"] == "parameter"
    page = 4 if parameter else 50
    source = (meta.get("source_path") == path == card.get("source_path") and meta.get("page_start")
              == meta.get("page_end") == card.get("page_start") == card.get("page_end") == page)
    row = case["row"]
    if parameter:
        identifier = (meta.get("table_number") == 0 and meta.get("local_parameter_row") == "I"
                      and str(meta.get("table_caption")).startswith("Table I."))
        columns = table.get("parameter_row") is True and not table.get("column_group")
    else:
        identifier = (meta.get("table_number") == 5 and meta.get("local_grouped_row") is True
                      and str(meta.get("table_caption")).startswith("Table 5. Detailed significance test results"))
        columns = table.get("column_group") == meta.get("local_grouped_column") == case["group"]
    label = (identifier and meta.get("table_row_index") == case["index"]
             and meta.get("table_row_label") == case["values"][0])
    quoted = (row in hit.get("text", "").splitlines() and row == meta.get("citation_plan_evidence_quote")
              == card.get("reader_evidence_quote") and answer.count(row) == 1 and saved.get("content") == answer)
    grid = (columns
            and table.get("caption") == meta.get("table_caption") and table.get("headers") == case["headers"]
            and table.get("values") == case["values"] and table.get("check_columns") is parameter
            and bool(table.get("anchor")) and table["anchor"] == card.get("anchor") and not table.get("prose_anchor"))
    exact = (len(cards) == 1 and cards[0]["rank"] == 1 and cards[0]["page"] == page
             and (not parameter or cards[0].get("index") == case["index"])
             and cards[0]["match"] == "passage" and cards[0]["verified"] is True)
    return dict(index=case["index"], subset=case["part"], hits=len(hits), source=source, label=label,
                quoted=quoted, grid=grid, pdf=exact, cards=cards, verified=source and label and quoted and grid and exact,
                prompt_sha256=sha256(case["prompt"].encode()).hexdigest(), row_sha256=sha256(row.encode()).hexdigest())


def _prepare(root: Path, pdf_dir: Path, converted_dir: Path) -> tuple[dict, dict]:
    from tools.research_qa import audit_multi_evidence as qa
    from tools.research_qa.converted_evidence_audit import prepare_converted_document

    db = root / "db"
    db.mkdir(exist_ok=True)
    (root / "pdfs").mkdir(exist_ok=True)
    plan, _ = turns._fixture("heldout")
    manifest, signatures, paths = {}, {}, {}
    for key, spec in plan["sources"].items():
        pdf = pdf_dir / f"{key}.pdf"
        path = root / "markdown" / key / f"{key}.md"
        chunks, info = prepare_converted_document(pdf, path, converted_dir / key, spec["pages"], [], reuse=spec)
        signatures[key] = {k: info[k] for k in ("config", "converter", "sha256")}
        shutil.copyfile(pdf, root / "pdfs" / pdf.name)
        paths[key] = str(path)
        for hit in chunks:
            hit["meta"]["source_path"] = str(path)
        qa.write_doc_chunks(db, key, chunks)
        manifest[key] = {"path": str(path), "num_chunks": len(chunks), "index_status": "ready"}
    qa.save_docs_index(db, manifest)
    if len({(v["config"], v["converter"]) for v in signatures.values()}) != 1:
        raise ValueError("The eight papers must use the same converter and configuration")
    return paths, signatures


def _run(root: Path, pdf_dir: Path, converted_dir: Path, scope: str, subset: str, browser: bool,
         parameter: bool = False, indices: list[int] | None = None) -> dict:
    from fastapi.testclient import TestClient

    from api.main import app
    from api.routers import chat as router
    from kb.llm import DeepSeekChat
    if parameter:
        from tools.research_qa.audit_estimate_table import PAPER, audit
    else:
        from tools.research_qa.audit_grouped_table_cells import PAPER, audit
    from tools.research_qa.audit_pdf_glyphs import check_cards
    from tools.research_qa.converted_evidence_audit import split_pages
    from tools.research_qa.local_reader_audit import reader_session

    settings = router.get_settings()
    if settings.db_dir != root / "db" or settings.chat_db_path != root / "chat.sqlite3":
        raise ValueError("The fixture must run in an isolated profile")
    paths, sources = _prepare(root, pdf_dir, converted_dir)
    source = Path(paths[PAPER])
    grid = audit(root / "pdfs" / source.with_suffix(".pdf").name, source)
    pages = split_pages(source.read_text(encoding="utf-8"), 17 if parameter else 102)
    cases = _parameter_cases(pages[3]) if parameter else _cases(pages[49], subset)
    if indices is not None:
        cases = [case for case in cases if case["index"] in indices]
        if not cases or len(cases) != len(indices):
            raise ValueError("Repeated or out-of-range row number")
    limit = router.LocalEvidenceTurnBody(prompt="probe").top_k
    results = {}
    client = TestClient(app)
    try:
        with (
            patch.object(DeepSeekChat, "__init__", side_effect=AssertionError("Unexpected model call")) as init,
            reader_session(root) if browser else nullcontext() as reader,
        ):
            for mode in (("selected", "library") if scope == "both" else (scope,)):
                totals = Counter()
                rows = []
                for case in cases:
                    request = dict(query_scope="library", prompt=case["prompt"])
                    if mode == "selected":
                        request.update(query_scope="current_paper", source_lock_path=str(source))
                    started = time.perf_counter()
                    conv, payload, hits = turns._ask(client, router, str(case["index"]), request, set(paths.values()), limit)
                    ms = round((time.perf_counter() - started) * 1000)
                    response = client.get(f"/api/conversations/{conv}/messages_page")
                    response.raise_for_status()
                    saved = response.json()["messages"][-1]
                    cards = check_cards(client, conv, hits, root / "pdfs", parameter=parameter) if hits else []
                    item = _check(case, str(source), hits, payload["answer"], saved, cards)
                    item["turn_review_ms"] = ms
                    if reader and item["verified"]:
                        page, = reader(conv, hits, grouped=not parameter, parameter=parameter)["pages"]
                        if parameter and any(page[k] != cards[0][k] for k in ("index", "glyphs")):
                            raise ValueError("Browser selected a different physical row")
                        if (page["regions"] != cards[0]["boxes"] or any(
                            page[k] != cards[0][k] for k in ("page", "rank", "alphanumeric", "digits", "verified")
                        )):
                            raise ValueError("Browser and saved PDF card disagree")
                        item["browser"] = True
                        item["reader"] = page
                    rows.append(item)
                    totals.update({k: int(item.get(k, False)) for k in (
                        "source", "label", "quoted", "grid", "pdf", "verified", "browser",
                    )})
                    print(mode, case["index"], item["verified"], ms, file=sys.stderr, flush=True)
                results[mode] = {"totals": dict(totals, cases=len(rows)), "rows": rows}
            init.assert_not_called()
    finally:
        client.close()
        router.get_chat_store.cache_clear()
        router.get_settings.cache_clear()
    return dict(sources=sources, default_top_k=limit, grid=grid, results=results)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", required=True, type=Path)
    parser.add_argument("--converted-dir", required=True, type=Path)
    parser.add_argument("--scope", choices=("both", "selected", "library"), default="both")
    parser.add_argument("--table", choices=("grouped", "parameter"), default="grouped")
    parser.add_argument("--rows", nargs="+", type=int, help="One-based physical row numbers for targeted reruns")
    parser.add_argument("--subset", choices=("all", "initial", "remaining"), default="all")
    parser.add_argument("--browser", action="store_true", help="Reopen verified rows with the production web build")
    args = parser.parse_args()
    if args.table == "parameter" and args.subset != "all":
        parser.error("--subset applies to the grouped table only")
    if "api.main" in sys.modules or "kb.config" in sys.modules:
        raise RuntimeError("Start the audit in a fresh process")
    with TemporaryDirectory(prefix="pi-zaya-row-check-") as folder:
        root = Path(folder).resolve()
        with patch.dict(os.environ, turns._environment(root), clear=True), turns._local_network():
            with patch("dotenv.load_dotenv", return_value=False):
                result = _run(root, args.pdf_dir.resolve(strict=True), args.converted_dir.resolve(strict=True),
                              args.scope, args.subset, args.browser, args.table == "parameter", args.rows)
            if "openai" in sys.modules:
                raise RuntimeError("Unexpected model SDK")
    print(json.dumps(result, indent=2))
    counts = [d["totals"] for d in result["results"].values()]
    return int(any(n["cases"] != n["verified"] or args.browser and n["browser"] != n["cases"] for n in counts))


if __name__ == "__main__":
    raise SystemExit(main())
