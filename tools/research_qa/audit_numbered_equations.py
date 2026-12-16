"""Offline, post-conversion check of equation lookups through the saved conversation API.

Use after the independent pixel and measured display checks. The 180 targets
exclude the unnumbered image. A verified image action is never a quotation.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.research_qa import audit_default_local_turns as offline
from tools.research_qa import audit_measured_displays as measures
from tools.research_qa.audit_numbered_figures import _prepare
from tools.research_qa.audit_printed_notation import _CROPS, NUMBERED_CROPS


def _expected(converted: Path):
    inventory = defaultdict(dict)
    by_paper = {}
    images = [(paper, page, tag, True) for paper, page, tag, *_ in _CROPS + NUMBERED_CROPS if tag]
    literals = [(measures._KEY, page, tag, False) for page, tags in measures._TAGS.items() for tag in tags.split()]
    for paper, page, tag, is_image in images + literals:
        assets = converted / paper / "assets"
        if paper not in by_paper:
            by_paper[paper] = json.loads((assets / "equation_index.json").read_text(encoding="utf-8"))["equations"]
        match, = [e for e in by_paper[paper] if e.get("page_start") == e.get("page_end") == page
                  and e.get("equation_tag") == tag]
        if paper in inventory[tag] or (match.get("evidence_status") == "image_only") != is_image:
            raise ValueError("Inconsistent equation index")
        digest = ""
        if is_image:
            name = match["asset_name"]
            if Path(name).name != name or not name.startswith(f"page_{page}_eq_") or not name.endswith(".png"):
                raise ValueError("Invalid equation asset")
            digest = sha256((assets / name).read_bytes()).hexdigest()
        quote = match["equation_markdown"]
        if bool(digest) == bool(quote):
            raise ValueError("Image and literal evidence must be disjoint")
        inventory[tag][paper] = dict(page=page, anchor=match["anchor_id"], sha256=digest, quote=quote,
                                     asset=match.get("asset_name", ""))
    if (len(images), len(literals), len(inventory)) != (112, 68, 115):
        raise ValueError("Unexpected lookup inventory")
    return inventory


def _score(meta: dict, answer: str, tag: str, owners: dict, paths: dict, selected: str) -> dict:
    slots = meta["answer_quality"]["citation_plan"]["slots"]
    packet = meta["paper_guide_contracts"]["render_packet"]
    images = meta.get("local_equation_locations", [])
    cards = packet["cite_details"]
    if packet["answer_markdown"] != answer or len(slots) > 6 or len(cards) + len(images) > 4:
        raise ValueError("Changed answer or excess candidates")
    found, opened, quoted = [], [], []
    for i, s in enumerate(slots, 1):
        key = Path(s["source_path"]).stem
        if (key not in paths or paths[key] != s["source_path"] or selected and key != selected
                or s["candidate_hits"] != [i]):
            raise ValueError("Candidate outside the requested scope")
        expected = owners.get(key)
        if not expected or not s.get("page_start") == s.get("page_end") == expected["page"]:
            continue
        card = [c for c in cards if c["answer_hit_num"] == i]
        link = [l for l in images if l["slot"] == i]
        quote = expected["quote"]
        if quote:
            if s["evidence_quote"] != quote:
                continue
            found.append(key)
            if (len(card) == 1 and not link and card[0]["source_path"] == paths[key]
                    and card[0]["page_start"] == card[0]["page_end"] == expected["page"]
                    and card[0]["reader_evidence_quote"] == quote and quote + f" [{i}]." in answer):
                quoted.append(key)
        elif (s.get("equation_tag") == tag and s.get("image_sha256") == expected["sha256"]
              and s.get("claim_type") == "formula_location_claim" and s.get("cite_policy") == "locate_only"
              and s.get("anchor_id") == expected["anchor"] and s.get("block_id")
              and s.get("evidence_quote") == "" and not card):
            found.append(key)
            if (len(link) == 1 and link[0]["tag"] == tag and link[0]["page"] == expected["page"]
                    and link[0]["line"] in packet["rendered_body"].splitlines()
                    and f"Equation ({tag}) · page {expected['page']} · source image" in link[0]["line"]):
                opened.append(key)
    return dict(tag=tag, selected=selected, expected=list(owners), found=found, images=opened, quotes=quoted,
                candidates=len(slots), actions=len(cards) + len(images),
                notice="Several papers use this equation number" in answer)


def _ask(client, router, tag, expected, paths, selected, jobs=None):
    prompt = f"What does Equation ({tag}) show?"
    request = {"prompt": prompt, "query_scope": "library"}
    if selected:
        request.update(query_scope="current_paper", source_lock_path=paths[selected])
    conv = router.get_chat_store().create_conversation("Local equation audit")
    response = client.post(f"/api/conversations/{conv}/local-evidence-turn", json=request)
    response.raise_for_status()
    payload = response.json()
    if any(metric["calls"] for metric in payload["agent_trace"]["phase_metrics"].values()):
        raise ValueError("Unexpected model call")
    router.get_chat_store.cache_clear()
    rows = []
    for limit in (1, 24):
        page = client.get(f"/api/conversations/{conv}/messages_page",
                          params={"limit": limit, "render_packet_only": int(limit == 1)})
        page.raise_for_status()
        msg = page.json()["messages"][-1]
        if (msg["id"] != payload["assistant_message_id"] or msg["refs_user_msg_id"] != payload["user_message_id"]
                or msg["meta"].get("local_evidence_only") is not True):
            raise ValueError("Incorrect reply or owner")
        rows.append(_score(msg["meta"], payload["answer"], tag, expected, paths, selected))
    if rows[0] != rows[1] or rows[0]["candidates"] != payload["hit_count"]:
        raise ValueError("Saved equation lookup changed across pages")
    if jobs is not None and _passed(rows[0]):
        _jobs(conv, msg["meta"], expected, selected, tag, jobs)
    return rows[0]


def _passed(row):
    shown = row["images"] + row["quotes"]
    expected = set(row["expected"])
    return (len(set(shown)) == len(shown) == row["actions"] == min(4, len(expected))
            and set(shown) <= expected and set(row["found"]) == expected
            and row["candidates"] == len(expected) and row["notice"] == (len(expected) > 1))


def _summarize(rows):
    totals = {k: sum(len(r[k]) for r in rows) for k in ("found", "images", "quotes", "expected")}
    totals.update(queries=len(rows), passed=sum(map(_passed, rows)), notices=sum(r["notice"] for r in rows),
                  max_actions=sum(min(4, len(r["expected"])) for r in rows),
                  actions=sum(r["actions"] for r in rows))
    return {"totals": totals, "rows": rows}


def _jobs(conv, meta, expected, selected, tag, jobs):
    cards = meta["paper_guide_contracts"]["render_packet"]["cite_details"]
    slots = meta["answer_quality"]["citation_plan"]["slots"]
    images = meta.get("local_equation_locations", [])
    for image in images:
        slot = slots[image["slot"] - 1]
        key = Path(slot["source_path"]).stem
        target = expected[key]
        jobs["images"].append(dict(conv=conv, selected=selected, paper=key, tag=tag, page=target["page"],
                                   anchor=target["anchor"], block=slot["block_id"], slot=image["slot"],
                                   asset=target["asset"], links=len(images), cards=len(cards)))
    if cards and selected:
        jobs["measurements"].append(dict(conv=conv, tag=tag, paper=selected, page=expected[selected]["page"]))


def _check_images(root, tasks):
    import subprocess

    from tools.research_qa.local_reader_audit import reader_server

    script = Path(__file__).with_name("check_equation_reader.mjs").resolve()
    with reader_server() as port:
        run = subprocess.run(["node", str(script)], cwd=root, check=True, timeout=120 * len(tasks) + 60,
                             input=json.dumps({"port": port, "rows": tasks}), stdout=subprocess.PIPE,
                             text=True, encoding="utf-8")
    rows = json.loads(run.stdout)
    if len(rows) != len(tasks):
        raise ValueError("Incomplete image replay")
    return [{**{k: task[k] for k in ("paper", "tag", "selected", "page", "slot", "asset")}, **row}
            for task, row in zip(tasks, rows)]


def _check_measurements(root, router, tasks):
    from tools.research_qa.local_reader_audit import reader_session

    rows = []
    with reader_session(root) as reader:
        for task in tasks:
            conv = task["conv"]
            refs, = router.get_chat_store().list_message_refs(conv).values()
            row = {k: task[k] for k in ("paper", "tag", "page")}
            result = reader(conv, refs["hits"], measurement=True)
            page, = result["pages"]
            if page["page"] != task["page"] or not page["verified"]:
                raise ValueError("Measurement replay selected a different page")
            rows.append(dict(row, passed=True, glyphs=page["alphanumeric"], digits=page["digits"],
                             regions=page["regions"]))
            if len(rows) % 10 == 0:
                print("measurement reader", len(rows), file=sys.stderr)
    return rows


def _run(root, pdf_dir, converted, reader=None):
    from fastapi.testclient import TestClient

    from api.main import app
    from api.routers import chat as router
    from kb.llm import DeepSeekChat

    if router.get_settings().db_dir != root / "db" or router.get_settings().chat_db_path != root / "chat.sqlite3":
        raise ValueError("Audit must use a private temporary profile")
    _, _, paths = _prepare(root, pdf_dir, converted)
    inventory = _expected(converted)
    jobs = defaultdict(list) if reader else None
    client = TestClient(app)
    try:
        with patch.object(DeepSeekChat, "__init__", side_effect=AssertionError("Unexpected model call")) as init:
            selected, library = [], []
            for tag, expected in sorted(inventory.items()):
                for source, target in expected.items():
                    selected.append(_ask(client, router, tag, {source: target}, paths, source, jobs))
                library.append(_ask(client, router, tag, expected, paths, "", jobs))
            results = {"selected": _summarize(selected), "library": _summarize(library)}
            if reader:
                import shutil

                if not all(map(_passed, selected + library)):
                    raise ValueError("Fix failed API checks before running the browser")
                (root / "pdfs").mkdir(exist_ok=True)
                for key in paths:
                    shutil.copyfile(pdf_dir / (key + ".pdf"), root / "pdfs" / (key + ".pdf"))
                if reader in ("images", "all"):
                    results["images"] = _check_images(root, jobs["images"])
                if reader in ("measurements", "all"):
                    results["measurements"] = _check_measurements(root, router, jobs["measurements"])
            init.assert_not_called()
        return results
    finally:
        client.close()
        router.get_chat_store.cache_clear()
        router.get_settings.cache_clear()


def audit(pdf_dir, converted, reader=None):
    with TemporaryDirectory() as folder:
        root = Path(folder).resolve()
        env = offline._environment(root)
        env.update(KB_MD_DIR=str(root / "markdown"), KB_DB_DIR=str(root / "db"))
        with patch.dict(os.environ, env, clear=True), offline._local_network():
            return _run(root, pdf_dir, converted, reader=reader)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", type=Path, required=True)
    parser.add_argument("--converted-dir", type=Path, required=True)
    parser.add_argument("--reader", choices=("images", "measurements", "all"),
                        help="Open all visible image actions or each single-paper text measurement in Chromium")
    args = parser.parse_args()
    results = audit(args.pdf_dir.resolve(), args.converted_dir.resolve(), args.reader)
    print(json.dumps(results, ensure_ascii=True))
    for key, count in (("images", 222), ("measurements", 68)):
        if key in results and (len(results[key]) != count or not all(r["passed"] for r in results[key])):
            return 1
    return int(any(not _passed(row) for k in ("selected", "library") for row in results[k]["rows"]))


if __name__ == "__main__":
    raise SystemExit(main())
