"""Exercise the key-free API at its default candidate limit in a disposable library.

Run this as a standalone process. Only public PDFs matching the frozen fixture
are accepted. Results contain counts and task IDs, never passages or file paths.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import sys
from collections import Counter
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]


def _fixture(collection: str) -> tuple[dict, dict[str, str]]:
    """Keep the same questions and source selectors when adding unrelated papers."""
    from tools.research_qa import audit_multi_evidence as qa

    if collection != "mixed":
        return qa.load_plan(qa.COLLECTIONS[collection]), {}
    sources, folders, cases = {}, {}, []
    for group, path in qa.MIXED_COLLECTIONS.items():
        plan = qa.load_plan(path)
        cases.extend(plan["cases"])
        for key, spec in plan["sources"].items():
            if key in sources:
                raise ValueError("Repeated paper in the mixed fixture")
            sources[key] = spec
            folders[key] = group
    if len(cases) != len({c["id"] for c in cases}):
        raise ValueError("Repeated question in the mixed fixture")
    editions = {s["sha256"] for s in sources.values()}
    if len(editions) != len(sources):
        raise ValueError("Repeated PDF in the scored collections")
    # The independent manifests pin hashes but omit physical page counts.
    extra_pages = {"dncnn": 13, "noise2noise": 12, "noise2void": 9, "noise2self": 16,
                   "adam": 15, "adamw": 19, "self2self": 9, "noisier2noise": 9}
    for label in ("denoising_v1", "optimizers_20261019", "single_image_20261018"):
        path = ROOT / "docs" / f"research_qa_independent_{label}.json"
        for doc in json.loads(path.read_text(encoding="utf-8"))["docs"]:
            key, sha = doc["id"], doc["pdfSha256"]
            if key not in extra_pages or key in sources or not re.fullmatch("[a-f0-9]{64}", sha):
                raise ValueError("Invalid additional source identity")
            pages = extra_pages.pop(key)
            if sha in editions:
                continue
            sources[key] = {"sha256": sha, "pages": pages}
            folders[key] = "independent"
            editions.add(sha)
    if extra_pages or len(sources) != 25:
        raise ValueError("The mixed fixture requires 25 distinct PDF editions")
    return {"sources": sources, "cases": cases}, folders


def _environment(root: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items()
           if not k.upper().startswith(("KB_", "OPENAI_", "QWEN_", "DEEPSEEK_", "DASHSCOPE_"))
           and not k.lower().endswith("_proxy")}
    return {
        **env, "KB_APP_DATA_DIR": str(root), "KB_TEST_DATA_ROOT": str(root), "KB_TEST_ISOLATED": "1",
        "KB_UPDATE_CHECK_ENABLED": "0", "KB_USER_ISSUES_REMOTE_ENABLED": "0", "PYTHON_DOTENV_DISABLED": "1",
        "NO_PROXY": "*",
    }


@contextmanager
def _local_network():
    """Catch HTTP attempts even if a proxy listens on localhost or an error is swallowed."""
    import requests

    blocked = []
    resolve = socket.getaddrinfo
    loopback = {"127.0.0.1", "::1"}

    def deny(*args, **kwargs):
        blocked.append(True)
        raise AssertionError("Unexpected network operation in the offline audit")

    def local_dns(host, *args, **kwargs):
        if host not in loopback and host != "localhost":
            deny()
        return resolve(host, *args, **kwargs)

    def local_only(connect):
        def checked(sock, address):
            # Windows asyncio also creates a loopback socket pair.
            if not isinstance(address, tuple) or address[0] not in loopback:
                deny()
            return connect(sock, address)
        return checked

    with (
        patch.object(requests.Session, "send", deny),
        patch.object(socket, "getaddrinfo", local_dns),
        patch.object(socket.socket, "connect", local_only(socket.socket.connect)),
        patch.object(socket.socket, "connect_ex", local_only(socket.socket.connect_ex)),
    ):
        yield
    if blocked:
        raise RuntimeError("The offline audit attempted HTTP or external network access")


def _covers(hit: dict, group: dict) -> bool:
    from tools.research_qa.audit_multi_evidence import covers

    meta = hit["meta"]
    return covers({**hit, "meta": {**meta, "source_path": Path(meta["source_path"]).name}}, group)


def _check_pages(client, conv: str, payload: dict, slots: list[dict], prompt: str) -> None:
    """Exercise both the normal page and a page starting with the reply."""
    from kb.evidence_questions import question_parts

    expected = re.findall(r"^-[^\n]* \[(\d+)\]\.$", payload["answer"], re.MULTILINE)
    url = f"/api/conversations/{conv}/messages_page"
    previous = None
    parts = question_parts(prompt)
    for limit in (1, 24):
        page = client.get(url, params={"limit": limit, "render_packet_only": int(limit == 1)})
        page.raise_for_status()
        message = page.json()["messages"][-1]
        packet = message["meta"]["paper_guide_contracts"]["render_packet"]
        review = message["meta"].get("local_evidence_review", [])
        other = message["meta"].get("local_evidence_other_pages", [])
        if (message["id"] != payload["assistant_message_id"] or message["refs_user_msg_id"] != payload["user_message_id"]
                or packet["answer_markdown"] != payload["answer"] or (previous and (packet, review, other) != previous)):
            raise ValueError("Reference packet or message owner changed across pages")
        previous = packet, review, other
    links = re.findall(r"\[(\d+)\]\(#(kb-cite-[^\s)]+)\)", packet["rendered_body"])
    cards = {d["anchor"]: d for d in packet["cite_details"]}
    if not expected or len(links) != len(expected) or len(cards) != len(expected):
        raise ValueError(f"Expected {len(expected)} visible citations, received {len(links)} links and {len(cards)} cards")
    if len(other) > 2 or len({e["slot"] for e in other}) != len(other):
        raise ValueError("Ambiguous manual page list")
    for item in other:
        rank = item["slot"]
        owner = cards.get(item["source_anchor"])
        if not 1 <= rank <= len(slots) or str(rank) in expected or not owner:
            raise ValueError("Extra page is also a citation or has no paper")
        slot = slots[rank - 1]
        if (slot["source_path"] != owner["source_path"] or slot["page_start"] != item["page"]
                or slot["page_end"] != item["page"] or any(
                    row["source_path"] == owner["source_path"] and row["page_start"] == item["page"]
                    for row in cards.values())):
            raise ValueError("Extra page is ambiguous or does not match the saved record")
    if len(review) != len(parts):
        raise ValueError("Subquestion count changed after reopening the message")
    for part, row in zip(parts, review):
        anchors = row["anchors"]
        if (not " ".join(part.text.split()).strip(" ,，").startswith(row["question"].removesuffix("…"))
                or row["status"] not in {"missing", "partial", "matched"}
                or (row["status"] == "missing") != (not anchors)
                or not set(anchors).issubset(cards) or len(anchors) > 2 or len(set(anchors)) != len(anchors)):
            raise ValueError("Subquestion hint was detached from the visible excerpts")
    for original, (number, anchor) in zip(expected, links):
        slot = slots[int(original) - 1]
        card = cards[anchor]
        quotes = [s["text"] for s in card["card_view"]["sections"] if s["id"] == "evidence"]
        if (card["num"] != int(number) or card["answer_hit_num"] != int(original)
                or card["evidence_source"] != "local_evidence_excerpt" or card["citation_route"] != "system_a"
                or quotes != [card["evidence_quote"]] or card["card_evidence"] != card["evidence_quote"]
                or card["reader_evidence_quote"] != slot["evidence_quote"].strip()
                or card["evidence_quote"] != card["reader_evidence_quote"]
                or any(card[k] != slot[k] for k in ("source_path", "page_start", "page_end"))):
            raise ValueError(f"Unexpected card at candidate {original}")


def _review(client, router, conv: str, payload: dict, paths: set[str], limit: int) -> list[dict]:
    from kb.evidence_precision import cited_passage

    router.get_chat_store.cache_clear()
    store = router.get_chat_store()
    messages = store.get_messages(conv)
    if (len(messages) != 2 or messages[1]["content"] != payload["answer"]
            or not messages[1]["meta"].get("local_evidence_only")):
        raise ValueError("Reopened conversation differs from the API response")
    hits = store.list_message_refs(conv).get(payload["user_message_id"], {}).get("hits", [])
    slots = messages[1]["meta"]["answer_quality"]["citation_plan"].get("slots", [])
    if not len(slots) == len(hits) == payload["hit_count"] <= limit:
        raise ValueError("Unexpected persisted candidate or citation count")
    for index, (slot, hit) in enumerate(zip(slots, hits), 1):
        meta = hit["meta"]
        if (slot["candidate_hits"] != [index] or meta["ref_answer_citation_num"] != index
                or slot["source_path"] not in paths or slot["evidence_quote"] != cited_passage(hit)[:900]
                or any(slot[k] != meta[k] for k in ("source_path", "page_start", "page_end"))):
            raise ValueError(f"Unexpected source, page or quote at position {index}")
    metrics = payload["agent_trace"]["phase_metrics"]
    url = f"/api/messages/{payload['assistant_message_id']}/agent-trace"
    trace = client.get(url, params={"conv_id": conv})
    if (trace.status_code != 200 or trace.json()["schema_errors"] or any(r["calls"] for r in metrics.values())
            or trace.json()["agent_trace"]["phase_metrics"] != metrics
            or client.get(url, params={"conv_id": "wrong-conversation"}).status_code != 404):
        raise ValueError("Unexpected provider call, trace or conversation binding")
    _check_pages(client, conv, payload, slots, messages[0]["content"])
    return hits


def _ask(client, router, case_id: str, body: dict, allowed: set[str], limit: int) -> tuple[str, dict, list[dict]]:
    conv = router.get_chat_store().create_conversation("Local evidence audit")
    response = client.post(f"/api/conversations/{conv}/local-evidence-turn", json=body)
    if response.status_code != 200:
        raise ValueError(f"Local turn failed for {case_id} with HTTP {response.status_code}")
    payload = response.json()
    if payload["hit_count"] == 0:
        if any(r["calls"] for r in payload["agent_trace"]["phase_metrics"].values()):
            raise ValueError("Unexpected provider call for a query with no hits")
        return conv, payload, []
    return conv, payload, _review(client, router, conv, payload, allowed, limit)


def _matched_groups(answer: str, hits: list[dict], groups: list[dict]) -> dict[str, list[int]]:
    """Report one-based group positions without emitting question text, paths or excerpts."""
    from kb.evidence_precision import cited_passage
    from tools.research_qa.offline_turn_audit import visible_groups

    quotes = [{**h, "text": cited_passage(h)[:900]} for h in hits]
    return {
        "found": [i for i, g in enumerate(groups, 1) if any(_covers(h, g) for h in hits)],
        "quoted": [i for i, g in enumerate(groups, 1) if any(_covers(h, g) for h in quotes)],
        "shown": [i for i, g in enumerate(groups, 1) if visible_groups(answer, hits, [g], _covers)[1]],
    }


def _compare_parts(client, router, case, body, allowed, limit, answer, hits, counts: Counter) -> None:
    """Measure separate requests. No expected terms or pages enter a prompt."""
    from tools.research_qa.offline_turn_audit import visible_groups

    parts = [s.strip() for s in re.split(r"(?<=[?？])\s*", body["prompt"]) if s.strip()]
    if len(parts) < 2:
        return
    groups = case["groups"]

    def matches(text, rows, prefix):
        n, _ = visible_groups(text, rows, groups, _covers)
        counts[f"{prefix}_visible"] += n
        counts[f"{prefix}_hits"] += len(rows)
        matched = _matched_groups(text, rows, groups)
        return {k: set(matched[k]) for k in ("found", "shown")}

    counts.update(prompts=1, parts=len(parts), groups=len(groups))
    original = matches(answer, hits, "original")
    separate = {"found": set(), "shown": set()}
    for prompt in parts:
        _, payload, rows = _ask(client, router, case["id"], {**body, "prompt": prompt}, allowed, limit)
        if not rows:
            counts["no_hits"] += 1
            continue
        for k, covered in matches(payload["answer"], rows, "separate").items():
            separate[k].update(covered)
    for k, initial in original.items():
        counts[f"lost_{k}"] += len(initial - separate[k])
        counts[f"gained_{k}"] += len(separate[k] - initial)
        for mode, covered in (("original", initial), ("separate", separate[k]), ("combined", initial | separate[k])):
            counts[f"{mode}_{k}"] += len(covered)
            counts[f"{mode}_{k}_complete"] += int(len(covered) == len(groups))


def _turns(
    client, router, cases: list[dict], paths: dict[str, str], scope: str, limit: int,
    *, reader: Callable | None = None, compare_parts: bool = False, pdf_cards: Path | None = None,
    other_pages: bool = False,
) -> dict:
    from tools.research_qa.offline_turn_audit import visible_groups

    totals = Counter()
    if reader is not None and pdf_cards is not None:
        totals.update(reader_cases=0, reader_cards=0, reader_skipped=0)
    comparison = Counter()
    details = {}
    matches = {}
    for case in cases:
        groups = case["groups"]
        # Only the source identities enter the request. The expected page and
        # words remain local to the scorer. Omit top_k to use the real default.
        allowed = list(dict.fromkeys(paths[g["paper"]] for g in groups))
        body = {"prompt": case["query"], "query_scope": "library"}
        if scope == "selected":
            if len(allowed) == 1:
                body.update(query_scope="current_paper", source_lock_path=allowed[0])
            else:
                body.update(query_scope="basket", prompt_context={"items": [{"sourcePath": p} for p in allowed]})
        else:
            allowed = list(paths.values())
        conv, payload, hits = _ask(client, router, case["id"], body, set(allowed), limit)
        if compare_parts:
            _compare_parts(client, router, case, body, set(allowed), limit, payload["answer"], hits, comparison)
        visible, matched = visible_groups(payload["answer"], hits, groups, _covers)
        if not hits or not visible:
            raise ValueError(f"No visible source excerpts for {case['id']}")
        matches[case["id"]] = _matched_groups(payload["answer"], hits, groups)
        found = len(matches[case["id"]]["found"])
        details[case["id"]] = {"found": found, "shown": matched, "groups": len(groups)}
        if pdf_cards is not None:
            from tools.research_qa.audit_pdf_glyphs import check_cards

            cards = check_cards(client, conv, hits, pdf_cards)
            if len(cards) != visible:
                raise ValueError("Saved card count differs from the visible excerpts")
            details[case["id"]]["pdf_cards"] = cards
            totals.update(pdf_verified=sum(card["verified"] for card in cards))
            totals.update("pdf_" + card["match"] for card in cards)
            if reader is not None:
                from tools.research_qa.local_reader_audit import replay_verified_cards

                try:
                    checked = replay_verified_cards(reader, conv, hits, cards)
                except Exception as exc:
                    raise RuntimeError(f"Reader verification failed for {scope}/{case['id']}") from exc
                if checked is None:
                    details[case["id"]]["reader_skipped"] = "requires_four_verified_cards"
                    totals["reader_skipped"] += 1
                else:
                    details[case["id"]]["reader"] = checked
                    totals.update(reader_cases=1, reader_cards=len(cards))
        elif reader is not None:
            details[case["id"]]["reader"] = reader(conv, hits)
        if other_pages and reader is not None:
            url = f"/api/conversations/{conv}/messages_page"
            message = client.get(url, params={"limit": 1}).json()["messages"][-1]
            ranks = [e["slot"] for e in message["meta"].get("local_evidence_other_pages", [])]
            if ranks:
                try:
                    extra = reader(conv, hits, other=True)
                except Exception as exc:
                    raise RuntimeError(f"Additional page check failed for {scope}/{case['id']}") from exc
                if [entry["rank"] for entry in extra["pages"]] != ranks:
                    raise ValueError("Other reader targets differ from the saved slots")
                details[case["id"]]["other_pages"] = extra["pages"]
                totals.update(other_page_cases=1, other_pages=len(ranks),
                              other_verified=sum(p["verified"] for p in extra["pages"]),
                              other_partial=sum(p["match"] == "partial" for p in extra["pages"]))
        totals.update(cases=1, groups=len(groups), slots=len(hits), visible=visible,
                      found=found, complete=int(found == len(groups)),
                      shown=matched, shown_full=int(matched == len(groups)))
    result = {"totals": dict(totals), "questions": details, "matched_groups": matches}
    if compare_parts:
        result["parts_comparison"] = dict(comparison)
    return result


def _audit(
    root: Path, pdf_dir: Path, collection: str, reader_scope: str | None = None, compare_parts: bool = False,
    reader_cases: list[str] | None = None, *, full_conversion: bool = False, pdf_cards: bool = False,
    replay_verified: bool = False, other_pages: bool = False, converted_dir: Path | None = None,
) -> dict:
    from fastapi.testclient import TestClient

    from api.main import app
    from api.routers import chat as router
    from kb.llm import DeepSeekChat
    from tools.research_qa import audit_multi_evidence as qa
    from tools.research_qa.local_reader_audit import reader_session

    full_conversion = full_conversion or converted_dir is not None
    if replay_verified and (not pdf_cards or reader_scope or compare_parts):
        raise ValueError("Verified replay requires the PDF card audit in both scopes")
    if other_pages and not (replay_verified or reader_scope):
        raise ValueError("Other page checks require a reader run")
    settings = router.get_settings()
    db, md = root / "db", root / "markdown"
    if settings.db_dir != db or settings.chat_db_path != root / "chat.sqlite3":
        raise ValueError("Test data must stay in the temporary profile")
    for folder in (db, md, root / "pdfs"):
        folder.mkdir(exist_ok=True)
    plan, folders = _fixture(collection)
    tasks = plan["cases"]
    if reader_cases:
        by_id = {c["id"]: c for c in tasks}
        if not reader_scope or not set(reader_cases).issubset(by_id):
            raise ValueError("Reader case IDs must belong to the selected collection and require --reader-only")
        tasks = [by_id[key] for key in dict.fromkeys(reader_cases)]
    elif reader_scope:
        tasks = tasks[:1]
    manifest, paths, sources = {}, {}, {}
    for key, spec in plan["sources"].items():
        source = pdf_dir / folders.get(key, "") / f"{key}.pdf"
        pages = qa._pages(source, spec)
        if reader_scope or pdf_cards:
            shutil.copyfile(source, root / "pdfs" / source.name)
        if full_conversion:
            from tools.research_qa.converted_evidence_audit import prepare_converted_document

            path = md / key / f"{key}.md"
            chunks, sources[key] = prepare_converted_document(
                source, path, (converted_dir or root / "converted") / key, len(pages), tasks,
                reuse=spec if converted_dir is not None else None,
            )
        else:
            path = md / f"{key}.md"
            path.write_text("\n\n".join(f"<!-- kb_page: {n} -->\n\n{t}" for n, t in enumerate(pages, 1)), encoding="utf-8")
            chunks = qa._chunks(pages, key)
        paths[key] = str(path)
        for hit in chunks:
            hit["meta"]["source_path"] = str(path)
        qa.write_doc_chunks(db, key, chunks)
        manifest[key] = {"path": str(path), "num_chunks": len(chunks), "index_status": "ready"}
    if converted_dir is not None and len({(s["config"], s["converter"]) for s in sources.values()}) != 1:
        raise ValueError("Cannot mix different converter versions or configurations in a replay")
    qa.save_docs_index(db, manifest)
    limit = router.LocalEvidenceTurnBody(prompt="probe").top_k
    client = TestClient(app)
    try:
        with patch.object(DeepSeekChat, "__init__", side_effect=AssertionError("Unexpected model call")) as init:
            scopes = (reader_scope,) if reader_scope else ("library", "selected")
            # A second conversion would create another index and different conversations.
            with (reader_session(root) if reader_scope or replay_verified else nullcontext()) as reader:
                results = {s: _turns(client, router, tasks, paths, s, limit, reader=reader,
                                     compare_parts=compare_parts, pdf_cards=root / "pdfs" if pdf_cards else None,
                                     other_pages=other_pages)
                           for s in scopes}
            init.assert_not_called()
        if full_conversion:
            results["converted_sources"] = sources
        return {"collection": collection, "default_top_k": limit, **results}
    finally:
        client.close()
        router.get_chat_store.cache_clear()
        router.get_settings.cache_clear()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", choices=("reading", "optics", "vision", "mixed", "heldout"), required=True,
                        help="mixed reads reading, optics, vision and independent subdirectories under --pdf-dir")
    parser.add_argument("--pdf-dir", required=True, type=Path)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--full-conversion", action="store_true",
                        help="Convert every complete PDF locally without a model and index the original Markdown")
    inputs.add_argument("--converted-dir", type=Path,
                        help="Rebuild the isolated library from a fresh audit_converted_outputs.py conversion")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare-parts", action="store_true",
                      help="Also query explicit subquestions separately in the same source scope")
    mode.add_argument("--pdf-cards", action="store_true",
                      help="Check every saved PDF card via page-info and independent glyph centres")
    parser.add_argument("--replay-verified", action="store_true",
                        help="With --pdf-cards, open each verified four-card conversation in Chromium and count skips")
    mode.add_argument("--reader-only", choices=("library", "selected"),
                      help="Verify reader navigation in Chromium with a local web build (default: first question)")
    parser.add_argument("--reader-case", action="append", help="Question ID to verify with --reader-only (repeatable)")
    parser.add_argument("--other-pages", action="store_true",
                        help="Check manual navigation separately, reporting partial PDF matches as unverified")
    args = parser.parse_args()
    if args.reader_case and not args.reader_only:
        parser.error("--reader-case requires --reader-only")
    if args.replay_verified and not args.pdf_cards:
        parser.error("--replay-verified requires --pdf-cards")
    pdf_dir = args.pdf_dir.resolve(strict=True)
    if "api.main" in sys.modules or "kb.config" in sys.modules:
        raise RuntimeError("Run the API audit in a fresh process")
    sys.path.insert(0, str(ROOT))

    with TemporaryDirectory(prefix="pi-zaya-turn-audit-") as tmp:
        root = Path(tmp).resolve()
        with patch.dict(os.environ, _environment(root), clear=True), _local_network():
            with patch("dotenv.load_dotenv", return_value=False):
                result = _audit(root, pdf_dir, args.collection, args.reader_only, args.compare_parts, args.reader_case,
                                full_conversion=args.full_conversion, pdf_cards=args.pdf_cards,
                                replay_verified=args.replay_verified, other_pages=args.other_pages,
                                converted_dir=args.converted_dir)
            if "openai" in sys.modules:
                raise RuntimeError("The key-free audit loaded the model SDK")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
