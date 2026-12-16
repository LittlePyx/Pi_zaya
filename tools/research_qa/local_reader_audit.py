"""Serve the disposable evidence fixture to the installed web Playwright client."""

from __future__ import annotations

import json
import socket
import subprocess
import threading
import time
from contextlib import contextmanager
from functools import partial
from pathlib import Path


def replay_verified_cards(reader, conv: str, hits: list[dict], cards: list[dict]) -> dict | None:
    """Run only the complete four-card journey. Fail on any browser/API disagreement."""
    if len(cards) != 4 or not all(c["verified"] and c["match"] == "passage" for c in cards):
        return None
    result = reader(conv, hits)
    if result["cards"] != len(cards) or len(result["pages"]) != len(cards):
        raise ValueError("Reader card count differs from the PDF audit")
    for card, page in zip(cards, result["pages"]):
        fields = ("rank", "page", "alphanumeric", "digits")
        if page["regions"] != card["boxes"] or any(page[key] != card[key] for key in fields):
            raise ValueError("Reader position differs from the PDF audit")
    return result


@contextmanager
def reader_session(work: Path):
    """Reuse one loopback service per isolated library, with a fresh browser per question."""
    script = Path(__file__).with_name("check_local_reader.mjs").resolve()
    with reader_server() as port:
        yield partial(check_reader, work=work, script=script, port=port)


def _finish_reader_workers(previous: set[threading.Thread], timeout: float = 60) -> None:
    # Opening a reply can start a delayed reference scan, followed by
    # another worker. Keep both inside the offline profile until they stop.
    names = {"kb_refs_conv_warm_delay", "kb_refs_conv_warm", "kb_citation_card_polish"}
    deadline = time.monotonic() + timeout
    while True:
        pending = [t for t in threading.enumerate() if t not in previous and t.name in names]
        if not pending:
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError("Reference processing outlived the isolated reader")
        pending[0].join(timeout=remaining)


@contextmanager
def reader_server():
    import uvicorn

    from server import app

    if not (Path(__file__).resolve().parents[2] / "web" / "dist" / "index.html").is_file():
        raise RuntimeError("Build the web frontend before checking a reader journey")
    # Bind first, so no other process can take the port between discovery
    # and startup. Skip unrelated startup and background jobs in this profile.
    previous = set(threading.enumerate())
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", log_level="error", lifespan="off"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 15
            while not server.started:
                if not thread.is_alive() or time.monotonic() > deadline:
                    raise RuntimeError("Local reader server did not start")
                time.sleep(0.05)
            yield sock.getsockname()[1]
        finally:
            server.should_exit = True
            thread.join(timeout=15)
            if thread.is_alive():
                raise RuntimeError("Local reader server did not stop")
            _finish_reader_workers(previous)


def check_reader(conv: str, hits: list[dict], *, work: Path, script: Path, port: int, table: bool = False,
                 other: bool = False, grouped: bool = False, parameter: bool = False,
                 measurement: bool = False) -> dict:
    from kb.evidence_precision import cited_passage
    from tools.research_qa.audit_pdf_glyphs import check_centers, glyph_verdict

    if sum((table, other, grouped, parameter, measurement)) > 1:
        raise ValueError("Choose one reader journey at a time")
    run = subprocess.run(
        ["node", str(script)], cwd=work, check=True, timeout=210,
        input=json.dumps({"port": port, "conv": conv, "table": table, "other": other,
                          "grouped": grouped, "parameter": parameter, "measurement": measurement}),
        text=True, encoding="utf-8", stdout=subprocess.PIPE,
    )
    result = json.loads(run.stdout)
    pages = result["pages"]
    expected = 1 if grouped or parameter or measurement else 2 if table else 4
    valid_count = 1 <= len(pages) <= 2 and not result["cards"] if other else len(pages) == expected
    if len({p["rank"] for p in pages}) != len(pages) or not valid_count:
        raise ValueError("Reader must show all requested distinct candidates")
    for entry in pages:
        rank = entry["rank"]
        if not 1 <= rank <= len(hits):
            raise ValueError("Unknown reader candidate")
        hit = hits[rank - 1]
        if measurement and not hit["meta"].get("local_numbered_estimate"):
            raise ValueError("Expected a verified measurement in the selected slot")
        source = Path(hit["meta"]["source_path"])
        # Whole-paper runs keep a private assets directory next to each paper.
        # Accept only the two exact layouts created by the fixture.
        allowed = (work / "markdown", work / "markdown" / source.stem)
        if source.suffix != ".md" or source.parent not in allowed or hit["meta"]["page_start"] != entry["page"]:
            raise ValueError("Unexpected reader source or page")
        pdf = work / "pdfs" / source.with_suffix(".pdf").name
        boxes = entry.pop("boxes")
        quote = cited_passage(hit)[:900]
        if parameter and entry.get("match") == "passage" and boxes:
            from tools.research_qa.audit_estimate_table import check_row

            entry.update(check_row(pdf, entry["page"], quote, boxes), verified=True)
        elif entry.get("match") == "passage" and boxes:
            entry.update(check_centers(pdf, entry["page"], quote, boxes), verified=True)
        elif other and entry.get("match") == "partial" and boxes:
            entry.update(glyph_verdict(pdf, entry["page"], quote, "partial", boxes))
        else:
            raise ValueError("A citation must show a complete passage")
    if not other and result["cards"] != expected:
        raise ValueError("Unexpected number of reader cards")
    return result
