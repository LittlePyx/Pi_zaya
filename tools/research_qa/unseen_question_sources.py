"""Local-only loaders for the two fixed batch 26 external controls. No network or product calls."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from tools.research_qa.unseen_page_anchors import Anchors, page_anchors

# https://huggingface.co/datasets/mteb/PeerQA/tree/6b2010c691a435a7a920088d32e55c898afa97f5
PEER_DIGESTS = {
    "corpus": "29a130f3e1cf8a4c1dae60c2c82b2001020043cd4f518363567c51cf0c4dd366",
    "qrels": "e21569d7e9a89a056f37d17b9549ae759fdd0508e50c8ef33e7f5744ace1911f",
    "queries": "74bffded417cdfdec01788ef5ec93bed4686ccbaa0df2831953b30bc8b386937",
    "top_ranked": "edff3a581f7338c738ad7379d0743deae9c1b69fcab4aa142dc51613e0d6ff79",
}
# https://github.com/lgresearch/QASA/blob/main/data/testset_answerable_1554_v1.1.json
QASA_DIGEST = "0b236ea57099abf08f47e19a669275df1230b4341035f3e758990da100db54b6"
MANIFEST = Path(__file__).resolve().parents[2] / "docs/qasa_arxiv_sources_v1.json"


@dataclass(frozen=True)
class Question:
    uid: str | int
    prompt: str
    paragraphs: set[str] = field(default_factory=set)
    anchors: Anchors = field(default_factory=dict)

    @property
    def locations(self) -> set:
        return self.paragraphs or set(self.anchors)


@dataclass(frozen=True)
class Paper:
    name: str
    rows: list[dict]
    questions: list[Question]


def _verified(path: Path, expected: str) -> bytes:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Unexpected file version for {path.name}")
    return raw


def peer_papers(tables: dict[str, list[dict]]) -> Iterator[Paper]:
    """Recover the complete source from the declared scope, never the order of its ranked list."""
    corpus = defaultdict(dict)
    for row in tables["corpus"]:
        study, seq = row["id"].rsplit("_", 1)
        if not seq.isdecimal() or row["id"] in corpus[study] or not row["text"].strip():
            raise ValueError("Invalid PeerQA paragraph")
        corpus[study][row["id"]] = " ".join(row["text"].split())
    positives = defaultdict(set)
    for row in tables["qrels"]:
        if int(row["score"]) != 1:
            raise ValueError("Expected positive qrels")
        positives[row["query-id"]].add(row["corpus-id"])
    prompts = {r["id"]: r["text"].strip() for r in tables["queries"]}
    if len(prompts) != len(tables["queries"]) or set(prompts) != set(positives) or not all(prompts.values()):
        raise ValueError("Unpaired or repeated PeerQA question")
    groups = defaultdict(list)
    seen = set()
    for row in tables["top_ranked"]:
        uid, scope = row["query-id"], row["corpus-ids"]
        if uid in seen or uid not in prompts or not scope:
            raise ValueError("Missing or ambiguous query scope")
        seen.add(uid)
        study = scope[0].rsplit("_", 1)[0]
        if (len(scope) != len(corpus[study]) or set(scope) != corpus[study].keys()
                or not positives[uid] <= corpus[study].keys()):
            raise ValueError("Scope differs from the entire source paper or qrels cross sources")
        groups[study].append(Question(uid, prompts[uid], paragraphs=positives[uid]))
    if seen != set(prompts) or groups.keys() != corpus.keys():
        raise ValueError("Incomplete PeerQA scope")
    for study, paragraphs in sorted(corpus.items()):
        # The dataset has slashes in its IDs and gaps in the paragraph numbering.
        # Keep the original ID in metadata and use a separate safe file name.
        name = "paper-" + hashlib.sha256(study.encode()).hexdigest()[:24]
        rows = [{"id": uid, "text": paragraphs[uid], "meta": {"source_path": name + ".md", "chunk_id": uid}}
                for uid in sorted(paragraphs, key=lambda x: int(x.rsplit("_", 1)[1]))]
        yield Paper(name, rows, sorted(groups[study], key=lambda question: question.uid))


def load_peerqa(directory: Path) -> Iterator[Paper]:
    import pyarrow.parquet as pq
    from pyarrow import BufferReader

    tables = {name: pq.read_table(BufferReader(_verified(directory / f"PeerQA-{name}.parquet", sha))).to_pylist()
              for name, sha in PEER_DIGESTS.items()}
    yield from peer_papers(tables)


def load_qasa(path: Path, directory: Path, exclusions: Counter) -> Iterator[Paper]:
    from tools.research_qa.audit_multi_evidence import _chunks, _pages

    records = json.loads(_verified(path, QASA_DIGEST))
    manifest = json.loads(MANIFEST.read_bytes())
    groups = defaultdict(dict)
    for item in records.values():
        paper = item.get("arxiv_id")
        if not paper:
            exclusions["no_arxiv_id"] += 1
        elif paper in ("1706.03762", "1512.03385"):
            exclusions["overlap"] += 1
        elif paper in manifest["unavailable"]:
            exclusions["unavailable"] += 1
        else:
            uid = item["question_id"]
            if (not re.fullmatch(r"\d{4}\.\d{4,5}", paper) or uid in groups[paper]
                    or type(uid) is not int or not item["question"].strip()):
                raise ValueError("Ambiguous QASA question")
            groups[paper][uid] = item
    if groups.keys() != manifest["sources"].keys():
        raise ValueError("Unexpected QASA source set")
    for paper, items in sorted(groups.items()):
        pages = _pages(directory / (paper + ".pdf"), manifest["sources"][paper])
        # Do not use the rationale, a suggested answer, or the trigger sentence for matching.
        targets = page_anchors(pages, {uid: [r["context"] for r in item["evidential_info"]]
                                       for uid, item in items.items()})
        questions = [Question(uid, item["question"].strip(), anchors=targets[uid])
                     for uid, item in sorted(items.items()) if targets[uid]]
        exclusions["no_anchor"] += len(items) - len(questions)
        yield Paper(paper, _chunks(pages, paper), questions)
