from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from api.main import app
from api.routers import chat as chat_router
from kb.agent.runner import run_research_agent
from kb.agent.source_summary import build_agent_source_summary
from kb.chat_store import ChatStore
from kb.converter.quality_gate import index_quality_document_fields
from kb.quarantined_page_disclosure import collect_excluded_page_sources
from kb.research_note_bibtex import build_research_note_bibtex
from kb.store import compute_doc_id, save_docs_index, write_doc_chunks


def _make_test_settings(tmp_path: Path) -> SimpleNamespace:
    db_dir = tmp_path / "db"
    pdf_dir = tmp_path / "pdfs"
    md_dir = tmp_path / "mds"
    db_dir.mkdir(parents=True, exist_ok=True)
    pdf_dir.mkdir(parents=True, exist_ok=True)
    md_dir.mkdir(parents=True, exist_ok=True)
    return SimpleNamespace(
        db_dir=db_dir,
        pdf_dir=pdf_dir,
        md_dir=md_dir,
        chat_db_path=tmp_path / "chat.sqlite3",
        library_db_path=tmp_path / "library.sqlite3",
        production=False,
    )


def test_cross_conversation_search_matches_title_bound_paper_and_messages(
    tmp_path: Path,
    monkeypatch,
) -> None:
    settings = _make_test_settings(tmp_path)
    store = ChatStore(settings.chat_db_path)
    monkeypatch.setattr(chat_router, "get_settings", lambda: settings)
    monkeypatch.setattr(chat_router, "get_chat_store", lambda: store)

    c_title = store.create_conversation("Poisson Reconstruction Notes")
    store.append_message(c_title, "user", "General overview")

    c_paper = store.create_conversation(
        "Reading Session 1",
        mode="paper_guide",
        bound_source_name="NatPhoton-2024-PoissonSinglePhoton.pdf",
        bound_source_ready=True,
    )
    store.append_message(c_paper, "user", "Explain the setup")

    c_msg = store.create_conversation("新对话")
    store.append_message(c_msg, "user", "What sampling ratio reaches 34.80 dB at 25% CS?")
    store.append_message(
        c_msg,
        "assistant",
        "At 25% sampling ratio, Poisson-guided transformer reaches 34.80 dB PSNR [[CITE:abcd1234:2]].",
    )
    store.append_message(c_msg, "assistant", "__KB_LIVE_TASK__:live_placeholder_poisson")

    # Direct store check: literal "25%" must not act as SQL LIKE wildcard
    pct_hits = store.search_conversations("25% 34.80")
    assert [item["conversation_id"] for item in pct_hits] == [c_msg]
    assert pct_hits[0]["match_scope"] == "message"
    assert "[[CITE:" not in pct_hits[0]["snippet"]
    assert "34.80 dB" in pct_hits[0]["snippet"]

    # Live task placeholder must never match
    assert store.search_conversations("live_placeholder_poisson") == []

    # HTTP endpoint ranking: title > bound paper > message
    with TestClient(app) as client:
        res = client.get("/api/conversations/search", params={"q": "Poisson"})
        assert res.status_code == 200
        payload = res.json()
        assert payload["query"] == "Poisson"
        scopes_by_id = {row["conversation_id"]: row["match_scope"] for row in payload["items"]}
        assert scopes_by_id[c_title] == "title"
        assert scopes_by_id[c_paper] == "source"
        assert scopes_by_id[c_msg] == "message"
        ordered_ids = [row["conversation_id"] for row in payload["items"]]
        assert ordered_ids.index(c_title) < ordered_ids.index(c_paper) < ordered_ids.index(c_msg)


def test_quarantined_page_disclosure_flows_from_quality_gate_to_agent_source_summary(
    tmp_path: Path,
) -> None:
    fields = index_quality_document_fields(
        {
            "status": "degraded",
            "indexable": True,
            "action": "autofix",
            "reason": "table corruption on pages 5-6",
            "issue_codes": ["source_page_text_corruption"],
            "evidence_unreliable_pages": [6, 5, 5],
        }
    )
    assert fields["index_status"] == "quality_degraded"
    assert fields["quality_gate"]["evidence_unreliable_pages"] == [5, 6]

    db_dir = tmp_path / "db"
    paper_path = "library/PaperDegraded.en.md"
    doc_id = compute_doc_id(Path(paper_path))
    write_doc_chunks(
        db_dir,
        doc_id,
        [
            {
                "text": "Introduction discusses coded aperture imaging motivation.",
                "meta": {
                    "source_path": paper_path,
                    "source_name": "PaperDegraded",
                    "page_start": 1,
                    "page_end": 1,
                    "evidence_ready": True,
                },
            },
            {
                "text": "Table 2 PSNR 36.10 dB corrupted OCR row.",
                "meta": {
                    "source_path": paper_path,
                    "source_name": "PaperDegraded",
                    "page_start": 5,
                    "page_end": 6,
                    "evidence_ready": False,
                    "conversion_quality_unreliable_pages": [5, 6],
                },
            },
        ],
    )
    save_docs_index(
        db_dir,
        {
            doc_id: {
                "path": paper_path,
                "num_chunks": 2,
                **fields,
            }
        },
    )

    disclosed = collect_excluded_page_sources(
        db_dir=db_dir,
        scope_context={"query_scope": "current_paper", "current_source_path": paper_path},
    )
    assert len(disclosed) == 1
    assert disclosed[0]["source_name"] == "PaperDegraded"
    assert disclosed[0]["excluded_pages"] == [5, 6]

    # Even when the user asks about Table 2 on quarantined page 5 (0 ready hits),
    # run_research_agent + build_agent_source_summary disclose excluded pages 5 & 6!
    agent_out = run_research_agent(
        "What is the PSNR in Table 2?",
        db_dir=db_dir,
        query_scope="current_paper",
        current_source_path=paper_path,
        current_source_name="PaperDegraded",
    )
    trace = agent_out["agent_trace"]
    assert trace["context"]["excluded_page_sources"][0]["excluded_pages"] == [5, 6]
    summary = build_agent_source_summary(trace)
    assert summary["excluded_page_sources"][0]["source_name"] == "PaperDegraded"
    assert summary["excluded_page_sources"][0]["excluded_pages"] == [5, 6]


def test_research_note_bibtex_export_merges_library_metadata_and_dedupes(
    tmp_path: Path,
    monkeypatch,
) -> None:
    settings = _make_test_settings(tmp_path)
    monkeypatch.setattr(chat_router, "get_settings", lambda: settings)

    source_state = {
        "links": [
            {
                "kind": "selection",
                "source_path": "mds/NatCommun-2023-Single_Photon_Transformer.en.md",
                "source_name": "NatCommun-2023-Single_Photon_Transformer.pdf",
            },
            {
                "kind": "table",
                "source_path": "mds/NatCommun-2023-Single_Photon_Transformer.en.md",
                "source_name": "NatCommun-2023-Single_Photon_Transformer.pdf",
            },
            {
                "kind": "equation",
                "source_path": "mds/CVPR-2024-Blind_Spot_Denoising.en.md",
                "title": "Blind Spot Denoising & Self-Supervision",
                "authors": ["Zhang, Wei", "Li, Mei"],
                "year": "2024",
                "venue": "CVPR 2024",
                "doi": "https://doi.org/10.1109/CVPR.2024.12345",
            },
        ]
    }
    library_records = [
        {
            "path": str(tmp_path / "pdfs" / "NatCommun-2023-Single_Photon_Transformer.pdf"),
            "citation_meta": {
                "title": "High-resolution single-photon imaging",
                "authors": [{"family": "Wang", "given": "Hao"}],
                "year": "2023",
                "venue": "Nature Communications",
                "doi": "10.1038/s41467-023-00001-x",
            },
        }
    ]
    bib_text, count = build_research_note_bibtex(
        "Imaging Evidence Note",
        source_state,
        library_records=library_records,
    )
    assert count == 2
    assert "@article{wang_2023_high," in bib_text
    assert "10.1038/s41467-023-00001-x" in bib_text
    assert "@inproceedings{zhang_2024_blind," in bib_text
    assert "Blind Spot Denoising \\& Self-Supervision" in bib_text

    with TestClient(app) as client:
        res = client.post(
            "/api/chat/research-note/export-bibtex",
            json={"title": "Imaging Evidence Note", "source_state": source_state},
        )
        assert res.status_code == 200
        assert res.headers["x-kb-bibtex-count"] == "2"
        assert "Imaging Evidence Note.bib" in res.headers["content-disposition"]
        assert "@inproceedings{zhang_2024_blind," in res.text


def test_open_library_quarantine_disclosure_ignores_uncited_background_hits(tmp_path: Path) -> None:
    from kb.agent.runner import build_agent_trace_for_completed_answer
    from kb.agent.source_summary import build_agent_source_summary
    from kb.converter.quality_gate import index_quality_document_fields
    from kb.store import compute_doc_id, save_docs_index, write_doc_chunks

    db_dir = tmp_path / "db"
    db_dir.mkdir(parents=True, exist_ok=True)
    clean_path = str(tmp_path / "mds" / "PaperClean.en.md")
    degraded_path = str(tmp_path / "mds" / "PaperDegradedBg.en.md")
    clean_id = compute_doc_id(Path(clean_path))
    degraded_id = compute_doc_id(Path(degraded_path))

    write_doc_chunks(
        db_dir,
        clean_id,
        [{"text": "Clean evidence.", "meta": {"source_path": clean_path, "source_name": "PaperClean", "page_start": 1, "page_end": 1, "evidence_ready": True}}],
    )
    write_doc_chunks(
        db_dir,
        degraded_id,
        [
            {"text": "Background intro.", "meta": {"source_path": degraded_path, "source_name": "PaperDegradedBg", "page_start": 1, "page_end": 1, "evidence_ready": True}},
            {"text": "Corrupted page 8.", "meta": {"source_path": degraded_path, "source_name": "PaperDegradedBg", "page_start": 8, "page_end": 9, "evidence_ready": False, "conversion_quality_unreliable_pages": [8, 9]}},
        ],
    )
    degraded_fields = index_quality_document_fields(
        {"status": "degraded", "indexable": True, "action": "reconvert", "issue_codes": ["source_page_text_corruption"], "evidence_unreliable_pages": [8, 9]}
    )
    save_docs_index(
        db_dir,
        {
            clean_id: {"path": clean_path, "num_chunks": 1, "index_status": "ready"},
            degraded_id: {"path": degraded_path, "num_chunks": 2, **degraded_fields},
        },
    )

    hits = [
        {"text": "Clean evidence.", "meta": {"source_path": clean_path, "source_name": "PaperClean"}},
        {"text": "Background intro.", "meta": {"source_path": degraded_path, "source_name": "PaperDegradedBg"}},
    ]
    # Pre-populated stale candidate-pool disclosure must be cleared when only [1] (PaperClean) is cited.
    trace_clean = build_agent_trace_for_completed_answer(
        "What does PaperClean report?",
        "PaperClean reports clean evidence [1].",
        evidence_hits=hits,
        scope_context={
            "query_scope": "library",
            "excluded_page_sources": [{"source_name": "PaperDegradedBg", "source_path": degraded_path, "excluded_pages": [8, 9]}],
        },
        db_dir=db_dir,
    )
    assert "excluded_page_sources" not in trace_clean["context"]
    assert "excluded_page_sources" not in build_agent_source_summary(trace_clean)

    # When [2] (PaperDegradedBg) IS actually cited in the answer, disclose its quarantined pages.
    trace_cited = build_agent_trace_for_completed_answer(
        "What does PaperDegradedBg report?",
        "PaperDegradedBg reports background intro [2].",
        evidence_hits=hits,
        scope_context={"query_scope": "library"},
        db_dir=db_dir,
    )
    assert trace_cited["context"]["excluded_page_sources"][0]["excluded_pages"] == [8, 9]

    # Persistent Literature Basket items must NOT leak false yellow warnings into full-library queries,
    # nor should pre-generation candidate hits before citations exist.
    persistent_basket = {
        "items": [
            {
                "source_path": degraded_path,
                "source_name": "PaperDegradedBg",
                "title": "Background Degraded Paper",
            }
        ]
    }
    pre_answer_disclosed = collect_excluded_page_sources(
        db_dir=db_dir,
        scope_context={"query_scope": "library"},
        selected_research_context=persistent_basket,
        hits=hits,
        answer=None,
    )
    assert pre_answer_disclosed == []

    trace_library_with_basket = build_agent_trace_for_completed_answer(
        "What does PaperClean report?",
        "PaperClean reports clean evidence [1].",
        evidence_hits=hits,
        scope_context={"query_scope": "library"},
        selected_research_context=persistent_basket,
        db_dir=db_dir,
    )
    assert "excluded_page_sources" not in trace_library_with_basket["context"]

    # Explicit basket scope still discloses quarantined pages of active basket items.
    basket_scoped_disclosed = collect_excluded_page_sources(
        db_dir=db_dir,
        scope_context={"query_scope": "selected_sources"},
        selected_research_context=persistent_basket,
        hits=[],
        answer=None,
    )
    assert len(basket_scoped_disclosed) == 1
    assert basket_scoped_disclosed[0]["source_name"] == "PaperDegradedBg"
    assert basket_scoped_disclosed[0]["excluded_pages"] == [8, 9]


def test_ligature_wrapped_words_and_nature_methods_after_references_quality_rules() -> None:
    from kb.converter.quality_repair import _reference_layout, _source_page_wrapped_word_damage
    from kb.product_query_policy import expand_query_via_llm, translate_query_for_search

    pdf_page = "extended \ufb01la-\nmentous bundles in \ufb02uores-\ncence channel iden-\nti\ufb01es actin"
    md_page = "extended filamentous bundles in fluorescence channel identifies actin"
    wrap = _source_page_wrapped_word_damage(pdf_page, md_page)
    assert wrap["missing_wrapped_word_count"] == 0
    assert wrap["text_corruption"] is False

    nature_md = "\n".join(
        [
            "# Paper Title",
            "## Discussion",
            "Main conclusions.",
            "## References",
            "[1] Ref one.",
            "[2] Ref two.",
            "[3] Ref three.",
            "## Methods",
            "### Microscope architecture",
            "Details.",
            "## References",
            "[4] Methods ref.",
        ]
    )
    assert _reference_layout(nature_md)["references_before_body"] is False

    class _NoKey:
        api_key = None
        timeout_s = 10.0
        max_retries = 0

    compound_q = (
        "Duarte 等人在 Single-Pixel Imaging via Compressive Sampling (2008) 中分析了泊松光子计数噪声"
        "（Poisson photon counting noise）下哪四种相机方案的均方误差（MSE）？以及 2020 年 Optics Express "
        "综述（Single-pixel imaging 12 years on）如何总结单像素成像的优缺点？"
    )
    translated = translate_query_for_search(_NoKey(), compound_q)
    assert translated is not None
    assert "optics express single-pixel imaging years on" in translated.lower()
    expanded = expand_query_via_llm(_NoKey(), compound_q)
    assert any("12 years on" in v.lower() for v in expanded)
    assert not any("principles and prospects for single-pixel imaging" in v.lower() for v in expanded)


def test_paper_guide_follows_caption_pointer_into_sibling_experimental_setup_section(tmp_path: Path) -> None:
    from kb.paper_guide_answer_selection import _select_paper_guide_answer_hits
    from kb.paper_guide_retrieval_runtime import _paper_guide_targeted_source_block_hits
    from kb.store import compute_doc_id, save_docs_index

    db_dir = tmp_path / "db"
    db_dir.mkdir(parents=True, exist_ok=True)
    md = db_dir / "DemoFoveated" / "DemoFoveated.en.md"
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text(
        "\n\n".join(
            [
                "<!-- kb_page: 1 -->",
                "# Demo Foveated Imaging",
                "<!-- kb_page: 2 -->",
                "## Foveated single-pixel imaging",
                "Fig. 1. Experimental setup. The scene is imaged onto a DMD and reflected to an APD. More details are given in Materials and Methods.",
                "*Fig. 1. Experimental setup. The scene is imaged onto a DMD and reflected to an APD. More details are given in Materials and Methods.*",
                "<!-- kb_page: 7 -->",
                "## MATERIALS AND METHODS",
                "<!-- kb_page: 8 -->",
                "## Experimental setup",
                "The scene was imaged onto a DMD (Texas Instruments Discovery 7001 with ViALUX software) using a Nikon lens (AF NIKKOR 85mm 1:1.8D) and an APD (Thorlabs PMM02).",
                "## References",
                "[1] Demo reference.",
            ]
        ),
        encoding="utf-8",
    )
    save_docs_index(db_dir, {compute_doc_id(md): {"path": str(md), "num_chunks": 1, "index_status": "ready"}})
    prompt = "这篇论文的实验装置（Experimental setup / Materials and Methods）具体用了什么空间光调制器和探测器型号？"
    hits = _paper_guide_targeted_source_block_hits(bound_source_path=str(md), prompt=prompt, db_dir=db_dir, limit=6)
    selected = _select_paper_guide_answer_hits(grouped_docs=[], heading_hits=hits, prompt=prompt, top_n=3)
    joined = "\n".join(str(h.get("text") or "") for h in selected)
    assert "Texas Instruments Discovery 7001" in joined
    assert "Thorlabs PMM02" in joined
    fig1_count = sum("More details are given in Materials and Methods" in str(h.get("text") or "") for h in selected)
    assert fig1_count <= 1


