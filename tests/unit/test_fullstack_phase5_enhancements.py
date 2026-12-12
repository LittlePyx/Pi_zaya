from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace
import zipfile

from fastapi.testclient import TestClient
import fitz

from api.main import app
from api.routers import chat as chat_router
from api.routers import library as library_router
from kb.chat_store import ChatStore
from kb.converter.quality_gate import index_quality_document_fields
from kb.library_store import LibraryStore
from kb.llm import DeepSeekChat
from kb.pdf_layout_complexity import inspect_pdf_layout_complexity
from kb.research_note_bibtex import (
    build_research_note_bibtex,
    compose_research_note_markdown_with_sources,
)
from kb.store import compute_doc_id, save_docs_index, write_doc_chunks


def _make_test_settings(
    tmp_path: Path,
    *,
    text_api_key: str | None = None,
    vision_api_key: str | None = None,
) -> SimpleNamespace:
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
        text_api_key=text_api_key,
        api_key=text_api_key,
        vision_api_key=vision_api_key,
        vision_uses_text_fallback=vision_api_key is None,
        production=False,
    )


def _build_simple_single_column_pdf() -> bytes:
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    prose = "\n".join(
        f"This single-column paragraph line {idx} describes standard optical setup details clearly."
        for idx in range(1, 14)
    )
    page.insert_textbox(fitz.Rect(72, 72, 540, 700), prose, fontsize=11)
    out = doc.tobytes()
    doc.close()
    return out


def _build_complex_two_column_math_pdf() -> bytes:
    doc = fitz.open()
    for pno in range(1, 3):
        page = doc.new_page(width=612, height=792)
        left_lines = [
            f"Left column block {idx} on page {pno} analyzes single-photon Poisson likelihood."
            for idx in range(1, 7)
        ]
        right_lines = [
            f"Right column block {idx} on page {pno} derives L ± α × β ÷ γ ± δ × θ."
            for idx in range(1, 7)
        ]
        for idx, line in enumerate(left_lines):
            top = 80 + idx * 70
            page.insert_textbox(fitz.Rect(48, top, 276, top + 56), line, fontsize=10)
        for idx, line in enumerate(right_lines):
            top = 80 + idx * 70
            page.insert_textbox(fitz.Rect(324, top, 556, top + 56), line, fontsize=10)
        page.insert_textbox(
            fitz.Rect(48, 560, 556, 620),
            "Figure 1: Optical layout. Table 1: Quantitative PSNR comparison with ∑ ∫ ∂f/∂x ≥ λ.",
            fontsize=10,
        )
    out = doc.tobytes()
    doc.close()
    return out


def _build_scanned_low_text_pdf() -> bytes:
    # 1x1 white PNG bytes so PyMuPDF detects an image-bearing scanned page with <40 chars of text
    tiny_png = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xff"
        b"\xff?\x00\x05\xfe\x02\xfe\xdc\xccY\xe7\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_image(fitz.Rect(72, 72, 540, 700), stream=tiny_png)
    out = doc.tobytes()
    doc.close()
    return out


def test_pdf_layout_complexity_probe_and_upload_inspect_endpoint(
    tmp_path: Path,
    monkeypatch,
) -> None:
    no_vision_settings = _make_test_settings(tmp_path, text_api_key="test-key", vision_api_key=None)
    with_vision_settings = _make_test_settings(tmp_path, text_api_key="test-key", vision_api_key="vl-key")

    simple_bytes = _build_simple_single_column_pdf()
    simple_probe = inspect_pdf_layout_complexity(simple_bytes, settings=no_vision_settings)
    assert simple_probe["complexity_level"] == "simple"
    assert simple_probe["recommend_vision_llm"] is False
    assert simple_probe["reasons"] == []

    scanned_probe = inspect_pdf_layout_complexity(_build_scanned_low_text_pdf(), settings=no_vision_settings)
    assert scanned_probe["scanned_low_text_pages"] == 1
    assert scanned_probe["complexity_level"] == "complex"
    assert scanned_probe["recommend_vision_llm"] is True
    assert "scanned_pages" in scanned_probe["reasons"]

    complex_bytes = _build_complex_two_column_math_pdf()
    complex_probe = inspect_pdf_layout_complexity(complex_bytes, settings=no_vision_settings)
    assert complex_probe["multi_column_pages"] >= 1
    assert complex_probe["math_signal_pages"] >= 1
    assert complex_probe["complexity_level"] == "complex"
    assert complex_probe["recommend_vision_llm"] is True
    assert "multi_column" in complex_probe["reasons"]
    assert "dense_math" in complex_probe["reasons"]
    assert complex_probe["vision_configured"] is False

    configured_probe = inspect_pdf_layout_complexity(complex_bytes, settings=with_vision_settings)
    assert configured_probe["vision_configured"] is True

    lib_store = LibraryStore(no_vision_settings.library_db_path)
    monkeypatch.setattr(library_router, "get_settings", lambda: no_vision_settings)
    monkeypatch.setattr(library_router, "_pdf_dir", lambda: no_vision_settings.pdf_dir)
    monkeypatch.setattr(library_router, "_md_dir", lambda: no_vision_settings.md_dir)
    monkeypatch.setattr(library_router, "_library_store", lambda: lib_store)

    with TestClient(app) as client:
        res = client.post(
            "/api/library/upload/inspect",
            files={"file": ("TwoColMathPaper.pdf", complex_bytes, "application/pdf")},
            data={"fast_mode": "1"},
        )
        assert res.status_code == 200
        body = res.json()
        lc = body["layout_complexity"]
        assert lc["recommend_vision_llm"] is True
        assert lc["vision_configured"] is False
        assert "multi_column" in lc["reasons"]


def test_research_note_citekey_appendix_matches_bibtex_one_to_one(
    tmp_path: Path,
    monkeypatch,
) -> None:
    settings = _make_test_settings(tmp_path)
    lib_store = LibraryStore(settings.library_db_path)
    lib_pdf = settings.pdf_dir / "NatCommun-2023-Single_Photon_Transformer.pdf"
    lib_pdf.write_bytes(_build_simple_single_column_pdf())
    lib_store.upsert(
        "sha1_natcommun_2023",
        lib_pdf,
        citation_meta={
            "title": "High-resolution single-photon imaging",
            "authors": [{"family": "Wang", "given": "Hao"}],
            "year": "2023",
            "venue": "Nature Communications",
            "doi": "10.1038/s41467-023-00001-x",
        },
    )
    monkeypatch.setattr(chat_router, "get_settings", lambda: settings)

    source_state = {
        "links": [
            {
                "kind": "selection",
                "source_path": "mds/NatCommun-2023-Single_Photon_Transformer.en.md",
                "source_name": "NatCommun-2023-Single_Photon_Transformer.pdf",
            },
            {
                "kind": "equation",
                "source_path": "mds/CVPR-2024-Blind_Spot_Denoising.en.md",
                "title": "Blind Spot Denoising Self-Supervision",
                "authors": ["Zhang, Wei"],
                "year": "2024",
                "venue": "CVPR 2024",
                "doi": "10.1109/CVPR.2024.12345",
            },
        ]
    }
    library_records = lib_store.list_citation_records(limit=100)
    bib_text, bib_count = build_research_note_bibtex(
        "Photon Note",
        source_state,
        library_records=library_records,
    )
    md_text, md_count = compose_research_note_markdown_with_sources(
        "## Key Findings\n\nPoisson likelihood improves low-photon PSNR.",
        source_state,
        library_records=library_records,
        include_sources_appendix=True,
        locale="en",
    )
    assert bib_count == 2
    assert md_count == 2
    assert "@article{wang_2023_high," in bib_text
    assert "@inproceedings{zhang_2024_blind," in bib_text
    assert "`[@wang_2023_high]`" in md_text
    assert "`[@zhang_2024_blind]`" in md_text
    assert "DOI: 10.1038/s41467-023-00001-x" in md_text

    with TestClient(app) as client:
        md_res = client.post(
            "/api/chat/research-note/export-markdown",
            json={
                "title": "Photon Note",
                "content_markdown": "## Key Findings\n\nPoisson likelihood improves low-photon PSNR.",
                "source_state": source_state,
                "include_sources_appendix": True,
                "locale": "zh",
            },
        )
        assert md_res.status_code == 200
        md_payload = md_res.json()
        assert md_payload["citekey_count"] == 2
        assert "## 关联文献与 Citekey 证据索引" in md_payload["markdown"]
        assert "`[@wang_2023_high]`" in md_payload["markdown"]

        docx_res = client.post(
            "/api/chat/research-note/export",
            json={
                "title": "Photon Note",
                "content_markdown": "## Key Findings\n\nPoisson likelihood improves low-photon PSNR.",
                "source_state": source_state,
                "include_sources_appendix": True,
                "locale": "en",
            },
        )
        assert docx_res.status_code == 200
        with zipfile.ZipFile(io.BytesIO(docx_res.content)) as zf:
            doc_xml = zf.read("word/document.xml").decode("utf-8", errors="ignore")
        assert "@wang_2023_high" in doc_xml
        assert "@zhang_2024_blind" in doc_xml


def test_zero_key_local_evidence_turn_persists_grounded_messages_refs_and_never_calls_llm(
    tmp_path: Path,
    monkeypatch,
) -> None:
    # Even if a text_api_key exists on disk/settings, local-evidence-turn must strip it and never invoke DeepSeekChat.
    settings = _make_test_settings(tmp_path, text_api_key="sk-must-not-be-used")
    store = ChatStore(settings.chat_db_path)
    monkeypatch.setattr(chat_router, "get_settings", lambda: settings)
    monkeypatch.setattr(chat_router, "get_chat_store", lambda: store)

    def _forbid_llm_call(*_args, **_kwargs):
        raise AssertionError("External LLM must never be invoked during local-evidence-turn")

    monkeypatch.setattr(DeepSeekChat, "chat", _forbid_llm_call)

    paper_alpha = "library/PaperAlpha.en.md"
    doc_alpha = compute_doc_id(Path(paper_alpha))
    quality_fields = index_quality_document_fields(
        {
            "status": "degraded",
            "indexable": True,
            "action": "autofix",
            "reason": "corrupted table on pages 7-8",
            "issue_codes": ["source_page_text_corruption"],
            "evidence_unreliable_pages": [7, 8],
        }
    )
    write_doc_chunks(
        settings.db_dir,
        doc_alpha,
        [
            {
                "text": "Poisson-guided single-photon reconstruction achieves 34.80 dB PSNR at 25% sampling ratio.",
                "meta": {
                    "source_path": paper_alpha,
                    "source_name": "PaperAlpha",
                    "heading_path": "Results / Quantitative Comparison",
                    "page_start": 4,
                    "page_end": 4,
                    "evidence_ready": True,
                },
            }
        ],
    )
    save_docs_index(
        settings.db_dir,
        {
            doc_alpha: {
                "path": paper_alpha,
                "num_chunks": 1,
                **quality_fields,
            }
        },
    )

    conv_id = store.create_conversation("新会话 · 12/08 17:00")
    with TestClient(app) as client:
        res = client.post(
            f"/api/conversations/{conv_id}/local-evidence-turn",
            json={
                "prompt": "What PSNR does Poisson-guided single-photon reconstruction achieve?",
                "top_k": 4,
                "query_scope": "library",
            },
        )
        assert res.status_code == 200
        payload = res.json()
        assert payload["conversation_id"] == conv_id
        assert payload["hit_count"] >= 1
        assert "34.80 dB" in payload["answer"]
        assert "[1]" in payload["answer"]
        assert payload["agent_source_summary"]["kind"] == "local_kb"
        assert payload["agent_source_summary"]["excluded_page_sources"][0]["excluded_pages"] == [7, 8]

        metrics = payload["agent_trace"]["phase_metrics"]
        assert metrics["retrieval"]["executed"] and metrics["generation"]["executed"]
        assert not any(row["calls"] for row in metrics.values())
        assert "sk-must-not-be-used" not in str(metrics)
        # Read via a fresh store, as a re-opened conversation would.
        store = ChatStore(settings.chat_db_path)
        url = f"/api/messages/{payload['assistant_message_id']}/agent-trace"
        restored = client.get(url, params={"conv_id": conv_id})
        assert restored.status_code == 200 and not restored.json()["schema_errors"]
        assert restored.json()["agent_trace"]["phase_metrics"] == metrics
        assert client.get(url, params={"conv_id": "other-conversation"}).status_code == 404

    messages = store.get_messages(conv_id)
    assert len(messages) == 2
    assert messages[0]["role"] == "user"
    assert messages[1]["role"] == "assistant"
    assert messages[1]["meta"]["local_evidence_only"] is True
    assert messages[1]["meta"]["agent_source_summary"]["kind"] == "local_kb"

    refs = store.list_message_refs(conv_id)
    assert int(payload["user_message_id"]) in refs or str(payload["user_message_id"]) in {str(k) for k in refs}

    updated_conv = store.get_conversation(conv_id)
    assert updated_conv is not None
    assert "Poisson-guided" in updated_conv["title"]
    assert messages[1]["meta"]["answer_quality"]["citation_plan"]["system_b_enabled"] is False


def test_phase6_real_corpus_e2e_regressions(tmp_path: Path) -> None:
    from kb.llm import CachedLLMAuthenticationError, is_permanent_llm_auth_error
    from kb.research_note_evidence import build_research_note_evidence_context
    from kb.source_grounded_fallback import build_provider_failure_grounded_fallback
    from kb.tokenize import tokenize

    # 1. NFKC ligature tokenization ('light-ﬁeld' -> 'light', 'field')
    tokens = tokenize("Quantum correlation light-ﬁeld microscope with extreme depth of ﬁeld")
    assert "field" in tokens
    assert "light" in tokens

    # 2. Permanent 401 auth error detection + out-of-library fallback rejection
    assert is_permanent_llm_auth_error(CachedLLMAuthenticationError("invalid_api_key", status_code=401))
    out_of_lib = build_provider_failure_grounded_fallback(
        "文献库里有没有关于 CRISPR-Cas9 基因编辑脱靶率预测模型的论文？",
        [
            {
                "text": "Deep-learning-assisted computational hyperspectral imaging achieves fast reconstruction.",
                "meta": {"source_path": "LPR-2026-Hyperspectral.en.md", "heading_path": "Abstract"},
            }
        ],
        auth_failed=True,
    )
    assert "API Key 认证失败" in out_of_lib
    assert "[1]" not in out_of_lib

    # 3. Compound multi-author list + yearless arXiv stem + Markdown full-title recovery in BibTeX
    trunc_md = tmp_path / "arXiv-2017-Fashion-MNIST- a Novel Image...Benchmarking.en.md"
    trunc_md.write_text(
        "# Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms\n\n"
        "## Abstract\n\nWe present Fashion-MNIST as a direct drop-in replacement for the original MNIST dataset.\n",
        encoding="utf-8",
    )
    bib_text, bib_count = build_research_note_bibtex(
        "Phase 6 Note",
        {
            "links": [
                {
                    "kind": "selection",
                    "source_path": "db/LPR-2025-Advances/LPR-2025-Advances.en.md",
                },
                {
                    "kind": "selection",
                    "source_path": str(trunc_md),
                },
                {
                    "kind": "selection",
                    "source_path": "db/arXiv-Quantum correlation light-field microscope.en.md",
                },
            ]
        },
        library_records=[
            {
                "path": "pdfs/LPR-2025-Advances.pdf",
                "citation_meta": {
                    "title": "Advances and Challenges of Single-Pixel Imaging",
                    "authors": ["Song K, Bian Y, Wang D, et al"],
                    "year": "2025",
                    "venue": "Laser & Photonics Reviews",
                    "doi": "10.1002/lpor.202401397",
                },
            }
        ],
    )
    assert bib_count == 3
    assert "@article{song_2025_advances," in bib_text
    assert "author = {Song, K and Bian, Y and Wang, D and others}" in bib_text
    assert "Dataset for Benchmarking Machine Learning Algorithms" in bib_text
    assert "journal = {arXiv}" in bib_text

    # 4. NFKC ligature & U+2010 Unicode hyphen tolerance in cross-conversation search
    c_store = ChatStore(tmp_path / "search_norm.sqlite3")
    cid = c_store.create_conversation(
        "LPR-2025 Single\u2010Pixel Review",
        bound_source_name="LPR-2025-Advances of Single\u2010Pixel Imaging.pdf",
    )
    c_store.append_message(cid, "assistant", "This light-\ufb01eld microscope extends depth of \ufb01eld.")
    assert len(c_store.search_conversations("Single-Pixel")) == 1
    assert len(c_store.search_conversations("light-field")) == 1

    # 5. Multi-block heading+paragraph quote relocation in research_note_evidence
    reloc = build_research_note_evidence_context(
        md_path=trunc_md,
        source_path=str(trunc_md),
        heading_path="Abstract",
        evidence_quote="## Abstract\n\nWe present Fashion-MNIST as a direct drop-in replacement for the original MNIST dataset.",
    )
    assert reloc["status"] == "exact"
    assert reloc["can_open_exact"] is True

    # 6. Settings UI stored_text_api_key overrides stale .env DEEPSEEK_API_KEY, and VisionCircuitBreaker trips on 1st 401
    from kb import config as kb_config
    from kb.converter.vision_circuit_breaker import (
        VisionCircuitBreaker,
        VisionCircuitPolicy,
        vision_circuit_failure_kind,
    )

    err_401 = CachedLLMAuthenticationError("Error code: 401 - invalid_api_key", status_code=401)
    assert vision_circuit_failure_kind(err_401) == "auth_failed"
    breaker = VisionCircuitBreaker()
    policy = VisionCircuitPolicy(enabled=True, failure_threshold=3, cooldown_s=60.0, state_ttl_s=300.0, max_entries=16)
    key = ("https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen3-vl-plus", "normal")
    assert breaker.record_failure(key, failure_kind="auth_failed", policy=policy) is True
    assert breaker.before_request(key, policy).allow_request is False

    orig_loader = kb_config._load_runtime_prefs
    orig_env_ds = kb_config.os.environ.get("DEEPSEEK_API_KEY")
    try:
        kb_config.os.environ["DEEPSEEK_API_KEY"] = "sk-stale-env-key"
        kb_config._load_runtime_prefs = lambda: {
            "text_api_key": "sk-fresh-ui-key",
            "text_base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
            "text_model": "qwen-plus",
        }
        resolved_cfg = kb_config.load_settings()
        assert resolved_cfg.text_api_key == "sk-fresh-ui-key"
        assert resolved_cfg.text_model == "qwen-plus"
    finally:
        kb_config._load_runtime_prefs = orig_loader
        if orig_env_ds is None:
            kb_config.os.environ.pop("DEEPSEEK_API_KEY", None)
        else:
            kb_config.os.environ["DEEPSEEK_API_KEY"] = orig_env_ds


def test_postprocess_preserves_page_boundary_references_and_colon_appendix() -> None:
    from kb.converter.post_processing import postprocess_markdown

    # 1. Optics Express running header + standalone bare "8." after page break
    oe_md = (
        "<!-- kb_page: 16 -->\n\n"
        "## References\n\n"
        "7. N. Radwell and M. J. Padgett, \"Single-pixel infrared and visible microscope,\" Optica 1(5), 285-289 (2014).\n\n"
        "<!-- kb_page: 17 -->\n\n"
        "Review\n"
        "Vol. 28, No. 19 / 14 September 2020 / Optics Express 28206\n"
        "8.\n"
        "M. P. Edgar, G. M. Gibson, and M. J. Padgett,\n"
        "\"Simultaneous real-time visible and infrared video with single-pixel detectors,\" Sci. Rep. 5(1), 10669 (2015).\n"
        "9.\n"
        "G. M. Gibson and M. J. Padgett, \"Real-time imaging of methane gas leaks,\" Opt. Express 25(4), 2998-3005 (2017).\n"
    )
    oe_out = postprocess_markdown(oe_md)
    assert "[8] M. P. Edgar" in oe_out
    assert "10669 (2015)" in oe_out
    assert "[9] G. M. Gibson" in oe_out

    # 2. IEEE magazine bracketed running header "[91] MARCH 2008" + unnumbered "APPENDIX: ..."
    ieee_md = (
        "<!-- kb_page: 8 -->\n\n"
        "## REFERENCES\n\n"
        "[1] D. L. Donoho, \"Compressed sensing,\" IEEE Trans. Inform. Theory, vol. 52, pp. 1289-1306, Sept. 2006.\n"
        "[2] E. J. Candes and T. Tao, \"Near optimal signal recovery,\" IEEE Trans. Inform. Theory, vol. 52, pp. 5406-5425, Dec. 2006.\n"
        "[3] E. J. Candes, \"Compressive sampling,\" in Proc. Int. Cong. Mathematicians, vol. 3, 2006, pp. 1433-1452.\n\n"
        "<!-- kb_page: 9 -->\n\n"
        "IEEE SIGNAL PROCESSING MAGAZINE [91] MARCH 2008\n"
        "[4] R. G. Baraniuk, \"Compressive sensing,\" IEEE Signal Processing Mag., vol. 24, no. 4, pp. 118-120, 2007.\n"
        "[5] J. Sampsell, \"An overview of the digital micromirror device,\" in Proc. SID Int. Symp., vol. 24, May 1993, p. 1012.\n"
        "APPENDIX: POISSON PHOTON COUNTING CALCULATIONS\n"
        "This appendix derives the average MSE of the four camera schemes under Poisson counting noise.\n"
    )
    ieee_out = postprocess_markdown(ieee_md)
    assert "[91]" not in ieee_out
    assert "## APPENDIX: POISSON PHOTON COUNTING CALCULATIONS" in ieee_out
    page9_tail = ieee_out.split("<!-- kb_page: 9 -->", 1)[1]
    assert "[4] R. G. Baraniuk" in page9_tail
    assert "This appendix derives the average MSE" in page9_tail


def test_bilingual_nfkc_citation_binding_verifier_and_formula_list_retention() -> None:
    from kb.agent.verifier import verify_answer_citations
    from kb.claim_evidence_runtime import _drop_unsupported_uncited_claims, _unwrap_parenthesized_numeric_citations
    from kb.evidence_binding import assess_system_a_hit_binding

    # 1. PDF ligature "light-ﬁeld" (U+FB01) + "(DOF)" generic acronym does not false-positive method conflict
    ligature_quote = (
        "Here we demonstrate volumetric reconstruction of a microscopic scene at the few micron "
        "resolution with extreme depth of \ufb01eld using a quantum correlation light-\ufb01eld microscope."
    )
    b1 = assess_system_a_hit_binding(
        answer_claim="量子关联光场显微镜在数微米空间分辨率下实现了超大景深（DOF）。",
        hit={"text": ligature_quote},
        meta={"canonical_answer_evidence": True},
        heading="Quantum correlation light-\ufb01eld microscope / Abstract",
        evidence_quote=ligature_quote,
        source_name="arXiv-Quantum correlation light-\ufb01eld microscope with extreme depth of \ufb01eld.pdf",
    )
    assert b1["status"] == "grounded"
    assert b1["suppress_link"] is False

    # 2. Local-evidence provenance prefix with "第 16 页" does not trigger false numeric mismatch on "16"
    lpr_quote = (
        "Although several data preprocessing techniques and learning paradigms can alleviate the reliance "
        "of DNNs on datasets, a substantial amount of high-quality data is still indispensable."
    )
    b2 = assess_system_a_hit_binding(
        answer_claim=(
            "- **LPR-2025-Advances and Challenges of Single\u2010Pixel Imaging Based on Deep Learning**"
            "（Advances and Challenges of Single-Pixel Imaging Based…, 第 16 页）——" + lpr_quote
        ),
        hit={"text": lpr_quote},
        meta={"canonical_answer_evidence": True},
        heading="6. Challenges and Outlooks",
        evidence_quote=lpr_quote,
        source_name="LPR-2025-Advances and Challenges of Single\u2010Pixel Imaging Based on Deep Learning.pdf",
    )
    assert b2["status"] == "grounded"
    assert b2["suppress_link"] is False

    # 3. Bilingual Chinese claim verification over English evidence hits
    ver = verify_answer_citations(
        "Hadamard 单像素成像在噪声鲁棒性与低频采样效率上与 Fourier 单像素成像存在显著差异 [1]。",
        evidence_hits=[
            {
                "text": "Hadamard single-pixel imaging and Fourier single-pixel imaging differ in noise robustness and sampling efficiency across low and high spatial frequencies.",
                "score": 42.0,
                "meta": {"source_name": "OE-2017-Hadamard single-pixel imaging versus Fourier single-pixel imaging.pdf"},
            }
        ],
    )
    assert ver.evidence_status == "grounded"
    assert ver.support_ratio == 1.0

    # 4. Multi-line equation bullet block closed by "其中 ... [1]。" retains intermediate formula bullets
    formula_md = (
        "四种相机方案的光子计数均方误差表达式分别为：\n"
        "- 像素阵列：$\\frac{p}{T}$，\n"
        "- 光栅扫描：$N\\frac{p}{T}$，\n"
        "- 基函数扫描：$(3N - 2)\\frac{p}{T}$，\n"
        "- 压缩采样：$< 3C_N^2 M \\frac{p}{T}$，\n"
        "其中 $p$ 为光子率，$T$ 为测量时间，$N$ 为像素数 [1]。"
    )
    kept_md, dropped = _drop_unsupported_uncited_claims(
        formula_md,
        answer_hits=[{"text": "In BS and CS, the average MSE equals [(3N - 2)P/T] and 3 C^2 N M P / T."}],
    )
    assert "基函数扫描" in kept_md
    assert "压缩采样" in kept_md
    assert dropped == []
    assert "（" not in _unwrap_parenthesized_numeric_citations("优先精读（[1]）第6节")


