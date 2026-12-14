"""Exercise source boundaries at the model call and after reopening the saved turn."""
from __future__ import annotations

import json
import time

import pytest

from kb import runtime_state, task_runtime
from kb.chat_store import ChatStore
from kb.chunking import chunk_markdown
from kb.config import load_settings
from kb.llm import DeepSeekChat
from kb.store import save_docs_index, write_doc_chunks


@pytest.mark.parametrize("scope,refutation", [("current_paper", False), ("basket", False), ("basket", True)])
def test_generation_keeps_selected_paper_and_subject(tmp_path, monkeypatch, scope, refutation):
    for name, child in (("DB_DIR", "db"), ("CHAT_DB", "chat.sqlite3"), ("LIBRARY_DB", "library.sqlite3"),
                        ("MD_DIR", "markdown"), ("PDF_DIR", "pdfs"), ("USER_PREFS_PATH", "prefs.json")):
        monkeypatch.setenv("KB_" + name, str(tmp_path / child))
    settings = load_settings()
    db = settings.db_dir
    assert db == tmp_path / "db"
    marker = "ONLY_IN_UNSELECTED_SUPPLEMENT"
    if refutation:
        texts = [("A/atlas.en.md", "For system comparison, the system labels are 系统 A and 系统 B. "
                  "The operation under study is 主动相移. System A uses active phase shifting to calibrate "
                  "its detector. System B operates without active phase shifting.")]
        question = "为什么系统 A 采用主动相移？"
        answer = "System A uses active phase shifting to calibrate its detector [1]."
        target = "System A uses active phase shifting"
    else:
        texts = [
            ("A/atlas.en.md", "Our detector measures spatial contrast using a linear scan. The Atlas detector "
             "samples each image with coded illumination. We collect 31 measurements during the calibration, "
             "as explained in Supplementary Note 2. The spatial contrast is calibrated at room temperature."),
            ("B/atlas.en.md", "The unrelated control is based on a different telescope."),
            ("B/atlas_SI.en.md", f"Supplementary Note 2. {marker} belongs to another experiment."),
        ]
        question = "How does the Atlas detector measure spatial contrast with a linear scan and coded illumination?"
        answer = "The Atlas detector samples each image with coded illumination [1]."
        target = "linear scan"
    manifest = {}
    for i, (filename, text) in enumerate(texts):
        key = f"doc{i}"
        path = tmp_path / "markdown" / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        body = "<!-- kb_page: 1 -->\n\n# Results\n\n" + text
        path.write_text(body, encoding="utf-8")
        chunks = chunk_markdown(body, str(path))
        for j, chunk in enumerate(chunks):
            chunk["id"] = f"{key}-{j}"
            chunk["meta"].update(source_path=str(path), source_name=path.name, page_start=1, page_end=1,
                                 chunk_id=chunk["id"], evidence_ready=True)
        write_doc_chunks(db, key, chunks)
        manifest[key] = {"path": str(path), "num_chunks": len(chunks), "index_status": "ready"}
    save_docs_index(db, manifest)
    main = manifest["doc0"]["path"]
    basket = {"id": "pack", "version": 1, "source": "citation_shelf", "items": [
        {"sourcePath": main, "sourceName": "atlas.en.md", "kind": "paper", "title": "Atlas", "excerpt": texts[0][1]}]}
    store = ChatStore(settings.chat_db_path)
    conv = store.create_conversation("Test scope")
    user = store.append_message(conv, "user", question)
    assistant = store.append_message(conv, "assistant", task_runtime._live_assistant_text(conv))
    single = scope == "current_paper"
    task = dict(
        id=conv, session_id=conv, trace_id=conv, conv_id=conv, prompt=question, image_attachments=[],
        selected_research_context={} if single else basket, query_scope=scope, preferred_sources=[main] if single else [],
        paper_guide_mode=single, paper_guide_bound_source_path=main if single else "",
        paper_guide_bound_source_name="atlas.en.md" if single else "", paper_guide_bound_source_ready=single,
        chat_db=str(settings.chat_db_path), db_dir=str(db), top_k=6, temperature=0.2, max_tokens=1200,
        deep_read=True, agent_mode=True, external_supplement_mode="disabled", retrieval_mode="bm25",
        reasoning_mode="fast", settings_obj=settings, user_msg_id=user, assistant_msg_id=assistant,
        ui_locale="en", llm_rerank=False, dashscope_rerank_enabled=False, status="running", stage="starting",
        partial="", cancel=False, created_at=time.time(), updated_at=time.time(),
    )
    requests = []

    def model(self, *args, **kw):
        requests.append(json.dumps(kw.get("messages") or args, ensure_ascii=False))
        return answer

    def stream(self, *args, **kw):
        yield model(self, *args, **kw)

    monkeypatch.setattr(DeepSeekChat, "__init__", lambda *args, **kw: None)
    monkeypatch.setattr(DeepSeekChat, "chat", model)
    monkeypatch.setattr(DeepSeekChat, "chat_stream", stream)
    with runtime_state.GEN_LOCK:
        runtime_state.GEN_TASKS[conv] = task
    try:
        task_runtime._gen_worker(conv, conv)
        assert task_runtime._gen_get_task(conv)["status"] == "done"
        assert any(target in r for r in requests)
        assert not any(marker in r for r in requests)
        reopened = ChatStore(settings.chat_db_path)
        if refutation:
            assert target in reopened.get_messages(conv)[-1]["content"]
        else:
            hits = reopened.list_message_refs(conv)[user]["hits"]
            assert hits and {h["meta"]["source_path"] for h in hits} == {main}
    finally:
        with runtime_state.GEN_LOCK:
            runtime_state.GEN_TASKS.pop(conv, None)
