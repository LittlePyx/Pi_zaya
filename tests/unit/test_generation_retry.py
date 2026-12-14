from __future__ import annotations

import base64
import hashlib
import os
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from api.routers import chat, generate
from kb.chat_store import ChatStore


@pytest.fixture
def turn(tmp_path, monkeypatch):
    db = tmp_path / "chat.sqlite3"
    store = ChatStore(db)
    cid = store.create_conversation()
    tasks = []
    monkeypatch.setattr(generate, "get_settings", lambda: SimpleNamespace(db_dir=tmp_path, chat_db_path=db))
    monkeypatch.setattr(generate, "get_chat_store", lambda: ChatStore(db))  # Reopen for each request.
    monkeypatch.setattr(generate, "load_prefs", lambda: {})
    monkeypatch.setattr(generate, "_gen_has_running_for_conversation", lambda *a, **kw: False)
    monkeypatch.setattr(generate, "_gen_start_task", lambda task: tasks.append(task) or True)
    sources = {"a.md", "b.md"}
    for name in sources:
        (tmp_path / name).write_text("Original", encoding="utf-8")

    def resolve(path):
        name = next((s for s in sources if path in {s, str(tmp_path / s)}), None)
        if not name:
            raise HTTPException(404, "source missing")
        return str(tmp_path / name)

    monkeypatch.setattr(generate, "_resolve_allowed_paper_guide_source_path", resolve)

    def send(**kwargs):
        body = generate.GenerateBody(**{"conv_id": cid, "prompt": "Original question", **kwargs})
        res = generate.start_generation(body)
        return {"retry_user_msg_id": res["user_msg_id"], "retry_assistant_msg_id": res["assistant_msg_id"]}

    return SimpleNamespace(id=cid, store=store, tasks=tasks, sources=sources, send=send)


def test_replay_pins_all_business_fields_and_ignores_new_draft(turn, monkeypatch):
    pair = turn.send(
        query_scope="basket", prompt_context={"items": [{"excerpt": "A", "sourcePath": "a.md"}]},
        top_k=9, temperature=0.35, deep_read=True, max_tokens=2345, reasoning_mode="deep",
        preferred_sources=["a.md"], retrieval_mode="hybrid_local", agent_mode=True, external_supplement_mode="web",
    )
    monkeypatch.setattr(chat, "get_chat_store", lambda: turn.store)
    turn.store.update_message_content(pair["retry_assistant_msg_id"], "Model request timed out.")
    public = chat.get_messages_page(turn.id)["messages"][0]["meta"]
    assert "_generation_retry" not in public and "preferred_sources" not in public["generation_retry"]
    assert "source_digests" not in public["generation_retry"]
    assert public["generation_retry"]["top_k"] == 9
    assert public["prompt_context"]["itemCount"] == 1
    # An old web opt-in cannot turn web search back on after the user turns it off.
    with pytest.raises(HTTPException, match="generation_retry_unavailable"):
        turn.send(**pair)
    turn.store.set_conversation_guide(turn.id, mode="paper_guide", bound_source_path="b.md", bound_source_ready=True)
    turn.send(**pair, prompt="Draft", query_scope="library", external_supplement_mode="web",
              image_attachments=[{"path": "unsent.png"}], preferred_sources=["b.md"], source_lock_path="b.md")
    first, replay = turn.tasks
    for key in ("prompt", "image_attachments", "selected_research_context", "query_scope", "preferred_sources",
                "paper_guide_mode", "paper_guide_bound_source_path", "top_k", "temperature", "max_tokens",
                "deep_read", "agent_mode", "external_supplement_mode", "retrieval_mode", "reasoning_mode"):
        assert first[key] == replay[key], key
    assert first["assistant_msg_id"] != replay["assistant_msg_id"]


@pytest.mark.parametrize("scope", ["current_paper", "basket"])
def test_source_rebinding_does_not_redirect_a_turn_and_absent_files_block_it(turn, scope):
    options = {"prompt_context": {"items": [{"title": "Study", "sourcePath": "a.md"}]}}
    if scope == "current_paper":
        turn.store.set_conversation_guide(turn.id, mode="paper_guide", bound_source_path="a.md", bound_source_ready=True)
        options = {}
    pair = turn.send(query_scope=scope, **options)
    turn.store.set_conversation_guide(turn.id, mode="paper_guide", bound_source_path="b.md", bound_source_ready=True)
    turn.send(**pair)
    assert turn.tasks[0]["paper_guide_bound_source_path"] == turn.tasks[1]["paper_guide_bound_source_path"]
    turn.sources.remove("a.md")
    with pytest.raises(HTTPException, match="selected_(paper|basket)_unavailable"):
        turn.send(**pair)
    assert len(turn.tasks) == 2 and len(turn.store.get_messages(turn.id)) == 4


@pytest.mark.parametrize("source", ["guide", "basket", "matched"])
def test_retry_rejects_same_size_replacement_at_the_same_path(turn, tmp_path, source):
    if source == "guide":
        turn.store.set_conversation_guide(turn.id, mode="paper_guide", bound_source_path="a.md", bound_source_ready=True)
        pair = turn.send(query_scope="current_paper")
    else:
        item = {"title": "Study", "sourcePath": "a.md"}
        if source == "matched":
            item.update(sourcePath="b.md", libraryMatchPath="a.md", libraryMatchStatus="exact")
        pair = turn.send(query_scope="basket", prompt_context={"items": [item]})
    path = tmp_path / "a.md"
    stat = path.stat()
    path.write_text("Replaced", encoding="utf-8")
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    with pytest.raises(HTTPException, match="generation_retry_source_changed") as error:
        turn.send(**pair)
    assert error.value.status_code == 409
    assert len(turn.tasks) == 1 and len(turn.store.get_messages(turn.id)) == 2
    path.write_text("Original", encoding="utf-8")
    turn.send(**pair)
    assert len(turn.tasks) == 2


def test_unresolved_source_at_send_time_cannot_become_a_retry_target(turn):
    item = {"title": "A", "sourcePath": "a.md"}
    turn.sources.remove("a.md")
    pair = turn.send(query_scope="basket", prompt_context={"items": [item]})
    turn.sources.add("a.md")
    with pytest.raises(HTTPException, match="generation_retry_source_changed"):
        turn.send(**pair)
    pair = turn.send(query_scope="basket", prompt_context={"items": [{"title": "A"}]})
    with pytest.raises(HTTPException, match="selected_basket_unavailable"):
        turn.send(**pair)
    assert len(turn.tasks) == 2


def test_original_image_only_turn_rejects_replaced_file(turn, tmp_path):
    path = tmp_path / "_chat_uploads" / "images" / "original.png"
    path.parent.mkdir(parents=True)
    original = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/iZk9HQAAAABJRU5ErkJggg=="
    )
    path.write_bytes(original)
    pair = turn.send(prompt="", image_attachments=[{
        "path": str(path), "name": path.name, "mime": "image/png", "sha1": hashlib.sha1(original).hexdigest(),
    }])
    turn.send(**pair)
    assert turn.tasks[1]["prompt"] == ""
    assert turn.tasks[0]["image_attachments"] == turn.tasks[1]["image_attachments"]
    path.write_bytes(original + b"changed")
    with pytest.raises(HTTPException, match="generation_retry_image_unavailable"):
        turn.send(**pair)
    assert len(turn.tasks) == 2


def test_mismatched_deleted_edited_or_legacy_pair_never_runs(turn):
    first = turn.send()
    second = turn.send()
    legacy = {
        "retry_user_msg_id": turn.store.append_message(turn.id, "user", "Legacy"),
        "retry_assistant_msg_id": turn.store.append_message(turn.id, "assistant", "Error"),
    }
    for invalid in [legacy, {**first, "conv_id": turn.store.create_conversation()},
                    {**first, "retry_assistant_msg_id": second["retry_assistant_msg_id"]},
                    {"retry_user_msg_id": second["retry_user_msg_id"]}]:
        with pytest.raises(HTTPException, match="generation_retry_unavailable"):
            turn.send(**invalid)
    turn.store.update_message_content(first["retry_user_msg_id"], "Edited")
    turn.store.delete_message(second["retry_assistant_msg_id"])
    for pair in (first, second):
        with pytest.raises(HTTPException, match="generation_retry_unavailable"):
            turn.send(**pair)
    assert len(turn.tasks) == 2
