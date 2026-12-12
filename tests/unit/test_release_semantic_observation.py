from __future__ import annotations

import json

import pytest

from tools.release import validate_local_semantic_product_path as validator


def _lifecycle(operation: str, outcome: str) -> str:
    return json.dumps({
        "schema_version": 2,
        "name": "pi_zaya.local_semantic_component",
        "attributes": {"lifecycle_operation_id": operation, "outcome_id": f"local_semantic_component.{outcome}"},
    }) + "\n"


def _transcript() -> str:
    lines = [_lifecycle("enable", "started"), _lifecycle("enable", "ready")]
    for mode, cold in [("hybrid_local", True), ("hybrid_local", False), ("bm25", False)]:
        lines.append(json.dumps({
            "schema_version": 2,
            "name": "pi_zaya.retrieval",
            "attributes": {
                "requested_retrieval_mode_id": "hybrid_local", "used_retrieval_mode_id": mode,
                "cold_start": cold, "index_cache_hit": not cold, "duration_ms": 10,
                "automatic_fallback": mode == "bm25", "fallback_reason_id": "local_semantic_scope_not_eligible",
            },
        }) + "\n")
    lines.append(_lifecycle("remove", "started"))
    return "".join(lines)


def test_release_validation_waits_for_removal_event_after_state_commit(tmp_path, monkeypatch):
    path = tmp_path / "events.jsonl"
    path.write_text(_transcript(), encoding="utf-8")
    calls = []

    def publish(delay):
        calls.append(delay)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(_lifecycle("remove", "removed"))

    monkeypatch.setattr(validator.time, "monotonic", lambda: 10.03 if calls else 10.0)
    monkeypatch.setattr(validator.time, "sleep", publish)
    report = validator._await_removal_report(path, deadline=10.025)
    assert calls == pytest.approx([0.025])
    validator._verify_aggregate(report)
    report["retrieval"]["actual_hybrid_use_count"] -= 1
    with pytest.raises(RuntimeError, match="actual_hybrid_use_count"):
        validator._verify_aggregate(report)


@pytest.mark.parametrize("removal_events", [0, 2])
def test_validator_rejects_missing_or_duplicate_terminal_events(tmp_path, removal_events):
    path = tmp_path / "events.jsonl"
    path.write_text(_transcript() + _lifecycle("remove", "removed") * removal_events, encoding="utf-8")
    report = validator._await_removal_report(path, deadline=0)
    with pytest.raises(RuntimeError, match="removed_count"):
        validator._verify_aggregate(report)
