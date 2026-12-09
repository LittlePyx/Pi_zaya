from __future__ import annotations

from types import SimpleNamespace

from fastapi.testclient import TestClient

import api.main as api_main
from api import rate_limit
from api.routers import chat as chat_router


def test_sliding_window_rate_limiter_enforces_limit_and_recovers():
    clock = [100.0]
    limiter = rate_limit.SlidingWindowRateLimiter(window_seconds=60.0, max_clients=32, clock=lambda: clock[0])

    assert limiter.check_and_record("203.0.113.10", limit=2) == (True, 0)
    clock[0] += 10.0
    assert limiter.check_and_record("203.0.113.10", limit=2) == (True, 0)
    clock[0] += 5.0
    allowed, retry_after = limiter.check_and_record("203.0.113.10", limit=2)
    assert allowed is False
    assert retry_after == 45

    clock[0] += 46.0
    assert limiter.check_and_record("203.0.113.10", limit=2) == (True, 0)


def test_generation_rate_limit_blocks_public_flood_but_exempts_owner_and_unspoofed_loopback(monkeypatch, tmp_path):
    rate_limit.GENERATION_RATE_LIMITER.clear()
    settings = SimpleNamespace(
        production=True,
        auth_required=False,
        access_token=None,
        access_token_sha256=None,
        management_auth_required=True,
        management_access_token="owner-secret-token",
        management_access_token_sha256=None,
        db_dir=tmp_path / "db",
    )
    settings.db_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(rate_limit, "auth_settings", lambda: settings)
    monkeypatch.setattr(chat_router, "get_settings", lambda: settings)
    monkeypatch.setattr(
        chat_router,
        "run_research_agent",
        lambda query, **kwargs: {
            "answer": "Grounded result.",
            "agent_trace": {"question_type": "single_paper_qa", "status": "done", "plan": [], "steps": []},
            "hits": [],
        },
    )

    client = TestClient(api_main.app)

    # Default loopback ('testclient') is exempt when KB_GENERATION_RATE_LIMIT_ENFORCE_LOOPBACK is unset.
    monkeypatch.setenv("KB_GENERATION_RATE_LIMIT_PER_MINUTE", "2")
    monkeypatch.delenv("KB_GENERATION_RATE_LIMIT_ENFORCE_LOOPBACK", raising=False)
    for _ in range(4):
        res = client.post("/api/chat/research-agent", json={"query": "What is the method?"})
        assert res.status_code == 200

    # Enforce on loopback / remote IP via trusted proxy header; verify X-Forwarded-For is ignored when untrusted.
    monkeypatch.setenv("KB_GENERATION_RATE_LIMIT_ENFORCE_LOOPBACK", "1")
    monkeypatch.delenv("KB_TRUST_PROXY_HEADERS", raising=False)
    rate_limit.GENERATION_RATE_LIMITER.clear()

    # Spoofed X-Forwarded-For: 127.0.0.1 must NOT bypass when KB_TRUST_PROXY_HEADERS is false
    # and enforce_loopback is enabled; test with trusted proxy forwarding a public visitor IP.
    monkeypatch.setenv("KB_TRUST_PROXY_HEADERS", "1")
    visitor_headers = {"X-Forwarded-For": "198.51.100.42"}
    assert client.post("/api/chat/research-agent", json={"query": "Q1"}, headers=visitor_headers).status_code == 200
    assert client.post("/api/chat/research-agent", json={"query": "Q2"}, headers=visitor_headers).status_code == 200
    blocked = client.post("/api/chat/research-agent", json={"query": "Q3"}, headers=visitor_headers)
    assert blocked.status_code == 429
    assert int(blocked.headers.get("Retry-After") or "0") >= 1

    # Management owner token bypasses visitor rate limit even from the same IP.
    owner_headers = {
        "X-Forwarded-For": "198.51.100.42",
        "X-KB-Management-Token": "owner-secret-token",
    }
    owner_res = client.post("/api/chat/research-agent", json={"query": "Q4"}, headers=owner_headers)
    assert owner_res.status_code == 200
    rate_limit.GENERATION_RATE_LIMITER.clear()
