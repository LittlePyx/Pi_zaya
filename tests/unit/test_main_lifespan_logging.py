from __future__ import annotations

import asyncio
import logging

import api.main as api_main


def test_lifespan_logs_startup_warnings_and_stays_fail_open(monkeypatch, caplog):
    def fail_reconcile() -> None:
        raise RuntimeError("reconcile boom")

    def fail_outbox(_path) -> None:
        raise RuntimeError("outbox boom")

    def fail_warmup(_db_dir) -> None:
        raise RuntimeError("warmup boom")

    monkeypatch.setattr(api_main, "_bg_reconcile_persisted_jobs", fail_reconcile)
    monkeypatch.setattr(api_main, "start_remote_outbox_worker", fail_outbox)
    monkeypatch.setattr(api_main, "warm_retriever_async", fail_warmup)

    async def exercise() -> bool:
        async with api_main.lifespan(api_main.app):
            return True

    with caplog.at_level(logging.WARNING, logger=api_main.__name__):
        assert asyncio.run(exercise()) is True

    messages = [record.getMessage() for record in caplog.records]
    assert any("persisted job reconciliation failed" in msg for msg in messages)
    assert any("user-issue outbox worker failed" in msg for msg in messages)
    assert any("retriever warmup failed" in msg for msg in messages)
