from __future__ import annotations

from fastapi import APIRouter, Query

from api.deps import get_chat_store
from kb.evidence_organization_insights import collect_paper_backlinks

router = APIRouter(prefix="/api/references", tags=["backlinks"])


@router.get("/reader/backlinks")
def get_reader_paper_backlinks(
    source_path: str = Query(..., min_length=1, max_length=1200),
):
    return collect_paper_backlinks(get_chat_store(), source_path=source_path)
