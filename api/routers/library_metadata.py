from __future__ import annotations

import os
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from api.deps import get_settings, load_prefs
from api.internal_access import require_management_api
from kb.in_library_citation_graph import build_in_library_citation_graph
from kb.library_metadata_audit import (
    audit_library_citation_metadata,
    enrich_library_citation_metadata,
    save_library_citation_metadata_override,
)
from kb.library_paths import resolve_library_paths
from kb.library_store import LibraryStore

router = APIRouter(prefix="/api/library/metadata", tags=["library-metadata"])


def _lib_store() -> LibraryStore:
    return LibraryStore(get_settings().library_db_path)


def _resolved_dirs():
    return resolve_library_paths(get_settings(), load_prefs())


class MetadataEnrichBody(BaseModel):
    pdf_names: list[str] = Field(default_factory=list)
    use_crossref: bool = False
    apply: bool = True
    overwrite: bool = False


class MetadataSaveBody(BaseModel):
    pdf_name: str
    title: str | None = None
    authors: str | None = None
    year: str | None = None
    venue: str | None = None
    doi: str | None = None


@router.get("/citation-graph")
def get_library_citation_graph():
    settings = get_settings()
    dirs = _resolved_dirs()
    return build_in_library_citation_graph(
        lib_store=_lib_store(),
        db_dir=settings.db_dir,
        pdf_dir=dirs.pdf_dir,
        md_dir=dirs.md_dir,
    )


@router.get("/audit")
def get_library_metadata_audit():
    dirs = _resolved_dirs()
    return audit_library_citation_metadata(
        lib_store=_lib_store(),
        pdf_dir=dirs.pdf_dir,
        md_dir=dirs.md_dir,
    )


@router.post("/enrich", dependencies=[Depends(require_management_api)])
def post_library_metadata_enrich(body: MetadataEnrichBody):
    dirs = _resolved_dirs()
    try:
        budget_s = float(os.environ.get("KB_CROSSREF_BUDGET_S", "12") or 12.0)
    except Exception:
        budget_s = 12.0
    return enrich_library_citation_metadata(
        lib_store=_lib_store(),
        pdf_dir=dirs.pdf_dir,
        md_dir=dirs.md_dir,
        pdf_names=body.pdf_names,
        use_crossref=bool(body.use_crossref),
        crossref_budget_s=max(2.0, min(30.0, budget_s)),
        apply=bool(body.apply),
        overwrite=bool(body.overwrite),
    )


@router.post("/save", dependencies=[Depends(require_management_api)])
def post_library_metadata_save(body: MetadataSaveBody):
    dirs = _resolved_dirs()
    fields = body.model_dump(exclude={"pdf_name"}, exclude_none=True)
    try:
        return save_library_citation_metadata_override(
            lib_store=_lib_store(),
            pdf_dir=dirs.pdf_dir,
            md_dir=dirs.md_dir,
            pdf_name=body.pdf_name,
            fields=fields,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc))
