from __future__ import annotations

from pathlib import Path
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field

from api.deps import get_settings, load_prefs
from kb.figure_inspection import (
    inspect_figure_with_vision,
    render_source_pdf_page_png,
    resolve_figure_for_citation,
    resolve_source_pdf_page_info,
)
from kb.path_safety import reference_source_roots

router = APIRouter(prefix="/api/figures", tags=["figures"])


def _figure_asset_roots() -> list[Path]:
    from api.routers.library import _md_dir

    s = get_settings()
    return reference_source_roots(md_root=_md_dir(), db_dir=s.db_dir)


def _figure_pdf_root() -> Path:
    from api.routers.library import _pdf_dir

    return _pdf_dir()


class FigureInspectBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    source_path: str = Field(..., max_length=1200)
    figure_num: int = Field(0, ge=0, le=999)
    figure_scope: str = Field("", max_length=40)
    block_id: str = Field("", max_length=160)
    anchor_id: str = Field("", max_length=160)
    heading_path: str = Field("", max_length=600)
    evidence_quote: str = Field("", max_length=1600)
    question: str = Field("", max_length=500)
    locale: str = Field("", max_length=16)


@router.get("/resolve")
def resolve_figure(
    source_path: str = Query(..., max_length=1200),
    block_id: str = Query("", max_length=160),
    anchor_id: str = Query("", max_length=160),
    heading_path: str = Query("", max_length=600),
    evidence_quote: str = Query("", max_length=1600),
    figure_num: int = Query(0, ge=0, le=999),
    figure_scope: str = Query("", max_length=40),
    page: int = Query(0, ge=0, le=5000),
):
    s = get_settings()
    resolved = resolve_figure_for_citation(
        source_path=source_path,
        asset_roots=_figure_asset_roots(),
        block_id=block_id,
        anchor_id=anchor_id,
        heading_path=heading_path,
        evidence_quote=evidence_quote,
        figure_num=figure_num,
        figure_scope=figure_scope,
        page=page,
        vision_available=bool(s.vision_api_key or s.text_api_key),
    )
    return {k: v for k, v in resolved.items() if not k.startswith("_")}


@router.post("/inspect")
def inspect_figure(body: FigureInspectBody):
    s = get_settings()
    prefs = load_prefs()
    locale = str(body.locale or prefs.get("ui_locale") or "zh").strip()
    try:
        return inspect_figure_with_vision(
            settings=s,
            source_path=body.source_path,
            asset_roots=_figure_asset_roots(),
            figure_num=body.figure_num,
            figure_scope=body.figure_scope,
            block_id=body.block_id,
            anchor_id=body.anchor_id,
            heading_path=body.heading_path,
            evidence_quote=body.evidence_quote,
            question=body.question,
            locale=locale,
        )
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc


@router.get("/page-info")
def get_source_pdf_page_info(
    source_path: str = Query(..., max_length=1200),
    page: int = Query(1, ge=1, le=5000),
    highlight_text: str = Query("", max_length=1600),
    include_markdown: bool = Query(False),
):
    return resolve_source_pdf_page_info(
        source_path=source_path,
        asset_roots=_figure_asset_roots(),
        pdf_root=_figure_pdf_root(),
        page=page,
        highlight_text=highlight_text,
        include_markdown=include_markdown,
    )


@router.get("/page-render")
def get_source_pdf_page_render(
    source_path: str = Query(..., max_length=1200),
    page: int = Query(1, ge=1, le=5000),
    dpi: int = Query(160, ge=96, le=280),
):
    try:
        png_bytes = render_source_pdf_page_png(
            source_path=source_path,
            asset_roots=_figure_asset_roots(),
            pdf_root=_figure_pdf_root(),
            page=page,
            dpi=dpi,
        )
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"Cache-Control": "private, max-age=300"},
    )
