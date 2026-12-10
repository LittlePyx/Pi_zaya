from __future__ import annotations

from pathlib import Path

from api.routers import references as refs_router


def test_reader_reference_cite_details_attaches_local_library_match(monkeypatch, tmp_path: Path) -> None:
    md_file = tmp_path / "Survey.en.md"
    md_text = "\n".join(
        [
            "# Survey on Single-Pixel Imaging",
            "",
            "Compressive sensing camera architectures were pioneered in [1] and extended in [2].",
            "",
            "## References",
            "",
            "[1] Duarte M F, Davenport M A, Baraniuk R G. Single-pixel imaging via compressive sampling. IEEE Signal Processing Magazine, 2008. doi:10.1109/MSP.2007.914730",
            "",
            "[2] Unknown Author. An external paper not stored locally. Journal of Testing, 2021. doi:10.1000/external.2021",
        ]
    )
    md_file.write_text(md_text, encoding="utf-8")

    class _FakeLibStore:
        def list_citation_records(self, limit: int = 8000) -> list[dict]:
            return [
                {
                    "path": str(tmp_path / "Duarte-2008.pdf"),
                    "sha1": "duarte-sha1",
                    "citation_meta": {
                        "title": "Single-pixel imaging via compressive sampling",
                        "doi": "10.1109/MSP.2007.914730",
                        "year": "2008",
                    },
                }
            ]

    monkeypatch.setattr(refs_router, "_lib_store", lambda: _FakeLibStore())
    monkeypatch.setattr(refs_router, "_reader_reference_index_data", lambda: {})
    monkeypatch.setattr(refs_router, "load_prefs", lambda: {"ui_locale": "zh"})

    details = refs_router._reader_reference_cite_details(
        md_text,
        source_path=str(md_file),
        source_name="Survey.en.md",
        md_path=md_file,
        doc_hash="hash123",
    )

    by_num = {int(item["num"]): item for item in details}
    assert by_num[1]["library_match_status"] == "in_library"
    assert by_num[1]["library_match_path"].endswith("Duarte-2008.pdf")
    assert by_num[2]["library_match_status"] == "not_in_library"
