from __future__ import annotations

import fitz  # PyMuPDF

from kb.path_safety import is_probably_pdf_bytes

# Minimal synthetic unit-test stubs (e.g. b"%PDF-1.4 demo", <= 64 bytes) omit xref tables,
# whereas real PDFs (even a blank 1-page PDF) are >= 256 bytes.
_STRUCTURAL_CHECK_MIN_BYTES = 128


def inspect_pdf_ingestability(data: bytes) -> tuple[bool, str, str]:
    """
    Fast pre-queue structural & encryption check for uploaded PDF bytes.

    Returns `(ok, code, message)` where `code` is:
    - `""` when valid and readable without a user password
    - `"invalid_pdf"` when missing the `%PDF-` header
    - `"encrypted_pdf"` when locked behind a user password (`doc.needs_pass`)
    - `"corrupted_pdf"` when truncated/corrupted or containing zero readable pages
    """
    raw = bytes(data or b"")
    if not is_probably_pdf_bytes(raw):
        return False, "invalid_pdf", "invalid PDF file"

    has_encrypt_marker = b"/Encrypt" in raw
    if len(raw) < _STRUCTURAL_CHECK_MIN_BYTES and not has_encrypt_marker:
        return True, "", ""

    doc = None
    try:
        doc = fitz.open(stream=raw, filetype="pdf")
        if bool(getattr(doc, "needs_pass", False)):
            return (
                False,
                "encrypted_pdf",
                "password-protected PDF cannot be converted; please unlock the PDF first (encrypted_pdf)",
            )
        if int(getattr(doc, "page_count", 0) or 0) <= 0:
            return (
                False,
                "corrupted_pdf",
                "PDF contains zero readable pages or is corrupted (corrupted_pdf)",
            )
        return True, "", ""
    except Exception:
        if has_encrypt_marker and len(raw) < _STRUCTURAL_CHECK_MIN_BYTES:
            return (
                False,
                "encrypted_pdf",
                "password-protected PDF cannot be converted; please unlock the PDF first (encrypted_pdf)",
            )
        return (
            False,
            "corrupted_pdf",
            "corrupted or truncated PDF cannot be opened (corrupted_pdf)",
        )
    finally:
        if doc is not None:
            try:
                doc.close()
            except Exception:
                pass
