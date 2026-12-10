from __future__ import annotations

import json
import os
from pathlib import Path
import pytest

from kb import prefs as kb_prefs
from kb.dpapi_secrets import (
    DPAPI_PREFIX,
    is_dpapi_available,
    protect_secret_value,
    unprotect_secret_value,
)


def test_legacy_plaintext_prefs_load_seamlessly_and_corrupt_dpapi_fails_closed(tmp_path: Path) -> None:
    prefs_file = tmp_path / "user_prefs.json"
    prefs_file.write_text(
        json.dumps(
            {
                "text_api_key": "sk-legacy-plaintext-123",
                "vision_api_key": f"{DPAPI_PREFIX}not-valid-base64!!!",
                "theme": "dark",
            }
        ),
        encoding="utf-8",
    )

    loaded = kb_prefs.load_prefs(prefs_file)
    assert loaded["text_api_key"] == "sk-legacy-plaintext-123"
    assert loaded["vision_api_key"] == ""
    assert loaded["theme"] == "dark"


@pytest.mark.skipif(os.name != "nt", reason="Windows DPAPI roundtrip requires Windows Crypt32")
def test_windows_dpapi_encrypts_api_keys_at_rest_and_decrypts_transparently(tmp_path: Path) -> None:
    assert is_dpapi_available() is True
    prefs_file = tmp_path / "user_prefs.json"
    input_prefs = {
        "text_api_key": "sk-test-deepseek-secret-xyz",
        "vision_api_key": "sk-test-qwen-vl-secret-abc",
        "web_search_api_key": "",
        "pdf_dir": "F:/papers/pdfs",
        "theme": "light",
    }

    kb_prefs.atomic_save_prefs(prefs_file, input_prefs)
    # Caller dictionary must not be mutated
    assert input_prefs["text_api_key"] == "sk-test-deepseek-secret-xyz"

    raw_on_disk = json.loads(prefs_file.read_text(encoding="utf-8"))
    assert raw_on_disk["text_api_key"].startswith(DPAPI_PREFIX)
    assert "sk-test-deepseek-secret-xyz" not in prefs_file.read_text(encoding="utf-8")
    assert raw_on_disk["vision_api_key"].startswith(DPAPI_PREFIX)
    assert raw_on_disk["pdf_dir"] == "F:/papers/pdfs"

    # Idempotency when re-saving already protected ciphertext
    assert protect_secret_value(raw_on_disk["text_api_key"]) == raw_on_disk["text_api_key"]
    assert unprotect_secret_value(raw_on_disk["text_api_key"]) == "sk-test-deepseek-secret-xyz"

    loaded = kb_prefs.load_prefs(prefs_file)
    assert loaded["text_api_key"] == "sk-test-deepseek-secret-xyz"
    assert loaded["vision_api_key"] == "sk-test-qwen-vl-secret-abc"
    assert loaded["pdf_dir"] == "F:/papers/pdfs"
