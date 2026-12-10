from __future__ import annotations

import base64
import ctypes
from ctypes import wintypes
import os
from typing import Any

DPAPI_PREFIX = "dpapi:v1:"
_DPAPI_ENTROPY = b"Pi_zaya.user_prefs.dpapi.v1"
_CRYPTPROTECT_UI_FORBIDDEN = 0x01

SECRET_PREF_KEYS: frozenset[str] = frozenset(
    {
        "text_api_key",
        "vision_api_key",
        "web_search_api_key",
        "api_key",
        "qwen_api_key",
        "deepseek_api_key",
        "openai_api_key",
    }
)


class _DATA_BLOB(ctypes.Structure):
    _fields_ = [
        ("cbData", wintypes.DWORD),
        ("pbData", ctypes.POINTER(ctypes.c_char)),
    ]


def is_dpapi_available() -> bool:
    if os.name != "nt":
        return False
    if str(os.environ.get("KB_DISABLE_DPAPI") or "").strip() == "1":
        return False
    return hasattr(ctypes, "windll") and hasattr(ctypes.windll, "crypt32")


def _make_blob(raw: bytes) -> tuple[_DATA_BLOB, Any]:
    buf = ctypes.create_string_buffer(raw, len(raw))
    blob = _DATA_BLOB(len(raw), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))
    return blob, buf


def _dpapi_encrypt_bytes(plaintext: bytes) -> bytes:
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    crypt32.CryptProtectData.argtypes = [
        ctypes.POINTER(_DATA_BLOB),
        wintypes.LPCWSTR,
        ctypes.POINTER(_DATA_BLOB),
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(_DATA_BLOB),
    ]
    crypt32.CryptProtectData.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p

    in_blob, _in_buf = _make_blob(plaintext)
    ent_blob, _ent_buf = _make_blob(_DPAPI_ENTROPY)
    out_blob = _DATA_BLOB()
    ok = crypt32.CryptProtectData(
        ctypes.byref(in_blob),
        "Pi_zaya API Credential",
        ctypes.byref(ent_blob),
        None,
        None,
        _CRYPTPROTECT_UI_FORBIDDEN,
        ctypes.byref(out_blob),
    )
    if not ok:
        raise ctypes.WinError()
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        if out_blob.pbData:
            kernel32.LocalFree(ctypes.cast(out_blob.pbData, ctypes.c_void_p))


def _dpapi_decrypt_bytes(ciphertext: bytes) -> bytes:
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    crypt32.CryptUnprotectData.argtypes = [
        ctypes.POINTER(_DATA_BLOB),
        ctypes.c_void_p,
        ctypes.POINTER(_DATA_BLOB),
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(_DATA_BLOB),
    ]
    crypt32.CryptUnprotectData.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p

    in_blob, _in_buf = _make_blob(ciphertext)
    ent_blob, _ent_buf = _make_blob(_DPAPI_ENTROPY)
    out_blob = _DATA_BLOB()
    ok = crypt32.CryptUnprotectData(
        ctypes.byref(in_blob),
        None,
        ctypes.byref(ent_blob),
        None,
        None,
        _CRYPTPROTECT_UI_FORBIDDEN,
        ctypes.byref(out_blob),
    )
    if not ok:
        raise ctypes.WinError()
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        if out_blob.pbData:
            kernel32.LocalFree(ctypes.cast(out_blob.pbData, ctypes.c_void_p))


def protect_secret_value(value: str, *, allow_dpapi: bool = True) -> str:
    """Encrypt a plaintext secret with Windows DPAPI (`dpapi:v1:<base64>`); idempotent and POSIX-safe."""
    if not isinstance(value, str) or not value.strip():
        return value
    if value.startswith(DPAPI_PREFIX):
        return value
    if not allow_dpapi or not is_dpapi_available():
        return value
    try:
        encrypted = _dpapi_encrypt_bytes(value.encode("utf-8"))
        encoded = base64.b64encode(encrypted).decode("ascii")
        return f"{DPAPI_PREFIX}{encoded}"
    except Exception:
        return value


def unprotect_secret_value(value: str) -> str:
    """Decrypt a `dpapi:v1:<base64>` secret; passes legacy plaintext through and fails closed (`""`) on corrupt blobs."""
    if not isinstance(value, str) or not value:
        return value
    if not value.startswith(DPAPI_PREFIX):
        return value
    if not is_dpapi_available():
        return ""
    b64_payload = value[len(DPAPI_PREFIX) :].strip()
    if not b64_payload:
        return ""
    try:
        raw_cipher = base64.b64decode(b64_payload, validate=True)
        decrypted = _dpapi_decrypt_bytes(raw_cipher)
        return decrypted.decode("utf-8")
    except Exception:
        return ""
