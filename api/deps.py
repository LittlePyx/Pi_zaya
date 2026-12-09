from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from kb.chat_store import ChatStore
from kb.config import Settings, load_settings
from kb.prefs import atomic_save_prefs, load_prefs as _load_kb_prefs, resolve_prefs_path


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()


@lru_cache(maxsize=1)
def get_chat_store() -> ChatStore:
    return ChatStore(get_settings().chat_db_path)


_HERE = Path(__file__).resolve().parent.parent
_PREFS_PATH = _HERE / "user_prefs.json"


def prefs_path() -> Path:
    return resolve_prefs_path(_PREFS_PATH)


def load_prefs() -> dict:
    return _load_kb_prefs(prefs_path())


def save_prefs(data: dict) -> None:
    atomic_save_prefs(prefs_path(), data)
