from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import stat

from api import deps
from api.routers import settings as settings_router
from kb import prefs as kb_prefs
from kb import user_issue_remote


def test_unified_prefs_lock_is_shared_across_modules():
    assert user_issue_remote._PREFS_WRITE_LOCK is kb_prefs.PREFS_LOCK


def test_kb_load_prefs_rejects_non_mapping_json(tmp_path):
    prefs_file = tmp_path / "user_prefs.json"
    prefs_file.write_text('["not", "a", "dict"]', encoding="utf-8")

    assert kb_prefs.load_prefs(prefs_file) == {}


def test_concurrent_settings_updates_and_client_id_generation_preserve_keys(monkeypatch, tmp_path):
    prefs_file = tmp_path / "runtime" / "user_prefs.json"
    monkeypatch.setenv("KB_USER_PREFS_PATH", str(prefs_file))
    monkeypatch.delenv("KB_USER_ISSUES_CLIENT_ID", raising=False)
    deps.save_prefs({"quality_data_sharing_enabled": True, "theme": "dark"})

    def run_settings_updates() -> None:
        for idx in range(25):
            theme = "light" if idx % 2 == 0 else "dark"
            settings_router.update_settings(
                settings_router.PrefsPatch(
                    theme=theme,
                    top_k=6 + (idx % 3),
                    text_model=f"qwen-test-{idx}",
                )
            )

    def run_client_id_reads() -> list[str]:
        return [user_issue_remote._quality_data_client_id() for _ in range(25)]

    with ThreadPoolExecutor(max_workers=4) as pool:
        fut_settings = pool.submit(run_settings_updates)
        fut_ids_a = pool.submit(run_client_id_reads)
        fut_ids_b = pool.submit(run_client_id_reads)
        fut_settings.result()
        ids = fut_ids_a.result() + fut_ids_b.result()

    stored = deps.load_prefs()
    assert stored["quality_data_sharing_enabled"] is True
    assert stored["text_model"] == "qwen-test-24"
    assert stored["quality_data_client_id"]
    assert set(ids) == {stored["quality_data_client_id"]}
    assert not list(prefs_file.parent.glob(f".{prefs_file.name}.*.tmp"))


def test_posix_prefs_file_permissions_restricted_to_owner(monkeypatch, tmp_path):
    recorded_modes: list[int] = []
    monkeypatch.setattr(kb_prefs, "_is_posix_host", lambda: True)
    monkeypatch.setattr(kb_prefs.os, "chmod", lambda _path, mode: recorded_modes.append(mode))

    prefs_file = tmp_path / "user_prefs.json"
    kb_prefs.atomic_save_prefs(prefs_file, {"text_api_key": "sk-secret-key"})

    expected_mode = stat.S_IRUSR | stat.S_IWUSR
    assert recorded_modes
    assert all(mode == expected_mode for mode in recorded_modes)
