from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest

from kb.app_paths import release_path_defaults


ROOT = Path(__file__).resolve().parents[2]
HELPER = ROOT / "packaging/windows/upgrade_snapshot.py"
spec = importlib.util.spec_from_file_location("upgrade_snapshot", HELPER)
assert spec is not None and spec.loader is not None
snapshot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(snapshot)
VERSION = "0.1.0-beta.18"


def _seed(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE IF NOT EXISTS records(value TEXT)")
        db.execute("INSERT INTO records VALUES(?)", (content,))
        db.commit()


def _values(path: Path) -> list[str]:
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        return [row[0] for row in db.execute("SELECT value FROM records ORDER BY rowid")]


def test_install_creates_no_point_without_existing_metadata(tmp_path: Path) -> None:
    assert snapshot.create_snapshot({"LOCALAPPDATA": str(tmp_path)}, VERSION) is None
    assert list(tmp_path.iterdir()) == []


def test_snapshot_preserves_live_wal_and_recovery_never_overwrites_a_profile(tmp_path: Path) -> None:
    profile = tmp_path / "Pi_zaya"
    env = {"LOCALAPPDATA": str(tmp_path)}
    db_path = profile / "chat.sqlite3"
    _seed(db_path, "first")
    _seed(profile / "library.sqlite3", "第二篇")
    _seed(profile / "user_issues.sqlite3", "issue")
    _seed(profile / "db/local_semantic_preparation.sqlite3", "prep")
    _seed(profile / "db/local_semantic_component_lifecycle.sqlite3", "lifecycle")
    _seed(profile / "unrelated.sqlite3", "unrelated")
    (profile / "user_prefs.json").write_text("PRIVATE", encoding="utf-8")
    with closing(sqlite3.connect(db_path)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA wal_autocheckpoint=0")
        db.execute("INSERT INTO records VALUES ('wal')")
        db.commit()
        db.execute("INSERT INTO records VALUES ('uncommitted')")
        assert Path(f"{db_path}-wal").stat().st_size > 0
        point = snapshot.create_snapshot(env, VERSION)
        db.rollback()
        db.execute("INSERT INTO records VALUES ('later')")
        db.commit()

    assert point.parent == profile / "backups"
    assert point.name.startswith("pre-upgrade-")
    assert len(snapshot.verify_snapshot(point)) == 5
    assert not list(point.rglob("*-wal"))
    assert not list(point.rglob("*-shm"))
    assert not (point / "user_prefs.json").exists()
    assert not (point / "unrelated.sqlite3").exists()
    assert _values(point / "chat.sqlite3") == ["first", "wal"]
    assert _values(db_path) == ["first", "wal", "later"]
    destination = tmp_path / "recovered"
    snapshot.recover_to(point, destination)
    assert _values(destination / "library.sqlite3") == ["第二篇"]
    assert _values(destination / "chat.sqlite3") == ["first", "wal"]
    with pytest.raises(FileExistsError):
        snapshot.recover_to(point, profile)
    with pytest.raises(ValueError):
        snapshot.recover_to(point, point / "nested")
    assert snapshot.create_snapshot(env, VERSION) != point
    assert _values(point / "chat.sqlite3") == ["first", "wal"]


def test_standalone_cli_respects_overrides_and_never_exposes_full_paths(tmp_path: Path) -> None:
    profile = tmp_path / "私人目录 #1"
    env = {key: value for key, value in os.environ.items() if not key.startswith("KB_")}
    env.update({
        "KB_APP_DATA_DIR": str(profile), "KB_BACKUP_DIR": str(tmp_path / "points"),
        "KB_CHAT_DB": str(tmp_path / "other" / "custom #1%20.db"),
        "KB_DB_DIR": str(tmp_path / "custom-index"),
    })
    _seed(Path(env["KB_CHAT_DB"]), "saved")
    _seed(Path(env["KB_DB_DIR"]) / "local_semantic_preparation.sqlite3", "index")
    _seed(profile / "chat.sqlite3", "ignored")
    command = [sys.executable, "-I", "-S", "-B", str(HELPER)]
    result = subprocess.run(
        [*command, "--before-upgrade", VERSION], env=env, capture_output=True, check=True, timeout=30,
    )
    point, = Path(env["KB_BACKUP_DIR"]).glob("pre-upgrade-*")
    manifest = (point / "manifest.json").read_text(encoding="utf-8")
    assert str(tmp_path.name) not in manifest and tmp_path.name.encode() not in result.stdout
    assert json.loads(manifest)["upgrade_to"] == VERSION
    assert _values(point / "chat.sqlite3") == ["saved"]
    assert _values(point / "db/local_semantic_preparation.sqlite3") == ["index"]
    assert _values(profile / "chat.sqlite3") == ["ignored"]
    recovered = tmp_path / "staged"
    subprocess.run(
        [*command, "--verify", str(point), "--recover-to", str(recovered)], env=env, check=True, timeout=30,
    )
    assert _values(recovered / "chat.sqlite3") == ["saved"]


@pytest.mark.parametrize("failure", ["corrupt", "directory", "orphan", "empty", "relative", "blocked", "busy"])
def test_unusable_metadata_aborts_before_finalizing_any_point(
    tmp_path: Path, failure: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = {"KB_APP_DATA_DIR": str(tmp_path)}
    _seed(tmp_path / "chat.sqlite3", "intact")
    path = tmp_path / "library.sqlite3"
    if failure == "corrupt":
        path.write_bytes(b"not SQLite")
    elif failure == "directory":
        path.mkdir()
    elif failure == "orphan":
        Path(f"{path}-wal").write_bytes(b"orphan")
    elif failure == "empty":
        path.touch()
    elif failure == "relative":
        env["KB_BACKUP_DIR"] = "./backups"
    elif failure == "blocked":
        (tmp_path / "backups").write_bytes(b"not a directory")
    else:
        monkeypatch.setattr(snapshot, "_TIMEOUT", -1)
    with pytest.raises((OSError, sqlite3.Error, ValueError)):
        snapshot.create_snapshot(env, VERSION)
    assert not [path for path in tmp_path.rglob("*") if "pre-upgrade-" in path.name]
    assert _values(tmp_path / "chat.sqlite3") == ["intact"]


@pytest.mark.parametrize("change", ["checksum", "missing", "traversal", "sidecar", "undeclared", "kind"])
def test_snapshot_validation_rejects_damaged_or_unsafe_inputs(tmp_path: Path, change: str) -> None:
    _seed(tmp_path / "chat.sqlite3", "untouched")
    point = snapshot.create_snapshot({"KB_APP_DATA_DIR": str(tmp_path)}, VERSION)
    manifest = point / "manifest.json"
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    if change == "checksum":
        (point / "chat.sqlite3").write_bytes(b"tamper")
    elif change == "missing":
        (point / "chat.sqlite3").unlink()
    elif change == "traversal":
        payload["sha256"]["../../chat.sqlite3"] = payload["sha256"]["chat.sqlite3"]
    elif change == "undeclared":
        _seed(point / "library.sqlite3", "not declared")
    elif change == "sidecar":
        (point / "chat.sqlite3-wal").touch()
    else:
        payload["kind"] = "workspace"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    destination = tmp_path / "no-output"
    with pytest.raises(ValueError):
        snapshot.recover_to(point, destination)
    assert not destination.exists()
    assert _values(tmp_path / "chat.sqlite3") == ["untouched"]


def test_setup_snapshots_after_stop_before_install_and_smoke_recovers() -> None:
    script = (ROOT / "packaging/windows/Pi_zaya.iss").read_text(encoding="utf-8")
    assert script.index("Flags: dontcopy") < script.index("ignoreversion recursesubdirs")
    before = script.split("function PrepareToInstall", 1)[1]
    assert before.index("StopScript") < before.index("if Result <> '' then Exit") < before.index("--before-upgrade")
    assert "if ResultCode = 0 then" in before and "ewWaitUntilTerminated" in before
    smoke = (ROOT / "tools/release/smoke_windows_installer.ps1").read_text(encoding="utf-8")
    assert "$env:KB_APP_DATA_DIR = $dataRoot" in smoke
    assert "SELECT id FROM smoke_upgrade" in smoke and "--recover-to" in smoke
    assert "Invoke-SetupInstall -ExpectSnapshotFailure" in smoke and "$process.ExitCode -ne 7" in smoke


@pytest.mark.parametrize("shell", ["powershell.exe", "pwsh"])
def test_smoke_profile_clears_and_restores_path_overrides(shell: str, tmp_path: Path) -> None:
    executable = shutil.which(shell)
    if not executable:
        pytest.skip(f"{shell} is unavailable")
    probe = """
    $ErrorActionPreference = 'Stop'
    . ./SmokeProfile.ps1
    $saved = @{}
    foreach ($name in $dataOverrides) {
        $saved[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
        Set-PiZayaSmokeVariable $name $null
        if ([Environment]::GetEnvironmentVariables('Process').Contains($name)) {
            throw "Variable $name was left set"
        }
        Set-PiZayaSmokeVariable $name $saved[$name]
        if ([Environment]::GetEnvironmentVariable($name, 'Process') -cne $saved[$name]) {
            throw "Variable $name was not restored"
        }
        Write-Output $name
    }
    """
    overrides = release_path_defaults(tmp_path)
    env = {**os.environ, **overrides}
    env.pop("KB_PDF_DIR")
    result = subprocess.run(
        [executable, "-NoProfile", "-NonInteractive", "-Command", probe],
        cwd=ROOT / "tools/release", env=env, check=True, stdout=subprocess.PIPE, timeout=30,
    )
    assert set(result.stdout.decode("ascii").splitlines()) == set(overrides)
