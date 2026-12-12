from __future__ import annotations

import json
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from kb.app_paths import configure_release_environment, release_data_root, release_path_defaults
from kb.library_paths import resolve_library_paths
from kb.version import read_app_version, release_tag


def test_canonical_version_is_valid_and_tagged() -> None:
    version = read_app_version()

    assert version == "0.1.0-beta.18"
    assert release_tag(version) == "v0.1.0-beta.18"


def test_invalid_version_file_is_rejected(tmp_path: Path) -> None:
    version_file = tmp_path / "VERSION"
    version_file.write_text("release one\n", encoding="utf-8")

    assert read_app_version(version_file) == "unknown"


def test_development_mode_does_not_relocate_data(tmp_path: Path) -> None:
    env = {"LOCALAPPDATA": str(tmp_path)}

    assert release_data_root(env) is None
    assert configure_release_environment(env) is None
    assert "KB_DB_DIR" not in env


def test_release_mode_uses_local_app_data_and_preserves_overrides(tmp_path: Path) -> None:
    explicit_db = tmp_path / "operator-db"
    env = {
        "KB_RELEASE_MODE": "1",
        "LOCALAPPDATA": str(tmp_path),
        "KB_DB_DIR": str(explicit_db),
    }

    root = configure_release_environment(env)

    assert root == (tmp_path / "Pi_zaya").resolve()
    assert Path(env["KB_DB_DIR"]) == explicit_db
    assert Path(env["KB_CHAT_DB"]) == root / "chat.sqlite3"
    assert Path(env["KB_USER_PREFS_PATH"]) == root / "user_prefs.json"
    assert Path(env["KB_PDF_DIR"]) == root / "pdfs"
    assert Path(env["KB_MD_DIR"]) == root / "markdown"


def test_explicit_app_data_dir_enables_release_paths(tmp_path: Path) -> None:
    root = tmp_path / "portable-data"
    env = {"KB_APP_DATA_DIR": str(root)}

    resolved = configure_release_environment(env, create_directories=True)

    assert resolved == root.resolve()
    assert (root / "db").is_dir()
    assert (root / "logs").is_dir()
    assert (root / "runtime").is_dir()


def test_packaged_profile_ignores_empty_overrides_and_keeps_custom_paths(tmp_path: Path) -> None:
    root = (tmp_path / "Pi_zaya").resolve()
    defaults = release_path_defaults(root)
    custom_chat = tmp_path / "custom.sqlite3"
    env = {key: "" for key in defaults}
    env.update(
        KB_RELEASE_MODE="1",
        LOCALAPPDATA=str(tmp_path),
        KB_APP_DATA_DIR="  ",
        KB_MD_DIR="\t",
        KB_CHAT_DB=str(custom_chat),
    )

    assert configure_release_environment(env, create_directories=True) == root
    assert env["KB_APP_DATA_DIR"] == str(root)
    assert {key: env[key] for key in defaults} == {**defaults, "KB_CHAT_DB": str(custom_chat)}
    paths = resolve_library_paths(SimpleNamespace(db_dir=env["KB_DB_DIR"]), environ=env)
    assert paths.pdf_dir == root / "pdfs" and paths.pdf_dir.is_dir()
    assert paths.md_dir == root / "markdown" and paths.md_dir.is_dir()
    assert (root / "db").is_dir()

    dev = {"KB_MD_DIR": "", "KB_APP_DATA_DIR": ""}
    assert configure_release_environment(dev) is None
    assert dev == {"KB_MD_DIR": "", "KB_APP_DATA_DIR": ""}


def test_embedded_python_only_extends_its_own_package_path() -> None:
    root = Path(__file__).resolve().parents[2]
    hook = root / "packaging/windows/embedded_sitecustomize.py"
    extend = runpy.run_path(str(hook))["_package_path"]
    runtime = r"C:\Local Apps\文献\runtime\python"
    site = runtime + r"\Lib\site-packages"
    assert extend(site, runtime) == "\\\\?\\" + site
    share = r"\\host\share\Pi_zaya\runtime\python"
    assert extend(share + r"\Lib\site-packages", share) == (
        r"\\?\UNC\host\share\Pi_zaya\runtime\python\Lib\site-packages"
    )
    for other in (runtime, r"C:\other\Lib\site-packages", site + "-old", "", r"..\..", "\\\\?\\" + site):
        assert extend(other, runtime) == other
    builder = (root / "tools/release/build_windows_portable.ps1").read_text(encoding="utf-8")
    assert builder.index("-m pip check") < builder.index("embedded_sitecustomize.py")


def test_server_starts_without_importing_model_sdk_and_can_still_create_a_client() -> None:
    probe = """
import sys
from types import SimpleNamespace
from server import app
from api.routers.settings import _test_chat_completion
from kb.llm import DeepSeekChat

assert app.routes
assert not _test_chat_completion(api_key=None, base_url='', model='', timeout_s=1)['ok']
assert 'openai' not in sys.modules
settings = SimpleNamespace(text_api_key='unused', text_base_url='http://127.0.0.1:1', auto_route=False)
client = DeepSeekChat(settings)._client
assert isinstance(client, sys.modules['openai'].OpenAI)
client.close()
"""
    subprocess.run(
        [sys.executable, "-B", "-c", probe],
        cwd=Path(__file__).resolve().parents[2],
        check=True, timeout=90,
    )


def test_version_is_consistent_across_frontend_manifests() -> None:
    root = Path(__file__).resolve().parents[2]
    expected = read_app_version()
    package = json.loads((root / "web" / "package.json").read_text(encoding="utf-8"))
    lock = json.loads((root / "web" / "package-lock.json").read_text(encoding="utf-8"))

    assert package["version"] == expected
    assert package["license"] == "MIT"
    assert lock["version"] == expected
    assert lock["packages"][""]["version"] == expected
    assert lock["packages"][""]["license"] == "MIT"


def test_public_download_docs_are_bilingual_and_asset_specific() -> None:
    root = Path(__file__).resolve().parents[2]
    version = read_app_version()
    english_readme = (root / "README.md").read_text(encoding="utf-8")
    chinese_readme_path = root / "README.zh-CN.md"
    chinese_readme = chinese_readme_path.read_text(encoding="utf-8")
    package_guide = (root / "packaging" / "windows" / "README-中文.md").read_text(
        encoding="utf-8"
    )
    release_notes_path = root / "docs" / "releases" / f"v{version}.md"
    release_notes = release_notes_path.read_text(encoding="utf-8")
    expected_installer = f"Pi_zaya-v{version}-windows-x64-setup.exe"
    expected_archive = f"Pi_zaya-v{version}-windows-x64.zip"

    assert chinese_readme_path.is_file()
    assert release_notes_path.is_file()
    assert "[简体中文](README.zh-CN.md)" in english_readme
    assert "[English](README.md)" in chinese_readme
    assert "Source development quick start" in english_readme
    assert "Windows installer or portable ZIP do **not** need Python" in english_readme
    assert expected_installer in english_readme
    assert expected_archive in english_readme
    assert expected_installer in chinese_readme
    assert expected_archive in chinese_readme
    assert "*.manifest.json" in package_guide
    assert "Source code" in package_guide
    assert "setup.exe.sha256" in package_guide
    assert "## 中文下载说明" in release_notes
    assert "## English download guide" in release_notes
    assert expected_installer in release_notes
    assert expected_archive in release_notes
    assert "*.sha256" in release_notes
    assert "*.manifest.json" in release_notes
    assert "GitHub 自动生成的 Source code" in release_notes


def test_windows_release_contract_keeps_license_and_smoke_gates() -> None:
    root = Path(__file__).resolve().parents[2]
    workflow = (root / ".github" / "workflows" / "release-windows.yml").read_text(encoding="utf-8")
    builder_path = root / "tools" / "release" / "build_windows_portable.ps1"
    smoke_path = root / "tools" / "release" / "smoke_windows_portable.ps1"
    installer_builder_path = root / "tools" / "release" / "build_windows_installer.ps1"
    installer_smoke_path = root / "tools" / "release" / "smoke_windows_installer.ps1"
    installer_script_path = root / "packaging" / "windows" / "Pi_zaya.iss"
    native_launcher_path = root / "packaging" / "windows" / "PiZayaLauncher.cs"
    builder = builder_path.read_text(encoding="utf-8")
    smoke = smoke_path.read_text(encoding="utf-8")
    installer_builder = installer_builder_path.read_text(encoding="utf-8")
    installer_smoke = installer_smoke_path.read_text(encoding="utf-8")
    installer_script = installer_script_path.read_text(encoding="utf-8")
    launcher = (root / "packaging" / "windows" / "Start-Pi-zaya.ps1").read_text(encoding="utf-8")
    stopper = (root / "packaging" / "windows" / "Stop-Pi-zaya.ps1").read_text(encoding="utf-8")
    native_launcher = native_launcher_path.read_text(encoding="utf-8")
    chinese_readme_path = root / "packaging" / "windows" / "README-中文.md"
    chinese_readme = chinese_readme_path.read_text(encoding="utf-8")
    ignore_lines = (root / ".gitignore").read_text(encoding="utf-8").splitlines()

    assert builder_path.is_file()
    assert smoke_path.is_file()
    assert installer_builder_path.is_file()
    assert installer_smoke_path.is_file()
    assert installer_script_path.is_file()
    assert native_launcher_path.is_file()
    assert "/release/" in ignore_lines
    assert "release/" not in ignore_lines
    assert "tags:" in workflow
    assert "LICENSE is required" in workflow
    assert "smoke_windows_portable.ps1" in workflow
    assert "build_windows_installer.ps1" in workflow
    assert "smoke_windows_installer.ps1" in workflow
    assert "WINDOWS_SIGNING_CERT_BASE64" in workflow
    assert "Pyrsys B\\.V\\." in workflow
    assert "--prerelease" in workflow
    assert "PI_ZAYA_RELEASE_NOTES" in workflow
    assert "docs/releases/v$version.md" in workflow
    assert "--notes-file" in workflow
    assert "--generate-notes" not in workflow
    assert "PythonRuntime Embedded" in workflow
    assert "requirements-file: requirements-release.txt" in workflow
    assert 'PYTHONUTF8: "1"' in workflow
    assert 'PYTHONIOENCODING: "utf-8"' in workflow
    assert "Retain frontend E2E failure diagnostics" in workflow
    assert "AllowMissingLicense" in builder
    assert "AllowDirty" in builder
    assert "source_dirty" in builder
    assert chinese_readme_path.is_file()
    assert '"README.zh-CN.md"' in builder
    assert '"packaging\\windows\\README-中文.md"' in builder
    assert "Build-WindowsLauncher" in builder
    assert "Invoke-PiZayaAuthenticodeSign" in builder
    assert "launcher_signed" in builder
    assert "AssemblyInformationalVersion" in builder
    assert '"Pi_zaya.exe"' in builder
    assert 'entrypoint = "Pi_zaya.exe"' in builder
    assert 'fallback_entrypoint = "Start-Pi-zaya.cmd"' in builder
    assert '"README-中文.md"' in smoke
    assert '"README.zh-CN.md"' in smoke
    assert '"README.zh-CN.md"' in installer_builder
    assert '"README.zh-CN.md"' in installer_smoke
    assert '"Pi_zaya.exe"' in smoke
    assert "WaitForExit(65000)" in smoke
    assert "occupied preferred port" in smoke
    assert "配置 API Key 和模型" in chinese_readme
    assert "不会被发送给多家服务" in chinese_readme
    assert "不会一直卡在加载状态" in chinese_readme
    assert "系统托盘" in chinese_readme
    assert "Pi_zaya.exe" in chinese_readme
    assert '"LICENSE"' in smoke
    assert 'manifest.license -ne "MIT"' in smoke
    assert "manifest.source_dirty" in smoke
    assert "AllowDirty" in smoke
    assert "ArchivePath" in smoke
    assert "CleanProfile" in smoke
    assert "Expand-Archive" in smoke
    assert '"python.exe", "python3.exe", "node.exe", "npm.cmd"' in smoke
    assert "Clean-profile launch did not use the expected isolated data directory" in smoke
    assert "/api/app/onboarding-status" in smoke
    assert "Clean-profile onboarding did not start at text-model setup" in smoke
    assert "Clean-profile PDF directory did not use the application-managed default" in smoke
    assert "Clean-profile Markdown directory did not use the application-managed default" in smoke
    assert "Smoke-test downloaded ZIP on a clean Windows profile" in workflow
    assert "-ArchivePath" in workflow
    assert "-CleanProfile" in workflow
    assert "Copyright \\(c\\) [^\\r\\n]+ LittlePyx" in workflow
    assert 'KB_RELEASE_MODE = "1"' in launcher
    assert 'KB_SERVER_HOST = "127.0.0.1"' in launcher
    assert "Get-AvailableLoopbackPort" in launcher
    assert "Elapsed.TotalSeconds -lt 45" in launcher
    assert "streamlit run" not in launcher.lower()
    assert "did not stop within 10 seconds" in stopper
    assert "NotifyIcon" in native_launcher
    assert "MutexName" in native_launcher
    assert "StartTimeoutMilliseconds = 60000" in native_launcher
    assert "Do not call the unbounded WaitForExit()" in native_launcher
    assert "PrivilegesRequired=lowest" in installer_script
    assert "AppMutex=Local\\Pi_zaya.WindowsLauncher" in installer_script
    assert "SignedUninstaller=yes" in installer_script
    assert "uninstall_preserves_user_data" in installer_builder
    assert "Get-PiZayaAuthenticodeState" in installer_builder
    assert "In-place installer upgrade removed user data" in installer_smoke
    assert "Uninstaller removed Pi_zaya user data" in installer_smoke
    assert "A real Pi_zaya installation already exists" in installer_smoke


def test_windows_release_builds_and_embeds_optional_semantic_component() -> None:
    root = Path(__file__).resolve().parents[2]
    workflow = (root / ".github" / "workflows" / "release-windows.yml").read_text(
        encoding="utf-8"
    )
    portable = (root / "tools" / "release" / "build_windows_portable.ps1").read_text(
        encoding="utf-8"
    )
    builder = (
        root / "tools" / "release" / "build_local_semantic_component.py"
    ).read_text(encoding="utf-8")
    service = (root / "kb" / "local_semantic_component_service.py").read_text(
        encoding="utf-8"
    )
    product_validator = (
        root / "tools" / "release" / "validate_local_semantic_product_path.py"
    ).read_text(encoding="utf-8")
    archive = "Pi_zaya-local-semantic-e5-small-v1-windows-x64.zip"

    assert "Build verified optional local semantic component" in workflow
    assert "lighter_runtime_requirements_v1.txt" in workflow
    assert "multilingual_e5_small_official_onnx_v1" in workflow
    assert "build_local_semantic_component.py" in workflow
    assert f'release\\{archive}"' in workflow
    assert f'release\\{archive}.sha256"' in workflow
    assert "LocalSemanticComponentManifestPath" in portable
    assert "kb\\local_semantic_component_manifest.json" in portable
    assert "local_semantic_component_manifest_included" in portable
    assert "EXPECTED_ARTIFACT_TREE_SHA256" in builder
    assert "__pycache__" in builder and '".pyc"' in builder
    assert "date_time=(1980, 1, 1, 0, 0, 0)" in builder
    assert "LOCAL_SEMANTIC_COMPONENT_BUNDLED_MANIFEST_PATH" in service
    assert "Validate promoted local semantic product path" in workflow
    assert "validate_local_semantic_product_path.py" in workflow
    assert '"used_mode") != "hybrid_local"' in product_validator
    assert "local_semantic_scope_not_eligible" in product_validator
    assert '"library_unchanged"' in product_validator
    assert "build_local_semantic_acceptance_report" in product_validator
    assert "KB_LOCAL_OBSERVABILITY_PATH" in product_validator
    assert "warm_hybrid_latency_ms" in product_validator
    assert "observation_path.unlink(missing_ok=True)" in product_validator


def test_browser_gates_retain_first_failure_diagnostics() -> None:
    root = Path(__file__).resolve().parents[2]
    config = (root / "web" / "playwright.config.ts").read_text(encoding="utf-8")
    ci_workflow = (root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    release_workflow = (root / ".github" / "workflows" / "release-windows.yml").read_text(encoding="utf-8")

    assert "trace: 'retain-on-failure'" in config
    assert "screenshot: 'only-on-failure'" in config
    assert "Retain frontend E2E failure diagnostics" in ci_workflow
    assert "Retain frontend E2E failure diagnostics" in release_workflow
    assert "web/test-results/" in ci_workflow
    assert "web/test-results/" in release_workflow


def test_mit_license_contract() -> None:
    root = Path(__file__).resolve().parents[2]
    license_text = (root / "LICENSE").read_text(encoding="utf-8")

    assert license_text.startswith("MIT License\n")
    assert "Copyright (c) 2026 LittlePyx" in license_text
    assert "Permission is hereby granted, free of charge" in license_text
    assert "THE SOFTWARE IS PROVIDED \"AS IS\"" in license_text


def test_release_runtime_dependencies_are_exactly_pinned() -> None:
    root = Path(__file__).resolve().parents[2]
    lines = (root / "requirements-release.txt").read_text(encoding="utf-8").splitlines()
    requirements = [line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")]

    assert requirements
    assert all("==" in requirement for requirement in requirements)
    assert "openai==2.16.0" in requirements
    assert "PyMuPDF==1.26.5" in requirements
    assert "pdfplumber==0.11.8" in requirements
