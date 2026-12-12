from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
RELEASE = ROOT / "tools" / "release"


@pytest.mark.skipif(os.name != "nt", reason="Windows PowerShell signing policy")
def test_windows_signing_rejects_invalid_or_mismatched_declarations(tmp_path: Path) -> None:
    script = Path(__file__).resolve().with_name("windows_signing_policy.ps1")
    subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(script)],
        check=True, timeout=45, cwd=tmp_path,
    )


def test_signing_checks_run_against_the_shipped_files_and_do_not_publish_dispatches() -> None:
    workflow = (ROOT / ".github/workflows/release-windows.yml").read_text(encoding="utf-8")
    assert "inputs.require_signature" in workflow and "vars.PI_ZAYA_REQUIRE_SIGNING" in workflow
    assert "vars.PI_ZAYA_EXPECTED_SIGNER_THUMBPRINT" in workflow
    assert workflow.index("Build verified optional local semantic component") < workflow.index("Import optional trusted")
    assert workflow.index("Remove imported code-signing certificate") < workflow.index("Smoke-test downloaded ZIP")
    assert "github.event_name == 'push'" in workflow.split("Publish GitHub prerelease", 1)[1]
    policy = (RELEASE / "Authenticode.ps1").read_text(encoding="utf-8")
    assert "1.3.6.1.5.5.7.3.3" in policy and "$chain.Build($Certificate)" in policy
    assert "X509RevocationMode]::Online" in policy
    for target in ("smoke_windows_portable.ps1", "smoke_windows_installer.ps1"):
        smoke = (RELEASE / target).read_text(encoding="utf-8")
        assert "Assert-PiZayaLauncherDeclaration" in smoke
        assert "Get-PiZayaAuthenticodeState" in smoke and "ExpectedThumbprint" in smoke
