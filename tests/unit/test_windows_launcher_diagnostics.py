from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest


SOURCE = Path(__file__).resolve().parents[2] / "packaging/windows/PiZayaLauncher.cs"


def test_tray_shortcuts_and_clipboard_use_diagnostics_only() -> None:
    source = SOURCE.read_text(encoding="utf-8")
    for label in ("打开日志目录", "打开本地数据目录", "复制诊断环境摘要"):
        assert f'new ToolStripMenuItem("{label}")' in source
    assert "Clipboard.SetDataObject(summary, true, 5, 80)" in source
    assert "string summary = LauncherDiagnostics.Build(" in source
    assert "[STAThread]" in source


@pytest.mark.skipif(os.name != "nt", reason="requires the Windows .NET Framework compiler")
def test_launcher_diagnostics_are_allowlisted_without_touching_clipboard(tmp_path: Path) -> None:
    compiler = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    check = tmp_path / "Check.cs"
    check.write_text(
        r'''
using System;
using PiZaya.WindowsLauncher;

internal static class Check
{
    public static void Main()
    {
        const string privateData = @"C:\Users\PRIVATE\my-studies\PRIVATE.pdf";
        Console.Write(LauncherDiagnostics.Build("0.1.0-beta.18", null, false, false, privateData));
        LaunchResult result = new LaunchResult {
            Success = true, Error = "PRIVATE", DataDirectory = privateData,
            Url = "http://127.0.0.1:8212/PRIVATE?api_key=PRIVATE"
        };
        Console.Write(LauncherDiagnostics.Build("0.1.0-beta.18", result, false, true, privateData));
        result.Url = "http://PRIVATE:8234/";
        Console.Write(LauncherDiagnostics.Build("0.1.0-beta.18\nPRIVATE", result, true, true, privateData));
        result.Success = false;
        Console.Write(LauncherDiagnostics.Build("PRIVATE", result, false, true, privateData));
    }
}
''',
        encoding="utf-8",
    )
    target = tmp_path / "Check.exe"
    subprocess.run(
        [
            str(compiler), "/nologo", "/codepage:65001", "/warn:4", "/warnaserror+", "/main:Check",
            "/reference:System.Windows.Forms.dll", "/reference:System.Drawing.dll",
            f"/out:{target}", str(SOURCE), str(check),
        ],
        check=True, cwd=tmp_path, timeout=45,
    )
    summary = subprocess.check_output([str(target)], cwd=tmp_path, text=True, timeout=15)
    assert "PRIVATE" not in summary and "8234" not in summary and "api_key" not in summary
    assert summary.count("Pi_zaya 0.1.0-beta.18") == 2
    assert summary.count("Pi_zaya unknown") == 2
    assert "Loopback port: 8212" in summary
    assert "Data directory: custom" in summary and "Data directory: default" in summary
    for status in ("starting", "started", "stopping", "failed"):
        assert f"Launcher: {status}" in summary
