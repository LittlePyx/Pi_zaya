[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$InstallerPath,
    [switch]$AllowDirty,
    [switch]$RequireSignature,
    [string]$ExpectedThumbprint = "",
    [switch]$KeepData
)

$ErrorActionPreference = "Stop"
$repoRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\.."))
. (Join-Path $PSScriptRoot "Authenticode.ps1")

$installer = [IO.Path]::GetFullPath($InstallerPath)
if (-not (Test-Path -LiteralPath $installer -PathType Leaf)) {
    throw "Windows installer was not found: $installer"
}
$checksumPath = "$installer.sha256"
$manifestPath = Join-Path (Split-Path -Parent $installer) "$([IO.Path]::GetFileNameWithoutExtension($installer)).manifest.json"
foreach ($required in @($checksumPath, $manifestPath)) {
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
        throw "Installer acceptance file was not found: $required"
    }
}

$expectedHash = (((Get-Content -LiteralPath $checksumPath -Raw).Trim() -split '\s+')[0]).ToLowerInvariant()
if ($expectedHash -notmatch '^[0-9a-f]{64}$') {
    throw "Installer checksum is malformed."
}
$actualHash = (Get-FileHash -LiteralPath $installer -Algorithm SHA256).Hash.ToLowerInvariant()
if ($actualHash -ne $expectedHash) {
    throw "Installer checksum mismatch."
}
$manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
if ($manifest.package_type -ne "windows_installer" -or $manifest.license -ne "MIT") {
    throw "Installer manifest does not declare the expected Windows/MIT release contract."
}
if ([bool]$manifest.source_dirty -and -not $AllowDirty) {
    throw "Installer was built from a dirty source tree. Use -AllowDirty only for local acceptance."
}
if (-not [bool]$manifest.uninstall_preserves_user_data -or $manifest.install_scope -ne "current_user") {
    throw "Installer manifest does not promise current-user install and preserved user data."
}
$signature = Get-PiZayaAuthenticodeState -Path $installer
if ([bool]$manifest.signed -ne [bool]$signature.Signed -or [string]$manifest.signature_status -ne [string]$signature.Status) {
    throw "Installer Authenticode state does not match its manifest."
}
if ($manifest.signed -isnot [bool] -or $manifest.timestamped -isnot [bool] -or $manifest.signed_uninstaller -isnot [bool] -or
    $manifest.timestamped -ne $signature.Timestamped -or $manifest.signed_uninstaller -ne $signature.Signed -or
    [string]$manifest.certificate_thumbprint -ne $signature.Thumbprint -or
    ($ExpectedThumbprint -and $ExpectedThumbprint -ne $signature.Thumbprint)) {
    throw "Installer signature, uninstaller mode, or expected publisher differs from its declaration."
}
if ($RequireSignature -and (-not $signature.Signed -or -not $signature.Timestamped)) {
    throw "Installer acceptance requires a valid timestamped Authenticode signature."
}
if ($signature.Signed -and ([string]$manifest.certificate_thumbprint -ne [string]$signature.Thumbprint -or -not $signature.Timestamped)) {
    throw "Installer signature identity or timestamp does not match its manifest."
}

$appId = "{BDA27978-68AE-4C98-8E35-C85D11872562}_is1"
$uninstallKey = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\$appId"
if (Test-Path -LiteralPath $uninstallKey) {
    throw "A real Pi_zaya installation already exists for this Windows user. Refusing to overwrite it during smoke acceptance."
}

$tempRoot = [IO.Path]::GetFullPath([IO.Path]::GetTempPath()).TrimEnd([IO.Path]::DirectorySeparatorChar) + [IO.Path]::DirectorySeparatorChar
$smokeRoot = Join-Path ([IO.Path]::GetTempPath()) ("pi-zaya-installer-smoke-" + [guid]::NewGuid().ToString("N"))
$installRoot = Join-Path $smokeRoot "Programs\Pi_zaya"
$dataRoot = Join-Path $smokeRoot "UserData\Pi_zaya"
$sentinel = Join-Path $dataRoot "preserve-after-uninstall.txt"
$installed = $false
$dataOverrides = @(
    "KB_DB_DIR", "KB_CHAT_DB", "KB_LIBRARY_DB", "KB_USER_ISSUES_DB", "KB_USER_PREFS_PATH",
    "KB_PDF_DIR", "KB_MD_DIR", "KB_BACKUP_DIR", "KB_DIAGNOSTICS_DIR", "KB_RESTORE_AUDIT_PATH"
)
$installerEnvironment = @{}
foreach ($name in ($dataOverrides + @("KB_APP_DATA_DIR"))) {
    $installerEnvironment[$name] = [Environment]::GetEnvironmentVariable($name, "Process")
}

function Assert-SmokePath([string]$Path, [string]$Label) {
    $resolved = [IO.Path]::GetFullPath($Path)
    if (-not $resolved.StartsWith($tempRoot, [StringComparison]::OrdinalIgnoreCase)) {
        throw "$Label escaped the system temp directory: $resolved"
    }
}

function Invoke-SetupInstall([switch]$ExpectSnapshotFailure) {
    New-Item -ItemType Directory -Force -Path $installRoot | Out-Null
    $arguments = @(
        "/VERYSILENT",
        "/SUPPRESSMSGBOXES",
        "/NORESTART",
        "/SP-",
        "/NOICONS",
        "/CURRENTUSER",
        ('/DIR="' + $installRoot + '"')
    )
    $process = Start-Process -FilePath $installer -ArgumentList $arguments -PassThru -Wait -WindowStyle Hidden
    if ($ExpectSnapshotFailure) {
        if ($process.ExitCode -ne 7) { throw "An invalid metadata database must abort setup before file copy." }
        return
    }
    if ($process.ExitCode -ne 0) {
        throw "Silent installer exited with code $($process.ExitCode)."
    }
}

try {
    Assert-SmokePath $smokeRoot "Installer smoke root"
    foreach ($name in $dataOverrides) {
        [Environment]::SetEnvironmentVariable($name, $null, "Process")
    }
    $env:KB_APP_DATA_DIR = $dataRoot
    New-Item -ItemType Directory -Force -Path $dataRoot | Out-Null
    "Pi_zaya installer acceptance data - do not remove" | Set-Content -LiteralPath $sentinel -Encoding UTF8

    Invoke-SetupInstall
    $installed = $true
    foreach ($required in @("Pi_zaya.exe", "README.md", "README.zh-CN.md", "README-中文.md", "LICENSE", "runtime\python\python.exe", "web\dist\index.html", "unins000.exe")) {
        if (-not (Test-Path -LiteralPath (Join-Path $installRoot $required) -PathType Leaf)) {
            throw "Installed application is missing $required"
        }
    }
    $installedLauncherSignature = Get-PiZayaAuthenticodeState -Path (Join-Path $installRoot "Pi_zaya.exe")
    Assert-PiZayaLauncherDeclaration -State $installedLauncherSignature -Manifest $manifest -RequireSignature:$RequireSignature -ExpectedThumbprint $signature.Thumbprint
    if ($installedLauncherSignature.Signed -ne $signature.Signed) {
        throw "Launcher and installer signing modes must agree."
    }
    $installedUninstallerSignature = Get-PiZayaAuthenticodeState -Path (Join-Path $installRoot "unins000.exe")
    if ([bool]$manifest.signed_uninstaller) {
        if (-not $installedUninstallerSignature.Signed -or $installedUninstallerSignature.Thumbprint -ne [string]$manifest.certificate_thumbprint -or -not $installedUninstallerSignature.Timestamped) {
            throw "Installed uninstaller is not signed and timestamped with the installer certificate."
        }
    }
    elseif ($installedUninstallerSignature.Signed) {
        throw "Unsigned installer manifest unexpectedly installed a signed uninstaller."
    }

    & (Join-Path $repoRoot "tools\release\smoke_windows_portable.ps1") -BundleRoot $installRoot -DataDir $dataRoot -CleanProfile -KeepData -AllowDirty:$AllowDirty -RequireSignature:$RequireSignature -ExpectedThumbprint $signature.Thumbprint
    if (-not (Test-Path -LiteralPath $sentinel -PathType Leaf)) {
        throw "Runtime acceptance unexpectedly removed the user-data sentinel."
    }

    $python = Join-Path $installRoot "runtime\python\python.exe"
    $snapshotTool = Join-Path $installRoot "upgrade_snapshot.py"
    $seed = "import sqlite3,sys; db=sqlite3.connect(sys.argv[1]); db.execute('CREATE TABLE smoke_upgrade (id INTEGER)'); db.execute('INSERT INTO smoke_upgrade VALUES (717)'); db.commit(); db.close()"
    & $python -I -B -c $seed (Join-Path $dataRoot "chat.sqlite3")
    if ($LASTEXITCODE -ne 0) { throw "Failed to seed the isolated pre-upgrade metadata." }
    $before = @(Get-ChildItem -LiteralPath (Join-Path $dataRoot "backups") -Filter "pre-upgrade-*" -Directory -ErrorAction SilentlyContinue)
    if ($before.Count -ne 0) { throw "Clean install created a spurious rollback point." }

    # Exercise a rejected update in the same temporary profile. A successful
    # reinstall would overwrite this test-only replacement of an installed file.
    $readme = Join-Path $installRoot "README.md"
    $broken = Join-Path $smokeRoot "blocked.sqlite3"
    "blocked-upgrade-probe" | Set-Content -LiteralPath $readme -Encoding ASCII
    "corrupt-test-data" | Set-Content -LiteralPath $broken -Encoding ASCII
    try {
        $env:KB_USER_ISSUES_DB = $broken
        Invoke-SetupInstall -ExpectSnapshotFailure
    }
    finally {
        [Environment]::SetEnvironmentVariable("KB_USER_ISSUES_DB", $null, "Process")
    }
    if ((Get-Content -LiteralPath $readme -Raw).Trim() -ne "blocked-upgrade-probe") {
        throw "Rejected upgrade changed previously installed files."
    }

    # Reinstalling the same artifact exercises the stable AppId and in-place
    # upgrade path without weakening the active-process protection.
    Invoke-SetupInstall
    if (-not (Test-Path -LiteralPath $sentinel -PathType Leaf)) {
        throw "In-place installer upgrade removed user data."
    }

    if ((Get-Content -LiteralPath $readme -Raw).Trim() -eq "blocked-upgrade-probe") {
        throw "Accepted upgrade did not refresh program files."
    }
    foreach ($program in @("Pi_zaya.exe", "unins000.exe")) {
        $upgraded = Get-PiZayaAuthenticodeState -Path (Join-Path $installRoot $program)
        if ($upgraded.Status -ne $signature.Status -or $upgraded.Thumbprint -ne $signature.Thumbprint -or $upgraded.Timestamped -ne $signature.Timestamped) {
            throw "Signing state changed during upgrade."
        }
    }
    $points = @(Get-ChildItem -LiteralPath (Join-Path $dataRoot "backups") -Filter "pre-upgrade-*" -Directory)
    if ($points.Count -ne 1 -or $manifest.pre_upgrade_snapshot -ne "pi_zaya-pre-upgrade-v1") {
        throw "Expected one verified pre-upgrade metadata snapshot."
    }
    $recovered = Join-Path $smokeRoot "RestoredMetadata"
    & $python -I -B $snapshotTool --verify $points[0].FullName --recover-to $recovered
    if ($LASTEXITCODE -ne 0) { throw "Could not validate and stage the pre-upgrade snapshot." }
    $check = "from pathlib import Path; import sqlite3,sys; db=sqlite3.connect(Path(sys.argv[1]).as_uri()+'?mode=ro',uri=True); sys.exit(0 if db.execute('SELECT id FROM smoke_upgrade').fetchall()==[(717,)] else 1)"
    foreach ($folder in @($dataRoot, $recovered)) {
        & $python -I -B -c $check (Join-Path $folder "chat.sqlite3")
        if ($LASTEXITCODE -ne 0) { throw "The upgrade or restored copy lost its seeded SQLite record." }
    }

    $uninstaller = Join-Path $installRoot "unins000.exe"
    $uninstallProcess = Start-Process -FilePath $uninstaller -ArgumentList @("/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART") -PassThru -Wait -WindowStyle Hidden
    if ($uninstallProcess.ExitCode -ne 0) {
        throw "Silent uninstaller exited with code $($uninstallProcess.ExitCode)."
    }
    $installed = $false
    $deadline = [DateTimeOffset]::UtcNow.AddSeconds(15)
    while ((Test-Path -LiteralPath (Join-Path $installRoot "Pi_zaya.exe")) -and [DateTimeOffset]::UtcNow -lt $deadline) {
        Start-Sleep -Milliseconds 200
    }
    if (Test-Path -LiteralPath (Join-Path $installRoot "Pi_zaya.exe")) {
        throw "Uninstaller did not remove the installed program."
    }
    if (-not (Test-Path -LiteralPath $sentinel -PathType Leaf)) {
        throw "Uninstaller removed Pi_zaya user data."
    }
    if (-not (Test-Path -LiteralPath (Join-Path $points[0].FullName "manifest.json") -PathType Leaf)) {
        throw "Uninstaller removed the metadata rollback point."
    }
    if (Test-Path -LiteralPath $uninstallKey) {
        throw "Uninstaller left its current-user registration behind."
    }
    Write-Host "Installer clean-profile, in-place upgrade, and data-preserving uninstall smoke passed for Pi_zaya $($manifest.version)."
}
finally {
    if ($installed) {
        $uninstaller = Join-Path $installRoot "unins000.exe"
        if (Test-Path -LiteralPath $uninstaller -PathType Leaf) {
            Start-Process -FilePath $uninstaller -ArgumentList @("/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART") -Wait -WindowStyle Hidden -ErrorAction SilentlyContinue | Out-Null
        }
    }
    foreach ($name in $installerEnvironment.Keys) {
        [Environment]::SetEnvironmentVariable($name, $installerEnvironment[$name], "Process")
    }
    if (-not $KeepData -and (Test-Path -LiteralPath $smokeRoot)) {
        Assert-SmokePath $smokeRoot "Installer smoke cleanup root"
        Remove-Item -LiteralPath $smokeRoot -Recurse -Force
    }
}
