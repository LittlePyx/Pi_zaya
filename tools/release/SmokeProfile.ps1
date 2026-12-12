# Keep both the installer and its nested portable smoke in the temporary profile.
$dataOverrides = @(
    "KB_DB_DIR", "KB_CHAT_DB", "KB_LIBRARY_DB", "KB_USER_ISSUES_DB", "KB_USER_PREFS_PATH",
    "KB_PDF_DIR", "KB_MD_DIR", "KB_BACKUP_DIR", "KB_DIAGNOSTICS_DIR", "KB_RESTORE_AUDIT_PATH"
)

function Set-PiZayaSmokeVariable([string]$Name, $Value) {
    if ($null -eq $Value) {
        # PowerShell can bind $null to the empty string. Recent .NET versions
        # preserve that as an actual environment variable in child processes.
        [Environment]::SetEnvironmentVariable($Name, [NullString]::Value, "Process")
    }
    else {
        [Environment]::SetEnvironmentVariable($Name, $Value, "Process")
    }
}
