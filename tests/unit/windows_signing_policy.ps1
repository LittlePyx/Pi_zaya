$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "..\..\tools\release\Authenticode.ps1")

# Use inert test objects without touching private keys or the certificate store.
function Expect-PolicyFailure([scriptblock]$Action, [string]$Message) {
    try { & $Action | Out-Null }
    catch {
        if ($_.Exception.Message -notlike "*$Message*") { throw }
        return
    }
    throw "Expected the signing policy to reject this case: $Message"
}
$thumb = "A" * 40
$other = "B" * 40
if (Test-PiZayaSigningEnabled $false $false) { throw "Enabled without credentials" }
if (-not (Test-PiZayaSigningEnabled $true $true -RequireSignature -ExpectedThumbprint $thumb)) { throw "Lost signed mode" }
Expect-PolicyFailure { Test-PiZayaSigningEnabled $true $false } "configured together"
Expect-PolicyFailure { Test-PiZayaSigningEnabled $false $true } "configured together"
Expect-PolicyFailure { Test-PiZayaSigningEnabled $false $false -RequireSignature } "required"
Expect-PolicyFailure { Test-PiZayaSigningEnabled $false $false -ExpectedThumbprint $thumb } "required"
Expect-PolicyFailure { Test-PiZayaSigningEnabled $true $true -ExpectedThumbprint "wrong" } "malformed"
$fake = [pscustomobject]@{
    Subject = "publisher"; Issuer = "issuer"; NotBefore = (Get-Date).AddDays(-1)
    NotAfter = (Get-Date).AddDays(1); HasPrivateKey = $false; Extensions = @()
}
Expect-PolicyFailure { Assert-PiZayaSigningIdentity $fake } "private key"
$fake.HasPrivateKey = $true
$fake.NotBefore = (Get-Date).AddHours(3)
Expect-PolicyFailure { Assert-PiZayaSigningIdentity $fake } "validity"
$fake.NotBefore = (Get-Date).AddDays(-1)
$fake.NotAfter = (Get-Date).AddHours(-1)
Expect-PolicyFailure { Assert-PiZayaSigningIdentity $fake } "validity"
$fake.NotAfter = (Get-Date).AddDays(1)
$fake.Subject = $fake.Issuer
Expect-PolicyFailure { Assert-PiZayaSigningIdentity $fake } "Self-issued"
$fake.Subject = "publisher"
Expect-PolicyFailure { Assert-PiZayaSigningIdentity $fake } "permit code signing"

$state = [pscustomobject]@{ Signed = $false; Status = "NotSigned"; Timestamped = $false; Thumbprint = "" }
$manifest = [pscustomobject]@{
    launcher_signed = $false; launcher_timestamped = $false
    launcher_signature_status = "NotSigned"; launcher_certificate_thumbprint = ""
}
Assert-PiZayaLauncherDeclaration $state $manifest
Expect-PolicyFailure { Assert-PiZayaLauncherDeclaration $state $manifest -RequireSignature } "required"
$state.Status = $manifest.launcher_signature_status = "HashMismatch"
Expect-PolicyFailure { Assert-PiZayaLauncherDeclaration $state $manifest } "Invalid launcher state"
$state.Status = $manifest.launcher_signature_status = "Valid"
$state.Signed = $manifest.launcher_signed = $true
$state.Thumbprint = $manifest.launcher_certificate_thumbprint = $thumb
Expect-PolicyFailure { Assert-PiZayaLauncherDeclaration $state $manifest } "timestamp"
$state.Timestamped = $manifest.launcher_timestamped = $true
Assert-PiZayaLauncherDeclaration $state $manifest -RequireSignature -ExpectedThumbprint $thumb
Expect-PolicyFailure { Assert-PiZayaLauncherDeclaration $state $manifest -ExpectedThumbprint $other } "identity"
$manifest.launcher_certificate_thumbprint = $other
Expect-PolicyFailure { Assert-PiZayaLauncherDeclaration $state $manifest } "differs"
