param(
    [Parameter(Mandatory = $true)]
    [string]$UnsignedIpa,
    [string]$SignedIpa = "C:\Users\refle\Music\PersonaVRC-signed.ipa"
)

$ErrorActionPreference = "Continue"
$plumesign = "C:\Users\refle\projects\impactor-udid\target\debug\plumesign.exe"

if (-not (Test-Path $UnsignedIpa)) {
    Write-Error "Unsigned IPA not found: $UnsignedIpa"
    exit 1
}

Write-Host "Signing $UnsignedIpa -> $SignedIpa ..."
& $plumesign sign --apple-id -p $UnsignedIpa -o $SignedIpa
if ($LASTEXITCODE -ne 0) {
    Write-Error "plumesign failed with exit code $LASTEXITCODE"
    exit $LASTEXITCODE
}

Write-Host "Stopping any running PersonaVRC process (in-place update, never uninstall)..."
pymobiledevice3 developer dvt pkill PersonaVRC --remotepairing 2>$null
Start-Sleep -Seconds 1

Write-Host "Installing signed IPA wirelessly via --remotepairing ..."
pymobiledevice3 apps install --remotepairing $SignedIpa
if ($LASTEXITCODE -ne 0) {
    Write-Error "pymobiledevice3 install failed with exit code $LASTEXITCODE"
    exit $LASTEXITCODE
}

Write-Host "PersonaVRC installed successfully!"
