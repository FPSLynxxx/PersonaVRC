param(
    [string]$CustomLibsDir = "$env:APPDATA\VRCFaceTracking\CustomLibs\PersonaVRC"
)

$ErrorActionPreference = "Stop"
$projDir = Join-Path (Split-Path $PSScriptRoot -Parent) "vrcft-module"
$csproj = Join-Path $projDir "PersonaVRC.VRCFT.csproj"

Write-Host "Building PersonaVRC.VRCFT (Release, net10.0)..."
dotnet build $csproj -c Release
if ($LASTEXITCODE -ne 0) {
    throw "dotnet build failed with exit code $LASTEXITCODE"
}

$binDir = Join-Path $projDir "bin\Release\net10.0"
$dllPath = Join-Path $binDir "PersonaVRC.VRCFT.dll"
$manifestPath = Join-Path $projDir "module.json"

New-Item -ItemType Directory -Force -Path $CustomLibsDir | Out-Null
Copy-Item -Force $dllPath (Join-Path $CustomLibsDir "PersonaVRC.VRCFT.dll")
Copy-Item -Force $manifestPath (Join-Path $CustomLibsDir "module.json")

$cfgPath = Join-Path $CustomLibsDir "PersonaVRCConfig.json"
if (-not (Test-Path $cfgPath)) {
    @'
{
  "ListenPort": 9095,
  "HoldMs": 50,
  "DecayMs": 150,
  "InvertEyeX": false,
  "InvertEyeY": false,
  "StatsLogIntervalSeconds": 10
}
'@ | Set-Content -Path $cfgPath -Encoding UTF8
}

Write-Host "Installed PersonaVRC VRCFT v2 module to: $CustomLibsDir"
Get-ChildItem $CustomLibsDir | Select-Object Name, Length
