[CmdletBinding()]
param([int]$Port = 0, [switch]$NoBrowser)

$ErrorActionPreference = 'Stop'
if ($Port -le 0) {
    $pidPath = Join-Path ([System.IO.Path]::GetTempPath()) 'acss-demo-runtime\processes.json'
    $record = if (Test-Path -LiteralPath $pidPath) { Get-Content -Raw -LiteralPath $pidPath | ConvertFrom-Json } else { $null }
    $Port = if ($record -and $record.FrontendPort) { [int]$record.FrontendPort } else { 4173 }
}
$url = "http://127.0.0.1:$Port/?resetDemo=1"
try {
    $null = Invoke-WebRequest -Uri "http://127.0.0.1:$Port" -TimeoutSec 2 -UseBasicParsing
} catch {
    throw "ACSS demo frontend is not responding on port $Port. Start it with .\scripts\start_demo.ps1 first. No data was changed."
}

Write-Host 'The demo reset is scoped to this browser profile and clears only the ACSS demo localStorage entry.' -ForegroundColor Cyan
Write-Host 'It does not modify application databases, model artifacts, MLflow, Docker volumes, or source files.'
if (-not $NoBrowser) { Start-Process $url }
Write-Host "Open this URL in the recording browser to restore the initial state: $url"
