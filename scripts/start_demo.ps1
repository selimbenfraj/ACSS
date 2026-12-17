[CmdletBinding()]
param(
    [int]$FrontendPort = 4173,
    [int]$BackendPort = 8010,
    [int]$MlflowPort = 5000,
    [switch]$NoBrowser
)

$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$frontendRoot = Join-Path $repoRoot 'frontend'
$viteEntry = Join-Path $frontendRoot 'node_modules\vite\bin\vite.js'
$python = Join-Path $repoRoot '.venv\Scripts\python.exe'
$node = (Get-Command node -ErrorAction SilentlyContinue).Source
$tempRoot = Join-Path ([System.IO.Path]::GetTempPath()) 'acss-demo-runtime'
$showcaseRoot = Join-Path (Split-Path $repoRoot -Parent) 'ACSS-local-experiments\acss-showcase-mlflow'
$showcaseArtifactRoot = Join-Path $showcaseRoot 'artifacts'
$showcaseDatabase = Join-Path $showcaseRoot 'mlflow.db'
$mlflowUri = "http://127.0.0.1:$MlflowPort"
$backendStoreUri = 'sqlite:///' + ($showcaseDatabase -replace '\\', '/')
$artifactRootUri = ([System.Uri]::new($showcaseArtifactRoot)).AbsoluteUri
$logRoot = Join-Path $tempRoot 'logs'
$pidPath = Join-Path $tempRoot 'processes.json'
New-Item -ItemType Directory -Force -Path $logRoot | Out-Null

if (-not (Test-Path -LiteralPath $viteEntry)) {
    throw "Frontend dependencies are not installed. Run npm ci in '$frontendRoot' first."
}
if (-not $node) { throw 'Node.js is required. Install the project-compatible Node.js runtime and retry.' }
if (-not (Test-Path -LiteralPath $python)) {
    throw "The repository virtual environment was not found at '$python'. Create it and install the project requirements first."
}

foreach ($port in @($FrontendPort, $BackendPort)) {
    $listener = Get-NetTCPConnection -State Listen -LocalPort $port -ErrorAction SilentlyContinue
    if ($listener) { throw "Port $port is already in use. No existing process was stopped. Choose another port or close the intended ACSS demo process yourself." }
}
if ($MlflowPort -in @($FrontendPort, $BackendPort)) { throw 'MLflow, frontend, and backend ports must be different.' }
$mlflowListener = Get-NetTCPConnection -State Listen -LocalPort $MlflowPort -ErrorAction SilentlyContinue
$mlflowPid = $null
$reuseMlflow = $false
if ($mlflowListener) {
    $previousRecord = if (Test-Path -LiteralPath $pidPath) { Get-Content -Raw -LiteralPath $pidPath | ConvertFrom-Json } else { $null }
    if (
        $previousRecord -and
        $previousRecord.MlflowPid -and
        [int]$previousRecord.MlflowPort -eq $MlflowPort -and
        [string]$previousRecord.MlflowDatabase -eq $showcaseDatabase
    ) {
        try {
            $null = Invoke-WebRequest -Uri "$mlflowUri/health" -TimeoutSec 2 -UseBasicParsing
            $mlflowPid = [int]$previousRecord.MlflowPid
            $reuseMlflow = $true
        } catch { }
    }
    if (-not $reuseMlflow) {
        throw "Port $MlflowPort is already in use by a service not recorded for this ACSS showcase. No existing process was stopped or reused. Choose another MLflow port after identifying the listener."
    }
}

# The API is started in development mode with fresh, isolated SQLite files.
# The scripted frontend never calls it; this process is provided for health/API
# inspection and cannot select an MLflow or production model.
$demoVariables = @(
    'ACSS_ENVIRONMENT', 'ACSS_CLASSIFIER_MODE', 'ACSS_MONITORING_DB',
    'ACSS_TICKETS_SQLITE_PATH', 'ACSS_TICKETS_DEV_ACCESS', 'ACSS_DEMO_MODE',
    'ACSS_CORS_ALLOWED_ORIGINS', 'VITE_ACSS_DEMO_MODE', 'ACSS_SHOWCASE_MLFLOW_URI',
    'VITE_API_BASE_URL', 'MLFLOW_DISABLE_AGENT_HINT', 'PYTHONIOENCODING'
)
$originalEnvironment = @{}
foreach ($name in $demoVariables) { $originalEnvironment[$name] = [Environment]::GetEnvironmentVariable($name, 'Process') }
$env:ACSS_ENVIRONMENT = 'development'
$env:ACSS_CLASSIFIER_MODE = 'development'
$env:ACSS_MONITORING_DB = Join-Path $tempRoot 'monitoring-demo.sqlite3'
$env:ACSS_TICKETS_SQLITE_PATH = Join-Path $tempRoot 'tickets-demo.sqlite3'
$env:ACSS_TICKETS_DEV_ACCESS = 'true'
$env:ACSS_DEMO_MODE = 'true'
$env:ACSS_CORS_ALLOWED_ORIGINS = "http://127.0.0.1:$FrontendPort,http://localhost:$FrontendPort"
$env:VITE_ACSS_DEMO_MODE = 'true'
$env:ACSS_SHOWCASE_MLFLOW_URI = $mlflowUri
$env:VITE_API_BASE_URL = "http://127.0.0.1:$BackendPort"
$env:MLFLOW_DISABLE_AGENT_HINT = '1'
$env:PYTHONIOENCODING = 'utf-8'

$mlflowLog = Join-Path $logRoot 'mlflow.log'
$backendLog = Join-Path $logRoot 'backend.log'
$frontendLog = Join-Path $logRoot 'frontend.log'
$null = New-Item -ItemType Directory -Force -Path $showcaseArtifactRoot
if (-not $reuseMlflow) {
    $mlflow = Start-Process -FilePath $python -ArgumentList @(
        '-m', 'mlflow', 'server', '--backend-store-uri', $backendStoreUri,
        '--default-artifact-root', $artifactRootUri, '--host', '127.0.0.1', '--port', "$MlflowPort"
    ) -WorkingDirectory $repoRoot -WindowStyle Hidden -RedirectStandardOutput $mlflowLog -RedirectStandardError (Join-Path $logRoot 'mlflow-error.log') -PassThru
    $mlflowPid = $mlflow.Id
    [PSCustomObject]@{ MlflowPid = $mlflowPid; MlflowPort = $MlflowPort; MlflowDatabase = $showcaseDatabase } |
        ConvertTo-Json | Set-Content -LiteralPath $pidPath -Encoding UTF8
}
$mlflowReady = $reuseMlflow
for ($attempt = 0; -not $mlflowReady -and $attempt -lt 60; $attempt++) {
    try { $null = Invoke-WebRequest -Uri "$mlflowUri/health" -TimeoutSec 1 -UseBasicParsing; $mlflowReady = $true; break } catch { }
    if ($mlflow -and $mlflow.HasExited) { break }
    Start-Sleep -Milliseconds 500
}
if (-not $mlflowReady) { throw "Local MLflow did not become healthy. Its process was left running for inspection. Logs: $logRoot" }
& $python (Join-Path $repoRoot 'scripts\import_mlflow_showcase.py') --tracking-uri $mlflowUri
if ($LASTEXITCODE -ne 0) { throw "Historical evidence import failed with exit code $LASTEXITCODE. MLflow and all written evidence were preserved. Logs: $logRoot" }

$backend = Start-Process -FilePath $python -ArgumentList @(
    '-m', 'uvicorn', 'backend.app.main:app', '--host', '127.0.0.1', '--port', "$BackendPort"
) -WorkingDirectory $repoRoot -WindowStyle Hidden -RedirectStandardOutput $backendLog -RedirectStandardError (Join-Path $logRoot 'backend-error.log') -PassThru
$frontend = Start-Process -FilePath $node -ArgumentList @(
    $viteEntry, '--host', '127.0.0.1', '--port', "$FrontendPort", '--strictPort'
) -WorkingDirectory $frontendRoot -WindowStyle Hidden -RedirectStandardOutput $frontendLog -RedirectStandardError (Join-Path $logRoot 'frontend-error.log') -PassThru
foreach ($name in $demoVariables) { [Environment]::SetEnvironmentVariable($name, $originalEnvironment[$name], 'Process') }
[PSCustomObject]@{ FrontendPid = $frontend.Id; BackendPid = $backend.Id; MlflowPid = $mlflowPid; FrontendPort = $FrontendPort; BackendPort = $BackendPort; MlflowPort = $MlflowPort; MlflowDatabase = $showcaseDatabase } |
    ConvertTo-Json | Set-Content -LiteralPath $pidPath -Encoding UTF8

$frontendUrl = "http://127.0.0.1:$FrontendPort"
$backendUrl = "http://127.0.0.1:$BackendPort"
$frontendReady = $false
$backendReady = $false
for ($attempt = 0; $attempt -lt 40; $attempt++) {
    if (-not $frontendReady) {
        try { $null = Invoke-WebRequest -Uri $frontendUrl -TimeoutSec 1 -UseBasicParsing; $frontendReady = $true } catch { }
    }
    if (-not $backendReady) {
        try { $health = Invoke-RestMethod -Uri "$backendUrl/health/live" -TimeoutSec 1; $backendReady = $health.status -eq 'live' } catch { }
    }
    if ($frontendReady -and $backendReady) { break }
    if (($backend.HasExited -or $frontend.HasExited)) { break }
    Start-Sleep -Milliseconds 500
}

if (-not $frontendReady -or -not $backendReady) {
    $state = "Frontend ready: $frontendReady; API live: $backendReady. Processes were not terminated. Logs: $logRoot"
    throw "ACSS demo startup did not pass its readiness checks. $state"
}

Write-Host 'ACSS Intelligence Sandbox Workspace is ready.' -ForegroundColor Green
Write-Host "Workspace URL:  $frontendUrl"
Write-Host "MLflow UI:      $mlflowUri"
Write-Host "API liveness:   $backendUrl/health/live"
Write-Host "API readiness:  $backendUrl/ready (development-only classifier; not a validated model)"
Write-Host "Role switcher:  top-right corner; Employee, Customer, Support Agent, Administrator"
Write-Host "Reset command:  .\scripts\reset_demo.ps1"
Write-Host "Runtime data:   $tempRoot (demo-only SQLite files)"
Write-Host "MLflow data:    $showcaseRoot (persistent local showcase store)"
Write-Host "Logs:           $logRoot"
Write-Host "Processes:      $($frontend.Id) (frontend), $($backend.Id) (development API), $mlflowPid (MLflow)"
if (-not $NoBrowser) { Start-Process $frontendUrl }
