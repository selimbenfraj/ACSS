[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$pidPath = Join-Path ([System.IO.Path]::GetTempPath()) 'acss-demo-runtime\processes.json'
if (-not (Test-Path -LiteralPath $pidPath)) {
    Write-Host 'No ACSS demo process record exists; no process was stopped.'
    return
}

$record = Get-Content -Raw -LiteralPath $pidPath | ConvertFrom-Json
$targets = @()
if ($record.FrontendPid) {
    $targets += @{ Id = [int]$record.FrontendPid; Name = 'node.exe'; Marker = 'node_modules\vite\bin\vite.js' }
}
if ($record.BackendPid) {
    $targets += @{ Id = [int]$record.BackendPid; Name = 'python.exe'; Marker = 'backend.app.main:app' }
}
if ($record.MlflowPid) {
    $databaseMarker = ([string]$record.MlflowDatabase).Replace('\', '/')
    $targets += @{ Id = [int]$record.MlflowPid; Name = 'python.exe'; Marker = "mlflow server --backend-store-uri sqlite:///$databaseMarker" }
}
foreach ($target in $targets) {
    try {
        $process = Get-CimInstance Win32_Process -Filter "ProcessId = $($target.Id)" -ErrorAction Stop
    } catch {
        $process = $null
    }
    if (-not $process) {
        if (Get-Process -Id $target.Id -ErrorAction SilentlyContinue) {
            Write-Warning "Could not verify the command line for process $($target.Id); it was left running."
        } else {
            Write-Host "Demo process $($target.Id) has already exited."
        }
        continue
    }
    $commandLine = [string]$process.CommandLine
    if ($process.Name -ne $target.Name -or $commandLine -notlike "*$($target.Marker)*") {
        Write-Warning "Skipped process $($target.Id) because it no longer matches the recorded ACSS demo command."
        continue
    }
    Stop-Process -Id $target.Id
    Write-Host "Stopped recorded ACSS demo process $($target.Id)."
}
Write-Host 'Demo SQLite files and logs in %TEMP%\acss-demo-runtime were preserved.'
