# Runs the OCR API on this computer: http://localhost:7860
#   powershell -ExecutionPolicy Bypass -File scripts\run_api.ps1
# Stop with Ctrl+C. Log: reports\api_log.txt

$ErrorActionPreference = 'Continue'
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = '.'
$env:PYTHONUNBUFFERED = '1'
$repo = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $repo
$log = Join-Path $repo 'reports\api_log.txt'
Add-Content -LiteralPath $log -Value "`r`nStarted: $(Get-Date -Format s)" -Encoding UTF8

$main = Join-Path $repo '.venv\Scripts\python.exe'
$uv = Join-Path $repo '.venv\Scripts\uv.exe'
$torch = Join-Path $repo '.venv-torch\Scripts\python.exe'

function Log([string]$text) {
    Write-Host $text
    Add-Content -LiteralPath $log -Value $text -Encoding UTF8
}

function Run-Native([string]$title, [scriptblock]$step) {
    Log ''
    Log "=== $title ==="
    $global:LASTEXITCODE = 0
    & $step 2>&1 | ForEach-Object { Log "$_" }
    Log "exit code: $LASTEXITCODE"
    return ($LASTEXITCODE -eq 0)
}

if (-not (Test-Path -LiteralPath '.venv-torch\api.txt')) {
    $ok = Run-Native 'Install API packages' {
        & $uv pip install --python $torch -r requirements-api.txt 'numpy<2'
    }
    if ($ok) { Set-Content -LiteralPath '.venv-torch\api.txt' -Value 'ok' }
}
[void](Run-Native 'Tests' { & $main -m pytest -q })
$ok = Run-Native 'API tests' { & $torch -m pytest -q -p no:cacheprovider tests\test_api.py tests\test_ocr_service.py tests\test_pipeline.py }
if (-not $ok) {
    Log 'STOP: API tests failed, server not started'
    exit 1
}

Log ''
Log '=== Server: open http://localhost:7860 (Ctrl+C to stop) ==='
Start-Job -ScriptBlock { Start-Sleep -Seconds 25; Start-Process 'http://localhost:7860' } | Out-Null
& $torch -m uvicorn service.app:app --host 127.0.0.1 --port 7860 2>&1 | ForEach-Object { Log "$_" }
Log "Finished: $(Get-Date -Format s)"
