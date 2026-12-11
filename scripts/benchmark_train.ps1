# Stage 3 speed test: measures D1 and R3 on this computer and writes an ETA. No real training.
#   powershell -ExecutionPolicy Bypass -File scripts\benchmark_train.ps1
# Installs Ultralytics into .venv-torch and downloads yolo11n-obb.pt into weights\.
# Log: reports\benchmark_log.txt

$ErrorActionPreference = 'Continue'
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = '.'
$repo = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $repo
$log = Join-Path $repo 'reports\benchmark_log.txt'
Add-Content -LiteralPath $log -Value "`r`nStarted: $(Get-Date -Format s)" -Encoding UTF8

$main = Join-Path $repo '.venv\Scripts\python.exe'
$uv = Join-Path $repo '.venv\Scripts\uv.exe'
$torch = Join-Path $repo '.venv-torch\Scripts\python.exe'
$results = New-Object System.Collections.ArrayList

function Log([string]$text) {
    Write-Host $text
    Add-Content -LiteralPath $log -Value $text -Encoding UTF8
}

function Run-Step([string]$name, [string]$doneFile, [scriptblock]$step) {
    Log ''
    Log "=== $name ==="
    if ($doneFile -and (Test-Path -LiteralPath $doneFile)) {
        Log 'already done, skipped'
        [void]$results.Add("$name : skipped, already done")
        return
    }
    $global:LASTEXITCODE = 0
    $started = Get-Date
    & $step 2>&1 | ForEach-Object { Log "$_" }
    $code = $LASTEXITCODE
    $minutes = [math]::Round(((Get-Date) - $started).TotalMinutes, 1)
    if ($code -eq 0) {
        [void]$results.Add("$name : OK in $minutes min")
    } else {
        [void]$results.Add("$name : FAILED with exit code $code after $minutes min")
    }
}

Run-Step 'Tests' '' {
    & $main -m pytest -q
}
Run-Step 'Install Ultralytics' '.venv-torch\ultralytics.txt' {
    & $uv pip install --python $torch 'ultralytics==8.3.100' 'numpy<2'
    if ($LASTEXITCODE -eq 0) { Set-Content -LiteralPath '.venv-torch\ultralytics.txt' -Value 'ok' }
}
Run-Step 'Speed test D1 YOLO11n-obb' 'reports\benchmark_yolo.json' {
    & $torch -m src.train.benchmark yolo --out reports\benchmark_yolo.json
}
Run-Step 'Speed test R3 VietOCR' 'reports\benchmark_vietocr.json' {
    & $torch -m src.train.benchmark vietocr --out reports\benchmark_vietocr.json
}

Log ''
Log '=== Summary ==='
foreach ($line in $results) { Log $line }
Log "Finished: $(Get-Date -Format s)"
