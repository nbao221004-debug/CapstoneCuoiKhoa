# Runs D1 + R3 end to end on the 300 validation images (CPU, about 10-20 minutes).
#   powershell -ExecutionPolicy Bypass -File scripts\run_e1.ps1
# Never reads the test set. Safe to rerun: a stopped run continues. Log: reports\e1_log.txt

$ErrorActionPreference = 'Continue'
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = '.'
$env:PYTHONUNBUFFERED = '1'
$repo = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $repo
$log = Join-Path $repo 'reports\e1_log.txt'
Add-Content -LiteralPath $log -Value "`r`nStarted: $(Get-Date -Format s)" -Encoding UTF8

$main = Join-Path $repo '.venv\Scripts\python.exe'
$torch = Join-Path $repo '.venv-torch\Scripts\python.exe'

function Log([string]$text) {
    Write-Host $text
    if ($text -notmatch '\d+%\|') {
        Add-Content -LiteralPath $log -Value $text -Encoding UTF8
    }
}

function Run-Native([scriptblock]$step) {
    $global:LASTEXITCODE = 0
    & $step 2>&1 | ForEach-Object { Log "$_" }
    Log "exit code: $LASTEXITCODE"
}

Run-Native { & $main -m pytest -q }
Run-Native { & $torch -m src.infer.run_e1 --out data\predictions\E1.json }
Run-Native { & $main -m src.eval.evaluate e2e --gt data\processed\annotations\val.jsonl --pred data\predictions\E1.json --min-score 0.25 --out reports\finetune\E1.json }
Run-Native { & $main -m src.eval.baseline_table --dir reports\finetune --out reports\finetune_summary.md }
Log "Finished: $(Get-Date -Format s)"
