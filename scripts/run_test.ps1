# FINAL, ONE-TIME run on the locked VinText test set (500 images). Configuration is frozen:
# E1 = D1 (YOLO11n-obb fine-tuned) + R3 (VietOCR fine-tuned), score threshold 0.65.
#   powershell -ExecutionPolicy Bypass -File scripts\run_test.ps1
# Results: reports\test\ and reports\test_summary.md. Log: reports\test_log.txt
# Safe to rerun after a stop: finished steps are skipped. Do not change settings after seeing results.

$ErrorActionPreference = 'Continue'
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = '.'
$env:PYTHONUNBUFFERED = '1'
$repo = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $repo
$log = Join-Path $repo 'reports\test_log.txt'
New-Item -ItemType Directory -Force -Path 'reports\test', 'data\predictions' | Out-Null
Add-Content -LiteralPath $log -Value "`r`nStarted: $(Get-Date -Format s)" -Encoding UTF8

$main = Join-Path $repo '.venv\Scripts\python.exe'
$torch = Join-Path $repo '.venv-torch\Scripts\python.exe'
$paddle = Join-Path $repo '.venv-paddle\Scripts\python.exe'
$results = New-Object System.Collections.ArrayList
$threshold = '0.65'
$gtImages = 'data\processed\annotations\test.jsonl'
$gtCrops = 'data\processed\recognition\test_annotation.txt'
$images = 'data\processed\yolo_obb\images\test'

function Log([string]$text) {
    Write-Host $text
    if ($text -notmatch '\d+%\|') { Add-Content -LiteralPath $log -Value $text -Encoding UTF8 }
}

function Run-Step([string]$name, [string]$doneFile, [scriptblock]$step) {
    Log ''
    Log "=== $name === $(Get-Date -Format s)"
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
    if ($code -eq 0) { [void]$results.Add("$name : OK in $minutes min") }
    else { [void]$results.Add("$name : FAILED with exit code $code after $minutes min") }
}

Run-Step 'Tests' '' { & $main -m pytest -q }
Run-Step 'Prepare test split' $gtCrops {
    & $main -m src.data.prepare_vintext --only-test --report reports\data_prepare_test.json
}
Run-Step 'E1 end to end (D1 + R3)' 'reports\test\E1.json' {
    & $torch -m src.infer.run_e1 --images $images --out data\predictions\test_E1.json
    if ($LASTEXITCODE -eq 0) {
        & $main -m src.eval.evaluate detection --final --gt $gtImages --pred data\predictions\test_E1.json --min-score $threshold --out reports\test\D1.json
        & $main -m src.eval.evaluate e2e --final --gt $gtImages --pred data\predictions\test_E1.json --min-score $threshold --out reports\test\E1.json
    }
}
Run-Step 'R3 recognition on test crops' 'reports\test\R3.json' {
    & $torch -m src.infer.run_vietocr --model vgg_transformer --weights weights\R3.pth --split test --out data\predictions\test_R3.json
    if ($LASTEXITCODE -eq 0) {
        & $main -m src.eval.evaluate recognition --final --gt $gtCrops --pred data\predictions\test_R3.json --out reports\test\R3.json
    }
}
# Pre-trained models on the same test set, for the before/after table. Optional: may fail.
Run-Step 'D0 PP-OCRv5 pre-trained detection' 'reports\test\D0.json' {
    & $paddle -m src.infer.run_paddle det --images $images --out data\predictions\test_D0.json
    if ($LASTEXITCODE -eq 0) {
        & $main -m src.eval.evaluate detection --final --gt $gtImages --pred data\predictions\test_D0.json --out reports\test\D0.json
    }
}
Run-Step 'R1 VietOCR pre-trained recognition' 'reports\test\R1.json' {
    & $torch -m src.infer.run_vietocr --model vgg_transformer --split test --out data\predictions\test_R1.json
    if ($LASTEXITCODE -eq 0) {
        & $main -m src.eval.evaluate recognition --final --gt $gtCrops --pred data\predictions\test_R1.json --out reports\test\R1.json
    }
}
Run-Step 'Test table' '' {
    & $main -m src.eval.baseline_table --dir reports\test --out reports\test_summary.md --split test
}

Log ''
Log '=== Summary ==='
foreach ($line in $results) { Log $line }
Log "Finished: $(Get-Date -Format s)"
