# Stage 3: fine-tune R3 (VietOCR) then D1 (YOLO11n-obb) on CPU, then score both on validation.
#   powershell -ExecutionPolicy Bypass -File scripts\run_finetune.ps1
# Running this script is the go-ahead for long training. Expect about 12 hours.
# Stop any time with Ctrl+C or by closing the window, then run it again to continue.
# Never reads the test set. Log: reports\finetune_log.txt

$ErrorActionPreference = 'Continue'
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = '.'
$env:PYTHONUNBUFFERED = '1'
$repo = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $repo
$log = Join-Path $repo 'reports\finetune_log.txt'
New-Item -ItemType Directory -Force -Path 'reports\finetune', 'data\predictions', 'weights' | Out-Null
Add-Content -LiteralPath $log -Value "`r`nStarted: $(Get-Date -Format s)" -Encoding UTF8

# Ask Windows to stay awake while this process runs. No setting is changed.
Add-Type -Name Power -Namespace Win32 -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[Win32.Power]::SetThreadExecutionState([uint32]2147483649) | Out-Null

$main = Join-Path $repo '.venv\Scripts\python.exe'
$torch = Join-Path $repo '.venv-torch\Scripts\python.exe'
$results = New-Object System.Collections.ArrayList

function Log([string]$text) {
    Write-Host $text
    if ($text -notmatch '\d+%\|') {
        Add-Content -LiteralPath $log -Value $text -Encoding UTF8
    }
}

function Run-Step([string]$name, [string]$doneFile, [scriptblock]$step) {
    Log ''
    Log "=== $name === $(Get-Date -Format s)"
    if ($doneFile -and (Test-Path -LiteralPath $doneFile)) {
        Log 'already done, skipped'
        [void]$results.Add("$name : skipped, already done")
        return $true
    }
    $global:LASTEXITCODE = 0
    $started = Get-Date
    & $step 2>&1 | ForEach-Object { Log "$_" }
    $code = $LASTEXITCODE
    $minutes = [math]::Round(((Get-Date) - $started).TotalMinutes, 1)
    if ($code -eq 0) {
        [void]$results.Add("$name : OK in $minutes min")
        return $true
    }
    [void]$results.Add("$name : FAILED with exit code $code after $minutes min")
    return $false
}

$gtImages = 'data\processed\annotations\val.jsonl'
$gtCrops = 'data\processed\recognition\val_annotation.txt'

[void](Run-Step 'Tests' '' {
    & $main -m pytest -q
})
$safe = Run-Step 'Separate processed images from data\raw' '' {
    & $main -m src.data.break_links
}
if ($safe) {
    $done = Run-Step 'Train R3 VietOCR' 'weights\R3.done' {
        & $torch -m src.train.train_vietocr
        if ($LASTEXITCODE -eq 0) { Set-Content -LiteralPath 'weights\R3.done' -Value 'ok' }
    }
    if ($done) {
        [void](Run-Step 'Score R3 on validation' 'reports\finetune\R3.json' {
            & $torch -m src.infer.run_vietocr --model vgg_transformer --weights weights\R3.pth --out data\predictions\R3.json
            if ($LASTEXITCODE -eq 0) {
                & $main -m src.eval.evaluate recognition --gt $gtCrops --pred data\predictions\R3.json --out reports\finetune\R3.json
            }
        })
    }
    $done = Run-Step 'Train D1 YOLO11n-obb' 'weights\D1.pt' {
        & $torch -m src.train.train_yolo
    }
    if ($done) {
        [void](Run-Step 'Score D1 on validation' 'reports\finetune\D1.json' {
            & $torch -m src.infer.run_yolo --weights weights\D1.pt --out data\predictions\D1.json
            if ($LASTEXITCODE -eq 0) {
                & $main -m src.eval.evaluate detection --gt $gtImages --pred data\predictions\D1.json --min-score 0.25 --out reports\finetune\D1.json
            }
        })
    }
    [void](Run-Step 'Fine-tune table' '' {
        & $main -m src.eval.baseline_table --dir reports\finetune --out reports\finetune_summary.md
    })
}

Log ''
Log '=== Summary ==='
foreach ($line in $results) { Log $line }
Log "Finished: $(Get-Date -Format s)"
