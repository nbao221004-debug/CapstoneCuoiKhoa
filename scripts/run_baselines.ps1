# Stage 2: build both model environments, run D0, R2, R0, R1 on validation (CPU), score them.
#   powershell -ExecutionPolicy Bypass -File scripts\run_baselines.ps1
# Safe to rerun: finished steps are skipped and stopped model runs resume.
# One step failing does not stop the others. Log: reports\baseline_log.txt
# Downloads Python 3.11 through uv and the model weights. No inference touches the test set.

$ErrorActionPreference = 'Continue'
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = '.'
$env:PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK = 'True'
$repo = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $repo
$log = Join-Path $repo 'reports\baseline_log.txt'
New-Item -ItemType Directory -Force -Path 'reports\baseline', 'data\predictions' | Out-Null
Add-Content -LiteralPath $log -Value "`r`nStarted: $(Get-Date -Format s)" -Encoding UTF8

$main = Join-Path $repo '.venv\Scripts\python.exe'
$uv = Join-Path $repo '.venv\Scripts\uv.exe'
$paddle = Join-Path $repo '.venv-paddle\Scripts\python.exe'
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
    & $main -m pip install -r requirements-dev.txt uv
    & $main -m pytest -q
}

Run-Step 'Create Paddle environment' '.venv-paddle\Scripts\python.exe' {
    & $uv venv .venv-paddle --python 3.11
}
Run-Step 'Install Paddle packages' '.venv-paddle\installed.txt' {
    & $uv pip install --python $paddle 'paddlepaddle==3.2.0' 'paddleocr==3.5.0'
    if ($LASTEXITCODE -eq 0) { Set-Content -LiteralPath '.venv-paddle\installed.txt' -Value 'ok' }
}
Run-Step 'Create Torch environment' '.venv-torch\Scripts\python.exe' {
    & $uv venv .venv-torch --python 3.11
}
Run-Step 'Install Torch packages' '.venv-torch\installed.txt' {
    & $uv pip install --python $torch 'torch==2.5.1' 'torchvision==0.20.1' 'numpy<2' --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
    if ($LASTEXITCODE -eq 0) {
        & $uv pip install --python $torch 'vietocr==0.3.13' 'numpy<2'
        if ($LASTEXITCODE -ne 0) {
            Log 'Full vietocr install failed, trying without its strict version pins'
            & $uv pip install --python $torch --no-deps 'vietocr==0.3.13'
            & $uv pip install --python $torch einops gdown pyyaml requests tqdm pillow
        }
    }
    if ($LASTEXITCODE -eq 0) { Set-Content -LiteralPath '.venv-torch\installed.txt' -Value 'ok' }
}

# gdown 4.4.0, a VietOCR dependency, imports pkg_resources: uv venvs have no setuptools,
# and setuptools 81+ no longer ships that module.
Run-Step 'Repair Torch environment' '.venv-torch\repaired.txt' {
    & $uv pip install --python $torch 'setuptools<81'
    if ($LASTEXITCODE -eq 0) { & $torch -c "import vietocr.tool.predictor; print('vietocr import ok')" }
    if ($LASTEXITCODE -eq 0) { Set-Content -LiteralPath '.venv-torch\repaired.txt' -Value 'ok' }
}

$gtImages = 'data\processed\annotations\val.jsonl'
$gtCrops = 'data\processed\recognition\val_annotation.txt'

Run-Step 'D0 PP-OCRv5 detection' 'reports\baseline\D0.json' {
    & $paddle -m src.infer.run_paddle det --out data\predictions\D0.json
    if ($LASTEXITCODE -eq 0) {
        & $main -m src.eval.evaluate detection --gt $gtImages --pred data\predictions\D0.json --out reports\baseline\D0.json
    }
}
Run-Step 'R2 PP-OCRv5 latin recognition' 'reports\baseline\R2.json' {
    & $paddle -m src.infer.run_paddle rec --out data\predictions\R2.json
    if ($LASTEXITCODE -eq 0) {
        & $main -m src.eval.evaluate recognition --gt $gtCrops --pred data\predictions\R2.json --out reports\baseline\R2.json
    }
}
Run-Step 'R0 VietOCR vgg_seq2seq' 'reports\baseline\R0.json' {
    & $torch -m src.infer.run_vietocr --model vgg_seq2seq --out data\predictions\R0.json
    if ($LASTEXITCODE -eq 0) {
        & $main -m src.eval.evaluate recognition --gt $gtCrops --pred data\predictions\R0.json --out reports\baseline\R0.json
    }
}
Run-Step 'R1 VietOCR vgg_transformer' 'reports\baseline\R1.json' {
    & $torch -m src.infer.run_vietocr --model vgg_transformer --out data\predictions\R1.json
    if ($LASTEXITCODE -eq 0) {
        & $main -m src.eval.evaluate recognition --gt $gtCrops --pred data\predictions\R1.json --out reports\baseline\R1.json
    }
}
Run-Step 'Baseline table' '' {
    & $main -m src.eval.baseline_table
}

Log ''
Log '=== Summary ==='
foreach ($line in $results) { Log $line }
Log "Finished: $(Get-Date -Format s)"
