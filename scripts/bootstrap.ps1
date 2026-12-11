# Stage 1 setup for the Windows GPU machine. Run from anywhere:
#   powershell -ExecutionPolicy Bypass -File scripts\bootstrap.ps1
# Writes reports\env_report.txt and reports\data_validation.json.
# It moves VinText into data\raw if needed. It deletes nothing and installs no driver.

$ErrorActionPreference = 'Continue'
$env:PYTHONUTF8 = '1'
$repo = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $repo
New-Item -ItemType Directory -Force -Path 'reports' | Out-Null
$log = Join-Path $repo 'reports\env_report.txt'
Set-Content -LiteralPath $log -Value '' -Encoding UTF8

function Log([string]$text) {
    Write-Host $text
    Add-Content -LiteralPath $log -Value $text -Encoding UTF8
}

function Run-Step([string]$title, [scriptblock]$step) {
    Log ''
    Log "=== $title ==="
    & $step 2>&1 | ForEach-Object { Log "$_" }
}

Log "Started: $(Get-Date -Format s)"

Run-Step 'OS' {
    $os = Get-CimInstance Win32_OperatingSystem
    "$($os.Caption) | version $($os.Version) | $($os.OSArchitecture)"
    $cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
    "CPU: $($cpu.Name) | RAM GB: $([math]::Round($os.TotalVisibleMemorySize / 1MB, 1))"
    $disk = Get-PSDrive -Name ($repo.Substring(0, 1))
    "Free disk GB on $($repo.Substring(0, 1)): $([math]::Round($disk.Free / 1GB, 1))"
}

Run-Step 'GPU' {
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        nvidia-smi
        nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
    } else {
        'nvidia-smi not found'
    }
}

Run-Step 'Git' {
    if (Get-Command git -ErrorAction SilentlyContinue) {
        "git toplevel: $(git rev-parse --show-toplevel)"
    } else {
        'git not found'
    }
}

Run-Step 'Move VinText into data\raw' {
    $items = @('labels', 'train_images', 'test_image', 'unseen_test_images',
               'general_dict.txt', 'vn_dictionary.txt')
    New-Item -ItemType Directory -Force -Path 'data\raw' | Out-Null
    foreach ($item in $items) {
        $target = Join-Path 'data\raw' $item
        if ((Test-Path -LiteralPath $item) -and -not (Test-Path -LiteralPath $target)) {
            Move-Item -LiteralPath $item -Destination $target
            "moved $item"
        } elseif (Test-Path -LiteralPath $target) {
            "already in place: $item"
        } else {
            "MISSING: $item"
        }
    }
}

$python = Get-Command python -ErrorAction SilentlyContinue
if (-not $python) {
    Log ''
    Log 'STOP: python not found on PATH'
    exit 1
}

Run-Step 'Create .venv and install' {
    python --version
    if (-not (Test-Path -LiteralPath '.venv\Scripts\python.exe')) { python -m venv .venv }
    & '.venv\Scripts\python.exe' -m pip install -r requirements-dev.txt
}

$venvPython = Join-Path $repo '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $venvPython)) {
    Log ''
    Log 'STOP: .venv was not created'
    exit 1
}

Run-Step 'pytest' {
    & $venvPython -m pytest -q
    "pytest exit code: $LASTEXITCODE"
}

Run-Step 'Validate VinText' {
    & $venvPython -m src.data.validate_vintext --root data/raw --out reports/data_validation.json
    "validator exit code: $LASTEXITCODE"
}

Log ''
Log "Finished: $(Get-Date -Format s)"
Log "Log: $log"
