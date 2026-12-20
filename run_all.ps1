param(
    [switch]$WithTest
)

$ErrorActionPreference = "Continue"
$env:MPLCONFIGDIR = if ($env:MPLCONFIGDIR) { $env:MPLCONFIGDIR } else { Join-Path $env:TEMP "matplotlib" }

$PythonBin = ".venv\Scripts\python.exe"
if (-not (Test-Path $PythonBin)) {
    $PythonBin = "python"
}

function Run-Step($Label, [scriptblock]$Cmd) {
    Write-Host $Label -ForegroundColor Cyan
    & $Cmd
    if ($LASTEXITCODE -ne 0) {
        throw "Step failed with exit code ${LASTEXITCODE}: $Label"
    }
}

Run-Step "[1/5] Preparing chronological DEV / Locked TEST splits & SHA-256 manifest..." { & $PythonBin -m src.prepare_splits }
Run-Step "[2/5] Running DEV-only 5-part EDA..." { & $PythonBin -m src.eda_dev }
Run-Step "[3/5] Running clean Part 2 analytics (non-cancelled, empirical OLS)..." { & $PythonBin -m src.part2_analytics }
Run-Step "[4/5] Running anti-leakage & consistency unit tests..." { & $PythonBin -m unittest discover -s tests -v }
Run-Step "[5/5] Running DEV walk-forward CV, SHAP & pre-registration protocol generation..." { & $PythonBin -m src.dev_pipeline }

if ($WithTest) {
    Run-Step "[OPTIONAL] Running single-pass locked holdout evaluation..." { & $PythonBin -m src.eval_test_once --evaluate-test }
} else {
    Write-Host "Done (DEV-only). To run single-pass locked holdout evaluation, pass -WithTest." -ForegroundColor Green
}
