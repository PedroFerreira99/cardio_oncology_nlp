$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Push-Location $ProjectRoot
try {
    python "chapter4_experiments/re_final/04_evaluate_pipeline.py" `
      --dataset challenge `
      --model-path "models/gliner-cardio-oncology-final/final" `
      --bootstrap 1000
    if ($LASTEXITCODE -ne 0) {
        throw "Python step failed with exit code $LASTEXITCODE."
    }
}
finally {
    Pop-Location
}
