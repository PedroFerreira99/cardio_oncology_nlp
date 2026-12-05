$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Push-Location $ProjectRoot
try {
    python "chapter4_experiments/re_final/02_select_threshold.py" `
      --data "chapter4_experiments/re_final_data/re_development_challenge.jsonl" `
      --out "chapter4_results/re_final/development" `
      --min 0.20 `
      --max 0.70 `
      --step 0.05
    if ($LASTEXITCODE -ne 0) {
        throw "Python step failed with exit code $LASTEXITCODE."
    }
}
finally {
    Pop-Location
}
