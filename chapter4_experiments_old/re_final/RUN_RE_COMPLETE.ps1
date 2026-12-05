$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path

if (-not (Test-Path (Join-Path $ProjectRoot "src"))) {
    throw "Project root was resolved to '$ProjectRoot', but the 'src' folder was not found."
}

$steps = @(
    @("1/7", "Validating reference sets", "00_validate_references.ps1"),
    @("2/7", "Selecting threshold on DEVELOPMENT challenge set only", "01_select_threshold.ps1"),
    @("3/7", "Final controlled challenge - oracle entities", "02_final_challenge_oracle.ps1"),
    @("4/7", "Final controlled challenge - predicted NER entities", "03_final_challenge_pipeline.ps1"),
    @("5/7", "Final cardio-oncology reports - oracle entities", "04_final_reports_oracle.ps1"),
    @("6/7", "Final cardio-oncology reports - predicted NER entities", "05_final_reports_pipeline.ps1"),
    @("7/7", "Aggregating final results", "06_aggregate_re_results.ps1")
)

foreach ($step in $steps) {
    Write-Host ""
    Write-Host ("[{0}] {1}..." -f $step[0], $step[1])
    $scriptPath = Join-Path $PSScriptRoot $step[2]
    & $scriptPath
}

Write-Host ""
Write-Host "DONE. Send chapter4_results\re_final\FINAL_RE_SUMMARY.txt back for thesis write-up."
