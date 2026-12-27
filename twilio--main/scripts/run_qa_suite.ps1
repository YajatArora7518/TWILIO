param(
    [switch]$Quick
)
$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path "$PSScriptRoot\.."
$Py = "C:\Users\yajat\Downloads\twilio--main\.venv\Scripts\python.exe"
Set-Location $RepoRoot

Write-Host "[QA] Running full pytest regression suite..." -ForegroundColor Cyan
& $Py -m pytest -q
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if (-not $Quick) {
    Write-Host "[QA] Running 250-conversation offline English ConversationRelay smoke test..." -ForegroundColor Cyan
    & $Py -u scripts/eval_250_new_relay_smoke.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
Write-Host "[QA] All requested checks completed." -ForegroundColor Green
