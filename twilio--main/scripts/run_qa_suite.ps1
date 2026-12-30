param(
    [ValidateSet("quick", "fresh250", "fresh150", "full")]
    [string]$Mode = "quick"
)
$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path "$PSScriptRoot\.."
$Py = Join-Path (Resolve-Path "$RepoRoot\..") ".venv\Scripts\python.exe"
Set-Location $RepoRoot

Write-Host "[QA] Running full pytest regression suite..." -ForegroundColor Cyan
& $Py -m pytest -q
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if ($Mode -eq "fresh250" -or $Mode -eq "full") {
    Write-Host "[QA] Running V2 adversarial 250-conversation smoke test..." -ForegroundColor Cyan
    & $Py -u scripts/eval_v2_adversarial_250.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
if ($Mode -eq "fresh150" -or $Mode -eq "full") {
    Write-Host "[QA] Running V2 fresh 150-conversation smoke test..." -ForegroundColor Cyan
    & $Py -u scripts/eval_v2_iter4_150.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
Write-Host "[QA] Completed mode='$Mode' cleanly." -ForegroundColor Green
