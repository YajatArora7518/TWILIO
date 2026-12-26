# Run the complete automated test suite (0 SerpApi credits, 0 Gemini calls).
Set-Location $PSScriptRoot
$venvPython = Join-Path $PSScriptRoot "..\.venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    Write-Error "Virtual environment python not found at $venvPython"
    exit 1
}

& $venvPython -m pytest -v tests/
exit $LASTEXITCODE
