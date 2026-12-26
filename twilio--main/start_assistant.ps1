# Start the Local Qwen3 Flight Assistant (bound to localhost only).
Set-Location $PSScriptRoot
$env:AI_PROVIDER_MODE = "local"
$env:LOCAL_LLM_BASE_URL = "http://127.0.0.1:11434/v1"
$env:LOCAL_LLM_MODEL = "qwen3:4b-instruct-2507-q4_K_M"
$env:OLLAMA_NUM_CTX = "4096"
$env:OLLAMA_KEEP_ALIVE = "5m"
$env:FLIGHT_SEARCH_MODE = "live"

$venvUvicorn = Join-Path $PSScriptRoot "..\.venv\Scripts\uvicorn.exe"
if (-not (Test-Path $venvUvicorn)) {
    Write-Error "Virtual environment uvicorn not found at $venvUvicorn"
    exit 1
}

Write-Host "Starting Local Flight Assistant v1.0 (Qwen3 4B local only) on http://127.0.0.1:8000"
& $venvUvicorn app.main:app --host 127.0.0.1 --port 8000
