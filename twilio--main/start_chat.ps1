param(
    [string]$SessionId = ("local_" + [guid]::NewGuid().ToString("N").Substring(0, 8)),
    [string]$Url = "ws://127.0.0.1:8000/ws"
)

Set-Location $PSScriptRoot
$venvPython = Join-Path $PSScriptRoot "..\.venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    Write-Error "Virtual environment python not found at $venvPython"
    exit 1
}

Write-Host "Connecting chat client (session=$SessionId) to $Url ..."
& $venvPython test_ws.py --url $Url --session-id $SessionId
