$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$comfyCore = "C:\Users\chris\AppData\Local\Programs\ComfyUI\resources\ComfyUI"
$venvPython = "C:\Users\chris\Documents\ComfyUI\.venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $venvPython)) {
    throw "ComfyUI Python interpreter not found at: $venvPython"
}
if (-not (Test-Path -LiteralPath $comfyCore)) {
    throw "ComfyUI core directory not found at: $comfyCore"
}

$env:PYTHONPATH = $comfyCore

Push-Location -LiteralPath $repoRoot
try {
    & $venvPython -m unittest discover -s tests -p "test_*.py" -v
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
