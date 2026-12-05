$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$comfyCore = if ($env:COMFYUI_CORE) { $env:COMFYUI_CORE } else { Join-Path $env:LOCALAPPDATA "Programs\ComfyUI\resources\ComfyUI" }
$venvPython = if ($env:COMFYUI_PYTHON) { $env:COMFYUI_PYTHON } else { Join-Path $HOME "Documents\ComfyUI\.venv\Scripts\python.exe" }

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
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    $nodeCraft = Join-Path $repoRoot ".agents\skills\comfy-node-craft\scripts\node_craft.py"
    if (-not (Test-Path -LiteralPath $nodeCraft)) {
        throw "comfy-node-craft linter not found at: $nodeCraft"
    }
    & $venvPython $nodeCraft lint --root $repoRoot --require-schema
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
