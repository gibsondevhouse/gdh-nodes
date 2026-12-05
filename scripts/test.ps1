$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$comfyCore = if ($env:COMFYUI_CORE) { $env:COMFYUI_CORE } else {
    # ComfyUI Desktop moved its core under ComfyUI-Installs; keep the old location as a fallback.
    $candidates = @(
        (Join-Path $HOME "ComfyUI-Installs\ComfyUI\ComfyUI"),
        (Join-Path $env:LOCALAPPDATA "Programs\ComfyUI\resources\ComfyUI")
    )
    $found = $candidates | Where-Object { Test-Path -LiteralPath (Join-Path $_ "comfy_api") } | Select-Object -First 1
    if ($found) { $found } else { $candidates[0] }
}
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
