$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot

function Normalize-FullPath {
    param([Parameter(Mandatory = $true)][string]$PathValue)
    return [System.IO.Path]::GetFullPath($PathValue).TrimEnd('\', '/')
}

function Ensure-Junction {
    param(
        [Parameter(Mandatory = $true)][string]$LinkPath,
        [Parameter(Mandatory = $true)][string]$TargetPath
    )

    if (-not (Test-Path -LiteralPath $TargetPath)) {
        throw "Target path does not exist: $TargetPath"
    }

    $normalizedTarget = Normalize-FullPath $TargetPath
    $parentDir = Split-Path -Parent $LinkPath
    if (-not (Test-Path -LiteralPath $parentDir)) {
        New-Item -ItemType Directory -Path $parentDir -Force | Out-Null
    }

    if (Test-Path -LiteralPath $LinkPath) {
        $item = Get-Item -LiteralPath $LinkPath -Force
        $isReparse = ($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0
        $existingTarget = $item.Target | Select-Object -First 1

        if ($isReparse -and $item.LinkType -eq "Junction" -and $existingTarget) {
            if ((Normalize-FullPath $existingTarget) -ieq $normalizedTarget) {
                Write-Host "Already linked: $LinkPath -> $normalizedTarget"
                return
            }
            throw "Junction already exists at '$LinkPath' pointing to '$existingTarget' (expected '$normalizedTarget'). Remove it manually before re-running."
        }

        throw "Path already exists and is not the expected junction: $LinkPath. Move or remove it manually before re-running."
    }

    New-Item -ItemType Junction -Path $LinkPath -Target $normalizedTarget | Out-Null
    Write-Host "Linked: $LinkPath -> $normalizedTarget"
}

$customNodesTarget = if ($env:COMFYUI_CUSTOM_NODES) {
    $env:COMFYUI_CUSTOM_NODES
} else {
    Join-Path $HOME "Documents\ComfyUI\custom_nodes\gdh-nodes"
}

Ensure-Junction `
    -LinkPath $customNodesTarget `
    -TargetPath $repoRoot

Ensure-Junction `
    -LinkPath (Join-Path $repoRoot ".claude\skills") `
    -TargetPath (Join-Path $repoRoot ".agents\skills")
