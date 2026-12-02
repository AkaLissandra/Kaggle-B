[CmdletBinding()]
param(
    [string]$Python,
    [string]$Uv = 'uv',
    [switch]$PassThru
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$starter = Join-Path $repo 'starter-kit'
$toolDirectory = Join-Path $repo '.research-tools'
$managedEnv = Join-Path $toolDirectory 'python-env'
$managedPython = Join-Path $managedEnv 'Scripts\python.exe'

function Test-ResearchPython([string]$Executable) {
    if (-not (Test-Path -LiteralPath $Executable -PathType Leaf)) { return $false }
    try {
        & $Executable -B -m research_lab doctor 2>$null | Out-Null
        return $LASTEXITCODE -eq 0
    } catch {
        return $false
    }
}

$selected = $null
if ($Python) {
    $selected = (Resolve-Path -LiteralPath $Python).Path
}

Push-Location -LiteralPath $repo
try {
    if (-not $selected) {
        $candidates = @(
            (Join-Path $repo '.venv\Scripts\python.exe'),
            (Join-Path $starter '.venv\Scripts\python.exe'),
            $managedPython
        )
        foreach ($candidate in $candidates) {
            if (Test-ResearchPython $candidate) {
                $selected = $candidate
                break
            }
        }
    }

    if (-not $selected) {
        $uvCommand = Get-Command -Name $Uv -CommandType Application -ErrorAction SilentlyContinue
        if (-not $uvCommand) {
            throw 'Install uv from https://docs.astral.sh/uv/getting-started/installation/ or supply a working environment with -Python.'
        }
        New-Item -ItemType Directory -Path $toolDirectory -Force | Out-Null
        $uvSettings = @{
            UV_PROJECT_ENVIRONMENT = $managedEnv
            UV_CACHE_DIR = (Join-Path $toolDirectory 'uv-cache')
            UV_PYTHON_INSTALL_DIR = (Join-Path $toolDirectory 'uv-python')
        }
        $previous = @{}
        foreach ($name in $uvSettings.Keys) {
            $previous[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
            [Environment]::SetEnvironmentVariable($name, $uvSettings[$name], 'Process')
        }
        try {
            & $uvCommand.Source sync --project $starter --python 3.12 --locked --no-install-project | Out-Host
            if ($LASTEXITCODE -ne 0) {
                throw "uv sync exited $LASTEXITCODE. Check access to uv and the package registry, or supply an existing environment with -Python."
            }
        } finally {
            foreach ($name in $previous.Keys) {
                [Environment]::SetEnvironmentVariable($name, $previous[$name], 'Process')
            }
        }
        $selected = $managedPython
    }

    Write-Host "Research Python: $selected"
    & $selected -B -m research_lab doctor | Out-Host
    if ($LASTEXITCODE -ne 0) {
        throw 'The environment did not pass doctor. Check the Python version and dependency mismatches above.'
    }
    & $selected -B -m research_lab bootstrap | Out-Host
    if ($LASTEXITCODE -ne 0) {
        throw 'Could not initialize research state. Check the bootstrap error above.'
    }
    if ($PassThru) { Write-Output $selected }
} finally {
    Pop-Location
}
