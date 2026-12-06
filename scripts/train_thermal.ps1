[CmdletBinding()]
param(
    [string]$Python,
    [ValidateSet('run', 'collect', 'train')]
    [string]$Command = 'run',
    [string]$Design = 'research/training/thermal-v1/design.json'
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $repo
try {
    if (-not $Python) {
        $candidates = @(
            (Join-Path $repo '.venv\Scripts\python.exe'),
            (Join-Path $repo 'starter-kit\.venv\Scripts\python.exe'),
            (Join-Path $repo '.research-tools\python-env\Scripts\python.exe')
        )
        foreach ($candidate in $candidates) {
            if (Test-Path -LiteralPath $candidate -PathType Leaf) {
                $Python = $candidate
                break
            }
        }
    }
    if (-not $Python) { throw 'Supply -Python with the CPython 3.12 environment checked by research_lab doctor.' }
    $Python = (Resolve-Path -LiteralPath $Python).Path
    $tempDirectory = Join-Path $repo '.research-cache\tmp'
    New-Item -ItemType Directory -Path $tempDirectory -Force | Out-Null
    $previous = @{ TEMP = $env:TEMP; TMP = $env:TMP; MPLBACKEND = $env:MPLBACKEND }
    $env:TEMP = $tempDirectory
    $env:TMP = $tempDirectory
    $env:MPLBACKEND = 'Agg'
    try {
        & $Python -u -m research_lab.thermal $Command --design $Design
        if ($LASTEXITCODE -ne 0) { throw "Thermal experiment exited $LASTEXITCODE; review its traceback and per-scenario log." }
    } finally {
        foreach ($name in $previous.Keys) {
            [Environment]::SetEnvironmentVariable($name, $previous[$name], 'Process')
        }
    }
} finally {
    Pop-Location
}
