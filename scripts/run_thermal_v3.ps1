[CmdletBinding()]
param([Parameter(Mandatory = $true)] [string]$Python)

$ErrorActionPreference = 'Stop'
$thermalRepo = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $thermalRepo
try {
    $Python = (Resolve-Path -LiteralPath $Python).Path
    $thermalPrevious = @{}
    $thermalEnvironment = @{
        PYTHONDONTWRITEBYTECODE = '1'; PYTHONIOENCODING = 'utf-8'; MPLBACKEND = 'Agg'
        OPENBLAS_NUM_THREADS = '1'; OMP_NUM_THREADS = '1'; MKL_NUM_THREADS = '1'; NUMBA_NUM_THREADS = '1'
        TEMP = (Join-Path $thermalRepo '.research-cache/tmp')
        TMP = (Join-Path $thermalRepo '.research-cache/tmp')
        NUMBA_CACHE_DIR = (Join-Path $thermalRepo '.research-cache/numba')
    }
    foreach ($thermalName in $thermalEnvironment.Keys) {
        $thermalPrevious[$thermalName] = [Environment]::GetEnvironmentVariable($thermalName, 'Process')
        [Environment]::SetEnvironmentVariable($thermalName, $thermalEnvironment[$thermalName], 'Process')
    }
    try {
        & $Python -X utf8 -u -m research_lab.thermal_gate --design research/training/thermal-v3/design.json
        if ($LASTEXITCODE -ne 0) { throw 'Prediction experiment failed; inspect its traceback and scenario logs.' }
        Write-Output 'Prediction experiment finished. Read decision.json; this script neither runs control nor exports a notebook.'
    } finally {
        foreach ($thermalName in $thermalPrevious.Keys) {
            [Environment]::SetEnvironmentVariable($thermalName, $thermalPrevious[$thermalName], 'Process')
        }
    }
} finally {
    Pop-Location
}
