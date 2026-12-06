[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)] [string]$Python
)

$ErrorActionPreference = 'Stop'
$thermalRepo = Split-Path -Parent $PSScriptRoot
$thermalOutput = 'research/training/thermal-v1/outputs/thermal-v2'
$thermalData = '.research-cache/training/thermal-v1/thermal-v2'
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
        & $Python -X utf8 -u -m research_lab.thermal_run run --design research/training/thermal-v2/design.json --output $thermalOutput --data-directory $thermalData
        if ($LASTEXITCODE -ne 0) { throw 'Collection/training failed. Completed datasets remain available for verified resume.' }
        & $Python -X utf8 -m research_lab.thermal_review --report "$thermalOutput/results.json"
        if ($LASTEXITCODE -ne 0) { throw 'Prediction review failed; inspect the traceback before interpreting results.' }
        & $Python -X utf8 scripts/plot_thermal_review.py "$thermalOutput/review.json"
        if ($LASTEXITCODE -ne 0) { throw 'Plot generation failed; JSON results are still preserved.' }
    } finally {
        foreach ($thermalName in $thermalPrevious.Keys) {
            [Environment]::SetEnvironmentVariable($thermalName, $thermalPrevious[$thermalName], 'Process')
        }
    }
} finally {
    Pop-Location
}
