[CmdletBinding()]
param(
    [string]$Python = 'D:\anaconda\python.exe',
    [switch]$Full,
    [switch]$CheckOnly
)
$ErrorActionPreference = 'Stop'
if ($Full -and $CheckOnly) { throw 'Choose one replay mode.' }
function Invoke-T04BStep {
    param([string]$Program, [string[]]$Arguments = @())
    & $Python -I -B $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "T04-B job failed ($Program $Arguments)" }
}
Push-Location -LiteralPath $PSScriptRoot
try {
    if ($Full) {
        Invoke-T04BStep '.\lineage\lineage.py'
        Push-Location -LiteralPath '.\raw'
        try {
            foreach ($job in @('main','check','bias','verify')) {
                Invoke-T04BStep '.\run.py' @($job)
            }
            Invoke-T04BStep '.\test_partition.py'
        } finally { Pop-Location }
    }
    if (-not $CheckOnly) {
        foreach ($job in @('register','route','fit 0','fit 1','fit 2','freeze','predict','score','report')) {
            Invoke-T04BStep '.\run.py' ($job.Split(' '))
        }
        Push-Location -LiteralPath '.\reliability'
        try { Invoke-T04BStep '.\analyze.py' } finally { Pop-Location }
    }
    Invoke-T04BStep '.\run.py' @('verify')
    if (Test-Path -LiteralPath '.\manifest.csv') {
        Invoke-T04BStep '.\inventory.py'
        Invoke-T04BStep '.\run.py' @('index')
    }
} finally { Pop-Location }
