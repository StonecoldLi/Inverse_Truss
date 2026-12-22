[CmdletBinding()]
param(
    [string]$Python = 'D:\anaconda\python.exe',
    [switch]$Full
)
$ErrorActionPreference = 'Stop'
function Invoke-T04BRevision {
    param([string]$ScriptName,[string[]]$Jobs)
    foreach ($Task in $Jobs) {
        Write-Output "$ScriptName $Task"
        if ($Task -eq 'single') {
            & $Python -I -B $ScriptName
        } else {
            & $Python -I -B $ScriptName $Task
        }
        if ($LASTEXITCODE -ne 0) { throw "T04-B revision failed at $ScriptName $Task" }
    }
}
Push-Location -LiteralPath $PSScriptRoot
try {
    if ($Full) {
        Invoke-T04BRevision '.\run.py' @('fit0','fit1','fit2','predict','score','audit')
        Push-Location -LiteralPath '.\scale'
        try { Invoke-T04BRevision '.\run.py' @('fit0','fit1','fit2','predict','score') } finally { Pop-Location }
        Push-Location -LiteralPath '.\refusal'
        try {
            Invoke-T04BRevision '.\submit.py' @('single')
            Invoke-T04BRevision '.\score.py' @('single')
            Invoke-T04BRevision '.\validate.py' @('single')
        } finally { Pop-Location }
        Push-Location -LiteralPath '.\interval'
        try { Invoke-T04BRevision '.\interval.py' @('predict','score') } finally { Pop-Location }
    }
    Invoke-T04BRevision '.\run.py' @('check')
    Invoke-T04BRevision '.\overview.py' @('single')
    Invoke-T04BRevision '.\bundle.py' @('single')
} finally { Pop-Location }
