[CmdletBinding()]
param(
    [string]$Python = 'D:\anaconda\python.exe',
    [switch]$CheckOnly
)
$ErrorActionPreference = 'Stop'
function Invoke-K4bRecheck {
    param([string]$Program, [string[]]$Options=@())
    & $Python -I -B $Program @Options
    if ($LASTEXITCODE -ne 0) { throw "Failed $Program $Options" }
}
Push-Location -LiteralPath $PSScriptRoot
try {
    if ($CheckOnly) {
        Invoke-K4bRecheck '.\snapshot.py' @('--check')
    } else {
        Invoke-K4bRecheck '.\snapshot.py'
        Invoke-K4bRecheck '.\boundary.py'
        Invoke-K4bRecheck '.\probability\check.py'
        Invoke-K4bRecheck '.\transitions\verify.py'
        Invoke-K4bRecheck '.\endpoint\endpoint.py' @('compute')
        Invoke-K4bRecheck '.\endpoint\endpoint.py' @('compare')
    }
    Invoke-K4bRecheck '.\bundle.py'
} finally { Pop-Location }
