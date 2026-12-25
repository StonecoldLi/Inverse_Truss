[CmdletBinding()]
param(
    [string]$Python='D:\anaconda\python.exe',
    [switch]$CheckOnly
)
$ErrorActionPreference='Stop'
function Invoke-T05aProcess {
    param([string]$Program, [string[]]$Options=@())
    & $Python -I -B $Program @Options
    if ($LASTEXITCODE -ne 0) { throw "Stopped $Program $Options" }
}
Push-Location -LiteralPath $PSScriptRoot
try {
    if (Test-Path -LiteralPath './manifest.csv') { Invoke-T05aProcess './delivery.py' }
    elseif ($CheckOnly) { throw "No manifest for verification" }
    if (-not $CheckOnly) {
        Invoke-T05aProcess './source/prepare.py'
        Invoke-T05aProcess './run.py' @('pilot')
        Invoke-T05aProcess './ode/compare.py' @('pilot')
        Invoke-T05aProcess './ode/compare.py' @('check-pilot')
        Invoke-T05aProcess './run.py' @('expanded')
        Invoke-T05aProcess './ode/compare.py' @('expanded')
        Invoke-T05aProcess './ode/compare.py' @('check-expanded')
        Invoke-T05aProcess './run.py' @('analysis')
        Invoke-T05aProcess './ansys/operate.py' @('verify','beam2')
        Invoke-T05aProcess './run.py' @('audit')
        Invoke-T05aProcess './present.py'
        if (Get-Command node -ErrorAction SilentlyContinue) {
            & node './view_test.js'
            if ($LASTEXITCODE -ne 0) {throw 'View verification failed'}
        }
        if (Test-Path -LiteralPath './manifest.csv') { Invoke-T05aProcess './delivery.py' }
    }
} finally { Pop-Location }
