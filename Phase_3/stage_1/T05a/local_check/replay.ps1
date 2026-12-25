param([string]$Python = 'D:\anaconda\python.exe')
$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    foreach ($part in @('parallel','ode_check')) {
        Push-Location -LiteralPath $part
        try {
            & $Python -I -B verify.py
            if ($LASTEXITCODE -ne 0) { throw "Check failed in $part" }
        } finally { Pop-Location }
    }
    foreach ($step in @('prepare','solve','interior','midpoint','verify','compare','design','joint','extended','bands','balance','scan','validation','limitverify','audit','check')) {
        Write-Output ("Checking " + $step)
        & $Python -I -B run.py $step
        if ($LASTEXITCODE -ne 0) { throw ("Failed at " + $step) }
    }
    if (Get-Command node -ErrorAction SilentlyContinue) {
        node test_view.js
        if ($LASTEXITCODE -ne 0) { throw "Dashboard failed" }
    }
} finally {Pop-Location}
