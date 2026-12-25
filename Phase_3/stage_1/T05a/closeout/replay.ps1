param([string]$Python='D:\anaconda\python.exe')
$ErrorActionPreference='Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    foreach ($s in @('verify','evaluate','compare','tests','audit','check')) {
        Write-Output ("Checking " + $s)
        & $Python -I -B run.py $s
        if ($LASTEXITCODE -ne 0) { throw ("Failed " + $s) }
    }
    foreach ($name in @('V','F','overlap')) {
        & $Python -I -B reader.py ("example_" + $name + ".json")
        if ($LASTEXITCODE -ne 0) { throw ("Example failed " + $name) }
    }
    if (Get-Command node -ErrorAction SilentlyContinue) {
        node test_view.js
        if ($LASTEXITCODE -ne 0) { throw 'Browser report test failed' }
    }
} finally {Pop-Location}
