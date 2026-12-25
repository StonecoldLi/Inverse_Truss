param(
    [string]$Python = 'D:\anaconda\python.exe',
    [switch]$NumericalOnly
)
$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    $jobs = @('layout','predict','score','limits','inspect','axdesign','axprep','axinfer','axscore','mechanics','envelope','sensitivity','costcheck','tradeoffs','severity','severity_score')
    foreach ($step in $jobs) {
        Write-Output ("Recomputing " + $step)
        & $Python -I -B run.py $step
        if ($LASTEXITCODE -ne 0) { throw ("Recompute failed in " + $step) }
    }
    foreach ($sample in @(6,18)) {
        & $Python -I -B run.py trace 25 $sample
        if ($LASTEXITCODE -ne 0) { throw 'Example failed' }
    }
    if (-not $NumericalOnly) {
        foreach ($step in @('demo','report','audit','records','recordcheck','brief','doccheck','check')) {
            & $Python -I -B run.py $step
            if ($LASTEXITCODE -ne 0) { throw ("Validation failed in " + $step) }
        }
    }
} finally { Pop-Location }
