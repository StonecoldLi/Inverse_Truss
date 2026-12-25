param([string]$Python = 'D:\anaconda\python.exe', [switch]$CheckOnly)
$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    if (-not $CheckOnly) {
        & $Python -I -B checks\verify.py
        if ($LASTEXITCODE -ne 0) { throw 'Archived revision mismatch' }
        foreach ($step in @('project','select','issue','predict','evaluate')) {
            & $Python -I -B study.py $step
            if ($LASTEXITCODE -ne 0) { throw "Study failed at $step" }
        }
        foreach ($file in @('verify_budget.py','brief.py')) {
            & $Python -I -B $file
            if ($LASTEXITCODE -ne 0) { throw "Verification failed at $file" }
        }
    }
    $list = Import-Csv -LiteralPath manifest.csv
    foreach ($row in $list) {
        $p = Get-Item -LiteralPath $row.path
        if ($p.Length -ne [long]$row.bytes -or (Get-FileHash -LiteralPath $p.FullName).Hash -ne $row.sha256) { throw "File mismatch $($row.path)" }
    }
    Write-Output ("Supplement verified, files checked: " + $list.Count)
} finally {
    Pop-Location
}
