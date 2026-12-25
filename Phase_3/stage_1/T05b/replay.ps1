param(
    [string]$Python = 'D:\anaconda\python.exe',
    [switch]$CheckOnly,
    [switch]$RevisionOnly,
    [switch]$Exploration
)
$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    if (-not $CheckOnly) {
        $stages = @('infer','third','grade','audit')
        if (-not $RevisionOnly) { $stages = @('prepare','node','bounds','issue') + $stages }
        foreach ($stage in $stages) {
            & $Python -I -B run.py $stage
            if ($LASTEXITCODE -ne 0) { throw "Failed at $stage" }
        }
        foreach ($file in @('dashboard.py','timing.py','crosscheck.py')) {
            & $Python -I -B $file
            if ($LASTEXITCODE -ne 0) { throw "Failed at $file" }
        }
        if ($Exploration) {
            & $Python -I -B exploration\geometry\replay.py
            if ($LASTEXITCODE -ne 0) { throw 'Geometry comparison failed' }
            foreach ($action in @('commit','score')) {
                & $Python -I -B exploration\mixture\mixture.py $action
                if ($LASTEXITCODE -ne 0) { throw "Mixture: $action failed" }
            }
        }
    }
    if (Test-Path -LiteralPath 'manifest.csv' -PathType Leaf) {
        & $Python -I -B run.py check
        if ($LASTEXITCODE -ne 0) { throw 'Manifest mismatch' }
        $old = 'logs\pre_alarm_fix\manifest.csv'
        if ((Get-FileHash -LiteralPath $old).Hash -ne 'afe1d399e33c6478745fc55096f8823e2b5fa73248af9f8109018ac9a7806c29') { throw 'First inventory changed' }
        foreach ($row in (Import-Csv -LiteralPath $old)) {
            $file = Join-Path -Path 'logs\pre_alarm_fix' -ChildPath $row.path
            if ((Get-FileHash -LiteralPath $file).Hash -ne $row.sha256) { throw $file }
        }
        foreach ($row in (Import-Csv -LiteralPath 'exploration_manifest.csv')) {
            if ((Get-FileHash -LiteralPath $row.path).Hash -ne $row.sha256) { throw $row.path }
        }
        Write-Output 'First submission and post-review explorations verified.'
    } elseif ($CheckOnly) {
        throw 'Missing manifest.csv'
    } else {
        Write-Output 'Recalculated all stages. No sealed inventory in this working copy.'
    }
} finally {
    Pop-Location
}
