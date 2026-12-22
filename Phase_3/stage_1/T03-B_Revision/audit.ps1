[CmdletBinding()]
param(
    [ValidateSet('Verify','Replay','Rebuild')]
    [string]$Mode='Verify',
    [string]$Python='D:\anaconda\python.exe'
)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
function Invoke-T03BRevisionStep {
    param([Parameter(Mandatory=$true)][string]$Step)
    Write-Output ("Running  " + $Step)
    $parts=$Step.Split(' ')
    & $Python -I -B run.py @parts
    if ($LASTEXITCODE -ne 0) {throw "Failed in $Step"}
}
$start=Get-Location
$root=(Resolve-Path -LiteralPath $PSScriptRoot).Path
$pythonPath=(Get-Item -LiteralPath $Python).FullName
$Python=$pythonPath
try {
    Set-Location -LiteralPath $root
    Invoke-T03BRevisionStep -Step 'verify'
    if ($Mode -eq 'Verify') {return}
    if ($Mode -eq 'Rebuild') {
        # No in-place generation, deletion or replacement. Use a fresh sibling.
        $parent=(Get-Item -LiteralPath $root).Parent.FullName
        $target=Join-Path -Path $parent -ChildPath ('T03-B_Revision_run_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
        if (Test-Path -LiteralPath $target) {throw "New destination already exists"}
        New-Item -ItemType Directory -Path $target | Out-Null
        Write-Output $target
        $items=Import-Csv -LiteralPath 'manifest.csv' -Encoding UTF8
        foreach ($r in $items) {
            $f=$r.file
            $copy=($f -match '^[A-Za-z_]+\.py$') -or ($f -match '^[A-Za-z_]+\.md$') -or ($f -in @('config.json','audit.ps1','view.html.in','review/response.md','demo/diagnose.py','demo/README.md'))
            if (-not $copy) {continue}
            $dest=Join-Path -Path $target -ChildPath $f
            $dir=Split-Path -Parent $dest
            if (-not (Test-Path -LiteralPath $dir)) {New-Item -ItemType Directory -Path $dir | Out-Null}
            Copy-Item -LiteralPath $f -Destination $dest
            if ((Get-FileHash -Algorithm SHA256 -LiteralPath $dest).Hash -ne $r.sha256) {throw "Copy checksum mismatch $f"}
        }
        Set-Location -LiteralPath $target
        foreach ($step in @('pre','train 11','train 29','train 47','test','single','learn','pair','bias','score','review','interval','spot','third','cross',
                          'blindcheck','ceiling','stress 0','stress 1','stress 2','repeat','source 0','source 1','source 2','source 3','source score',
                          'report health 0','report health 1','report health 2','report risk','report bound','report tables','index diagnostics','report','index layout')) {
            Invoke-T03BRevisionStep -Step $step
        }
    }
    foreach ($step in @('check_report','check_cross','verify_score','verify_pair','replay')) {
        Invoke-T03BRevisionStep -Step $step
    }
    if ($Mode -eq 'Rebuild') {Invoke-T03BRevisionStep -Step 'index'}
    Invoke-T03BRevisionStep -Step 'verify'
} finally {
    Set-Location -LiteralPath $start.Path
}
