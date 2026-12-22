# One inference worker. Run only from T03-B. Training is launched separately.
$ErrorActionPreference = 'Stop'
$deadline = (Get-Date).AddHours(3)
while ((Get-Date) -lt $deadline) {
    $missing = 0
    $ready = $false
    foreach($arm in @('B','BX','Bplus','Local','NoSigma','MeanPool','Balanced')){
        foreach($seed in @(11,29,47)){
            $result = "nn/$($seed)_$arm.csv.sha256"
            $done = "weights/$seed/$arm/done.json.sha256"
            if (Test-Path -LiteralPath $result) {continue}
            $missing += 1
            if (-not (Test-Path -LiteralPath $done)) {continue}
            $ready = $true
            & 'D:\anaconda\envs\truss\python.exe' -I -B run.py submit $seed $arm
            if ($LASTEXITCODE -ne 0) {throw "Inference failed $seed $arm"}
        }
    }
    if ($missing -eq 0) {break}
    if (-not $ready) {Start-Sleep -Seconds 5}
}
if ($missing -ne 0) {throw 'Missing models at deadline'}
