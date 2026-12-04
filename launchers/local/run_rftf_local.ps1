# RFTF case study on the local GPU: -what afs (AFS v6, afs\afs_v6r.py, tag _v6v) or -what evolve (official EVOLVE,
# evolve\evolve_driver5.py), four horizons and three seeds in series at BelowNormal priority.
param([string]$what = 'afs', [string]$seeds = '2021,2022,2023', [string]$Fs = '32,64,128,192')
$jobs = ($seeds.Split(',') | % { "RFTF:$_" }) -join ','
foreach ($F in $Fs.Split(',')) {
    if ($what -eq 'afs') {
        & powershell -NoProfile -ExecutionPolicy Bypass -File "$PSScriptRoot\run_afs_local.ps1" -jobs $jobs -F $F -tag '_v6v' -script 'afs\afs_v6r.py' -eval 0
    } else {
        $ej = ($seeds.Split(',') | % { "RFTF:${F}:$_" }) -join ','
        & powershell -NoProfile -ExecutionPolicy Bypass -File "$PSScriptRoot\run_evolve_local.ps1" -jobs $ej
    }
}
