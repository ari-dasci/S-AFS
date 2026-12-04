# Official EVOLVE (evolve\evolve_driver5.py) on the local GPU, runs in series at BelowNormal priority. Outputs in results\evolve_tab.
# Usage: powershell -File launchers\local\run_evolve_local.ps1 -jobs "Genesis:32:2021,Genesis:64:2021"
param([string]$jobs)
. (Join-Path $PSScriptRoot '..\common.ps1'); $b = $TSAP
$o = "$b\results\evolve_tab"; New-Item -ItemType Directory -Force $o | Out-Null
foreach ($j in $jobs.Split(',')) {
    $ds, $F, $seed = $j.Split(':')
    if (Test-Path "$o\evolve_${ds}_official_F${F}_s$seed.npz") { continue }
    $log = "$o\local_${ds}_F${F}_s$seed.log"
    $p = Start-Process -FilePath $TSAP_PY -ArgumentList "-u", "`"$b\evolve\evolve_driver5.py`"", "--repo", "`"$TSAP_EVOLVE_REPO`"", "--data", "`"$b\data`"", "--tab", "`"$b\data`"", "--ds", $ds, "--seed", $seed, "--F", $F, "--out", "`"$o`"" `
        -WindowStyle Hidden -PassThru -RedirectStandardOutput $log -RedirectStandardError "$log.err"
    try { $p.PriorityClass = 'BelowNormal' } catch {}
    $p.WaitForExit()
}
