# Evaluates AFS v9 (evaluation\gate_val.py) on the CPU, one process per output file, up to 16 at a time, at BelowNormal priority.
# Benchmarks: outputs _v6; additional datasets: outputs _v6v.
param([int]$maxp = 16)
. (Join-Path $PSScriptRoot '..\common.ps1'); $b = $TSAP; $o = "$b\results\afs\gate_v9"; New-Item -ItemType Directory -Force $o | Out-Null
$env:EDIR = "$b\results\evolve"; $ps = @()
$fs = @()
foreach ($d in 'SMD','PSM','MSL','SWAN','GECCO','Genesis') { $fs += Get-ChildItem "$b\results\afs" -Filter "afs_${d}_F*_s*_v6.npz" }
foreach ($d in 'Creditcard','CICIDS','PUMP','ECG','NYC','CalIt2') { $fs += Get-ChildItem "$b\results\afs" -Filter "afs_${d}_F*_s*_v6v.npz" }
"inicio $(Get-Date) ficheros $($fs.Count)" | Out-File "$o\_run.log" -Encoding utf8
foreach ($f in $fs) {
    $csv = "$o\$($f.BaseName).csv"; if (Test-Path $csv) { continue }
    $a = @('-I', "`"$b\evaluation\gate_val.py`"", "`"$TSAP_EVOLVE_REPO`"", "`"$csv`"", "`"$($f.FullName)`"")
    $p = Start-Process -FilePath $TSAP_PY -ArgumentList $a -WindowStyle Hidden -PassThru -RedirectStandardError "$csv.err"
    try { $p.PriorityClass = 'BelowNormal' } catch {}; $ps += $p
    while (($ps | Where-Object { -not $_.HasExited }).Count -ge $maxp) { Start-Sleep 5 }
}
foreach ($p in $ps) { $p.WaitForExit() }
"fin $(Get-Date)" | Out-File "$o\_run.log" -Append -Encoding utf8
