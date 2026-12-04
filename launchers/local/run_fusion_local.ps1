# Evaluates the fusion rules (evaluation\fusion_val.py) in parallel on the CPU, one process per output file, at BelowNormal priority.
# Usage: powershell -File launchers\local\run_fusion_local.ps1 -pattern "afs_*_v6v.npz" -tag f1 [-aff 1]
param([string]$pattern, [string]$tag, [int]$aff = 0, [string]$rules = '')
. (Join-Path $PSScriptRoot '..\common.ps1'); $b = $TSAP
$o = "$b\results\afs\fusion_$tag"; New-Item -ItemType Directory -Force $o | Out-Null
$env:EDIR = "$b\results\evolve"; $ps = @()
foreach ($f in Get-ChildItem "$b\results\afs" -Filter $pattern) {
    $csv = "$o\$($f.BaseName).csv"; if (Test-Path $csv) { continue }
    $a = @('-I', "`"$b\evaluation\fusion_val.py`"", "`"$TSAP_EVOLVE_REPO`"", "`"$csv`""); if ($aff) { $a += '--aff' }; if ($rules) { $a += "--rules=$rules" }; $a += "`"$($f.FullName)`""
    $p = Start-Process -FilePath $TSAP_PY -ArgumentList $a -WindowStyle Hidden -PassThru -RedirectStandardError "$csv.err"
    try { $p.PriorityClass = 'BelowNormal' } catch {}; $ps += $p
    while (($ps | Where-Object { -not $_.HasExited }).Count -ge 16) { Start-Sleep 5 }
}
foreach ($p in $ps) { $p.WaitForExit() }
