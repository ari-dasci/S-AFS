# Causal validity gate on the outputs of AFS v10 (evaluation\gc_val.py), on the CPU, up to -maxp processes at a time.
# Outputs in results\afs\gc_r2\ (jobs already done are skipped).
param([int]$maxp = 20, [string]$exclude = '')
. (Join-Path $PSScriptRoot '..\common.ps1'); $b = $TSAP
$o = "$b\results\afs\gc_r2"; New-Item -ItemType Directory -Force $o | Out-Null
$env:EDIR = "$b\results\evolve"; $jobs = New-Object System.Collections.Generic.List[object]
$cost = @{ PUMP = 100; MSL = 6; SMD = 6; GECCO = 2; NYC = 1; PSM = 1; Genesis = 1; CICIDS = 1; Creditcard = 1; ECG = 1; SWAN = 1; CalIt2 = 1 }
$fs = @()
foreach ($d in 'MSL','PSM','SMD','SWAN','GECCO','Genesis') { $fs += Get-ChildItem "$b\results\afs" -Filter "afs_${d}_F*_s*_v10.npz" }
foreach ($d in 'CalIt2','NYC','ECG','PUMP','CICIDS','Creditcard') { $fs += Get-ChildItem "$b\results\afs" -Filter "afs_${d}_F*_s*_v10.npz" }
foreach ($f in $fs) {
    $d = ($f.BaseName -split '_')[1]
    $parts = if ($d -eq 'PUMP') { @('gc_u', 'gc_lt') } else { @('') }
    for ($i = 0; $i -lt $parts.Count; $i++) {
        $csv = if ($parts.Count -gt 1) { "$o\$($f.BaseName)_p$i.csv" } else { "$o\$($f.BaseName).csv" }
        $a = @('-I', "`"$b\evaluation\gc_val.py`"", "`"$TSAP_EVOLVE_REPO`"", "`"$csv`"", "`"$($f.FullName)`"")
        if ($parts[$i]) { $a += $parts[$i] }
        $jobs.Add([pscustomobject]@{ out = $csv; args = $a; cost = $cost[$d] })
    }
}
$jobs = $jobs | Sort-Object -Property cost -Descending
"inicio $(Get-Date) trabajos $($jobs.Count)" | Out-File "$o\_run.log" -Append -Encoding utf8
$ps = @()
foreach ($j in $jobs) {
    if (Test-Path $j.out) { continue }
    $leaf = Split-Path -Leaf $j.out
    if (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like "*$leaf*" }) { continue }
    if ($exclude -and ((Split-Path -Leaf $j.out) -match "(^|_)($exclude)_")) { continue }
    $p = Start-Process -FilePath $TSAP_PY -ArgumentList $j.args -WindowStyle Hidden -PassThru -RedirectStandardError "$($j.out).err"
    try { $p.PriorityClass = 'BelowNormal' } catch {}; $ps += $p
    while (($ps | Where-Object { -not $_.HasExited }).Count -ge $maxp) { Start-Sleep 5 }
}
foreach ($p in $ps) { $p.WaitForExit() }
"fin $(Get-Date)" | Out-File "$o\_run.log" -Append -Encoding utf8
