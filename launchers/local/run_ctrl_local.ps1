# Controls from the saved outputs (evaluation\ctrl_val.py) and external held-score references (evaluation\ext_held.py), on the
# CPU, one process per job at BelowNormal priority, up to -maxp at a time. Outputs in results\afs\ctrl_r2\ and results\ext_held\.
param([int]$maxp = 24, [string]$only = '', [string]$exclude = '')
. (Join-Path $PSScriptRoot '..\common.ps1'); $b = $TSAP
$oc = "$b\results\afs\ctrl_r2"; $oe = "$b\results\ext_held"; New-Item -ItemType Directory -Force $oc, $oe | Out-Null
$env:EDIR = "$b\results\evolve"; $jobs = New-Object System.Collections.Generic.List[object]
$cost = @{ PUMP = 100; SWAN = 60; ECG = 60; MSL = 20; SMD = 20; PSM = 5; GECCO = 4; CICIDS = 3; Creditcard = 3; NYC = 1; CalIt2 = 1; Genesis = 1 }
if ($only -ne 'ext') {
    $fs = @()
    foreach ($d in 'MSL','PSM','SMD','SWAN','GECCO','Genesis') { $fs += Get-ChildItem "$b\results\afs" -Filter "afs_${d}_F*_s*_v6.npz" }
    foreach ($d in 'CalIt2','NYC','ECG','PUMP','CICIDS','Creditcard') { $fs += Get-ChildItem "$b\results\afs" -Filter "afs_${d}_F*_s*_v6v.npz" }
    foreach ($f in $fs) {
        $d = ($f.BaseName -split '_')[1]
        $parts = if ($d -eq 'PUMP') { @('ubar,uperm,udet,tau,held', 'held_ubar,held_u,held_noise,held_pca,held_rec', 'w05,w2,pers,base') } else { @('') }
        for ($i = 0; $i -lt $parts.Count; $i++) {
            $csv = if ($parts.Count -gt 1) { "$oc\$($f.BaseName)_p$i.csv" } else { "$oc\$($f.BaseName).csv" }
            $a = @('-I', "`"$b\evaluation\ctrl_val.py`"", "`"$TSAP_EVOLVE_REPO`"", "`"$csv`"", "`"$($f.FullName)`"")
            if ($parts[$i]) { $a += $parts[$i] }
            $jobs.Add([pscustomobject]@{ out = $csv; args = $a; cost = $cost[$d] })
        }
    }
}
if ($only -ne 'ctrl') {
    foreach ($d in 'MSL','PSM','SMD','SWAN','GECCO','Genesis','CalIt2','NYC','ECG','PUMP','CICIDS','Creditcard') {
        foreach ($F in 32, 64, 128, 192) {
            foreach ($js in @(@('pca', 2021), @('var', 2021), @('iforest', 2021), @('iforest', 2022), @('iforest', 2023))) {
                $csv = "$oe\${d}_F${F}_$($js[0])_s$($js[1]).csv"
                $a = @('-I', "`"$b\evaluation\ext_held.py`"", "`"$TSAP_EVOLVE_REPO`"", "`"$b\data`"", $d, $F, $js[0], $js[1], "`"$csv`"")
                $jobs.Add([pscustomobject]@{ out = $csv; args = $a; cost = $cost[$d] })
            }
        }
    }
}
$jobs = $jobs | Sort-Object -Property cost -Descending
"inicio $(Get-Date) trabajos $($jobs.Count)" | Out-File "$oc\_run.log" -Append -Encoding utf8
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
"fin $(Get-Date)" | Out-File "$oc\_run.log" -Append -Encoding utf8
