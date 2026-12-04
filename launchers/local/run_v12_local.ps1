# AFS v12 (third state stream) on the local GPU, in series at BelowNormal priority; each output is then evaluated
# (evaluation\v12_val.py) in the background in results\afs\v12_r2\. -third: var | logvar | iforest; -evalonly 1: evaluation only.
# Usage: powershell -File launchers\local\run_v12_local.ps1 -dsets MSL+PSM+SMD -third var
param([string]$dsets = 'MSL,PSM,SMD', [string]$third = 'var', [int]$stream = 0, [int]$nstreams = 1, [string]$seeds = '2021,2022,2023',
      [int]$evalonly = 0, [int]$maxp = 6)
. (Join-Path $PSScriptRoot '..\common.ps1'); $b = $TSAP
$o = "$b\results\afs"; $oe = "$o\v12_r2"; New-Item -ItemType Directory -Force $oe | Out-Null
$env:EDIR = "$b\results\evolve"; $tag = "_v12$third"
$DS = $dsets.Trim("'").Split(',+'.ToCharArray(), [StringSplitOptions]::RemoveEmptyEntries)
$jobs = @(); foreach ($d in $DS) { foreach ($F in 32, 64, 128, 192) { foreach ($s in $seeds.Split(',')) { $jobs += [pscustomobject]@{ ds = $d; F = $F; seed = $s } } } }
"inicio $(Get-Date) stream $stream/$nstreams trabajos $($jobs.Count) [$($DS -join '|') $third]" | Out-File "$oe\_run.log" -Append -Encoding utf8
$ev = @()
for ($i = 0; $i -lt $jobs.Count; $i++) {
    if ($i % $nstreams -ne $stream) { continue }
    $j = $jobs[$i]; $npz = "$o\afs_$($j.ds)_F$($j.F)_s$($j.seed)$tag.npz"
    if (-not (Test-Path $npz)) {
        if ($evalonly) { continue }
        $pat = "*afs_v12.py*--ds $($j.ds) *--seed $($j.seed) --F $($j.F) *--third $third*"
        if (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like $pat }) { continue }
        $log = "$o\log_$($j.ds)_F$($j.F)_s$($j.seed)$tag.txt"
        $a = @('-u', "`"$b\afs\afs_v12.py`"", '--ds', $j.ds, '--data', "`"$b\data`"", '--out', "`"$o`"", '--seed', $j.seed, '--F', $j.F, '--tag', $tag, '--third', $third)
        $p = Start-Process -FilePath $TSAP_PY -ArgumentList $a -WindowStyle Hidden -PassThru -RedirectStandardOutput $log -RedirectStandardError "$log.err"
        try { $p.PriorityClass = 'BelowNormal' } catch {}; $p.WaitForExit()
    }
    $csv = "$oe\afs_$($j.ds)_F$($j.F)_s$($j.seed)$tag.csv"
    if ((Test-Path $npz) -and -not (Test-Path $csv)) {
        $lf = Split-Path -Leaf $csv
        if (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like "*v12_val.py*$lf*" }) { continue }
        $q = Start-Process -FilePath $TSAP_PY -ArgumentList @('-I', "`"$b\evaluation\v12_val.py`"", "`"$TSAP_EVOLVE_REPO`"", "`"$csv`"", "`"$npz`"") -WindowStyle Hidden -PassThru -RedirectStandardError "$csv.err"
        try { $q.PriorityClass = 'BelowNormal' } catch {}; $ev += $q
        while ($evalonly -and ($ev | Where-Object { -not $_.HasExited }).Count -ge $maxp) { Start-Sleep 5 }
    }
}
foreach ($q in $ev) { $q.WaitForExit() }
"fin $(Get-Date) stream $stream/$nstreams" | Out-File "$oe\_run.log" -Append -Encoding utf8
