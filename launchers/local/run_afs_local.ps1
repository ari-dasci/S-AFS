# AFS on the local GPU, runs in series at BelowNormal priority; each new output is then evaluated in parallel on the CPU.
# Usage: powershell -File launchers\local\run_afs_local.ps1 -jobs "SMD:2021,MSL:2021" [-F 128] [-tag _v1] [-script afs\afs_v6.py] [-extra "--steps1 6000"]
param([string]$py = '', [string]$jobs, [int]$F = 128, [string]$tag = '', [string]$extra = '', [int]$eval = 1, [string]$script = 'afs\variants\afs.py')
. (Join-Path $PSScriptRoot '..\common.ps1'); $b = $TSAP
if (-not $py) { $py = $TSAP_PY }
$o = "$b\results\afs"; New-Item -ItemType Directory -Force $o | Out-Null
$ev = @()
foreach ($j in $jobs.Split(',')) {
    $ds, $seed = $j.Split(':')
    $npz = "$o\afs_${ds}_F${F}_s$seed$tag.npz"
    if (-not (Test-Path $npz)) {
        $log = "$o\log_${ds}_F${F}_s$seed$tag.txt"
        $args1 = @("-u", "`"$b\$script`"", "--ds", $ds, "--data", "`"$b\data`"", "--out", "`"$o`"", "--seed", $seed, "--F", $F)
        if ($tag) { $args1 += @("--tag", $tag) }
        if ($extra) { $args1 += $extra.Split(' ') }
        $p = Start-Process -FilePath $py -ArgumentList $args1 -WindowStyle Hidden -PassThru -RedirectStandardOutput $log -RedirectStandardError "$log.err"
        try { $p.PriorityClass = 'BelowNormal' } catch {}
        $p.WaitForExit()
    }
    if ($eval -and (Test-Path $npz)) {
        $e = "$o\eval_${ds}_F${F}_s$seed$tag"
        if (-not (Test-Path "$e.csv")) {
            $q = Start-Process -FilePath $py -ArgumentList @('-I', "`"$b\evaluation\afs_eval.py`"", "`"$TSAP_EVOLVE_REPO`"", "`"$b\results\evolve`"", "`"$e.csv`"", "`"$npz`"") `
                -WindowStyle Hidden -PassThru -RedirectStandardOutput "$e.log" -RedirectStandardError "$e.err"
            try { $q.PriorityClass = 'BelowNormal' } catch {}
            $ev += $q
        }
    }
}
foreach ($q in $ev) { $q.WaitForExit() }
