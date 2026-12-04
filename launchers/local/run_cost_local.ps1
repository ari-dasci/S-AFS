# Cost of AFS and EVOLVE (official configuration), one run at a time on the same GPU, with fixed horizon and seed. Appends
# the wall-clock time of each process to results\cost\cost_runs.csv; logs in results\cost\logs. Run it with the GPU free.
# Usage: powershell -File launchers\local\run_cost_local.ps1 [-ds "Genesis,MSL,GECCO,SWAN,PSM,SMD"] [-F 128] [-seed 2021]
param([string]$ds = 'Genesis,MSL,GECCO,SWAN,PSM,SMD', [int]$F = 128, [int]$seed = 2021)
. (Join-Path $PSScriptRoot '..\common.ps1'); $b = $TSAP
$o = "$b\results\cost"; $lg = "$o\logs"; New-Item -ItemType Directory -Force $o, $lg | Out-Null
$csv = "$o\cost_runs.csv"
if (-not (Test-Path $csv)) { 'ds,method,F,seed,wall_s,exit_code,start,gpu' | Out-File $csv -Encoding ascii }
$gpu = ((& nvidia-smi --query-gpu=name --format=csv,noheader) | Select-Object -First 1).Trim()
"inicio $(Get-Date -Format s) ds=$ds F=$F seed=$seed gpu=$gpu" | Out-File "$o\_run.log" -Append -Encoding utf8
foreach ($d in $ds.Split(',')) {
    $runs = @(
        @{ m = 'AFS'; a = @('-u', "`"$b\afs\afs_v6t.py`"", '--ds', $d, '--data', "`"$b\data`"", '--out', "`"$o`"", '--seed', $seed, '--F', $F, '--tag', '_cost') },
        @{ m = 'EVOLVE'; a = @('-u', "`"$b\evolve\evolve_driver6.py`"", '--repo', "`"$TSAP_EVOLVE_REPO`"", '--data', "`"$b\data`"", '--tab', "`"$b\data`"",
                               '--ds', $d, '--F', $F, '--seed', $seed, '--out', "`"$o`"") })
    foreach ($r in $runs) {
        if (Select-String -Path $csv -Pattern "^$d,$($r.m),$F,$seed," -Quiet) { continue }
        $name = "$($r.m)_${d}_F${F}_s$seed"; $t0 = Get-Date
        $p = Start-Process -FilePath $TSAP_PY -ArgumentList $r.a -WindowStyle Hidden -PassThru -RedirectStandardOutput "$lg\$name.log" -RedirectStandardError "$lg\$name.err"
        $null = $p.Handle
        try { $p.PriorityClass = 'BelowNormal' } catch {}
        while (-not $p.HasExited) { Start-Sleep 5 }
        $w = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1)
        "$d,$($r.m),$F,$seed,$w,$($p.ExitCode),$($t0.ToString('s')),$gpu" | Out-File $csv -Append -Encoding ascii
        "$(Get-Date -Format s) $name $w s (salida $($p.ExitCode))" | Out-File "$o\_run.log" -Append -Encoding utf8
    }
}
"fin $(Get-Date -Format s)" | Out-File "$o\_run.log" -Append -Encoding utf8
