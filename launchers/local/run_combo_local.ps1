# AFS plus the held state of an external detector: states per origin (evaluation\ext_state.py) in results\ext_state\,
# then the metrics of AFS plus state (evaluation\combo_val.py) in results\afs\combo_r2\. With -dets base it evaluates the baselines.
# Usage: powershell -File launchers\local\run_combo_local.ps1 -dsets MSL+PSM+SMD -dets "base|var" -states var:2021 [-tag _v6] [-suffix _x] [-maxp 4]
param([string]$dsets = 'MSL,PSM,SMD', [int]$maxp = 16, [string]$dets = '', [string]$suffix = '', [string]$tag = '',
      [string]$states = 'iforest:2021,iforest:2022,iforest:2023,var:2021')
. (Join-Path $PSScriptRoot '..\common.ps1'); $b = $TSAP
$os_ = "$b\results\ext_state"; $oc = "$b\results\afs\combo_r2"; New-Item -ItemType Directory -Force $os_, $oc | Out-Null
$env:EDIR = "$b\results\evolve"; $DS = $dsets.Trim("'").Split(',+'.ToCharArray(), [StringSplitOptions]::RemoveEmptyEntries)
function Run-Queue($jobs) {
    $ps = @()
    foreach ($j in $jobs) {
        if (Test-Path $j.out) { continue }
        $p = Start-Process -FilePath $TSAP_PY -ArgumentList $j.args -WindowStyle Hidden -PassThru -RedirectStandardError "$($j.out).err"
        try { $p.PriorityClass = 'BelowNormal' } catch {}; $ps += $p
        while (($ps | Where-Object { -not $_.HasExited }).Count -ge $maxp) { Start-Sleep 5 }
    }
    while (@($ps | Where-Object { -not $_.HasExited }).Count -gt 0) { Start-Sleep 5 }
}
$j1 = @(); foreach ($d in $DS) { foreach ($js in @($states.Split(',') | Where-Object { $_ -and $_ -ne 'none' } | ForEach-Object { ,($_.Split(':')) })) {
    $o = "$os_\${d}_$($js[0])_s$($js[1]).npz"; $j1 += [pscustomobject]@{ out = $o; args = @('-I', "`"$b\evaluation\ext_state.py`"", "`"$b\data`"", $d, $js[0], $js[1], "`"$o`"") } } }
"inicio $(Get-Date) estados $($j1.Count)" | Out-File "$oc\_run.log" -Append -Encoding utf8; Run-Queue $j1
$bench = 'MSL','PSM','SMD','SWAN','GECCO','Genesis'; $j2 = @()
foreach ($d in $DS) { $tg = if ($tag) { $tag } elseif ($bench -contains $d) { '_v6' } else { '_v6v' }
    foreach ($f in Get-ChildItem "$b\results\afs" -Filter "afs_${d}_F*_s*$tg.npz") {
        $parts = @(if ($dets) { $dets.Split('|') | ForEach-Object { $_.Replace(';', ',') } } elseif ($d -eq 'PUMP') { 'iforest'; 'var' } else { 'iforest,var' })
        for ($i = 0; $i -lt $parts.Count; $i++) { $o = if ($parts.Count -gt 1) { "$oc\$($f.BaseName)$suffix`_p$i.csv" } else { "$oc\$($f.BaseName)$suffix.csv" }
            $j2 += [pscustomobject]@{ out = $o; args = @('-I', "`"$b\evaluation\combo_val.py`"", "`"$TSAP_EVOLVE_REPO`"", "`"$o`"", "`"$($f.FullName)`"", "`"$os_`"", $parts[$i]) } } } }
"$(Get-Date) combinaciones $($j2.Count) [$($DS -join '|')]" | Out-File "$oc\_run.log" -Append -Encoding utf8; Run-Queue $j2
"fin $(Get-Date)" | Out-File "$oc\_run.log" -Append -Encoding utf8
