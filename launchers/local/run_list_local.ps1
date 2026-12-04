# Runs a Python script once per line of a list (its arguments), with -streams processes at a time at BelowNormal priority and
# one thread per process, adding the fixed arguments of -fixed. Lines already running with the same arguments are skipped,
# so two launchers on the same list share the work. Logs in logs\<list name>\.
# Usage: powershell -File launchers\local\run_list_local.ps1 -script baselines\tslib_hold_driver.py -list lists\tslib_r2.txt -streams 3
#        -fixed "--repo ext\evolve_git --data data --out results\afs"
param([string]$script, [string]$list, [int]$streams = 2, [string]$fixed = '', [int]$threads = 1)
. (Join-Path $PSScriptRoot '..\common.ps1'); $b = $TSAP
$env:OMP_NUM_THREADS = "$threads"; $env:MKL_NUM_THREADS = "$threads"
$name = [IO.Path]::GetFileNameWithoutExtension($list); $lg = "$b\logs\$name"; New-Item -ItemType Directory -Force $lg | Out-Null
$fx = @(); foreach ($t in ($fixed -split ' ' | Where-Object { $_ })) { $fx += $(if ($t -match '^[A-Za-z]' -and $t -notmatch '^--' -and (Test-Path (Join-Path $b $t))) { "`"$(Join-Path $b $t)`"" } else { $t }) }
$jobs = @(Get-Content (Join-Path $b $list) | Where-Object { $_ -and -not $_.StartsWith('#') })
"inicio $(Get-Date) $script $list trabajos $($jobs.Count) streams=$streams" | Out-File "$lg\_run.log" -Append -Encoding utf8
$run = @()
foreach ($j in $jobs) {
    while (@($run | Where-Object { -not $_.HasExited }).Count -ge $streams) { Start-Sleep 10 }
    $pat = "*$(Split-Path -Leaf $script)*$j*"
    if (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like $pat }) { continue }
    $id = ($j -replace '--', '' -replace '\s+', '_')
    $a = @('-u', "`"$b\$script`"") + $fx + ($j -split ' ' | Where-Object { $_ })
    $p = Start-Process -FilePath $TSAP_PY -ArgumentList $a -WindowStyle Hidden -PassThru -RedirectStandardOutput "$lg\$id.log" -RedirectStandardError "$lg\$id.err"
    try { $p.PriorityClass = 'BelowNormal' } catch {}
    $run += $p; "$(Get-Date -Format s) lanza $j" | Out-File "$lg\_run.log" -Append -Encoding utf8
}
while (@($run | Where-Object { -not $_.HasExited }).Count -gt 0) { Start-Sleep 10 }
"fin $(Get-Date)" | Out-File "$lg\_run.log" -Append -Encoding utf8
