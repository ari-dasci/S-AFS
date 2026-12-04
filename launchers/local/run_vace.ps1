# VACE as state detector (baselines\vace_held.py): dataset:seed jobs in series on the local GPU at BelowNormal priority.
# Usage: powershell -File launchers\local\run_vace.ps1 -jobs "SWAT:2021,PUMP:2021" -tag a
param([string]$jobs, [string]$tag = 'a')
$b = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$py = Join-Path $b 'venv_evolve\Scripts\python.exe'
New-Item -ItemType Directory -Force "$b\logs", "$b\results\afs\vace" | Out-Null
$log = "$b\results\afs\vace\_run_$tag.log"
"inicio $(Get-Date -Format s) $jobs" | Out-File $log -Append -Encoding utf8
foreach ($j in $jobs.Split(',')) {
    $ds, $s = $j.Split(':')
    $done = (32, 64, 128, 192 | ForEach-Object { Test-Path "$b\results\afs\afs_${ds}_F$($_)_s${s}_vace.npz" }) -notcontains $false
    if ($done) { "ya hecho $ds $s" | Out-File $log -Append -Encoding utf8; continue }
    $t0 = Get-Date
    $p = Start-Process -FilePath $py -ArgumentList @('-I', "`"$b\baselines\vace_held.py`"", "`"$b`"", $ds, $s) -NoNewWindow -PassThru `
        -RedirectStandardOutput "$b\logs\vace_${ds}_s${s}.out" -RedirectStandardError "$b\logs\vace_${ds}_s${s}.err"
    try { $p.PriorityClass = 'BelowNormal' } catch {}
    $p.WaitForExit()
    "$ds $s codigo $($p.ExitCode) $([int]((Get-Date) - $t0).TotalSeconds) s" | Out-File $log -Append -Encoding utf8
}
"fin $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
