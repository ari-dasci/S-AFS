# EVOLVE (evolve\evolve_driver6.py) on the local GPU: a queue with up to -streams processes at BelowNormal priority.
# -list: a file with one run per line, "dataset F seed [driver options]" (lines starting with # are ignored).
# Outputs in results\evolve_r2; -threads: OpenMP/MKL threads per process.
# Usage: powershell -File launchers\local\run_evolve6_local.ps1 -list lists\evolve_r3.txt -streams 3 -threads 1
param([string]$list, [int]$streams = 2, [int]$threads = 1, [string]$py = '')
. (Join-Path $PSScriptRoot '..\common.ps1'); $b = $TSAP; if ($py) { $TSAP_PY = $py }   # -py: otro interprete de Python (por ejemplo, otro entorno en otra maquina)
$o = "$b\results\evolve_r2"; $lg = "$o\logs"; New-Item -ItemType Directory -Force $o, $lg | Out-Null
$env:OMP_NUM_THREADS = "$threads"; $env:MKL_NUM_THREADS = "$threads"
"inicio $(Get-Date) $list streams=$streams" | Out-File "$o\_run.log" -Append -Encoding utf8
$ps = New-Object System.Collections.Generic.List[object]
foreach ($line in Get-Content $list) {
    $line = $line.Trim(); if (-not $line -or $line.StartsWith('#')) { continue }
    $t = $line -split '\s+'; $ds = $t[0]; $F = $t[1]; $seed = $t[2]
    $opt = @(); if ($t.Count -gt 3) { $opt = $t[3..($t.Count - 1)] }
    $name = ("${ds}_F${F}_s${seed}" + (($opt -join '') -replace '[^A-Za-z0-9]', ''))
    $pat = "--ds $ds --F $F --seed $seed *" + ($opt -join ' ')
    if (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine.TrimEnd() -like "*$pat" }) { continue }
    $a = New-Object System.Collections.Generic.List[string]
    foreach ($x in @('-u', "`"$b\evolve\evolve_driver6.py`"", '--repo', "`"$TSAP_EVOLVE_REPO`"", '--data', "`"$b\data`"", '--tab', "`"$b\data`"",
                     '--ds', $ds, '--F', $F, '--seed', $seed, '--out', "`"$o`"")) { $a.Add($x) }
    foreach ($x in $opt) { $a.Add($x) }
    $p = Start-Process -FilePath $TSAP_PY -ArgumentList $a.ToArray() -WindowStyle Hidden -PassThru -RedirectStandardOutput "$lg\$name.log" -RedirectStandardError "$lg\$name.err"
    try { $p.PriorityClass = 'BelowNormal' } catch {}
    $ps.Add($p); "$(Get-Date -Format s) lanza $line" | Out-File "$o\_run.log" -Append -Encoding utf8
    while (@($ps | Where-Object { -not $_.HasExited }).Count -ge $streams) { Start-Sleep 15 }
}
foreach ($p in $ps) { $p.WaitForExit() }
"fin $(Get-Date) $list" | Out-File "$o\_run.log" -Append -Encoding utf8
