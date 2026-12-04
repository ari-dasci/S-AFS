# Exploratory: official EVOLVE with injected validation copies (evolve\evolve_driver3.py) on the local GPU.
# Usage: powershell -File launchers\local\run_f2_evolve_local.ps1 SMD 2023
param([string]$ds, [int]$seed)
. (Join-Path $PSScriptRoot '..\common.ps1'); $b = $TSAP
New-Item -ItemType Directory -Force "$b\results\f2_evolve" | Out-Null
if (Test-Path "$b\results\f2_evolve\evolve_${ds}_f2_official_s$seed.npz") { exit 0 }
$log = "$b\results\f2_evolve\local_${ds}_s$seed.log"
$p = Start-Process -FilePath $TSAP_PY -ArgumentList "-u", "`"$b\evolve\evolve_driver3.py`"", "--repo", "`"$TSAP_EVOLVE_REPO`"", "--data", "`"$b\data`"", "--ds", $ds, "--seed", "$seed", "--out", "`"$b\results\f2_evolve`"" -WindowStyle Hidden -PassThru -RedirectStandardOutput $log -RedirectStandardError "$log.err"
try { $p.PriorityClass = 'BelowNormal' } catch {}
"PID $($p.Id)"
