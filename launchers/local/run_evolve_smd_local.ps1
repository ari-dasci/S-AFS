# Official EVOLVE (evolve\evolve_driver.py) on SMD on the local GPU, seeds in series at BelowNormal priority. Outputs in results\evolve.
. (Join-Path $PSScriptRoot '..\common.ps1'); $b = $TSAP
New-Item -ItemType Directory -Force "$b\results\evolve" | Out-Null
foreach ($seed in 2021, 2022, 2023) {
  if (Test-Path "$b\results\evolve\evolve_SMD_s$seed.npz") { continue }
  $log = "$b\results\evolve\local_SMD_s$seed.log"
  $p = Start-Process -FilePath $TSAP_PY -ArgumentList "-u", "`"$b\evolve\evolve_driver.py`"", "--repo", "`"$TSAP_EVOLVE_REPO`"", "--data", "`"$b\data`"", "--ds", "SMD", "--seed", "$seed", "--out", "`"$b\results\evolve`"" -NoNewWindow -PassThru -RedirectStandardOutput $log -RedirectStandardError "$log.err"
  try { $p.PriorityClass = 'BelowNormal' } catch {}
  $p.WaitForExit()
}
