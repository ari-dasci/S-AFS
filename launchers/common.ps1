# Common settings of the launchers, loaded by each of them with . (Join-Path $PSScriptRoot '..\common.ps1').
# The repository root is derived from the location of this file. Local settings (another Python or another copy of
# EVOLVE) go in launchers\config.ps1, which is not versioned; the template is launchers\config.example.ps1.
$TSAP = Split-Path -Parent $PSScriptRoot
$TSAP_PY = Join-Path $TSAP 'venv_evolve\Scripts\python.exe'
$TSAP_EVOLVE_REPO = Join-Path $TSAP 'ext\evolve_git'
$tsapConfig = Join-Path $PSScriptRoot 'config.ps1'
if (Test-Path $tsapConfig) { . $tsapConfig }
New-Item -ItemType Directory -Force (Join-Path $TSAP 'logs') | Out-Null
