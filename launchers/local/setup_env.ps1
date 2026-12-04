# On a Windows machine with Anaconda: creates venv_evolve at the repository root on top of the Anaconda Python, installs
# the dependencies of EVOLVE and checks that EVOLVE can be imported. Log in logs\setup_env.log.
# Usage: powershell -File launchers\local\setup_env.ps1 [-conda <Anaconda folder>]
param([string]$conda = "$env:USERPROFILE\anaconda3")
. (Join-Path $PSScriptRoot '..\common.ps1'); $b = $TSAP; $a = $conda
$env:PATH = "$a;$a\Library\mingw-w64\bin;$a\Library\usr\bin;$a\Library\bin;$a\Scripts;$env:PATH"
$log = "$b\logs\setup_env.log"
"inicio $(Get-Date -Format s)" | Out-File $log -Encoding utf8
if (-not (Test-Path "$b\venv_evolve\Scripts\python.exe")) { & "$a\python.exe" -m venv --system-site-packages "$b\venv_evolve" *>> $log }
$py = "$b\venv_evolve\Scripts\python.exe"
& $py -m pip install --disable-pip-version-check axial_positional_embedding==0.3.12 CoLT5-attention==0.11.2 einops==0.8.2 hyper-connections==0.4.11 local-attention==1.11.2 product_key_memory==0.3.0 reformer-pytorch==1.4.4 torch-einops-utils==0.2.0 *>> $log
& $py -m pip install --disable-pip-version-check transformers *>> $log
& $py -c "import torch, pandas, numpy; print('torch', torch.__version__, torch.cuda.is_available(), torch.backends.cudnn.version()); import sys; sys.path.insert(0, r'$TSAP_EVOLVE_REPO'); from ts_benchmark.baselines.Evolve.Evolve import Evolve; print('EVOLVE import ok')" *>> $log
"fin $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
