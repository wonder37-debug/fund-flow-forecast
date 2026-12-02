# Use project numerical libraries with the existing CUDA build. Both venvs are CPython 3.13.
$ErrorActionPreference = "Stop"
& D:/ML/gpu-env/Scripts/python -c "import sys,runpy; p='.venv/Lib/site-packages'; sys.path.insert(0,p); import numpy; sys.path.remove(p); import torch; sys.path.append(p); runpy.run_module('experiments.global_tft',run_name='__main__')"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& .venv/Scripts/python -m experiments.global_tft_audit
exit $LASTEXITCODE
