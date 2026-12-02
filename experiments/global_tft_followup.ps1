$ErrorActionPreference = "Stop"
foreach ($module in @("experiments.global_tft_diagnosis","experiments.global_tft_followup","experiments.global_tft_refit")) {
    & D:/ML/gpu-env/Scripts/python -c "import sys,runpy; p='.venv/Lib/site-packages'; sys.path.insert(0,p); import numpy; sys.path.remove(p); import torch; sys.path.append(p); runpy.run_module(sys.argv[1],run_name='__main__')" $module
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
& .venv/Scripts/python -m experiments.global_tft_followup_audit
exit $LASTEXITCODE
