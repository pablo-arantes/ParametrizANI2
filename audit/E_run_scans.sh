#!/bin/zsh
set -e
cd /Users/pabloarantes/Downloads/ParametrizANI2
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENMM_CPU_THREADS=2
PY=/Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python
$PY audit/E_scans.py --molecule ccssco --variant default --mode check \
    --check-nodes 10 --n-starts 4 --workers 2 \
    --json audit/data/E_check_ccssco_default.json
$PY audit/E_scans.py --molecule butanol --variant default --mode multistart \
    --n-starts 4 --workers 2 --json audit/data/E_scans_butanol_default_ms4.json
$PY audit/E_scans.py --molecule butanol --variant default --mode v1chain \
    --workers 2 --json audit/data/E_scans_butanol_default_v1chain.json
$PY audit/E_scans.py --molecule ccssco --variant default --mode multistart \
    --n-starts 4 --workers 2 --json audit/data/E_scans_ccssco_default_ms4.json
$PY audit/E_scans.py --molecule ccssco --variant default --mode v1chain \
    --workers 2 --json audit/data/E_scans_ccssco_default_v1chain.json
echo ALL_SCANS_DONE
