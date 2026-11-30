#!/bin/zsh
# Auditor C, C1: all runs, sequential, 2 workers, CPU only.
set -e
cd /Users/pabloarantes/Downloads/ParametrizANI2
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENMM_CPU_THREADS=2
PY=/Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python
$PY audit/C_c1_hysteresis.py --molecule butane          --fraction 1.00 --workers 2
$PY audit/C_c1_hysteresis.py --molecule butanol         --fraction 0.10 --workers 2
$PY audit/C_c1_hysteresis.py --molecule acetanilide     --fraction 1.00 --workers 2
$PY audit/C_c1_hysteresis.py --molecule acetanilide24   --fraction 1.00 --workers 2
$PY audit/C_c1_hysteresis.py --molecule glycol          --fraction 0.10 --workers 2
$PY audit/C_c1_hysteresis.py --molecule ccssco          --fraction 0.05 --workers 2
echo ALL_DONE
