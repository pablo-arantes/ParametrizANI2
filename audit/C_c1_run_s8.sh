#!/bin/zsh
# Auditor C: wait for the 3-start sweep, then run the 8-start bound
# (more starts than the grids used, which is what can actually find a lower
# branch than the committed one).  Same base_seed, so the 8-start set is a
# strict superset of the 3-start set.
cd /Users/pabloarantes/Downloads/ParametrizANI2
while ! grep -q ALL_DONE audit/data/C_c1_run.log 2>/dev/null; do sleep 20; done
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENMM_CPU_THREADS=2
PY=/Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python
$PY audit/C_c1_hysteresis.py --molecule butanol --fraction 0.05 --workers 2 --n-starts 8 --tag butanol_s8
$PY audit/C_c1_hysteresis.py --molecule ccssco  --fraction 0.01 --workers 2 --n-starts 8 --tag ccssco_s8
echo S8_DONE
