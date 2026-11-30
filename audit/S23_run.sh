#!/bin/zsh
cd /Users/pabloarantes/Downloads/ParametrizANI2
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENMM_CPU_THREADS=2
PY=/Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python
# wait for the S1 sweep to finish so we do not oversubscribe the machine
while ! grep -q ALLDONE audit/data/S1_run_all.log; do sleep 20; done
echo "=== S3: cv_tol ==="
$PY audit/S3_cvtol.py --perms 25 --seeds 5 2>/dev/null
echo "=== S2: sobol vs grid-random ==="
$PY audit/S2_sobol.py --molecules butanol ccssco acetanilide glycol --runs 10 2>/dev/null
echo "=== S5b: glycol learning curve (the other d=3) ==="
$PY audit/S5b_learning_curve.py --molecule glycol --seeds 3 \
   --ns 48 96 192 288 384 576 864 1296 1728 2>/dev/null
echo S23DONE
