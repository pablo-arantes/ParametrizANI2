#!/bin/zsh
cd /Users/pabloarantes/Downloads/ParametrizANI2
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENMM_CPU_THREADS=2
PY=/Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python
echo "=== S3b: n_folds on the project's own protocol ==="
$PY audit/S3b_nfolds.py 2>/dev/null
echo "=== S3: cv_tol ==="
$PY audit/S3_cvtol.py --perms 25 --seeds 5 2>/dev/null
echo "=== S2: sobol vs grid-random ==="
$PY audit/S2_sobol.py --molecules butanol ccssco acetanilide glycol --runs 10 2>/dev/null
echo "=== S1: the SPECIFIED rule's cv_tol sensitivity on the REBUILT butanol grid ==="
$PY audit/S1_stopping.py --molecule butanol --runs 20 --arms corr --cv-tol 0.01 \
  --out audit/data/S1_corr_butanol_cvtol01.json 2>/dev/null
$PY audit/S1_stopping.py --molecule butanol --runs 20 --arms corr --cv-tol 0.05 \
  --out audit/data/S1_corr_butanol_cvtol05.json 2>/dev/null
echo "=== S5b: glycol learning curve (the other d=3) ==="
$PY audit/S5b_learning_curve.py --molecule glycol --seeds 3 \
   --ns 48 96 192 288 384 576 864 1296 1728 2>/dev/null
echo ALLDONE2
