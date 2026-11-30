#!/bin/zsh
set -e
cd /Users/pabloarantes/Downloads/ParametrizANI2
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENMM_CPU_THREADS=2
PY=/Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python
echo "=== butane d=1, 20 seeds, shipped reserve ==="
$PY audit/S1_stopping.py --molecule butane --runs 20 --arms corr heldout \
  --out audit/data/S1_stopping_butane.json 2>/dev/null
echo "=== butane d=1, 20 seeds, the documented d=1 deviation (fraction 1/5, reserve 5, k5) ==="
$PY audit/S1_stopping.py --molecule butane --runs 20 --arms heldout \
  --fraction 0.2 --min-heldout 5 --max-heldout 5 --window 5 \
  --out audit/data/S1_stopping_butane_d1reserve.json 2>/dev/null
echo "=== butanol d=2, 20 seeds ==="
$PY audit/S1_stopping.py --molecule butanol --runs 20 --arms corr heldout \
  --out audit/data/S1_stopping_butanol.json 2>/dev/null
echo "=== ccssco d=3, 8 seeds ==="
$PY audit/S1_stopping.py --molecule ccssco --runs 8 --arms corr heldout \
  --out audit/data/S1_stopping_ccssco.json 2>/dev/null
echo "=== ccssco d=3, 8 seeds, cv_tol=0.01 (the cv_tol-insensitivity claim) ==="
$PY audit/S1_stopping.py --molecule ccssco --runs 8 --arms heldout --cv-tol 0.01 \
  --out audit/data/S1_stopping_ccssco_cvtol01.json 2>/dev/null
echo "=== butanol d=2, 20 seeds, SHIPPED ridge_auto=True ==="
$PY audit/S1_stopping.py --molecule butanol --runs 20 --arms heldout --ridge-on \
  --out audit/data/S1_stopping_butanol_ridge.json 2>/dev/null
echo "=== ccssco d=3, 8 seeds, SHIPPED ridge_auto=True ==="
$PY audit/S1_stopping.py --molecule ccssco --runs 8 --arms heldout --ridge-on \
  --out audit/data/S1_stopping_ccssco_ridge.json 2>/dev/null
echo "=== butanol d=2, 20 seeds, SOBOL draws (the shipped sampling default) ==="
$PY audit/S1_stopping.py --molecule butanol --runs 20 --arms heldout --sample-mode sobol \
  --out audit/data/S1_stopping_butanol_sobol.json 2>/dev/null
echo ALLDONE
