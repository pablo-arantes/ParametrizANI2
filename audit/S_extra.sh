#!/bin/zsh
cd /Users/pabloarantes/Downloads/ParametrizANI2
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENMM_CPU_THREADS=2
PY=/Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python
while ! grep -q S23DONE audit/data/S23_run.log; do sleep 20; done
echo "=== S3b: n_folds on the project's own protocol ==="
$PY audit/S3b_nfolds.py 2>/dev/null
echo "=== S1: the SPECIFIED rule's cv_tol sensitivity on the REBUILT butanol grid ==="
$PY audit/S1_stopping.py --molecule butanol --runs 20 --arms corr --cv-tol 0.01 \
  --out audit/data/S1_corr_butanol_cvtol01.json 2>/dev/null
$PY audit/S1_stopping.py --molecule butanol --runs 20 --arms corr --cv-tol 0.05 \
  --out audit/data/S1_corr_butanol_cvtol05.json 2>/dev/null
echo EXTRADONE
