#!/bin/zsh
# auditor G -- the whole pipeline on two molecules the project has never seen.
# Documented commands only (docs/quickstart.md); the only non-default flags are
# --workers 3 (audit rule), --out, and for the grid-completion resume the pair
# --mode grid-random --n-min 576 --max-points 576 (there is no documented way
# to build a full grid for a new molecule; see findings_G.md fix log).
set -u
source /Users/pabloarantes/Downloads/ParametrizANI2/audit/G_env.sh
R=audit/G_runs
GUA='COc1ccccc1O';  GUAD='0,1,2,7;2,7,8,16'
FE='OCCF';          FED='0,1,2,3;4,0,1,2'

echo "### 1. guaiacol, shipped defaults  $(date)"
/usr/bin/time -p $PY -m parametrizani2 fit --smiles "$GUA" --dihedrals "$GUAD" \
    --out $R/gua_default --workers 3 > $R/gua_default.log 2>&1
echo "exit=$?  $(date)"

cp -R $R/gua_default $R/gua_full
echo "### 2. guaiacol, drain the 15 deg grid (576 nodes) by resume  $(date)"
/usr/bin/time -p $PY -m parametrizani2 fit --smiles "$GUA" --dihedrals "$GUAD" \
    --out $R/gua_full --workers 3 --resume --mode grid-random \
    --n-min 576 --max-points 576 --no-plots > $R/gua_full.log 2>&1
echo "exit=$?  $(date)"

echo "### 3. 2-fluoroethanol, shipped defaults  $(date)"
/usr/bin/time -p $PY -m parametrizani2 fit --smiles "$FE" --dihedrals "$FED" \
    --out $R/fe_default --workers 3 > $R/fe_default.log 2>&1
echo "exit=$?  $(date)"

cp -R $R/fe_default $R/fe_full
echo "### 4. 2-fluoroethanol, drain the 15 deg grid  $(date)"
/usr/bin/time -p $PY -m parametrizani2 fit --smiles "$FE" --dihedrals "$FED" \
    --out $R/fe_full --workers 3 --resume --mode grid-random \
    --n-min 576 --max-points 576 --no-plots > $R/fe_full.log 2>&1
echo "exit=$?  $(date)"
echo "### done $(date)"
