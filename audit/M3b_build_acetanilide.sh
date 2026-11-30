#!/bin/zsh
set -e
export AMBERHOME=/Users/pabloarantes/miniforge3/envs/pani2-audit
export PATH=$AMBERHOME/bin:$PATH
export OMP_NUM_THREADS=1
REPO=/Users/pabloarantes/Downloads/ParametrizANI2
W=$REPO/audit/work
mkdir -p $W
build () {   # $1 = mol name (topology stem), $2 = leg label, $3 = extra frcmod ("" for gaff2)
  local mol=$1 leg=$2 extra=$3
  local d=$W/${mol}_${leg}; mkdir -p $d
  {
    echo "source leaprc.gaff2"
    echo "loadamberparams $REPO/benchmarks/ground_truth/topology/${mol}.frcmod"
    [ -n "$extra" ] && echo "loadamberparams $extra"
    echo "SYS = loadmol2 $REPO/benchmarks/ground_truth/topology/${mol}.mol2"
    echo "check SYS"
    echo "saveamberparm SYS $d/sys.prmtop $d/sys.inpcrd"
    echo "quit"
  } > $d/tleap.in
  (cd $d && tleap -f $d/tleap.in > $d/tleap.out 2>&1) || { echo "TLEAP FAILED $mol $leg"; tail -20 $d/tleap.out; return 1; }
  echo "built $d/sys.prmtop"
}
E=$REPO/benchmarks/md_populations/exported
build acetanilide     gaff2 ""
build acetanilide     fitted       $E/acetanilide_fitted.frcmod
build acetanilide     ridge        $E/acetanilide_fitted_ridge.frcmod
build acetanilide24s8 gaff2 ""
build acetanilide24s8 fitted       $E/acetanilide24s8_fitted.frcmod
build acetanilide24s8 ridge        $E/acetanilide24s8_fitted_ridge.frcmod
# appended: ccssco and glycol
build ccssco gaff2 ""
build ccssco fitted $E/ccssco_fitted.frcmod
build ccssco ridge  $E/ccssco_fitted_ridge.frcmod
build glycol gaff2 ""
build glycol fitted $E/glycol_fitted.frcmod
build glycol ridge  $E/glycol_fitted_ridge.frcmod
