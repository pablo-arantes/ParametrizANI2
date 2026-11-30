#!/bin/zsh
source /Users/pabloarantes/Downloads/ParametrizANI2/audit/G_env.sh
$PY -I audit/G_export_faith.py audit/G_runs/fe_full audit/data/G_export_faith_fluoroethanol576.json > audit/G_runs/faith_fe.log 2>&1
echo "faith exit=$?  $(date)"
$PY -I audit/G_ridge_probe.py audit/G_runs/fe_full audit/data/G_ridge_probe_fluoroethanol.json > audit/G_runs/ridge_fe.log 2>&1
echo "ridge exit=$?  $(date)"
$PY -I audit/G_analyze.py audit/G_runs/fe_full fluoroethanol_full576 audit/data/G_analysis_fluoroethanol.json 3 > audit/G_runs/analyze_fe.log 2>&1
echo "analyze exit=$?  $(date)"
$PY -m parametrizani2 refit --store audit/G_runs/fe_full/store --design-mode nominal --out audit/G_runs/refit_fe_nominal --no-plots > audit/G_runs/refit_fe_nominal.log 2>&1
echo "refit exit=$?  $(date)"
$PY -I audit/G_nominal_export.py audit/G_runs/fe_full audit/G_runs/refit_fe_nominal nominal audit/data/G_nominal_export_fluoroethanol.json > audit/G_runs/nomexp_fe.log 2>&1
echo "nomexp exit=$?  $(date)"
