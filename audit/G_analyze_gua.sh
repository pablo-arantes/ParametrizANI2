#!/bin/zsh
source /Users/pabloarantes/Downloads/ParametrizANI2/audit/G_env.sh
echo "### export faith  $(date)"
$PY -I audit/G_analyze.py audit/G_runs/gua_full guaiacol_full576 audit/data/G_analysis_guaiacol.json 3 > audit/G_runs/analyze_gua.log 2>&1
echo "analyze exit=$?  $(date)"
$PY -I audit/G_export_faith.py audit/G_runs/gua_full audit/data/G_export_faith_guaiacol576.json > audit/G_runs/faith_gua.log 2>&1
echo "faith exit=$?  $(date)"
$PY -I audit/G_ringcheck.py audit/G_runs/gua_full audit/data/G_ringcheck_guaiacol576.json > audit/G_runs/ring_gua.log 2>&1
echo "ring exit=$?  $(date)"
