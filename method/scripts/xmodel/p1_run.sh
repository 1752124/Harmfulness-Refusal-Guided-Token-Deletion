#!/bin/bash
# p1_run.sh <model> <gpuA> <gpuB> : label 4 pools across 2 GPUs, then build centroids.
set -e
M="$1"; GA="$2"; GB="$3"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=${PYTHON:-python}
LOG=logs/xmodel
cd "$(dirname "$0")/../../.."; mkdir -p "$LOG"
run(){ CUDA_VISIBLE_DEVICES=$1 $PY method/scripts/xmodel/p1_clusters.py --model "$M" --stage label --pool "$2" > "$LOG/p1_label_${M}_${2}.log" 2>&1 ; }
echo "[$(date +%T)] $M P1 labeling start (gpu $GA,$GB)"
run "$GA" harmful & run "$GB" xstest & wait
run "$GA" sorry   & run "$GB" harmless & wait
echo "[$(date +%T)] $M labeling done -> build"
CUDA_VISIBLE_DEVICES=$GA $PY method/scripts/xmodel/p1_clusters.py --model "$M" --stage build > "$LOG/p1_build_${M}.log" 2>&1
echo "[$(date +%T)] $M P1.1 build done"
