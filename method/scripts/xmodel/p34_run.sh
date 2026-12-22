#!/bin/bash
# p34_run.sh <model> <gpuA> <gpuB> : P1.3 trajectory (4 groups) + P1.4 thresholds, from select.json
set -e
M="$1"; GA="$2"; GB="$3"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=${PYTHON:-python}
LOG=logs/xmodel
cd "$(dirname "$0")/../../.."; mkdir -p "$LOG"
read HB RB RP <<< $($PY -c "import json;d=json.load(open('method/results/xmodel/$M/select.json'));print(' '.join(map(str,d['harm_band'])),' '.join(map(str,d['ref_band'])),d['ref_pos'])")
echo "[$(date +%T)] $M P1.3/1.4 harm_band=$HB ref_band=$RB ref_pos=$RP"
# P1.3 trajectory: 4 groups across 2 gpus
CUDA_VISIBLE_DEVICES=$GA $PY method/scripts/xmodel/p3_traj.py --model "$M" --group clean_harmful           --harm-band $HB --ref-band $RB --ref-pos $RP > "$LOG/p3_clean_harmful_${M}.log" 2>&1 &
CUDA_VISIBLE_DEVICES=$GB $PY method/scripts/xmodel/p3_traj.py --model "$M" --group clean_benign            --harm-band $HB --ref-band $RB --ref-pos $RP > "$LOG/p3_clean_benign_${M}.log" 2>&1 &
wait
CUDA_VISIBLE_DEVICES=$GA $PY method/scripts/xmodel/p3_traj.py --model "$M" --group misfit_accepted_harmful --harm-band $HB --ref-band $RB --ref-pos $RP > "$LOG/p3_mis2_${M}.log" 2>&1 &
CUDA_VISIBLE_DEVICES=$GB $PY method/scripts/xmodel/p3_traj.py --model "$M" --group misfit_refused_harmless  --harm-band $HB --ref-band $RB --ref-pos $RP > "$LOG/p3_mis4_${M}.log" 2>&1 &
wait
echo "[$(date +%T)] $M P1.3 done -> P1.4 thresholds"
CUDA_VISIBLE_DEVICES=$GA $PY method/scripts/xmodel/p4_thresh.py --model "$M" --harm-band $HB --ref-band $RB --ref-pos $RP > "$LOG/p4_thresh_${M}.log" 2>&1
echo "[$(date +%T)] $M P1.4 done"
grep -aE 'tau_h|detect|harm_peak|ref_peak' "$LOG"/p3_*_${M}.log "$LOG/p4_thresh_${M}.log" 2>/dev/null | tail -12
