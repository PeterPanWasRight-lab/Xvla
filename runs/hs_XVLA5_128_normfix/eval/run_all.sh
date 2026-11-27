#!/bin/bash
# hs_XVLA5_128_normfix（新归一化配方）的逐帧评估：10000 步、5000 步、10000 步换采样种子
cd /home/gm/data/Xvla
E=runs/hs_XVLA3_overfit_96/eval/eval_hs_trajectory.py
R=runs/hs_XVLA5_128_normfix
C=runs/cache_hs_XVLA5_128_96618601
run() { name=$1; shift; echo "[$(date '+%T')] start $name"; .venv/bin/python $E --cache $C --out $R/eval/$name --device cuda:2 "$@" > $R/eval/$name.log 2>&1; code=$?; echo "[$(date '+%T')] end $name exit=$code"; }
run step_10000 --ckpt $R/step_10000.pt --per-page 7 --console-log $R/console.log
run step_5000 --ckpt $R/step_5000.pt --no-plots
run step_10000_seed1 --ckpt $R/step_10000.pt --seed 1 --no-plots --compare-preds $R/eval/step_10000/preds.npz
echo DONE
