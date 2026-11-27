#!/bin/bash
# hs_XVLA5_128 的三遍逐帧评估，顺序跑在同一张卡上
cd /home/gm/data/Xvla
E=runs/hs_XVLA3_overfit_96/eval/eval_hs_trajectory.py
R=runs/hs_XVLA5_128
C=runs/cache_hs_XVLA5_128_96618601
run() { name=$1; shift; echo "[$(date '+%T')] start $name"; .venv/bin/python $E --cache $C --out $R/eval/$name --device cuda:2 "$@" > $R/eval/$name.log 2>&1; echo "[$(date '+%T')] end $name exit=$?"; }
run step_10000 --ckpt $R/step_10000.pt --per-page 7 --console-log $R/console.log
run step_5000 --ckpt $R/step_5000.pt --per-page 7 --console-log $R/console.log
run step_10000_seed1 --ckpt $R/step_10000.pt --seed 1 --no-plots --compare-preds $R/eval/step_10000/preds.npz
echo DONE
