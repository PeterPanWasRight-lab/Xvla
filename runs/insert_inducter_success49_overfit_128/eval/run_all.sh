#!/bin/bash
# 孔插入验证 run 的逐帧评估（动作是每步增量，所以带 --delta-actions），顺序跑在同一张卡上
cd /home/gm/data/Xvla
E=runs/hs_XVLA3_overfit_96/eval/eval_hs_trajectory.py
R=runs/insert_inducter_success49_overfit_128
C=runs/cache_hs_robot_dqcfql_left_wrist_insertion_inducter_12_128_d948dc60
run() { name=$1; shift; echo "[$(date '+%T')] start $name"; .venv/bin/python $E --cache $C --out $R/eval/$name --device cuda:2 --delta-actions "$@" > $R/eval/$name.log 2>&1; echo "[$(date '+%T')] end $name exit=$?"; }
run step_20000 --ckpt $R/step_20000.pt --per-page 7 --console-log $R/console.log
run step_10000 --ckpt $R/step_10000.pt --no-plots
run step_5000 --ckpt $R/step_5000.pt --no-plots
run step_20000_seed1 --ckpt $R/step_20000.pt --seed 1 --no-plots --compare-preds $R/eval/step_20000/preds.npz
echo DONE
