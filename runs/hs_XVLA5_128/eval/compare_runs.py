#!/usr/bin/env python3
"""把几份评估结果并排比较，并把预测偏差拆成「沿运动方向」和「垂直运动方向」两部分。

用法：.venv/bin/python compare_runs.py <评估目录名>...   （目录里有 metrics.json 和 preds.npz，可给绝对路径）
沿运动方向的分量为正 = 预测超前于实际，为负 = 滞后；垂直分量与快慢无关，只反映方向上的抖动。
只统计训练集 episode 里实际在动的帧（每帧位移 > 0.3 mm）。增量动作的数据集不做这一项。
"""
import json
import sys
from pathlib import Path

import numpy as np


def f(x, nd=2):
    return "—" if x is None else f"{x:.{nd}f}"


for name in sys.argv[1:]:
    d = Path(name) if Path(name).is_absolute() else Path(__file__).resolve().parent / name
    m = json.loads((d / "metrics.json").read_text())
    tr, ho, b = m["train"], m["held_out"], m["baselines"]["splits"]["train"]
    delta = m.get("delta_actions")
    what = "每步增量误差" if delta else "位置误差"
    z = np.load(d / "preds.npz", allow_pickle=False)
    p = z["preds"][:, 0, :3].astype(np.float64)
    g = z["gt"][:, 0, :3].astype(np.float64)
    ep, fr = z["episode"], z["frame"]
    print(f"== {d.name}: 第 {m['info']['step']} 步，采样种子 {m['info']['seed']}")
    print(f"   训练集 {tr['episodes']} 集 / {tr['frames']} 帧：{what} 均值 {f(tr['chunk_step_pos_euclid_mean'])} mm，"
          f"p95 {f(tr['chunk_step_pos_euclid_p95'])} mm；x/y/z MAE "
          + " / ".join(f(x) for x in tr["pos_mae_per_dim"]) + " mm")
    extra = ""
    if m["orientation_dims"]:
        extra += "；姿态 MAE（rz/ry/rx 或 Δrz）" + " / ".join(f(x, 3) for x in tr["ori_mae_per_axis"]) + " °"
    if m["gripper_dims"]:
        extra += f"；夹爪 MAE {f(tr['grip_mae'])}（0–255）"
    print(extra)
    if ho:
        print(f"   留出集 ep{ho['episodes']} / {ho['frames']} 帧：{what} 均值 {f(ho['pos_euclid_mean'])} mm，"
              f"p95 {f(ho['pos_euclid_p95'])} mm；x/y/z MAE " + " / ".join(f(x) for x in ho["pos_mae_per_dim"]) + " mm"
              + (f"；姿态 " + " / ".join(f(x, 3) for x in ho["ori_mae_per_axis"]) + " °" if m["orientation_dims"] else "")
              + (f"；夹爪 {f(ho['grip_mae'])}" if m["gripper_dims"] else ""))
    block = "累计净位移误差" if delta else "误差"
    hold = "增量为 0" if delta else "原地不动"
    print(f"   动作块第 1 / 8 / 16 步的{block}：模型 {f(tr['chunk_step_pos_mean'][0])} / {f(tr['chunk_step_pos_mean'][7])} / "
          f"{f(tr['chunk_step_pos_mean'][15])} mm；对照「{hold}」{f(b['hold']['chunk_step_pos_mean'][0])} / "
          f"{f(b['hold']['chunk_step_pos_mean'][7])} / {f(b['hold']['chunk_step_pos_mean'][15])} mm")
    if ho:
        bh = m["baselines"]["splits"]["held_out"]
        print(f"   留出集上同样三项：模型 {f(ho['chunk_step_pos_mean'][0])} / {f(ho['chunk_step_pos_mean'][7])} / "
              f"{f(ho['chunk_step_pos_mean'][15])} mm；对照「{hold}」{f(bh['hold']['chunk_step_pos_mean'][0])} / "
              f"{f(bh['hold']['chunk_step_pos_mean'][7])} / {f(bh['hold']['chunk_step_pos_mean'][15])} mm；"
              f"对照「重复上一帧」{f(bh['prev']['mean'])} mm")
    j = tr["jitter"]
    print(f"   逐帧步长（训练集）：实际 均值 {f(j['gt_mean'])} / 中位 {f(j['gt_median'])} mm，预测 均值 {f(j['pr_mean'])} / "
          f"{f(j['pr_median'])} mm；对照「重复上一帧」{f(b['prev']['mean'])} mm")
    lag = {int(s): v for s, v in tr["lag"].items()} if tr["lag"] else {}
    if lag and not delta:
        v = np.zeros_like(g)
        v[1:] = g[1:] - g[:-1]
        v[fr == 0] = 0
        speed = np.linalg.norm(v, axis=1)
        dlt = p - g
        moving = (fr > 0) & (speed > 0.3) & ~np.isin(ep, m["info"]["val_episodes"])
        along = (dlt * v).sum(1)[moving] / speed[moving]
        perp = np.sqrt(np.maximum((dlt ** 2).sum(1)[moving] - along ** 2, 0))
        best = min(lag, key=lag.get)
        print(f"   运动帧（{moving.sum()} 帧）上的偏差：沿运动方向 均值 {along.mean():+.3f} mm（中位 {np.median(along):+.3f}，"
              f"标准差 {along.std():.3f}），垂直方向 均值 {perp.mean():.3f} mm")
        print("   错位检查（预测与第 t+s 帧实际位姿的距离，mm）："
              + "  ".join(f"{s:+d}:{lag[s]:.2f}" for s in sorted(lag)) + f"；最贴近的是 s={best:+d}")
    sc = m.get("seed_comparison") or {}
    if sc:
        print(f"   与种子 {sc['other_seed']} 的另一份预测相比：两份预测彼此差 均值 {f(sc['pos_euclid_mean'])} mm，"
              f"p95 {f(sc['pos_euclid_p95'])} mm")
    names = m["dim_names"]
    hn = ho["norm_mae_per_dim"] if ho else [float("nan")] * len(names)
    print("   归一化空间 MAE（训练集 / 留出集）：" + "  ".join(
        f"{n.split(' ')[0]}:{a:.3f}/{c:.3f}" for n, a, c in zip(names, tr["norm_mae_per_dim"], hn)))
    share = np.square(tr["norm_rmse_per_dim"])
    if share.sum() > 0:
        print("   归一化空间均方误差按维占比（训练集）：" + "  ".join(
            f"{n.split(' ')[0]}:{100 * x / share.sum():.0f}%" for n, x in zip(names, share)))
    if sc:
        p1 = np.load(sc["other"], allow_pickle=False)["preds"][:, 0, :3].astype(np.float64)
        for label, mask in (("训练集", ~np.isin(ep, m["info"]["val_episodes"])), ("留出集", np.isin(ep, m["info"]["val_episodes"]))):
            if not mask.any():
                continue
            tot = float(np.sum((p - g) ** 2, 1)[mask].mean()) / 3
            noise = float(np.sum((p - p1) ** 2, 1)[mask].mean()) / 6
            avg = np.linalg.norm((p + p1) / 2 - g, axis=1)[mask].mean()
            print(f"   {label}误差拆分：单次采样均方误差 {tot:.3f} mm²，其中采样随机性 {noise:.3f} mm²（占 {100 * noise / tot:.0f}%），"
                  f"模型稳定偏差 {tot - noise:.3f} mm²；两个种子的预测取平均后欧氏距离均值 {avg:.2f} mm")
