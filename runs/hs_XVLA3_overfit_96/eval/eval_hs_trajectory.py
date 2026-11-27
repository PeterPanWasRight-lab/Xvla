#!/usr/bin/env python3
"""在缓存数据集上逐帧做开环推理，对比「模型预测的动作轨迹」与「数据集里的实际动作轨迹」。

与 WebServer/infer_worker.py 的区别：
  - 对每条 episode 的**每一帧**都推理（不是只取几个 16 帧窗口），训练集 episode 也评；
  - 误差按物理量纲分开算（mm / ° / 夹爪计数），角度按圆周差算（数据里 rx 横跨 ±180°）；
  - 同时给出训练时的归一化量纲（损失看到的是这个）和三条不看模型的对照：
    抄 state / 原地不动 / 重复上一帧；
  - 出整条轨迹叠加图（episode 多时分页）、TCP 路径图、误差汇总图、训练曲线。

用法：
  .venv/bin/python eval_hs_trajectory.py --ckpt runs/<run>/latest.pt --cache runs/cache_xxx \
      --out runs/<run>/eval/final --device cuda:2 [--console-log runs/<run>/console.log] \
      [--episodes 0 6] [--per-page 7] [--no-plots] [--compare-preds 另一份preds.npz] [--seed 1] \
      [--delta-actions]   # 动作是每步增量（孔插入回放数据集）时加这个
  加 --plot-only 可复用 --out/preds.npz 重新出图，不跑推理。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

C_GT, C_PR, C_VAL, C_TRAIN, C_GRID, C_BASE = "#3B6BB5", "#D00000", "#3A8B3A", "#5B0DAD", "#EBEBEB", "#8A8A8A"


def dim_names(d: int) -> list[str]:
    """dual13 = 左臂位姿 6 + 左夹爪 + 右臂位姿 6；hs5 = x,y,z,rz + 夹爪（见 collector.py）。"""
    if d == 13:
        return ["x (mm)", "y (mm)", "z (mm)", "rz (°)", "ry (°)", "rx (°)", "左夹爪 (0–255)",
                "右 x (mm)", "右 y (mm)", "右 z (mm)", "右 rz (°)", "右 ry (°)", "右 rx (°)"]
    if d == 5:
        return ["x (mm)", "y (mm)", "z (mm)", "rz (°)", "夹爪 (0–255)"]
    if d == 4:   # 孔插入回放数据集：每步增量（配合 --delta-actions，Δrz 已换成度）
        return ["Δx (mm)", "Δy (mm)", "Δz (mm)", "Δrz (°)"]
    return [f"dim {k}" for k in range(d)]


def wrap180(x):
    return (x + 180.0) % 360.0 - 180.0


# ---------------------------------------------------------------- 推理
def run_inference(args) -> dict:
    import torch

    root = Path(args.root).resolve()
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "WebServer"))
    import train as T
    from infer_worker import load_model

    device = torch.device(args.device)
    model, ckpt, applied = load_model(Path(args.ckpt), device, use_ema=not args.no_ema)
    manifest = json.loads((Path(args.cache) / "manifest.json").read_text())
    arrays = T.open_arrays(args.cache, manifest)
    horizon, dim = model.config.horizon, model.config.action_dim
    frames = int(manifest["frames"])
    tok, norm = ckpt["tokenizer"], ckpt["norm"]
    all_eps = manifest["identity"]["episodes"]
    want = set(args.episodes or [])
    episodes = [e for e in all_eps if not want or e["episode_index"] in want]

    ends = np.empty(frames, np.int64)
    for ep in all_eps:
        ends[ep["offset"]:ep["offset"] + ep["length"]] = ep["offset"] + ep["length"] - 1
    preds = np.full((frames, horizon, dim), np.nan, np.float32)
    torch.manual_seed(args.seed)
    t0 = time.perf_counter()
    for ep in episodes:
        lo, n = ep["offset"], ep["length"]
        instr = torch.from_numpy(np.repeat(T.tokenize([ep["tasks"][0]], tok), args.batch, 0)).to(device)
        for s in range(lo, lo + n, args.batch):
            idx = np.arange(s, min(s + args.batch, lo + n))
            images = torch.from_numpy(np.ascontiguousarray(arrays["images"][idx])).to(device)
            state = T.normalize(torch.from_numpy(np.asarray(arrays["state"][idx], np.float32)).to(device),
                                norm["state"])
            with torch.no_grad(), T.autocast(device):
                out = model.sample(images, state, instr[:len(idx)], num_steps=args.flow_steps)
            preds[idx] = T.unnormalize(out.float().cpu(), norm["action"]).numpy()
        print(json.dumps(dict(episode=ep["episode_index"], frames=n,
                              elapsed_s=round(time.perf_counter() - t0, 1))), flush=True)

    # 数据集里的「未来 16 步」：训练时越界帧按最后一帧截断，这里保持同一口径
    idx = np.arange(frames)
    future = np.minimum(idx[:, None] + np.arange(horizon)[None, :], ends[idx][:, None])
    gt = np.asarray(arrays["actions"][future], np.float32)
    info = dict(ckpt=args.ckpt, cache=args.cache, ema=applied, flow_steps=args.flow_steps, seed=args.seed,
                horizon=horizon, action_dim=dim, step=int(ckpt.get("step") or -1), phase=ckpt.get("phase"),
                val_episodes=list(manifest.get("val_episodes") or []),
                tasks=list(manifest["identity"]["tasks"]),
                dataset=Path(manifest["identity"]["source"]).name, image_size=int(manifest["image_size"]),
                # 用权重自带的 norm（它训练时的归一化），不用缓存 manifest 里的——旧权重配新方案的缓存时两者不同
                norm_action_scale=[float(v) for v in norm["action"]["scale"]],
                wrap_dims=[k for k, v in enumerate(norm["action"].get("wrap_ref") or []) if v],
                lengths={int(e["episode_index"]): int(e["length"]) for e in all_eps},
                seconds=round(time.perf_counter() - t0, 1))
    return dict(preds=preds, gt=gt, episode=np.asarray(arrays["episode"]), frame=np.asarray(arrays["frame"]),
                state=np.asarray(arrays["state"], np.float32), info=info, episodes=episodes)


def deltas_to_degrees(bundle: dict) -> dict:
    """孔插入回放数据集的 Δrz 以弧度存（见 meta/cartesian_contract.json 的 rotation_action_units），
    换成度，误差才好读；归一化 scale 一起换，归一化空间的数字保持不变。"""
    k = 180.0 / np.pi
    bundle["gt"][..., 3] *= k
    bundle["preds"][..., 3] *= k
    bundle["info"]["norm_action_scale"][3] *= k
    return bundle


def state_copy_map(state, actions, angle, tol=1e-3):
    """逐个动作维找出 state 里与之逐帧相同的那一列：返回 {动作维: state 列或 None} 和各维最大残差。

    真机 collector 写的 action[t] 就是同一帧 state 里的位姿，所以「把 state 里那几列原样抄出来」
    是一条误差为 0 的对照：模型如果连这个都做不到，说明它没有用好 state。
    """
    mapping, residual = {}, {}
    for k in range(actions.shape[1]):
        best = (None, np.inf)
        for j in range(state.shape[1]):
            d = state[:, j] - actions[:, k]
            r = float(np.abs(wrap180(d) if angle[k] else d).max())
            if r < best[1]:
                best = (j, r)
        mapping[k] = best[0] if best[1] < tol else None
        residual[k] = best[1]
    return mapping, residual


# ---------------------------------------------------------------- 指标
def build(args, bundle: dict) -> dict:
    """整理成逐 episode 的结构 + 逐维误差 + 对照。返回可直接拿去画图/写 json 的字典。"""
    preds, gt, ep_arr, frame = bundle["preds"], bundle["gt"], bundle["episode"], bundle["frame"]
    info = bundle["info"]
    names = dim_names(info["action_dim"])
    dim = info["action_dim"]
    angle = np.array(["°" in n for n in names])
    fps = 20.0
    frames = len(ep_arr)
    idx = np.arange(frames)

    def diff(pred, truth):  # 角度按圆周差
        d = pred - truth
        d[..., angle] = wrap180(d[..., angle])
        return d

    first = diff(preds[:, 0, :], gt[:, 0, :])            # (N, D) 每帧首步误差
    chunk = diff(preds, gt)                              # (N, H, D)
    pos_idx = [k for k, n in enumerate(names) if "(mm)" in n][:3]
    grip_idx = [k for k, n in enumerate(names) if "夹爪" in n]
    left_ang = [k for k in range(dim) if angle[k]][:3]
    rest = [k for k in range(dim) if k not in pos_idx + grip_idx + left_ang]
    constant = [k for k in range(dim) if np.ptp(gt[:, 0, k]) < 1e-3]
    # 近似常数的维度（如没动的右臂，极差 < 1 mm）：指标里照算，画逐维曲线时剔除
    near_constant = [k for k in range(dim) if np.ptp(gt[:, 0, k]) < 1.0 and k not in pos_idx]
    rows, eps = [], []
    for ep in bundle["episodes"]:
        i, lo, n = ep["episode_index"], ep["offset"], ep["length"]
        sl = slice(lo, lo + n)
        p, g = preds[sl, 0, :], gt[sl, 0, :]
        e = first[sl]
        pos_err = np.linalg.norm(e[:, pos_idx], axis=1)
        held = i in info["val_episodes"]
        rows.append(dict(episode=i, frames=n, seconds=round(n / fps, 1), held_out=bool(held),
                         pos_mae=[round(float(v), 4) for v in np.abs(e[:, pos_idx]).mean(0)],
                         pos_euclid_mean=round(float(pos_err.mean()), 4),
                         pos_euclid_p95=round(float(np.quantile(pos_err, .95)), 4),
                         ori_mae=round(float(np.abs(e[:, left_ang]).mean()), 4) if left_ang else None,
                         ori_mae_per_axis=[round(float(v), 4) for v in np.abs(e[:, left_ang]).mean(0)] if left_ang else [],
                         grip_mae=round(float(np.abs(e[:, grip_idx]).mean()), 3) if grip_idx else None,
                         rest_mae=[round(float(v), 5) for v in np.abs(e[:, rest]).mean(0)] if rest else [],
                         gripper_max=float(g[:, grip_idx[0]].max()) if grip_idx else None))
        eps.append(dict(episode=i, held=held, t=np.arange(n) / fps, gt=g, pr=p, pos_err=pos_err))

    sel = np.isin(ep_arr, [r["episode"] for r in rows])
    tr = np.array([not r["held_out"] for r in rows])
    is_val = np.isin(ep_arr, info["val_episodes"])
    train_frames = sel & ~is_val                      # 真正参与过训练的帧
    val_frames = sel & is_val
    inner = frame > 0                                 # 每集第一帧没有「上一帧」
    by_ep_pos = np.array([r["pos_euclid_mean"] for r in rows])
    by_ep_ori = np.array([r["ori_mae"] for r in rows])
    by_ep_grip = np.array([r["grip_mae"] for r in rows])
    # 动作块每一步：逐轴 MAE 的均值 / 欧氏距离 p90。只评了留出 episode 时没有训练帧，留空。
    # 增量动作（--delta-actions）这里也按累计净位移算，和下面的 curves() 同口径
    view = chunk.cumsum(axis=1) if args.delta_actions else chunk
    has_train = bool(train_frames.any())
    step_pos = (np.abs(view[train_frames][:, :, pos_idx]).mean(axis=(0, 2)) if has_train
                else np.full(chunk.shape[1], np.nan))                                       # (H,)
    step_pos_p90 = (np.quantile(np.linalg.norm(view[train_frames][:, :, pos_idx], axis=-1), .9, axis=0)
                    if has_train else np.full(chunk.shape[1], np.nan))

    def curves(err_chunk, mask):
        """(N, H, D) 的误差 → 动作块每一步的欧氏距离（均值曲线, p90 曲线），只统计 mask 内的帧。

        增量动作（--delta-actions）每一步看的是从第 1 步累计到这一步的净位移误差，模型和对照都走这里，口径一致。
        """
        e = err_chunk.cumsum(axis=1) if args.delta_actions else err_chunk
        d = np.linalg.norm(e[..., pos_idx], axis=-1)[mask]
        return ([round(float(v), 4) for v in d.mean(0)],
                [round(float(v), 4) for v in np.quantile(d, .9, axis=0)])

    def euclid_stats(err_2d):
        d = np.linalg.norm(err_2d[:, pos_idx], axis=1)
        return dict(mean=round(float(d.mean()), 4), p95=round(float(np.quantile(d, .95)), 4))

    scale = np.asarray(info.get("norm_action_scale") or [], np.float64)

    def norm_dims(mask):
        """逐维误差换算到训练时的归一化空间（每维除以自己的 q01–q99 半宽）。"""
        if not mask.any() or len(scale) != dim:
            return [], []
        e = first[mask].astype(np.float64)
        return ([round(float(v), 4) for v in np.abs(e).mean(0) / scale],
                [round(float(v), 4) for v in np.sqrt((e ** 2).mean(0)) / scale])

    # ---- 对照（都不看模型）--------------------------------------------------------
    cur = gt[:, 0, :]
    prev = cur[np.maximum(idx - 1, 0)].copy()
    prev[~inner] = np.nan
    # 原地不动：绝对位姿动作 = 16 步全是当前位姿；增量动作 = 16 步的增量全是 0
    hold_chunk = diff(np.zeros_like(gt), gt) if args.delta_actions else diff(gt, cur[:, None, :])
    prev_chunk = diff(gt, prev[:, None, :])           # 重复上一帧：16 步全是上一帧位姿
    baselines = dict(state_copy=None, splits={})
    for split, mask in (("train", train_frames), ("held_out", val_frames)):
        if not mask.any():
            baselines["splits"][split] = None
            continue
        m_in = mask & inner
        baselines["splits"][split] = dict(
            hold=dict(chunk_step_pos_mean=curves(hold_chunk, mask)[0],
                      chunk_step_pos_p90=curves(hold_chunk, mask)[1]),
            prev=dict(frames=int(m_in.sum()), **euclid_stats(prev_chunk[m_in][:, 0, :]),
                      chunk_step_pos_mean=curves(prev_chunk, m_in)[0],
                      chunk_step_pos_p90=curves(prev_chunk, m_in)[1]))
    if bundle.get("state") is not None:
        copy_map, copy_res = state_copy_map(bundle["state"], cur, angle)
        mapped = [k for k, j in copy_map.items() if j is not None]
        c_err = bundle["state"][:, [copy_map[k] for k in mapped]] - cur[:, mapped]
        c_err[:, angle[mapped]] = wrap180(c_err[:, angle[mapped]])
        cols = [mapped.index(k) for k in pos_idx if k in mapped]
        baselines["state_copy"] = dict(
            action_dim_to_state_dim={int(k): (None if j is None else int(j)) for k, j in copy_map.items()},
            max_residual=[round(float(v), 6) for v in copy_res.values()],
            unmapped_dims=[k for k in range(dim) if k not in mapped],
            # 抄出来的位姿与动作的最大差（mm）：数据里动作本来就等于同一帧 state 的位姿，应为 0
            pos_max_abs=(round(float(np.linalg.norm(c_err[:, cols], axis=1).max()), 6)
                         if len(cols) == len(pos_idx) else None))

    # ---- 预测的逐帧步长、与实际轨迹的错位 ------------------------------------------
    pr_cur = preds[:, 0, :]
    pr_prev = pr_cur[np.maximum(idx - 1, 0)]
    gt_step = np.linalg.norm((cur - prev)[:, pos_idx], axis=1)
    pr_step = np.linalg.norm((pr_cur - pr_prev)[:, pos_idx], axis=1)

    def jitter(mask):
        m = mask & inner
        g, p = gt_step[m], pr_step[m]
        if not len(g):
            return None
        return dict(frames=int(len(g)), gt_mean=round(float(g.mean()), 4), gt_median=round(float(np.median(g)), 4),
                    pr_mean=round(float(p.mean()), 4), pr_median=round(float(np.median(p)), 4),
                    gt_still_frac=round(float((g < 1e-3).mean()), 4))   # 实际位姿一帧都没动的比例

    # 预测与「实际轨迹第 t+s 帧」比，哪一帧最贴近：正 = 预测超前，负 = 滞后
    starts = np.r_[0, np.flatnonzero(np.diff(ep_arr)) + 1]
    lengths = np.diff(np.r_[starts, frames])
    t_rel, length_of = idx - np.repeat(starts, lengths), np.repeat(lengths, lengths)
    lag = {}
    for s in ([] if args.delta_actions else range(-args.lag, args.lag + 1)):   # 增量动作没有「对应第几帧」一说
        ok = train_frames & (t_rel + s >= 0) & (t_rel + s < length_of)
        shifted = gt[np.clip(idx + s, 0, frames - 1), 0, :]
        lag[s] = (round(float(np.linalg.norm(diff(pr_cur[ok], shifted[ok])[:, pos_idx], axis=1).mean()), 4)
                  if ok.any() else None)

    metrics = dict(
        info=info, dim_names=names, angle_dims=np.flatnonzero(angle).tolist(), constant_dims=constant,
        delta_actions=bool(args.delta_actions),
        near_constant_dims=near_constant,
        position_dims=pos_idx, gripper_dims=grip_idx, orientation_dims=left_ang, other_dims=rest,
        episodes=rows,
        baselines=baselines,
        train=dict(episodes=int(tr.sum()), frames=int(train_frames.sum()),
                   pos_euclid_mean=round(float(by_ep_pos[tr].mean()), 4) if has_train else None,
                   pos_mae_per_dim=([round(float(v), 4) for v in np.abs(first[train_frames][:, pos_idx]).mean(0)]
                                    if has_train else []),
                   ori_mae=round(float(by_ep_ori[tr].mean()), 4) if left_ang and has_train else None,
                   ori_mae_per_axis=([round(float(v), 4) for v in np.abs(first[train_frames][:, left_ang]).mean(0)]
                                     if left_ang and has_train else []),
                   grip_mae=round(float(by_ep_grip[tr].mean()), 3) if grip_idx and has_train else None,
                   chunk_step_pos_mae=[round(float(v), 4) for v in step_pos],
                   chunk_step_pos_p90=[round(float(v), 4) for v in step_pos_p90],
                   **(dict(chunk_step_pos_mean=curves(chunk, train_frames)[0],
                           chunk_step_pos_euclid_mean=euclid_stats(first[train_frames])["mean"],
                           chunk_step_pos_euclid_p95=euclid_stats(first[train_frames])["p95"]) if has_train
                     else dict(chunk_step_pos_mean=[], chunk_step_pos_euclid_mean=None,
                               chunk_step_pos_euclid_p95=None)),
                   norm_mae_per_dim=norm_dims(train_frames)[0], norm_rmse_per_dim=norm_dims(train_frames)[1],
                   jitter=jitter(train_frames), lag=lag),
        held_out=None if not val_frames.any() else dict(
            episodes=[r["episode"] for r in rows if r["held_out"]], frames=int(val_frames.sum()),
            pos_euclid_mean=round(float(by_ep_pos[~tr].mean()), 4),
            pos_euclid_p95=euclid_stats(first[val_frames])["p95"],
            pos_mae_per_dim=[round(float(v), 4) for v in np.abs(first[val_frames][:, pos_idx]).mean(0)],
            ori_mae=round(float(by_ep_ori[~tr].mean()), 4) if left_ang else None,
            ori_mae_per_axis=([round(float(v), 4) for v in np.abs(first[val_frames][:, left_ang]).mean(0)]
                              if left_ang else []),
            grip_mae=round(float(by_ep_grip[~tr].mean()), 3) if grip_idx else None,
            chunk_step_pos_mean=curves(chunk, val_frames)[0],
            norm_mae_per_dim=norm_dims(val_frames)[0], norm_rmse_per_dim=norm_dims(val_frames)[1],
            jitter=jitter(val_frames), lag=None),
    )
    return dict(metrics=metrics, eps=eps, step_pos=step_pos, step_pos_p90=step_pos_p90)


def compare_preds(bundle: dict, other: Path) -> dict:
    """同一权重换一个随机种子采样的两份预测，彼此差多少 = 采样随机性有多大（与「预测 vs 实际」分开看）。"""
    z = np.load(other, allow_pickle=False)
    q, o_info = z["preds"][:, 0, :], json.loads(str(z["info"]))
    p = bundle["preds"][:, 0, :]
    names = dim_names(bundle["info"]["action_dim"])
    angle = np.array(["°" in n for n in names])
    d = q - p
    d[..., angle] = wrap180(d[..., angle])
    valid = ~np.isnan(p).any(1) & ~np.isnan(q).any(1)
    pos = [k for k, n in enumerate(names) if "(mm)" in n][:3]
    dist = np.linalg.norm(d[:, pos], axis=1)[valid]
    return dict(other=str(other), other_seed=o_info.get("seed"), this_seed=bundle["info"]["seed"],
                frames=int(valid.sum()), pos_euclid_mean=round(float(dist.mean()), 4),
                pos_euclid_p95=round(float(np.quantile(dist, .95)), 4),
                per_dim_mae=[round(float(v), 4) for v in np.abs(d[valid]).mean(0)])


# ---------------------------------------------------------------- 画图
def setup_fonts():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    have = {f.name for f in fm.fontManager.ttflist}
    cjk = [n for n in ("Noto Sans CJK SC", "Noto Sans CJK JP", "Noto Sans CJK HK", "Droid Sans Fallback",
                       "PingFang SC", "Heiti SC", "Arial Unicode MS") if n in have]
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [*cjk, "DejaVu Sans"], "axes.unicode_minus": False,
        "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 10, "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5, "legend.fontsize": 9, "axes.linewidth": 0.9,
        "xtick.direction": "out", "ytick.direction": "out", "savefig.dpi": 300, "figure.dpi": 110,
    })
    return plt


def ep_title(r) -> tuple[str, str]:
    """列标题：第一行 episode 编号与时长；第二行备注（留出验证 / 夹爪情况），没有则为空。

    夹爪是 0–255 的位置值：抓着东西时闭不到底（120–160 也算抓取），所以只有基本没动过
    （最大 < 20）才叫「未闭合」。
    """
    tag = "留出验证（未参与训练）" if r["held_out"] else ""
    g = r.get("gripper_max")
    note = tag or ("" if g is None else ("夹爪未闭合" if g < 20 else f"夹爪最大 {g:.0f}"))
    return f"ep{r['episode']} · {r['seconds']:.0f} s", note


def pages(n: int, per_page: int) -> list[slice]:
    if per_page <= 0 or per_page >= n:
        return [slice(0, n)]
    return [slice(s, min(s + per_page, n)) for s in range(0, n, per_page)]


def page_name(name: str, p: int, count: int) -> str:
    if count == 1:
        return name
    stem, ext = name.rsplit(".", 1)
    return f"{stem}_p{p + 1}.{ext}"


def _draw_trajectories(plt, eps, rows, m, out: Path, dims: list[int], name: str, suptitle: str, with_error_row: bool):
    from matplotlib.ticker import MaxNLocator
    n = len(eps)
    names = m["dim_names"]
    heights = [1] * len(dims) + ([0.62] if with_error_row else [])
    fig, axes = plt.subplots(len(heights), n, figsize=(1.95 * n + 1.2, 1.55 * len(dims) + 1.6), squeeze=False,
                             gridspec_kw=dict(height_ratios=heights, hspace=0.2, wspace=0.44))
    for j, (e, r) in enumerate(zip(eps, rows)):
        title, note = ep_title(r)
        for i, k in enumerate(dims):
            ax = axes[i, j]
            g, p = e["gt"][:, k], e["pr"][:, k]
            if k in m["angle_dims"]:  # 展示时解开 ±180° 翻转，误差仍按圆周差算
                g, p = np.degrees(np.unwrap(np.radians(g))), np.degrees(np.unwrap(np.radians(p)))
            ax.plot(e["t"], g, color=C_GT, lw=2.6, alpha=.42, solid_capstyle="round")
            ax.plot(e["t"], p, color=C_PR, lw=.85)
            ax.set_xlim(e["t"][0], e["t"][-1])
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.xaxis.set_major_locator(MaxNLocator(4))
            mae = np.abs(wrap180(e["pr"][:, k] - e["gt"][:, k])) if k in m["angle_dims"] else np.abs(p - g)
            ax.text(.97, .07, f"MAE {mae.mean():.2f}", transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=7, color=C_PR, bbox=dict(fc="white", ec="none", alpha=.75, pad=1.1))
            if i == 0:
                ax.set_title(title + (f"\n{note}" if note else ""), fontsize=8.4, linespacing=1.3,
                             color=C_PR if r["held_out"] else "black")
            if j == 0:
                ax.set_ylabel(names[k], fontsize=8.5)
            if i == len(dims) - 1 and not with_error_row:
                ax.set_xlabel("时间 (s)", fontsize=8)
        if with_error_row:
            ax = axes[len(dims), j]
            ax.plot(e["t"], e["pos_err"], color=C_PR, lw=.8)
            ax.set_xlim(e["t"][0], e["t"][-1])
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.set_xlabel("时间 (s)", fontsize=8)
            if j == 0:
                ax.set_ylabel("位置误差 (mm)", fontsize=8.5)
    h = [plt.Line2D([], [], color=C_GT, lw=3, alpha=.45), plt.Line2D([], [], color=C_PR, lw=1)]
    fig.legend(h, ["数据集实际动作", "模型预测（开环，逐帧取动作块第 1 步）"], loc="upper right",
               bbox_to_anchor=(.995, .993), frameon=False)
    fig.suptitle(suptitle, fontsize=10.5, y=.995, va="top", x=.006, ha="left")
    fig.subplots_adjust(left=.05, right=.995, bottom=.07, top=.84)
    fig.savefig(out / name)
    plt.close(fig)


def fig_trajectories(plt, data, out: Path, dims: list[int], name: str, suptitle: str, with_error_row: bool,
                     per_page: int = 0):
    parts = pages(len(data["eps"]), per_page)
    for p, sl in enumerate(parts):
        _draw_trajectories(plt, data["eps"][sl], data["metrics"]["episodes"][sl], data["metrics"], out, dims,
                           page_name(name, p, len(parts)), suptitle, with_error_row)


def _draw_path_2d(plt, eps, rows, out: Path, name: str, suptitle: str):
    """左臂 TCP 路径的两张正交投影：俯视 (x–y) 与侧视 (x–z)。"""
    from matplotlib.ticker import MaxNLocator
    n = len(eps)
    views = (("俯视  x–y", 0, 1), ("侧视  x–z", 0, 2))
    fig, axes = plt.subplots(2, n, figsize=(1.95 * n + 1.2, 4.9), squeeze=False,
                             gridspec_kw=dict(hspace=.22, wspace=.44))
    for j, (e, r) in enumerate(zip(eps, rows)):
        title, note = ep_title(r)
        for i, (_, h_axis, v_axis) in enumerate(views):
            ax = axes[i, j]
            ax.plot(e["gt"][:, h_axis], e["gt"][:, v_axis], color=C_GT, lw=2.8, alpha=.42, solid_capstyle="round")
            ax.plot(e["pr"][:, h_axis], e["pr"][:, v_axis], color=C_PR, lw=.7)
            ax.scatter(*e["gt"][0, [h_axis, v_axis]], color=C_VAL, s=17, zorder=3)
            ax.scatter(*e["gt"][-1, [h_axis, v_axis]], color="black", marker="s", s=13, zorder=3)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.grid(color=C_GRID, ls="--", lw=.6)
            ax.set_axisbelow(True)
            if i == 0:
                ax.set_title(title + (f"\n{note}" if note else ""), fontsize=8.4, linespacing=1.3,
                             color=C_PR if r["held_out"] else "black")
            if j == 0:
                ax.set_ylabel("y (mm)" if i == 0 else "z (mm)", fontsize=8.5)
            if i == 1:
                ax.set_xlabel("x (mm)", fontsize=8)
    h = [plt.Line2D([], [], color=C_GT, lw=3, alpha=.45), plt.Line2D([], [], color=C_PR, lw=1),
         plt.Line2D([], [], color=C_VAL, marker="o", ls=""), plt.Line2D([], [], color="black", marker="s", ls="")]
    fig.legend(h, ["数据集实际轨迹", "模型预测轨迹", "起点", "终点"], loc="upper right", ncol=4,
               bbox_to_anchor=(.995, .993), frameon=False)
    fig.suptitle(suptitle, fontsize=10.5, y=.995, va="top", x=.006, ha="left")
    fig.subplots_adjust(left=.05, right=.995, bottom=.09, top=.82)
    fig.savefig(out / name)
    plt.close(fig)


def fig_path_2d(plt, data, out: Path, suptitle: str, per_page: int = 0):
    parts = pages(len(data["eps"]), per_page)
    for p, sl in enumerate(parts):
        _draw_path_2d(plt, data["eps"][sl], data["metrics"]["episodes"][sl], out,
                      page_name("tcp_path_2d.png", p, len(parts)), suptitle)


def fig_path_3d(plt, data, out: Path, suptitle: str):
    from matplotlib.ticker import MaxNLocator
    eps, rows = data["eps"], data["metrics"]["episodes"]
    n = len(eps)
    cols = min(n, 6)
    rws = -(-n // cols)
    fig = plt.figure(figsize=(2.45 * cols + 1.2, 2.5 * rws + 1.0))
    xyz = np.concatenate([e["gt"][:, :3] for e in eps])
    aspect = tuple(float(max(v, 1.0)) for v in xyz.max(0) - xyz.min(0))
    for j, (e, r) in enumerate(zip(eps, rows)):
        ax = fig.add_subplot(rws, cols, j + 1, projection="3d")
        for arr, color, lw, z in ((e["gt"], C_GT, 2.6, 1), (e["pr"], C_PR, .8, 2)):
            ax.plot(arr[:, 0], arr[:, 1], arr[:, 2], color=color, lw=lw, alpha=.9 if z == 1 else 1, zorder=z)
        ax.scatter(*e["gt"][0, :3], color=C_VAL, s=16, depthshade=False, label="起点")
        ax.scatter(*e["gt"][-1, :3], color="black", marker="s", s=14, depthshade=False, label="终点")
        title, _ = ep_title(r)
        ax.set_title(f"{title} · 位置误差 {r['pos_euclid_mean']:.2f} mm", fontsize=7.8,
                     color=C_PR if r["held_out"] else "black", pad=-2)
        ax.set_box_aspect(aspect)
        ax.view_init(elev=24, azim=-58)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):   # 刻度少了才不糊
            axis.set_major_locator(MaxNLocator(3))
        ax.tick_params(labelsize=5.5, pad=-2)
        ax.set_xlabel("x (mm)", fontsize=6.5, labelpad=-9)
        if j % cols == 0:
            ax.set_ylabel("y (mm)", fontsize=6.5, labelpad=-7)
            ax.set_zlabel("z (mm)", fontsize=6.5, labelpad=-9)
        else:
            ax.set_ylabel("")
            ax.set_zlabel("")
        for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
            pane.pane.set_facecolor("#F4F4F4")
            pane.pane.set_edgecolor("#DDDDDD")
            try:
                pane._axinfo["grid"].update(color="#DDDDDD", linewidth=.4)
            except (AttributeError, KeyError):
                pass
    h = [plt.Line2D([], [], color=C_GT, lw=3), plt.Line2D([], [], color=C_PR, lw=1),
         plt.Line2D([], [], color=C_VAL, marker="o", ls=""), plt.Line2D([], [], color="black", marker="s", ls="")]
    fig.legend(h, ["数据集实际轨迹", "模型预测轨迹", "起点", "终点"], loc="upper right", ncol=4,
               bbox_to_anchor=(.995, .993), frameon=False)
    fig.suptitle(suptitle, fontsize=10.5, y=.995, va="top", x=.006, ha="left")
    fig.subplots_adjust(left=0, right=1, bottom=.02, top=.92 if rws > 1 else .78, wspace=-.05, hspace=.04)
    fig.savefig(out / "tcp_path_3d.png")
    plt.close(fig)


def _bars(ax, labels, values, colors, fmt, unit, hatch=None):
    x = np.arange(len(labels))
    ax.bar(x, values, color=colors, width=.66, edgecolor="white", linewidth=.9, hatch=hatch, zorder=2)
    top = max(values) if len(values) else 1
    for xi, v in zip(x, values):
        ax.text(xi, v + .02 * top, fmt.format(v), ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, top * 1.22 if top > 0 else 1)
    ax.set_ylabel(unit, fontsize=9)
    ax.grid(axis="y", color=C_GRID, ls="--", lw=.7, zorder=0)
    for side, sp in ax.spines.items():
        sp.set_visible(side in ("left", "bottom"))
        sp.set_color("#333333")


def fig_errors(plt, data, out: Path, suptitle: str):
    m, rows = data["metrics"], data["metrics"]["episodes"]
    tr, ho, bl = m["train"], m["held_out"], m["baselines"]
    base = bl["splits"].get("train")
    names = m["dim_names"]
    # 增量动作：首步误差是「每步增量」的误差，动作块看「累计净位移」；绝对位姿动作：位置误差 / 对未来各步的误差
    what = ("每步增量误差", "累计净位移误差") if m.get("delta_actions") else ("位置误差", "误差")
    hold_label = "对照：增量为 0" if m.get("delta_actions") else "对照：原地不动"
    fig = plt.figure(figsize=(15.5, 12.6))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1], hspace=.5, wspace=.28)
    labels = [f"ep{r['episode']}" for r in rows]
    held = [r["held_out"] for r in rows]

    ax = fig.add_subplot(gs[0, 0:2])
    vals = [r["pos_euclid_mean"] for r in rows]
    _bars(ax, labels, vals, [C_PR if h else "#A9C3E8" for h in held], "{:.2f}", what[0] + " (mm)")
    for bar, h in zip(ax.patches, held):
        if h:
            bar.set_hatch("////")
    if base:
        ax.axhline(base["prev"]["mean"], color=C_VAL, ls=":", lw=1.4, zorder=3)
        ax.text(len(labels) - .4, base["prev"]["mean"], " 对照：重复上一帧 ", color=C_VAL, fontsize=7.5,
                va="bottom", ha="right")
    ax.set_title("逐 episode：左臂 TCP " + what[0] + "（欧氏距离均值）\n红色斜线 = 留出验证（未参与训练）", fontsize=9.5)
    ax.tick_params(axis="x", labelsize=8)

    ax = fig.add_subplot(gs[0, 2])
    steps = np.arange(1, len(tr["chunk_step_pos_mean"]) + 1)
    mean, p90 = np.array(tr["chunk_step_pos_mean"]), np.array(tr["chunk_step_pos_p90"])
    if base:
        ax.plot(steps, base["hold"]["chunk_step_pos_mean"], color=C_BASE, lw=1.6, ls="--", label=hold_label)
        ax.plot(steps, base["prev"]["chunk_step_pos_mean"], color=C_VAL, lw=1.6, ls=":", label="对照：重复上一帧")
    ax.fill_between(steps, mean, p90, color=C_GT, alpha=.18, label="模型：均值 → p90")
    ax.plot(steps, mean, color=C_GT, lw=2, marker="o", ms=3.4, label="模型：均值")
    ax.set_xlabel("动作块内第几步（每步 50 ms）")
    ax.set_ylabel(what[1] + " (mm)")
    ax.set_title(what[1] + " vs 预测步数（训练 episode）", fontsize=9.5)
    ax.set_xticks(steps)
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    groups = [("位置各维 MAE", m["position_dims"], "mm"), ("姿态各维 MAE（圆周差）", m["orientation_dims"], "°"),
              ("夹爪及其余维度 MAE", m["gripper_dims"] + m["other_dims"], "计数 / mm / °")]
    for col, (title, dims, unit) in enumerate(groups):
        ax = fig.add_subplot(gs[1, col])
        if not dims:
            ax.axis("off")
            continue
        vals = []
        for k in dims:
            v = np.mean([np.mean(np.abs(wrap180(e["pr"][:, k] - e["gt"][:, k]) if k in m["angle_dims"]
                                      else e["pr"][:, k] - e["gt"][:, k])) for e in data["eps"]])
            vals.append(float(v))
        _bars(ax, [names[k].replace(" (", "\n(") for k in dims], vals, ["#A9C3E8"] * len(dims),
               "{:.3f}" if max(vals) < 1 else "{:.2f}", unit)
        ax.set_title(f"{title}（全部评估 episode）", fontsize=9.5)
        ax.tick_params(axis="x", labelsize=7.4)

    # 归一化空间：训练时每个维度先除以自己的 q01–q99 半宽再算损失，所以这里才是损失「看到」的误差
    ax = fig.add_subplot(gs[2, 0:2])
    if tr["norm_mae_per_dim"]:
        x = np.arange(len(names))
        ax.bar(x - .2, tr["norm_mae_per_dim"], width=.38, color="#A9C3E8", label="训练 episode")
        if ho and ho["norm_mae_per_dim"]:
            ax.bar(x + .2, ho["norm_mae_per_dim"], width=.38, color=C_PR, label="留出 episode")
        ax.set_yscale("log")
        low = min(tr["norm_mae_per_dim"])
        ax.set_ylim(low / 4, None)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    else:
        ax.text(.5, .5, "缓存 manifest 里没有归一化 scale，无法换算", ha="center", va="center", transform=ax.transAxes)
    ax.set_xticks(np.arange(len(names)), [n.replace(" (", "\n(") for n in names], fontsize=7.4)
    ax.set_ylabel("MAE（归一化空间，对数轴）", fontsize=9)
    ax.set_title("同一份误差换算到训练时的归一化空间：每维除以自己的 q01–q99 半宽\n"
                 "（半宽很小的维度——比如没动的右臂——在这里被放大）", fontsize=9.5)
    ax.grid(axis="y", color=C_GRID, ls="--", lw=.7, zorder=0)

    ax = fig.add_subplot(gs[2, 2])
    jit = tr["jitter"]
    if jit:
        vals = [jit["gt_mean"], jit["gt_median"], jit["pr_mean"], jit["pr_median"]]
        _bars(ax, ["实际\n均值", "实际\n中位数", "预测\n均值", "预测\n中位数"], vals,
              [C_GT, C_GT, C_PR, C_PR], "{:.3f}" if max(vals) < 1 else "{:.2f}", "mm")
    ax.set_title(("相邻两帧增量之差" if m.get("delta_actions") else "逐帧步长：相邻两帧位姿移动的距离")
                 + "（训练 episode）", fontsize=9.5)

    fig.suptitle(suptitle, fontsize=11, y=.988)
    fig.subplots_adjust(left=.055, right=.985, bottom=.075, top=.93)
    fig.savefig(out / "errors.png")
    plt.close(fig)


def fig_training(plt, log: Path, out: Path, suptitle: str, step_offset: int = 0):
    rows, vals = [], []
    for line in log.read_text(errors="replace").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "loss" in row and "phase" in row:
            rows.append(row)
        elif "val_loss" in row:
            vals.append(row)
    if not rows:
        return False
    distill = [(r["step"], r["loss"]) for r in rows if r["phase"] == "distill"]
    train = [(r["step"] + step_offset, r["loss"]) for r in rows if r["phase"] == "train"]
    valid = [(v["step"] + step_offset, v["val_loss"]) for v in vals]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 4.2), gridspec_kw=dict(width_ratios=[1, 1.75], wspace=.22))
    if distill:
        a.plot(*zip(*distill), color=C_VAL, lw=1.8)
        a.set_title("视觉蒸馏损失（SigLIP → 小 ViT）", fontsize=10)
        a.set_xlabel("蒸馏步数")
    b.plot(*zip(*train), color=C_TRAIN, lw=1.6, label="训练损失（flow matching MSE，归一化空间）")
    if valid:
        b.plot(*zip(*valid), color=C_PR, lw=1.6, ls="--", marker="o", ms=2.8, label="验证损失（留出 episode）")
    b.set_yscale("log")
    b.set_xlabel("训练步数" if step_offset else "步数")
    b.set_ylabel("损失（对数轴）")
    b.set_title("动作头训练 / 验证损失", fontsize=10)
    b.legend(frameon=True, fontsize=8, loc="lower left")
    for ax in (a, b):
        ax.tick_params(direction="out", length=4, width=.8)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(1.0)
    fig.suptitle(suptitle, fontsize=11)
    fig.subplots_adjust(left=.07, right=.985, bottom=.13, top=.86)
    fig.savefig(out / "training_curves.png")
    plt.close(fig)
    return True


# ---------------------------------------------------------------- 入口
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--root", default="/home/gm/data/Xvla")
    ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--flow-steps", type=int, default=10)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-ema", action="store_true")
    ap.add_argument("--episodes", type=int, nargs="*", help="只评这些 episode（默认全部）")
    ap.add_argument("--console-log", help="训练 console.log，给了就画训练曲线")
    ap.add_argument("--title", default="microVLA 在数据集上的开环推理 vs 数据集实际动作")
    ap.add_argument("--plot-only", action="store_true", help="复用 --out/preds.npz，不跑推理")
    ap.add_argument("--no-plots", action="store_true", help="只算指标，不出图")
    ap.add_argument("--per-page", type=int, default=0, help="逐 episode 的图每页放几条（0 = 全部放一张）")
    ap.add_argument("--lag", type=int, default=4, help="预测与实际轨迹错位检查的范围（帧）")
    ap.add_argument("--delta-actions", action="store_true",
                    help="动作是每步增量（孔插入回放数据集）：动作块看累计净位移误差，不出路径图")
    ap.add_argument("--compare-preds", help="另一份 preds.npz（通常只是 --seed 不同），统计两份预测的差")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    npz = out / "preds.npz"
    if args.plot_only and npz.exists():
        z = np.load(npz, allow_pickle=False)
        bundle = dict(preds=z["preds"], gt=z["gt"], episode=z["episode"], frame=z["frame"], info=json.loads(str(z["info"])),
                      state=z["state"] if "state" in z.files else None)
        manifest = json.loads((Path(args.cache) / "manifest.json").read_text())
        want = set(args.episodes or [])
        bundle["episodes"] = [e for e in manifest["identity"]["episodes"]
                              if not want or e["episode_index"] in want]
    else:
        bundle = run_inference(args)
        np.savez_compressed(npz, preds=bundle["preds"], gt=bundle["gt"], episode=bundle["episode"],
                            frame=bundle["frame"], state=bundle["state"], info=json.dumps(bundle["info"]))
    if args.delta_actions:
        bundle = deltas_to_degrees(bundle)
    data = build(args, bundle)
    metrics = data["metrics"]
    if args.compare_preds:
        metrics["seed_comparison"] = compare_preds(bundle, Path(args.compare_preds))
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2))
    with (out / "per_episode.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode", "frames", "seconds", "held_out", "pos_euclid_mean_mm", "pos_euclid_p95_mm",
                    "x_mae_mm", "y_mae_mm", "z_mae_mm", "ori_mae_deg", "grip_mae", "gripper_max"])
        for r in metrics["episodes"]:
            w.writerow([r["episode"], r["frames"], r["seconds"], int(r["held_out"]), r["pos_euclid_mean"],
                        r["pos_euclid_p95"], *r["pos_mae"], r["ori_mae"], r["grip_mae"], r["gripper_max"]])
    if not args.no_plots:
        plt = setup_fonts()
        info = metrics["info"]
        tag = (f"{Path(args.ckpt).name}（{info['phase']} 第 {info['step']} 步，EMA {info['ema']}，采样种子 {info['seed']}）"
               if info["step"] >= 0 else Path(args.ckpt).name)
        dataset = info.get("dataset", "?")
        if len(dataset) > 30:   # 数据集名太长会顶到图右上角的图例
            dataset = dataset[:29] + "…"
        sub = (f"数据集 {dataset} · 任务 “{info['tasks'][0]}” · {info.get('image_size', '?')} px"
               f" · 动作块 {info['horizon']} 步 · {tag}")
        skip = metrics["position_dims"] + metrics["constant_dims"] + metrics["near_constant_dims"]
        pos, other = metrics["position_dims"], [k for k in range(info["action_dim"]) if k not in skip]
        fig_trajectories(plt, data, out, pos, "traj_position.png", args.title + " — 左臂 TCP 位置\n" + sub, True,
                         args.per_page)
        if other:
            fig_trajectories(plt, data, out, other, "traj_other.png", args.title + " — 夹爪与姿态\n" + sub, False,
                             args.per_page)
        if not args.delta_actions:
            fig_path_2d(plt, data, out, args.title + " — 左臂 TCP 路径（二维投影）\n" + sub, args.per_page)
            fig_path_3d(plt, data, out, args.title + " — 左臂 TCP 三维路径\n" + sub)
        fig_errors(plt, data, out, "误差汇总\n" + sub)
        if args.console_log and Path(args.console_log).exists():
            fig_training(plt, Path(args.console_log), out, "训练过程\n" + Path(args.console_log).parent.name)

    tr, ho = metrics["train"], metrics["held_out"]
    print(json.dumps(dict(
        ckpt=args.ckpt, step=metrics["info"]["step"], phase=metrics["info"]["phase"], ema=metrics["info"]["ema"],
        seed=metrics["info"]["seed"],
        train_episodes=tr["episodes"], train_frames=tr["frames"],
        train_pos_err_mm=tr["pos_euclid_mean"], train_pos_euclid_frame_mean=tr["chunk_step_pos_euclid_mean"],
        train_pos_mae_per_dim=tr["pos_mae_per_dim"],
        train_ori_err_deg=tr["ori_mae"], train_ori_per_axis=tr["ori_mae_per_axis"], train_grip_err=tr["grip_mae"],
        train_chunk_step1_mm=tr["chunk_step_pos_mae"][0], train_chunk_step16_mm=tr["chunk_step_pos_mae"][-1],
        train_chunk_euclid_mean=tr["chunk_step_pos_mean"],
        train_norm_mae_per_dim=tr["norm_mae_per_dim"], train_jitter=tr["jitter"], train_lag=tr["lag"],
        held_out=ho, baselines=metrics["baselines"], seed_comparison=metrics.get("seed_comparison"),
        per_episode={f"ep{r['episode']}": dict(held=r["held_out"], n=r["frames"], pos_mm=r["pos_euclid_mean"],
                                               ori_deg=r["ori_mae"], grip=r["grip_mae"], gmax=r["gripper_max"])
                     for r in metrics["episodes"]},
        constant_dims=metrics["constant_dims"]), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
