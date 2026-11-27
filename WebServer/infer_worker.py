#!/usr/bin/env python3
"""推理 worker：加载 checkpoint，在缓存数据集上做开环动作块预测。

由 WebServer/inference.py 拉起、落盘日志，输出约定（stdout 逐行 JSON）：
    {"phase":"infer","done":12,"total":60,"window_mean_l2":0.031,...}
    {"phase":"infer","done":60,"total":60,"summary":{...}}   # 结束行

产物写在 --out 目录：
    summary.json   指标汇总（逐 episode / 逐步 / 逐维误差）
    overview.png   平均误差随预测步数的曲线（全部窗口聚合）
    w<N>.png       单窗口：预测 vs 真值逐维对比
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import train as T  # noqa: E402  （train.py 模块级只有常量与函数定义，导入安全）


def load_model(ckpt_path: Path, device: torch.device, use_ema: bool = True):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = T.Config(**ckpt["config"])
    model = T.MicroVLA(config)
    model.load_state_dict(ckpt["model"])
    applied = "raw"
    if use_ema and ckpt.get("ema"):
        sd = model.state_dict()
        used = 0
        for name, value in ckpt["ema"].items():
            if name in sd:
                sd[name] = value
                used += 1
        model.load_state_dict(sd)
        applied = f"ema({used})"
    model.eval().to(device)
    return model, ckpt, applied


def pick_windows(manifest: dict, arrays: dict, horizon: int, n_episodes: int,
                 per_episode: int = 8, prefer_val: bool = True):
    """选 (episode, 起点) 窗口：优先验证集 episode，每集均匀取起点，保证不越集。"""
    identity = manifest["identity"]
    episodes = {ep["episode_index"]: ep for ep in identity["episodes"]}
    val_eps = [e for e in (manifest.get("val_episodes") or []) if e in episodes]
    all_eps = sorted(episodes)
    chosen = val_eps[:n_episodes] if (prefer_val and val_eps) else all_eps[-n_episodes:]
    windows, meta = [], []
    for ep in chosen:
        rec = episodes[ep]
        offset, length = rec["offset"], rec["length"]
        if length < horizon:
            continue
        usable = max(1, length - horizon)
        count = max(1, min(per_episode, usable))
        for i in range(count):
            start = offset + (i * (usable - 1)) // max(1, count - 1) if count > 1 else offset
            start = min(start, offset + length - horizon)
            windows.append(start)
            meta.append({"episode": int(ep), "frame": int(start - offset),
                         "task": identity["tasks"][int(arrays["task"][start])]})
    if not windows:
        raise ValueError(f"没有长度至少为 horizon={horizon} 的 episode，无法选取评估窗口")
    return windows, meta


def plot_window(path: Path, pred: np.ndarray, gt: np.ndarray, info: dict, l2: float):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = pred.shape[1]
    cols = min(d, 5)
    rows = math.ceil(d / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 2.2 * rows), squeeze=False,
                             sharex=True)
    for k in range(d):
        ax = axes[k // cols][k % cols]
        ax.plot(gt[:, k], color="#2f7dd1", lw=1.8, label="ground truth")
        ax.plot(pred[:, k], color="#e0644a", lw=1.8, ls="--", label="predicted")
        ax.set_title(f"dim {k}", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=.25)
    for k in range(d, rows * cols):
        axes[k // cols][k % cols].axis("off")
    axes[0][0].legend(fontsize=8)
    fig.suptitle(f"ep{info['episode']} @f{info['frame']} · L2={l2:.4f} · {info['task']}",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_overview(path: Path, per_step: np.ndarray, horizon: int):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 3.2))
    steps = np.arange(1, horizon + 1)
    mean = per_step.mean(0)
    p90 = np.quantile(per_step, .9, axis=0)
    ax.fill_between(steps, mean, p90, color="#2f7dd1", alpha=.18, label="p90")
    ax.plot(steps, mean, color="#2f7dd1", lw=2, marker="o", ms=3, label="mean L2")
    ax.set_xlabel("prediction step within horizon")
    ax.set_ylabel("joint-space L2 error")
    ax.grid(alpha=.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--episodes", type=int, default=6)
    ap.add_argument("--per-episode", type=int, default=8)
    ap.add_argument("--flow-steps", type=int, default=10)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0, help="流匹配初始噪声种子（默认固定以便复现）")
    ap.add_argument("--no-ema", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    t0 = time.perf_counter()

    print(json.dumps(dict(phase="load", ckpt=args.ckpt, cache=args.cache)), flush=True)
    model, ckpt, applied = load_model(Path(args.ckpt), device, use_ema=not args.no_ema)
    horizon = model.config.horizon
    manifest = json.loads((Path(args.cache) / "manifest.json").read_text())
    arrays = T.open_arrays(args.cache, manifest)
    tok = ckpt["tokenizer"]
    norm = ckpt["norm"]

    windows, meta = pick_windows(manifest, arrays, horizon,
                                 max(1, args.episodes), max(1, args.per_episode))
    total = len(windows)
    print(json.dumps(dict(phase="infer", done=0, total=total,
                          episode_count=len({m["episode"] for m in meta}),
                          applied=applied)), flush=True)

    # 预编码指令（窗口按任务文本分组即可复用）
    texts = sorted({m["task"] for m in meta})
    text_ids = {t: T.tokenize([t], tok) for t in texts}

    # 相对动作的预测值与误差分开保存：前者用于逐维曲线，后者只用于指标。
    preds = np.zeros((total, horizon, model.config.action_dim), dtype=np.float64)
    err = np.zeros_like(preds)
    ck_step = max(1, args.batch)
    done = 0
    for lo in range(0, total, ck_step):
        sel = windows[lo:lo + ck_step]
        b = len(sel)
        images = np.stack([arrays["images"][s] for s in sel])
        states = np.stack([arrays["state"][s] for s in sel]).astype(np.float32)
        gts = np.stack([arrays["actions"][s:s + horizon] for s in sel]).astype(np.float32)
        instr = np.concatenate([text_ids[meta[lo + i]["task"]] for i in range(b)])

        images_t = torch.from_numpy(np.ascontiguousarray(images)).to(device)
        state_t = T.normalize(torch.from_numpy(states).to(device), norm["state"])
        instr_t = torch.from_numpy(instr).to(device)
        with torch.no_grad(), T.autocast(device):
            pred = model.sample(images_t, state_t, instr_t, num_steps=max(1, args.flow_steps))
        pred_u = T.unnormalize(pred.float().cpu(), norm["action"]).numpy()
        preds[lo:lo + b] = pred_u
        err[lo:lo + b] = np.abs(pred_u - gts)
        done = lo + b
        l2 = np.linalg.norm(err[lo:lo + b].reshape(b, horizon, -1), axis=-1).mean()
        print(json.dumps(dict(phase="infer", done=min(done, total), total=total,
                              window_mean_l2=round(float(l2), 5),
                              elapsed_s=round(time.perf_counter() - t0, 1))), flush=True)

    l2_full = np.linalg.norm(err, axis=-1)                # (total, horizon)
    per_episode = {}
    for w, info in enumerate(meta):
        key = f"ep{info['episode']}"
        row = per_episode.setdefault(key, {"task": info["task"], "windows": 0, "l2": []})
        row["windows"] += 1
        row["l2"].append(float(l2_full[w].mean()))
    for row in per_episode.values():
        row["mean_l2"] = round(float(np.mean(row.pop("l2"))), 5)
    per_dim = err.mean(axis=(0, 1)).round(5).tolist()
    summary = {
        "ckpt": args.ckpt, "cache": args.cache, "device": args.device,
        "flow_steps": args.flow_steps, "seed": args.seed, "ema": applied,
        "windows": total, "episodes": len(per_episode), "horizon": horizon,
        "mean_l2": round(float(l2_full.mean()), 5),
        # 与 window_plots 一致：先对 horizon 求每窗口均值，再取最差窗口。
        "worst_window_l2": round(float(l2_full.mean(axis=1).max()), 5),
        "l2_by_step": [round(v, 5) for v in l2_full.mean(0)],
        "l2_by_dim": per_dim,
        "per_episode": per_episode,
        "seconds": round(time.perf_counter() - t0, 1),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    plot_overview(out / "overview.png", l2_full, horizon)
    shown = sorted(range(total), key=lambda w: -l2_full[w].mean())[:6]
    window_plots = {}
    for w in shown:
        s = windows[w]
        gt = arrays["actions"][s:s + horizon].astype(np.float32)
        info = dict(meta[w], l2=round(float(l2_full[w].mean()), 5))
        window_plots[str(w)] = info
        plot_window(out / f"w{w}.png", preds[w], gt, info, float(l2_full[w].mean()))
    summary["plots"] = ["overview.png"] + [f"w{w}.png" for w in shown]
    summary["window_plots"] = window_plots
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(dict(phase="infer", done=total, total=total, summary=summary)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
