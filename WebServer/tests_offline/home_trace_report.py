#!/usr/bin/env python3
"""读 teleop 每次回位写的逐拍记录（gm-OMEN 上 ~/hs_bridge/Log/teleop_home.jsonl），打印每次回位的用时、速度、领先量。

用法：home_trace_report.py <teleop_home.jsonl> [看最后几条，默认 3]
每条记录：{"t0", "arm", "goal", "ok", "error", "rebases", "fixes", "seconds", "params", "ticks"}
ticks 每拍 16 个数：[回位开始以来的秒,
                    实际位姿 x y z rz ry rx,      （下标 1–6）
                    目标     x y z rz ry rx,      （下标 7–12）
                    连续不动的拍数, 推进完=1, 等着重开会话=1]   （下标 13–15）
"""
import json
import math
import sys
import time

POSE, CMD = 1, 7


def wrap(d):
    return (d + 180.0) % 360.0 - 180.0


def norm3(v):
    return math.sqrt(sum(x * x for x in v))


def median(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2] if xs else float("nan")


def report(rec):
    tk = rec["ticks"]
    print(f"\n{time.strftime('%m-%d %H:%M:%S', time.localtime(rec['t0']))}  {rec['arm']} 臂  "
          f"{'到位' if rec['ok'] else '没到位：' + rec['error']}  用时 {rec['seconds']}s  "
          f"重开 {rec['rebases']} 次  补步 {rec['fixes']} 次  "
          f"参数：领先 {rec['params']['HOME_LEAD_MM']:g}mm / {rec['params']['HOME_LEAD_DEG']:g}°")
    if len(tk) < 3:
        print(f"  （逐拍记录只有 {len(tk)} 拍，没什么可算的）")
        return
    goal, p0 = rec["goal"], tk[0][POSE:POSE + 6]
    d_mm = norm3([goal[i] - p0[i] for i in range(3)])
    d_deg = max(abs(wrap(goal[i] - p0[i])) for i in range(3, 6))
    print(f"  起点 {[round(v, 2) for v in p0]}")
    print(f"  目标 {[round(v, 2) for v in goal]}   路程 {d_mm:.1f}mm / {d_deg:.1f}°")
    last = tk[-1][POSE:POSE + 6]
    rest = [goal[i] - last[i] for i in range(3)] + [wrap(goal[i] - last[i]) for i in range(3, 6)]
    print(f"  结束时残差 {norm3(rest[:3]):.2f}mm / {max(abs(v) for v in rest[3:]):.2f}°   （最后一拍在 {tk[-1][0]:.1f}s）")
    rows = []
    for prev, cur in zip(tk[:-1], tk[1:]):      # prev 是前一拍，cur 是后一拍
        dt = cur[0] - prev[0]
        if dt <= 0:
            continue
        dp = [cur[POSE + i] - prev[POSE + i] for i in range(3)] + \
             [wrap(cur[POSE + i] - prev[POSE + i]) for i in range(3, 6)]
        rows.append({"t": cur[0], "dt": dt, "v_mm": norm3(dp[:3]) / dt,
                     "v_deg": max(abs(v) for v in dp[3:]) / dt,
                     "lead_mm": norm3([cur[CMD + i] - cur[POSE + i] for i in range(3)]),
                     "lead_deg": norm3([wrap(cur[CMD + i] - cur[POSE + i]) for i in range(3, 6)]),
                     "rebase": bool(cur[15]), "ramp": bool(cur[14]), "kind_end": False})
    if not rows:
        print("  （逐拍记录里没有可用的时间间隔）")
        return
    mv_mm = [r for r in rows if r["v_mm"] > 2.0]
    mv_deg = [r for r in rows if r["v_deg"] > 0.5]
    peak_mm = max(r["v_mm"] for r in rows)
    peak_deg = max(r["v_deg"] for r in rows)
    moving, lead_max, lead_floor = (mv_mm, "lead_mm", 3.0) if d_mm > 0.5 else (None, "lead_mm", 3.0)
    if moving:
        print(f"  平移：在动 {sum(r['dt'] for r in mv_mm):.1f}s，峰值 {peak_mm:.0f}mm/s，"
              f"在动时的中位速度 {median([r['v_mm'] for r in mv_mm]):.0f}mm/s、中位领先 {median([r['lead_mm'] for r in mv_mm]):.1f}mm，"
              f"最大领先 {max(r['lead_mm'] for r in rows):.1f}mm")
        k_mm = median([r["v_mm"] / r["lead_mm"] for r in mv_mm if r["lead_mm"] > lead_floor])
        print(f"        臂速 ÷ 领先量 的中位数（控制器的跟踪系数，估）≈ {k_mm:.2f} (mm/s)/mm" if k_mm == k_mm
              else "        领先量没到过 3mm，估不出跟踪系数")
    if d_deg > 0.05:
        print(f"  旋转：在动 {sum(r['dt'] for r in mv_deg):.1f}s，峰值 {peak_deg:.1f}°/s，"
              f"在动时的中位速度 {median([r['v_deg'] for r in mv_deg]):.1f}°/s、中位领先 {median([r['lead_deg'] for r in mv_deg]):.2f}°，"
              f"最大领先 {max(r['lead_deg'] for r in rows):.2f}°")
        k_deg = median([r["v_deg"] / r["lead_deg"] for r in mv_deg if r["lead_deg"] > 1.0])
        print(f"        臂速 ÷ 领先量 的中位数 ≈ {k_deg:.2f} (°/s)/°" if k_deg == k_deg else "        领先量没到过 1°，估不出跟踪系数")
    # 阶段：开头等停稳（目标还没动）/ 推进中 / 等重开会话 / 收尾（推进完之后：等停稳、补步、判到位）
    c0 = tk[0][CMD:CMD + 6]
    first_move = next((i for i, x in enumerate(tk) if x[CMD] - c0[0] or x[CMD + 1] - c0[1] or x[CMD + 2] - c0[2]
                       or any(abs(wrap(x[CMD + j] - c0[j])) > 1e-6 for j in range(3, 6))), len(tk))
    segs, cur, t_prev = [], None, rows[0]["t"]
    for i, r in enumerate(rows[1:] + [dict(rows[-1], kind_end=True)], 1):
        kind = "等重开会话" if r.get("rebase") else ("开头等停稳" if i < first_move else ("收尾" if r.get("ramp") else "推进中"))
        if r.get("kind_end"):
            segs.append((cur, t_prev, r["t"]))
            break
        if cur != kind:
            segs.append((cur, t_prev, r["t"]))
            cur, t_prev = kind, r["t"]
    segs = [(k, a, b) for k, a, b in segs if k is not None]
    print("  阶段：" + "  ".join(f"{k} {b - a:.1f}s" for k, a, b in segs))


def main():
    path = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    with open(path, encoding="utf-8") as f:
        recs = [json.loads(l) for l in f if l.strip()]
    print(f"{path}：一共 {len(recs)} 次回位；显示最后 {min(n, len(recs))} 次")
    for rec in recs[-n:]:
        report(rec)


if __name__ == "__main__":
    main()
