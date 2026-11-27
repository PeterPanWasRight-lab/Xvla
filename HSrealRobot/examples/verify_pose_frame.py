#!/usr/bin/env python3
"""验证「法兰 → TCP 命令系」刚体换算在运动中是否仍成立。

背景：状态桥为了保住 100 Hz，位姿快路径读的是法兰（``dBaseFbPos``，0.8 ms），
再用一个每 2 s 重标一次的常值变换换算到 ``getLocData`` 那个命令系。
这份换算依赖 **欧拉角约定（ZYX / R = Rz·Ry·Rx）**——约定错了，静止时自洽
（因为变换就是从同一对样本拟合的），一动就会露馅。

所以这个脚本做一件很小的事：

1. 读直连 ``getLocData`` 与状态桥换算出来的 TCP 位姿，确认起点一致；
2. 下发 **+2 mm / +2°**，等停稳；
3. 再比一次。**这一步才是真正的检验**：位姿变了、变换没变，两者仍一致
   就说明欧拉角约定对；差了 1 mm 以上就是约定不对；
4. 回原位，再比第三次；
5. **保持使能**（不下 ``setEn(0)``）。

用法::

    python verify_pose_frame.py --gp 1 --execute
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from HSrealRobot._protocol.hrcs3 import Hrcs3CommandClient  # noqa: E402
from single_step_test import (  # noqa: E402
    POSE_LABELS,
    describe_traj,
    fmt,
    move_abs,
    read_pose,
    wait_settle,
    wait_start,
    wait_still,
    wrap_deg,
)

MAX_MM = 2.0
MAX_DEG = 2.0
BRIDGE = "http://127.0.0.1:8010"


def bridge_pose(arm: str) -> tuple[list[float], dict]:
    with urllib.request.urlopen(f"{BRIDGE}/api/state", timeout=3) as response:
        state = json.load(response)
    entry = (state.get("arms") or {}).get(arm) or {}
    return list(entry.get("pose") or []), entry


def compare(label: str, direct: np.ndarray, composed: list[float]) -> float:
    if len(composed) < 6:
        print(f"  {label}: 桥没有返回位姿")
        return float("nan")
    err = np.asarray(composed[:6]) - direct[:6]
    err[3:] = wrap_deg(err[3:])
    worst = float(np.max(np.abs(err)))
    detail = ", ".join(
        f"d{name}={value:+.3f}" for name, value in zip(POSE_LABELS, err)
    )
    print(f"  {label}: {detail}   ← 最大偏差 {worst:.3f}")
    return worst


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gp", type=int, default=1)
    parser.add_argument("--arm", default="right")
    parser.add_argument("--mm", type=float, default=2.0)
    parser.add_argument("--deg", type=float, default=2.0)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    if args.mm > MAX_MM or args.deg > MAX_DEG:
        print(f"拒绝：位移上限 {MAX_MM} mm / {MAX_DEG}°")
        return 2

    client = Hrcs3CommandClient("192.168.1.10", 25000, 2.0)
    client.connect()
    try:
        print("[0] sysState =", client.command("sysState()"))
        still, drift = wait_still(client, args.gp)
        if not still:
            print(f"!! 轴组在动（{drift:.3f} mm/s），可能有人还在控。中止。")
            return 3

        home = read_pose(client, args.gp)
        print("[1] 起点 getLocData:", fmt(home))
        print("    起点对照：")
        worst0 = compare("直连 vs 桥", home, bridge_pose(args.arm)[0])

        target = list(home)
        target[0] += args.mm
        target[4] += args.deg
        target = np.asarray(target, dtype=np.float64)

        if not args.execute:
            print("\n[DRY-RUN] 目标:", fmt(target), "（未下发）")
            return 0

        print("[2] 下发去程 +%.1f mm / +%.1f° ..." % (args.mm, args.deg))
        print("    ->", move_abs(client, args.gp, target))
        started = wait_start(client, args.gp, home)
        arrived, actual, traj = wait_settle(client, args.gp)
        print(f"    started={started} settled={arrived}  {describe_traj(traj)}")
        print("[3] 去程对照（**关键**：位姿变了、变换没变）:")
        worst1 = compare("直连 vs 桥", actual, bridge_pose(args.arm)[0])

        print("[4] 回原位 ...")
        print("    ->", move_abs(client, args.gp, home))
        wait_start(client, args.gp, actual)
        back, final, traj2 = wait_settle(client, args.gp)
        print(f"    settled={back}  {describe_traj(traj2)}")
        print("[5] 回位对照:")
        worst2 = compare("直连 vs 桥", final, bridge_pose(args.arm)[0])

        residual = final[:3] - home[:3]
        residual[3:] = 0
        print(
            "    回位残差 dxyz=%s mm, dRzRyRx=%s°"
            % (np.round(residual, 3).tolist(),
               np.round(wrap_deg(final[3:6] - home[3:6]), 3).tolist())
        )
        print("\n[6] 保持使能，未下发 setEn(0)")
        print("    sysState =", client.command("sysState()"))

        worst = max(worst0, worst1, worst2)
        verdict = "通过（欧拉角约定正确）" if worst <= 0.5 else "不通过（换算有系统偏差）"
        print(f"\n==== 最大偏差 {worst:.3f} → {verdict} ====")
        return 0 if worst <= 0.5 else 1
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
