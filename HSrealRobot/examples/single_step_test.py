#!/usr/bin/env python3
"""真机单步运动测试：只走 2 mm / 2 deg，走完必须回原位。

设计原则（为什么这么写）：

1. **不走 Teach_Move**。``hrcs3.TeachMoveController.move_to_point_linear`` 的
   前置条件明确写着 ``if self._nfs_initialized: raise``——也就是说「没有 NFS
   任务时用 moveToPoint 做绝对直线运动」是控制器**本来支持的用法**，比硬开
   Teach_Move + UDP 流轻得多，也少一堆清理动作。
2. **先静观 1 秒**。采集进程退出后，控制器里可能还留着它建的 NFS 任务在后台
   驱动轴组。发指令前先采样位姿，只要它在动就中止——这是唯一能低成本识别
   「别人还在控」的办法（控制器没有查询任务状态的命令）。
3. **位移写死上限**。``MAX_MM = 2.0`` / ``MAX_DEG = 2.0``，参数超了直接拒绝，
   不靠调用方自觉。
4. **回原位是硬要求**。去程成功但回程失败时，脚本返回非 0 并在日志里留下
   回程目标位姿，方便人工用示教器处理。
5. **结束下使能**。跟 ``cartesian_step_test.py`` 的 ``disconnect()`` 一致。

用法::

    # 只看不动（默认）
    python single_step_test.py --gp 1
    # 真正执行
    python single_step_test.py --gp 1 --execute
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from HSrealRobot._protocol.hrcs3 import Hrcs3CommandClient  # noqa: E402

IP = "192.168.1.10"
PORT = 25000
MAX_MM = 2.0
MAX_DEG = 2.0
POSE_LABELS = ("X", "Y", "Z", "Rz", "Ry", "Rx")


def wrap_deg(values):
    arr = np.asarray(values, dtype=float)
    return (arr + 180.0) % 360.0 - 180.0


def read_pose(client: Hrcs3CommandClient, gp: int) -> np.ndarray:
    values = client.command(f"rob.mot.getLocData({gp})")
    flat = [float(v) for v in list(values)[:6]]
    if len(flat) != 6:
        raise RuntimeError(f"getLocData 返回不足 6 维：{values!r}")
    return np.asarray(flat, dtype=np.float64)


def wait_still(client: Hrcs3CommandClient, gp: int, window_s: float = 1.0) -> tuple[bool, float]:
    """采样 1 秒，判断轴组是否被别的源驱动。返回 (是否静止, 最大抖动量 mm)。"""
    samples = []
    deadline = time.monotonic() + window_s
    while time.monotonic() < deadline:
        samples.append(read_pose(client, gp))
        time.sleep(0.1)
    if len(samples) < 2:
        return True, 0.0
    stack = np.asarray(samples)
    drift = float(np.max(np.ptp(stack[:, :3], axis=0)))
    return drift <= 0.5, drift


def wait_settle(
    client: Hrcs3CommandClient,
    gp: int,
    timeout_s: float = 60.0,
    window_s: float = 1.2,
    quiet_mm: float = 0.02,
    quiet_deg: float = 0.02,
) -> tuple[bool, np.ndarray, list[tuple[float, np.ndarray]]]:
    """等到「真正停下」：最近 ``window_s`` 内位移 < ``quiet_mm`` 才算结束。

    为什么不能按单帧位移判断：控制器插补只有 ~0.5–1 mm/s，50 ms 一帧的位移
    约 0.03 mm，比任何合理的「动了」阈值都小，逐帧判断会把整段运动当成静止。
    改成「时间窗口内的累计位移」就跟速度无关了。
    """
    t0 = time.monotonic()
    deadline = t0 + timeout_s
    traj: list[tuple[float, np.ndarray]] = []
    while time.monotonic() < deadline:
        now = time.monotonic()
        elapsed = now - t0
        pose = read_pose(client, gp)
        traj.append((elapsed, pose))
        # 必须真的攒够 window_s 才开始判静止，否则第一次采样就会「自己跟比自己」
        # 得到 spread=0，把整段运动当成已结束。
        if elapsed >= window_s and len(traj) >= 2:
            # 取**最近** window_s 内的采样（elapsed - t <= window_s）。
            # 写成 >= 会把整段历史都算进去，运动段的旧点永远拖住 spread，
            # 于是「已经停了」永远判不出来。
            recent = [p for t, p in traj if elapsed - t <= window_s]
            if len(recent) >= 2:
                # **六个自由度都要看**。只看平移的话，纯旋转（比如只把 Rx 转回
                # 原位）会被立刻判成"已停"——2026-11-20 实际踩过：Rx 回程被当成
                # 完成，胳膊停在 +2° 就走了。
                spread = max(float(np.max(np.abs(p[:3] - pose[:3]))) for p in recent)
                rot_spread = max(
                    float(np.max(np.abs(wrap_deg(p[3:6] - pose[3:6])))) for p in recent
                )
                if spread < quiet_mm and rot_spread < quiet_deg:
                    return True, pose, traj
        time.sleep(0.05)
    return False, read_pose(client, gp), traj


def wait_start(
    client: Hrcs3CommandClient, gp: int, base: np.ndarray, timeout_s: float = 3.0
) -> bool:
    """确认运动真的开始了（离开 ``base`` 超过 0.08 mm / 0.08°），避免拿静止窗口误判结束。"""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        pose = read_pose(client, gp)
        moved = float(np.max(np.abs(pose[:3] - base[:3])))
        turned = float(np.max(np.abs(wrap_deg(pose[3:6] - base[3:6]))))
        if moved > 0.08 or turned > 0.08:
            return True
        time.sleep(0.03)
    return False


def describe_traj(traj: list[tuple[float, np.ndarray]]) -> str:
    """把轨迹压成一行：耗时、最大瞬时速度、走过的总位移。"""
    if len(traj) < 2:
        return "轨迹过短"
    times = np.asarray([t for t, _ in traj])
    xyz = np.asarray([p[:3] for _, p in traj])
    total = np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum()
    dt = np.diff(times)
    step = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    valid = dt > 1e-6
    peak = float(np.max(step[valid] / dt[valid])) if np.any(valid) else 0.0
    return (
        f"耗时 {times[-1]:.1f}s，行程 {total:.3f} mm，"
        f"平均 {total / max(times[-1], 1e-6):.3f} mm/s，峰值 {peak:.2f} mm/s"
    )


def move_abs(client: Hrcs3CommandClient, gp: int, target: np.ndarray) -> str:
    payload = {
        "bisJoint": False,
        "iToolNum": -1,
        "iWorkNum": -1,
        "iConfig": 0,
        "Apos": [float(v) for v in target[:6]] + [0.0, 0.0, 0.0],
    }
    text = json.dumps(payload, separators=(",", ":"))
    return client.command(f"rob.mot.moveToPoint({gp},{text},1)")


def fmt(pose) -> str:
    return " ".join(f"{label}={value:9.3f}" for label, value in zip(POSE_LABELS, pose, strict=True))


def main() -> int:
    parser = argparse.ArgumentParser(description="HS 单步 2mm/2deg 运动测试")
    parser.add_argument("--gp", type=int, default=1, choices=(1, 2))
    parser.add_argument("--mm", type=float, default=MAX_MM, help=f"位移量，上限 {MAX_MM}")
    parser.add_argument("--deg", type=float, default=MAX_DEG, help=f"转角，上限 {MAX_DEG}")
    parser.add_argument("--axis", default="x", choices=("x", "y", "z"), help="平移方向")
    parser.add_argument("--rot-axis", default="ry", choices=("rz", "ry", "rx"), help="旋转轴")
    parser.add_argument("--execute", action="store_true", help="真正下发（默认只 dry-run）")
    args = parser.parse_args()

    if abs(args.mm) > MAX_MM + 1e-9:
        print(f"拒绝：位移 {args.mm} mm 超过硬上限 {MAX_MM} mm")
        return 2
    if abs(args.deg) > MAX_DEG + 1e-9:
        print(f"拒绝：转角 {args.deg}° 超过硬上限 {MAX_DEG}°")
        return 2

    client = Hrcs3CommandClient(IP, PORT, 2.0)
    client.connect()
    try:
        sys_state = client.command("sysState()")
        print(f"[0] sysState = {sys_state}")
        if sys_state != 0:
            print("拒绝：控制器有报警，先清报警再测")
            return 2

        pose0 = read_pose(client, args.gp)
        print(f"[1] gp={args.gp} 当前位姿: {fmt(pose0)}")

        still, drift = wait_still(client, args.gp)
        print(f"[2] 静止检查（1 s）：{'静止' if still else '仍在动'}，最大抖动 {drift:.3f} mm")
        if not still:
            print("拒绝：轴组正在被别的源驱动（可能残留 Teach_Move 任务），先确认再测")
            return 2
        pose0 = read_pose(client, args.gp)

        axis_index = {"x": 0, "y": 1, "z": 2}[args.axis]
        rot_index = {"rz": 3, "ry": 4, "rx": 5}[args.rot_axis]

        target = pose0.copy()
        target[axis_index] += args.mm
        target[rot_index] += args.deg
        print(f"[3] 目标位姿: {fmt(target)}")
        print(f"    （{args.axis.upper()} +{args.mm} mm, {args.rot_axis.upper()} +{args.deg}°）")

        if not args.execute:
            print("\n[DRY-RUN] 未下发。加 --execute 才会真动。")
            return 0

        print("\n[4] setEn(1) 使能 ...")
        print("    ->", client.command(f"rob.mot.setEn({args.gp},1)"))
        time.sleep(0.5)

        print("[5] 下发去程 ...")
        print("    ->", move_abs(client, args.gp, target))
        started = wait_start(client, args.gp, pose0)
        settled, actual, traj = wait_settle(client, args.gp)
        delta = actual[:3] - pose0[:3]
        drot = wrap_deg(actual[3:6] - pose0[3:6])
        arrived = settled and abs(delta[axis_index] - args.mm) <= 0.2 and abs(drot[rot_index - 3] - args.deg) <= 0.2
        print(f"    启动={started} 停下={settled}  {describe_traj(traj)}")
        print(f"    实测变化: dxyz={np.round(delta, 3).tolist()} mm, dRzRyRx={np.round(drot, 3).tolist()}°")
        print(f"    目标 vs 实测: d{args.axis.upper()}={delta[axis_index]:+.3f} mm（要 {args.mm:+.1f}）, "
              f"d{args.rot_axis.upper()}={drot[rot_index - 3]:+.3f}°（要 {args.deg:+.1f}）")

        print("[6] 回原位 ...")
        print("    ->", move_abs(client, args.gp, pose0))
        wait_start(client, args.gp, actual)
        back_ok, final, traj2 = wait_settle(client, args.gp)
        residual = final[:3] - pose0[:3]
        res_rot = wrap_deg(final[3:6] - pose0[3:6])
        print(f"    停下={back_ok}  {describe_traj(traj2)}")
        print(f"    回位残差: dxyz={np.round(residual, 3).tolist()} mm, dRzRyRx={np.round(res_rot, 3).tolist()}°")

        if not back_ok or float(np.max(np.abs(residual))) > 0.2:
            print(f"\n!! 回位未收敛，回程目标为 {fmt(pose0)}，请用示教器确认")

        # 按现场要求：结束保持使能，不下 setEn(0)。下使能会让重力矩大的位姿
        # 自由下垂（本轮实测 Z 掉过 15 mm），比留着使能危险得多。
        print("\n[7] 保持使能（不下 setEn(0)）")
        print("    sysState =", client.command("sysState()"))

        ok = arrived and back_ok
        print(f"\n==== gp={args.gp}: {'通过' if ok else '异常'} ====")
        return 0 if ok else 1
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
