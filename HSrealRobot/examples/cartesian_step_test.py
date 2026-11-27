"""真机小增量运动测试：两条臂各走 Δxyz=2mm + Δrpy=5°，再反向退回。

安全设计：
- 串行测试（gp=1 → gp=2），全程单实例，不抢 NFS/UDP 会话
- workspace_limits 以当前位姿为中心 ±50mm / ±15° 收紧——即使方向意外，
  物理行程也被夹在窗口内
- max_delta_mm=2.5 / max_delta_rotation_deg=5 恰好容纳单步增量
- 结束 disconnect() 默认请求下使能
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hs_hw import Hrcs3CommandClient, HsRobotConfig, HsRobotHardware

IP = "192.168.1.10"
D_XYZ_MM = 2.0
D_RPY_DEG = 5.0
STEP_WAIT_S = 2.0


def read_pose_tcp(ip: str, gp: int):
    """不使能、不开任务，经裸 TCP 读当前笛卡尔位姿。"""
    client = Hrcs3CommandClient(ip, 25000, 1.0)
    client.connect()
    try:
        values = client.command(f"rob.mot.getLocData({gp})")
        if isinstance(values, dict):
            for key in ("data", "value", "values", "result"):
                if key in values:
                    values = values[key]
                    break
        return [float(v) for v in list(values)[:6]]
    finally:
        client.close()


def tight_workspace(pose) -> dict:
    limits = {}
    for i, axis in enumerate(("x", "y", "z")):
        limits[f"{axis}_min"] = pose[i] - 50.0
        limits[f"{axis}_max"] = pose[i] + 50.0
    for i, axis in enumerate(("rz", "ry", "rx")):
        limits[f"{axis}_min"] = pose[3 + i] - 15.0
        limits[f"{axis}_max"] = pose[3 + i] + 15.0
    return limits


def read_pose(robot: HsRobotHardware) -> np.ndarray:
    return np.array([robot.get_observation()[f"loc_{i}.pos"] for i in range(6)])


def wrap_deg(d):
    d = np.asarray(d, dtype=float)
    return (d + 180.0) % 360.0 - 180.0


def test_arm(gp: int) -> bool:
    print(f"\n{'=' * 58}\n== 轴组 gp={gp}\n{'=' * 58}")

    pose0 = read_pose_tcp(IP, gp)
    print(f"[0] 当前位姿（TCP 只读）: {np.round(pose0, 2).tolist()}")

    cfg = HsRobotConfig(
        ip=IP,
        gp=gp,
        data_channel_mode="udp",
        orientation_axes=("rx", "ry", "rz"),
        max_delta_mm=2.5,
        max_delta_rotation_deg=D_RPY_DEG,  # 默认 0.1° 会把 5° 裁没
        max_translation_mm=(500.0, 500.0, 500.0),
        max_rotation_deg=(30.0, 30.0, 30.0),
        workspace_limits=tight_workspace(pose0),
    )
    robot = HsRobotHardware(cfg)

    print("[1] connect（复位→使能→Teach_Move→UDP 流）...")
    robot.connect()
    try:
        p_start = read_pose(robot)
        j_start = robot.get_joints()
        print(f"    起点位姿: {np.round(p_start, 2).tolist()}")
        print(f"    起点关节: {np.round(j_start[:7], 2).tolist()}")

        d_rot = np.deg2rad([D_RPY_DEG, D_RPY_DEG, D_RPY_DEG])  # rx, ry, rz
        fwd = {
            "delta_x": D_XYZ_MM, "delta_y": D_XYZ_MM, "delta_z": D_XYZ_MM,
            "delta_rx": float(d_rot[0]), "delta_ry": float(d_rot[1]), "delta_rz": float(d_rot[2]),
        }

        print(f"[2] 前进: xyz +{D_XYZ_MM}mm, rpy +{D_RPY_DEG}°/轴（基坐标）")
        sent = robot.send_action(fwd)
        print(f"    限幅后下发: dx={sent['delta_x']} dy={sent['delta_y']} dz={sent['delta_z']} "
              f"drx={np.rad2deg(sent['delta_rx']):.2f}° dry={np.rad2deg(sent['delta_ry']):.2f}° "
              f"drz={np.rad2deg(sent['delta_rz']):.2f}°")
        time.sleep(STEP_WAIT_S)
        p_fwd = read_pose(robot)
        d1 = p_fwd - p_start
        d1[3:6] = wrap_deg(d1[3:6])
        print(f"    实测变化: dxyz={np.round(d1[:3], 2).tolist()} mm, "
              f"dRzRyRx={np.round(d1[3:6], 2).tolist()} deg")

        print("[3] 反向退回同量")
        back = {k: -v for k, v in fwd.items()}
        robot.send_action(back)
        time.sleep(STEP_WAIT_S)
        p_back = read_pose(robot)
        d2 = p_back - p_start
        d2[3:6] = wrap_deg(d2[3:6])
        print(f"    回到起点误差: dxyz={np.round(d2[:3], 2).tolist()} mm, "
              f"dRzRyRx={np.round(d2[3:6], 2).tolist()} deg")

        j_end = robot.get_joints()
        jd = np.round(np.asarray(j_end[:7]) - np.asarray(j_start[:7]), 2).tolist()
        print(f"    关节角变化: {jd} deg")
        ok = np.all(np.abs(d2[:3]) < 2.0) and np.all(np.abs(d2[3:6]) < 2.0)
        print(f"[4] 结果: {'往返闭合良好' if ok else '往返残差偏大（记录数值）'}")
        return ok
    finally:
        print("[5] disconnect（请求下使能）...")
        robot.disconnect()


def main() -> int:
    results = {}
    for gp in (1, 2):
        try:
            results[gp] = test_arm(gp)
        except Exception as exc:  # noqa: BLE001
            print(f"!! gp={gp} 测试失败: {type(exc).__name__}: {exc}")
            results[gp] = False
    print(f"\n==== 汇总: gp1={'通过' if results.get(1) else '异常'}  "
          f"gp2={'通过' if results.get(2) else '异常'} ====")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
