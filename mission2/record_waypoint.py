#!/usr/bin/env python3
"""只读打印一条臂的完整关节角和 TCP 位姿；不上使能、不运动、不操作夹爪。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mission2.controller import ARM_GP, as_float_vector


def read_waypoint(arm: str, controller_cfg: dict) -> dict:
    """连接控制器只读一次关节角与 TCP。网页的「读取当前关节角」和命令行共用这里。"""
    if arm not in ARM_GP:
        raise ValueError(f"未知臂：{arm}")
    from HSrealRobot._protocol.hrcs3 import Hrcs3CommandClient

    client = Hrcs3CommandClient(controller_cfg["ip"], controller_cfg["port"], controller_cfg["timeout_s"])
    client.connect()
    try:
        gp = ARM_GP[arm]
        return {
            "arm": arm,
            "gp": gp,
            "sys_state": client.command("sysState()"),
            "enabled": client.command(f"rob.mot.getEn({gp})"),
            "joints_deg": as_float_vector(client.command(f"rob.mot.getJntData({gp})"), 7, "getJntData"),
            "tcp_xyz_rz_ry_rx_mm_deg": as_float_vector(
                client.command(f"rob.mot.getLocData({gp})"), 6, "getLocData"),
        }
    finally:
        client.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=tuple(ARM_GP))
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("waypoints.json"))
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))["controller"]
        result = read_waypoint(args.arm, config)
    except BaseException as exc:
        print(f"读取失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("\n未发送使能、运动或夹爪命令。把 joints_deg 的 7 个值填到对应路径点。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
