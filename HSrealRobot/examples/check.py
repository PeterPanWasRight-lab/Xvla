"""只读自检：连接 HS 控制器，读取位姿 / 关节角 / 力，不使能、不运动。

用法（在能通控制器的机器上）:
    python3 example_check.py --ip 192.168.1.10 --gp 1
    python3 example_check.py --gp 2            # 读另一条臂
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hs_hw import HsRobotConfig, HsRobotHardware


def main() -> int:
    parser = argparse.ArgumentParser(description="HS 硬件接口只读自检")
    parser.add_argument("--ip", default="192.168.1.10")
    parser.add_argument("--command-port", type=int, default=25000)
    parser.add_argument("--gp", type=int, default=1, help="轴组号（实测真臂为 1/2）")
    parser.add_argument("--mode", choices=("tcp", "udp"), default="tcp",
                        help="tcp=只读最安全; udp 会建立 InPos 流并发零目标(=保持)")
    parser.add_argument("--force-frames", type=int, default=5)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    robot = HsRobotHardware(
        HsRobotConfig(ip=args.ip, command_port=args.command_port, gp=args.gp,
                      data_channel_mode=args.mode)
    )
    print("连接前自检（不开 Teach_Move）:")

    # 1. 裸 TCP 命令：系统状态
    client = robot.command
    client.connect()
    try:
        state = robot._get_robot_state()
        print(f"  sysState = {state}" + ("（无报警）" if state == 0 else "（有报警！）"))

        # 2. 笛卡尔位姿（mm + 度, [X,Y,Z,Rz,Ry,Rx]）
        pose = robot.controller.get_cartesian_position()
        print(f"  笛卡尔位姿 = {[round(v, 3) for v in pose]}")

        # 3. 关节角（度）
        joints = robot.get_joints()
        print(f"  关节角({joints.size}轴) = {[round(v, 4) for v in joints]}")

        # 4. 力/力矩若干帧（[Fx,Fy,Fz,Tx,Ty,Tz]）
        for i in range(args.force_frames):
            ft = robot.get_force_torque()
            print(f"  力/力矩[{i}] = {[round(v, 3) for v in ft]}")
    finally:
        client.close()
    print("自检完成，未使能、未运动。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
