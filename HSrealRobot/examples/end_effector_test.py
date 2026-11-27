"""灵巧手 / 夹爪 开合接口测试。

目标硬件（2026-11-10 实测通道映射，可用 --channel 覆盖）:
    ch1 = 右臂 Linkerhand O6 灵巧手（CAN, canId 39 右手）
    ch2 = 左臂 乐博 LMG-90 电动夹爪（Modbus slaveID 1）

测试序列（--write 才实际执行动作；默认只读巡检）:
    1) 只读巡检：ParaGrippers 配置 + OutStatus 状态 + 链路健康
    2) 设定开合力与速度（setGripForce / setGripSpeed）
    3) move 到中位 128 → 等待到位 → 张开 0 → 等待 → 闭合 255 → 等待
    4) getGripGrasped 夹持判定（空手应为 0；-1 = 链路异常，不是空夹）
    5) 回到测试前开度
    灵巧手专属（--gesture）：附加一次 executeGesture 抓握位形测试

用法:
    python3 example_end_effector_test.py                 # 只读巡检（无风险）
    python3 example_end_effector_test.py --write         # 对左臂夹爪(ch2)动作测试
    python3 example_end_effector_test.py --write --channel 1 --gesture
                                                         # 对右臂灵巧手(ch1)含手势测试

安全说明: 动作指令为异步队列下发，脚本每一步都轮询 OutStatus.status
（4=moving → 2=connected）确认到位后再进行下一步；Ctrl-C 或超时会尝试
把通道停在张开位形。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hs_hw import Hrcs3CommandClient, GripperComponent

# 现场通道映射（hs_hw/gripper.py 同款常量）
CHANNEL_LEFT_GRIPPER = 2   # 左臂乐博 LMG-90
CHANNEL_RIGHT_HAND = 1     # 右臂 Linkerhand O6

DRIVER_NAMES = {0: "钧舵RG", 1: "Linkerhand O6", 2: "乐博LMG-90"}
STATUS_NAMES = {0: "未启用", 1: "未连接", 2: "空闲", 3: "故障", 4: "运动中"}

MOVE_TIMEOUT_S = 8.0       # 单次开合动作的等待上限
SETTLE_POLL_S = 0.1        # OutStatus 轮询周期
O6_GRASP_GESTURE = [49, 61, 0, 0, 0, 0]  # 手册预设"握拳"的关节位形


def wait_until_idle(gripper: GripperComponent, channel: int, timeout_s: float) -> bool:
    """轮询 OutStatus.status 直到通道离开 moving（4→2），再等缓存刷新。

    组件空闲时约 200ms 才轮询一次设备，position/grasped 是缓存值；
    刚离开 moving 时立即读会拿到上一步的旧数据，因此追加一段稳定窗口。
    """
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        st = gripper.get_channel_status(channel)
        if st["status"] != "moving":
            time.sleep(0.4)  # 等 worker 完成一次空闲轮询，缓存落到最新
            return True
        time.sleep(SETTLE_POLL_S)
    return False


def print_status(gripper: GripperComponent, channel: int, tag: str) -> dict:
    st = gripper.get_channel_status(channel)
    print(f"  [{tag}] status={st['status']:<8} 开度={st['position']:>3}/255 "
          f"夹持={'是' if st['grasped'] else '否'} 温度={st['temperature']}℃")
    return st


def check_link(gripper: GripperComponent, channel: int) -> bool:
    """链路健康检查：getGripGrasped 返回 -1 表示链路拿不到数据。"""
    grasped = gripper.get_grasped(channel)
    if grasped == -1:
        print("  !! 链路异常（getGripGrasped=-1）：检查供电/RS485 A-B 线/CAN 连接，终止测试。")
        return False
    if grasped == -2:
        print("  !! 通道无效或未启用（ParaGrippers.enable=0），终止测试。")
        return False
    return True


def readonly_survey(gripper: GripperComponent) -> int:
    """阶段 0：只读巡检。返回默认建议通道（第一个启用通道），无则 -1。"""
    print("=== 阶段 0：只读巡检 ===")
    channels = gripper.get_config()
    enabled = -1
    for c in channels:
        mark = ""
        if c["enabled"]:
            mark = "  <- 启用"
            if enabled == -1:
                enabled = c["channel"]
        print(f"  ch{c['channel']}: {c['driver']:<14} enable={c['enabled']} "
              f"canId={c['can_id']} slaveID={c['slave_id']}{mark}")
    print()
    for ch in (c["channel"] for c in channels if c["enabled"]):
        st = gripper.get_channel_status(ch)
        link = "健康" if gripper.get_grasped(ch) != -1 else "异常(-1)"
        print(f"  ch{ch}: status={st['status']:<8} "
              f"开度={st['position']:>3}/255 链路={link}")
    return enabled


def run_motion_test(gripper: GripperComponent, channel: int, *, with_gesture: bool) -> bool:
    """阶段 1~5：力/速度 → 中位 → 开 → 闭 → 夹持判定 → 回初始位。"""
    print(f"=== 通道 ch{channel} 动作测试 ===")
    start_st = gripper.get_channel_status(channel)
    start_pos = start_st["position"]
    print(f"  初始开度 = {start_pos}/255, status = {start_st['status']}")
    if start_st["status"] == "moving":
        print("  !! 通道正在运动中，等它停稳后再测。")
        if not wait_until_idle(gripper, channel, MOVE_TIMEOUT_S):
            print("  !! 超时仍未停止，放弃。")
            return False

    try:
        # ---- 1) 力 / 速度 ----
        print("  [1] setGripForce(30) + setGripSpeed(50)")
        if not (gripper.set_force(channel, 30) and gripper.set_speed(channel, 50)):
            print("  !! 指令入队失败（通道无效/未启用）。")
            return False
        time.sleep(0.5)  # 异步队列：给 worker 下发时间
        print(f"      回读: force={gripper.get_force(channel)} speed={gripper.get_speed(channel)}")

        # ---- 2) 中位 ----
        print("  [2] move(128) 中位")
        gripper.move(channel, 128)
        if not wait_until_idle(gripper, channel, MOVE_TIMEOUT_S):
            print("  !! 到中位超时。")
            return False
        print_status(gripper, channel, "中位")

        # ---- 3) 张开 ----
        print("  [3] move(0) 全开")
        gripper.move(channel, 0)
        if not wait_until_idle(gripper, channel, MOVE_TIMEOUT_S):
            print("  !! 张开超时。")
            return False
        print_status(gripper, channel, "全开")

        # ---- 4) 闭合 + 夹持判定 ----
        print("  [4] move(255) 全闭 → 夹持判定")
        gripper.move(channel, 255)
        if not wait_until_idle(gripper, channel, MOVE_TIMEOUT_S):
            print("  !! 闭合超时。")
            return False
        st = print_status(gripper, channel, "全闭")
        grasped = gripper.get_grasped(channel)
        meaning = {1: "已夹到物体", 0: "空夹（正常，手上没放东西）", -1: "链路异常！"}.get(grasped, str(grasped))
        print(f"      getGripGrasped = {grasped} ({meaning})")

        # ---- 5) 灵巧手专属：手势测试 ----
        if with_gesture:
            print("  [5] executeGesture 握拳位形（O6 专属）")
            if not gripper.execute_gesture(channel, O6_GRASP_GESTURE):
                print("      指令入队失败（非 O6 通道或参数被拒）。")
            else:
                if not wait_until_idle(gripper, channel, MOVE_TIMEOUT_S):
                    print("      手势动作超时（手册：不支持时执行阶段日志会打 FAILED）。")
                else:
                    print_status(gripper, channel, "握拳")
            print("  [5b] executePreset(0) 张开恢复")
            gripper.execute_preset(channel, 0)
            wait_until_idle(gripper, channel, MOVE_TIMEOUT_S)

    finally:
        # ---- 恢复：无论成败，回到测试前开度（异常时宁可偏张开）----
        print(f"  [恢复] move({min(start_pos, 64)}) 偏张开位")
        try:
            gripper.move(channel, min(start_pos, 64))
            wait_until_idle(gripper, channel, MOVE_TIMEOUT_S)
            print_status(gripper, channel, "恢复")
        except Exception as exc:  # noqa: BLE001
            print(f"  !! 恢复动作失败：{exc} —— 请手动确认末端状态！")

    print("  动作测试完成。")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="灵巧手/夹爪 开合接口测试")
    parser.add_argument("--ip", default="192.168.1.10")
    parser.add_argument("--channel", type=int, choices=(0, 1, 2, 3), default=None,
                        help="目标通道；默认取 ch2(左臂夹爪)，写测试时建议显式指定")
    parser.add_argument("--write", action="store_true",
                        help="实际下发动作指令（默认只读巡检，不动机器）")
    parser.add_argument("--gesture", action="store_true",
                        help="附加 O6 手势测试（仅灵巧手通道有效）")
    args = parser.parse_args()

    client = Hrcs3CommandClient(args.ip, 25000, 1.0)
    client.connect()
    try:
        gripper = GripperComponent(client, enable_write=args.write)

        channel = readonly_survey(gripper)
        if args.channel is not None:
            channel = args.channel
        if channel < 0:
            print("无启用通道，退出。")
            return 1

        if not args.write:
            print(f"\n只读巡检完成。加 --write 对 ch{channel} 执行动作测试"
                  f"（建议 --channel 显式指定目标）。")
            return 0

        print(f"\n目标通道 ch{channel}，5 秒后开始动作测试（Ctrl-C 中止）...")
        for i in range(5, 0, -1):
            print(f"  {i}...")
            time.sleep(1)

        if not check_link(gripper, channel):
            return 2
        ok = run_motion_test(gripper, channel, with_gesture=args.gesture)
        return 0 if ok else 3
    except KeyboardInterrupt:
        print("\n用户中止。若末端停在中间位，请手动确认状态。")
        return 130
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
