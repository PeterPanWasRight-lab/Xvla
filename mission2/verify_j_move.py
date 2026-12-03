#!/usr/bin/env python3
"""J 指令 + VEL 的真机验证：让一条臂的一个关节转 2° 再转回来，量实际速度。

为什么要这个脚本：mission2 的点位运动默认用 rob.mot.moveToPoint，这条指令没有速度参数。
要调速只能改用技能序列的 J 指令（`J {gp,[j1..j9]} VEL=n%`），手册写明 J 没有到位判断，
VEL 的百分比对应多少 °/s 也没写，真机上没人试过。先在这里用小角度验证，通过了再把方案的
运动方式换成 nfs_j。

默认只打印计划，不连控制器。--execute 才动臂，而且要在现场：有人守急停，输入 RUN 才开始。

    cd /home/gm/Project/vision
    PYTHONPATH=~/hs_bridge .venv-yolo/bin/python ~/hs_bridge/mission2/verify_j_move.py
    PYTHONPATH=~/hs_bridge .venv-yolo/bin/python ~/hs_bridge/mission2/verify_j_move.py --execute
    PYTHONPATH=~/hs_bridge .venv-yolo/bin/python ~/hs_bridge/mission2/verify_j_move.py --execute --arm right --vels 20,50

每一轮：读当前关节角 → J 指令转到 J1+2°（VEL=n%）→ 量时间和速度 → J 指令转回原位。
不做控制器级 reset，不上使能（臂没使能就拒绝），结束时关掉技能任务。
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import threading
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MAX_DEG = 5.0          # 这个脚本最多允许转这么多，再大就该用正式方案跑了


def build_rounds(before: list[float], axis: int, deg: float, vels: list[int]) -> list[dict]:
    """每一轮的目标：先转到第 axis 轴 +deg，再回到原位。axis 从 1 数。"""
    if not 1 <= axis <= 7:
        raise ValueError("axis 必须是 1~7")
    if not 0 < deg <= MAX_DEG:
        raise ValueError(f"deg 必须在 0~{MAX_DEG:g} 之间")
    if not vels or any(isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= 100 for v in vels):
        raise ValueError("vels 必须是 1~100 的整数百分比")
    away = list(before)
    away[axis - 1] = away[axis - 1] + deg
    return [{"vel": v, "away": away, "back": list(before)} for v in vels]


def plan_text(arm: str, rounds: list[dict], suffix: str, return_to=None) -> str:
    from mission2.controller import ARM_GP, NFS_TASK_NAMES, build_j_instruction
    lines = [f"臂 {arm}（gp {ARM_GP[arm]}），技能任务 {NFS_TASK_NAMES[arm]}，nfsInit 后等 2 s 再 nfsStart"]
    for i, r in enumerate(rounds, 1):
        lines.append(f"第 {i} 轮 VEL={r['vel']}%")
        lines.append("  去程：" + build_j_instruction(arm, r["away"], r["vel"], current=rounds[0]["back"]))
        lines.append("  回程：" + build_j_instruction(arm, r["back"], r["vel"], current=rounds[0]["back"]))
    current = rounds[0]["back"]
    if return_to is not None:
        lines.append(f"最后回到：" + build_j_instruction(arm, return_to, rounds[-1]["vel"], current=current) + "（只允许离原位 5° 以内）")
    lines.append(f"VEL 写法：VEL=<百分比>{suffix}" + ("" if suffix == "%" else "（不带百分号）"))
    return "\n".join(lines)


def parse_return_to(text: str) -> list[float]:
    """--return-to：7 个关节角（度），测完把臂送回这里。用来把上次没走完的回程补上。"""
    try:
        values = [float(v) for v in text.split(",") if v.strip()]
    except ValueError as exc:
        raise ValueError("--return-to 要给 7 个关节角（度），逗号分隔") from exc
    if len(values) != 7 or not all(math.isfinite(v) for v in values):
        raise ValueError("--return-to 要给 7 个关节角（度），逗号分隔")
    return values


def check_return_within_cap(before: list[float], target: list[float]) -> None:
    """回到指定位置也只允许微动：每一轴离当前位置不超过 MAX_DEG。"""
    far = [f"J{i + 1}" for i, (a, b) in enumerate(zip(before[:7], target)) if abs(a - b) > MAX_DEG]
    if far:
        raise ValueError(f"--return-to 离当前位置超过 {MAX_DEG:g}°：{'、'.join(far)}，不做")


class TimingController:
    """给 HuashuController 记时间：发出 J 指令的时刻，以及运动过程中关节角的最大速度。

    用法：``timing = TimingController(controller); controller._send_j = timing._send_j``。
    构造时先留住原来的 ``_send_j``：替换之后再从 controller 上取，取到的是自己，会无限递归（12-03 踩过）。
    """

    def __init__(self, controller):
        self.controller = controller
        self._original = controller._send_j
        self.t_sent = None
        self.max_speed = 0.0
        self._samples: list[tuple[float, list[float]]] = []

    def install(self) -> None:
        self.controller._send_j = self._send_j  # noqa: SLF001 - 同一模块内的验证脚本

    def _send_j(self, arm, target, speed_pct):
        self._samples = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, args=(arm,), daemon=True)
        self._thread.start()
        self.t_sent = time.monotonic()
        try:
            return self._original(arm, target, speed_pct)
        except BaseException:
            self._stop.set()
            raise

    def _sample(self, arm):
        while not self._stop.is_set():
            try:
                self._samples.append((time.monotonic(), self.controller.read_joints(arm)))
            except Exception:  # noqa: BLE001 - 采样失败不影响主流程
                return
            time.sleep(0.05)

    def finish(self) -> dict:
        self._stop.set()
        self._thread.join(timeout=1.0)
        t_arrive = time.monotonic()
        peak = 0.0
        for (t0, a), (t1, b) in zip(self._samples, self._samples[1:]):
            dt = t1 - t0
            if dt > 0:
                peak = max(peak, max(abs(y - x) for x, y in zip(a[:7], b[:7])) / dt)
        return {"move_s": round(t_arrive - (self.t_sent or t_arrive), 3), "peak_deg_s": round(peak, 2),
                "samples": len(self._samples)}


def execute(args, config: dict) -> int:
    from mission2.controller import (HuashuController, build_j_instruction, connect_controller, joint_error_deg,
                                     validate_joint_target)
    from mission2.run_mission2 import check_no_colleague_training, check_single_motion_writer

    check_no_colleague_training()
    check_single_motion_writer()
    rounds = build_rounds([0.0] * 7, args.axis, args.deg, args.vels)   # 只为校验参数
    controller: HuashuController = connect_controller(config)
    timing = TimingController(controller)
    timing.install()
    motion = dict(config["motion"], move_mode="nfs_j", speed_pct=rounds[0]["vel"])
    try:
        before = controller.read_joints(args.arm)
        rounds = build_rounds(before, args.axis, args.deg, args.vels)
        if args.return_to is not None:
            check_return_within_cap(before, args.return_to)
        print(plan_text(args.arm, rounds, args.suffix, args.return_to))
        print(f"当前关节角：{[round(v, 3) for v in before[:7]]}")
        if input("确认臂周围无人、有人守急停，输入 RUN 开始：").strip() != "RUN":
            print("没有开始。")
            return 0
        report = []
        for i, r in enumerate(rounds, 1):
            controller.configure(dict(motion, speed_pct=r["vel"]), config["hands"])
            for label, target in (("去程", r["away"]), ("回程", r["back"])):
                print(f"\n== 第 {i} 轮 VEL={r['vel']}% {label}：{build_j_instruction(args.arm, target, r['vel'])}", flush=True)
                t0 = time.monotonic()
                result = controller.movej(args.arm, target, controller._motion)
                stats = timing.finish()
                stats["wall_s"] = round(time.monotonic() - t0, 3)
                stats["error_deg"] = round(joint_error_deg(result, validate_joint_target(target)), 4)
                print(f"   到位：{stats}   反馈：{[round(v, 3) for v in result[:7]]}", flush=True)
                report.append({"round": i, "vel": r["vel"], "leg": label, **stats})
                time.sleep(1.0)
        after = controller.read_joints(args.arm)
        if args.return_to is not None:
            vel = rounds[-1]["vel"]
            print(f"\n== 回到指定位置 VEL={vel}%：{build_j_instruction(args.arm, args.return_to, vel)}", flush=True)
            t0 = time.monotonic()
            result = controller.movej(args.arm, args.return_to, controller._motion)
            stats = timing.finish()
            stats["wall_s"] = round(time.monotonic() - t0, 3)
            stats["error_deg"] = round(joint_error_deg(result, validate_joint_target(args.return_to)), 4)
            print(f"   到位：{stats}   反馈：{[round(v, 3) for v in result[:7]]}", flush=True)
            report.append({"round": "return_to", "vel": vel, "leg": "回指定位置", **stats})
            after = controller.read_joints(args.arm)
        print("\n===== 结果 =====")
        print(f"VEL 写法：VEL=<百分比>{args.suffix}")
        for row in report:
            print(f"  VEL={row['vel']:>3}% {row['leg']}：发出到到位 {row['move_s']:6.3f}s，峰值关节速度 {row['peak_deg_s']:6.2f}°/s，到位误差 {row['error_deg']:.4f}°，整个调用 {row['wall_s']}s")
        drift = joint_error_deg(after, before[:7])
        print(f"回到原位的偏差：{drift:.4f}°")
        print("日志（JSON）：" + json.dumps(report, ensure_ascii=False))
        return 0
    finally:
        controller.finish_trajectory()
        controller.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("waypoints.json"))
    parser.add_argument("--arm", choices=("left", "right"), default="left")
    parser.add_argument("--axis", type=int, default=1, help="转第几个关节，默认 J1")
    parser.add_argument("--deg", type=float, default=2.0, help=f"转多少度，默认 2，最多 {MAX_DEG:g}")
    parser.add_argument("--vels", default="20,50", help="要试的 VEL 百分比，逗号分隔，默认 20,50（手册建议首次不超过 20）")
    parser.add_argument("--suffix", default="%", help="VEL 后面带不带百分号：%% 或空。控制器不认 %% 时再试空")
    parser.add_argument("--execute", action="store_true", help="真正运动；不带只打印计划")
    parser.add_argument("--return-to", default=None, metavar="J1,...,J7",
                        help="测完回到这 7 个关节角（逗号分隔），只允许离当前位置 5° 以内；"
                             "角度带负号，要写成 --return-to=-53.1,62.1,... 的形式")
    args = parser.parse_args()
    from mission2 import controller as controller_module
    controller_module.J_VEL_SUFFIX = args.suffix if args.suffix in ("%", "") else "%"
    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        args.vels = [int(v) for v in args.vels.split(",") if v.strip()]
        rounds = build_rounds([0.0] * 7, args.axis, args.deg, args.vels)
        args.return_to = None if args.return_to is None else parse_return_to(args.return_to)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"参数或配置有误：{exc}", file=sys.stderr)
        return 2
    print(plan_text(args.arm, rounds, args.suffix, args.return_to))
    if not args.execute:
        print("\n[DRY-RUN] 只打印计划。加 --execute 才会连接控制器并运动（要在现场，输入 RUN 才开始）。")
        return 0
    try:
        return execute(args, config)
    except KeyboardInterrupt:
        print("\n被中断；未自动下使能。", file=sys.stderr)
        return 130
    except BaseException as exc:
        print(f"\n验证停止：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
