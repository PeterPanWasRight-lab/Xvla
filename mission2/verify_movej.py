#!/usr/bin/env python3
"""moveToPoint 关节模式的真机行为实测：左臂指定的几个轴各转 2°，按最快轮询记下 7 个关节，再转回原位。

为什么要这个脚本：12-02 线上第一次真跑，mission2 用 rob.mot.moveToPoint(bisJoint=true) 让左臂去起始位，
指令发出 3 s 内没有任何关节变化超过 0.05°，被"起步超时"停了；停完读回只有 J7 转了 6°，别的轴没动。
也就是这条指令起步有延迟，而且不是七轴一起走。延迟多久、各轴什么顺序、多快，手册没写，同事也没用过，只能量。

默认只打印计划，不连控制器。--execute 才动臂，要在现场、有人守急停、输入 RUN 才开始。

    cd /home/gm/Project/vision
    PYTHONPATH=~/hs_bridge .venv-yolo/bin/python ~/hs_bridge/mission2/verify_movej.py
    PYTHONPATH=~/hs_bridge .venv-yolo/bin/python ~/hs_bridge/mission2/verify_movej.py --execute
    PYTHONPATH=~/hs_bridge .venv-yolo/bin/python ~/hs_bridge/mission2/verify_movej.py --execute --axes 1,2 --deg 1 --seconds 60

不做控制器级 reset，不上使能（左臂没使能或有报警就拒绝，要清就加 --prepare，它照一键启动的做法来），
超时只停本臂，结束回到原位。
原始采样写到 mission2/logs/verify_movej_<时间>.json。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MAX_DEG = 3.0            # 这个脚本最多允许转这么多
START_DELTA_DEG = 0.05   # 和 mission2 的 start_delta_deg 一样：变化超过这个才算"动了"
MOVING_DEG_S = 0.5       # 速度低于这个算停住
POLL_S = 0.02            # 采样间隔：每次读一次关节约几十毫秒，实际约 20~50 Hz


def build_target(before: list[float], axes: list[int], deg: float) -> list[float]:
    """在当前关节角上给指定轴各加 deg；axis 从 1 数。"""
    if not axes or len(set(axes)) != len(axes) or any(not 1 <= a <= 7 for a in axes):
        raise ValueError("axes 必须是 1~7 里的几个不重复的轴")
    if not 0 < deg <= MAX_DEG:
        raise ValueError(f"deg 必须在 0~{MAX_DEG:g} 之间")
    target = list(before[:7])
    for axis in axes:
        target[axis - 1] += deg
    return target


def analyze(samples: list[tuple[float, list[float]]], base: list[float], t_cmd: float) -> dict:
    """从采样算每个轴：动没动、指令发出后多久动、什么时候停、平均和峰值速度。"""
    report = {}
    for axis in range(1, 8):
        i = axis - 1
        start_s, end_s, peak, prev = None, None, 0.0, samples[0]
        for t, q in samples[1:]:
            dt = t - prev[0]
            if dt > 0:
                speed = abs(q[i] - prev[1][i]) / dt
                peak = max(peak, speed)
                if speed > MOVING_DEG_S and start_s is not None:
                    end_s = t - t_cmd
                if abs(q[i] - base[i]) > START_DELTA_DEG and start_s is None:
                    start_s = t - t_cmd
            prev = (t, q)
        change = samples[-1][1][i] - base[i]
        if start_s is None:
            report[f"J{axis}"] = {"moved": False, "change_deg": round(change, 3)}
        else:
            end_s = end_s if end_s is not None else start_s
            report[f"J{axis}"] = {"moved": True, "start_s": round(start_s, 2), "end_s": round(end_s, 2),
                                  "mean_deg_s": round(abs(change) / max(end_s - start_s, 1e-6), 1),
                                  "peak_deg_s": round(peak, 1), "change_deg": round(change, 3)}
    return report


def summarize(report: dict, commanded: list[int]) -> list[str]:
    """人看的几行：起步延迟、各轴先后、是否同时走。"""
    moved = [(k, v) for k, v in report.items() if v["moved"]]
    if not moved:
        return ["   没有任何轴动。"]
    lines = [f"   第一个轴动起来：指令发出后 {min(v['start_s'] for _, v in moved):.2f} s"]
    for name, v in moved:
        lines.append(f"   {name}: {v['start_s']:.2f} s 起步 → {v['end_s']:.2f} s 停，平均 {v['mean_deg_s']}°/s，"
                     f"峰值 {v['peak_deg_s']}°/s，转了 {v['change_deg']:+.3f}°")
    still = [k for k, v in report.items() if not v["moved"]]
    if still:
        lines.append("   没动的轴：" + "、".join(still))
    wanted = [(k, v) for k, v in moved if k in {f"J{a}" for a in commanded}]
    if len(wanted) > 1:
        wanted.sort(key=lambda item: item[1]["start_s"])
        spread = wanted[-1][1]["start_s"] - wanted[0][1]["start_s"]
        together = spread < 0.2
        lines.append("   指定的轴" + ("同时起步（相差 %.2f s）" % spread if together else
                     "依次起步：" + " → ".join(k for k, _ in wanted) + f"（首尾相差 {spread:.2f} s）"))
    return lines


class Recorder:
    """包住 controller.read_joints 和 client.command：记下每次关节读数，并记 moveToPoint 指令的发出时刻。

    不另起线程：movej 自己的到位轮询就是采样，另起线程只会抢同一条 socket 的锁。
    """

    def __init__(self, controller):
        self.controller = controller
        self.samples: list[tuple[float, list[float]]] = []
        self.t_cmd = None
        self._read = controller.read_joints
        self._command = controller.client.command

    def _read_logged(self, arm):
        values = self._read(arm)
        if arm == "left":
            self.samples.append((time.monotonic(), values[:7]))
        return values

    def _command_stamped(self, command):
        if "moveToPoint" in str(command):
            self.t_cmd = time.monotonic()
        return self._command(command)

    def install(self) -> None:
        self.controller.read_joints = self._read_logged
        self.controller.client.command = self._command_stamped

    def restore(self) -> None:
        self.controller.read_joints = self._read
        self.controller.client.command = self._command

    def begin_leg(self) -> None:
        self.samples, self.t_cmd = [], None

    def timing(self) -> tuple[float, list[float]]:
        """(计时起点, 运动前的关节)。起点取指令发出时刻；没记到就用第一个采样。"""
        if self.t_cmd is None:
            return self.samples[0][0], self.samples[0][1]
        before_cmd = [s for s in self.samples if s[0] <= self.t_cmd]
        return self.t_cmd, (before_cmd or self.samples[:1])[-1][1]


def plan_text(before, target, axes, deg, seconds) -> str:
    return "\n".join([
        "臂 left（gp 2），moveToPoint 关节模式（bisJoint=true）",
        f"  给 {'、'.join('J' + str(a) for a in axes)} 各加 {deg:g}°，单程最多等 {seconds:g} s，然后回原位",
        f"  当前：{[round(v, 3) for v in before[:7]]}",
        f"  目标：{[round(v, 3) for v in target[:7]]}",
        "  不 reset、不上使能、不下使能；超时只停本臂。",
    ])


def execute(args, config: dict) -> int:
    from mission2.controller import HuashuController, connect_controller
    from mission2.run_mission2 import check_no_colleague_training, check_single_motion_writer

    check_no_colleague_training()
    check_single_motion_writer()
    controller: HuashuController = connect_controller(config)
    recorder = Recorder(controller)
    try:
        motion = dict(config["motion"])
        # 测量时把 mission2 的起步/到位超时放宽到 --seconds，只靠它限制单程时长
        motion.update(start_timeout_s=args.seconds, move_timeout_s=args.seconds, poll_s=POLL_S)
        before = controller.read_joints("left")
        target = build_target(before, args.axes, args.deg)
        print(plan_text(before, target, args.axes, args.deg, args.seconds))
        if args.prepare:
            # 照一键启动的做法：清掉停在 2 的残留任务、有报警就 reset() 等 sysState 回 0、没使能的臂上使能并读回
            controller.clear_stale_vision_tasks()
            enabled_now = controller.ensure_enabled_at_start()
            print(f"已上使能的臂：{enabled_now or '无'}")
        alarm = int(controller.client.command("sysState()"))
        enabled = int(controller.client.command("rob.mot.getEn(2)"))
        print(f"sysState={alarm}；左臂 getEn={enabled}")
        if alarm != 0 or enabled != 1:
            print("控制器有报警或左臂没使能，不测。加 --prepare 会照一键启动的做法先清报警、上使能。")
            return 2
        if input("确认臂周围无人、有人守急停，输入 RUN 开始：").strip() != "RUN":
            print("没有开始。")
            return 0
        recorder.install()
        result = {"axes": args.axes, "deg": args.deg, "legs": {}}
        for label, goal in (("去程", target), ("回程", list(before[:7]))):
            recorder.begin_leg()
            print(f"\n== {label}：moveToPoint → {[round(v, 3) for v in goal]}", flush=True)
            wall0 = time.monotonic()
            try:
                controller.movej("left", goal, motion)
                outcome = "到位"
            except Exception as exc:  # noqa: BLE001 - 超时也要把量到的东西打出来
                outcome = f"异常 {type(exc).__name__}: {exc}"
            t0, base = recorder.timing()
            report = analyze(recorder.samples, base, t0)
            span = recorder.samples[-1][0] - recorder.samples[0][0]
            print(f"   {outcome}；整个调用 {time.monotonic() - wall0:.1f} s，采样 {len(recorder.samples)} 点"
                  f"（约 {len(recorder.samples) / max(span, 1e-6):.0f} Hz）", flush=True)
            print("\n".join(summarize(report, args.axes)))
            result["legs"][label] = {"outcome": outcome, "report": report,
                                     "samples": [[round(t - t0, 3)] + [round(v, 4) for v in q] for t, q in recorder.samples]}
            time.sleep(1.0)
        after = controller.read_joints("left")
        print("\n===== 结果 =====")
        print(f"回到原位的偏差：{max(abs(a - b) for a, b in zip(after[:7], before[:7])):.3f}°")
        logs = Path(__file__).with_name("logs")
        logs.mkdir(exist_ok=True)
        dump = logs / time.strftime("verify_movej_%Y%m%d_%H%M%S.json")
        dump.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        print(f"原始采样：{dump}")
        return 0
    finally:
        recorder.restore()
        try:
            controller.client.command("rob.mot.stopMove(2)")
        except Exception:  # noqa: BLE001 - 清理阶段不能覆盖原始错误
            pass
        controller.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("waypoints.json"))
    parser.add_argument("--axes", default="1,2,7", help="哪几个轴各加 deg，逗号分隔，默认 1,2,7（三个轴能看出顺序和是否同时走）")
    parser.add_argument("--deg", type=float, default=2.0, help=f"每个轴转多少度，默认 2，最多 {MAX_DEG:g}")
    parser.add_argument("--seconds", type=float, default=40.0, help="单程最多等多久，默认 40")
    parser.add_argument("--execute", action="store_true", help="真正运动；不带只打印计划")
    parser.add_argument("--prepare", action="store_true", help="运动前照一键启动的做法清残留任务、清报警、上使能（会和 --execute 一起用）")
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        args.axes = [int(a) for a in args.axes.split(",") if a.strip()]
        build_target([0.0] * 7, args.axes, args.deg)   # 只为校验参数
        if not 5 <= args.seconds <= 300:
            raise ValueError("seconds 必须在 5~300 之间")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"参数或配置有误：{exc}", file=sys.stderr)
        return 2
    if args.execute:
        try:
            return execute(args, config)
        except KeyboardInterrupt:
            print("\n被中断；已发 stopMove(2)，未自动下使能。", file=sys.stderr)
            return 130
        except BaseException as exc:
            print(f"\n测量停止：{type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
    print(plan_text([0.0] * 7, build_target([0.0] * 7, args.axes, args.deg), args.axes, args.deg, args.seconds))
    print("\n[DRY-RUN] 只打印计划。加 --execute 才会连接控制器并运动（要在现场，输入 RUN 才开始）。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
