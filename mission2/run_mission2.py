#!/usr/bin/env python3
"""mission2 启动入口：默认只演练；--execute 且点位标定完整时才连接硬件。"""

from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mission2.orchestrator import Mission2, MissionLogger, print_plan, validate_config
from mission2.vision_runner import VisionRunner


def check_no_colleague_training() -> None:
    result = subprocess.run(["ps", "-eo", "args"], check=True, capture_output=True, text=True)
    active = [line.strip() for line in result.stdout.splitlines()
              if "lerobot.rl." in line and ("learner" in line or "actor" in line)]
    if active:
        raise RuntimeError("检测到同事的 lerobot RL 进程，拒绝启动：" + "；".join(active))


def _bridge_health() -> dict:
    """只读访问本机状态桥；显式禁用代理，连接拒绝单独交给上层判断。"""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open("http://127.0.0.1:8010/api/health", timeout=1.0) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, ConnectionRefusedError):
            raise exc.reason
        raise


def _ss_tnp() -> str:
    return subprocess.run(["ss", "-tnp"], check=True, capture_output=True, text=True).stdout


def check_no_other_controller_connections(bridge_pid, controller_ip: str = "192.168.1.10",
                                          ss_runner=None) -> None:
    """连着控制器命令口的进程只能是只读状态桥。同事的 hs_teleop、测试拉起的 learner 这类直连控制器的程序
    不一定在 lerobot 名单里，这里按 TCP 连接查。看不到 pid 的连接（别的用户的进程）也算不明连接。"""
    run = ss_runner or _ss_tnp
    lines = [line for line in run().splitlines() if f"{controller_ip}:25000" in line]
    others = []
    for line in lines:
        found = re.search(r"pid=(\d+)", line)
        pid = int(found.group(1)) if found else None
        if pid is not None and pid == bridge_pid:
            continue
        if pid is None:
            others.append("看不到 pid 的连接：" + " ".join(line.split())[:120])
            continue
        try:
            args = subprocess.run(["ps", "-o", "args=", "-p", str(pid)], check=False,
                                  capture_output=True, text=True).stdout.strip()[:160] or "(进程已退出)"
        except OSError as exc:
            args = f"(读不到进程信息：{exc})"
        others.append(f"pid {pid} {args}")
    if others:
        raise RuntimeError("控制器上还有别的连接，可能有别的程序直连控制器在用机器人，拒绝启动：" + "；".join(others))


def check_single_motion_writer(health_getter=_bridge_health, ss_runner=None) -> None:
    """正式运动桥在写时拒绝成为第二写者；只读桥或桥未运行才允许。"""
    try:
        health = health_getter()
    except ConnectionRefusedError:
        print("8010 状态桥未运行：mission2 将是当前唯一运动写入进程。")
        check_no_other_controller_connections(None, ss_runner=ss_runner)
        return
    if health.get("allow_motion") is not False:
        raise RuntimeError("8010 robot_bridge 不是 --no-motion 只读模式，拒绝第二个运动写入进程")
    if (health.get("lock") or {}).get("locked"):
        raise RuntimeError("8010 运动锁仍被占用，拒绝启动 mission2")
    if (health.get("teach") or {}).get("active"):
        raise RuntimeError("8010 Teach 会话仍活跃，拒绝启动 mission2")
    check_no_other_controller_connections(health.get("pid"), ss_runner=ss_runner)
    print("8010 状态桥为 --no-motion 只读模式，且无 Teach/运动锁：单写者检查通过。")


def install_signal_handlers() -> None:
    """SIGTERM 与 Ctrl-C 走同一条清理路径（停左臂、结束视觉子进程、不下使能）。

    网页后端的“停止”先发 SIGINT、再发 SIGTERM，都依赖这里；否则 SIGTERM 会直接杀掉
    父进程，视觉子进程成为孤儿并继续驱动机器人。
    """
    def _sigterm(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _sigterm)


def countdown(seconds: float) -> None:
    if seconds <= 0:
        return
    print(f"预检通过。请确认现场清空、有人在急停旁，{seconds:g}s 后开始第一段视觉任务。", flush=True)
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        remaining = max(0, int(deadline - time.monotonic() + 0.999))
        print(f"  倒计时 {remaining}s", flush=True)
        time.sleep(min(1.0, deadline - time.monotonic()))


def execute(config: dict, mission_dir: Path, countdown_s: float) -> int:
    from mission2.controller import connect_controller

    check_no_colleague_training()
    check_single_motion_writer()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    log_dir = mission_dir / "logs"
    vision = VisionRunner(config["vision_root"], config["vision_timeouts_s"],
                          log_dir / f"mission2_{stamp}_vision.log")
    vision.validate_files()
    controller = None
    lock_path = mission_dir / ".mission2.lock"
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("拒绝：另一个 mission2 实例正在运行", file=sys.stderr)
            return 2
        logger = MissionLogger(log_dir / f"mission2_{stamp}.jsonl")
        try:
            controller = connect_controller(config)
            # 启动预检会先给没使能的臂上使能（照视觉程序 Remote.open() 的顺序），再查报警、静止和手部状态
            enabled_now = controller.preflight()
            logger.record("enable_at_start", arms=enabled_now)
            if enabled_now:
                names = "、".join(("左" if arm == "left" else "右") + "臂" for arm in enabled_now)
                print(f"启动预检：{names}原本没使能，已上使能并读回确认", flush=True)
            countdown(countdown_s)
            Mission2(config, controller, vision, logger).run()
            print(f"日志：{logger.path}")
            return 0
        finally:
            if controller is not None:
                controller.close()
            logger.close()


def main() -> int:
    install_signal_handlers()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).with_name("waypoints.json"))
    parser.add_argument("--vision-root", help="覆盖配置里的视觉工程绝对路径")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="真正运行视觉、机械臂和夹爪")
    mode.add_argument("--dry-run", action="store_true", help="只打印计划并检查配置（默认）")
    parser.add_argument("--countdown-s", type=float, default=5.0)
    args = parser.parse_args()
    if not 0 <= args.countdown_s <= 30:
        print("拒绝：--countdown-s 必须在 0~30 秒", file=sys.stderr)
        return 2

    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"读配置失败：{exc}", file=sys.stderr)
        return 2
    if args.vision_root:
        config["vision_root"] = str(Path(args.vision_root).resolve())
    print_plan(config)
    errors = validate_config(config, for_execute=args.execute)
    if errors:
        print("\n配置检查未通过：", file=sys.stderr)
        for error in errors:
            print("  - " + error, file=sys.stderr)
        return 2
    if not args.execute:
        print("\n[DRY-RUN] 配置结构完整。没有创建控制器连接，没有运行任何 --execute 视觉脚本。")
        if config.get("calibrated") is not True:
            print("注意：calibrated 仍不是 true，因此当前仍禁止真跑。")
        return 0

    try:
        # 日志和单实例锁固定放在 mission2/ 下，不跟着 --config 的文件走（方案文件在 sets/ 子目录里）
        return execute(config, Path(__file__).resolve().parent, args.countdown_s)
    except KeyboardInterrupt:
        print("\nmission2 被 Ctrl-C 中止；未自动松开夹爪或下使能。", file=sys.stderr)
        return 130
    except BaseException as exc:
        print(f"\nmission2 停止：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
