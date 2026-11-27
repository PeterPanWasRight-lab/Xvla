#!/usr/bin/env python3
"""带安全线的「回到初始位姿」：走的和页面按钮是同一条路（teleop_bridge 的 /api/home——后端临时起 Teach 会话，
回完自动退出接管），外面用 teleop_goto_verify.py 的安全线盯着。

安全线每 0.05s 读一次位姿：本臂离开「起点到目标围成的盒子」（x/y 各加边距、下沿只留 2mm）、姿态出了计划的转角范围
（两头各留 3°）、控制器报警——先 teach_stop，0.3s 后仍越线就 estop（--shared 时只停本臂，见 teleop_goto_verify.py）。

和 teleop_goto_verify.py 的区别：目标是任意位姿（默认取采集配置里的初始位姿），臂到位后停在那里，不回起点。
安全线只管「臂有没有走出这条直线附近」，路上有没有东西要现场的人看。

在 gm-OMEN 上执行，人在急停旁：
    ~/anaconda3/envs/lerobot06/bin/python ~/hs_bridge/WebServer/teleop_home_verify.py --arm left --step precheck
    ~/anaconda3/envs/lerobot06/bin/python ~/hs_bridge/WebServer/teleop_home_verify.py --arm left --step run \
        --target-from-config --collector-offline --log ~/hs_bridge/Log/teleop_home_verify.log
    （或 --target x,y,z,rz,ry,rx 直接给目标，单位 mm / °）

  --target-from-config   目标 = /home/gm/hs_data/.collector_config.json 里的 home.pose（页面「回到初始位姿」用的就是它）
  --collector-offline    采集器没在运行时跳过「录制状态」检查
  --rebase-grace         分段回位时，会话关掉到重开之间最多等多久不算「被关闭」（默认 4s；真机切一次约 1s）
  --shared               另一条臂别人在用（含义同 teleop_goto_verify.py）

回位的逐拍记录由 teleop 写在 ~/hs_bridge/Log/teleop_home.jsonl，用 tests_offline/home_trace_report.py 看。
退出码：0 通过，1 未通过或被拒。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path


def load_verify(path: Path):
    spec = importlib.util.spec_from_file_location("teleop_goto_verify", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8010", help="robot_bridge 基址")
    parser.add_argument("--teleop", default="http://127.0.0.1:8012", help="teleop_bridge 基址")
    parser.add_argument("--collector", default="http://127.0.0.1:8011", help="采集器基址（只读录制状态）")
    parser.add_argument("--verify-script", default=str(Path(__file__).with_name("teleop_goto_verify.py")),
                        help="teleop_goto_verify.py 的位置（安全线和只读检查都从它来）")
    parser.add_argument("--step", choices=("precheck", "run"), default="precheck")
    parser.add_argument("--arm", choices=("left", "right"), default="left")
    parser.add_argument("--target-from-config", action="store_true", help="目标 = 采集配置里的初始位姿")
    parser.add_argument("--config", default="/home/gm/hs_data/.collector_config.json", help="采集配置文件")
    parser.add_argument("--target", default="", help="目标位姿 x,y,z,rz,ry,rx（mm / °）")
    parser.add_argument("--margin", type=float, default=15.0, help="允许区域 x/y 方向的边距（mm，默认 15）")
    parser.add_argument("--leg-timeout", type=float, default=120.0, help="整段回位最多等多久（秒，默认 120）")
    parser.add_argument("--rebase-grace", type=float, default=4.0, help="分段回位时会话重开最多等多久不算「被关闭」（秒）")
    parser.add_argument("--collector-offline", action="store_true", help="采集器没在运行时跳过录制状态检查")
    parser.add_argument("--shared", action="store_true", help="另一条臂别人在用：安全线不看它，越线只停本臂")
    parser.add_argument("--log", default="", help="日志另存到这个文件（默认只打印）")
    args = parser.parse_args()

    vg = load_verify(Path(args.verify_script))
    v = vg.Verifier(argparse.Namespace(url=args.url, teleop=args.teleop, collector=args.collector, arm=args.arm,
                                       log=args.log, collector_offline=args.collector_offline, shared=args.shared,
                                       auto=True, leg_timeout=args.leg_timeout, margin=args.margin))

    target = None
    if args.target_from_config:
        try:
            home = json.loads(Path(args.config).read_text(encoding="utf-8"))["home"]
            target = [float(x) for x in home["pose"][:6]]
            if home.get("arm") and home["arm"] != args.arm:
                v.log(f"✗ 配置里的初始位姿是 {home['arm']} 臂的，和 --arm {args.arm} 不一致，不开始")
                return 1
        except (OSError, ValueError, KeyError, TypeError) as exc:
            v.log(f"✗ 读不到采集配置里的初始位姿：{exc}")
            return 1
    elif args.target:
        try:
            target = [float(x) for x in args.target.split(",")]
        except ValueError:
            target = None
    if target is None or len(target) != 6:
        v.log("✗ 没有目标：加 --target-from-config，或 --target x,y,z,rz,ry,rx")
        return 1

    if args.step == "precheck":
        return 0 if v.precheck() else 1

    if not v.precheck():
        return 1
    p0 = v.pose()
    v.p0 = p0
    d = [target[i] - p0[i] for i in range(3)] + [vg.wrap180(target[i] - p0[i]) for i in range(3, 6)]
    v.log(f"起点 {vg.fmt(p0)}")
    v.log(f"目标 {vg.fmt(target)}   路程：x {d[0]:+.1f}  y {d[1]:+.1f}  z {d[2]:+.1f} mm（直线 {sum(x * x for x in d[:3]) ** 0.5:.1f} mm），"
          f"姿态 rz {d[3]:+.1f}°  ry {d[4]:+.1f}°  rx {d[5]:+.1f}°")
    v.log(f"先平移、后旋转；转角超过一次会话的范围（±28°）时分段走。允许区域：起点和目标围成的盒子，x/y 各加 {args.margin:g} mm，"
          f"下沿只留 {vg.SafetyLine.BELOW_MM:g} mm；姿态只允许在起点到目标的转角范围里（两头各留 {vg.SafetyLine.ATTITUDE_LIMIT_DEG:g}°）；"
          f"臂一越线先 teach_stop" + ("（共用模式：只停本臂）" if v.shared else "，仍越线就 estop"))
    vg.SafetyLine.REBASE_GRACE_S = args.rebase_grace
    v.safety.arm_box([p0, target], None if v.shared else v.pose(v.other), args.margin)
    v.safety.start()
    t0 = time.monotonic()
    ok = True
    try:
        v._assert_at_start()
        v._leg(1, 1, "回到初始位姿", target, p0)
    except vg.Abort as exc:
        v.log(f"✗ {exc}"); ok = False
    except Exception as exc:  # noqa: BLE001
        v.log(f"✗ 后端出错：{exc}"); ok = False
    # 收尾：和 teleop_goto_verify.Verifier.run 一样——一定退出接管；会话若还活着，再补一次 teach_stop
    try:
        v.t.post("/api/stop", {})
    except Exception as exc:  # noqa: BLE001
        v.log(f"  /api/stop 没成功：{exc}")
    try:
        if (v.b.get("/api/health").get("teach") or {}).get("active"):
            v.log("  !! 退出接管后会话仍然活跃，补发 teach_stop")
            v.b.post("/api/cmd", {"op": "teach_stop", "confirm": True})
    except Exception as exc:  # noqa: BLE001
        v.log(f"  收尾时读/发失败：{exc}")
    v.safety.stop_evt.set()
    v.safety.join(timeout=2.0)
    if v.safety.read_errors:
        v.log(f"  （安全线读状态失败 {v.safety.read_errors} 次）")
    try:
        final = v.pose()
        mm, deg = vg.gap(final, target)
        health, ts = v.b.get("/api/health"), v.t.get("/api/status")
    except Exception as exc:  # noqa: BLE001
        v.log(f"✗ 收尾后读不到状态：{exc}")
        return 1
    v.log(f"全程 {time.monotonic() - t0:.1f}s；结束时 {args.arm} 臂位姿 {vg.fmt(final)}，离目标 {mm:.2f} mm / {deg:.2f}°；"
          f"峰值速度约 {v.safety.max_speed:.0f} mm/s、{v.safety.max_rot_speed:.1f}°/s"
          + (f"；分段回位重开会话 {v.safety.rebases_seen} 次" if v.safety.rebases_seen else ""))
    teach, lock = health.get("teach") or {}, health.get("lock") or {}
    v.log(f"Teach 会话：{'仍在' if teach.get('active') else '已关'}   "
          f"运动锁：{'仍被占' if lock.get('locked') else '已释放'}   teleop state={ts.get('state')}")
    if v.safety.actions:
        v.log(f"  安全线下发过：{v.safety.actions}")
    if ok and (mm > 1.0 or deg > 0.5):
        v.log(f"✗ 最后停在离目标太远的地方：{mm:.2f} mm / {deg:.2f}°"); ok = False
    if teach.get("active") or lock.get("locked"):
        v.log("✗ 收尾后会话或运动锁没有释放"); ok = False
    v.log("臂留在目标位姿上（不回起点）" if ok else "臂停在中途，没有回到目标")
    v.log("通过" if ok else "未通过")
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("被 Ctrl-C 打断")
        sys.exit(130)
