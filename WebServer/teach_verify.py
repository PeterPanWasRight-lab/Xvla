#!/usr/bin/env python3
"""Teach_Move 流式通道的真机分级验证。只走 robot_bridge 的 HTTP 接口，不直接连控制器。

每一步都是独立的一次运行，前一步通过再做下一步（在 gm-OMEN 上执行）：

    ~/anaconda3/envs/lerobot06/bin/python ~/hs_bridge/WebServer/teach_verify.py --step precheck
    ~/anaconda3/envs/lerobot06/bin/python ~/hs_bridge/WebServer/teach_verify.py --step A

  precheck  只读。检查 bridge、运动锁、报警、是否已有 Teach 会话、双臂位姿，
            并打印后面几步将要下发的目标
  A         零目标起会话（会让全部轴组上使能）：Teach_Move 起来后机械臂应保持不动
  B         平移：目标 = 起点位姿 X +1 mm，到位后回起点
  C         旋转：目标 = 起点位姿绕基坐标系 Z 轴 +1°（核对 InPos[3:6] 的轴序），到位后回起点
  D         Teach 会话之后普通 moveToPoint 仍可用：cartesian X +1 mm 往返

会话期间有两个后台线程：

  保活线程  每 0.5 s 发一次 teach_target——bridge 规定 3 s 收不到 teach_target 就自动关会话
  安全线    每 0.1 s 读一次臂位姿；偏离「本步允许的位置」超过阈值 → teach_stop；仍越线 → estop
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # HSrealRobot 与 WebServer 同级
from HSrealRobot._protocol.hrcs3 import (  # noqa: E402  与 bridge 同一套欧拉角数学
    _euler_zyx_deg_to_matrix,
    _matrix_to_euler_zyx_deg,
)

LOG_PATH = HERE.parent / "Log" / "teach_verify.log"


def log(message: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
    print(line, flush=True)
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


class Abort(Exception):
    """本步无法继续（被拒、越线、超时）。调用方负责收掉会话。"""


def wrap180(d: float) -> float:
    return (d + 180.0) % 360.0 - 180.0


def dist_mm(p, q) -> float:
    return max(abs(p[0] - q[0]), abs(p[1] - q[1]), abs(p[2] - q[2]))


def rot_deg(p, q) -> float:
    return max(abs(wrap180(p[3] - q[3])), abs(wrap180(p[4] - q[4])), abs(wrap180(p[5] - q[5])))


def fmt(p) -> str:
    return "[" + ", ".join(f"{v:+.3f}" for v in p[:6]) + "]"


def rotated(start, axis: str, deg: float) -> list:
    """起点姿态绕基坐标系某个轴转 deg 度后的姿态（与 bridge 的 relative_pose_for_target 同一套算法）。"""
    turn = {"z": [deg, 0.0, 0.0], "y": [0.0, deg, 0.0], "x": [0.0, 0.0, deg]}[axis]
    return [float(v) for v in _matrix_to_euler_zyx_deg(_euler_zyx_deg_to_matrix(turn) @ _euler_zyx_deg_to_matrix(start[3:6]))]


def attitude_change(before, after) -> list:
    """到位后的姿态变化（rz, ry, rx，圆周差）。"""
    return [wrap180(after[3 + i] - before[3 + i]) for i in range(3)]


class Bridge:
    def __init__(self, url: str, timeout: float = 4.0) -> None:
        self.url, self.timeout = url.rstrip("/"), timeout

    def get(self, path: str) -> dict:
        with urllib.request.urlopen(self.url + path, timeout=self.timeout) as r:
            return json.loads(r.read())

    def post(self, path: str, body: dict) -> tuple[int, dict]:
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            try:
                return e.code, json.loads(e.read() or b"{}")
            except ValueError:
                return e.code, {"error": f"HTTP {e.code}"}


class SafetyLine(threading.Thread):
    """每 0.1 s 读一次位姿并盯着三条线：本臂越界、另一条臂移动、控制器报警。"""

    OTHER_LIMIT_MM = 3.0

    def __init__(self, bridge: Bridge, arm: str, other: str) -> None:
        super().__init__(name="safety-line", daemon=True)
        self.b, self.arm, self.other = bridge, arm, other
        self.stop = threading.Event()
        self._lock = threading.Lock()
        self._ref = self._other_ref = None
        self._mm = self._deg = 0.0
        self.last_pose: list | None = None
        self.last_other: list | None = None
        self.last_sys_state = None
        self.reached_pose: list | None = None   # 最近一次「到位」时的位姿
        self.tripped: str | None = None
        self.actions: list[tuple] = []          # 安全线自己下发的指令（teach_stop / estop）
        self.session_expected = False           # True 表示「会话应该在跑」；这时它若消失就记到 closed
        self.closed: str | None = None
        self.task_states: dict[int, int] = {}   # 会话期间看到的 NFS 任务状态计数
        self.max_left = 0.0                     # 本臂相对「允许位置」的最大偏差（mm）
        self.max_other = 0.0                    # 另一条臂相对起始位姿的最大偏移（mm）
        self.read_errors = 0

    def expect(self, ref, mm: float, deg: float) -> None:
        with self._lock:
            self._ref, self._mm, self._deg = [float(v) for v in ref[:6]], mm, deg

    def expect_other(self, ref) -> None:
        with self._lock:
            self._other_ref = [float(v) for v in ref[:6]]

    def relax(self) -> None:
        with self._lock:
            self._ref = None

    def _trip(self, reason: str) -> None:
        if self.tripped is not None:
            return
        self.tripped = reason
        log(f"  !! 安全线触发：{reason}")
        status, resp = self.b.post("/api/cmd", {"op": "teach_stop", "confirm": True})
        self.actions.append(("teach_stop", status, resp))
        log(f"  !! 已下发 teach_stop → HTTP {status} {resp}")
        # 技能退出时 HOLD 保持原位；如果 0.3 s 后仍越线，说明没停住，急停全部轴组
        time.sleep(0.3)
        with self._lock:
            ref, mm, deg = self._ref, self._mm, self._deg
        try:
            pose = self.b.get("/api/state")["arms"][self.arm]["pose"][:6]
        except Exception as exc:  # noqa: BLE001
            log(f"  !! 越线后读位姿失败：{exc}")
            pose = None
        if ref is not None and pose is not None and (dist_mm(pose, ref) > mm + 0.2 or rot_deg(pose, ref) > deg + 0.2):
            status, resp = self.b.post("/api/cmd", {"op": "estop", "arm": self.arm, "confirm": True})
            self.actions.append(("estop", status, resp))
            log(f"  !! teach_stop 后仍越线，已下发 estop → HTTP {status} {resp}")

    def run(self) -> None:
        while not self.stop.wait(0.1):
            try:
                state = self.b.get("/api/state")
                teach = self.b.get("/api/health")["teach"]
            except Exception as exc:  # noqa: BLE001
                self.read_errors += 1
                if self.read_errors in (1, 20):
                    log(f"  读状态失败（第 {self.read_errors} 次）：{exc}")
                continue
            self.read_errors = 0
            if self.session_expected and not teach.get("active"):
                reason = teach.get("last_error") or teach.get("stream_error") or "未知原因"
                if self.closed is None:
                    log(f"  !! 会话中途被关闭：{reason}")
                self.closed = self.closed or reason
            self.last_pose = [float(v) for v in state["arms"][self.arm]["pose"][:6]]
            self.last_other = [float(v) for v in state["arms"][self.other]["pose"][:6]]
            self.last_sys_state = state.get("sys_state")
            with self._lock:
                ref, mm, deg, other_ref = self._ref, self._mm, self._deg, self._other_ref
            if teach.get("active"):
                key = teach.get("task_state")
                self.task_states[key] = self.task_states.get(key, 0) + 1
            if self.tripped is not None:
                continue
            if ref is not None:
                d_mm, d_deg = dist_mm(self.last_pose, ref), rot_deg(self.last_pose, ref)
                self.max_left = max(self.max_left, d_mm)
                if d_mm > mm or d_deg > deg:
                    self._trip(f"{self.arm} 臂偏离允许位置 {d_mm:.2f} mm / {d_deg:.2f}°（上限 {mm} / {deg}）")
                    continue
            if other_ref is not None:
                d = dist_mm(self.last_other, other_ref)
                self.max_other = max(self.max_other, d)
                if d > self.OTHER_LIMIT_MM:
                    self._trip(f"{self.other} 臂偏离起始位姿 {d:.2f} mm（上限 {self.OTHER_LIMIT_MM}）")
                    continue
            if self.last_sys_state not in (0, None):
                self._trip(f"控制器报警 sysState={self.last_sys_state}")


class KeepAlive(threading.Thread):
    """会话期间每 0.5 s 重发一次当前目标，顺带就是断流看门狗的心跳。"""

    def __init__(self, bridge: Bridge, arm: str) -> None:
        super().__init__(name="keep-alive", daemon=True)
        self.b, self.arm = bridge, arm
        self.stop = threading.Event()
        self._lock = threading.Lock()
        self._target: list | None = None
        self._on = False
        self.sent = 0
        self.clamped = 0
        self.errors: list[str] = []

    def set_target(self, pose) -> None:
        with self._lock:
            self._target, self._on = [float(v) for v in pose[:6]], True

    def off(self) -> None:
        with self._lock:
            self._on = False

    def _send_once(self) -> None:
        with self._lock:
            target = list(self._target) if self._on and self._target else None
        if target is None:
            return
        status, resp = self.b.post("/api/cmd", {"op": "teach_target", "arm": self.arm,
                                                "confirm": True, "target": target})
        if status != 200:
            if len(self.errors) < 3:
                self.errors.append(f"HTTP {status} {resp.get('error')}")
            return
        self.sent += 1
        self.clamped += int(bool(resp.get("result", {}).get("clamped")))

    def run(self) -> None:
        while not self.stop.wait(0.5):
            self._send_once()


def wait_reached(safety: SafetyLine, target, tol_mm: float, tol_deg: float, timeout: float) -> tuple[float, float]:
    """等臂到达目标附近（连续 3 次读数都在容差内）。返回 (用时 s, 过程中最大偏差 mm)。"""
    t0, steady, worst = time.perf_counter(), 0, 0.0
    while time.perf_counter() - t0 < timeout:
        if safety.tripped:
            raise Abort("安全线触发")
        if safety.closed:
            raise Abort(f"会话中途被关闭：{safety.closed}")
        pose = safety.last_pose
        if pose is not None:
            worst = max(worst, dist_mm(pose, target))
            steady = steady + 1 if (dist_mm(pose, target) <= tol_mm and rot_deg(pose, target) <= tol_deg) else 0
            if steady >= 3:
                safety.reached_pose = list(pose)
                return time.perf_counter() - t0, worst
        time.sleep(0.05)
    raise Abort(f"{timeout:.0f} s 内没到位：当前 {fmt(safety.last_pose)}，目标 {fmt(target)}")


class Verifier:
    def __init__(self, args) -> None:
        self.args = args
        self.b = Bridge(args.url)
        self.arm, self.other = args.arm, "right" if args.arm == "left" else "left"
        self.safety = SafetyLine(self.b, self.arm, self.other)
        self.keep = KeepAlive(self.b, self.arm)

    # ---- 只读信息 ----
    def health(self) -> dict:
        return self.b.get("/api/health")

    def teach_active(self) -> bool:
        return bool(self.health()["teach"].get("active"))

    # ---- 各步骤 ----
    def precheck(self) -> bool:
        health, state = self.health(), self.b.get("/api/state")
        teach, lock = health["teach"], health["lock"]
        left, right = state["arms"]["left"]["pose"][:6], state["arms"]["right"]["pose"][:6]
        log(f"bridge pid {health.get('pid')}  connected={health.get('connected')}  allow_motion={health.get('allow_motion')}")
        log(f"运动锁：{'被 ' + str(lock.get('holder')) + ' 持有' if lock.get('locked') else '空闲'}   "
            f"Teach 会话：{'活跃（' + str(teach.get('arm')) + '）' if teach.get('active') else '无'}   "
            f"上次失败原因：{teach.get('last_error') or '无'}")
        log(f"控制器 sysState={state.get('sys_state')}  采样 {state.get('fast_hz')} Hz")
        log(f"左臂位姿 {fmt(left)}   右臂位姿 {fmt(right)}")
        log("注意：bridge 不记录使能状态；A/B/C 的 teach_start 会让全部轴组上使能")
        arm = self.args.arm
        start = left if arm == "left" else right
        d, a = self.args.delta_mm, self.args.delta_deg
        log(f"以当前{arm}臂位姿为起点，后续步骤将下发：")
        log(f"  B 平移目标 x{d:+g} mm：{fmt([start[0] + d, *start[1:]])}")
        log(f"  C 旋转目标 绕基坐标 {self.args.axis.upper()} {a:+g}°：{fmt([*start[:3], *rotated(start, self.args.axis, a)])}")
        ok = True
        if not health.get("connected") or not state.get("connected"):
            log("✗ bridge 未连上控制器"); ok = False
        if not health.get("allow_motion"):
            log("✗ bridge 以只读模式启动（--no-motion）"); ok = False
        if teach.get("active"):
            log("✗ 已有 Teach 会话在运行，先 teach_stop"); ok = False
        if lock.get("locked"):
            log("✗ 运动锁被占用（3D 鼠标接管中？）"); ok = False
        if state.get("sys_state") != 0:
            log(f"✗ 控制器有报警 sysState={state.get('sys_state')}"); ok = False
        log("只读检查通过" if ok else "只读检查未通过")
        return ok

    def start_session(self, rotation: bool) -> list:
        body = {"op": "teach_start", "arm": self.arm, "confirm": True, "rotation": rotation}
        if self.args.mode is not None:
            body["mode"] = self.args.mode
        status, resp = self.b.post("/api/cmd", body)
        if status != 200:
            detail = self.health()["teach"].get("last_error") or ""
            raise Abort(f"teach_start 被拒（HTTP {status}）：{resp.get('error')} {detail}")
        result = resp["result"]
        log(f"  teach_start 返回 200；上线指令：{result.get('instruction')}")
        log(f"  UDP 下发通道：{result.get('tx')}   起点位姿 {fmt(result['start_pose'])}")
        start = [float(v) for v in result["start_pose"]]
        # 立刻开始保活：bridge 规定 3 s 收不到 teach_target 就自动关会话，不能等状态再发
        #（2026-11-24 第一次真机验证就是等状态等过了 3 s，被看门狗收掉的）
        self.keep.set_target(start)
        self.keep._send_once()
        self.safety.session_expected = True
        deadline, seen = time.perf_counter() + 2.0, set()
        while time.perf_counter() < deadline:
            if self.safety.tripped:
                raise Abort("安全线触发")
            if self.safety.closed:
                raise Abort(f"会话刚起就被关闭：{self.safety.closed}")
            teach = self.health()["teach"]
            seen.add(teach.get("task_state"))
            if teach.get("task_state") is not None:
                break
            time.sleep(0.1)
        log(f"  监控线程读到 NFS 任务状态 {teach.get('task_state')}"
            f"（手册：2=就绪 3=运行 5=错误；本控制器上 Teach 在等数据时报什么值待确认）")
        return start

    def stop_session(self) -> None:
        self._stop_problem = None
        status, resp = self.b.post("/api/cmd", {"op": "teach_stop", "confirm": True})
        result = resp.get("result", {})
        log(f"  teach_stop → HTTP {status} stopped={result.get('stopped')} confirmed={result.get('confirmed')}")
        if status != 200 or result.get("stopped") and not result.get("confirmed"):
            self._stop_problem = f"关闭未确认：{resp}"
        elif result.get("stopped") is False:
            # 我们自己起的会话，收尾时却已经不在了：多半是技能 FAULT 或流线程挂了
            self._stop_problem = (f"收尾时会话已经不在了（teach_stop 返回无会话）："
                                  f"{self.health()['teach'].get('last_error') or '无失败记录'}")
        if self._stop_problem:
            log(f"  !! {self._stop_problem}")
        for _ in range(20):
            if not self.teach_active():
                return
            time.sleep(0.1)
        log("  !! teach_stop 之后会话仍然活跃")

    def step_a(self) -> bool:
        start_pose = self.safety.last_pose
        other_pose = self.safety.last_other
        log(f"步骤 A：零目标起会话，保持 {self.args.hold:g} s。允许漂移 ≤ {self.args.a_limit_mm:g} mm / 1.0°")
        self.safety.expect(start_pose, self.args.a_limit_mm, 1.0)
        self.safety.expect_other(other_pose)
        start = self.start_session(rotation=False)
        self.safety.expect(start, self.args.a_limit_mm, 1.0)
        self.keep.set_target(start)
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < self.args.hold:
            if self.safety.tripped:
                raise Abort("安全线触发")
            if self.safety.closed:
                raise Abort(f"会话中途被关闭：{self.safety.closed}")
            time.sleep(0.05)
        return True

    def _move_and_back(self, label: str, target, start) -> bool:
        log(f"  目标 {label}：{fmt(target)}")
        self.safety.expect(target, 3.0, 3.0)
        self.keep.set_target(target)
        self.keep._send_once()
        t1, worst1 = wait_reached(self.safety, target, 0.3, 0.3, 6.0)
        log(f"  到位用时 {t1:.2f} s，过程中最大偏差 {worst1:.2f} mm，实测 {fmt(self.safety.last_pose)}")
        reached = list(self.safety.last_pose)
        self.safety.expect(start, 3.0, 3.0)
        self.keep.set_target(start)
        self.keep._send_once()
        t2, worst2 = wait_reached(self.safety, start, 0.3, 0.3, 6.0)
        log(f"  回起点用时 {t2:.2f} s，最大偏差 {worst2:.2f} mm，实测 {fmt(self.safety.last_pose)}")
        return reached

    def step_b(self) -> bool:
        log(f"步骤 B：平移 X {self.args.delta_mm:+g} mm 再回起点")
        start = self.start_session(rotation=False)
        self.safety.expect(start, 3.0, 1.0)
        return self._move_and_back("平移", [start[0] + self.args.delta_mm, *start[1:]], start)

    def step_c(self) -> bool:
        a, axis = self.args.delta_deg, self.args.axis
        log(f"步骤 C：绕基坐标系 {axis.upper()} 轴 {a:+g}° 再回起点（核对 InPos[3:6] 是否按 Rz/Ry/Rx 解释）")
        start = self.start_session(rotation=True)
        self.safety.expect(start, 1.5, 3.0)
        reached = self._move_and_back("旋转", [*start[:3], *rotated(start, axis, a)], start)
        change = attitude_change(start, reached)
        log(f"  姿态变化 rz/ry/rx = {change[0]:+.3f}° / {change[1]:+.3f}° / {change[2]:+.3f}°"
            f"（指令：绕 {axis.upper()} 轴 {a:+g}°）")
        return True

    def step_d(self) -> bool:
        d = self.args.delta_mm
        log(f"步骤 D：Teach 之后用普通 cartesian（moveToPoint）X {d:+g} mm 往返")
        start = self.safety.last_pose
        self.safety.expect(start, 3.0, 1.0)

        def go(target):
            body = {"op": "cartesian", "arm": self.arm, "confirm": True,
                    "target": dict(zip(("x", "y", "z", "rz", "ry", "rx"), [float(v) for v in target]))}
            status, resp = self.b.post("/api/cmd", body)
            if status != 200:
                raise Abort(f"cartesian 被拒（HTTP {status}）：{resp.get('error')}")
            self.safety.expect(target, 3.0, 3.0)
            t, worst = wait_reached(self.safety, target, 0.3, 0.3, 15.0)
            log(f"  到位用时 {t:.2f} s，最大偏差 {worst:.2f} mm，实测 {fmt(self.safety.last_pose)}")

        go([start[0] + d, *start[1:]])
        go(start)
        return True

    # ---- 调度 ----
    def run(self) -> int:
        self.safety.start()
        time.sleep(0.4)  # 让安全线先读到一次位姿
        steps = {"A": self.step_a, "B": self.step_b, "C": self.step_c, "D": self.step_d}
        if self.args.step == "precheck":
            ok = self.precheck()
            self.safety.stop.set()
            return 0 if ok else 1
        ok, own_session, problems = self.precheck(), False, []
        self.keep.start()
        try:
            if not ok:
                raise Abort("前置检查未通过，本步不执行")
            own_session = self.args.step in "ABC"  # teach_start 一旦可能发出，收尾必须停会话
            steps[self.args.step]()
            if self.args.step == "A" and self.safety.max_left > self.args.a_limit_mm - 0.5:
                raise Abort(f"零目标保持期间漂移 {self.safety.max_left:.2f} mm，"
                            f"超过 {self.args.a_limit_mm - 0.5:g} mm")
        except Abort as exc:
            problems.append(str(exc))
            log(f"✗ {exc}")
        finally:
            self.keep.off()
            self.safety.session_expected = False  # 接下来是自己收会话，别再当成「会话中途消失」
            if own_session:  # 只停自己起的会话；前置检查失败时已有的会话不是我们的
                self.stop_session()
            time.sleep(1.0)
            self.safety.stop.set()
            self.safety.join(timeout=2.0)
            self.keep.stop.set()
            if getattr(self, "_stop_problem", None):
                problems.append(self._stop_problem)
        s = self.safety
        log(f"本步汇总：本臂最大偏差 {s.max_left:.2f} mm，另一条臂最大偏移 {s.max_other:.2f} mm，"
            f"任务状态计数 {s.task_states}，保活发送 {self.keep.sent} 次（被限速 {self.keep.clamped} 次）"
            f"{'' if not self.keep.errors else '，保活报错 ' + '; '.join(self.keep.errors)}")
        if s.tripped:
            problems.append(f"安全线触发：{s.tripped}")
            log(f"安全线下发的指令：{[(action, status) for action, status, _ in s.actions]}")
        health = self.health()
        after = self.b.get("/api/state")
        if health["teach"].get("active"):
            problems.append("Teach 会话没有收掉")
        if after.get("sys_state") != 0:
            problems.append(f"控制器报警 sysState={after.get('sys_state')}")
        log(f"收尾后：sysState={after.get('sys_state')}  Teach 会话={'活跃' if health['teach'].get('active') else '无'}  "
            f"{self.arm} 臂 {fmt(after['arms'][self.arm]['pose'][:6])}  {self.other} 臂 {fmt(after['arms'][self.other]['pose'][:6])}")
        log("✗ 本步未通过：" + "；".join(problems) if problems else "✓ 本步通过")
        return 1 if problems else 0


def main() -> int:
    global LOG_PATH
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--step", required=True, choices=("precheck", "A", "B", "C", "D"))
    parser.add_argument("--url", default="http://127.0.0.1:8010")
    parser.add_argument("--arm", default="left", choices=("left", "right"))
    parser.add_argument("--mode", type=int, choices=(0, 32), help="Teach_Move 的 MODE；不填用 cell_config 的默认值")
    parser.add_argument("--delta-mm", type=float, default=1.0)
    parser.add_argument("--delta-deg", type=float, default=1.0)
    parser.add_argument("--axis", default="z", choices=("x", "y", "z"), help="步骤 C 绕基坐标系的哪个轴转")
    parser.add_argument("--hold", type=float, default=5.0, help="步骤 A 保持秒数")
    parser.add_argument("--a-limit-mm", type=float, default=1.5, help="步骤 A 允许的最大漂移（安全线）")
    parser.add_argument("--log", default=str(LOG_PATH), help="日志文件（默认 hs_bridge/Log/teach_verify.log）")
    args = parser.parse_args()
    LOG_PATH = Path(args.log)
    log(f"===== 步骤 {args.step}  臂={args.arm}  mode={args.mode if args.mode is not None else '默认'} =====")
    return Verifier(args).run()


if __name__ == "__main__":
    sys.exit(main())
