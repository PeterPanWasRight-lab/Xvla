#!/usr/bin/env python3
"""3D 鼠标「接管中流式回位」（teleop_bridge 的 /api/goto）的真机验证。只走 HTTP，不直接连控制器。

在 gm-OMEN 上执行，人在急停旁：

    ~/anaconda3/envs/lerobot06/bin/python ~/hs_bridge/WebServer/teleop_goto_verify.py --step precheck
    ~/anaconda3/envs/lerobot06/bin/python ~/hs_bridge/WebServer/teleop_goto_verify.py --step run --up 30
    ~/anaconda3/envs/lerobot06/bin/python ~/hs_bridge/WebServer/teleop_goto_verify.py --step run --up 30 --dy 60
    ~/anaconda3/envs/lerobot06/bin/python ~/hs_bridge/WebServer/teleop_goto_verify.py --step run --up 30 --drz 60
    ~/anaconda3/envs/lerobot06/bin/python ~/hs_bridge/WebServer/teleop_goto_verify.py --step run --up 30 --drz 30 --auto

  precheck  只读：bridge / 运动锁 / 报警 / 录制状态 / 工具残差 / 臂是否静止 / 3D 鼠标是否空闲
  run       起接管 → 回位到「起点正上方 up 毫米」→（给了 drz/dry/drx 时）在那个高度原地转 →
            转回 →（给了 dx/dy 时）在那个高度横移过去 → 原路回到起点 → 退出接管。
            加 --no-return 则不回起点：升上去就停并退出接管，臂留在升高后的位置
            （起点下方有东西、不想再降回去时用）。
            加 --auto 则不走接管，每一段都由后端「临时起会话、回完自动退出」——和页面
            「回到初始位姿」按钮走的是同一条路。

  --drz 是绕竖直轴转（末端位置不变，手腕原地转；夹爪里和周围要没有东西）。转角超过一次
  Teach 会话的活动范围（±28°）时分段走：后端会关掉会话、在当前位置重开一个。

run 期间有一个安全线线程：每 0.05 s 读一次位姿。本臂离开「起点与各目标点围成的盒子加边距」、
姿态出了「当前这一段计划的转角范围 ±3°」（不转的段就是偏离起点超过 3°）、另一条臂动了、
控制器报警——先 teach_stop，0.3 s 后仍越线就 estop（--shared 时改成只停本臂，见下）。
接管后先看约 0.9 s 的杆量：有人推着 3D 鼠标就直接退出，不开始回位。

别人同时在用另一条臂的时候（比如对方在开左臂、这里测右臂）：
    --shared             安全线不看另一条臂；越线时先 teach_stop，没停住就让本臂 stop
                         （stop = stopMove 本臂的轴组）。不发 estop——那是让所有轴组 stopMove，
                         会把别人正在用的那条臂也停掉
    --collector-offline  采集器没在运行时跳过「录制状态」检查（调用的人自己确认没有在录制）
  teleop 也不要用线上那一个（别人可能随时用它接管左臂），用单独起的第二个实例：
    tests_offline/teleop_side_instance.py（不读真配置、不打开 3D 鼠标、只监听 127.0.0.1），--teleop 指到它。

退出码：0 通过，1 未通过或被拒。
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


class Abort(Exception):
    """无法继续（越界、超时、接管丢失）。调用方负责退出接管。"""


def log(message: str, path: Path | None = None) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
    print(line, flush=True)
    if path is not None:
        try:
            with path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass


def wrap180(d: float) -> float:
    return (d + 180.0) % 360.0 - 180.0


def gap(a, b) -> tuple[float, float]:
    """两个位姿的差：[平移最大分量 mm, 姿态最大分量 °]（姿态按圆周差）。"""
    return (max(abs(a[i] - b[i]) for i in range(3)),
            max(abs(wrap180(a[i] - b[i])) for i in range(3, 6)))


def fmt(p) -> str:
    return "[" + ", ".join(f"{v:.3f}" for v in p) + "]"


class Api:
    """一个后端的 HTTP 调用。出错时带上对方返回的说明，在终端里直接看得懂。"""

    def __init__(self, url: str, timeout: float = 5.0) -> None:
        self.url, self.timeout = url.rstrip("/"), timeout

    def _send(self, method: str, path: str, body: dict | None) -> dict:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.url + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"} if data else {})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            detail = (e.read() or b"").decode("utf-8", "replace")[:200]
            raise RuntimeError(f"{method} {path} → HTTP {e.code} {detail}") from None
        except OSError as exc:
            raise RuntimeError(f"{method} {path} 连不上 {self.url}（{exc.__class__.__name__}）") from None

    def get(self, path: str) -> dict:
        return self._send("GET", path, None)

    def post(self, path: str, body: dict) -> dict:
        return self._send("POST", path, body)


class SafetyLine(threading.Thread):
    """每 0.05 s 读一次位姿：本臂出盒子 / 姿态偏太多 / 另一条臂动了 / 控制器报警 → 先 teach_stop，仍越线 → estop。

    2026-11-25 第一次真机测试：下沿留 5mm、0.1s 读一次，臂以约 75mm/s 往下冲，触发时已经低了 6.4mm，
    teach_stop 后又滑了 0.6mm。所以下沿收紧到 2mm、读的间隔减半。"""

    OTHER_LIMIT_MM = 3.0
    ATTITUDE_LIMIT_DEG = 3.0
    BELOW_MM = 2.0                  # 盒子下沿只留这么多：下面是桌面，往下多走一点都不该发生
    POLL_S = 0.05                   # 读位姿的间隔
    REBASE_GRACE_S = 2.0            # 会话消失后先等这么久再下结论：分段回位会关掉会话再重开（约 0.5s）

    def __init__(self, bridge: Api, arm: str, other: str, logger) -> None:
        super().__init__(name="goto-safety-line", daemon=True)
        self.b, self.arm, self.other, self.log = bridge, arm, other, logger
        self.stop_evt = threading.Event()
        self._lock = threading.Lock()
        self._box = None            # ((xmin, xmax), (ymin, ymax), (zmin, zmax))
        self._ref = None            # 起点位姿（姿态以它为准）
        self._other_ref = None      # 另一条臂的起始位姿
        self._att = None            # 当前这一段允许的姿态范围：每个姿态轴 (下限, 上限)，相对起点姿态
        self._gone_since = None     # 会话从什么时候起看不到活跃（monotonic）
        self.rebases_seen = 0       # 看到会话「消失又出现」几次（分段回位）
        self.tripped: str | None = None
        self.actions: list[str] = []        # 安全线自己下发的指令（teach_stop / estop）
        self.closed: str | None = None      # 会话中途消失的原因
        self.session_expected = False
        self.max_speed = 0.0               # 本臂峰值速度（mm/s），按相邻两次读数的位姿差估
        self.max_rot_speed = 0.0           # 本臂峰值角速度（°/s），同样按相邻两次读数估
        self.read_errors = 0
        self._last = None                  # (monotonic 时间, 位姿)
        self.no_estop = False              # True（--shared）：越线硬停用本臂的 stop，不发针对所有轴组的 estop

    def arm_box(self, points, other_ref, margin: float) -> None:
        """允许区域 = 这些点围成的盒子；x/y 各加 margin，z 上加 margin、下只留 BELOW_MM。"""
        xs, ys, zs = [p[0] for p in points], [p[1] for p in points], [p[2] for p in points]
        box = ((min(xs) - margin, max(xs) + margin), (min(ys) - margin, max(ys) + margin),
               (min(zs) - self.BELOW_MM, max(zs) + margin))
        with self._lock:
            self._box, self._ref = box, [float(v) for v in points[0][:6]]
            self._other_ref = None if other_ref is None else [float(v) for v in other_ref[:6]]   # None：不看另一条臂
            self._att = None

    def set_attitude(self, allowed) -> None:
        """接下来这一段允许的姿态范围：三个姿态轴各一个 (下限, 上限)，单位 °，相对起点姿态（圆周差）。
        默认（没设过）是起点 ±3°。"""
        with self._lock:
            self._att = [tuple(float(v) for v in a) for a in allowed]

    def outside(self, pose) -> str | None:
        """位姿出了允许区域就返回原因；在区域内返回空串；位姿读不到返回 None（不下结论）。"""
        if pose is None:
            return None
        with self._lock:
            box, ref = self._box, self._ref
        if box is None:
            return ""
        for i, name in enumerate(("x", "y", "z")):
            if not box[i][0] <= pose[i] <= box[i][1]:
                return f"{name} = {pose[i]:.1f} 超出 [{box[i][0]:.1f}, {box[i][1]:.1f}]"
        att = self._att
        for i in range(3, 6):
            rel = wrap180(pose[i] - ref[i])
            lo, hi = att[i - 3] if att else (-self.ATTITUDE_LIMIT_DEG, self.ATTITUDE_LIMIT_DEG)
            if not lo <= rel <= hi:
                return f"姿态 {('rz', 'ry', 'rx')[i - 3]} 相对起点 {rel:+.1f}°，超出 [{lo:+.0f}°, {hi:+.0f}°]"
        return ""

    def _pose(self, arm: str):
        try:
            return [float(v) for v in self.b.get("/api/state")["arms"][arm]["pose"][:6]]
        except Exception:  # noqa: BLE001
            return None

    def _trip(self, reason: str) -> None:
        if self.tripped is not None:
            return
        self.tripped = reason
        self.log(f"  !! 安全线触发：{reason}")
        try:
            self.b.post("/api/cmd", {"op": "teach_stop", "confirm": True})
            self.actions.append("teach_stop")
            self.log("  !! 已下发 teach_stop")
        except Exception as exc:  # noqa: BLE001
            self.log(f"  !! teach_stop 没发出去：{exc}")
        # 技能退出时 HOLD 保持原位；0.3 s 后位姿仍在允许区域外，就再硬停一次
        time.sleep(0.3)
        out = self.outside(self._pose(self.arm))
        if not out:
            return
        try:
            if self.no_estop:
                # 共用模式：estop 是让所有轴组 stopMove，会把别人正在用的那条臂也停掉。
                # stop 只 stopMove 本臂这个轴组，而且不依赖技能自己退出
                self.b.post("/api/cmd", {"op": "stop", "arm": self.arm, "confirm": True})
                self.actions.append("stop")
                self.log(f"  !! teach_stop 后仍越线，已下发本臂 stop（只停这个轴组；共用模式不发 estop）（{out}）")
            else:
                self.b.post("/api/cmd", {"op": "estop", "arm": self.arm, "confirm": True})
                self.actions.append("estop")
                self.log(f"  !! teach_stop 后仍越线，已下发 estop（{out}）")
        except Exception as exc:  # noqa: BLE001
            self.log(f"  !! 硬停没发出去：{exc}")

    def run(self) -> None:
        while not self.stop_evt.wait(self.POLL_S):
            try:
                state = self.b.get("/api/state")
                health = self.b.get("/api/health")
            except Exception as exc:  # noqa: BLE001
                self.read_errors += 1
                if self.read_errors in (1, 30):
                    self.log(f"  安全线读状态失败（第 {self.read_errors} 次）：{exc}")
                continue
            self.read_errors = 0
            teach = health.get("teach") or {}
            if self.session_expected and not teach.get("active"):
                # 会话看不到活跃：可能是分段回位在重开会话（关掉再开），先等一会儿再下结论
                if self._gone_since is None:
                    self._gone_since = time.monotonic()
                elif time.monotonic() - self._gone_since > self.REBASE_GRACE_S:
                    reason = teach.get("last_error") or teach.get("stream_error") or "未知原因"
                    if self.closed is None:
                        self.log(f"  !! 会话中途被关闭：{reason}")
                    self.closed = self.closed or reason
            elif teach.get("active"):
                if self._gone_since is not None:
                    self.rebases_seen += 1
                    self.log("  分段回位：Teach 会话关掉后在当前位置重开了一次")
                self._gone_since = None
            else:
                self._gone_since = None
            pose = [float(v) for v in state["arms"][self.arm]["pose"][:6]]
            other = [float(v) for v in state["arms"][self.other]["pose"][:6]]
            now = time.monotonic()
            if self._last is not None and now > self._last[0]:
                self.max_speed = max(self.max_speed, gap(pose, self._last[1])[0] / (now - self._last[0]))
                self.max_rot_speed = max(self.max_rot_speed, gap(pose, self._last[1])[1] / (now - self._last[0]))
            self._last = (now, pose)
            if self.tripped is not None:
                continue
            with self._lock:
                other_ref = self._other_ref
            if other_ref is not None and max(abs(other[i] - other_ref[i]) for i in range(3)) > self.OTHER_LIMIT_MM:
                self._trip(f"{self.other} 臂偏离起始位姿超过 {self.OTHER_LIMIT_MM} mm")
            elif state.get("sys_state") not in (0, None):
                self._trip(f"控制器报警 sysState={state.get('sys_state')}")
            else:
                out = self.outside(pose)
                if out:
                    self._trip(f"{self.arm} 臂越界：{out}  当前位姿 {fmt(pose)}")

    def check(self) -> None:
        """主流程在每个等待点调用：安全线触发或会话被关掉就中止。"""
        if self.tripped is not None:
            raise Abort(f"安全线触发：{self.tripped}")
        if self.closed is not None:
            raise Abort(f"Teach 会话中途被关闭：{self.closed}")


class Verifier:
    def __init__(self, args) -> None:
        self.args = args
        self.b = Api(args.url)
        self.t = Api(args.teleop)
        self.c = Api(args.collector)
        self.arm, self.other = args.arm, "right" if args.arm == "left" else "left"
        self.log_path = Path(args.log) if args.log else None
        self.safety = SafetyLine(self.b, self.arm, self.other, self.log)
        self.shared = bool(getattr(args, "shared", False))            # 另一条臂别人在用
        self.safety.no_estop = self.shared

    def log(self, message: str) -> None:
        log(message, self.log_path)

    def pose(self, arm: str | None = None) -> list:
        return [float(v) for v in self.b.get("/api/state")["arms"][arm or self.arm]["pose"][:6]]

    # ------------------------------------------------------------ 只读
    STILL_S = 1.5        # 起跑前连续观察这么久
    STILL_MM = 0.05      # 这段时间里位置的最大波动（静止时读数到 0.001mm 都不变）
    STILL_DEG = 0.02     # 姿态的最大波动

    def _stillness(self, seconds: float) -> tuple[float, float]:
        """连续采样 seconds 秒，返回位置的最大波动（mm）和姿态的最大波动（°，相对第一个采样，按圆周算）。"""
        first = self.pose()
        lo, hi = [0.0] * 6, [0.0] * 6
        end = time.monotonic() + seconds
        while True:
            rel = [wrap180(v - f) for v, f in zip(self.pose(), first)]
            lo = [min(a, b) for a, b in zip(lo, rel)]
            hi = [max(a, b) for a, b in zip(hi, rel)]
            if time.monotonic() >= end:
                break
            time.sleep(0.1)
        return sum((hi[i] - lo[i]) ** 2 for i in range(3)) ** 0.5, max(hi[i] - lo[i] for i in range(3, 6))

    def _assert_at_start(self) -> None:
        """马上要起会话了：臂必须还停在起点上（只读检查通过到这儿还隔了一小段时间）。"""
        mm, deg = gap(self.pose(), self.p0)
        if mm > 0.3 or deg > 0.1:
            raise Abort(f"起点位姿变了（{mm:.2f} mm / {deg:.2f}°）：有人在动臂，不开始")

    def precheck(self) -> bool:
        health, state = self.b.get("/api/health"), self.b.get("/api/state")
        teach, lock = health.get("teach") or {}, health.get("lock") or {}
        ok = True
        self.log(f"bridge pid {health.get('pid')}  connected={health.get('connected')}  allow_motion={health.get('allow_motion')}")
        self.log(f"运动锁：{'被 ' + str(lock.get('holder')) + ' 持有' if lock.get('locked') else '空闲'}   "
                 f"Teach 会话：{'活跃（' + str(teach.get('arm')) + '）' if teach.get('active') else '无'}   "
                 f"上次失败原因：{teach.get('last_error') or '无'}")
        self.log(f"控制器 sysState={state.get('sys_state')}   左臂 {fmt(state['arms']['left']['pose'][:6])}   "
                 f"右臂 {fmt(state['arms']['right']['pose'][:6])}")
        if not health.get("connected") or not state.get("connected"):
            self.log("✗ bridge 未连上控制器"); ok = False
        if not health.get("allow_motion"):
            self.log("✗ bridge 以只读模式启动"); ok = False
        if teach.get("active"):
            self.log("✗ 已有 Teach 会话在运行"); ok = False
        if lock.get("locked"):
            self.log("✗ 运动锁被占用（3D 鼠标接管中？）"); ok = False
        if state.get("sys_state") not in (0, None):
            self.log(f"✗ 控制器有报警 sysState={state.get('sys_state')}"); ok = False
        if state.get("errors") or state["arms"][self.arm].get("errors"):
            self.log(f"✗ 状态里有报错：{state.get('errors')} / {state['arms'][self.arm].get('errors')}"); ok = False
        residual = state["arms"][self.arm].get("tcp_calib_residual_mm")
        if residual is not None and residual > 1.0:
            self.log(f"✗ 工具偏置残差 {residual:.1f} mm（静止时应接近 0；坐标数据可能不对，不要动臂）"); ok = False
        try:
            ts = self.t.get("/api/status")
            self.log(f"teleop：state={ts.get('state')}  上次错误={ts.get('error') or '无'}")
            if ts.get("state") == "active":
                self.log("✗ 3D 鼠标正在接管中，先在页面上停止接管"); ok = False
            if any(abs(v) > 0.02 for v in (ts.get("vel") or {}).values()):
                self.log("✗ 3D 鼠标当前有杆量（有人推着？）"); ok = False
        except Exception as exc:  # noqa: BLE001
            self.log(f"✗ teleop 后端不可达：{exc}"); ok = False
        if getattr(self.args, "collector_offline", False):
            self.log("采集器没在运行（--collector-offline）：跳过录制状态检查")
        else:
            try:
                rec = self.c.get("/api/episode/status")
                self.log(f"采集器录制状态：{rec.get('state')}")
                if rec.get("state") != "idle":
                    self.log(f"✗ 采集器不在空闲状态（{rec.get('state')}），先停止录制"); ok = False
            except Exception as exc:  # noqa: BLE001
                self.log(f"✗ 采集器不可达：{exc}"); ok = False
        if self.shared:
            self.log(f"共用模式（--shared）：{self.other} 臂别人在用，安全线不看它；越线先 teach_stop，没停住只让本臂 stop，不发 estop")
        if ok:
            moved_mm, moved_deg = self._stillness(self.STILL_S)
            self.log(f"{self.arm} 臂 {self.STILL_S:g} s 内位姿波动 {moved_mm:.3f} mm / {moved_deg:.3f}°"
                     f"（超过 {self.STILL_MM:g} mm / {self.STILL_DEG:g}° 算在动），"
                     f"工具残差 {residual if residual is not None else '—'} mm")
            if moved_mm > self.STILL_MM or moved_deg > self.STILL_DEG:
                self.log("✗ 臂在动（有人在点动 / 推着？），等它停下再测"); ok = False
        self.log("只读检查通过" if ok else "只读检查未通过")
        return ok

    # ------------------------------------------------------------ 执行
    def _attitude_window(self, prev, target):
        """这一段允许的姿态范围：各姿态轴从「这一段的起点姿态」到「目标姿态」，两头各留 3°。
        角度都相对整个测试的起点算（圆周差），所以单段转角要小于 180°。"""
        out = []
        for i in range(3, 6):
            a, b = wrap180(prev[i] - self.p0[i]), wrap180(target[i] - self.p0[i])
            out.append((min(a, b) - SafetyLine.ATTITUDE_LIMIT_DEG, max(a, b) + SafetyLine.ATTITUDE_LIMIT_DEG))
        return out

    def _leg(self, index: int, total: int, name: str, target, prev) -> None:
        """一段回位，等它结束并核对残差。"""
        self.safety.check()                 # 上一段之后安全线已经触发过：不再起下一段
        self.safety.set_attitude(self._attitude_window(prev, target))
        t0 = time.monotonic()
        if self.args.auto:
            # 和页面按钮同一条路：后端自己起临时会话，回完自己退出
            self.safety.session_expected = False
            self.t.post("/api/home", {"arm": self.arm, "target": target})
            while True:
                self.safety.check()
                s = self.t.get("/api/status")
                if s.get("homing"):
                    self.safety.session_expected = True
                    if s.get("state") != "active":
                        raise Abort(f"接管中途丢失：{s.get('error') or s.get('state')}")
                elif self.safety.session_expected:
                    self.safety.session_expected = False          # 回位结束了，等后端自己退出接管
                if not s.get("homing") and s.get("state") != "active":
                    break
                if time.monotonic() - t0 > self.args.leg_timeout:
                    raise Abort(f"「{name}」{self.args.leg_timeout:g}s 还没结束，当前位姿 {fmt(self.pose())}，目标 {fmt(target)}")
                time.sleep(0.1)
        else:
            self.t.post("/api/goto", {"arm": self.arm, "target": target})
            while True:
                self.safety.check()
                s = self.t.get("/api/status")
                if s.get("state") != "active":
                    raise Abort(f"接管中途丢失：{s.get('error') or s.get('state')}")
                if not s.get("homing"):
                    break
                if time.monotonic() - t0 > self.args.leg_timeout:
                    raise Abort(f"「{name}」{self.args.leg_timeout:g}s 还没结束，当前位姿 {fmt(self.pose())}，目标 {fmt(target)}")
                time.sleep(0.1)
        if not s.get("home_ok"):
            raise Abort(f"「{name}」没完成：{s.get('home_error') or '未知原因'}")
        mm, deg = gap(self.pose(), target)
        seg = (f"，分段 {s['rebases']} 段" if s.get("rebases") else "") + \
              (f"，补步 {s['home_fixes']} 次" if s.get("home_fixes") else "")
        self.log(f"  {index}/{total} {name}：到位，用时 {time.monotonic() - t0:.1f}s，残差 {mm:.2f} mm / {deg:.2f}°{seg}")
        if mm > 2.0 or deg > 1.0:
            raise Abort(f"「{name}」到位偏差过大：{mm:.2f} mm / {deg:.2f}°")

    def _takeover(self) -> None:
        """起接管，并确认 3D 鼠标没有被推着。"""
        self._assert_at_start()
        self.t.post("/api/start", {"arm": self.arm, "channel": "teach"})
        self.safety.session_expected = True
        time.sleep(0.3)
        for _ in range(3):
            s = self.t.get("/api/status")
            if s.get("state") != "active":
                raise Abort(f"接管没起来：{s.get('error') or s.get('state')}")
            if s.get("channel") != "teach":
                raise Abort(f"接管走的不是 Teach 通道（channel={s.get('channel')}）")
            if any(abs(v) > 0.02 for v in (s.get("vel") or {}).values()):
                raise Abort("3D 鼠标有杆量（有人在推？），不开始回位")
            time.sleep(0.2)

    def run(self) -> int:
        if not self.precheck():
            return 1
        args = self.args
        p0 = self.pose()
        self.p0 = p0
        t1 = [p0[0], p0[1], p0[2] + args.up, *p0[3:]]
        t2 = [t1[0], t1[1], t1[2], wrap180(t1[3] + args.drz), wrap180(t1[4] + args.dry), wrap180(t1[5] + args.drx)]
        legs = [(t1, "升高", p0)]
        if args.drz or args.dry or args.drx:
            legs.append((t2, "旋转", t1))
            legs.append((t1, "转回", t2))
        if args.dx or args.dy:
            legs.append(([t1[0] + args.dx, t1[1] + args.dy, t1[2], *t1[3:]], "横移", t1))
            legs.append((t1, "横移返回", legs[-1][0]))
        if not args.no_return:
            legs.append((list(p0), "回到起点", legs[-1][0]))
        self.log(f"以当前 {self.arm} 臂位姿为起点，依次回位到{'（--auto：每一段都是后端临时起的会话）' if args.auto else '：'}")
        for target, name, _ in legs:
            self.log(f"  {name} → {fmt(target)}")
        self.log(f"允许区域边距 {args.margin:g} mm（下沿只留 {SafetyLine.BELOW_MM:g} mm）；"
                 f"姿态只允许在这一段计划的转角范围内（两头各留 {SafetyLine.ATTITUDE_LIMIT_DEG:g}°）；臂一越线先 teach_stop"
                 + ("，仍越线就让本臂 stop（共用模式：不发 estop）" if self.shared else "，仍越线就 estop"))
        self.safety.arm_box([p0] + [t for t, _, _ in legs], None if self.shared else self.pose(self.other), args.margin)
        self.safety.start()
        ok = True
        try:
            if not args.auto:
                self._takeover()
            else:
                self._assert_at_start()
            for i, (target, name, prev) in enumerate(legs, 1):
                self._leg(i, len(legs), name, target, prev)
        except Abort as exc:
            self.log(f"✗ {exc}"); ok = False
        except Exception as exc:  # noqa: BLE001
            self.log(f"✗ 后端出错：{exc}"); ok = False
        # 收尾：一定退出接管；会话若还活着，再补一次 teach_stop
        try:
            self.t.post("/api/stop", {})
        except Exception as exc:  # noqa: BLE001
            self.log(f"  /api/stop 没成功：{exc}")
        try:
            if (self.b.get("/api/health").get("teach") or {}).get("active"):
                self.log("  !! 退出接管后会话仍然活跃，补发 teach_stop")
                self.b.post("/api/cmd", {"op": "teach_stop", "confirm": True})
        except Exception as exc:  # noqa: BLE001
            self.log(f"  收尾时读/发失败：{exc}")
        self.safety.stop_evt.set()
        self.safety.join(timeout=2.0)
        if self.safety.read_errors:
            self.log(f"  （安全线读状态失败 {self.safety.read_errors} 次）")
        try:
            final = self.pose()
            mm, deg = gap(final, legs[-1][0])
            health, ts = self.b.get("/api/health"), self.t.get("/api/status")
        except Exception as exc:  # noqa: BLE001
            self.log(f"✗ 收尾后读不到状态：{exc}")
            return 1
        self.log(f"结束时 {self.arm} 臂位姿 {fmt(final)}，离最后一段的目标（{legs[-1][1]}）{mm:.2f} mm / {deg:.2f}°；"
                 f"峰值速度约 {self.safety.max_speed:.0f} mm/s、{self.safety.max_rot_speed:.1f}°/s"
                 + (f"；分段回位重开会话 {self.safety.rebases_seen} 次" if self.safety.rebases_seen else ""))
        teach, lock = health.get("teach") or {}, health.get("lock") or {}
        self.log(f"Teach 会话：{'仍在' if teach.get('active') else '已关'}   "
                 f"运动锁：{'仍被占' if lock.get('locked') else '已释放'}   teleop state={ts.get('state')}")
        if self.safety.actions:
            self.log(f"  安全线下发过：{self.safety.actions}")
        if ok and (mm > 1.0 or deg > 0.5):
            self.log(f"✗ 最后停在离目标太远的地方：{mm:.2f} mm / {deg:.2f}°"); ok = False
        if teach.get("active") or lock.get("locked"):
            self.log("✗ 收尾后会话或运动锁没有释放"); ok = False
        self.log("通过" if ok else "未通过")
        return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8010", help="robot_bridge 基址")
    parser.add_argument("--teleop", default="http://127.0.0.1:8012", help="teleop_bridge 基址")
    parser.add_argument("--collector", default="http://127.0.0.1:8011", help="采集器基址（只读录制状态）")
    parser.add_argument("--arm", choices=("left", "right"), default="left")
    parser.add_argument("--step", choices=("precheck", "run"), default="precheck")
    parser.add_argument("--up", type=float, default=30.0, help="先向上多少毫米（默认 30）")
    parser.add_argument("--dx", type=float, default=0.0, help="升高后 x 方向横移量（默认不横移）")
    parser.add_argument("--dy", type=float, default=0.0, help="升高后 y 方向横移量（默认不横移）")
    parser.add_argument("--drz", type=float, default=0.0, help="升高后绕竖直轴转多少度（正 = rz 增大；默认不转）")
    parser.add_argument("--dry", type=float, default=0.0, help="升高后绕 y 轴转多少度（会让末端倾斜，默认不转）")
    parser.add_argument("--drx", type=float, default=0.0, help="升高后绕 x 轴转多少度（会让末端倾斜，默认不转）")
    parser.add_argument("--margin", type=float, default=15.0, help="允许区域的边距（mm，默认 15）")
    parser.add_argument("--no-return", action="store_true", help="升上去就停，不回到起点（臂留在升高后的位置）")
    parser.add_argument("--leg-timeout", type=float, default=90.0, help="每一段回位最多等多久（秒；默认 90，转角大时分段走比较慢）")
    parser.add_argument("--auto", action="store_true",
                        help="不起接管：每一段都走后端的 /api/home（临时会话，回完自动退出），和页面按钮同一条路")
    parser.add_argument("--log", default="", help="日志另存到这个文件（默认只打印）")
    parser.add_argument("--shared", action="store_true",
                        help="别人同时在用另一条臂：安全线不看另一条臂；越线时先 teach_stop，没停住就让本臂 stop，"
                             "不发 estop（estop 会让所有轴组 stopMove，把别人正在用的那条臂也停掉）")
    parser.add_argument("--collector-offline", action="store_true",
                        help="采集器没在运行时跳过「录制状态」检查（调用的人自己确认没有在录制）")
    args = parser.parse_args()
    sink = Path(args.log) if args.log else None
    if args.up <= 0:
        log("✗ --up 必须大于 0：这个脚本只往上走，不往桌面方向走", sink)
        return 1
    if max(abs(args.drz), abs(args.dry), abs(args.drx)) > 170:
        log("✗ 单段转角不能超过 170°（安全线按「相对起点的角度」划范围，再大就分不清正反转）", sink)
        return 1
    try:
        verifier = Verifier(args)
        if args.step == "precheck":
            return 0 if verifier.precheck() else 1
        return verifier.run()
    except (RuntimeError, Abort) as exc:
        log(f"✗ {exc}", sink)
        return 1
    except KeyboardInterrupt:
        log("被 Ctrl-C 打断", sink)
        return 130


if __name__ == "__main__":
    sys.exit(main())
