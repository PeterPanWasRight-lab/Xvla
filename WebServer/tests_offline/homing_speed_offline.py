#!/usr/bin/env python3
"""离线测试：teleop_bridge 的流式回位，配【带反应延迟的假控制器】（按 2026-11-25 真机逐拍记录建模）。
真实的 teleop_bridge 走 HTTP，假状态桥 / 假控制器 / 假 3D 鼠标。全部本机回环，不碰真机。"""
import collections
import importlib.util
import json
import random
import subprocess
import sys
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = "/Users/meelab/peterpanWorkspace/Xvla"
SCRIPT = ROOT + "/WebServer/teleop_goto_verify.py"
VLOG = "/tmp/xvla_scratch/goto_verify_test.log"
B, T, C = "http://127.0.0.1:18094", "http://127.0.0.1:18095", "http://127.0.0.1:18096"
START = [594.547, -562.208, 791.827, 17.482, 6.287, 178.2]      # 2026-11-25 真机测试的起点
OTHER = [648.362, -136.008, 989.206, -162.169, 27.068, -176.128]
OK = [True]
wrap = lambda d: (d + 180.0) % 360.0 - 180.0          # noqa: E731
wrap180 = wrap


def check(cond, msg):
    OK[0] = OK[0] and bool(cond)
    print(("  ok   " if cond else "  FAIL ") + msg)


def http(method, url, body=None, timeout=5):
    import urllib.request
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json"} if data else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"{method} {url} → HTTP {exc.code} {(exc.read() or b'').decode('utf-8', 'replace')[:200]}") from None


# ------------------------------------------------------------------ 假控制器
class LatencyController:
    """控制器执行目标的增量；目标每次变化后要 latency 秒臂才开始响应。臂朝「延迟后的目标」走
    （速度 = K×偏差，封顶 VMAX）。跟着目标走到头时，可能停在离目标 BAND 以内（差 0–1.5mm，概率 p_stop）。
    停下之后再来增量：
      - 刚停不到 0.3s 就来——只执行这个增量（旧差额被「忘掉」；2026-11-25 10:05 记录）
      - 已经停稳（≥0.3s）才来——分两段：先回到上一个目标、停 0.6s、再走到新目标（11:36 记录）
      - 停稳后的小增量（≤ SMALL）且上一次是停在目标上的：完整执行"""
    K, VMAX, VMAX_DEG = 9.0, 80.0, 45.0        # 真机记录：领先 8mm 时约 65mm/s、2.3mm 时约 21mm/s
    BAND, SMALL, SLOW = 1.5, 3.0, 25.0

    def __init__(self, pose, latency=0.25, p_stop=0.5, seed=0, pause=0.6, k=9.0):
        self.lock = threading.RLock()
        self.pose = list(pose)
        self.latency, self.p_stop, self.rng = latency, p_stop, random.Random(seed)
        self.k = k                           # 跟踪系数 (mm/s)/mm：取小一点臂就跟不上推进，到位时会差一点停住
        self.pause = pause                     # 分两段走时，中间停多久（真机 11:36 那次约 0.8s）
        now = time.monotonic()
        self.hist = [(now, list(pose))]             # (时刻, 当时目标的快照)
        self.latched = [True] * 6        # 停着（在目标上，或差 BAND 以内），等下一个增量
        self.latch_t = [now] * 6
        self.small = [False] * 6         # 当前这个增量按「小步长完整执行」处理
        self.will_latch = [False] * 6
        self.in_band = [True] * 6
        self.abs2 = [False] * 6          # 分两段走：先回上一个目标、停一下、再去新目标
        self.stage = [2] * 6
        self.pause_until = [0.0] * 6
        self.old_ref = [pose[i] for i in range(6)]      # 分两段走时先回到的「上一个目标」
        self.frozen = False                     # 注入故障：臂不动
        self.hold = False                       # teach_stop / estop 之后保持不动
        self.last_ref = None
        self.offset = [0.0] * 6          # 停住时没走完的差额：之后被「忘掉」，臂只执行新的增量
        self.ref_t = [now] * 6                 # 延迟后的目标上次是什么时候变的

    def set_target(self, target):
        with self.lock:
            self.hist.append((time.monotonic(), list(target)))

    def _delta(self, i, a, b):
        return (a - b) if i < 3 else wrap180(a - b)

    def step(self, dt):
        with self.lock:
            if self.frozen or self.hold:
                return
            now = time.monotonic()
            ref = self.hist[0][1]
            for t, v in self.hist:
                if t <= now - self.latency:
                    ref = v
                else:
                    break
            while len(self.hist) > 2 and self.hist[1][0] <= now - self.latency - 0.5:
                self.hist.pop(0)
            if self.last_ref is None:
                self.last_ref = list(ref)
            for i in range(6):
                e = self._delta(i, ref[i], self.pose[i] + self.offset[i]) if i < 3 else wrap180(ref[i] - self.pose[i] - self.offset[i])
                d_ref = self._delta(i, ref[i], self.last_ref[i])
                if abs(d_ref) > 1e-9:                     # 新增量到了
                    self.ref_t[i] = now
                    if self.latched[i] and not self.small[i]:
                        if now - self.latch_t[i] >= 0.3:
                            self.abs2[i], self.stage[i], self.old_ref[i] = True, 1, self.last_ref[i]
                            self.offset[i] = 0.0
                        elif abs(e) <= self.SMALL:
                            self.small[i] = True
                    self.latched[i] = False
                vmax = (self.VMAX if i < 3 else self.VMAX_DEG) * (0.4 if self.small[i] else 1.0)
                speed = self.k * abs(e)
                v = 0.0 if self.latched[i] else max(-vmax, min(vmax, speed if e >= 0 else -speed))
                if self.abs2[i] and not self.latched[i]:
                    e1 = self._delta(i, self.old_ref[i], self.pose[i])
                    if self.stage[i] == 1:
                        if abs(e1) < 0.03:
                            self.stage[i], self.pause_until[i] = 2, now + self.pause
                            v = 0.0
                        else:
                            v = max(-vmax, min(vmax, self.k * e1))
                    elif now < self.pause_until[i]:
                        v = 0.0
                self.pose[i] = (self.pose[i] + v * dt) if i < 3 else wrap(self.pose[i] + v * dt)
                if self.small[i]:
                    if abs(e) < 0.03:
                        self.small[i], self.latched[i], self.latch_t[i] = False, True, now
                        self.offset[i] = self._delta(i, ref[i], self.pose[i])
                    continue
                inside = abs(e) <= self.BAND
                if inside and not self.in_band[i]:        # 刚进带：这一次到不到位，现在抽签
                    self.will_latch[i] = self.rng.random() < self.p_stop
                self.in_band[i] = inside
                # 只有目标已经静止一会儿（臂是真的「到位了」）才可能停住；目标还在移动时臂连续跟着走
                if inside and self.will_latch[i] and abs(v) < self.SLOW and now - self.ref_t[i] >= 0.3:
                    self.latched[i], self.latch_t[i] = True, now
                    self.abs2[i] = False
                if self.abs2[i]:
                    e_now = self._delta(i, ref[i], self.pose[i])
                    if abs(e_now) < 0.03 and self.stage[i] == 2 and now >= self.pause_until[i]:
                        self.latched[i], self.latch_t[i], self.abs2[i] = True, now, False
                        self.offset[i] = e_now
                if not self.abs2[i] and abs(e) < 0.03:
                    self.latched[i], self.latch_t[i] = True, now
                if self.latched[i] and not self.small[i]:
                    self.offset[i] = self._delta(i, ref[i], self.pose[i])
            self.last_ref = list(ref)


ctrl = [LatencyController(START)]


def sim_loop():
    last = time.monotonic()
    while True:
        time.sleep(0.002)
        now = time.monotonic()
        # 时间步长封顶：机器负载高时这个线程会被卡住一两秒，按真实时间补走的话假臂会「瞬移」
        #（2026-11-25 见过 208mm/s、冲过起点 16mm——模型的速度上限只有 80mm/s）
        ctrl[0].step(min(now - last, 0.02))
        last = now


# ------------------------------------------------------------------ 假状态桥
class Sim:
    def __init__(self):
        self.lock = threading.RLock()
        self.token, self.teach, self.origin, self.rel = None, False, None, [0.0] * 6
        self.commands, self.estopped = [], False
        self.starts = 0
        self.fail_start_at = None          # 注入故障：第 N 次 teach_start 失败
        self.range_rejects = 0

    def cmd(self, body):
        with self.lock:
            op = body.get("op")
            if op == "teach_start":
                self.starts += 1
                if self.fail_start_at == self.starts:
                    return 500, {"error": "启动 Teach_Move 指令失败：控制器返回 5"}
                if self.teach:
                    return 500, {"error": "Teach 会话已在运行"}
                if body.get("teleop_token") != self.token:
                    return 409, {"error": "运动锁 token 不对"}
                c = ctrl[0]
                with c.lock:
                    c.hold, c.hist = False, [(time.monotonic(), list(c.pose))]
                    self.teach, self.origin, self.rel = True, list(c.pose), [0.0] * 6
                    c.set_target(c.pose)
                return 200, {"ok": True, "result": {"start_pose": list(self.origin), "instruction": "...", "tx": ["channel2.InPos"]}}
            if op == "teach_target":
                if not self.teach:
                    return 500, {"error": "没有活跃的 Teach 会话，先 teach_start"}
                if body.get("teleop_token") != self.token:
                    return 409, {"error": "运动锁 token 不对"}
                tg = body["target"]
                new = [(tg[i] - self.origin[i]) if i < 3 else wrap(tg[i] - self.origin[i]) for i in range(6)]
                if any(abs(v) > 300 for v in new[:3]) or any(abs(v) > 30 for v in new[3:]):
                    self.range_rejects += 1
                    return 400, {"error": "目标超出 Teach 会话活动范围"}
                delta = [(new[i] - self.rel[i]) if i < 3 else wrap(new[i] - self.rel[i]) for i in range(6)]
                for i in range(6):                      # bridge 的限速：120mm/s、45°/s × 0.1s
                    delta[i] = max(-12.0 if i < 3 else -4.5, min(12.0 if i < 3 else 4.5, delta[i]))
                    self.rel[i] = (self.rel[i] + delta[i]) if i < 3 else wrap(self.rel[i] + delta[i])
                target = [(self.origin[i] + self.rel[i]) if i < 3 else wrap(self.origin[i] + self.rel[i]) for i in range(6)]
                ctrl[0].set_target(target)
                return 200, {"ok": True, "result": {"relative": list(self.rel), "clamped": False}}
            if op == "teach_stop":
                was, self.teach = self.teach, False
                with ctrl[0].lock:
                    ctrl[0].latched = [True] * 6       # HOLD：立刻停住
                    ctrl[0].hold = True
                return 200, {"ok": True, "result": {"stopped": was, "confirmed": was}}
            if op == "estop":
                self.estopped, self.teach = True, False
                with ctrl[0].lock:
                    ctrl[0].latched = [True] * 6
                    ctrl[0].hold = True
            return 200, {"ok": True, "result": {"queued": True}}


sim = Sim()


class Bridge(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _j(self, obj, status=200):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        with sim.lock, ctrl[0].lock:
            if self.path == "/api/state":
                return self._j({"connected": True, "sys_state": 0, "errors": [],
                                "arms": {"left": {"pose": list(ctrl[0].pose), "errors": [], "tcp_calib_residual_mm": 0.0},
                                         "right": {"pose": list(OTHER), "errors": [], "tcp_calib_residual_mm": 0.0}}})
            if self.path == "/api/health":
                return self._j({"ok": True, "connected": True, "allow_motion": True, "pid": 1,
                                "lock": {"locked": sim.token is not None, "holder": "x" if sim.token else None, "age_s": None},
                                "teach": {"active": sim.teach, "arm": "left" if sim.teach else None,
                                          "task_state": 3 if sim.teach else None, "stream_error": "", "last_error": ""}})
        self._j({"error": "未知路由"}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        with sim.lock:
            sim.commands.append((self.path, body.get("op")))
            if self.path == "/api/lock":
                if sim.token:
                    return self._j({"error": "运动锁被占用"}, 409)
                sim.token = "tok"
                return self._j({"token": "tok"})
            if self.path == "/api/unlock":
                if body.get("token") == sim.token:
                    sim.token = None
                return self._j({"ok": True})
            if self.path == "/api/lock/heartbeat":
                return self._j({"ok": True}) if body.get("token") == sim.token else self._j({"error": "锁已易主"}, 409)
            if self.path == "/api/cmd":
                status, obj = sim.cmd(body)
                return self._j(obj, status)
        self._j({"error": "未知路由"}, 404)


class Collector(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        body = json.dumps({"state": "idle"}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


# ------------------------------------------------------------------ 真实的 teleop_bridge + 假鼠标
import os
MODULE = os.environ.get("TELEOP_MODULE", ROOT + "/WebServer/teleop_bridge.py")
spec = importlib.util.spec_from_file_location("teleop_bridge", MODULE)
tb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tb)


class TestTeleop(tb.Teleop):
    def _load_cfg(self) -> None:      # 不读机器上真实的 teleop 配置（轴对调、增益、反向和测试假设的不一样）
        self.cfg_path = Path("/tmp/xvla_scratch/teleop_cfg_test.json")
        super()._load_cfg()
# 回位逐拍记录（Log/teleop_home.jsonl）：离线时让它写到临时目录，专项里核对
DUMP_LOG = Path("/tmp/xvla_scratch/dumptest/Log")
DUMP_LOG.mkdir(parents=True, exist_ok=True)
(DUMP_LOG / "teleop_home.jsonl").unlink(missing_ok=True)
tb.__file__ = "/tmp/xvla_scratch/dumptest/WebServer/teleop_bridge.py"


class FakeMouse:
    product_name, connected = "FakeMouse", True

    def __init__(self):
        self.axes, self.n, self._pushed = {}, 0, False

    def read(self):
        # 真鼠标松手时会补发一条回零报告，之后静止不再发。原来的假鼠标松手后什么都不发，读数要等 0.5s
        # 才被判过期——机器快的时候「松手后立刻点回位」会被当成还在推杆（2026-11-26 在 gm-OMEN 上暴露）
        pushed = bool(self.axes)
        if pushed or self._pushed:
            self.n += 1
        self._pushed = pushed
        return types.SimpleNamespace(t=self.n / 110.0, buttons=[0, 0],
                                     **{k: self.axes.get(k, 0.0) for k in ("x", "y", "z", "yaw", "pitch", "roll")})


mouse = FakeMouse()
tb.Teleop._open_device = lambda self: setattr(self, "dev", mouse)
tb.Teleop._close_device = lambda self: setattr(self, "dev", None)
teleop = TestTeleop(B)
teleop.cfg_path = Path("/tmp/xvla_scratch/teleop_cfg_test.json")
tb.Handler.teleop = teleop


def serve(handler, port):
    srv = ThreadingHTTPServer(("127.0.0.1", port), handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()


serve(Bridge, 18094)
serve(tb.Handler, 18095)
serve(Collector, 18096)
threading.Thread(target=sim_loop, daemon=True).start()


# ------------------------------------------------------------------ 用例
def reset(latency=0.25, p_stop=0.5, seed=0, frozen=False, pose=None, pause=0.6, k=9.0):
    if teleop.state == "active":
        teleop.stop()
    time.sleep(0.1)
    ctrl[0] = LatencyController(pose or START, latency=latency, p_stop=p_stop, seed=seed, pause=pause, k=k)
    ctrl[0].frozen = frozen
    with sim.lock:
        sim.__init__()
    mouse.axes = {}
    teleop._trace = collections.deque(maxlen=1_000_000)   # 长回位（95s）的逐拍记录要留全，默认只留 30s


def takeover():
    http("POST", T + "/api/start", {"arm": "left", "channel": "teach"})
    time.sleep(0.5)


def homing_ticks_now():
    tr = http("GET", T + "/api/trace")["trace"]
    out = []
    for k, e in enumerate(tr):
        if e["homing"]:
            out.append((e, tr[k - 1] if k else e))
    return out


LAST = {"trace": None}


def go(goal, timeout=200):
    """发回位请求，等它结束。返回 (结束时的状态, 用时)；结束那一刻的逐拍记录放在 LAST["trace"]。
    上限 200s：后端给回位的超时预算最长 180s（大转角分段走，每重开一次会话要等臂停稳）。"""
    t0 = time.monotonic()
    http("POST", T + "/api/goto", {"arm": "left", "target": goal})
    while time.monotonic() - t0 < timeout:
        s = http("GET", T + "/api/status")
        if not s["homing"]:
            LAST["trace"] = http("GET", T + "/api/trace")["trace"]
            LAST["status"] = s
            return s, time.monotonic() - t0
        time.sleep(0.05)
    raise AssertionError("回位一直没结束")


def homing_ticks_now():
    tr = LAST["trace"] or []
    out = []
    for k, e in enumerate(tr):
        if e["homing"]:
            out.append((e, tr[k - 1] if k else e))
    if not out and tr:
        st = LAST["status"]
        print("    [没抓到回位记录] state", st["state"], "| home_ok", st["home_ok"], "| home_error", st["home_error"],
              "| error", st.get("error"), "| 记录", len(tr), "条，最后一条", {k: tr[-1][k] for k in tr[-1] if k != "pose"})
    return out


def analyse(ticks, goal, start):
    """返回：目标最大冲过头(mm/°)、臂最大冲过头、到位前 3 拍是否静止、峰值速度(mm/s)、残差(mm/°)。
    姿态轴一律按圆周差算：目标角跨 ±180° 缝时（比如从 17° 转 169° 到 -173.5°）直接相减会算出「冲过头 6°」，
    实际那只是缝另一侧的路途（2026-11-26 提速专项里 169° 的用例因此误报）。"""
    dirs = [(1.0 if goal[i] >= start[i] else -1.0) if i < 3 else
            (1.0 if wrap(goal[i] - start[i]) >= 0 else -1.0) for i in range(6)]

    def beyond(e, i):          # 目标在轴 i 上越过 goal 多少（带方向）
        return (e["tgt"][i] - goal[i]) if i < 3 else wrap(e["tgt"][i] - goal[i])

    over_cmd = max(max(0.0, beyond(e, i) * dirs[i]) for e, _ in ticks for i in range(6))
    over_pose = max(max(0.0, (e["pose"][i] - goal[i]) * dirs[i]) for e, _ in ticks for i in range(3))
    # 目标第一次越过 goal 的那一拍之前（匀速推进阶段），目标不许超过 goal
    first_fix = next((k for k, (e, _) in enumerate(ticks)
                      if any(beyond(e, i) * dirs[i] > 1e-6 for i in range(6))), len(ticks))
    over_ramp = max(max(0.0, beyond(e, i) * dirs[i]) for e, _ in ticks[:first_fix] for i in range(6))
    last3 = ticks[-3:]
    still_end = all(max(abs(a["pose"][i] - b_["pose"][i]) for i in range(3)) < 0.05 for (a, _), (b_, _) in zip(last3[1:], last3[:-1]))
    vmax = 0.0
    for (a, _), (b_, _) in zip(ticks[1:], ticks[:-1]):
        dt = a["t"] - b_["t"]
        if dt > 0:
            vmax = max(vmax, max(abs(a["pose"][i] - b_["pose"][i]) for i in range(3)) / dt)
    final = ticks[-1][0]["pose"]
    res_mm = max(abs(final[i] - goal[i]) for i in range(3))
    res_deg = max(abs(wrap(final[i] - goal[i])) for i in range(3, 6))
    return over_ramp, over_cmd, over_pose, still_end, vmax, res_mm, res_deg


def case(label, offset, latency=0.25, p_stop=0.5, seed=0, max_s=12.0, max_speed=70.0):
    reset(latency=latency, p_stop=p_stop, seed=seed)
    takeover()
    offset = list(offset) + [0.0] * (6 - len(offset))
    goal = [START[i] + offset[i] for i in range(3)] + [wrap(START[i] + offset[i]) for i in range(3, 6)]
    s, dur = go(goal)
    ticks = homing_ticks_now()
    over_ramp, over_fix, over_pose, still_end, vmax, rmm, rdeg = analyse(ticks, goal, START)
    stopped = [c[1] for c in sim.commands if c[1] in ("teach_stop", "estop")]
    good = (s["home_ok"] and rmm <= tb.HOME_TOL_MM and rdeg <= tb.HOME_TOL_DEG and over_ramp <= 1e-6
            and over_fix <= max(tb.HOME_FIX_MM, tb.HOME_FIX_DEG) + 1e-6 and over_pose <= 0.2
            and still_end and dur <= max_s and vmax <= max_speed and stopped == [] and sim.teach and sim.token == "tok")
    check(good, f"{label}：{'到位' if s['home_ok'] else '未到位（' + s['home_error'] + '）'} 用时 {dur:.1f}s，残差 {rmm:.2f}mm/{rdeg:.2f}°，"
                f"推进阶段目标冲过头 {over_ramp:.3f}，补步最多越过 {over_fix:.2f}，臂冲过头 {over_pose:.2f}mm，结束前静止={still_end}，峰值 {vmax:.0f}mm/s")
    return s, dur, ticks


# ================================================================== 提速专项（2026-11-26）
print("[提速专项：新参数 vs 第六版参数，同一个假控制器（延迟 0.25s）]")
NEW = {k: getattr(tb, k) for k in ("HOME_SPEED_MM_S", "HOME_SPEED_DEG_S", "HOME_LEAD_MM", "HOME_LEAD_DEG",
                                   "HOME_STILL_FIRST_TICKS", "HOME_REBASE_TICKS")}
_goto_v7 = tb.Teleop.goto


def use(version):
    for k, v in NEW.items():
        setattr(tb, k, v)
    # 第六版：按钮回位开头也要等臂停稳（没有 assume_still）
    tb.Teleop.goto = (lambda self, body, assume_still=False: _goto_v7(self, body)) if version == "old" else _goto_v7
    if version == "old":                       # 第六版的参数：开头和停下都要等 1.5s、重开前等 1s
        tb.HOME_SPEED_MM_S, tb.HOME_SPEED_DEG_S = 40.0, 10.0
        tb.HOME_LEAD_MM, tb.HOME_LEAD_DEG = 14.0, 2.5
        tb.HOME_STILL_FIRST_TICKS = tb.HOME_STILL_TICKS
        tb.HOME_REBASE_TICKS = 10


def goal_of(offset):
    offset = list(offset) + [0.0] * (6 - len(offset))
    return [START[i] + offset[i] for i in range(3)] + [wrap(START[i] + offset[i]) for i in range(3, 6)]


def run(offset, k=9.0, seed=3, p_stop=0.5, pause=0.6):
    reset(p_stop=p_stop, seed=seed, k=k, pause=pause)
    takeover()
    goal = goal_of(offset)
    s, dur = go(goal)
    ticks = homing_ticks_now()
    return s, dur, ticks, analyse(ticks, goal, START)


def button(offset, k=9.0, p_stop=0.0):
    """没接管时点按钮那条路：返回 (状态, 总用时, 从发出请求到目标第一次移动的时间)。"""
    reset(p_stop=p_stop, seed=5, k=k)
    goal = goal_of(offset)
    t0 = time.monotonic()
    http("POST", T + "/api/home", {"arm": "left", "target": goal})
    while time.monotonic() - t0 < 120:
        s = http("GET", T + "/api/status")
        if s["state"] != "active":
            break
        time.sleep(0.05)
    tr = http("GET", T + "/api/trace")["trace"]
    home_ticks = [e for e in tr if e["homing"]]
    first = next((e for e in home_ticks if max(abs(a - b) for a, b in zip(e["tgt"], home_ticks[0]["tgt"])) > 1e-6), None)
    return s, time.monotonic() - t0, (first["t"] - home_ticks[0]["t"]) if first else None


def lead_mm(ticks):
    return max(sum((e["tgt"][i] - e["pose"][i]) ** 2 for i in range(3)) ** 0.5 for e, _ in ticks)


def lead_deg(ticks):
    return max(abs(wrap(e["tgt"][3] - e["pose"][3])) for e, _ in ticks)


try:
    for label, off in (("230mm + 169°（今早那种回位）", [26, 228, -15, 169]), ("平移 230mm", [26, 228, -15]),
                       ("转 169°", [0, 0, 0, 169]), ("30mm", [0, 0, 30]), ("5mm", [0, 0, 5]), ("60° 分 3 段", [0, 0, 0, 60])):
        for k in (9.0, 2.0, 1.25):
            use("old"); so, do_, _, ro = run(off, k=k, p_stop=0.0)
            use("new"); sn, dn, tn, rn = run(off, k=k, p_stop=0.0)
            tag = f"{label}，假臂{'快' if k > 5 else ('慢' if k > 1.5 else '很慢（今早旋转那样）')}"
            # 第六版参数那一遍只做参照：臂慢的时候它会自己超时失败（预算按旋转 4°/s 估的），不算新参数的问题
            check(sn["home_ok"] and rn[5] <= 0.5 and rn[6] <= 0.3 and rn[3] and rn[1] <= 4.0 + 1e-6 and rn[0] <= 1e-6,
                  f"{tag}：第六版参数 {do_:.1f}s{'' if so['home_ok'] else '（没走完：' + so['home_error'] + '）'} → 新参数 {dn:.1f}s；新参数下残差 {rn[5]:.2f}mm/{rn[6]:.2f}°，"
                  f"推进阶段目标冲过头 {rn[0]:.3f}，补步最多越过 {rn[1]:.2f}，臂冲过头 {rn[2]:.2f}mm，峰值 {rn[4]:.0f}mm/s，重开 {sn.get('rebases')} 次")
            if k <= 5:
                check(dn < do_, f"{tag}：新参数更快（快 {do_ / dn:.1f} 倍）")

    print("[短回位和第六版一样：领先量到不了上限]")
    for label, off in (("5mm", [0, 0, 5]), ("转 2°", [0, 0, 0, 2])):
        use("old"); so, do_, to, ro = run(off, k=2.0, p_stop=0.0)
        use("new"); sn, dn, tn, rn = run(off, k=2.0, p_stop=0.0)
        lim = (5.0, 0.0) if len(off) == 3 else (0.0, 2.0)
        check(so["home_ok"] and sn["home_ok"] and max(lead_mm(to), lead_mm(tn)) <= lim[0] + 1e-6
              and max(lead_deg(to), lead_deg(tn)) <= lim[1] + 1e-6,
              f"{label}：最大领先量 第六版 {lead_mm(to):.1f}mm/{lead_deg(to):.2f}°、新 {lead_mm(tn):.1f}mm/{lead_deg(tn):.2f}°（都到不了上限）；用时 {do_:.1f}s → {dn:.1f}s")

    print("[长回位：领先量到 20mm / 10°，目标不超过 goal]")
    use("new")
    s, dur, ticks, r = run([0, 0, 100], k=2.0, p_stop=0.0)
    check(s["home_ok"] and 15.0 < lead_mm(ticks) <= tb.HOME_LEAD_MM + 0.01 and r[0] <= 1e-6,
          f"平移 100mm（假臂慢）：领先量最大 {lead_mm(ticks):.1f}mm；到位 {r[5]:.2f}mm，补步 {s.get('home_fixes') or 0} 次，用时 {dur:.1f}s")
    s, dur, ticks, r = run([0, 0, 0, 25], k=2.0, p_stop=0.0)
    check(s["home_ok"] and 6.0 < lead_deg(ticks) <= tb.HOME_LEAD_DEG + 0.01 and r[0] <= 1e-6,
          f"旋转 25°（一段）：领先量最大 {lead_deg(ticks):.1f}°；到位 {r[6]:.2f}°，补步 {s.get('home_fixes') or 0} 次，用时 {dur:.1f}s")
    s, dur, ticks, r = run([80, 80, 0], k=2.0, p_stop=0.0)
    per_axis = max(max(abs(e["tgt"][i] - e["pose"][i]) for i in range(3)) for e, _ in ticks)
    check(s["home_ok"] and 15.0 < lead_mm(ticks) <= tb.HOME_LEAD_MM + 0.01 and r[0] <= 1e-6,
          f"平移 x+80 y+80（斜着走）：合领先量最大 {lead_mm(ticks):.1f}mm、单个轴最大 {per_axis:.1f}mm（按轴各给 20 的话合量能到 28）；用时 {dur:.1f}s")

    print("[分段回位：每一段都按 10° 领先走]")
    s, dur, ticks, r = run([0, 0, 30, 60], k=2.0, p_stop=0.0)
    leads = [wrap(e["tgt"][3] - e["pose"][3]) for e, _ in ticks]
    check(s["home_ok"] and s.get("rebases") == 2 and max(leads) > 8.0,
          f"30mm 再转 60°（3 段）：领先量到过 {max(leads):.1f}°，重开 {s.get('rebases')} 次，用时 {dur:.1f}s")

    print("[每次回位写一条逐拍记录 Log/teleop_home.jsonl（/api/trace 只留 30s）]")
    recs = [json.loads(l) for l in (DUMP_LOG / "teleop_home.jsonl").read_text(encoding="utf-8").splitlines()]
    r = recs[-1]
    tk = r["ticks"]
    check(len(recs) >= 5 and r["ok"] and r["rebases"] == 2 and r["fixes"] == (s.get("home_fixes") or 0)
          and r["seconds"] == s.get("home_seconds") and len(tk) >= len(ticks) and all(len(x) == 16 for x in tk),
          f"这次回位记了 {len(tk)} 拍（逐拍接口里 {len(ticks)} 拍），重开 {r['rebases']} 次、补步 {r['fixes']} 次、"
          f"{r['seconds']}s，文件里一共 {len(recs)} 次回位")
    check(abs(tk[0][1] - START[0]) < 0.01 and abs(tk[0][7] - START[0]) < 0.01
          and all(-180 <= x[j] <= 180 and abs(x[7]) > 100 for x in tk for j in (10, 11, 12)),
          f"平移原样记（第 1 拍 x = {tk[0][1]:.3f}，目标 x = {tk[0][7]:.3f}），目标姿态都记在 ±180° 以内")
    check(r["params"]["HOME_LEAD_MM"] == tb.HOME_LEAD_MM and r["params"]["HOME_LEAD_DEG"] == tb.HOME_LEAD_DEG,
          f"记下了当时的速度参数（领先 {r['params']['HOME_LEAD_MM']:g}mm / {r['params']['HOME_LEAD_DEG']:g}°）")

    print("[按钮回位开头不再白等 1.5s]")
    use("old"); so, do_, st_o = button([0, 0, 30])
    use("new"); sn, dn, st_n = button([0, 0, 30])
    check(so["home_ok"] and sn["home_ok"] and st_o >= 1.3 and st_n <= 0.4,
          f"按钮回位 30mm：目标第一次移动 第六版 {st_o:.2f}s → 新 {st_n:.2f}s；总用时 {do_:.1f}s → {dn:.1f}s")

    print("[必须补步时照样收敛：假臂慢、到位时一定差一点停住、补步后控制器停 0.8–1.4s]")
    use("new")
    for off in ([0, 0, 30], [0, 0, 30, 20], [26, 228, -15, 169]):
        for pause, lat in ((0.8, 0.25), (1.4, 0.5)):
            s, dur, ticks, r = run(off, k=2.0, seed=21, p_stop=1.0, pause=pause) if lat == 0.25 else (None, None, None, None)
            if lat != 0.25:
                reset(p_stop=1.0, seed=21, pause=pause, latency=lat, k=2.0); takeover()
                goal = goal_of(off); s, dur = go(goal); ticks = homing_ticks_now(); r = analyse(ticks, goal, START)
            check(s["home_ok"] and r[5] <= 0.5 and r[6] <= 0.3 and 1 <= (s.get("home_fixes") or 0) <= 6 and r[2] <= 0.2,
                  f"{off}，停 {pause}s / 延迟 {lat}s：到位 {dur:.1f}s，残差 {r[5]:.2f}mm/{r[6]:.2f}°，补步 {s.get('home_fixes')} 次，臂冲过头 {r[2]:.2f}mm")
finally:
    use("new")
    if teleop.state == "active":
        teleop.stop()
    Path("/tmp/xvla_scratch/teleop_cfg_test.json").unlink(missing_ok=True)
    print("\n全部通过" if OK[0] else "\n存在失败项")
    sys.exit(0 if OK[0] else 1)
