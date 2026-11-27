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

# ================================================================== 新旧版本的回位用时（真跑各自的代码）
# 用法：TELEOP_MODULE=<teleop_bridge.py 的路径> homing_time_cmp.py
# 每个用例给出：总用时、平移/旋转分别在动的时间、重开次数、补步次数、峰值速度
import sys

CASES = (("230mm + 169°（今早的回位）", [26, 228, -15, 169]), ("平移 230mm", [26, 228, -15]), ("转 169°", [0, 0, 0, 169]),
         ("30mm", [0, 0, 30]), ("5mm", [0, 0, 5]), ("转 25°（一段）", [0, 0, 0, 25]), ("30mm + 转 25°", [0, 0, 30, 25]))


def my_reset(k, seed=3):
    if teleop.state == "active":
        teleop.stop()
    time.sleep(0.1)
    ctrl[0] = LatencyController(START, latency=0.25, p_stop=0.0, seed=seed, k=k)
    with sim.lock:
        sim.__init__()
    mouse.axes = {}
    teleop._trace = collections.deque(maxlen=1_000_000)


def goal_of(offset):
    offset = list(offset) + [0.0] * (6 - len(offset))
    return [START[i] + offset[i] for i in range(3)] + [wrap(START[i] + offset[i]) for i in range(3, 6)]


def measure(offset, k):
    my_reset(k)
    http("POST", T + "/api/start", {"arm": "left", "channel": "teach"})
    time.sleep(0.5)
    goal = goal_of(offset)
    t0 = time.monotonic()
    http("POST", T + "/api/goto", {"arm": "left", "target": goal})
    while time.monotonic() - t0 < 200:
        s = http("GET", T + "/api/status")
        if not s["homing"]:
            break
        time.sleep(0.05)
    dur = time.monotonic() - t0
    tr = [e for e in http("GET", T + "/api/trace")["trace"] if e["homing"]]
    v_mm = v_deg = 0.0
    move_t = [0.0, 0.0]                    # 平移在动的时间、旋转在动的时间
    for a, b in zip(tr[1:], tr[:-1]):
        dt = a["t"] - b["t"]
        if dt <= 0:
            continue
        mm = sum((a["pose"][i] - b["pose"][i]) ** 2 for i in range(3)) ** 0.5 / dt
        deg = max(abs(wrap(a["pose"][i] - b["pose"][i])) for i in range(3, 6)) / dt
        v_mm, v_deg = max(v_mm, mm), max(v_deg, deg)
        if mm > 1.0:
            move_t[0] += dt
        if deg > 0.5:
            move_t[1] += dt
    if teleop.state == "active":
        teleop.stop()
    return s, dur, move_t, v_mm, v_deg


try:
    print(f"代码：{MODULE}")
    print(f"参数：推进 {tb.HOME_SPEED_MM_S:g}mm/s {tb.HOME_SPEED_DEG_S:g}°/s，领先 {tb.HOME_LEAD_MM:g}mm {tb.HOME_LEAD_DEG:g}°，"
          f"开头等停稳 {getattr(tb, 'HOME_STILL_FIRST_TICKS', tb.HOME_STILL_TICKS) / 10:g}s，重开前 {tb.HOME_REBASE_TICKS / 10:g}s")
    for k in (9.0, 2.0, 1.25, 1.0):
        print(f"[假臂跟踪系数 k={k:g}（真机：旋转约 1.25，平移约 2）]")
        for label, off in CASES:
            s, dur, mt, v_mm, v_deg = measure(off, k)
            reb = s.get("rebases") or 0
            per = f"，平均每段 {dur / (reb + 1):.1f}s" if reb else ""
            print(f"  {'ok  ' if s['home_ok'] else 'FAIL'} {label}：{dur:.1f}s（平移在动 {mt[0]:.1f}s，旋转在动 {mt[1]:.1f}s，"
                  f"重开 {reb} 次{per}，补步 {s.get('home_fixes') or 0} 次），峰值 {v_mm:.0f}mm/s {v_deg:.1f}°/s"
                  + ("" if s["home_ok"] else f" ← {s['home_error']}"))
finally:
    if teleop.state == "active":
        teleop.stop()
    Path("/tmp/xvla_scratch/teleop_cfg_test.json").unlink(missing_ok=True)
