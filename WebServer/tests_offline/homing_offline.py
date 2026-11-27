#!/usr/bin/env python3
"""离线测试：teleop_bridge 的流式回位，配【带反应延迟的假控制器】（按 2026-11-25 真机逐拍记录建模）。
真实的 teleop_bridge 走 HTTP，假状态桥 / 假控制器 / 假 3D 鼠标。全部本机回环，不碰真机。"""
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
    teleop._trace.clear()            # 逐拍记录只看本次用例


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
    姿态轴一律按圆周差算：目标角跨 ±180° 缝时直接相减会算出假的「冲过头」（2026-11-26 在提速专项里见过）。"""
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


if os.environ.get("REPRO_OLD"):
    print(f"[复现真机 2026-11-25 10:05 的失败] 被测模块：{MODULE}")
    reset(latency=0.25, p_stop=1.0, seed=5)
    takeover()
    goal = [START[0], START[1], START[2] + 30, *START[3:]]
    http("POST", T + "/api/goto", {"arm": "left", "target": goal})
    time.sleep(5.0)
    s = http("GET", T + "/api/status")
    ticks = homing_ticks_now()
    z0 = START[2]
    print("  目标dz:", " ".join(f"{e['tgt'][2] - z0:.1f}" for e, _ in ticks[:40]))
    print("  实际dz:", " ".join(f"{e['pose'][2] - z0:.1f}" for e, _ in ticks[:40]))
    hi = max(e["tgt"][2] for e, _ in ticks) - z0
    lo = min(e["pose"][2] for e, _ in ticks) - z0
    print(f"  目标最高到 +{hi:.2f}mm（goal 是 +30）；臂最低到 {lo:+.2f}mm；homing={s['homing']} home_ok={s['home_ok']}")
    print("  → 复现了：目标越过 goal 约 8mm" if hi > 36 else "  → 没复现")
    sys.exit(0)

print("[真机刚才的场景：升高 30mm 再回到起点]（延迟 0.25s，到位时有一半概率差 1.5mm 停住）")
s, dur, ticks = case("升高 30mm", [0, 0, 30])
start_pose = list(ctrl[0].pose)
t0 = time.monotonic()
s, dur2 = go(list(START))
tk = homing_ticks_now()
oramp, ofix, op, se, vm, rmm, rdeg = analyse(tk, list(START), start_pose)
check(s["home_ok"] and rmm <= 0.5 and oramp <= 1e-6 and ofix <= tb.HOME_FIX_MM and op <= 0.2 and se,
      f"回到起点：用时 {dur2:.1f}s，残差 {rmm:.2f}mm/{rdeg:.2f}°，推进阶段目标最低只到起点（冲过头 {oramp:.3f}），"
      f"臂最低低于起点 {op:.2f}mm，结束前静止={se}，峰值 {vm:.0f}mm/s")
check(sim.teach and sim.token == "tok" and teleop.state == "active" and
      [c[1] for c in sim.commands if c[1] in ("teach_start", "teach_stop")] == ["teach_start"],
      "两段之间接管、会话、运动锁都没断")

print("[250mm 的回位（朝初始位姿方向）]")
case("x+42 y+250", [42, 250, 0], max_s=12.0)

print("[纯姿态：Rz +6°；Rx 跨 ±180° 缝：178.2 → -177.8]")
case("Rz +6°", [0, 0, 0, 6, 0, 0])
reset(); takeover()
goal = list(START); goal[5] = -177.8                     # Rx 178.2 + 4 = 182.2 ≡ -177.8
s, dur = go(goal)
tk = homing_ticks_now()
oramp, ofix, op, se, vm, rmm, rdeg = analyse(tk, goal, START)
check(s["home_ok"] and rdeg <= 0.3 and oramp <= 1e-6, f"跨缝旋转：用时 {dur:.1f}s，残差 {rmm:.2f}mm/{rdeg:.2f}°，推进阶段目标冲过头 {oramp:.3f}°")

print("[不同的反应延迟 / 停住概率]")
for lat in (0.0, 0.15, 0.4):
    case(f"升高 30mm，延迟 {lat}s", [0, 0, 30], latency=lat)
for ps in (0.0, 1.0):
    for seed in (1, 2, 3):
        case(f"升高 30mm，停住概率 {ps}，种子 {seed}", [0, 0, 30], p_stop=ps, seed=seed)

print("[臂不动 → 超时]")
cls = next(c for c in vars(tb).values() if isinstance(c, type) and "_home_budget" in vars(c))
saved = cls._home_budget
cls._home_budget = lambda self, goal: 2.5
try:
    reset(frozen=True); takeover()
    s, dur = go([START[0], START[1], START[2] + 30, *START[3:]])
    check(not s["home_ok"] and "超时" in s["home_error"] and teleop.state == "active" and sim.teach,
          f"臂不动：{dur:.1f}s 后报「{s['home_error']}」，接管仍在")
finally:
    cls._home_budget = saved

print("[推杆取消回位]")
reset(); takeover()
http("POST", T + "/api/goto", {"arm": "left", "target": [START[0], START[1], START[2] + 120, *START[3:]]})
time.sleep(1.0)
mouse.axes = {"y": 0.3}
s, dur = go_wait_cancel = (None, None)
t0 = time.monotonic()
while time.monotonic() - t0 < 3:
    s = http("GET", T + "/api/status")
    if not s["homing"]:
        break
    time.sleep(0.05)
z_cancel = teleop._cmd[2]                                  # 取消那一刻回位目标在 z 上的位置
time.sleep(1.5)                                           # 推 1.5s：减掉 0.25s 反应延迟，杆量应该已经生效
mouse.axes = {}
time.sleep(0.4)
check(not s["homing"] and not s["home_ok"] and "推杆" in s["home_error"] and teleop.state == "active" and sim.teach,
      f"推杆后回位取消（{s['home_error']}），接管仍在")
# 「杆量生效」看目标：推 1.5s，目标应该推进了整个杆速积分（8mm/s × 0.3 × 1.5s ≈ 2.9–3.6mm）。
# 臂只能走 1–2mm：假控制器对每个轴的第一个增量都先停 0.6s 再走（停稳后增量的两段式），之前卡 2mm 是抽签运气
cmd_y = teleop._cmd[1] - START[1]
check(2.0 < cmd_y < 4.5 and ctrl[0].pose[1] > START[1] + 1.0,
      f"取消后杆量生效（目标 y 推进 {cmd_y:.2f}mm，臂 y 走到 {ctrl[0].pose[1] - START[1]:.1f}mm）")
# 2026-11-26 离线复现的隐患（第六版就有）：取消后引导点停在原处，臂把剩下的领先量走开之后它就落在后面，
# 手动模式的限幅把这段落差当成「要往前追」——杆按多久，目标就朝原来的回位方向走多久（推 1.8s 多走 34mm）
dz = teleop._cmd[2] - z_cancel
check(dz <= 0.5, f"取消后按着杆，回位方向上的目标不再往前走（z 目标变了 {dz:+.2f}mm；臂停在 z+{ctrl[0].pose[2] - START[2]:.1f}mm）")

print("[松手后还在滑行时点回位]")
reset(k=2.0)                                               # 假臂跟得慢：松手后要多滑一阵（跟得快的话松手时已经没什么领先量了）
takeover()
mouse.axes = {"x": 0.5}
time.sleep(1.0)
mouse.axes = {}                                           # 松手（假鼠标补发一条回零报告）
time.sleep(0.15)                                          # 让回零报告被读到：真人从松手到点按钮至少差这么多
goal = [START[0] - 30, START[1], START[2] + 20, *START[3:]]
s, dur = go(goal)
tk = homing_ticks_now()
first_move = next((k for k, (e, _) in enumerate(tk) if e["tgt"] != tk[0][0]["tgt"]), len(tk)) if tk else 0
coast = max((max(abs(e["pose"][i] - tk[0][0]["pose"][i]) for i in range(3)) for e, _ in tk[:first_move]), default=0.0)
if tk:
    oramp, ofix, op, se, vm, rmm, rdeg = analyse(tk, goal, START)
else:
    oramp = ofix = op = rmm = float("nan")
check(bool(tk) and coast > 0.2, f"点回位时臂还在滑行（回位开始后、目标还没动的那段时间里臂又走了 {coast:.2f}mm）"
      + ("" if tk else f"；回位没开始：{s['home_error']}"))
check(s["home_ok"] and rmm <= 0.5 and oramp <= 1e-6 and op <= 0.2, f"滑行中点回位：用时 {dur:.1f}s，残差 {rmm:.2f}mm，推进阶段目标没冲过目标点（{oramp:.3f}），臂冲过头 {op:.2f}mm")

print("[验证脚本整条链路：升 30 再回（真实 teleop + 延迟控制器）]")
reset(latency=0.25, p_stop=0.5, seed=7)
teleop.stop()
if Path(VLOG).exists():
    Path(VLOG).unlink()
p = subprocess.run([sys.executable, SCRIPT, "--url", B, "--teleop", T, "--collector", C, "--log", VLOG,
                    "--step", "run", "--up", "30"], capture_output=True, text=True, timeout=120)
text = (Path(VLOG).read_text() if Path(VLOG).exists() else "") + p.stdout
check(p.returncode == 0 and "通过" in text and "安全线触发" not in text
      and not [c for c in sim.commands if c[1] == "estop"],
      f"脚本退出码 {p.returncode}，安全线没触发" + ("" if p.returncode == 0 else "：" + text[-300:]))
check(max(abs(ctrl[0].pose[i] - START[i]) for i in range(3)) <= 0.6, "最后回到起点")


HOME_POSE = [636.445, -312.070, 789.950, -163.086, 2.662, -178.555]
COLLEAGUE = [722.523, -272.185, 779.790, 18.682, -1.531, -171.339]     # 2026-11-25 10:51 用户点回位前的位姿


def wait_idle_home(timeout=120):
    """临时会话回位：等回位结束、接管自动退出。"""
    t0 = time.monotonic()
    s = None
    while time.monotonic() - t0 < timeout:
        s = http("GET", T + "/api/status")
        if not s["homing"] and s["state"] != "active":
            return s, time.monotonic() - t0
        time.sleep(0.05)
    return s, time.monotonic() - t0


print("[分两段走：停稳后补一小步，臂先回旧目标、停 0.6s、再去新目标 —— 到位不能判早]")
for seed in (11, 12, 13):
    reset(p_stop=1.0, seed=seed)
    takeover()
    goal = [START[0], START[1], START[2] + 30, *START[3:]]
    s, dur = go(goal)
    tk = homing_ticks_now()
    last = [e for e, _ in tk[-4:]]
    settled = all(max(abs(a["pose"][i] - b_["pose"][i]) for i in range(3)) < 0.02 for a, b_ in zip(last[1:], last[:-1]))
    time.sleep(2.0)                                     # 判完「到位」之后臂还会不会动
    drift = max(abs(ctrl[0].pose[i] - last[-1]["pose"][i]) for i in range(3))
    rmm = max(abs(ctrl[0].pose[i] - goal[i]) for i in range(3))
    check(s["home_ok"] and rmm <= 0.5 and settled and drift < 0.05,
          f"停住概率 100%，种子 {seed}：用时 {dur:.1f}s，最终残差 {rmm:.2f}mm，判到位后 2s 内臂又走了 {drift:.2f}mm")

print("[一定要补步的回位：假臂跟得慢（k=2），到位时差约 1.5mm 停住。补步之后控制器停 0.6–1.4s（真机那次约 0.8s）、"
      "反应 0.25–0.5s —— 不能连着补步、不能判早]")
for pause, lat in ((0.6, 0.25), (1.4, 0.25), (0.6, 0.5), (1.2, 0.5)):
    reset(p_stop=1.0, seed=21, pause=pause, latency=lat, k=2.0)
    takeover()
    goal = [START[0], START[1], START[2] + 30, *START[3:]]
    s, dur = go(goal)
    tk = [e for e, _ in homing_ticks_now()]
    over = max(max(0.0, e["pose"][2] - goal[2]) for e in tk)          # 臂冲过目标多少
    below = max(max(0.0, START[2] - e["pose"][2]) for e in tk)       # 臂低于出发点多深（上升段不该有）
    rmm = max(abs(ctrl[0].pose[i] - goal[i]) for i in range(3))
    time.sleep(2.0)
    drift = max(abs(ctrl[0].pose[i] - goal[i]) for i in range(3)) - rmm
    check(s["home_ok"] and rmm <= 0.5 and 1 <= (s.get("home_fixes") or 0) <= 3 and below < 0.05 and drift < 0.05,
          f"停 {pause}s / 延迟 {lat}s：到位 用时 {dur:.1f}s，残差 {rmm:.2f}mm，补步 {s.get('home_fixes')} 次，"
          f"臂最多冲过目标 {over:.2f}mm，判到位后 2s 内又走了 {max(drift, 0):.2f}mm")

print("[分段：Rz +60°（要重开 2 次会话），先平移后旋转]")
reset(); takeover()
goal = [START[0] + 60, START[1], START[2] + 30, wrap(START[3] + 60), *START[4:]]
s, dur = go(goal)
tk = homing_ticks_now()
rdeg = max(abs(wrap(ctrl[0].pose[i] - goal[i])) for i in range(3, 6))
rmm = max(abs(ctrl[0].pose[i] - goal[i]) for i in range(3))
check(s["home_ok"] and rdeg <= 0.3 and rmm <= 0.5, f"到位：用时 {dur:.1f}s，残差 {rmm:.2f}mm/{rdeg:.2f}°")
check(s.get("rebases") == 2 and sim.range_rejects == 0 and sim.teach and sim.token == "tok" and teleop.state == "active",
      f"重开了 {s.get('rebases')} 次会话，没有一次目标超出会话范围；接管、会话、锁全程都在")
first_rot = next(k for k, (e, _) in enumerate(tk) if abs(wrap(e["tgt"][3] - START[3])) > 1e-3)
first_xyz_done = next(k for k, (e, _) in enumerate(tk) if abs(e["tgt"][2] - goal[2]) < 1e-3 and abs(e["tgt"][0] - goal[0]) < 1e-3)
check(first_xyz_done <= first_rot, f"平移目标走完（第 {first_xyz_done} 拍）之后才开始转（第 {first_rot} 拍）")
s, dur = go(list(START))
rdeg = max(abs(wrap(ctrl[0].pose[i] - START[i])) for i in range(3, 6))
# 回程重开几次取决于每次会话起点落在哪里：第二次会话的起点离目标可能只剩 26° 出头，
# 推进到容差以内就贴边了——这时直接判到位，不再多开一次
check(s["home_ok"] and rdeg <= 0.3 and 1 <= (s.get("rebases") or 0) <= 2 and sim.range_rejects == 0 and teleop.state == "active" and sim.teach,
      f"原路回起点：用时 {dur:.1f}s，残差 {rdeg:.2f}°，重开 {s.get('rebases')} 次，接管和会话都还在")

print("[用户 10:52 的真实情况：手腕差约 178°、位置差 95mm]")
reset(pose=COLLEAGUE); takeover()
s, dur = go(list(HOME_POSE))
rmm = max(abs(ctrl[0].pose[i] - HOME_POSE[i]) for i in range(3))
rdeg = max(abs(wrap(ctrl[0].pose[i] - HOME_POSE[i])) for i in range(3, 6))
check(s["home_ok"] and rmm <= 0.5 and rdeg <= 0.3 and sim.range_rejects == 0,
      f"到位：用时 {dur:.1f}s，残差 {rmm:.2f}mm/{rdeg:.2f}°，重开 {s.get('rebases')} 次会话（moveToPoint 约 2–3 分钟）")

print("[硬限：600mm 拒绝；180° 接受]")
reset(); takeover()
try:
    http("POST", T + "/api/goto", {"arm": "left", "target": [START[0] + 600, *START[1:]]})
    check(False, "600mm 应该被拒绝")
except RuntimeError as exc:
    check("太远" in str(exc), f"600mm 被拒绝：{exc}")
flip = list(START); flip[5] = wrap(START[5] + 179.5)
s, dur = go(flip)
rdeg = max(abs(wrap(ctrl[0].pose[i] - flip[i])) for i in range(3, 6))
check(s["home_ok"] and rdeg <= 0.3 and s.get("rebases") >= 6, f"Rx +179.5°（跨 ±180° 缝）：用时 {dur:.1f}s，残差 {rdeg:.2f}°，重开 {s.get('rebases')} 次")

print("[按钮「回到初始位姿」：没接管时后端临时起会话，回完自动退出]")
reset(pose=COLLEAGUE)
r = http("POST", T + "/api/home", {"arm": "left", "target": HOME_POSE})
s, dur = wait_idle_home()
rmm = max(abs(ctrl[0].pose[i] - HOME_POSE[i]) for i in range(3))
rdeg = max(abs(wrap(ctrl[0].pose[i] - HOME_POSE[i])) for i in range(3, 6))
check(s["home_ok"] and rmm <= 0.5 and rdeg <= 0.3, f"回位到位：用时 {dur:.1f}s，残差 {rmm:.2f}mm/{rdeg:.2f}°")
check(s["state"] == "idle" and not s["temporary"] and sim.teach is False and sim.token is None,
      f"回完自动退出：teleop state={s['state']}，会话已关，锁已释放")
check([c[1] for c in sim.commands if c[1] in ("teach_start",)] and sim.starts >= 1, "过程中起过会话")

print("[按钮：有人推着 3D 鼠标 → 不回位，直接退出]")
reset(); mouse.axes = {"y": 0.4}
try:
    http("POST", T + "/api/home", {"arm": "left", "target": [START[0], START[1], START[2] + 30, *START[3:]]})
    check(False, "推着鼠标时应该报错")
except RuntimeError as exc:
    check("杆量" in str(exc), f"推着鼠标：{exc}")
time.sleep(1.0); mouse.axes = {}
s = http("GET", T + "/api/status")
moved = max(abs(ctrl[0].pose[i] - START[i]) for i in range(3))
check(s["state"] != "active" and sim.token is None and sim.teach is False, "接管已退出、锁已释放")
check(moved < 8, f"臂几乎没有动（{moved:.1f}mm）")

print("[按钮：已经在接管中 → 拒绝，不影响现有接管]")
reset(); takeover()
try:
    http("POST", T + "/api/home", {"arm": "left", "target": HOME_POSE})
    check(False, "接管中应该拒绝")
except RuntimeError as exc:
    check("正在接管中" in str(exc), f"接管中拒绝：{exc}")
check(teleop.state == "active" and sim.teach and sim.token == "tok", "现有接管没受影响")

print("[故障：分段时会话重开失败 → 收掉接管并说明原因]")
reset(); takeover()
sim.fail_start_at = sim.starts + 2                     # 第 2 次 teach_start（第一次重开）失败
s, dur = go(list(HOME_POSE))
time.sleep(0.5)
st = http("GET", T + "/api/status")
check(not s["home_ok"] and "重开失败" in s["home_error"] and st["state"] == "fault" and sim.teach is False and sim.token is None,
      f"重开失败：{s['home_error']}；teleop state={st['state']}，会话已关，锁已释放")

print("[按钮：会话起不来（第 1 次就失败）→ 报错，不留接管]")
reset(); sim.fail_start_at = 1
try:
    http("POST", T + "/api/home", {"arm": "left", "target": HOME_POSE})
    check(False, "起不来应该报错")
except RuntimeError as exc:
    check("起不来" in str(exc) or "Teach" in str(exc), f"会话起不来：{exc}")
st = http("GET", T + "/api/status")
check(st["state"] != "active" and sim.token is None, "没有留下接管或锁")
sim.fail_start_at = None


print("[服务刚重启、3D 鼠标从没人碰过（一条报告都没有）]")
real_read = tb.Teleop._read_latest
tb.Teleop._read_latest = lambda self, dev: (None, 0)        # 没有报告：静止的鼠标就是这样
try:
    reset(pose=COLLEAGUE); teleop._latest = None
    http("POST", T + "/api/home", {"arm": "left", "target": HOME_POSE})
    s, dur = wait_idle_home()
    rmm = max(abs(ctrl[0].pose[i] - HOME_POSE[i]) for i in range(3))
    rdeg = max(abs(wrap(ctrl[0].pose[i] - HOME_POSE[i])) for i in range(3, 6))
    check(s["home_ok"] and rmm <= 0.5 and rdeg <= 0.3 and s["state"] == "idle" and sim.token is None,
          f"按钮回位照常走完：用时 {dur:.1f}s，残差 {rmm:.2f}mm/{rdeg:.2f}°，回完自动退出")

    reset(); teleop._latest = None
    takeover()
    n0 = teleop._cmds_sent
    time.sleep(0.6)
    st = http("GET", T + "/api/status")
    moved = max(abs(ctrl[0].pose[i] - START[i]) for i in range(3))
    check(st["state"] == "active" and moved < 1e-6 and teleop._cmds_sent > n0,
          f"手动接管、鼠标没动：臂不动（{moved:.3f}mm），保活心跳照发（{teleop._cmds_sent - n0} 拍）")
    s, dur = go([START[0], START[1], START[2] + 30, *START[3:]])
    check(s["home_ok"], f"接管里回位也照常：用时 {dur:.1f}s")

    # 全新的 teleop 对象：从没接管过、缓存位姿是空的、鼠标一条报告都没发过——服务重启后的第一次点按钮
    prev = teleop
    if prev.state == "active":
        prev.stop()                        # 旧对象还处在接管中：先停掉，别让两个对象同时指挥同一个控制器
    teleop = TestTeleop(B)
    globals()["teleop"] = teleop
    teleop.cfg_path = Path("/tmp/xvla_scratch/teleop_cfg_test.json")
    tb.Handler.teleop = teleop
    try:
        reset(pose=COLLEAGUE)
        check(teleop._prev_pose is None and teleop._latest is None, "（前置条件：缓存位姿和鼠标读数都是空的）")
        http("POST", T + "/api/home", {"arm": "left", "target": HOME_POSE})
        s, dur = wait_idle_home()
        rmm = max(abs(ctrl[0].pose[i] - HOME_POSE[i]) for i in range(3))
        rdeg = max(abs(wrap(ctrl[0].pose[i] - HOME_POSE[i])) for i in range(3, 6))
        check(s["home_ok"] and rmm <= 0.5 and rdeg <= 0.3 and s["state"] == "idle" and sim.token is None and sim.teach is False,
              f"全新服务第一次点按钮就走得通：用时 {dur:.1f}s，残差 {rmm:.2f}mm/{rdeg:.2f}°，回完自动退出")
        too_far = [HOME_POSE[0] + 600, *HOME_POSE[1:]]
        try:
            http("POST", T + "/api/home", {"arm": "left", "target": too_far})
            check(False, "600mm 应该被拒绝")
        except RuntimeError as exc:
            check("太远" in str(exc) and teleop.state == "idle", f"没接管时也按当前位姿校验距离：{exc}")
    finally:
        teleop, tb.Handler.teleop = prev, prev
        globals()["teleop"] = prev
        if prev.state == "active":
            prev.stop()
finally:
    tb.Teleop._read_latest = real_read

Path("/tmp/xvla_scratch/teleop_cfg_test.json").unlink(missing_ok=True)
print("\n全部通过" if OK[0] else "\n存在失败项")
sys.exit(0 if OK[0] else 1)
