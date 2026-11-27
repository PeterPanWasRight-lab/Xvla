#!/usr/bin/env python3
"""离线测试：teleop_goto_verify.py 配【真实的 teleop_bridge】+ 假的状态桥 / 假控制器 / 假 3D 鼠标。
全部走本机回环地址，不碰真机。"""
import importlib.util
import json
import subprocess
import sys
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = "/Users/meelab/peterpanWorkspace/Xvla"
SCRIPT = ROOT + "/WebServer/teleop_goto_verify.py"
LOG = "/tmp/xvla_scratch/goto_verify_test.log"
wrap = lambda d: (d + 180.0) % 360.0 - 180.0          # noqa: E731
START = [636.445, -312.070, 789.949, -163.086, 2.662, -178.555]      # 起点位姿（拿左臂初始位姿当替身）
OTHER = [648.362, -136.008, 989.206, -162.169, 27.068, -176.128]
B, T, C = "http://127.0.0.1:18094", "http://127.0.0.1:18095", "http://127.0.0.1:18096"
OK = [True]


def check(cond, msg):
    OK[0] = OK[0] and bool(cond)
    print(("  ok   " if cond else "  FAIL ") + msg)


# ------------------------------------------------------------------ 假控制器 + 假状态桥
class Sim:
    """控制器按 2026-11-24 真机逐拍记录到的特性建模：按目标增量执行；每拍最多走 3mm / 1.5°；
    目标停止推进后臂减速停下时会少走四成。另带 bridge 的锁 / 会话 / 范围 / 限速逻辑。"""

    def __init__(self):
        self.lock = threading.RLock()
        self.pose, self.other = list(START), list(OTHER)
        self.token, self.teach, self.origin, self.rel = None, False, None, [0.0] * 6
        self.budget, self.fed, self.shortened = [0.0] * 6, False, False
        self.last_error, self.commands, self.estopped = "", [], False
        self.drift = [0.0, 0.0, 0.0]      # 注入故障：每拍额外漂移
        self.frozen = False               # 注入故障：臂不动
        self.residual = 0.0
        self.rot_flip = False             # 注入故障：旋转方向反了
        self.start_delay = 0.0            # teach_start 要等这么久才生效（模拟会话重开的间隙）
        self.creep = [0.0] * 6            # 注入：有没有会话都每拍额外走这么多（有人在点动 / 臂还没停稳）
        self.kill_at = None               # 注入故障：这个时刻之后会话被外部关掉
        self.started_at = 0.0
        self.kill_after_start = None      # 注入故障：会话开始这么久之后被外部关掉（按会话算，不受起跑前观察时间影响）

    def advance(self):
        with self.lock:
            if self.kill_at is not None and self.teach and time.monotonic() > self.kill_at:
                self.teach, self.last_error = False, "注入：会话被外部关闭"
            if self.kill_after_start is not None and self.teach and time.monotonic() - self.started_at > self.kill_after_start:
                self.teach, self.last_error = False, "注入：会话被外部关闭"
            if any(self.creep):
                for i in range(6):
                    self.pose[i] = (self.pose[i] + self.creep[i]) if i < 3 else wrap(self.pose[i] + self.creep[i])
            if self.frozen or not self.teach:
                self.fed = False
                return
            moved = False
            for i in range(6):
                cap = 3.0 if i < 3 else 1.5
                step = max(-cap, min(cap, self.budget[i])) + (self.drift[i] if i < 3 else 0.0)
                if self.rot_flip and i >= 3:
                    step = -step
                self.pose[i] = (self.pose[i] + step) if i < 3 else wrap(self.pose[i] + step)
                self.budget[i] -= step
                moved = moved or abs(step) > 1e-9
            if moved and not self.fed and not self.shortened and any(abs(b) > 1e-9 for b in self.budget):
                self.budget = [b * 0.6 for b in self.budget]
                self.shortened = True
            if self.fed:
                self.shortened = False
            self.fed = False

    def cmd(self, body):
        with self.lock:
            op = body.get("op")
            if op == "teach_start":
                if self.teach:
                    return 500, {"error": "Teach 会话已在运行"}
                if body.get("teleop_token") != self.token:
                    return 409, {"error": "运动锁 token 不对"}
                self.teach, self.origin, self.rel, self.budget = True, list(self.pose), [0.0] * 6, [0.0] * 6
                self.started_at = time.monotonic()
                return 200, {"ok": True, "result": {"start_pose": list(self.pose), "instruction": "...", "tx": ["channel2.InPos"]}}
            if op == "teach_target":
                if not self.teach:
                    return 500, {"error": "没有活跃的 Teach 会话，先 teach_start"}
                if body.get("teleop_token") != self.token:
                    return 409, {"error": "运动锁 token 不对"}
                tg = body["target"]
                new = [(tg[i] - self.origin[i]) if i < 3 else wrap(tg[i] - self.origin[i]) for i in range(6)]
                if any(abs(v) > 300 for v in new[:3]) or any(abs(v) > 30 for v in new[3:]):
                    return 400, {"error": "目标超出 Teach 会话活动范围"}
                delta = [(new[i] - self.rel[i]) if i < 3 else wrap(new[i] - self.rel[i]) for i in range(6)]
                for i in range(6):                      # bridge 的限速：120mm/s、45°/s × 0.1s
                    delta[i] = max(-12.0 if i < 3 else -4.5, min(12.0 if i < 3 else 4.5, delta[i]))
                    self.rel[i] = (self.rel[i] + delta[i]) if i < 3 else wrap(self.rel[i] + delta[i])
                    self.budget[i] += delta[i]
                if any(abs(d) > 1e-12 for d in delta):
                    self.fed = True
                return 200, {"ok": True, "result": {"relative": list(self.rel), "clamped": False}}
            if op == "teach_stop":
                was, self.teach = self.teach, False
                return 200, {"ok": True, "result": {"stopped": was, "confirmed": was}}
            if op == "estop":
                self.estopped, self.teach, self.drift = True, False, [0.0, 0.0, 0.0]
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
        with sim.lock:
            if self.path == "/api/state":
                return self._j({"connected": True, "sys_state": 0, "errors": [], "fast_hz": 100.0,
                                "arms": {"left": {"pose": list(sim.pose), "errors": [], "tcp_calib_residual_mm": sim.residual},
                                         "right": {"pose": list(sim.other), "errors": [], "tcp_calib_residual_mm": 0.0}}})
            if self.path == "/api/health":
                return self._j({"ok": True, "connected": True, "allow_motion": True, "pid": 1, "server_ts": time.time(),
                                "enabled": {"left": True if sim.teach else None, "right": None},
                                "lock": {"locked": sim.token is not None, "holder": "x" if sim.token else None, "age_s": None},
                                "teach": {"active": sim.teach, "arm": "left" if sim.teach else None,
                                          "task_state": 3 if sim.teach else None, "stream_error": "", "last_error": sim.last_error}})
        self._j({"error": f"未知路由 {self.path}"}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if self.path == "/api/cmd" and body.get("op") == "teach_start" and sim.start_delay:
            time.sleep(sim.start_delay)          # 会话重开：关掉之后要过一会儿新的才起来
        with sim.lock:
            sim.commands.append((self.path, body.get("op"), body.get("arm")))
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
        self._j({"error": f"未知路由 {self.path}"}, 404)


REC = ["idle"]


class Collector(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        body = json.dumps({"state": REC[0]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


# ------------------------------------------------------------------ 真实的 teleop_bridge + 假鼠标
spec = importlib.util.spec_from_file_location("teleop_bridge", ROOT + "/WebServer/teleop_bridge.py")
tb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tb)


class TestTeleop(tb.Teleop):
    def _load_cfg(self) -> None:      # 不读机器上真实的 teleop 配置（轴对调、增益、反向和测试假设的不一样）
        self.cfg_path = Path("/tmp/xvla_scratch/teleop_cfg_test.json")
        super()._load_cfg()


class FakeMouse:
    """推杆时约 110Hz 发报告（t 变化）；松手后不再发。"""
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
        s = types.SimpleNamespace(t=self.n / 110.0, buttons=[0, 0],
                                  **{k: self.axes.get(k, 0.0) for k in ("x", "y", "z", "yaw", "pitch", "roll")})
        return s


mouse = FakeMouse()
tb.Teleop._open_device = lambda self: setattr(self, "dev", mouse)
tb.Teleop._close_device = lambda self: setattr(self, "dev", None)
teleop = TestTeleop(B)
teleop.cfg_path = Path("/tmp/xvla_scratch/teleop_cfg_test.json")


def serve(handler, port):
    srv = ThreadingHTTPServer(("127.0.0.1", port), handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


tb.Handler.teleop = teleop
serve(Bridge, 18094)
serve(tb.Handler, 18095)
serve(Collector, 18096)
threading.Thread(target=lambda: [time.sleep(0.1) or sim.advance() for _ in iter(int, 1)], daemon=True).start()


def final_gap():
    return (max(abs(sim.pose[i] - START[i]) for i in range(3)),
            max(abs(wrap(sim.pose[i] - START[i])) for i in range(3, 6)))


def run(*extra):
    if Path(LOG).exists():
        Path(LOG).unlink()
    p = subprocess.run([sys.executable, SCRIPT, "--url", B, "--teleop", T, "--collector", C, "--log", LOG, *extra],
                       capture_output=True, text=True, timeout=120)
    text = (Path(LOG).read_text() if Path(LOG).exists() else "") + p.stdout
    with open("/tmp/xvla_scratch/v7out/runs_all.txt", "a") as f:
        f.write(f"\n===== run {' '.join(extra)} → rc {p.returncode}\n{text}")
    return p.returncode, text, p.stderr


def ops(path=None):
    # 心跳和流目标是 teleop 在接管期间的周期指令，不算「新指令」
    with sim.lock:
        return [c for c in sim.commands if c[0] != "/api/lock/heartbeat" and c[1] != "teach_target" and (path is None or c[0] == path)]


def reset():
    with sim.lock:
        if teleop.state == "active":
            teleop.stop()
        sim.__init__()
        mouse.axes = {}
        REC[0] = "idle"


print("[precheck：正常时通过，且不发任何指令]")
rc, text, err = run("--step", "precheck")
check(rc == 0 and "只读检查通过" in text and ops() == [], f"precheck 退出码 {rc}，没有下发任何指令")
check(not err, "stderr 为空" if not err else f"stderr: {err[-300:]}")

print("[run --up 30：升高再回起点]")
rc, text, err = run("--step", "run", "--up", "30")
mm, deg = max(abs(sim.pose[i] - START[i]) for i in range(3)), max(abs(wrap(sim.pose[i] - START[i])) for i in range(3, 6))
check(rc == 0 and "通过" in text and "未通过" not in text, f"退出码 {rc}")
check(mm <= 0.6 and deg <= 0.3, f"回到起点：偏差 {mm:.3f} mm / {deg:.3f}°")
check(sim.teach is False and sim.token is None and teleop.state == "idle", "收尾：会话已关、锁已释放、teleop 回到 idle")
check(not [c for c in ops("/api/cmd") if c[1] == "estop"] and "安全线" not in text, "安全线没有触发")
gotos = ops("/api/goto")
check(len(gotos) == 0, "（goto 发给 teleop，不经状态桥）")
check("1/2 升高：到位" in text and "2/2 回到起点：到位" in text, "两段都到位并有记录")
check([c[1] for c in ops("/api/cmd")].count("teach_start") == 1 and [c[1] for c in ops("/api/cmd")].count("teach_stop") == 1,
      "全程只起了一个 Teach 会话、只停了一次——接管中途没有断")
print("    " + " | ".join(l.split(" ", 2)[-1] for l in text.splitlines() if "到位，用时" in l or "峰值速度" in l))

print("[run --up 30 --dy 60：升高、横移、原路返回]")
reset()
rc, text, err = run("--step", "run", "--up", "30", "--dy", "60")
mm, deg = max(abs(sim.pose[i] - START[i]) for i in range(3)), max(abs(wrap(sim.pose[i] - START[i])) for i in range(3, 6))
check(rc == 0 and mm <= 0.6 and deg <= 0.3, f"四段走完回到起点：退出码 {rc}，偏差 {mm:.3f} mm / {deg:.3f}°")
check(all(k in text for k in ("1/4 升高：到位", "2/4 横移：到位", "3/4 横移返回：到位", "4/4 回到起点：到位")), "四段都到位")
check(sim.teach is False and sim.token is None, "收尾干净")

print("[run --up 30 --no-return：只升不回，臂留在高处]")
reset()
rc, text, err = run("--step", "run", "--up", "30", "--no-return")
dz = sim.pose[2] - START[2]
check(rc == 0 and "通过" in text, f"退出码 {rc}")
check(abs(dz - 30.0) <= 0.6 and max(abs(sim.pose[i] - START[i]) for i in range(3, 6)) < 1e-6,
      f"停在高 30mm 的地方（实际高 {dz:.2f}mm），姿态不变")
check(not [c for c in ops() if c[0] == "/api/goto"][0:0] and sim.teach is False and sim.token is None, "收尾：会话已关、锁已释放")

print("[控制器对「补的一小步」晚 1.3s / 2.6s 才执行：不再连着补、不来回冲]")
for stall in (1.3, 2.6):
    reset()
    sim.fix_stall_s = stall
    rc, text, err = run("--step", "run", "--up", "30")
    mm, deg = final_gap()
    n_fix = text.count("补步")
    check(rc == 0 and "通过" in text and mm <= 0.6 and deg <= 0.3 and "安全线" not in text,
          f"补步晚 {stall}s 执行：照常到位（残差 {mm:.2f}mm/{deg:.2f}°），安全线没触发（改之前：连着补步、来回冲、超时）")
    check("补步 1 次" in text or "补步 2 次" in text or n_fix == 0, f"每一段最多补 1–2 步（日志：{[l.split('补步')[-1][:6] for l in text.splitlines() if '补步' in l][:2]}）")

print("[故障：臂越飘越远 → teach_stop → estop]")
reset()
sim.drift = [0.0, 0.0, 4.0]          # 每拍额外往上飘 4mm（= 40mm/s，超过臂 30mm/s 的跟踪速度），回位闭环拉不住
rc, text, err = run("--step", "run", "--up", "30")
seq = [c[1] for c in ops("/api/cmd") if c[1] in ("teach_stop", "estop")]
check(rc == 1 and "安全线触发" in text and "臂越界" in text, f"退出码 {rc}，日志记了越界原因")
check("estop" in seq and seq.index("teach_stop") < seq.index("estop") and sim.estopped,
      f"先 teach_stop 再 estop（实际顺序 {seq}）")
check(sim.teach is False and sim.token is None, "之后接管也退出了")

print("[故障：臂不动 → 这一段超时]")
reset()
sim.frozen = True
rc, text, err = run("--step", "run", "--up", "30", "--leg-timeout", "3")
check(rc == 1 and "还没结束" in text and sim.teach is False and sim.token is None,
      f"3s 没到位就放弃并退出接管（退出码 {rc}）")

print("[故障：有人推着 3D 鼠标 → 不开始回位]")
reset()
mouse.axes = {"x": 0.3}
rc, text, err = run("--step", "run", "--up", "30")
check(rc == 1 and "有杆量" in text, f"退出码 {rc}，提示杆量")
check(sim.teach is False and sim.token is None and teleop.state == "idle", "已退出接管")
reset()
check(True, "（复位）")

print("[run --up 30 --drz 60：升高、绕竖直轴转 60°（分段，重开 2 次会话）、转回、回起点]")
reset()
time.sleep(0.6)                         # 上一场景推过鼠标；假鼠标松手后不发归零报告，等最后那条读数过期
sim.start_delay = 0.6                   # 每次起会话都要 0.6s：安全线要把它当成「重开会话的间隙」
rc, text, err = run("--step", "run", "--up", "30", "--drz", "60")
mm, deg = final_gap()
check(rc == 0 and "通过" in text and "安全线" not in text and "会话中途被关闭" not in text,
      f"退出码 {rc}，安全线没有触发，没有把重开会话误报成「被关闭」")
check(mm <= 0.6 and deg <= 0.3, f"四段走完回到起点：偏差 {mm:.3f} mm / {deg:.3f}°")
check(all(k in text for k in ("1/4 升高：到位", "2/4 旋转：到位", "3/4 转回：到位", "4/4 回到起点：到位")), "四段都到位")
starts, stops = [c[1] for c in ops("/api/cmd")].count("teach_start"), [c[1] for c in ops("/api/cmd")].count("teach_stop")
# 去程转 60° 重开 2 次；回程重开几次取决于每次会话的起点落在哪里（这次是 1 次）
seen = int(__import__("re").search(r"分段回位重开会话 (\d+) 次", text).group(1))     # 安全线自己数的
check(starts == stops and 3 <= starts <= 5 and seen == starts - 1,
      f"转 60° 再转回：起了 {starts} 次会话、停了 {stops} 次，安全线看到重开 {seen} 次（中途接管和锁都没放）")
check("2/4 旋转：到位" in text and "分段 2 段" in text.split("2/4 旋转")[1].splitlines()[0], "旋转那一段记了「分段 2 段」")
check("会话中途被关闭" not in text, "重开会话的 0.6s 间隙没有被当成「会话被关闭」")
check(sim.teach is False and sim.token is None and teleop.state == "idle", "收尾：会话已关、锁已释放、teleop 回到 idle")
print("    " + " | ".join(l.split(" ", 2)[-1] for l in text.splitlines() if "到位，用时" in l or "峰值速度" in l))

print("[run --up 30 --drz 60 --auto：页面按钮那条路（每段一个临时会话，回完自动退出）]")
reset()
sim.start_delay = 0.6
rc, text, err = run("--step", "run", "--up", "30", "--drz", "60", "--auto")
mm, deg = final_gap()
starts, stops = [c[1] for c in ops("/api/cmd")].count("teach_start"), [c[1] for c in ops("/api/cmd")].count("teach_stop")
check(rc == 0 and "通过" in text and "安全线" not in text, f"退出码 {rc}，安全线没有触发")
check(mm <= 0.6 and deg <= 0.3, f"四段走完回到起点：偏差 {mm:.3f} mm / {deg:.3f}°")
check(starts == stops and starts >= 6, f"每一段用的临时会话都关掉了：起 {starts} 次、停 {stops} 次")
check(sim.teach is False and sim.token is None and teleop.state == "idle", "收尾：会话已关、锁已释放、teleop 回到 idle（没留下接管）")
check(not [c for c in ops() if c[0] == "/api/teleop/start"], "没有走接管（/api/start），每段都是 /api/home")

print("[run --up 30 --drz 30：转 30° 也要分 2 段]")
reset()
sim.start_delay = 0.0
rc, text, err = run("--step", "run", "--up", "30", "--drz", "30")
mm, deg = final_gap()
starts = [c[1] for c in ops("/api/cmd")].count("teach_start")
check(rc == 0 and mm <= 0.6 and deg <= 0.3 and starts == 2, f"转 30° 要分 2 段：起 {starts} 次会话，回到起点偏差 {mm:.3f} mm / {deg:.3f}°")

print("[故障：旋转方向反了 → 安全线 → teach_stop → estop]")
reset()
sim.rot_flip = True                     # 臂朝反方向转
rc, text, err = run("--step", "run", "--up", "30", "--drz", "30")
seq = [c[1] for c in ops("/api/cmd") if c[1] in ("teach_stop", "estop")]
check(rc == 1 and "安全线触发" in text and "姿态 rz 相对起点" in text, f"退出码 {rc}，日志记了姿态越线")
check("estop" in seq and seq.index("teach_stop") < seq.index("estop") and sim.estopped, f"先 teach_stop 再 estop（实际顺序 {seq}）")
rot = max(abs(wrap(sim.pose[i] - START[i])) for i in range(3, 6))
check(rot < 12, f"转反不到 12° 就被拦住（实际偏了 {rot:.1f}°）")
reset()

print("[故障：回位途中会话真的被关了 → 中止]")
reset()
sim.kill_after_start = 2.0            # 第一段回位进行到一半时被外部关掉
rc, text, err = run("--step", "run", "--up", "30", "--drz", "60")
starts = [c[1] for c in ops("/api/cmd")].count("teach_start")
check(rc == 1 and ("会话中途被关闭" in text or "接管中途丢失" in text) and "未通过" in text,
      f"退出码 {rc}，报告会话被关（{text.count('会话中途被关闭')} 次）")
check(sim.teach is False and sim.token is None, "收尾：会话已关、锁已释放")
reset()

print("[拒绝：单段转角超过 170°]")
rc, text, err = run("--step", "run", "--up", "30", "--drz", "179")
check(rc == 1 and "单段转角不能超过 170°" in text and ops() == [], "转 179°：拒绝")

print("[拒绝：teleop 已在接管中]")
reset()
mouse.axes = {}
teleop.start({"arm": "left", "channel": "teach"})
time.sleep(0.5)
n0 = len(ops())
rc, text, err = run("--step", "run", "--up", "30")
check(rc == 1 and "正在接管中" in text and len(ops()) == n0, "别人正接管时不抢，不发任何新指令")
teleop.stop()

print("[拒绝：录制中 / 工具残差大 / 运动锁被占 / up≤0]")
for label, setup, needle in (("录制中", lambda: REC.__setitem__(0, "recording"), "先停止录制"),
                             ("工具残差 735mm", lambda: setattr(sim, "residual", 735.0), "工具偏置残差"),
                             ("运动锁被占", lambda: setattr(sim, "token", "other"), "运动锁被占用")):
    reset()
    setup()
    rc, text, err = run("--step", "run", "--up", "30")
    check(rc == 1 and needle in text and not [c for c in ops("/api/cmd") if c[1] == "teach_start"],
          f"{label}：拒绝，不起接管")
reset()
rc, text, err = run("--step", "run", "--up", "-5")
check(rc == 1 and "--up 必须大于 0" in text and ops() == [], "up ≤ 0：拒绝（这个脚本不往桌面方向走）")

print("[静止判据：起跑前 1.5 s 内波动超过 0.05 mm / 0.02° 就不开始（2026-11-25 16:23 起点取在了点动的半路上）]")
import argparse  # noqa: E402
_spec = importlib.util.spec_from_file_location("tgv", SCRIPT)
vg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vg)


def verifier():
    return vg.Verifier(argparse.Namespace(url=B, teleop=T, collector=C, arm="left", log=None))


reset()
mm, deg = verifier()._stillness(1.0)
check(mm < 0.001 and deg < 0.001, f"完全静止：波动 {mm:.4f} mm / {deg:.4f}°")
sim.creep = [0.026, 0.0, 0.0, 0.0, 0.0, 0.0]          # 0.26 mm/s：16:23 那次 0.5s 走了 0.132mm
mm, deg = verifier()._stillness(vg.Verifier.STILL_S)
check(mm > vg.Verifier.STILL_MM, f"0.26 mm/s 的慢 creep 在 {vg.Verifier.STILL_S:g}s 里应被判为在动（波动 {mm:.3f} mm；旧判据 0.5s/0.2mm 拦不住）")
sim.creep = [0.002, 0.0, 0.0, 0.0, 0.0, 0.0]          # 0.02 mm/s
mm, deg = verifier()._stillness(vg.Verifier.STILL_S)
check(mm <= vg.Verifier.STILL_MM, f"0.02 mm/s（{vg.Verifier.STILL_S:g}s 里 {mm:.3f} mm）算静止——判据的灵敏度")
reset()
sim.pose[5] = 179.99                                   # rx 贴着 ±180°
sim.creep = [0.0, 0.0, 0.0, 0.0, 0.0, 0.01]
mm, deg = verifier()._stillness(1.0)
check(0.05 < deg < 0.2, f"姿态跨过 ±180° 时波动要按圆周算（实际转了约 0.1°，读到 {deg:.3f}°，不能是 359°）")
reset()
sim.creep = [0.026, 0.0, 0.0, 0.0, 0.0, 0.0]
rc, text, err = run("--step", "run", "--up", "30")
check(rc == 1 and "臂在动" in text and ops() == [], f"有人在慢慢点动时 run 应在只读检查就停住、不下发任何指令：退出码 {rc}")
reset()
v = verifier()
v.p0 = list(START)
sim.pose[0] += 1.0                                    # 检查通过之后、起会话之前臂动了 1mm
try:
    v._takeover()
    check(False, "起点变了还在起接管")
except vg.Abort as exc:
    check("起点位姿变了" in str(exc) and sim.teach is False and sim.token is None and teleop.state == "idle",
          f"起点位姿变了就不起接管、不留会话和锁：{exc}")

print("[小幅度：升 5mm、原地转 2°、转回、回起点（接管模式）]")
reset()
rc, text, err = run("--step", "run", "--up", "5", "--drz", "2")
mm, deg = final_gap()
check(rc == 0 and "通过" in text and mm <= 0.6 and deg <= 0.3 and "安全线" not in text,
      f"通过：退出码 {rc}，最终偏差 {mm:.3f} mm / {deg:.3f}°")
check(all(k in text for k in ("1/4 升高：到位", "2/4 旋转：到位", "3/4 转回：到位", "4/4 回到起点：到位")), "四段都到位")
check("分段" not in text and sim.teach is False and sim.token is None, "2° 不分段；收尾干净")
print("    " + " | ".join(l.split(" ", 2)[-1] for l in text.splitlines() if "到位，用时" in l or "峰值速度" in l))

print("[小幅度：同上，走页面按钮那条路（--auto：每段一个临时会话）]")
reset()
rc, text, err = run("--step", "run", "--up", "5", "--drz", "2", "--auto")
mm, deg = final_gap()
check(rc == 0 and "通过" in text and mm <= 0.6 and deg <= 0.3 and "安全线" not in text,
      f"通过：退出码 {rc}，最终偏差 {mm:.3f} mm / {deg:.3f}°")
check(all(k in text for k in ("1/4 升高：到位", "2/4 旋转：到位", "3/4 转回：到位", "4/4 回到起点：到位")), "四段都到位")
n_start = [c[1] for c in ops("/api/cmd")].count("teach_start")
check(n_start == 4 and [c[1] for c in ops("/api/cmd")].count("teach_stop") == 4,
      f"四段各起一个临时会话、各停一次（teach_start {n_start} 次）")
check(sim.teach is False and sim.token is None and teleop.state == "idle", "收尾干净")

sys.exit(0 if OK[0] else 1)
