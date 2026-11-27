#!/usr/bin/env python3
"""离线演练：别人在用左臂（示教器点动）、采集器没开，这时用 teleop 第二实例在右臂上跑验证脚本。

走的和真机上要走的完全是同一条路，只是两头是假的：
    真的 teleop_goto_verify.py（子进程）
      → teleop_side_instance.py（子进程，跑待测的 teleop_bridge.py；不开 3D 鼠标、不读真配置）
        → 假的 robot_bridge（一把运动锁、一个 Teach 会话，和真桥一样）
          → 右臂：带延迟的假控制器；左臂：「同事」自己一直在动

要证明的是：右臂走完「升 30mm → 绕竖直轴转 12° → 转回 → 回起点」，左臂全程没被打扰（没被停、没被下目标），
所有 Teach 指令都只发给右臂；不带 --shared 时：左臂在动会让测试一开始就被中止，右臂自己出问题则会 estop
所有轴组、连左臂一起停（所以共用时必须带）；共用模式下右臂自己不听话时，硬停只用本臂的 stop、不发 estop。
全部走本机回环地址，不碰真机、不碰真实服务、不打开 3D 鼠标、不读写真实的 teleop 配置。

用法：right_arm_shared_offline.py [--web 放 teleop_bridge.py 和 teleop_goto_verify.py 的目录（默认是上一级目录）]
                                   [--work 放临时文件的目录（默认系统临时目录）]"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fake_latency_controller import LatencyController, wrap180  # noqa: E402

REAL_CFG = Path("/home/gm/hs_data/.teleop_config.json")     # 线上 teleop 的配置：整个测试不许碰它
B, T, C = "http://127.0.0.1:18094", "http://127.0.0.1:18097", "http://127.0.0.1:18099"   # C：这个口上什么都不监听
R_START = [646.68, -135.14, 967.98, -163.03, 22.65, -178.49]     # 右臂起点（2026-11-26 10:51 的真机位姿）
L_START = [615.7, -95.95, 816.04, -156.66, -0.01, -178.59]        # 左臂起点
K = 2.0                                # 右臂假控制器的跟踪系数 (mm/s)/mm：真机平移约 1.8–2.7，比目标推进慢 → 领先量会顶到上限
OK = [True]


def check(cond, msg):
    OK[0] = OK[0] and bool(cond)
    print(("  ok   " if cond else "  FAIL ") + msg)


def gap(a, b):
    return (max(abs(a[i] - b[i]) for i in range(3)), max(abs(wrap180(a[i] - b[i])) for i in range(3, 6)))


# ------------------------------------------------------------------ 假桥 + 假控制器
class Cell:
    """假的 robot_bridge + 控制器。右臂只听 Teach 目标；左臂是「同事」在示教器上点动。"""

    def __init__(self, frozen=False):
        self.lock = threading.RLock()
        self.right = LatencyController(R_START, k=K, seed=1)
        self.right.frozen = frozen            # 注入故障：右臂不动
        self.left, self.left_on, self.left_blocked, self.left_off_at = list(L_START), True, False, None
        self.left_log = []                # (时刻, 偏离左臂起点 mm)
        self.t, self._log_t = 0.0, 0.0
        self.extra = [0.0] * 6            # 注入故障：右臂每秒额外走这么多（控制器不听话）
        self.extra_after = None           # 注入故障：(会话开始后几秒, [6])：到点开始额外走
        self.ignore_stop = False          # 注入故障：teach_stop 之后技能不退出
        self.token, self.sess, self.sess_t = None, None, 0.0
        self.commands, self.target_arms = [], set()
        self.resets, self.estops, self.arm_stops = 0, 0, 0
        self.last_error = ""

    def step(self, dt):
        with self.lock:
            self.t += dt
            if self.left_on and not self.left_blocked:   # 示教器点动：x 来回（最快约 19mm/s）、y 慢慢晃
                self.left[0] = L_START[0] + 9.0 * (1.0 - math.cos(2.0 * math.pi * self.t / 3.0))
                self.left[1] = L_START[1] + 4.0 * math.sin(2.0 * math.pi * self.t / 7.0)
                if self.t - self._log_t >= 0.5:
                    self._log_t = self.t
                    self.left_log.append((self.t, max(abs(self.left[i] - L_START[i]) for i in range(3))))
            if self.extra_after is not None and self.sess and self.t - self.sess_t >= self.extra_after[0]:
                self.extra, self.extra_after = list(self.extra_after[1]), None
            p = self.right.pose
            for i in range(6):
                if self.extra[i]:
                    p[i] = (p[i] + self.extra[i] * dt) if i < 3 else wrap180(p[i] + self.extra[i] * dt)
            self.right.step(dt)

    def cmd(self, body):
        with self.lock:
            op = body.get("op")
            if op == "teach_start":
                if self.sess:
                    return 500, {"error": "Teach 会话已在运行"}
                if not self.token or body.get("teleop_token") != self.token:
                    return 409, {"error": "运动锁 token 不对"}
                if body.get("arm") != "right":
                    return 400, {"error": f"假控制器只认右臂（收到 {body.get('arm')}）"}
                self.resets += 1                      # 起会话 = 清同名任务 → reset() → 使能 → nfsStart；reset() 是控制器级的，不分局组
                self.sess, self.sess_t = {"arm": "right", "origin": list(self.right.pose), "rel": [0.0] * 6}, self.t
                self.right.hold = False
                self.right.set_target(list(self.right.pose))
                return 200, {"ok": True, "result": {"start_pose": list(self.right.pose),
                                                     "instruction": "Teach_Move REG = -1 GPNUM = 2 ...",
                                                     "tx": ["channel1.InPos"]}}
            if op == "teach_target":
                if not self.sess:
                    return 500, {"error": "没有活跃的 Teach 会话，先 teach_start"}
                if body.get("teleop_token") != self.token:
                    return 409, {"error": "运动锁 token 不对"}
                self.target_arms.add(body.get("arm"))
                tg, o, rel = body["target"], self.sess["origin"], self.sess["rel"]
                new = [(tg[i] - o[i]) if i < 3 else wrap180(tg[i] - o[i]) for i in range(6)]
                if any(abs(v) > 300 for v in new[:3]) or any(abs(v) > 30 for v in new[3:]):
                    return 400, {"error": "目标超出 Teach 会话活动范围"}
                for i in range(6):                    # 真桥的限速：120mm/s、45°/s × 0.1s
                    d = max(-12.0 if i < 3 else -4.5, min(12.0 if i < 3 else 4.5,
                                                         (new[i] - rel[i]) if i < 3 else wrap180(new[i] - rel[i])))
                    rel[i] = (rel[i] + d) if i < 3 else wrap180(rel[i] + d)
                self.right.set_target([(o[i] + rel[i]) if i < 3 else wrap180(o[i] + rel[i]) for i in range(6)])
                return 200, {"ok": True, "result": {"relative": list(rel), "clamped": False}}
            if op == "teach_stop":
                was = self.sess is not None
                if self.ignore_stop:
                    self.last_error = "teach_stop 未能确认 NFS 任务已停（注入）"
                else:
                    self.sess, self.right.hold, self.extra = None, True, [0.0] * 6
                return 200, {"ok": True, "result": {"stopped": was, "confirmed": was and not self.ignore_stop}}
            if op == "stop":                          # stopMove(本臂的轴组)：只作用于这一条臂
                self.arm_stops += 1
                if body.get("arm") == "right":
                    self.sess, self.right.hold, self.extra = None, True, [0.0] * 6
                return 200, {"ok": True, "result": {"op": "stop", "arm": body.get("arm")}}
            if op == "estop":                         # 所有轴组 stopMove：同事的左臂也会被停
                self.estops += 1
                self.sess, self.right.hold, self.extra = None, True, [0.0] * 6
                self.left_blocked, self.left_off_at = True, self.t     # 之后同事再点示教器也点不动
                return 200, {"ok": True, "result": {"queued": True, "groups": [1, 2]}}
            return 400, {"error": f"假桥不认识 {op!r}"}


cell = Cell()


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
        with cell.lock:
            if self.path == "/api/state":
                return self._j({"connected": True, "sys_state": 0, "errors": [], "fast_hz": 100.0,
                                "arms": {"left": {"pose": list(cell.left), "errors": [], "tcp_calib_residual_mm": 0.0},
                                         "right": {"pose": list(cell.right.pose), "errors": [], "tcp_calib_residual_mm": 0.0}}})
            if self.path == "/api/health":
                return self._j({"ok": True, "connected": True, "allow_motion": True, "pid": 1, "server_ts": time.time(),
                                "enabled": {"left": True, "right": True},
                                "lock": {"locked": cell.token is not None, "holder": "x" if cell.token else None, "age_s": None},
                                "teach": {"active": cell.sess is not None, "arm": "right" if cell.sess else None,
                                          "task_state": 3 if cell.sess else None, "stream_error": "", "last_error": cell.last_error}})
        self._j({"error": f"未知路由 {self.path}"}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if self.path == "/api/cmd" and body.get("op") == "teach_start":
            time.sleep(0.3)              # 不占锁地等：真桥起会话时别的请求也进得来
        with cell.lock:
            if self.path != "/api/lock/heartbeat" and body.get("op") != "teach_target":
                cell.commands.append((self.path, body.get("op"), body.get("arm")))
            if self.path == "/api/lock":
                if cell.token:
                    return self._j({"error": "运动锁被占用"}, 409)
                cell.token = "tok"
                return self._j({"token": "tok"})
            if self.path == "/api/unlock":
                if body.get("token") == cell.token:
                    cell.token = None
                return self._j({"ok": True})
            if self.path == "/api/lock/heartbeat":
                return self._j({"ok": True}) if body.get("token") == cell.token else self._j({"error": "锁已易主"}, 409)
            if self.path == "/api/cmd":
                status, obj = cell.cmd(body)
                return self._j(obj, status)
        self._j({"error": f"未知路由 {self.path}"}, 404)


srv = ThreadingHTTPServer(("127.0.0.1", int(B.rsplit(":", 1)[1])), Bridge)
srv.daemon_threads = True
threading.Thread(target=srv.serve_forever, daemon=True).start()


def sim_loop():
    last = time.monotonic()
    while True:
        time.sleep(0.01)
        now = time.monotonic()
        cell.step(now - last)
        last = now


threading.Thread(target=sim_loop, daemon=True).start()


# ------------------------------------------------------------------ 工具
def http(base, method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read())


def t_status():
    return http(T, "GET", "/api/status")


def ops(op=None):
    with cell.lock:
        return [c for c in cell.commands if op is None or c[1] == op]


def run(*extra):
    p = subprocess.run([sys.executable, str(VERIFY), "--url", B, "--teleop", T, "--collector", C, *extra],
                       capture_output=True, text=True, timeout=240)
    out = "\n".join("      " + l for l in p.stdout.strip().splitlines())
    print(out if out else "      （没有输出）")
    if p.stderr.strip():
        print("      stderr: " + p.stderr.strip()[-600:])
    return p


def reset(**faults):
    """回到初始状态：假桥清干净、左臂恢复成「有人在点动」、第二实例回到 idle。
    整个换掉 cell 对象（旧对象上的锁不会再有人拿）；faults 是顺手注入的故障，如 extra_after=(0.5, [...])。"""
    global cell
    new = Cell()
    for k, v in faults.items():
        setattr(new.right if k == "right_frozen" else new, "frozen" if k == "right_frozen" else k, v)
    cell = new
    try:
        http(T, "POST", "/api/stop", {})
    except Exception:  # noqa: BLE001
        pass
    for _ in range(50):
        s = t_status()
        with cell.lock:
            if s.get("state") == "idle" and cell.token is None and cell.sess is None:
                break
        time.sleep(0.1)
    with cell.lock:
        cell.commands.clear()


def cfg_sig():
    try:
        b = REAL_CFG.read_bytes()
        return hashlib.md5(b).hexdigest(), REAL_CFG.stat().st_mtime_ns, len(b)
    except OSError:
        return None


def listens_on_all_interfaces(port) -> bool | None:
    """port 上的监听套接字是不是绑在所有网卡上（0.0.0.0 / * / ::）。查不到监听信息返回 None。
    （不试「从别的地址连一下」：Mac 上开着 TUN 代理时，连任何地址都会被代理先接住，结果不可靠。）"""
    rows = []
    for cmd in (["ss", "-ltn"], ["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN"]):
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout
        except (OSError, subprocess.TimeoutExpired):
            continue
        rows = [l for l in out.splitlines() if f":{port}" in l and "LISTEN" in l.upper()]
        if rows:
            break
    if not rows:
        return None
    return any(tok in l for l in rows for tok in (f"0.0.0.0:{port}", f"*:{port}", f"[::]:{port}"))


parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--web", default=str(HERE.parent), help="放 teleop_bridge.py 和 teleop_goto_verify.py 的目录")
parser.add_argument("--work", default=None, help="放临时文件的目录（默认系统临时目录）")
args = parser.parse_args()
WEB = Path(args.web)
VERIFY, CODE = WEB / "teleop_goto_verify.py", WEB / "teleop_bridge.py"
for f in (VERIFY, CODE, HERE / "teleop_side_instance.py", HERE / "home_trace_report.py"):
    if not f.exists():
        sys.exit(f"找不到 {f}")

work = Path(tempfile.mkdtemp(prefix="right_", dir=args.work))
(work / "WebServer").mkdir()
(work / "Log").mkdir()                                   # 逐拍记录写到 <代码目录>/../Log/
import shutil  # noqa: E402
shutil.copy(CODE, work / "WebServer" / "teleop_bridge.py")
CFG = work / "teleop_cfg.json"
print(f"临时目录 {work}；待测 teleop_bridge.py md5 {hashlib.md5(CODE.read_bytes()).hexdigest()}")

sig0 = cfg_sig()
side = subprocess.Popen([sys.executable, str(HERE / "teleop_side_instance.py"), "--code-dir", str(work / "WebServer"),
                         "--cfg", str(CFG), "--port", T.rsplit(":", 1)[1], "--bridge", B],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
for _ in range(100):
    try:
        side_health = http(T, "GET", "/api/health")
        break
    except Exception:  # noqa: BLE001
        time.sleep(0.1)
else:
    side.kill()
    sys.exit("teleop 第二实例没起来")
print(f"第二实例已起：{side_health}")

try:
    print("[第二实例：不打开 3D 鼠标；只监听 127.0.0.1]")
    check(side_health.get("device") is None and side_health.get("state") == "idle", f"/api/health：device={side_health.get('device')}，state=idle")
    wild = listens_on_all_interfaces(int(T.rsplit(":", 1)[1]))
    if wild is None:
        print("      （这台机器上查不到监听信息，跳过「只监听 127.0.0.1」的检查）")
    else:
        check(not wild, "第二实例只监听 127.0.0.1（没有绑在 0.0.0.0 / :: 上）")
    check(CFG.exists() is False, "还没接管过：没有写任何配置文件")

    print("[precheck：采集器没开、又没带 --collector-offline → 拒绝，不发指令]")
    rc = run("--step", "precheck", "--shared")
    check(rc.returncode == 1 and "采集器不可达" in rc.stdout and "只读检查未通过" in rc.stdout and ops() == [],
          f"退出码 {rc.returncode}，提示采集器不可达，没有下发任何指令")

    print("[precheck：左臂一直在动、右臂静止、--shared --collector-offline → 通过，不发指令]")
    n_left0 = len(cell.left_log)
    rc = run("--step", "precheck", "--arm", "right", "--shared", "--collector-offline")
    check(rc.returncode == 0 and "只读检查通过" in rc.stdout and ops() == [], f"退出码 {rc.returncode}，没有下发任何指令")
    check("共用模式" in rc.stdout and "跳过录制状态检查" in rc.stdout, "日志里写明了共用模式和跳过录制状态检查")
    check("right 臂 1.5 s 内位姿波动" in rc.stdout and len(cell.left_log) >= n_left0 + 2 and cell.left_on,
          f"只检查右臂是否静止；左臂这段时间一直在动（{len(cell.left_log) - n_left0} 个抽样）")

    SHARED = ("--arm", "right", "--shared", "--collector-offline")

    print("[run --up 30 --drz 12（接管路径，和真机上要跑的一样）：右臂升 → 转 → 转回 → 回起点，左臂全程在动]")
    reset()
    left0 = list(cell.left)
    rc = run("--step", "run", "--up", "30", "--drz", "12", *SHARED)
    mm, deg = gap(cell.right.pose, R_START)
    check(rc.returncode == 0 and "通过" in rc.stdout and "未通过" not in rc.stdout and "安全线触发" not in rc.stdout,
          f"退出码 {rc.returncode}，安全线没有触发（左臂在动没有被当成异常）")
    check(mm <= 0.6 and deg <= 0.3, f"右臂回到起点：偏差 {mm:.3f} mm / {deg:.3f}°")
    check(all(k in rc.stdout for k in ("1/4 升高：到位", "2/4 旋转：到位", "3/4 转回：到位", "4/4 回到起点：到位")), "四段都到位")
    starts, stops = ops("teach_start"), ops("teach_stop")
    check(len(starts) == 1 and starts[0][2] == "right" and len(stops) == 1, f"全程只起了 1 次 Teach 会话（右臂），停了 {len(stops)} 次")
    check(cell.resets == 1, f"控制器级的 reset() 只发了 {cell.resets} 次（每起一次会话一次）")
    check(cell.estops == 0 and cell.arm_stops == 0, f"没有 estop（{cell.estops} 次）、没有本臂 stop（{cell.arm_stops} 次）")
    check(all(c[2] in (None, "right") for c in ops()) and cell.target_arms <= {"right"},
          f"所有指令要么不分臂、要么是右臂（teach_target 的臂：{sorted(cell.target_arms)}）")
    check(cell.left_on and cell.left_off_at is None and gap(cell.left, left0)[0] > 1.0, "左臂：没被停过，测试前后位置不同（同事一直在点动）")
    check(not [c for c in ops() if c[1] in ("enable", "disable", "enable_all")], "没有下发使能 / 下使能指令（真桥起会话时自己会做，这里不重复）")
    check(cell.sess is None and cell.token is None and t_status().get("state") == "idle", "收尾：会话已关、运动锁已释放、第二实例回到 idle")
    trace = work / "Log" / "teleop_home.jsonl"
    recs = [json.loads(l) for l in trace.read_text(encoding="utf-8").splitlines() if l.strip()] if trace.exists() else []
    check(len(recs) == 4 and all(r["arm"] == "right" and r["ok"] for r in recs), f"逐拍记录写了 {len(recs)} 条，都是右臂、都到位")
    all_ticks = [t for r in recs for t in r["ticks"]]
    if all_ticks:
        zmax = max(t[3] for t in all_ticks)
        dxy = max(max(abs(t[1] - R_START[0]), abs(t[2] - R_START[1])) for t in all_ticks)
        check(zmax <= R_START[2] + 30 + 0.6 and dxy <= 0.6, f"右臂全程最高只到起点上方 {zmax - R_START[2]:.2f}mm，x/y 最大偏离 {dxy:.2f}mm")
    lead_mm = max((sum((t[7 + i] - t[1 + i]) ** 2 for i in range(3)) ** 0.5) for t in all_ticks) if all_ticks else 0.0
    lead_deg = max(max(abs(wrap180(t[7 + i] - t[1 + i])) for i in range(3, 6)) for t in all_ticks) if all_ticks else 0.0
    check(lead_mm <= 20.02 and lead_deg <= 10.02, f"目标领先臂的量没超过上限：平移最大 {lead_mm:.2f}mm（上限 20）、单轴旋转最大 {lead_deg:.2f}°（上限 10）")
    rep = subprocess.run([sys.executable, str(HERE / "home_trace_report.py"), str(trace), "2"], capture_output=True, text=True)
    check(rep.returncode == 0 and "跟踪系数" in rep.stdout, "home_trace_report.py 能读这份记录、能估出跟踪系数")
    print("\n".join("      " + l for l in rep.stdout.strip().splitlines()[-16:]))
    cfgd = json.loads(CFG.read_text()) if CFG.exists() else {}
    check(cfgd.get("arm") == "right", f"接管时把「右臂」记进了第二实例自己的配置文件（{CFG}），不是线上的那份")
    check(cfg_sig() == sig0, "线上 teleop 的配置文件没被碰" + ("（这台机器上有这个文件）" if sig0 else "（这台机器上没有这个文件）"))

    print("[对照 ①：同样的现场，不带 --shared → 左臂在动被当成异常 → 测试一开始就被中止（右臂没动）]")
    reset()
    rc = run("--step", "run", "--up", "30", "--drz", "12", "--arm", "right", "--collector-offline")
    check(rc.returncode == 1 and "安全线触发" in rc.stdout and "left 臂偏离起始位姿" in rc.stdout, f"退出码 {rc.returncode}，安全线因为左臂动了而触发")
    check(cell.estops == 0 and cell.left_on and not cell.left_blocked, f"只发了 teach_stop（estop {cell.estops} 次）：右臂还在自己的盒子里，不升级；左臂没被停")
    check(gap(cell.right.pose, R_START) == (0.0, 0.0) and cell.resets <= 1, "右臂没动就结束了")
    check("共用模式" not in rc.stdout, "日志里没有共用模式的字样")

    print("[对照 ②：不带 --shared，同事此刻没在点左臂、右臂自己出问题 → estop → 所有轴组 stopMove，左臂之后也点不动]")
    reset(left_on=False, extra_after=(0.5, [0.0, 0.0, 150.0, 0.0, 0.0, 0.0]))     # 同事这会儿手没放在示教器上
    rc = run("--step", "run", "--up", "30", "--arm", "right", "--collector-offline")
    check(rc.returncode == 1 and "安全线触发" in rc.stdout and "臂越界" in rc.stdout and "已下发 estop" in rc.stdout,
          f"退出码 {rc.returncode}，右臂越界 → teach_stop → estop")
    check(cell.estops == 1 and cell.left_blocked, f"estop 发了 {cell.estops} 次：不分局组")
    before = list(cell.left)
    with cell.lock:
        cell.left_on = True                        # 同事再去点示教器
    time.sleep(0.7)
    check(gap(cell.left, before)[0] == 0.0, "左臂点不动了——不带 --shared 时右臂出问题会连累另一条臂（所以共用时必须带）")

    print("[故障：同样的右臂故障，带 --shared、而且 teach_stop 之后技能还不退 → 本臂 stop；不发 estop，左臂照常在动]")
    reset(extra_after=(0.5, [0.0, 0.0, 150.0, 0.0, 0.0, 0.0]), ignore_stop=True)
    left_before = list(cell.left)
    rc = run("--step", "run", "--up", "30", *SHARED)
    check(rc.returncode == 1 and "安全线触发" in rc.stdout and "臂越界" in rc.stdout, f"退出码 {rc.returncode}，右臂越界被拦")
    check("已下发本臂 stop" in rc.stdout and "安全线下发过：['teach_stop', 'stop']" in rc.stdout,
          "先 teach_stop，没停住就下发本臂的 stop（顺序记在日志里）")
    check("已下发 estop" not in rc.stdout and cell.estops == 0 and cell.arm_stops >= 1,
          f"没有 estop；本臂 stop 发了 {cell.arm_stops} 次（含收尾时 teleop 自己补的一次）")
    check(cell.left_on and not cell.left_blocked and gap(cell.left, left_before)[0] > 1.0, "左臂没被停，还在动")
    p0 = cell.right.pose[2]
    time.sleep(0.4)
    check(abs(cell.right.pose[2] - p0) < 0.01, f"右臂停住了（停在起点上方 {p0 - R_START[2]:.1f}mm，之后 0.4s 没再动）")
    check(cell.sess is None and cell.token is None, "收尾：会话已关、运动锁已释放")

    print("[页面按钮那条路（--auto）：每一段各起一次会话]")
    reset()
    rc = run("--step", "run", "--up", "20", "--auto", *SHARED)
    mm, deg = gap(cell.right.pose, R_START)
    starts = ops("teach_start")
    check(rc.returncode == 0 and "通过" in rc.stdout and mm <= 0.6 and deg <= 0.3, f"退出码 {rc.returncode}，回到起点 {mm:.3f} mm / {deg:.3f}°")
    check(len(starts) == 2 and all(c[2] == "right" for c in starts) and cell.resets == 2,
          f"两段各起一次会话（都在右臂）：控制器级 reset() 共 {cell.resets} 次——比接管路径多")
    check(cell.estops == 0 and cell.left_on, "没有 estop，左臂没被打扰")

    print("[对照用的旧参数：第二实例加 --set HOME_LEAD_MM=10,HOME_SPEED_MM_S=20 → 只这个实例生效，记进逐拍记录]")
    side2 = subprocess.Popen([sys.executable, str(HERE / "teleop_side_instance.py"), "--code-dir", str(work / "WebServer"),
                              "--cfg", str(work / "teleop_cfg2.json"), "--port", "18098", "--bridge", B,
                              "--set", "HOME_LEAD_MM=10,HOME_SPEED_MM_S=20"],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        for _ in range(100):
            try:
                http("http://127.0.0.1:18098", "GET", "/api/health")
                break
            except Exception:  # noqa: BLE001
                time.sleep(0.1)
        reset(left_on=False)                          # 左臂静止：只看右臂这一段
        p2 = subprocess.run([sys.executable, str(VERIFY), "--url", B, "--teleop", "http://127.0.0.1:18098",
                             "--collector", C, "--step", "run", "--up", "20", *SHARED],
                            capture_output=True, text=True, timeout=240)
        recs2 = [json.loads(l) for l in trace.read_text(encoding="utf-8").splitlines() if l.strip()][-2:]
        lead_max = max((sum((t[7 + i] - t[1 + i]) ** 2 for i in range(3)) ** 0.5) for r in recs2 for t in r["ticks"])
        check(p2.returncode == 0 and "通过" in p2.stdout and all(r["ok"] for r in recs2), f"退出码 {p2.returncode}，两段都到位")
        check(all(r["params"]["HOME_LEAD_MM"] == 10.0 and r["params"]["HOME_SPEED_MM_S"] == 20.0 for r in recs2),
              "逐拍记录的 params 记的是 --set 之后的值（领先上限 10mm、推进 20mm/s）")
        check(lead_max <= 10.01, f"这一回领先量最大 {lead_max:.2f}mm，没超过 --set 的上限")
        check(hashlib.md5((work / "WebServer" / "teleop_bridge.py").read_bytes()).hexdigest() == hashlib.md5(CODE.read_bytes()).hexdigest(),
              "代码文件本身没被改（--set 只改了这个进程里的变量）")
    finally:
        side2.terminate()
        try:
            side2.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            side2.kill()
            side2.communicate()

    print("[故障：右臂不动 → 这一段超时退出，不发 estop]")
    reset(right_frozen=True)
    rc = run("--step", "run", "--up", "20", "--leg-timeout", "4", *SHARED)
    check(rc.returncode == 1 and "还没结束" in rc.stdout and cell.estops == 0 and cell.left_on, f"退出码 {rc.returncode}，超时后干净退出")
    check(cell.sess is None and cell.token is None, "收尾：会话已关、运动锁已释放")
    print("[带安全线的「回到初始位姿」（teleop_home_verify.py）：走 112mm + 转 68°（分 3 段），到位后停在那里]")
    reset()
    tgt = [R_START[0] - 50.0, R_START[1] - 100.0, R_START[2] + 6.0,
           wrap180(R_START[3] - 68.0), R_START[4], wrap180(R_START[5] + 1.9)]
    cmd3 = [sys.executable, str(WEB / "teleop_home_verify.py"), "--url", B, "--teleop", T, "--collector", C,
            "--verify-script", str(VERIFY), "--arm", "right", "--step", "run",
            "--target", ",".join(f"{x:.4f}" for x in tgt)]
    p3 = subprocess.run(cmd3 + list(SHARED[2:]), capture_output=True, text=True, timeout=240)     # 只取 --shared / --collector-offline
    print("\n".join("      " + l for l in p3.stdout.strip().splitlines()))
    if p3.stderr.strip():
        print("      stderr: " + p3.stderr.strip()[-600:])
    mm, deg = gap(cell.right.pose, tgt)
    starts = ops("teach_start")
    check(p3.returncode == 0 and "通过" in p3.stdout and "未通过" not in p3.stdout and mm <= 1.0 and deg <= 0.5,
          f"退出码 {p3.returncode}，臂停在目标上：{mm:.2f} mm / {deg:.2f}°（不回起点）")
    check(len(starts) == 3 and all(c[2] == "right" for c in starts), f"转 68° 分 3 段：起了 {len(starts)} 次会话（都在右臂）")
    check("分段回位重开会话 2 次" in p3.stdout and "安全线触发" not in p3.stdout and "会话中途被关闭" not in p3.stdout,
          "安全线把两次重开会话认成分段，没有误报成「会话被关闭」")
    check(cell.estops == 0 and cell.left_on and not cell.left_blocked and cell.resets == 3,
          f"没有 estop；控制器级 reset() 共 {cell.resets} 次（每段一次）；左臂没被打扰")
    check(cell.sess is None and cell.token is None and t_status().get("state") == "idle", "收尾：会话已关、运动锁已释放、第二实例 idle")
    rec3 = [json.loads(l) for l in trace.read_text(encoding="utf-8").splitlines() if l.strip()][-1]
    check(rec3["ok"] and rec3["rebases"] == 2 and rec3["arm"] == "right",
          f"逐拍记录：到位、重开 {rec3['rebases']} 次、用时 {rec3['seconds']}s、补步 {rec3['fixes']} 次")

    print("[同一个脚本，故障：平移途中往旁边跑（普通模式）→ 安全线 → teach_stop → estop]")
    reset(left_on=False, extra_after=(0.6, [0.0, 150.0, 0.0, 0.0, 0.0, 0.0]))     # 普通模式：左臂静止，只看右臂越线
    p4 = subprocess.run(cmd3 + ["--collector-offline"], capture_output=True, text=True, timeout=240)
    check(p4.returncode == 1 and "安全线触发" in p4.stdout and "已下发 estop" in p4.stdout and cell.estops == 1,
          f"退出码 {p4.returncode}：越线被拦，先 teach_stop 再 estop（estop {cell.estops} 次）")
    check("臂停在中途" in p4.stdout and cell.sess is None and cell.token is None, "如实报告「臂停在中途」，收尾干净")

    print("[拒绝：配置里的初始位姿是另一条臂的]")
    reset()
    bad_cfg = work / "collector_config.json"
    bad_cfg.write_text(json.dumps({"home": {"arm": "left", "pose": list(tgt)}}))
    p5 = subprocess.run(cmd3[:cmd3.index("--step")] + ["--step", "precheck", "--target-from-config", "--config", str(bad_cfg)],
                        capture_output=True, text=True, timeout=60)
    check(p5.returncode == 1 and "不一致" in p5.stdout and ops() == [], f"退出码 {p5.returncode}：配置是左臂的初始位姿、请求右臂 → 拒绝，不发指令")

finally:
    side.terminate()
    try:
        out, err = side.communicate(timeout=5)
    except subprocess.TimeoutExpired:
        side.kill()
        out, err = side.communicate()
    srv.shutdown()
    print("第二实例的输出：" + " | ".join((out or "").strip().splitlines()))
    if (err or "").strip():
        print("第二实例的 stderr：" + err.strip()[-600:])
    check(cfg_sig() == sig0, "整个过程线上 teleop 的配置文件没被碰")

print(f"\n{time.strftime('%H:%M:%S')} 右臂共用演练结束：{'全部通过' if OK[0] else '有没过的项'}；临时目录 {work}")
sys.exit(0 if OK[0] else 1)
