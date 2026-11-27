#!/usr/bin/env python3
"""teleop_bridge 的 Teach 流式通道离线测试：假 bridge（含真 bridge 同款的范围与限速校验）+ 假鼠标。"""
import importlib.util
import io
import sys
import time
import types
import urllib.error
from pathlib import Path

spec = importlib.util.spec_from_file_location("teleop_bridge", "/Users/meelab/peterpanWorkspace/Xvla/WebServer/teleop_bridge.py")
tb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tb)


class TestTeleop(tb.Teleop):
    def _load_cfg(self) -> None:      # 不读机器上真实的 teleop 配置（轴对调、增益、反向和测试假设的不一样）
        self.cfg_path = Path("/tmp/xvla_scratch/teleop_cfg_test.json")
        super()._load_cfg()

HOME = [636.445, -312.070, 789.949, -163.086, 2.662, -178.555]

# Mac 上 time.monotonic() 在进程刚启动时数值很小（接近 0），「1 秒前」会是负数，
# 被 teleop 里「0 表示从没收到过报告」的保护条件挡掉。垫高时钟起点，和 Linux 上一样是大数。
_real_monotonic = time.monotonic
tb.time = types.SimpleNamespace(monotonic=lambda: _real_monotonic() + 1e6, time=time.time, sleep=time.sleep)
time.monotonic = tb.time.monotonic
wrap = tb.wrap180


def http_error(code, message):
    return urllib.error.HTTPError("http://x/api/cmd", code, "err", {}, io.BytesIO(f'{{"error": "{message}"}}'.encode()))


class FakeBridge:
    """ posing as robot_bridge：记录调用；Teach 会话按真 bridge 的规则校验并让假臂跟踪目标。"""

    def __init__(self, home=None):
        self.pose = list(home or HOME)
        self.locked, self.calls = None, []
        self.teach, self.origin, self.rel, self.clock, self.last_ts = False, None, [0.0] * 6, 0.0, None
        self.reject_target = self.reject_start = False

    def advance(self):
        """假臂每拍最多走 3mm / 转 2°（30mm/s、20°/s × 0.1s），朝当前目标收敛。"""
        if not self.teach:
            return
        goal = [self.origin[i] + self.rel[i] for i in range(6)]
        for i in range(3):
            self.pose[i] += max(-3.0, min(3.0, goal[i] - self.pose[i]))
        for i in range(3, 6):
            self.pose[i] = wrap(self.pose[i] + max(-2.0, min(2.0, wrap(goal[i] - self.pose[i]))))

    def __call__(self, base, method, path, payload=None, timeout=5.0):
        self.calls.append((method, path, payload))
        if method == "POST" and path == "/api/lock":
            self.locked = "tok"
            return {"token": "tok"}
        if method == "POST" and path == "/api/unlock":
            self.locked = None
            return {"ok": True}
        if method == "POST" and path == "/api/lock/heartbeat":
            return {"ok": True}
        if method == "GET" and path == "/api/state":
            return {"arms": {"left": {"pose": list(self.pose)}}}
        op = payload.get("op")
        if op == "teach_start":
            if self.reject_start:
                raise http_error(500, "启动 Teach_Move 指令失败：控制器返回 5")
            if self.teach:
                raise http_error(500, "Teach 会话已在运行")
            self.teach, self.origin, self.rel, self.clock, self.last_ts = True, list(self.pose), [0.0] * 6, 0.0, 0.0
            return {"ok": True, "result": {"start_pose": list(self.pose), "instruction": "...", "tx": ["channel2.InPos"]}}
        if op == "teach_target":
            if not self.teach:
                raise http_error(500, "没有活跃的 Teach 会话，先 teach_start")
            if self.reject_target:
                raise http_error(400, "目标超过启动位姿附近的基坐标 XYZ 限位")
            self.clock += 0.1
            dt = min(max(self.clock - self.last_ts, 0.005), 0.1)
            self.last_ts = self.clock
            target = payload["target"]
            for i in range(3):
                assert abs(target[i] - self.origin[i]) <= 300 + 1e-6, f"平移超出 ±300mm：{target[i] - self.origin[i]}"
            for i in range(3, 6):
                assert abs(wrap(target[i] - self.origin[i])) <= 30 + 1e-6, "旋转超出 ±30°"
                assert -180 <= target[i] <= 180, f"角度没回绕：{target[i]}"
            for i, v in enumerate(target):
                raw = wrap(v - self.origin[i]) if i >= 3 else v - self.origin[i]
                cap = (30.0 if i < 3 else 20.0) * dt
                self.rel[i] = min(max(raw, self.rel[i] - cap), self.rel[i] + cap)
            return {"ok": True, "result": {"relative": list(self.rel), "clamped": False}}
        if op == "teach_stop":
            was, self.teach = self.teach, False
            return {"ok": True, "result": {"stopped": was, "confirmed": was}}
        if op == "estop":
            self.teach = False
        return {"ok": True, "result": {"queued": True}}


def stick(x=0.0, y=0.0, z=0.0, yaw=0.0, pitch=0.0, roll=0.0):
    return types.SimpleNamespace(x=x, y=y, z=z, yaw=yaw, pitch=pitch, roll=roll, buttons=[0, 0])


def make(fake, body=None):
    tb.http_json = fake
    t = TestTeleop("http://x")
    t.cfg_path = Path("/tmp/xvla_scratch/teleop_cfg_test.json")
    t._open_device = lambda: None
    t._close_device = lambda: None
    t.start(body)
    for th in t._threads:          # 线程逻辑另行单测；这里先停掉，手动逐拍驱动
        t._stop_evt.set()
    for th in t._threads:
        th.join(timeout=3.0)
    t._stop_evt.clear()
    return t


def ops(fake, op):
    return [c for c in fake.calls if c[2] and c[2].get("op") == op]


OK = [True]


def check(cond, msg):
    OK[0] = OK[0] and bool(cond)
    print(("  ok   " if cond else "  FAIL ") + msg)


print("[起停]")
fake = FakeBridge()
t = make(fake)
ts = ops(fake, "teach_start")
check(t.state == "active" and fake.teach and fake.locked == "tok" and len(ts) == 1
      and ts[0][2]["teleop_token"] == "tok" and ts[0][2]["rotation"] is True and ts[0][2]["arm"] == "left",
      "开始：先上锁，再起 Teach 会话（带 token、允许旋转）")
t._latest = stick()
# 控制线程被停掉之前可能已经自己发过一拍保活（Teach 会话里没有鼠标读数也照常走），所以从现在开始数
n0 = len(ops(fake, "teach_target"))
for _ in range(5):
    t._control_tick(0.1)
tg = ops(fake, "teach_target")[n0:]
check(len(tg) == 5 and all(max(abs(a - b) for a, b in zip(c[2]["target"], HOME)) < 1e-6 for c in tg),
      "不推杆：每拍都发 teach_target（保活），目标恒为起点位姿")
t.stop()
check(fake.teach is False and fake.locked is None and t.state == "idle" and len(ops(fake, "teach_stop")) == 1,
      "停止：收掉会话、释放锁")

print("[推杆 / 松手]")
fake = FakeBridge()
t = make(fake)
t._latest = stick(x=1.0)
lags = []
for _ in range(25):
    t._control_tick(0.1)
    fake.advance()
    target = ops(fake, "teach_target")[-1][2]["target"]
    lags.append(max(abs(target[i] - fake.pose[i]) for i in range(3)))
moved = fake.pose[0] - HOME[0]
check(moved > 12.0 and max(lags) <= 6.0 + 1e-6, f"推杆 2.5s：臂前移 {moved:.1f} mm，目标领先量最大 {max(lags):.2f} mm（上限 6）")
t._latest = stick()
last = ops(fake, "teach_target")[-1][2]["target"]
for _ in range(12):
    t._control_tick(0.1)
    fake.advance()
targets = [c[2]["target"] for c in ops(fake, "teach_target")[-12:]]
gap = max(abs(targets[-1][i] - fake.pose[i]) for i in range(3))
check(all(max(abs(a - b) for a, b in zip(x, last)) < 1e-6 for x in targets) and gap < 0.05 and not ops(fake, "stop"),
      f"松手：目标保持不动，臂收敛到目标（残差 {gap:.3f} mm），不发 stop")
t.stop()

print("[贴着 ±180° 的旋转]")
fake = FakeBridge(home=[*HOME[:3], -163.086, 2.662, -178.9])
t = make(fake)
t._latest = stick(roll=-1.0)       # rx 从 -178.9 往下走，3 拍后跨过 ±180°
maxdiff = 0.0
for _ in range(40):
    t._control_tick(0.1)
    fake.advance()
    target = ops(fake, "teach_target")[-1][2]["target"]
    maxdiff = max(maxdiff, abs(wrap(target[5] - fake.pose[5])))
turned = abs(wrap(fake.pose[5] - (-178.9)))
check(maxdiff <= 1.5 + 1e-6 and turned > 5.0, f"roll 推杆：目标跨过 ±180°，领先量最大 {maxdiff:.2f}°（上限 1.5），臂转了 {turned:.1f}°")
t.stop()

print("[活动范围]")
fake = FakeBridge()
t = make(fake)
t._teach_origin[0] = fake.pose[0] - 289.0          # 假装臂已经在起点 +289mm 处
t._latest = stick(x=1.0)
for _ in range(30):
    t._control_tick(0.1)
    fake.advance()
far = ops(fake, "teach_target")[-1][2]["target"][0] - t._teach_origin[0]
check(far <= 290.0 + 1e-6 and far > 289.0, f"推到范围边界：目标被夹在相对起点 {far:.1f} mm（硬限 300）")
t.stop()

print("[异常]")
fake = FakeBridge()
fake.reject_start = True
try:
    make(fake)
    started = False
except RuntimeError as exc:
    started = True
    check(fake.locked is None and "HTTP 500" in str(exc), "会话起不来：报出 bridge 的错误，锁已释放")
check(started and fake.teach is False, "会话起不来：不留会话")

fake = FakeBridge()
tb.http_json = fake
t = TestTeleop("http://x")
t.cfg_path = Path("/tmp/xvla_scratch/teleop_cfg_test.json")
t._open_device = lambda: None
t._close_device = lambda: None
t.start()                                           # 线程照常跑，测 _control_loop 的故障处理
time.sleep(0.3)
fake.reject_target = True
t._latest = stick(x=1.0)
end = time.time() + 2.0
while time.time() < end and t.state == "active":
    time.sleep(0.05)
check(t.state == "fault" and fake.teach is False and fake.locked is None and "控制循环异常" in t.error,
      "下发被 bridge 拒绝：控制循环自动停会话、放锁、进入 fault")

print("[读数保护：积压 / 过期 / 零位 / 对齐 / 增益 / 记录]")


class FakeHID:
    """假的 pyspacemouse 设备：缓冲区里排着若干报告，read() 每次只处理一条（和真驱动一样）。"""

    def __init__(self, queue):
        self.queue = list(queue)
        self.state = types.SimpleNamespace(x=0.0, y=0.0, z=0.0, yaw=0.0, pitch=0.0, roll=0.0, buttons=[0, 0], t=0.0)
        self.clock = 0.0

    def read(self):
        if self.queue:
            self.clock += 0.001
            self.state.x = self.queue.pop(0)
            self.state.t = self.clock
        return self.state


fake = FakeBridge()
t = make(fake)
hid = FakeHID([0.5, 0.6, 0.7, 0.0])           # 积压 4 条，最后一条是松手回零
s, n = t._read_latest(hid)
check(n == 4 and s.x == 0.0, f"积压的报告一次读完：读到 {n} 条，最终状态取最后一条（x={s.x}）")
s, n = t._read_latest(hid)
check(s is None and n == 0, "缓冲区空了：返回「没有新报告」")
hid.queue.append(0.8)
s, n = t._read_latest(hid)
check(s is not None and s.x == 0.8 and n == 1, "只来一条时也能读到，不会漏")

t._latest, t._last_report_ts = stick(x=1.0), time.monotonic() - 1.0
d = t._stick_delta(t._latest, 0.1)
check(all(v == 0 for v in d.values()) and t._stale and t._stale_events == 1,
      "读数过期（0.5s 没有新报告却停在一个非零值上）：按松手处理")
t._last_report_ts = time.monotonic()
d = t._stick_delta(t._latest, 0.1)
check(d["x"] > 0 and not t._stale, "恢复上报后继续响应推杆")
t.stop()

fake = FakeBridge()
t = make(fake)
t._latest, t._last_report_ts = stick(x=0.10), time.monotonic()     # 回中不良，残留 0.10（死区 0.08）
first = t._stick_delta(t._latest, 0.1)["x"]
for _ in range(30):
    d = t._stick_delta(t._latest, 0.1)
check(first > 0 and d["x"] == 0 and 0.07 < t._rest["x"] < 0.09,
      f"回中残留 0.10：开始会让臂慢漂（{first:.3f}mm/拍），随后学成零位偏置 {t._rest['x']:.3f}，增量归零")

t._latest, t._still_ticks, t._prev_pose = stick(), 0, None
ahead = [fake.pose[0] + 4.5, *fake.pose[1:]]      # 臂停在离目标 4.5mm 的地方（控制器没走完的领先量）
t._cmd = list(ahead)
for _ in range(30):
    t._control_tick(0.1)
sent = [c[2]["target"] for c in ops(fake, "teach_target")[-30:]]
check(all(max(abs(a - b) for a, b in zip(x, ahead)) < 1e-6 for x in sent)
      and max(abs(a - b) for a, b in zip(t._lead, fake.pose)) < 1e-6,
      "松手停稳后：下发的目标连续 30 拍一个数都没变（棘轮回归），只重置了内部引导点")

t._latest, t._last_report_ts = stick(y=1.0), time.monotonic()
t._control_tick(0.1)
last = ops(fake, "teach_target")[-1][2]["target"]
check(abs(last[0] - ahead[0]) < 1e-6 and abs(last[1] - (fake.pose[1] + 0.8)) < 1e-6,
      "带着 4.5mm 滞后换方向推：只走新方向的增量，老方向没有被补走")

tr = t._trace[-1]
st = t.status()
check(set(tr) == {"t", "raw", "tgt", "pose", "moving", "homing", "stale", "reports", "lag"} and "speed_mm_s" in st
      and "hid_drain_max" in st, "逐拍记录与状态里带上速度、HID 统计字段")

t.update_config({"gain_mm": 60})
a, leash = t.cfg.gain_mm, t._leash_mm()
t.update_config({"gain_mm": 500})
b = t.cfg.gain_mm
t.update_config({"gain_mm": 12})
check(a == 60 and abs(leash - 40.0) < 1e-6 and b == 60 and t._leash_mm() == 10.0,
      f"增益设 60 生效、设 500 被忽略（仍是 {b}）；目标领先量 = 增益÷1.2，夹在 8~40：{leash} → {t._leash_mm()}")
t.stop()

print("[Teach 会话里没有鼠标读数：每一拍照样发保活，目标不变]")
fake = FakeBridge()
t = make(fake)
t._latest = None
n0 = len(ops(fake, "teach_target"))
for _ in range(5):
    t._control_tick(0.1)
tg = ops(fake, "teach_target")[n0:]
check(len(tg) == 5 and all(max(abs(a - b) for a, b in zip(c[2]["target"], HOME)) < 1e-6 for c in tg) and fake.pose == HOME,
      "鼠标一条报告都没发过：5 拍 5 条保活，目标恒为起点位姿，臂不动")
t.stop()

print("[备用通道 moveToPoint]")
fake = FakeBridge()
t = make(fake, {"channel": "moveToPoint"})
t._latest = stick(x=1.0)
t._control_tick(0.1)
t._latest = stick()
t._control_tick(0.1)
t.stop()
check(not ops(fake, "teach_start") and not ops(fake, "teach_target") and len(ops(fake, "cartesian")) == 1
      and len(ops(fake, "stop")) == 2 and t.state == "idle",
      "切回 moveToPoint：行为与原来一致（cartesian + 松手/停止时 stop）")

print("\n全部通过" if OK[0] else "\n存在失败项")
sys.exit(0 if OK[0] else 1)
