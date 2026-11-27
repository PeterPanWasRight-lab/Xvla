#!/usr/bin/env python3
"""Teach 通路离线验证（不碰网络、不碰控制器）。

真实的 robot_bridge / TeachController / 上游 Hrcs3TeachMoveController.connect() 全都执行，
只把最底层的 TCP 命令客户端与 UDP 客户端换成记录型假对象。任何 UDP 发送都会被熔断并
记为失败；TCP 只允许连回环地址（本测试自起的 HTTP 服务）。

用法：python3 test_teach_offline.py [仓库根目录]
"""
from __future__ import annotations

import json
import logging
import re
import socket
import struct
import sys
import threading
import time
import types
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/Users/meelab/peterpanWorkspace/Xvla"

# ---- 网络熔断（必须在导入被测代码之前装好） --------------------------------
_connect, _connect_ex = socket.socket.connect, socket.socket.connect_ex
BLOCKED: list[str] = []


def _guard_connect(self, addr, real):
    if not (isinstance(addr, tuple) and addr[0] in ("127.0.0.1", "::1")):
        BLOCKED.append(f"connect {addr!r}")
        raise RuntimeError(f"测试试图访问网络：{addr!r}")
    return real(self, addr)


def _guard_sendto(self, *args, **kwargs):
    BLOCKED.append(f"sendto {args!r}")
    raise RuntimeError("测试试图发送 UDP")


socket.socket.connect = lambda self, addr: _guard_connect(self, addr, _connect)
socket.socket.connect_ex = lambda self, addr: _guard_connect(self, addr, _connect_ex)
socket.socket.sendto = _guard_sendto

logging.basicConfig(level=logging.INFO, format="    log %(levelname)s %(name)s: %(message)s")

sys.path.insert(0, ROOT + "/WebServer")   # robot_bridge 自己会把仓库根目录加进 sys.path
import robot_bridge as rb  # noqa: E402
from HSrealRobot import HsCellConfig  # noqa: E402

RealTeachController = rb.TeachController
RealUdp = rb.Hrcs3TeachMoveController  # 仅确认子类关系
assert issubclass(RealTeachController, RealUdp)
import HSrealRobot._protocol.hrcs3_udp as udp_module  # noqa: E402
from HSrealRobot._protocol.hrcs3 import (  # noqa: E402
    _euler_zyx_deg_to_matrix as rot_zyx,
    _matrix_to_euler_zyx_deg as euler_zyx,
)

TASK = "lerobot_hs3"
DEINIT = f'rob.executor.nfsDeinit("{TASK}")'
LEFT_INS = ("Teach_Move REG = -1 GPNUM = 4 MODE = 0 HOLD = TRUE STATUS = IR[1] "
            "TIMEOUT = 3600000, DI[1] = ON")
RIGHT_INS = ("Teach_Move REG = -1 GPNUM = 2 MODE = 0 HOLD = TRUE STATUS = IR[1] "
             "TIMEOUT = 3600000, DI[1] = ON")
START_POSE = [636.4, -312.1, 790.0, -163.1, 2.7, -178.6]


# ---- 假对象 ------------------------------------------------------------------
class FakeClient:
    """替代 Hrcs3CommandClient：记录每一帧，按命令名给出控制器应答。"""

    def __init__(self):
        self.sock = None
        self.tcp: list[str] = []
        self.rt: list[str] = []
        self.state = "3"

    @property
    def is_connected(self):
        return self.sock is not None

    fail_connect = False   # 类级

    def connect(self):
        if FakeClient.fail_connect:
            raise ConnectionRefusedError("[Errno 111] Connection refused（模拟）")
        self.sock = object()

    def close(self):
        self.sock = None

    state_override = None   # 类级：设成 "5" 即模拟 NFS 任务 FAULT

    def _reply(self, cmd):
        if cmd.startswith("sysState"):
            return 0
        if "nfsDeinit" in cmd:
            return 0
        if cmd == "reset()":
            return "void"
        if "setEn" in cmd:
            return 0
        if "nfsInit" in cmd:
            return 1
        if "nfsStart" in cmd:
            return "void"
        if "getLocData" in cmd:
            return START_POSE + [0.0, 0.0, 0.0]
        if "nfsAddIns" in cmd:
            return 1
        if "getState" in cmd:
            if FakeClient.script is not None:
                return FakeClient.script(time.monotonic() - self.born)
            return FakeClient.state_override if FakeClient.state_override is not None else self.state
        raise AssertionError(f"未预期的命令：{cmd}")

    script = None   # 类级：f(距会话建立的秒数) -> 任务状态字符串；设了就不看 state / state_override
    born = 0.0

    def command(self, cmd):
        self.tcp.append(cmd)
        TRACE.append(("teach", cmd))
        return self._reply(cmd)

    def send_realtime(self, cmd):
        self.rt.append(cmd)
        TRACE.append(("teach", cmd))
        return self._reply(cmd)


class FakeUdp:
    """替代 Hrcs3DistUdpClient：记录构造参数、建链调用与每一帧 InPos。"""

    instances: list["FakeUdp"] = []
    next_fail_login = False
    next_fail_after = None

    def __init__(self, ip, server_port=26000, client_id=3232, timeout=1.0, recv_buf=4096):
        self.ip, self.server_port, self.client_id = ip, server_port, client_id
        self.calls: list[tuple] = []
        self.sent: list[tuple[bytes, int]] = []
        self.session = 0
        self.fail_login = FakeUdp.next_fail_login
        self.fail_after = FakeUdp.next_fail_after
        FakeUdp.instances.append(self)

    @property
    def is_connected(self):
        return self.session != 0

    def login(self):
        self.calls.append(("login",))
        if self.fail_login:
            raise RuntimeError("Dist UDP 登录被拒绝：sessionId=0")
        self.session = 4242

    def create_channel(self, channel_id, bufsize, *, rxs=(), txs=("channel0.InPos",),
                       ref_engine="enginerobsys"):
        self.calls.append(("create", channel_id, bufsize, tuple(rxs), tuple(txs), ref_engine))

    def send_inpos(self, data, channel_id):
        if self.fail_after is not None and len(self.sent) >= self.fail_after:
            raise TimeoutError("模拟 UDP 超时")
        self.sent.append((data, channel_id))
        return 8

    def clean_data(self, channel_id):
        self.calls.append(("clean", channel_id))

    def logout(self):
        self.calls.append(("logout",))
        self.session = 0

    def close(self):
        self.calls.append(("close",))


udp_module.Hrcs3DistUdpClient = FakeUdp
SESSIONS: list[FakeClient] = []


def factory(*args, **kwargs):
    client = FakeClient()
    client.born = time.monotonic()
    SESSIONS.append(client)
    return RealTeachController(*args, client=client, sleep=lambda s: None, **kwargs)


rb.TeachController = factory


# ---- 被测对象：真实 Motion + 真实 HTTP Handler，假 sampler / 假运动通道 ------
cell = types.SimpleNamespace(_connected=True, config=HsCellConfig(), _live={})
motion = rb.Motion(cell, allow=True)
TRACE: list[tuple[str, str]] = []      # (谁发的, 命令)——桥自己的命令客户端和会话客户端合在一起的时间顺序
FAIL_SETEN: set[int] = set()           # 这些轴组的 setEn 模拟失败（比如控制器有报警时）


def fake_send(cmd, action, expect=(0,)):
    TRACE.append(("bridge", cmd))
    m = re.search(r"setEn\((\d+),1\)", cmd)
    if m and int(m.group(1)) in FAIL_SETEN:
        raise RuntimeError(f"{action}失败：控制器返回 -1（模拟）")
    return 0


motion._send = fake_send
motion._groups = lambda: [0, 1, 2, 3]


class FakeSampler:
    def __init__(self, c):
        self.cell = c

    def snapshot(self):
        return {"ok": True, "note": "offline-test"}


rb.Handler.sampler = FakeSampler(cell)
rb.Handler.motion = motion
server = ThreadingHTTPServer(("127.0.0.1", 0), rb.Handler)
server.daemon_threads = True
PORT = server.server_address[1]
threading.Thread(target=server.serve_forever, daemon=True).start()

# ---- 小工具 ------------------------------------------------------------------
FAILS: list[str] = []
PASSES = 0


def check(cond, msg):
    global PASSES
    if cond:
        PASSES += 1
    else:
        FAILS.append(msg)
        print(f"  FAIL  {msg}")


def until(pred, timeout=2.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.02)
    return pred()


def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def get(path):
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}", timeout=5) as r:
        return r.status, json.loads(r.read())


def start(arm="left", **extra):
    return post("/api/cmd", {"op": "teach_start", "arm": arm, "confirm": True, **extra})


def stop():
    return post("/api/cmd", {"op": "teach_stop", "confirm": True})


def aim(arm="left", dx=0.0, drz=0.0, dry=0.0, drx=0.0):
    """目标 = 启动位姿沿 X 平移 dx，再叠加**基坐标系**下的旋转 Rz(drz)·Ry(dry)·Rx(drx)。

    不能直接给欧拉角分量做加法：ZYX 欧拉角里给 ry 加 1° 并不等于绕基坐标系 Y 转 1°
    （当前姿态 rz≈-163°、rx≈-179° 时两者差得很远），必须按矩阵合成。
    """
    p = START_POSE
    e = euler_zyx(rot_zyx([drz, dry, drx]) @ rot_zyx(p[3:6]))
    # teach_target 的 target 是 6 维列表 [x, y, z, rz, ry, rx]（原有接口约定）
    return post("/api/cmd", {"op": "teach_target", "arm": arm, "confirm": True,
                             "target": [p[0] + dx, p[1], p[2], float(e[0]), float(e[1]), float(e[2])]})


def near(rel, want, tol=1e-6):
    """relative 是否等于期望的 6 维向量。"""
    return len(rel) == 6 and all(abs(a - b) < tol for a, b in zip(rel, want))


def rel_of(resp):
    return resp.get("result", {}).get("relative") or []


def frames(udp):
    return [struct.unpack("<9d9i", d)[:6] for d, _ in udp.sent]


def no_disable(client):
    return not any("setEn" in f and f.endswith(",0)") for f in client.tcp)


def expected_start(gp):
    return ["sysState()", DEINIT, "reset()", "sysState()", f"rob.mot.setEn({gp},1)",
            f'rob.executor.nfsInit("{TASK}","{gp}")', f'rob.executor.nfsStart("{TASK}")',
            f"rob.mot.getLocData({gp})"]


def main() -> int:
    # ---- A. 指令串与参数校验（只构造对象，不建会话） ----
    print("[A] 指令串 / 参数校验")
    ctrl = RealTeachController("192.168.0.1", gp=2, teach_gpnum=4, teach_mode=0, timeout_ms=3600000,
                               use_lr_register=False, enable_orientation=True)
    check(ctrl.teach_instruction() == LEFT_INS, f"左臂指令串不符：{ctrl.teach_instruction()}")
    ctrl = RealTeachController("192.168.0.1", gp=1, teach_gpnum=2, teach_mode=0, timeout_ms=3600000,
                               use_lr_register=False, enable_orientation=True)
    check(ctrl.teach_instruction() == RIGHT_INS, f"右臂指令串不符：{ctrl.teach_instruction()}")
    # 上游默认 gp+1 在 gp=2 上正是当初发错的 3：现在必须直接拒绝
    for bad in (dict(gp=2), dict(gp=2, gpnum=3), dict(gp=2, gpnum=0), dict(gp=2, gpnum=16),
                dict(gp=2, gpnum=4, timeout=0), dict(gp=2, gpnum=4, timeout=True),
                dict(gp=2, gpnum=4, timeout=1.5)):
        try:
            RealTeachController("192.168.0.1", teach_gpnum=bad.get("gpnum"),
                                timeout_ms=bad.get("timeout", 3600000), gp=bad["gp"])
            check(False, f"应拒绝的参数被接受：{bad}")
        except ValueError:
            check(True, "")
    lr = RealTeachController("192.168.0.1", gp=2, teach_gpnum=4, timeout_ms=1000)
    check(lr.teach_instruction() == (
        "Teach_Move REG = 88 GPNUM = 4 MODE = 32 HOLD = TRUE STATUS = IR[1] "
        "TIMEOUT = 1000, DI[1] = ON"), "LR 模式指令串（上游默认 MODE=32）不符")

    # ---- B. 左臂完整流程 ----
    print("[B] 左臂完整流程：HTTP → Motion → 真实 connect() → 假客户端")
    n0 = len(SESSIONS)
    status, resp = start("left", rotation=False)
    check(status == 200 and resp.get("result", {}).get("started") is True,
          f"teach_start 左臂失败：{status} {resp}")
    client, udp = SESSIONS[-1], FakeUdp.instances[-1]
    res = resp.get("result", {})
    check(len(SESSIONS) == n0 + 1, "应恰好建立一个会话")
    check(res.get("instruction") == LEFT_INS, f"响应里的指令串不符：{res.get('instruction')}")
    check(res.get("tx") == ["channel2.InPos"], f"响应 tx 不符：{res.get('tx')}")
    check(client.tcp[:8] == expected_start(2), f"启动帧序列不符：{client.tcp[:8]}")
    check(client.rt == [f'rob.executor.nfsAddIns("{TASK}","{LEFT_INS}")'], f"上线指令帧不符：{client.rt}")
    check((udp.server_port, udp.client_id) == (26000, 3232), f"UDP 参数不符：{udp.server_port} {udp.client_id}")
    check(udp.calls[:2] == [("login",), ("create", 2, 8, (), ("channel2.InPos",), "enginerobsys")],
          f"UDP 建链调用不符：{udp.calls[:2]}")
    check(until(lambda: motion._teach_task_state == 3), "监控线程应读到任务状态 3")
    check(len(udp.sent) > 20 and all(ch == 2 and len(d) == 108 for d, ch in udp.sent),
          "流线程应在通道 2 上持续发 108 字节帧")
    check(all(f == (0.0,) * 6 for f in frames(udp)), "启动阶段线上应全是零目标帧")
    status, resp = post("/api/cmd", {"op": "cartesian", "arm": "left", "confirm": True,
                                     "target": {"x": 1, "y": 2, "z": 3, "rz": 0, "ry": 0, "rx": 0}})
    check(status == 403 and "Teach_Move 流控制中" in resp.get("error", ""), "会话期间 moveToPoint 应被拒")

    print("[B2] 限速 / 平移")
    time.sleep(0.15)
    status, resp = aim(dx=50.0)
    check(status == 200 and near(rel_of(resp), [12.0, 0, 0, 0, 0, 0])
          and resp.get("result", {}).get("clamped") is True, f"限速：一帧 +50mm 应被夹到 12mm（120mm/s×0.1s），实际 {status} {resp}")
    status, resp = aim(dx=1.0)
    check(status == 200 and near(rel_of(resp), [11.4, 0, 0, 0, 0, 0])
          and resp.get("result", {}).get("clamped") is True, f"限速：回拉同样受限（每拍至少 0.6mm），实际 {status} {resp}")
    time.sleep(0.15)
    status, resp = aim(dx=1.0, drz=10.0)
    check(status == 200 and near(rel_of(resp), [1.0, 0, 0, 0, 0, 0])
          and resp.get("result", {}).get("clamped") is False,
          f"应到位且 rotation=false 时旋转恒为 0：{status} {resp}")
    check(until(lambda: any(abs(f[0] - 1.0) < 1e-6 and f[1:] == (0.0,) * 5 for f in frames(udp)[-40:])),
          "线上帧应解码为 x=+1mm、其余为 0")

    status, resp = stop()
    check(status == 200 and resp["result"]["stopped"] is True and resp["result"]["confirmed"] is True,
          f"teach_stop 应成功且确认：{resp}")
    check(udp.calls[-3:] == [("clean", 2), ("logout",), ("close",)], f"UDP 拆链顺序不符：{udp.calls[-3:]}")
    check(client.tcp[-1] == DEINIT, f"最后一帧应是 nfsDeinit：{client.tcp[-1]}")
    check(no_disable(client), "全程不应出现下使能帧")
    check(motion._teach is None and motion._teach_last_error is None, "正常关闭后不应残留错误")
    status, resp = stop()
    check(status == 200 and resp["result"]["stopped"] is False, "重复 stop 应返回无会话")

    # ---- C. 右臂 ----
    print("[C] 右臂：GPNUM=2 / channel1.InPos / 通道 3")
    status, resp = start("right", rotation=False)
    client, udp = SESSIONS[-1], FakeUdp.instances[-1]
    res = resp.get("result", {})
    check(status == 200 and res.get("instruction") == RIGHT_INS and res.get("tx") == ["channel1.InPos"],
          f"右臂 teach_start 不符：{status} {res.get('instruction')} {res.get('tx')}")
    check(client.tcp[:8] == expected_start(1), f"右臂启动帧序列不符：{client.tcp[:8]}")
    check(client.rt == [f'rob.executor.nfsAddIns("{TASK}","{RIGHT_INS}")'], f"右臂上线指令帧不符：{client.rt}")
    check(udp.client_id == 3233 and udp.calls[1] == ("create", 3, 8, (), ("channel1.InPos",), "enginerobsys"),
          f"右臂 UDP 建链不符：{udp.client_id} {udp.calls[:2]}")
    time.sleep(0.3)
    check(len(udp.sent) > 20 and all(ch == 3 for _, ch in udp.sent), "右臂流应走通道 3")
    check(stop()[0] == 200, "右臂 stop 应成功")

    # ---- D. 旋转 ----
    print("[D] 旋转：Rz +1.5° / Ry +1.0°")
    status, resp = start("left")
    client, udp = SESSIONS[-1], FakeUdp.instances[-1]
    time.sleep(0.15)
    status, resp = aim(drz=1.5, dry=1.0)
    check(status == 200 and near(rel_of(resp), [0, 0, 0, 1.5, 1.0, 0])
          and resp.get("result", {}).get("clamped") is False, f"旋转相对量不符：{status} {resp}")
    check(until(lambda: any(abs(f[3] - 1.5) < 1e-6 and abs(f[4] - 1.0) < 1e-6 for f in frames(udp)[-40:])),
          "线上帧应解码为 Rz=1.5 / Ry=1.0")
    check(stop()[0] == 200, "旋转测试后 stop 应成功")

    # ---- E. MODE 覆盖 ----
    print("[E] MODE 覆盖")
    status, resp = start("left", mode=32)
    check(status == 200 and "MODE = 32" in resp["result"]["instruction"], f"MODE=32 覆盖失败：{resp}")
    # 控制器若把任务状态回成 "3.0" 这种写法，监控也要认
    SESSIONS[-1].state = "3.0"
    check(until(lambda: motion._teach_task_state == 3), 'getState 回 "3.0" 时应解析为 3')
    check(stop()[0] == 200, "MODE 覆盖测试后 stop 应成功")

    # ---- F. 非法输入 ----
    print("[F] 非法输入")
    n0 = len(SESSIONS)
    for extra, want in ((dict(rotation="yes"), 400), (dict(mode=16), 400), (dict(mode="0"), 400),
                        (dict(mode=True), 400), (dict(mode=0.0), 400)):
        body = {"op": "teach_start", "arm": "left", "confirm": True, **extra}
        status, resp = post("/api/cmd", body)
        check(status == want and "error" in resp, f"应 {want}：{extra} → {status} {resp}")
    status, resp = post("/api/cmd", {"op": "teach_start", "arm": "left"})
    check(status == 403, f"缺 confirm 应 403：{status}")
    check(len(SESSIONS) == n0 and motion._teach is None, "非法输入不应建立会话")

    # ---- G. 运动锁 ----
    print("[G] 运动锁")
    token = motion.lock_acquire({"holder": "teleop"})["token"]
    check(start("left")[0] == 403, "持锁期间 teach_start 应被拒")
    check(post("/api/cmd", {"op": "teach_target", "arm": "left", "confirm": True,
                            "target": START_POSE})[0] == 403, "持锁期间 teach_target 应被拒")
    status, _ = stop()
    check(status == 200, "teach_stop 不应受锁限制")
    status, resp = post("/api/cmd", {"op": "teach_start", "arm": "left", "confirm": True,
                                     "teleop_token": token})
    check(status == 200, f"持 token 应能启动 teach：{status} {resp}")
    check(stop()[0] == 200, "持 token 会话应能停止")
    motion.lock_release({"token": token})

    # ---- H. 通道配置防呆 ----
    print("[H] 通道配置防呆")
    left = cell.config.arm("left")
    old = left.dist_tx_channels
    left.dist_tx_channels = ("channel0.InPos",)
    try:
        status, resp = start("left")
        check(status == 400 and "channel2.InPos" in resp.get("error", ""), f"通道配错应 400：{status} {resp}")
    finally:
        left.dist_tx_channels = old

    # ---- I. 任务 FAULT 自动关会话 ----
    print("[I] NFS 任务 FAULT → 自动关会话")
    FakeClient.state_override = "5"
    status, resp = start("left")
    client = SESSIONS[-1]
    check(status == 200, "FAULT 测试的会话应能启动")
    check(until(lambda: motion._teach is None), "FAULT 后会话应被自动关闭")
    check((motion._teach_last_error or "").startswith("NFS 任务 FAULT"), f"应记录 FAULT 原因：{motion._teach_last_error}")
    check(client.tcp[-1] == DEINIT and no_disable(client), "FAULT 关闭应发 nfsDeinit 且不下使能")
    FakeClient.state_override = None

    # ---- J. UDP 流线程挂掉 → 自动关会话 ----
    print("[J] UDP 流线程异常退出 → 自动关会话")
    FakeUdp.next_fail_after = 5
    status, resp = start("left")
    client = SESSIONS[-1]
    check(status == 200, "流故障测试的会话应能启动")
    check(until(lambda: motion._teach is None), "流线程挂掉后会话应被自动关闭")
    check("UDP 流线程异常退出" in (motion._teach_last_error or ""), f"应记录流故障原因：{motion._teach_last_error}")
    check(client.tcp[-1] == DEINIT and no_disable(client), "流故障关闭应发 nfsDeinit 且不下使能")
    FakeUdp.next_fail_after = None

    # ---- K. 半截会话清理 ----
    print("[K] 技能已起、UDP 登录失败 → 收掉半截会话")
    FakeUdp.next_fail_login = True
    n0 = len(SESSIONS)
    status, resp = start("left")
    check(status == 500, f"UDP 登录失败应 500：{status}")
    client = SESSIONS[-1]
    check(len(SESSIONS) == n0 + 1 and motion._teach is None, "失败后不应残留会话")
    check(bool(client.rt) and LEFT_INS in client.rt[0], "技能指令应已下发（connect 成功）")
    check(client.tcp[-1] == DEINIT and no_disable(client), "半截会话应收掉且不下使能")
    FakeUdp.next_fail_login = False
    status, resp = start("left")
    check(status == 200, f"清理后应能立刻重新启动：{status} {resp}")
    check(stop()[0] == 200, "重启的会话应能停止")

    # ---- L. 看门狗 ----
    print("[L] teach_target 断流看门狗")
    motion.TEACH_WATCHDOG_S = 0.3
    status, _ = start("left")
    client = SESSIONS[-1]
    time.sleep(0.5)
    get("/api/state")
    check(status == 200 and motion._teach is None and client.tcp[-1] == DEINIT, "断流后会话应被看门狗关闭")
    motion.TEACH_WATCHDOG_S = 3.0

    # ---- M. health ----
    print("[M] /api/health 的 teach 字段")
    status, health = get("/api/health")
    check(status == 200 and {"active", "arm", "task_state", "stream_error", "last_error"} <= set(health["teach"]),
          f"health.teach 缺字段：{health.get('teach')}")
    check(bool(health["teach"]["last_error"]), "health.teach.last_error 应保留上次失败原因")

    # ---- N. 急停 ----
    print("[N] 会话中急停")
    status, resp = start("left")
    client = SESSIONS[-1]
    status, resp = post("/api/cmd", {"op": "estop", "arm": "left", "confirm": True})
    check(status == 200 and motion._teach is None and client.tcp[-1] == DEINIT, f"急停应关掉 Teach 会话：{resp}")

    # ---- O. 任务没开始运行（2026-11-25 16:13 / 17:46 现场）----
    print("[O] 使能顺序 + 任务停在「就绪」")
    def reset_fake():
        FakeClient.state_override = None
        FakeClient.script = None
        FakeClient.state = "3"
        FAIL_SETEN.clear()
        TRACE.clear()
        motion._teach_last_error = None
        assert motion._teach is None

    reset_fake()
    status, resp = start("left")
    client = SESSIONS[-1]
    check(status == 200, f"O1 会话应能启动：{status} {resp}")
    pre = [c for src, c in TRACE[:TRACE.index(("teach", "sysState()"))] if src == "bridge"]
    check(pre == [f"rob.mot.setEn({gp},1)" for gp in (0, 1, 2, 3)],
          f"O1 Teach 会话的第一条命令之前，应先把 4 个轴组全部使能：{TRACE[:6]}")
    i_move = TRACE.index(("teach", f'rob.executor.nfsAddIns("{TASK}","{LEFT_INS}")'))
    check(all(("bridge", f"rob.mot.setEn({gp},1)") in TRACE[:i_move] for gp in (0, 1, 2, 3)),
          "O1 Teach_Move 指令发出时 4 个轴组都已使能")
    enables = [i for i, (src, c) in enumerate(TRACE) if src == "bridge"]
    check(len(enables) == 8 and min(enables[:4]) < TRACE.index(("teach", "sysState()"))
          and min(enables[4:]) > i_move,
          f"O1 connect 之后的补使能应保留（共 8 条）：{len(enables)}")
    check(until(lambda: motion._teach_task_state == 3), "O1 正常会话读到任务状态 3")
    time.sleep(1.8)                       # 超过宽限期
    check(motion._teach is not None and motion._teach_last_error is None,
          "O2 正常运行的会话过了宽限期不能被误收")
    check(stop()[0] == 200, "O2 正常会话 stop 应成功")
    check(client.tcp[-1] == DEINIT and no_disable(client), "O2 正常关闭应发 nfsDeinit 且不下使能")

    # O3：一直停在就绪（16:13 的现象）→ 1.5s 左右收会话、写明原因
    reset_fake()
    FakeClient.state_override = "2"
    t0 = time.monotonic()
    status, resp = start("left")
    client = SESSIONS[-1]
    check(status == 200, f"O3 任务就绪时会话照样建立（和现场一致）：{status}")
    check(motion._teach is not None, "O3 刚建立时会话应在")
    check(until(lambda: motion._teach is None, timeout=4.0), "O3 停在就绪的会话应被自动关闭")
    took = time.monotonic() - t0
    check(1.4 <= took <= 3.0, f"O3 应在宽限期（1.5s）后不久关闭，实际 {took:.2f}s")
    err = motion._teach_last_error or ""
    check(err.startswith("NFS 任务没有开始运行") and "getState=2" in err and "上使能" in err,
          f"O3 应写明原因：{err}")
    check(until(lambda: client.tcp[-1] == DEINIT, timeout=3.0) and no_disable(client), "O3 关闭应发 nfsDeinit 且不下使能")
    check(get("/api/health")[1]["teach"]["active"] is False, "O3 health 里会话应为不活跃")
    status, resp = post("/api/cmd", {"op": "teach_target", "arm": "left", "confirm": True,
                                     "target": START_POSE})
    check(status == 500 and "没有活跃的 Teach 会话" in resp.get("error", ""),
          f"O3 收掉之后 teach_target 应被拒：{status} {resp}")
    check(not motion.lock_info()["locked"], "O3 运动锁不应被桥占住")

    # O4：1.0s 才开始运行（慢启动但在宽限期内）→ 不收
    reset_fake()
    FakeClient.script = lambda t: "3" if t >= 1.0 else "2"
    status, resp = start("left")
    client = SESSIONS[-1]
    check(status == 200 and until(lambda: motion._teach_task_state == 3), "O4 慢启动的会话应最终读到 3")
    time.sleep(1.8)
    check(motion._teach is not None and motion._teach_last_error is None, "O4 宽限期内开始运行的不应被收")
    check(stop()[0] == 200, "O4 stop 应成功")

    # O5：别的非运行状态（1=没加载）也一样处理
    reset_fake()
    FakeClient.state_override = "1"
    start("left")
    client = SESSIONS[-1]
    check(until(lambda: motion._teach is None, timeout=4.0), "O5 一直是状态 1 的会话应被关闭")
    check("getState=1" in (motion._teach_last_error or ""), f"O5 原因里应带状态：{motion._teach_last_error}")
    check(until(lambda: client.tcp[-1] == DEINIT, timeout=3.0), "O5 关闭应发 nfsDeinit")

    # O6：收掉之后马上重开（现场 16:17:41、17:46:41 的第二次会话）→ 正常
    reset_fake()
    status, resp = start("left")
    check(status == 200 and until(lambda: motion._teach_task_state == 3), "O6 重开的会话应正常运行")
    check(stop()[0] == 200, "O6 重开会话 stop 应成功")

    # O7：使能没成功（比如控制器有报警）→ 任务还是停在就绪 → 现在会报出来，不再干等
    reset_fake()
    FAIL_SETEN.add(2)
    FakeClient.state_override = "2"
    status, resp = start("left")
    client = SESSIONS[-1]
    check(status == 200 and until(lambda: motion._teach is None, timeout=4.0),
          "O7 前置使能没成、任务停在就绪时会话应被关闭并报原因")
    check("NFS 任务没有开始运行" in (motion._teach_last_error or ""), "O7 应报出没开始运行")
    check(until(lambda: client.tcp[-1] == DEINIT, timeout=3.0) and no_disable(client), "O7 关闭应发 nfsDeinit 且不下使能")
    FAIL_SETEN.clear()

    # O8：前置使能全失败（控制器命令口不通）→ 不建会话
    reset_fake()
    FAIL_SETEN.update({0, 1, 2, 3})
    FakeClient.fail_connect = True
    status, resp = start("left")
    check(status == 500 and motion._teach is None, f"O8 connect 失败应 500 且无会话：{status}")
    FAIL_SETEN.clear()
    FakeClient.fail_connect = False
    reset_fake()
    status, resp = start("left")
    check(status == 200 and until(lambda: motion._teach_task_state == 3), "O8 恢复后应能正常启动")
    check(stop()[0] == 200, "O8 stop 应成功")

    time.sleep(0.3)
    leftovers = [t.name for t in threading.enumerate() if t.name in ("teach-stream", "teach-monitor")]
    check(not leftovers, f"有线程残留：{leftovers}")
    server.shutdown()
    server.server_close()
    print(f"\n通过 {PASSES} 项，失败 {len(FAILS)} 项；网络熔断触发 {len(BLOCKED)} 次 {BLOCKED}")
    return 1 if FAILS or BLOCKED else 0


if __name__ == "__main__":
    raise SystemExit(main())
