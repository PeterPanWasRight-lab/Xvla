#!/usr/bin/env python3
"""cell._calibrate_tcp：标定连接被打断后要关掉重连（用真实的 HSrealRobot.cell，只换掉那条连接）。"""
import sys, time, types
import numpy as np
ROOT = "/Users/meelab/peterpanWorkspace/Xvla"
sys.path.insert(0, ROOT)
from HSrealRobot.cell import HsCell, HsCellConfig  # noqa: E402

OK = [True]
def check(cond, msg):
    OK[0] = OK[0] and bool(cond)
    print(("  ok   " if cond else "  FAIL ") + msg)

START = [636.445, -312.070, 789.949, -163.086, 2.662, -178.555]
FLANGE = [400.0, -300.0, 200.0, 10.0, 0.0, 90.0]

class FakeClient:
    """标定专用连接：mode 决定 command() 怎么坏。"""
    def __init__(self):
        self.sock = None
        self.mode = "ok"
        self.connects = 0
        self.closes = 0
        self.calls = 0
    def connect(self):
        self.connects += 1
        self.sock = object()
    def close(self):
        self.closes += 1
        self.sock = None
    def command(self, cmd):
        self.calls += 1
        if self.mode == "broken":       # 对端已经复位过这条连接：写进去直接 Broken pipe
            raise BrokenPipeError(32, "Broken pipe")
        if self.mode == "reset":        # 读的时候被对端复位
            raise ConnectionResetError(104, "Connection reset by peer")
        if self.mode == "refused":      # 控制器命令口还没起来：connect 就被拒
            self.sock = None
            raise ConnectionRefusedError(111, "Connection refused")
        if "getLocData" in cmd:
            return START + [0.0, 0.0, 0.0]
        return FLANGE

cell = HsCell(HsCellConfig())
spec = cell.config.arm("left")
client = FakeClient()
cell._clients[f"calib:{spec.name}"] = client

def round():
    try:
        cell._calibrate_tcp(spec)
        return None
    except Exception as exc:  # noqa: BLE001
        return exc

print("[正常]")
client.mode = "ok"
check(round() is None and client.connects == 1 and cell._tcp_calib["left"]["iter"] == 1, "第一次：连上并标定成功")
check(round() is None and client.connects == 1 and client.closes == 0, "连接好着的时候不重连")

print("[2026-11-21~23、11-25 的刷屏：对端复位了连接]")
client.mode = "broken"
exc = round()
check(isinstance(exc, BrokenPipeError), f"这一轮报 Broken pipe（和现场一样）：{exc!r}")
check(client.sock is None, "出错后连接应被关掉（改之前一直留着死 socket）")
client.mode = "ok"
check(round() is None and client.connects == 2, "下一轮重新连上、标定恢复（改之前永远连不回来）")

client.mode = "reset"
exc = round()
check(isinstance(exc, ConnectionResetError) and client.sock is None, f"读的时候被复位（今晚 21:05 左臂的第一条）：{exc!r}")
client.mode = "ok"
check(round() is None and client.connects == 3, "下一轮重连成功")

print("[控制器命令口还没起来（今晚 21:05:07–21:05:xx 的 Connection refused）]")
client.mode = "refused"
n = 0
for _ in range(3):
    exc = round(); n += 1
    check(isinstance(exc, ConnectionRefusedError), f"第 {n} 次连接被拒：{exc!r}")
check(client.connects == 5 and client.sock is None, f"每轮重试一次连接，不留半截 socket（connect {client.connects} 次，sock={client.sock}）")
client.mode = "ok"
info = round()
check(info is None and cell._tcp_calib["left"]["iter"] == 5, "控制器回来后自动恢复，标定计数接着涨")

print("\n全部通过" if OK[0] else "\n存在失败项")
sys.exit(0 if OK[0] else 1)
