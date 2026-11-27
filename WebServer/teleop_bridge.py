#!/usr/bin/env python3
"""teleop_bridge.py — SpaceMouse 增量遥操作后端（gm-OMEN :8012）。

与 robot_bridge 的关系：读独立、写单点。
- 本进程只负责「读 SpaceMouse → 算目标」，运动指令全部经 HTTP 回环打到
  robot_bridge（:8010）的 /api/cmd，复用其全部安全校验（限速、全轴组使能、
  ±180° 回绕）——系统里「写命令的进程」仍然只有 Motion 一个。
- 互斥：激活时向 bridge 申请锁（token），网页点动被拒；急停/stop/使能
  /状态读永不被锁。bridge 侧 5s 心跳超时自动释放，本进程 2s 续一次。

控制约定（与用户 2026-11-23 确认）：
- 增益：满杆平移/旋转速度，页面滑块可调；
- 松手即停：杆量回到死区后目标不再前移，机械臂很快停下；
- 双键同按 = 全轴组急停并退出遥操作（沿用 lerobot ButtonManager 约定）；
- 左键按下=夹爪张开，右键按下=夹爪闭合（沿触发）。

两种下发通道（配置项 channel）：
- "teach"（默认，2026-11-24 真机验证通过）：让 bridge 起 Teach_Move 流会话，本进程把杆速
  积分成目标位姿，每 100ms 发一次 teach_target——这同时是保活心跳（bridge 3s 收不到就
  自动关会话）。控制器按目标的增量执行，臂速由「目标领先实际位姿多少」决定（增益÷K_TRACK）；
  松手后目标保持不变，臂大约再滑领先量的六成即停。
- "moveToPoint"（备用）：虚拟引导点 + moveToPoint 队列，松手时向 bridge 发 stop 清队列。

用法：
    python teleop_bridge.py --port 8012 --bridge http://127.0.0.1:8010
"""

from __future__ import annotations

import argparse
import collections
import json
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

BRIDGE = "http://127.0.0.1:8010"
DEADZONE = 0.08
SEND_PERIOD_S = 0.10    # 100ms：moveToPoint 模式平衡队列丢弃与响应；Teach 模式下同时是保活心跳
LOCK_TTL_S = 5.0
HEARTBEAT_S = 2.0
BUTTON_DEBOUNCE_S = 0.15
POSE_KEYS = ("x", "y", "z", "rz", "ry", "rx")
STICK_KEYS = ("x", "y", "z", "yaw", "pitch", "roll")


class _Neutral:
    """还没有任何鼠标报告时顶替读数用的「松手」状态。"""

    buttons = ()
    x = y = z = yaw = pitch = roll = 0.0


_NEUTRAL = _Neutral()
CHANNELS = ("teach", "moveToPoint")
GAIN_LIMITS = {"gain_mm": (0.1, 100.0), "gain_deg": (0.1, 45.0)}   # bridge 的流目标限速是 120mm/s、45°/s
# moveToPoint + 虚拟引导点：引导点领先实际位姿的上限
LEASH_MM, LEASH_DEG = 12.0, 1.5
# Teach 流式：机械臂的速度由「目标领先实际位姿多少」决定——控制器按增量执行，领先越多走得越快，
# 松手后还会把剩下的领先量走掉约六成才停（2026-11-24 现场逐拍记录：领先 11mm 时约 13–14mm/s）。
# 取 K_TRACK=1.2 (mm/s)/mm：想要 gain 的速度，就让目标领先 gain/K_TRACK。
# 领先量同时决定了松手后的滑行距离，所以设上下限。
K_TRACK_MM, K_TRACK_DEG = 1.2, 1.2
LEASH_MM_MIN, LEASH_MM_MAX = 8.0, 40.0
LEASH_DEG_MIN, LEASH_DEG_MAX = 1.5, 12.0
# 回位（把臂「流」到目标位姿；接管里不退出接管，没接管时用临时会话）
HOME_TOL_MM, HOME_TOL_DEG = 0.5, 0.3     # 臂停稳、且连续 3 拍都在容差内，才算到位
HOME_SETTLE_S = 2.0                      # 点回位后先等臂停稳（松手后的滑行）最多这么久
HOME_STILL_TICKS = 15                    # 补过步之后：连续这么多拍（1.5s）位姿不变才算「停稳」
                                         # （控制器执行补步时两段之间会停约 0.8s，看不够久会误判）
HOME_STILL_FIRST_TICKS = 8               # 还没补过步：连续 0.8s 不动就算停稳（目标停住后臂 0.5–0.7s 内停下）
HOME_REST_S = 1.0                        # 最后一次改目标之后至少过这么久，「臂没动」才算真的停稳
HOME_REBASE_TICKS = 8                    # 分段回位时，臂连续 0.8s 不动、且目标停下满 1s 才重开会话
                                         # （臂还在走最后一点领先量时启动技能，控制器可能不接）
# 2026-11-25 真机逐拍记录（Log/teleop_trace_run1.json、run2.json）：控制器执行目标的增量，但要 0.2–0.3s
# 才开始动；跟着移动的目标走，目标停住后 0.5–0.7s 内停下，可能离目标差 0–1.5mm。停稳之后再来一个小增量，
# 臂会分两段走：先回到上一个目标、停约 0.8s、再走到新目标。所以「停稳」要看够 1.5s。
# 回位 = 目标匀速直线推进（推进量只按「目标离 goal 还差多少」算，永远不超过 goal；先平移后旋转）
#      → 贴到会话活动范围的边就重开会话接着推（分段）→ 等臂停稳 → 差一点就从静止补一小步。
# 臂的速度大致和领先量成正比：2026-11-26 真机上领先 2.5° 时旋转只有约 2.5–3°/s，转 25.6° 一段要 10.7s；
# 领先 14mm 时平移约 25–38mm/s。用户要求回位快一点，所以把领先量上限放开（第六版是 14mm / 2.5°）。
# 短回位（不到 14mm、2.5°）的领先量本来就到不了上限，行为和第六版一样；只有长回位变快。
HOME_SPEED_MM_S, HOME_SPEED_DEG_S = 60.0, 30.0    # 目标推进速度（bridge 的限速是 120mm/s、45°/s）
HOME_LEAD_MM, HOME_LEAD_DEG = 20.0, 10.0          # 目标最多领先臂这么多（臂跟不上时先不往前推）；
                                         # 平移看 xyz 的合量、旋转看姿态三轴的合量，不是每轴各给这么多
HOME_FIX_MM, HOME_FIX_DEG = 4.0, 1.5              # 停稳后离目标还远时，从静止补的一小步上限
HOME_FIX_MAX = 12                                 # 补这么多步还没到位就放弃
HOME_FIX_WAIT_S = 3.0                             # 补了一步之后至少等这么久，才能再补一步、或者判到位
HOME_MAX_MM, HOME_MAX_DEG = 500.0, 180.0          # 目标离当前位姿的上限（每个轴），超出直接拒绝
HOME_SEG_MARGIN_MM, HOME_SEG_MARGIN_DEG = 5.0, 2.0   # 距会话活动范围边缘这么远就先不推，准备分段
HOME_REBASE_MAX = 40                              # 分段回位最多重开这么多次会话
HOME_TRACE_NAME = "teleop_home.jsonl"             # 每次回位的逐拍记录追加写到 Log 目录下的这个文件（见 _dump_home_trace）
HOME_TRACE_PARAMS = ("HOME_SPEED_MM_S", "HOME_SPEED_DEG_S", "HOME_LEAD_MM", "HOME_LEAD_DEG",
                     "HOME_STILL_FIRST_TICKS", "HOME_REBASE_TICKS")   # 记录里顺带存下当时的速度参数
# Teach 流式：相对会话起点的活动范围。bridge 的硬限是 ±300mm/±30°，超了直接拒绝，
# 这里留余量先把目标夹住，免得一次拒绝把整个遥操作打断。
TEACH_RANGE_MM, TEACH_RANGE_DEG = 290.0, 28.0
# 鼠标读数保护（2026-11-24 现场「偶发松手后飘移长距离」）
HID_STALE_S = 0.5        # 这么久没有新的 HID 报告，就当鼠标已松手
REST_BAND = 0.12         # 六个轴都落在这个带内视为「回中」
REST_OFFSET_MAX = 0.25   # 自动学到的零位偏置最大多少


def wrap180(d: float) -> float:
    return (d + 180.0) % 360.0 - 180.0


def http_json(base: str, method: str, path: str, payload: dict | None = None,
              timeout: float = 5.0) -> dict:
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"} if data else {}
    req = urllib.request.Request(base.rstrip("/") + path, data=data,
                                 headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read() or b"{}")


class TeleopConfig:
    def __init__(self) -> None:
        self.arm = "left"
        self.channel = "teach"    # "teach" = Teach_Move 流式通道；"moveToPoint" = 虚拟引导点（备用）
        self.gain_mm = 8.0        # 满杆平移速度 mm/s
        self.gain_deg = 4.0        # 满杆旋转速度 °/s（2026-11-23 用户实测 8 太敏感，减半）
        # 轴号方向（现场标定后存配置）。键与控制器位姿序对应：
        # x, y, z, rz, ry, rx（与 HRCS moveToPoint 的 Apos 顺序一致）
        self.invert = {"x": 1, "y": 1, "z": 1, "rz": 1, "ry": 1, "rx": 1}
        self.swap_xy = False     # 鼠标 x/y 轴与机器人 x/y 对调（安装朝向/操作习惯）

    def to_dict(self) -> dict:
        return {"arm": self.arm, "channel": self.channel, "gain_mm": self.gain_mm,
                "gain_deg": self.gain_deg, "invert": self.invert,
                "swap_xy": self.swap_xy}


def apply_deadzone(v: float, dz: float = DEADZONE) -> float:
    if abs(v) <= dz:
        return 0.0
    return (1.0 if v > 0 else -1.0) * (abs(v) - dz) / (1.0 - dz)


class ButtonManager:
    """双按钮（用户 2026-11-23 约定）：
    - 左键按下 = 夹爪张开；右键按下 = 夹爪闭合（沿触发，150ms 去抖）
    - 双键同按 = 全轴组急停
    """

    def __init__(self) -> None:
        self.current = [False, False]
        self.last_change = 0.0

    def update(self, buttons: list) -> str | None:
        """返回事件：grip_open / grip_close / estop / None"""
        now = time.monotonic()
        btn = [bool(buttons[i]) if len(buttons) > i else False for i in range(2)]
        if btn[0] and btn[1]:
            return "estop"
        if btn == self.current:
            return None
        if now - self.last_change < BUTTON_DEBOUNCE_S:
            return None
        prev = list(self.current)
        self.current = btn
        self.last_change = now
        # 按下沿触发夹爪（按住不重复触发，松开复位）
        if btn[0] and not prev[0]:
            return "grip_open"
        if btn[1] and not prev[1]:
            return "grip_close"
        return None


class Teleop:
    def __init__(self, bridge: str) -> None:
        self.bridge = bridge
        self.cfg = TeleopConfig()
        self.cfg_path = Path("/home/gm/hs_data/.teleop_config.json")
        self._load_cfg()
        self.state = "idle"                  # idle | active | fault
        self.error = ""
        self.token: str | None = None
        self.dev = None                      # SpaceMouseDevice
        self._dev_lock = threading.Lock()
        self._latest = None                  # 最近一次读到的原始 state
        self._buttons = ButtonManager()
        self._stop_evt = threading.Event()
        self._threads: list[threading.Thread] = []
        self._was_moving = False
        self._last_sent = None               # 最近一次下发的 target（诊断用）
        self._lead = None                    # 目标位姿（绝对，6 维）：Teach 模式即流目标，
                                             # moveToPoint 模式即虚拟引导点
        self._cmds_sent = 0
        self._mode = "both"
        self._teach = False                  # 当前会话是否走 Teach 流通道
        self._teach_origin = None            # Teach 会话起点位姿（活动范围以此为基准）
        self._cmd = None                     # Teach 模式下真正下发的目标位姿：只随推杆增量变，松手时不变
        self._home = None                    # 回位任务（dict）；None 表示没在回位
        self._home_result = {"ok": None, "error": ""}   # 最近一次回位的结果
        self._temp_takeover = False          # True 表示这次接管是「回到初始位姿」临时起的，回完就退出
        # 鼠标读数保护与诊断
        self._last_report_t = None           # SpaceMouseState.t：只有真正读到新报告时才变
        self._last_report_ts = 0.0           # 最近一次读到新报告的时刻（monotonic）
        self._hid_reports = 0                # 累计读到的 HID 报告数
        self._hid_drain_max = 0              # 单次轮询读到的最多报告数（>1 说明缓冲区有积压）
        self._stale = False                  # 当前是否处于「读数过期」
        self._stale_events = 0
        self._rest = dict.fromkeys(STICK_KEYS, 0.0)   # 鼠标零位偏置（回中时自动学习）
        self._still_ticks = 0                # 松手后臂连续静止了多少拍
        self._glue_lead = False              # True：推杆时引导点每拍先贴到实际位姿上（回位被推杆取消后的滑行段，
        self._glue_still = 0                 #  见 _tick_home 取消那一支的注释）；臂停稳几拍后自动关掉
        self._prev_pose = None
        self._speed_mm = 0.0                 # 实际位姿速度（mm/s，指数平滑）
        self._trace = collections.deque(maxlen=300)   # 最近 30s 逐拍记录（10Hz），事后排查用

    # ------------------------------------------------------------ config
    def _load_cfg(self) -> None:
        try:
            if self.cfg_path.exists():
                d = json.loads(self.cfg_path.read_text())
                for k in ("arm", "gain_mm", "gain_deg", "swap_xy"):
                    if k in d:
                        setattr(self.cfg, k, d[k])
                for k, (lo, hi) in GAIN_LIMITS.items():   # 配置里的增益夹到允许范围
                    v = getattr(self.cfg, k)
                    ok = isinstance(v, (int, float)) and float(v) > 0
                    setattr(self.cfg, k, min(hi, max(lo, float(v))) if ok else getattr(TeleopConfig(), k))
                if d.get("channel") in CHANNELS:
                    self.cfg.channel = d["channel"]
                if isinstance(d.get("invert"), dict):
                    self.cfg.invert.update({k: int(v) for k, v in d["invert"].items()})
        except (json.JSONDecodeError, OSError):
            pass

    def _save_cfg(self) -> None:
        try:
            self.cfg_path.parent.mkdir(parents=True, exist_ok=True)
            self.cfg_path.write_text(json.dumps(self.cfg.to_dict(), indent=2))
        except OSError:
            pass

    # ------------------------------------------------------------ lifecycle
    def start(self, body: dict | None = None) -> dict:
        if self.state == "active":
            return {"active": True, "note": "已在遥操作中"}
        if body:
            if body.get("arm") in ("left", "right"):
                self.cfg.arm = body["arm"]
            if body.get("channel") in CHANNELS:
                self.cfg.channel = body["channel"]
            for k, (lo, hi) in GAIN_LIMITS.items():
                value = body.get(k)
                if isinstance(value, (int, float)) and float(value) > 0:
                    setattr(self.cfg, k, min(hi, max(lo, float(value))))
            if isinstance(body.get("swap_xy"), bool):
                self.cfg.swap_xy = body["swap_xy"]
            if isinstance(body.get("invert"), dict):
                self.cfg.invert.update({k: int(v) for k, v in body["invert"].items()})
            self._save_cfg()
        # 1) 上 bridge 锁（别的运动源从此被拒）
        r = http_json(self.bridge, "POST", "/api/lock",
                      {"holder": "3D 鼠标遥操作（teleop_bridge）"}, timeout=5)
        self.token = r["token"]
        # 2) 打开 SpaceMouse（独占；失败要放锁）
        try:
            self._open_device()
        except Exception as exc:  # noqa: BLE001
            self._unlock()
            self.state = "fault"
            self.error = f"SpaceMouse 打不开：{exc}"
            raise RuntimeError(self.error) from exc
        # 3) 起流会话（teach）或初始化引导点（moveToPoint）。两者失败都要放锁、放设备
        self._lead, self._teach_origin, self._cmd, self._teach = None, None, None, False
        self._still_ticks, self._prev_pose, self._speed_mm, self._stale = 0, None, 0.0, False
        self._home, self._home_result = None, {"ok": None, "error": ""}
        self._temp_takeover = False
        try:
            if self.cfg.channel == "teach":
                self._teach_start()
        except Exception as exc:  # noqa: BLE001
            self._close_device()
            self._unlock()
            self.state = "fault"
            self.error = f"Teach 流会话起不来：{exc}"
            raise RuntimeError(self.error) from exc
        self._stop_evt.clear()
        self._threads = [
            threading.Thread(target=self._reader_loop, daemon=True),
            threading.Thread(target=self._control_loop, daemon=True),
            threading.Thread(target=self._heartbeat_loop, daemon=True),
        ]
        for t in self._threads:
            t.start()
        self.state = "active"
        self.error = ""
        if self._teach:
            note = (f"Teach 流式通道 · 松手后大约再滑 {0.6 * self._leash_mm():.0f}mm/{0.6 * self._leash_deg():.1f}° 停下；"
                    "左键=夹爪张开，右键=夹爪闭合；双键同按=急停并退出")
        else:
            note = "虚拟引导点连续控制 · 松手即停；左键=夹爪张开，右键=夹爪闭合；双键同按=急停并退出"
        return {"active": True, "arm": self.cfg.arm, "token": self.token,
                "gain_mm": self.cfg.gain_mm, "gain_deg": self.cfg.gain_deg,
                "channel": self.cfg.channel, "note": note}

    def _leash_mm(self) -> float:
        """Teach 模式下目标领先实际位姿的距离（mm）：想要多快就领先多少，夹在上下限之间。"""
        return max(LEASH_MM_MIN, min(LEASH_MM_MAX, self.cfg.gain_mm / K_TRACK_MM))

    def _leash_deg(self) -> float:
        """同上，旋转（°）。"""
        return max(LEASH_DEG_MIN, min(LEASH_DEG_MAX, self.cfg.gain_deg / K_TRACK_DEG))

    def _teach_start(self) -> None:
        """让 bridge 起 Teach_Move 流会话（会上使能全部轴组）；目标初值 = 当时的位姿。"""
        body = {"op": "teach_start", "arm": self.cfg.arm, "confirm": True,
                "rotation": True, "teleop_token": self.token}
        try:
            r = http_json(self.bridge, "POST", "/api/cmd", body, timeout=15)
        except urllib.error.HTTPError as exc:
            detail = (exc.read() or b"").decode("utf-8", "replace")[:200]
            raise RuntimeError(f"HTTP {exc.code} {detail}") from exc
        self._lead = [float(v) for v in r["result"]["start_pose"]]
        self._teach_origin = list(self._lead)
        self._cmd = list(self._lead)
        self._teach = True

    def stop(self, fault: str = "") -> dict:
        if self.state != "active" and not fault:
            return {"active": False, "note": "未在遥操作中"}
        self._stop_evt.set()
        for t in self._threads:
            if t is not threading.current_thread():
                # stop() 常常正是被这些线程之一调用的（控制循环出错、双键急停）；
                # 线程不能等自己结束，否则这里抛异常，后面的停会话/放锁都执行不到
                t.join(timeout=2.0)
        # 退出遥操作 = 顺手停运动（保持「松手即停」的直觉到最后一步）
        if self.token:
            try:
                if self._teach:
                    # 技能退出时 HOLD 保持原位；万一停不掉，退回 stopMove
                    try:
                        http_json(self.bridge, "POST", "/api/cmd",
                                  {"op": "teach_stop", "confirm": True}, timeout=5)
                    except Exception:  # noqa: BLE001
                        http_json(self.bridge, "POST", "/api/cmd",
                                  {"op": "stop", "arm": self.cfg.arm, "confirm": True,
                                   "teleop_token": self.token}, timeout=5)
                else:
                    http_json(self.bridge, "POST", "/api/cmd",
                              {"op": "stop", "arm": self.cfg.arm, "confirm": True,
                               "teleop_token": self.token}, timeout=5)
            except Exception:  # noqa: BLE001
                pass
        self._teach = False
        self._home = None
        self._glue_lead = False
        self._temp_takeover = False
        self._close_device()
        self._unlock()
        self.state = "fault" if fault else "idle"
        self.error = fault
        return {"active": False, "fault": fault or None}

    def status(self) -> dict:
        vel = {}
        # 读数过期（HID_STALE_S 内没有新报告）就当松手，和控制循环用的一致：不然最后一条「回零」
        # 报告丢了的话，这里会一直显示「推着」，回位开始前的杆量检查就一直拒绝
        if self._latest is not None and not (0 < self._last_report_ts < time.monotonic() - HID_STALE_S):
            for k in ("x", "y", "z", "yaw", "pitch", "roll"):
                vel[k] = round(apply_deadzone(getattr(self._latest, k, 0.0)), 3)
        return {"state": self.state, "arm": self.cfg.arm, "mode": self._mode,
                "channel": self.cfg.channel if self._teach else None,
                "gain_mm": self.cfg.gain_mm, "gain_deg": self.cfg.gain_deg,
                "invert": self.cfg.invert, "vel": vel,
                "moving": self._was_moving, "cmds_sent": self._cmds_sent,
                "last_target": self._last_sent, "error": self.error,
                "device": self._device_name(),
                "speed_mm_s": round(self._speed_mm, 2), "leash_mm": round(self._leash_mm(), 1),
                "homing": self._home is not None, "home_ok": self._home_result["ok"],
                "home_error": self._home_result["error"],
                "temporary": self._temp_takeover,   # 这次接管是不是「回到初始位姿」临时起的
                # 分段回位重开了几次会话（回位结束后保留的是最近一次的结果）
                "rebases": self._home["rebases"] if self._home else self._home_result.get("rebases"),
                "home_seconds": self._home_result.get("seconds"),
                "home_fixes": self._home_result.get("fixes"),        # 停稳后补了几小步
                "stale": self._stale, "stale_events": self._stale_events,
                "rest_offset": {k: round(v, 3) for k, v in self._rest.items()},
                "hid_reports": self._hid_reports, "hid_drain_max": self._hid_drain_max}

    def update_config(self, body: dict) -> dict:
        for k, (lo, hi) in GAIN_LIMITS.items():
            if isinstance(body.get(k), (int, float)) and lo <= float(body[k]) <= hi:
                setattr(self.cfg, k, float(body[k]))
        if isinstance(body.get("invert"), dict):
            self.cfg.invert.update({k: int(v) for k, v in body["invert"].items()})
        if body.get("channel") in CHANNELS:
            self.cfg.channel = body["channel"]
        self._save_cfg()
        return {"config": self.cfg.to_dict()}

    # ------------------------------------------------------------ device
    def _open_device(self) -> None:
        import pyspacemouse  # 延迟导入：idle 时无 USB 依赖

        with self._dev_lock:
            if self.dev is not None and self.dev.connected:
                return
            self.dev = pyspacemouse.open(device="SpaceMouseCompact", nonblocking=True)

    def _close_device(self) -> None:
        with self._dev_lock:
            if self.dev is not None:
                try:
                    self.dev.close()
                except Exception:  # noqa: BLE001
                    pass
                self.dev = None

    def _device_name(self) -> str | None:
        with self._dev_lock:
            if self.dev is None:
                return None
            try:
                return self.dev.product_name or "SpaceMouse"
            except Exception:  # noqa: BLE001
                return "SpaceMouse"

    # ------------------------------------------------------------ threads
    def _read_latest(self, dev):
        """把缓冲区里的 HID 报告全部读完，返回 (最新状态, 这次读到的报告数)；没有新报告返回 (None, 0)。

        pyspacemouse 的 read() 每次只处理一条报告，然后原样返回缓存状态。只调一次的话，
        鼠标报告比轮询快时旧报告会在系统缓冲区里越积越多：推得越久读数滞后越大，松手后
        程序还在消化积压的旧报告，目标继续前移（2026-11-24 现场「偶发松手后飘移长距离」）。
        状态对象的 t 只有在真正处理了新报告时才变，用它判断有没有新数据。
        """
        s = dev.read()
        if getattr(s, "t", None) is None:      # 驱动版本不给 t：退回「每次都当有新数据」
            return s, 1
        if s.t == self._last_report_t:
            return None, 0
        reports = 0
        while reports < 200:                   # 上限只是防止设备刷屏时卡住循环
            self._last_report_t = s.t
            reports += 1
            s = dev.read()
            if s.t == self._last_report_t:
                break
        return s, reports

    def _reader_loop(self) -> None:
        """尽量高频地轮询 HID（每次把积压读完）：存最新杆量 + 按钮状态机（急停/模式切换）。"""
        while not self._stop_evt.is_set():
            with self._dev_lock:
                dev = self.dev
                if dev is None:
                    break
                try:
                    s, reports = self._read_latest(dev)
                except Exception as exc:  # noqa: BLE001
                    self.stop(fault=f"SpaceMouse 读取异常：{exc}")
                    return
            if s is None:
                time.sleep(0.005)
                continue
            self._latest = s
            self._last_report_ts = time.monotonic()
            self._hid_reports += reports
            self._hid_drain_max = max(self._hid_drain_max, reports)
            event = self._buttons.update(list(s.buttons or []))
            if event == "estop":
                try:
                    http_json(self.bridge, "POST", "/api/cmd",
                              {"op": "estop", "arm": self.cfg.arm, "confirm": True,
                               "teleop_token": self.token}, timeout=5)
                except Exception:  # noqa: BLE001
                    pass
                self.stop(fault="双键急停：已向全部轴组 stopMove 并退出遥操作")
                return
            if event in ("grip_open", "grip_close"):
                try:
                    http_json(self.bridge, "POST", "/api/cmd",
                              {"op": "gripper", "channel": 2, "confirm": True,
                               "action": "open" if event == "grip_open" else "close",
                               "teleop_token": self.token}, timeout=5)
                except Exception as exc:  # noqa: BLE001
                    self.error = f"夹爪下发失败：{exc}"
            time.sleep(0.004)

    def _control_loop(self) -> None:
        """100ms 周期：杆速 × 增益 × 周期 = 增量，积分成目标后经 bridge 下发。"""
        period = SEND_PERIOD_S
        while not self._stop_evt.is_set():
            t0 = time.time()
            try:
                self._control_tick(period)
            except Exception as exc:  # noqa: BLE001
                self.stop(fault=f"控制循环异常：{exc}")
                return
            remain = period - (time.time() - t0)
            if remain > 0:
                self._stop_evt.wait(remain)

    def _stick_delta(self, s, period: float) -> dict:
        """杆量（已死区、已扣除零位偏置）→ 本周期期望增量（mm / °）。"""
        dmm = self.cfg.gain_mm * period      # 满杆单周期平移
        ddeg = self.cfg.gain_deg * period    # 满杆单周期旋转
        inv = self.cfg.invert
        # 读数过期保护：鼠标停止发报告却停在一个非零读数上（比如最后那条「回零」报告丢了），
        # 缓存的状态就一直是推着的，目标会一直前移。超过 HID_STALE_S 没有新报告就当松手。
        stale = s is _NEUTRAL or 0 < self._last_report_ts < time.monotonic() - HID_STALE_S
        if stale != self._stale:
            self._stale = stale
            self._stale_events += int(stale)
        vals = {k: (0.0 if stale else float(getattr(s, k, 0.0))) for k in STICK_KEYS}
        rest = self._rest
        if not stale and all(abs(vals[k] - rest[k]) < REST_BAND for k in STICK_KEYS):
            # 回中：慢慢记住当前的零位偏置。鼠标回中不一定精确为 0，不扣掉的话增益高时会长距离慢漂
            for k in STICK_KEYS:
                rest[k] = max(-REST_OFFSET_MAX, min(REST_OFFSET_MAX, rest[k] + 0.05 * (vals[k] - rest[k])))
        # 杆量（已死区）→ 期望增量。yaw→rz、pitch→ry、roll→rx（HRCS Apos 序）
        raw = {"x": apply_deadzone(vals["x"] - rest["x"]), "y": apply_deadzone(vals["y"] - rest["y"]),
               "z": apply_deadzone(vals["z"] - rest["z"]), "rz": apply_deadzone(vals["yaw"] - rest["yaw"]),
               "ry": apply_deadzone(vals["pitch"] - rest["pitch"]),
               "rx": apply_deadzone(vals["roll"] - rest["roll"])}
        # 鼠标 x/y 轴对调（安装朝向）：推杆右→机器人 y，推杆前后→机器人 x
        if self.cfg.swap_xy:
            raw["x"], raw["y"] = raw["y"], raw["x"]
        return {"x": raw["x"] * dmm * inv["x"], "y": raw["y"] * dmm * inv["y"],
                "z": raw["z"] * dmm * inv["z"],
                "rz": raw["rz"] * ddeg * inv["rz"],
                "ry": raw["ry"] * ddeg * inv["ry"],
                "rx": raw["rx"] * ddeg * inv["rx"]}

    def _control_tick(self, period: float) -> None:
        s = self._latest
        if s is None:
            # 静止的 3D 鼠标不发报告（2026-11-25 真机：静止时 stale=True）。服务刚起来、鼠标还没发过报告时
            # _latest 是空的。Teach 会话里这一拍照样要走：不然「回到初始位姿」这种没人碰鼠标的回位
            # 会干等到超时，保活心跳也发不出去。没有读数一律当松手。别的通道保持原样（没读数不动）。
            if not self._teach:
                return
            s = _NEUTRAL
        delta = self._stick_delta(s, period)
        # 当前位姿（bridge 同源读数）
        st = http_json(self.bridge, "GET", "/api/state", timeout=5)
        pose = ((st.get("arms") or {}).get(self.cfg.arm) or {}).get("pose") or []
        if len(pose) < 6:
            raise RuntimeError(f"桥状态里 {self.cfg.arm} 臂位姿不可读")
        pose = [float(v) for v in pose[:6]]
        if self._teach:
            self._tick_teach(delta, pose, period)
            return
        moving = max(abs(v) for v in delta.values()) >= 0.005
        if self._lead is None:
            self._lead = list(pose)
        if moving:
            # 虚拟引导点按杆速前移（积分，不受当前位姿拉回）
            self._lead = [self._lead[i] + delta[k] for i, k in enumerate(POSE_KEYS)]
            # leash：平移/旋转分开限（2026-11-23 用户实测旋转动作偏大）。
            # 平移 lead 超前 ≤12mm（实际平移速度的瓶颈在这里——增益只决定 lead
            # 多快顶到上限，机器人真正跑多快由超前量+moveToPoint 速度决定）；
            # 旋转 lead 超前 ≤1.5°，独立钳制不动。
            diff = [self._lead[i] - pose[i] for i in range(6)]
            dist = sum(d * d for d in diff[:3]) ** 0.5
            for i in range(3):
                if dist > LEASH_MM:
                    self._lead[i] = pose[i] + diff[i] * (LEASH_MM / dist)
            for i in range(3, 6):
                if abs(diff[i]) > LEASH_DEG:
                    self._lead[i] = pose[i] + (LEASH_DEG if diff[i] > 0 else -LEASH_DEG)
            target = self._lead
        else:
            # 杆回死区：引导点收敛到实际位姿（moveToPoint 目标=当前位置 → 停）
            self._lead = list(pose)
            target = pose
            if self._was_moving:
                http_json(self.bridge, "POST", "/api/cmd",
                          {"op": "stop", "arm": self.cfg.arm, "confirm": True,
                           "teleop_token": self.token}, timeout=5)
                self._was_moving = False
                return
        http_json(self.bridge, "POST", "/api/cmd",
                  {"op": "cartesian", "arm": self.cfg.arm, "confirm": True,
                   "teleop_token": self.token,
                   "target": {"x": round(target[0], 4), "y": round(target[1], 4),
                              "z": round(target[2], 4), "rz": round(target[3], 4),
                              "ry": round(target[4], 4), "rx": round(target[5], 4)}},
                  timeout=5)
        self._was_moving = moving
        self._cmds_sent += 1
        self._last_sent = [round(v, 3) for v in target]

    def _tick_teach(self, delta: dict, pose: list, period: float) -> None:
        """Teach 流式。两个量分开管：

        cmd   真正发给控制器的目标位姿。只随推杆的增量变化；松手后一个数都不改。
        lead  内部的虚拟引导点，用来算「这一拍该走多少」：按杆速前移，但相对实际位姿的
              领先量有上限（臂速就由这个领先量决定，见 _leash_mm）；松手停稳后悄悄
              重置到实际位姿，不碰 cmd。

        为什么 cmd 松手后不能动：2026-11-24 现场逐拍记录显示，这条通道上控制器执行的是
        目标的**增量**——臂静止时把目标改成当前位姿（目标被下调几毫米），臂会跟着往下走
        同样的距离。之前「停稳后把目标对齐回位姿」的逻辑因此每秒让臂往下掉约 4mm。
        每拍都发一次 cmd（内容不变也发），兼作 bridge 的保活心跳。
        """
        if self._home is not None:
            return self._tick_home(delta, pose, period)
        moving = max(abs(v) for v in delta.values()) >= 0.005
        lead = list(self._lead) if self._lead is not None else list(pose)
        cmd = list(self._cmd) if self._cmd is not None else list(pose)
        if moving:
            self._still_ticks = 0
            if self._glue_lead:
                # 回位被推杆取消后的滑行段：臂在自己走剩下的领先量，引导点先贴到臂现在的位置上
                self._glue_still = self._glue_still + 1 if self._pose_still(pose) else 0
                if self._glue_still >= 5:
                    self._glue_lead = False
                else:
                    lead = list(pose)
            # 虚拟引导点按杆速前移；领先量平移/旋转分开限（旋转按圆周差算，本机 rx 贴着 ±180°）
            want = [lead[i] + delta[k] for i, k in enumerate(POSE_KEYS)]
            diff = [want[i] - pose[i] for i in range(3)] + \
                   [wrap180(want[i] - pose[i]) for i in range(3, 6)]
            dist = sum(d * d for d in diff[:3]) ** 0.5
            leash_mm = self._leash_mm()
            if dist > leash_mm:
                for i in range(3):
                    diff[i] *= leash_mm / dist
            leash_deg = self._leash_deg()
            for i in range(3, 6):
                diff[i] = max(-leash_deg, min(leash_deg, diff[i]))
            want = [pose[i] + diff[i] for i in range(6)]
            # 这一拍真正下发的增量 = 限幅后的引导点 − 上一拍的引导点
            step = [want[i] - lead[i] for i in range(3)] + \
                   [wrap180(want[i] - lead[i]) for i in range(3, 6)]
            new = [cmd[i] + step[i] for i in range(3)] + \
                  [wrap180(cmd[i] + step[i]) for i in range(3, 6)]
            # 活动范围：相对会话起点 ±TEACH_RANGE_*（bridge 的硬限之内）
            origin = self._teach_origin
            for i in range(3):
                new[i] = max(origin[i] - TEACH_RANGE_MM, min(origin[i] + TEACH_RANGE_MM, new[i]))
            for i in range(3, 6):
                d = wrap180(new[i] - origin[i])
                d = max(-TEACH_RANGE_DEG, min(TEACH_RANGE_DEG, d))
                new[i] = wrap180(origin[i] + d)
            # 被范围挡掉的部分不留在引导点里，否则松手再推时会攒出一次突跳
            lead = [lead[i] + (new[i] - cmd[i]) for i in range(3)] + \
                   [wrap180(lead[i] + wrap180(new[i] - cmd[i])) for i in range(3, 6)]
            cmd = new
        else:
            # 松手：cmd 原样保持，机械臂把剩下的领先量走掉一段后停下。
            # 臂停稳（连续 3 拍位姿不动）后只把内部引导点重置到实际位姿。
            if self._prev_pose is not None and \
                    max(abs(pose[i] - self._prev_pose[i]) for i in range(3)) < 0.05 and \
                    max(abs(wrap180(pose[i] - self._prev_pose[i])) for i in range(3, 6)) < 0.01:
                self._still_ticks += 1
            else:
                self._still_ticks = 0
            if self._still_ticks >= 3:
                lead = list(pose)
                self._glue_lead = False      # 臂已经停稳：滑行段结束
        self._finish_tick(lead, cmd, pose, period, moving)

    def _finish_tick(self, lead, cmd, pose, period, moving):
        """一拍的收尾：速度估计、逐拍记录、下发 cmd（内容不变也发，兼作 bridge 的保活心跳）。"""
        if self._prev_pose is not None and period > 0:
            step = sum((pose[i] - self._prev_pose[i]) ** 2 for i in range(3)) ** 0.5
            self._speed_mm = 0.6 * self._speed_mm + 0.4 * step / period
        self._prev_pose = list(pose)
        self._trace.append({
            "t": round(time.time(), 3), "raw": [round(getattr(self._latest, k, 0.0), 3) for k in STICK_KEYS],
            "tgt": [round(v, 3) for v in cmd], "pose": [round(v, 3) for v in pose],
            "moving": moving, "homing": self._home is not None,
            "stale": self._stale, "reports": self._hid_reports,
            "lag": round(sum((cmd[i] - pose[i]) ** 2 for i in range(3)) ** 0.5, 2)})
        self._lead, self._cmd = lead, cmd
        http_json(self.bridge, "POST", "/api/cmd",
                  {"op": "teach_target", "arm": self.cfg.arm, "confirm": True,
                   "teleop_token": self.token,
                   "target": [round(cmd[0], 4), round(cmd[1], 4), round(cmd[2], 4),
                              round(wrap180(cmd[3]), 4), round(wrap180(cmd[4]), 4),
                              round(wrap180(cmd[5]), 4)]},
                  timeout=5)
        self._was_moving = moving
        self._cmds_sent += 1
        self._last_sent = [round(v, 3) for v in cmd]

    def _pose_still(self, pose) -> bool:
        """这一拍臂有没有动（平移 <0.05mm 且姿态 <0.01° 就算没动）。"""
        return self._prev_pose is not None and \
            max(abs(pose[i] - self._prev_pose[i]) for i in range(3)) < 0.05 and \
            max(abs(wrap180(pose[i] - self._prev_pose[i])) for i in range(3, 6)) < 0.01

    # ------------------------------------------------------------ 回位
    def _current_pose(self) -> list:
        """臂当前位姿。先看控制循环最近一拍读到的；没接管时控制循环不走（刚起来、或刚停过接管，
        _prev_pose 是空的），就现读一次状态桥。"""
        p = self._prev_pose
        if p is None:
            st = http_json(self.bridge, "GET", "/api/state", timeout=5)
            p = ((st.get("arms") or {}).get(self.cfg.arm) or {}).get("pose") or []
            if len(p) < 6:
                raise RuntimeError(f"状态桥里 {self.cfg.arm} 臂位姿不可读")
        return [float(v) for v in p[:6]]

    def _home_target(self, body: dict) -> tuple[str, list]:
        """回位请求的校验，返回 (臂, 6 维目标)。接管里的 goto 和临时会话的 auto_home 共用。"""
        arm = body.get("arm") or self.cfg.arm
        if arm != self.cfg.arm:
            raise RuntimeError(f"接管的是 {self.cfg.arm} 臂，回位目标却是 {arm} 臂")
        raw = body.get("target")
        if not isinstance(raw, (list, tuple)) or len(raw) < 6:
            raise ValueError("回位需要 6 维目标位姿 [x, y, z, rz, ry, rx]")
        goal = [float(v) for v in raw[:6]]
        if any(v != v or v in (float("inf"), float("-inf")) for v in goal):
            raise ValueError("回位目标位姿里有无效数值")
        cur = self._current_pose()
        for i in range(3):
            if abs(goal[i] - cur[i]) > HOME_MAX_MM:
                raise ValueError(f"目标离当前位姿太远（{'xyz'[i]} 差 {goal[i] - cur[i]:.0f} mm，"
                                 f"上限 {HOME_MAX_MM:g}）")
        for i in range(3, 6):
            if abs(wrap180(goal[i] - cur[i])) > HOME_MAX_DEG:
                raise ValueError(f"目标离当前位姿太远（姿态 {('rz', 'ry', 'rx')[i - 3]} 差 "
                                 f"{wrap180(goal[i] - cur[i]):.0f}°，上限 {HOME_MAX_DEG:g}）")
        return arm, goal

    def _home_budget(self, goal) -> float:
        """回位最多给多少秒：按路程、转角和要分几段估。

        速度按偏慢的算（平移 15mm/s、旋转 2°/s），每段再留 8s 给停稳和重开会话：超时的后果是回位失败，宁可多等。
        （原来按 25mm/s、4°/s、每段 5s 估：2026-11-26 真机上领先 2.5° 时旋转只有约 3°/s，230mm + 169° 的回位
          预算 98s、实际要 95s 左右，离超时只差一点；离线里旋转更慢一点的假臂就超时了。）"""
        cur = self._current_pose()
        d = max(abs(goal[i] - cur[i]) for i in range(3))
        r = max(abs(wrap180(goal[i] - cur[i])) for i in range(3, 6))
        seg = max(-(-d // (TEACH_RANGE_MM - HOME_SEG_MARGIN_MM)),
                  -(-r // (TEACH_RANGE_DEG - HOME_SEG_MARGIN_DEG)), 1.0)
        path = sum((goal[i] - cur[i]) ** 2 for i in range(3)) ** 0.5
        return min(180.0, 15.0 + path / 15.0 + r / 2.0 + 8.0 * seg)

    def _beyond_session_range(self, p) -> bool:
        """这个位姿是否已经贴到本次 Teach 会话的活动范围边缘（bridge 的硬限是 ±300mm / ±30°）。"""
        origin = self._teach_origin
        if origin is None:
            return False
        return (any(abs(p[i] - origin[i]) > TEACH_RANGE_MM - HOME_SEG_MARGIN_MM for i in range(3)) or
                any(abs(wrap180(p[i] - origin[i])) > TEACH_RANGE_DEG - HOME_SEG_MARGIN_DEG for i in range(3, 6)))

    def _rebase(self) -> None:
        """分段回位：目标超出了本次 Teach 会话的活动范围。关掉会话、在当前位置重开一个。
        运动锁和 3D 鼠标接管都不放；新会话的起点就是臂此刻的位置。"""
        http_json(self.bridge, "POST", "/api/cmd", {"op": "teach_stop", "confirm": True}, timeout=5)
        self._teach = False
        self._teach_start()

    def goto(self, body: dict, assume_still: bool = False) -> dict:
        """在当前 Teach 会话里把臂「流」到目标位姿（回位）；接管和运动锁都不放。

        目标可以离得很远（手腕差 180° 也行）：超出一次会话的活动范围就分段走，见 _tick_home。
        ``assume_still``：调用方确信臂已经停着（比如刚起好临时会话、之前没人在开），开头就不用再等停稳。"""
        if self.state != "active" or not self._teach:
            raise RuntimeError("回位需要先接管 3D 鼠标（Teach 流会话）")
        arm, goal = self._home_target(body)
        self._home = {"target": goal, "t0": time.monotonic(), "t0_wall": time.time(), "still": 0, "steady": 0,
                      "started": assume_still, "ramp_done": False, "last_cmd_t": None, "fixes": 0, "fix_t": None,
                      "rebase_pending": False, "rebases": 0, "timeout": self._home_budget(goal), "ticks": []}
        return {"active": True, "homing": True, "arm": arm,
                "note": f"正在回位：目标推进 {HOME_SPEED_MM_S:g}mm/s、{HOME_SPEED_DEG_S:g}°/s，"
                        f"到位容差 {HOME_TOL_MM:g}mm/{HOME_TOL_DEG:g}°；推杆可随时取消"}

    def auto_home(self, body: dict) -> dict:
        """没接管 3D 鼠标时的回位（页面「回到初始位姿」）。

        控制器的 moveToPoint 只有约 1mm/s（速度是控制器里设好的，指令里没有速度参数），
        所以这里临时起一个 Teach 流会话，走和接管里一样的回位，到位或失败后自动退出接管。"""
        if self.state == "active":
            raise RuntimeError("3D 鼠标正在接管中：接管里的就位请走 /api/goto，或先停止接管")
        arm, goal = self._home_target(body)
        self.start({"arm": arm, "channel": "teach"})
        self._temp_takeover = True
        try:
            time.sleep(0.3)
            for _ in range(3):
                s = self.status()
                if s["state"] != "active":
                    raise RuntimeError(f"接管没起来：{s.get('error') or s.get('state')}")
                if any(abs(v) > 0.02 for v in (s.get("vel") or {}).values()):
                    raise RuntimeError("3D 鼠标有杆量（有人推着？），没有开始回位")
                time.sleep(0.2)
            # 临时会话是刚起的，这之前没人在开：臂本来就停着，开头不用再等它停稳
            self.goto({"arm": arm, "target": goal}, assume_still=True)
        except Exception:
            self._temp_takeover = False
            self.stop()
            raise
        return {"active": True, "homing": True, "arm": arm, "temporary": True,
                "note": "正在回位（临时会话，回完自动退出）"}

    def _tick_home(self, delta: dict, pose: list, period: float):
        """回位的一拍。

        2026-11-25 真机逐拍记录：控制器执行目标的增量，但要 0.2–0.3s 才开始动；跟着移动的目标走，
        目标停住后 0.5–0.7s 内停下，可能离目标差 0–1.5mm。停稳之后再来一个小增量，臂会分两段走：
        先回到上一个目标、停约 0.8s、再走到新目标（11:36 那次：28.97 → 30.00 → 停 → 31.02）。
        所以回位分几步：
          ① 目标匀速朝 goal 推进。推进量只按「目标离 goal 还差多少」算，永远不超过 goal；
             先平移、后旋转——平移还没走完时手腕先不转（贴近台面时原地转手腕容易扫到东西）；
          ② 目标贴到本次会话活动范围的边：等臂停稳，关掉会话、在当前位置重开一个，接着推（分段）；
          ③ 推进完等臂停稳（连续 1.5s 位姿不动，且距上次改目标 ≥ 1s——不然会把反应延迟里
             的「还没动」、以及两段之间的那下停顿当成停稳），还差一点就从静止补一小步；
             补了一步之后 HOME_FIX_WAIT_S 内不再补、也不判到位——控制器晚一两秒才执行补步时，
             连着补会来回冲（离线注入 1.3–2s 延迟：16 次全失败，最后离目标 12mm）。
        到位 = 停稳 且 连续 3 拍在容差内。cmd 只按增量改：控制器执行的就是增量。"""
        home = self._home
        goal = home["target"]
        cmd = list(self._cmd) if self._cmd is not None else list(pose)
        now = time.monotonic()

        # 逐拍记录（事后调速度参数用）：[回位开始以来的秒, 实际位姿×6, 目标×6, 连续不动的拍数, 推进完=1, 等着重开会话=1]
        home["ticks"].append([round(now - home["t0"], 2)] + [round(v, 3) for v in pose] +
                             [round(v, 3) for v in cmd[:3]] + [round(wrap180(v), 3) for v in cmd[3:]] +
                             [home["still"], int(home["ramp_done"]), int(home["rebase_pending"])])

        def result(ok, error=""):
            # 回位结束后 _home 就清掉了；重开次数和用时留给状态接口和日志
            self._home = None
            self._home_result = {"ok": ok, "error": error, "rebases": home["rebases"], "fixes": home["fixes"],
                                 "seconds": round(time.monotonic() - home["t0"], 1)}
            self._dump_home_trace(home, ok, error)

        def finish(ok, error=""):
            result(ok, error)
            if self._temp_takeover:
                # 「回到初始位姿」用的临时会话：回完或失败就退出，不给用户留一个开着的接管
                self._temp_takeover = False
                self.stop(fault="" if ok else error)
                return None
            self._lead = list(pose)
            return self._finish_tick(list(pose), cmd, pose, period, False)

        def give_up(error: str):
            """回位没法继续（比如分段时会话重开失败）：收掉接管。"""
            result(False, error)
            self._temp_takeover = False
            self.stop(fault=error)
            return None

        if max(abs(v) for v in delta.values()) >= 0.005:
            # 用户推杆：取消回位。cmd 不动（改它就是再发一个增量），臂会把手上这段领先量走完
            result(False, "用户推杆，回位已取消")
            if self._temp_takeover:
                self._temp_takeover = False
                self.stop(fault="3D 鼠标被推动，回位已取消")
                return None
            self._lead = list(pose)
            # 臂还要把回位剩下的领先量走完（最多 HOME_LEAD_MM / HOME_LEAD_DEG，约 1s）。引导点要是停在这一刻的
            # 位置上，臂一走开它就落在后面；_tick_teach 的限幅会把这段落差当成「目标落后了、要往前追」——
            # 结果是杆按多久、目标就朝原来回位的方向走多久，杆量自己还被打折（2026-11-26 离线复现：推 1.8s
            # 多走 34mm）。所以滑行期间让引导点每拍贴着臂，臂停稳后再按原来的规矩走。
            self._glue_lead, self._glue_still = True, 0
            return self._tick_teach(delta, pose, period)
        home["still"] = home["still"] + 1 if self._pose_still(pose) else 0
        # 补过步之后控制器两段之间会停一下，要连续 1.5s 不动才算停稳；没补过步时 0.8s 就够
        need = HOME_STILL_TICKS if home["fix_t"] is not None else HOME_STILL_FIRST_TICKS
        rested = (home["still"] >= need and
                  (home["last_cmd_t"] is None or now - home["last_cmd_t"] >= HOME_REST_S))
        to_goal = [goal[i] - pose[i] for i in range(3)] + \
                  [wrap180(goal[i] - pose[i]) for i in range(3, 6)]
        dist = sum(v * v for v in to_goal[:3]) ** 0.5
        rot = max(abs(v) for v in to_goal[3:])
        # 刚补过一小步：控制器可能晚一两秒才执行（执行时还分两段、中间停一下），先别下结论
        fixing = home["fix_t"] is not None and now - home["fix_t"] < HOME_FIX_WAIT_S
        if rested and not fixing and dist <= HOME_TOL_MM and rot <= HOME_TOL_DEG:
            home["steady"] += 1
            if home["steady"] >= 3:
                return finish(True)
            return self._finish_tick(list(pose), cmd, pose, period, False)
        home["steady"] = 0
        elapsed = now - home["t0"]
        if elapsed > home["timeout"]:
            return finish(False, f"回位超时（{home['timeout']:.0f}s），残差 {dist:.1f} mm / {rot:.1f}°")
        if home["rebase_pending"]:
            # 目标已顶到会话活动范围的边：等臂停稳（1s 不动、目标停下满 1s）再重开会话
            settled = home["still"] >= HOME_REBASE_TICKS and now - (home["last_cmd_t"] or 0) >= HOME_REST_S
            if settled:
                home["rebases"] += 1
                if home["rebases"] > HOME_REBASE_MAX:
                    return finish(False, f"分段重开了 {HOME_REBASE_MAX} 次会话还没到，残差 {dist:.1f} mm / {rot:.1f}°")
                try:
                    self._rebase()
                except Exception as exc:  # noqa: BLE001
                    return give_up(f"分段回位时 Teach 会话重开失败：{exc}")
                cmd = list(self._cmd)              # 新会话的起点 = 臂此刻的位置
                home["rebase_pending"], home["fixes"], home["still"] = False, 0, 0
            return self._finish_tick(list(pose), cmd, pose, period, False)
        if not home["started"]:
            # 刚点回位：臂可能还在松手后的滑行里。先等它停稳（最多 HOME_SETTLE_S）
            if home["still"] < HOME_STILL_FIRST_TICKS and elapsed < HOME_SETTLE_S:
                return self._finish_tick(list(pose), cmd, pose, period, False)
            home["started"] = True
        step = [0.0] * 6
        if not home["ramp_done"]:
            rem = [goal[i] - cmd[i] for i in range(3)] + [wrap180(goal[i] - cmd[i]) for i in range(3, 6)]
            if all(abs(v) < 1e-3 for v in rem):
                home["ramp_done"] = True
            else:
                ahead = [cmd[i] - pose[i] for i in range(3)] + \
                        [wrap180(cmd[i] - pose[i]) for i in range(3, 6)]
                for i in range(6):
                    limit = (HOME_SPEED_MM_S if i < 3 else HOME_SPEED_DEG_S) * period
                    step[i] = max(-limit, min(limit, rem[i]))
                if any(abs(rem[i]) > 1.0 for i in range(3)):
                    step[3] = step[4] = step[5] = 0.0
                # 领先量上限看合量（平移三维、旋转三维各算各的）：臂速跟合领先量走。按轴各给 20mm 的话，
                # 斜着走时合起来能到 35mm，比直线走快出一倍，没法预估
                step[0:3] = self._fit_lead(ahead[0:3], step[0:3], HOME_LEAD_MM)
                step[3:6] = self._fit_lead(ahead[3:6], step[3:6], HOME_LEAD_DEG)
                want = [cmd[i] + step[i] for i in range(3)] + \
                       [wrap180(cmd[i] + step[i]) for i in range(3, 6)]
                if self._beyond_session_range(want):
                    # 再推就出会话范围：这一拍不推，等臂停稳后重开会话
                    home["rebase_pending"] = True
                    step = [0.0] * 6
        elif rested and not fixing:
            # 推进完了、臂也停稳了，但还差一点：从静止补一小步（按实际位姿算）
            step = [max(-HOME_FIX_MM, min(HOME_FIX_MM, to_goal[i])) for i in range(3)] + \
                   [max(-HOME_FIX_DEG, min(HOME_FIX_DEG, to_goal[i])) for i in range(3, 6)]
            home["fixes"] += 1
            home["fix_t"] = now
            if home["fixes"] > HOME_FIX_MAX:
                return finish(False, f"补了 {HOME_FIX_MAX} 步还没到位，残差 {dist:.1f} mm / {rot:.1f}°")
        if any(abs(v) > 1e-6 for v in step):
            new = [cmd[i] + step[i] for i in range(3)] + [wrap180(cmd[i] + step[i]) for i in range(3, 6)]
            # 活动范围：相对会话起点 ±TEACH_RANGE_*（bridge 的硬限之内）
            origin = self._teach_origin
            for i in range(3):
                new[i] = max(origin[i] - TEACH_RANGE_MM, min(origin[i] + TEACH_RANGE_MM, new[i]))
            for i in range(3, 6):
                d = max(-TEACH_RANGE_DEG, min(TEACH_RANGE_DEG, wrap180(new[i] - origin[i])))
                new[i] = wrap180(origin[i] + d)
            cmd = new
            home["last_cmd_t"] = now
        return self._finish_tick(list(pose), cmd, pose, period, any(abs(v) > 1e-6 for v in step))

    @staticmethod
    def _fit_lead(ahead: list, step: list, cap: float) -> list:
        """把这一拍的推进量 step（3 维）按比例缩小，让「目标领先臂的合量」不超过 cap；本来就不超就原样返回。
        领先量已经超过 cap 时（上一拍的领先量还没被臂走掉）这一拍不推，等臂跟上来。"""
        norm = lambda v: sum(x * x for x in v) ** 0.5  # noqa: E731
        a, b = norm(ahead), norm([ahead[i] + step[i] for i in range(3)])
        if b <= cap or b <= a:
            return list(step)
        t = max(0.0, min(1.0, (cap - a) / (b - a)))
        return [x * t for x in step]

    def _dump_home_trace(self, home: dict, ok: bool, error: str) -> None:
        """把这次回位的逐拍记录追加到 Log/teleop_home.jsonl（一行一次回位）：调回位速度要有真机数据。
        /api/trace 只留最近 30s，长一点的回位事后就看不到了。Log 目录不存在（比如离线测试）就不写；
        写失败也不影响回位。文件超过 20MB 就换新文件。"""
        try:
            log_dir = Path(__file__).resolve().parent.parent / "Log"
            if not log_dir.is_dir():
                return
            path = log_dir / HOME_TRACE_NAME
            if path.exists() and path.stat().st_size > 20_000_000:
                path.replace(path.with_name("teleop_home.1.jsonl"))
            rec = {"t0": home["t0_wall"], "arm": self.cfg.arm, "goal": home["target"], "ok": ok, "error": error,
                   "rebases": home["rebases"], "fixes": home["fixes"], "seconds": self._home_result["seconds"],
                   "params": {k: globals()[k] for k in HOME_TRACE_PARAMS}, "ticks": home["ticks"]}
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, separators=(",", ":")) + "\n")
        except Exception:  # noqa: BLE001
            pass

    def _heartbeat_loop(self) -> None:
        while not self._stop_evt.is_set():
            try:
                http_json(self.bridge, "POST", "/api/lock/heartbeat",
                          {"token": self.token}, timeout=5)
            except urllib.error.HTTPError as exc:
                if exc.code in (403, 404, 409):
                    # 锁被抢/失效——遥操作失去仲裁权，立即停运动退出
                    self.stop(fault="bridge 锁失效（被抢或超时），已退出遥操作")
                    return
            except Exception:  # noqa: BLE001
                pass  # 网络瞬断不退出，bridge TTL 5s > 心跳 2s 有余量
            self._stop_evt.wait(HEARTBEAT_S)

    def _unlock(self) -> None:
        if self.token:
            try:
                http_json(self.bridge, "POST", "/api/unlock", {"token": self.token},
                          timeout=5)
            except Exception:  # noqa: BLE001
                pass
            self.token = None


# ---------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    teleop: Teleop

    def log_message(self, *args):  # noqa: N802 - 安静
        pass

    def _json(self, obj, status: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        route = self.path.split("?")[0]
        try:
            if route == "/api/health":
                return self._json({"pid": __import__("os").getpid(),
                                   "bridge": self.teleop.bridge,
                                   "device": self.teleop._device_name(),
                                   "state": self.teleop.state,
                                   "channel": self.teleop.cfg.channel})
            if route == "/api/status":
                return self._json(self.teleop.status())
            if route == "/api/config":
                return self._json(self.teleop.cfg.to_dict())
            if route == "/api/trace":
                # 最近约 30s 的逐拍记录（原始杆量 / 目标 / 实际位姿），排查手感问题用
                return self._json({"state": self.teleop.state, "trace": list(self.teleop._trace)})
            raise ValueError(f"未知路由 {route}")
        except Exception as exc:  # noqa: BLE001
            self._json({"error": str(exc)[:300]}, 500)

    def do_POST(self):  # noqa: N802
        route = self.path.split("?")[0]
        try:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length) or b"{}") if length else {}
            if route == "/api/start":
                return self._json(self.teleop.start(body))
            if route == "/api/stop":
                return self._json(self.teleop.stop())
            if route == "/api/goto":
                return self._json(self.teleop.goto(body))
            if route == "/api/home":
                # 没接管时的回位：临时起一个 Teach 流会话，回完自动退出
                return self._json(self.teleop.auto_home(body))
            if route == "/api/config":
                return self._json(self.teleop.update_config(body))
            raise ValueError(f"未知路由 {route}")
        except Exception as exc:  # noqa: BLE001
            self._json({"error": str(exc)[:300]}, 500)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8012)
    parser.add_argument("--bridge", default=BRIDGE,
                        help="robot_bridge 基址（回环，写命令的唯一出口）")
    args = parser.parse_args()

    Handler.teleop = Teleop(args.bridge)
    server = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    print(f"teleop_bridge 监听 :{args.port} → bridge {args.bridge}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
