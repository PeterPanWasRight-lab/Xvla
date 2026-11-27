#!/usr/bin/env python3
"""HS 双臂真机状态桥（读 + 受控运动）。

运行位置：**必须跑在能通控制器的机器上**（当前是 ``gm-OMEN / 172.16.102.56``
的有线网口 ``192.168.1.242`` → 控制器 ``192.168.1.10``）。训练服务器 ``ps``
的 TCP 能连上 25000 端口但收不到应答（链路层可达、应用层被拦），所以不能在
``ps`` 上直接采数。

启动（用带 pyorbbecsdk 的解释器）::

    ~/anaconda3/envs/lerobot06/bin/python robot_bridge.py --port 8010

运动**默认开启**（2026-11-20 起），但仍要每次请求带 ``confirm=true``，并且：

- 运动走**独立 socket + 锁串行**，不占用 100 Hz 采样链路
- 每条命令校验控制器返回值，失败即报错，不静默成功
- 笛卡尔单步硬限 5 mm / 2°，关节单步硬限 2（J5 是直线轴 mm）
- 现场有人跑采集时用 ``--no-motion`` 起，所有 ``/api/cmd`` 返回 403

接口：

===================  =====================================================
``GET  /api/health``  进程与连接概况
``GET  /api/state``   最新快照：双臂关节/位姿/力矩、末端组件、相机状态、实测频率
``GET  /api/frame/<cam>?since=<seq>``  最新 JPEG；``since`` 与当前序号相同则返回 204
``GET  /api/cameras`` 重新枚举奥比中光设备
``POST /api/config``  ``{"fast_period_ms":10,"vision_period_ms":100}``
``POST /api/cmd``     ``{"op":..., "arm":..., "confirm":true, ...}``（见上文限幅）
===================  =====================================================
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
# HSrealRobot 与 WebServer 同级；也允许用环境变量指到别处（部署时只拷运行副本）。
sys.path.insert(0, os.environ.get("HSREALROBOT_PATH", str(HERE.parent)))

from HSrealRobot import HsCell, HsCellConfig  # noqa: E402
from HSrealRobot._protocol.hrcs3 import Hrcs3TeachMoveController  # noqa: E402

logger = logging.getLogger("robot_bridge")

POSE_KEYS = ("x", "y", "z", "rz", "ry", "rx")


class TeachController(Hrcs3TeachMoveController):
    """NFS ``Teach_Move`` 会话，指令串按华数《技能序列用户说明书》4.5 节拼。

    上游 ``_protocol/hrcs3.py`` 默认 ``GPNUM = gp + 1``，在 gp=0/1 上碰巧等于轴组
    位掩码，到 gp=2 就发成 3（= 轴组 0+1），与 ``nfsInit`` 占用的轴组对不上，
    技能直接 FAULT。上游还不带 TIMEOUT，控制器默认 30 s 就让技能自行退出。
    """

    def __init__(self, *args, timeout_ms: int, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if self.teach_gpnum not in (1, 2, 4, 8):
            raise ValueError(
                "teach_gpnum 必须是轴组位掩码（gp0→1, gp1→2, gp2→4, gp3→8），"
                f"收到 {self.teach_gpnum}"
            )
        if not isinstance(timeout_ms, int) or isinstance(timeout_ms, bool) or timeout_ms <= 0:
            raise ValueError("timeout_ms 必须为正整数")
        self.timeout_ms = timeout_ms

    def teach_instruction(self) -> str:
        """``Teach_Move`` 技能串。

        末尾的触发字段是**退出**条件（满足即退出技能），必须放最后、前面带英文
        逗号。本控制器 DI[1] 是没接信号的物理输入（实测恒 OFF），所以这个条件
        不会误触发，会话只由 ``teach_stop`` 结束；写法与 v06 / hs_hw 现场脚本一致。
        """
        register = self.lr_register if self.use_lr_register else -1
        return (
            f"Teach_Move REG = {register} GPNUM = {self.teach_gpnum} "
            f"MODE = {self.teach_mode} HOLD = TRUE STATUS = IR[1] "
            f"TIMEOUT = {self.timeout_ms}, DI[1] = ON"
        )

    def _start_teach_move(self) -> None:
        command = f'rob.executor.nfsAddIns("{self.task_name}","{self.teach_instruction()}")'
        # 把真正上线的指令串记进日志：出了问题能直接对着手册核
        logger.info("Teach_Move 指令：%s", command)
        self.expect_realtime_success(command, "启动 Teach_Move 指令", success_values=(1,))
        self._sleep(0.1)


class Sampler:
    """Owns the read-only cell and the arm/EE sampling thread."""

    def __init__(self, config: HsCellConfig) -> None:
        self.cell = HsCell(config)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._snapshot_lock = threading.Lock()

    def start(self) -> None:
        self.cell.connect()
        self._thread = threading.Thread(target=self._run, name="fast-sampler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3.0)
        self.cell.close()

    def _run(self) -> None:
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                self.cell.poll_fast()
            except Exception as exc:  # noqa: BLE001 - the page must survive any fault
                logger.warning("采样异常：%s", exc)
            period = max(0.002, self.cell.fast_period_ms / 1000.0)
            # 粗睡 + 末尾自旋：Linux 的 sleep 粒度会把 4 ms 的余量睡成 5–6 ms，
            # 直接睡就永远到不了 100 Hz（实测停在 ~87 Hz）。
            deadline = started + period
            while not self._stop.is_set():
                remain = deadline - time.monotonic()
                if remain <= 0:
                    break
                if remain > 0.0015:
                    self._stop.wait(remain - 0.001)
                else:
                    time.sleep(0)

    def snapshot(self) -> dict:
        with self._snapshot_lock:
            return self.cell.snapshot()

    def set_periods(self, fast_ms: float | None, vision_ms: float | None) -> dict:
        if fast_ms is not None:
            if not 2.0 <= fast_ms <= 1000.0:
                raise ValueError("fast_period_ms 必须在 2~1000 之间")
            self.cell.fast_period_ms = float(fast_ms)
        if vision_ms is not None:
            if not 20.0 <= vision_ms <= 5000.0:
                raise ValueError("vision_period_ms 必须在 20~5000 之间")
            self.cell.vision_period_ms = float(vision_ms)
        return {
            "fast_period_ms": self.cell.fast_period_ms,
            "vision_period_ms": self.cell.vision_period_ms,
        }


class Motion:
    """运动下发。默认开启，但仍需每次带 ``confirm=true``。

    与采样完全隔离：自己一条 TCP socket，且用锁串行化。原因有两条：

    1. 控制器对同一轴组不接受并发运动指令，也**不接受排队**——上一条没走完
       就发下一条，后一条会被直接丢掉（现场实测）。
    2. 运动命令可能耗时几十毫秒，若复用采样那条 socket，一次卡顿就把 100 Hz
       的采样循环和卡阻检测窗口一起拖垮。

    每条命令都校验控制器返回值。``moveToPoint`` / ``setEn`` / ``stopMove``
    成功返回 0，``gripper.*`` 成功返回 1；不符合就抛错，不再静默成功。
    """

    #: 网页控制的安全上限：单次下发不允许超过这个位移/转角。
    #: 控制器本身不限步长，这是防误操作的软件护栏；应现场要求 2026-11-23
    #: 放宽到 21mm/5°（2026-11-23 现场要求 21：5mm×N 连点不撞界）。速度 ~0.6 mm/s，21mm 要走 30+ 秒。
    MAX_STEP_MM = 21.0
    MAX_STEP_DEG = 5.0
    MAX_STEP_JOINT = 5.0
    # move_to（绝对直线一次到位）的安全上限：防误发目标甩飞，非步长限制
    MAX_MOVE_MM = 500.0
    MAX_MOVE_DEG = 90.0
    #: Teach 流没有「单步」可校验，改为限速：目标点相对上一个目标的移动速率封顶，
    #: 一帧大跳变最多让机械臂以这个速度跟过去（遥操作杆速滑杆上限 100 mm/s、45 °/s；
    #: 2026-11-24 应现场要求从 30 mm/s 放开）。
    MAX_TEACH_SPEED_MM_S = 120.0
    MAX_TEACH_SPEED_DEG_S = 45.0

    def __init__(self, cell: HsCell, allow: bool) -> None:
        self.cell = cell
        self.allow = allow
        self._lock = threading.Lock()
        self._client = None
        self._enabled: dict[str, bool | None] = {arm.name: None for arm in cell.config.arms}
        self._known_groups: list[int] | None = None
        # 遥操作互斥锁：teleop 持 token 独占运动，网页点动被拒；
        # 心跳 5s 超时自动失效（teleop 进程崩了不会把页面锁死）。
        # 急停/stop/使能/状态读永不受锁限制。
        self._lock_guard = threading.Lock()
        self._lock_holder: str | None = None
        self._lock_token: str | None = None
        self._lock_ts: float = 0.0
        self.LOCK_TTL_S = 5.0
        # Teach_Move 流式会话（lerobot v06 同款：setLR 寄存器流，控制器内插值连续跟随，
        # 从根本上消除 moveToPoint 点到点的停顿卡顿）
        self._teach = None                 # Hrcs3TeachMoveController
        self._teach_arm: str | None = None
        self._teach_ts: float = 0.0
        self.TEACH_WATCHDOG_S = 3.0
        # 会话开始后这么久任务还没运行过（getState 没到过 3），就当没起来、收会话。
        # 现场正常会话 0.4s 内就是 3。
        self.TEACH_START_GRACE_S = 1.5
        # UDP 流（lerobot v06 同款）：260Hz 重发 InPos 相对目标
        self._teach_udp = None              # Hrcs3DistUdpClient
        self._teach_stream_thread = None
        self._teach_stream_stop = threading.Event()
        self._teach_target_rel = [0.0] * 6  # 当前相对目标（流线程原子读）
        self._teach_start_pose = None
        self._teach_stream_error = None
        self._teach_monitor_thread = None
        self._teach_channel = None            # Dist channel id（拆链时 clean 用）
        self._teach_target_ts = 0.0           # 上一次目标更新时刻（限速用）
        self._teach_task_state = None         # rob.executor.getState 最近读数（0-9）
        self._teach_last_error = None         # 上一个会话的失败原因（health 可见）

    # -- plumbing --------------------------------------------------------

    def _gate(self, body: dict) -> None:
        if not self.allow:
            raise PermissionError(
                "运动已禁用：状态桥以只读模式启动（--no-motion）。"
            )
        if not body.get("confirm"):
            raise PermissionError("缺少 confirm=true，拒绝下发运动指令。")
        if not self.cell._connected:  # noqa: SLF001 - same package, deliberate
            raise RuntimeError("控制器未连接")

    def _client_ready(self):
        if self._client is None:
            from HSrealRobot._protocol.hrcs3 import Hrcs3CommandClient

            cfg = self.cell.config
            self._client = Hrcs3CommandClient(cfg.ip, cfg.command_port, cfg.socket_timeout)
        if self._client.sock is None:
            self._client.connect()
        return self._client

    def _send(self, command: str, action: str, expect: tuple = (0,)) -> object:
        """串行下发一条运动命令并校验返回值。"""
        with self._lock:
            try:
                client = self._client_ready()
                result = client.command(command)
            except Exception:
                # socket 状态未知，丢弃重连，避免下一条读到上一条的残留应答
                try:
                    self._client.close()  # type: ignore[union-attr]
                except Exception:  # noqa: BLE001
                    pass
                self._client = None
                raise
        if result not in expect:
            raise RuntimeError(
                f"{action}失败：控制器返回 {result!r}（期望 {'/'.join(str(v) for v in expect)}）"
            )
        return result

    def _current_pose(self, arm: str) -> list[float] | None:
        """取快照里**命令坐标系**（TCP）的位姿，与 moveToPoint 同一参考系。"""
        arms = (self.cell._live.get("arms") or {})  # noqa: SLF001
        entry = arms.get(arm) or {}
        pose = entry.get("pose")
        if not pose or len(pose) < 6:
            return None
        return [float(v) for v in pose[:6]]

    def _ensure_enabled(self, arm: str) -> None:
        """使能状态跟踪：首次未知时按 sysState 推断，之后按命令结果更新。"""
        state = self._enabled.get(arm)
        if state is None:
            sys_state = (self.cell._live or {}).get("sys_state")  # noqa: SLF001
            # sysState=0 表示系统正常且轴组已使能；非 0 时不下结论
            if sys_state == 0:
                self._enabled[arm] = True
            else:
                raise RuntimeError(
                    f"{arm} 臂使能状态未知（sysState={sys_state}），请先点「上使能」"
                )
            return
        if not state:
            raise RuntimeError(f"{arm} 臂当前未使能，请先点「上使能」")

    # -- operations ------------------------------------------------------

    def _groups(self) -> list[int]:
        """控制器上真实存在的轴组：getEn(n) 返回 1/0 表示存在，-1 表示空组。

        控制器可配成「全部轴组使能才允许运动」（2026-11-23 现场设置就是这种），
        所以使能/急停必须覆盖所有组，不能只顺 config.arms 里的两条臂。
        """
        if self._known_groups is not None:
            return self._known_groups
        found = []
        try:
            client = self._client_ready()
            # 轴组编号从 0 开始（gp0~gp3 实测存在；gp4 起 getEn 返回 -1）
            for n in range(0, 9):
                try:
                    if int(client.command(f"rob.mot.getEn({n})")) >= 0:
                        found.append(n)
                except Exception:  # noqa: BLE001 - 不存在的组会报错/返回异常
                    continue
        except Exception as exc:  # noqa: BLE001
            logger.warning("轴组探测失败，退回 config.arms：%s", exc)
            found = [a.gp for a in self.cell.config.arms]
        self._known_groups = found
        return found

    def run(self, body: dict) -> dict:
        self._gate(body)
        op = str(body.get("op") or "")

        # 末端通道是全局编号（不分左右臂），先处理，不要求 arm
        if op == "gripper":
            return self._gripper(body)

        # 全轴组操作不针对单臂，也不要求 arm
        if op == "enable_all":
            results = {}
            for gp in self._groups():
                try:
                    self._send(f"rob.mot.setEn({gp},1)", f"gp{gp} 上使能")
                    results[gp] = "ok"
                except Exception as exc:  # noqa: BLE001
                    results[gp] = f"失败：{str(exc)[:80]}"
            for arm in self.cell.config.arms:
                if str(results.get(arm.gp, "")).startswith("ok"):
                    self._enabled[arm.name] = True
            return {"op": op, "groups": results,
                    "note": "控制器要求全部轴组使能才允许运动；已自动探测并覆盖所有真实存在的组"}

        # 同一时刻只有一个 Teach 会话，stop 不要求 arm（停止类操作不设多余前提）
        if op == "teach_stop":
            return self._teach_close("手动停止")

        arm_name = body.get("arm")
        if not arm_name:
            raise ValueError("缺少 arm（left / right）")
        spec = self.cell.config.arm(arm_name)

        if op == "enable":
            self._send(f"rob.mot.setEn({spec.gp},1)", f"{arm_name} 上使能")
            self._enabled[arm_name] = True
            return {"op": op, "arm": arm_name, "enabled": True}
        if op == "disable":
            self._send(f"rob.mot.setEn({spec.gp},0)", f"{arm_name} 下使能")
            self._enabled[arm_name] = False
            return {
                "op": op,
                "arm": arm_name,
                "enabled": False,
                "note": "下使能会让机械臂重力下垂（实测 Z 掉 15 mm），非必要不要用",
            }
        if op == "stop":
            self._send(f"rob.mot.stopMove({spec.gp})", f"{arm_name} 停止")
            return {"op": op, "arm": arm_name}
        if op == "estop":
            if self._teach is not None:
                self._teach_close("急停")
            stopped = []
            for gp in self._groups():
                try:
                    self._send(f"rob.mot.stopMove({gp})", f"gp{gp} 停止")
                    stopped.append(gp)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("gp%d stopMove 失败：%s", gp, exc)
            return {"op": op, "groups": stopped, "note": "覆盖控制器全部轴组"}

        # Teach 与 moveToPoint 抢的是同一个轴组：3D 鼠标持锁期间不另起流会话。
        # teach_stop 和 stop/estop 一样永不受锁限制。
        if op == "teach_start":
            self._check_motion_lock(body)
            return self._teach_start(spec, arm_name, body)
        if op == "teach_target":
            self._check_motion_lock(body)
            return self._teach_target(spec, arm_name, body)

        if op == "cartesian":
            self._check_teach_idle("cartesian")
            self._check_motion_lock(body)
            return self._cartesian(spec, arm_name, body)
        if op == "move_to":
            self._check_teach_idle("move_to")
            self._check_motion_lock(body)
            return self._move_to(spec, arm_name, body)
        if op == "joint":
            self._check_teach_idle("joint")
            self._check_motion_lock(body)
            return self._joint(spec, arm_name, body)
        raise ValueError(f"未知 op {op!r}")

    # -- Teach_Move 流式遥操作 -------------------------------------------
    def _teach_start(self, spec, arm_name: str, body: dict) -> dict:
        """启动 Teach_Move + UDP InPos 流会话（lerobot v06 同款通道）。

        Teach_Move REG=-1（目标源=UDP），流线程持续重发相对目标。配方见
        :class:`TeachController` 与华数手册：GPNUM 是轴组位掩码，InPos 必须走本臂的
        ``channel<gp>.InPos``。``body["rotation"]=false`` 可先只放行平移，用于分步验证
        （旋转轴序未经实机核对前先这样测）。会话占用轴组（HOLD=TRUE），期间
        moveToPoint 被拒。
        """
        if self._teach is not None:
            raise RuntimeError(f"Teach 会话已在运行（{self._teach_arm} 臂），先 teach_stop")
        from HSrealRobot._protocol.hrcs3_udp import Hrcs3DistUdpClient, pack_inpos

        rotation = body.get("rotation", True)
        if not isinstance(rotation, bool):
            raise ValueError("rotation 只接受 true/false")
        # MODE 只开放这两种：0=位置控制（默认），32=位置+导纳（v06 / hs_hw 现场脚本用的）。
        # 允许请求体覆盖：真机上换模式试不用重新部署。
        mode = body.get("mode", spec.teach_mode)
        if not isinstance(mode, int) or isinstance(mode, bool) or mode not in (0, 32):
            raise ValueError("mode 只支持 0（位置控制）或 32（位置+导纳）")
        # 通道名跟轴组走：channel0 是辅助 3 轴组的输入口，灌错轴组机械臂只会纹丝不动
        if f"channel{spec.gp}.InPos" not in spec.dist_tx_channels:
            raise ValueError(
                f"{arm_name} 臂 gp{spec.gp} 的下发通道应为 channel{spec.gp}.InPos，"
                f"cell_config 配的是 {spec.dist_tx_channels}"
            )
        ctrl = TeachController(
            self.cell.config.ip,
            gp=spec.gp,
            teach_mode=mode,
            teach_gpnum=spec.teach_gpnum if spec.teach_gpnum is not None else 1 << spec.gp,
            timeout_ms=spec.teach_timeout_ms,
            socket_timeout=2.0,
            use_lr_register=False,         # UDP 模式：REG=-1，目标走 Dist UDP InPos
            enable_orientation=rotation,   # 旋转轴（±30° 限位在 relative_pose_for_target 校验）
        )
        udp = None
        # 全轴组使能必须排在 Teach_Move 之前（ctrl.connect 只使能本组）。有轴组没使能时发出去的
        # Teach 任务会停在「就绪」（getState=2）不运行，之后再补使能它也不会开始，只能关掉重开：
        # 2026-11-25 16:13、17:46 现场「接管后臂不动」都是这个顺序造成的。reset() 不清使能
        # （那两次重开的会话都在 reset 之后直接运行），所以先使能再 connect 没问题。
        self._teach_enable_all_groups("前置使能")
        try:
            start_pose = ctrl.connect()    # 清理同名任务→reset→使能→nfsStart→Teach_Move
            self._teach_enable_all_groups("补使能")
            # UDP 数据通道；同步发一帧零目标，确认通道真的通
            udp = Hrcs3DistUdpClient(self.cell.config.ip, server_port=self.cell.config.dist_port,
                                     client_id=spec.dist_client_id, timeout=1.0)
            udp.login()
            udp.create_channel(spec.dist_channel_id, 8, rxs=(),
                               txs=spec.dist_tx_channels, ref_engine="enginerobsys")
            udp.send_inpos(pack_inpos([0.0] * 6), spec.dist_channel_id)
        except Exception:
            # 半截会话（技能已起、通道没通）会把轴组占死——之后 moveToPoint 全被拒
            if udp is not None:
                try:
                    udp.close()
                except Exception:  # noqa: BLE001
                    pass
            try:
                ctrl.close(keep_enabled=True)
            except Exception:  # noqa: BLE001
                pass
            raise
        self._teach = ctrl
        self._teach_udp = udp
        self._teach_channel = spec.dist_channel_id
        self._teach_arm = arm_name
        self._teach_start_pose = [float(v) for v in start_pose]
        self._teach_target_rel = [0.0] * 6
        self._teach_target_ts = time.time()
        self._teach_ts = time.time()
        self._teach_task_state = None
        self._teach_stream_stop.clear()
        self._teach_stream_error = None
        self._teach_stream_thread = threading.Thread(target=self._teach_stream_loop,
                                                     name="teach-stream", daemon=True)
        self._teach_monitor_thread = threading.Thread(target=self._teach_monitor_loop,
                                                      name="teach-monitor", daemon=True)
        self._teach_stream_thread.start()
        self._teach_monitor_thread.start()
        return {
            "op": "teach_start", "arm": arm_name, "started": True,
            "start_pose": [round(v, 3) for v in start_pose],
            "instruction": ctrl.teach_instruction(),
            "tx": list(spec.dist_tx_channels),
            "note": "UDP 流式跟随已启动；目标经 teach_target 下发（±300mm/±30° 限位，"
                    f"限速 {self.MAX_TEACH_SPEED_MM_S:g} mm/s / {self.MAX_TEACH_SPEED_DEG_S:g} °/s）",
        }

    def _teach_enable_all_groups(self, action: str) -> None:
        """控制器要求全组使能才允许运动；TeachController.connect 只使能本组。"""
        for gp in self._groups():
            try:
                self._send(f"rob.mot.setEn({gp},1)", f"gp{gp} {action}")
            except Exception as exc:  # noqa: BLE001
                logger.warning("teach 会话%s gp%d 失败：%s", action, gp, exc)

    def _teach_stream_loop(self) -> None:
        """260Hz 重发最新相对目标（InPos），按控制器空闲缓冲自适应调速。"""
        from HSrealRobot._protocol.hrcs3_udp import pack_inpos

        udp, channel = self._teach_udp, self._teach_channel   # 本会话的通道（线程启动前已就位）
        period = 0.0038
        free_buf = None
        next_send = time.perf_counter()
        while not self._teach_stream_stop.is_set():
            try:
                rel = list(self._teach_target_rel)
                data = pack_inpos(rel + [0.0, 0.0, 0.0])
                free_buf = udp.send_inpos(data, channel)
            except Exception as exc:  # noqa: BLE001
                # 会话已被别人收掉：这里多半是拆链顺手关了 socket，不算故障
                if self._teach is None:
                    return
                self._teach_stream_error = exc
                self._teach_stream_stop.set()
                logger.error("Teach UDP 流线程异常退出：%s", exc)
                # 没有数据源的会话只会把轴组占死，立刻收掉（技能退出时 HOLD 保持原位）
                self._teach_last_error = f"UDP 流线程异常退出：{exc}"
                self._teach_close("UDP 流线程异常退出")
                return
            # 自适应：缓冲少放慢、多提速（借 lerobot v06 策略）
            if free_buf is not None:
                if free_buf < 2:
                    period = 0.0058
                elif free_buf > 4:
                    period = max(period - 0.00002, 0.0001)
            else:
                period = 0.0038
            next_send += period
            wait = next_send - time.perf_counter()
            if wait <= 0:
                next_send = time.perf_counter()
                continue
            self._teach_stream_stop.wait(wait)

    def _teach_monitor_loop(self) -> None:
        """每 0.25s 读一次 NFS 任务状态（``rob.executor.getState``，0-9）。

        技能 FAULT（5）时控制器不会主动告诉任何人——机械臂只是不跟，从外面看和
        「目标没送到」一模一样。这里立刻收会话，并把原因留在 health 的
        ``teach.last_error`` 里。任务开始后 ``TEACH_START_GRACE_S`` 内一次都没运行过
        （比如停在「就绪」2）也同样处理——2026-11-25 16:13 那次就是这样干等到超时。
        """
        ctrl = self._teach
        failures = 0
        seen = None
        ran = False
        started = time.monotonic()
        while not self._teach_stream_stop.wait(0.25):
            if self._teach is not ctrl:
                return
            try:
                raw = ctrl.command.command(f'rob.executor.getState("{ctrl.task_name}")')
                state = int(float(raw))   # 控制器可能回 3 / "3" / 3.0，都认
            except Exception as exc:  # noqa: BLE001
                failures += 1
                if failures == 3:
                    logger.warning("Teach 会话任务状态连续读取失败，停止监控：%s", exc)
                    return
                continue
            failures = 0
            if state != seen:
                logger.info("Teach 会话任务状态 getState=%d（3=运行 5=错误）", state)
                seen = state
            self._teach_task_state = state
            if state == 5:
                self._teach_last_error = "NFS 任务 FAULT（getState=5）：Teach_Move 技能执行出错"
                logger.error("Teach 会话进入 FAULT，自动关闭。指令：%s", ctrl.teach_instruction())
                self._teach_close("NFS 任务 FAULT")
                return
            if state == 3:
                ran = True
            elif not ran and time.monotonic() - started > self.TEACH_START_GRACE_S:
                self._teach_last_error = (
                    f"NFS 任务没有开始运行（getState={state}，超过 {self.TEACH_START_GRACE_S:g}s）："
                    "通常是发 Teach_Move 时有轴组没使能，全部轴组上使能后重试"
                )
                logger.error("Teach 会话的任务没开始运行，自动关闭（getState=%d）。指令：%s",
                             state, ctrl.teach_instruction())
                self._teach_close("NFS 任务没有开始运行")
                return

    def _limit_teach_rate(self, rel: list[float]) -> tuple[list[float], bool]:
        """把新目标夹到上一目标附近（限速 × 间隔），返回 (限速后目标, 是否夹过)。"""
        # 间隔封顶 0.1s：目标更新断断续续时，不会因为一次长间隔攒出一个大步
        dt = min(max(time.time() - self._teach_target_ts, 0.005), 0.1)
        clamped = False
        limited = []
        for i, value in enumerate(rel):
            speed = self.MAX_TEACH_SPEED_MM_S if i < 3 else self.MAX_TEACH_SPEED_DEG_S
            cap = speed * dt
            prev = self._teach_target_rel[i]
            new = min(max(value, prev - cap), prev + cap)
            clamped = clamped or abs(new - value) > 1e-9
            limited.append(new)
        return limited, clamped

    def _teach_target(self, spec, arm_name: str, body: dict) -> dict:
        """更新流目标（绝对位姿，内部换算相对启动位并校验限位、限速）。"""
        if self._teach is None:
            raise RuntimeError("没有活跃的 Teach 会话，先 teach_start")
        if arm_name != self._teach_arm:
            raise RuntimeError(f"Teach 会话在 {self._teach_arm} 臂上，目标却是 {arm_name}")
        if self._teach_stream_error is not None:
            raise RuntimeError(f"UDP 流线程已停：{self._teach_stream_error}")
        target = body.get("target")
        if not isinstance(target, (list, tuple)) or len(target) < 6:
            target = [body.get(k) for k in ("x", "y", "z", "rz", "ry", "rx")]
        if not target or any(v is None for v in target):
            raise ValueError("teach_target 需要 6 维 target（x,y,z,rz,ry,rx）")
        # 校验+换算相对位姿（复用 ctrl 的限位检查 ±300mm/±30°）
        rel = self._teach.relative_pose_for_target([float(v) for v in target[:6]])
        if not self._teach.enable_orientation:
            rel = list(rel[:3]) + [0.0, 0.0, 0.0]
        rel, clamped = self._limit_teach_rate([float(v) for v in rel])
        self._teach_target_rel = rel
        self._teach_target_ts = time.time()
        self._teach_ts = time.time()
        return {"op": "teach_target", "relative": [round(v, 4) for v in rel], "clamped": clamped}

    def _teach_close(self, note: str = "") -> dict:
        if self._teach is None:
            return {"op": "teach_stop", "stopped": False, "note": "无会话"}
        ctrl, arm = self._teach, self._teach_arm
        udp, channel = self._teach_udp, self._teach_channel
        thread, monitor = self._teach_stream_thread, self._teach_monitor_thread
        self._teach = None
        self._teach_arm = None
        self._teach_udp = None
        self._teach_channel = None
        self._teach_stream_thread = None
        self._teach_monitor_thread = None
        # 先停流线程（把目标冻结在当前值再关）；监控线程自己调进来时不 join 自己
        self._teach_stream_stop.set()
        for worker in (thread, monitor):
            if worker is not None and worker is not threading.current_thread():
                worker.join(timeout=1.0)
        if udp is not None:
            try:
                if udp.is_connected and channel is not None:
                    udp.clean_data(channel)
            except Exception as exc:  # noqa: BLE001
                logger.warning("清理 Teach UDP 通道失败（继续关闭）：%s", exc)
            try:
                if udp.is_connected:
                    udp.logout()
            except Exception as exc:  # noqa: BLE001
                logger.warning("注销 Teach UDP 会话失败（继续关闭）：%s", exc)
            try:
                udp.close()
            except Exception:  # noqa: BLE001
                pass
        kept = ctrl.close(keep_enabled=True)   # 停 NFS 任务但保持使能（不重力下垂）
        if not kept:
            # close() 不抛异常，只在 nfsDeinit 出错/连接已断时放弃保留使能——
            # 这时 NFS 任务可能还挂在控制器上占着轴组
            self._teach_last_error = "teach_stop 未能确认 NFS 任务已停（控制器命令出错或连接已断）"
            logger.error("Teach 会话关闭未确认（%s）：%s", note, self._teach_last_error)
        return {"op": "teach_stop", "stopped": True, "arm": arm, "note": note,
                "confirmed": kept}

    def teach_watchdog(self) -> None:
        """teach_target 3 秒不来就自动关会话——遥操作进程崩了不会把轴组永久占死。"""
        if self._teach is not None and time.time() - self._teach_ts > self.TEACH_WATCHDOG_S:
            result = self._teach_close("看门狗超时（teach_target 断流 3s）")
            logger.warning("Teach 会话看门狗触发：%s", result)

    def _check_teach_idle(self, op: str) -> None:
        if self._teach is not None:
            raise PermissionError(
                f"Teach_Move 流控制中（{self._teach_arm} 臂），{op} 不可用；"
                "停止 3D 鼠标后恢复"
            )

    # -- 遥操作互斥锁 --------------------------------------------------
    def lock_acquire(self, body: dict) -> dict:
        with self._lock_guard:
            if self._lock_token and time.time() - self._lock_ts < self.LOCK_TTL_S:
                raise PermissionError(f"运动已被「{self._lock_holder}」锁定，稍后重试")
            self._lock_holder = str(body.get("holder") or "unknown")
            self._lock_token = uuid.uuid4().hex
            self._lock_ts = time.time()
            return {"ok": True, "token": self._lock_token, "holder": self._lock_holder,
                    "ttl_s": self.LOCK_TTL_S}

    def lock_heartbeat(self, body: dict) -> dict:
        with self._lock_guard:
            if body.get("token") != self._lock_token:
                raise PermissionError("token 不匹配，锁不归你")
            self._lock_ts = time.time()
            return {"ok": True, "remaining_s": self.LOCK_TTL_S}

    def lock_release(self, body: dict) -> dict:
        with self._lock_guard:
            if not body.get("force") and body.get("token") != self._lock_token:
                raise PermissionError("token 不匹配，锁不归你")
            released = self._lock_token is not None
            self._lock_token = None
            self._lock_holder = None
            return {"ok": True, "released": released}

    def lock_info(self) -> dict:
        with self._lock_guard:
            active = bool(self._lock_token) and time.time() - self._lock_ts < self.LOCK_TTL_S
            return {"locked": active,
                    "holder": self._lock_holder if active else None,
                    "age_s": round(time.time() - self._lock_ts, 1) if active else None}

    def _check_motion_lock(self, body: dict) -> None:
        """cartesian/joint 运动前的互斥校验：锁有效且请求不带同 token 则拒。"""
        with self._lock_guard:
            active = bool(self._lock_token) and time.time() - self._lock_ts < self.LOCK_TTL_S
            if not active:
                return
            if body.get("teleop_token") == self._lock_token:
                return
            raise PermissionError(
                f"运动已被「{self._lock_holder}」接管，网页点动暂时锁定；"
                "停止 3D 鼠标控制后自动恢复（急停/停止运动不受限）"
            )

    def _assert_all_groups_enabled(self) -> None:
        """运动前校验所有轴组都已使能。

        控制器可配成「全组使能才许动」（2026-11-23 实况）：不齐时 moveToPoint 
        被静默丢弃——返回 0 但机械纹丝不动，页面完全看不出原因。
        与其静默，不如拒发并点名缺哪个组。
        """
        try:
            client = self._client_ready()
            missing = [n for n in self._groups()
                       if int(client.command(f"rob.mot.getEn({n})")) == 0]
        except Exception as exc:  # noqa: BLE001
            logger.warning("轴组使能校验失败（放行，交给控制器拦截）：%s", exc)
            return
        if missing:
            raise RuntimeError(
                f"轴组 {missing} 未使能——控制器要求全部轴组使能才允许运动，"
                "点「全部轴组上使能」后重试"
            )

    def _cartesian(self, spec, arm_name: str, body: dict) -> dict:
        target = body.get("target") or {}
        try:
            pose = [float(target[key]) for key in POSE_KEYS]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"target 需要 {POSE_KEYS} 六个数值：{exc}") from exc

        self._ensure_enabled(arm_name)
        self._assert_all_groups_enabled()
        current = self._current_pose(arm_name)
        if current is None:
            raise RuntimeError("拿不到当前位姿，无法做步长校验，拒绝下发")
        delta = [pose[i] - current[i] for i in range(6)]
        # 角度回绕到 (-180, 180]
        for i in range(3, 6):
            while delta[i] > 180.0:
                delta[i] -= 360.0
            while delta[i] <= -180.0:
                delta[i] += 360.0
        if max(abs(v) for v in delta[:3]) > self.MAX_STEP_MM:
            raise ValueError(
                f"单次平移 {max(abs(v) for v in delta[:3]):.2f} mm 超过上限 "
                f"{self.MAX_STEP_MM} mm，请分步"
            )
        if max(abs(v) for v in delta[3:]) > self.MAX_STEP_DEG:
            raise ValueError(
                f"单次转角 {max(abs(v) for v in delta[3:]):.2f}° 超过上限 "
                f"{self.MAX_STEP_DEG}°，请分步"
            )

        payload = {
            "bisJoint": False,
            "iToolNum": -1,
            "iWorkNum": -1,
            "iConfig": 0,
            "Apos": pose + [0.0, 0.0, 0.0],
        }
        text = json.dumps(payload, separators=(",", ":"))
        self._send(f"rob.mot.moveToPoint({spec.gp},{text},1)", f"{arm_name} 笛卡尔运动")
        return {
            "op": "cartesian",
            "arm": arm_name,
            "target": [round(v, 3) for v in pose],
            "delta": [round(v, 3) for v in delta],
            "frame": "tcp",
            "queued": True,
        }

    def _move_to(self, spec, arm_name: str, body: dict) -> dict:
        """绝对位姿直线移动，一次到位（不受 21mm 步长限制）。

        用于「走到初始位姿」等长距离就位场景，同 lerobot v06 的
        move_to_point_linear（imovetype=1 绝对直线）；速度走控制器配置。
        安全面：仍校验目标与当前位姿的距离上限（防误发目标甩飞）。
        """
        target = body.get("target") or {}
        try:
            pose = [float(target[key]) for key in POSE_KEYS]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"target 需要 {POSE_KEYS} 六个数值：{exc}") from exc

        self._ensure_enabled(arm_name)
        self._assert_all_groups_enabled()
        current = self._current_pose(arm_name)
        if current is None:
            raise RuntimeError("拿不到当前位姿，无法做安全校验，拒绝下发")
        delta = [pose[i] - current[i] for i in range(6)]
        # 角度回绕到 (-180, 180]
        for i in range(3, 6):
            while delta[i] > 180.0:
                delta[i] -= 360.0
            while delta[i] <= -180.0:
                delta[i] += 360.0
        mm = max(abs(v) for v in delta[:3])
        deg = max(abs(v) for v in delta[3:])
        if mm > self.MAX_MOVE_MM:
            raise ValueError(
                f"目标距当前位姿平移 {mm:.1f} mm 超过安全上限 {self.MAX_MOVE_MM} mm"
            )
        if deg > self.MAX_MOVE_DEG:
            raise ValueError(
                f"目标距当前位姿转角 {deg:.1f}° 超过安全上限 {self.MAX_MOVE_DEG}°"
            )

        payload = {
            "bisJoint": False,
            "iToolNum": -1,
            "iWorkNum": -1,
            "iConfig": 0,
            "Apos": pose + [0.0, 0.0, 0.0],
        }
        text = json.dumps(payload, separators=(",", ":"))
        self._send(f"rob.mot.moveToPoint({spec.gp},{text},1)", f"{arm_name} 直线移动")
        return {
            "op": "move_to",
            "arm": arm_name,
            "target": [round(v, 3) for v in pose],
            "delta": [round(v, 3) for v in delta],
            "frame": "tcp",
            "queued": True,
            "note": "绝对直线一次到位，速度由控制器配置决定；到位请轮询位姿",
        }

    def _joint(self, spec, arm_name: str, body: dict) -> dict:
        values = body.get("joints")
        if not isinstance(values, list) or len(values) < 6:
            raise ValueError("joints 需要至少 6 个数值")
        joints = [float(v) for v in values][:9]
        while len(joints) < 9:
            joints.append(0.0)

        # 控制器拒绝 |角| > 180° 的目标；反馈可能绕圈（如 J5 读 453° ≡ 93°，
        # 见 cell_config 注释），所以命令与反馈都回绕到 (-180,180] —— 物理等价
        # 角度，不会因为截断而把关节甩去别的位置。
        def wrap(v: float) -> float:
            return (v + 180.0) % 360.0 - 180.0

        joints = [wrap(v) if i < 6 else v for i, v in enumerate(joints)]

        self._ensure_enabled(arm_name)
        self._assert_all_groups_enabled()
        arms = (self.cell._live.get("arms") or {})  # noqa: SLF001
        current = [wrap(float(v)) for v in (arms.get(arm_name) or {}).get("joints") or []][:6]
        if current:
            n = min(len(current), len(joints))
            delta = max(abs(joints[i] - current[i]) for i in range(n))
            if delta > self.MAX_STEP_JOINT:
                raise ValueError(
                    f"单次关节变化 {delta:.2f} 超过上限 {self.MAX_STEP_JOINT}，请分步"
                )

        payload = {
            "bisJoint": True,
            "iToolNum": -1,
            "iWorkNum": -1,
            "iConfig": 0,
            "Apos": joints,
        }
        text = json.dumps(payload, separators=(",", ":"))
        self._send(f"rob.mot.moveToPoint({spec.gp},{text},1)", f"{arm_name} 关节运动")
        return {
            "op": "joint",
            "arm": arm_name,
            "joints": [round(v, 3) for v in joints],
            "queued": True,
            "note": "目标角已回绕到 ±180°（等价角度）；J5 多圈读数按模 360 换算",
        }

    def _gripper(self, body: dict) -> dict:
        channel = body.get("channel")
        if channel is None:
            raise ValueError("缺少 channel")
        channel = int(channel)
        action = str(body.get("action") or "")
        if action == "open":
            command = f"gripper.openGripper({channel})"
        elif action == "close":
            command = f"gripper.closeGripper({channel})"
        elif action == "move":
            raw = int(body.get("position", -1))
            if not 0 <= raw <= 255:
                raise ValueError("position 必须在 0~255（0=全开 255=全闭）")
            command = f"gripper.moveGripper({channel},{raw})"
        elif action == "force":
            percent = int(body.get("percent", -1))
            if not 0 <= percent <= 100:
                raise ValueError("percent 必须在 0~100")
            command = f"gripper.setGripForce({channel},{percent})"
        elif action == "speed":
            percent = int(body.get("percent", -1))
            if not 0 <= percent <= 100:
                raise ValueError("percent 必须在 0~100")
            command = f"gripper.setGripSpeed({channel},{percent})"
        else:
            raise ValueError(f"未知 gripper action {action!r}")
        # gripper.* 成功返回 1（已入队），失败返回 0
        self._send(command, f"末端 ch{channel} {action}", expect=(1,))
        return {"op": "gripper", "channel": channel, "action": action, "queued": True}


class Handler(BaseHTTPRequestHandler):
    sampler: Sampler
    motion: Motion
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:  # noqa: D102 - quiet access log
        if os.environ.get("ROBOT_BRIDGE_VERBOSE"):
            logger.info("%s - %s", self.address_string(), fmt % args)

    # -- helpers ---------------------------------------------------------

    def _json(self, payload, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _empty(self, status: int) -> None:
        self.send_response(status)
        self.send_header("Content-Length", "0")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if not length:
            return {}
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode() or "{}")
        except json.JSONDecodeError as exc:
            raise ValueError(f"请求体不是合法 JSON：{exc}") from exc

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    # -- routes ----------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        route = parsed.path.rstrip("/") or "/"
        query = {k: v[0] for k, v in urllib.parse.parse_qs(parsed.query).items()}
        try:
            if route == "/api/health":
                return self._json(
                    {
                        "ok": True,
                        "connected": self.sampler.cell._connected,  # noqa: SLF001
                        "allow_motion": self.motion.allow,
                        "limits": {
                            "step_mm": self.motion.MAX_STEP_MM,
                            "step_deg": self.motion.MAX_STEP_DEG,
                            "step_joint": self.motion.MAX_STEP_JOINT,
                        },
                        "enabled": dict(self.motion._enabled),
                        "lock": self.motion.lock_info(),
                        "teach": {"active": self.motion._teach is not None,
                                   "arm": self.motion._teach_arm,
                                   "task_state": self.motion._teach_task_state,
                                   "stream_error": str(self.motion._teach_stream_error or ""),
                                   "last_error": str(self.motion._teach_last_error or "")},
                        "ip": self.sampler.cell.config.ip,
                        "pid": os.getpid(),
                        "server_ts": round(time.time(), 3),
                    }
                )
            if route == "/api/state":
                self.motion.teach_watchdog()
                return self._json(self.sampler.snapshot())
            if route.startswith("/api/frame/"):
                name = route.rsplit("/", 1)[-1]
                jpeg, seq, ts = self.sampler.cell.camera_frame(name)
                since = query.get("since")
                if since is not None and since.isdigit() and int(since) == seq:
                    return self._empty(204)
                if jpeg is None:
                    return self._json({"error": "该相机暂无帧"}, 503)
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpeg)))
                self.send_header("X-Frame-Seq", str(seq))
                self.send_header("X-Frame-Ts", f"{ts:.3f}")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(jpeg)
                return None
            if route == "/api/cameras":
                from HSrealRobot.cameras import probe_cameras

                return self._json({"devices": probe_cameras()})
            return self._json({"error": "not found"}, 404)
        except (BrokenPipeError, ConnectionResetError):
            return None
        except KeyError as exc:
            return self._json({"error": str(exc)}, 404)
        except Exception as exc:  # noqa: BLE001
            logger.exception("GET %s 失败", route)
            return self._json({"error": str(exc)}, 500)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        route = parsed.path.rstrip("/") or "/"
        try:
            body = self._body()
            if route == "/api/config":
                result = self.sampler.set_periods(
                    body.get("fast_period_ms"), body.get("vision_period_ms")
                )
                return self._json({"ok": True, **result})
            if route == "/api/lock":
                return self._json({"ok": True, **self.motion.lock_acquire(body)})
            if route == "/api/lock/heartbeat":
                return self._json({"ok": True, **self.motion.lock_heartbeat(body)})
            if route == "/api/unlock":
                return self._json({"ok": True, **self.motion.lock_release(body)})
            if route == "/api/cmd":
                return self._json({"ok": True, "result": self.motion.run(body)})
            return self._json({"error": "not found"}, 404)
        except PermissionError as exc:
            return self._json({"error": str(exc)}, 403)
        except ValueError as exc:
            return self._json({"error": str(exc)}, 400)
        except (BrokenPipeError, ConnectionResetError):
            return None
        except Exception as exc:  # noqa: BLE001
            logger.exception("POST %s 失败", route)
            return self._json({"error": str(exc)}, 500)


def main() -> int:
    parser = argparse.ArgumentParser(description="HS 双臂只读状态桥")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--ip", default="192.168.1.10", help="控制器地址")
    parser.add_argument("--fast-period-ms", type=float, default=10.0)
    parser.add_argument("--vision-period-ms", type=float, default=100.0)
    parser.add_argument("--no-cameras", action="store_true", help="只读机械臂，不打开相机")
    parser.add_argument(
        "--allow-motion",
        dest="allow_motion",
        action="store_true",
        default=True,
        help="允许 /api/cmd 下发运动（默认开启；每次仍需带 confirm=true）",
    )
    parser.add_argument(
        "--no-motion",
        dest="allow_motion",
        action="store_false",
        help="只读模式，所有 /api/cmd 返回 403",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    if args.verbose:
        os.environ["ROBOT_BRIDGE_VERBOSE"] = "1"

    config = HsCellConfig(ip=args.ip, fast_period_ms=args.fast_period_ms,
                          vision_period_ms=args.vision_period_ms)
    if args.no_cameras:
        config.cameras = tuple(
            type(c)(**{**c.__dict__, "enabled": False}) for c in config.cameras
        )

    sampler = Sampler(config)
    sampler.start()
    Handler.sampler = sampler
    Handler.motion = Motion(sampler.cell, allow=args.allow_motion)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    logger.info(
        "状态桥监听 http://%s:%d （控制器 %s，运动=%s）",
        args.host, args.port, args.ip,
        f"开（单步上限 {Motion.MAX_STEP_MM:g} mm / {Motion.MAX_STEP_DEG:g}°）"
        if args.allow_motion else "关（只读）",
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("收到中断，正在关闭")
    finally:
        server.server_close()
        sampler.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
