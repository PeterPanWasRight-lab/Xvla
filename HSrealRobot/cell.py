"""Read-only state aggregation for the HS dual-arm cell.

This is the piece the web page talks to. It deliberately never calls
``HsRobotHardware.connect()``: that performs 复位 → 使能 → NFS Teach_Move, a
**motion-capable** state transition. Everything here rides the plain TCP 25000
command channel with pure queries, so it is safe to run alongside an active
recording or teleoperation session.

Cycle-latency facts measured on the live controller (2026-11-20, gm-OMEN wired):

==================================  ==========================
single ``sysState()`` round trip    ~0.78 ms
one ``dBaseFbPos`` / force read     ~2.2 ms
9 queries, one socket, sequential   ~20 ms
9 queries, one socket, pipelined    ~47 ms   ← slower, do not do this
same queries over dedicated sockets ~7 ms    ← what this module does
==================================  ==========================

Conclusion: the controller charges a queueing penalty for an aggregated
``sendall``, so pipelining is a loss. :attr:`HsCell.batch_reads` is kept only so
the claim can be reproduced; it defaults to ``False``. The win is **parallel
sockets** — one connection per arm plus one for the end-effector group, so a
cycle costs the slowest branch instead of the sum.

Further trims applied to the fast loop:

* ``sysState()`` and ``gripper.OutCommand`` are cached (200 ms / 500 ms);
* ``getGripGrasped`` is not polled per cycle — ``OutStatus.grasped`` already
  carries the same 0/1 flag, and a link fault shows up as ``status == 3``.
  Set ``query_grasped = True`` to get the ``-1`` discriminator back at the cost
  of two round trips.

Escalation path if 10 ms still is not enough: the UDP Dist plane
(``dist_port 26000``) delivers pose + force at ~250 Hz with zero round trips.
It is *not* used here because joining it means claiming a client/channel id and
streaming InPos, which would collide with the recording rig's session.
"""

from __future__ import annotations

import gc
import json
import logging
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from ._protocol.hrcs3 import (
    Hrcs3CommandClient,
    _coerce_numeric_vector,
    parse_controller_value,
)
from .cameras import OrbbecColorCamera
from .cell_config import ArmSpec, HsCellConfig

logger = logging.getLogger(__name__)

STATUS_NAMES = {0: "disabled", 1: "disconnect", 2: "connected", 3: "error", 4: "moving"}
DRIVER_NAMES = {0: "钧舵RG", 1: "Linkerhand O6", 2: "乐博LMG-90"}

#: Joint units are degrees for every axis. ``J5`` may exceed one turn
#: (452.99 deg is the same pose as 92.99 deg) -- verified against the URDF
#: forward kinematics, which matches the controller flange orientation to 0.0 deg.
POSE_LABELS = ("X", "Y", "Z", "Rz", "Ry", "Rx", "A7")
JOINT_LABELS = ("J1", "J2", "J3", "J4", "J5", "J6", "J7", "J8", "J9")
FORCE_LABELS = ("Fx", "Fy", "Fz", "Tx", "Ty", "Tz")

#: 停滞判据窗口。厂商未提供堵转位，这里只做「位置在窗口内不变」的观测。
STALL_WINDOW_S = 0.4
STALL_EPS_RAW = 1
#: 与现场配置 ``gripper_reset_tolerance`` 同口径：离目标 5 个 raw 单位内算到位。
ARRIVE_TOLERANCE_RAW = 5
#: `status=3` 只表示「这一轮没读到有效数据」，按 100 Hz 采样会撞上固件刷新间隙。
#: 持续超过这个时长才算真链路故障，避免满屏假警报。
LINK_ERROR_HOLD_S = 0.3

#: ``rob.mot.getLocData(N)`` 单条要 **22 ms**（其余命令都 <1 ms），所以它不能进
#: 100 Hz 快循环。改为：快循环只读法兰（``dBaseFbPos``，0.8 ms），再用这个间隔
#: 标定一次的「法兰→TCP」刚体变换把快循环的法兰位姿换算成命令系位姿。
TCP_CALIB_INTERVAL_S = 2.0


def _round_list(values, digits: int = 3) -> list[float]:
    return [round(float(v), digits) for v in values]


def _pose_to_matrix(vec) -> np.ndarray:
    """``[X, Y, Z, Rz, Ry, Rx]``（mm / 度，ZYX 顺序）→ 4×4 齐次矩阵。"""
    v = [float(x) for x in list(vec)[:6]]
    rz, ry, rx = np.radians(v[3]), np.radians(v[4]), np.radians(v[5])
    cz, sz = np.cos(rz), np.sin(rz)
    cy, sy = np.cos(ry), np.sin(ry)
    cx, sx = np.cos(rx), np.sin(rx)
    rot = np.array(
        [
            [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
            [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
            [-sy, cy * sx, cy * cx],
        ],
        dtype=np.float64,
    )
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = v[:3]
    return mat


def _matrix_to_pose(mat: np.ndarray) -> list[float]:
    """4×4 齐次矩阵 → ``[X, Y, Z, Rz, Ry, Rx]``（与控制器同序）。"""
    rot = mat[:3, :3]
    sy = float(np.clip(-rot[2, 0], -1.0, 1.0))
    ry = np.arcsin(sy)
    if abs(sy) < 0.999999:
        rx = np.arctan2(rot[2, 1], rot[2, 2])
        rz = np.arctan2(rot[1, 0], rot[0, 0])
    else:  # 万向锁：让 Rx = 0，把全部旋转归到 Rz
        rx = 0.0
        rz = np.arctan2(-rot[0, 1], rot[1, 1])
    return [
        round(float(mat[0, 3]), 3),
        round(float(mat[1, 3]), 3),
        round(float(mat[2, 3]), 3),
        round(float(np.degrees(rz)), 3),
        round(float(np.degrees(ry)), 3),
        round(float(np.degrees(rx)), 3),
    ]


class _ChannelHistory:
    """Rolling ``(timestamp, position)`` samples for one gripper channel."""

    def __init__(self, maxlen: int = 240) -> None:
        self.samples: deque[tuple[float, int]] = deque(maxlen=maxlen)

    def push(self, ts: float, position: int) -> None:
        self.samples.append((ts, int(position)))

    def span(self, now: float, window_s: float = STALL_WINDOW_S) -> int | None:
        """Position range inside the window; ``None`` when too few samples."""
        recent = [s[1] for s in self.samples if now - s[0] <= window_s]
        if len(recent) < 3:
            return None
        return max(recent) - min(recent)


class HsCell:
    """Dual-arm + camera + end-effector reader (read-only by construction)."""

    def __init__(self, config: HsCellConfig | None = None) -> None:
        self.config = config or HsCellConfig()
        self._clients: dict[str, Hrcs3CommandClient] = {}
        self._pool: ThreadPoolExecutor | None = None
        self._lock = threading.Lock()
        self._cameras = {spec.name: OrbbecColorCamera(spec) for spec in self.config.cameras}
        self._cameras_released = False   # True = 相机已主动让给别的程序（见 release_cameras）
        self._stall_hist = {spec.channel: _ChannelHistory() for spec in self.config.end_effectors}
        self._ef_error_since: dict[int, float] = {}
        self._ef_static: dict[int, dict] = {}
        self._pose_command: dict[str, str] = {}
        #: 法兰→TCP 的常值刚体变换（4×4），由低频标定维护。
        self._tcp_offset: dict[str, np.ndarray] = {}
        self._tcp_calib: dict[str, dict] = {}
        self._calib_stop = threading.Event()
        self._calib_thread: threading.Thread | None = None
        self._connected = False
        self._setup_error: str = ""

        self.fast_period_ms = float(self.config.fast_period_ms)
        self.vision_period_ms = float(self.config.vision_period_ms)
        self.parallel_reads = True
        self.batch_reads = False  # measured slower — see module docstring
        self.query_grasped = False
        self.sys_state_interval_s = 0.2
        self.out_command_interval_s = 0.5
        self._sys_state_cache: tuple[float, int | None] = (0.0, None)
        self._out_command_cache: tuple[float, dict] = (0.0, {})
        self._out_status_cache: dict = {}

        self._live = {
            "arms": {},
            "end_effectors": {},
            "sys_state": None,
            "fast_hz": 0.0,
            "vision_hz": 0.0,
            "last_fast_ms": 0.0,
            "commands_per_cycle": 0,
            "last_fast_ts": 0.0,
            "errors": [],
        }
        self._cycle_stamps: deque[float] = deque(maxlen=60)

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------

    #: 每条臂拆成 3 个独立 socket 并行读（见 ``_branch_keys`` 的说明）。
    #: ``getLocData``（22 ms）不在其中——它在 ``_tcp_calibration_loop`` 里低频跑。
    ARM_SUBBRANCHES = ("jnt", "flange", "force")

    def _branch_keys(self) -> list[str]:
        """一条命令一个 socket。

        控制器单条命令 RTT ≈ 0.78 ms，但**同一个 socket 上串行发多条会退化**到
        ≈2.2 ms/条（实测 9 条串行 19.95 ms），而聚合 `sendall` 流水线更糟
        （46.7 ms）。所以并发数才是不变量：总命令条数不变，只增加并行度。
        """
        keys: list[str] = []
        for spec in self.config.arms:
            keys.extend(f"arm:{spec.name}:{sub}" for sub in self.ARM_SUBBRANCHES)
        keys.append("ee")
        return keys

    def connect(self) -> dict:
        try:
            for key in self._branch_keys():
                client = Hrcs3CommandClient(
                    self.config.ip, self.config.command_port, self.config.socket_timeout
                )
                client.connect()
                self._clients[key] = client
            self._connected = True
            self._setup_error = ""
        except Exception as exc:  # noqa: BLE001
            self._connected = False
            self._setup_error = f"TCP {self.config.ip}:{self.config.command_port} 连接失败：{exc}"
            logger.error(self._setup_error)
            self.close()
            return {"connected": False, "error": self._setup_error}

        # 标定专用连接：``getLocData`` 要 22 ms，必须和 100 Hz 快循环隔离
        try:
            for spec in self.config.arms:
                key = f"calib:{spec.name}"
                client = Hrcs3CommandClient(
                    self.config.ip, self.config.command_port, self.config.socket_timeout
                )
                client.connect()
                self._clients[key] = client
        except Exception as exc:  # noqa: BLE001
            logger.warning("标定连接建立失败（位姿将退回法兰系）：%s", exc)

        self._pool = ThreadPoolExecutor(
            max_workers=max(2, len(self._clients)), thread_name_prefix="hs-read"
        )

        self._calib_stop.clear()
        self._calib_thread = threading.Thread(
            target=self._tcp_calibration_loop, name="hs-tcp-calib", daemon=True
        )
        self._calib_thread.start()

        try:
            self._ef_static = self._read_ef_static()
        except Exception as exc:  # noqa: BLE001
            logger.warning("读取 gripper.ParaGrippers 失败：%s", exc)
            self._ef_static = {}

        for camera in self._cameras.values():
            camera.start()

        logger.info(
            "HsCell ready (read-only): %s:%d, arms=%s, cameras=%s",
            self.config.ip,
            self.config.command_port,
            [a.name for a in self.config.arms],
            [c.spec.name for c in self._cameras.values()],
        )
        return {"connected": True}

    def close(self) -> None:
        self._calib_stop.set()
        if self._calib_thread is not None:
            self._calib_thread.join(timeout=2.0)
            self._calib_thread = None
        for camera in self._cameras.values():
            camera.stop()
        for client in self._clients.values():
            try:
                client.close()
            except Exception:  # noqa: BLE001
                pass
        self._clients.clear()
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None
        self._connected = False

    # ------------------------------------------------------------------
    # 相机让出 / 恢复
    # ------------------------------------------------------------------
    def release_cameras(self) -> list[str]:
        """停掉所有相机流、释放设备——别的程序临时要用相机时调它。

        只动相机：控制器的 TCP 连接、采样循环、末端读取都不受影响。恢复用
        ``start_cameras``。SDK 的 Context/Device/Pipeline 对象之间有引用环，
        关流后强制回收一次，确保设备句柄真的放掉。
        """
        for camera in self._cameras.values():
            camera.stop()
        gc.collect()
        self._cameras_released = True
        names = [c.spec.name for c in self._cameras.values()]
        logger.info("相机已释放（其他程序现在可以打开）：%s", names)
        return names

    def start_cameras(self) -> list[str]:
        """重新打开相机。设备还被别的程序占着时每路每 3s 重试一次，状态显示 busy。"""
        for camera in self._cameras.values():
            camera.start()
        self._cameras_released = False
        logger.info("相机重新打开：%s", [c.spec.name for c in self._cameras.values()])
        return [c.spec.name for c in self._cameras.values()]

    def __enter__(self) -> HsCell:
        self.connect()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # 法兰 → TCP 命令系标定
    # ------------------------------------------------------------------
    #
    # 现场两个位姿源不是同一个坐标系（同一点：``getLocData`` X=653.02 /
    # Z=986.60，``dBaseFbPos`` X=416.08 / Z=239.42，Y 完全一致）。
    # 而 ``rob.mot.moveToPoint`` 认的是 ``getLocData`` 那个系。
    #
    # 但 ``getLocData`` 单条要 22 ms，进不了 100 Hz 快循环（实测会把采样从
    # 99.7 Hz 打到 19.8 Hz）。于是：快循环只读法兰 0.8 ms，再用一个**常值刚体
    # 变换**把法兰位姿换算到命令系；这个变换每 ``TCP_CALIB_INTERVAL_S`` 重标一次。
    #
    # **关键：是左乘，不是右乘。** 2026-11-20 实测三个不同姿态（原姿态 / Ry+2° /
    # Rx+2°）拟合 ``T_loc = T_flange @ M`` 时 M 的平移在姿态间漂 18–20 mm，而
    # ``T_loc = B @ T_flange`` 的 B 平移稳定在 0.000 mm——说明两个位姿源差的是
    # **基座系的一个常值变换**（工具 + 工件坐标设置），不是纯工具偏置。

    def _tcp_calibration_loop(self) -> None:
        first = True
        while not self._calib_stop.is_set():
            if not first and self._calib_stop.wait(TCP_CALIB_INTERVAL_S):
                break
            first = False
            for spec in self.config.arms:
                try:
                    self._calibrate_tcp(spec)
                except Exception as exc:  # noqa: BLE001 - 标定失败不能影响采样
                    logger.warning("arm %s TCP 标定失败：%s", spec.name, exc)

    def _calibrate_tcp(self, spec: ArmSpec) -> dict:
        key = f"calib:{spec.name}"
        client = self._clients.get(key)
        if client is None:
            return {}
        if client.sock is None:
            client.connect()
        try:
            tcp_vec = self._vector(client.command(f"rob.mot.getLocData({spec.gp})"), 6)
            flange_vec = self._vector(client.command(spec.resolved_flange_command()), 6)
        except Exception:
            # 这条连接坏了就关掉，下一轮才会重连。控制器命令口重启时这条连接会被重置，
            # 不关的话之后一直对着死 socket 写，每 2s 报一次 Broken pipe、永远连不回来
            # （2026-11-21~23、11-25 的桥 / 采集器日志里各刷了几万条，标定也就一直停着）
            client.close()
            raise
        if tcp_vec is None or flange_vec is None or tcp_vec.size < 6 or flange_vec.size < 6:
            raise ValueError("位姿返回不完整")

        t_flange = _pose_to_matrix(flange_vec[:6])
        t_tcp = _pose_to_matrix(tcp_vec[:6])
        # T_loc = B @ T_flange —— 左乘（基座系常值变换），见本节开头实测结论
        base_map = t_tcp @ np.linalg.inv(t_flange)

        # 残差用「上一版变换预测当前 TCP」来算，才有观测意义（用当前样本自洽必为 0）
        previous = self._tcp_offset.get(spec.name)
        residual = None
        if previous is not None:
            predicted = _matrix_to_pose(previous @ t_flange)
            residual = round(
                float(np.max(np.abs(np.asarray(predicted[:3]) - tcp_vec[:3]))), 3
            )

        self._tcp_offset[spec.name] = base_map
        prev = self._tcp_calib.get(spec.name) or {"iter": 0}
        info = {
            "ts": time.time(),
            "iter": int(prev.get("iter", 0)) + 1,
            "residual_mm": residual,
            "tcp": _round_list(tcp_vec[:6]),
            "flange": _round_list(flange_vec[:6]),
        }
        self._tcp_calib[spec.name] = info
        if residual is not None and residual > 1.0:
            logger.warning(
                "arm %s 法兰→TCP 残差 %.3f mm（工具偏置可能变了）", spec.name, residual
            )
        return info

    # ------------------------------------------------------------------
    # command transport
    # ------------------------------------------------------------------

    def _cmd(self, command: str, branch: str = "ee") -> Any:
        client = self._clients.get(branch)
        if client is None:
            raise RuntimeError(f"连接 {branch} 不可用")
        if client.sock is None:
            with self._lock:
                client.connect()
        return client.command(command)

    def _read_branch(self, key: str, commands: list[str]) -> list[Any]:
        """Sequential reads on one dedicated socket (never raises)."""
        client = self._clients.get(key)
        if client is None:
            return [f"__error__:连接 {key} 不可用"] * len(commands)
        out: list[Any] = []
        for command in commands:
            try:
                if client.sock is None:
                    client.connect()
                out.append(client.command(command))
            except Exception as exc:  # noqa: BLE001
                try:
                    client.close()
                except Exception:  # noqa: BLE001
                    pass
                out.append(f"__error__:{exc}")
        return out

    def _batch(self, commands: list[str]) -> list[Any]:
        """Pipeline all queries in one write, read replies in order.

        **Measured slower than sequential on this controller** (46.7 ms vs
        19.95 ms for 9 queries) — kept only so the claim in the module docstring
        can be reproduced with ``cell.batch_reads = True``.
        """
        client = self._clients.get("ee")
        if client is None:
            raise RuntimeError("尚未连接控制器")
        wire = []
        for command in commands:
            client._message_id += 1  # noqa: SLF001 - same package
            wire.append(f"#{client._message_id}:{command}%")
        client.sock.sendall("".join(wire).encode("utf-8"))
        frames = [client._read_response() for _ in commands]  # noqa: SLF001
        return [parse_controller_value(f.split(":", 1)[-1].rstrip("$%\r\n ")) for f in frames]

    def _vector(self, value: Any, min_size: int = 6) -> np.ndarray:
        last: Exception | None = None
        for size in (9, 8, 7, min_size):
            if size < min_size:
                break
            try:
                return _coerce_numeric_vector(value, size)
            except Exception as exc:  # noqa: BLE001
                last = exc
        raise ValueError(f"响应无法解析：{value!r}（{last}）")

    def _read_ef_static(self) -> dict[int, dict]:
        payload = self._cmd("gripper.ParaGrippers", branch="ee")
        if isinstance(payload, str):
            payload = json.loads(payload)
        table: dict[int, dict] = {}
        for index, item in enumerate(payload.get("gripperList", [])):
            table[index] = {
                "channel": index,
                "driver": DRIVER_NAMES.get(item.get("driverType"), item.get("driverType")),
                "driver_code": item.get("driverType"),
                "enabled": bool(item.get("enable")),
                "can_id": item.get("canId"),
                "slave_id": item.get("slaveID"),
                "device": item.get("devName") or item.get("canChannel") or "",
                "force_percent": item.get("forcePercent"),
                "speed_percent": item.get("speedPercent"),
            }
        return table

    # ------------------------------------------------------------------
    # one sampling cycle
    # ------------------------------------------------------------------

    def poll_fast(self) -> dict:
        started = time.perf_counter()
        now = time.time()
        if not self._connected or not self._clients:
            self._live["errors"] = [self._setup_error or "未连接控制器"]
            self._live["arms"] = {}
            self._live["end_effectors"] = {}
            return self._live

        want_sys = now - self._sys_state_cache[0] > self.sys_state_interval_s
        want_outcmd = now - self._out_command_cache[0] > self.out_command_interval_s

        # ---- per-branch command plans -------------------------------------
        pose_commands: dict[str, str] = {}
        ordered: list[tuple[str, list[str]]] = []
        for spec in self.config.arms:
            pose_command = self._pose_command.get(spec.name) or spec.resolved_pose_command()
            pose_commands[spec.name] = pose_command
            ordered.append((f"arm:{spec.name}:jnt", [f"rob.mot.getJntData({spec.gp})"]))
            ordered.append((f"arm:{spec.name}:flange", [spec.resolved_flange_command()]))
            ordered.append((f"arm:{spec.name}:force", [spec.resolved_force_command()]))
        ee_commands = ["gripper.OutStatus"]
        if want_sys:
            ee_commands.append("sysState()")
        if want_outcmd:
            ee_commands.append("gripper.OutCommand")
        if self.query_grasped:
            ee_commands.extend(
                f"gripper.getGripGrasped({spec.channel})" for spec in self.config.end_effectors
            )
        ordered.append(("ee", ee_commands))

        # ---- execute ------------------------------------------------------
        result: dict[str, list[Any]] = {}
        if self.batch_reads:
            flat = [c for _, cmds in ordered for c in cmds]
            try:
                values = self._batch(flat)
                cursor = 0
                for key, cmds in ordered:
                    result[key] = values[cursor : cursor + len(cmds)]
                    cursor += len(cmds)
            except Exception as exc:  # noqa: BLE001
                logger.warning("流水线读取失败（%s），回退并行", exc)
                self.batch_reads = False
                result = {}

        if not result:
            if self._pool is not None and self.parallel_reads:
                futures = {
                    key: self._pool.submit(self._read_branch, key, cmds)
                    for key, cmds in ordered
                }
                result = {key: future.result() for key, future in futures.items()}
            else:
                result = {key: self._read_branch(key, cmds) for key, cmds in ordered}

        errors: list[str] = []

        def unwrap(branch: str, index: int, label: str):
            series = result.get(branch) or []
            if index >= len(series):
                return None
            value = series[index]
            if isinstance(value, str) and value.startswith("__error__:"):
                errors.append(f"{label}: {value[10:]}")
                return None
            return value

        # ---- arms ----------------------------------------------------------
        arms: dict[str, dict] = {}
        for spec in self.config.arms:
            series: list[Any] = []
            for sub in self.ARM_SUBBRANCHES:
                part = result.get(f"arm:{spec.name}:{sub}")
                if part is None:
                    series = []
                    break
                series.extend(part)
            if len(series) < 3:
                arms[spec.name] = {"name": spec.name, "gp": spec.gp, "errors": ["读取序列不完整"]}
                continue
            arms[spec.name] = self._decode_arm(spec, pose_commands[spec.name], series)

        # ---- end effectors ---------------------------------------------------
        cursor = 0
        raw_status = unwrap("ee", cursor, "gripper.OutStatus")
        cursor += 1
        if isinstance(raw_status, str):
            try:
                raw_status = json.loads(raw_status)
            except json.JSONDecodeError:
                errors.append("gripper.OutStatus 不是 JSON")
                raw_status = None
        if isinstance(raw_status, dict):
            self._out_status_cache = raw_status

        if want_sys:
            raw_sys = unwrap("ee", cursor, "sysState")
            cursor += 1
            if raw_sys is not None:
                try:
                    self._sys_state_cache = (now, int(raw_sys))
                except (TypeError, ValueError):
                    errors.append(f"sysState 无法解析：{raw_sys!r}")

        raw_command = None
        if want_outcmd:
            raw_command = unwrap("ee", cursor, "gripper.OutCommand")
            cursor += 1
            if isinstance(raw_command, str):
                try:
                    raw_command = json.loads(raw_command)
                except json.JSONDecodeError:
                    raw_command = None
            if isinstance(raw_command, dict):
                self._out_command_cache = (now, raw_command)
        else:
            raw_command = self._out_command_cache[1]

        grabbed_by_channel: dict[int, Any] = {}
        if self.query_grasped:
            for spec in self.config.end_effectors:
                grabbed_by_channel[spec.channel] = unwrap(
                    "ee", cursor, f"getGripGrasped({spec.channel})"
                )
                cursor += 1

        ees: dict[str, dict] = {}
        for spec in self.config.end_effectors:
            ees[spec.name] = self._decode_ef(
                spec, grabbed_by_channel.get(spec.channel), raw_command, now
            )

        # ---- bookkeeping -----------------------------------------------------
        elapsed_ms = (time.perf_counter() - started) * 1e3
        self._cycle_stamps.append(now)
        if len(self._cycle_stamps) >= 2:
            span = self._cycle_stamps[-1] - self._cycle_stamps[0]
            fast_hz = (len(self._cycle_stamps) - 1) / span if span > 0 else 0.0
        else:
            fast_hz = 0.0

        self._live.update(
            {
                "arms": arms,
                "end_effectors": ees,
                "sys_state": self._sys_state_cache[1],
                "fast_hz": round(fast_hz, 1),
                "last_fast_ms": round(elapsed_ms, 2),
                "commands_per_cycle": sum(len(cmds) for _, cmds in ordered),
                "last_fast_ts": now,
                "errors": errors,
            }
        )
        return self._live

    # ------------------------------------------------------------------
    # decoding
    # ------------------------------------------------------------------

    def _decode_arm(self, spec: ArmSpec, pose_command: str, series: list) -> dict:
        out: dict[str, Any] = {
            "name": spec.name,
            "gp": spec.gp,
            "pose_source": pose_command,
            "flange_source": spec.resolved_flange_command(),
            "joints_source": f"rob.mot.getJntData({spec.gp})",
            "errors": [],
        }
        if len(series) < 3:
            out["errors"].append("读取序列不完整")
            return out

        def value_at(index: int, label: str):
            item = series[index]
            if isinstance(item, str) and item.startswith("__error__:"):
                out["errors"].append(f"{label}: {item[10:]}")
                return None
            return item

        raw_joints = value_at(0, "getJntData")
        if raw_joints is not None:
            try:
                joints = np.asarray([float(v) for v in raw_joints], dtype=np.float64)
                if joints.size >= 6 and np.all(np.isfinite(joints)):
                    out["joints"] = _round_list(joints)
                    out["joint_labels"] = list(JOINT_LABELS[: joints.size])
                else:
                    out["errors"].append(f"getJntData 无效：{joints.tolist()}")
            except Exception as exc:  # noqa: BLE001
                out["errors"].append(f"getJntData: {str(exc)[:100]}")

        # ---- 法兰位姿（快路径，0.8 ms）→ 命令系位姿（靠已标定的刚体变换） ----
        raw_flange = value_at(1, "flange")
        flange_vec = None
        if raw_flange is not None:
            try:
                flange_vec = self._vector(raw_flange, 6)
                out["flange_pose"] = _round_list(flange_vec[:6])
                out["flange_labels"] = list(POSE_LABELS[:6])
            except Exception as exc:  # noqa: BLE001
                out["errors"].append(f"flange: {str(exc)[:120]}")

        offset = self._tcp_offset.get(spec.name)
        if flange_vec is not None and offset is not None:
            try:
                out["pose"] = _matrix_to_pose(offset @ _pose_to_matrix(flange_vec[:6]))
                out["pose_frame"] = "tcp"
            except Exception as exc:  # noqa: BLE001
                out["errors"].append(f"tcp 换算: {str(exc)[:120]}")
        if "pose" not in out and flange_vec is not None:
            # 标定还没跑完：先给法兰值，并明确标注不是命令系（别拿去下发）
            out["pose"] = _round_list(flange_vec[:6])
            out["pose_frame"] = "flange"

        calib = self._tcp_calib.get(spec.name)
        if calib:
            out["tcp_calib_age_s"] = round(time.time() - calib["ts"], 2)
            out["tcp_calib_residual_mm"] = calib["residual_mm"]
            out["tcp_calib_iter"] = calib["iter"]

        raw_force = value_at(2, "force")
        if raw_force is not None:
            try:
                force = self._vector(raw_force, 6)
                out["force"] = _round_list(force, 4)
                out["force_source"] = spec.resolved_force_command()
                out["force_labels"] = list(FORCE_LABELS)
            except Exception as exc:  # noqa: BLE001
                out["errors"].append(f"force: {str(exc)[:120]}")
        return out

    def _decode_ef(self, spec, grabbed, out_command, now: float) -> dict:
        entry: dict[str, Any] = {
            "name": spec.name,
            "channel": spec.channel,
            "kind": spec.kind,
            "arm": spec.arm,
            "errors": [],
        }
        static = self._ef_static.get(spec.channel, {})
        entry["driver"] = static.get("driver")
        entry["enabled"] = static.get("enabled")
        entry["device"] = static.get("device")
        entry["force_percent"] = static.get("force_percent")
        entry["speed_percent"] = static.get("speed_percent")
        if not static.get("enabled"):
            entry["state"] = "disabled"
            entry["motion_state"] = "disabled"
            entry["detail"] = "该通道未在控制器参数中启用"
            return entry

        status = self._out_status_cache

        def pick(key: str, default=0):
            series = status.get(key) or []
            return series[spec.channel] if spec.channel < len(series) else default

        raw_status = pick("status", 0)
        position = int(pick("position", 0))
        closing = bool(pick("ocstatus", 0))
        target = None
        if isinstance(out_command, dict):
            series = out_command.get("position") or []
            if spec.channel < len(series):
                target = int(series[spec.channel])

        entry.update(
            {
                "status_code": raw_status,
                "state": STATUS_NAMES.get(raw_status, raw_status),
                "position_raw": position,
                # 0 = fully open, 255 = fully closed (vendor convention).
                "closure_pct": round(position / 255.0 * 100.0, 1),
                "opening_pct": round((255 - position) / 255.0 * 100.0, 1),
                "closing": closing,
                "speed_raw": int(pick("speed", 0)),
                "current_raw": int(pick("current", 0)),
                "bus_voltage": int(pick("busVoltage", 0)),
                "temperature": int(pick("temperature", 0)),
                "grasped_flag": int(pick("grasped", 0)),
                "target_raw": target,
                "grasped_source": "getGripGrasped" if self.query_grasped else "OutStatus.grasped",
            }
        )
        if grabbed is not None:
            try:
                entry["grasped"] = int(grabbed)
            except (TypeError, ValueError):
                entry["errors"].append(f"getGripGrasped 非数值：{grabbed!r}")
        else:
            entry["grasped"] = entry["grasped_flag"]

        history = self._stall_hist.setdefault(spec.channel, _ChannelHistory())
        history.push(now, position)
        spread = history.span(now)
        entry["position_spread"] = spread
        arrived = target is not None and abs(position - target) <= ARRIVE_TOLERANCE_RAW
        entry["arrived"] = arrived

        # `status=3` 的官方语义是「**这一轮**没拿到有效数据」（读超时 / 退避窗口），
        # 不是持续故障。按 100 Hz 采样会频繁撞上乐博/O6 的刷新间隙（运动时约 50 ms、
        # 空闲约 200 ms），单次命中就报「链路异常」会满屏假警报。所以只有持续
        # ``LINK_ERROR_HOLD_S`` 以上才对外显示成 link_error，期间先记成 unknown。
        if raw_status == 3:
            since = self._ef_error_since.setdefault(spec.channel, now)
            error_age = now - since
        else:
            self._ef_error_since.pop(spec.channel, None)
            error_age = 0.0
        entry["error_age_s"] = round(error_age, 3)
        entry["motion_state"] = self._describe_ef_state(entry, arrived, spread, error_age)
        return entry

    @staticmethod
    def _describe_ef_state(
        entry: dict, arrived: bool, spread: int | None, error_age: float = 0.0
    ) -> str:
        """Map vendor fields to the state the page shows.

        乐博 LMG-90 到位后**仍可能保持 status=4（moving）**，这是固件已知行为
        （现场配置里 ``gripper_reset_require_idle=false`` 就是为它关掉的），所以
        「status=4」本身不能直接当运动看，必须结合目标行程一起判：

        * 离 ``OutCommand.position`` 不超过 5 个 raw 单位 → 已达位；
        * 未到位 + 闭合中 + 400 ms 内位置不变 → 卡阻候选（观测，不是厂商标志）。
        """
        status = entry.get("status_code")
        grasped = entry.get("grasped")
        if status == 3 or grasped == -1:
            if error_age >= LINK_ERROR_HOLD_S:
                return "link_error"
            return "unknown"
        if grasped == 1:
            return "grasped"
        if status == 4:
            if arrived:
                return "idle"
            if entry.get("closing") and spread is not None and spread < STALL_EPS_RAW:
                return "stalled"
            return "moving"
        if status == 2:
            return "idle"
        return "unknown"

    # ------------------------------------------------------------------
    # snapshot
    # ------------------------------------------------------------------

    def vision_hz(self) -> float:
        rates = [c.status.actual_fps for c in self._cameras.values() if c.status.actual_fps]
        return round(sum(rates) / len(rates), 1) if rates else 0.0

    def snapshot(self) -> dict:
        self._live["vision_hz"] = self.vision_hz()
        return {
            "connected": self._connected,
            "setup_error": self._setup_error,
            "ip": self.config.ip,
            "server_ts": round(time.time(), 3),
            "fast_period_ms": self.fast_period_ms,
            "vision_period_ms": self.vision_period_ms,
            "arms": self._live["arms"],
            "end_effectors": self._live["end_effectors"],
            "sys_state": self._live["sys_state"],
            "fast_hz": self._live["fast_hz"],
            "vision_hz": self._live["vision_hz"],
            "last_fast_ms": self._live["last_fast_ms"],
            "commands_per_cycle": self._live["commands_per_cycle"],
            "last_fast_ts": self._live["last_fast_ts"],
            "errors": self._live["errors"],
            "cameras": [c.info() for c in self._cameras.values()],
            "cameras_released": self._cameras_released,
            "arm_specs": [
                {
                    "name": a.name,
                    "gp": a.gp,
                    "teach_gpnum": a.teach_gpnum,
                    "pose_command": self._pose_command.get(a.name, a.resolved_pose_command()),
                    "force_command": a.resolved_force_command(),
                }
                for a in self.config.arms
            ],
        }

    # ------------------------------------------------------------------
    # camera access
    # ------------------------------------------------------------------

    def camera_frame(self, name: str) -> tuple[bytes | None, int, float]:
        camera = self._cameras.get(name)
        if camera is None:
            raise KeyError(f"未知相机 {name!r}")
        return camera.latest()
