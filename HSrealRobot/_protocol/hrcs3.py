#!/usr/bin/env python3
"""Huashu HRCS 3.0 command and ``Teach_Move`` integration.

This module is the single low-level implementation used by LeRobot.  It talks
to the HRCS 3.0 command service on TCP port 25000 and intentionally has no
dependency on the former HRC/hsc3 shared libraries.
"""

from __future__ import annotations

import json
import logging
import re
import socket
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


def _euler_zyx_deg_to_matrix(euler_deg: Sequence[float]) -> np.ndarray:
    """Convert controller-order [rz, ry, rx] degrees to a rotation matrix."""
    rz, ry, rx = np.deg2rad(np.asarray(euler_deg, dtype=np.float64))
    cz, sz = np.cos(rz), np.sin(rz)
    cy, sy = np.cos(ry), np.sin(ry)
    cx, sx = np.cos(rx), np.sin(rx)
    return np.array(
        [
            [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
            [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
            [-sy, cy * sx, cy * cx],
        ],
        dtype=np.float64,
    )


def _matrix_to_euler_zyx_deg(rotation: np.ndarray) -> np.ndarray:
    """Convert a rotation matrix to controller-order [rz, ry, rx] degrees."""
    rotation = np.asarray(rotation, dtype=np.float64)
    ry = np.arcsin(float(np.clip(-rotation[2, 0], -1.0, 1.0)))
    if abs(np.cos(ry)) > 1e-8:
        rx = np.arctan2(rotation[2, 1], rotation[2, 2])
        rz = np.arctan2(rotation[1, 0], rotation[0, 0])
    else:
        rx = np.arctan2(-rotation[1, 2], rotation[1, 1])
        rz = 0.0
    return np.rad2deg([rz, ry, rx])


class Hrcs3ProtocolError(RuntimeError):
    """Raised when an HRCS 3.0 response does not match the expected protocol."""


def parse_controller_value(response: str) -> Any:
    """Convert an HRCS 3.0 response payload to a Python value when possible."""
    value = response.strip()
    for _ in range(2):
        try:
            decoded = json.loads(value)
        except (json.JSONDecodeError, TypeError):
            break
        if not isinstance(decoded, str):
            return decoded
        value = decoded
    return value.replace('\\"', '"')


_FLOAT_PATTERN = re.compile(
    r"(?<![\w.])[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?(?![\w.])"
)
_VECTOR_VALUE_KEYS = ("data", "value", "values", "result", "force_torque", "forceTorque")
_FORCE_TORQUE_KEYS = (
    ("fx", "fy", "fz", "tx", "ty", "tz"),
    ("Fx", "Fy", "Fz", "Tx", "Ty", "Tz"),
    # HRCS mIneeForceData uses dF* for force and dM* (moment) for torque.
    ("dFx", "dFy", "dFz", "dMx", "dMy", "dMz"),
)


def _coerce_numeric_vector(value: Any, size: int) -> np.ndarray:
    """Normalize common HRCS scalar/vector response representations.

    In addition to JSON arrays, controller/firmware variants have been seen
    returning a named object, a nested ``data``/``value`` field, or a textual
    tuple such as ``{1, 2, 3, 4, 5, 6}``.  Keep this normalization here so all
    vector reads have identical validation.
    """
    if isinstance(value, Mapping):
        for keys in _FORCE_TORQUE_KEYS:
            if all(key in value for key in keys):
                value = [value[key] for key in keys]
                break
        else:
            for key in _VECTOR_VALUE_KEYS:
                if key in value:
                    return _coerce_numeric_vector(value[key], size)
            raise TypeError(f"对象中缺少向量字段：{tuple(value.keys())!r}")

    if isinstance(value, str):
        decoded = parse_controller_value(value)
        if not isinstance(decoded, str):
            return _coerce_numeric_vector(decoded, size)

        # Non-JSON HRCS responses may use (), {}, semicolons, or a name/value
        # wrapper. Only accept an exact number of scalars, avoiding accidental
        # truncation of a status code followed by a six-axis sample.
        tokens = _FLOAT_PATTERN.findall(decoded)
        if len(tokens) != size:
            raise ValueError(f"文本中需要 {size} 个数值，实际得到 {len(tokens)} 个")
        value = tokens

    vector = np.asarray(value, dtype=np.float64).reshape(-1)
    if vector.size < size:
        raise ValueError(f"向量长度需要至少 {size}，实际为 {vector.size}")
    vector = vector[:size]
    if not np.all(np.isfinite(vector)):
        raise ValueError("向量包含 NaN 或 Inf")
    return vector.copy()


class Hrcs3CommandClient:
    """Thread-safe client for the HRCS 3.0 ``#id:command%`` protocol."""

    def __init__(self, ip: str, port: int = 25000, timeout: float = 1.0) -> None:
        if not ip:
            raise ValueError("HRCS 3.0 控制器 IP 不能为空。")
        if not 1 <= int(port) <= 65535:
            raise ValueError("HRCS 3.0 命令端口必须在 1 到 65535 之间。")
        if float(timeout) <= 0.0:
            raise ValueError("HRCS 3.0 socket 超时必须为正数。")

        self.address = (ip, int(port))
        self.timeout = float(timeout)
        self.sock: socket.socket | None = None
        self._rx_buffer = b""
        self._message_id = 0
        self._lock = threading.RLock()

    @property
    def is_connected(self) -> bool:
        return self.sock is not None

    def connect(self) -> None:
        with self._lock:
            if self.sock is not None:
                raise RuntimeError("HRCS 3.0 命令连接已经建立。")
            sock = socket.create_connection(self.address, timeout=self.timeout)
            try:
                sock.settimeout(self.timeout)
            except Exception:
                sock.close()
                raise
            self.sock = sock
            self._rx_buffer = b""
            self._message_id = 0

    def close(self) -> None:
        with self._lock:
            sock, self.sock = self.sock, None
            self._rx_buffer = b""
            if sock is None:
                return
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            sock.close()

    def command(self, command: str) -> Any:
        """Execute a normal command and return its decoded payload."""
        with self._lock:
            self._message_id += 1
            return self._exchange(self._message_id, command)

    def send_realtime(self, command: str) -> Any:
        """Execute a real-time command using the controller's ``#0`` frame."""
        with self._lock:
            return self._exchange(0, command)

    def _exchange(self, message_id: int, command: str) -> Any:
        if self.sock is None:
            raise RuntimeError("尚未连接机器人 HRCS 3.0 命令端口。")
        if not isinstance(command, str) or not command.strip():
            raise ValueError("HRCS 3.0 命令不能为空。")
        if "%" in command:
            raise ValueError("HRCS 3.0 命令不能包含协议结束符 '%'。")

        self.sock.sendall(f"#{message_id}:{command}%".encode("utf-8"))
        response = self._read_response()
        colon = response.find(":")
        if colon >= 0:
            response = response[colon + 1 :]
        return parse_controller_value(response.rstrip("$%\r\n "))

    def _read_response(self) -> str:
        terminators = (b"$", b"%")
        while not any(marker in self._rx_buffer for marker in terminators):
            if self.sock is None:
                raise RuntimeError("机器人 HRCS 3.0 命令连接已关闭。")
            chunk = self.sock.recv(4096)
            if not chunk:
                self.close()
                raise ConnectionError("机器人关闭了 HRCS 3.0 命令连接。")
            self._rx_buffer += chunk
            if len(self._rx_buffer) > 1024 * 1024:
                self.close()
                raise Hrcs3ProtocolError("HRCS 3.0 响应超过 1 MiB，协议可能不同步。")

        indices = [self._rx_buffer.find(marker) for marker in terminators]
        end = min(index for index in indices if index >= 0)
        frame = self._rx_buffer[: end + 1]
        self._rx_buffer = self._rx_buffer[end + 1 :]
        return frame.decode("utf-8", errors="replace")

    def __enter__(self) -> Hrcs3CommandClient:
        self.connect()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class Hrcs3IoController:
    """HRCS 3.0 digital IO API from ``SocketCmd_二次开发接口`` section 4.5.

    Normal digital IO uses indexes 0..199 and system digital IO uses 0..7.
    Multi-point reads remove duplicate indexes and can reuse a short-lived
    cache. Multi-point writes can skip values that this process has already
    sent, which avoids unnecessary socket round trips in a control loop.
    """

    DIGITAL_IO_COUNT = 200
    SYSTEM_IO_COUNT = 8

    def __init__(self, client: Hrcs3CommandClient) -> None:
        self.command = client
        self._cache: dict[tuple[str, int], tuple[bool, float]] = {}

    @staticmethod
    def _validate_bool(value: bool | int, label: str) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, int) and value in (0, 1):
            return bool(value)
        raise ValueError(f"{label} 必须为 bool 或整数 0/1，收到 {value!r}。")

    @classmethod
    def _validate_index(cls, index: int, *, system: bool = False) -> int:
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError(f"IO 端口索引必须为整数，收到 {index!r}。")
        upper = cls.SYSTEM_IO_COUNT if system else cls.DIGITAL_IO_COUNT
        if not 0 <= index < upper:
            label = "系统数字 IO" if system else "数字 IO"
            raise ValueError(f"{label} 端口索引必须在 0~{upper - 1}，收到 {index}。")
        return index

    @staticmethod
    def _parse_bool(value: Any, action: str) -> bool:
        if isinstance(value, str):
            value = parse_controller_value(value)
        if isinstance(value, bool):
            return value
        if isinstance(value, int) and value in (0, 1):
            return bool(value)
        if isinstance(value, str) and value.strip().lower() in ("true", "false"):
            return value.strip().lower() == "true"
        raise Hrcs3ProtocolError(f"{action}返回值无效：{value!r}")

    def _get_bool(self, method: str, index: int, *, system: bool, max_age_s: float) -> bool:
        index = self._validate_index(index, system=system)
        if max_age_s < 0.0:
            raise ValueError("IO 缓存有效期 max_age_s 不能为负数。")
        cache_key = (method, index)
        cached = self._cache.get(cache_key)
        now = time.monotonic()
        if max_age_s > 0.0 and cached is not None and now - cached[1] <= max_age_s:
            return cached[0]

        value = self._parse_bool(self.command.command(f"rob.io.{method}({index})"), f"rob.io.{method}")
        self._cache[cache_key] = (value, now)
        return value

    def _set_bool(
        self,
        method: str,
        getter: str,
        index: int,
        value: bool | int,
        *,
        system: bool,
        skip_unchanged: bool,
    ) -> bool:
        index = self._validate_index(index, system=system)
        state = self._validate_bool(value, "IO 值")
        cache_key = (getter, index)
        cached = self._cache.get(cache_key)
        if skip_unchanged and cached is not None and cached[0] == state:
            return False

        literal = "true" if state else "false"
        result = self.command.command(f"rob.io.{method}({index},{literal})")
        if result != 0:
            raise RuntimeError(f"rob.io.{method}({index}, {literal}) 失败，控制器返回 {result!r}。")
        self._cache[cache_key] = (state, time.monotonic())
        return True

    def invalidate_cache(self) -> None:
        """Forget locally cached IO values after an external controller change."""
        self._cache.clear()

    def get_digital_input(self, index: int, *, max_age_s: float = 0.0) -> bool:
        return self._get_bool("getDin", index, system=False, max_age_s=max_age_s)

    def set_digital_input(self, index: int, value: bool | int, *, skip_unchanged: bool = False) -> bool:
        return self._set_bool("setDin", "getDin", index, value, system=False, skip_unchanged=skip_unchanged)

    def get_digital_input_real_mode(self, index: int, *, max_age_s: float = 0.0) -> bool:
        """Return ``True`` for a real input and ``False`` for a virtual input."""
        return self._get_bool("getDinMask", index, system=False, max_age_s=max_age_s)

    def set_digital_input_real_mode(
        self, index: int, real: bool | int, *, skip_unchanged: bool = False
    ) -> bool:
        return self._set_bool(
            "setDinMask", "getDinMask", index, real, system=False, skip_unchanged=skip_unchanged
        )

    def get_digital_output(self, index: int, *, max_age_s: float = 0.0) -> bool:
        return self._get_bool("getDout", index, system=False, max_age_s=max_age_s)

    def set_digital_output(self, index: int, value: bool | int, *, skip_unchanged: bool = False) -> bool:
        """Set one output; return ``False`` only when a cached duplicate is skipped."""
        return self._set_bool("setDout", "getDout", index, value, system=False, skip_unchanged=skip_unchanged)

    def get_digital_output_real_mode(self, index: int, *, max_age_s: float = 0.0) -> bool:
        """Return ``True`` for a real output and ``False`` for a virtual output."""
        return self._get_bool("getDoutMask", index, system=False, max_age_s=max_age_s)

    def set_digital_output_real_mode(
        self, index: int, real: bool | int, *, skip_unchanged: bool = False
    ) -> bool:
        return self._set_bool(
            "setDoutMask", "getDoutMask", index, real, system=False, skip_unchanged=skip_unchanged
        )

    def get_system_digital_input(self, index: int, *, max_age_s: float = 0.0) -> bool:
        return self._get_bool("getSDin", index, system=True, max_age_s=max_age_s)

    def set_system_digital_input(
        self, index: int, value: bool | int, *, skip_unchanged: bool = False
    ) -> bool:
        return self._set_bool("setSDin", "getSDin", index, value, system=True, skip_unchanged=skip_unchanged)

    def get_system_digital_output(self, index: int, *, max_age_s: float = 0.0) -> bool:
        return self._get_bool("getSDout", index, system=True, max_age_s=max_age_s)

    def set_system_digital_output(
        self, index: int, value: bool | int, *, skip_unchanged: bool = False
    ) -> bool:
        return self._set_bool(
            "setSDout", "getSDout", index, value, system=True, skip_unchanged=skip_unchanged
        )

    def get_digital_inputs(self, indexes: Sequence[int], *, max_age_s: float = 0.0) -> dict[int, bool]:
        """Read each distinct input once, preserving first-occurrence order."""
        return {index: self.get_digital_input(index, max_age_s=max_age_s) for index in dict.fromkeys(indexes)}

    def get_digital_outputs(self, indexes: Sequence[int], *, max_age_s: float = 0.0) -> dict[int, bool]:
        """Read each distinct output once, preserving first-occurrence order."""
        return {
            index: self.get_digital_output(index, max_age_s=max_age_s) for index in dict.fromkeys(indexes)
        }

    def set_digital_outputs(
        self, values: Mapping[int, bool | int], *, skip_unchanged: bool = True
    ) -> list[int]:
        """Set several outputs and return indexes for commands actually sent."""
        sent: list[int] = []
        for index, value in values.items():
            if self.set_digital_output(index, value, skip_unchanged=skip_unchanged):
                sent.append(index)
        return sent

    def set_exclusive_digital_output(
        self,
        active_index: int,
        inactive_index: int,
        *,
        skip_unchanged: bool = True,
    ) -> list[int]:
        """Safely switch a two-output actuator: turn the old side off first."""
        active_index = self._validate_index(active_index)
        inactive_index = self._validate_index(inactive_index)
        if active_index == inactive_index:
            raise ValueError("互斥数字输出的 active_index 和 inactive_index 不能相同。")
        sent: list[int] = []
        if self.set_digital_output(inactive_index, False, skip_unchanged=skip_unchanged):
            sent.append(inactive_index)
        if self.set_digital_output(active_index, True, skip_unchanged=skip_unchanged):
            sent.append(active_index)
        return sent


class Hrcs3TeachMoveController:
    """Manage one HRCS 3.0 NFS ``Teach_Move`` Cartesian control session."""

    def __init__(
        self,
        ip: str,
        *,
        command_port: int = 25000,
        socket_timeout: float = 1.0,
        gp: int = 0,
        teach_mode: int = 32,
        teach_gpnum: int | None = None,
        task_name: str = "lerobot_hs3",
        lr_register: int = 88,
        use_lr_register: bool = True,
        reset_timeout_s: float = 3.0,
        nfs_init_delay_s: float = 2.0,
        max_translation_mm: Sequence[float] = (300.0, 300.0, 300.0),
        max_rotation_deg: Sequence[float] = (30.0, 30.0, 30.0),
        enable_orientation: bool = False,
        client: Hrcs3CommandClient | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.ip = ip
        self.command_port = int(command_port)
        self.socket_timeout = float(socket_timeout)
        self.gp = int(gp)
        if isinstance(teach_mode, bool) or not isinstance(teach_mode, int) or teach_mode < 0:
            raise ValueError("teach_mode 必须为非负整数，具体含义以控制器文档为准")
        self.teach_mode = teach_mode
        if teach_gpnum is not None and (
            isinstance(teach_gpnum, bool) or not isinstance(teach_gpnum, int) or teach_gpnum <= 0
        ):
            raise ValueError("teach_gpnum 必须为正整数或 None")
        self.teach_gpnum = self.gp + 1 if teach_gpnum is None else teach_gpnum
        self.task_name = str(task_name)
        self.lr_register = int(lr_register)
        self.use_lr_register = bool(use_lr_register)
        self.reset_timeout_s = float(reset_timeout_s)
        self.nfs_init_delay_s = float(nfs_init_delay_s)
        self.max_translation_mm = np.asarray(max_translation_mm, dtype=np.float64)
        self.enable_orientation = enable_orientation
        self.max_rotation_deg = np.asarray(max_rotation_deg, dtype=np.float64)
        self.command = client or Hrcs3CommandClient(ip, command_port, socket_timeout)
        self.io = Hrcs3IoController(self.command)
        self._sleep = sleep
        self.start_pose: np.ndarray | None = None
        self._enabled = False
        self._nfs_initialized = False
        self._validate_config()

    @property
    def is_connected(self) -> bool:
        return self.command.is_connected

    @property
    def is_ready(self) -> bool:
        return self.is_connected and self._enabled and self._nfs_initialized and self.start_pose is not None

    @property
    def effective_lr_register(self) -> int:
        # Teach_Move uses REG as the group-zero base and selects the active
        # group with GPNUM. Keep the register selection consistent with the
        # vendor demo: GP0 -> REG, GP1 -> REG+1, etc.
        # 聪 LR寄存器起始位置位LR 88,再根据轴组编号往上加
        return self.lr_register + self.gp

    def _validate_config(self) -> None:
        if self.gp not in range(4):
            raise ValueError("gp 必须在 0 到 3 之间。")
        if not re.fullmatch(r"[A-Za-z0-9_]+", self.task_name):
            raise ValueError("task_name 只能包含字母、数字和下划线。")
        if self.lr_register < 1:
            raise ValueError("lr_register 必须至少为 1。")
        if self.reset_timeout_s <= 0.0 or self.nfs_init_delay_s < 0.0:
            raise ValueError("复位超时必须为正数，NFS 初始化延时不能为负数。")
        if self.max_translation_mm.shape != (3,) or np.any(self.max_translation_mm <= 0.0):
            raise ValueError("max_translation_mm 必须包含三个正数。")
        if self.max_rotation_deg.shape != (3,) or np.any(self.max_rotation_deg <= 0.0):
            raise ValueError("max_rotation_deg 必须包含三个正数。")

    def connect(self) -> np.ndarray:
        """Connect, enable the robot and start the NFS ``Teach_Move`` task."""
        if self.is_connected:
            raise RuntimeError("HRCS 3.0 Teach_Move 控制器已经连接。")
        self.command.connect()
        try:
            self._prepare_robot()
            self.start_pose = self.get_cartesian_position()
            logger.info("Teach_Move 启动基准位姿 XYZ/RzRyRx：%s", np.round(self.start_pose, 3).tolist())
            if self.use_lr_register:
                self.set_relative_pose(np.zeros(6, dtype=np.float64))
            self._start_teach_move()
        except Exception:
            self.close(raise_on_error=False)
            raise
        return self.start_pose.copy()

    def _prepare_robot(self) -> None:
        initial_state = self.get_system_state()
        if initial_state != 0:
            logger.warning("检测到机器人报警，sysState=%d；尝试执行 reset()", initial_state)

        self.expect_success(
            f'rob.executor.nfsDeinit("{self.task_name}")',
            "清理同名 NFS 任务",
            success_values=(0, 1),
        )
        self.expect_success("reset()", "复位机器人", success_values=(0, "void"))
        self._wait_until_alarm_cleared()
        # Set cleanup flags before sending state-changing commands. If the
        # controller executes a command but returns an unexpected payload, the
        # error path will still request NFS deinit/robot disable.
        self._enabled = True
        self.expect_success(f"rob.mot.setEn({self.gp},1)", "使能机器人")
        self._sleep(0.2)
        self._nfs_initialized = True
        self.expect_success(
            f'rob.executor.nfsInit("{self.task_name}","{self.gp}")',
            "初始化 NFS 任务",
            success_values=(1,),
        )
        self._sleep(self.nfs_init_delay_s)
        self.expect_success(
            f'rob.executor.nfsStart("{self.task_name}")',
            "启动 NFS 任务",
            success_values=("void",),
        )
        self._sleep(0.1)

    def _start_teach_move(self) -> None:
        register = self.lr_register if self.use_lr_register else -1
        instruction = (
            f"Teach_Move REG = {register} "
            f"GPNUM = {self.teach_gpnum} "
            f"MODE = {self.teach_mode} HOLD = TRUE STATUS = IR[1], DI[1] = ON"
        )
        self.expect_realtime_success(
            f'rob.executor.nfsAddIns("{self.task_name}","{instruction}")',
            "启动 Teach_Move 指令",
            success_values=(1,),
        )
        logger.info(
            "Teach_Move 已启动：task=%s, GP=%d (GPNUM=%d), source=%s, REG=%d",
            self.task_name,
            self.gp,
            self.teach_gpnum,
            "LR" if self.use_lr_register else "UDP InPos",
            register,
        )
        self._sleep(0.1)

    def suspend_teach_move(self) -> None:
        """Stop the persistent Teach_Move task before a direct motion."""
        if not self.is_ready:
            raise RuntimeError("Teach_Move 会话未就绪，无法切换到直线复位。")
        self.expect_success(
            f'rob.executor.nfsDeinit("{self.task_name}")',
            "暂停 Teach_Move 以执行直线复位",
            success_values=(0, 1),
        )
        self._nfs_initialized = False
        self._sleep(0.1)

    def move_to_point_linear(self, target_pose: Sequence[float]) -> None:
        """Execute an absolute Cartesian linear move (``imovetype=1``)."""
        if not self.is_connected or not self._enabled:
            raise RuntimeError("机器人未连接或未使能，无法执行直线复位。")
        if self._nfs_initialized:
            raise RuntimeError("Teach_Move 仍在运行，拒绝并发执行直线复位。")
        target = self._validate_pose(target_pose, "直线运动目标位姿")
        position = {
            "bisJoint": False,
            "iToolNum": -1,
            "iWorkNum": -1,
            "iConfig": 0,
            "Apos": target.astype(float).tolist() + [0.0, 0.0, 0.0],
        }
        payload = json.dumps(position, ensure_ascii=False, separators=(",", ":"))
        self.expect_success(
            f"rob.mot.moveToPoint({self.gp},{payload},1)",
            "执行笛卡尔直线复位",
            success_values=(0,),
        )

    def stop_direct_motion(self) -> None:
        """Stop an active direct move before restoring Teach_Move."""
        self.expect_success(
            f"rob.mot.stopMove({self.gp})",
            "停止直线复位运动",
            success_values=(0,),
        )

    def resume_teach_move(self) -> np.ndarray:
        """Restart Teach_Move and use the current pose as its new origin."""
        if not self.is_connected or not self._enabled:
            raise RuntimeError("机器人未连接或未使能，无法恢复 Teach_Move。")
        if self._nfs_initialized:
            raise RuntimeError("Teach_Move 已经在运行。")

        self._nfs_initialized = True
        self.expect_success(
            f'rob.executor.nfsInit("{self.task_name}","{self.gp}")',
            "直线复位后重新初始化 NFS 任务",
            success_values=(1,),
        )
        self._sleep(self.nfs_init_delay_s)
        self.expect_success(
            f'rob.executor.nfsStart("{self.task_name}")',
            "直线复位后重新启动 NFS 任务",
            success_values=("void",),
        )
        self._sleep(0.1)
        self.start_pose = self.get_cartesian_position()
        if self.use_lr_register:
            self.set_relative_pose(np.zeros(6, dtype=np.float64))
        self._start_teach_move()
        logger.info(
            "直线复位完成，Teach_Move 新基准位姿：%s",
            np.round(self.start_pose, 3).tolist(),
        )
        return self.start_pose.copy()

    def get_system_state(self) -> int:
        value = self.command.command("sysState()")
        try:
            return int(value)
        except (TypeError, ValueError) as exc:
            raise Hrcs3ProtocolError(f"无法解析机器人状态：{value!r}") from exc

    def check_system_state(self) -> None:
        state = self.get_system_state()
        if state != 0:
            raise RuntimeError(f"机器人当前存在报警，sysState={state}。")

    def _wait_until_alarm_cleared(self) -> None:
        deadline = time.monotonic() + self.reset_timeout_s
        while True:
            state = self.get_system_state()
            if state == 0:
                return
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"执行 reset() 后报警仍未清除，sysState={state}。"
                    "请在示教器上检查急停、保护门、碰撞和伺服状态。"
                )
            self._sleep(0.1)

    def get_cartesian_position(self) -> np.ndarray:
        return self.read_vector(f"rob.mot.getLocData({self.gp})", 6, "当前笛卡尔位姿").astype(np.float64)

    def get_force_torque(self, command: str) -> np.ndarray:
        return self.read_vector(command, 6, "力/力矩数据").astype(np.float32)

    def read_vector(self, command: str, size: int, label: str) -> np.ndarray:
        value = self.command.command(command)
        try:
            return _coerce_numeric_vector(value, size)
        except (TypeError, ValueError, OverflowError) as exc:
            raise Hrcs3ProtocolError(f"无法解析{label}：{value!r}") from exc

    def relative_pose_for_target(self, target_pose: Sequence[float]) -> np.ndarray:
        """Validate a target and return its relative XYZ pose without sending it."""
        if not self.is_ready or self.start_pose is None:
            raise RuntimeError("HRCS 3.0 Teach_Move 会话尚未就绪。")
        target = self._validate_pose(target_pose, "目标位姿")
        base_translation = target[:3] - self.start_pose[:3]
        if np.any(np.abs(base_translation) > self.max_translation_mm + 1e-9):
            raise ValueError(
                f"目标超过启动位姿附近的基坐标 XYZ 限位：{base_translation.tolist()} mm；"
                f"限位={self.max_translation_mm.tolist()} mm"
            )
        relative = np.zeros(6, dtype=np.float64)
        relative[:3] = base_translation
        if self.enable_orientation:
            target_rotation = _euler_zyx_deg_to_matrix(target[3:6])
            start_rotation = _euler_zyx_deg_to_matrix(self.start_pose[3:6])
            relative[3:6] = _matrix_to_euler_zyx_deg(target_rotation @ start_rotation.T)
            if np.any(np.abs(relative[3:6]) > self.max_rotation_deg + 1e-9):
                raise ValueError("Orientation target exceeds the Teach_Move start-pose rotation limits")
        return relative

    def set_target_pose(self, target_pose: Sequence[float]) -> np.ndarray:
        """Write a bounded target through the existing relative LR channel."""
        relative = self.relative_pose_for_target(target_pose)
        self.set_relative_pose(relative)
        return relative

    def set_relative_pose(self, relative_pose: Sequence[float]) -> None:
        relative = self._validate_pose(relative_pose, "LR 相对位姿")
        if not self.enable_orientation:
            # Legacy XYZ control continues to ignore rotation components.
            relative[3:6] = 0.0
        elif np.any(np.abs(relative[3:6]) > self.max_rotation_deg + 1e-9):
            raise ValueError("Relative LR orientation exceeds configured rotation limits")
        data = ",".join(self._format_number(value) for value in relative.tolist() + [0.0, 0.0, 0.0])
        command = (
            f"rob.var.setLR({self.effective_lr_register},"
            f'{{"gp":{self.gp},"ut":-1,"uf":-1,"cfg":0,"data":[{data}]}})'
        )
        self.expect_realtime_success(
            command,
            "下发 LR 相对位姿",
            success_values=(0, 1, "void"),
        )

    def execute_optional_command(self, command: str | None, action: str) -> bool:
        """Execute a configured HRCS 3.0 command, returning ``False`` when unset."""
        if command is None or not command.strip():
            return False
        result = self.command.command(command)
        if result not in (0, 1, "void"):
            raise RuntimeError(f"{action}失败，控制器返回 {result!r}。")
        return True

    def expect_success(
        self,
        command: str,
        action: str,
        success_values: Sequence[object] = (0,),
    ) -> Any:
        result = self.command.command(command)
        if result not in success_values:
            expected = "/".join(str(value) for value in success_values)
            raise RuntimeError(f"{action}失败，控制器返回 {result!r}（期望 {expected}）。")
        return result

    def expect_realtime_success(
        self,
        command: str,
        action: str,
        success_values: Sequence[object],
    ) -> Any:
        result = self.command.send_realtime(command)
        if result not in success_values:
            expected = "/".join(str(value) for value in success_values)
            raise RuntimeError(f"{action}失败，控制器返回 {result!r}（期望 {expected}）。")
        return result

    def close(self, *, raise_on_error: bool = False, keep_enabled: bool = False) -> bool:
        """Stop the task; optionally retain enable only after confirmed task cleanup."""
        errors: list[Exception] = []
        if keep_enabled and (self._nfs_initialized or self._enabled) and not self.command.is_connected:
            errors.append(RuntimeError("命令连接已断开，无法确认停止/使能状态"))
        if self._nfs_initialized and self.command.is_connected:
            try:
                result = self.command.command(f'rob.executor.nfsDeinit("{self.task_name}")')
                if keep_enabled and result not in (0, 1, "void"):
                    raise RuntimeError(f"停止 NFS 任务未确认成功：{result!r}")
            except Exception as exc:
                errors.append(exc)
                logger.error("停止 NFS 任务失败：%s", exc)
        self._nfs_initialized = False

        kept_enabled = bool(keep_enabled and self._enabled and self.command.is_connected and not errors)
        if self._enabled and self.command.is_connected and not kept_enabled:
            try:
                self.command.command(f"rob.mot.setEn({self.gp},0)")
            except Exception as exc:
                errors.append(exc)
                logger.error("机器人失能失败，请在示教器上确认：%s", exc)
        self._enabled = False
        self.start_pose = None
        self.command.close()
        if errors and raise_on_error:
            raise RuntimeError("HRCS 3.0 会话清理失败。") from errors[0]
        return kept_enabled

    @staticmethod
    def normalize_angle_deg(angle: float) -> float:
        return (float(angle) + 180.0) % 360.0 - 180.0

    @staticmethod
    def _validate_pose(pose: Sequence[float], label: str) -> np.ndarray:
        try:
            vector = np.asarray(pose, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label}无法解析：{pose!r}") from exc
        if vector.size != 6 or not np.all(np.isfinite(vector)):
            raise ValueError(f"{label}必须包含 6 个有限数值：{pose!r}")
        return vector.copy()

    @staticmethod
    def _format_number(value: float) -> str:
        text = f"{float(value):.9f}".rstrip("0")
        if text.endswith("."):
            text += "0"
        return "0.0" if text in ("", "-0.0") else text


__all__ = [
    "Hrcs3CommandClient",
    "Hrcs3IoController",
    "Hrcs3ProtocolError",
    "Hrcs3TeachMoveController",
    "parse_controller_value",
]
