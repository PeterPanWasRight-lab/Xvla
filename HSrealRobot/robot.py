"""Standalone HS (HRCS 3.0) Cartesian robot hardware interface.

Stripped from lerobot robots/hs_robot/hs_robot.py with the framework glue
removed:

- no ``Robot`` base class / ``PolicyFeature`` / camera factory;
- plain exceptions instead of ``lerobot.utils.errors``;
- math helpers imported from the bundled ``pose_control`` module;
- added ``get_joints()`` (``rob.mot.getJntData``, verified on the real
  controller) and ``tare_force_torque()``.

Everything else — TCP/UDP dual data plane, Teach_Move safety limits, staged
reset, force filtering chain, gripper IO — keeps the original behaviour and
units (mm + degrees, ZYX Euler, rotvec radians on rotation deltas).
"""

from __future__ import annotations

import logging
import re
import time
from functools import cached_property
from threading import Event, Lock, Thread
from typing import Any

import numpy as np

from .config import HsRobotConfig
from ._geometry import (
    ORIENTATION_AXES,
    apply_base_frame_rotvec_to_euler,
    cartesian_action_limits,
    cartesian_action_names,
)
from ._protocol.hrcs3 import Hrcs3ProtocolError, Hrcs3TeachMoveController
from ._protocol.hrcs3_udp import (
    DOUBLE_SIZE,
    TPDATA_SIZE,
    DistUpdateResponse,
    Hrcs3DistUdpClient,
    pack_inpos,
    unpack_double_vector,
    unpack_tpdata,
)

logger = logging.getLogger(__name__)


class DeviceNotConnectedError(RuntimeError):
    pass


class DeviceAlreadyConnectedError(RuntimeError):
    pass


def _wrap_euler_deg(euler_deg: list[float] | np.ndarray) -> list[float]:
    euler = np.asarray(euler_deg, dtype=np.float64)
    return ((euler + 180.0) % 360.0 - 180.0).astype(np.float64).tolist()


def _normalize_pose6(pose: list[float] | np.ndarray) -> list[float]:
    values = list(pose)
    if len(values) < 6:
        values.extend([0.0] * (6 - len(values)))
    result = [float(value) for value in values[:6]]
    if not np.all(np.isfinite(result)):
        raise ValueError(f"位姿包含非有限值：{result!r}")
    return result


class HsRobotHardware:
    """Huashu 3.0 Cartesian robot interface, independent of LeRobot."""

    def __init__(self, config: HsRobotConfig):
        self.config = config
        self.ip = config.ip
        self.command_port = int(config.command_port)
        self.data_channel_mode = str(config.data_channel_mode).lower()
        self.feedback_channel_mode = str(config.feedback_channel_mode).lower()
        self.dist_port = int(config.dist_port)
        self.dist_client_id = int(config.dist_client_id)
        self.dist_channel_id = int(config.dist_channel_id)
        self.dist_channel_bufsize = int(config.dist_channel_bufsize)
        self.dist_ref_engine = str(config.dist_ref_engine)
        self.dist_tx_channels = tuple(config.dist_tx_channels)
        self.dist_rx_channels = tuple(config.dist_rx_channels)
        self.dist_pose_value_indices = tuple(int(i) for i in config.dist_pose_value_indices)
        self.dist_force_value_indices = tuple(int(i) for i in config.dist_force_value_indices)
        self.dist_udp_timeout = float(config.dist_udp_timeout)
        self.dist_stream_period_s = float(config.dist_stream_period_s)
        self.dist_stream_low_buffer_extra_s = float(config.dist_stream_low_buffer_extra_s)
        self.control_mode = int(config.control_mode)
        self.gp = int(config.gp)
        self.task_name = str(config.task_name)
        self.lr_register = int(config.lr_register)
        self.socket_timeout = float(config.socket_timeout)
        self.reset_timeout_s = float(config.reset_timeout_s)
        self.nfs_init_delay_s = float(config.nfs_init_delay_s)
        self.state_check_hz = float(config.state_check_hz)
        self.skip_redundant_lr_writes = bool(config.skip_redundant_lr_writes)
        self.detailed_timing = bool(config.detailed_timing)
        self.motion_timeout_s = float(config.motion_timeout_s)
        self.reset_retreat_xyz_mm = np.asarray(config.reset_retreat_xyz_mm, dtype=np.float64)
        if self.reset_retreat_xyz_mm.shape != (3,) or not np.all(np.isfinite(self.reset_retreat_xyz_mm)):
            raise ValueError("reset_retreat_xyz_mm 必须包含三个有限数值 [X, Y, Z]。")
        legacy_retreat_z_mm = float(config.reset_retreat_z_mm)
        if np.allclose(self.reset_retreat_xyz_mm, 0.0) and legacy_retreat_z_mm != 0.0:
            self.reset_retreat_xyz_mm[2] = legacy_retreat_z_mm
        self.reset_step_period_s = float(config.reset_step_period_s)
        self.reset_rotation_step_deg = float(config.reset_rotation_step_deg)
        self.reset_settle_time_s = float(config.reset_settle_time_s)
        self.reset_preserve_orientation = bool(config.reset_preserve_orientation)
        self.reset_max_delta_mm = float(config.reset_max_delta_mm)
        self.position_tolerance_mm = float(config.position_tolerance_mm)
        self.rotation_tolerance_deg = float(config.rotation_tolerance_deg)
        self.max_delta_mm = float(config.max_delta_mm)
        self.max_translation_mm = np.asarray(config.max_translation_mm, dtype=np.float64)
        self.max_rotation_deg = np.asarray(config.max_rotation_deg, dtype=np.float64)
        self.euler_convention = str(config.euler_convention).upper()
        self._validate_config()

        self.controller = Hrcs3TeachMoveController(
            self.ip,
            command_port=self.command_port,
            socket_timeout=self.socket_timeout,
            gp=self.gp,
            teach_mode=config.teach_mode,
            teach_gpnum=config.teach_gpnum,
            task_name=self.task_name,
            lr_register=self.lr_register,
            use_lr_register=self.data_channel_mode != "udp",
            reset_timeout_s=self.reset_timeout_s,
            nfs_init_delay_s=self.nfs_init_delay_s,
            max_translation_mm=self.max_translation_mm,
            max_rotation_deg=self.max_rotation_deg,
            enable_orientation=bool(config.orientation_axes),
        )
        # ``command`` exposes controller-specific reads. Motion must go
        # through ``controller`` so Teach_Move safety limits stay active.
        self.command = self.controller.command
        self.io = self.controller.io

        self.force_sensor_enabled = bool(config.add_force_torque_to_observation)
        self.force_data_command = str(config.force_data_command)
        self.gripper_open_command = config.gripper_open_command
        self.gripper_close_command = config.gripper_close_command
        self.gripper_open_io_port = config.gripper_open_io_port
        self.gripper_close_io_port = config.gripper_io_port
        self.gripper_use_real_outputs = bool(config.gripper_use_real_outputs)
        self._last_force_torque = np.zeros(6, dtype=np.float32)
        self._force_torque_parse_errors = 0
        self._force_torque_filter_initialized = False
        self._force_torque_axis_mapping = np.asarray(config.force_torque_axis_mapping, dtype=np.int64)
        self._force_torque_axis_inversion = np.asarray(config.force_torque_axis_inversion, dtype=np.float32)
        self._force_torque_bias = np.asarray(config.force_torque_bias, dtype=np.float32)
        self._force_torque_max_abs = np.asarray(config.force_torque_max_abs, dtype=np.float32)
        self._force_torque_filter_alpha = float(config.force_torque_filter_alpha)
        if sorted(self._force_torque_axis_mapping.tolist()) != list(range(6)):
            raise ValueError("force_torque_axis_mapping 必须是 0~5 的排列。")
        if not np.all(np.isin(self._force_torque_axis_inversion, (-1.0, 1.0))):
            raise ValueError("force_torque_axis_inversion 只能包含 -1 或 1。")
        if not 0.0 < self._force_torque_filter_alpha <= 1.0:
            raise ValueError("force_torque_filter_alpha 必须在 (0, 1] 范围内。")
        if np.any(self._force_torque_max_abs <= 0.0):
            raise ValueError("force_torque_max_abs 必须全部为正数。")

        self.workspace_limits = dict(config.workspace_limits)
        for axis in ("x", "y", "z", "rz", "ry", "rx"):
            lower = float(self.workspace_limits[f"{axis}_min"])
            upper = float(self.workspace_limits[f"{axis}_max"])
            if lower >= upper:
                raise ValueError(f"workspace_limits.{axis}_min 必须小于 {axis}_max。")
            self.workspace_limits[f"{axis}_min"] = lower
            self.workspace_limits[f"{axis}_max"] = upper

        gripper_closed = 1.0 if bool(config.fixed_gripper_closed) else 0.0
        self.robot_feedback_loc_state = np.zeros(7, dtype=np.float32)
        self.robot_feedback_loc_state[6] = gripper_closed
        self._cached_target_position: list[float] | None = None
        self._cached_target_pose_base: list[float] | None = None
        self._last_sent_target_pose_base: np.ndarray | None = None
        self._nfs_start_pose: np.ndarray | None = None
        self._is_connected = False
        self._last_state_check = 0.0
        self._nonzero_action_count = 0
        self._action_count = 0
        self._observation_count = 0
        self._last_action_timing: dict[str, float] = {}
        self._last_udp_timing: dict[str, float] = {}
        self._dist_udp: Hrcs3DistUdpClient | None = None
        self._last_dist_free_buffer: int | None = None
        self._dist_udp_send_count = 0
        self._dist_udp_nonzero_logged = False
        self._udp_stream_target = np.zeros(6, dtype=np.float64)
        self._udp_stream_target_lock = Lock()
        self._udp_stream_stop_event = Event()
        self._udp_stream_thread: Thread | None = None
        self._udp_stream_error: BaseException | None = None
        self._udp_buffer_empty_since: float | None = None
        self._udp_last_buffer_warning_time = 0.0
        self._udp_last_status_log_time = 0.0
        self._udp_feedback_pose = np.zeros(6, dtype=np.float64)
        self._udp_feedback_pose_raw = np.zeros(9, dtype=np.float64)
        self._udp_feedback_pose_metadata: tuple[bool, int, int, int] | None = None
        self._udp_feedback_pose_valid = False
        self._udp_feedback_force_torque = np.zeros(6, dtype=np.float32)
        self._udp_feedback_force_valid = False
        self._last_udp_time_error_us: int | None = None
        self._udp_feedback_update_count = 0
        self._udp_pose_diagnostics_logged = False
        self._udp_force_diagnostics_logged = False
        self._udp_pose_reference_checked = False

        logger.info(
            "HsRobotHardware initialized: %s:%d, GP=%d, task=%s, LR=%d, data=%s",
            self.ip,
            self.command_port,
            self.gp,
            self.task_name,
            self.lr_register,
            self.data_channel_mode,
        )

    # ------------------------------------------------------------------
    # Config & features
    # ------------------------------------------------------------------

    def _validate_config(self) -> None:
        cartesian_action_limits(1.0, self.config.orientation_axes, self.config.max_delta_rotation_deg)
        if self.euler_convention != "ZYX":
            raise ValueError("HRCS 3.0 位姿转换当前仅支持 euler_convention='ZYX'。")
        if self.gp not in range(4):
            raise ValueError("gp 必须在 0 到 3 之间。")
        if self.data_channel_mode not in {"tcp", "udp"}:
            raise ValueError("data_channel_mode 必须是 'tcp' 或 'udp'。")
        if self.feedback_channel_mode not in {"tcp", "udp"}:
            raise ValueError("feedback_channel_mode 必须是 'tcp' 或 'udp'。")
        if not 1 <= self.dist_port <= 65535:
            raise ValueError("dist_port 必须在 1 到 65535 范围内。")
        if self.dist_channel_bufsize <= 0:
            raise ValueError("dist_channel_bufsize 必须为正数。")
        if self.dist_udp_timeout <= 0.0:
            raise ValueError("dist_udp_timeout 必须为正数。")
        if self.dist_stream_period_s <= 0.0 or self.dist_stream_low_buffer_extra_s < 0.0:
            raise ValueError("Dist UDP 流周期必须为正数，低缓冲补偿不能为负数。")
        if not self.dist_tx_channels or any(not isinstance(c, str) or not c.strip() for c in self.dist_tx_channels):
            raise ValueError("dist_tx_channels 必须包含至少一个非空通道名。")
        if (not self.dist_rx_channels and self.feedback_channel_mode == "udp") or any(
            not isinstance(c, str) or not c.strip() for c in self.dist_rx_channels
        ):
            raise ValueError("dist_rx_channels 必须包含至少一个非空通道名。")
        for name, indices in (
            ("dist_pose_value_indices", self.dist_pose_value_indices),
            ("dist_force_value_indices", self.dist_force_value_indices),
        ):
            if len(indices) != 6 or len(set(indices)) != 6 or any(index < 0 or index >= 9 for index in indices):
                raise ValueError(f"{name} 必须是 9 个 TpData 值中的 6 个不同索引。")
        if not re.fullmatch(r"[A-Za-z0-9_]+", self.task_name):
            raise ValueError("task_name 只能包含字母、数字和下划线。")
        if self.lr_register < 1:
            raise ValueError("lr_register 必须至少为 1。")
        if (
            self.command_port <= 0
            or self.socket_timeout <= 0.0
            or self.reset_timeout_s <= 0.0
            or self.state_check_hz <= 0.0
        ):
            raise ValueError("3.0 命令端口、复位超时和状态检查频率必须为正数。")
        if (
            self.nfs_init_delay_s < 0.0
            or self.motion_timeout_s <= 0.0
            or self.position_tolerance_mm <= 0.0
            or self.rotation_tolerance_deg <= 0.0
            or self.max_delta_mm <= 0.0
            or self.reset_max_delta_mm <= 0.0
            or self.reset_step_period_s <= 0.0
            or self.reset_rotation_step_deg <= 0.0
            or self.reset_settle_time_s < 0.0
        ):
            raise ValueError("NFS 延时、运动超时、到位容差或复位插补配置无效。")
        if self.max_translation_mm.shape != (3,) or np.any(self.max_translation_mm <= 0.0):
            raise ValueError("max_translation_mm 必须包含三个正数。")
        if self.max_rotation_deg.shape != (3,) or np.any(self.max_rotation_deg <= 0.0):
            raise ValueError("max_rotation_deg 必须包含三个正数。")

    @property
    def is_connected(self) -> bool:
        return self._is_connected

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        """键 → 类型/形状。``force_torque`` 固定 (6,)；无相机键。"""
        features: dict[str, type | tuple] = {f"loc_{index}.pos": float for index in range(6)}
        features["gripper.pos"] = float
        features["force_torque"] = (6,)
        return features

    @cached_property
    def action_features(self) -> dict[str, type]:
        return {name: float for name in cartesian_action_names(self.config.orientation_axes)}

    def _log_timing(self, label: str, timing: dict[str, float]) -> None:
        if not self.detailed_timing:
            return
        detail = " ".join(f"{key}={value:.3f}ms" for key, value in timing.items())
        logger.info("HS_TIMING %s %s", label, detail)

    # ------------------------------------------------------------------
    # Connection lifecycle
    # ------------------------------------------------------------------

    def connect(self) -> None:
        """连接控制器、使能并启动 NFS Teach_Move 任务。"""
        if self._is_connected:
            raise DeviceAlreadyConnectedError(f"{self!r} is already connected")

        connect_start = time.perf_counter()
        connect_timing: dict[str, float] = {}
        self._udp_feedback_pose_valid = False
        self._udp_feedback_force_valid = False
        self._udp_pose_diagnostics_logged = False
        self._udp_force_diagnostics_logged = False
        self._udp_pose_reference_checked = False
        try:
            # 先复位/使能/启动 NFS，再建 Dist UDP：reset()/nfsDeinit() 可能
            # 清理控制器侧实时数据会话，顺序颠倒会收到无效会话反馈。
            started = time.perf_counter()
            start_pose = self.controller.connect()
            connect_timing["teach_move_connect_ms"] = (time.perf_counter() - started) * 1e3
            self._nfs_start_pose = start_pose.copy()
            self._set_cartesian_cache_from_base_pose(start_pose)
            if self.data_channel_mode == "udp":
                # 仅作 UDP 首帧前的缓存；校验通过前不得当作真实反馈使用。
                self._udp_feedback_pose = start_pose.copy()
                self._udp_feedback_pose_valid = False
                started = time.perf_counter()
                self._connect_dist_udp()
                connect_timing["dist_udp_setup_call_ms"] = (time.perf_counter() - started) * 1e3
                started = time.perf_counter()
                initial_relative = np.zeros(6, dtype=np.float64)
                self._send_udp_inpos_once(initial_relative)
                connect_timing["udp_zero_inpos_ms"] = (time.perf_counter() - started) * 1e3
                started = time.perf_counter()
                self._validate_udp_pose_against_tcp_start()
                connect_timing["udp_pose_reference_check_ms"] = (time.perf_counter() - started) * 1e3
                started = time.perf_counter()
                self._start_udp_stream(initial_relative)
                connect_timing["udp_stream_start_ms"] = (time.perf_counter() - started) * 1e3
            started = time.perf_counter()
            self._prepare_gripper_io()
            connect_timing["gripper_prepare_ms"] = (time.perf_counter() - started) * 1e3
            if bool(self.config.fixed_gripper_closed):
                started = time.perf_counter()
                self.set_gripper(closed=True)
                connect_timing["gripper_set_initial_ms"] = (time.perf_counter() - started) * 1e3
            if self.data_channel_mode == "udp":
                self._raise_udp_stream_error()
        except BaseException as exc:
            connect_timing["connect_failed_total_ms"] = (time.perf_counter() - connect_start) * 1e3
            self._log_timing("connect_failed", connect_timing)
            logger.error(
                "HsRobotHardware 连接失败，已停止 Teach_Move 并清理资源：%s: %s",
                type(exc).__name__,
                exc,
                exc_info=True,
            )
            self._cleanup_controller()
            raise

        self._is_connected = True
        connect_timing["connect_total_ms"] = (time.perf_counter() - connect_start) * 1e3
        self._log_timing("connect", connect_timing)
        logger.info("HsRobotHardware 3.0 connected; Teach_Move is active")

    def _get_robot_state(self) -> int:
        return self.controller.get_system_state()

    def _check_robot_state_if_due(self) -> None:
        now = time.monotonic()
        if now - self._last_state_check < 1.0 / self.state_check_hz:
            return
        state = self._get_robot_state()
        self._last_state_check = now
        if state != 0:
            raise RuntimeError(f"机器人当前存在报警，sysState={state}。")

    def _get_current_pose(self) -> np.ndarray:
        if self.data_channel_mode == "udp":
            self._raise_udp_stream_error()
            if self.feedback_channel_mode == "udp":
                if not self._udp_feedback_pose_valid:
                    raise RuntimeError("尚未收到 UDP 位姿反馈，不能读取机器人位姿")
                return self._udp_feedback_pose.copy()
        return self.controller.get_cartesian_position()

    def _send_relative_pose(self, relative_pose: list[float] | np.ndarray) -> None:
        if self.data_channel_mode == "udp":
            self._set_udp_stream_target(relative_pose)
        else:
            self.controller.set_relative_pose(relative_pose)

    def _set_cartesian_cache_from_base_pose(self, base_pose: list[float] | np.ndarray) -> list[float]:
        base_pose = _normalize_pose6(base_pose)
        self._cached_target_pose_base = list(base_pose)
        self._cached_target_position = list(base_pose)
        self.robot_feedback_loc_state[:6] = base_pose
        return list(base_pose)

    def _clip_base_cartesian_pose(self, base_pose: list[float] | np.ndarray) -> list[float]:
        pose = _normalize_pose6(base_pose)
        pose[0] = float(np.clip(pose[0], self.workspace_limits["x_min"], self.workspace_limits["x_max"]))
        pose[1] = float(np.clip(pose[1], self.workspace_limits["y_min"], self.workspace_limits["y_max"]))
        pose[2] = float(np.clip(pose[2], self.workspace_limits["z_min"], self.workspace_limits["z_max"]))
        pose[3] = float(np.clip(pose[3], self.workspace_limits["rz_min"], self.workspace_limits["rz_max"]))
        pose[4] = float(np.clip(pose[4], self.workspace_limits["ry_min"], self.workspace_limits["ry_max"]))
        pose[5] = float(np.clip(pose[5], self.workspace_limits["rx_min"], self.workspace_limits["rx_max"]))
        pose[3:6] = _wrap_euler_deg(pose[3:6])
        return pose

    def _send_base_target(self, base_target: list[float] | np.ndarray) -> np.ndarray:
        """Send a base-frame target through the configured data channel."""
        target = np.asarray(_normalize_pose6(base_target), dtype=np.float64)
        if self.data_channel_mode == "udp":
            relative = self.controller.relative_pose_for_target(target)
            self._set_udp_stream_target(relative)
        else:
            relative = self.controller.set_target_pose(target)
        self._last_sent_target_pose_base = target.copy()
        return relative

    def _move_base_target_interpolated(
        self,
        start_pose: list[float] | np.ndarray,
        target_pose: list[float] | np.ndarray,
    ) -> np.ndarray:
        """Stream a bounded straight Cartesian path to ``target_pose``."""
        start = np.asarray(_normalize_pose6(start_pose), dtype=np.float64)
        target = np.asarray(_normalize_pose6(target_pose), dtype=np.float64)
        translation_delta = target[:3] - start[:3]
        rotation_delta = np.asarray(_wrap_euler_deg(target[3:6] - start[3:6]), dtype=np.float64)
        translation_steps = int(np.ceil(np.max(np.abs(translation_delta)) / self.reset_max_delta_mm))
        rotation_steps = int(np.ceil(np.max(np.abs(rotation_delta)) / self.reset_rotation_step_deg))
        step_count = max(1, translation_steps, rotation_steps)
        logger.info(
            "复位笛卡尔插补：steps=%d, xyz_delta=%s, rzryrx_delta=%s, period=%.3fs",
            step_count,
            np.round(translation_delta, 3).tolist(),
            np.round(rotation_delta, 3).tolist(),
            self.reset_step_period_s,
        )

        relative = np.zeros(6, dtype=np.float64)
        for step_index in range(1, step_count + 1):
            alpha = step_index / step_count
            intermediate = start.copy()
            intermediate[:3] = start[:3] + alpha * translation_delta
            intermediate[3:6] = np.asarray(
                _wrap_euler_deg(start[3:6] + alpha * rotation_delta), dtype=np.float64
            )
            self._check_robot_state_if_due()
            relative = self._send_base_target(intermediate)
            if step_index < step_count:
                time.sleep(self.reset_step_period_s)
        return relative

    # ------------------------------------------------------------------
    # Dist UDP real-time channel
    # ------------------------------------------------------------------

    def _connect_dist_udp(self) -> None:
        """登录并创建实时 InPos 下发及 TpData 反馈 UDP 通道。"""
        if self.data_channel_mode != "udp":
            return

        setup_start = time.perf_counter()
        timing: dict[str, float] = {}
        started = time.perf_counter()
        client = Hrcs3DistUdpClient(
            self.ip,
            server_port=self.dist_port,
            client_id=self.dist_client_id,
            timeout=self.dist_udp_timeout,
        )
        timing["udp_socket_create_ms"] = (time.perf_counter() - started) * 1e3
        self._dist_udp = client
        try:
            started = time.perf_counter()
            client.login()
            timing["udp_login_ms"] = (time.perf_counter() - started) * 1e3
            started = time.perf_counter()
            client.create_channel(
                self.dist_channel_id,
                self.dist_channel_bufsize,
                rxs=self.dist_rx_channels,
                txs=self.dist_tx_channels,
                ref_engine=self.dist_ref_engine,
            )
            timing["udp_create_channel_ms"] = (time.perf_counter() - started) * 1e3
        except Exception as exc:
            self._close_dist_udp()
            raise RuntimeError(
                "HRCS Dist UDP 初始化失败："
                f"{self.ip}:{self.dist_port}, client={self.dist_client_id}, "
                f"channel={self.dist_channel_id}。"
                "请确认控制器已开放 26000/UDP、客户端/通道未被旧进程占用。"
            ) from exc
        logger.info(
            "HRCS Dist UDP ready: %s:%d, client=%d, channel=%d, rxs=%s, txs=%s",
            self.ip,
            self.dist_port,
            self.dist_client_id,
            self.dist_channel_id,
            list(self.dist_rx_channels),
            list(self.dist_tx_channels),
        )
        timing["udp_setup_total_ms"] = (time.perf_counter() - setup_start) * 1e3
        self._log_timing("udp_setup", timing)

    def _close_dist_udp(self) -> None:
        self._stop_udp_stream()
        client, self._dist_udp = self._dist_udp, None
        if client is None:
            return
        try:
            if client.is_connected:
                client.clean_data(self.dist_channel_id)
        except Exception as exc:
            logger.warning("清理 HRCS Dist UDP 通道失败：%s", exc)
        try:
            if client.is_connected:
                client.logout()
        except Exception as exc:
            logger.warning("注销 HRCS Dist UDP 会话失败：%s", exc)
        finally:
            client.close()

    def _consume_udp_feedback(self, response: DistUpdateResponse) -> None:
        """按创建通道时的 rxs 顺序解码 Update 返回的数据。

        配置完整 TpData 对象时控制器返回 88 字节；配置 ``dBasePos``、
        ``dBaseFbPos`` 或力/力矩成员时返回成员本身的连续 double 数组，
        因此不能对所有 rxs 一律按 88 字节切片。
        """
        layouts = []
        for channel in self.dist_rx_channels:
            if "oFlangeForceSensorCali" in channel:
                layouts.append(("double", 6, 6 * DOUBLE_SIZE))
            elif channel.endswith((".dBasePos", ".dBaseFbPos")):
                layouts.append(("double", 9, 9 * DOUBLE_SIZE))
            else:
                layouts.append(("tpdata", 0, TPDATA_SIZE))
        expected_size = sum(layout[2] for layout in layouts)
        # 固件对 Update 首字段实际回显命令号 2；仅在反馈数据完整时接受。
        if response.feedback not in (0, 2):
            raise RuntimeError(f"Dist UDP Update 失败：feedback={response.feedback}")

        if len(response.return_data) < expected_size:
            raise RuntimeError(
                "Dist UDP 反馈数据长度不足："
                f"rxs={len(self.dist_rx_channels)}, expected={expected_size}, "
                f"received={len(response.return_data)}"
            )

        offset = 0
        for channel, (layout_kind, value_count, layout_size) in zip(
            self.dist_rx_channels, layouts, strict=True
        ):
            sample = None
            if layout_kind == "double":
                raw_values = np.asarray(
                    unpack_double_vector(response.return_data, value_count, offset),
                    dtype=np.float64,
                )
                offset += layout_size
            else:
                sample = unpack_tpdata(response.return_data, offset)
                raw_values = np.asarray(sample.pos, dtype=np.float64)
                offset += layout_size

            if "oFlangeForceSensorCali" in channel:
                force_values = raw_values[:6] if layout_kind == "double" else raw_values[
                    list(self.dist_force_value_indices)
                ]
                if not self._udp_force_diagnostics_logged:
                    logger.info(
                        "HRCS Dist UDP 力/力矩：layout=%s, raw=%s, mapped6=%s",
                        layout_kind,
                        np.round(raw_values, 6).tolist(),
                        np.round(force_values, 6).tolist(),
                    )
                    self._udp_force_diagnostics_logged = True
                self._udp_feedback_force_torque = self._process_force_torque_sample(
                    np.asarray(force_values, dtype=np.float32)
                )
                self._udp_feedback_force_valid = True
            elif "OutGroupCmdData" in channel or "OutGroupFbData" in channel:
                if channel.endswith((".dBasePos", ".dBaseFbPos")) and layout_kind == "double":
                    pose_indices = tuple(range(6))
                else:
                    pose_indices = self.dist_pose_value_indices
                pose_values = raw_values[list(pose_indices)]
                self._udp_feedback_pose_raw = raw_values.copy()
                self._udp_feedback_pose_metadata = (
                    None
                    if sample is None
                    else (sample.b_joint, sample.pos_tool_num, sample.pos_work_num, sample.pos_state)
                )
                if not self._udp_pose_diagnostics_logged:
                    logger.info(
                        "HRCS Dist UDP 位姿：layout=%s, pos=%s, indices=%s, tcp_start=%s",
                        layout_kind,
                        np.round(raw_values, 6).tolist(),
                        list(pose_indices),
                        None
                        if self.controller.start_pose is None
                        else np.round(self.controller.start_pose, 6).tolist(),
                    )
                    self._udp_pose_diagnostics_logged = True
                self._udp_feedback_pose = pose_values.copy()
                self._udp_feedback_pose_valid = True

        self._last_udp_time_error_us = response.time_error_us
        self._udp_feedback_update_count += 1

    def _send_udp_inpos_once(self, relative_pose: list[float] | np.ndarray) -> None:
        """立即交换一个 InPos 数据包；仅由连接流程或 UDP 流线程调用。"""
        if self._dist_udp is None:
            if self.data_channel_mode == "udp":
                raise RuntimeError("UDP 数据通道尚未初始化，InPos 未下发")
            return
        relative = np.asarray(relative_pose, dtype=np.float64).reshape(-1)
        if relative.size != 6 or not np.all(np.isfinite(relative)):
            raise ValueError(f"UDP InPos 相对位姿无效：{relative.tolist()}")
        send_start = time.perf_counter()
        data = pack_inpos(relative.tolist() + [0.0, 0.0, 0.0])
        response = self._dist_udp.send_update(data, self.dist_channel_id)
        self._consume_udp_feedback(response)
        self._last_dist_free_buffer = response.free_buffer
        timing = {"udp_inpos_total_ms": (time.perf_counter() - send_start) * 1e3}
        self._last_udp_timing = timing
        self._log_timing("udp_inpos", timing)
        self._dist_udp_send_count += 1
        nonzero = bool(np.any(np.abs(relative[:3]) > 1e-9))
        first_nonzero = nonzero and not self._dist_udp_nonzero_logged
        if nonzero:
            self._dist_udp_nonzero_logged = True
        now = time.monotonic()
        if self._last_dist_free_buffer <= 0:
            if self._udp_buffer_empty_since is None:
                self._udp_buffer_empty_since = now
            elif (
                now - self._udp_buffer_empty_since >= 1.0
                and now - self._udp_last_buffer_warning_time >= 5.0
            ):
                logger.warning(
                    "HRCS Dist UDP InPos 缓冲区持续耗尽：count=%d, freeBufSize=%d, relative=%s",
                    self._dist_udp_send_count,
                    self._last_dist_free_buffer,
                    np.round(relative, 4).tolist(),
                )
                self._udp_last_buffer_warning_time = now
        else:
            self._udp_buffer_empty_since = None
        if first_nonzero or self._dist_udp_send_count == 1 or now - self._udp_last_status_log_time >= 10.0:
            logger.info(
                "HRCS Dist UDP Update 已确认：count=%d, channel=%d, freeBufSize=%d, "
                "rxCount=%d, timeErrorUs=%s, relative=%s",
                self._dist_udp_send_count,
                self.dist_channel_id,
                self._last_dist_free_buffer,
                self._udp_feedback_update_count,
                self._last_udp_time_error_us,
                np.round(relative, 4).tolist(),
            )
            self._udp_last_status_log_time = now

    def _raise_udp_stream_error(self) -> None:
        error = self._udp_stream_error
        if error is not None:
            raise RuntimeError("HRCS Dist UDP InPos 流线程已停止。") from error

    def _set_udp_stream_target(self, relative_pose: list[float] | np.ndarray) -> None:
        """原子更新流线程持续发送的最新 Teach_Move 相对目标。"""
        self._raise_udp_stream_error()
        relative = np.asarray(relative_pose, dtype=np.float64).reshape(-1)
        if relative.size != 6 or not np.all(np.isfinite(relative)):
            raise ValueError(f"UDP InPos 相对位姿无效：{relative.tolist()}")
        thread = self._udp_stream_thread
        if thread is None or not thread.is_alive():
            raise RuntimeError("HRCS Dist UDP InPos 流线程尚未启动。")
        with self._udp_stream_target_lock:
            self._udp_stream_target = relative.copy()

    def _udp_stream_loop(self) -> None:
        """按控制器实时节拍持续发送最新目标，并根据空闲缓冲区调速。"""
        next_send = time.perf_counter()
        try:
            while not self._udp_stream_stop_event.is_set():
                with self._udp_stream_target_lock:
                    target = self._udp_stream_target.copy()
                self._send_udp_inpos_once(target)

                period_s = self.dist_stream_period_s
                free_buffer = self._last_dist_free_buffer
                if free_buffer is not None and free_buffer < 2:
                    period_s += self.dist_stream_low_buffer_extra_s
                elif free_buffer is not None and free_buffer > 4:
                    period_s = max(period_s - 0.00002, 0.0001)

                next_send += period_s
                wait_s = next_send - time.perf_counter()
                if wait_s <= 0.0:
                    next_send = time.perf_counter()
                    continue
                self._udp_stream_stop_event.wait(wait_s)
        except BaseException as exc:
            self._udp_stream_error = exc
            self._udp_stream_stop_event.set()
            logger.exception("HRCS Dist UDP InPos 流线程异常退出")

    def _start_udp_stream(self, initial_relative_pose: list[float] | np.ndarray) -> None:
        if self._udp_stream_thread is not None and self._udp_stream_thread.is_alive():
            raise RuntimeError("HRCS Dist UDP InPos 流线程已经启动。")
        initial = np.asarray(initial_relative_pose, dtype=np.float64).reshape(-1)
        if initial.size != 6 or not np.all(np.isfinite(initial)):
            raise ValueError(f"UDP InPos 初始相对位姿无效：{initial.tolist()}")
        with self._udp_stream_target_lock:
            self._udp_stream_target = initial.copy()
        self._udp_stream_error = None
        self._udp_stream_stop_event.clear()
        self._udp_stream_thread = Thread(
            target=self._udp_stream_loop,
            name="hsrobot-inpos-stream",
            daemon=True,
        )
        self._udp_stream_thread.start()
        logger.info(
            "HRCS Dist UDP InPos 流线程已启动：period=%.4fs, low_buffer_extra=%.4fs",
            self.dist_stream_period_s,
            self.dist_stream_low_buffer_extra_s,
        )

    def _stop_udp_stream(self) -> None:
        thread = self._udp_stream_thread
        if thread is None:
            return
        self._udp_stream_stop_event.set()
        thread.join(timeout=self.dist_udp_timeout + 0.5)
        if thread.is_alive():
            logger.error("HRCS Dist UDP InPos 流线程未在超时内停止。")
        else:
            self._udp_stream_thread = None

    def _validate_udp_pose_against_tcp_start(self) -> None:
        """校验首帧 UDP 位姿，避免未知字段顺序导致错误运动。"""
        if self.feedback_channel_mode == "tcp":
            return
        if self.data_channel_mode != "udp" or self._udp_pose_reference_checked:
            return
        if self.controller.start_pose is None:
            raise RuntimeError("UDP 位姿校验失败：缺少 Teach_Move TCP 启动基准位姿")
        if not self._udp_feedback_pose_valid:
            raise RuntimeError("UDP 位姿校验失败：尚未收到配置的位姿反馈通道")

        reference = np.asarray(self.controller.start_pose, dtype=np.float64)
        received = np.asarray(self._udp_feedback_pose, dtype=np.float64)
        translation_error = np.abs(received[:3] - reference[:3])
        rotation_error = np.abs(
            np.asarray(_wrap_euler_deg(received[3:6] - reference[3:6]), dtype=np.float64)
        )
        position_limit = max(25.0, 3.0 * self.position_tolerance_mm)
        rotation_limit = max(30.0, 3.0 * self.rotation_tolerance_deg)
        if float(np.max(translation_error)) > position_limit or float(np.max(rotation_error)) > rotation_limit:
            raise RuntimeError(
                "UDP 位姿反馈与 TCP 启动位姿不一致，已禁止继续下发："
                f"udp_pos6={np.round(received, 6).tolist()}, "
                f"tcp_start={np.round(reference, 6).tolist()}, "
                f"translation_error={np.round(translation_error, 6).tolist()} mm, "
                f"rotation_error={np.round(rotation_error, 6).tolist()} deg, "
                f"raw_pos9={np.round(self._udp_feedback_pose_raw, 6).tolist()}, "
                f"metadata={self._udp_feedback_pose_metadata}。"
                "请根据原始 pos9 确认控制器该对象的坐标顺序/字段偏移。"
            )
        self._udp_pose_reference_checked = True
        logger.info(
            "HRCS Dist UDP 位姿校验通过：udp=%s, tcp_start=%s, "
            "translation_error_mm=%s, rotation_error_deg=%s",
            np.round(received, 6).tolist(),
            np.round(reference, 6).tolist(),
            np.round(translation_error, 6).tolist(),
            np.round(rotation_error, 6).tolist(),
        )

    # ------------------------------------------------------------------
    # Force / torque
    # ------------------------------------------------------------------

    def get_force_torque(self) -> np.ndarray:
        """Read ``[Fx, Fy, Fz, Tx, Ty, Tz]`` from the Huashu 3.0 controller."""
        try:
            sample = self.controller.get_force_torque(self.force_data_command)
        except Hrcs3ProtocolError as exc:
            self._force_torque_parse_errors += 1
            count = self._force_torque_parse_errors
            if count == 1 or count % 100 == 0:
                logger.warning("力/力矩响应解析失败（累计 %d 次），沿用上一帧数据：%s", count, exc)
            return self._last_force_torque.copy()

        return self._process_force_torque_sample(sample)

    def _get_udp_force_torque(self) -> np.ndarray:
        self._raise_udp_stream_error()
        if not self._udp_feedback_force_valid:
            raise RuntimeError("尚未收到 UDP 力/力矩反馈，不能读取力/力矩")
        return self._udp_feedback_force_torque.copy()

    def _process_force_torque_sample(self, sample: Any) -> np.ndarray:
        """应用力/力矩轴映射、偏置、限幅和滤波。"""
        sample = np.asarray(sample, dtype=np.float32).reshape(6)
        sample = sample[self._force_torque_axis_mapping] * self._force_torque_axis_inversion
        sample = sample - self._force_torque_bias

        # 整帧拒收异常尖峰；逐轴裁剪会伪造力矩方向。
        if np.any(np.abs(sample) > self._force_torque_max_abs):
            self._force_torque_parse_errors += 1
            count = self._force_torque_parse_errors
            if count == 1 or count % 100 == 0:
                logger.warning("力/力矩异常尖峰（累计 %d 次），沿用上一帧：%s", count, sample.tolist())
            return self._last_force_torque.copy()

        if self._force_torque_filter_initialized:
            alpha = self._force_torque_filter_alpha
            sample = alpha * sample + (1.0 - alpha) * self._last_force_torque
        else:
            self._force_torque_filter_initialized = True
        self._last_force_torque = sample.astype(np.float32, copy=True)
        return self._last_force_torque.copy()

    def tare_force_torque(self, samples: int = 20, interval_s: float = 0.02) -> np.ndarray:
        """空载采均值写入偏置（去皮）。返回新偏置向量。

        注意：udp 模式下请先等 ``get_force_torque()``/``get_observation()``
        拿到合法反馈帧再调用。
        """
        collected = []
        for _ in range(samples):
            if self.data_channel_mode == "udp" and self.feedback_channel_mode == "udp":
                collected.append(self._get_udp_force_torque())
            else:
                collected.append(self.get_force_torque())
            time.sleep(interval_s)
        raw_bias = np.mean(np.asarray(collected, dtype=np.float64), axis=0)
        self._force_torque_bias = self._force_torque_bias + raw_bias.astype(np.float32)
        self._last_force_torque = np.zeros(6, dtype=np.float32)
        self._force_torque_filter_initialized = False
        logger.info("力/力矩去皮完成：bias=%s", np.round(self._force_torque_bias, 4).tolist())
        return self._force_torque_bias.copy()

    def get_latest_force_torque(self) -> np.ndarray:
        return self._last_force_torque.copy()

    # ------------------------------------------------------------------
    # Gripper & IO
    # ------------------------------------------------------------------

    def _uses_native_gripper_commands(self) -> bool:
        return bool(self.gripper_open_command and self.gripper_close_command)

    def _prepare_gripper_io(self) -> None:
        """Select real HRCS 3.0 outputs once before driving the gripper."""
        if self._uses_native_gripper_commands() or not self.gripper_use_real_outputs:
            return
        if self.gripper_open_io_port is None or self.gripper_close_io_port is None:
            return
        self.io.set_digital_output_real_mode(self.gripper_open_io_port, True)
        self.io.set_digital_output_real_mode(self.gripper_close_io_port, True)

    def set_gripper(self, *, closed: bool) -> None:
        command = self.gripper_close_command if closed else self.gripper_open_command
        if command and command.strip():
            self.controller.execute_optional_command(command, "设置夹爪状态")
        else:
            if self.gripper_open_io_port is None or self.gripper_close_io_port is None:
                raise NotImplementedError(
                    "夹爪 IO 映射已禁用，且未配置对应的 gripper_open_command/gripper_close_command。"
                )
            active = self.gripper_close_io_port if closed else self.gripper_open_io_port
            inactive = self.gripper_open_io_port if closed else self.gripper_close_io_port
            self.io.set_exclusive_digital_output(active, inactive, skip_unchanged=True)
        self.robot_feedback_loc_state[6] = float(closed)

    def get_digital_inputs(self, indexes: list[int], *, max_age_s: float = 0.0) -> dict[int, bool]:
        self._require_connected()
        return self.io.get_digital_inputs(indexes, max_age_s=max_age_s)

    def get_digital_outputs(self, indexes: list[int], *, max_age_s: float = 0.0) -> dict[int, bool]:
        self._require_connected()
        return self.io.get_digital_outputs(indexes, max_age_s=max_age_s)

    def set_digital_outputs(self, values: dict[int, bool | int]) -> list[int]:
        self._require_connected()
        return self.io.set_digital_outputs(values, skip_unchanged=True)

    # ------------------------------------------------------------------
    # Joints (新增，真机已验证)
    # ------------------------------------------------------------------

    def get_joints(self) -> np.ndarray:
        """读当前轴组全部关节角（度）。

        ``rob.mot.getJntData(gp)`` 返回 9 个 double，前 6 个为主轴；
        第 7 轴为冗余/外部轴。单位：度。
        """
        values = self.command.command(f"rob.mot.getJntData({self.gp})")
        if isinstance(values, dict):
            for key in ("data", "value", "values", "result"):
                if key in values:
                    values = values[key]
                    break
        if isinstance(values, str):
            raise ValueError(f"getJntData 返回文本，无法解析：{values!r}")
        result = np.asarray([float(v) for v in values], dtype=np.float64)
        if result.size < 6 or not np.all(np.isfinite(result)):
            raise ValueError(f"getJntData 返回无效：{result.tolist()}")
        return result

    # ------------------------------------------------------------------
    # Observation / action
    # ------------------------------------------------------------------

    def _require_connected(self) -> None:
        if not self._is_connected:
            raise DeviceNotConnectedError("HsRobotHardware 尚未连接。")

    def get_observation(self) -> dict[str, Any]:
        """返回 ``{loc_i.pos, gripper.pos, force_torque}``（无相机）。"""
        self._require_connected()

        self._observation_count += 1
        observation_start = time.perf_counter()
        timing: dict[str, float] = {}

        started = time.perf_counter()
        self._check_robot_state_if_due()
        timing["obs_sys_state_ms"] = (time.perf_counter() - started) * 1e3

        started = time.perf_counter()
        current_base_pose = self._get_current_pose()
        timing["obs_pose_ms"] = (time.perf_counter() - started) * 1e3
        self._cached_target_pose_base = current_base_pose.astype(float).tolist()
        self.robot_feedback_loc_state[:6] = current_base_pose

        observation: dict[str, Any] = {
            f"loc_{index}.pos": float(self.robot_feedback_loc_state[index]) for index in range(6)
        }
        observation["gripper.pos"] = float(self.robot_feedback_loc_state[6])

        started = time.perf_counter()
        observation["force_torque"] = (
            (
                self._get_udp_force_torque()
                if self.data_channel_mode == "udp" and self.feedback_channel_mode == "udp"
                else self.get_force_torque()
            )
            if self.force_sensor_enabled
            else np.zeros(6, dtype=np.float32)
        )
        timing["obs_force_ms"] = (time.perf_counter() - started) * 1e3

        timing["obs_total_ms"] = (time.perf_counter() - observation_start) * 1e3
        self._log_timing(f"observation[{self._observation_count}]", timing)
        return observation

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        """下发相对笛卡尔增量（mm / rotvec rad / 夹爪 0~1）。"""
        self._require_connected()

        self._action_count += 1
        action_start = time.perf_counter()
        timing: dict[str, float] = {}

        started = time.perf_counter()
        self._check_robot_state_if_due()
        timing["action_sys_state_ms"] = (time.perf_counter() - started) * 1e3

        started = time.perf_counter()
        if self._cached_target_position is None:
            self._set_cartesian_cache_from_base_pose(self._get_current_pose())
        timing["action_initial_pose_ms"] = (time.perf_counter() - started) * 1e3

        started = time.perf_counter()
        sent_action = dict(action)
        deltas = np.array(
            [action.get("delta_x", 0.0), action.get("delta_y", 0.0), action.get("delta_z", 0.0)],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(deltas)):
            raise ValueError(f"动作包含非有限值：{deltas.tolist()}")
        deltas = np.clip(deltas, -self.max_delta_mm, self.max_delta_mm)
        sent_action.update(
            delta_x=float(deltas[0]),
            delta_y=float(deltas[1]),
            delta_z=float(deltas[2]),
        )
        if "gripper.pos" in action:
            self.set_gripper(closed=float(action["gripper.pos"]) > 0.5)
            sent_action["gripper.pos"] = float(action["gripper.pos"])

        target_base_pose = _normalize_pose6(self._cached_target_pose_base)
        target_base_pose[:3] = (np.asarray(target_base_pose[:3], dtype=np.float64) + deltas).tolist()

        rotation = np.asarray([action.get(f"delta_{axis}", 0.0) for axis in ORIENTATION_AXES], dtype=float)
        if not np.isfinite(rotation).all():
            raise ValueError("Rotation action contains non-finite values")
        if any(
            rotation[i] != 0 and axis not in self.config.orientation_axes
            for i, axis in enumerate(ORIENTATION_AXES)
        ):
            raise ValueError("Rotation action requests a disabled axis")
        angular_limits = self.config.max_delta_rotation_deg
        rotation_limits = np.deg2rad(
            [
                angular_limits.get(axis, 0.0) if isinstance(angular_limits, dict) else angular_limits
                for axis in ORIENTATION_AXES
            ]
        )
        rotation = np.clip(rotation, -rotation_limits, rotation_limits)
        if np.any(rotation):
            target_base_pose[3:6] = apply_base_frame_rotvec_to_euler(
                target_base_pose[3:6], rotation
            ).tolist()
        for axis, value in zip(ORIENTATION_AXES, rotation, strict=True):
            if axis in self.config.orientation_axes:
                sent_action[f"delta_{axis}"] = float(value)
        if self.config.orientation_axes:
            for index, axis in enumerate(("rz", "ry", "rx"), 3):
                if self.workspace_limits[f"{axis}_max"] - self.workspace_limits[f"{axis}_min"] >= 360.0:
                    target_base_pose[index] = _wrap_euler_deg([target_base_pose[index]])[0]
        target_base_pose = self._clip_base_cartesian_pose(target_base_pose)
        timing["action_local_compute_ms"] = (time.perf_counter() - started) * 1e3

        started = time.perf_counter()
        target_changed = self._last_sent_target_pose_base is None or not np.allclose(
            target_base_pose,
            self._last_sent_target_pose_base,
            rtol=0.0,
            atol=1e-6,
        )
        if not self.skip_redundant_lr_writes or target_changed:
            self._send_base_target(target_base_pose)
        elif self._dist_udp is not None:
            # 流线程会持续刷新当前目标；这里只需要及时传播后台错误。
            self._raise_udp_stream_error()
        timing["action_data_plane_ms"] = (time.perf_counter() - started) * 1e3
        timing["action_set_lr_ms"] = timing["action_data_plane_ms"]
        if self.data_channel_mode == "udp":
            timing.update({f"action_{k}": v for k, v in self._last_udp_timing.items()})
        if np.any(np.abs(deltas) > 1e-4):
            self._nonzero_action_count += 1
            if self._nonzero_action_count == 1 or self._nonzero_action_count % 100 == 0:
                logger.info(
                    "遥操作动作已下发（非零帧 %d）：delta=%s, target_base_xyz=%s, data=%s",
                    self._nonzero_action_count,
                    np.round(deltas, 4).tolist(),
                    np.round(target_base_pose[:3], 3).tolist(),
                    self.data_channel_mode,
                )
        self._cached_target_position = list(target_base_pose)
        self._cached_target_pose_base = list(target_base_pose)
        self.robot_feedback_loc_state[:6] = np.asarray(target_base_pose)
        timing["action_total_ms"] = (time.perf_counter() - action_start) * 1e3
        self._last_action_timing = timing
        self._log_timing(f"action[{self._action_count}]", timing)
        return sent_action

    # ------------------------------------------------------------------
    # Reset / staged motion
    # ------------------------------------------------------------------

    def reset_to_position(self, target_position: list[float], gripper_state: float = 1.0) -> bool:
        """先退让（如配置），再插补移动到绝对基坐标位姿。返回是否到位。"""
        self._require_connected()
        if len(target_position) < 6:
            raise ValueError("reset target_position 必须至少包含 6 个位姿值。")

        fixed_closed = bool(self.config.fixed_gripper_closed)
        target_gripper_closed = fixed_closed or gripper_state > 0.5
        self.set_gripper(closed=target_gripper_closed)

        current = self._get_current_pose()
        if np.any(np.abs(self.reset_retreat_xyz_mm) > 0.0):
            retreat_target = current.astype(np.float64, copy=True)
            retreat_target[:3] += self.reset_retreat_xyz_mm
            retreat_target = np.asarray(self._clip_base_cartesian_pose(retreat_target), dtype=np.float64)
            actual_retreat_xyz_mm = retreat_target[:3] - current[:3]
            if np.allclose(actual_retreat_xyz_mm, 0.0):
                raise RuntimeError("复位前无法执行 XYZ 退让：目标被工作空间边界完全截断。")
            logger.info(
                "复位阶段 1/2：沿基坐标 XYZ 直线退让 %s mm，target=%s",
                np.round(actual_retreat_xyz_mm, 3).tolist(),
                np.round(retreat_target, 3).tolist(),
            )
            self._move_base_target_interpolated(current, retreat_target)
            retreat_axes = tuple(
                int(index) for index in np.flatnonzero(np.abs(self.reset_retreat_xyz_mm) > 0.0)
            )
            if not self._wait_for_pose(retreat_target, position_axes=retreat_axes, check_rotation=False):
                raise RuntimeError("复位前 XYZ 退让未到位，已取消前往复位点。")
            retreat_actual = self._get_current_pose()
            logger.info(
                "复位阶段 1/2 到位：requested_base_delta=%s, actual_base_delta=%s",
                np.round(actual_retreat_xyz_mm, 3).tolist(),
                np.round(retreat_actual[:3] - current[:3], 3).tolist(),
            )
            # 用实测位姿作为第二段插补起点，避免跨轴残差造成路径不连续。
            current = retreat_actual.copy()
            time.sleep(1)

        target = np.asarray(self._clip_base_cartesian_pose(target_position), dtype=np.float64)
        if self.reset_preserve_orientation:
            target[3:6] = current[3:6].astype(float).tolist()

        logger.info(
            "复位阶段 2/2：通过 Teach_Move 实时通道插补前往设定复位位姿：target=%s",
            np.round(target, 3).tolist(),
        )
        self._move_base_target_interpolated(current, target)
        reached = self._wait_for_pose(target)

        actual = self._get_current_pose()
        pose_error = np.asarray(actual, dtype=np.float64) - np.asarray(target, dtype=np.float64)
        pose_error[3:6] = np.asarray(_wrap_euler_deg(pose_error[3:6]), dtype=np.float64)
        logger.info(
            "复位结果：reached=%s, target=%s, actual=%s, error=%s",
            reached,
            np.round(target, 3).tolist(),
            np.round(actual, 3).tolist(),
            np.round(pose_error, 3).tolist(),
        )

        self._set_cartesian_cache_from_base_pose(actual if not reached else target)
        # 下一个动作必须写目标，即使它等于上一回合的最终目标。
        self._last_sent_target_pose_base = None
        self.robot_feedback_loc_state[6] = float(target_gripper_closed)
        return reached

    def _wait_for_pose(
        self,
        target_pose: list[float] | np.ndarray,
        *,
        position_axes: tuple[int, ...] | None = None,
        check_rotation: bool = True,
    ) -> bool:
        target = np.asarray(_normalize_pose6(target_pose), dtype=np.float64)
        deadline = time.monotonic() + self.motion_timeout_s
        settled_since: float | None = None
        last_target_resend = time.monotonic()
        actual = self._get_current_pose()

        while time.monotonic() < deadline:
            self._check_robot_state_if_due()
            actual = self._get_current_pose()
            translation_delta = np.abs(actual[:3] - target[:3])
            if position_axes is None:
                translation_error = float(np.max(translation_delta))
            else:
                translation_error = float(np.max(translation_delta[list(position_axes)]))
            rotation_error = (
                float(np.max(np.abs(np.asarray(_wrap_euler_deg(actual[3:6] - target[3:6])))))
                if check_rotation
                else 0.0
            )
            if translation_error <= self.position_tolerance_mm and rotation_error <= self.rotation_tolerance_deg:
                now = time.monotonic()
                if settled_since is None:
                    settled_since = now
                elif now - settled_since >= self.reset_settle_time_s:
                    return True
            else:
                settled_since = None

            # MODE=32 Teach_Move 需要持续刷新激活目标才能收敛；单次发送可能
            # 留下残差。
            now = time.monotonic()
            if now - last_target_resend >= 0.2:
                self._send_base_target(target)
                last_target_resend = now
            time.sleep(0.05)
        error = actual - target
        error[3:6] = np.asarray(_wrap_euler_deg(error[3:6]), dtype=np.float64)
        logger.warning(
            "等待机器人到达复位位姿超时：target=%s, actual=%s, error=%s",
            np.round(target, 3).tolist(),
            np.round(actual, 3).tolist(),
            np.round(error, 3).tolist(),
        )
        return False

    # ------------------------------------------------------------------
    # Teardown
    # ------------------------------------------------------------------

    def _cleanup_controller(self, *, keep_enabled: bool = False) -> bool:
        allow_keep = keep_enabled and self._udp_stream_error is None
        try:
            self._close_dist_udp()
        except BaseException:
            self.controller.close(raise_on_error=False)
            raise
        # 超时的流关闭会把线程引用留在原地；此时不允许保留使能。
        allow_keep = allow_keep and self._udp_stream_thread is None
        return self.controller.close(raise_on_error=keep_enabled, keep_enabled=allow_keep)

    def disconnect(self, *, keep_enabled: bool = False) -> None:
        """停止本会话；默认请求下使能，keep_enabled=True 正常退出保留使能。"""
        if not self._is_connected:
            raise DeviceNotConnectedError(f"{self!r} is not connected")

        disconnect_start = time.perf_counter()
        try:
            self._cleanup_controller(keep_enabled=keep_enabled)
        finally:
            self._is_connected = False
        self._is_connected = False
        self._nfs_start_pose = None
        self._cached_target_position = None
        self._cached_target_pose_base = None
        self._last_sent_target_pose_base = None
        self._last_dist_free_buffer = None
        self._dist_udp_send_count = 0
        self._dist_udp_nonzero_logged = False
        self._udp_stream_error = None
        self._udp_buffer_empty_since = None
        self._udp_last_buffer_warning_time = 0.0
        self._udp_last_status_log_time = 0.0
        self._last_udp_timing = {}
        self._log_timing(
            "disconnect",
            {"disconnect_total_ms": (time.perf_counter() - disconnect_start) * 1e3},
        )
        logger.info("HsRobotHardware 3.0 disconnected and robot disable was requested")

    def __enter__(self) -> HsRobotHardware:
        self.connect()
        return self

    def __exit__(self, *_: object) -> None:
        if self._is_connected:
            self.disconnect()

    def __repr__(self) -> str:
        return (
            f"HsRobotHardware(command={self.ip}:{self.command_port}, GP={self.gp}, "
            f"task={self.task_name!r}, data={self.data_channel_mode}, "
            f"connected={self._is_connected})"
        )
