"""Standalone configuration for the HS (HRCS 3.0) Cartesian hardware interface.

Stripped from lerobot robots/hs_robot/config_hs_robot.py — hrcs3 backend only:
no legacy backend, no cameras, no draccus registration. All values keep the
same semantics and units as the original (mm + degrees, ZYX Euler).
"""

from dataclasses import dataclass, field


@dataclass
class HsRobotConfig:
    # Connection.
    ip: str = "192.168.1.10"
    command_port: int = 25000
    socket_timeout: float = 1.0

    # Real-time data plane. TCP remains for NFS/Teach_Move lifecycle; InPos
    # targets and pose/force feedback use Dist UDP. In UDP mode Teach_Move
    # uses REG=-1.
    data_channel_mode: str = "udp"  # "udp" or "tcp"
    # Keep UDP target streaming while optionally querying feedback over TCP
    # ("udp" 下发 + "tcp" 读位姿/力的混合模式).
    feedback_channel_mode: str = "udp"  # "udp" or "tcp"
    dist_port: int = 26000
    dist_client_id: int = 3232
    dist_channel_id: int = 2
    dist_channel_bufsize: int = 8
    dist_ref_engine: str = "enginerobsys"
    # ⚠ 不随 gp 变：双臂时每条臂必须显式错开 tx/rx 通道、client_id、channel_id。
    dist_tx_channels: tuple[str, ...] = ("channel0.InPos",)
    # 反馈源编号（agctrller/AGSensor/AxisGroup 的 N）：**1 = 左臂，2 = 右臂**。
    # 2026-11-10 真机验证：N=0 时力读数恒零，改成 1 后左臂力矩正常输出。
    dist_rx_channels: tuple[str, ...] = (
        "rob.agmgr.agctrller1.AGSensor1.oFlangeForceSensorCali",
        "rob.agmgr.agctrller1.AxisGroup1.OutGroupFbData.dBaseFbPos",
    )
    # Pose members decode as [X,Y,Z,Rz,Ry,Rx,...]; validated against the TCP
    # start pose on connect. Index tuple kept only for the legacy
    # OutGroupCmdData object whose order was (8,0,1,2,3,4).
    dist_pose_value_indices: tuple[int, int, int, int, int, int] = (8, 0, 1, 2, 3, 4)
    dist_force_value_indices: tuple[int, int, int, int, int, int] = (0, 1, 2, 3, 4, 5)
    dist_udp_timeout: float = 1.0
    # InPos is a real-time stream (~250 Hz vendor sample), slightly slowed
    # when the controller buffer is nearly full.
    dist_stream_period_s: float = 0.0038
    dist_stream_low_buffer_extra_s: float = 0.002

    # NFS Teach_Move session.
    gp: int = 1  # 实测真臂为 GP1/GP2（gp=0 处于零位）
    teach_mode: int = 32  # 控制器自定义值；既有配置保持 MODE=32
    # Teach_Move 组号选择，独立于读取/使能的 gp。None 保持历史 gp+1 映射。
    teach_gpnum: int | None = None
    task_name: str = "task1"
    lr_register: int = 88
    reset_timeout_s: float = 3.0
    nfs_init_delay_s: float = 2.0
    state_check_hz: float = 5.0
    # In TCP mode MODE=32 holds the last LR target; skip a synchronous setLR
    # round trip when the computed XYZ target is unchanged. UDP always
    # refreshes its InPos packet.
    skip_redundant_lr_writes: bool = True
    # Diagnostic only: log every control/UDP/reset timing breakdown.
    detailed_timing: bool = False

    # Per-command and start-pose safety limits.
    orientation_axes: tuple[str, ...] = ()
    max_delta_rotation_deg: float | dict[str, float] = 0.1
    max_delta_mm: float = 2.5
    max_translation_mm: tuple[float, float, float] = (300.0, 300.0, 300.0)
    max_rotation_deg: tuple[float, float, float] = (30.0, 30.0, 30.0)
    workspace_limits: dict[str, float] = field(
        default_factory=lambda: {
            "x_min": 415.0,
            "x_max": 530.0,
            "y_min": -160.0,
            "y_max": 40.0,
            "z_min": 320.0,
            "z_max": 410.0,
            "rx_min": -180.0,
            "rx_max": 180.0,
            "ry_min": -180.0,
            "ry_max": 180.0,
            "rz_min": -180.0,
            "rz_max": 180.0,
        }
    )

    # Staged Cartesian reset: optional retreat, then interpolated move.
    motion_timeout_s: float = 10.0
    reset_preserve_orientation: bool = True
    reset_retreat_xyz_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    reset_retreat_z_mm: float = 0.0  # deprecated; +Z only when retreat xyz is zero
    reset_max_delta_mm: float = 1.0
    reset_step_period_s: float = 0.05
    reset_rotation_step_deg: float = 1.0
    reset_settle_time_s: float = 0.2
    position_tolerance_mm: float = 4.0
    rotation_tolerance_deg: float = 2.0

    # 0 means Cartesian; joint mode is not supported by Teach_Move.
    control_mode: int = 0

    # Two-solenoid gripper via rob.io.setDout. Set a port to None to disable,
    # or provide native commands to override the IO mapping.
    gripper_io_port: int | None = 19  # closing output; legacy field name
    gripper_open_io_port: int | None = 18
    gripper_use_real_outputs: bool = True
    gripper_open_command: str | None = None
    gripper_close_command: str | None = None
    # When true the gripper is fixed closed and omitted from actions.
    fixed_gripper_closed: bool = True

    # Force/torque sensor.
    add_force_torque_to_observation: bool = True
    # ⚠ 2026-11-10 真机验证：旧默认 Interpolator0.mIneeForceData 恒零（死话题）；
    # 有效话题为 agctrller{N}.AGSensor{N}.oFlangeForceSensorCali，N：1=左臂，2=右臂。
    force_data_command: str = "rob.agmgr.agctrller1.AGSensor1.oFlangeForceSensorCali"
    force_torque_axis_mapping: tuple[int, int, int, int, int, int] = (0, 1, 2, 3, 4, 5)
    force_torque_axis_inversion: tuple[float, float, float, float, float, float] = (
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    )
    force_torque_bias: tuple[float, float, float, float, float, float] = (
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    )
    force_torque_filter_alpha: float = 0.5
    force_torque_max_abs: tuple[float, float, float, float, float, float] = (
        500.0, 500.0, 500.0, 100.0, 100.0, 100.0,
    )

    # Controller pose order is [x, y, z, rz, ry, rx], millimetres/degrees.
    euler_convention: str = "ZYX"

    def __post_init__(self) -> None:
        if self.control_mode != 0:
            raise ValueError("Teach_Move 接口当前仅支持笛卡尔模式 control_mode=0。")
        if self.euler_convention.upper() != "ZYX":
            raise ValueError("HRCS 3.0 位姿转换当前仅支持 euler_convention='ZYX'。")
        if not isinstance(self.max_delta_rotation_deg, (int, float, dict)):
            raise ValueError("max_delta_rotation_deg 必须是数值或按轴字典。")
