"""Cell-level configuration for the HS dual-arm station.

``HsRobotConfig`` (in ``config.py``) describes **one** arm's TCP/UDP session.
This module describes the whole cell: two arms, N Orbbec colour cameras and the
controller-side end-effector component channels.

Field values below were verified against the live controller on 2026-11-20:

* controller            ``192.168.1.10`` (TCP 25000 / UDP 26000), reachable from
                        ``gm-OMEN`` over its wired NIC ``enp3s0 = 192.168.1.242``
* axis groups           ``gp=0`` 3 axes (auxiliary, meaning unconfirmed),
                        ``gp=1`` 7 axes, ``gp=2`` 7 axes — all joints are in
                        **degrees**; gp=2's ``J5`` reads ~453 because it winds past
                        one turn (453 deg == 93 deg), not because it is linear
* force sensors         ``AGSensor1`` and ``AGSensor2`` live, ``AGSensor0/3``
                        return constant zeros (dead paths, not "zero load")
* end effectors         ch1 = Linkerhand O6 dexterous hand (CAN canId 39)
                        ch2 = 乐博 LMG-90 electric gripper (Modbus slaveID 1)
                        ch0 / ch3 disabled
* cameras               3 x Orbbec: ``CP065630013W`` Gemini 335,
                        ``CV2786400095`` / ``CV27864000K4`` Gemini 305

.. warning::
   The ``hs_hw`` README claims "N=1 左臂, N=2 右臂" for the force-sensor index.
   That contradicts the field recording profile
   ``configs/hs_robot_dqcfql_record_left_arm_gripper_head_only.json`` which pairs
   ``gp=2`` with ``agctrller2/AGSensor2`` for the **left** arm. This module
   follows the field profile (sensor index == gp) and keeps both sensors in the
   snapshot so the mapping can be settled by observation.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ArmSpec:
    """One arm = one axis group + one UDP/CAN data channel pair."""

    name: str
    gp: int
    #: Teach_Move 的 GPNUM：**轴组位掩码**（gp0→1、gp1→2、gp2→4、gp3→8），不是 gp+1
    #: （华数《技能序列用户说明书》4.5.3）。必须与 nfsInit 占用的轴组一致，否则技能 FAULT。
    #: ``None`` 表示按 gp 现算掩码。
    teach_gpnum: int | None = None
    #: Teach_Move 的 MODE 位掩码：0=跟踪+相对笛卡尔+位置控制，32=位置+导纳。
    teach_mode: int = 0
    #: 技能超时（ms）。控制器默认 30000，到时技能自行退出、轴组不再跟随。
    teach_timeout_ms: int = 3_600_000
    task_name: str = "task1"
    #: Dist UDP identifiers are NOT derived from ``gp``; each arm needs its own.
    #: 下发通道名必须跟轴组走：``channel<gp>.InPos``（channel0 是辅助 3 轴组的输入口）。
    dist_client_id: int = 3232
    dist_channel_id: int = 2
    dist_tx_channels: tuple[str, ...] = ("channel1.InPos",)
    #: ``N`` in ``agctrller{N}.AGSensor{N}`` / ``AxisGroup{N}``.
    rx_index: int = 1
    #: Explicit feedback member; ``None`` falls back to ``rob.mot.getLocData(gp)``.
    pose_data_command: str | None = None
    force_data_command: str | None = None

    def resolved_pose_command(self) -> str:
        """默认用 ``rob.mot.getLocData``，而不是反馈端口的 ``dBaseFbPos``。

        2026-11-20 实测：两者**不是同一个坐标系**。同一点上
        ``getLocData`` 给 X=653.02 / Z=986.60，``dBaseFbPos`` 给
        X=416.08 / Z=239.42（Y 完全一致），差的是工具偏置/TCP 基准。

        关键在于：``rob.mot.moveToPoint`` 认的是 ``getLocData`` 那个系
        （已验证：按 getLocData 加 2 mm，实际 dBaseFbPos 同步变 1.997 mm）。
        页面若显示 ``dBaseFbPos`` 再拿去做目标，就会偏 200–700 mm，所以统一到
        命令系。法兰反馈仍可用 ``pose_data_command`` 单独指定。
        """
        if self.pose_data_command:
            return self.pose_data_command
        return f"rob.mot.getLocData({self.gp})"

    def resolved_force_command(self) -> str:
        if self.force_data_command:
            return self.force_data_command
        return (
            f"rob.agmgr.agctrller{self.rx_index}"
            f".AGSensor{self.rx_index}.oFlangeForceSensorCali"
        )

    def resolved_flange_command(self) -> str:
        """法兰位姿（不含工具偏置），仅用于显示。

        ``getLocData`` 是**命令坐标系**（含工具偏置），`moveToPoint` 只认它；
        ``dBaseFbPos`` 是**法兰坐标系**，与它差一个工具偏置。两个都放快照里，
        页面把法兰值标成"法兰"，把 getLocData 标成"TCP（命令系）"，避免混用。
        """
        return (
            f"rob.agmgr.agctrller{self.rx_index}"
            f".AxisGroup{self.rx_index}.OutGroupFbData.dBaseFbPos"
        )


@dataclass
class CameraSpec:
    """One Orbbec colour stream."""

    name: str
    serial: str
    width: int = 640
    height: int = 480
    fps: int = 30
    color_format: str = "MJPG"
    jpeg_quality: int = 80
    enabled: bool = True


@dataclass
class EndEffectorSpec:
    """One controller-side gripper component channel (``gripper.*``)."""

    name: str
    channel: int
    kind: str  # "dexterous" | "gripper"
    arm: str  # ArmSpec.name
    #: Raw travel scale of the driver; ``0`` = fully open, ``255`` = fully closed.
    open_raw: int = 0
    close_raw: int = 255


@dataclass
class HsCellConfig:
    ip: str = "192.168.1.10"
    command_port: int = 25000
    socket_timeout: float = 2.0
    data_channel_mode: str = "udp"
    dist_port: int = 26000

    arms: tuple[ArmSpec, ...] = field(
        default_factory=lambda: (
            ArmSpec(
                name="left",
                gp=2,
                teach_gpnum=4,
                task_name="lerobot_left_arm_example",
                dist_client_id=3232,
                dist_channel_id=2,
                dist_tx_channels=("channel2.InPos",),
                rx_index=2,
                force_data_command=(
                    "rob.agmgr.agctrller2.AGSensor2.oFlangeForceSensorCali"
                ),
            ),
            ArmSpec(
                name="right",
                gp=1,
                teach_gpnum=2,
                task_name="hsR",
                dist_client_id=3233,
                dist_channel_id=3,
                dist_tx_channels=("channel1.InPos",),
                rx_index=1,
                force_data_command=(
                    "rob.agmgr.agctrller1.AGSensor1.oFlangeForceSensorCali"
                ),
            ),
        ),
    )

    cameras: tuple[CameraSpec, ...] = field(
        default_factory=lambda: (
            CameraSpec(name="head", serial="CP065630013W"),
            # 2026-11-23 实况：K4 装在右手、095 装在左手，标签按物理位置对调
            CameraSpec(name="wrist_left", serial="CV2786400095"),
            CameraSpec(name="wrist_right", serial="CV27864000K4"),
        )
    )

    end_effectors: tuple[EndEffectorSpec, ...] = field(
        default_factory=lambda: (
            EndEffectorSpec(name="right_hand", channel=1, kind="dexterous", arm="right"),
            EndEffectorSpec(name="left_gripper", channel=2, kind="gripper", arm="left"),
        )
    )

    #: Sampler defaults (milliseconds). Both are adjustable at runtime.
    fast_period_ms: float = 10.0
    vision_period_ms: float = 100.0

    def arm(self, name: str) -> ArmSpec:
        for spec in self.arms:
            if spec.name == name:
                return spec
        raise KeyError(f"未知机械臂 {name!r}，可选 {[a.name for a in self.arms]}")

    def camera(self, name: str) -> CameraSpec:
        for spec in self.cameras:
            if spec.name == name:
                return spec
        raise KeyError(f"未知相机 {name!r}，可选 {[c.name for c in self.cameras]}")

    def end_effector(self, name: str) -> EndEffectorSpec:
        for spec in self.end_effectors:
            if spec.name == name:
                return spec
        raise KeyError(
            f"未知末端执行器 {name!r}，可选 {[e.name for e in self.end_effectors]}"
        )
