"""HSrealRobot — 华数 HRCS 3.0 双臂真机接口（独立可运行，仅依赖 numpy）。

从内部 ``lerobot_v06`` 的 ``src/lerobot/robots/hs_robot/`` 与
``gripper/hs_hw/`` 抽离，去掉 lerobot 框架依赖，补上双臂/三相机的整机封装。

坐标系与单位契约（与控制器一致，不要自行换算）：

============  ==========================================================
笛卡尔位姿    ``[X, Y, Z, Rz, Ry, Rx]``，mm + 度，**ZYX** 欧拉
旋转增量      rotvec，弧度，绕**基坐标系**
关节角        ``rob.mot.getJntData(gp)`` 返回 9 个 double；前 7 为关节，后 2 恒 0。
              **单位全是度**；``J5`` 会越过一圈（如 452.99° ≡ 92.99°），
              已用 URDF-FK 与控制器法兰姿态对齐验证（差 0.000°）。
力/力矩       ``[Fx, Fy, Fz, Tx, Ty, Tz]``，控制器原始单位（未标定牛顿）
夹爪行程      ``0`` = 全开，``255`` = 全闭（数值越大越闭合）
============  ==========================================================

典型用法（只读，不使能、不运动）::

    from HSrealRobot import HsCell, HsCellConfig

    cell = HsCell(HsCellConfig())
    cell.connect()
    try:
        snap = cell.snapshot()          # 相机状态 + 骨架信息
        live = cell.poll_fast()         # 即时采样一次（关节/位姿/力矩/末端）
        jpeg, seq, ts = cell.camera_frame("head")
    finally:
        cell.close()

运动能力保留在 :class:`HSrealRobot.robot.HsRobotHardware`，但它会执行
复位 → 使能 → NFS Teach_Move，属于**可运动**状态转换，网页侧默认不调用。
"""

from .cell import HsCell
from .cell_config import ArmSpec, CameraSpec, EndEffectorSpec, HsCellConfig
from .config import HsRobotConfig
from .gripper import GripperComponent
from .robot import DeviceAlreadyConnectedError, DeviceNotConnectedError, HsRobotHardware

__all__ = [
    "ArmSpec",
    "CameraSpec",
    "EndEffectorSpec",
    "HsCell",
    "HsCellConfig",
    "HsRobotConfig",
    "HsRobotHardware",
    "GripperComponent",
    "DeviceAlreadyConnectedError",
    "DeviceNotConnectedError",
]
