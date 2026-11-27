"""HS 控制器侧 gripper 组件（HsDualGripperComp）上位机接口。

通道命令即裸 ``gripper.<操作>()``，经 TCP 25000 命令通道直达组件
（2026-11-10 真机验证）。当前现场通道映射：

====  ====  ==================  =========
通道  启用  驱动                  末端
====  ====  ==================  =========
0     ✗    Linkerhand O6        （左手，canId 40，未接）
1     ✓    Linkerhand O6        **右臂灵巧手**（canId 39，右手）
2     ✓    乐博 LMG-90          **左臂电动夹爪**（Modbus slaveID 1）
3     ✗    钧舵 RG              （未接）
====  ====  ==================  =========

行程刻度统一 ``0=全开，255=全闭``（越大越闭合）。

默认 **只读**（``enable_write=False``）；写操作（开/合/行程/力/速度/手势）
须显式传 ``enable_write=True`` 构造。参考文档：同目录 ``gripper_operations.md``。
"""

from __future__ import annotations

import json
import logging
from typing import Any

logger = logging.getLogger(__name__)

STATUS_NAMES = {0: "disabled", 1: "disconnect", 2: "connected", 3: "error", 4: "moving"}
DRIVER_NAMES = {0: "钧舵RG", 1: "Linkerhand O6", 2: "乐博LMG-90"}

# 现场通道映射（2026-11-10 真机 ParaGrippers 实测）
CHANNEL_LEFT_GRIPPER = 2   # 左臂乐博 LMG-90 电动夹爪
CHANNEL_RIGHT_HAND = 1     # 右臂 Linkerhand O6 灵巧手（右手 canId 39）


class GripperComponent:
    """通过 HRCS 命令通道读写控制器侧 gripper 组件。"""

    def __init__(self, command_client: Any, *, enable_write: bool = False):
        # command_client: hs_hw.hrcs3.Hrcs3CommandClient（已 connect）
        self.command = command_client
        self.enable_write = bool(enable_write)

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------

    def _call(self, cmd: str) -> Any:
        """发送组件命令并解析 ``^1:<payload>$`` 返回。"""
        result = self.command.command(cmd)
        if isinstance(result, str):
            text = result.strip()
            if text.startswith("^") and text.endswith("$"):
                text = text[2:-1]  # 剥 "^1:" 与 "$"
            if "#CMD_NO_EXIST#" in text:
                raise RuntimeError(f"控制器无此命令：{cmd}")
            if text.startswith("{") or text.startswith("["):
                return json.loads(text)
            try:
                return int(text)
            except ValueError:
                return text
        return result

    def _require_write(self, action: str) -> None:
        if not self.enable_write:
            raise PermissionError(
                f"写操作已禁用（{action}）。构造时传 enable_write=True 才允许下发动作指令。"
            )

    # ------------------------------------------------------------------
    # 只读：状态与参数
    # ------------------------------------------------------------------

    def get_status(self) -> dict[str, list[int]]:
        """全部 4 通道的 OutStatus（原始字段，长度 4 的列表）。"""
        return self._call("gripper.OutStatus")

    def get_channel_status(self, channel: int) -> dict[str, Any]:
        """单个通道的可读状态快照。"""
        st = self.get_status()
        idx = self._check_channel(channel)
        return {
            "channel": channel,
            "status": STATUS_NAMES.get(st["status"][idx], st["status"][idx]),
            "position": st["position"][idx],       # 0=全开 255=全闭
            "closing": bool(st["ocstatus"][idx]),
            "speed": st["speed"][idx],
            "current": st["current"][idx],
            "bus_voltage": st["busVoltage"][idx],
            "temperature": st["temperature"][idx],
            "grasped": bool(st["grasped"][idx]),
        }

    def get_config(self) -> list[dict[str, Any]]:
        """ParaGrippers 全通道参数（driverType/enable/canId/slaveID/力/速度）。"""
        cfg = self._call("gripper.ParaGrippers")
        channels = []
        for i, g in enumerate(cfg.get("gripperList", [])):
            channels.append({
                "channel": i,
                "driver": DRIVER_NAMES.get(g.get("driverType"), g.get("driverType")),
                "enabled": bool(g.get("enable")),
                "can_id": g.get("canId"),
                "slave_id": g.get("slaveID"),
                "force_percent": g.get("forcePercent"),
                "speed_percent": g.get("speedPercent"),
            })
        return channels

    def get_grasped(self, channel: int) -> int:
        """是否夹持：1=夹到 0=空夹 -1=链路异常（不是空夹！）-2=通道无效。"""
        return self._call(f"gripper.getGripGrasped({channel})")

    def get_force(self, channel: int) -> int:
        """目标开合力 0~100；-1=未设置（默认全力）。"""
        return self._call(f"gripper.getGripForce({channel})")

    def get_speed(self, channel: int) -> int:
        """目标动作速度 0~100；-1=未设置。"""
        return self._call(f"gripper.getGripSpeed({channel})")

    def get_command(self) -> dict[str, list[int]]:
        """OutCommand：worker 已下发的目标行程。"""
        return self._call("gripper.OutCommand")

    def describe(self) -> str:
        """人类可读的一行摘要（启用通道）。"""
        rows = []
        for c in self.get_config():
            if not c["enabled"]:
                continue
            s = self.get_channel_status(c["channel"])
            rows.append(
                f"ch{c['channel']} {c['driver']}: {s['status']}, "
                f"开度 {s['position']}/255, 夹持={'是' if s['grasped'] else '否'}"
            )
        return "; ".join(rows) if rows else "无启用通道"

    # ------------------------------------------------------------------
    # 写操作（须 enable_write=True）
    # ------------------------------------------------------------------

    def open(self, channel: int) -> bool:
        self._require_write(f"open ch{channel}")
        return self._call(f"gripper.openGripper({channel})") == 1

    def close(self, channel: int) -> bool:
        self._require_write(f"close ch{channel}")
        return self._call(f"gripper.closeGripper({channel})") == 1

    def move(self, channel: int, position: int) -> bool:
        if not 0 <= int(position) <= 255:
            raise ValueError(f"position 必须在 0~255（0=全开 255=全闭），收到 {position}")
        self._require_write(f"move ch{channel}")
        return self._call(f"gripper.moveGripper({channel},{int(position)})") == 1

    def set_force(self, channel: int, percent: int) -> bool:
        if not 0 <= int(percent) <= 100:
            raise ValueError(f"percent 必须在 0~100，收到 {percent}")
        self._require_write(f"set_force ch{channel}")
        return self._call(f"gripper.setGripForce({channel},{int(percent)})") == 1

    def set_speed(self, channel: int, percent: int) -> bool:
        if not 0 <= int(percent) <= 100:
            raise ValueError(f"percent 必须在 0~100，收到 {percent}")
        self._require_write(f"set_speed ch{channel}")
        return self._call(f"gripper.setGripSpeed({channel},{int(percent)})") == 1

    def execute_preset(self, channel: int, index: int) -> bool:
        """O6 专属预设（0=张开 1=握拳）；其它驱动入队后执行失败。"""
        self._require_write(f"preset ch{channel}")
        return self._call(f"gripper.executePreset({channel},{int(index)})") == 1

    def execute_gesture(self, channel: int, joints: list[float]) -> bool:
        """O6 专属手势；前 6 维 = 拇指弯/拇指摆/食/中/无名/小指（0=握紧 255=张开）。"""
        if len(joints) < 6:
            raise ValueError(f"手势需要至少 6 维关节值，收到 {len(joints)}")
        args = ",".join(str(float(v)) for v in joints[:6]) + ",0,0,0"
        self._require_write(f"gesture ch{channel}")
        return self._call(f"gripper.executeGesture({channel},[{args}])") == 1

    @staticmethod
    def _check_channel(channel: int) -> int:
        if not 0 <= int(channel) <= 3:
            raise ValueError(f"通道号必须在 0~3，收到 {channel}")
        return int(channel)
