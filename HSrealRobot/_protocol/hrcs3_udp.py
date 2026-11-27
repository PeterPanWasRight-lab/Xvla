"""HRCS 3.0 分布式 UDP 数据通道。

该模块抽取自 ``demo11_loop_point.py`` 的 Dist 协议实现，供正式
``HsRobot`` 控制器复用。它负责 InPos 实时下发以及文档定义的 TpData
反馈解析；TCP 控制命令和 NFS/Teach_Move 生命周期仍由 :mod:`hrcs3` 负责。
"""

from __future__ import annotations

import json
import math
import socket
import struct
from collections.abc import Sequence
from dataclasses import dataclass


DIST_MAGIC_NUMBER = 0x5623ACBB
HEADER_FORMAT = "<5I"
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)
SEGMENT_FORMAT = "<2H"
SEGMENT_SIZE = struct.calcsize(SEGMENT_FORMAT)
CH_UPDATE_FORMAT = "<2HI"
INPOS_FORMAT = "<9d9i"
INPOS_SIZE = struct.calcsize(INPOS_FORMAT)
TPDATA_FORMAT = "<B3x3i9d"
TPDATA_SIZE = struct.calcsize(TPDATA_FORMAT)
DOUBLE_SIZE = struct.calcsize("<d")


class DistCommand:
    LOGIN = 0
    REQUEST = 1
    UPDATE = 2
    CLEAN = 4
    LOGOUT = 5


class DistFeedback:
    SUCCESS = 0


@dataclass(frozen=True)
class TpData:
    """文档定义的 8 字节对齐 TpData 结构。"""

    b_joint: bool
    pos_tool_num: int
    pos_work_num: int
    pos_state: int
    pos: tuple[float, ...]


@dataclass(frozen=True)
class DistUpdateResponse:
    """一次 Update 响应中的缓冲区、反馈数据和时钟误差。"""

    feedback: int
    free_buffer: int
    return_data: bytes
    time_error_us: int | None
    payload_size: int


def pack_tpdata(
    pos: Sequence[float],
    *,
    b_joint: bool = False,
    pos_tool_num: int = -1,
    pos_work_num: int = -1,
    pos_state: int = 0,
) -> bytes:
    """按文档打包 TpData（bool + 3 个 int + double[9]，共 88 字节）。"""
    values = [float(value) for value in pos]
    if len(values) > 9:
        raise ValueError("TpData pos 数据最多 9 个 double")
    values.extend([0.0] * (9 - len(values)))
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"TpData pos 数据包含 NaN/Inf：{values!r}")
    return struct.pack(
        TPDATA_FORMAT,
        int(bool(b_joint)),
        int(pos_tool_num),
        int(pos_work_num),
        int(pos_state),
        *values,
    )


def unpack_tpdata(data: bytes, offset: int = 0) -> TpData:
    """从响应 returnData 中解码一个 TpData。"""
    if offset < 0 or len(data) < offset + TPDATA_SIZE:
        raise ValueError(
            f"TpData 数据长度不足：offset={offset}, received={len(data)}, "
            f"required={offset + TPDATA_SIZE}"
        )
    values = struct.unpack_from(TPDATA_FORMAT, data, offset)
    raw_pos = tuple(float(value) for value in values[4:])
    # HRCS 某些 TpData 对象只填充前 6 个实际量，剩余 double 可能为
    # NaN（例如笛卡尔位姿/力矩对象的保留字段）。本项目只使用前 6 个
    # XYZ/RzRyRx 或 Fx/Fy/Fz/Mx/My/Mz，因此前 6 个必须有效，尾部无效值
    # 归零，避免把未使用的保留字段传播到观测数据。
    if not all(math.isfinite(value) for value in raw_pos[:6]):
        raise ValueError(f"TpData 前 6 个有效数据包含 NaN/Inf：{raw_pos!r}")
    pos = tuple(value if math.isfinite(value) else 0.0 for value in raw_pos)
    return TpData(
        b_joint=bool(values[0]),
        pos_tool_num=int(values[1]),
        pos_work_num=int(values[2]),
        pos_state=int(values[3]),
        pos=pos,
    )


def unpack_double_vector(data: bytes, count: int, offset: int = 0) -> tuple[float, ...]:
    """从响应 ``returnData`` 中解码一个连续的 double 数组。

    ``rxs`` 配置的是结构体成员时，控制器返回该成员的原生数据，未必
    带有外层 ``TpData`` 头。例如 ``dBasePos`` / ``dBaseFbPos`` 按 9 个 double（72 字节）解码，
    ``oFlangeForceSensorCali`` 是 6 个 double（48 字节）。
    """
    if count <= 0:
        raise ValueError(f"double 数组长度必须为正数：count={count}")
    if offset < 0 or len(data) < offset + count * DOUBLE_SIZE:
        raise ValueError(
            f"double 数组数据长度不足：offset={offset}, count={count}, "
            f"received={len(data)}, required={offset + count * DOUBLE_SIZE}"
        )
    values = tuple(float(value) for value in struct.unpack_from(f"<{count}d", data, offset))
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"double 数组包含 NaN/Inf：{values!r}")
    return values


def pack_inpos(
    d_pos: Sequence[float],
    i_pos: Sequence[int] | None = None,
) -> bytes:
    """打包 HRCS ``InPosData``：``double[9] + int[9]``。"""
    doubles = [float(value) for value in d_pos]
    if len(doubles) > 9:
        raise ValueError("InPos double 数据最多 9 个")
    doubles.extend([0.0] * (9 - len(doubles)))
    if not all(math.isfinite(value) for value in doubles):
        raise ValueError(f"InPos double 数据包含 NaN/Inf：{doubles!r}")

    integers = [int(value) for value in (i_pos or [])]
    if len(integers) > 9:
        raise ValueError("InPos int 数据最多 9 个")
    integers.extend([0] * (9 - len(integers)))
    return struct.pack(INPOS_FORMAT, *doubles, *integers)


class Hrcs3DistUdpClient:
    """HRCS 3.0 Dist UDP 客户端。

    当前正式配置使用的数据下发通道是 ``channel0.InPos``。服务端返回包中的
    payload 前 4 字节按照 demo11 约定解析为 ``freeBuffSize``。
    """

    def __init__(
        self,
        server_ip: str,
        server_port: int = 26000,
        client_id: int = 3232,
        timeout: float = 1.0,
        recv_buf: int = 4096,
    ) -> None:
        if not server_ip:
            raise ValueError("UDP 服务端 IP 不能为空")
        if not 1 <= int(server_port) <= 65535:
            raise ValueError("UDP 端口必须在 1~65535 范围内")
        if timeout <= 0.0:
            raise ValueError("UDP 超时必须为正数")
        if recv_buf < HEADER_SIZE + SEGMENT_SIZE:
            raise ValueError("UDP 接收缓冲区太小")

        self.address = (server_ip, int(server_port))
        self.client_id = int(client_id)
        self.timeout = float(timeout)
        self.recv_buf = int(recv_buf)
        self.session_id = 0
        self.msg_id = 0
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.settimeout(self.timeout)

    @property
    def is_connected(self) -> bool:
        return self.session_id != 0

    def close(self) -> None:
        self.sock.close()
        self.session_id = 0

    def _build_header(self, segment_num: int = 1) -> bytes:
        self.msg_id += 1
        return struct.pack(
            HEADER_FORMAT,
            DIST_MAGIC_NUMBER,
            self.msg_id,
            self.client_id,
            self.session_id,
            int(segment_num),
        )

    def _send_recv(self, packet: bytes) -> bytes:
        self.sock.sendto(packet, self.address)
        response, _ = self.sock.recvfrom(self.recv_buf)
        if len(response) < HEADER_SIZE + SEGMENT_SIZE:
            raise RuntimeError(f"Dist UDP 响应过短：{len(response)} 字节")
        magic = struct.unpack_from("<I", response, 0)[0]
        if magic != DIST_MAGIC_NUMBER:
            raise RuntimeError(f"Dist UDP magic 错误：0x{magic:08X}")
        return response

    @staticmethod
    def _split_response(response: bytes) -> tuple[int, bytes]:
        feedback, payload_size = struct.unpack_from(
            SEGMENT_FORMAT,
            response,
            HEADER_SIZE,
        )
        payload_start = HEADER_SIZE + SEGMENT_SIZE
        payload_end = payload_start + payload_size
        if len(response) < payload_end:
            raise RuntimeError(
                "Dist UDP 响应长度不足："
                f"payloadSize={payload_size}, received={len(response) - payload_start}"
            )
        return feedback, response[payload_start:payload_end]

    def login(self) -> None:
        response = self._send_recv(
            self._build_header()
            + struct.pack(SEGMENT_FORMAT, DistCommand.LOGIN, 0)
        )
        response_header = struct.unpack_from(HEADER_FORMAT, response)
        session_id = response_header[3]
        if session_id == 0:
            raise RuntimeError("Dist UDP 登录被拒绝：sessionId=0")
        self.session_id = session_id

    def create_channel(
        self,
        channel_id: int,
        bufsize: int,
        *,
        rxs: Sequence[str] = (),
        txs: Sequence[str] = ("channel0.InPos",),
        ref_engine: str = "enginerobsys",
    ) -> None:
        payload = {
            "channel": int(channel_id),
            "bufsize": int(bufsize),
            "rxs": list(rxs),
            "txs": list(txs),
        }
        if ref_engine:
            payload["ref_engine"] = ref_engine
        payload_bytes = json.dumps(
            payload,
            separators=(",", ":"),
        ).encode("utf-8")
        response = self._send_recv(
            self._build_header()
            + struct.pack(SEGMENT_FORMAT, DistCommand.REQUEST, len(payload_bytes))
            + payload_bytes
        )
        feedback, _ = self._split_response(response)
        if feedback != DistFeedback.SUCCESS:
            raise RuntimeError(f"Dist UDP 通道创建失败：feedback={feedback}")

    def send_inpos(self, data: bytes, channel_id: int) -> int:
        """发送 InPos，并返回服务器空闲缓冲区数量。"""
        if len(data) != INPOS_SIZE:
            raise ValueError(f"InPos 数据必须是 {INPOS_SIZE} 字节，实际 {len(data)} 字节")
        response = self.send_update(data, channel_id)
        if response.feedback not in (DistFeedback.SUCCESS, DistCommand.UPDATE):
            raise RuntimeError(f"Dist UDP InPos 更新失败：feedback={response.feedback}")
        return response.free_buffer

    def send_update(self, data: bytes, channel_id: int) -> DistUpdateResponse:
        """发送一次 Update，并解析文档定义的完整响应。"""
        if not self.is_connected:
            raise RuntimeError("Dist UDP 会话尚未登录，不能发送 Update")

        # 文档规定 size 包含 channelID（4 字节）和实际数据；demo11 的
        # 旧实现只填了 data 长度。先发文档格式，若控制器明确拒绝，再
        # 兼容旧固件/旧 demo 的 data-only 格式。
        documented_size = len(data) + struct.calcsize("<I")
        response = self._send_update_packet(data, channel_id, documented_size)
        parsed = self._parse_update_response(response)
        if parsed.feedback not in (DistFeedback.SUCCESS, DistCommand.UPDATE):
            legacy_response = self._send_update_packet(data, channel_id, len(data))
            legacy_parsed = self._parse_update_response(legacy_response)
            if legacy_parsed.feedback in (DistFeedback.SUCCESS, DistCommand.UPDATE):
                return legacy_parsed
        return parsed

    def _send_update_packet(self, data: bytes, channel_id: int, size: int) -> bytes:
        update = struct.pack(
            CH_UPDATE_FORMAT,
            DistCommand.UPDATE,
            int(size),
            int(channel_id),
        )
        return self._send_recv(self._build_header() + update + data)

    @staticmethod
    def _parse_update_response(response: bytes) -> DistUpdateResponse:
        if len(response) < HEADER_SIZE + SEGMENT_SIZE:
            raise RuntimeError(f"Dist UDP Update 响应过短：{len(response)} 字节")
        feedback, payload_size = struct.unpack_from(
            SEGMENT_FORMAT,
            response,
            HEADER_SIZE,
        )
        payload_start = HEADER_SIZE + SEGMENT_SIZE
        available = response[payload_start:]
        if payload_size > len(available):
            raise RuntimeError(
                "Dist UDP Update 响应长度不足："
                f"payloadSize={payload_size}, received={len(available)}"
            )

        # 文档格式为 freeBuffSize(4) + returnData(N) + timeError(8)。
        # 兼容当前控制器/ demo 返回 payloadSize=0 但仍附带 freeBuffSize
        # 的实现，此时无法推断 timeError，保留为 None。
        # 有些控制器把 size 只填写为 freeBuffSize 的 4 字节，实际仍把
        # returnData/timeError 附在报文后面。若收到的 UDP 数据报比声明值
        # 更长，保留完整数据，避免丢失位姿/力矩反馈。
        payload = (
            available
            if payload_size == 0 or payload_size < len(available)
            else available[:payload_size]
        )
        if len(payload) < 4:
            return DistUpdateResponse(
                feedback=int(feedback),
                free_buffer=0,
                return_data=b"",
                time_error_us=None,
                payload_size=int(payload_size),
            )

        free_buffer = struct.unpack_from("<I", payload, 0)[0]
        if len(payload) >= 12:
            return_data = payload[4:-8]
            time_error_us = struct.unpack_from("<q", payload, len(payload) - 8)[0]
        else:
            return_data = payload[4:]
            time_error_us = None
        return DistUpdateResponse(
            feedback=int(feedback),
            free_buffer=int(free_buffer),
            return_data=bytes(return_data),
            time_error_us=time_error_us,
            payload_size=int(payload_size),
        )

    def clean_data(self, channel_id: int) -> None:
        update = struct.pack(CH_UPDATE_FORMAT, DistCommand.CLEAN, 0, int(channel_id))
        response = self._send_recv(self._build_header() + update)
        feedback, _ = self._split_response(response)
        # 部分 HRCS 版本对无载荷命令返回请求命令本身，而不是 0。
        if feedback not in (DistFeedback.SUCCESS, DistCommand.CLEAN):
            raise RuntimeError(f"Dist UDP 通道清理失败：feedback={feedback}")

    def logout(self) -> None:
        if not self.is_connected:
            return
        response = self._send_recv(
            self._build_header()
            + struct.pack(SEGMENT_FORMAT, DistCommand.LOGOUT, 0)
        )
        feedback, _ = self._split_response(response)
        # 部分 HRCS 版本对 Logout 返回命令回显 5；此时会话已经正常关闭。
        if feedback not in (DistFeedback.SUCCESS, DistCommand.LOGOUT):
            raise RuntimeError(f"Dist UDP 注销失败：feedback={feedback}")
        self.session_id = 0


__all__ = [
    "DistUpdateResponse",
    "Hrcs3DistUdpClient",
    "INPOS_SIZE",
    "TPDATA_SIZE",
    "DOUBLE_SIZE",
    "TpData",
    "pack_inpos",
    "pack_tpdata",
    "unpack_tpdata",
    "unpack_double_vector",
]
