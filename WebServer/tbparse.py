"""最小 TensorBoard 事件文件解析器（无第三方依赖）。

只做一件事：从 `events.out.tfevents.*` 里读出 `add_scalar` 的 (tag, step, value)，
用来给历史 run 画 loss 曲线。不依赖 tensorboard 包，也不需要 CRC 校验。

格式：文件由若干 TFRecord 组成
    uint64 length | uint32 masked_crc(length) | payload | uint32 masked_crc(payload)

payload 是 Event protobuf：
    1: wall_time (double)   2: step (int64)   5: summary (Summary)
Summary:  1: value (repeated Value)
Value:    1: tag (string)   2: simple_value (float32)
"""

from __future__ import annotations

import struct
from pathlib import Path


def _varint(buf: bytes, i: int) -> tuple[int, int]:
    shift = result = 0
    while True:
        b = buf[i]
        i += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, i
        shift += 7
        if shift > 63:
            raise ValueError("varint too long")


def _fields(buf: bytes):
    """遍历 protobuf 字段，产出 (field_number, wire_type, value)。"""
    i, n = 0, len(buf)
    while i < n:
        key, i = _varint(buf, i)
        field, wire = key >> 3, key & 7
        if wire == 0:
            val, i = _varint(buf, i)
        elif wire == 1:  # 64-bit
            val, i = buf[i:i + 8], i + 8
        elif wire == 2:  # length-delimited
            ln, i = _varint(buf, i)
            val, i = buf[i:i + ln], i + ln
        elif wire == 5:  # 32-bit
            val, i = buf[i:i + 4], i + 4
        else:
            raise ValueError(f"unsupported wire type {wire}")
        yield field, wire, val


def _parse_value(buf: bytes) -> tuple[str | None, float | None]:
    tag, simple = None, None
    for field, wire, val in _fields(buf):
        if field == 1 and wire == 2:
            tag = val.decode("utf-8", "replace")
        elif field == 2 and wire == 5:
            simple = struct.unpack("<f", val)[0]
    return tag, simple


def _parse_summary(buf: bytes) -> list[tuple[str | None, float | None]]:
    return [_parse_value(v) for f, w, v in _fields(buf) if f == 1 and w == 2]


def read_events(path: Path) -> dict[str, list[tuple[int, float]]]:
    """返回 {tag: [(step, value), ...]}，同一 step 的重复记录保留最后一个。"""
    out: dict[str, dict[int, float]] = {}
    data = Path(path).read_bytes()
    i, n = 0, len(data)
    while i + 12 <= n:
        (length,) = struct.unpack_from("<Q", data, i)
        i += 12  # length + masked crc
        if i + length + 4 > n:
            break  # 尾部截断（进程被杀）时安静收尾
        payload = data[i:i + length]
        i += length + 4
        step = 0
        for field, wire, val in _fields(payload):
            if field == 2 and wire == 0:
                step = val
            elif field == 5 and wire == 2:
                for tag, simple in _parse_summary(val):
                    if tag is not None and simple is not None:
                        out.setdefault(tag, {})[step] = simple
    return {tag: sorted(steps.items()) for tag, steps in out.items()}


def read_run(tb_dir: Path) -> dict[str, list[tuple[int, float]]]:
    """读一个 run 的 tb 目录（可能含多个事件文件，按文件名顺序合并）。"""
    merged: dict[str, dict[int, float]] = {}
    files = sorted(Path(tb_dir).glob("events.out.tfevents.*"))
    for f in files:
        try:
            series = read_events(f)
        except (ValueError, struct.error, IndexError):
            continue
        for tag, pts in series.items():
            merged.setdefault(tag, {}).update(dict(pts))
    return {tag: sorted(steps.items()) for tag, steps in merged.items()}


if __name__ == "__main__":
    import sys

    for arg in sys.argv[1:]:
        series = read_run(Path(arg))
        print(f"== {arg} ==")
        for tag, pts in sorted(series.items()):
            tail = ", ".join(f"{s}:{v:.4f}" for s, v in pts[-3:])
            print(f"  {tag:12s} n={len(pts):4d}  first={pts[0][1]:.4f}  last: {tail}")
