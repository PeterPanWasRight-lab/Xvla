"""Orbbec colour-stream capture for the HS cell (standalone, pyorbbecsdk only).

Differences from the lerobot ``OrbbecCamera`` this was distilled from:

* no ``Camera`` base class, no rotation / colour-mode machinery — the web page
  wants JPEG bytes, so the raw MJPG payload is forwarded verbatim whenever the
  device delivers one (no decode + re-encode round trip);
* capture runs in its own thread and only the newest frame is kept, so the HTTP
  layer never blocks on the device;
* a camera already opened by another process is reported as ``busy`` instead of
  raising — the recording rig commonly holds the wrist cameras, and the status
  page must survive that.

Runtime requirement: ``pyorbbecsdk`` (available in the ``lerobot06`` conda env
on gm-OMEN). ``opencv-python`` is only needed for the non-MJPG fallback path.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field

from .cell_config import CameraSpec

logger = logging.getLogger(__name__)

try:  # pragma: no cover - import guard only
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]


@dataclass
class CameraStatus:
    name: str
    serial: str
    state: str = "idle"  # idle | streaming | busy | error | disabled
    detail: str = ""
    width: int = 0
    height: int = 0
    actual_fps: float = 0.0
    frames: int = 0
    dropped: int = 0
    last_ts: float = 0.0
    latency_ms: float = 0.0
    reopens: int = 0


class OrbbecColorCamera:
    """Single colour stream with a background capture thread."""

    def __init__(self, spec: CameraSpec) -> None:
        self.spec = spec
        self.status = CameraStatus(name=spec.name, serial=spec.serial)
        self._pipeline = None
        self._sdk = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._jpeg: bytes | None = None
        self._seq = 0
        self._frame_times: list[float] = []
        self._error_reported = False

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        if not self.spec.enabled:
            self.status.state = "disabled"
            return
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name=f"cam-{self.spec.name}", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3.0)
            self._thread = None
        self._close_pipeline()

    def _close_pipeline(self) -> None:
        if self._pipeline is not None:
            try:
                self._pipeline.stop()
            except Exception:  # noqa: BLE001 - vendor SDK raises bare Exception
                pass
            self._pipeline = None

    # -- device open -------------------------------------------------------

    def _open(self) -> None:
        import importlib

        sdk = importlib.import_module("pyorbbecsdk")
        self._sdk = sdk
        context = sdk.Context()
        devices = context.query_devices()
        count = devices.get_count() if hasattr(devices, "get_count") else 0
        target = None
        for index in range(count):
            device = devices.get_device_by_index(index)
            try:
                info = device.get_device_info()
                serial = str(info.get_serial_number())
            except Exception as exc:  # noqa: BLE001 - uvc_open can fail here
                logger.debug("camera enumerate %d failed: %s", index, exc)
                continue
            if serial == self.spec.serial:
                target = device
                break
        if target is None:
            raise ConnectionError(f"未找到序列号 {self.spec.serial} 的奥比中光相机")

        pipeline = sdk.Pipeline(target)
        profiles = pipeline.get_stream_profile_list(sdk.OBSensorType.COLOR_SENSOR)
        profile = None
        if profiles is not None:
            wanted = getattr(sdk.OBFormat, self.spec.color_format.upper(), None)
            if wanted is not None:
                try:
                    profile = profiles.get_video_stream_profile(
                        int(self.spec.width), int(self.spec.height), wanted, int(self.spec.fps)
                    )
                except Exception:  # noqa: BLE001
                    logger.warning(
                        "camera %s: %sx%s@%s %s 不被支持，退回默认彩色 profile",
                        self.spec.name, self.spec.width, self.spec.height,
                        self.spec.fps, self.spec.color_format,
                    )
        config = sdk.Config()
        if profile is not None:
            config.enable_stream(profile)
        try:
            pipeline.start(config)
        except Exception:  # noqa: BLE001
            pipeline.stop()
            pipeline.start()
        self._pipeline = pipeline
        if profile is not None:
            self.status.width = int(profile.get_width())
            self.status.height = int(profile.get_height())

    # -- capture -----------------------------------------------------------

    def _frame_to_jpeg(self, color_frame) -> bytes | None:
        raw = np.asanyarray(color_frame.get_data())
        fmt = str(color_frame.get_format()).upper()
        if "MJPG" in fmt or "MJPEG" in fmt:
            # MJPG payload is already a JPEG stream; forward it untouched.
            return bytes(raw.reshape(-1).astype("uint8", copy=False).tobytes())
        import cv2

        height = int(color_frame.get_height())
        width = int(color_frame.get_width())
        if raw.ndim == 3:
            image = raw
        elif "YUYV" in fmt or "YUY2" in fmt:
            image = cv2.cvtColor(
                raw.reshape(height, width, 2).astype("uint8"), cv2.COLOR_YUV2BGR_YUY2
            )
        elif "UYVY" in fmt:
            image = cv2.cvtColor(
                raw.reshape(height, width, 2).astype("uint8"), cv2.COLOR_YUV2BGR_UYVY
            )
        else:
            if raw.size != height * width * 3:
                return None
            image = raw.reshape(height, width, 3).astype("uint8")
        ok, buffer = cv2.imencode(
            ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), int(self.spec.jpeg_quality)]
        )
        return buffer.tobytes() if ok else None

    #: 开流失败后多久重试一次（秒）。相机被拔插、被别的进程独占后释放、
    #: USB 重新枚举，都不该让这一路永久黑屏 —— 坏一次就黑到底是最烦的。
    REOPEN_INTERVAL_S = 3.0

    def _open_with_retry(self) -> bool:
        """反复尝试开流，直到成功或收到停止信号。"""
        while not self._stop.is_set():
            try:
                self._open()
                return True
            except Exception as exc:  # noqa: BLE001
                message = str(exc)
                self.status.state = (
                    "busy" if "uvc_open" in message or "BUSY" in message else "error"
                )
                self.status.detail = message[:200]
                logger.warning(
                    "camera %s 不可用（%s）：%s —— %.0fs 后重试",
                    self.spec.name, self.status.state, message, self.REOPEN_INTERVAL_S,
                )
                self._close_pipeline()
                self.status.reopens += 1
                self._stop.wait(self.REOPEN_INTERVAL_S)
        return False

    def _run(self) -> None:
        if not self._open_with_retry():
            return

        self.status.state = "streaming"
        self.status.detail = ""
        timeout_ms = 500
        consecutive_errors = 0
        while not self._stop.is_set():
            loop_start = time.monotonic()
            try:
                frames = self._pipeline.wait_for_frames(timeout_ms)
            except Exception as exc:  # noqa: BLE001
                self.status.state = "error"
                self.status.detail = str(exc)[:200]
                self.status.dropped += 1
                consecutive_errors += 1
                if consecutive_errors >= 20:
                    # 管线已经救不回来（设备掉线 / 驱动报错），整条重建
                    logger.warning("camera %s 连续 %d 次取帧失败，重建管线",
                                   self.spec.name, consecutive_errors)
                    self._close_pipeline()
                    self.status.reopens += 1
                    consecutive_errors = 0
                    if not self._open_with_retry():
                        return
                    self.status.state = "streaming"
                    self.status.detail = ""
                time.sleep(0.3)
                continue
            consecutive_errors = 0
            if frames is None:
                self.status.dropped += 1
                consecutive_none = getattr(self, "_consecutive_none", 0) + 1
                self._consecutive_none = consecutive_none
                # 看门狗：设备被抢占拉锯后会进「wait 返回 None 但不报错」的僵死态
                # （实测状态 streaming、frames 冻结、dropped 只涨）。连续 5 秒拿不到
                # 帧就主动重建管线，而不是永远静默丢弃。
                if consecutive_none >= 15:  # 500ms 超时 × 15 ≈ 7.5s 无帧
                    logger.warning("camera %s 连续 %d 次 wait 无帧（疑似僵死），重建管线",
                                   self.spec.name, consecutive_none)
                    self._consecutive_none = 0
                    self.status.reopens += 1
                    self._close_pipeline()
                    if not self._open_with_retry():
                        return
                    self.status.state = "streaming"
                    self.status.detail = ""
                continue
            self._consecutive_none = 0
            color = frames.get_color_frame()
            if color is None:
                self.status.dropped += 1
                continue
            try:
                jpeg = self._frame_to_jpeg(color)
            except Exception as exc:  # noqa: BLE001
                self.status.detail = str(exc)[:200]
                self.status.dropped += 1
                continue
            if jpeg is None:
                self.status.dropped += 1
                continue
            now = time.time()
            with self._lock:
                self._jpeg = jpeg
                self._seq += 1
                self.status.frames += 1
                self.status.last_ts = now
                self.status.width = int(color.get_width())
                self.status.height = int(color.get_height())
                self._frame_times.append(loop_start)
                if len(self._frame_times) > 30:
                    del self._frame_times[:-30]
                if len(self._frame_times) >= 2:
                    span = self._frame_times[-1] - self._frame_times[0]
                    if span > 0:
                        self.status.actual_fps = round((len(self._frame_times) - 1) / span, 1)
                # 取帧+转码耗时。必须用同一个时钟：loop_start 来自 monotonic，
                # 和 time.time() 相减会得到 1.79e12 ms 这种天文数字。
                self.status.latency_ms = round((time.monotonic() - loop_start) * 1e3, 1)
        self._close_pipeline()
        self.status.state = "idle"

    # -- readers -----------------------------------------------------------

    def latest(self) -> tuple[bytes | None, int, float]:
        with self._lock:
            return self._jpeg, self._seq, self.status.last_ts

    def info(self) -> dict:
        state = self.status
        return {
            "name": state.name,
            "serial": state.serial,
            "state": state.state,
            "detail": state.detail,
            "width": state.width,
            "height": state.height,
            "fps": state.actual_fps,
            "frames": state.frames,
            "dropped": state.dropped,
            "last_ts": round(state.last_ts, 3),
            "latency_ms": state.latency_ms,
            "reopens": state.reopens,
        }


def probe_cameras() -> list[dict]:
    """Enumerate Orbbec devices without starting any stream."""
    import importlib

    sdk = importlib.import_module("pyorbbecsdk")
    context = sdk.Context()
    devices = context.query_devices()
    count = devices.get_count() if hasattr(devices, "get_count") else 0
    result = []
    for index in range(count):
        try:
            info = devices.get_device_by_index(index).get_device_info()
            result.append(
                {
                    "index": index,
                    "name": str(info.get_name()),
                    "serial": str(info.get_serial_number()),
                    "firmware": str(info.get_firmware_version()),
                }
            )
        except Exception as exc:  # noqa: BLE001
            result.append({"index": index, "error": str(exc)[:160]})
    return result
