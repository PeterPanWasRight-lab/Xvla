#!/usr/bin/env python3
"""HS 数据采集后端（与控制链路分离的独立进程）。

跑在 **gm-OMEN**（相机与控制器的直连机器），监听 :8011；训练服务器 ``ps``
经 ``ssh -N -R 18011:127.0.0.1:8011`` 反代后由 ``server.py`` 代理 ``/api/collector/*``。

与状态桥（robot_bridge.py :8010）的关系：
    * **互不占用**——本进程自己开 HsCell（独立 TCP 连接只读查询控制器），
      相机是独占设备，所以**采集期间状态桥要用 --no-cameras 启动**。
    * 运动指令**不走这里**——页面点动/就位继续经 robot_bridge 的 /api/cmd（控制流），
      本进程只做读数据与落盘，绝不向控制器写运动命令。

落盘格式 = LeRobot v3（与 libero_src / hs_robot_dqcfql 同构，datasets.html 与
train.py 无需改动即可直接读取）::

    <root>/<dataset>/
    ├─ meta/info.json                  features / fps / 计数（每次 finalize 增量更新）
    ├─ meta/tasks.parquet              task_index + task 文本
    ├─ meta/episodes/chunk-000/file-000.parquet   每集一行 + 各路视频索引
    ├─ data/chunk-000/file-<ep:03d>.parquet        每帧一行
    └─ videos/<cam>/chunk-000/file-<ep:03d>.mp4   h264（ffmpeg 实时编码）

字段约定（对齐 HS merged 数据集，microVLA train.py 直接可用）：
    observation.state   float32[13] = 左臂 7 关节 + 6 笛卡尔位姿
    action              float32[5]   = 位姿前 4 (x,y,z,rz) + gripper 开合 0~255
                        （或 libero7：位姿 6 维 + gripper，7 维）
    observation.force_left  float32[6]  六维力（可选）
    observation.gripper_left float32[1] 夹爪开合原始值（可选，state 之外留档）

启动（gm-OMEN，与状态桥并行；状态桥务必 --no-cameras）::

    ~/anaconda3/envs/lerobot06/bin/python collector.py --port 8011 --root /home/gm/hs_data
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import threading
import time
import urllib.parse
from dataclasses import asdict, dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, os.environ.get("HSREALROBOT_PATH", str(HERE.parent)))
sys.path.insert(0, str(HERE))  # 复用同目录 robot_bridge.Sampler

from robot_bridge import Sampler  # noqa: E402

import numpy as np  # noqa: E402  (HSrealRobot 依赖，提前暴露缺库问题)
from PIL import Image  # noqa: E402

logger = logging.getLogger("collector")

FFMPEG = os.environ.get("XVLA_FFMPEG", "ffmpeg")


# ---------------------------------------------------------------- 配置
@dataclass
class CollectConfig:
    """一次采集会话的可持久化配置（/root/.collector_config.json）。"""

    root: str = "/home/gm/hs_data"          # 数据集根目录
    dataset: str = ""                        # 数据集名（目录名，空则自动 time stamp）
    task: str = "pick and place object"      # 语言指令（进 tasks.parquet + tokenizer）
    vision_period_ms: float = 50.0           # 视觉采样周期（= 落盘 fps 节拍）
    scalar_period_ms: float = 50.0           # 标量采样周期（喂给 Sampler 的 fast 周期）
    action_format: str = "hs5"               # hs5 = x,y,z,rz,gripper | libero7 = 位姿6+gripper
    record_right_arm: bool = False           # 双臂：state 26 维，action 13 维（左位姿6+夹爪+右位姿6）
    record_force: bool = True                # observation.force_left float32[6]
    record_gripper: bool = True              # observation.gripper_left float32[1]
    #: 每路相机 {crop: [x,y,w,h], resize: [w,h] 或 []（不缩放）}；libero/microVLA
    #: 训练端 image-size 由 train.py preprocess 负责，这里只管保存形态。
    cameras: dict = field(default_factory=lambda: {"wrist": {"crop": [0, 0, 640, 480], "resize": []}})
    #: 每集开始前的就位目标（页面「记当前位置」写入；走状态桥控制流执行，这里只存）
    home: dict = field(default_factory=lambda: {
        "arm": "left", "pose": [], "gripper": None,
        "note": "pose = [x,y,z,rz,ry,rx]，由页面经 /api/robot/cmd 分步走过去",
    })

    def validate(self) -> None:
        if not 20.0 <= self.vision_period_ms <= 5000.0:
            raise ValueError("vision_period_ms 必须在 20~5000 之间")
        if not 2.0 <= self.scalar_period_ms <= 1000.0:
            raise ValueError("scalar_period_ms 必须在 2~1000 之间")
        if self.action_format not in ("hs5", "libero7", "dual13"):
            raise ValueError("action_format 只支持 hs5 / libero7 / dual13")
        if self.action_format == "dual13":
            # dual13 = 双臂 13 维（左 6+夹爪 + 右 6+夹爪），必须配双臂录制；
            # 编码时与 hs5 同构（每臂 x,y,z,rz + gripper），只是两臂拼接。
            self.record_right_arm = True
        for cam, spec in (self.cameras or {}).items():
            x, y, w, h = [float(v) for v in (spec.get("crop") or [0, 0, 640, 480])]
            if w <= 0 or h <= 0:
                raise ValueError(f"{cam} 的 crop 宽高必须为正")
            rs = spec.get("resize") or []
            if rs and (int(rs[0]) <= 0 or int(rs[1]) <= 0):
                raise ValueError(f"{cam} 的 resize 必须是 [w,h] 正整数或空")
            # libx264 + yuv420p 要求宽高为偶数：奇数尺寸（如 205x229）会让
            # ffmpeg 编码器初始化直接失败 → 该相机视频 0 字节、集全废。
            # 这里在配置入口统一向下取偶，保存的配置/视频声明/实际帧三处一致。
            if spec.get("crop"):
                cw, ch = int(spec["crop"][2]), int(spec["crop"][3])
                spec["crop"][2], spec["crop"][3] = max(2, cw - (cw % 2)), max(2, ch - (ch % 2))
            if spec.get("resize"):
                rw, rh = int(spec["resize"][0]), int(spec["resize"][1])
                spec["resize"][0], spec["resize"][1] = max(2, rw - (rw % 2)), max(2, rh - (rh % 2))


def load_config(path: Path) -> CollectConfig:
    if path.exists():
        try:
            data = json.loads(path.read_text())
            known = {k: v for k, v in data.items() if k in CollectConfig.__dataclass_fields__}
            return CollectConfig(**known)
        except (json.JSONDecodeError, TypeError) as exc:
            logger.warning("配置文件损坏，用默认值：%s", exc)
    return CollectConfig()


# ---------------------------------------------------------------- Episode 录制
class EpisodeRecorder:
    """一个 episode 的生命周期：start → (pause/resume)* → stop（落盘）。"""

    def __init__(self, sampler: Sampler, cfg: CollectConfig, cfg_path: Path, sync_to: str = ""):
        self.sampler = sampler
        self.cfg = cfg
        self.cfg_path = cfg_path
        self.sync_to = sync_to
        self.state = "idle"          # idle | armed | recording | paused | finalizing
        self._thread: threading.Thread | None = None
        self._stop_evt = threading.Event()
        self._pause_evt = threading.Event()  # set = 暂停
        self._lock = threading.Lock()
        # 运行期缓冲
        self._procs: dict[str, subprocess.Popen] = {}
        self._last_jpeg: dict[str, bytes | None] = {}
        self._last_seq: dict[str, int] = {}
        self._rows: list[dict] = []
        self._episode_index = 0
        self._dataset_dir: Path | None = None
        self._cam_names: list[str] = []
        self._fps = 20.0
        self._started_at = 0.0
        self._dropped = 0
        self._stat_lock = threading.Lock()

    # ------------------------------------------------------------ helpers
    def _enabled_cameras(self) -> list[str]:
        """可用相机（collector 打开的）与配置里声明的交集。"""
        live = [c["name"] for c in (self.sampler.snapshot().get("cameras") or [])]
        want = list((self.cfg.cameras or {}).keys())
        return [c for c in want if c in live] or live

    def _out_dir(self) -> Path:
        name = self.cfg.dataset or time.strftime("hs_%Y%m%d_%H%M%S")
        return Path(self.cfg.root) / name

    def _fps_map(self, ds: Path) -> dict:
        """每个 episode 采集时的 fps（跨会话持久，episodes 索引里时间轴要用）。"""
        p = ds / "meta" / ".fps_map.json"
        try:
            return json.loads(p.read_text()) if p.exists() else {}
        except (json.JSONDecodeError, OSError):
            return {}

    # ------------------------------------------------------------ lifecycle
    def _prepare(self, override: dict | None = None) -> None:
        """开录前的全部校验与预检（arm / start 共用；成功后随时可 launch）。"""
        if override:
            for key in ("root", "dataset", "task", "vision_period_ms", "action_format"):
                if key in override and override[key] not in (None, ""):
                    setattr(self.cfg, key, override[key])
            if override.get("cameras"):
                self.cfg.cameras = override["cameras"]
        self.cfg.validate()
        if self.sampler.snapshot().get("cameras_released"):
            raise RuntimeError("相机已释放（让给了别的程序）：先在页面点「恢复相机」，等画面恢复再录")
        cams = self._enabled_cameras()
        if not cams:
            raise RuntimeError("没有可用的相机（采集进程必须独占相机；状态桥请用 --no-cameras 启动）")
        # 预检：每路相机必须真的有帧。设备被抢占拉锯后会出现「streaming 但 0 帧」的僵死态，
        # 不拦任的话整集静默丢帧（实测一次 3486 tick 全丢），落盘时才爆炸。
        for cam in cams:
            jpeg, _, _ = self.sampler.cell.camera_frame(cam)
            if jpeg is None:
                raise RuntimeError(f"相机 {cam} 状态 streaming 但拿不到帧（可能被占用后僵死），"
                                    "请重启采集后端（kill 后重新拉起）再开始")
        self._fps = 1000.0 / float(self.cfg.vision_period_ms)
        self.sampler.set_periods(float(self.cfg.scalar_period_ms), float(self.cfg.vision_period_ms))
        ds = self._out_dir()
        # 维度一致性防护：同一数据集内 state/action 维度必须一致。双臂开关或
        # action 格式改了，就等于换了 schema——静默追加会造出维度混装的数据集
        # （训练读它直接炸）。宁可拒录，让用户换数据集名。
        info_path = ds / "meta" / "info.json"
        if info_path.exists():
            try:
                old_info = json.loads(info_path.read_text())
            except (json.JSONDecodeError, OSError):
                old_info = {}
            old_state = (old_info.get("features", {}).get("observation.state", {})
                         .get("shape") or [0])[0]
            want_state = 26 if self.cfg.record_right_arm else 13
            if old_state and int(old_state) != want_state:
                raise RuntimeError(
                    f"数据集 {ds.name} 已存在 state {old_state} 维的 episode，"
                    f"当前配置会产出 {want_state} 维（双臂开关 record_right_arm="
                    f"{self.cfg.record_right_arm}）。同一数据集维度必须一致："
                    "要么把双臂开关改回去续采，要么换个数据集名"
                )
            # 视频尺寸一致性：裁剪/缩放改动等于换 schema，静默追加会让
            # info.json 声明与老 episode 的实际视频尺寸不符（训练解码直接炸）。
            for cam in cams:
                old_shape = (old_info.get("features", {})
                             .get(f"observation.images.{cam}", {}).get("shape") or [])
                if len(old_shape) != 3:
                    continue  # 相机不在旧声明里（新集），finalize 会补
                spec = (self.cfg.cameras or {}).get(cam) or {}
                crop = spec.get("crop") or [0, 0, 640, 480]
                resize = spec.get("resize") or []
                w, h = ((int(resize[0]), int(resize[1])) if resize
                        else (int(crop[2]), int(crop[3])))
                if [h, w, 3] != [int(v) for v in old_shape]:
                    raise RuntimeError(
                        f"数据集 {ds.name} 已有 {cam} 视频声明 {old_shape}，"
                        f"当前裁剪/缩放会产出 [{h}, {w}, 3]。"
                        "请先把裁剪改回去再续采，或换个数据集名"
                    )
        self._episode_index = self._next_episode_index(ds)
        self._dataset_dir = ds
        self._cam_names = cams
        (ds / "videos").mkdir(parents=True, exist_ok=True)
        (ds / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
        (ds / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)

    def arm(self, override: dict | None = None) -> dict:
        """进入待命态：完成全部校验/预检并分配 episode 号，但不开始录。

        页面「落盘并采下一条」落盘后自动 arm（可先走初始位姿），
        用户准备好后点「开始录制」才真正从第一帧开始录。
        """
        with self._lock:
            if self.state not in ("idle",):
                raise RuntimeError(f"当前状态 {self.state}，不能待命（先停止/落盘）")
            self._prepare(override)
            self.state = "armed"
            return {"state": "armed", "episode_index": self._episode_index,
                    "dataset": str(self._dataset_dir), "cameras": self._cam_names,
                    "task": self.cfg.task}

    def disarm(self) -> dict:
        """退出待命态回到 idle（丢弃分配的 episode 号，下次重新预检）。"""
        with self._lock:
            if self.state != "armed":
                raise RuntimeError(f"当前状态 {self.state}，不在待命态")
            self.state = "idle"
            return {"state": "idle"}

    def start(self, override: dict | None = None) -> dict:
        with self._lock:
            if self.state == "armed":
                pass  # 已预检+分配 episode 号，直接开录（第一帧=此刻位姿）
            elif self.state == "idle":
                self._prepare(override)
            else:
                raise RuntimeError(f"当前状态 {self.state}，不能开始新 episode（先停止）")
            ds = self._dataset_dir
            ep = self._episode_index
            # 每路相机一个 ffmpeg 编码进程（h264, yuv420p 保证通用解码）
            for cam in self._cam_names:
                vdir = ds / "videos" / f"observation.images.{cam}" / "chunk-000"
                vdir.mkdir(parents=True, exist_ok=True)
                tmp = vdir / f".file-{ep:03d}.tmp.mp4"
                argv = [FFMPEG, "-y", "-loglevel", "error",
                        "-f", "image2pipe", "-framerate", f"{self._fps:g}", "-c:v", "mjpeg", "-i", "-",
                        "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                        "-pix_fmt", "yuv420p", str(tmp)]
                self._procs[cam] = subprocess.Popen(argv, stdin=subprocess.PIPE,
                                                     stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            self._rows = []
            self._dropped = 0
            self._started_at = time.time()
            self.state = "recording"
            self._stop_evt.clear()
            self._pause_evt.clear()
            self._thread = threading.Thread(target=self._run, name="recorder", daemon=True)
            self._thread.start()
            return {"episode_index": ep, "dataset": str(ds), "fps": self._fps,
                    "cameras": self._cam_names, "task": self.cfg.task}

    def _next_episode_index(self, ds: Path) -> int:
        if not ds.exists():
            return 0
        files = list((ds / "data" / "chunk-000").glob("file-*.parquet")) if (ds / "data" / "chunk-000").exists() else []
        return len(files)

    def pause(self) -> dict:
        with self._lock:
            if self.state == "recording":
                self._pause_evt.set()
                self.state = "paused"
            return {"state": self.state}

    def resume(self) -> dict:
        with self._lock:
            if self.state == "paused":
                self._pause_evt.clear()
                self.state = "recording"
            return {"state": self.state}

    def stop(self) -> dict:
        with self._lock:
            if self.state not in ("recording", "paused"):
                raise RuntimeError(f"当前状态 {self.state}，没有可停止的 episode")
            self.state = "finalizing"
        self._stop_evt.set()
        if self._thread:
            self._thread.join(timeout=30.0)
        try:
            result = self._finalize()
        finally:
            # 落盘报错也要把状态机归位，否则 forever 卡在 finalizing
            with self._lock:
                self.state = "idle"
        return result

    # ------------------------------------------------------------ 采集循环
    def _process_jpeg(self, cam: str, jpeg: bytes) -> bytes:
        """按配置裁剪/缩放（保存形态预处理；训练端 resize 由 train.py 做）。"""
        spec = (self.cfg.cameras or {}).get(cam) or {}
        crop = spec.get("crop") or []
        resize = spec.get("resize") or []
        if not crop and not resize:
            return jpeg
        with Image.open(BytesIO(jpeg)) as im:
            if crop:
                x, y, w, h = [int(v) for v in crop]
                x, y = max(0, x), max(0, y)
                w = min(w, im.width - x)
                h = min(h, im.height - y)
                im = im.crop((x, y, x + w, y + h))
            if resize:
                im = im.resize((int(resize[0]), int(resize[1])), Image.Resampling.BILINEAR)
            out = BytesIO()
            im.convert("RGB").save(out, format="JPEG", quality=92)
            return out.getvalue()

    def _row_from_snapshot(self, ts: float, snap: dict) -> dict | None:
        arms = snap.get("arms") or {}
        main = self.cfg.home.get("arm") or "left"
        left = arms.get(main) or {}
        joints = [float(v) for v in (left.get("joints") or [])][:7]
        pose = [float(v) for v in (left.get("pose") or [])][:6]
        if len(joints) < 7 or len(pose) < 6:
            return None
        state = joints + pose
        if self.cfg.record_right_arm:
            other = arms.get("right" if main == "left" else "left") or {}
            rj = [float(v) for v in (other.get("joints") or [])][:7]
            rp = [float(v) for v in (other.get("pose") or [])][:6]
            if len(rj) < 7 or len(rp) < 6:
                return None
            state = state + rj + rp
        ee_pos = None
        ees = snap.get("end_effectors") or {}
        if isinstance(ees, dict):
            ees = ees.values()
        for ee in ees:
            # 与主臂同侧的第一个末端通道即夹爪开合
            if ee.get("arm") == main and ee.get("position_raw") is not None:
                ee_pos = float(ee.get("position_raw", 0))
                break
        if ee_pos is None:
            ee_pos = 0.0
        if self.cfg.record_right_arm:          # dual13：左位姿 6 + 夹爪 + 右位姿 6
            action = pose + [ee_pos] + rp
        elif self.cfg.action_format == "libero7":
            action = pose + [ee_pos]
        else:  # hs5：x,y,z,rz + gripper（与 hs_robot_dqcfql merged 数据集一致）
            action = pose[:4] + [ee_pos]
        return {
            "observation.state": state,
            "action": action,
            "observation.force_left": [float(v) for v in (left.get("force") or [0.0] * 6)][:6],
            "observation.gripper_left": [ee_pos],
        }

    def _run(self):
        period = float(self.cfg.vision_period_ms) / 1000.0
        while not self._stop_evt.is_set():
            tick = time.time()
            if not self._pause_evt.is_set():
                try:
                    snap = self.sampler.snapshot()
                    row = self._row_from_snapshot(tick, snap)
                    if row is None:
                        self._dropped += 1
                    else:
                        ok = True
                        for cam in self._cam_names:
                            try:
                                jpeg, seq, _ = self.sampler.cell.camera_frame(cam)
                            except KeyError:
                                ok = False
                                break
                            if jpeg is None:
                                ok = False
                                break
                            if seq != self._last_seq.get(cam, -1):
                                self._last_jpeg[cam] = jpeg
                                self._last_seq[cam] = seq
                            frame = self._process_jpeg(cam, self._last_jpeg[cam])
                            proc = self._procs.get(cam)
                            if proc is None or proc.poll() is not None:
                                ok = False
                                break
                            try:
                                proc.stdin.write(frame)
                            except (BrokenPipeError, OSError):
                                ok = False
                                break
                        if ok:
                            n = len(self._rows)
                            row.update({
                                # 官方 LeRobot 约定：timestamp = frame_index / fps 的名义网格，
                                # 与 mp4 帧时刻严格一致（壁钟时间会差几 ms，解码容差仅 0.0001s）。
                                "timestamp": round(n / self._fps, 6),
                                "frame_index": n,
                                "episode_index": self._episode_index,
                                "task_index": 0,
                            })
                            self._rows.append(row)
                        else:
                            self._dropped += 1
                except Exception as exc:  # noqa: BLE001
                    logger.warning("采集 tick 异常：%s", exc)
                    self._dropped += 1
            # 粗睡 + 尾部自旋（同 robot_bridge.Sampler 的节拍策略）
            deadline = tick + period
            while not self._stop_evt.is_set():
                remain = deadline - time.time()
                if remain <= 0:
                    break
                if remain > 0.002:
                    self._stop_evt.wait(min(remain - 0.001, period))
                else:
                    time.sleep(0)

    # ------------------------------------------------------------ 落盘
    def _finalize(self) -> dict:
        import pyarrow as pa
        import pyarrow.parquet as pq

        frames = len(self._rows)
        ds = self._dataset_dir
        ep = self._episode_index
        # 0) 配置快照随数据集落盘：记录本集采集时的全部参数（采样周期/
        #    裁剪/双臂开关/初始位姿等），以后改全局配置也不会丢这个数据集的来历。
        (ds / "meta").mkdir(parents=True, exist_ok=True)
        (ds / "meta" / "collect_config.json").write_text(
            json.dumps(asdict(self.cfg), ensure_ascii=False, indent=2))
        # 1) 关 ffmpeg → mp4 就位
        for cam, proc in self._procs.items():
            try:
                proc.stdin.close()
            except (BrokenPipeError, OSError):
                pass
            err = (proc.stderr.read() or b"").decode("utf-8", "replace")[:400] if proc.stderr else ""
            proc.wait(timeout=60)
            tmp = ds / "videos" / f"observation.images.{cam}" / "chunk-000" / f".file-{ep:03d}.tmp.mp4"
            final = tmp.with_name(f"file-{ep:03d}.mp4")
            if tmp.exists() and tmp.stat().st_size > 0:
                tmp.replace(final)
            elif err:
                logger.warning("%s 编码警告：%s", cam, err)
        self._procs.clear()

        # 3) tasks.parquet（全量重写；同任务文本去重合并）——先定 task_id 再写数据
        tasks_path = ds / "meta" / "tasks.parquet"
        old_tasks: dict[str, int] = {}
        if tasks_path.exists():
            tbl = pq.read_table(tasks_path)
            for i, row in enumerate(tbl.to_pylist()):
                old_tasks[str(row.get("task") or row.get("__index_level_0__") or "")] = i
        task_id = old_tasks.get(self.cfg.task, len(old_tasks))
        old_tasks.setdefault(self.cfg.task, task_id)
        tq = pa.table({"task_index": pa.array(list(old_tasks.values()), pa.int64()),
                       "task": pa.array(list(old_tasks.keys()), pa.string())})
        pq.write_table(tq, tasks_path)
        for r in self._rows:
            r["task_index"] = task_id

        # 2) 每帧一行 parquet（列顺序对齐 features 声明）
        def pack_float(key: str, width: int):
            return pa.array([r[key] if r.get(key) is not None else [0.0] * width for r in self._rows],
                             type=pa.list_(pa.float32()))
        active = {"observation.state": 26 if self.cfg.record_right_arm else 13,
                  "action": 13 if self.cfg.record_right_arm else (5 if self.cfg.action_format == "hs5" else 7)}
        if self.cfg.record_force:
            active["observation.force_left"] = 6
        data = {}
        for key, width in active.items():
            data[key] = pack_float(key, width)
        if self.cfg.record_gripper:
            # shape=[1] 的列按 LeRobot 官方约定必须是标量列（lerobot feature_utils
            # 把 shape (1,) 映射为标量 float；存 1 元素 list 会导致官方
            # LeRobotDataset 加载时报 Couldn't cast list<float> to float）。
            data["observation.gripper_left"] = pa.array(
                [float((r.get("observation.gripper_left") or [0.0])[0]) for r in self._rows],
                type=pa.float32())
        for key in ("timestamp", "frame_index", "episode_index", "task_index"):
            data[key] = pa.array([r[key] for r in self._rows],
                                 type=pa.float32() if key == "timestamp" else pa.int64())
        # 全局帧号 index：本集之前的总帧数（v3 数据集约定，datasets.html 直接展示）
        base = 0
        info_path = ds / "meta" / "info.json"
        if info_path.exists():
            try:
                base = int(json.loads(info_path.read_text()).get("total_frames") or 0)
            except (json.JSONDecodeError, OSError, ValueError):
                base = 0
        data["index"] = pa.array([base + i for i in range(frames)], pa.int64())
        pq.write_table(pa.table(data), ds / "data" / "chunk-000" / f"file-{ep:03d}.parquet")

        # 4) episodes 索引（全量重写：每集一行 + 各路视频时间轴）
        fps_map = self._fps_map(ds)
        fps_map[str(ep)] = self._fps
        (ds / "meta" / ".fps_map.json").write_text(json.dumps(fps_map))
        id_to_text = {tid: text for text, tid in old_tasks.items()}
        rows = []
        for f in sorted((ds / "data" / "chunk-000").glob("file-*.parquet")):
            i = int(f.stem.split("-")[1])
            t = pq.read_table(f)
            n = t.num_rows
            if n == 0:  # 防御：空集不进索引（不应该出现，但绝不让它炸掉落盘）
                logger.warning("episodes 索引跳过空文件 %s", f.name)
                continue
            tid = int(t["task_index"][0].as_py())
            entry = {"episode_index": i, "length": n, "task_index": tid,
                     # train.py 的 preprocess 要求 tasks 列（该集任务文本，长度 1 的列表）
                     "tasks": [id_to_text.get(tid, self.cfg.task)]}
            for cam in self._cam_names:
                vkey = f"videos/observation.images.{cam}"
                entry[vkey + "/chunk_index"] = 0
                entry[vkey + "/file_index"] = i
                entry[vkey + "/from_timestamp"] = 0.0
                entry[vkey + "/to_timestamp"] = n / float(fps_map.get(str(i), self._fps))
            rows.append(entry)
        if rows:
            pq.write_table(pa.Table.from_pylist(rows),
                           ds / "meta" / "episodes" / "chunk-000" / "file-000.parquet")

        # 5) info.json（特征声明按配置生成）
        features = {}
        def img_feature(cam: str) -> dict:
            spec = (self.cfg.cameras or {}).get(cam) or {}
            crop = spec.get("crop") or [0, 0, 640, 480]
            resize = spec.get("resize") or []
            w, h = (int(resize[0]), int(resize[1])) if resize else (int(crop[2]), int(crop[3]))
            return {"dtype": "video", "shape": [h, w, 3],
                    "names": ["height", "width", "channel"], "fps": self._fps}
        for cam in self._cam_names:
            features[f"observation.images.{cam}"] = img_feature(cam)
        features["observation.state"] = {"dtype": "float32",
                                        "shape": [26 if self.cfg.record_right_arm else 13],
                                        "names": ["state"], "fps": self._fps}
        features["action"] = {"dtype": "float32",
                              "shape": [13 if self.cfg.record_right_arm else (5 if self.cfg.action_format == "hs5" else 7)],
                              "names": ["actions"], "fps": self._fps}
        if self.cfg.record_force:
            features["observation.force_left"] = {"dtype": "float32", "shape": [6], "names": ["force"], "fps": self._fps}
        if self.cfg.record_gripper:
            features["observation.gripper_left"] = {"dtype": "float32", "shape": [1], "names": ["gripper"], "fps": self._fps}
        for key in ("timestamp", "frame_index", "episode_index", "index", "task_index"):
            features[key] = {"dtype": "float32" if key == "timestamp" else "int64",
                              "shape": [1], "names": None, "fps": self._fps}
        total_frames = sum(r["length"] for r in rows)
        info = {
            "codebase_version": "v3.0",
            "robot_type": "hsr_er_dr705",
            "total_episodes": len(rows),
            "total_frames": total_frames,
            "total_tasks": len(old_tasks),
            "chunks_size": 1000,
            "fps": self._fps,
            "splits": {"train": f"0:{len(rows)}"},
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
            "features": features,
        }
        (ds / "meta" / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=4))
        self._save_config()
        sync = self._sync_to_ps(ds)
        return {"episode_index": ep, "frames": frames, "dropped": self._dropped,
                "dataset": str(ds), "seconds": round(time.time() - self._started_at, 1),
                "task": self.cfg.task, "task_index": task_id, "sync": sync}

    def _sync_to_ps(self, ds: Path) -> dict | None:
        """把本集产物 scp 到训练服务器（ps 与 gm-OMEN 之间只有 SSH）。

        只推增量文件：本集 mp4 + parquet + meta；失败不影响落盘，页面会显示错误。
        """
        if not self.sync_to:
            return None
        import subprocess as sp
        host, _, remote_dir = self.sync_to.rpartition(":")
        if not host or not remote_dir:
            return {"error": f"--sync-to 格式应为 user@host:/path，得到 {self.sync_to!r}"}
        ep = self._episode_index
        started = time.time()
        try:
            # 先保证远程目录结构（视频目录名 = LeRobot video_key = observation.images.<cam>）
            sp.run(["ssh", "-o", "ConnectTimeout=10", host,
                    f"mkdir -p {remote_dir}/{ds.name}/meta/episodes/chunk-000 "
                    f"{remote_dir}/{ds.name}/data/chunk-000 "
                    + " ".join(f"{remote_dir}/{ds.name}/videos/observation.images.{c}/chunk-000"
                               for c in self._cam_names)],
                   check=True, timeout=60, stdin=subprocess.DEVNULL)
            transfers = [
                (ds / "meta" / "info.json", f"{remote_dir}/{ds.name}/meta/"),
                (ds / "meta" / "collect_config.json", f"{remote_dir}/{ds.name}/meta/"),
                (ds / "meta" / "tasks.parquet", f"{remote_dir}/{ds.name}/meta/"),
                (ds / "meta" / ".fps_map.json", f"{remote_dir}/{ds.name}/meta/"),
                (ds / "meta" / "episodes" / "chunk-000" / "file-000.parquet",
                 f"{remote_dir}/{ds.name}/meta/episodes/chunk-000/"),
                (ds / "data" / "chunk-000" / f"file-{ep:03d}.parquet",
                 f"{remote_dir}/{ds.name}/data/chunk-000/"),
            ]
            for cam in self._cam_names:
                transfers.append(
                    (ds / "videos" / f"observation.images.{cam}" / "chunk-000" / f"file-{ep:03d}.mp4",
                     f"{remote_dir}/{ds.name}/videos/observation.images.{cam}/chunk-000/"))
            for src, dst in transfers:
                if not src.exists():
                    continue
                sp.run(["scp", "-o", "ConnectTimeout=10", str(src), f"{host}:{dst}"],
                       check=True, timeout=300, stdin=subprocess.DEVNULL)
            return {"to": self.sync_to, "seconds": round(time.time() - started, 1)}
        except Exception as exc:  # noqa: BLE001
            return {"error": str(exc)[:300]}

    def _save_config(self) -> None:
        try:
            self.cfg_path.write_text(json.dumps(asdict(self.cfg), ensure_ascii=False, indent=2))
        except OSError as exc:
            logger.warning("配置保存失败：%s", exc)

    # ------------------------------------------------------------ 状态
    def status(self) -> dict:
        with self._stat_lock:
            frames = len(self._rows)
        ds = self._dataset_dir
        # 累计集数：无论录制中还是空闲都报——连续采集几十条时页面要显示
        # 「本数据集已存 N 集」，否则用户不知道自己采到第几条了。
        total_eps, total_frames = 0, 0
        target = ds or self._out_dir()
        info = target / "meta" / "info.json"
        if info.exists():
            try:
                m = json.loads(info.read_text())
                total_eps = int(m.get("total_episodes") or 0)
                total_frames = int(m.get("total_frames") or 0)
            except (json.JSONDecodeError, OSError):
                pass
        return {
            "state": self.state,
            "episode_index": self._episode_index if self.state != "idle" else None,
            "frames": frames if self.state != "idle" else None,
            "dropped": self._dropped if self.state != "idle" else None,
            "fps_target": self._fps if self.state != "idle" else None,
            "elapsed_s": round(time.time() - self._started_at, 1) if self.state != "idle" else None,
            "dataset": str(ds) if ds else str(target),
            "cameras": self._cam_names if self.state != "idle" else [],
            "total_episodes": total_eps,
            "total_frames": total_frames,
        }


# ---------------------------------------------------------------- HTTP
class Collector:
    def __init__(self, sampler: Sampler, cfg_path: Path, sync_to: str = ""):
        self.sampler = sampler
        self.cfg = load_config(cfg_path)
        self.cfg_path = cfg_path
        self.recorder = EpisodeRecorder(sampler, self.cfg, cfg_path, sync_to)

    def update_config(self, body: dict) -> dict:
        if self.recorder.state != "idle":
            raise RuntimeError("录制中不能改配置（先停止当前 episode）")
        for key in ("root", "dataset", "task", "vision_period_ms", "scalar_period_ms",
                    "action_format", "record_force", "record_gripper", "cameras", "home", "record_right_arm"):
            if key in body:
                setattr(self.cfg, key, body[key])
        self.cfg.validate()
        self.recorder._save_config()
        return asdict(self.cfg)

    def release_cameras(self) -> dict:
        """把相机让给别的程序：停流、释放设备。控制器读取不受影响。"""
        if self.recorder.state != "idle":
            raise RuntimeError(
                f"录制/待命中不能释放相机（当前状态 {self.recorder.state}），先停止录制或取消待命")
        return {"released": True, "cameras": self.sampler.cell.release_cameras(),
                "note": "相机已释放，其他程序现在可以打开；对方用完后点「恢复相机」"}

    def start_cameras(self) -> dict:
        """重新打开相机（会每 3s 重试直到成功）。"""
        return {"released": False, "cameras": self.sampler.cell.start_cameras(),
                "note": "相机重新打开中；若还被别的程序占着，会每 3s 重试一次（状态显示 busy）"}

    def datasets(self) -> list[dict]:
        root = Path(self.cfg.root)
        out = []
        if not root.exists():
            return out
        for d in sorted(root.iterdir()):
            info = d / "meta" / "info.json"
            if not info.is_file():
                continue
            try:
                meta = json.loads(info.read_text())
            except (json.JSONDecodeError, OSError):
                continue
            size = sum(f.stat().st_size for f in d.glob("**/*.mp4")) + \
                sum(f.stat().st_size for f in d.glob("**/*.parquet"))
            out.append({"name": d.name, "path": str(d),
                        "episodes": meta.get("total_episodes"),
                        "frames": meta.get("total_frames"),
                        "fps": meta.get("fps"),
                        "gb": round(size / 2**30, 3),
                        "tasks": meta.get("total_tasks")})
        return out


class Handler(BaseHTTPRequestHandler):
    collector: Collector
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        if os.environ.get("COLLECTOR_VERBOSE"):
            logger.info("%s - %s", self.address_string(), fmt % args)

    def _json(self, payload, status=200):
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if not length:
            return {}
        try:
            return json.loads(self.rfile.read(length).decode() or "{}")
        except json.JSONDecodeError as exc:
            raise ValueError(f"请求体不是合法 JSON：{exc}") from exc

    def do_OPTIONS(self):  # noqa: N802
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        route = parsed.path.rstrip("/")
        try:
            if route == "/api/health":
                snap = self.collector.sampler.snapshot()
                return self._json({
                    "ok": True,
                    "connected": snap.get("connected"),
                    "cameras": snap.get("cameras"),
                    "cameras_released": bool(snap.get("cameras_released")),
                    "allow_motion": False,
                    "note": "采集后端只读；运动指令请走状态桥 /api/cmd",
                    "pid": os.getpid(),
                    "server_ts": round(time.time(), 3),
                })
            if route == "/api/state":
                return self._json(self.collector.sampler.snapshot())
            if route == "/api/episode/status":
                return self._json(self.collector.recorder.status())
            if route == "/api/config":
                return self._json(asdict(self.collector.cfg))
            if route == "/api/config/file":
                # 配置文件原文（只读）——页面保存后可点开核对落盘内容
                return self._json({"path": str(self.collector.cfg_path),
                                   "exists": self.collector.cfg_path.exists(),
                                   "content": self.collector.cfg_path.read_text()
                                   if self.collector.cfg_path.exists() else ""})
            if route == "/api/datasets":
                return self._json({"root": self.collector.cfg.root,
                                   "datasets": self.collector.datasets()})
            if route.startswith("/api/frame/"):
                name = route.rsplit("/", 1)[-1]
                query = {k: v[0] for k, v in urllib.parse.parse_qs(parsed.query).items()}
                snap = self.collector.sampler.snapshot()
                cam = next((c for c in (snap.get("cameras") or []) if c["name"] == name), None)
                if cam is None or cam.get("state") != "streaming":
                    return self._json({"error": f"相机 {name} 不可用（{cam.get('state') if cam else '未枚举'}）"}, 503)
                spec = (self.collector.cfg.cameras or {}).get(name) or {}
                jpeg, seq, ts = self.collector.sampler.cell.camera_frame(name)
                if jpeg is None:
                    return self._json({"error": "暂无帧"}, 503)
                # ?raw=1：跳过裁剪/缩放，返回原始帧（页面拖框选裁剪时要在原图上画框）
                if query.get("raw") in ("1", "true", "yes"):
                    data = jpeg
                else:
                    data = self.collector.recorder._process_jpeg(name, jpeg)
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("X-Frame-Seq", str(seq))
                self.send_header("X-Frame-Ts", f"{ts:.3f}")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(data)
                return None
            return self._json({"error": "not found"}, 404)
        except (BrokenPipeError, ConnectionResetError):
            return None
        except Exception as exc:  # noqa: BLE001
            logger.exception("GET %s 失败", route)
            return self._json({"error": str(exc)}, 500)

    def do_POST(self):  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        route = parsed.path.rstrip("/")
        try:
            body = self._body()
            rec = self.collector.recorder
            if route == "/api/config":
                return self._json({"ok": True, "config": self.collector.update_config(body)})
            if route == "/api/episode/start":
                return self._json({"ok": True, **rec.start(body)})
            if route == "/api/episode/arm":
                return self._json({"ok": True, **rec.arm(body)})
            if route == "/api/episode/disarm":
                return self._json({"ok": True, **rec.disarm()})
            if route == "/api/episode/pause":
                return self._json({"ok": True, **rec.pause()})
            if route == "/api/episode/resume":
                return self._json({"ok": True, **rec.resume()})
            if route == "/api/episode/stop":
                return self._json({"ok": True, **rec.stop()})
            if route == "/api/home/save":
                pose = body.get("pose") or []
                if len(pose) < 6:
                    raise ValueError("pose 需要 6 个数值")
                home = dict(self.collector.cfg.home)
                home["arm"] = body.get("arm") or home.get("arm") or "left"
                home["pose"] = [float(v) for v in pose[:6]]
                home["gripper"] = body.get("gripper", home.get("gripper"))
                self.collector.update_config({"home": home})
                return self._json({"ok": True, "home": home})
            # 相机让出 / 恢复：别的同事临时要用相机时，页面上点一下即可，不用重启采集进程
            if route == "/api/cameras/release":
                return self._json({"ok": True, **self.collector.release_cameras()})
            if route == "/api/cameras/open":
                return self._json({"ok": True, **self.collector.start_cameras()})
            return self._json({"error": "not found"}, 404)
        except RuntimeError as exc:
            return self._json({"error": str(exc)}, 409)
        except ValueError as exc:
            return self._json({"error": str(exc)}, 400)
        except (BrokenPipeError, ConnectionResetError):
            return None
        except Exception as exc:  # noqa: BLE001
            logger.exception("POST %s 失败", route)
            return self._json({"error": str(exc)}, 500)


def main() -> int:
    parser = argparse.ArgumentParser(description="HS 数据采集后端（LeRobot v3 落盘）")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8011)
    parser.add_argument("--ip", default="192.168.1.10", help="控制器地址")
    parser.add_argument("--root", default="/home/gm/hs_data", help="数据集根目录")
    parser.add_argument("--sync-to", default="gm@172.16.107.56:/home/gm/data/Xvla/datasets_real",
                        help="episode 落盘后 scp 同步目标（user@host:/path；空字符串关闭）")
    parser.add_argument("--fast-period-ms", type=float, default=50.0)
    parser.add_argument("--vision-period-ms", type=float, default=50.0)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")

    from HSrealRobot import HsCellConfig
    cfg = HsCellConfig(ip=args.ip, fast_period_ms=args.fast_period_ms,
                       vision_period_ms=args.vision_period_ms)
    sampler = Sampler(cfg)
    sampler.start()
    collector = Collector(sampler, Path(args.root) / ".collector_config.json",
                           sync_to=args.sync_to)
    collector.cfg.root = args.root if not collector.cfg_path.exists() else collector.cfg.root
    Handler.collector = collector

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    logger.info("采集后端监听 http://%s:%d （控制器 %s，根目录 %s）",
                args.host, args.port, args.ip, collector.cfg.root)
    logger.info("注意：本进程独占相机；状态桥请用 --no-cameras 启动。运动指令仍走状态桥。")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("收到中断")
    finally:
        server.server_close()
        if collector.recorder.state in ("recording", "paused"):
            logger.info("退出前收尾当前 episode")
            try:
                collector.recorder.stop()
            except Exception as exc:  # noqa: BLE001
                logger.warning("收尾失败：%s", exc)
        sampler.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
