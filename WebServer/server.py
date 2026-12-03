#!/usr/bin/env python3
"""WebServer — 数据集浏览器 / 播放器（LeRobot v3 格式，零额外依赖）。

自动识别项目内的数据集目录（含 `meta/info.json` 与 `data/**/*.parquet`），
按 episode 浏览与播放，逐帧展示全部标量字段（含 timestamp）与两路相机画面。

用法：
    python WebServer/server.py [--root DIR]... [--port 8931] [--host 0.0.0.0]

仅依赖 http.server / pyarrow / numpy / pillow —— 都在项目 .venv 内。
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import mimetypes
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

import trainer as training
import inference as inferring

TRAINER = training.Trainer()
INFER = inferring.Inferencer()
RUNS_LOG = training.RUNS / ".infer.log"

HERE = Path(__file__).resolve().parent
STATIC = HERE / "static"
CACHE = HERE / ".cache"

# 页面路由：主入口 / 数据集浏览 / 训练控制台
PAGES = {
    "/": "index.html",
    "/index.html": "index.html",
    "/datasets": "datasets.html",
    "/datasets/": "datasets.html",
    "/train": "train.html",
    "/train/": "train.html",
    "/robot": "robot.html",
    "/robot/": "robot.html",
    "/infer": "infer.html",
    "/infer/": "infer.html",
    "/collect": "collect.html",
    "/collect/": "collect.html",
    "/mission": "missions.html",
    "/mission/": "missions.html",
}

# 真机状态桥：只读采样进程必须跑在有硬件访问权的机器上（gm-OMEN 有线网口）。
# 训练服务器到控制器 192.168.1.10:25000 只能完成 TCP 握手、应用层拿不到应答，
# 所以这里做一层 HTTP 代理，而不是本地直连。
# 拓扑：ps 与 gm-OMEN 之间只有 SSH 可达（跨网段，8010 直连不通），因此靠
# gm-OMEN 上的 `ssh -N -R 18010:127.0.0.1:8010 gm@172.16.107.56` 反代到本机回环。
ROBOT_BRIDGE = os.environ.get("XVLA_ROBOT_BRIDGE", "http://127.0.0.1:18010")
ROBOT_BRIDGE_TIMEOUT = float(os.environ.get("XVLA_ROBOT_BRIDGE_TIMEOUT", "4.0"))

# 数据采集后端：与状态桥分离的独立进程（同样跑在 gm-OMEN，独占相机），
# 经 `ssh -N -R 18011:127.0.0.1:8011` 反代到 ps 回环。
# 运动指令不经过它（仍走 ROBOT_BRIDGE），这里只代理采集配置 / episode 生命周期 / 相机帧。
COLLECTOR = os.environ.get("XVLA_COLLECTOR", "http://127.0.0.1:18011")
COLLECTOR_TIMEOUT = float(os.environ.get("XVLA_COLLECTOR_TIMEOUT", "8.0"))

# 3D 鼠标遥操作后端（gm-OMEN :8012 → 反代 18012），同样透明代理
TELEOP = os.environ.get("XVLA_TELEOP", "http://127.0.0.1:18012")

# 任务后端（gm-OMEN :8013 → 反代 18013）：三个 mission 的配置与启动/停止，同样透明代理。
MISSIONS = os.environ.get("XVLA_MISSIONS", "http://127.0.0.1:18013")
# 这几条要等预检、控制器应答、视觉环境里的 Z 高度工具，或逐级升级的停止信号，单独放宽超时。
MISSION_SLOW_ROUTES = ("/api/mission/start", "/api/mission/stop", "/api/mission/dry-run",
                       "/api/mission/grasp-z", "/api/mission/pose")
MISSION_TIMEOUT = float(os.environ.get("XVLA_MISSIONS_TIMEOUT", "90.0"))

# 帧级固定字段（前端表格按这个顺序渲染）
FRAME_FIELDS = ("episode_index", "frame_index", "timestamp", "task_index", "index")
VECTOR_FIELDS = ("observation.state", "action")
# 遍历时跳过的目录：虚拟环境/版本库/缓存里不可能有数据集，扫进去会很慢
SKIP_DIRS = {
    ".git", ".hg", ".svn", ".venv", "venv", "env", "node_modules", "__pycache__",
    ".cache", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".tox", ".ipynb_checkpoints",
    "site-packages", "dist-info", ".claude", ".workbuddy", ".idea", ".vscode",
}
EPISODE_CACHE_SIZE = 4
SCAN_TTL = 20.0  # 秒；自动识别结果缓存这么久，避免每个请求都遍历磁盘
#: LeRobot v3 的 video 字段要靠 ffmpeg 解码（系统包，不引额外 Python 依赖）。
FFMPEG = os.environ.get("XVLA_FFMPEG", "ffmpeg")


def _split_mjpeg(blob: bytes) -> list[bytes]:
    """把 ffmpeg 输出的连续 JPEG 流按 SOI/EOI 拆成单帧。

    JPEG 熵编码段里不会出现未转义的 ``FF D9``，所以按标记切是安全的。
    """
    frames: list[bytes] = []
    cursor = 0
    size = len(blob)
    while cursor < size:
        start = blob.find(b"\xff\xd8\xff", cursor)
        if start < 0:
            break
        end = blob.find(b"\xff\xd9", start + 3)
        if end < 0:
            break
        frames.append(blob[start:end + 2])
        cursor = end + 2
    return frames


# ---------------------------------------------------------------- 数据集发现

def discover(root: Path, max_depth: int = 4) -> list[Path]:
    """在 root 下寻找 LeRobot v3 数据集：meta/info.json + data/**/*.parquet。"""
    root = root.resolve()
    base = len(root.parts)
    found: list[Path] = []
    for dirpath, dirnames, _ in os.walk(root):
        cur = Path(dirpath)
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        if len(cur.parts) - base > max_depth:
            dirnames[:] = []
            continue
        info = cur / "meta" / "info.json"
        if info.is_file() and any((cur / "data").glob("**/*.parquet")):
            found.append(cur)
            dirnames[:] = []  # 命中数据集后不再深入（避免把子目录当新数据集）
    return found


def dataset_id(root: Path, ds: Path) -> str:
    try:
        return ds.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return ds.name


def resolve_dataset(root: Path, ds_id: str) -> Path:
    """把 URL 里的数据集 id 还原成路径，拒绝越界访问。"""
    candidate = (root / ds_id).resolve()
    if root.resolve() not in candidate.parents and candidate != root.resolve():
        raise ValueError("dataset path escapes root")
    if not (candidate / "meta" / "info.json").exists():
        raise ValueError(f"not a dataset: {ds_id}")
    return candidate


# ---------------------------------------------------------------- 索引

class Dataset:
    """一个数据集的惰性索引。标量列常驻内存，图像按 episode 解码后 LRU 缓存。"""

    def __init__(self, root: Path, path: Path):
        self.root = root
        self.path = path
        self.id = dataset_id(root, path)
        self._info_mtime = -1
        self._refresh_info()
        self._lock = threading.Lock()
        self._index: dict | None = None
        self._index_sig: str | None = None
        self._frames: OrderedDict[int, list] = OrderedDict()
        self._images: OrderedDict[int, list] = OrderedDict()
        self._tasks: dict[int, str] | None = None

    # -- 元数据 ------------------------------------------------------
    def _refresh_info(self) -> None:
        """info.json 按mtime 失效重读：采集端每次落盘都会改写它（总数/维度/相机），
        长驻进程若只在构造时读一次，页面永远展示旧声明。"""
        p = self.path / "meta" / "info.json"
        try:
            m = int(p.stat().st_mtime)
            if m != self._info_mtime:
                self.info = json.loads(p.read_text())
                self._info_mtime = m
        except (OSError, json.JSONDecodeError):
            if not hasattr(self, "info"):
                raise

    def tasks(self) -> dict[int, str]:
        """``task_index`` → 任务文字。

        任务文字所在的列名不统一，两种都见过：
        * ``__index_level_0__`` —— pandas 把索引写成了列（libero_src 是这种）
        * ``task`` —— 普通列（HS 真机合并后的数据是这种）
        所以按"除了 task_index 之外的第一列"来取，而不是写死列名。
        """
        if self._tasks is None:
            tbl = pq.read_table(self.path / "meta/tasks.parquet")
            names = list(tbl.schema.names)
            text_col = next(
                (n for n in ("__index_level_0__", "task") if n in names),
                next((n for n in names if n != "task_index"), None),
            )
            out: dict[int, str] = {}
            for i, row in enumerate(tbl.to_pylist()):
                key = row.get("task_index", i)
                try:
                    key = int(key)
                except (TypeError, ValueError):
                    key = i
                out[key] = str(row.get(text_col, "")) if text_col else ""
            self._tasks = out
        return self._tasks

    def features(self) -> dict:
        return dict(self.info.get("features", {}))

    def cameras(self) -> list[str]:
        """图像字段。v3 里相机有两种存法，都要认：

        * ``dtype == "image"`` —— 每帧一张图直接存在 parquet 里（libero_src 是这种）
        * ``dtype == "video"`` —— 整段 episode 编码成一个 mp4（HS 真机数据是这种）
        """
        return [k for k, v in self.features().items()
                if v.get("dtype") in ("image", "video")]

    def camera_kinds(self) -> dict[str, str]:
        return {k: v.get("dtype") for k, v in self.features().items()
                if v.get("dtype") in ("image", "video")}

    def scalar_columns(self) -> list[str]:
        """除图像/视频外的所有列 —— 逐帧表格要完整展示它们。"""
        return [k for k, v in self.features().items()
                if v.get("dtype") not in ("image", "video")]

    def _shape(self, key: str) -> int | None:
        v = self.features().get(key)
        if not v:
            return None
        shape = v.get("shape")
        return int(shape[0]) if shape else None

    def summary(self) -> dict:
        self._refresh_info()
        idx = self.index()
        declared = self.info.get("total_episodes")
        return {
            "id": self.id,
            "path": str(self.path),
            "codebase_version": self.info.get("codebase_version"),
            "robot_type": self.info.get("robot_type"),
            "fps": self.info.get("fps"),
            "chunk_size": self.info.get("chunks_size"),
            "total_frames": idx["total_frames"],
            "total_episodes": len(idx["episodes"]),
            "declared_episodes": declared,
            "declared_frames": self.info.get("total_frames"),
            "is_subset": bool(declared and len(idx["episodes"]) < int(declared)),
            "data_files": idx["file_count"],
            "cameras": self.cameras(),
            "camera_kinds": self.camera_kinds(),
            "columns": self.scalar_columns(),
            "state_dim": self._shape("observation.state"),
            "action_dim": self._shape("action"),
            "tasks": len(self.tasks()),
            "indexed_at": idx["indexed_at"],
            "build_seconds": idx["build_seconds"],
        }

    # -- 建索引 ------------------------------------------------------
    def _files_sig(self) -> str:
        files = sorted(self.path.glob("data/**/*.parquet"))
        return "|".join(f"{p.relative_to(self.path)}:{p.stat().st_size}:{int(p.stat().st_mtime)}"
                       for p in files)

    def _index_path(self) -> Path:
        digest = hashlib.sha1(f"v3|{self.path}|{self._files_sig()}".encode()).hexdigest()[:16]
        return CACHE / f"index_{digest}.json"

    def index(self) -> dict:
        # 文件签名变了就要重建：内存缓存不能永久有效（采集端会增删 episode 文件，
        # 长驻进程否则永远展示首次索引时的旧计数）
        sig = self._files_sig()
        if self._index is not None and self._index_sig == sig:
            return self._index
        with self._lock:
            sig = self._files_sig()  # 拿锁后重算，避免拿旧签名
            if self._index is not None and self._index_sig == sig:
                return self._index
            path = self._index_path()
            if path.exists():
                try:
                    self._index = json.loads(path.read_text())
                    self._index_sig = sig
                    return self._index
                except (json.JSONDecodeError, OSError):
                    pass
            self._index = self._build_index()
            self._index_sig = sig
            CACHE.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(self._index))
            return self._index

    def _build_index(self) -> dict:
        files = sorted(self.path.glob("data/**/*.parquet"))
        # episodes[ep] = {"length", "task_index", "task", "segments": [[file, row, count]]}
        episodes: dict[int, dict] = {}
        total = 0
        t0 = time.time()
        for file in files:
            rel = file.relative_to(self.path).as_posix()
            tbl = pq.read_table(file, columns=["episode_index", "frame_index", "task_index"])
            ep = tbl["episode_index"].to_numpy()
            fi = tbl["frame_index"].to_numpy()
            ti = tbl["task_index"].to_numpy()
            total += len(ep)
            if not len(ep):
                continue
            # 同一文件内 episode 连续；按分段记录行偏移
            boundaries = np.flatnonzero(np.diff(ep)) + 1
            starts = np.concatenate(([0], boundaries))
            stops = np.concatenate((boundaries, [len(ep)]))
            for s, e in zip(starts, stops):
                key = int(ep[s])
                rec = episodes.setdefault(key, {"length": 0, "task_index": int(ti[s]),
                                                "segments": [], "frame_max": -1})
                rec["segments"].append([rel, int(s), int(e - s)])
                rec["length"] += int(e - s)
                rec["frame_max"] = max(rec["frame_max"], int(fi[s:e].max()))
            print(f"  indexed {rel} ({len(ep)} rows)", flush=True)
        tasks = self.tasks()
        videos = self._episode_video_map()
        ordered = []
        for ep in sorted(episodes):
            rec = episodes[ep]
            ordered.append({
                "ord": len(ordered),
                "episode_index": ep,
                "length": rec["length"],
                "task_index": rec["task_index"],
                "task": tasks.get(rec["task_index"], ""),
                "segments": rec["segments"],
                "videos": videos.get(ep, {}),
            })
        return {
            "episodes": ordered,
            "total_frames": total,
            "file_count": len(files),
            "indexed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "build_seconds": round(time.time() - t0, 1),
        }

    # -- 读 episode ---------------------------------------------------
    def episode(self, ord_or_ep: int) -> dict:
        idx = self.index()
        eps = idx["episodes"]
        rec = next((e for e in eps if e["episode_index"] == ord_or_ep), None)
        if rec is None and 0 <= ord_or_ep < len(eps):
            rec = eps[ord_or_ep]
        if rec is None:
            raise KeyError(f"episode {ord_or_ep} not found")
        ep = rec["episode_index"]
        frames = self._load_frames(rec)
        return {
            "episode_index": ep,
            "ord": rec["ord"] + 1,
            "length": rec["length"],
            "task_index": rec["task_index"],
            "task": rec["task"],
            "segments": rec["segments"],
            "columns": self.scalar_columns(),
            "frames": frames,
        }

    def _load_frames(self, rec: dict) -> list:
        ep = rec["episode_index"]
        if ep in self._frames:
            self._frames.move_to_end(ep)
            return self._frames[ep]
        # 读入数据集声明的全部标量列，未知列原样透传给前端
        cols = self.scalar_columns()
        rows = []
        for rel, start, count in rec["segments"]:
            tbl = pq.read_table(self.path / rel, columns=cols)
            rows.extend(tbl.slice(start, count).to_pylist())
        rows.sort(key=lambda r: r.get("frame_index", 0))
        extra_cols = [c for c in cols if c not in FRAME_FIELDS and c not in VECTOR_FIELDS]
        frames = []
        for n, r in enumerate(rows):
            frames.append({
                "i": n,
                "index": r.get("index"),
                "frame_index": r.get("frame_index"),
                "timestamp": r.get("timestamp"),
                "episode_index": r.get("episode_index"),
                "task_index": r.get("task_index"),
                "state": list(r.get("observation.state") or []),
                "action": list(r.get("action") or []),
                "extra": {c: r.get(c) for c in extra_cols},
            })
        self._frames[ep] = frames
        while len(self._frames) > EPISODE_CACHE_SIZE:
            self._frames.popitem(last=False)
        return frames

    # -- v3 视频字段 --------------------------------------------------
    #
    # ``dtype == "video"`` 的相机不是每帧一张图，而是整段 episode 编码进
    # ``videos/{key}/chunk-XXX/file-YYY.mp4``（h264）。哪一集落在哪个文件、从
    # 第几秒开始，记在 ``meta/episodes/**/*.parquet`` 里：
    #     videos/{key}/chunk_index、file_index、from_timestamp、to_timestamp
    # 抽样时用 ffmpeg 按时间轴切，再把 MJPEG 流按 SOI/EOI 拆回单帧。

    def _video_keys(self) -> list[str]:
        return [k for k, v in self.features().items() if v.get("dtype") == "video"]

    def _episode_video_map(self) -> dict[int, dict]:
        keys = self._video_keys()
        if not keys:
            return {}
        root = self.path / "meta" / "episodes"
        files = sorted(root.glob("**/*.parquet")) if root.exists() else []
        if not files:
            return {}
        fps = float(self.info.get("fps") or 20.0)
        out: dict[int, dict] = {}
        for file in files:
            table = pq.read_table(file)
            for row in table.to_pylist():
                ep = row.get("episode_index")
                if ep is None:
                    continue
                entry: dict[str, dict] = {}
                for key in keys:
                    prefix = f"videos/{key}/"
                    if prefix + "file_index" not in row:
                        continue
                    entry[key] = {
                        "chunk": row.get(prefix + "chunk_index"),
                        "file": row.get(prefix + "file_index"),
                        "from_ts": row.get(prefix + "from_timestamp"),
                        "to_ts": row.get(prefix + "to_timestamp"),
                        "fps": fps,
                    }
                out[int(ep)] = entry
        return out

    def _video_frames(self, rec: dict, key: str) -> list[bytes]:
        """把一集的 mp4 解成逐帧 JPEG。帧数与 ``rec['length']`` 对齐。"""
        meta = (rec.get("videos") or {}).get(key)
        if not meta:
            raise KeyError(f"episode {rec['episode_index']} 缺少 {key} 的视频索引")
        fps = float(meta.get("fps") or self.info.get("fps") or 20.0)
        start = float(meta.get("from_ts") or 0.0)
        end = meta.get("to_ts")
        expect = int(rec["length"])
        duration = (float(end) - start) if end is not None else expect / fps
        # 多要一帧：容器时间戳与帧号未必严格对齐，宁可多解一帧再裁
        duration = max(duration, expect / fps) + 1.0 / fps
        path = (self.path / "videos" / key
                / f"chunk-{int(meta['chunk']):03d}" / f"file-{int(meta['file']):03d}.mp4")
        if not path.exists():
            raise FileNotFoundError(f"视频文件不存在：{path}")
        cmd = [
            FFMPEG, "-v", "error", "-nostdin",
            "-ss", f"{start:.6f}", "-i", str(path),
            "-t", f"{duration:.6f}", "-an", "-sn", "-dn",
            "-f", "image2pipe", "-vcodec", "mjpeg", "-qscale:v", "3", "-",
        ]
        proc = subprocess.run(cmd, capture_output=True, timeout=180)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg 失败：{proc.stderr.decode('utf-8', 'replace')[:300]}")
        frames = _split_mjpeg(proc.stdout)
        if not frames:
            raise RuntimeError("ffmpeg 没有解出任何帧")
        if len(frames) > expect:
            frames = frames[:expect]
        elif len(frames) < expect:  # 末尾补最后一帧，避免前端下标越界
            frames.extend([frames[-1]] * (expect - len(frames)))
        return frames

    def images(self, ord_or_ep: int, start: int, count: int) -> dict:
        from PIL import Image

        idx = self.index()
        rec = next((e for e in idx["episodes"] if e["episode_index"] == ord_or_ep), None)
        if rec is None and 0 <= ord_or_ep < len(idx["episodes"]):
            rec = idx["episodes"][ord_or_ep]
        if rec is None:
            raise KeyError(f"episode {ord_or_ep} not found")
        ep = rec["episode_index"]
        frames = self._load_frames(rec)

        cams = [k for k, v in self.features().items()
                if v.get("dtype") in ("image", "video")][:2]
        if not cams:
            return {"images": [], "total": len(frames), "cameras": []}

        if ep not in self._images:
            kinds = self.camera_kinds()
            per_cam: list[list[bytes]] = []
            for cam in cams:
                if kinds.get(cam) == "video":
                    per_cam.append(self._video_frames(rec, cam))
                else:
                    per_cam.append(self._image_frames(rec, cam))
            length = min(len(per_cam[0]), len(frames))
            rows = [[column[i] if i < len(column) else column[-1] for column in per_cam]
                    for i in range(length)]
            self._images[ep] = rows
            while len(self._images) > EPISODE_CACHE_SIZE:
                self._images.popitem(last=False)

        imgs = self._images[ep]
        chunk = imgs[max(0, start): max(0, start) + max(0, count)]
        return {
            "cameras": cams,
            "camera_kinds": self.camera_kinds(),
            "total": len(imgs),
            "start": start,
            "images": [[base64.b64encode(b).decode() for b in row] for row in chunk],
        }

    def _image_frames(self, rec: dict, cam: str) -> list[bytes]:
        """``dtype == "image"``：每帧一张图，直接从 parquet 读出来转 JPEG。"""
        from PIL import Image

        buf: list[tuple[int, bytes]] = []
        for rel, rs, rc in rec["segments"]:
            tbl = pq.read_table(self.path / rel, columns=["frame_index", cam])
            for r in tbl.slice(rs, rc).to_pylist():
                item = r.get(cam)
                if item is None:
                    continue
                key = r.get("frame_index")
                buf.append((int(key) if key is not None else len(buf), item["bytes"]))
        # 按 frame_index 排序，与 _load_frames 的帧序严格一致
        buf.sort(key=lambda t: t[0])
        encoded = []
        for _, raw in buf:
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            s = io.BytesIO()
            im.save(s, format="JPEG", quality=85, optimize=True)
            encoded.append(s.getvalue())
        return encoded


# ---------------------------------------------------------------- HTTP

class App:
    def __init__(self, roots: list[Path]):
        self.roots = [r.resolve() for r in roots]
        self._datasets: dict[str, Dataset] = {}
        self._lock = threading.Lock()
        self._scanned_at = 0.0

    def all(self, rescan: bool = False) -> list[Dataset]:
        with self._lock:
            if rescan or not self._datasets or time.monotonic() - self._scanned_at > SCAN_TTL:
                for root in self.roots:
                    for ds in discover(root):
                        key = str(ds.resolve())
                        if key not in self._datasets:
                            try:
                                self._datasets[key] = Dataset(root, ds.resolve())
                            except Exception as exc:  # noqa: BLE001
                                print(f"skip {ds}: {exc}", file=sys.stderr)
                self._scanned_at = time.monotonic()
            return list(self._datasets.values())

    def get(self, ds_id: str) -> Dataset:
        for ds in self.all():
            if ds.id == ds_id or str(ds.path) == ds_id:
                return ds
        raise KeyError(f"dataset {ds_id} not found")


APP: App


class Handler(BaseHTTPRequestHandler):
    server_version = "XvlaWebServer/0.1"

    def log_message(self, fmt, *args):
        if "/api/" not in (args[0] if args else ""):
            return
        sys.stderr.write("%s %s\n" % (self.address_string(), fmt % args))

    # -- helpers --
    def _json(self, payload, status=200):
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path: Path):
        if not path.exists() or not path.is_file():
            self.send_error(404)
            return
        stat = path.stat()
        # 孪生用的网格（STL/GLB/DAE，单个最大 8 MB）不常变，给它长缓存；
        # 其余按 mtime 做协商缓存，改完刷新就能看到，不必关心 cache-busting。
        suffix = path.suffix.lower()
        if suffix in {".stl", ".glb", ".gltf", ".dae", ".obj", ".bin"}:
            cache = "public, max-age=604800"
        else:
            cache = "no-cache"
        mtime = int(stat.st_mtime)
        if self.headers.get("If-Modified-Since") == str(mtime):
            self.send_response(304)
            self.send_header("Last-Modified", str(mtime))
            self.send_header("Cache-Control", cache)
            self.end_headers()
            return
        data = path.read_bytes()
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Last-Modified", str(mtime))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        self.wfile.write(data)

    def _robot_proxy(self, method: str, route: str, query: str, payload=None):
        """透明转发到状态桥，保留状态码与 Content-Type（相机帧是二进制）。

        ``/api/robot/...`` → ``<bridge>/api/...``；失败时返回 502 并给出可执行的
        提示，而不是让页面看到一个空的 200。
        """
        upstream = ROBOT_BRIDGE.rstrip("/") + "/api/" + route[len("/api/robot/"):]
        if query:
            upstream += "?" + query
        data = None
        headers = {}
        seq = frame_ts = None
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode()
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(upstream, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=ROBOT_BRIDGE_TIMEOUT) as response:
                body = response.read()
                status = response.status
                ctype = response.headers.get("Content-Type", "application/octet-stream")
                seq = response.headers.get("X-Frame-Seq")
                # 帧的拍摄时刻要透传，页面才能算「这帧到底多旧」（配合健康接口的时钟偏差）
                frame_ts = response.headers.get("X-Frame-Ts")
        except urllib.error.HTTPError as exc:
            body = exc.read()
            status = exc.code
            ctype = exc.headers.get("Content-Type", "application/json")
            seq = frame_ts = None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            return self._json(
                {
                    "error": f"状态桥不可达（{ROBOT_BRIDGE}）：{reason}。"
                             "在 gm-OMEN 上执行 "
                             "~/anaconda3/envs/lerobot06/bin/python robot_bridge.py --port 8010"
                },
                502,
            )
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if seq is not None:
            self.send_header("X-Frame-Seq", seq)
        if frame_ts is not None:
            self.send_header("X-Frame-Ts", frame_ts)
        self.end_headers()
        if body:
            self.wfile.write(body)
        return None

    def _collector_proxy(self, method: str, route: str, query: str, payload=None, timeout=None):
        """透明转发到采集后端（gm-OMEN :8011 → 反代 18011），与状态桥同构。

        stop 落盘（ffmpeg 冲刷 + scp 同步）可达几十秒，单独放宽超时。
        """
        return self._upstream_proxy(COLLECTOR, "/api/collector/", "采集后端",
                                     method, route, query, payload, timeout,
                                     hint="在 gm-OMEN 上执行 ~/anaconda3/envs/lerobot06/bin/python collector.py --port 8011，"
                                          "并保持 ssh -N -R 18011:127.0.0.1:8011 反代；"
                                          "状态桥需用 --no-cameras 启动（相机被采集后端独占）")

    def _teleop_proxy(self, method: str, route: str, query: str, payload=None, timeout=None):
        """透明转发到 3D 鼠标遥操作后端（gm-OMEN :8012 → 反代 18012）。"""
        return self._upstream_proxy(TELEOP, "/api/teleop/", "遥操作后端",
                                     method, route, query, payload, timeout,
                                     hint="在 gm-OMEN 上执行 ~/anaconda3/envs/lerobot06/bin/python teleop_bridge.py --port 8012，"
                                          "并保持 ssh -N -R 18012:127.0.0.1:8012 反代")

    def _mission_proxy(self, method: str, route: str, query: str, payload=None, timeout=None):
        """透明转发到任务后端（gm-OMEN :8013 → 反代 18013）。"""
        return self._upstream_proxy(MISSIONS, "/api/mission/", "任务后端",
                                     method, route, query, payload, timeout,
                                     hint="在 gm-OMEN 上执行 ~/anaconda3/envs/lerobot06/bin/python mission_bridge.py --port 8013，"
                                          "并保持 ssh -N -R 18013:127.0.0.1:8013 反代")

    def _upstream_proxy(self, base: str, prefix: str, label: str,
                        method: str, route: str, query: str, payload,
                        timeout, hint: str = ""):
        upstream = base.rstrip("/") + "/api/" + route[len(prefix):]
        if query:
            upstream += "?" + query
        data = None
        headers = {}
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode()
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(upstream, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=timeout or COLLECTOR_TIMEOUT) as response:
                body = response.read()
                status = response.status
                ctype = response.headers.get("Content-Type", "application/octet-stream")
                seq = response.headers.get("X-Frame-Seq")
                frame_ts = response.headers.get("X-Frame-Ts")
        except urllib.error.HTTPError as exc:
            body = exc.read()
            status = exc.code
            ctype = exc.headers.get("Content-Type", "application/json")
            seq = frame_ts = None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            return self._json(
                {"error": f"{label}不可达（{base}）：{reason}。{hint}"},
                502,
            )
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if seq is not None:
            self.send_header("X-Frame-Seq", seq)
        if frame_ts is not None:
            self.send_header("X-Frame-Ts", frame_ts)
        self.end_headers()
        if body:
            self.wfile.write(body)
        return None

    def do_GET(self):  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        route = parsed.path
        q = {k: v[0] for k, v in urllib.parse.parse_qs(parsed.query).items()}
        try:
            if route.startswith("/api/robot/"):
                return self._robot_proxy("GET", route, parsed.query)
            if route.startswith("/api/collector/"):
                return self._collector_proxy("GET", route, parsed.query)
            if route.startswith("/api/teleop/"):
                return self._teleop_proxy("GET", route, parsed.query)
            if route.startswith("/api/mission/"):
                return self._mission_proxy("GET", route, parsed.query,
                                           timeout=MISSION_TIMEOUT if route in MISSION_SLOW_ROUTES else None)
            if route.startswith("/api/"):
                return self._api(route, q)
            if route in PAGES:
                return self._file(STATIC / PAGES[route])
            target = (STATIC / route.lstrip("/")).resolve()
            if STATIC.resolve() in target.parents:
                return self._file(target)
            self.send_error(404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:  # noqa: BLE001
            self._json({"error": str(exc)}, 500)

    def do_POST(self):  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        q = {k: v[0] for k, v in urllib.parse.parse_qs(parsed.query).items()}
        try:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            body = json.loads(raw.decode() or "{}")
        except (ValueError, UnicodeDecodeError):
            return self._json({"error": "请求体不是合法 JSON"}, 400)
        try:
            if parsed.path.startswith("/api/robot/"):
                return self._robot_proxy("POST", parsed.path, parsed.query, body or {})
            if parsed.path.startswith("/api/collector/"):
                slow = parsed.path.endswith("/episode/stop") or parsed.path.endswith("/episode/start")
                return self._collector_proxy("POST", parsed.path, parsed.query, body or {},
                                             timeout=180.0 if slow else None)
            if parsed.path.startswith("/api/teleop/"):
                return self._teleop_proxy("POST", parsed.path, parsed.query, body or {})
            if parsed.path.startswith("/api/mission/"):
                return self._mission_proxy("POST", parsed.path, parsed.query, body or {},
                                           timeout=MISSION_TIMEOUT if parsed.path in MISSION_SLOW_ROUTES else None)
            if parsed.path == "/api/train/start":
                if TRAINER is None:
                    raise RuntimeError("训练模块不可用")
                return self._json(TRAINER.start(body or {}))
            if parsed.path == "/api/train/preflight":
                if TRAINER is None:
                    raise RuntimeError("训练模块不可用")
                return self._json(TRAINER.preflight(body or {}))
            if parsed.path == "/api/train/stop":
                if TRAINER is None:
                    raise RuntimeError("训练模块不可用")
                return self._json(TRAINER.stop((body or {}).get("run")))
            if parsed.path == "/api/train/cache/build":
                if TRAINER is None:
                    raise RuntimeError("训练模块不可用")
                return self._json(TRAINER.build_cache(body or {}))
            if parsed.path == "/api/train/cache/stop":
                if TRAINER is None:
                    raise RuntimeError("训练模块不可用")
                return self._json(TRAINER.stop_cache())
            if parsed.path == "/api/infer/start":
                return self._json(INFER.start(body or {}))
            if parsed.path == "/api/infer/stop":
                return self._json(INFER.stop())
        except (BrokenPipeError, ConnectionResetError):
            pass
        except RuntimeError as exc:
            return self._json({"error": str(exc)}, 409)
        except Exception as exc:  # noqa: BLE001
            return self._json({"error": str(exc)}, 500)
        self._json({"error": f"unknown endpoint {parsed.path}"}, 404)

    def _api(self, route: str, q: dict):
        def need(key: str) -> str:
            if key not in q or q[key] == "":
                raise ValueError(f"缺少参数 {key}")
            return q[key]

        try:
            if route == "/api/datasets":
                ds_list = APP.all(rescan=q.get("refresh") in ("1", "true", "yes"))
                return self._json({"datasets": [d.summary() for d in ds_list],
                                   "roots": [str(r) for r in APP.roots]})

            if route == "/api/episodes":
                ds = APP.get(need("ds"))
                eps = ds.index()["episodes"]
                return self._json({
                    "total": len(eps),
                    "episodes": [{k: e[k] for k in
                                  ("ord", "episode_index", "length", "task_index", "task")}
                                 for e in eps],
                })

            if route == "/api/episode":
                ds = APP.get(need("ds"))
                return self._json(ds.episode(int(need("ep"))))

            if route == "/api/images":
                ds = APP.get(need("ds"))
                start = int(q.get("start", 0))
                count = min(64, max(1, int(q.get("count", 32))))
                return self._json(ds.images(int(need("ep")), start, count))

            # -------------------------------------------------- 训练控制台
            if route == "/api/system":
                return self._json(TRAINER.system())

            if route == "/api/train/meta":
                return self._json({
                    "defaults": training.DEFAULTS,
                    "presets": training.PRESETS,
                    "fixed": training.FIXED,
                    "runs_dir": str(training.RUNS),
                    "root": str(training.ROOT),
                })

            if route == "/api/train/runs":
                return self._json({"runs": TRAINER.runs(), "active": TRAINER.active()})

            if route == "/api/train/status":
                active = TRAINER.active()
                sysinfo = TRAINER.system()
                return self._json({"active": active, "system": sysinfo})

            if route == "/api/train/cache":
                return self._json({"job": TRAINER.cache_job()})

            if route == "/api/train/curves":
                return self._json(TRAINER.curves(need("run")))

            if route == "/api/train/log":
                return self._json(TRAINER.log(need("run"),
                                              int(q.get("offset", 0)),
                                              int(q.get("limit", 64000))))

            # -------------------------------------------------- 推理控制台
            if route == "/api/infer/checkpoints":
                return self._json({"checkpoints": INFER.checkpoints(),
                                   "caches": TRAINER.caches(),
                                   "status": INFER.status()})

            if route == "/api/infer/status":
                return self._json({"status": INFER.status()})

            if route == "/api/infer/results":
                return self._json({"results": INFER.results()})

            if route == "/api/infer/log":
                path = RUNS_LOG
                if not path.exists():
                    return self._json({"text": "", "size": 0})
                data = path.read_bytes()[-64 * 1024:]
                return self._json({"text": data.decode("utf-8", "replace"),
                                   "size": path.stat().st_size})

            if route == "/api/infer/file":
                rel = need("path")
                root = training.ROOT
                target = (root / rel).resolve()
                outroot = (root / "runs" / "infer_results").resolve()
                if outroot not in target.parents and target != outroot:
                    raise ValueError("路径越界")
                return self._file(target)
        except KeyError as exc:
            return self._json({"error": f"未找到：{exc.args[0]}"}, 404)
        except ValueError as exc:
            return self._json({"error": str(exc)}, 400)

        self._json({"error": f"unknown endpoint {route}"}, 404)


def main() -> int:
    global APP
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", action="append", default=[],
                        help="扫描数据集的根目录（可重复）；默认项目根")
    parser.add_argument("--port", type=int, default=8931)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--list", action="store_true", help="只列出识别到的数据集后退出")
    args = parser.parse_args()

    roots = [Path(p) for p in args.root] or [HERE.parent]
    APP = App(roots)

    if args.list:
        for ds in APP.all():
            s = ds.summary()
            print(f"{s['id']}: {s['total_episodes']} episodes, {s['total_frames']} frames, "
                  f"{s['data_files']} files, fps={s['fps']}")
        return 0

    print(f"roots: {[str(r) for r in roots]}")
    for ds in APP.all():
        s = ds.summary()
        print(f"  {s['id']}: {s['total_episodes']} ep / {s['total_frames']} frames "
              f"({s['data_files']} files)")
    if not APP.all():
        print("未识别到数据集（需要 meta/info.json + data/**/*.parquet）", file=sys.stderr)

    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"serving http://{args.host}:{args.port}/")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
