#!/usr/bin/env python3
"""任务后端：三个 mission 的清单、mission2 的配置与启动/停止。

只跑在 gm-OMEN（只有它能连控制器和视觉工程），默认只监听回环，经反向隧道由 ps 的
server.py 代理（/api/mission/* → /api/*）。运动写入仍然只由 mission2 自己完成，本服务
不直接给控制器发运动指令；启动前复用 mission2 的同一套预检。
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import logging
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mission2 import run_mission2 as mission_cli
from mission2.orchestrator import (
    DEFAULT_MOVE_MODE,
    DEFAULT_SPEED_PCT,
    OBJECTS,
    PATH_ARMS,
    expected_stages,
    normalize_config,
    normalize_path,
    validate_config,
    validate_step,
)
from mission2.vision_runner import VisionRunner
from vision_tools import ToolRunner

logger = logging.getLogger("mission_bridge")

MISSIONS = (
    {"id": "mission1", "name": "Mission 1", "status": "not_implemented", "summary": "代码尚未编写"},
    {"id": "mission2", "name": "Mission 2", "status": "ready",
     "summary": "端子 / 电容分拣 + TAM / ZLPFC 双臂交接"},
    {"id": "mission3", "name": "Mission 3", "status": "not_implemented", "summary": "代码尚未编写"},
)
MISSING_PATH = "至少需要一个 MOVEJ 点位"
KEEP_BACKUPS = 30
# 点位方案：默认方案就是 mission2/waypoints.json，其它方案是 mission2/sets/<名字>.json
DEFAULT_SET = "default"
SET_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-]{0,31}")
MOTION_KEYS = ("move_mode", "speed_pct")   # 页面能改的运动设置只有这两项
HANDS_KEYS = ("ignore_right_hand",)       # 页面能改的手部设置：只有忽略右手这个调试开关


# ---------------------------------------------------------------- 小工具

def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:  # 僵尸进程 kill(0) 也成功，用 /proc 状态兜底（macOS 没有 /proc，按存活处理）
        stat = Path(f"/proc/{pid}/stat").read_text()
        return stat.split(") ", 1)[1].split(" ", 1)[0] != "Z"
    except (OSError, IndexError):
        return True


def _pid_start(pid: int) -> int | None:
    """Linux /proc 的进程启动时钟；与 PID 一起记录可识别 PID 复用。"""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        return int(stat.split(") ", 1)[1].split()[19])
    except (OSError, IndexError, ValueError):
        return None


def _same_process(pid: int, pid_start: int | None = None) -> bool:
    if pid <= 0 or not _alive(pid):
        return False
    return pid_start is None or _pid_start(pid) == pid_start


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _parse_json_tail(text: str) -> dict:
    """工具的 stdout 应是一个 JSON；视觉库若在导入时打印了别的内容，取最后一个顶层对象。"""
    text = (text or "").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = max(text.rfind("\n{"), text.rfind("\n["))
    if start >= 0:
        try:
            return json.loads(text[start + 1:])
        except json.JSONDecodeError:
            pass
    raise ValueError("Z 高度工具没有返回可解析的 JSON")


# ---------------------------------------------------------------- 后端

class MissionBackend:
    STOP_SIGINT_WAIT_S = 20.0    # 视觉脚本自己的 stop_session 需要几秒
    STOP_SIGTERM_WAIT_S = 10.0
    STOP_SIGKILL_WAIT_S = 5.0
    CHILD_TERM_GRACE_S = 8.0
    CHILD_KILL_WAIT_S = 5.0
    GRASP_Z_CACHE_S = 3.0

    def __init__(self, *, repo_root: Path, allow_motion: bool = True, popen=subprocess.Popen,
                 run=subprocess.run, alive=_same_process):
        self.repo_root = Path(repo_root)
        self.mission_dir = self.repo_root / "mission2"
        self.config_path = self.mission_dir / "waypoints.json"   # 默认方案
        self.sets_dir = self.mission_dir / "sets"                 # 其它点位方案
        self.log_dir = self.mission_dir / "logs"
        self.backup_dir = self.mission_dir / "backups"
        self.state_path = self.mission_dir / ".web_run.json"
        self.vision_state_path = self.log_dir / ".current_vision.json"
        self.tool_path = self.mission_dir / "grasp_z_tool.py"
        self.runner_path = self.mission_dir / "run_mission2.py"
        self.allow_motion = bool(allow_motion)
        self._popen = popen
        self._run = run
        self._alive = staticmethod(alive)
        self._lock = threading.RLock()
        self._grasp_cache: tuple[float, dict | None] = (0.0, None)
        # 视觉调试工具（《常用指令.md》里的每条指令）：和 mission2 共用运动锁，同一时刻只能有一个在跑
        self.tool_runner = ToolRunner(
            vision_root=lambda: Path(self.load_config()["vision_root"]), mission_dir=self.mission_dir,
            popen=popen, alive=alive, allow_motion=lambda: self.allow_motion,
            mission_running=lambda: self.running(),
            guards=lambda: (self._check_colleague, self._check_single_writer))

    # -- 配置：点位方案（默认 + sets/ 下的其它方案）-----------------------------

    def set_path(self, set_name: str | None) -> Path:
        """方案文件：default → mission2/waypoints.json；其它 → mission2/sets/<名字>.json。"""
        if set_name in (None, "", DEFAULT_SET):
            return self.config_path
        if not isinstance(set_name, str) or not SET_NAME_RE.fullmatch(set_name):
            raise ValueError("方案名只能是字母、数字、下划线、短横线，以字母或数字开头，最长 32 个字符")
        return self.sets_dir / f"{set_name}.json"

    def _backup_prefix(self, set_name: str | None) -> str:
        return "waypoints" if set_name in (None, "", DEFAULT_SET) else f"set_{set_name}"

    def load_config(self, set_name: str | None = None) -> dict:
        path = self.set_path(set_name)
        cfg = _read_json(path)
        if not isinstance(cfg, dict):
            raise ValueError(f"读不到点位配置：{path}")
        return cfg

    def config_summary(self, set_name: str | None = None) -> dict:
        """给页面的方案视图：点位统一成对象写法（旧写法补上默认动作），并附阶段清单。"""
        cfg = self.load_config(set_name)
        errors = validate_config(cfg, for_execute=False)
        blocking = validate_config(cfg, for_execute=True)
        return {"set": set_name or DEFAULT_SET, "config": normalize_config(cfg),
                "calibrated": cfg.get("calibrated") is True,
                "missing": [e for e in blocking if MISSING_PATH in e],
                "errors": errors, "blocking": blocking, "can_execute": not blocking,
                "expected": expected_stages(cfg)}

    def waypoints(self, set_name: str | None = None) -> dict:
        return self.config_summary(set_name)

    def _set_item(self, name: str, path: Path) -> dict:
        if not path.exists():
            return {"name": name, "file": str(path), "exists": False}
        cfg = _read_json(path)
        if not isinstance(cfg, dict):
            return {"name": name, "file": str(path), "exists": True, "error": "不是合法的 JSON 对象"}
        blocking = validate_config(cfg, for_execute=True)
        return {"name": name, "file": str(path), "exists": True, "calibrated": cfg.get("calibrated") is True,
                "complete": not [e for e in blocking if MISSING_PATH in e], "error_count": len(blocking)}

    def waypoint_sets(self) -> dict:
        items = [self._set_item(DEFAULT_SET, self.config_path)]
        if self.sets_dir.is_dir():
            for path in sorted(self.sets_dir.glob("*.json")):
                items.append(self._set_item(path.stem, path))
        return {"items": items, "default": DEFAULT_SET}

    def waypoint_set_action(self, body: dict) -> dict:
        action = body.get("action")
        if action == "create":
            return self.waypoint_set_create(body)
        if action == "delete":
            return self.waypoint_set_delete(body)
        raise ValueError("方案操作只能是 create 或 delete")

    def waypoint_set_create(self, body: dict) -> dict:
        """新方案从 source（默认当前默认方案）整份复制；新方案一律回到未标定，要重新现场确认。"""
        name, source = body.get("name"), body.get("source", DEFAULT_SET)
        target = self.set_path(name)
        if name == DEFAULT_SET:
            raise ValueError("默认方案已经存在，换个名字")
        with self._lock:
            if self.running():
                raise RuntimeError("mission2 正在运行，不能新建方案")
            if target.exists():
                raise ValueError(f"方案 {name} 已经存在")
            new = json.loads(json.dumps(self.load_config(source)))
            new["calibrated"] = False
            _atomic_write(target, json.dumps(new, ensure_ascii=False, indent=2) + "\n")
            logger.info("新建点位方案 %s（复制自 %s）", name, source)
            return {**self.config_summary(name), "items": self.waypoint_sets()["items"]}

    def waypoint_set_delete(self, body: dict) -> dict:
        if body.get("confirm") is not True:
            raise ValueError("删除方案需要 confirm:true")
        name = body.get("name")
        if name in (None, "", DEFAULT_SET):
            raise ValueError("默认方案不能删除")
        path = self.set_path(name)
        with self._lock:
            if self.running():
                raise RuntimeError("mission2 正在运行，不能删除方案")
            if not path.exists():
                raise FileNotFoundError(f"方案 {name} 不存在")
            # 不直接删：挪到 backups/sets_removed_<时间>/ 下，误删可以找回
            folder = self.backup_dir / f"sets_removed_{time.strftime('%Y%m%d_%H%M%S')}"
            folder.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), str(folder / path.name))
            logger.info("点位方案 %s 已删除，文件挪到 %s", name, folder)
            return {"removed": name, "moved_to": str(folder / path.name),
                    "items": self.waypoint_sets()["items"]}

    def waypoints_save(self, body: dict) -> dict:
        """保存某个方案的点位（含到位后动作、单点速度）和运动设置。

        任何一次实际改动都把该方案的 calibrated 置回 false，要重新人工确认。
        objects 只需带改动的路径；motion 只接受 move_mode / speed_pct；hands 只接受 ignore_right_hand。
        """
        set_name = body.get("set", DEFAULT_SET)
        objects = body.get("objects")
        motion_patch = body.get("motion")
        hands_patch = body.get("hands")
        if objects is None and motion_patch is None and hands_patch is None:
            raise ValueError("需要 objects（点位）、motion（运动设置）或 hands（手部设置）")
        if objects is not None and not isinstance(objects, dict):
            raise ValueError("objects 必须是对象")
        if motion_patch is not None and (not isinstance(motion_patch, dict)
                                         or set(motion_patch) - set(MOTION_KEYS)):
            raise ValueError("motion 只接受 move_mode 和 speed_pct")
        if hands_patch is not None and (not isinstance(hands_patch, dict)
                                        or set(hands_patch) - set(HANDS_KEYS)):
            raise ValueError("hands 只接受 ignore_right_hand")
        if hands_patch and any(isinstance(v, bool) is False for v in hands_patch.values()):
            raise ValueError("hands.ignore_right_hand 必须是 true 或 false")
        with self._lock:
            if self.running():
                raise RuntimeError("mission2 正在运行，不能改点位")
            cfg = self.load_config(set_name)
            new = json.loads(json.dumps(cfg))
            changed = False
            if objects is not None:
                for name, _ in OBJECTS:
                    src = objects.get(name)
                    if src is None:
                        continue
                    if not isinstance(src, dict):
                        raise ValueError(f"objects.{name} 必须是对象")
                    for path_name in PATH_ARMS:
                        if path_name not in src:
                            continue
                        path = src[path_name]
                        if not isinstance(path, list):
                            raise ValueError(f"{name}.{path_name} 必须是数组")
                        for index, point in enumerate(path):
                            # 点位可以是旧的 7 轴数组，也可以是 {joints, after, speed_pct} 对象
                            errors = validate_step(point, path_name, index == len(path) - 1,
                                                    f"{name}.{path_name}[{index}]")
                            if errors:
                                raise ValueError("；".join(errors))
                        # 比较统一后的形式：旧写法和补了默认动作的对象写法算相同，不该让标定失效
                        current = (new.get("objects", {}).get(name) or {}).get(path_name) or []
                        if normalize_path(current, path_name) != normalize_path(path, path_name):
                            changed = True
                        new.setdefault("objects", {}).setdefault(name, {})[path_name] = path
            if motion_patch is not None:
                motion = new.setdefault("motion", {})
                for key, value in motion_patch.items():
                    fallback = DEFAULT_MOVE_MODE if key == "move_mode" else DEFAULT_SPEED_PCT
                    if motion.get(key, fallback) != value:
                        changed = True
                    motion[key] = value
            if hands_patch is not None:
                hands_cfg = new.setdefault("hands", {})
                for key, value in hands_patch.items():
                    if hands_cfg.get(key, False) is not value:
                        changed = True
                    hands_cfg[key] = value
            structural = [e for e in validate_config(new, for_execute=False) if MISSING_PATH not in e]
            if structural:
                raise ValueError("点位配置有误：" + "；".join(structural))
            # 用户的约定：ZLPFC 的点位默认和 TAM 一样。TAM 某条路径存好时，ZLPFC 的同名路径若还是空的
            # 就自动填入相同的点（连动作一起）；ZLPFC 已有自己的点则一律不动（后期可以单独改）。
            auto_filled = []
            if objects and "tam" in objects:
                for path_name in PATH_ARMS:
                    if path_name in objects["tam"] and not new["objects"]["zlpfc"].get(path_name):
                        new["objects"]["zlpfc"][path_name] = json.loads(json.dumps(new["objects"]["tam"][path_name]))
                        auto_filled.append(f"zlpfc.{path_name}")
            if changed or auto_filled or any(MISSING_PATH in e for e in validate_config(new, for_execute=True)):
                new["calibrated"] = False
            path = self.set_path(set_name)
            self._backup(path, self._backup_prefix(set_name))
            _atomic_write(path, json.dumps(new, ensure_ascii=False, indent=2) + "\n")
            return {**self.config_summary(set_name), "auto_filled": auto_filled}

    def waypoints_calibrate(self, body: dict) -> dict:
        if body.get("confirm") is not True:
            raise ValueError("标记为已标定需要 confirm:true")
        value = body.get("calibrated")
        if not isinstance(value, bool):
            raise ValueError("calibrated 必须是布尔值")
        set_name = body.get("set", DEFAULT_SET)
        with self._lock:
            if self.running():
                raise RuntimeError("mission2 正在运行，不能改标定状态")
            cfg = self.load_config(set_name)
            if value:
                cfg["calibrated"] = True
                errors = validate_config(cfg, for_execute=True)
                if errors:
                    raise ValueError("还不能标记为已标定：" + "；".join(errors))
            cfg["calibrated"] = value
            path = self.set_path(set_name)
            self._backup(path, self._backup_prefix(set_name))
            _atomic_write(path, json.dumps(cfg, ensure_ascii=False, indent=2) + "\n")
            return self.config_summary(set_name)

    def _backup(self, path: Path, prefix: str) -> None:
        if not path.exists():
            return
        folder = self.backup_dir
        folder.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        target = folder / f"{prefix}_{stamp}{path.suffix}"
        index = 1
        while target.exists():
            index += 1
            target = folder / f"{prefix}_{stamp}_{index}{path.suffix}"
        shutil.copy2(path, target)
        old = sorted(folder.glob(f"{prefix}_*{path.suffix}"))[:-KEEP_BACKUPS]
        for item in old:
            item.unlink(missing_ok=True)

    # -- 运行状态 -----------------------------------------------------------

    def _state(self) -> dict | None:
        return _read_json(self.state_path)

    def running(self) -> dict | None:
        st = self._state()
        if not st or st.get("ended"):
            return None
        return st if self._alive(int(st["pid"]), st.get("pid_start")) else None

    def expected_stages(self, set_name: str | None = None) -> list[str] | None:
        """按方案配置算出全部阶段名（编排器的步骤表），给页面做进度分母；配置不可用时返回 None。"""
        try:
            return expected_stages(self.load_config(set_name))
        except ValueError:
            return None

    def events(self) -> dict:
        st = self._state()
        # 阶段分母按这次运行用的方案算；没有运行记录时按默认方案
        expected = self.expected_stages(st.get("set", DEFAULT_SET) if st else None)
        if not st:
            return {"stages": [], "current": None, "last_error": None, "complete": False,
                    "progress": {"done": 0, "skipped": 0, "total": len(expected)} if expected is not None else None,
                    "expected": expected, "set": DEFAULT_SET}
        stages: dict[str, dict] = {}
        last_error, complete = None, False
        newest = None
        if self.log_dir.is_dir():
            for path in self.log_dir.glob("mission2_*.jsonl"):
                mtime = path.stat().st_mtime
                if mtime >= float(st.get("started") or 0) - 5 and (newest is None or mtime > newest[0]):
                    newest = (mtime, path)
        if newest:
            for line in newest[1].read_text(encoding="utf-8", errors="replace").splitlines()[-4000:]:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                event, name = row.get("event"), row.get("stage")
                # stage_skipped：skip_missing 打开时物体没检出，这段没走（页面上和完成、失败区分开）
                if event in ("stage_start", "stage_ok", "stage_error", "stage_skipped") and name:
                    item = stages.setdefault(name, {"name": name, "status": "running", "ts": row.get("ts")})
                    # stage_start 附带臂别和目标关节角，页面据此显示每一段的运动目标
                    item.update({k: v for k, v in row.items() if k not in ("ts", "event", "stage", "error")})
                    item["status"] = {"stage_start": "running", "stage_ok": "ok", "stage_error": "error",
                                      "stage_skipped": "skipped"}[event]
                    item["ended"] = row.get("ts")
                elif event == "mission_abort":
                    last_error = row.get("error")
                elif event == "mission_complete":
                    complete = True
        progress = None
        if expected is not None:
            counts = {"ok": 0, "skipped": 0}
            for n in expected:
                status = stages.get(n, {}).get("status")
                if status in counts:
                    counts[status] += 1
            progress = {"done": counts["ok"], "skipped": counts["skipped"], "total": len(expected)}
        current = next((n for n in (expected or list(stages)) if stages.get(n, {}).get("status") == "running"), None)
        return {"stages": list(stages.values()), "current": current, "last_error": last_error,
                "complete": complete, "progress": progress, "expected": expected,
                "set": st.get("set", DEFAULT_SET)}

    def status(self) -> dict:
        st = self._state()
        if not st:
            return {"running": False, "state": "idle", **self.events()}
        run = self.running()
        ev = self.events()
        exit_code = st.get("exit_code")
        if run:
            outcome = None
        elif ev["complete"] or exit_code == 0:
            outcome = "completed"
        elif st.get("stop_requested") or exit_code == 130:
            outcome = "stopped"
        else:
            outcome = "failed"
        return {"running": bool(run), "state": "running" if run else "ended", "outcome": outcome,
                "pid": st.get("pid"), "started": st.get("started"),
                "elapsed_s": round(time.time() - float(st["started"]), 1) if run else None,
                "ended": st.get("ended"), "exit_code": exit_code,
                "log_path": st.get("log_path"), "countdown_s": st.get("countdown_s"),
                **ev}

    def log(self, offset: int = 0, limit: int = 64000) -> dict:
        st = self._state()
        path = Path(st["log_path"]) if st and st.get("log_path") else None
        if path is None or not path.exists():
            return {"text": "", "size": 0, "next": 0, "pid": None}
        size = path.stat().st_size
        start = max(0, size - limit) if offset <= 0 else offset
        with path.open("rb") as handle:
            handle.seek(start)
            data = handle.read(limit)
        return {"text": data.decode("utf-8", errors="replace"), "size": size,
                "next": start + len(data), "pid": st.get("pid")}

    # -- 预检与启动 -----------------------------------------------------------

    def _vision_python(self, cfg: dict) -> Path:
        return Path(cfg["vision_root"]) / ".venv-yolo/bin/python"

    def _validate_vision_files(self, cfg: dict) -> None:
        VisionRunner(cfg["vision_root"], cfg["vision_timeouts_s"], self.log_dir / "preflight.log").validate_files()

    def _check_colleague(self) -> None:
        mission_cli.check_no_colleague_training()

    def _check_single_writer(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            mission_cli.check_single_motion_writer()

    def preflight(self, set_name: str | None = None) -> dict:
        items = []

        def check(key, label, action, ok_detail):
            try:
                action()
                items.append({"key": key, "label": label, "ok": True, "detail": ok_detail})
            except Exception as exc:  # noqa: BLE001 - 每一项独立报告，不提前中断
                items.append({"key": key, "label": label, "ok": False, "detail": str(exc) or type(exc).__name__})

        check("bridge", "8010 状态桥只读，无运动锁和 Teach 会话", self._check_single_writer,
              "mission2 将是唯一运动写入进程")
        check("colleague", "没有同事的 RL 训练进程", self._check_colleague, "未发现 lerobot RL 进程")
        cfg = None
        try:
            cfg = self.load_config(set_name)
            check("files", "视觉入口齐全", lambda: self._validate_vision_files(cfg),
                  "4 个视觉入口和 .venv-yolo 都在")
        except Exception as exc:  # noqa: BLE001
            items.append({"key": "files", "label": "视觉入口齐全", "ok": False, "detail": str(exc)})
        try:
            summary = self.config_summary(set_name)
            blocking = summary["blocking"]
            items.append({"key": "config", "label": "点位完整且已标定", "ok": summary["can_execute"],
                          "detail": "已标定" if summary["can_execute"] else
                          f"{len(blocking)} 项未通过：" + blocking[0]})
        except Exception as exc:  # noqa: BLE001
            items.append({"key": "config", "label": "点位完整且已标定", "ok": False, "detail": str(exc)})
        if not self.allow_motion:
            items.append({"key": "backend", "label": "任务后端允许启动", "ok": False,
                          "detail": "后端以 --no-motion 启动，只读"})
        run = self.running()
        items.append({"key": "running", "label": "mission2 没有在运行", "ok": run is None,
                      "detail": None if run is None else f"已在运行（pid {run.get('pid')}）"})
        tool = self.tool_runner.running()
        items.append({"key": "tool", "label": "没有视觉调试工具在运行", "ok": tool is None,
                      "detail": None if tool is None else f"{tool.get('title')} 还在跑，先到调试页停止它"})
        cmd = ([str(self._vision_python(cfg)), str(self.runner_path), "--config",
                str(self.set_path(set_name)), "--execute"] if cfg else [])
        return {"ok": all(i["ok"] for i in items), "items": items, "cmd": cmd, "checked_at": time.time(),
                "set": set_name or DEFAULT_SET}

    def _env(self, *extra: str) -> dict[str, str]:
        old = os.environ.get("PYTHONPATH")
        parts = [str(self.repo_root), *extra] + ([old] if old else [])
        return dict(os.environ, PYTHONUNBUFFERED="1", PYTHONPATH=os.pathsep.join(parts))

    def _mission_argv(self, cfg: dict, mode: str, set_name: str | None = None,
                      countdown_s: float | None = None) -> list[str]:
        argv = [str(self._vision_python(cfg)), str(self.runner_path), "--config", str(self.set_path(set_name)),
                "--vision-root", cfg["vision_root"], mode]
        if mode == "--execute":
            argv += ["--countdown-s", str(countdown_s)]
        return argv

    def start(self, body: dict) -> dict:
        mission = body.get("mission", "mission2")
        if mission != "mission2":
            raise ValueError(f"{mission} 的代码还没有写，不能启动")
        if body.get("confirm") is not True:
            raise ValueError("启动 mission2 需要 confirm:true")
        countdown = body.get("countdown_s", 5)
        if isinstance(countdown, bool) or not isinstance(countdown, (int, float)) or not 0 <= countdown <= 30:
            raise ValueError("countdown_s 必须在 0~30 秒")
        set_name = body.get("set", DEFAULT_SET)
        with self._lock:
            tool = self.tool_runner.running()
            if tool:
                raise RuntimeError(f"视觉调试工具还在运行（{tool.get('title')}），先停止它再启动 mission2")
            pre = self.preflight(set_name)
            if not pre["ok"]:
                raise RuntimeError("启动前检查未通过：" + "；".join(
                    f"{i['label']}（{i['detail']}）" for i in pre["items"] if not i["ok"]))
            cfg = self.load_config(set_name)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            log_path = self.log_dir / f"web_{stamp}.log"
            argv = self._mission_argv(cfg, "--execute", set_name, countdown)
            self.log_dir.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8") as log:
                log.write(f"===== {time.strftime('%F %T')} start（方案 {set_name}） =====\n$ {' '.join(argv)}\n")
                log.flush()
                proc = self._popen(argv, cwd=cfg["vision_root"], stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, text=True,
                                   start_new_session=True, env=self._env())
            state = {"pid": proc.pid, "pid_start": _pid_start(proc.pid), "started": time.time(),
                     "countdown_s": countdown, "argv": argv, "log_path": str(log_path), "stamp": stamp,
                     "set": set_name}
            _atomic_write(self.state_path, json.dumps(state, ensure_ascii=False))
            threading.Thread(target=self._monitor, args=(proc, state["pid"]), daemon=True,
                             name="mission2-monitor").start()
            logger.info("mission2 已启动 pid=%s 方案=%s", proc.pid, set_name)
            return {"pid": proc.pid, "started": state["started"], "log_path": str(log_path),
                    "countdown_s": countdown, "set": set_name}

    def _monitor(self, proc, pid: int) -> None:
        try:
            code = proc.wait()
        except Exception as exc:  # noqa: BLE001
            logger.exception("等待 mission2 退出失败")
            code = None
        with self._lock:
            current = self._state()
            if current and current.get("pid") == pid:
                current.update(ended=time.time(), exit_code=code)
                _atomic_write(self.state_path, json.dumps(current, ensure_ascii=False))

    def dry_run(self, body: dict | None = None) -> dict:
        set_name = (body or {}).get("set", DEFAULT_SET)
        with self._lock:
            if self.running():
                raise RuntimeError("mission2 正在运行，不能演练")
            cfg = self.load_config(set_name)
            try:
                proc = self._run(self._mission_argv(cfg, "--dry-run", set_name), cwd=cfg["vision_root"],
                                 capture_output=True, text=True, timeout=30, env=self._env())
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError("演练超过 30 秒没有返回") from exc
            return {"returncode": proc.returncode, "set": set_name,
                    "output": (proc.stdout or "") + (proc.stderr or "")}

    # -- 停止 ---------------------------------------------------------------

    @staticmethod
    def _signal_name(sig: int) -> str:
        return signal.Signals(sig).name

    def _wait_gone(self, pid: int, pid_start, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not self._alive(pid, pid_start):
                return True
            time.sleep(0.2)
        return not self._alive(pid, pid_start)

    def _stop_vision_child(self) -> dict | None:
        """兜底：父进程被强杀时，视觉子进程组可能还在。视觉脚本自己会处理 SIGTERM。"""
        info = _read_json(self.vision_state_path)
        if not info:
            return None
        pid = int(info["pid"])
        result = {**info, "was_alive": bool(self._alive(pid)), "actions": []}
        if not result["was_alive"]:
            return result
        for sig, wait in ((signal.SIGTERM, self.CHILD_TERM_GRACE_S), (signal.SIGKILL, self.CHILD_KILL_WAIT_S)):
            try:
                os.killpg(pid, sig)
            except ProcessLookupError:
                break
            result["actions"].append(self._signal_name(sig))
            if self._wait_gone(pid, None, wait):
                break
        return result

    def stop(self, body: dict) -> dict:
        if body.get("confirm") is not True:
            raise ValueError("停止 mission2 需要 confirm:true")
        signals = []
        with self._lock:
            st = self._state()
            if not st:
                raise RuntimeError("没有可停止的 mission2 运行")
            pid, pid_start = int(st["pid"]), st.get("pid_start")
            if self._alive(pid, pid_start):
                for sig, wait in ((signal.SIGINT, self.STOP_SIGINT_WAIT_S),
                                  (signal.SIGTERM, self.STOP_SIGTERM_WAIT_S),
                                  (signal.SIGKILL, self.STOP_SIGKILL_WAIT_S)):
                    try:
                        os.kill(pid, sig)
                    except ProcessLookupError:
                        break
                    signals.append(self._signal_name(sig))
                    if self._wait_gone(pid, pid_start, wait):
                        break
            child = self._stop_vision_child()
            current = self._state() or st
            current["stop_requested"] = True
            if not current.get("ended"):
                current.update(ended=time.time(), exit_code=current.get("exit_code"))
                _atomic_write(self.state_path, json.dumps(current, ensure_ascii=False))
            else:
                _atomic_write(self.state_path, json.dumps(current, ensure_ascii=False))
            logger.info("mission2 停止：pid=%s signals=%s child=%s", pid, signals, child)
            return {"stopped": not self._alive(pid, pid_start), "pid": pid, "signals": signals,
                    "vision_child": child}

    # -- 只读当前关节角 -----------------------------------------------------------

    def pose(self, arm: str, set_name: str | None = None) -> dict:
        if arm not in ("left", "right"):
            raise ValueError("arm 必须是 left 或 right")
        from mission2.record_waypoint import read_waypoint
        return read_waypoint(arm, self.load_config(set_name)["controller"])

    # -- 抓取 Z 高度（全部经视觉工程现有的 set_z）-----------------------------

    def _run_tool(self, cfg: dict, args: list[str], timeout: float) -> dict:
        argv = [str(self._vision_python(cfg)), str(self.tool_path), *args]
        # 工具本身在 mission2/ 下，但要 import 视觉工程 vision_tools 里的 set_component_grasp_z 等
        try:
            proc = self._run(argv, cwd=cfg["vision_root"], capture_output=True, text=True,
                             timeout=timeout, env=self._env(str(Path(cfg["vision_root"]) / "vision_tools")))
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"Z 高度工具超过 {timeout:g} 秒没有返回") from exc
        if proc.returncode != 0:
            raise ValueError(((proc.stderr or "") or (proc.stdout or "")).strip()[-600:]
                             or f"Z 高度工具退出码 {proc.returncode}")
        return _parse_json_tail(proc.stdout)

    def grasp_z(self) -> dict:
        cached_at, cached = self._grasp_cache
        if cached is not None and time.time() - cached_at < self.GRASP_Z_CACHE_S:
            return cached
        data = self._run_tool(self.load_config(), ["read-all"], timeout=60)
        data["fetched_at"] = time.time()
        self._grasp_cache = (time.time(), data)
        return data

    def _backup_grasp_z_files(self, cfg: dict) -> list[str]:
        """写入前备份工具可能改动的文件：元件注册表、各模板、TAM 的两个配置。"""
        root = Path(cfg["vision_root"])
        candidates = {root / "configs/components_grasp_registry.json",
                      root / "configs/tam_yolo_two_state_cycle.json", root / "configs/tam_yolo_auto_cycle.json"}
        registry = _read_json(root / "configs/components_grasp_registry.json") or {}
        for row in registry.get("components", []):
            for pointer in (row.get("templates") or {}).values():
                if isinstance(pointer, dict) and pointer.get("file"):
                    file = Path(pointer["file"])
                    candidates.add(file if file.is_absolute() else root / file)
        folder = self.backup_dir / f"grasp_z_{time.strftime('%Y%m%d_%H%M%S')}"
        copied = []
        for file in sorted(candidates):
            if not file.is_file():
                continue
            try:
                rel = file.relative_to(root)
            except ValueError:
                rel = Path(file.name)
            target = folder / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file, target)
            copied.append(str(file))
        return copied

    def grasp_z_set(self, body: dict) -> dict:
        if body.get("confirm") is not True:
            raise ValueError("写入抓取 Z 需要 confirm:true")
        component, state, z = body.get("component"), body.get("state"), body.get("z")
        known = {(item["component"], item["state"]) for item in self.grasp_z().get("items", [])}
        if (component, state) not in known:
            raise ValueError("未知的元件或模板状态")
        if isinstance(z, bool) or not isinstance(z, (int, float)) or not math.isfinite(z):
            raise ValueError("Z 必须是有限的毫米数值")
        with self._lock:
            if self.running():
                raise RuntimeError("mission2 正在运行，不能改抓取 Z")
            cfg = self.load_config()
            backed_up = self._backup_grasp_z_files(cfg)
            result = self._run_tool(cfg, ["set", "--component", component, "--state", state,
                                          "--z", repr(float(z))], timeout=60)
            self._grasp_cache = (0.0, None)
            return {"result": result, "backed_up": backed_up, "table": self.grasp_z()}

    # -- 清单 ---------------------------------------------------------------

    def missions(self) -> dict:
        run = self.running()
        summary = self.config_summary()
        return {"items": MISSIONS,
                "mission2": {"running": bool(run), "pid": run.get("pid") if run else None,
                             "calibrated": summary["calibrated"], "missing": len(summary["missing"])}}

    def health(self) -> dict:
        run = self.running()
        tool = self.tool_runner.health()
        return {"ok": True, "pid": os.getpid(), "server_ts": round(time.time(), 3),
                "allow_motion": self.allow_motion, "running": bool(run),
                "mission_pid": run.get("pid") if run else None,
                "tool_running": tool["running"], "tool": tool.get("tool"),
                "mission_dir": str(self.mission_dir)}

    # -- 视觉调试工具（《常用指令.md》里的每条指令）----------------------------

    def tools_catalog(self) -> dict:
        return self.tool_runner.catalog()

    def tools_current(self) -> dict:
        return self.tool_runner.current()

    def tools_reports(self, limit: int) -> dict:
        return self.tool_runner.reports(limit)

    def tools_run(self, body: dict) -> dict:
        result = self.tool_runner.run(body)
        self._grasp_cache = (0.0, None)       # 重新登记模板后抓取 Z 表要重读
        return result

    def tools_status(self, offset: int, limit: int) -> dict:
        return self.tool_runner.status(offset, limit)

    def tools_stop(self, body: dict) -> dict:
        return self.tool_runner.stop(body)

    def tools_input(self, body: dict) -> dict:
        return self.tool_runner.send_input(body)

    def tools_list(self, path: str, limit: int) -> dict:
        return self.tool_runner.list_dir(path, limit)

    def tools_images(self, path: str, limit: int) -> dict:
        return self.tool_runner.images(path, limit)

    def tools_image(self, path: str):
        return self.tool_runner.image(path)

    def tools_text(self, path: str, limit: int):
        return self.tool_runner.text(path, limit)


# ---------------------------------------------------------------- HTTP

class Handler(BaseHTTPRequestHandler):
    backend: MissionBackend
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:  # noqa: D102 - quiet access log
        if os.environ.get("MISSION_BRIDGE_VERBOSE"):
            logger.info("%s - %s", self.address_string(), fmt % args)

    def _json(self, payload, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()

    def _bytes(self, data: bytes, content_type: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)
        self.wfile.flush()

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if not length:
            return {}
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode() or "{}")
        except json.JSONDecodeError as exc:
            raise ValueError(f"请求体不是合法 JSON：{exc}") from exc
        if not isinstance(data, dict):
            raise ValueError("请求体必须是 JSON 对象")
        return data

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def _query(self):
        parsed = urllib.parse.urlparse(self.path)
        return (parsed.path.rstrip("/") or "/",
                {k: v[0] for k, v in urllib.parse.parse_qs(parsed.query).items()})

    def do_GET(self) -> None:  # noqa: N802
        route, query = self._query()
        b = self.backend
        try:
            if route == "/api/health":
                return self._json(b.health())
            if route == "/api/missions":
                return self._json(b.missions())
            if route == "/api/status":
                return self._json(b.status())
            if route == "/api/preflight":
                return self._json(b.preflight(query.get("set")))
            if route == "/api/events":
                return self._json(b.events())
            if route == "/api/waypoints":
                return self._json(b.waypoints(query.get("set")))
            if route == "/api/waypoints/sets":
                return self._json(b.waypoint_sets())
            if route == "/api/log":
                offset = int(query.get("offset", 0))
                limit = max(1024, min(int(query.get("limit", 64000)), 1 << 20))
                return self._json(b.log(offset, limit))
            if route == "/api/pose":
                return self._json(b.pose(query.get("arm", ""), query.get("set")))
            if route == "/api/grasp-z":
                return self._json(b.grasp_z())
            # 视觉调试工具
            if route == "/api/tools/catalog":
                return self._json(b.tools_catalog())
            if route == "/api/tools/current":
                return self._json(b.tools_current())
            if route == "/api/tools/reports":
                return self._json(b.tools_reports(int(query.get("limit", 40))))
            if route == "/api/tools/status":
                limit = max(1024, min(int(query.get("limit", 64000)), 1 << 20))
                return self._json(b.tools_status(int(query.get("offset", 0)), limit))
            if route == "/api/tools/list":
                return self._json(b.tools_list(query.get("path", ""), int(query.get("limit", 500))))
            if route == "/api/tools/images":
                return self._json(b.tools_images(query.get("path", ""), int(query.get("limit", 80))))
            if route == "/api/tools/image":
                data, kind = b.tools_image(query.get("path", ""))
                return self._bytes(data, kind)
            if route == "/api/tools/text":
                text, info = b.tools_text(query.get("path", ""), int(query.get("limit", 262144)))
                return self._json({"path": query.get("path", ""), "text": text, **info})
            return self._json({"error": f"unknown endpoint {route}"}, 404)
        except (BrokenPipeError, ConnectionResetError):
            return None
        except PermissionError as exc:
            return self._json({"error": str(exc)}, 403)
        except ValueError as exc:
            return self._json({"error": str(exc)}, 400)
        except FileNotFoundError as exc:
            return self._json({"error": str(exc)}, 404)
        except RuntimeError as exc:
            return self._json({"error": str(exc)}, 409)
        except Exception as exc:  # noqa: BLE001
            logger.exception("GET %s 失败", route)
            return self._json({"error": str(exc)}, 500)

    def do_POST(self) -> None:  # noqa: N802
        route, _ = self._query()
        b = self.backend
        try:
            body = self._body()
            if route == "/api/start":
                return self._json(b.start(body))
            if route == "/api/dry-run":
                return self._json(b.dry_run(body))
            if route == "/api/stop":
                return self._json(b.stop(body))
            if route == "/api/waypoints":
                return self._json(b.waypoints_save(body))
            if route == "/api/waypoints/sets":
                return self._json(b.waypoint_set_action(body))
            if route == "/api/waypoints/calibrate":
                return self._json(b.waypoints_calibrate(body))
            if route == "/api/grasp-z":
                return self._json(b.grasp_z_set(body))
            # 视觉调试工具
            if route == "/api/tools/run":
                return self._json(b.tools_run(body))
            if route == "/api/tools/stop":
                return self._json(b.tools_stop(body))
            if route == "/api/tools/input":
                return self._json(b.tools_input(body))
            return self._json({"error": f"unknown endpoint {route}"}, 404)
        except PermissionError as exc:
            return self._json({"error": str(exc)}, 403)
        except ValueError as exc:
            return self._json({"error": str(exc)}, 400)
        except FileNotFoundError as exc:
            return self._json({"error": str(exc)}, 404)
        except RuntimeError as exc:
            return self._json({"error": str(exc)}, 409)
        except (BrokenPipeError, ConnectionResetError):
            return None
        except Exception as exc:  # noqa: BLE001
            logger.exception("POST %s 失败", route)
            return self._json({"error": str(exc)}, 500)


def main() -> int:
    parser = argparse.ArgumentParser(description="任务后端：mission 的配置与启动/停止")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8013)
    parser.add_argument("--root", default=str(REPO_ROOT), help="含 mission2/ 与 HSrealRobot/ 的目录")
    parser.add_argument("--no-motion", action="store_true", help="只提供配置和演练，/api/start 返回 403")
    args = parser.parse_args()
    logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s %(message)s")
    Handler.backend = MissionBackend(repo_root=Path(args.root), allow_motion=not args.no_motion)
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    httpd.daemon_threads = True
    logger.info("任务后端 http://%s:%s/ allow_motion=%s root=%s", args.host, args.port,
                not args.no_motion, args.root)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
