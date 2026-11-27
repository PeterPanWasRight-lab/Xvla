"""训练进程管理：预检、启动、停止、运行列表、曲线数据。

不改动 train.py —— 只按它的 CLI 拼 argv、把 stdout 落盘、解析它自己打印的 JSON 行。

train.py 的进度输出（每 50 步一行 JSON）：
    {"phase":"train","step":50,"loss":0.95,"steps_per_s":7.1,"eta_minutes":23.4,
     "peak_ram_mb":...,"peak_vram_mb":...}
    {"step":250,"val_loss":0.218}
    {"parameters":{...},"cache_bytes":...,"estimated_hours":...,"estimate":"..."}
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path

import tbparse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUNS = ROOT / "runs"
HF_HUB = Path.home() / ".cache" / "huggingface" / "hub"
TEACHER = HF_HUB / "models--google--siglip-base-patch16-224"

# train.py 里写死、没有暴露成命令行参数的训练配方，页面要如实标出来
FIXED = {
    "weight_decay": 0.01,
    "grad_clip": 1.0,
    "warmup_steps": 100,
    "lr_schedule": "min(step/100,1) × (0.1 + 0.45(1+cos(π·step/total)))",
    "val_every": 250,
    "ckpt_every": 250,
    "distill_lr": 1e-3,
    "augment": "random shift（始终开）+ color jitter（可选）",
}

DEFAULTS = {
    # 仓库 README 里拿到 270/300 的那套配方
    "name": "libero_v2",
    "source": "libero_src",
    "image_size": 128,
    "horizon": 16,
    "distill_steps": 3000,
    "distill_batch_size": 16,
    "steps": 10000,
    "batch_size": 64,
    "lr": 3e-4,
    "optimizer": "adamw",
    "ema": 0.999,
    "color_jitter": True,
    "compile": True,
    "save_every": 0,
    "seed": 0,
    "device": "cuda",
    "logger": "tensorboard",
    "resume": False,
    # None = 照常蒸馏；"auto" = 复用已有 vision_distilled.pt；也可以是具体路径
    "init_vision": None,
}

PRESETS = {
    "repo_default": {
        "label": "仓库默认配方（README 第一版，210/300）",
        "values": {"image_size": 96, "distill_steps": 1000, "steps": 8000,
                   "batch_size": 32, "ema": None, "color_jitter": False, "compile": True},
    },
    "paper_best": {
        "label": "README 成绩最好的配方（270/300）",
        "values": {"image_size": 128, "distill_steps": 3000, "steps": 10000,
                   "batch_size": 64, "ema": 0.999, "color_jitter": True, "compile": True},
    },
    "fast_smoke": {
        "label": "快速冒烟（约 3 分钟，只看管线通不通）",
        "values": {"image_size": 96, "distill_steps": 0, "steps": 200,
                   "batch_size": 16, "ema": None, "color_jitter": False, "compile": False},
    },
}


def _num(v, cast, default=None):
    if v is None or v == "":
        return default
    return cast(v)


class Trainer:
    def __init__(self):
        self._lock = threading.Lock()
        self._series_cache: dict[str, tuple[float, dict]] = {}

    # ------------------------------------------------------------ 工具
    def _dir(self, name: str) -> Path:
        if not re.fullmatch(r"[\w.-]+", name or "", re.UNICODE) or name in (".", ".."):
            raise ValueError("运行名不能为空，只能包含字母、数字、中文、-、_、.，且不能是 . 或 ..")
        return RUNS / name

    @staticmethod
    def _alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        # 僵尸进程 kill(0) 也成功，用 /proc 状态兜底
        try:
            stat = Path(f"/proc/{pid}/stat").read_text()
            return stat.split(") ", 1)[1].split(" ", 1)[0] != "Z"
        except (OSError, IndexError):
            return True

    @staticmethod
    def _pid_start(pid: int) -> int | None:
        """Linux /proc 的进程启动时钟；与 PID 一起记录可识别 PID 复用。"""
        try:
            stat = Path(f"/proc/{pid}/stat").read_text()
            return int(stat.split(") ", 1)[1].split()[19])
        except (OSError, IndexError, ValueError):
            return None

    @classmethod
    def _same_process(cls, pid: int, pid_start: int | None = None) -> bool:
        if pid <= 0 or not cls._alive(pid):
            return False
        # 兼容旧状态文件；新记录在有 /proc 的 Linux 上会严格核对启动时钟。
        return pid_start is None or cls._pid_start(pid) == pid_start

    def _active_pid(self, run_dir: Path) -> int | None:
        state = run_dir / "console.json"
        if not state.exists():
            return None
        try:
            info = json.loads(state.read_text())
        except (json.JSONDecodeError, OSError):
            return None
        pid = int(info.get("pid") or 0)
        if not self._same_process(pid, info.get("pid_start")):
            return None
        return pid

    # ------------------------------------------------------------ 系统状态
    def system(self) -> dict:
        gpus = []
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=8).stdout
            for line in out.strip().splitlines():
                idx, name, used, total, util = [x.strip() for x in line.split(",")]
                gpus.append({"index": int(idx), "name": name, "used_mb": int(used),
                             "total_mb": int(total), "util": int(util)})
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
        du = shutil.disk_usage(RUNS if RUNS.exists() else ROOT)
        return {
            "gpus": gpus,
            "disk": {"free_gb": round(du.free / 2**30, 1), "total_gb": round(du.total / 2**30, 1),
                     "used_pct": round(100 * du.used / du.total, 1)},
            "teacher_local": TEACHER.exists(),
            "caches": self.caches(),
        }

    def caches(self) -> list[dict]:
        out = []
        for d in sorted(RUNS.glob("*cache*")):
            if not d.is_dir():
                continue
            manifest = d / "manifest.json"
            if not manifest.exists():
                continue
            try:
                m = json.loads(manifest.read_text())
            except (json.JSONDecodeError, OSError):
                continue
            identity = m.get("identity", {})
            size = sum(f.stat().st_size for f in d.glob("*.bin"))
            out.append({
                "path": f"runs/{d.name}",
                "image_size": identity.get("image_size"),
                "frames": identity.get("frames"),
                "source": identity.get("source"),
                "complete": bool(m.get("complete")),
                "gb": round(size / 2**30, 2),
                "cameras": m.get("num_cameras") or len(identity.get("cameras") or []) or 2,
                "state_dim": m.get("state_dim") or identity.get("state_dim") or 8,
                "action_dim": m.get("action_dim") or identity.get("action_dim") or 7,
            })
        return out

    def find_cache(self, image_size: int, source: str | Path | None = None) -> dict | None:
        """按 manifest 里声明的 image_size 找缓存 —— 目录名不可靠（本地 96px 就叫 libero_cache）。

        传了 ``source`` 就只认「由这个数据源建出来的」那份：缓存里的帧跟数据源对不上，
        训练出来的东西没有意义，所以宁可报缺也不能凑合。
        """
        caches = self.caches()
        if source:
            want = self._source_path(source)
            for c in caches:
                raw_source = c.get("source")
                if not raw_source:
                    continue
                # 旧 manifest 可能记录相对路径；统一锚定 ROOT 后比较完整路径。
                if c["image_size"] == image_size and self._source_path(raw_source) == want:
                    return c
            return None
        for c in caches:
            if c["image_size"] == image_size:
                return c
        return None

    @staticmethod
    def _source_path(source: str | Path) -> Path:
        src = Path(source)
        return (src if src.is_absolute() else ROOT / src).resolve()

    def cache_target(self, p: dict) -> dict:
        """所选数据源 + 尺寸对应的缓存位置；构建前就能算出来，预检和构建共用同一路径。"""
        src = self._source_path(p.get("source") or DEFAULTS["source"])
        size = int(p.get("image_size") or 96)
        name = "".join(c for c in src.name if c.isalnum() or c in "-_")[:48] or "dataset"
        source_hash = hashlib.sha1(str(src).encode("utf-8")).hexdigest()[:8]
        return {"path": RUNS / f"cache_{name}_{size}_{source_hash}", "source": src, "image_size": size}

    # ------------------------------------------------------------ 预检
    def preflight(self, p: dict) -> dict:
        items = []

        def add(key, label, ok, detail="", level=None):
            items.append({"key": key, "label": label, "ok": bool(ok),
                          "level": level or ("ok" if ok else "error"), "detail": detail})

        image_size = int(p.get("image_size") or 96)
        target = self.cache_target(p)
        src = target["source"]
        src_name = src.name
        cache = self.find_cache(image_size, src)
        if cache is None:
            others = [c for c in self.caches() if c["image_size"] == image_size]
            hint = (f"；现有同尺寸缓存来自 {Path(str(others[0]['source'])).name}，帧对不上不能借用"
                    if others else "")
            add("cache", f"{image_size} px 训练缓存 · {src_name}", False,
                (f"还没为这个数据源建缓存，点下面「构建缓存」生成 {target['path'].relative_to(ROOT)}"
                 if src.exists() else "数据源目录不存在，先选一个存在的源") + hint, "error")
        else:
            add("cache", f"{image_size} px 训练缓存 · {cache['path']}", cache["complete"],
                f"{cache['frames']} 帧 / {cache['gb']} GB / "
                f"{'完整' if cache['complete'] else '未完成'} / 源 {Path(str(cache['source'])).name}"
                f" / {cache['cameras']} 相机 · state {cache['state_dim']} · action {cache['action_dim']}",
                "ok" if cache["complete"] else "error")

        add("source", f"数据源 {src_name}", src.exists(),
            str(src) if src.exists() else "目录不存在", "ok" if src.exists() else "error")

        distill = int(p.get("distill_steps") or 0)
        add("teacher", "SigLIP 蒸馏教师（google/siglip-base-patch16-224）",
            TEACHER.exists() or distill == 0,
            "本地 HF 缓存已就绪" if TEACHER.exists() else
            ("跳过蒸馏，不需要" if distill == 0 else "本地缓存缺失，服务器无外网会直接失败"),
            "ok" if (TEACHER.exists() or distill == 0) else "error")

        init = str(p.get("init_vision") or "").strip()
        if init:
            if init == "auto":
                found = self.find_distilled(int(p.get("image_size") or 96))
                add("init_vision", "复用视觉塔 · 自动挑选", bool(found),
                    str(found.relative_to(ROOT)) if found else
                    f"runs/ 下没有 image_size={int(p.get('image_size') or 96)} 的 vision_distilled.pt；"
                    "先跑一次带蒸馏的训练（会自动导出）",
                    "ok" if found else "error")
            else:
                path = Path(init) if Path(init).is_absolute() else ROOT / init
                add("init_vision", "复用视觉塔", path.exists(),
                    str(path) if path.exists() else f"文件不存在：{path}",
                    "ok" if path.exists() else "error")
            if distill:
                add("init_vision_note", "复用视觉塔 + 仍要蒸馏", True,
                    f"会先加载该视觉塔，再从它继续蒸馏 {distill} 步；想直接跳过把蒸馏步数设 0", "warn")

        name = str(p.get("name") or "")
        rundir = self._dir(name) if name else None
        has_ckpt = bool(rundir and (rundir / "latest.pt").exists())
        resume = bool(p.get("resume"))
        if has_ckpt and not resume:
            add("runs", f"输出目录 runs/{name}", False,
                "已有 latest.pt；换一个名字或勾选「续训」", "error")
        elif not has_ckpt and resume:
            add("runs", f"输出目录 runs/{name}", False, "没有可续训的 latest.pt", "error")
        else:
            add("runs", f"输出目录 runs/{name}", True,
                "将续训已有 checkpoint" if resume else "全新目录", "ok")

        du = shutil.disk_usage(RUNS if RUNS.exists() else ROOT)
        free_gb = du.free / 2**30
        add("disk", "磁盘剩余", free_gb > 8,
            f"{free_gb:.1f} GB 可用（本次 run 约 0.15 GB；低于 8 GB 说明盘快满了，先清理再说）",
            "ok" if free_gb > 8 else "warn")

        dev = str(p.get("device") or "cuda")
        idx = int(dev.split(":")[1]) if ":" in dev else 0
        gpus = self.system()["gpus"]
        if gpus and idx < len(gpus):
            used = gpus[idx]["used_mb"]
            add("gpu", f"GPU {idx} · {gpus[idx]['name']}", used < 2000,
                f"已用 {used} MiB / {gpus[idx]['total_mb']} MiB"
                + ("（有别的进程在用，可能抢显存）" if used >= 2000 else ""),
                "ok" if used < 2000 else "warn")
        else:
            add("gpu", f"GPU {idx}", False, "nvidia-smi 未报出该卡", "error")

        total_steps = int(p.get("steps") or 0) + int(p.get("distill_steps") or 0)
        add("steps", "总步数", total_steps > 0, f"{total_steps} 步",
            "ok" if total_steps > 0 else "error")

        try:
            cmd = " ".join(self.build_argv(p))
        except (ValueError, TypeError, KeyError) as exc:
            cmd = f"（参数有误，无法拼出命令：{exc}）"

        return {"items": items, "cmd": cmd,
                "ok": all(i["level"] != "error" for i in items)}

    def find_distilled(self, image_size: int) -> Path | None:
        """runs/*/vision_distilled.pt 里挑同 image_size 的最新一份（读 json 摘要，不解权重）。"""
        best = None
        for sidecar in RUNS.glob("*/vision_distilled.json"):
            try:
                meta = json.loads(sidecar.read_text())
            except (OSError, ValueError):
                continue
            if int(meta.get("image_size") or -1) != int(image_size):
                continue
            pt = sidecar.with_suffix(".pt")
            if not pt.exists():
                continue
            if best is None or sidecar.stat().st_mtime > best[0]:
                best = (sidecar.stat().st_mtime, pt, meta)
        return best[1] if best else None

    def distilled_list(self) -> list[dict]:
        out = []
        for sidecar in sorted(RUNS.glob("*/vision_distilled.json")):
            try:
                meta = json.loads(sidecar.read_text())
            except (OSError, ValueError):
                continue
            pt = sidecar.with_suffix(".pt")
            if pt.exists():
                out.append({"run": sidecar.parent.name, "path": str(pt.relative_to(ROOT)),
                            "image_size": meta.get("image_size"), "steps": meta.get("steps"),
                            "created": meta.get("created"), "mb": round(pt.stat().st_size / 2**20, 1)})
        return out

    # ------------------------------------------------------------ 构建缓存
    def _cache_state_path(self) -> Path:
        return RUNS / ".cache_build.json"

    def cache_job(self) -> dict:
        """缓存构建任务的状态：进程还活着就是 running，否则看 manifest 是不是完整。"""
        state = self._cache_state_path()
        if not state.exists():
            return {"running": False}
        try:
            info = json.loads(state.read_text())
        except (json.JSONDecodeError, OSError):
            return {"running": False}
        pid = int(info.get("pid") or 0)
        running = self._same_process(pid, info.get("pid_start"))
        log = Path(info.get("log") or "")
        last, tail = {}, ""
        if log.exists():
            text = log.read_text(errors="replace")
            for line in text.splitlines()[-80:]:
                line = line.strip()
                if line.startswith("{"):
                    try:
                        last = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                elif line and not line.startswith("$ "):
                    tail = line
        cache = Path(info.get("cache") or "")
        complete = False
        if (cache / "manifest.json").exists():
            try:
                complete = bool(json.loads((cache / "manifest.json").read_text()).get("complete"))
            except (json.JSONDecodeError, OSError):
                complete = False
        job = {"running": running, "pid": pid, "started": info.get("started"),
               "cache": str(cache.relative_to(ROOT)) if cache.name else None,
               "source": info.get("source"), "image_size": info.get("image_size"),
               "cmd": info.get("cmd"), "complete": complete,
               "completed": last.get("completed"), "total": last.get("total"),
               "frames": last.get("frames")}
        if not running and not complete:
            # train.py 的 --preprocess 是断点续建的，半成品留着再点一次就继续
            job["error"] = (f"{tail}" if tail else "构建进程已退出") + "（再点一次「构建缓存」可以从已完成的 parquet 续建）"
        return job

    def build_cache(self, p: dict) -> dict:
        with self._lock:
            job = self.cache_job()
            if job.get("running"):
                raise RuntimeError(f"已在构建缓存（pid {job['pid']}）：{job.get('cache')}")
            target = self.cache_target(p)
            if not target["source"].exists():
                raise ValueError(f"数据源不存在：{target['source']}")
            manifest = target["path"] / "manifest.json"
            if manifest.exists():
                try:
                    if json.loads(manifest.read_text()).get("complete"):
                        return {"already": True, "cache": str(target["path"].relative_to(ROOT)), "pid": 0}
                except (json.JSONDecodeError, OSError):
                    pass
            RUNS.mkdir(parents=True, exist_ok=True)
            log_path = RUNS / ".cache_build.log"

            def rel(path: Path) -> str:
                try:
                    return str(path.relative_to(ROOT))
                except ValueError:
                    return str(path)

            argv = [str(ROOT / ".venv/bin/python"), "train.py", "--preprocess",
                    "--source", rel(target["source"]), "--cache", rel(target["path"]),
                    "--image-size", str(target["image_size"]), "--seed", str(int(p.get("seed") or 0))]
            log = open(log_path, "w", encoding="utf-8", buffering=1)
            log.write("$ " + " ".join(argv) + "\n")
            env = dict(os.environ, PYTHONUNBUFFERED="1")
            proc = subprocess.Popen(argv, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, start_new_session=True, env=env)
            info = {"pid": proc.pid, "pid_start": self._pid_start(proc.pid), "started": time.time(), "argv": argv, "cmd": " ".join(argv),
                    "cache": str(target["path"]), "source": rel(target["source"]),
                    "image_size": target["image_size"], "log": str(log_path)}
            self._cache_state_path().write_text(json.dumps(info, ensure_ascii=False, indent=2))
            return {"pid": proc.pid, "cache": str(target["path"].relative_to(ROOT))}

    def stop_cache(self) -> dict:
        job = self.cache_job()
        if not job.get("running"):
            return {"stopped": False, "detail": "当前没有在构建缓存"}
        pid = job["pid"]
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(os.getpgid(pid), sig)
            except (ProcessLookupError, PermissionError):
                try:
                    os.kill(pid, sig)
                except ProcessLookupError:
                    break
            time.sleep(1.5 if sig == signal.SIGTERM else 0.5)
            if not self._alive(pid):
                break
        stopped = not self._alive(pid)
        return {"stopped": stopped, "pid": pid,
                **({} if stopped else {"detail": "已发信号但缓存构建进程仍在，请检查进程状态"})}

    # ------------------------------------------------------------ 启动
    def build_argv(self, p: dict) -> list[str]:
        # 注意：p 里显式传 null 表示「关掉这个可选项」（例如 ema），不能回退到默认值
        d = {**DEFAULTS, **{k: v for k, v in (p or {}).items() if k in DEFAULTS}}
        rundir = self._dir(str(d["name"]))
        size = int(d["image_size"])
        cache = self.find_cache(size, d["source"])
        if cache is None:
            target = self.cache_target(d)
            raise ValueError(f"没有为 {Path(str(d['source'])).name} 建的 {size} px 缓存；"
                             f"先在预检里点「构建缓存」（会写到 {target['path'].relative_to(ROOT)}）")
        argv = [
            str(ROOT / ".venv/bin/python"), "train.py",
            "--runs", str(rundir.relative_to(ROOT)),
            "--source", str(d["source"]),
            "--cache", cache["path"],
            "--image-size", str(size),
            "--horizon", str(int(d["horizon"])),
            "--steps", str(int(d["steps"])),
            "--distill-steps", str(int(d["distill_steps"])),
            "--batch-size", str(int(d["batch_size"])),
            "--distill-batch-size", str(int(d["distill_batch_size"])),
            "--lr", repr(float(d["lr"])),
            "--optimizer", str(d["optimizer"]),
            "--seed", str(int(d["seed"])),
            "--device", str(d["device"]),
            "--logger", str(d["logger"]),
        ]
        if d.get("ema") not in (None, "", 0, False):
            argv += ["--ema", repr(float(d["ema"]))]
        if d.get("color_jitter"):
            argv.append("--color-jitter")
        if d.get("compile"):
            argv.append("--compile")
        if int(d.get("save_every") or 0) > 0:
            argv += ["--save-every", str(int(d["save_every"]))]
        if d.get("resume"):
            argv.append("--resume")
        if d.get("init_vision"):
            argv += ["--init-vision", str(d["init_vision"])]
        return argv

    def active(self) -> dict | None:
        if not RUNS.exists():
            return None
        for d in sorted(RUNS.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
            if not d.is_dir():
                continue
            pid = self._active_pid(d)
            if pid:
                return self._snapshot(d, pid)
        return None

    def _snapshot(self, run_dir: Path, pid: int) -> dict:
        info = {}
        state = run_dir / "console.json"
        if state.exists():
            try:
                info = json.loads(state.read_text())
            except (json.JSONDecodeError, OSError):
                pass
        params = info.get("params", {})
        prog = self._progress(run_dir, params)
        started = info.get("started") or run_dir.stat().st_mtime
        return {
            "pid": pid, "run": run_dir.name, "started": started,
            "elapsed_s": int(time.time() - started),
            "argv": info.get("argv", []),
            "params": params,
            "progress": prog,
        }

    def _progress(self, run_dir: Path, params: dict) -> dict:
        """从 console.log 尾部取最后一条进度，算出整体进度。"""
        log = run_dir / "console.log"
        if not log.exists():
            return {}
        tail = self._tail(log, 64 * 1024)
        cur = {}
        for line in tail.splitlines()[::-1]:
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "loss" in row and "phase" in row:
                cur = row
                break
            if "val_loss" in row and not cur:
                cur = {"phase": "train", "step": row.get("step"), "val_loss": row["val_loss"]}
        if not cur:
            return {"raw_tail": tail[-800:]}
        unit = "train" if cur.get("phase") == "train" else "distill"
        total = int(params.get("steps" if unit == "train" else "distill_steps") or 0)
        done = int(cur.get("step") or 0)
        offset = 0
        if unit == "train":
            offset = int(params.get("distill_steps") or 0)
        overall = (offset + done) / max(1, offset + total)
        return {
            "phase": unit, "step": done, "phase_total": total,
            "overall_pct": round(100 * min(1.0, overall), 1),
            "loss": cur.get("loss"), "val_loss": cur.get("val_loss"),
            "steps_per_s": cur.get("steps_per_s"), "eta_minutes": cur.get("eta_minutes"),
            "peak_vram_mb": cur.get("peak_vram_mb"), "peak_ram_mb": cur.get("peak_ram_mb"),
        }

    def _tail(self, path: Path, nbytes: int) -> str:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - nbytes))
            return f.read().decode("utf-8", "replace")

    def start(self, p: dict) -> dict:
        with self._lock:
            cur = self.active()
            if cur:
                raise RuntimeError(f"已有训练在跑：{cur['run']} (pid {cur['pid']})")
            pre = self.preflight(p)
            if not pre["ok"]:
                bad = [i["label"] for i in pre["items"] if i["level"] == "error"]
                raise RuntimeError("预检未通过：" + "；".join(bad))
            argv = self.build_argv(p)
            run_dir = self._dir(str(p.get("name") or DEFAULTS["name"]))
            run_dir.mkdir(parents=True, exist_ok=True)
            log_path = run_dir / "console.log"
            log = open(log_path, "a", encoding="utf-8", buffering=1)
            log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} start =====\n")
            log.write("$ " + " ".join(argv) + "\n")
            env = dict(os.environ, PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false")
            proc = subprocess.Popen(argv, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, start_new_session=True, env=env)
            state = {"pid": proc.pid, "pid_start": self._pid_start(proc.pid), "started": time.time(), "argv": argv,
                     "params": {**DEFAULTS, **{k: v for k, v in p.items() if v is not None}},
                     "cmd": " ".join(argv)}
            (run_dir / "console.json").write_text(json.dumps(state, ensure_ascii=False, indent=2))
            self._series_cache.pop(run_dir.name, None)
            return {"pid": proc.pid, "run": run_dir.name}

    def stop(self, name: str | None = None) -> dict:
        with self._lock:
            act = self.active()
            if not act:
                return {"stopped": False, "detail": "当前没有正在跑的训练"}
            if name and name != act["run"]:
                return {"stopped": False, "detail": f"正在跑的是 {act['run']}"}
            pid = act["pid"]
            killed = []
            for sig, wait in ((signal.SIGTERM, 12.0), (signal.SIGKILL, 3.0)):
                try:
                    os.killpg(os.getpgid(pid), sig)
                except (ProcessLookupError, PermissionError):
                    try:
                        os.kill(pid, sig)
                    except ProcessLookupError:
                        break
                killed.append(sig.name)
                t0 = time.time()
                while time.time() - t0 < wait:
                    try:
                        os.kill(pid, 0)
                    except ProcessLookupError:
                        return {"stopped": True, "run": act["run"], "pid": pid, "signals": killed}
                    stat = Path(f"/proc/{pid}/stat")
                    if stat.exists() and stat.read_text().split(") ", 1)[1].startswith("Z"):
                        return {"stopped": True, "run": act["run"], "pid": pid, "signals": killed}
                    time.sleep(0.25)
            return {"stopped": False, "run": act["run"], "pid": pid,
                    "detail": "已发信号但进程仍在，去机器上看看"}

    # ------------------------------------------------------------ 运行列表 / 曲线
    def runs(self) -> list[dict]:
        out = []
        if not RUNS.exists():
            return out
        for d in sorted(RUNS.iterdir()):
            if not d.is_dir():
                continue
            tb = d / "tb"
            ckpt = d / "latest.pt"
            if not tb.exists() and not ckpt.exists() and not (d / "console.log").exists():
                continue
            row = {"name": d.name, "mtime": int(d.stat().st_mtime),
                   "has_ckpt": ckpt.exists(),
                   "ckpt_mb": round(ckpt.stat().st_size / 2**20, 1) if ckpt.exists() else 0,
                   "has_log": (d / "console.log").exists(),
                   "has_tb": tb.exists(),
                   "running": bool(self._active_pid(d))}
            params = {}
            state = d / "console.json"
            if state.exists():
                try:
                    params = json.loads(state.read_text()).get("params", {})
                except (json.JSONDecodeError, OSError):
                    params = {}
            series = self.series(d.name)
            row["steps"] = {tag: (pts[-1][0] if pts else 0)
                            for tag, pts in series.items() if tag.endswith("loss")}
            row["params"] = params
            out.append(row)
        return sorted(out, key=lambda r: r["mtime"], reverse=True)

    def series(self, name: str) -> dict:
        run_dir = self._dir(name)
        tb = run_dir / "tb"
        files = sorted(tb.glob("events.out.tfevents.*")) if tb.exists() else []
        key = "|".join(f"{f.name}:{f.stat().st_size}:{int(f.stat().st_mtime)}" for f in files)
        cached = self._series_cache.get(name)
        if cached and cached[0] == key:
            return cached[1]
        data = tbparse.read_run(tb) if files else {}
        self._series_cache[name] = (key, data)
        return data

    def curves(self, name: str) -> dict:
        run_dir = self._dir(name)
        series = self.series(name)
        out = {
            "run": name,
            "distill_loss": series.get("distill/loss", []),
            "train_loss": series.get("train/loss", series.get("loss/train", [])),
            "val_loss": series.get("val/loss", series.get("loss/val", [])),
            "steps_per_s": series.get("perf/steps_per_s", []),
            "peak_vram": series.get("perf/peak_vram_mb", []),
            "success": {k.split("/", 1)[1]: v for k, v in series.items()
                        if k.startswith("success/")},
        }
        # 新 run 的 console.log 里还有 ETA 与步速，TB 不一定有
        log = run_dir / "console.log"
        if log.exists() and not out["steps_per_s"]:
            perf, vals = [], []
            for line in self._tail(log, 512 * 1024).splitlines():
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("steps_per_s") and row.get("phase") == "train":
                    perf.append([row["step"], round(row["steps_per_s"], 3)])
                if "val_loss" in row:
                    vals.append([row["step"], round(row["val_loss"], 5)])
            out["steps_per_s"] = perf
            if not out["val_loss"]:
                out["val_loss"] = vals
        return out

    def log(self, name: str, offset: int = 0, limit: int = 64000) -> dict:
        path = self._dir(name) / "console.log"
        if not path.exists():
            return {"text": "", "size": 0, "next": 0}
        size = path.stat().st_size
        start = max(0, int(offset)) if offset else max(0, size - limit)
        with open(path, "rb") as f:
            f.seek(start)
            chunk = f.read(max(0, min(limit, size - start)))
        return {"text": chunk.decode("utf-8", "replace"), "size": size, "next": size}
