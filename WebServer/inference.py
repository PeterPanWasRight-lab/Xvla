"""推理进程管理：扫描 runs/ 下的 checkpoint，启动 / 停止 / 监控 infer_worker.py。

与 trainer.py 同一套模式：
    状态文件  runs/.infer.json   {"pid","started","ckpt","cache","out","log",...}
    日志      runs/.infer.log    worker 的 stdout（逐行 JSON 进度）
    产物      runs/infer_results/<ckpt>__<时间戳>/  summary.json + *.png

checkpoint 信息（步数 / val_loss）不读权重文件，从文件名与 TB 曲线惰性推导，
避免为了列表页去 torch.load 每份 150 MB 的 checkpoint。
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import threading
import time
from pathlib import Path

import trainer

RUNS = trainer.RUNS
ROOT = trainer.ROOT
STATE = RUNS / ".infer.json"
LOG = RUNS / ".infer.log"
OUTROOT = RUNS / "infer_results"


class Inferencer:
    def __init__(self):
        self._lock = threading.Lock()
        self._ckpt_cache: tuple[str, list] | None = None

    # ------------------------------------------------------------ 工具
    @staticmethod
    def _alive(pid: int) -> bool:
        return trainer.Trainer._alive(pid)

    # ------------------------------------------------------------ checkpoint 扫描
    def checkpoints(self) -> list[dict]:
        if not RUNS.exists():
            return []
        sig = self._scan_sig()
        if self._ckpt_cache and self._ckpt_cache[0] == sig:
            return self._ckpt_cache[1]
        out = []
        for d in sorted(RUNS.iterdir()):
            if not d.is_dir():
                continue
            step_of_series = None
            for pt in sorted(d.glob("*.pt")):
                if pt.name == "vision_distilled.pt":  # 视觉塔单文件，不是完整策略
                    continue
                m = re.fullmatch(r"step_(\d+)\.pt", pt.name)
                step = int(m.group(1)) if m else None
                out.append({
                    "run": d.name,
                    "file": str(pt.relative_to(ROOT)),
                    "name": pt.name,
                    "mb": round(pt.stat().st_size / 2**20, 1),
                    "mtime": int(pt.stat().st_mtime),
                    "step": step,
                })
        # latest.pt 的步数与各 run 的 val_loss 从 TB 曲线补齐（惰性、有缓存）
        tr = trainer.Trainer()
        val_of_run: dict[str, float] = {}
        for row in out:
            if row["step"] is None:
                if step_of_series is None:
                    step_of_series = {}
                if row["run"] not in step_of_series:
                    try:
                        series = tr.series(row["run"])
                        pts = series.get("train/loss") or []
                        step_of_series[row["run"]] = pts[-1][0] if pts else 0
                    except Exception:  # noqa: BLE001
                        step_of_series[row["run"]] = 0
                row["step"] = step_of_series[row["run"]]
        for row in out:
            if row["run"] not in val_of_run:
                try:
                    series = tr.series(row["run"])
                    pts = series.get("val/loss") or []
                    val_of_run[row["run"]] = pts[-1][1] if pts else None
                except Exception:  # noqa: BLE001
                    val_of_run[row["run"]] = None
            row["val_loss"] = val_of_run[row["run"]]
        out.sort(key=lambda r: r["mtime"], reverse=True)
        self._ckpt_cache = (sig, out)
        return out

    @staticmethod
    def _scan_sig() -> str:
        """目录 mtime 不会随 latest.pt 覆盖而变化，签名必须包含文件自身。"""
        parts = []
        if RUNS.exists():
            for d in sorted(RUNS.iterdir()):
                if not d.is_dir():
                    continue
                files = list(d.glob("*.pt")) + list(d.glob("tb/events.out.tfevents.*"))
                for f in sorted(files):
                    try:
                        stat = f.stat()
                    except OSError:
                        continue
                    parts.append(f"{f.relative_to(RUNS)}:{stat.st_size}:{stat.st_mtime_ns}")
        return "|".join(parts)

    # ------------------------------------------------------------ 启动 / 停止
    def _params(self) -> dict:
        if not STATE.exists():
            return {}
        try:
            return json.loads(STATE.read_text())
        except (json.JSONDecodeError, OSError):
            return {}

    def status(self) -> dict:
        p = self._params()
        if not p:
            return {"running": False}
        pid = int(p.get("pid") or 0)
        running = trainer.Trainer._same_process(pid, p.get("pid_start"))
        job = {"running": running, "pid": pid, "started": p.get("started"),
               "ckpt": p.get("ckpt"), "cache": p.get("cache"),
               "device": p.get("device"), "out": p.get("out"),
               "flow_steps": p.get("flow_steps"), "ema": p.get("ema")}
        # 进度：从日志尾部的 JSON 行取
        last, tail = {}, ""
        if LOG.exists():
            with open(LOG, "rb") as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                f.seek(max(0, size - 16 * 1024))
                text = f.read().decode("utf-8", "replace")
            for line in text.splitlines()[::-1]:
                line = line.strip()
                if line.startswith("{"):
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if "phase" in row:
                        last = row
                        break
                elif line and not line.startswith("$ "):
                    tail = tail or line
        summary = None
        out_dir = Path(p.get("out") or "")
        if (out_dir / "summary.json").exists():
            try:
                summary = json.loads((out_dir / "summary.json").read_text())
            except (json.JSONDecodeError, OSError):
                summary = None
        if running:
            job.update(done=last.get("done", 0), total=last.get("total", 0),
                       phase=last.get("phase"), window_mean_l2=last.get("window_mean_l2"),
                       elapsed_s=last.get("elapsed_s"))
            job["pct"] = round(100 * job["done"] / max(1, job["total"]), 1) if job.get("total") else 0
        elif summary:
            job.update(done=summary.get("windows"), total=summary.get("windows"),
                       phase="done", summary=summary, pct=100.0)
        else:
            job["error"] = tail or "推理进程已退出且没有产出 summary.json（看 runs/.infer.log 定位）"
        return job

    def start(self, p: dict) -> dict:
        with self._lock:
            cur = self.status()
            if cur.get("running"):
                raise RuntimeError(f"已有推理在跑（pid {cur['pid']}）：{cur.get('ckpt')}")
            ckpt_rel = str(p.get("ckpt") or "").strip()
            if not ckpt_rel:
                raise ValueError("缺少 checkpoint")
            ckpt = (ROOT / ckpt_rel).resolve()
            if ROOT not in ckpt.parents:
                raise ValueError("checkpoint 必须在项目目录内")
            if not ckpt.exists():
                raise ValueError(f"checkpoint 不存在：{ckpt_rel}")
            cache_rel = str(p.get("cache") or "").strip()
            cache = (ROOT / cache_rel).resolve() if cache_rel else None
            if not cache or ROOT not in cache.parents:
                raise ValueError("要选一份项目目录内的完整训练缓存（runs/cache_*）")
            try:
                manifest = json.loads((cache / "manifest.json").read_text())
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(f"训练缓存 manifest 不可读：{exc}") from exc
            if manifest.get("complete") is not True:
                raise ValueError("训练缓存尚未构建完成，不能用于推理评估")
            device = str(p.get("device") or "cuda:0")
            flow = max(1, int(p.get("flow_steps") or 10))
            eps = max(1, int(p.get("episodes") or 6))
            per_ep = max(1, int(p.get("per_episode") or 8))
            batch = max(1, int(p.get("batch") or 32))
            use_ema = p.get("ema") is not False
            stamp = time.strftime("%m%d-%H%M%S")
            out_dir = OUTROOT / f"{ckpt.parent.name}__{ckpt.stem}__{stamp}"
            RUNS.mkdir(parents=True, exist_ok=True)
            argv = [str(ROOT / ".venv/bin/python"), str(Path(__file__).resolve().parent / "infer_worker.py"),
                    "--ckpt", str(ckpt.relative_to(ROOT)), "--cache", str(cache.relative_to(ROOT)),
                    "--device", device, "--episodes", str(eps), "--per-episode", str(per_ep),
                    "--flow-steps", str(flow), "--batch", str(batch), "--out", str(out_dir)]
            if not use_ema:
                argv.append("--no-ema")
            log = open(LOG, "w", encoding="utf-8", buffering=1)
            log.write("$ " + " ".join(argv) + "\n")
            env = dict(os.environ, PYTHONUNBUFFERED="1")
            proc = subprocess.Popen(argv, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, start_new_session=True, env=env)
            STATE.write_text(json.dumps({
                "pid": proc.pid, "pid_start": trainer.Trainer._pid_start(proc.pid),
                "started": time.time(), "argv": argv,
                "ckpt": str(ckpt.relative_to(ROOT)), "cache": str(cache.relative_to(ROOT)),
                "device": device, "flow_steps": flow, "episodes": eps,
                "per_episode": per_ep, "ema": use_ema, "out": str(out_dir),
                "log": str(LOG)}, ensure_ascii=False, indent=2))
            self._ckpt_cache = None
            return {"pid": proc.pid, "out": str(out_dir.relative_to(ROOT))}

    def stop(self) -> dict:
        with self._lock:
            p = self._params()
            pid = int(p.get("pid") or 0)
            if not trainer.Trainer._same_process(pid, p.get("pid_start")):
                return {"stopped": False, "detail": "当前没有在跑的推理"}
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(os.getpgid(pid), sig)
                except (ProcessLookupError, PermissionError):
                    try:
                        os.kill(pid, sig)
                    except ProcessLookupError:
                        break
                time.sleep(1.0 if sig == signal.SIGTERM else 0.4)
                if not self._alive(pid):
                    break
            stopped = not self._alive(pid)
            return {"stopped": stopped, "pid": pid,
                    **({} if stopped else {"detail": "已发信号但推理进程仍在，请检查进程状态"})}

    # ------------------------------------------------------------ 历史结果
    def results(self) -> list[dict]:
        out = []
        if not OUTROOT.exists():
            return out
        for d in sorted(OUTROOT.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
            s = d / "summary.json"
            if not s.exists():
                continue
            try:
                summary = json.loads(s.read_text())
            except (json.JSONDecodeError, OSError):
                continue
            out.append({"dir": str(d.relative_to(ROOT)), "summary": summary})
        return out
