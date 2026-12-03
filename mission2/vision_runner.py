"""把现有视觉入口当作独立子进程运行；本模块本身不初始化相机或机器人。"""

from __future__ import annotations

import json
import os
from collections import deque
from pathlib import Path
import signal
import subprocess
import threading
import time


class VisionStepError(RuntimeError):
    """视觉脚本的进程、退出码或运行时间不符合要求。tail 是它输出的最后几行（有的话）。"""

    def __init__(self, message: str, tail: list[str] | None = None):
        super().__init__(message)
        self.tail = list(tail or [])


class VisionRunner:
    SCRIPTS = {
        "terminals": "vision_tools/run_terminals_batch.py",
        "capacitors": "vision_tools/run_capacitors_batch.py",
        "tam": "vision_tools/run_tam_pick_lift.py",
        "zlpfc": "vision_tools/run_zlpfc_pick_lift.py",
    }
    #: SIGTERM 之后留给视觉脚本走自己 stop_session 的时间；超时才 SIGKILL。
    TERM_GRACE_S = 8.0

    def __init__(self, vision_root: str | Path, timeouts_s: dict, log_path: str | Path,
                 term_grace_s: float | None = None):
        self.vision_root = Path(vision_root).resolve()
        self.python = self.vision_root / ".venv-yolo/bin/python"
        self.timeouts_s = {name: float(timeouts_s[name]) for name in self.SCRIPTS}
        self.log_path = Path(log_path)
        self.term_grace_s = float(self.TERM_GRACE_S if term_grace_s is None else term_grace_s)
        #: 当前视觉子进程的 pid / 进程组，供网页后端在父进程被强杀后兜底停止。
        self.state_path = self.log_path.parent / ".current_vision.json"

    def command_for(self, name: str) -> list[str]:
        if name not in self.SCRIPTS:
            raise ValueError(f"不在白名单里的视觉任务：{name}")
        return [str(self.python), self.SCRIPTS[name], "--execute"]

    #: 只拍照检查的参数：两个批次脚本不加 --execute 就是只拍照（不连接机器人）；两个抓取脚本用 --perception-only
    PRECHECK_ARGS = {"terminals": [], "capacitors": [], "tam": ["--perception-only"], "zlpfc": ["--perception-only"]}
    PRECHECK_TIMEOUT_S = 120.0

    def precheck_command_for(self, name: str) -> list[str]:
        if name not in self.SCRIPTS:
            raise ValueError(f"不在白名单里的视觉任务：{name}")
        return [str(self.python), self.SCRIPTS[name], *self.PRECHECK_ARGS[name]]

    def validate_files(self) -> None:
        missing = [str(self.python)] if not self.python.is_file() else []
        missing += [
            str(self.vision_root / script)
            for script in self.SCRIPTS.values()
            if not (self.vision_root / script).is_file()
        ]
        if missing:
            raise FileNotFoundError("视觉入口文件缺失：" + "、".join(missing))
        if not os.access(self.python, os.X_OK):
            raise PermissionError(f"视觉 Python 不可执行：{self.python}")

    def _write_state(self, name: str, process: subprocess.Popen, command: list[str]) -> None:
        row = {"name": name, "pid": process.pid, "pgid": process.pid,
               "started": time.time(), "command": command}
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.state_path)

    def _clear_state(self) -> None:
        try:
            self.state_path.unlink()
        except FileNotFoundError:
            pass

    def _terminate_process_group(self, process: subprocess.Popen, reason: str) -> tuple[int | None, str]:
        """先给子进程清理机会，再强制结束整个进程组；返回 (子进程退出码, 实际发出的信号)。"""
        code = None
        actions = []
        try:
            os.killpg(process.pid, signal.SIGTERM)
            actions.append("SIGTERM")
            try:
                code = process.wait(timeout=self.term_grace_s)
            except subprocess.TimeoutExpired:
                pass
        except ProcessLookupError:
            actions.append("already-exited")
        if code is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
                actions.append("SIGKILL")
            except ProcessLookupError:
                pass
            code = process.wait(timeout=3.0)
        return code, ",".join(actions)

    def _run_process(self, name: str, command: list[str], timeout_s: float) -> tuple[int, list[str]]:
        """跑一个视觉入口到退出，返回 (退出码, 最后几行非空输出)。超时或被中断时先结束整个子进程组再抛。"""
        tail: deque[str] = deque(maxlen=6)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as log:
            log.write(f"\n===== {time.strftime('%F %T')} {name}: {command!r} =====\n")
            log.flush()
            try:
                with subprocess.Popen(
                    command,
                    cwd=self.vision_root,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    start_new_session=True,
                ) as process:
                    self._write_state(name, process, command)

                    def pump_output() -> None:
                        assert process.stdout is not None
                        for line in process.stdout:
                            print(line, end="", flush=True)
                            log.write(line)
                            log.flush()
                            if line.strip():
                                tail.append(line.rstrip())

                    pump = threading.Thread(target=pump_output, name=f"vision-{name}", daemon=True)
                    pump.start()
                    try:
                        returncode = process.wait(timeout=timeout_s)
                    except subprocess.TimeoutExpired as exc:
                        code, actions = self._terminate_process_group(process, "timeout")
                        pump.join(timeout=3.0)
                        log.write(f"TERMINATE reason=timeout pid={process.pid} actions={actions} "
                                  f"child_returncode={code}\n")
                        raise VisionStepError(f"{name} 超过 {timeout_s:g}s，已终止子进程组") from exc
                    except BaseException:
                        # Ctrl-C 或 SIGTERM 转成的 KeyboardInterrupt：必须先结束视觉子进程组，
                        # 不能让它成为孤儿继续驱动机器人。
                        code, actions = self._terminate_process_group(process, "interrupt")
                        pump.join(timeout=3.0)
                        log.write(f"TERMINATE reason=interrupt pid={process.pid} actions={actions} "
                                  f"child_returncode={code}\n")
                        raise
                    pump.join(timeout=3.0)
                    if pump.is_alive():
                        raise VisionStepError(f"{name} 的输出读取线程未退出")
                    log.write(f"===== {name} returncode={returncode} =====\n")
            finally:
                self._clear_state()
        return returncode, list(tail)

    def run(self, name: str) -> dict:
        """运行一个视觉入口。只有退出码为 0 才返回，否则抛异常并停止主任务。"""
        command = self.command_for(name)
        returncode, tail = self._run_process(name, command, self.timeouts_s[name])
        if returncode != 0:
            raise VisionStepError(f"{name} 退出码 {returncode}；完整输出见 {self.log_path}", tail=tail)
        return {"name": name, "command": command, "returncode": returncode}

    def precheck(self, name: str) -> dict:
        """只拍照检查（不连接机器人、不动臂）：物体在不在、料盘够不够。

        退出码非 0 不抛，交给编排器决定跳不跳；超时这类运行问题照旧抛出。
        """
        command = self.precheck_command_for(name)
        returncode, tail = self._run_process(name, command, min(self.timeouts_s[name], self.PRECHECK_TIMEOUT_S))
        return {"name": name, "command": command, "returncode": returncode, "tail": tail}
