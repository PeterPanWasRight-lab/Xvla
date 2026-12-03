"""用真实子进程验证 mission2 的停止路径：视觉阶段被中断时，子进程组必须一起结束。

不连接任何硬件：临时“视觉工程”里的脚本只打印和睡眠，但像真脚本一样把 SIGTERM
转成 KeyboardInterrupt 并做清理退出。
"""

from __future__ import annotations

import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest

from mission2.vision_runner import VisionRunner

ROOT = Path(__file__).resolve().parents[2]

FAKE_CHILD = r'''
import os, signal, sys, time
open(os.environ["FAKE_PIDFILE"], "w").write(str(os.getpid()))
if os.environ.get("FAKE_MODE") == "stubborn":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
else:
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
t0 = time.time()
try:
    while time.time() - t0 < 60:
        print("working", flush=True)
        time.sleep(0.2)
except KeyboardInterrupt:
    open(os.environ["FAKE_MARKER"], "w").write("cleanup")
    time.sleep(1.0)
    sys.exit(130)
'''

DRIVER = r'''
import sys
sys.path.insert(0, sys.argv[1])
from mission2.run_mission2 import install_signal_handlers
from mission2.vision_runner import VisionRunner
install_signal_handlers()
root, log, name, grace = sys.argv[2:6]
runner = VisionRunner(root, {k: 60 for k in VisionRunner.SCRIPTS}, log, term_grace_s=float(grace))
try:
    runner.run(name)
    sys.exit(0)
except KeyboardInterrupt:
    print("DRIVER_INTERRUPTED", flush=True)
    sys.exit(130)
'''


def _wait_for(predicate, timeout, message):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError(message)


def _pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class RealSubprocessStopTests(unittest.TestCase):
    def run_and_signal(self, sig, mode, grace):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "vision"
            python = root / ".venv-yolo/bin/python"
            python.parent.mkdir(parents=True)
            python.symlink_to(sys.executable)
            for script in VisionRunner.SCRIPTS.values():
                path = root / script
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(FAKE_CHILD, encoding="utf-8")
            driver = base / "driver.py"
            driver.write_text(DRIVER, encoding="utf-8")
            pidfile, marker, log = base / "child.pid", base / "marker", base / "logs/vision.log"
            env = dict(os.environ, FAKE_PIDFILE=str(pidfile), FAKE_MARKER=str(marker), FAKE_MODE=mode)
            env.pop("PYTHONPATH", None)
            started = time.monotonic()
            process = subprocess.Popen(
                [sys.executable, str(driver), str(ROOT), str(root), str(log), "terminals", str(grace)],
                cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            try:
                _wait_for(pidfile.exists, 15, "假视觉脚本没有启动")
                child_pid = int(pidfile.read_text())
                os.kill(process.pid, sig)
                out, _ = process.communicate(timeout=30)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate()
            elapsed = time.monotonic() - started
            self.assertEqual(process.returncode, 130, out)
            _wait_for(lambda: not _pid_alive(child_pid), 15,
                      f"视觉子进程 {child_pid} 在父进程退出后仍然活着")
            self.assertFalse((log.parent / ".current_vision.json").exists())
            self.assertIn("TERMINATE reason=interrupt", log.read_text(encoding="utf-8"))
            return marker.exists(), elapsed

    def test_sigint_stops_graceful_vision_child(self):
        cleaned, elapsed = self.run_and_signal(signal.SIGINT, "graceful", 8.0)
        self.assertTrue(cleaned, "子进程应收到 SIGTERM 并完成自己的清理")
        self.assertLess(elapsed, 15)

    def test_sigterm_uses_the_same_cleanup_path(self):
        cleaned, elapsed = self.run_and_signal(signal.SIGTERM, "graceful", 8.0)
        self.assertTrue(cleaned)
        self.assertLess(elapsed, 15)

    def test_stubborn_child_is_killed_after_grace(self):
        cleaned, elapsed = self.run_and_signal(signal.SIGINT, "stubborn", 1.5)
        self.assertFalse(cleaned, "忽略 SIGTERM 的子进程不应完成清理")
        self.assertLess(elapsed, 15)


if __name__ == "__main__":
    unittest.main()
