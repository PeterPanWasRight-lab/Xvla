# 页面验收用的假环境：真的任务后端 Handler + 假的视觉工程 + 假的工具子进程，
# 外面再套一个模拟 ps server.py 的入口（静态页 + /api/mission/* 代理）。不开相机、不连机器人。
#
#    python WebServer/tests_offline/page_check/harness.py 18944
#    node WebServer/tests_offline/page_check/drive.mjs http://127.0.0.1:18944      # 无头 Chrome 把页面点一遍
#
# /__ctl/nomotion、/__ctl/motion、/__ctl/mission_on、/__ctl/mission_off 是给驱动脚本用的开关。
import json
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "WebServer"), str(ROOT / "WebServer/tests_offline"), str(ROOT)]
os.environ["no_proxy"] = "127.0.0.1,localhost"

import vision_tools as vt
from mission_bridge import Handler, MissionBackend
from mission_bridge_offline import FakeTool, make_repo

STATIC = ROOT / "WebServer/static"
tmp = tempfile.TemporaryDirectory()
base = Path(tmp.name).resolve()
repo = make_repo(base, calibrated=True)
vision = base / "vision"
(vision / "lerobot06/bin").mkdir(parents=True)
(vision / "lerobot06/bin/python").write_text("#!/bin/sh\n")
(vision / "lerobot06/bin/python").chmod(0o755)
vt.LEROBOT_PYTHON = str(vision / "lerobot06/bin/python")
python = vision / ".venv-yolo/bin/python"
python.write_text("#!/bin/sh\n")
python.chmod(0o755)
for script in {tool.get("script") for _f, tool in vt.iter_tools()} - {None}:
    (vision / script).parent.mkdir(parents=True, exist_ok=True)
    (vision / script).write_text("")
(vision / "configs").mkdir(exist_ok=True)
(vision / "configs/program2_tam_side_trial_20261119_08.json").write_text(json.dumps({
    "handeye_file": "/home/gm/Project/vision/calibration_runs/head_plain_20261204_01/result.json",
    "workspace_limits": {"x_min": 250.0, "x_max": 600.0, "y_min": -565.0, "y_max": 10.0, "z_min": 7.0, "z_max": 200.0},
    "fixed_place_z_base_mm_by_component": {"terminal_3p": -13.0, "terminal_4p": -13.0, "terminal_6p": -13.0},
    "free_space_motion": {"travel_speed_mm_s": 60, "vertical_speed_mm_s": 45.0},
    "descent_speed_mm_s": 20.0, "contact_approach_distance_mm": 15, "contact_approach_speed_mm_s": 3,
    "rotation_speed_deg_s": 10.0}))
(vision / "configs/terminals_observation_pose.json").write_text(json.dumps(
    {"pose_xyz_rz_ry_rx_mm_deg": [382.6059, -5.5577, 66.5806, -162.8767, 3.1748, -176.8066]}))
(vision / "configs/capacitors_orange_placement.json").write_text(json.dumps(
    {"fixed_place_orientation_rz_ry_rx_deg": [-150.26, 15.67, -153.06], "fixed_place_z_base_mm_by_component":
     {"capacitor_large": -13.0, "capacitor_small": -13.0, "capacitor_film": -13.0}}))


def png(width, height, seed):
    raw = b"".join(b"\x00" + bytes(v for x in range(width) for v in (
        (x * 3 + seed * 40) % 256, (y * 5 + seed * 90) % 256, (x + y + seed * 30) % 256)) for y in range(height))
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


reports = vision / "vision_reports"
reports.mkdir()
for n in range(1, 4):
    (reports / f"terminals_batch_20261204_17000{n}_00000{n}").mkdir()
(reports / "run_a").mkdir()
(reports / "run_a/detections_crop.png").write_bytes(png(160, 120, 1))
(reports / "run_a/predictions.json").write_text(json.dumps({"detections": [{"class": "TAM电感", "conf": 0.93}]}))
(reports / "zlpfc_reactor_upright_manual_20261204_01").mkdir()
(vision / "calibration_runs").mkdir()
(vision / "calibration_runs/head_plain_20261204_01").mkdir()
# 采过图的目录：和真程序一样带 capture_report.json；只采 RGB-D 的工具写在 camera_reports 下
for rel in ("vision_reports/run_a/observation/recognition/capture", "camera_reports/20261204T161018_832266Z_rgbd"):
    (vision / rel).mkdir(parents=True)
    (vision / rel / "capture_report.json").write_text("{}")
    (vision / rel / "frame_000").mkdir()
    (vision / rel / "frame_000/rgb.png").write_bytes(png(64, 48, 7))

alive = set()
counter = [0]


class FakeStdin:
    def __init__(self):
        self.lines = []
        self.event = threading.Event()
        self.closed = False

    def write(self, text):
        self.lines.append(text)
        self.event.set()

    def flush(self):
        pass

    def close(self):
        self.closed = True
        self.event.set()

    def read_line(self, timeout):
        if not self.event.wait(timeout):
            return None
        self.event.clear()
        return self.lines.pop(0) if self.lines else None


class FakeProc:
    def __init__(self, argv, **kwargs):
        counter[0] += 1
        self.pid = 600000 + counter[0]
        self.stdin = FakeStdin() if kwargs.get("stdin") == subprocess.PIPE else None
        self.done = threading.Event()
        self.code = 0
        # 真子进程拿的是继承来的文件描述符；假进程自己再开一份，不然后端一关句柄它就写不进去
        kwargs["stdout"] = open(kwargs["stdout"].name, "a", encoding="utf-8")
        self.thread = threading.Thread(target=self.run_work, args=(argv, kwargs), daemon=True)
        self.kwargs = kwargs
        alive.add(self.pid)
        self.thread.start()

    def run_work(self, argv, kwargs):
        try:
            self.work(argv, kwargs)
        finally:
            self.done.set()      # 假进程自己出错也要「退出」，别把问题藏成一直不结束
            kwargs["stdout"].close()

    def say(self, out, text):
        out.write(text + "\n")
        out.flush()

    def work(self, argv, kwargs):
        out, stdin = kwargs["stdout"], self.stdin
        script = argv[1] if len(argv) > 1 else ""
        self.say(out, "load extensions from /pyorbbecsdk/extensions")
        if script.endswith("test_components_yolo.py") and "--capture" in argv:
            target = reports / f"yolo_live_test_20261204_20{counter[0]:04d}_000000"
            target.mkdir()
            (target / "detections_crop.png").write_bytes(png(290, 280, counter[0]))
            (target / "detections_original.png").write_bytes(png(200, 112, counter[0] + 3))
            (target / "predictions.json").write_text(json.dumps({"detections": [{"class": "TAM电感", "conf": 0.935}]}))
            self.say(out, "1/3 采集头部相机RGB-D（不操作机械臂）")
            time.sleep(0.4)
            self.say(out, "2/3 YOLO识别图像 290×280，阈值0.5")
            self.say(out, f"结果目录：{target}")
            self.say(out, "D1 TAM电感 置信度=0.935 → A区")
            time.sleep(0.8)
            self.code = 0
        elif script.endswith("component_state_references.py"):
            self.say(out, "component_state_references: 等待输入（输入 START 开始）")
            count = 0
            deadline = time.time() + 30
            while True:
                # 假进程收不到信号：后端停止时会把 stop_requested 写进状态文件，这里照着它退出
                line = stdin.read_line(0.2)
                try:
                    stop = json.loads((repo / "mission2/.web_tool.json").read_text()).get("stop_requested")
                except Exception:  # noqa: BLE001
                    stop = False
                if stop:
                    self.say(out, "KeyboardInterrupt（模拟：收到停止信号）")
                    self.code = 130
                    break
                if time.time() > deadline:
                    self.code = 1
                    break
                if line is None:
                    continue
                text = line.strip()
                self.say(out, f"收到：{text!r}")
                if text == "q":
                    self.code = 130
                    break
                if text == "START" or text == "":
                    count += 1
                    self.say(out, f"已拍照 {count}")
                if count >= 3:
                    break
        elif script.endswith("capture_orbbec_rgbd.py") and "--capture" in argv:
            # 只采一组 RGB-D：输出在 camera_reports 下，程序只在最后一行用 JSON 报告目录
            self.say(out, "load extensions from /pyorbbecsdk/extensions")
            time.sleep(0.3)
            self.say(out, '{"status": "captured", "output": "' + str(vision / "camera_reports/20261204T161018_832266Z_rgbd")
                         + '", "physical_validation_pending": true}')
        elif script.endswith("run_tam_pick_lift.py") and "--perception-only" in argv:
            # 灯关着、没找到料盘：真程序在这种情况下就是停在这一句
            self.say(out, "1/3 采集头部相机RGB-D（不操作机械臂）")
            time.sleep(0.3)
            self.say(out, '{"status": "captured", "output": "' + str(vision / "vision_reports/run_a/observation/recognition/capture")
                         + '", "physical_validation_pending": true}')
            self.say(out, "测试停止：未定位到深蓝料盘；不回退为整图识别")
            self.code = 1
        elif script.endswith("test_components_yolo.py") and "--capture-dir" in argv:
            self.say(out, "1/3 读取保存的RGB-D，不启动相机")
            self.say(out, f"2/3 YOLO识别图像 290×280，阈值0.5，输入 {argv[argv.index('--capture-dir') + 1]}")
            self.say(out, "3/3 保存识别图、逐物体掩膜与JSON")
            self.code = 0
        elif "--execute" in argv:
            self.say(out, "1/5 新图YOLO型号识别与实例分割")
            time.sleep(0.3)
            self.say(out, f"结果目录：{reports / 'run_a'}")
            self.say(out, "5/5 抓取→竖直抬升60毫米→保持夹持")
            time.sleep(0.5)
            self.code = 0
        else:
            self.say(out, f"fake run: {' '.join(argv[1:])}")
            time.sleep(0.2)
        self.done.set()

    def wait(self, timeout=None):
        self.done.wait(timeout if timeout is None else min(timeout, 60))
        return self.code if self.done.is_set() else -9


backend = MissionBackend(repo_root=repo, popen=FakeProc, run=FakeTool(), alive=lambda pid, pid_start=None: pid in alive)
backend._check_single_writer = lambda: None
backend._check_colleague = lambda: None
Handler.backend = backend
api = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
API_PORT = api.server_address[1]
threading.Thread(target=api.serve_forever, daemon=True).start()


class Hub(BaseHTTPRequestHandler):
    """模拟 ps 的 server.py：静态页 + /api/mission/* 透明代理（普通接口 8 秒超时）。"""

    def log_message(self, *args):
        pass

    def _relay(self, method):
        path = self.path.split("?")[0]
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else None
        upstream = f"http://127.0.0.1:{API_PORT}/api/{path[len('/api/mission/'):]}{('?' + self.path.split('?', 1)[1]) if '?' in self.path else ''}"
        request = urllib.request.Request(upstream, data=body, method=method,
                                         headers={"Content-Type": self.headers.get("Content-Type", "application/json")})
        try:
            with urllib.request.urlopen(request, timeout=8) as response:
                status, ctype, data = response.status, response.headers.get("Content-Type"), response.read()
        except urllib.error.HTTPError as error:
            status, ctype, data = error.code, error.headers.get("Content-Type"), error.read()
        except Exception as exc:  # noqa: BLE001
            status, ctype, data = 502, "application/json", json.dumps({"error": f"任务后端不可达：{exc}"}).encode()
        self.send_response(status)
        self.send_header("Content-Type", ctype or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _static(self):
        path = self.path.split("?")[0]
        name = {"": "index.html", "/": "index.html", "/mission": "missions.html"}.get(
            path, path.lstrip("/"))
        target = (STATIC / name).resolve()
        if STATIC.resolve() not in target.parents and target != STATIC:
            self.send_error(404)
            return
        if not target.exists():
            self.send_error(404)
            return
        types = {".html": "text/html; charset=utf-8", ".png": "image/png", ".js": "text/javascript"}
        data = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", types.get(target.suffix, "application/octet-stream"))
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        # 验收用的开关：模拟只读后端、mission2 在跑
        if self.path.startswith("/__ctl/"):
            what = self.path.rsplit("/", 1)[1]
            if what == "nomotion":
                backend.allow_motion = False
            elif what == "motion":
                backend.allow_motion = True
            elif what == "mission_on":
                (repo / "mission2/.web_run.json").write_text(json.dumps({"pid": 600001, "started": time.time()}))
                alive.add(600001)
            elif what == "mission_off":
                (repo / "mission2/.web_run.json").unlink(missing_ok=True)
                alive.discard(600001)
            data = b'{"ok": true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if self.path.startswith("/api/mission/"):
            return self._relay("GET")
        return self._static()

    def do_POST(self):
        if self.path.startswith("/api/mission/"):
            return self._relay("POST")
        self.send_error(404)


hub = ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1]) if len(sys.argv) > 1 else 0), Hub)
print(f"HUB_PORT={hub.server_address[1]}", flush=True)
try:
    hub.serve_forever()
except KeyboardInterrupt:
    pass
