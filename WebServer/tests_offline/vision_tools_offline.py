"""vision_tools.py（视觉调试工具）的离线测试：假 Popen、临时的假视觉工程目录；不开相机、不连机器人、
不启动清单里的任何真实脚本。

    python WebServer/tests_offline/vision_tools_offline.py
"""

from __future__ import annotations

import fcntl
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from unittest import mock
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
for sub in ("WebServer/tests_offline", "WebServer", "."):
    if str(ROOT / sub) not in sys.path:
        sys.path.insert(0, str(ROOT / sub))
os.environ["no_proxy"] = ",".join(filter(None, [os.environ.get("no_proxy"), "127.0.0.1,localhost"]))

import vision_tools as vt
from mission_bridge import Handler
from mission_bridge_offline import MISSION_PID, make_backend, make_repo

MOTION_CONFIG = "configs/program2_tam_side_trial_20261119_08.json"


class ToolProc:
    """假的工具子进程：wait 一直等到 release；interactive 时带一个可写的 stdin。"""

    def __init__(self, pid, release, stdin=None, code=0):
        self.pid, self._release, self.stdin, self._code = pid, release, stdin, code
        self.timeouts = []

    def wait(self, timeout=None):
        self.timeouts.append(timeout)
        self._release.wait(5)
        return self._code


# ---------------------------------------------------------------- 清单

class CatalogTests(unittest.TestCase):
    def test_ids_are_unique_and_every_mode_is_complete(self):
        ids = [tool["id"] for _family, tool in vt.iter_tools()]
        self.assertEqual(len(ids), len(set(ids)))
        for family, tool in vt.iter_tools():
            self.assertTrue(family["title"] and family["doc"] and family["intro"], family["id"])
            self.assertTrue(tool["title"] and tool["id"], family["id"])
            if tool.get("kind") == "grasp_z":
                continue
            self.assertTrue(tool["modes"], tool["id"])
            for mode, spec in tool["modes"].items():
                with self.subTest(tool=tool["id"], mode=mode):
                    self.assertTrue(spec["label"] and spec["help"])
                    self.assertIsInstance(spec["args"], list)
                    self.assertTrue(set(spec["risks"]) <= set(vt.RISKS))
                    self.assertGreater(spec["timeout_s"], 0)
                    if "interactive" in spec["risks"]:
                        self.assertGreaterEqual(spec["timeout_s"], 3600)

    def test_every_script_in_the_document_is_on_the_page(self):
        """文档代码块里出现过的脚本都要有入口；抓取 Z 走任务后端原有的接口。"""
        scripts = {tool.get("script") for _family, tool in vt.iter_tools()} - {None}
        self.assertEqual(sorted(scripts), sorted(set(vt.SCRIPTS_IN_DOC) - {"vision_tools/set_component_grasp_z.py"}))
        _family, tool = vt.find_tool("grasp_z")
        self.assertEqual(tool["kind"], "grasp_z")
        for script in scripts:
            self.assertTrue(script.startswith(("vision_tools/", "camera_tools/")), script)
            self.assertNotIn("..", script)

    def test_command_lines_match_the_document(self):
        root, yolo = Path("/home/gm/Project/vision"), "/home/gm/Project/vision/.venv-yolo/bin/python"
        cases = [
            (("tam_pick_lift", "execute", {}),
             f"{yolo} vision_tools/run_tam_pick_lift.py --execute --pregrasp-position 128"),
            (("zlpfc_pick_lift", "perception", {}),
             f"{yolo} vision_tools/run_zlpfc_pick_lift.py --perception-only --state auto"),
            (("component_cycle", "execute", {"component": "capacitor_large", "destination": "orange"}),
             f"{yolo} vision_tools/run_component_cycle.py --execute --component capacitor_large --state auto "
             "--destination orange"),
            (("terminals_batch", "photo", {}),
             f"{yolo} vision_tools/run_terminals_batch.py --placement-spacing-mm 50"),
            (("terminals_batch", "execute",
              {"strict": True, "order": ["terminal_6p", "terminal_3p", "terminal_4p"]}),
             f"{yolo} vision_tools/run_terminals_batch.py --execute --placement-spacing-mm 50 --strict-types "
             "--order terminal_6p terminal_3p terminal_4p"),
            (("capacitors_batch", "execute", {}),
             f"{yolo} vision_tools/run_capacitors_batch.py --execute --placement-spacing-mm 50"),
            (("yolo_full_frame", "run", {}),
             f"{yolo} vision_tools/test_components_yolo.py --capture --full-frame --imgsz 1280 "
             "--weights training_runs/components_yolo26s_seg_color_v4/weights/best.pt "
             "--capture-config configs/head_rgbd_static_cycle_capture.json"),
            (("yolo_saved", "run", {"capture_dir": "vision_reports/r1/observation/recognition/capture"}),
             f"{yolo} vision_tools/test_components_yolo.py --capture-dir "
             "vision_reports/r1/observation/recognition/capture"),
            (("left_gripper", "position", {"position": 0}), f"{yolo} vision_tools/set_left_gripper.py --position 0"),
            (("left_gripper", "read", {}), f"{yolo} vision_tools/set_left_gripper.py --read"),
            (("place_z", "set", {"component": "terminal_4p", "z": 16}),
             f"{yolo} vision_tools/set_component_place_z.py --component terminal_4p --z 16"),
            (("observation_pose", "from_current", {}),
             f"{yolo} vision_tools/set_terminals_observation_pose.py --from-current"),
            (("observation_pose", "pose", {"pose": [502.148, -100.056, 99.563, -162.988, 3.021, -177.001]}),
             f"{yolo} vision_tools/set_terminals_observation_pose.py --pose 502.148 -100.056 99.563 "
             "-162.988 3.021 -177.001"),
            (("capacitors_placement", "height_from_current", {}),
             f"{yolo} vision_tools/set_capacitors_placement.py --height-from-current"),
            (("capacitors_placement", "set_z", {"z": -13}),
             f"{yolo} vision_tools/set_capacitors_placement.py --z -13"),
            (("handeye", "collect", {"output": "calibration_runs/head_aruco100_20261204_01"}),
             f"{vt.LEROBOT_PYTHON} vision_tools/calibrate_head_camera.py --collect --config "
             "configs/head_aruco100_handeye_20261204.json --output calibration_runs/head_aruco100_20261204_01"),
            (("handeye", "solve", {"output": "calibration_runs/head_plain_new_01"}),
             f"{vt.LEROBOT_PYTHON} vision_tools/calibrate_head_camera.py --solve-only --config "
             "configs/head_aruco100_handeye_20261204.json --output calibration_runs/head_plain_new_01"),
            (("point_tcp", "resume", {"output": "calibration_runs/tcp_screw_new_01"}),
             f"{vt.LEROBOT_PYTHON} vision_tools/calibrate_point_tcp.py --config "
             "configs/tcp_pivot_screw_tip_20261117.json --collect --resume --output calibration_runs/tcp_screw_new_01"),
            (("camera_profiles", "run", {}),
             f"{vt.LEROBOT_PYTHON} camera_tools/capture_orbbec_rgbd.py --config "
             "configs/head_rgbd_capture_plan_20261112_01.json --list-profiles"),
            (("camera_capture", "run", {}),
             f"{vt.LEROBOT_PYTHON} camera_tools/capture_orbbec_rgbd.py --config "
             "configs/head_rgbd_capture_plan_20261112_01.json --capture"),
            (("lsusb", "run", {}), "lsusb -t"),
            (("template_status", "run", {}), f"{yolo} vision_tools/prepare_component_grasps.py status"),
            (("template_observe", "run",
              {"component": "zlpfc_reactor", "state": "upright", "output": "vision_reports/zlpfc_upright_teaching_01"}),
             f"{yolo} vision_tools/record_grasp_template.py observe --component zlpfc_reactor --state upright "
             "--output vision_reports/zlpfc_upright_teaching_01"),
            (("template_register", "run",
              {"observation": "vision_reports/zlpfc_upright_teaching_01", "pregrasp": 70, "z_min": -16}),
             f"{yolo} vision_tools/record_grasp_template.py register --confirm-grasp-pose-and-scene-unchanged "
             "--observation vision_reports/zlpfc_upright_teaching_01 --pregrasp-position 70 --z-min -16"),
            (("template_register_legacy", "run",
              {"observation": "vision_reports/zlpfc_upright_teaching_01", "axis": "silhouette", "pregrasp": 128}),
             f"{yolo} vision_tools/prepare_component_grasps.py register --confirm-grasp-pose-and-scene-unchanged "
             "--observation vision_reports/zlpfc_upright_teaching_01 --axis silhouette --pregrasp-position 128"),
            (("film_state_references", "run", {"state": "side", "count": 5}),
             f"{yolo} vision_tools/component_state_references.py --component capacitor_film --state side --count 5"),
        ]
        for (tool_id, mode, params), expected in cases:
            with self.subTest(tool=tool_id, mode=mode):
                _family, tool = vt.find_tool(tool_id)
                self.assertEqual(" ".join(vt.command_line(tool, mode, params, root)), expected)

    def test_only_motion_and_writes_ask_for_confirmation(self):
        for _family, tool in vt.iter_tools():
            for mode, spec in (tool.get("modes") or {}).items():
                risky = vt.needs_confirm(spec["risks"])
                if spec["label"] == "真机执行":
                    self.assertTrue(risky, tool["id"])
                    self.assertIn("motion", spec["risks"], tool["id"])
                if not spec["risks"]:
                    self.assertFalse(risky, tool["id"])


# ---------------------------------------------------------------- 参数

class BuildTests(unittest.TestCase):
    def tool(self, tool_id):
        return vt.find_tool(tool_id)[1]

    def test_numbers_enums_and_flags_are_checked(self):
        tool = self.tool("tam_pick_lift")
        for bad in (-1, 255, 12.5, True, "128", float("nan")):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                vt.build_argv(tool, "execute", {"pregrasp": bad})
        with self.assertRaises(ValueError):
            vt.build_argv(self.tool("component_cycle"), "execute", {"component": "tam_inductor"})
        with self.assertRaises(ValueError):
            vt.build_argv(self.tool("left_gripper"), "position", {"position": None})
        with self.assertRaises(ValueError):
            vt.build_argv(self.tool("terminals_batch"), "execute", {"strict": "yes"})
        with self.assertRaises(ValueError):
            vt.build_argv(self.tool("observation_pose"), "pose", {"pose": [1, 2, 3]})
        with self.assertRaises(ValueError):
            vt.build_argv(self.tool("terminals_batch"), "execute",
                          {"strict": True, "order": ["terminal_3p", "terminal_3p", "terminal_4p"]})
        with self.assertRaises(ValueError):
            vt.build_argv(self.tool("terminals_batch"), "execute", {"strict": True, "order": "terminal_3p"})
        with self.assertRaises(ValueError):
            vt.build_argv(tool, "execute", "params")      # params 不是对象

    def test_directories_cannot_escape_the_vision_project(self):
        for bad in ("/etc", "../vision_reports/x", "vision_reports/../../x", "a b", "", "x;rm", None, 5):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                vt.build_argv(self.tool("yolo_saved"), "run", {"capture_dir": bad})
        self.assertEqual(vt.build_argv(self.tool("yolo_saved"), "run", {"capture_dir": "vision_reports/r1/capture/"})[0],
                         ["--capture-dir", "vision_reports/r1/capture"])

    def test_parameters_follow_the_mode_and_conditions(self):
        tool = self.tool("tam_pick_lift")
        self.assertEqual(vt.build_argv(tool, "perception", {"pregrasp": 100})[0], ["--perception-only"])
        self.assertEqual(vt.build_argv(tool, "execute", {})[0], ["--execute", "--pregrasp-position", "128"])
        batch = self.tool("terminals_batch")
        self.assertNotIn("--order", vt.build_argv(batch, "execute", {})[0])
        self.assertNotIn("--strict-types", vt.build_argv(batch, "execute", {})[0])
        self.assertEqual(vt.build_argv(self.tool("handeye"), "plan", {})[0],
                         ["--config", "configs/head_aruco100_handeye_20261204.json"])
        self.assertEqual(vt.build_argv(self.tool("observation_pose"), "pose", {"pose": [1, 2.5, -3, 4, 5, 6]})[0],
                         ["--pose", "1", "2.5", "-3", "4", "5", "6"])

    def test_floats_keep_six_decimals_like_the_page_preview(self):
        """页面预览按 6 位小数显示；后端执行时不能再按 6 位有效数字把精度吃掉（382.60589 → 382.606）。"""
        pose = [382.6058902817934, -5.557660190785128, 66.58055169637953,
                -162.8766900119541, 3.1747626819320125, -176.8066460943592]
        self.assertEqual(vt.build_argv(self.tool("observation_pose"), "pose", {"pose": pose})[0],
                         ["--pose", "382.60589", "-5.55766", "66.580552", "-162.87669", "3.174763", "-176.806646"])
        place = self.tool("place_z")
        self.assertEqual(vt.build_argv(place, "set", {"component": "terminal_4p", "z": 14.6177})[0][-1], "14.6177")
        self.assertEqual(vt.build_argv(place, "set", {"component": "terminal_4p", "z": -13.0})[0][-1], "-13")
        self.assertEqual([vt._fmt_number(v) for v in (0.0000004, -0.0000001, 1234.5678)], ["0", "0", "1234.5678"])

    def test_tool_specific_rules(self):
        cases = [
            ("component_cycle", "execute", {"component": "terminal_3p", "state": "upright"}),
            ("component_cycle", "execute", {"component": "capacitor_film", "state": "upright"}),
            ("component_cycle", "execute", {"component": "zlpfc_reactor", "destination": "orange"}),
            ("template_observe", "run", {"component": "terminal_6p", "state": "upright", "output": "vision_reports/a"}),
            ("place_z", "set", {"component": "terminals"}),
        ]
        for tool_id, mode, params in cases:
            _family, tool = vt.find_tool(tool_id)
            with self.subTest(tool=tool_id, params=params), self.assertRaises(ValueError):
                vt.build_argv(tool, mode, params)
                vt.TOOL_CHECKS[tool["check"]](tool, mode, params)
        # 端子选 auto（程序自己按侧躺处理）是允许的
        _family, tool = vt.find_tool("component_cycle")
        vt.TOOL_CHECKS[tool["check"]](tool, "execute", {"component": "terminal_3p", "state": "auto"})


# ---------------------------------------------------------------- 运行器

class ToolBase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.repo = make_repo(self.base, calibrated=True)
        self.vision = (self.base / "vision").resolve()   # macOS 的 /var 是链接，和后端一样用解析后的真实路径
        # 假的视觉工程：解释器可执行、清单里的脚本都在、几份配置、两个结果目录
        self._lerobot = self.base / "lerobot06/bin/python"
        self._lerobot.parent.mkdir(parents=True)
        self._lerobot.write_text("#!/bin/sh\n")
        self._lerobot.chmod(0o755)
        patcher = mock.patch.object(vt, "LEROBOT_PYTHON", str(self._lerobot))
        patcher.start()
        self.addCleanup(patcher.stop)
        python = self.vision / ".venv-yolo/bin/python"
        python.write_text("#!/bin/sh\n")
        python.chmod(0o755)
        for script in {tool.get("script") for _family, tool in vt.iter_tools()} - {None}:
            (self.vision / script).parent.mkdir(parents=True, exist_ok=True)
            (self.vision / script).write_text("")
        for rel, data in ((MOTION_CONFIG, {"handeye_file": "/x/result.json", "workspace_limits": {"x_min": 250}}),
                          ("configs/terminals_observation_pose.json", {"pose_xyz_rz_ry_rx_mm_deg": [1, 2, 3, 4, 5, 6]}),
                          ("configs/capacitors_orange_placement.json", {"fixed_place_z_base_mm_by_component": {"a": -13}})):
            (self.vision / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.vision / rel).write_text(json.dumps(data))
        run_a = self.vision / "vision_reports/run_a"
        run_a.mkdir(parents=True)
        (run_a / "img.png").write_bytes(b"PNGDATA")
        (run_a / "plan.json").write_text('{"a": 1}')
        (run_a / "events.jsonl").write_text("x" * 3000)
        (run_a / "notes.txt").write_text("hello")
        (self.vision / "vision_reports/run_b").mkdir()
        (self.vision / "vision_reports/run_b/deep").mkdir()
        (self.vision / "vision_reports/run_b/deep/photo.JPG").write_bytes(b"JPG")
        (self.vision / "calibration_runs/sess_1").mkdir(parents=True)
        (self.vision / "training_runs").mkdir()
        (self.vision / "training_runs/weights.bin").write_bytes(b"secret")
        (self.backend, self.popen_calls, self.alive, self.release, self._tool) = make_backend(self.repo)
        self.runner = self.backend.tool_runner

    def tool_popen(self, interactive=False, code=0):
        """换一个只给工具用的假 Popen：每个进程有自己的 release 和 pid。"""
        calls, procs = [], {}

        def popen(argv, **kwargs):
            stdin = io.StringIO() if kwargs.get("stdin") == subprocess.PIPE else None
            proc = ToolProc(510000 + len(calls), self.release, stdin=stdin, code=code)
            calls.append((list(argv), kwargs))
            procs[proc.pid] = (proc, self.release)
            self.alive.add(proc.pid)
            return proc

        self.runner._popen = popen
        return calls, procs

    def run_tool(self, tool_id, mode, params=None, **extra):
        body = {"tool": tool_id, "mode": mode, "params": params or {}, "confirm": True, **extra}
        self.release.clear()
        return self.runner.run(body)

    def wait_ended(self, timeout=3.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            st = self.runner._state()
            if st and st.get("ended"):
                return st
            time.sleep(0.01)
        self.fail("工具进程没有标成结束")


class RunTests(ToolBase):
    def test_run_spawns_the_documented_command_and_records_state(self):
        calls, _procs = self.tool_popen()
        result = self.run_tool("tam_pick_lift", "execute")
        argv, kwargs = calls[0]
        self.assertEqual(argv, [str(self.vision / ".venv-yolo/bin/python"), "vision_tools/run_tam_pick_lift.py",
                                "--execute", "--pregrasp-position", "128"])
        self.assertEqual(Path(kwargs["cwd"]), self.vision)
        self.assertEqual(kwargs["stdin"], subprocess.DEVNULL)
        self.assertTrue(kwargs["start_new_session"])
        self.assertEqual(kwargs["env"]["PYTHONUNBUFFERED"], "1")
        self.assertEqual(len(kwargs["pass_fds"]), 1)          # 运动锁交给子进程持有
        self.assertEqual(result["risks"], ["camera", "motion", "gripper"])
        self.assertFalse(result["interactive"])
        state = json.loads((self.repo / "mission2/.web_tool.json").read_text(encoding="utf-8"))
        self.assertEqual(state["pid"], result["pid"])
        self.assertEqual(state["title"], "TAM 电感 · 真机执行")
        log = Path(result["log_path"]).read_text(encoding="utf-8")
        self.assertIn("$ " + " ".join(argv), log)
        status = self.runner.status()
        self.assertTrue(status["running"])
        self.assertIsNone(status["outcome"])
        self.assertEqual(status["tool"]["tool"], "tam_pick_lift")
        self.assertTrue(self.runner.running())
        self.assertEqual(self.backend.tool_runner.health(), {"running": True, "tool": "tam_pick_lift",
                                                            "title": "TAM 电感 · 真机执行"})

    def test_motion_and_writes_need_confirmation_and_permission(self):
        calls, _procs = self.tool_popen()
        for tool_id, mode in (("tam_pick_lift", "execute"), ("left_gripper", "position"), ("place_z", "set"),
                              ("capacitors_placement", "from_current"), ("template_register", "run")):
            params = {"observation": "vision_reports/run_a"} if tool_id == "template_register" else {}
            with self.subTest(tool=tool_id), self.assertRaises(ValueError) as ctx:
                self.runner.run({"tool": tool_id, "mode": mode, "params": params})
            self.assertIn("confirm", str(ctx.exception))
        self.assertEqual(calls, [])
        self.run_tool("yolo_capture", "run")           # 只拍照不需要确认
        self.release.set()
        self.wait_ended()
        # 后端以 --no-motion 启动时，动臂和动夹爪一律拒绝
        started = len(calls)
        self.backend.allow_motion = False
        for tool_id, mode in (("tam_pick_lift", "execute"), ("left_gripper", "position")):
            with self.subTest(tool=tool_id), self.assertRaises(PermissionError):
                self.run_tool(tool_id, mode)
        self.assertEqual(len(calls), started)

    def test_robot_guards_only_for_tools_that_touch_the_robot(self):
        calls = []
        self.backend._check_colleague = lambda: calls.append("colleague")
        self.backend._check_single_writer = lambda: calls.append("bridge")
        self.tool_popen()
        self.run_tool("yolo_capture", "run")           # 只开相机：不做机器人方面的检查
        self.assertEqual(calls, [])
        self.release.set()
        self.wait_ended()
        self.run_tool("left_gripper", "read")          # 读机器人：同事训练检查 + 单写者检查
        self.assertEqual(calls, ["colleague", "bridge"])
        self.release.set()
        self.wait_ended()

        def teach_active():
            raise RuntimeError("Teach 会话仍活跃")

        self.backend._check_single_writer = teach_active
        with self.assertRaises(RuntimeError):
            self.run_tool("left_gripper", "read")      # 检查不通过就不起进程
        self.run_tool("camera_capture", "run")         # 只开相机的工具不受影响
        self.release.set()
        self.wait_ended()

    def test_refused_while_mission_or_another_tool_runs(self):
        self.tool_popen()
        (self.repo / "mission2/.web_run.json").write_text(json.dumps({"pid": MISSION_PID, "started": time.time()}))
        self.alive.add(MISSION_PID)
        with self.assertRaises(RuntimeError) as ctx:
            self.run_tool("yolo_capture", "run")
        self.assertIn("mission2 正在运行", str(ctx.exception))
        (self.repo / "mission2/.web_run.json").unlink()
        self.run_tool("yolo_capture", "run")
        with self.assertRaises(RuntimeError) as ctx:
            self.run_tool("lsusb", "run")
        self.assertIn("已有", str(ctx.exception))
        # 共用的运动锁被别人拿着（比如终端里手动启动的 mission2）也拒绝
        self.release.set()
        self.wait_ended()
        with (self.repo / "mission2/.mission2.lock").open("a") as other:
            fcntl.flock(other.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaises(RuntimeError) as ctx:
                self.run_tool("lsusb", "run")
        self.assertIn("运动锁", str(ctx.exception))

    def test_bad_requests_are_rejected_before_starting_anything(self):
        calls, _procs = self.tool_popen()
        for body in ({"tool": "nope", "mode": "run"}, {"tool": "lsusb", "mode": "execute"},
                     {"tool": "lsusb", "mode": "run", "params": "x"}, {"tool": "grasp_z", "mode": "run"}):
            with self.subTest(body=body), self.assertRaises(ValueError):
                self.runner.run({**body, "confirm": True})
        (self.vision / ".venv-yolo/bin/python").unlink()
        with self.assertRaises(FileNotFoundError):
            self.run_tool("tam_pick_lift", "perception")
        self.assertEqual(calls, [])

    def test_session_directories_follow_the_rules(self):
        calls, _procs = self.tool_popen()
        existing = {"output": "calibration_runs/sess_1"}
        with self.assertRaises(ValueError) as ctx:                    # 新建会话的目录必须不存在
            self.run_tool("handeye", "collect", existing)
        self.assertIn("已经存在", str(ctx.exception))
        with self.assertRaises(FileNotFoundError):                    # 继续会话的目录必须存在
            self.run_tool("handeye", "resume", {"output": "calibration_runs/nope"})
        with self.assertRaises(ValueError):                           # 只能放在 calibration_runs/ 下
            self.run_tool("point_tcp", "collect", {"output": "vision_reports/run_b"})
        with self.assertRaises(FileNotFoundError):                    # 参考图目录必须已经采过
            self.run_tool("template_register", "run", {"observation": "vision_reports/nope"})
        with self.assertRaises(FileNotFoundError):
            self.run_tool("yolo_saved", "run", {"capture_dir": "calibration_runs/nope"})
        self.assertEqual(calls, [])

    def test_interactive_tool_gets_stdin_and_input(self):
        calls, procs = self.tool_popen()
        result = self.run_tool("film_state_references", "run", {"state": "side", "count": 3})
        self.assertTrue(result["interactive"])
        self.assertEqual(calls[0][1]["stdin"], subprocess.PIPE)
        proc, _release = procs[result["pid"]]
        self.assertEqual(self.runner.send_input({"text": ""}), {"sent": ""})
        self.runner.send_input({"text": "START"})
        self.assertEqual(proc.stdin.getvalue(), "\nSTART\n")
        for bad in ("a\nb", "x" * 201, 5):
            with self.subTest(text=bad), self.assertRaises(ValueError):
                self.runner.send_input({"text": bad})
        self.release.set()
        self.wait_ended()
        with self.assertRaises(RuntimeError):
            self.runner.send_input({"text": ""})

    def test_input_is_refused_for_non_interactive_tools(self):
        self.tool_popen()
        self.run_tool("tam_pick_lift", "perception")
        with self.assertRaises(RuntimeError):
            self.runner.send_input({"text": ""})

    def test_stop_signals_the_process_group_and_reports_stopped(self):
        self.tool_popen()
        result = self.run_tool("tam_pick_lift", "execute")
        with self.assertRaises(ValueError):
            self.runner.stop({})
        sent = []

        def killpg(pid, sig):
            sent.append((pid, sig))
            self.alive.discard(pid)        # 假进程收到信号就退出

        with mock.patch.object(vt.os, "killpg", killpg):
            self.assertEqual(self.runner.stop({"confirm": True}), {"stopping": True, "pid": result["pid"]})
            deadline = time.time() + 3
            while not sent and time.time() < deadline:
                time.sleep(0.01)
        self.assertEqual(sent, [(result["pid"], signal.SIGINT)])
        deadline = time.time() + 3
        while self.runner.running() and time.time() < deadline:
            time.sleep(0.01)
        status = self.runner.status()
        self.assertFalse(status["running"])
        self.assertEqual(status["outcome"], "stopped")
        with self.assertRaises(RuntimeError):
            self.runner.stop({"confirm": True})

    def test_outcome_log_tail_and_result_directories(self):
        calls, _procs = self.tool_popen(code=3)
        result = self.run_tool("template_observe", "run",
                               {"component": "zlpfc_reactor", "state": "upright",
                                "output": "vision_reports/zlpfc_new_01"})
        log = Path(result["log_path"])
        with log.open("a", encoding="utf-8") as handle:
            handle.write(f"结果目录：{self.vision}/vision_reports/run_a\n批次目录：{self.vision}/vision_reports/run_b。\n"
                         f"结果目录：{self.vision}/vision_reports/not_there\n")
        (self.vision / "vision_reports/zlpfc_new_01").mkdir()
        dirs = self.runner.status()["result_dirs"]
        self.assertEqual([d["rel"] for d in dirs],
                         ["vision_reports/zlpfc_new_01", "vision_reports/run_a", "vision_reports/run_b"])
        tail = self.runner.status(0, 65536)["log"]
        self.assertIn("结果目录", tail["text"])
        self.assertGreater(tail["next"], 0)
        self.assertEqual(self.runner.status(tail["next"], 100)["log"]["text"], "")
        self.release.set()
        self.wait_ended()
        status = self.runner.status()
        self.assertEqual((status["running"], status["outcome"], status["tool"]["exit_code"]), (False, "failed", 3))
        # 日志没变长时不重新解析，结果目录仍在
        self.assertEqual(len(status["result_dirs"]), 3)

    def test_success_after_backend_restart_and_timeouts(self):
        self.tool_popen(code=0)
        result = self.run_tool("lsusb", "run")
        self.release.set()
        self.wait_ended()
        self.assertEqual(self.runner.status()["outcome"], "ok")
        # 后端重启过：状态文件里的进程已经不在了 → 标成结束，退出码未知
        st = self.runner._state()
        st.update(ended=None, pid=424243, exit_code=None)
        self.runner._save(st)
        self.alive.discard(424243)
        self.assertIsNone(self.runner.running())
        self.assertEqual(self.runner.status()["outcome"], "unknown")
        # 超过清单里的超时：按停止的节奏结束后标成 timeout
        proc = ToolProc(519999, threading.Event())
        proc.wait = lambda timeout=None: (_ for _ in ()).throw(subprocess.TimeoutExpired("x", timeout))
        self.runner._save({"pid": proc.pid, "started": time.time(), "log_path": result["log_path"]})
        escalated = []
        with mock.patch.object(self.runner, "_escalate", lambda pid, ps: escalated.append(pid)):
            self.runner._monitor(proc, {"pid": proc.pid, "pid_start": None}, 0.01)
        self.assertEqual(escalated, [proc.pid])
        status = self.runner.status()
        self.assertEqual((status["running"], status["outcome"]), (False, "timeout"))

    def test_log_names_are_unique_and_log_chunks_do_not_split_characters(self):
        calls, _procs = self.tool_popen()
        first = self.run_tool("lsusb", "run")
        self.release.set()
        self.wait_ended()
        second = self.run_tool("lsusb", "run")
        self.release.set()
        self.wait_ended()
        self.assertNotEqual(first["log_path"], second["log_path"])        # 同一秒里先后启动也各写各的
        self.assertRegex(Path(second["log_path"]).name, r"^tool_\d{8}_\d{6}_\d{6}\.log$")
        text = "结果目录：/home/gm/Project/vision/vision_reports/一二三\n" * 40
        Path(second["log_path"]).write_text(text, encoding="utf-8")
        raw = text.encode("utf-8")
        pieces, offset = [], 1                                              # offset=0 的含义是「只要尾部」，所以从 1 开始
        while True:
            chunk = self.runner.log(offset, 7)
            if chunk["next"] == offset:
                break
            pieces.append(chunk["text"])
            offset = chunk["next"]
        self.assertEqual("".join(pieces), raw[1:].decode("utf-8", errors="ignore"))   # 拼回来一个字不少
        self.assertEqual(self.runner.log(0, 100)["text"], raw[-100:].decode("utf-8", errors="ignore"))
        self.assertEqual(self.runner.log(-5, 3)["text"], "三\n")            # limit 太小时至少读一个汉字
        # 程序在日志里用 JSON 行报告输出目录（只采 RGB-D 的工具就是这样），目录在 camera_reports 下也算
        out = self.vision / "camera_reports/20261204T161018_832266Z_rgbd"
        out.mkdir(parents=True)
        with Path(second["log_path"]).open("a", encoding="utf-8") as handle:
            handle.write('{"status": "captured", "output": "' + str(out) + '", "physical_validation_pending": true}\n')
        self.assertEqual([d["rel"] for d in self.runner.status()["result_dirs"]], ["camera_reports/20261204T161018_832266Z_rgbd"])
        self.assertEqual(self.runner.images(str(out))["path"], str(out))

    def test_cleanup_failure_does_not_leave_the_tool_running(self):
        """进程退出后收尾（关输入）出错也必须标成结束；否则页面一直显示在跑，别的指令也起不来。"""
        class BadStdin:
            def close(self):
                raise RuntimeError("关输入时出错")

        _calls, procs = self.tool_popen(code=0)
        result = self.run_tool("tam_pick_lift", "perception")
        procs[result["pid"]][0].stdin = BadStdin()
        self.release.set()
        self.wait_ended()
        status = self.runner.status()
        self.assertEqual((status["running"], status["outcome"], status["tool"]["exit_code"]), (False, "ok", 0))


# ---------------------------------------------------------------- 结果文件

class FileTests(ToolBase):
    def test_only_result_and_config_folders_are_readable(self):
        resolve = self.runner._resolve
        self.assertEqual(resolve("vision_reports/run_a"), self.vision / "vision_reports/run_a")
        self.assertEqual(resolve(str(self.vision / "calibration_runs/sess_1")), self.vision / "calibration_runs/sess_1")
        for bad in (".venv-yolo/bin/python", "training_runs/weights.bin", "../repo/mission2/waypoints.json",
                    "/etc/passwd", "configs/../.venv-yolo/bin/python", "", None, "x\x00y"):
            with self.subTest(path=bad), self.assertRaises((PermissionError, ValueError)):
                resolve(bad)

    def test_listing_images_text_and_image_bytes(self):
        listing = self.runner.list_dir("vision_reports")
        self.assertEqual([e["name"] for e in listing["entries"]][:1], ["run_b"])     # 目录在前
        images = self.runner.images("vision_reports")
        self.assertEqual(sorted(i["rel"] for i in images["images"]),
                         ["vision_reports/run_a/img.png", "vision_reports/run_b/deep/photo.JPG"])
        self.assertEqual(self.runner.images("vision_reports", 1)["images"], images["images"][:1])
        self.assertEqual(self.runner.image("vision_reports/run_a/img.png"), (b"PNGDATA", "image/png"))
        self.assertEqual(self.runner.text("vision_reports/run_a/plan.json"), ('{"a": 1}', {"size": 8, "truncated": False}))
        text, info = self.runner.text("vision_reports/run_a/events.jsonl", 1024)
        self.assertTrue(info["truncated"])
        self.assertLessEqual(len(text), 1024)
        for bad in ("vision_reports/run_a/plan.json", "training_runs/weights.bin", "vision_reports/none.png"):
            with self.subTest(path=bad), self.assertRaises((FileNotFoundError, PermissionError)):
                self.runner.image(bad)
        with self.assertRaises(FileNotFoundError):
            self.runner.text("vision_reports/run_a/img.png")
        with self.assertRaises(FileNotFoundError):
            self.runner.list_dir("vision_reports/nope")

    def test_camera_reports_are_readable_and_capture_dirs_are_suggested(self):
        capture = self.vision / "camera_reports/20261204T161018_832266Z_rgbd"
        (capture / "frame_000").mkdir(parents=True)
        (capture / "capture_report.json").write_text("{}")
        (capture / "frame_000/rgb.png").write_bytes(b"PNGDATA")
        run = self.vision / "vision_reports/yolo_live_test_1"
        (run / "capture").mkdir(parents=True)
        (run / "capture/capture_report.json").write_text("{}")
        (self.vision / "vision_reports/run_a/observation/recognition/capture").mkdir(parents=True)
        (self.vision / "vision_reports/run_a/observation/recognition/capture/capture_report.json").write_text("{}")
        with self.assertRaises(PermissionError):
            self.runner._resolve("training_runs/weights.bin")            # 别的目录照样读不到
        self.assertEqual([img["rel"] for img in self.runner.images("camera_reports/20261204T161018_832266Z_rgbd")["images"]],
                         ["camera_reports/20261204T161018_832266Z_rgbd/frame_000/rgb.png"])
        self.assertEqual(self.runner.text(str(capture / "capture_report.json"))[0], "{}")
        suggested = [row["rel"] for row in self.runner.reports()["captures"]]
        self.assertIn("camera_reports/20261204T161018_832266Z_rgbd", suggested)
        self.assertIn("vision_reports/yolo_live_test_1/capture", suggested)
        self.assertIn("vision_reports/run_a/observation/recognition/capture", suggested)
        self.assertNotIn("vision_reports/run_b", suggested)              # 没有采集目录的不列

    def test_current_values_and_recent_reports(self):
        current = self.runner.current()
        self.assertEqual(current["motion"]["value"]["handeye_file"], "/x/result.json")
        self.assertEqual(current["observation_pose"]["value"], [1, 2, 3, 4, 5, 6])
        self.assertEqual(current["orange"]["value"]["fixed_place_z_base_mm_by_component"], {"a": -13})
        (self.vision / "configs/terminals_observation_pose.json").write_text("{broken")
        self.assertFalse(self.runner.current()["observation_pose"]["ok"])
        reports = self.runner.reports(5)
        self.assertEqual(sorted(item["rel"] for item in reports["items"]),
                         ["calibration_runs/sess_1", "vision_reports/run_a", "vision_reports/run_b"])


# ---------------------------------------------------------------- 和任务后端的互斥、HTTP

class BackendTests(ToolBase):
    def test_mission_cannot_start_while_a_tool_runs(self):
        self.tool_popen()
        self.run_tool("yolo_capture", "run")
        pre = self.backend.preflight()
        item = next(i for i in pre["items"] if i["key"] == "tool")
        self.assertFalse(item["ok"])
        self.assertIn("采图识别", item["detail"])
        with self.assertRaises(RuntimeError) as ctx:
            self.backend.start({"mission": "mission2", "confirm": True})
        self.assertIn("调试工具", str(ctx.exception))
        self.assertEqual(self.popen_calls, [])          # 任务进程一个都没起
        health = self.backend.health()
        self.assertTrue(health["tool_running"])
        self.assertEqual(health["tool"], "yolo_capture")
        self.release.set()
        self.wait_ended()
        self.assertTrue(all(i["ok"] for i in self.backend.preflight()["items"]))


class HttpTests(ToolBase):
    def setUp(self):
        super().setUp()
        Handler.backend = self.backend
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def call(self, method, path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data, method=method)
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                raw = response.read()
                return response.status, response.headers.get("Content-Type", ""), raw
        except urllib.error.HTTPError as error:
            return error.code, error.headers.get("Content-Type", ""), error.read()

    def test_tool_routes(self):
        status, ctype, raw = self.call("GET", "/api/tools/catalog")
        self.assertEqual((status, ctype.split(";")[0]), (200, "application/json"))
        catalog = json.loads(raw)
        self.assertEqual(len(catalog["families"]), len(vt.CATALOG))
        self.assertEqual(catalog["risks"]["motion"]["label"], "动臂")
        self.assertEqual(json.loads(self.call("GET", "/api/tools/current")[2])["vision_root"], str(self.vision))
        self.assertEqual(len(json.loads(self.call("GET", "/api/tools/reports?limit=2")[2])["items"]), 2)
        self.assertEqual(json.loads(self.call("GET", "/api/tools/images?path=vision_reports/run_a")[2])["images"][0]["name"],
                         "img.png")
        status, ctype, raw = self.call("GET", "/api/tools/image?path=vision_reports/run_a/img.png")
        self.assertEqual((status, ctype, raw), (200, "image/png", b"PNGDATA"))
        self.assertEqual(json.loads(self.call("GET", "/api/tools/text?path=vision_reports/run_a/plan.json")[2])["text"],
                         '{"a": 1}')
        # 越界路径 403；没有确认的动臂 400；没有东西可停 409
        self.assertEqual(self.call("GET", "/api/tools/image?path=training_runs/weights.bin")[0], 403)
        self.assertEqual(self.call("GET", "/api/tools/list?path=vision_reports")[0], 200)
        status, _ctype, raw = self.call("POST", "/api/tools/run", {"tool": "tam_pick_lift", "mode": "execute"})
        self.assertEqual(status, 400)
        self.assertIn("confirm", json.loads(raw)["error"])
        self.assertEqual(self.call("POST", "/api/tools/stop", {"confirm": True})[0], 409)
        self.assertEqual(self.call("POST", "/api/tools/input", {"text": ""})[0], 409)
        self.tool_popen()
        status, _ctype, raw = self.call("POST", "/api/tools/run",
                                        {"tool": "lsusb", "mode": "run", "confirm": True})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)["argv"], ["lsusb", "-t"])
        status, _ctype, raw = self.call("GET", "/api/tools/status")
        body = json.loads(raw)
        self.assertTrue(body["running"])
        self.assertEqual(body["tool"]["argv"], ["lsusb", "-t"])
        self.assertEqual(self.call("POST", "/api/tools/stop", {"confirm": True})[0], 200)
        self.release.set()
        self.wait_ended()
        self.assertEqual(json.loads(self.call("GET", "/api/tools/status")[2])["outcome"], "stopped")


if __name__ == "__main__":
    unittest.main(verbosity=1)
