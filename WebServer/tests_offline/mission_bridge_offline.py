"""mission_bridge.py 的离线测试：假 Popen、假 Z 高度工具、临时仓库目录；不连控制器、不碰视觉工程。

    python WebServer/tests_offline/mission_bridge_offline.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import signal
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
from http.server import ThreadingHTTPServer
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
for sub in ("WebServer", "."):
    if str(ROOT / sub) not in sys.path:
        sys.path.insert(0, str(ROOT / sub))
# 本机若设了 HTTP 代理，回环地址的请求也会被它转一手（后端不通时回的是代理的 HTML 而不是连接拒绝）
os.environ["no_proxy"] = ",".join(filter(None, [os.environ.get("no_proxy"), "127.0.0.1,localhost"]))

import mission_bridge
from mission_bridge import Handler, MissionBackend
from mission2.orchestrator import OBJECTS, PATH_ARMS

POINT = [10, -20, 30, -40, 50, 60, 70]
MISSION_PID = 424242


class FakeProc:
    def __init__(self, pid, release):
        self.pid = pid
        self._release = release

    def wait(self, timeout=None):
        self._release.wait()
        return 0


class FakeResult:
    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode, self.stdout, self.stderr = returncode, stdout, stderr


class FakeTool:
    """记录调用；按 grasp_z_tool.py 的约定回放 read-all / set 的输出。"""

    READ_ALL = {"items": [{"component": "tam_inductor", "state": "side", "display": "TAM",
                           "fixed_grasp_z_base_mm": 17.6, "z_with_current_workspace_margin_mm": [5.0, 60.0]}],
                "errors": []}

    def __init__(self):
        self.calls = []

    def __call__(self, argv, **kwargs):
        self.calls.append((list(argv), kwargs))
        if len(argv) > 1 and argv[1].endswith("grasp_z_tool.py"):
            if argv[2] == "read-all":
                return FakeResult(0, json.dumps(self.READ_ALL, ensure_ascii=False))
            if argv[2] == "set":
                z = float(argv[argv.index("--z") + 1])
                component, state = argv[argv.index("--component") + 1], argv[argv.index("--state") + 1]
                if not 5.0 <= z <= 60.0:
                    return FakeResult(1, "", f"Z={z} 不满足当前范围及至少3毫米余量；允许 8.0~57.0 毫米。未修改配置。")
                return FakeResult(0, json.dumps({"component": component, "template_state": state, "old_z_mm": 17.6,
                                                 "new_z_mm": z, "changed": True, "files": ["configs/x.json"],
                                                 "motion_commands_sent": 0}))
            raise AssertionError(f"意外的工具调用 {argv}")
        if "--dry-run" in argv:
            return FakeResult(0, "[DRY-RUN] 配置结构完整。没有创建控制器连接。")
        raise AssertionError(f"意外的子进程调用 {argv}")


def make_repo(base: Path, *, calibrated: bool) -> Path:
    """临时仓库。只沿用 waypoints.json 的骨架（motion/hands/controller 等字段），点位和 calibrated 一律在这里显式写：
    gm-OMEN 上 ROOT/mission2/waypoints.json 是线上真实文件（有点位、可能已标定），不能让测试依赖它。"""
    repo = base / "repo"
    (repo / "mission2").mkdir(parents=True)
    shutil.copy(ROOT / "mission2/waypoints.json", repo / "mission2/waypoints.json")
    cfg = json.loads((repo / "mission2/waypoints.json").read_text(encoding="utf-8"))
    cfg["vision_root"] = str(base / "vision")
    (base / "vision/.venv-yolo/bin").mkdir(parents=True)
    (base / "vision/configs").mkdir()
    for name, _ in OBJECTS:
        for path_name in PATH_ARMS:
            cfg["objects"][name][path_name] = [list(POINT)] if calibrated else []
    cfg["calibrated"] = bool(calibrated)
    cfg.setdefault("hands", {})["ignore_right_hand"] = False      # 12-01 晚加的调试开关：线上文件里可能是开着的
    cfg.setdefault("motion", {}).pop("move_mode", None)
    cfg["motion"].pop("speed_pct", None)
    (repo / "mission2/waypoints.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    return repo


def make_backend(repo: Path, *, allow_motion: bool = True):
    alive, popen_calls = set(), []
    release = threading.Event()
    tool = FakeTool()

    def popen(argv, **kwargs):
        popen_calls.append((list(argv), kwargs))
        alive.add(MISSION_PID)
        return FakeProc(MISSION_PID, release)

    backend = MissionBackend(repo_root=repo, allow_motion=allow_motion, popen=popen, run=tool,
                             alive=lambda pid, pid_start=None: pid in alive)
    # 三项外部检查都换成可控的假实现；预检逻辑本身仍走真实代码。
    backend._check_single_writer = lambda: None
    backend._check_colleague = lambda: None
    backend._validate_vision_files = lambda cfg: None
    return backend, popen_calls, alive, release, tool


def start_body(**extra):
    return {"mission": "mission2", "confirm": True, **extra}


class Base(unittest.TestCase):
    calibrated = True

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)
        self.repo = make_repo(self.base, calibrated=self.calibrated)
        (self.backend, self.popen_calls, self.alive, self.release, self.tool) = make_backend(
            self.repo, allow_motion=getattr(self, "allow_motion", True))
        self.addCleanup(self.release.set)
        self.addCleanup(self._tmp.cleanup)

    def read_config(self):
        return json.loads((self.repo / "mission2/waypoints.json").read_text(encoding="utf-8"))

    def start(self, **extra):
        return self.backend.start(start_body(**extra))


class StartTests(Base):
    def test_rejects_without_confirm(self):
        with self.assertRaises(ValueError):
            self.backend.start({"mission": "mission2"})
        self.assertEqual(self.popen_calls, [])

    def test_rejects_mission1_and_mission3(self):
        for mission in ("mission1", "mission3", "other"):
            with self.assertRaises(ValueError, msg=mission):
                self.backend.start({"mission": mission, "confirm": True})
        self.assertEqual(self.popen_calls, [])

    def test_rejects_countdown_out_of_range(self):
        for value in (-1, 31, "5", True):
            with self.assertRaises(ValueError, msg=repr(value)):
                self.start(countdown_s=value)

    def test_launches_execute_detached_and_tracks_state(self):
        result = self.start(countdown_s=3)
        argv, kwargs = self.popen_calls[0]
        self.assertIn("--execute", argv)
        self.assertNotIn("--dry-run", argv)
        self.assertEqual(argv[argv.index("--countdown-s") + 1], "3")
        self.assertEqual(argv[0], str(self.base / "vision/.venv-yolo/bin/python"))
        self.assertEqual(argv[1], str(self.repo / "mission2/run_mission2.py"))
        self.assertEqual(kwargs["cwd"], str(self.base / "vision"))
        self.assertTrue(kwargs["start_new_session"])
        self.assertEqual(kwargs["stdin"], -3)  # subprocess.DEVNULL：不继承终端
        self.assertEqual(kwargs["env"]["PYTHONUNBUFFERED"], "1")
        self.assertEqual(result["pid"], MISSION_PID)
        state = json.loads((self.repo / "mission2/.web_run.json").read_text(encoding="utf-8"))
        self.assertEqual(state["pid"], MISSION_PID)
        self.assertTrue(Path(result["log_path"]).exists())
        self.assertEqual(self.backend.status()["state"], "running")
        self.assertTrue((self.repo / "mission2/logs").exists())

    def test_second_start_is_rejected_while_running(self):
        self.start()
        with self.assertRaises(RuntimeError) as ctx:
            self.start()
        self.assertIn("已在运行", str(ctx.exception))
        self.assertEqual(len(self.popen_calls), 1)

    def test_preflight_item_is_exposed(self):
        pre = self.backend.preflight()
        self.assertTrue(pre["ok"], pre)
        keys = [item["key"] for item in pre["items"]]
        self.assertEqual(keys, ["bridge", "colleague", "files", "config", "running", "tool"])
        self.assertIn("--execute", " ".join(pre["cmd"]))


class RejectTests(Base):
    calibrated = False

    def test_rejects_when_not_calibrated(self):
        with self.assertRaises(RuntimeError) as ctx:
            self.start()
        self.assertIn("点位", str(ctx.exception))
        self.assertEqual(self.popen_calls, [])

    def test_rejects_when_colleague_training(self):
        def colleague():
            raise RuntimeError("检测到同事的 lerobot RL 进程，拒绝启动：x")

        self.backend._check_colleague = colleague
        with self.assertRaises(RuntimeError) as ctx:
            self.start()
        self.assertIn("同事", str(ctx.exception))

    def test_rejects_when_bridge_is_motion_writer(self):
        def writer():
            raise RuntimeError("8010 robot_bridge 不是 --no-motion 只读模式，拒绝第二个运动写入进程")

        self.backend._check_single_writer = writer
        with self.assertRaises(RuntimeError) as ctx:
            self.start()
        self.assertIn("8010", str(ctx.exception))

    def test_rejects_when_vision_files_missing(self):
        def missing(cfg):
            raise FileNotFoundError("run_tam_pick_lift.py")

        self.backend._validate_vision_files = missing
        with self.assertRaises(RuntimeError) as ctx:
            self.start()
        self.assertIn("视觉", str(ctx.exception))

    def test_rejects_when_backend_is_read_only(self):
        self.backend.allow_motion = False
        with self.assertRaises(RuntimeError) as ctx:
            self.start()
        self.assertIn("--no-motion", str(ctx.exception))


class DryRunTests(Base):
    calibrated = False

    def test_dry_run_needs_neither_confirm_nor_calibration(self):
        result = self.backend.dry_run()
        self.assertEqual(result["returncode"], 0)
        self.assertIn("[DRY-RUN]", result["output"])
        argv, kwargs = self.tool.calls[0]
        self.assertIn("--dry-run", argv)
        self.assertNotIn("--execute", argv)

    def test_dry_run_blocked_while_running(self):
        self.backend.running = lambda: {"pid": 1}
        with self.assertRaises(RuntimeError):
            self.backend.dry_run()


class StopTests(Base):
    def setUp(self):
        super().setUp()
        self.start()
        self.backend.STOP_SIGINT_WAIT_S = 0.01
        self.backend.STOP_SIGTERM_WAIT_S = 0.01
        self.backend.STOP_SIGKILL_WAIT_S = 0.01

    def test_requires_confirm_and_a_run(self):
        with self.assertRaises(ValueError):
            self.backend.stop({})
        self.backend.state_path.write_text("{}", encoding="utf-8")
        self.backend.state_path.unlink()
        with self.assertRaises(RuntimeError):
            self.backend.stop({"confirm": True})

    def test_sigint_first_and_stops_when_process_exits(self):
        sent = []

        def kill(pid, sig):
            sent.append(sig)
            self.alive.discard(pid)  # 视觉脚本自己 stop_session 后退出

        with mock.patch.object(mission_bridge.os, "kill", kill):
            result = self.backend.stop({"confirm": True})
        self.assertEqual(result["signals"], ["SIGINT"])
        self.assertTrue(result["stopped"])
        state = json.loads(self.backend.state_path.read_text(encoding="utf-8"))
        self.assertTrue(state["stop_requested"])
        self.assertTrue(state["ended"])
        self.assertIsNone(self.backend.running())

    def test_escalates_to_sigterm_then_sigkill(self):
        with mock.patch.object(mission_bridge.os, "kill") as kill:
            result = self.backend.stop({"confirm": True})
        self.assertEqual([c.args[1] for c in kill.call_args_list],
                         [signal.SIGINT, signal.SIGTERM, signal.SIGKILL])
        self.assertEqual(result["signals"], ["SIGINT", "SIGTERM", "SIGKILL"])

    def test_terminates_recorded_vision_child_group(self):
        child = 5151
        self.alive.add(child)
        (self.backend.vision_state_path).parent.mkdir(parents=True, exist_ok=True)
        self.backend.vision_state_path.write_text(json.dumps({"name": "tam", "pid": child, "pgid": child}), encoding="utf-8")
        sent = []

        def killpg(pgid, sig):
            sent.append(sig)
            self.alive.discard(child)

        with mock.patch.object(mission_bridge.os, "kill") as kill, \
                mock.patch.object(mission_bridge.os, "killpg", killpg):
            result = self.backend.stop({"confirm": True})
        self.assertEqual(sent, [signal.SIGTERM])
        self.assertEqual(result["vision_child"]["name"], "tam")
        self.assertTrue(result["vision_child"]["was_alive"])


class WaypointTests(Base):
    def test_rejects_malformed_point_and_leaves_file_alone(self):
        before = self.backend.config_path.read_bytes()
        for bad in ([[1, 2]], [[1] * 6], [[1] * 7 + [1]], [[1] * 6 + ["x"]], "abc", [[1] * 6 + [True]]):
            with self.assertRaises(ValueError, msg=repr(bad)):
                self.backend.waypoints_save({"objects": {"tam": {"left_handoff_path": [bad]}}})
        self.assertEqual(self.backend.config_path.read_bytes(), before)

    def test_any_change_resets_calibrated_and_keeps_backup(self):
        moved = [list(POINT) for _ in range(2)]
        moved[1][0] = POINT[0] + 1
        summary = self.backend.waypoints_save({"objects": {"tam": {"left_handoff_path": moved}}})
        self.assertFalse(summary["calibrated"])
        self.assertEqual(len(self.read_config()["objects"]["tam"]["left_handoff_path"]), 2)
        self.assertTrue(list((self.repo / "mission2/backups").glob("waypoints_*.json")))

    def test_saving_tam_path_autofills_empty_zlpfc_but_never_overwrites(self):
        self.backend.waypoints_save({"objects": {"zlpfc": {p: [] for p in PATH_ARMS}}})   # 清空 ZLPFC
        # 先给 ZLPFC 的一条路径一个自己的点
        own = [[1, 2, 3, 4, 5, 6, 7]]
        self.backend.waypoints_save({"objects": {"zlpfc": {"right_green_path": own}}})
        summary = self.backend.waypoints_save({"objects": {"tam": {"left_handoff_path": [list(POINT), list(POINT)],
                                                                  "right_green_path": [list(POINT)]}}})
        cfg = self.read_config()["objects"]
        self.assertEqual(cfg["zlpfc"]["left_handoff_path"], cfg["tam"]["left_handoff_path"])   # 空的自动填
        self.assertEqual(cfg["zlpfc"]["right_green_path"], own)                               # 有自己的点就不动
        self.assertEqual(summary["auto_filled"], ["zlpfc.left_handoff_path"])
        self.assertFalse(summary["calibrated"])

    def test_saving_identical_points_keeps_calibration(self):
        summary = self.backend.waypoints_save({"objects": {"zlpfc": {"right_green_path": [list(POINT)]}}})
        self.assertTrue(summary["calibrated"])
        self.assertTrue(summary["can_execute"])

    def test_empty_path_is_saved_and_blocks_execute(self):
        summary = self.backend.waypoints_save({"objects": {"zlpfc": {"right_green_path": []}}})
        self.assertFalse(summary["calibrated"])
        self.assertFalse(summary["can_execute"])
        self.assertEqual(len(summary["missing"]), 1)
        self.assertIn("zlpfc.right_green_path", summary["missing"][0])

    def test_calibrate_true_needs_complete_paths(self):
        self.backend.waypoints_save({"objects": {"tam": {"left_handoff_path": []}}})
        with self.assertRaises(ValueError):
            self.backend.waypoints_calibrate({"calibrated": True, "confirm": True})
        self.assertFalse(self.read_config()["calibrated"])
        with self.assertRaises(ValueError):
            self.backend.waypoints_calibrate({"calibrated": True})
        self.backend.waypoints_save({"objects": {"tam": {"left_handoff_path": [list(POINT)]}}})
        summary = self.backend.waypoints_calibrate({"calibrated": True, "confirm": True})
        self.assertTrue(summary["calibrated"])
        self.assertTrue(summary["can_execute"])

    def test_config_is_locked_while_running(self):
        self.start()
        for action in (lambda: self.backend.waypoints_save({"objects": {}}),
                       lambda: self.backend.waypoints_calibrate({"calibrated": False, "confirm": True}),
                       lambda: self.backend.grasp_z_set({"component": "tam_inductor", "state": "side",
                                                         "z": 20, "confirm": True})):
            with self.assertRaises(RuntimeError):
                action()

    def test_expected_stages_follow_the_config(self):
        names = self.backend.expected_stages()
        self.assertEqual(names[:4], ["start.open_right_hand", "start.move.left_start_path[0]",
                                     "terminals_to_blue", "capacitors_to_orange"])
        # 每个物体：3 个检查/视觉阶段 + 5 个移动 + 3 个默认动作
        self.assertEqual(len(names), 2 + 2 + 2 * (3 + 5 + 3))   # 张开右手 + 起始位 1 步 + 2 段视觉 + 两个物体
        self.assertIn("tam.move.left_handoff_path[0]", names)
        self.assertIn("zlpfc.act.right_green_path[0].0", names)
        self.assertEqual(names, mission_bridge.expected_stages(self.read_config()))   # 和编排器同一份步骤表


class SetAndStepTests(Base):
    """点位方案（sets/）、带动作的点位、运动设置；都只动临时目录。"""

    def test_summary_is_normalized_and_carries_expected(self):
        summary = self.backend.waypoints()
        step = summary["config"]["objects"]["tam"]["right_receive_path"][0]
        self.assertEqual(step, {"joints": POINT, "after": ["left_gripper_open"], "speed_pct": None})   # 12-03 的交接顺序
        self.assertEqual(summary["set"], "default")
        self.assertEqual((summary["config"]["motion"]["move_mode"], summary["config"]["motion"]["speed_pct"]),
                         ("moveToPoint", 50))
        self.assertEqual(len(summary["expected"]), 26)   # 张开右手 + 2 段视觉 + 1 步起始位 + 2×(3+5+3)
        self.assertIsInstance(self.read_config()["objects"]["tam"]["right_receive_path"][0], list)   # 文件没被改写

    def test_saving_object_steps_with_actions(self):
        step = {"joints": POINT, "after": ["left_gripper_close", "right_hand_open"], "speed_pct": 80}
        summary = self.backend.waypoints_save({"objects": {"tam": {"left_handoff_path": [step]}}})
        self.assertFalse(summary["calibrated"])
        self.assertEqual(self.read_config()["objects"]["tam"]["left_handoff_path"], [step])
        self.assertIn("tam.act.left_handoff_path[0].0", summary["expected"])
        self.assertIn("tam.act.left_handoff_path[0].1", summary["expected"])

    def test_saving_the_normalized_form_back_keeps_calibration(self):
        # 页面拿到的是补了默认动作的对象写法；原样存回去不算改动，不该让标定失效
        step = self.backend.waypoints()["config"]["objects"]["tam"]["right_receive_path"][0]
        out = self.backend.waypoints_save({"objects": {"tam": {"right_receive_path": [step]}}})
        self.assertTrue(out["calibrated"])

    def test_changing_actions_resets_calibration(self):
        out = self.backend.waypoints_save({"objects": {"tam": {"right_receive_path": [{"joints": POINT, "after": []}]}}})
        self.assertFalse(out["calibrated"])
        self.assertNotIn("tam.act.right_receive_path[0].0", out["expected"])

    def test_autofill_copies_actions_too(self):
        self.backend.waypoints_save({"objects": {"zlpfc": {p: [] for p in PATH_ARMS}}})
        step = {"joints": POINT, "after": ["right_hand_close"]}
        self.backend.waypoints_save({"objects": {"tam": {"left_handoff_path": [step]}}})
        self.assertEqual(self.read_config()["objects"]["zlpfc"]["left_handoff_path"], [step])

    def test_bad_steps_and_motion_are_rejected_without_writing(self):
        before = self.backend.config_path.read_bytes()
        for bad in ({"joints": POINT[:6]}, {"joints": POINT, "after": ["explode"]},
                    {"joints": POINT, "after": ["right_hand_open"] * 4}, {"joints": POINT, "speed_pct": 5},
                    {"joints": POINT, "colour": 1}, [[1] * 6], [[1] * 6 + [True]]):
            with self.assertRaises(ValueError, msg=repr(bad)):
                self.backend.waypoints_save({"objects": {"tam": {"left_handoff_path": [bad]}}})
        for bad in ({"speed_pct": 0}, {"move_mode": "warp"}, {"arrival_tolerance_deg": 1}, {"speed_pct": True}):
            with self.assertRaises(ValueError, msg=repr(bad)):
                self.backend.waypoints_save({"motion": bad})
        with self.assertRaises(ValueError):
            self.backend.waypoints_save({})
        self.assertEqual(self.backend.config_path.read_bytes(), before)

    def test_motion_settings_are_saved_and_reset_calibration(self):
        out = self.backend.waypoints_save({"motion": {"move_mode": "nfs_j", "speed_pct": 20}})
        motion = self.read_config()["motion"]
        self.assertEqual((motion["move_mode"], motion["speed_pct"]), ("nfs_j", 20))
        self.assertEqual(motion["arrival_tolerance_deg"], 0.2)   # 其它运动参数不动
        self.assertFalse(out["calibrated"])
        self.backend.waypoints_calibrate({"calibrated": True, "confirm": True})
        out = self.backend.waypoints_save({"motion": {"move_mode": "moveToPoint", "speed_pct": 50}})
        self.assertFalse(out["calibrated"])                       # 改回默认值也是一次改动
        self.backend.waypoints_calibrate({"calibrated": True, "confirm": True})
        out = self.backend.waypoints_save({"motion": {"speed_pct": 50}})
        self.assertTrue(out["calibrated"])                        # 再存一次相同的值不算改动

    def test_start_path_is_saved_validated_and_autofilled(self):
        self.backend.waypoints_save({"objects": {"tam": {"left_start_path": []}, "zlpfc": {"left_start_path": []}}})
        self.assertIn("objects.tam.left_start_path 至少需要一个 MOVEJ 点位", self.backend.waypoints()["missing"])   # 和别的路径一样必须有
        self.assertIn("objects.zlpfc.left_start_path 至少需要一个 MOVEJ 点位", self.backend.waypoints()["missing"])
        joints = [-32.449, 23.319, -49.814, 78.069, 104.295, 77.105, -24.733]    # 12-02 用户现场摆的起始位
        out = self.backend.waypoints_save({"objects": {"tam": {"left_start_path": [joints]}}})
        self.assertEqual(out["auto_filled"], ["zlpfc.left_start_path"])          # ZLPFC 的同名路径自动填上
        self.assertIn("start.move.left_start_path[0]", out["expected"])
        self.assertNotIn("zlpfc.move.left_start_path[0]", out["expected"])        # 起始位只跑 TAM 这一份
        self.assertEqual(self.read_config()["objects"]["tam"]["left_start_path"], [joints])

    def test_ignore_right_hand_switch(self):
        # 默认关；页面和 dry-run 都能看到规范化后的值
        self.assertIs(self.backend.waypoints()["config"]["hands"]["ignore_right_hand"], False)
        out = self.backend.waypoints_save({"hands": {"ignore_right_hand": True}})
        self.assertTrue(out["config"]["hands"]["ignore_right_hand"])
        self.assertFalse(out["calibrated"])                       # 开关是配置改动，要重新标定
        self.assertTrue(self.read_config()["hands"]["ignore_right_hand"])
        self.assertEqual(self.read_config()["hands"]["timeout_s"], 12.0)   # 其它手部参数不动
        self.backend.waypoints_calibrate({"calibrated": True, "confirm": True})
        out = self.backend.waypoints_save({"motion": {"move_mode": "moveToPoint", "speed_pct": 50},
                                           "hands": {"ignore_right_hand": True}})
        self.assertTrue(out["calibrated"])                        # 页面把 motion 和 hands 一起发，值没变就不算改动
        # 只接受这一个键，而且必须是布尔值；其它一律拒绝且不写文件
        before = self.backend.config_path.read_bytes()
        for bad in ({"timeout_s": 99}, {"ignore_right_hand": "yes"}, {"ignore_right_hand": 1}, {"right_close_force_percent": 50}):
            with self.assertRaises(ValueError, msg=repr(bad)):
                self.backend.waypoints_save({"hands": bad})
        self.assertEqual(self.backend.config_path.read_bytes(), before)

    def test_create_list_delete_a_set(self):
        created = self.backend.waypoint_set_action({"action": "create", "name": "bench_b", "source": "default"})
        self.assertFalse(created["calibrated"])                   # 新方案一律回到未标定
        self.assertEqual(created["set"], "bench_b")
        path = self.repo / "mission2/sets/bench_b.json"
        self.assertTrue(path.exists())
        self.assertEqual([i["name"] for i in self.backend.waypoint_sets()["items"]], ["default", "bench_b"])
        self.assertTrue(self.backend.waypoint_sets()["items"][0]["calibrated"])
        # 新方案独立：改它不影响默认方案
        self.backend.waypoints_save({"set": "bench_b",
                                     "objects": {"tam": {"left_handoff_path": [{"joints": POINT, "after": ["right_hand_open"]}]}}})
        self.assertIsInstance(self.read_config()["objects"]["tam"]["left_handoff_path"][0], list)
        with self.assertRaises(ValueError):
            self.backend.waypoint_set_action({"action": "delete", "name": "default", "confirm": True})
        with self.assertRaises(ValueError):
            self.backend.waypoint_set_action({"action": "create", "name": "bench_b"})
        with self.assertRaises(ValueError):
            self.backend.waypoint_set_action({"action": "create", "name": "../evil"})
        with self.assertRaises(ValueError):
            self.backend.waypoint_set_action({"action": "delete", "name": "bench_b"})   # 要 confirm
        with self.assertRaises(ValueError):
            self.backend.waypoint_set_action({"action": "rename", "name": "bench_b"})
        removed = self.backend.waypoint_set_action({"action": "delete", "name": "bench_b", "confirm": True})
        self.assertFalse(path.exists())
        self.assertTrue(Path(removed["moved_to"]).exists())       # 挪到 backups 下，能找回
        self.assertEqual([i["name"] for i in removed["items"]], ["default"])

    def test_sets_are_locked_while_running(self):
        self.start()
        for action in (lambda: self.backend.waypoint_set_action({"action": "create", "name": "alt"}),
                       lambda: self.backend.waypoint_set_action({"action": "delete", "name": "alt", "confirm": True})):
            with self.assertRaises(RuntimeError):
                action()

    def test_set_specific_reads_writes_and_calibration(self):
        self.backend.waypoint_set_action({"action": "create", "name": "alt"})
        self.backend.waypoints_save({"set": "alt", "objects": {"zlpfc": {"right_green_path": []}}})
        alt = self.backend.waypoints("alt")
        self.assertEqual((alt["set"], alt["calibrated"], len(alt["missing"])), ("alt", False, 1))
        self.assertTrue(self.backend.waypoints("default")["calibrated"])      # 默认方案不受影响
        self.backend.waypoints_save({"set": "alt", "objects": {"zlpfc": {"right_green_path": [list(POINT)]}}})
        out = self.backend.waypoints_calibrate({"set": "alt", "calibrated": True, "confirm": True})
        self.assertTrue(out["calibrated"])
        self.assertTrue(list((self.repo / "mission2/backups").glob("set_alt_*.json")))
        with self.assertRaises(ValueError):
            self.backend.waypoints("nowhere")       # 不存在的方案 → 400

    def test_start_and_dry_run_pass_the_set_config(self):
        self.backend.waypoint_set_action({"action": "create", "name": "alt"})
        self.backend.waypoints_calibrate({"set": "alt", "calibrated": True, "confirm": True})
        dry = self.backend.dry_run({"set": "alt"})
        self.assertEqual((dry["returncode"], dry["set"]), (0, "alt"))
        argv = self.tool.calls[-1][0]
        self.assertEqual(argv[argv.index("--config") + 1], str(self.repo / "mission2/sets/alt.json"))
        self.start(set="alt")
        argv, _ = self.popen_calls[0]
        self.assertEqual(argv[argv.index("--config") + 1], str(self.repo / "mission2/sets/alt.json"))
        state = json.loads((self.repo / "mission2/.web_run.json").read_text(encoding="utf-8"))
        self.assertEqual(state["set"], "alt")
        self.assertEqual(self.backend.status()["set"], "alt")
        pre = self.backend.preflight("alt")
        self.assertEqual(pre["set"], "alt")
        self.assertIn("--config", pre["cmd"])

    def test_uncalibrated_set_is_rejected_at_start(self):
        self.backend.waypoint_set_action({"action": "create", "name": "alt"})   # 新方案未标定
        with self.assertRaises(RuntimeError):
            self.start(set="alt")
        self.assertEqual(self.popen_calls, [])


class GraspZTests(Base):
    def test_write_goes_only_through_the_existing_tool(self):
        registry = self.base / "vision/configs/components_grasp_registry.json"
        registry.write_text('{"components": [{"id": 1, "name": "tam_inductor", "templates": {}}]}', encoding="utf-8")
        result = self.backend.grasp_z_set({"component": "tam_inductor", "state": "side", "z": 20.5, "confirm": True})
        sets = [argv for argv, _ in self.tool.calls if "set" in argv]
        self.assertEqual(len(sets), 1)
        self.assertTrue(sets[0][1].endswith("mission2/grasp_z_tool.py"))
        self.assertEqual(sets[0][2:], ["set", "--component", "tam_inductor", "--state", "side", "--z", "20.5"])
        kwargs = self.tool.calls[-1][1]
        self.assertEqual(kwargs["cwd"], str(self.base / "vision"))
        # 工具要 import 视觉工程里的模块：vision_tools 必须在 PYTHONPATH 里
        self.assertEqual(kwargs["env"]["PYTHONPATH"].split(os.pathsep)[:2],
                         [str(self.repo), str(self.base / "vision/vision_tools")])
        self.assertEqual(result["result"]["new_z_mm"], 20.5)
        self.assertEqual(result["result"]["motion_commands_sent"], 0)
        self.assertEqual(result["table"]["items"][0]["fixed_grasp_z_base_mm"], 17.6)
        self.assertEqual(registry.read_text(encoding="utf-8"), '{"components": [{"id": 1, "name": "tam_inductor", "templates": {}}]}')
        self.assertIn(str(registry), result["backed_up"])
        self.assertTrue(list((self.repo / "mission2/backups").glob("grasp_z_*/configs/components_grasp_registry.json")))

    def test_rejects_unknown_item_and_requires_confirm(self):
        with self.assertRaises(ValueError):
            self.backend.grasp_z_set({"component": "nope", "state": "side", "z": 20, "confirm": True})
        with self.assertRaises(ValueError):
            self.backend.grasp_z_set({"component": "tam_inductor", "state": "side", "z": 20})
        with self.assertRaises(ValueError):
            self.backend.grasp_z_set({"component": "tam_inductor", "state": "side", "z": "20", "confirm": True})
        self.assertFalse([argv for argv, _ in self.tool.calls if "set" in argv])

    def test_tool_range_error_is_surfaced_verbatim(self):
        with self.assertRaises(ValueError) as ctx:
            self.backend.grasp_z_set({"component": "tam_inductor", "state": "side", "z": 150, "confirm": True})
        self.assertIn("不满足当前范围", str(ctx.exception))
        self.assertIn("未修改配置", str(ctx.exception))

    def test_reads_are_cached(self):
        self.backend.grasp_z()
        self.backend.grasp_z()
        self.assertEqual(len([a for a, _ in self.tool.calls if "read-all" in a]), 1)
        self.backend.grasp_z_set({"component": "tam_inductor", "state": "side", "z": 20, "confirm": True})
        self.backend.grasp_z()
        # set 先作废缓存、自己重读一次并重新缓存，所以紧随其后的读不再触发工具
        self.assertEqual(len([a for a, _ in self.tool.calls if "read-all" in a]), 2)


class StatusTests(Base):
    def write_state(self, **extra):
        state = {"pid": 1, "pid_start": None, "started": time.time() - 100, "log_path": str(self.base / "web.log"),
                 "stamp": time.strftime("%Y%m%d_%H%M%S"), **extra}
        self.backend.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.backend.state_path.write_text(json.dumps(state), encoding="utf-8")

    def write_events(self, rows):
        self.backend.log_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        (self.backend.log_dir / f"mission2_{stamp}_vision.log").write_text("", encoding="utf-8")
        (self.backend.log_dir / f"mission2_{stamp}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    def test_idle(self):
        status = self.backend.status()
        self.assertEqual((status["running"], status["state"], status["progress"]), (False, "idle", {"done": 0, "skipped": 0, "total": 26}))

    def test_stage_progress_from_events(self):
        self.write_state(ended=time.time(), exit_code=1)
        self.write_events([
            {"ts": 1, "event": "stage_start", "stage": "terminals_to_blue"},
            {"ts": 2, "event": "stage_ok", "stage": "terminals_to_blue"},
            {"ts": 3, "event": "stage_start", "stage": "capacitors_to_orange"},
            {"ts": 4, "event": "stage_error", "stage": "capacitors_to_orange", "error": "VisionStepError: 超时"},
            {"ts": 5, "event": "mission_abort", "error": "VisionStepError: 超时"},
        ])
        status = self.backend.status()
        self.assertFalse(status["running"])
        self.assertEqual(status["outcome"], "failed")
        self.assertEqual(status["progress"], {"done": 1, "skipped": 0, "total": 26})
        self.assertEqual(status["last_error"], "VisionStepError: 超时")
        self.assertEqual(status["stages"][1]["status"], "error")

    def test_skipped_stages_are_reported_with_reason(self):
        # skip_missing：物体没检出的阶段记成 skipped（不算完成），页面据此显示"跳过：<原因>"
        self.write_state(ended=time.time(), exit_code=0)
        self.write_events([
            {"ts": 1, "event": "stage_start", "stage": "start.move.left_start_path[0]"},
            {"ts": 2, "event": "stage_ok", "stage": "start.move.left_start_path[0]"},
            {"ts": 3, "event": "vision_precheck", "task": "terminals", "stage": "terminals_to_blue", "returncode": 1},
            {"ts": 4, "event": "stage_skipped", "stage": "terminals_to_blue", "reason": "批次停止：料盘需有3个独立端子实例，当前1个", "task": "terminals"},
            {"ts": 5, "event": "mission_complete"},
        ])
        status = self.backend.status()
        self.assertEqual(status["progress"], {"done": 1, "skipped": 1, "total": 26})
        skipped = next(s for s in status["stages"] if s["name"] == "terminals_to_blue")
        self.assertEqual(skipped["status"], "skipped")
        self.assertEqual(skipped["reason"], "批次停止：料盘需有3个独立端子实例，当前1个")

    def test_outcomes(self):
        self.write_state(ended=time.time(), exit_code=0)
        self.assertEqual(self.backend.status()["outcome"], "completed")
        self.write_state(ended=time.time(), exit_code=130, stop_requested=True)
        self.assertEqual(self.backend.status()["outcome"], "stopped")
        self.write_state(ended=time.time(), exit_code=1)
        self.assertEqual(self.backend.status()["outcome"], "failed")

    def test_log_tail_by_offset(self):
        self.write_state()
        (self.base / "web.log").write_text("0123456789", encoding="utf-8")
        tail = self.backend.log(0, 4)
        self.assertEqual((tail["text"], tail["size"], tail["next"]), ("6789", 10, 10))
        self.assertEqual(self.backend.log(2, 3)["text"], "234")

    def test_missions_listing(self):
        listing = self.backend.missions()
        self.assertEqual([m["id"] for m in listing["items"]], ["mission1", "mission2", "mission3"])
        self.assertEqual([m["status"] for m in listing["items"]], ["not_implemented", "ready", "not_implemented"])
        self.assertTrue(listing["mission2"]["calibrated"])


class HttpTests(Base):
    def setUp(self):
        super().setUp()
        Handler.backend = self.backend
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def call(self, method, path, body=None, raw=None):
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        request = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data, method=method)
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                return response.status, json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read().decode("utf-8"))

    def test_routes(self):
        self.assertEqual(self.call("GET", "/api/health")[0], 200)
        code, missions = self.call("GET", "/api/missions/")
        self.assertEqual((code, len(missions["items"])), (200, 3))
        self.assertEqual(self.call("GET", "/api/status")[0], 200)
        self.assertEqual(self.call("GET", "/api/preflight")[0], 200)
        self.assertEqual(self.call("GET", "/api/waypoints")[0], 200)
        self.assertEqual(self.call("GET", "/api/grasp-z")[0], 200)
        code, error = self.call("GET", "/api/nope")
        self.assertEqual((code, "unknown endpoint" in error["error"]), (404, True))

    def test_error_codes(self):
        self.assertEqual(self.call("POST", "/api/start", {"mission": "mission2"})[0], 400)
        self.assertEqual(self.call("POST", "/api/start", {"mission": "mission1", "confirm": True})[0], 400)
        self.assertEqual(self.call("POST", "/api/start", raw=b"not json")[0], 400)
        self.assertEqual(self.call("POST", "/api/stop", {"confirm": True})[0], 409)  # 没有在运行的任务
        code, error = self.call("GET", "/api/pose?arm=middle")
        self.assertEqual(code, 400)
        self.assertEqual(self.call("POST", "/api/grasp-z", {"component": "tam_inductor", "state": "side", "z": 150,
                                                           "confirm": True})[0], 400)

    def test_start_over_http_launches_and_reports_running(self):
        code, started = self.call("POST", "/api/start", start_body())
        self.assertEqual(code, 200)
        self.assertEqual(started["pid"], MISSION_PID)
        code, status = self.call("GET", "/api/status")
        self.assertTrue(status["running"])
        code, again = self.call("POST", "/api/start", start_body())
        self.assertEqual(code, 409)

    def test_sets_and_steps_over_http(self):
        code, sets = self.call("GET", "/api/waypoints/sets")
        self.assertEqual((code, [i["name"] for i in sets["items"]]), (200, ["default"]))
        code, created = self.call("POST", "/api/waypoints/sets", {"action": "create", "name": "alt"})
        self.assertEqual((code, created["set"]), (200, "alt"))
        code, alt = self.call("GET", "/api/waypoints?set=alt")
        self.assertEqual((code, alt["calibrated"]), (200, False))
        code, saved = self.call("POST", "/api/waypoints",
                                {"set": "alt", "motion": {"move_mode": "nfs_j", "speed_pct": 30}})
        self.assertEqual((code, saved["config"]["motion"]["speed_pct"]), (200, 30))
        code, action = self.call("POST", "/api/waypoints", {"set": "alt", "objects": {"tam": {"left_handoff_path": [
            {"joints": POINT, "after": ["right_hand_open"]}]}}})
        self.assertEqual((code, len(action["expected"])), (200, 27))
        self.assertEqual(self.call("GET", "/api/waypoints?set=nowhere")[0], 400)
        self.assertEqual(self.call("POST", "/api/waypoints/sets", {"action": "create", "name": "alt"})[0], 400)
        code, dry = self.call("POST", "/api/dry-run", {"set": "alt"})
        self.assertEqual((code, dry["set"]), (200, "alt"))


class HubProxyTests(HttpTests):
    """ps 上的 server.py 把 /api/mission/* 转给后端，/mission 与 /missions.html 给出页面。"""

    def setUp(self):
        super().setUp()
        self.hub = self.import_hub()
        self.hub.MISSIONS = f"http://127.0.0.1:{self.port}"
        self.hub.Handler.log_message = lambda *args, **kwargs: None
        self.hubd = ThreadingHTTPServer(("127.0.0.1", 0), self.hub.Handler)
        self.hub_port = self.hubd.server_address[1]
        threading.Thread(target=self.hubd.serve_forever, daemon=True).start()
        self.addCleanup(self.hubd.server_close)
        self.addCleanup(self.hubd.shutdown)

    @staticmethod
    def import_hub():
        import types
        for name in ("numpy", "pyarrow", "pyarrow.parquet", "tbparse"):
            try:
                __import__(name)
            except ImportError:  # Mac 上没装数据集依赖：只测代理，不需要它们
                stub = types.ModuleType(name)
                stub.__path__ = []
                sys.modules[name] = stub
        import server
        return server

    def hub_call(self, method, path, body=None):
        data = json.dumps(body).encode() if body is not None else (b"{}" if method == "POST" else None)
        request = urllib.request.Request(f"http://127.0.0.1:{self.hub_port}{path}", data=data, method=method,
                                         headers={"Content-Type": "application/json"} if data else {})
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                return response.status, response.read()
        except urllib.error.HTTPError as error:
            return error.code, error.read()

    def test_pages_are_served(self):
        for path in ("/mission", "/mission/", "/missions.html"):
            code, body = self.hub_call("GET", path)
            self.assertEqual(code, 200, path)
            self.assertIn(b"data-zcode-design", body)
        self.assertEqual(self.hub_call("GET", "/mission/nope.html")[0], 404)

    def test_api_is_proxied_with_status_codes(self):
        code, body = self.hub_call("GET", "/api/mission/health")
        self.assertEqual((code, json.loads(body)["ok"]), (200, True))
        code, body = self.hub_call("GET", "/api/mission/missions")
        self.assertEqual(len(json.loads(body)["items"]), 3)
        code, body = self.hub_call("POST", "/api/mission/start", {"mission": "mission2"})
        self.assertEqual((code, "confirm" in json.loads(body)["error"]), (400, True))
        code, body = self.hub_call("POST", "/api/mission/stop", {"confirm": True})
        self.assertEqual(code, 409)
        self.assertEqual(self.popen_calls, [])

    def test_slow_routes_get_longer_timeout(self):
        seen = []
        original = self.hub.Handler._upstream_proxy

        def spy(handler, base, prefix, label, method, route, query, payload, timeout, hint=""):
            seen.append((route, timeout))
            return original(handler, base, prefix, label, method, route, query, payload, timeout, hint)

        with mock.patch.object(self.hub.Handler, "_upstream_proxy", spy):
            self.hub_call("GET", "/api/mission/health")
            self.hub_call("GET", "/api/mission/grasp-z?x=1")
            self.hub_call("POST", "/api/mission/stop", {"confirm": True})
        self.assertEqual(seen, [("/api/mission/health", None),
                                ("/api/mission/grasp-z", self.hub.MISSION_TIMEOUT),
                                ("/api/mission/stop", self.hub.MISSION_TIMEOUT)])

    def test_backend_down_is_502_json(self):
        self.hub.MISSIONS = "http://127.0.0.1:1"
        code, body = self.hub_call("GET", "/api/mission/health")
        self.assertEqual(code, 502)
        self.assertIn("任务后端不可达", json.loads(body)["error"])
        self.assertEqual(self.hub_call("GET", "/missions.html")[0], 200)  # 页面本身仍能打开


if __name__ == "__main__":
    unittest.main(verbosity=2)
