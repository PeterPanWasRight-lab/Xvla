from __future__ import annotations

import contextlib
import copy
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from mission2 import controller as controller_module
from mission2.controller import (
    HuashuController,
    MotionError,
    build_j_instruction,
    build_movej_command,
    joint_error_deg,
    nearest_turn,
)
from mission2.orchestrator import (
    Mission2,
    expected_stages,
    normalize_config,
    plan_of,
    planning_failure_reason,
    print_plan,
    validate_config,
)
from mission2 import verify_j_move
from mission2 import verify_movej
from mission2.run_mission2 import check_single_motion_writer
from mission2.vision_runner import VisionRunner, VisionStepError

ROOT = Path(__file__).resolve().parents[2]
MISSION_DIR = ROOT / "mission2"
POINT = [1, 2, 3, 4, 5, 6, 77]
START_JOINT = [-78.062, 38.573, 5.917, 65.398, 89.443, 68.905, -31.02]   # 11-26 视觉工程登记的观察位姿（J7 折算到 ±180°）


def complete_config():
    """标准测试配置：沿用 waypoints.json 的骨架，但点位、标定和 12-01 新加的开关都显式写死。
    gm-OMEN 上这个路径是线上真实文件（12-01 晚起 ignore_right_hand 是开着的），测试不能依赖它。"""
    config = json.loads((MISSION_DIR / "waypoints.json").read_text(encoding="utf-8"))
    config["calibrated"] = True
    for obj in config["objects"].values():
        for name in list(obj):
            obj[name] = [POINT.copy()]
        obj["left_start_path"] = [START_JOINT.copy()]      # 12-02 加的起始位路径；文件里可能还没有这个键
    config["hands"]["ignore_right_hand"] = False
    config["skip_missing"] = False        # 12-03 加的开关；文件里可能是开着的
    config.pop("skip_vision", None)       # 12-03 下午加的；线上文件里可能把电容段设成跳过
    config["motion"].pop("move_mode", None)      # 缺省 = moveToPoint
    config["motion"].pop("speed_pct", None)
    return config


def fast_motion():
    return {
        "arrival_tolerance_deg": 0.2,
        "start_delta_deg": 0.05,
        "start_timeout_s": 0.02,
        "move_timeout_s": 0.03,
        "poll_s": 0.001,
        "stable_samples": 2,
        "still_window_s": 0,
        "still_tolerance_deg": 0.05,
    }


def fast_hands():
    return {
        "timeout_s": 0.25,     # 够短；但不能太短——机器负载高时 10 ms 会等不到稳定采样，测试会偶发超时
        "poll_s": 0.001,
        "stable_samples": 2,
        "left_open_position": 0,
        "left_position_tolerance_raw": 5,
        "right_close_force_percent": None,
        "right_close_speed_percent": None,
    }


class MemoryLog:
    def __init__(self):
        self.rows = []

    def record(self, event, **fields):
        self.rows.append((event, fields))


class FakeVision:
    def __init__(self, events, fail_at=None, interrupt_at=None, missing=(), precheck_error=None, camera_broken=(),
                 execute_tail=None):
        self.events = events
        self.fail_at = fail_at
        self.interrupt_at = interrupt_at
        self.execute_tail = execute_tail or {}   # 真跑（--execute）非 0 退出时输出的最后几行
        self.missing = set(missing)          # 只拍照检查不过的物体
        self.precheck_error = precheck_error  # 只拍照检查本身出运行问题（比如超时）
        self.camera_broken = set(camera_broken)   # 只拍照检查因相机打不开而失败（不算没检出）
        self.prechecks = []

    def command_for(self, name):
        return [name, "--execute"]

    def precheck(self, name):
        self.prechecks.append(name)
        if self.precheck_error == name:
            raise VisionStepError(f"{name} 只拍照检查超时")
        if name in self.missing:
            return {"name": name, "returncode": 1, "tail": ["提示：当前未检出", f"{name}抓取抬升停止：未检出目标"]}
        if name in self.camera_broken:
            return {"name": name, "returncode": 1, "tail": ["1/3 采集头部相机RGB-D", "OBError: uvc_open failed: [Path: 1-12.2.1-91.0, Return Code: -6]"]}
        return {"name": name, "returncode": 0, "tail": ["检查通过"]}

    def run(self, name):
        self.events.append(f"vision:{name}")
        if self.fail_at == name:
            raise VisionStepError(f"{name} failed")
        if name in self.execute_tail:
            raise VisionStepError(f"{name} 退出码 1", tail=self.execute_tail[name])
        if self.interrupt_at == name:
            raise KeyboardInterrupt()


class FakeController:
    """编排器看到的控制器：movej 记 (臂, 目标, motion)，动作按旧名字记进 events。"""

    def __init__(self, events, fail_at=None, fail_occurrence=1):
        self.events = events
        self.fail_at = fail_at
        self.fail_occurrence = fail_occurrence   # 第几次调用到 fail_at 才失败（同名动作在任务里出现多次时用）
        self.occurrences = {}
        self.moves = []        # (arm, target, motion)
        self.lifecycle = []    # begin_trajectory / finish_trajectory / clear_stale
        self.stale = []        # 模拟视觉脚本留下的残留任务（getState=2）

    def _call(self, name):
        self.events.append(name)
        self.occurrences[name] = self.occurrences.get(name, 0) + 1
        if self.fail_at == name and self.occurrences[name] >= self.fail_occurrence:
            raise MotionError(name)

    def clear_stale_vision_tasks(self):
        stale, self.stale = self.stale, []
        self.lifecycle.append(("clear_stale", stale))
        return stale

    def check_pick_preconditions(self, require_right_open=False):
        self._call("preflight")
        self.require_right_open = getattr(self, "require_right_open", []) + [require_right_open]

    def enable_left_after_vision(self):
        self._call("enable_left_after_vision")

    def mark_receive_ready(self):
        self.lifecycle.append(("receive_ready",))

    def movej(self, arm, target, motion):
        self.moves.append((arm, list(target), dict(motion)))
        self._call(f"move:{arm}")

    def act(self, action):
        names = {
            "right_hand_close": "close_right",
            "left_gripper_open": "open_left",
            "right_hand_open": "open_right",
            "left_gripper_close": "close_left",
        }
        if action not in names:
            raise MotionError(f"未知动作：{action!r}")
        self._call(names[action])

    def begin_trajectory(self, arms=("left", "right")):
        self.lifecycle.append("begin" if tuple(arms) == ("left", "right") else "begin:" + ",".join(arms))

    def finish_trajectory(self):
        self.lifecycle.append("finish")

    def stop_arm(self, arm):
        self.events.append(f"stop:{arm}")
        return True


class FakeClient:
    def __init__(self, arrive=False, fail_motion=False):
        self.arrive = arrive
        self.fail_motion = fail_motion
        self.joints = [0.0] * 9
        self.enabled = {1: 1, 2: 1}
        self.commands = []
        self.frames = []       # 实时帧（#0:…%），J 指令走这里
        self.sock = self       # controller._raw_frame 直接用 client.sock.sendall
        self._lock = threading.Lock()   # 真客户端有；_raw_frame 必须拿着它收发
        self._replies = []
        self.sys_state = 0         # sysState() 的读数；-1 表示有报警记录
        self.reset_clears = True   # reset() 能不能把报警清掉
        self.reset_calls = 0
        self.accept_set_en = True  # False 模拟「setEn 返回 0 但臂没使能上」
        self.set_en_delay = 0       # >0：setEn 之后要再读这么多次 getEn 才生效（线上实测生效比 0.2 s 慢）
        self.set_en_fail_first = set()   # 这些轴组第一次 setEn 不生效（12-03 15:23 线上）
        self._enable_delay = {}
        self.task_states = {}      # 任务名 → getState 读数；没记录的按下面的默认值

    def sendall(self, data):
        frame = data.decode("utf-8")
        self.frames.append(frame)
        if "J {" in frame:
            if self.fail_motion:
                raise ConnectionError("response lost")
            if self.arrive:
                axes = frame[frame.index("[") + 1:frame.index("]")]
                self.joints = [float(v) for v in axes.split(",")] + [0.0]
        self._replies.append("^0:1$" if "VEL=" in frame else "^0:0$")

    def _read_response(self):
        return self._replies.pop(0)

    def command(self, command):
        self.commands.append(command)
        if command == "sysState()":
            return self.sys_state
        if command == "reset()":
            self.reset_calls += 1
            if self.reset_clears:
                self.sys_state = 0
            return "void"
        if command.startswith("rob.executor.getState"):
            name = command.split('"')[1]
            if name in self.task_states:
                return self.task_states[name]
            return 2 if "mission2_" in name else -1
        if command.startswith("rob.executor.nfsInit"):
            self.task_states[command.split('"')[1]] = 2
            return 1
        if command.startswith("rob.executor.nfsStart"):
            self.task_states[command.split('"')[1]] = 3
            return "void"
        if command.startswith("rob.executor.nfsDeinit"):
            self.task_states[command.split('"')[1]] = 1
            return 0
        if command.startswith("rob.executor.nfs"):
            return 0
        if command.startswith("rob.mot.getEn"):
            gp = int(command.split("(", 1)[1].split(")", 1)[0])
            if self._enable_delay.get(gp, 0) > 0:
                self._enable_delay[gp] -= 1
                if self._enable_delay[gp] == 0:
                    self.enabled[gp] = 1
            return self.enabled[gp]
        if command.startswith("rob.mot.setEn"):
            args = command.split("(", 1)[1].split(")", 1)[0].split(",")
            if int(args[0]) in self.set_en_fail_first:
                self.set_en_fail_first.discard(int(args[0]))
            elif self.accept_set_en:
                if self.set_en_delay > 0:
                    self._enable_delay[int(args[0])] = self.set_en_delay
                else:
                    self.enabled[int(args[0])] = int(args[1])
            return 0
        if command.startswith("rob.mot.getJntData"):
            return self.joints.copy()
        if command.startswith("rob.mot.moveToPoint"):
            if self.fail_motion:
                raise ConnectionError("response lost")
            if self.arrive:
                payload = json.loads(command[command.index("{"):command.rindex("}") + 1])
                self.joints = payload["Apos"]
            return 0
        if command.startswith("rob.mot.stopMove"):
            return 0
        raise AssertionError(command)


class FakeGripper:
    def __init__(self, close_grasp=1):
        self.close_grasp = close_grasp
        self.grasp = {1: 0, 2: 0}
        self.calls = []
        self.position = [0, 0, 0, 0]   # 右手：1 全开、128 合上；测试里可以改

    def get_status(self):
        # 测试里可以改 self.status / self.position 来模拟读数
        return {"status": list(getattr(self, "status", [2, 2, 2, 2])),
                "position": list(self.position)}

    def get_grasped(self, channel):
        return self.grasp[channel]

    def close(self, channel):
        self.calls.append(f"close:{channel}")
        self.grasp[channel] = self.close_grasp
        self.position[channel] = 128
        return True

    def open(self, channel):
        self.calls.append(f"open:{channel}")
        self.grasp[channel] = 0
        self.position[channel] = 0
        return True

    def move(self, channel, position):
        self.calls.append(f"move:{channel}:{position}")
        self.grasp[channel] = 0
        if hasattr(self, "position"):
            self.position[channel] = int(position)
        return True

    def set_force(self, channel, percent):
        self.calls.append(f"force:{channel}:{percent}")
        return True

    def set_speed(self, channel, percent):
        self.calls.append(f"speed:{channel}:{percent}")
        return True

    def execute_gesture(self, channel, joints):
        self.calls.append(f"gesture:{channel}:{list(joints[:6])}")
        average = sum(joints[:6]) / 6                 # 六路平均：255 全开、越小合得越多
        self.position[channel] = max(0, min(128, round(255 - average)))
        self.grasp[channel] = self.close_grasp if average < 200 else 0
        return True


class StuckGripper(FakeGripper):
    """状态位卡在 4（动作中）的通道：每次读位置在 positions 里轮着变；收到 move 后回 2（recover=False 时不清）。"""

    def __init__(self, positions, grasp, clear_after, channel):
        super().__init__()
        self.channel = channel
        self.status = [2, 2, 2, 2]
        self.position = [0, 105, 199, 0]
        if channel != 1:
            self.position[1] = 1             # 右手默认全开
        self.status[channel] = 4
        self.positions = positions
        self.grasp[channel] = grasp
        self.clear_after = clear_after    # 读这么多次之后自己回到 2
        self.recover = True
        self.opens_after_idle = True    # 回到空闲后 position 是否继续往全开走
        self.reads = 0

    def get_status(self):
        self.reads += 1
        if self.clear_after is not None and self.reads > self.clear_after:
            self.status[self.channel] = 2
        if self.status[self.channel] == 4:
            self.position[self.channel] = self.positions[self.reads % len(self.positions)]
        elif self.status[self.channel] == 2 and self.opens_after_idle and self.position[self.channel] not in (0, 1):
            self.position[self.channel] = max(0, self.position[self.channel] - 30)   # 回到空闲后继续张开
        return {"status": list(self.status), "position": list(self.position)}

    def move(self, channel, position):
        self.calls.append(f"move:{channel}:{position}")
        if self.recover:
            self.status[channel] = 2
            self.position[channel] = position
        self.grasp[channel] = 0
        return True

    def open(self, channel):
        # 指令被接受，但手会不会动只看 opens_after_idle（模拟指令没执行）
        self.calls.append(f"open:{channel}")
        self.grasp[channel] = 0
        return True


class MissionSequenceTests(unittest.TestCase):
    def make_mission(self, events, fail_at=None, vision_fail=None, interrupt_at=None):
        return Mission2(
            complete_config(),
            FakeController(events, fail_at),
            FakeVision(events, vision_fail, interrupt_at),
            MemoryLog(),
        )

    def test_full_sequence(self):
        events = []
        self.make_mission(events).run()
        one_object = [
            "preflight", "vision:tam", "enable_left_after_vision",
            "move:left", "move:right", "open_left", "move:left", "close_right",     # 交接：先松左爪、左臂退开，右手再合
            "move:right", "open_right", "move:right",
        ]
        second = ["vision:zlpfc" if item == "vision:tam" else item for item in one_object]
        # 第一步是左臂到起始位（让开料盘），之后才是视觉
        # 第一步张开右手（12-03 15:55 没张开就去了接收点，合在了左夹爪上），然后左臂才去起始位
        self.assertEqual(events, ["open_right", "move:left", "vision:terminals", "vision:capacitors"] + one_object + second)

    def test_vision_failure_prevents_all_later_steps(self):
        events = []
        with self.assertRaises(VisionStepError):
            self.make_mission(events, vision_fail="capacitors").run()
        self.assertEqual(events, ["open_right", "move:left", "vision:terminals", "vision:capacitors", "stop:left"])

    def test_reenable_failure_prevents_handoff(self):
        events = []
        with self.assertRaises(MotionError):
            self.make_mission(events, fail_at="enable_left_after_vision").run()
        self.assertEqual(events.count("move:left"), 1)   # 只有起始位那一步，没有交接位的左臂运动
        self.assertNotIn("vision:zlpfc", events)

    def test_right_grasp_failure_stops_before_the_green_area(self):
        # 12-03 的顺序：左爪先松、左臂退开，右手才闭合；右手没夹到（空夹）就停在这里，不去绿区
        events = []
        with self.assertRaises(MotionError):
            self.make_mission(events, fail_at="close_right").run()
        self.assertEqual(events[-3:], ["open_left", "move:left", "close_right"])
        self.assertEqual(events.count("move:right"), 1)   # 只有接收位
        self.assertNotIn("vision:zlpfc", events)

    def test_left_release_failure_prevents_green_motion(self):
        events = []
        with self.assertRaises(MotionError):
            self.make_mission(events, fail_at="open_left").run()
        self.assertEqual(events.count("move:right"), 1)  # 只有接收位，没有去绿区
        self.assertEqual(events.count("move:left"), 2)   # 起始位、交接位；左臂没有撤退
        self.assertNotIn("vision:zlpfc", events)

    def test_right_release_failure_prevents_second_object(self):
        events = []
        # "open_right" 第一次是任务开头的张开（成功），第二次才是绿区放开——让它在这里失败
        controller = FakeController(events, fail_at="open_right", fail_occurrence=2)
        with self.assertRaises(MotionError):
            Mission2(complete_config(), controller, FakeVision(events), MemoryLog()).run()
        self.assertEqual(events.count("move:right"), 2)  # 接收位、绿区，没有撤退
        self.assertNotIn("vision:zlpfc", events)

    def test_ctrl_c_stops_vision_arm_and_does_not_open_gripper(self):
        events = []
        with self.assertRaises(KeyboardInterrupt):
            self.make_mission(events, interrupt_at="tam").run()
        self.assertIn("stop:left", events)
        self.assertNotIn("open_left", events)
        self.assertEqual(events[0], "open_right")            # 只有任务开头那一次张开，绿区放开没走到
        self.assertEqual(events.count("open_right"), 1)


class ConfigAndCliTests(unittest.TestCase):
    @staticmethod
    def placeholder_config() -> dict:
        """空模板：沿用 waypoints.json 的其它字段，把所有路径清空。
        不直接读仓库里的模板文件——gm-OMEN 上这个路径放的是现场标定过的真实点位。"""
        config = json.loads((MISSION_DIR / "waypoints.json").read_text(encoding="utf-8"))
        config["calibrated"] = False
        config["skip_missing"] = False
        for obj in config["objects"].values():
            for name in list(obj):
                obj[name] = []
            obj["left_start_path"] = []
        return config

    def test_placeholder_config_lists_all_missing_paths(self):
        config = self.placeholder_config()
        errors = validate_config(config, for_execute=True)
        self.assertIn("calibrated 必须为 true：点位尚未由现场实验确认", errors)
        self.assertEqual(sum("至少需要一个 MOVEJ 点位" in error for error in errors), 12)   # 6 条路径 × 2 个物体

    def test_complete_config_passes(self):
        self.assertEqual(validate_config(complete_config(), for_execute=True), [])

    def run_cli(self, config):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            return subprocess.run(
                [sys.executable, str(MISSION_DIR / "run_mission2.py"), "--config", str(path)],
                cwd=ROOT, capture_output=True, text=True, timeout=10)

    def test_dry_run_returns_without_hardware(self):
        result = self.run_cli(complete_config())
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("没有创建控制器连接", result.stdout)

    def test_placeholder_dry_run_is_rejected_before_vision(self):
        result = self.run_cli(self.placeholder_config())
        self.assertEqual(result.returncode, 2)
        self.assertIn("至少需要一个 MOVEJ 点位", result.stderr)


class ControllerTests(unittest.TestCase):
    def setUp(self):
        # 灵巧手指令后先等状态位变成「动作中」、再等结果；假夹爪一拍就到位，这里把等待缩短
        for name, value in (("HAND_START_WAIT_S", 0.02), ("HAND_ATTEMPT_WAIT_S", 0.05), ("HAND_MOTION_CHECK_S", 0.02),
                            ("HAND_RETRY_DELAYS_S", (0, 0, 0))):
            patcher = mock.patch.object(controller_module, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_command_preserves_all_seven_axes_and_wraps_multiturn(self):
        command = build_movej_command("left", [1, 2, 3, 4, 452.99, 6, 77])
        payload = json.loads(command[command.index("{"):command.rindex("}") + 1])
        self.assertTrue(payload["bisJoint"])
        self.assertEqual(len(payload["Apos"]), 9)
        self.assertEqual(payload["Apos"][6], 77)
        self.assertAlmostEqual(payload["Apos"][4], 92.99, places=6)
        self.assertEqual(payload["Apos"][7:], [0, 0])
        self.assertEqual(joint_error_deg([452.99], [92.99]), 0)

    def make_controller(self, client):
        controller = HuashuController(client, None, ["HSrobot_ExampleV3"])
        controller.configure(fast_motion(), fast_hands())
        return controller

    def test_vision_exit_reenables_only_left_without_reset(self):
        client = FakeClient()
        client.enabled[2] = 0
        self.make_controller(client).enable_left_after_vision()
        self.assertEqual(client.enabled, {1: 1, 2: 1})
        self.assertIn("rob.mot.setEn(2,1)", client.commands)
        self.assertFalse(any(command.startswith("reset") or command == "rob.mot.setEn(1,1)"
                             for command in client.commands))

    def test_movej_waits_for_real_arrival(self):
        client = FakeClient(arrive=True)
        result = self.make_controller(client).movej("left", POINT, fast_motion())
        self.assertEqual(result[6], 77)
        self.assertFalse(any(command.startswith("rob.mot.stopMove") for command in client.commands))

    def test_movej_timeout_stops_only_own_arm(self):
        client = FakeClient(arrive=False)
        with self.assertRaises(MotionError):
            self.make_controller(client).movej("left", POINT, fast_motion())
        self.assertIn("rob.mot.stopMove(2)", client.commands)
        self.assertNotIn("rob.mot.stopMove(1)", client.commands)

    def test_response_loss_also_stops_own_arm(self):
        client = FakeClient(fail_motion=True)
        with self.assertRaises(ConnectionError):
            self.make_controller(client).movej("left", POINT, fast_motion())
        self.assertIn("rob.mot.stopMove(2)", client.commands)

    def make_hand_controller(self, gripper):
        controller = HuashuController(FakeClient(), gripper, [])
        controller.configure(fast_motion(), fast_hands())
        return controller

    def test_right_close_requires_raw_grasp(self):
        gripper = FakeGripper(close_grasp=1)
        self.make_hand_controller(gripper).close_right()
        self.assertEqual(gripper.calls, ["close:1"])

    def test_right_close_uses_the_configured_pose_and_force(self):
        # 12-03：closeGripper 对 O6 只合到 128；用户要比赛脚本的姿态 + 力 30%
        gripper = FakeGripper(close_grasp=1)
        controller = HuashuController(FakeClient(), gripper, [])
        controller.configure(fast_motion(), {**fast_hands(), "right_close_pose": [130, 60, 130, 130, 130, 130],
                                             "right_close_force_percent": 30})
        controller.close_right()
        self.assertEqual(gripper.calls, ["force:1:30", "gesture:1:[130, 60, 130, 130, 130, 130]"])
        self.assertNotIn("close:1", gripper.calls)       # 不再发通用闭合

    def test_right_close_also_sets_the_configured_speed(self):
        # 12-05 用户指定的新抓取手势：[80,150,100,100,100,100]，闭合速度 50%
        gripper = FakeGripper(close_grasp=1)
        controller = HuashuController(FakeClient(), gripper, [])
        controller.configure(fast_motion(), {**fast_hands(), "right_close_pose": [80, 150, 100, 100, 100, 100],
                                             "right_close_force_percent": 30, "right_close_speed_percent": 50,
                                             "right_close_require_grasp": False})
        controller.close_right()
        self.assertEqual(gripper.calls, ["force:1:30", "speed:1:50", "gesture:1:[80, 150, 100, 100, 100, 100]"])

    def test_right_close_without_pose_keeps_the_generic_close(self):
        gripper = FakeGripper(close_grasp=1)
        self.make_hand_controller(gripper).close_right()
        self.assertEqual(gripper.calls, ["close:1"])      # 没给力、没给姿态：什么都不设

    def test_pose_with_empty_grasp_still_fails(self):
        gripper = FakeGripper(close_grasp=0)
        controller = HuashuController(FakeClient(), gripper, [])
        controller.configure(fast_motion(), {**fast_hands(), "right_close_pose": [130, 60, 130, 130, 130, 130]})
        with self.assertRaisesRegex(MotionError, "空夹"):
            controller.close_right()
        self.assertEqual(len(gripper.calls), 30)         # 12-05 起：闭合 0.5 s 一次、最多 30 次

    def test_close_retries_until_the_gesture_reaches_the_closed_position(self):
        # 12-05：只合到 51 不能继续走；到完整合拢附近（103）才算完成
        class PartialThenFull(FakeGripper):
            def __init__(self):
                super().__init__(close_grasp=1)
                self.sent = 0
                self.position[1] = 1

            def execute_gesture(self, channel, joints):
                self.sent += 1
                self.position[channel] = 51 if self.sent == 1 else 103
                self.grasp[channel] = 1
                return True

        gripper = PartialThenFull()
        controller = HuashuController(FakeClient(), gripper, [])
        controller.configure(fast_motion(), {**fast_hands(), "right_close_pose": [130, 60, 130, 130, 130, 130],
                                             "right_close_require_grasp": False})
        controller.close_right()
        self.assertEqual(gripper.sent, 2)

    def test_close_without_grasp_confirmation_passes_on_an_empty_hand(self):
        # 12-03 用户：「改成不需要确认是否夹持」——空手合上去也不停机
        gripper = FakeGripper(close_grasp=0)
        controller = HuashuController(FakeClient(), gripper, [])
        controller.configure(fast_motion(), {**fast_hands(), "right_close_pose": [130, 60, 130, 130, 130, 130],
                                             "right_close_require_grasp": False})
        controller.close_right()
        self.assertEqual(len(gripper.calls), 1)

    def test_close_without_grasp_confirmation_is_still_resent_when_the_command_is_lost(self):
        # 不确认夹持，但指令被手丢了（手指一点没动）还是要重发，不然手是开着就去了绿区
        class LazyThenReal(FakeGripper):
            def __init__(self):
                super().__init__(close_grasp=0)
                self.sent = 0

            def execute_gesture(self, channel, joints):
                self.sent += 1
                if self.sent == 1:
                    self.grasp[channel] = 1          # 没动，却报了夹持
                    return True
                return super().execute_gesture(channel, joints)

        gripper = LazyThenReal()
        controller = HuashuController(FakeClient(), gripper, [])
        controller.configure(fast_motion(), {**fast_hands(), "right_close_pose": [130, 60, 130, 130, 130, 130],
                                             "right_close_require_grasp": False})
        controller.close_right()
        self.assertEqual(gripper.sent, 2)             # 第一条丢了，第二条执行

    def test_require_grasp_switch_must_be_a_bool(self):
        config = complete_config()
        config["hands"]["right_close_require_grasp"] = "no"
        self.assertTrue(any("right_close_require_grasp" in e for e in validate_config(config, for_execute=False)))

    def test_close_that_reports_grasp_without_moving_is_resent(self):
        # 12-03 16:59 线上：第二次闭合手指没动（position 还是 1），夹持标志却是 1——不算数，要重发
        class LazyThenReal(FakeGripper):
            def __init__(self):
                super().__init__(close_grasp=1)
                self.sent = 0

            def execute_gesture(self, channel, joints):
                self.sent += 1
                if self.sent == 1:
                    self.calls.append("gesture:lost")
                    self.grasp[channel] = 1          # 没动，却报了夹持
                    return True
                return super().execute_gesture(channel, joints)

        gripper = LazyThenReal()
        controller = HuashuController(FakeClient(), gripper, [])
        controller.configure(fast_motion(), {**fast_hands(), "right_close_pose": [130, 60, 130, 130, 130, 130]})
        controller.close_right()
        self.assertEqual(gripper.sent, 2)

    def test_right_empty_close_and_link_fault_are_failures(self):
        for raw in (0, -1, -2):
            with self.subTest(raw=raw):
                gripper = FakeGripper(close_grasp=raw)
                with self.assertRaises(MotionError):
                    self.make_hand_controller(gripper).close_right()

    def test_left_open_uses_verified_raw_zero(self):
        gripper = FakeGripper()
        self.make_hand_controller(gripper).open_left()
        self.assertEqual(gripper.calls, ["move:2:0"])


class StepTableTests(unittest.TestCase):
    """点位到位后的动作：旧写法补默认动作，新写法按 after 顺序执行；阶段名和步骤表一致。"""

    def run_mission(self, config, fail_at=None):
        events = []
        controller = FakeController(events, fail_at)
        Mission2(config, controller, FakeVision(events), MemoryLog()).run()
        return events, controller

    def test_legacy_points_get_the_old_actions_as_stages(self):
        config = complete_config()
        stages = expected_stages(config)
        self.assertEqual([s for s in stages if s.startswith("tam.")], [
            "tam.preflight", "tam.pick_lift_60mm", "tam.enable_left_after_vision",
            "tam.move.left_handoff_path[0]", "tam.move.right_receive_path[0]",
            "tam.act.right_receive_path[0].0",                       # 右臂到接收位 → 左夹爪打开
            "tam.move.left_retreat_path[0]", "tam.act.left_retreat_path[0].0",   # 左臂撤退 → 右灵巧手闭合
            "tam.move.right_green_path[0]", "tam.act.right_green_path[0].0", "tam.move.right_retreat_path[0]"])
        self.assertEqual(stages[:2], ["start.open_right_hand", "start.move.left_start_path[0]"])   # 先张开右手，左臂再让开料盘
        self.assertEqual(stages[2:4], ["terminals_to_blue", "capacitors_to_orange"])
        self.assertEqual([s for s in stages if s.startswith("zlpfc.") and "left_start" in s], [])   # 起始位只跑 TAM 这一份
        acts = [(s["stage"], s["action"], s["arm"]) for s in plan_of(config) if s["kind"] == "act"]
        self.assertEqual(acts, [
            ("start.open_right_hand", "right_hand_open", "right"),
            ("tam.act.right_receive_path[0].0", "left_gripper_open", "left"),       # 右臂到接收位后：左爪先松
            ("tam.act.left_retreat_path[0].0", "right_hand_close", "right"),        # 左臂退开以后：右手才合
            ("tam.act.right_green_path[0].0", "right_hand_open", "right"),
            ("zlpfc.act.right_receive_path[0].0", "left_gripper_open", "left"),
            ("zlpfc.act.left_retreat_path[0].0", "right_hand_close", "right"),
            ("zlpfc.act.right_green_path[0].0", "right_hand_open", "right"),
        ])
        moves = [(s["stage"], s["arm"], s["joints"], s["speed_pct"]) for s in plan_of(config) if s["kind"] == "move"]
        self.assertEqual(len(moves), 11)
        self.assertEqual(moves[0], ("start.move.left_start_path[0]", "left", START_JOINT, None))
        self.assertEqual(moves[1], ("tam.move.left_handoff_path[0]", "left", POINT, None))

    def test_explicit_actions_run_in_order_after_their_point(self):
        config = complete_config()
        obj = config["objects"]["tam"]
        obj["left_handoff_path"] = [{"joints": POINT, "after": ["left_gripper_close", "right_hand_open"]}]
        obj["right_receive_path"] = [{"joints": POINT, "after": []}]          # 明确不挂动作
        obj["right_green_path"] = [POINT, {"joints": POINT, "after": ["right_hand_open", "left_gripper_close"]}]
        events, _ = self.run_mission(config)
        tam = events[:events.index("vision:zlpfc") - 1]   # 去掉 ZLPFC 自己的 preflight
        self.assertEqual(tam, [
            "open_right",                                   # 一开始先张开右手
            "move:left",                                    # 起始位
            "vision:terminals", "vision:capacitors", "preflight", "vision:tam", "enable_left_after_vision",
            "move:left", "close_left", "open_right",       # 交接点之后
            "move:right",                                   # 接收点之后没有动作（这个点明确不挂）
            "move:left", "close_right",                     # 左撤退之后：默认动作右灵巧手闭合
            "move:right", "move:right", "open_right", "close_left",   # 绿区第二个点之后
            "move:right",                                   # 右撤退
        ])
        # ZLPFC 没改，还是默认动作（它的 preflight 在 vision:zlpfc 之前，不在这段里）
        self.assertEqual(events[events.index("vision:zlpfc"):],
                         ["vision:zlpfc", "enable_left_after_vision", "move:left", "move:right", "open_left",
                          "move:left", "close_right", "move:right", "open_right", "move:right"])

    def test_default_actions_only_on_last_point_of_legacy_paths(self):
        config = complete_config()
        config["objects"]["tam"]["right_receive_path"] = [POINT, POINT, POINT]
        stages = [s for s in expected_stages(config) if s.startswith("tam.act.right_receive")]
        self.assertEqual(stages, ["tam.act.right_receive_path[2].0"])            # 只有最后一个点之后松左爪
        retreat = [s for s in expected_stages(config) if s.startswith("tam.act.left_retreat")]
        self.assertEqual(retreat, ["tam.act.left_retreat_path[0].0"])            # 撤退点之后合右手

    def test_step_speed_override_only_changes_that_move(self):
        config = complete_config()
        config["motion"].update(move_mode="nfs_j", speed_pct=30)
        config["objects"]["tam"]["left_handoff_path"] = [{"joints": POINT, "speed_pct": 80}]
        _, controller = self.run_mission(config)
        speeds = [(m[2]["move_mode"], m[2]["speed_pct"]) for m in controller.moves]
        self.assertEqual(speeds[0], ("nfs_j", 30))          # 起始位：方案默认速度
        self.assertEqual(speeds[1], ("nfs_j", 80))          # 交接点：单点覆盖
        self.assertEqual(len(speeds), 11)
        self.assertTrue(all(s == ("nfs_j", 30) for s in speeds[2:]))
        # 起始位只开左臂的技能任务，走完就关，不能占着左臂轴组挡住后面的视觉程序；之后每个物体各开各关
        self.assertEqual([entry for entry in controller.lifecycle if isinstance(entry, str)],
                         ["begin:left", "finish", "begin", "finish", "begin", "finish"])
        self.assertEqual(controller.moves[0][0], "left")     # 起始位那一步就是第一段运动

    def test_trajectory_is_closed_even_when_an_action_fails(self):
        events = []
        controller = FakeController(events, "close_right")
        with self.assertRaises(MotionError):
            Mission2(complete_config(), controller, FakeVision(events), MemoryLog()).run()
        self.assertEqual([entry for entry in controller.lifecycle if isinstance(entry, str)],
                         ["begin:left", "finish", "begin", "finish"])

    def test_start_path_closes_its_task_even_when_the_move_fails(self):
        events = []
        controller = FakeController(events, "move:left")
        with self.assertRaises(MotionError):
            Mission2(complete_config(), controller, FakeVision(events), MemoryLog()).run()
        self.assertEqual([entry for entry in controller.lifecycle if isinstance(entry, str)], ["begin:left", "finish"])
        self.assertNotIn("preflight", events)          # 起始位没走完就不该往下走

    def test_validate_rejects_bad_steps_and_settings(self):
        def errors_for(step):
            config = complete_config()
            config["objects"]["tam"]["left_handoff_path"] = [step]
            return validate_config(config, for_execute=False)

        self.assertEqual(errors_for({"joints": POINT, "after": [], "speed_pct": 100}), [])
        self.assertEqual(errors_for({"joints": POINT}), [])
        self.assertTrue(any("不是可识别的动作" in e for e in errors_for({"joints": POINT, "after": ["left_gripper_explode"]})))
        self.assertTrue(any("必须是完整 7 轴角度数组" in e for e in errors_for({"joints": POINT[:6]})))
        self.assertTrue(any("最多 3 个动作" in e for e in errors_for({"joints": POINT, "after": ["right_hand_open"] * 4})))
        self.assertTrue(any("speed_pct" in e for e in errors_for({"joints": POINT, "speed_pct": 5})))
        self.assertTrue(any("speed_pct" in e for e in errors_for({"joints": POINT, "speed_pct": True})))
        self.assertTrue(any("未知字段" in e for e in errors_for({"joints": POINT, "colour": 1})))
        self.assertTrue(any("after 必须是数组" in e for e in errors_for({"joints": POINT, "after": "right_hand_open"})))
        config = complete_config()
        config["motion"].update(move_mode="warp")
        self.assertTrue(any("move_mode" in e for e in validate_config(config, for_execute=False)))
        config["motion"].update(move_mode="nfs_j", speed_pct=0)
        self.assertTrue(any("speed_pct" in e for e in validate_config(config, for_execute=False)))
        config["motion"]["speed_pct"] = 10
        self.assertEqual(validate_config(config, for_execute=True), [])

    def test_normalize_config_fills_defaults_without_touching_the_original(self):
        original = complete_config()
        normalized = normalize_config(original)
        self.assertEqual(normalized["objects"]["tam"]["right_receive_path"][0],
                         {"joints": POINT, "after": ["left_gripper_open"], "speed_pct": None})
        self.assertEqual(normalized["objects"]["tam"]["left_retreat_path"][0],
                         {"joints": POINT, "after": ["right_hand_close"], "speed_pct": None})
        self.assertEqual(normalized["objects"]["tam"]["left_handoff_path"][0],
                         {"joints": POINT, "after": [], "speed_pct": None})
        self.assertEqual((normalized["motion"]["move_mode"], normalized["motion"]["speed_pct"]), ("moveToPoint", 50))
        self.assertIsInstance(original["objects"]["tam"]["right_receive_path"][0], list)
        self.assertNotIn("move_mode", original["motion"])

    def test_close_pose_is_validated(self):
        for bad in ([1, 2, 3], [1, 2, 3, 4, 5, 300], [1, 2, 3, 4, 5, "6"], "130,60"):
            config = complete_config()
            config["hands"]["right_close_pose"] = bad
            self.assertTrue(any("right_close_pose" in e for e in validate_config(config, for_execute=False)), bad)
        config = complete_config()
        config["hands"]["right_close_pose"] = [130, 60, 130, 130, 10, 10]
        self.assertEqual(validate_config(config, for_execute=True), [])

    def test_dry_run_prints_actions_and_move_mode(self):
        result = ConfigAndCliTests().run_cli(complete_config())
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("点位运动方式：moveToPoint", result.stdout)
        self.assertIn("到位后：左夹爪打开", result.stdout)          # 右臂到接收点之后
        self.assertIn("到位后：右灵巧手闭合", result.stdout)        # 左臂撤退之后
        self.assertIn("到位后：无", result.stdout)


class ActionControllerTests(unittest.TestCase):
    def setUp(self):
        for name, value in (("HAND_START_WAIT_S", 0.02), ("HAND_ATTEMPT_WAIT_S", 0.05), ("HAND_MOTION_CHECK_S", 0.02),
                            ("HAND_RETRY_DELAYS_S", (0, 0, 0))):
            patcher = mock.patch.object(controller_module, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def make(self, gripper):
        controller = HuashuController(FakeClient(), gripper, [])
        controller.configure(fast_motion(), fast_hands())
        return controller

    def test_close_left_requires_raw_grasp(self):
        self.make(FakeGripper(close_grasp=1)).close_left()
        with self.assertRaises(MotionError):
            self.make(FakeGripper(close_grasp=0)).close_left()

    def test_left_open_refused_while_left_holds_and_right_is_empty(self):
        gripper = FakeGripper()
        gripper.grasp[2] = 1
        with self.assertRaises(MotionError):
            self.make(gripper).open_left()
        self.assertEqual(gripper.calls, [])   # 没有发出松开命令

    def test_left_open_allowed_at_receive_position_when_right_hand_is_open_and_empty(self):
        # 12-03 的交接顺序：右臂到接收位后左爪先松，右手这时还张开着、空着
        gripper = FakeGripper()
        gripper.grasp.update({1: 0, 2: 1})
        gripper.position = [0, 1, 255, 0]          # 右手全开
        controller = self.make(gripper)
        controller.mark_receive_ready()
        controller.open_left()
        self.assertEqual(gripper.calls, ["move:2:0"])

    def test_left_open_allowed_after_close_first(self):
        # 12-05 现场点位顺序：先闭合右手，再松左爪；闭合成功后不再要求右手张开
        gripper = FakeGripper()
        gripper.grasp.update({1: 0, 2: 1})
        gripper.position = [0, 1, 255, 0]
        controller = self.make(gripper)
        controller.mark_receive_ready()
        controller.close_right()
        controller.open_left()
        self.assertEqual(gripper.calls, ["close:1", "move:2:0"])

    def test_left_open_refused_at_receive_position_when_right_hand_is_not_ready(self):
        gripper = FakeGripper()
        gripper.grasp.update({1: 0, 2: 1})
        gripper.position = [0, 105, 255, 0]          # 没张开：仍然拒绝
        controller = self.make(gripper)
        controller.mark_receive_ready()
        with self.assertRaisesRegex(MotionError, "右手没准备好接"):
            controller.open_left()
        self.assertEqual(gripper.calls, [])

    def test_left_open_allowed_when_right_grasp_flag_is_stuck(self):
        # 12-05：手已全开（position=1）但 grasped 仍误报 1，不再拦住交接
        gripper = FakeGripper()
        gripper.grasp.update({1: 1, 2: 1})
        gripper.position = [0, 1, 255, 0]
        controller = self.make(gripper)
        controller.mark_receive_ready()
        controller.open_left()
        self.assertEqual(gripper.calls, ["move:2:0"])

    def test_receive_position_expires_as_soon_as_an_arm_moves(self):
        gripper = FakeGripper()
        gripper.grasp.update({1: 0, 2: 1})
        gripper.position = [0, 1, 255, 0]
        controller = HuashuController(FakeClient(arrive=True), gripper, [])
        controller.configure(fast_motion(), fast_hands())
        controller.mark_receive_ready()
        controller.movej("left", POINT, fast_motion())          # 左臂一撤退，"右臂在接收位"就不作数
        with self.assertRaisesRegex(MotionError, "拒绝松开左夹爪"):
            controller.open_left()
        self.assertEqual(gripper.calls, [])

    def test_receive_position_is_marked_only_after_the_right_arm_arrives(self):
        events = []
        controller = FakeController(events)
        Mission2(complete_config(), controller, FakeVision(events), MemoryLog()).run()
        self.assertEqual(controller.lifecycle.count(("receive_ready",)), 2)    # TAM、ZLPFC 各一次

    def test_left_open_allowed_when_right_holds_or_left_is_empty(self):
        gripper = FakeGripper()
        gripper.grasp.update({1: 1, 2: 1})
        self.make(gripper).open_left()
        self.assertEqual(gripper.calls, ["move:2:0"])
        gripper = FakeGripper()
        gripper.grasp[2] = 0
        self.make(gripper).open_left()
        self.assertEqual(gripper.calls, ["move:2:0"])

    def test_right_holding_tolerates_one_flaky_read(self):
        gripper = FakeGripper()
        gripper.grasp[2] = 1
        right_reads = iter([0, 1])
        original = gripper.get_grasped
        gripper.get_grasped = lambda channel: next(right_reads) if channel == 1 else original(channel)
        self.make(gripper).open_left()
        self.assertEqual(gripper.calls, ["move:2:0"])

    def test_act_dispatches_all_four_and_rejects_unknown(self):
        controller = self.make(FakeGripper(close_grasp=1))
        controller.act("left_gripper_close")
        controller.act("right_hand_open")
        controller.act("right_hand_close")
        controller.act("left_gripper_open")
        self.assertEqual(controller.gripper.calls, ["close:2", "open:1", "close:1", "move:2:0"])
        with self.assertRaises(MotionError):
            controller.act("left_gripper_explode")


class StartEnableTests(unittest.TestCase):
    """启动预检：没使能的臂照视觉程序 Remote.open() 的顺序上使能（有报警先 reset 再等 sysState=0），读回确认。"""

    def make(self, client, **hands):
        controller = HuashuController(client, FakeGripper(), [])
        controller.configure(fast_motion(), {**fast_hands(), **hands})
        return controller

    def test_both_enabled_sends_nothing(self):
        client = FakeClient()
        self.assertEqual(self.make(client).preflight(), [])
        self.assertFalse(any("setEn" in c or c == "reset()" for c in client.commands))

    def test_disabled_arm_is_enabled_without_reset_when_no_alarm(self):
        client = FakeClient()
        client.enabled[2] = 0                      # 线上 12-01 晚就是这个状态：左臂没使能、右臂使能着
        self.assertEqual(self.make(client).preflight(), ["left"])
        self.assertEqual(client.enabled, {1: 1, 2: 1})
        self.assertEqual(client.reset_calls, 0)
        self.assertIn("rob.mot.setEn(2,1)", client.commands)
        self.assertFalse(any("setEn(1" in c for c in client.commands))   # 已经使能的右臂不动

    def test_alarm_is_reset_first_and_waited_clear(self):
        client = FakeClient()
        client.enabled[1] = 0
        client.sys_state = -1
        self.assertEqual(self.make(client).preflight(), ["right"])
        self.assertEqual(client.reset_calls, 1)
        self.assertLess(client.commands.index("reset()"), client.commands.index("rob.mot.setEn(1,1)"))
        self.assertEqual(client.enabled, {1: 1, 2: 1})

    def test_alarm_is_cleared_even_when_both_arms_are_enabled(self):
        # 12-02 14:5x 线上：两臂使能着但 sysState=-1；不清的话第一步运动会被 _check_alarm 拒绝
        client = FakeClient()
        client.sys_state = -1
        self.assertEqual(self.make(client).preflight(), [])
        self.assertEqual((client.reset_calls, client.sys_state), (1, 0))
        self.assertFalse(any("setEn" in c for c in client.commands))

    def test_running_task_still_blocks_the_alarm_reset(self):
        client = FakeClient()
        client.sys_state = -1
        client.task_states["HSrobot_ExampleV3"] = 3
        controller = HuashuController(client, FakeGripper(), ["HSrobot_ExampleV3"])
        controller.configure(fast_motion(), fast_hands())
        with self.assertRaisesRegex(MotionError, "未安全退出"):
            controller.preflight()
        self.assertEqual(client.reset_calls, 0)

    def test_alarm_that_does_not_clear_refuses_before_enabling(self):
        client = FakeClient()
        client.enabled[2] = 0
        client.sys_state = -1
        client.reset_clears = False
        with mock.patch.object(controller_module, "ENABLE_ALARM_WAIT_S", 0.05):
            with self.assertRaisesRegex(MotionError, "报警未清除"):
                self.make(client).preflight()
        self.assertEqual(client.enabled[2], 0)
        self.assertFalse(any("setEn" in c for c in client.commands))

    def test_slow_enable_is_waited_for(self):
        client = FakeClient()
        client.enabled[2] = 0
        client.set_en_delay = 5                         # 12-02 14:04 线上：0.2 s 后读回还是 0，几秒后才是 1
        with mock.patch.object(controller_module, "ENABLE_SETTLE_S", 0):
            self.assertEqual(self.make(client).preflight(), ["left"])
        self.assertEqual(client.enabled, {1: 1, 2: 1})

    def test_enable_that_does_not_take_is_reported(self):
        client = FakeClient()
        client.enabled[2] = 0
        client.accept_set_en = False               # 指令返回 0，但臂一直没使能上
        with mock.patch.object(controller_module, "ENABLE_SETTLE_S", 0), \
                mock.patch.object(controller_module, "ENABLE_CONFIRM_WAIT_S", 0.05), \
                mock.patch.object(controller_module, "ENABLE_RETRY_DELAY_S", 0):
            with self.assertRaisesRegex(MotionError, "读回仍未使能"):
                self.make(client).preflight()
        self.assertEqual(client.commands.count("rob.mot.setEn(2,1)"), 2)      # 重来过一次才报错

    def test_enable_that_fails_once_is_retried_after_clearing_the_alarm(self):
        # 12-03 15:23 线上：第一次 setEn 被接受但没使能上、报警记录回来；隔几秒重来就上
        client = FakeClient()
        client.enabled[2] = 0
        client.set_en_fail_first.add(2)
        with mock.patch.object(controller_module, "ENABLE_SETTLE_S", 0), \
                mock.patch.object(controller_module, "ENABLE_CONFIRM_WAIT_S", 0.05), \
                mock.patch.object(controller_module, "ENABLE_RETRY_DELAY_S", 0):
            client.set_en_delay = 1                         # 第二次生效前报警记录回来，要再 reset
            self.assertEqual(self.make(client).preflight(), ["left"])
        self.assertEqual(client.enabled, {1: 1, 2: 1})
        self.assertEqual(client.commands.count("rob.mot.setEn(2,1)"), 2)

    def test_active_task_blocks_the_reset(self):
        client = FakeClient()
        client.enabled[2] = 0
        client.sys_state = -1
        client.task_states["mission2_left"] = 3      # 真正在运行的任务：不清、不 reset、不上使能
        controller = HuashuController(client, FakeGripper(), ["mission2_left"])
        controller.configure(fast_motion(), fast_hands())
        with self.assertRaisesRegex(MotionError, "未安全退出"):
            controller.preflight()
        self.assertEqual(client.reset_calls, 0)
        self.assertEqual(client.enabled[2], 0)
        self.assertFalse(any("nfsDeinit" in c for c in client.commands))


class HandStaleFlagTests(unittest.TestCase):
    """夹爪状态位卡在 4（动作中）：位置不再变、没夹东西时重发一次打开把它清回 2；真在动或夹着东西照旧拦。"""

    def make(self, positions=(199, 202), grasp=0, clear_after=None, channel=2, recover=True):
        gripper = StuckGripper(positions, grasp, clear_after, channel)
        gripper.recover = recover
        controller = HuashuController(FakeClient(), gripper, [])
        controller.configure(fast_motion(), fast_hands())
        return controller, gripper

    def test_stale_flag_is_cleared_by_reopening_at_start(self):
        # 12-03 07:45 / 15:3x 线上：视觉程序中途退出后左夹爪 status=4、位置在 199~202 之间跳、grasped=0，
        # 启动预检被"正在动作"拦住；手动发一次打开就回到 2
        controller, gripper = self.make()
        with mock.patch.object(controller_module, "HAND_MOVING_WAIT_S", 0.02):
            self.assertEqual(controller.preflight(), [])
        self.assertEqual(gripper.calls, ["move:2:0"])
        self.assertEqual((gripper.status[2], gripper.position[2]), (2, 0))

    def test_flag_that_clears_on_its_own_needs_no_command(self):
        controller, gripper = self.make(clear_after=4)
        with mock.patch.object(controller_module, "HAND_MOVING_WAIT_S", 0.5):
            controller.check_pick_preconditions()
        self.assertEqual(gripper.calls, [])

    def test_gripper_that_keeps_moving_still_blocks(self):
        controller, gripper = self.make(positions=tuple(range(0, 255, 17)))
        with mock.patch.object(controller_module, "HAND_MOVING_WAIT_S", 0.02):
            with self.assertRaisesRegex(MotionError, "夹爪通道 2 正在动作"):
                controller.check_pick_preconditions()
        self.assertEqual(gripper.calls, [])

    def test_stale_flag_with_grasp_reported_is_not_reopened(self):
        controller, gripper = self.make(grasp=1)
        with mock.patch.object(controller_module, "HAND_MOVING_WAIT_S", 0.02):
            with self.assertRaisesRegex(MotionError, "仍报告夹持"):
                controller.check_pick_preconditions()
        self.assertEqual(gripper.calls, [])

    def test_right_hand_flag_is_left_alone(self):
        controller, gripper = self.make(channel=1)
        with mock.patch.object(controller_module, "HAND_MOVING_WAIT_S", 0.02):
            with self.assertRaisesRegex(MotionError, "夹爪通道 1 正在动作"):
                controller.check_pick_preconditions()
        self.assertEqual(gripper.calls, [])

    def test_reopen_that_does_not_clear_the_flag_fails(self):
        controller, gripper = self.make(recover=False)
        with mock.patch.object(controller_module, "HAND_MOVING_WAIT_S", 0.02), \
                self.assertRaisesRegex(MotionError, "确认超时"):
            controller.check_pick_preconditions()
        self.assertEqual(gripper.calls, ["move:2:0"])


class IgnoreRightHandTests(unittest.TestCase):
    """hands.ignore_right_hand 调试开关：右手链路不通时跳过右手。"""

    def make(self, gripper, enabled=True):
        controller = HuashuController(FakeClient(), gripper, [])
        controller.configure(fast_motion(), {**fast_hands(), "ignore_right_hand": enabled})
        return controller

    def test_config_validation_and_default(self):
        absent = complete_config()
        del absent["hands"]["ignore_right_hand"]
        self.assertFalse(normalize_config(absent)["hands"]["ignore_right_hand"])   # 没写就是关
        self.assertFalse("ignore_right_hand" in absent["hands"])                   # 规范化不改原配置
        bad = complete_config()
        bad["hands"]["ignore_right_hand"] = "yes"
        self.assertTrue(any("ignore_right_hand" in e for e in validate_config(bad, for_execute=False)))

    def test_pick_preconditions_skip_the_right_hand_only_when_enabled(self):
        gripper = FakeGripper()
        gripper.grasp[1] = -1                     # 右手链路无数据
        with self.assertRaisesRegex(MotionError, "链路/通道异常"):
            self.make(gripper, enabled=False).check_pick_preconditions()
        self.make(gripper).check_pick_preconditions()
        self.assertEqual(gripper.calls, [])

    def test_right_hand_actions_are_skipped_left_ones_still_run(self):
        gripper = FakeGripper()
        controller = self.make(gripper)
        self.assertEqual(controller.act("right_hand_close"), {"skipped": "right_hand_close", "reason": "ignore_right_hand"})
        self.assertEqual(controller.act("right_hand_open")["skipped"], "right_hand_open")
        self.assertEqual(gripper.calls, [])
        self.assertIsNone(controller.act("left_gripper_open"))
        self.assertEqual(gripper.calls, ["move:2:0"])
        with self.assertRaisesRegex(MotionError, "未知动作"):
            controller.act("right_hand_explode")

    def test_left_open_proceeds_without_right_confirmation(self):
        gripper = FakeGripper()
        gripper.grasp.update({1: -1, 2: 1})       # 左爪夹着，右手链路无数据
        with self.assertRaises(MotionError):
            self.make(gripper, enabled=False).open_left()
        self.assertEqual(gripper.calls, [])
        self.make(gripper).open_left()
        self.assertEqual(gripper.calls, ["move:2:0"])

    def test_stage_log_records_results_including_skipped_actions(self):
        log = MemoryLog()
        mission = Mission2(complete_config(), FakeController([]), FakeVision([]), log)
        mission._stage("tam.act.x", lambda: {"skipped": "right_hand_close", "reason": "ignore_right_hand"})
        mission._stage("tam.move.x", lambda: [1.0] * 7)
        mission._stage("tam.plain", lambda: None)
        oks = [fields for event, fields in log.rows if event == "stage_ok"]
        self.assertEqual(oks[0]["result"], {"skipped": "right_hand_close", "reason": "ignore_right_hand"})
        self.assertEqual(oks[1]["result"], [1.0] * 7)
        self.assertNotIn("result", oks[2])

    def test_dry_run_print_says_the_right_hand_is_ignored(self):
        import io
        from contextlib import redirect_stdout
        from mission2.orchestrator import print_plan
        config = complete_config()
        config["vision_root"] = str(ROOT)
        config["hands"]["ignore_right_hand"] = True
        out = io.StringIO()
        with redirect_stdout(out):
            print_plan(config)
        self.assertIn("右手：按配置忽略", out.getvalue())


class RightHandOpenTests(unittest.TestCase):
    """右手张开：指令入队后先等状态位变成 4（真的开始动）再等空闲、没夹东西；任务是第一步就做这件事。"""

    def make(self, gripper, **hands):
        controller = HuashuController(FakeClient(), gripper, [])
        controller.configure(fast_motion(), {**fast_hands(), **hands})
        return controller

    def setUp(self):
        for name, value in (("HAND_START_WAIT_S", 0.02), ("HAND_ATTEMPT_WAIT_S", 0.05), ("HAND_MOTION_CHECK_S", 0.02),
                            ("HAND_RETRY_DELAYS_S", (0, 0, 0))):
            patcher = mock.patch.object(controller_module, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_open_succeeds_when_position_is_open_but_grasp_flag_is_stuck(self):
        # 12-05 线上：手明明张开，position=1，grasped 仍是 1；张开只看位置
        gripper = FakeGripper()
        gripper.position[1] = 1
        gripper.grasp[1] = 1
        self.make(gripper).open_right()
        self.assertEqual(gripper.calls, ["open:1"])

    def test_open_waits_for_motion_to_start_then_idle(self):
        gripper = StuckGripper((105, 105), grasp=1, clear_after=6, channel=1)   # 前 6 次读数是「动作中」
        with mock.patch.object(controller_module, "HAND_START_WAIT_S", 0.5), \
                mock.patch.object(controller_module, "HAND_ATTEMPT_WAIT_S", 0.3):
            self.make(gripper).open_right()
        self.assertLessEqual(len(gripper.calls), 2)          # 机器负载高时第一次等不够会重发一次
        self.assertEqual(set(gripper.calls), {"open:1"})
        self.assertEqual((gripper.status[1], gripper.grasp[1]), (2, 0))

    def test_open_that_does_not_reach_the_open_position_is_resent(self):
        # 12-03 16:57 线上：张开指令发了两次手都没动——核对 position，不到全开就重发，三次不行报错
        gripper = StuckGripper((105, 105), grasp=0, clear_after=3, channel=1)
        gripper.opens_after_idle = False                 # 回到空闲，但 position 停在 105
        with self.assertRaisesRegex(MotionError, "20 次后 position 仍是 105"):
            self.make(gripper).open_right()
        self.assertEqual(gripper.calls, ["open:1"] * 20)

    def test_open_is_resent_only_until_it_opens(self):
        calls = []

        class OpensOnSecond(FakeGripper):
            def __init__(self):
                super().__init__()
                self.position[1] = 105               # 一开始没收拢

            def open(self, channel):
                calls.append("open")
                return super().open(channel) if len(calls) >= 2 else True     # 第一次：指令没执行

        self.make(OpensOnSecond()).open_right()
        self.assertEqual(calls, ["open", "open"])

    def test_open_fails_when_the_hand_stays_busy_or_keeps_grasping(self):
        for grasp in (1, -1):
            with self.subTest(grasp=grasp):
                gripper = StuckGripper((105, 105), grasp=grasp, clear_after=None, channel=1)   # 一直是 4
                with self.assertRaises(MotionError):
                    self.make(gripper).open_right()

    def test_a_lost_command_is_given_up_early_instead_of_waiting_the_full_attempt(self):
        # 17:20 线上：闭合指令丢了，等满 3 s 才重发，物体从张开的手里滚走了。手指一点没动就该早点评定这条丢了
        gripper = StuckGripper((105, 105), grasp=0, clear_after=2, channel=1)
        gripper.opens_after_idle = False
        t0 = time.monotonic()
        with mock.patch.object(controller_module, "HAND_ATTEMPT_WAIT_S", 0.5), \
                mock.patch.object(controller_module, "HAND_MOTION_CHECK_S", 0.05):
            with self.assertRaises(MotionError):
                self.make(gripper).open_right()
        self.assertLess(time.monotonic() - t0, 2.5)      # 20 次尝试都在 0.05 s 就判定丢了，不等满 0.5 s

    def test_open_uses_the_configured_pose(self):
        gripper = FakeGripper()
        self.make(gripper, right_open_pose=[255] * 6).open_right()
        self.assertEqual(gripper.calls, ["gesture:1:[255, 255, 255, 255, 255, 255]"])

    def test_open_is_the_first_stage_before_any_arm_moves(self):
        config = complete_config()
        events, log = [], MemoryLog()
        mission = Mission2(config, FakeController(events), FakeVision(events), log)
        mission.run()
        self.assertEqual(events[:2], ["open_right", "move:left"])        # 右手张开在左臂动之前
        self.assertEqual([f["stage"] for e, f in log.rows if e == "stage_start"][:2],
                         ["start.open_right_hand", "start.move.left_start_path[0]"])

    def test_reported_grasp_does_not_block_the_right_hand_at_start(self):
        # 12-05 用户现场要求：右手 grasped=1 可能误报，只提示，不拦截；仍允许张开并核对
        gripper = FakeGripper()
        gripper.position = [0, 128, 3, 0]      # 右手收拢位、左爪全开
        gripper.grasp[1] = 1
        with mock.patch.object(controller_module, "HAND_START_WAIT_S", 0.5):
            self.make(gripper).check_pick_preconditions(require_right_open=True)
        self.assertEqual(gripper.calls, ["open:1"])

    def test_reported_grasp_still_blocks_the_left_gripper(self):
        gripper = FakeGripper()
        gripper.position = [0, 1, 3, 0]        # 右手已全开
        gripper.grasp[2] = 1                   # 左爪仍报告夹持：这条保险保留
        with self.assertRaisesRegex(MotionError, "夹爪通道 2 当前仍报告夹持"):
            self.make(gripper).check_pick_preconditions()
        self.assertEqual(gripper.calls, [])

    def test_object_preflight_opens_a_hand_that_is_not_open_and_checks_position(self):
        # 12-03 线上：右手没收拢时 position 读 105，全开读 1。交接前没张开就先张开再核对
        gripper = StuckGripper((105, 105), grasp=0, clear_after=4, channel=1)   # 张开后状态位 4 → 2
        def opened(channel):
            gripper.recover = True
            gripper.status[channel] = 2
            gripper.position[channel] = 1
            gripper.grasp[channel] = 0
            return True
        gripper.open = lambda channel: gripper.calls.append(f"open:{channel}") or opened(channel)
        with mock.patch.object(controller_module, "HAND_START_WAIT_S", 0.5):
            self.make(gripper).check_pick_preconditions(require_right_open=True)
        self.assertEqual(gripper.calls, ["open:1"])

    def test_object_preflight_refuses_when_the_hand_still_is_not_open(self):
        gripper = StuckGripper((105, 105), grasp=0, clear_after=4, channel=1)
        gripper.opens_after_idle = False     # 指令被接受、状态位回空闲，但 position 还是停在 105
        gripper.open = lambda channel: gripper.calls.append(f"open:{channel}") or True
        gripper.recover = False
        with self.assertRaisesRegex(MotionError, "右手张开 20 次后"):
            self.make(gripper).check_pick_preconditions(require_right_open=True)
        self.assertEqual(gripper.calls, ["open:1"] * 20)

    def test_start_preflight_does_not_require_the_hand_to_be_open(self):
        # 启动预检在"先张开右手"那一步之前：那时手可以还没张开（任务第一步会张开它）
        gripper = StuckGripper((105, 105), grasp=0, clear_after=None, channel=1)
        gripper.status[1] = 2                 # 空闲、没夹东西、但没收拢
        controller = self.make(gripper)
        with mock.patch.object(controller_module, "HAND_START_WAIT_S", 0.02):
            controller.check_pick_preconditions()
        self.assertEqual(gripper.calls, [])

    def test_object_preflight_passes_when_the_hand_is_already_open(self):
        gripper = FakeGripper()
        gripper.position = [0, 1, 3, 0]        # 右手全开、左爪全开
        self.make(gripper).check_pick_preconditions(require_right_open=True)
        self.assertEqual(gripper.calls, [])

    def test_object_preflight_never_touches_the_hand_when_ignoring_right(self):
        gripper = StuckGripper((105, 105), grasp=-1, clear_after=None, channel=1)   # 右手链路无数据
        self.make(gripper, ignore_right_hand=True).check_pick_preconditions(require_right_open=True)
        self.assertEqual(gripper.calls, [])

    def test_mission_asks_for_an_open_hand_before_each_object(self):
        controller = FakeController([])
        Mission2(complete_config(), controller, FakeVision([]), MemoryLog()).run()
        self.assertEqual(controller.require_right_open, [True, True])    # TAM、ZLPFC 各一次

    def test_stage_is_skipped_when_the_right_hand_is_ignored(self):
        # 忽略右手是调试开关：动作不发，但这一步照旧出现在阶段表里（日志记 skipped）
        gripper = FakeGripper()
        gripper.grasp[1] = -1                     # 右手链路无数据
        controller = HuashuController(FakeClient(), gripper, [])
        controller.configure(fast_motion(), {**fast_hands(), "ignore_right_hand": True})
        log = MemoryLog()
        mission = Mission2({**complete_config(), "hands": {**complete_config()["hands"], "ignore_right_hand": True}},
                           controller, FakeVision([]), log)
        mission._open_right_hand_at_start()
        self.assertEqual(gripper.calls, [])
        result = next(f for e, f in log.rows if e == "stage_ok")
        self.assertEqual((result["stage"], result["result"]),
                         ("start.open_right_hand", {"skipped": "right_hand_open", "reason": "ignore_right_hand"}))


class NfsJMoveTests(unittest.TestCase):
    """nfs_j 模式：技能任务的开关顺序、J 指令的写法、到位判断仍靠关节反馈。"""

    def make(self, client, mode="nfs_j", speed=40):
        controller = HuashuController(client, None, ["HSrobot_ExampleV3"])
        controller.configure(dict(fast_motion(), move_mode=mode, speed_pct=speed), fast_hands())
        return controller

    def test_j_instruction_follows_the_manual_syntax(self):
        self.assertEqual(
            build_j_instruction("left", [1, 2, 3, 4, 452.99, 6, 77], 50),
            "J {2,[1.0000,2.0000,3.0000,4.0000,92.9900,6.0000,77.0000,0.0000,0.0000]} VEL=50%")
        self.assertTrue(build_j_instruction("right", POINT, 20).startswith("J {1,["))
        for bad in (0, 101, True, 12.5):
            with self.subTest(speed=bad), self.assertRaises(ValueError):
                build_j_instruction("left", POINT, bad)

    def test_begin_opens_both_tasks_and_finish_closes_them(self):
        client = FakeClient(arrive=True)
        controller = self.make(client)
        with mock.patch.object(controller_module, "NFS_INIT_DELAY_S", 0):
            controller.begin_trajectory()
            controller.finish_trajectory()
        self.assertEqual([c for c in client.commands if c.startswith("rob.executor")], [
            'rob.executor.nfsDeinit("mission2_left")', 'rob.executor.nfsInit("mission2_left","2")',
            'rob.executor.getState("mission2_left")', 'rob.executor.nfsStart("mission2_left")',
            'rob.executor.nfsDeinit("mission2_right")', 'rob.executor.nfsInit("mission2_right","1")',
            'rob.executor.getState("mission2_right")', 'rob.executor.nfsStart("mission2_right")',
            'rob.executor.nfsStop("mission2_left")', 'rob.executor.nfsDeinit("mission2_left")',
            'rob.executor.nfsStop("mission2_right")', 'rob.executor.nfsDeinit("mission2_right")'])
        self.assertFalse(any(c.startswith("reset") for c in client.commands))   # 不做控制器级 reset
        self.assertFalse(any("setEn" in c for c in client.commands))            # 也不上使能

    def test_begin_can_open_only_the_left_task(self):
        client = FakeClient(arrive=True)
        controller = self.make(client)
        with mock.patch.object(controller_module, "NFS_INIT_DELAY_S", 0):
            controller.begin_trajectory(arms=("left",))
            controller.finish_trajectory()
        self.assertEqual([c for c in client.commands if c.startswith("rob.executor")], [
            'rob.executor.nfsDeinit("mission2_left")', 'rob.executor.nfsInit("mission2_left","2")',
            'rob.executor.getState("mission2_left")', 'rob.executor.nfsStart("mission2_left")',
            'rob.executor.nfsStop("mission2_left")', 'rob.executor.nfsDeinit("mission2_left")'])

    def test_j_target_takes_the_nearest_equivalent_turn(self):
        # 12-03 早上：左臂 J1 的多圈坐标是 −432°，J 指令直接发 −78° 会让基座朝一个方向转 354°
        self.assertEqual(nearest_turn([-78.062, 38.573, 0, 0, 0, 0, -170.6], [-432.4, 40, 0, 0, 0, 0, 180.0]),
                         [-438.062, 38.573, 0, 0, 0, 0, 189.4])        # J1 只转 −5.7°；J7 取 +9.° 那一侧
        client = FakeClient(arrive=True)
        client.joints = [-432.4, 40, 0, 0, 0, 0, 180.0, 0, 0]
        controller = self.make(client)
        with mock.patch.object(controller_module, "NFS_INIT_DELAY_S", 0):
            result = controller.movej("left", [-78.062, 38.573, 0, 0, 0, 0, 189.4], controller._motion)
        self.assertTrue(client.frames[0].startswith(
            '#0:rob.executor.nfsAddIns("mission2_left","J {2,[-438.0620,38.5730,0.0000,0.0000,0.0000,0.0000,189.4000,0.0000,0.0000]} VEL=40%'),
            client.frames[0])
        self.assertEqual(result[0], -438.062)                   # 到位判断按最短圆周差算，多圈坐标照样算到位

    def test_movej_sends_j_and_waits_for_real_feedback(self):
        client = FakeClient(arrive=False)
        controller = self.make(client, speed=40)
        with mock.patch.object(controller_module, "NFS_INIT_DELAY_S", 0), self.assertRaises(MotionError):
            controller.movej("left", POINT, controller._motion)
        frame = client.frames[0]
        self.assertTrue(frame.startswith('#0:rob.executor.nfsAddIns("mission2_left","J {2,['), frame)
        self.assertTrue(frame.endswith('VEL=40%")%'), frame)
        self.assertIn("rob.mot.stopMove(2)", client.commands)
        self.assertFalse(any(c.startswith("rob.mot.moveToPoint") for c in client.commands))

    def test_movej_arrives_without_stop(self):
        client = FakeClient(arrive=True)
        controller = self.make(client)
        with mock.patch.object(controller_module, "NFS_INIT_DELAY_S", 0):
            result = controller.movej("right", POINT, controller._motion)
        self.assertEqual(result[6], 77)
        self.assertIn('rob.executor.nfsInit("mission2_right","1")', client.commands)
        self.assertFalse(any(c.startswith("rob.mot.stopMove") for c in client.commands))

    def test_rejected_j_instruction_stops_own_arm(self):
        client = FakeClient(arrive=True)
        client._replies = ["^0:0$"]
        controller = self.make(client)
        with mock.patch.object(controller_module, "NFS_INIT_DELAY_S", 0), self.assertRaises(MotionError):
            controller.movej("left", POINT, controller._motion)
        self.assertIn("rob.mot.stopMove(2)", client.commands)
        self.assertNotIn("rob.mot.stopMove(1)", client.commands)

    def test_mismatched_frame_id_is_an_error(self):
        client = FakeClient(arrive=True)
        client._replies = ["^7:1$"]
        controller = self.make(client)
        with mock.patch.object(controller_module, "NFS_INIT_DELAY_S", 0), self.assertRaises(MotionError):
            controller.movej("left", POINT, controller._motion)

    def test_move_to_point_mode_never_touches_nfs(self):
        client = FakeClient(arrive=True)
        controller = self.make(client, mode="moveToPoint")
        controller.begin_trajectory()
        controller.movej("left", POINT, controller._motion)
        controller.finish_trajectory()
        self.assertEqual(client.frames, [])
        # 只有预检照常查已知任务的状态，没有任何技能任务操作
        self.assertTrue(all(c.startswith("rob.executor.getState") for c in client.commands if c.startswith("rob.executor")))
        self.assertTrue(any(c.startswith("rob.mot.moveToPoint") for c in client.commands))


class VerifyJMoveTests(unittest.TestCase):
    """verify_j_move.py：只打印计划的默认模式、角度上限、J 指令写法。"""

    def run_cli(self, *extra):
        return subprocess.run([sys.executable, str(MISSION_DIR / "verify_j_move.py"), *extra],
                              cwd=ROOT, capture_output=True, text=True, timeout=10)

    def test_rounds_move_away_and_back_within_the_angle_cap(self):
        rounds = verify_j_move.build_rounds([10, 20, 30, 40, 50, 60, 70], 1, 2, [20, 50])
        self.assertEqual(rounds[0]["away"][0], 12)
        self.assertEqual(rounds[0]["back"], [10, 20, 30, 40, 50, 60, 70])
        self.assertEqual([r["vel"] for r in rounds], [20, 50])
        for bad in ({"axis": 0}, {"axis": 8}, {"deg": 0}, {"deg": 5.1}, {"deg": -1}):
            with self.subTest(bad), self.assertRaises(ValueError):
                verify_j_move.build_rounds([0] * 7, bad.get("axis", 1), bad.get("deg", 2), [20])
        for vels in ([], [0], [101], [True], [12.5]):
            with self.subTest(vels=vels), self.assertRaises(ValueError):
                verify_j_move.build_rounds([0] * 7, 1, 2, vels)

    def test_default_mode_only_prints_and_needs_no_hardware(self):
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("J {2,[2.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000]} VEL=20%", result.stdout)
        self.assertIn("[DRY-RUN]", result.stdout)
        bare = self.run_cli("--arm", "right", "--suffix", "")
        self.assertEqual(bare.returncode, 0, bare.stderr)
        self.assertIn("J {1,[2.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000,0.0000]} VEL=20\n", bare.stdout)
        self.assertNotIn("} VEL=20%\n", bare.stdout)
        self.assertEqual(self.run_cli("--deg", "10").returncode, 2)

    def test_execute_branch_receives_parsed_vels(self):
        # 12-03 真机第一次 --execute：execute 拿到的是原始字符串 "20,50"，在连控制器前就退出了
        with mock.patch.object(sys, "argv", ["verify_j_move.py", "--execute", "--vels", "20,50"]), \
                mock.patch.object(verify_j_move, "execute", return_value=0) as execute:
            self.assertEqual(verify_j_move.main(), 0)
        self.assertEqual(execute.call_args.args[0].vels, [20, 50])

    def test_timing_wrapper_does_not_recurse(self):
        # 12-03 真机第一次 --execute：包装函数替换后从 controller 上取到自己，无限递归，J 指令没发出去
        client = FakeClient(arrive=True)
        controller = HuashuController(client, None, [])
        controller.configure(dict(fast_motion(), move_mode="nfs_j", speed_pct=20), fast_hands())
        timing = verify_j_move.TimingController(controller)
        timing.install()
        with mock.patch.object(controller_module, "NFS_INIT_DELAY_S", 0):
            result = controller.movej("left", [2, 0, 0, 0, 0, 0, 0], controller._motion)
        self.assertEqual(result[0], 2)
        stats = timing.finish()
        self.assertIn("move_s", stats)                  # FakeClient 瞬间到位，采样多少不重要
        self.assertIn('rob.executor.nfsInit("mission2_left","2")', client.commands)

    def test_return_to_target_is_parsed_and_capped(self):
        target = verify_j_move.parse_return_to("-53.118, 62.105, -21.319, 104.382, 124.47, 90.576, -86.754")
        self.assertEqual(len(target), 7)
        verify_j_move.check_return_within_cap([-51.287, 62, -21, 104, 124, 90, -86], target)   # 1.8°，可以
        with self.assertRaisesRegex(ValueError, "J1"):
            verify_j_move.check_return_within_cap([-40.0] + target[1:], target)
        for bad in ("1,2,3", "1,2,3,4,5,6,x", "1,2,3,4,5,6,nan"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                verify_j_move.parse_return_to(bad)

    def test_cli_passes_parsed_return_to(self):
        with mock.patch.object(sys, "argv", ["verify_j_move.py", "--execute", "--vels", "50",
                                             "--return-to=-53.1,62.1,-21.3,104.4,124.5,90.6,-86.8"]), \
                mock.patch.object(verify_j_move, "execute", return_value=0) as execute:
            self.assertEqual(verify_j_move.main(), 0)
        self.assertEqual(execute.call_args.args[0].return_to[0], -53.1)

    def test_raw_frame_holds_the_client_lock(self):
        # 12-03 真机：采样线程的 getJntData 应答被 J 指令这帧读走，回程被误判失败
        client = FakeClient(arrive=True)
        seen = []
        original_read = client._read_response
        client._read_response = lambda: (seen.append(client._lock.locked()), original_read())[1]
        controller = HuashuController(client, None, [])
        controller.configure(dict(fast_motion(), move_mode="nfs_j", speed_pct=20), fast_hands())
        with mock.patch.object(controller_module, "NFS_INIT_DELAY_S", 0):
            controller.movej("left", [2, 0, 0, 0, 0, 0, 0], controller._motion)
        self.assertEqual(seen, [True])


class VerifyMovejTests(unittest.TestCase):
    """verify_movej.py：moveToPoint 关节模式的实测脚本——参数上限、只打印的默认模式、从采样里读出起步延迟和先后顺序。"""

    def run_cli(self, *extra):
        return subprocess.run([sys.executable, str(MISSION_DIR / "verify_movej.py"), *extra],
                              cwd=ROOT, capture_output=True, text=True, timeout=10)

    def test_target_adds_deg_to_chosen_axes_and_caps_the_angle(self):
        target = verify_movej.build_target([10, 20, 30, 40, 50, 60, 70], [1, 2, 7], 2)
        self.assertEqual(target, [12, 22, 30, 40, 50, 60, 72])
        for axes, deg in (([], 2), ([0], 2), ([8], 2), ([1, 1], 2), ([1], 0), ([1], -1), ([1], 3.5)):
            with self.subTest(axes=axes, deg=deg), self.assertRaises(ValueError):
                verify_movej.build_target([0] * 7, axes, deg)

    def test_default_mode_only_prints_and_needs_no_hardware(self):
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("给 J1、J2、J7 各加 2°", result.stdout)
        self.assertIn("[DRY-RUN]", result.stdout)
        self.assertEqual(self.run_cli("--axes", "9").returncode, 2)
        self.assertEqual(self.run_cli("--deg", "10").returncode, 2)
        self.assertEqual(self.run_cli("--seconds", "2").returncode, 2)

    def test_execute_branch_receives_parsed_axes(self):
        # 12-02 第一次真跑：execute 拿到的是原始字符串 "1,2,7"，在动臂前就退出了
        with mock.patch.object(sys, "argv", ["verify_movej.py", "--execute", "--prepare", "--axes", "1,2,7"]), \
                mock.patch.object(verify_movej, "execute", return_value=0) as execute:
            self.assertEqual(verify_movej.main(), 0)
        args = execute.call_args.args[0]
        self.assertEqual((args.axes, args.deg, args.execute, args.prepare), ([1, 2, 7], 2.0, True, True))

    def test_analyze_reports_start_delay_order_and_speed(self):
        # 指令发出后 3 s 没动，然后 J7 用 0.2 s 转完 2°，停 0.3 s，J1 再用 0.4 s 转完 2°；J2 和其余轴不动
        base = [0.0] * 7
        samples = []
        for step in range(0, 81):                       # 0.1 s 一格，共 8 s
            t = step / 10
            q = list(base)
            q[6] = 2.0 * min(max((t - 3.0) / 0.2, 0.0), 1.0)
            q[0] = 2.0 * min(max((t - 3.5) / 0.4, 0.0), 1.0)
            samples.append((100.0 + t, q))
        report = verify_movej.analyze(samples, base, 100.0)
        self.assertEqual(report["J7"], {"moved": True, "start_s": 3.1, "end_s": 3.2, "mean_deg_s": 20.0,
                                        "peak_deg_s": 10.0, "change_deg": 2.0})
        self.assertEqual((report["J1"]["start_s"], report["J1"]["end_s"], report["J1"]["mean_deg_s"]), (3.6, 3.9, 6.7))
        self.assertFalse(report["J2"]["moved"])
        self.assertFalse(report["J3"]["moved"])
        lines = verify_movej.summarize(report, [1, 2, 7])
        self.assertIn("第一个轴动起来：指令发出后 3.10 s", lines[0])
        self.assertTrue(lines[-1].startswith("   指定的轴依次起步：J7 → J1"))
        self.assertIn("没动的轴：J2、J3", [line for line in lines if "没动的轴" in line][0])

    def test_simultaneous_axes_are_told_apart_from_sequential_ones(self):
        base = [0.0] * 7
        samples = [(100.0 + s / 10, [1.0 * s / 10] * 7) for s in range(11)]   # 七个轴同时 10°/s
        lines = verify_movej.summarize(verify_movej.analyze(samples, base, 100.0), [1, 2, 7])
        self.assertIn("同时起步（相差 0.00 s）", lines[-1])
        self.assertEqual(verify_movej.summarize(verify_movej.analyze([(100.0, base), (101.0, base)], base, 100.0), [1]),
                         ["   没有任何轴动。"])

    def test_recorder_logs_polls_and_stamps_the_move_command(self):
        client = FakeClient()
        controller = HuashuController(client, FakeGripper(), [])
        recorder = verify_movej.Recorder(controller)
        recorder.install()
        try:
            controller.read_joints("right")
            self.assertEqual(recorder.samples, [])                 # 只记左臂
            controller.read_joints("left")
            controller.client.command("sysState()")
            self.assertIsNone(recorder.t_cmd)                      # 别的指令不算
            fake_t = time.monotonic() + 5.0
            with mock.patch.object(verify_movej.time, "monotonic", return_value=fake_t):
                controller.client.command(build_movej_command("left", [0.0] * 7))
                controller.read_joints("left")
            t0, base = recorder.timing()
            self.assertEqual((t0, base), (fake_t, client.joints[:7]))
        finally:
            recorder.restore()
        controller.read_joints("left")
        self.assertEqual(len(recorder.samples), 2)                 # restore 之后不再记


class SkipMissingTests(unittest.TestCase):
    """skip_missing：每段视觉前先只拍照检查，没检出的那段和它的交接轨迹记成跳过、任务继续；检查通过后真跑失败照旧停机。"""

    def run_mission(self, **vision_kwargs):
        config = complete_config()
        config["skip_missing"] = True
        events, log = [], MemoryLog()
        controller = FakeController(events)
        vision = FakeVision(events, **vision_kwargs)
        return Mission2(config, controller, vision, log), vision, log

    def stages(self, log, event):
        return [fields["stage"] for name, fields in log.rows if name == event]

    def test_missing_objects_are_skipped_and_the_rest_runs(self):
        mission, vision, log = self.run_mission(missing=("terminals", "capacitors", "tam"))
        mission.run()
        self.assertEqual(vision.prechecks, ["terminals", "capacitors", "tam", "zlpfc"])
        for name in ("terminals", "capacitors", "tam"):
            self.assertNotIn(f"vision:{name}", vision.events)
        self.assertIn("vision:zlpfc", vision.events)
        skipped = self.stages(log, "stage_skipped")
        self.assertEqual(skipped[:3], ["terminals_to_blue", "capacitors_to_orange", "tam.pick_lift_60mm"])
        tam_rest = [s for s in expected_stages(mission.config) if s.startswith(("tam.move.", "tam.act."))]
        self.assertEqual(skipped[3:], tam_rest)           # TAM 一整段交接都记成跳过
        started = self.stages(log, "stage_start")
        self.assertFalse(any(s.startswith(("tam.move.", "tam.act.")) for s in started))
        self.assertTrue(any(s.startswith("zlpfc.move.") for s in started))
        self.assertIn(("mission_complete", {}), log.rows)
        # 跳过的原因取只拍照输出的最后一行；日志里还留了整个检查的尾部
        reason = next(f["reason"] for e, f in log.rows if e == "stage_skipped" and f["stage"] == "tam.pick_lift_60mm")
        self.assertEqual(reason, "tam抓取抬升停止：未检出目标")
        pre = next(f for e, f in log.rows if e == "vision_precheck" and f["task"] == "tam")
        self.assertEqual((pre["returncode"], pre["tail"][-1]), (1, "tam抓取抬升停止：未检出目标"))

    def test_switch_off_never_prechecks_and_still_stops(self):
        for config in (complete_config(), {k: v for k, v in complete_config().items() if k != "skip_missing"}):
            events = []
            vision = FakeVision(events, fail_at="tam")
            with self.subTest(keys=sorted(k for k in config if k == "skip_missing")), self.assertRaises(VisionStepError):
                Mission2(config, FakeController(events), vision, MemoryLog()).run()
            self.assertEqual(vision.prechecks, [])

    def test_camera_error_in_precheck_stops_instead_of_skipping(self):
        # 12-03：同事的采集服务占着腕部相机时，只拍照检查报 OBError 退出——这是故障不是缺件
        mission, vision, log = self.run_mission(camera_broken=("terminals",))
        with self.assertRaisesRegex(VisionStepError, "只拍照检查出错了"):
            mission.run()
        self.assertEqual(self.stages(log, "stage_skipped"), [])
        self.assertIn("mission_abort", [e for e, _ in log.rows])

    def test_execute_failure_after_a_passing_precheck_still_stops(self):
        mission, vision, log = self.run_mission(fail_at="tam")
        with self.assertRaises(VisionStepError):
            mission.run()
        self.assertEqual(vision.prechecks, ["terminals", "capacitors", "tam"])
        self.assertEqual(self.stages(log, "stage_skipped"), [])
        self.assertIn(("mission_abort", {"error": "VisionStepError: tam failed"}), log.rows)

    def test_precheck_runtime_error_stops_the_mission(self):
        mission, vision, log = self.run_mission(precheck_error="capacitors")
        with self.assertRaises(VisionStepError):
            mission.run()
        self.assertEqual(vision.prechecks, ["terminals", "capacitors"])
        self.assertEqual(self.stages(log, "stage_skipped"), [])

    def test_planning_stop_during_execute_is_skipped_too(self):
        # 12-03 15:28 线上：只拍照检查过了，真跑到矩形电容那一步才因抓取几何不过退出——
        # 东西没夹起来，这段和 TAM 的交接都没有意义，记成跳过往下走
        film_stop = "电容批次停止：抓取几何未通过：['所选方向线索不可用：silhouette']"
        mission, vision, log = self.run_mission(
            execute_tail={"capacitors": ["2/5 独立参考几何与状态兼容检查", "已选择side模板", film_stop],
                          "tam": ["TAM抓取抬升停止：未检出目标"]})
        mission.run()
        self.assertIn("vision:capacitors", vision.events)
        self.assertIn("vision:zlpfc", vision.events)
        skipped = self.stages(log, "stage_skipped")
        self.assertEqual(skipped[0], "capacitors_to_orange")
        tam_rest = [s for s in expected_stages(mission.config) if s.startswith(("tam.move.", "tam.act."))]
        self.assertEqual(skipped[1:], ["tam.pick_lift_60mm", *tam_rest])
        reasons = {fields["stage"]: fields["reason"] for name, fields in log.rows if name == "stage_skipped"}
        self.assertEqual(reasons["capacitors_to_orange"], f"视觉程序自己停了（规划类问题，东西没夹起来）：{film_stop}")
        self.assertIn("TAM没抓起来", reasons["tam.move.left_handoff_path[0]"])
        # 跳过的段不能同时记成完成；TAM 的交接轨迹一步都没起
        done = self.stages(log, "stage_ok")
        self.assertFalse(set(done) & {"capacitors_to_orange", "tam.pick_lift_60mm", *tam_rest})
        self.assertFalse(set(self.stages(log, "stage_start")) & set(tam_rest))
        self.assertIn(("mission_complete", {}), log.rows)

    def test_other_execute_failures_still_stop(self):
        for tail in (["TAM抓取抬升停止：左臂 MOVEJ 到位超时；目标=[1, 2, 3]"],       # 运动故障：不是规划问题
                     ["Traceback (most recent call last):", "RuntimeError: boom"],   # 程序崩了
                     ["1/3 采集头部相机RGB-D", "OBError: uvc_open failed: -6"]):     # 相机故障
            with self.subTest(tail=tail[-1]):
                mission, vision, log = self.run_mission(execute_tail={"tam": tail})
                with self.assertRaises(VisionStepError):
                    mission.run()
                self.assertEqual(self.stages(log, "stage_skipped"), [])
                self.assertIn("mission_abort", [e for e, _ in log.rows])

    def test_planning_stop_is_not_skipped_when_switch_is_off(self):
        config = complete_config()
        events = []
        vision = FakeVision(events, execute_tail={"tam": ["TAM抓取抬升停止：未检出目标"]})
        with self.assertRaises(VisionStepError):
            Mission2(config, FakeController(events), vision, MemoryLog()).run()

    def test_planning_failure_reason_matches_only_the_programs_own_stop_line(self):
        self.assertEqual(planning_failure_reason(
            ["提示：同类多个候选：3P端子", "批次停止：料盘需有3个独立端子实例，当前2个；允许同类别，不强制每类一只"]),
            "批次停止：料盘需有3个独立端子实例，当前2个；允许同类别，不强制每类一只")
        self.assertEqual(planning_failure_reason(["TAM抓取抬升停止：未检出目标"]), "TAM抓取抬升停止：未检出目标")
        self.assertEqual(planning_failure_reason(["ZLPFC抓取抬升停止：抓取几何未通过：[]"]), "ZLPFC抓取抬升停止：抓取几何未通过：[]")
        self.assertIsNone(planning_failure_reason(["TAM抓取抬升停止：左臂 MOVEJ 到位超时"]))    # 停了，但是运动故障
        self.assertIsNone(planning_failure_reason(["批次停止：左臂 MOVEJ 到位超时", "Traceback (most recent call last):"]))
        self.assertIsNone(planning_failure_reason(["1/2 采集头部相机RGB-D"]))    # 没有停止行
        for empty in (None, [], ["", "  "]):
            self.assertIsNone(planning_failure_reason(empty))

    def test_segments_listed_in_skip_vision_never_run(self):
        # 按配置直接跳过：不做只拍照检查、不起视觉程序；和 skip_missing 开不开无关
        for skip_missing in (False, True):
            config = complete_config()
            config.update(skip_missing=skip_missing, skip_vision=["capacitors", "tam"])
            events, log = [], MemoryLog()
            vision = FakeVision(events)
            Mission2(config, FakeController(events), vision, log).run()
            # 只拍照检查只在 skip_missing 打开时做；列表里的段连检查都不做
            self.assertEqual(vision.prechecks, ["terminals", "zlpfc"] if skip_missing else [])
            self.assertNotIn("vision:capacitors", vision.events)
            self.assertNotIn("vision:tam", vision.events)
            self.assertIn("vision:zlpfc", vision.events)
            tam_rest = [s for s in expected_stages(config) if s.startswith(("tam.move.", "tam.act."))]
            self.assertEqual(self.stages(log, "stage_skipped"),
                             ["capacitors_to_orange", "tam.pick_lift_60mm", *tam_rest])
            self.assertIn(("mission_complete", {}), log.rows)

    def test_validate_and_normalize(self):
        config = complete_config()
        config["skip_missing"] = "yes"
        config["skip_vision"] = "capacitors"
        self.assertTrue(any("skip_vision" in e for e in validate_config(config, for_execute=False)))
        self.assertEqual(normalize_config({"skip_vision": ["tam", "bogus", "capacitors"]})["skip_vision"],
                         ["capacitors", "tam"])
        plan = io.StringIO()
        with contextlib.redirect_stdout(plan):
            print_plan(dict(complete_config(), skip_vision=["capacitors"]))
        self.assertIn("按配置直接跳过的视觉段：capacitors", plan.getvalue())
        self.assertTrue(any("skip_missing" in e for e in validate_config(config, for_execute=False)))
        self.assertEqual(normalize_config({"skip_missing": 1})["skip_missing"], False)
        self.assertTrue(normalize_config({"skip_missing": True})["skip_missing"])
        plan = io.StringIO()
        with contextlib.redirect_stdout(plan):
            print_plan(dict(complete_config(), skip_missing=True))
        self.assertIn("未识别的物品：跳过", plan.getvalue())


class StaleTaskTests(unittest.TestCase):
    """视觉/遥操作程序异常退出会把任务留在 getState=2：启动时照 Remote.open() 的开头清掉；3/5 照旧拒绝。"""

    def make(self, client, tasks=("HSrobot_ExampleV3",)):
        controller = HuashuController(client, FakeGripper(), list(tasks))
        controller.configure(fast_motion(), fast_hands())
        return controller

    def test_stale_initialized_task_is_cleared_at_start(self):
        client = FakeClient()
        client.task_states["HSrobot_ExampleV3"] = 2      # 12-02 10:07 线上就是这个状态
        controller = self.make(client)
        self.assertEqual(controller.preflight(), [])     # 两臂本来使能着
        commands = client.commands
        self.assertIn('rob.executor.nfsDeinit("HSrobot_ExampleV3")', commands)
        self.assertLess(commands.index('rob.executor.getState("HSrobot_ExampleV3")'),
                        commands.index('rob.executor.nfsDeinit("HSrobot_ExampleV3")'))
        self.assertEqual(client.task_states["HSrobot_ExampleV3"], 1)

    def test_running_or_faulted_tasks_are_never_cleared(self):
        for state in (3, 5):
            client = FakeClient()
            client.task_states["HSrobot_ExampleV3"] = state
            with self.subTest(state=state), self.assertRaisesRegex(MotionError, "未安全退出"):
                self.make(client).preflight()
            self.assertFalse(any("nfsDeinit" in c for c in client.commands))

    def test_deinit_that_does_not_take_is_reported(self):
        client = FakeClient()
        client.task_states["HSrobot_ExampleV3"] = 2
        original = client.command

        def stubborn(command):
            result = original(command)
            if command.startswith("rob.executor.nfsDeinit"):
                client.task_states["HSrobot_ExampleV3"] = 2
            return result
        client.command = stubborn
        with self.assertRaisesRegex(MotionError, "仍在 getState=2"):
            self.make(client).preflight()

    def test_vision_exit_clears_its_own_leftover(self):
        events = []
        controller = FakeController(events)
        controller.stale = ["HSrobot_ExampleV3"]
        Mission2(complete_config(), controller, FakeVision(events), MemoryLog()).run()
        clears = [entry for entry in controller.lifecycle if entry == ("clear_stale", ["HSrobot_ExampleV3"])]
        self.assertEqual(len(clears), 1)                  # 第一个视觉脚本退出后就清掉了
        self.assertLess(controller.lifecycle.index(clears[0]), controller.lifecycle.index("begin"))


class SingleWriterPreflightTests(unittest.TestCase):
    BRIDGE = 'ESTAB 0 0 192.168.1.56:40001 192.168.1.10:25000 users:(("python",pid=71363,fd=7))'
    OTHER = 'ESTAB 0 0 192.168.1.56:40002 192.168.1.10:25000 users:(("python",pid=999,fd=3))'
    NO_PID = 'ESTAB 0 0 192.168.1.56:40003 192.168.1.10:25000'

    def test_read_only_bridge_is_allowed(self):
        health = {"allow_motion": False, "lock": {"locked": False}, "teach": {"active": False}, "pid": 71363}
        check_single_motion_writer(lambda: health, ss_runner=lambda: self.BRIDGE + "\n" + self.BRIDGE)

    def test_missing_bridge_is_allowed(self):
        check_single_motion_writer(mock.Mock(side_effect=ConnectionRefusedError()), ss_runner=lambda: "")

    def test_motion_bridge_or_active_session_is_rejected(self):
        for health in (
            {"allow_motion": True, "lock": {}, "teach": {}},
            {"allow_motion": False, "lock": {"locked": True}, "teach": {}},
            {"allow_motion": False, "lock": {}, "teach": {"active": True}},
            {},
        ):
            with self.subTest(health=health), self.assertRaises(RuntimeError):
                check_single_motion_writer(lambda: health, ss_runner=lambda: "")

    def test_other_controller_connections_are_rejected(self):
        health = {"allow_motion": False, "lock": {"locked": False}, "teach": {"active": False}, "pid": 71363}
        with self.assertRaisesRegex(RuntimeError, "pid 999"):
            check_single_motion_writer(lambda: health, ss_runner=lambda: self.BRIDGE + "\n" + self.OTHER)
        with self.assertRaisesRegex(RuntimeError, "看不到 pid"):
            check_single_motion_writer(lambda: health, ss_runner=lambda: self.NO_PID)
        with self.assertRaisesRegex(RuntimeError, "别的连接"):
            check_single_motion_writer(mock.Mock(side_effect=ConnectionRefusedError()), ss_runner=lambda: self.OTHER)


class VisionRunnerTests(unittest.TestCase):
    def test_nonzero_exit_code_is_failure_and_output_is_logged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            python = root / ".venv-yolo/bin/python"
            python.parent.mkdir(parents=True)
            python.symlink_to(sys.executable)
            for name, script in VisionRunner.SCRIPTS.items():
                path = root / script
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("print('offline fake')\n" + ("raise SystemExit(3)\n" if name == "terminals" else ""),
                                encoding="utf-8")
            log = root / "vision.log"
            runner = VisionRunner(root, {name: 5 for name in VisionRunner.SCRIPTS}, log)
            runner.validate_files()
            with self.assertRaises(VisionStepError) as raised:
                runner.run("terminals")
            self.assertEqual(raised.exception.tail, ["offline fake"])    # 供编排器判断是不是规划类停止
            self.assertIn("returncode=3", log.read_text(encoding="utf-8"))

    def test_precheck_uses_photo_only_commands_and_does_not_raise_on_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            python = root / ".venv-yolo/bin/python"
            python.parent.mkdir(parents=True)
            python.symlink_to(sys.executable)
            for name, script in VisionRunner.SCRIPTS.items():
                path = root / script
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("import sys\nprint('args', sys.argv[1:])\n" + (
                    "raise SystemExit('批次停止：料盘需有3个独立端子实例，当前1个')\n" if name == "terminals" else ""),
                    encoding="utf-8")
            log = root / "vision.log"
            runner = VisionRunner(root, {name: 5 for name in VisionRunner.SCRIPTS}, log)
            # 批次脚本不加 --execute 就是只拍照；抓取脚本用 --perception-only
            self.assertNotIn("--execute", runner.precheck_command_for("terminals"))
            self.assertEqual(runner.precheck_command_for("capacitors")[-1], "vision_tools/run_capacitors_batch.py")
            self.assertEqual(runner.precheck_command_for("tam")[-1], "--perception-only")
            self.assertEqual(runner.precheck_command_for("zlpfc")[-1], "--perception-only")
            self.assertEqual(runner.command_for("tam")[-1], "--execute")
            result = runner.precheck("terminals")          # 退出码非 0 不抛，原因在最后一行
            self.assertEqual((result["returncode"], result["tail"][-1]), (1, "批次停止：料盘需有3个独立端子实例，当前1个"))
            ok = runner.precheck("tam")
            self.assertEqual((ok["returncode"], ok["tail"]), (0, ["args ['--perception-only']"]))


if __name__ == "__main__":
    unittest.main()
