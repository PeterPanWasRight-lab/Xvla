"""mission2 的配置校验、步骤表、日志和确定性任务状态机。"""

from __future__ import annotations

from mission2.vision_runner import VisionStepError

from datetime import datetime, timezone
import json
import math
from pathlib import Path


OBJECTS = (("tam", "TAM"), ("zlpfc", "ZLPFC"))
# 任务一开始左臂先到这里：头部相机要从上方看料盘，臂停在镜头前会把料盘挡住（12-02 第一次真跑就这样）。
# 抓端子的视觉程序拍照前不会自己挪臂，所以这一步必须在 mission2 里。只跑 TAM 方案里的这一份。
START_PATH = "left_start_path"
PATH_ARMS = {
    "left_handoff_path": "left",
    "right_receive_path": "right",
    "left_retreat_path": "left",
    "right_green_path": "right",
    "right_retreat_path": "right",
    START_PATH: "left",
}
# 交接轨迹用的 5 条路径（不含起始位）
TRAJECTORY_PATHS = {name: arm for name, arm in PATH_ARMS.items() if name != START_PATH}
# 点位到位后可以挂的动作（夹爪 / 灵巧手开合）
ACTIONS = {
    "left_gripper_open": "左夹爪打开",
    "left_gripper_close": "左夹爪闭合",
    "right_hand_open": "右灵巧手打开",
    "right_hand_close": "右灵巧手闭合",
}
ACTION_ARMS = {
    "left_gripper_open": "left",
    "left_gripper_close": "left",
    "right_hand_open": "right",
    "right_hand_close": "right",
}
MAX_ACTIONS_PER_POINT = 3
# 旧写法（纯 7 轴数组的点位）没有动作字段，按这套顺序补上默认动作，所以旧配置文件不用迁移。
# 12-03 下午用户看过第一次带真手交接后定的顺序：左臂到交接点 → 右臂到接收点 → 左夹爪张开（物体落进
# 张开的右手）→ 左臂撤退 → 右灵巧手闭合 → 右臂去绿区。之前是"右手先闭合、确认夹住才松左爪"，
# 真机上右手一合就合在了左夹爪上（左爪的指尖还在手里面）。
LEGACY_DEFAULT_ACTIONS = {
    "right_receive_path": ("left_gripper_open",),
    "left_retreat_path": ("right_hand_close",),
    "right_green_path": ("right_hand_open",),
}
RECEIVE_PATH = "right_receive_path"
# 点位运动的两种方式：moveToPoint 没有速度参数（速度是控制器配置的）；
# nfs_j 用技能序列的 J 指令，VEL 是百分比。
MOVE_MODES = ("moveToPoint", "nfs_j")
DEFAULT_MOVE_MODE = "moveToPoint"
SPEED_MIN_PCT = 10
SPEED_MAX_PCT = 100
DEFAULT_SPEED_PCT = 50
IGNORE_RIGHT_HAND_KEY = "ignore_right_hand"   # hands 下的调试开关：右手链路不通时先跳过右手


class MissionLogger:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("a", encoding="utf-8")

    def record(self, event: str, **fields) -> None:
        row = {"ts": datetime.now(timezone.utc).isoformat(), "event": event, **fields}
        self._file.write(json.dumps(row, ensure_ascii=False) + "\n")
        self._file.flush()

    def close(self) -> None:
        self._file.close()


def _mapping(config: dict, key: str, errors: list[str]) -> dict:
    value = config.get(key)
    if not isinstance(value, dict):
        errors.append(f"{key} 必须是对象")
        return {}
    return value


def _positive(mapping: dict, key: str, prefix: str, errors: list[str], *, integer=False, zero=False) -> None:
    value = mapping.get(key)
    valid_type = isinstance(value, int) if integer else isinstance(value, (int, float))
    if isinstance(value, bool) or not valid_type or not math.isfinite(value):
        errors.append(f"{prefix}.{key} 必须是有限数值")
    elif (value < 0 if zero else value <= 0):
        errors.append(f"{prefix}.{key} 必须{'不小于 0' if zero else '大于 0'}")


# ---------------------------------------------------------------- 点位：两种写法 → 统一步骤

def normalize_step(step, *, path_name: str, is_last: bool) -> dict:
    """把一个点位统一成 {joints, after, speed_pct}。

    新写法是对象 {"joints": [J1..J7], "after": [动作…], "speed_pct": 40}：after 是到位后依次执行的
    动作，缺省为空；speed_pct 缺省为 None（用整套方案的默认速度）。
    旧写法是纯数组 [J1..J7]，按 LEGACY_DEFAULT_ACTIONS 补动作（只有路径最后一个点有）。
    这里不检查格式，格式错误由 validate_step 报。
    """
    if isinstance(step, dict):
        after = step.get("after", [])
        return {"joints": step.get("joints"), "after": list(after) if isinstance(after, list) else [],
                "speed_pct": step.get("speed_pct")}
    default = LEGACY_DEFAULT_ACTIONS.get(path_name, ()) if is_last else ()
    return {"joints": step, "after": list(default), "speed_pct": None}


def normalize_path(path, path_name: str) -> list[dict]:
    if not isinstance(path, list):
        return []
    last = len(path) - 1
    return [normalize_step(point, path_name=path_name, is_last=index == last) for index, point in enumerate(path)]


def normalize_config(config: dict) -> dict:
    """整份配置的统一视图：所有点位都是对象写法，motion 里补上 move_mode / speed_pct 缺省值。"""
    normalized = json.loads(json.dumps(config))
    objects = normalized.get("objects")
    if isinstance(objects, dict):
        for obj in objects.values():
            if not isinstance(obj, dict):
                continue
            for path_name in PATH_ARMS:
                if isinstance(obj.get(path_name), list):
                    obj[path_name] = normalize_path(obj[path_name], path_name)
    if isinstance(normalized.get("motion"), dict):
        normalized["motion"]["move_mode"] = move_mode_of(normalized["motion"])
        normalized["motion"]["speed_pct"] = speed_pct_of(normalized["motion"])
    if isinstance(normalized.get("hands"), dict):
        normalized["hands"][IGNORE_RIGHT_HAND_KEY] = ignore_right_hand_of(normalized["hands"])
    normalized[SKIP_MISSING_KEY] = skip_missing_of(normalized)
    normalized[SKIP_VISION_KEY] = sorted(skip_vision_of(normalized))
    return normalized


def move_mode_of(motion: dict) -> str:
    mode = motion.get("move_mode", DEFAULT_MOVE_MODE) if isinstance(motion, dict) else DEFAULT_MOVE_MODE
    return mode if mode in MOVE_MODES else DEFAULT_MOVE_MODE


def speed_pct_of(motion: dict) -> int | None:
    value = motion.get("speed_pct", DEFAULT_SPEED_PCT) if isinstance(motion, dict) else DEFAULT_SPEED_PCT
    ok = not isinstance(value, bool) and isinstance(value, int) and SPEED_MIN_PCT <= value <= SPEED_MAX_PCT
    return value if ok else DEFAULT_SPEED_PCT


def ignore_right_hand_of(hands) -> bool:
    """调试开关：右手链路不通时先跳过右手（右手动作不执行、不查右手、松左爪不要求右手确认）。"""
    return isinstance(hands, dict) and hands.get(IGNORE_RIGHT_HAND_KEY) is True


SKIP_MISSING_KEY = "skip_missing"   # 顶层开关：没识别到的物品跳过，不停机
SKIP_VISION_KEY = "skip_vision"     # 顶层：按配置直接跳过的视觉段（terminals / capacitors / tam / zlpfc）
# 视觉程序自己退出时打印的最后一行以这些开头；带上 PLANNING_FAILURE_MARKERS 的是感知/规划阶段的问题
# （没检出、数量不够、抓取几何不过）——东西没夹起来，不是运动、相机或通信故障
VISION_STOP_PREFIXES = ("批次停止：", "电容批次停止：", "TAM抓取抬升停止：", "ZLPFC抓取抬升停止：")
PLANNING_FAILURE_MARKERS = ("未检出", "需有", "需要唯一候选", "抓取几何未通过", "不自动选择", "没有可用", "无有效")


def skip_vision_of(config) -> set[str]:
    value = config.get(SKIP_VISION_KEY) if isinstance(config, dict) else None
    return set(v for v in value if v in ("terminals", "capacitors", "tam", "zlpfc")) if isinstance(value, list) else set()


def planning_failure_reason(tail) -> str | None:
    """视觉程序的最后一行是它自己的"停止"行、而且是感知/规划阶段的问题（没检出、数量不够、抓取几何不过）：
    这种东西没夹起来，可以跳过；别的失败（运动中超时、程序崩溃、相机错误）返回 None，照旧停机。"""
    lines = [line.strip() for line in (tail or []) if line and line.strip()]
    if not lines:
        return None
    last = lines[-1]
    if not last.startswith(VISION_STOP_PREFIXES):
        return None
    return last if any(marker in last for marker in PLANNING_FAILURE_MARKERS) else None


def skip_missing_of(config) -> bool:
    """调试开关：每段视觉前先只拍照检查，物体没检出（或料盘里的数量不够）就跳过这一段和后面的交接轨迹。"""
    return isinstance(config, dict) and config.get(SKIP_MISSING_KEY) is True


def _joints_errors(joints, label: str) -> list[str]:
    if not isinstance(joints, list) or len(joints) != 7:
        return [f"{label} 必须是完整 7 轴角度数组"]
    errors = []
    for axis, value in enumerate(joints):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            errors.append(f"{label}[{axis}] 不是有限角度值")
    return errors


def validate_step(step, path_name: str, is_last: bool, label: str) -> list[str]:
    """一个点位的格式错误。对象写法查 joints / after / speed_pct 和未知字段；数组写法查 7 个角度。"""
    if not isinstance(step, dict):
        return _joints_errors(step, label)
    extra = sorted(set(step) - {"joints", "after", "speed_pct"})
    errors = [f"{label} 有未知字段：{', '.join(extra)}"] if extra else []
    errors += _joints_errors(step.get("joints"), f"{label}.joints")
    after = step.get("after", [])
    if not isinstance(after, list):
        errors.append(f"{label}.after 必须是数组")
    else:
        for k, name in enumerate(after):
            if name not in ACTIONS:
                errors.append(f"{label}.after[{k}] 不是可识别的动作：{name!r}（可选：{'、'.join(ACTIONS)}）")
        if len(after) > MAX_ACTIONS_PER_POINT:
            errors.append(f"{label}.after 最多 {MAX_ACTIONS_PER_POINT} 个动作")
    speed = step.get("speed_pct")
    if speed is not None and (isinstance(speed, bool) or not isinstance(speed, int)
                              or not SPEED_MIN_PCT <= speed <= SPEED_MAX_PCT):
        errors.append(f"{label}.speed_pct 必须为 null 或 {SPEED_MIN_PCT}~{SPEED_MAX_PCT} 的整数")
    return errors


def plan_of(config: dict) -> list[dict]:
    """整个 mission2 的步骤表，编排器、dry-run 打印和网页阶段清单共用这一份。

    顺序固定：左臂到起始位（让开料盘）→ 端子 → 电容 → TAM{抓取前检查, YOLO 抓取抬高, 补左臂使能, 轨迹}
    → ZLPFC{同样一套}。轨迹按 5 条路径的固定顺序，每个点「运动到位 → 依次执行 after 动作」。
    每一项：stage、kind（vision / check / move / act）、object；move 带 arm / joints / speed_pct，act 带 action。
    """
    objects = config.get("objects")
    objects = objects if isinstance(objects, dict) else {}
    # 最先张开右手：12-03 15:55 第一次带着真手交接，右手停在上次留下的收拢姿态就去接收点，合在了左夹爪上。
    # 没挂 object，所以不属于起始位路径，也不属于哪个物体的交接轨迹。
    steps = [{"stage": "start.open_right_hand", "kind": "act", "arm": "right", "action": "right_hand_open"}]
    tam = objects.get("tam")
    steps += _path_steps(tam if isinstance(tam, dict) else {}, START_PATH, "left", "start", "start")
    steps += [
        {"stage": "terminals_to_blue", "kind": "vision", "task": "terminals"},
        {"stage": "capacitors_to_orange", "kind": "vision", "task": "capacitors"},
    ]
    for object_name, display in OBJECTS:
        obj = objects.get(object_name)
        obj = obj if isinstance(obj, dict) else {}
        prefix = f"{object_name}."
        steps.append({"stage": prefix + "preflight", "kind": "check", "object": object_name})
        steps.append({"stage": prefix + "pick_lift_60mm", "kind": "vision", "task": object_name,
                      "object": object_name, "display": display})
        steps.append({"stage": prefix + "enable_left_after_vision", "kind": "check", "object": object_name})
        for path_name, arm in TRAJECTORY_PATHS.items():
            steps += _path_steps(obj, path_name, arm, object_name, object_name)
    return steps


def _path_steps(obj: dict, path_name: str, arm: str, object_name: str, prefix: str) -> list[dict]:
    """一条路径的步骤：每个点「移动到位 → 依次执行 after 动作」。"""
    path = obj.get(path_name)
    steps = []
    for index, point in enumerate(path if isinstance(path, list) else []):
        step = normalize_step(point, path_name=path_name, is_last=index == len(path) - 1)
        steps.append({"stage": f"{prefix}.move.{path_name}[{index}]", "kind": "move",
                      "object": object_name, "path": path_name, "index": index, "arm": arm,
                      "joints": list(step["joints"]) if isinstance(step["joints"], list) else step["joints"],
                      "speed_pct": step["speed_pct"]})
        for k, action in enumerate(step["after"]):
            steps.append({"stage": f"{prefix}.act.{path_name}[{index}].{k}", "kind": "act",
                          "object": object_name, "path": path_name, "index": index,
                          "arm": ACTION_ARMS.get(action), "action": action})
    return steps


def expected_stages(config: dict) -> list[str]:
    return [step["stage"] for step in plan_of(config)]


def trajectory_of(config: dict, object_name: str) -> list[dict]:
    """某个物体的轨迹步骤（只含 move / act），供编排器执行。"""
    return [s for s in plan_of(config)
            if s.get("object") == object_name and s["kind"] in ("move", "act")]


def validate_config(config: dict, *, for_execute: bool) -> list[str]:
    """返回所有配置错误；调用方在任何硬件连接之前先检查这个列表。"""
    errors: list[str] = []
    if config.get("schema") != "mission2_waypoints_v1":
        errors.append("schema 必须是 mission2_waypoints_v1")
    if for_execute and config.get("calibrated") is not True:
        errors.append("calibrated 必须为 true：点位尚未由现场实验确认")
    if not isinstance(config.get("vision_root"), str) or not config["vision_root"].startswith("/"):
        errors.append("vision_root 必须是绝对路径")
    if not isinstance(config.get(SKIP_MISSING_KEY, False), bool):
        errors.append(f"{SKIP_MISSING_KEY} 必须为 true 或 false")
    skip_vision = config.get(SKIP_VISION_KEY, [])
    if (not isinstance(skip_vision, list) or any(v not in ("terminals", "capacitors", "tam", "zlpfc") for v in skip_vision)):
        errors.append(f"{SKIP_VISION_KEY} 必须是 terminals / capacitors / tam / zlpfc 里的几个组成的数组")

    controller = _mapping(config, "controller", errors)
    if not isinstance(controller.get("ip"), str) or not controller.get("ip"):
        errors.append("controller.ip 不能为空")
    _positive(controller, "port", "controller", errors, integer=True)
    _positive(controller, "timeout_s", "controller", errors)
    if isinstance(controller.get("port"), int) and not 1 <= controller["port"] <= 65535:
        errors.append("controller.port 必须在 1~65535")
    tasks = controller.get("known_task_names")
    if not isinstance(tasks, list) or not all(isinstance(task, str) and task for task in tasks):
        errors.append("controller.known_task_names 必须是字符串数组")

    motion = _mapping(config, "motion", errors)
    for key in ("arrival_tolerance_deg", "start_delta_deg", "start_timeout_s", "move_timeout_s",
                "poll_s", "still_window_s", "still_tolerance_deg"):
        _positive(motion, key, "motion", errors, zero=(key == "still_window_s"))
    _positive(motion, "stable_samples", "motion", errors, integer=True)
    if motion.get("move_mode", DEFAULT_MOVE_MODE) not in MOVE_MODES:
        errors.append(f"motion.move_mode 必须是 {' 或 '.join(MOVE_MODES)}")
    speed = motion.get("speed_pct", DEFAULT_SPEED_PCT)
    if isinstance(speed, bool) or not isinstance(speed, int) or not SPEED_MIN_PCT <= speed <= SPEED_MAX_PCT:
        errors.append(f"motion.speed_pct 必须是 {SPEED_MIN_PCT}~{SPEED_MAX_PCT} 的整数")

    hands = _mapping(config, "hands", errors)
    for key in ("timeout_s", "poll_s"):
        _positive(hands, key, "hands", errors)
    _positive(hands, "stable_samples", "hands", errors, integer=True)
    _positive(hands, "left_position_tolerance_raw", "hands", errors)
    if not isinstance(hands.get("left_open_position"), int) or isinstance(hands.get("left_open_position"), bool):
        errors.append("hands.left_open_position 必须是 0~255 的整数")
    elif not 0 <= hands["left_open_position"] <= 255:
        errors.append("hands.left_open_position 必须在 0~255")
    if IGNORE_RIGHT_HAND_KEY in hands and not isinstance(hands[IGNORE_RIGHT_HAND_KEY], bool):
        errors.append(f"hands.{IGNORE_RIGHT_HAND_KEY} 必须是 true 或 false")
    for key in ("right_close_force_percent", "right_close_speed_percent"):
        value = hands.get(key)
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 100):
            errors.append(f"hands.{key} 必须为 null 或 0~100 的整数")
    if "right_close_require_grasp" in hands and not isinstance(hands["right_close_require_grasp"], bool):
        errors.append("hands.right_close_require_grasp 必须为 true 或 false")
    for key in ("right_close_pose", "right_open_pose"):
        pose = hands.get(key)
        if pose is not None and (not isinstance(pose, list) or len(pose) != 6
                                 or any(isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= 255 for v in pose)):
            errors.append(f"hands.{key} 必须为 null 或 6 个 0~255 的整数（拇指弯/拇指摆/食/中/无名/小；0=握紧 255=张开）")

    timeouts = _mapping(config, "vision_timeouts_s", errors)
    from mission2.vision_runner import VisionRunner
    for name in VisionRunner.SCRIPTS:
        _positive(timeouts, name, "vision_timeouts_s", errors)

    objects = _mapping(config, "objects", errors)
    for object_name, _ in OBJECTS:
        obj = _mapping(objects, object_name, errors) if objects else {}
        for path_name in PATH_ARMS:
            path = obj.get(path_name)
            label = f"objects.{object_name}.{path_name}"
            if not isinstance(path, list) or not path:
                errors.append(f"{label} 至少需要一个 MOVEJ 点位")
                continue
            last = len(path) - 1
            for index, point in enumerate(path):
                errors += validate_step(point, path_name, index == last, f"{label}[{index}]")
    return errors


def print_plan(config: dict) -> None:
    from mission2.vision_runner import VisionRunner
    root = str(config.get("vision_root", "/home/gm/Project/vision"))
    python = str(Path(root) / ".venv-yolo/bin/python")
    print("执行顺序：")
    print(f"  1. 端子 → 蓝色区域：{python} {VisionRunner.SCRIPTS['terminals']} --execute")
    print(f"  2. 电容 → 橙色区域：{python} {VisionRunner.SCRIPTS['capacitors']} --execute")
    motion = config.get("motion") if isinstance(config.get("motion"), dict) else {}
    mode = move_mode_of(motion)
    speed = speed_pct_of(motion)
    print(f"  点位运动方式：{mode}" + (f"（J 指令 VEL={speed}%）" if mode == "nfs_j"
                                      else "（速度是控制器配置决定的，指令里没有速度参数）"))
    if ignore_right_hand_of(config.get("hands")):
        print("  右手：按配置忽略（调试）——右手动作不执行，也不查右手夹持，左夹爪会在右手没有确认夹住的情况下打开")
    if skip_missing_of(config):
        print("  未识别的物品：跳过——每段视觉前先只拍照检查（不连机器人），没检出就不抓、也不走这个物体的交接轨迹；"
              "真跑时视觉程序因规划类问题自己停了（没检出、数量不够、抓取几何不过）也跳过")
    if skip_vision_of(config):
        print(f"  按配置直接跳过的视觉段：{'、'.join(sorted(skip_vision_of(config)))}")
    objects = config.get("objects")
    if not isinstance(objects, dict):
        objects = {}
    tam = objects.get("tam", {})
    if ignore_right_hand_of(config.get("hands")):
        print("  任务一开始先张开右手：按配置忽略右手，这一步跳过")
    else:
        print("  任务一开始先张开右手（右臂去接收点之前手必须是张开的）")
        hands_cfg = config.get("hands") if isinstance(config.get("hands"), dict) else {}
        if hands_cfg.get("right_close_pose"):
            print(f"  右手闭合：姿态 {hands_cfg['right_close_pose']}"
                  + (f"，力 {hands_cfg['right_close_force_percent']}%" if hands_cfg.get("right_close_force_percent") is not None else ""))
        if hands_cfg.get("right_open_pose"):
            print(f"  右手张开：姿态 {hands_cfg['right_open_pose']}（用 executeGesture 发）")
        if hands_cfg.get("right_close_require_grasp") is False:
            print("  右手闭合后不确认夹持（hands.right_close_require_grasp = false）：手指合上去就往下走")
    for path_name, arm in ((START_PATH, "left"),):
        path = tam.get(path_name) if isinstance(tam, dict) else None
        count = len(path) if isinstance(path, list) and path else "未标定"
        print(f"  任务开始前——{arm} {path_name}（让开料盘，视觉拍照前臂要在这里）: "
              + (f"{count} 个点位" if isinstance(count, int) else count))
        for index, point in enumerate(path if isinstance(path, list) else []):
            step = normalize_step(point, path_name=path_name, is_last=index == len(path) - 1)
            print(f"        [{index + 1}] {', '.join(f'{v:.3f}' for v in step['joints'])}")
    for object_name, display in OBJECTS:
        print(f"  {display}：{python} {VisionRunner.SCRIPTS[object_name]} --execute")
        obj = objects.get(object_name, {})
        if not isinstance(obj, dict):
            obj = {}
        for path_name, arm in TRAJECTORY_PATHS.items():
            path = obj.get(path_name)
            count = len(path) if isinstance(path, list) and path else "未标定"
            print(f"     {arm:5s} {path_name}: {count} 个点位" if isinstance(count, int)
                  else f"     {arm:5s} {path_name}: {count}")
            for index, point in enumerate(path if isinstance(path, list) else []):
                step = normalize_step(point, path_name=path_name, is_last=index == len(path) - 1)
                names = "、".join(ACTIONS.get(a, a) for a in step["after"]) or "无"
                own = "" if step["speed_pct"] is None else f"，这一点 VEL={step['speed_pct']}%"
                print(f"        [{index + 1}] 到位后：{names}{own}")


class _Skipped:
    pass


SKIPPED = _Skipped()   # _stage 的返回值：这一步已经由调用方记成跳过


class Mission2:
    """只按固定顺序推进；任何异常都阻止后续阶段。"""

    def __init__(self, config: dict, controller, vision, logger):
        self.config = config
        self.controller = controller
        self.vision = vision
        self.log = logger
        self.skip_missing = skip_missing_of(config)
        self.skip_vision = skip_vision_of(config)
        self._vision_arm: str | None = None

    def _skip(self, stage: str, reason: str, **details) -> None:
        """把一个阶段记成"跳过"：页面上和完成、失败区分开，事后能看出为什么没走。"""
        print(f"\n== {stage} == 跳过：{reason}", flush=True)
        self.log.record("stage_skipped", stage=stage, reason=reason, **details)

    def _precheck_ok(self, name: str, stage: str) -> bool:
        if name in self.skip_vision:
            self._skip(stage, "按配置直接跳过（skip_vision）", task=name)
            return False
        """skip_missing 打开时，每段视觉前先只拍照检查；没检出就记一条跳过并返回 False。开关关着时一律 True。

        只拍照检查超时这类运行问题照旧抛出（停机），只有"退出码非 0"才算没检出。
        """
        if not self.skip_missing:
            return True
        pre = self.vision.precheck(name)
        self.log.record("vision_precheck", task=name, stage=stage, returncode=pre["returncode"], tail=pre["tail"])
        if pre["returncode"] == 0:
            return True
        # 相机打不开这类运行故障不是"没检出"：照旧停机，不能当成缺件跳过去
        if any("OBError" in line or "Traceback" in line for line in pre["tail"]):
            from mission2.vision_runner import VisionStepError
            raise VisionStepError(f"{name} 只拍照检查出错了（不是没检出）："
                                  f"{pre['tail'][-1].strip() if pre['tail'] else pre['returncode']}")
        reason = pre["tail"][-1].strip() if pre["tail"] else f"只拍照检查退出码 {pre['returncode']}"
        self._skip(stage, reason, task=name)
        return False

    def _stage(self, name: str, step_action, **details):
        print(f"\n== {name} ==", flush=True)
        self.log.record("stage_start", stage=name, **details)
        try:
            result = step_action()
        except BaseException as exc:
            self.log.record("stage_error", stage=name,
                            error=f"{type(exc).__name__}: {exc}", **details)
            raise
        if result is SKIPPED:
            return False
        # 动作可能被跳过（例如忽略右手）：把返回值记进日志，事后能看出哪些动作没真执行
        self.log.record("stage_ok", stage=name, **details,
                        **({} if result is None else {"result": result}))
        return result

    def _vision(self, name: str, stage: str):
        """跑一段视觉的 --execute：正常结束返回 True；skip_missing 打开且视觉程序因规划类问题自己停了
        （没检出、数量不够、抓取几何不过——东西没夹起来）时记成跳过、返回 SKIPPED；别的失败照旧抛出停机。"""
        self._vision_arm = "left"
        command = self.vision.command_for(name)
        self.log.record("vision_command", task=name, command=command)
        skipped = None
        try:
            self.vision.run(name)
        except VisionStepError as exc:
            skipped = planning_failure_reason(getattr(exc, "tail", None)) if self.skip_missing else None
            if skipped is None:
                raise                      # 保留 left，供最外层在本臂停止后记录任务失败
            self._skip(stage, f"视觉程序自己停了（规划类问题，东西没夹起来）：{skipped}", task=name)
        self._vision_arm = None
        # 视觉脚本正常退出、或中途退出没把任务清干净时（getState 停在 2），照它自己开会话的做法清掉，不然下一步会被拦
        stale = self.controller.clear_stale_vision_tasks()
        if stale:
            self.log.record("stale_tasks_cleared", after=name, tasks=stale)
        return SKIPPED if skipped else True

    def _run_step(self, step: dict) -> None:
        """步骤表里的一项：移动（到位）或到位后的一个动作。"""
        if step["kind"] == "move":
            joints = list(step["joints"])
            # 点上单独给了速度就只换 speed_pct，其它运动参数不变
            step_motion = (dict(self.config["motion"], speed_pct=step["speed_pct"])
                           if step["speed_pct"] is not None else self.config["motion"])
            def move(arm=step["arm"], joints=joints, m=step_motion, path=step.get("path")):
                result = self.controller.movej(arm, joints, m)
                if path == RECEIVE_PATH:
                    # 右臂已在接收位：从现在到下一次臂运动之前，左夹爪可以先松（controller.open_left 的保险认这个）
                    self.controller.mark_receive_ready()
                return result

            self._stage(step["stage"], move, arm=step["arm"], target_joints_deg=joints)
        else:
            self._stage(step["stage"], lambda action=step["action"]: self.controller.act(action),
                        arm=step["arm"], action=step["action"])

    def _trajectory(self, object_name: str) -> None:
        """按步骤表走一个物体的轨迹：每个点运动到位后，依次执行挂在这一点上的动作。"""
        for step in trajectory_of(self.config, object_name):
            self._run_step(step)

    def _open_right_hand_at_start(self) -> None:
        """倒计时一过先张开右手。右臂去接收点之前手必须是张开的：预检只查得了「没夹东西」，查不了姿态
        （O6 的 position 读数张开、收拢都是 105）。忽略右手时这一步照旧记成跳过。"""
        self._stage("start.open_right_hand", lambda: self.controller.act("right_hand_open"),
                    arm="right", action="right_hand_open")

    def _start_path(self) -> None:
        """任务一开始先把左臂挪到起始位（不挡头部相机看料盘），用 TAM 方案里的那一份。"""
        try:
            # nfs_j 模式给左臂开技能任务；走完就关，不然轴组被占着，后面视觉程序自己的 nfsInit 会被挡
            self.controller.begin_trajectory(arms=("left",))
            for step in plan_of(self.config):
                if step.get("object") == "start":
                    self._run_step(step)
        finally:
            self.controller.finish_trajectory()

    def _object(self, object_name: str, display: str) -> None:
        # 每个物体交接前多查一项：右臂接着要去接收点，右手必须是张开的
        self._stage(f"{object_name}.preflight",
                    lambda: self.controller.check_pick_preconditions(require_right_open=True))
        if not self._precheck_ok(object_name, f"{object_name}.pick_lift_60mm"):
            # 没检出：手里没东西，这个物体后面的交接轨迹也不走，逐段记成跳过
            for step in trajectory_of(self.config, object_name):
                self._skip(step["stage"], f"{display}未检出，交接轨迹不走")
            return
        if not self._stage(f"{object_name}.pick_lift_60mm",
                           lambda: self._vision(object_name, f"{object_name}.pick_lift_60mm"), object=display):
            # 视觉程序没抓起来就停了：和没检出一样，后面的交接轨迹不走
            for step in trajectory_of(self.config, object_name):
                self._skip(step["stage"], f"{display}没抓起来，交接轨迹不走")
            return
        self._stage(f"{object_name}.enable_left_after_vision", self.controller.enable_left_after_vision)
        try:
            # nfs_j 模式在这里给两条臂开技能任务；moveToPoint 模式下什么都不做
            self.controller.begin_trajectory()
            self._trajectory(object_name)
        finally:
            # 正常走完或中途出错都关掉技能任务
            self.controller.finish_trajectory()

    def run(self) -> None:
        self.log.record("mission_start")
        try:
            self._open_right_hand_at_start()
            self._start_path()
            if self._precheck_ok("terminals", "terminals_to_blue"):
                self._stage("terminals_to_blue", lambda: self._vision("terminals", "terminals_to_blue"))
            if self._precheck_ok("capacitors", "capacitors_to_orange"):
                self._stage("capacitors_to_orange", lambda: self._vision("capacitors", "capacitors_to_orange"))
            for object_name, display in OBJECTS:
                self._object(object_name, display)
        except BaseException as exc:
            if self._vision_arm is not None:
                try:
                    stopped = self.controller.stop_arm(self._vision_arm)
                    self.log.record("vision_stop", arm=self._vision_arm, accepted=bool(stopped))
                except Exception as stop_exc:  # noqa: BLE001 - 保留原始异常
                    self.log.record("vision_stop_error", arm=self._vision_arm,
                                    error=f"{type(stop_exc).__name__}: {stop_exc}")
            self.log.record("mission_abort", error=f"{type(exc).__name__}: {exc}")
            raise
        self.log.record("mission_complete")
        print("\nmission2 全部阶段完成；未自动下使能，未自动返回未标定零点。", flush=True)
