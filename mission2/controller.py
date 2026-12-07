"""mission2 的 HRCS 3.0 绝对关节运动与左右手适配。

点位运动有两种方式（配置 motion.move_mode）：
- moveToPoint（默认）：rob.mot.moveToPoint(..., bisJoint=true, ..., 1)，不是旧版 C 库的
  Robot_moveJoint。这条指令没有速度参数，速度是控制器配置决定的。
- nfs_j：技能序列的 J 指令 `J {gp,[j1..j7,0,0]} VEL=n%`，VEL 是百分比，走 nfsAddIns 排队执行。
  手册写明 J 没有到位判断，所以两种方式都轮询真实关节反馈；命令入队不等于到位。
"""

from __future__ import annotations

import json
import math
import time

from mission2.orchestrator import ignore_right_hand_of, move_mode_of, speed_pct_of


ARM_GP = {"left": 2, "right": 1}
LEFT_GRIPPER_CHANNEL = 2
RIGHT_HAND_CHANNEL = 1
# 启动时给没使能的臂上使能：控制器 reset() 之后等 sysState 回 0 的最长时间（视觉程序 Remote.open() 也是 3 s）
ENABLE_ALARM_WAIT_S = 3.0
ENABLE_SETTLE_S = 0.2
ENABLE_CONFIRM_WAIT_S = 3.0    # setEn 之后等 getEn 读回 1 的最长时间（线上实测生效比 0.2 s 慢）
ENABLE_RETRY_DELAY_S = 1.0     # 第一次没使能上，等一下再清报警重来
ENABLE_ATTEMPTS = 2            # 两次都不行多半是示教器那边有要人处理的状态，报错
ENABLE_SETTLE_AFTER_RESET_S = 1.0   # reset() 清掉报警后先等一下再 setEn
HAND_MOVING_WAIT_S = 3.0         # 手部状态位是「动作中」时，等它自己回空闲的最长时间
HAND_START_WAIT_S = 0.0          # 张开/闭合不再单独等「开始动」；由下面的 0.5 s 重发循环核对位置
RIGHT_OPEN_POSITION_MAX = 20     # 右手 OutStatus.position 不超过它算张开：12-03 线上全开读到 1，没收拢时 105
RIGHT_CLOSED_MIN_POSITION = 95    # 右手闭合后 position 至少要走到这里：指令没执行时它停在 1，夹持标志却可能是 1
# 12-05 用户现场要求：右手指令按 0.5 s 一次、最多 20 次连续发，成功就停；不再隔几秒才重发
HAND_ATTEMPTS = 20
HAND_CLOSE_ATTEMPTS = 30         # 12-05 用户要求：闭合没到位就继续发，最多 30 次，到了才继续走
HAND_ATTEMPT_WAIT_S = 0.5        # 每次尝试等夹持位 / 张开位的时间
HAND_MOTION_CHECK_S = 0.5        # 指令发出后这么久 position 还没离开出发时的值，就当这条丢了，下一条马上发
HAND_RETRY_DELAYS_S = (0.0, 0.0, 0.0)   # 两次发送之间不再额外等待
# nfs_j 模式给两条臂各开一个技能任务（一个轴组只能被一个任务占用）
NFS_TASK_NAMES = {"left": "mission2_left", "right": "mission2_right"}
NFS_INIT_DELAY_S = 2.0      # nfsInit 之后等任务就绪；同事脚本和运动桥都用 2 s
NFS_READY_STATES = (2, 3)   # getState：2 就绪/排队，3 运行；5 是错误
# J 指令的速度写法。手册是 `VEL=<percent>%`；这个百分号和 SocketCmd 的帧结束符相同，
# 控制器怎么解析要在真机上确认（verify_j_move.py），不行就改成空串按 `VEL=50` 发。
J_VEL_SUFFIX = "%"


class MotionError(RuntimeError):
    pass


def wrap_deg(value: float) -> float:
    return (float(value) + 180.0) % 360.0 - 180.0


def joint_error_deg(current, target) -> float:
    """多圈反馈也按最短圆周差计算，例如 452.99° 与 92.99° 等价。"""
    return max(abs(wrap_deg(c - t)) for c, t in zip(current, target, strict=True))


def validate_joint_target(values) -> list[float]:
    if not isinstance(values, (list, tuple)) or len(values) != 7:
        raise ValueError("MOVEJ 目标必须是完整 7 轴角度数组")
    result = []
    for index, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"J{index + 1} 不是有限角度值：{value!r}")
        result.append(wrap_deg(value))
    return result


def nearest_turn(target: list[float], current: list[float]) -> list[float]:
    """把目标角换成离当前关节坐标最近的等价角（相差 360° 的整数倍）。

    控制器的关节坐标是多圈的（12-03 早上左臂 J1 读数 −432°），而 J 指令按绝对坐标走：
    直接发折算到 ±180° 的目标，基座会朝一个方向转 354° 而不是最短的 6°（07:26 那次 J7 走了 220° 而不是 140°）。
    """
    return [t + 360.0 * round((c - t) / 360.0) for c, t in zip(current, target, strict=True)]


def build_movej_command(arm: str, values) -> str:
    if arm not in ARM_GP:
        raise ValueError(f"未知臂：{arm}")
    joints = validate_joint_target(values)
    payload = {
        "bisJoint": True,
        "iToolNum": -1,
        "iWorkNum": -1,
        "iConfig": 0,
        # 前 7 个值全部来自目标；最后两个是不存在的外部轴，不是补写 J7。
        "Apos": joints + [0.0, 0.0],
    }
    text = json.dumps(payload, separators=(",", ":"))
    return f"rob.mot.moveToPoint({ARM_GP[arm]},{text},1)"


def build_j_instruction(arm: str, values, speed_pct: int, *, current=None) -> str:
    """技能序列的 J 指令：`J {<gpnum>,[j1…j9]} VEL=<percent>%`。

    手册 4.1：gpnum 直接写轴组号 0–3（不是 Teach_Move 的位掩码）；j7–j9 是外部轴，没有就填 0——
    这台是 7 轴臂，所以前 7 个是真关节、后两个补 0，和 moveToPoint 的 Apos 一致。
    current 是这条臂当前的关节坐标；给了就把目标换成离它最近的等价角（nearest_turn）。
    """
    if arm not in ARM_GP:
        raise ValueError(f"未知臂：{arm}")
    joints = validate_joint_target(values)
    if isinstance(speed_pct, bool) or not isinstance(speed_pct, int) or not 1 <= speed_pct <= 100:
        raise ValueError(f"VEL 必须是 1~100 的整数百分比：{speed_pct!r}")
    if current is not None:
        # 发给控制器的那份要换成离当前多圈坐标最近的等价角（见 nearest_turn）；只打印计划时不传
        joints = nearest_turn(joints, [float(v) for v in current])
    axes = ",".join(f"{value:.4f}" for value in joints + [0.0, 0.0])
    return f"J {{{ARM_GP[arm]},[{axes}]}} VEL={speed_pct}{J_VEL_SUFFIX}"


def as_float_vector(values, count: int, label: str) -> list[float]:
    if isinstance(values, dict):
        for key in ("data", "value", "values", "result"):
            if key in values:
                values = values[key]
                break
    if isinstance(values, str):
        try:
            values = json.loads(values)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{label} 返回文本，无法解析：{values!r}") from exc
    try:
        result = [float(value) for value in values]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} 返回无效：{values!r}") from exc
    if len(result) < count or not all(math.isfinite(value) for value in result[:count]):
        raise ValueError(f"{label} 返回不足 {count} 维或含非有限值：{result!r}")
    return result[:count]


class HuashuController:
    def __init__(self, client, gripper, known_task_names):
        self.client = client
        self.gripper = gripper
        self.known_task_names = list(known_task_names)
        self._nfs_open: set[str] = set()   # nfs_j 模式下已经开了技能任务的臂
        self._ignore_right = False        # hands.ignore_right_hand：调试时跳过右手
        self._receive_ready = False       # 右臂刚到接收位、之后还没有臂运动过：左夹爪可以先松
        self._right_closed_for_handoff = False   # 当前顺序是先闭合右手再松左爪时，闭合已成功

    def close(self) -> None:
        try:
            self.finish_trajectory()
        finally:
            self.client.close()

    def _check_alarm(self) -> None:
        state = self.client.command("sysState()")
        if int(state) != 0:
            raise MotionError(f"控制器有报警：sysState={state}")

    def _check_no_active_task(self) -> None:
        for task in self.known_task_names:
            state = int(self.client.command(f'rob.executor.getState("{task}")'))
            if state in (2, 3, 5):
                raise MotionError(f"任务 {task} 未安全退出（getState={state}），拒绝直接 MOVEJ")

    def clear_stale_vision_tasks(self) -> list[str]:
        """清掉停在 2（已初始化、没在跑）的已知任务，照视觉程序 Remote.open() 开头那句 nfsDeinit。
        视觉/遥操作程序异常退出会把任务留在 2；只在 mission2 是唯一写入者、相关子进程已经退出时调用。
        3（运行中）和 5（错误）不清，照旧拒绝。返回清掉的任务名。"""
        cleared = []
        for task in self.known_task_names:
            state = int(self.client.command(f'rob.executor.getState("{task}")'))
            if state != 2:
                continue
            response = self.client.command(f'rob.executor.nfsDeinit("{task}")')
            if str(response).strip() not in ("0", "1", "void"):
                raise MotionError(f"清理残留任务 {task} 的 nfsDeinit 未被接受：{response!r}")
            time.sleep(0.1)
            after = int(self.client.command(f'rob.executor.getState("{task}")'))
            if after in (2, 3, 5):
                raise MotionError(f"残留任务 {task} nfsDeinit 后仍在 getState={after}")
            cleared.append(task)
        if cleared:
            print(f"已清理停在 getState=2 的残留任务：{'、'.join(cleared)}", flush=True)
        return cleared

    def read_joints(self, arm: str) -> list[float]:
        values = self.client.command(f"rob.mot.getJntData({ARM_GP[arm]})")
        return as_float_vector(values, 7, f"{arm} getJntData")

    def read_pose(self, arm: str) -> list[float]:
        values = self.client.command(f"rob.mot.getLocData({ARM_GP[arm]})")
        return as_float_vector(values, 6, f"{arm} getLocData")

    def _assert_still(self, arm: str, motion: dict) -> None:
        window = float(motion["still_window_s"])
        if window <= 0:
            return
        first = self.read_joints(arm)
        deadline = time.monotonic() + window
        while time.monotonic() < deadline:
            time.sleep(min(0.1, window))
            current = self.read_joints(arm)
            drift = joint_error_deg(current, first)
            if drift > float(motion["still_tolerance_deg"]):
                raise MotionError(f"{arm} 臂仍在运动（{window:g}s 内最大变化 {drift:.4f}°），拒绝 MOVEJ")

    def _before_motion(self, arm: str, motion: dict) -> None:
        self._check_alarm()
        enabled = int(self.client.command(f"rob.mot.getEn({ARM_GP[arm]})"))
        if enabled != 1:
            raise MotionError(f"{arm} 臂未使能（getEn={enabled}），拒绝 MOVEJ")
        self._check_no_active_task()
        self._assert_still(arm, motion)

    def stop_arm(self, arm: str) -> bool:
        try:
            result = self.client.command(f"rob.mot.stopMove({ARM_GP[arm]})")
            return int(result) == 0
        except Exception as exc:  # noqa: BLE001 - 清理阶段不能覆盖原始错误
            print(f"停止 {arm} 臂失败：{type(exc).__name__}: {exc}", flush=True)
            return False

    # ---------------------------------------------------------------- nfs_j：技能序列的 J 指令

    def _raw_frame(self, command: str) -> str:
        """按 ``#id:cmd%`` 帧格式直接发一帧实时命令，返回去掉编号和结束符的应答。

        ``Hrcs3CommandClient`` 拒绝含 ``%`` 的命令，而 J 指令的 ``VEL=50%`` 自带百分号。
        要拿 client 的锁：不拿的话，别的线程在同一条 socket 上发的命令，它的应答会被这里读走
        （12-03 验证脚本的采样线程就这么把 J 指令的应答顶掉过）。
        应答编号必须是 0：不是的话说明帧被截断或串了，宁可报错也不能把别的应答当成成功。
        """
        with self.client._lock:  # noqa: SLF001 - 同一连接、同一套拆包，就得同一把锁
            self.client.sock.sendall(f"#0:{command}%".encode("utf-8"))
            response = self.client._read_response()  # noqa: SLF001
        text = response.strip()
        if not (text.startswith("^0:") or text.startswith("#0:")):
            raise MotionError(f"J 指令应答帧编号不是 0：{response!r}")
        return text[3:].rstrip("$%\r\n ")

    def _expect(self, command: str, label: str, ok) -> Any:
        response = self.client.command(command)
        if response not in ok:
            raise MotionError(f"{label}未被控制器接受：{response!r}")
        return response

    def _open_nfs(self, arm: str) -> None:
        """给一条臂开技能任务：清掉同名残留 → nfsInit（占用轴组）→ 等就绪 → nfsStart。

        不做控制器级 reset，也不上使能：使能由 preflight / enable_left_after_vision 负责。
        """
        task = NFS_TASK_NAMES[arm]
        self.client.command(f'rob.executor.nfsDeinit("{task}")')
        self._expect(f'rob.executor.nfsInit("{task}","{ARM_GP[arm]}")', f"{arm} 臂技能任务 nfsInit", (1,))
        # 同事脚本和运动桥都在 nfsInit 后固定等 2 s；手册 Demo 是等 getState==2。两个都做。
        time.sleep(NFS_INIT_DELAY_S)
        deadline = time.monotonic() + 3.0
        while True:
            state = int(self.client.command(f'rob.executor.getState("{task}")'))
            if state == 5:
                raise MotionError(f"{arm} 臂技能任务报错：getState=5")
            if state == 2:
                break
            if time.monotonic() > deadline:
                raise MotionError(f"{arm} 臂技能任务 nfsInit 后没有就绪：getState={state}")
            time.sleep(0.1)
        self._expect(f'rob.executor.nfsStart("{task}")', f"{arm} 臂技能任务 nfsStart", ("void", 0))
        time.sleep(0.1)
        self._nfs_open.add(arm)

    def _send_j(self, arm: str, target, speed_pct: int) -> None:
        if arm not in self._nfs_open:
            self._open_nfs(arm)   # 正常由 begin_trajectory 提前开好；这里是兜底
        # 控制器按多圈绝对坐标走 J 指令：目标要换成离当前坐标最近的等价角，不然会绕远路
        instruction = build_j_instruction(arm, target, speed_pct, current=self.read_joints(arm))
        response = self._raw_frame(f'rob.executor.nfsAddIns("{NFS_TASK_NAMES[arm]}","{instruction}")')
        if response != "1":
            raise MotionError(f"{arm} J 指令未被控制器接受：{response!r}")

    def begin_trajectory(self, arms=("left", "right")) -> None:
        """一段轨迹开始前调用：nfs_j 模式给指定的臂各开一个技能任务，其它模式什么都不做。"""
        if move_mode_of(self._motion) != "nfs_j":
            return
        for arm in arms:
            if arm not in self._nfs_open:
                self._open_nfs(arm)

    def finish_trajectory(self) -> None:
        """轨迹结束或中止后调用：nfs_j 模式关掉两条臂的技能任务；失败只打印，不覆盖原始错误。"""
        for arm in sorted(self._nfs_open):
            task = NFS_TASK_NAMES[arm]
            try:
                self.client.command(f'rob.executor.nfsStop("{task}")')
                time.sleep(0.15)
                self.client.command(f'rob.executor.nfsDeinit("{task}")')
            except Exception as exc:  # noqa: BLE001
                print(f"关闭 {arm} 臂技能任务失败：{type(exc).__name__}: {exc}", flush=True)
        self._nfs_open.clear()

    def movej(self, arm: str, target, motion: dict) -> list[float]:
        """执行一个绝对关节点，并等到真实反馈到位；失败时只停止本臂。"""
        target = validate_joint_target(target)
        self._receive_ready = False       # 臂一动，"右臂在接收位"就不成立了
        mode = move_mode_of(motion)
        self._before_motion(arm, motion)
        before = self.read_joints(arm)
        initially_arrived = joint_error_deg(before, target) <= float(motion["arrival_tolerance_deg"])
        command_sent = False
        try:
            # 先标记再发命令：即使响应丢失，也要按「可能已运动」发本臂停止。
            command_sent = True
            if mode == "nfs_j":
                self._send_j(arm, target, speed_pct_of(motion))
            else:
                response = self.client.command(build_movej_command(arm, target))
                if int(response) != 0:
                    raise MotionError(f"{arm} MOVEJ 未被控制器接受：{response!r}")
            started = False
            stable = 0
            begin = time.monotonic()
            deadline = begin + float(motion["move_timeout_s"])
            while time.monotonic() < deadline:
                current = self.read_joints(arm)
                error = joint_error_deg(current, target)
                moved = joint_error_deg(current, before)
                if moved > float(motion["start_delta_deg"]):
                    started = True
                if error <= float(motion["arrival_tolerance_deg"]):
                    stable += 1
                    if stable >= int(motion["stable_samples"]) and (started or initially_arrived):
                        return current
                else:
                    stable = 0
                if not started and not initially_arrived and time.monotonic() - begin > float(motion["start_timeout_s"]):
                    raise MotionError(f"{arm} MOVEJ 已入队但 {motion['start_timeout_s']:g}s 内没有实际运动")
                time.sleep(float(motion["poll_s"]))
            raise MotionError(f"{arm} MOVEJ 到位超时；目标={target}，最后反馈={self.read_joints(arm)}")
        except BaseException:
            if command_sent:
                self.stop_arm(arm)
            raise

    def _raw_grasp(self, channel: int) -> int:
        value = int(self.gripper.get_grasped(channel))
        if value in (-1, -2):
            raise MotionError(f"夹爪通道 {channel} 链路/通道异常：getGripGrasped={value}")
        if value not in (0, 1):
            raise MotionError(f"夹爪通道 {channel} 返回未知夹持值：{value}")
        return value

    def _raw_status(self, channel: int) -> tuple[int, float]:
        status = self.gripper.get_status()
        state = int(status["status"][channel])
        position = float(status["position"][channel])
        if not math.isfinite(position) or not 0 <= position <= 255:
            raise MotionError(f"夹爪通道 {channel} 位置反馈无效：{position}")
        if state not in (2, 4):
            raise MotionError(f"夹爪通道 {channel} 状态异常：OutStatus.status={state}")
        return state, position

    def _check_hand_empty(self, channel: int, *, allow_reported_grasp: bool = False) -> None:
        state, position = self._raw_status(channel)
        if state != 2:
            self._settle_hand(channel, state, position)
        grasped = self._raw_grasp(channel)
        if grasped != 0:
            if allow_reported_grasp:
                # 12-05 用户现场要求：O6 的 grasped 可能误报，右手这一项只提示，不再拦住新物体
                print(f"提示：夹爪通道 {channel} 仍报告夹持（grasped={grasped}）；按现场要求不拦截，继续",
                      flush=True)
                return
            raise MotionError(f"夹爪通道 {channel} 当前仍报告夹持，拒绝开始新物体")

    def _settle_hand(self, channel: int, state: int, first_position: float) -> None:
        """状态位不是 2（空闲）时的处理：先等它自己停下；等不到再看是不是残留的状态位。

        12-03 两次线上实测：视觉程序中途退出后，左夹爪的状态位一直停在 4（动作中），位置只在 199~202 之间跳、
        没有目标可到，也报告没夹东西——其实已经不动了。这时重发一次「打开到打开位」就把状态位清回 2
        （07:5x 手动发过，验证有效）。位置真的在变、或者报告夹着东西，照旧报错：夹着东西不能在这里松开。
        """
        low = high = first_position
        deadline = time.monotonic() + HAND_MOVING_WAIT_S
        while True:
            time.sleep(float(self._hands["poll_s"]))
            state, position = self._raw_status(channel)
            if state == 2:
                return
            low, high = min(low, position), max(high, position)
            if time.monotonic() >= deadline:
                break
        if channel != LEFT_GRIPPER_CHANNEL or high - low > float(self._hands["left_position_tolerance_raw"]):
            raise MotionError(f"夹爪通道 {channel} 正在动作（{HAND_MOVING_WAIT_S:g}s 内没回到空闲，"
                              f"位置 {low:g}~{high:g}）")
        if self._raw_grasp(channel) != 0:
            return
        print(f"夹爪通道 {channel} 状态位停在 {state}（动作中），但位置 {low:g}~{high:g} 已不再变、没夹东西："
              "重发一次打开，把状态位清回空闲", flush=True)
        target = int(self._hands["left_open_position"])
        if not self.gripper.move(LEFT_GRIPPER_CHANNEL, target):
            raise MotionError("左夹爪打开命令未被接受")
        self._wait_hand(LEFT_GRIPPER_CHANNEL, self._hands, expected_grasp=0, position_target=target)

    def _wait_hand(self, channel: int, hands: dict, expected_grasp: int,
                   position_target: int | None = None) -> None:
        stable_idle = 0
        stable_grasp = 0
        deadline = time.monotonic() + float(hands["timeout_s"])
        while time.monotonic() < deadline:
            state, position = self._raw_status(channel)
            position_ok = (position_target is None or
                           abs(position - position_target) <= float(hands["left_position_tolerance_raw"]))
            stable_idle = stable_idle + 1 if state == 2 and position_ok else 0
            if stable_idle >= int(hands["stable_samples"]):
                grasped = self._raw_grasp(channel)
                stable_grasp = stable_grasp + 1 if grasped == expected_grasp else 0
                if stable_grasp >= int(hands["stable_samples"]):
                    return
            else:
                stable_grasp = 0
            time.sleep(float(hands["poll_s"]))
        raise MotionError(
            f"夹爪通道 {channel} 动作/夹持确认超时：期望 grasped={expected_grasp}，"
            f"实际={self._raw_grasp(channel)}")

    def _wait_hand_started(self, channel: int) -> bool:
        """灵巧手指令返回 1 只表示入队（手册 2.4：完成与否看 OutStatus）。先等状态位变成 4——真的开始动了，
        再等它回空闲，后面的确认才有意义。等不到也往下走（比如手已经在这个位置），由空闲/夹持确认兜底。
        返回有没有看到它动。"""
        deadline = time.monotonic() + HAND_START_WAIT_S
        while time.monotonic() < deadline:
            if self._raw_status(channel)[0] == 4:
                return True
            time.sleep(float(self._hands["poll_s"]))
        return False

    def _send_right(self, action: str) -> None:
        """给右手发一条开/合指令。hands.right_close_pose / right_open_pose 给了六路位置码就用 executeGesture
        （拇指弯/拇指摆/食/中/无名/小，0=握紧 255=张开），没给用控制器通用 closeGripper / openGripper
        （closeGripper 对 O6 只是收拢位形，position 128）。"""
        pose = self._hands.get(f"right_{action}_pose")
        if pose:
            accepted = self.gripper.execute_gesture(RIGHT_HAND_CHANNEL, pose)
        else:
            accepted = getattr(self.gripper, action)(RIGHT_HAND_CHANNEL)
        if not accepted:
            raise MotionError(f"右手{'闭合' if action == 'close' else '打开'}指令未被接受")

    def _right_attempt(self, action: str, expected_grasp: int | None, position_ok) -> tuple[bool, float]:
        """发一条右手指令并核对结果：状态回空闲、夹持位对上（expected_grasp 为 None 时不看夹持位）、position 满足要求，
        连续 stable_samples 次才算数。返回 (成功没有, 最后的 position)。指令没执行时 position 不动，由调用方重发。"""
        self._send_right(action)
        self._wait_hand_started(RIGHT_HAND_CHANNEL)
        _, start = self._raw_status(RIGHT_HAND_CHANNEL)
        stable = 0
        position = start
        begin = time.monotonic()
        deadline = begin + HAND_ATTEMPT_WAIT_S
        while time.monotonic() < deadline:
            state, position = self._raw_status(RIGHT_HAND_CHANNEL)
            grasp_ok = expected_grasp is None or self._raw_grasp(RIGHT_HAND_CHANNEL) == expected_grasp
            ok = state == 2 and position_ok(position) and grasp_ok
            stable = stable + 1 if ok else 0
            if stable >= int(self._hands["stable_samples"]):
                return True, position
            # 发出时手不满足条件（比如闭合时手是全开的），过了一个动作起步的时间 position 还一点没动：
            # 这条指令丢了，不用等满，早点重发——物体正在张开的手里等着
            if (time.monotonic() - begin >= HAND_MOTION_CHECK_S and not position_ok(start)
                    and abs(position - start) < 5):
                break
            time.sleep(float(self._hands["poll_s"]))
        return False, position

    def close_right(self) -> None:
        """右手闭合到姿态位。指令没执行（position 没离开全开位）就重发，HAND_ATTEMPTS 次后仍不行才报错停机。
        默认还要求夹持标志为 1（空夹会停机）；hands.right_close_require_grasp = false 时不看夹持标志
        （12-03 用户要求：合上去就往下走）。"""
        hands = self._hands
        force = hands.get("right_close_force_percent")
        speed = hands.get("right_close_speed_percent")
        require_grasp = hands.get("right_close_require_grasp", True)
        if force is not None and not self.gripper.set_force(RIGHT_HAND_CHANNEL, force):
            raise MotionError("右手闭合力设置未被接受")
        if speed is not None and not self.gripper.set_speed(RIGHT_HAND_CHANNEL, speed):
            raise MotionError("右手闭合速度设置未被接受")
        for attempt in range(1, HAND_CLOSE_ATTEMPTS + 1):
            ok, position = self._right_attempt("close", 1 if require_grasp else None,
                                               lambda p: p >= RIGHT_CLOSED_MIN_POSITION)
            if ok:
                self._right_closed_for_handoff = True
                print(f"右手已闭合到位置 {position:g}（要求 ≥{RIGHT_CLOSED_MIN_POSITION}）", flush=True)
                return
            what = "没确认夹持" if require_grasp else "没到闭合位"
            print(f"右手闭合第 {attempt} 次{what}（position {position:g}），"
                  f"{HAND_RETRY_DELAYS_S[min(attempt, len(HAND_RETRY_DELAYS_S)) - 1]:g} s 后重发", flush=True)
            time.sleep(HAND_RETRY_DELAYS_S[min(attempt, len(HAND_RETRY_DELAYS_S)) - 1])
        if require_grasp:
            raise MotionError(f"右手空夹：{HAND_CLOSE_ATTEMPTS} 次闭合后夹持位没确认，或没到闭合位（position {position:g}）")
        raise MotionError(f"右手闭合 {HAND_CLOSE_ATTEMPTS} 次后仍没到闭合位（position {position:g}，要求 ≥{RIGHT_CLOSED_MIN_POSITION}）")

    def _right_confirmed(self) -> bool:
        """右手是否报告夹持。最多重读 5 次（间隔 hands.poll_s）：夹持信号抖一下不该误停机。
        调试开关忽略右手时不读右手，直接当作已确认（会打一行警告）。"""
        if self._ignore_right:
            print("警告：按配置忽略右手——不检查右手夹持就松开左夹爪，物体可能直接掉落", flush=True)
            return True
        for _ in range(5):
            if self._raw_grasp(RIGHT_HAND_CHANNEL) == 1:
                return True
            time.sleep(float(self._hands["poll_s"]))
        return False

    def mark_receive_ready(self) -> None:
        """编排器在右臂到接收位之后调用。此后左夹爪可以先松（物体落进张开的右手），左臂退开后再闭合右手。
        任何一次臂的运动都会把它清掉（见 movej）。"""
        self._receive_ready = True
        self._right_closed_for_handoff = False

    def _require_right_ready_to_receive(self) -> None:
        state, position = self._raw_status(RIGHT_HAND_CHANNEL)
        if self._right_closed_for_handoff:
            # 当前点位顺序是「先闭合右手，再松左爪」（12-05 现场配置）：闭合已成功，不再要求它张开
            if state != 2:
                raise MotionError(f"右手闭合后仍在动作（状态 {state}），拒绝松开左夹爪")
            return
        grasped = self._raw_grasp(RIGHT_HAND_CHANNEL)
        if grasped != 0:
            # 12-05：这个标志在全开时也可能误报；只提示，不再拦住交接
            print("提示：接收前右手仍报告夹持（grasped=1）；按现场要求不拦截", flush=True)
        if state != 2 or position > RIGHT_OPEN_POSITION_MAX:
            raise MotionError(f"右手没准备好接（状态 {state}、position {position:g}），拒绝松开左夹爪")

    def open_left(self) -> None:
        # 保险：左夹爪正夹着东西时，只有两种情况允许松开——
        # ① 右臂刚到接收位，而且右手空闲、张开、没夹东西（12-03 用户定的交接顺序）；
        # ② 右手已确认夹住（"先合右手再松左爪"的挂法）。
        # 左夹爪本来就空着时照常打开。这样点位上不管怎么挂动作，都不会把物体直接松掉。
        if self._raw_grasp(LEFT_GRIPPER_CHANNEL) == 1 and not self._ignore_right:
            if self._receive_ready:
                self._require_right_ready_to_receive()
            elif not self._right_confirmed():
                raise MotionError("拒绝松开左夹爪：左夹爪正夹持，而右手没有确认夹持、右臂也不在接收位")
        target = int(self._hands["left_open_position"])
        if not self.gripper.move(LEFT_GRIPPER_CHANNEL, target):
            raise MotionError("左夹爪打开命令未被接受")
        self._wait_hand(LEFT_GRIPPER_CHANNEL, self._hands, expected_grasp=0, position_target=target)

    def close_left(self) -> None:
        """左夹爪闭合，并等到它报告夹持；空夹会超时报错，和右手闭合同一标准。"""
        if not self.gripper.close(LEFT_GRIPPER_CHANNEL):
            raise MotionError("左夹爪闭合命令未被接受")
        self._wait_hand(LEFT_GRIPPER_CHANNEL, self._hands, expected_grasp=1)

    def open_right(self) -> None:
        """右手张开到全开位形（六个关节 255），只按 position 核对；没到就重发，HAND_ATTEMPTS 次后仍不行就报错。
        12-05 现场：手已全开、position=1，但 grasped 仍误报 1；张开不再要求 grasped=0。"""
        for attempt in range(1, HAND_ATTEMPTS + 1):
            ok, position = self._right_attempt("open", None, lambda p: p <= RIGHT_OPEN_POSITION_MAX)
            if ok:
                self._right_closed_for_handoff = False
                return
            print(f"右手张开第 {attempt} 次没到位（position {position:g}），"
                  f"{HAND_RETRY_DELAYS_S[min(attempt, len(HAND_RETRY_DELAYS_S)) - 1]:g} s 后重发", flush=True)
            time.sleep(HAND_RETRY_DELAYS_S[min(attempt, len(HAND_RETRY_DELAYS_S)) - 1])
        raise MotionError(f"右手张开 {HAND_ATTEMPTS} 次后 position 仍是 {position:g}")

    RIGHT_HAND_ACTIONS = ("right_hand_close", "right_hand_open")

    def act(self, action: str) -> dict | None:
        """执行点位到位后挂的一个动作；可选的动作见 orchestrator.ACTIONS。
        返回 None 表示正常执行；返回 {"skipped": ...} 表示按配置跳过了（目前只有忽略右手）。"""
        handlers = {
            "right_hand_close": self.close_right,
            "right_hand_open": self.open_right,
            "left_gripper_open": self.open_left,
            "left_gripper_close": self.close_left,
        }
        handler = handlers.get(action)
        if handler is None:
            raise MotionError(f"未知动作：{action!r}")
        if self._ignore_right and action in self.RIGHT_HAND_ACTIONS:
            print(f"跳过 {action}：按配置忽略右手（调试）", flush=True)
            return {"skipped": action, "reason": "ignore_right_hand"}
        handler()
        return None

    def enable_left_after_vision(self) -> None:
        """视觉入口正常退出会撤左臂使能；交接前仅补左臂使能，不做 reset。"""
        self._check_alarm()
        self._check_no_active_task()
        if self._enable("left"):
            self._wait_enabled("left")

    def check_pick_preconditions(self, require_right_open: bool = False) -> None:
        """抓一个物体之前的检查。require_right_open（每个物体交接前）：右臂接着要去接收点，右手必须是张开的。"""
        self._check_alarm()
        self._check_no_active_task()
        self._assert_still("left", self._motion)
        self._assert_still("right", self._motion)
        if not self._ignore_right:
            self._check_hand_empty(RIGHT_HAND_CHANNEL, allow_reported_grasp=True)
            if require_right_open:
                self.ensure_right_open()
        self._check_hand_empty(LEFT_GRIPPER_CHANNEL)

    def ensure_right_open(self) -> None:
        """右手没张开就先张开，再按 position 核对；核对不过就报错，不让右臂去接收点。
        12-03 15:55 线上：右手停在没收拢的位形（position 105）就去了接收点，一合合在了左夹爪上。"""
        if self._ignore_right:
            return
        state, position = self._raw_status(RIGHT_HAND_CHANNEL)
        if state == 2 and position <= RIGHT_OPEN_POSITION_MAX:
            return
        if self._raw_grasp(RIGHT_HAND_CHANNEL) != 0:
            # 12-05 用户现场要求：这个夹持标志可能误报，不再拦住张开；张开后仍会按 position 和夹持值核对
            print(f"提示：右手仍报告夹持（position={position:g}）；不拦截，先张开右手", flush=True)
        print(f"右手没张开（position={position:g}，状态 {state}）：先张开，再去接收点", flush=True)
        self.open_right()
        state, position = self._raw_status(RIGHT_HAND_CHANNEL)
        if state != 2 or position > RIGHT_OPEN_POSITION_MAX:
            raise MotionError(f"右手张开后 position 仍是 {position:g}（状态 {state}），拒绝让右臂去接收点")

    def _enable(self, arm: str) -> None:
        enabled = int(self.client.command(f"rob.mot.getEn({ARM_GP[arm]})"))
        if enabled == 1:
            return False
        if enabled != 0:
            raise MotionError(f"{arm} 臂使能状态异常：getEn={enabled}")
        response = self.client.command(f"rob.mot.setEn({ARM_GP[arm]},1)")
        if int(response) != 0:
            raise MotionError(f"{arm} 臂上使能未被接受：{response!r}")
        return True

    def _wait_enabled(self, arm: str) -> None:
        """等使能真的生效。指令返回 0 不等于已使能：12-02 线上实测 0.2 s 后读回还是 0，几秒后才是 1，
        所以这里轮询到 ENABLE_CONFIRM_WAIT_S 为止，超时才报错。"""
        time.sleep(ENABLE_SETTLE_S)
        deadline = time.monotonic() + ENABLE_CONFIRM_WAIT_S
        while True:
            confirmed = int(self.client.command(f"rob.mot.getEn({ARM_GP[arm]})"))
            if confirmed == 1:
                return
            if time.monotonic() >= deadline:
                raise MotionError(f"{arm} 臂上使能指令已接受，但 {ENABLE_CONFIRM_WAIT_S:g}s 内读回仍未使能：getEn={confirmed}")
            time.sleep(0.1)
        return True

    def clear_alarm_at_start(self) -> bool:
        """控制器有报警记录就 reset() 并等 sysState 回 0（最多 3 s），照视觉程序 Remote.open()。
        和使能无关：两臂都使能着也可能留着报警（12-02 14:5x 就是这样），不清的话第一步运动会被 _check_alarm 拒绝。
        返回有没有做 reset。"""
        state = int(self.client.command("sysState()"))
        if state == 0:
            return False
        self._check_no_active_task()
        response = self.client.command("reset()")
        if str(response).strip() not in ("0", "void"):
            raise MotionError(f"控制器 reset() 未被接受：{response!r}")
        deadline = time.monotonic() + ENABLE_ALARM_WAIT_S
        while int(self.client.command("sysState()")) != 0:
            if time.monotonic() >= deadline:
                raise MotionError("机器人报警未清除（reset() 后 3 s 内 sysState 仍非 0），请检查示教器状态")
            time.sleep(0.1)
        time.sleep(ENABLE_SETTLE_AFTER_RESET_S)
        return True

    def ensure_enabled_at_start(self) -> list[str]:
        """启动时先清报警、再给没使能的臂上使能，顺序照视觉程序 Remote.open()：
        sysState 非 0 就控制器级 reset() 并等它回 0（最多 3 s），然后逐臂 setEn(gp,1)；
        已经使能的臂不动。比它多一步：每条臂都读回确认。返回这次上了使能的臂。"""
        self.clear_alarm_at_start()
        states = {arm: int(self.client.command(f"rob.mot.getEn({ARM_GP[arm]})")) for arm in ("left", "right")}
        pending = [arm for arm, state in states.items() if state != 1]
        for arm in pending:
            if states[arm] != 0:
                raise MotionError(f"{arm} 臂使能状态异常：getEn={states[arm]}")
        self._check_no_active_task()
        enabled_now = []
        for arm in pending:
            if self._enable_with_retry(arm):
                enabled_now.append(arm)
        return enabled_now

    def _enable_with_retry(self, arm: str) -> bool:
        """setEn 之后读回确认；没使能上就等一下、清一次报警重来，还不行才报错。

        12-03 15:23 线上：setEn 被接受但 3 s 内读回是 0，随后报警记录回来、两臂都没使能；
        手动隔几秒 reset → setEn 一次就上了。返回这条臂这次是否由我们上了使能。
        """
        for attempt in range(1, ENABLE_ATTEMPTS + 1):
            if self._enable(arm):
                try:
                    self._wait_enabled(arm)
                    return True
                except MotionError:
                    if attempt == ENABLE_ATTEMPTS:
                        raise
                    print(f"{arm} 臂第 {attempt} 次没使能上，清报警后重来一次", flush=True)
            time.sleep(ENABLE_RETRY_DELAY_S)
            self.clear_alarm_at_start()
        return False

    def preflight(self) -> list[str]:
        # 上一次视觉/遥操作程序异常退出可能把任务留在 2（已初始化、没在跑）：照它自己开会话的做法先清掉
        self.clear_stale_vision_tasks()
        enabled_now = self.ensure_enabled_at_start()
        for arm in ("left", "right"):
            enabled = int(self.client.command(f"rob.mot.getEn({ARM_GP[arm]})"))
            if enabled != 1:
                raise MotionError(f"{arm} 臂未使能（getEn={enabled}），拒绝启动")
        self.check_pick_preconditions()
        return enabled_now

    def configure(self, motion: dict, hands: dict) -> None:
        self._motion = motion
        self._hands = hands
        self._ignore_right = ignore_right_hand_of(hands)


def connect_controller(config: dict) -> HuashuController:
    """仅在 --execute 分支调用；dry-run 不会导入或连接硬件。"""
    from HSrealRobot._protocol.hrcs3 import Hrcs3CommandClient
    from HSrealRobot.gripper import GripperComponent

    settings = config["controller"]
    client = Hrcs3CommandClient(settings["ip"], settings["port"], settings["timeout_s"])
    try:
        client.connect()
        gripper = GripperComponent(client, enable_write=True)
        controller = HuashuController(client, gripper, settings["known_task_names"])
        controller.configure(config["motion"], config["hands"])
        return controller
    except BaseException:
        client.close()
        raise
