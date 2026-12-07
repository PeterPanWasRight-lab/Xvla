#!/usr/bin/env python3
"""视觉调试工具：把视觉工程《常用指令.md》里的每条指令做成网页上能点的按钮。

只跑在 gm-OMEN，是任务后端 mission_bridge.py 的一部分。一个「工具」= 视觉工程里现成的脚本 +
一组写死的参数 + 页面填的几个参数；参数按清单校验后拼成参数列表直接启动，不经过 shell，
清单以外的脚本和参数一律不接受。视觉工程本身的代码一行不改。

和 mission2 共用同一把运动锁（mission2/.mission2.lock）：工具在跑时任务起不来，任务在跑时工具也起不来。
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import logging
import math
import os
import re
import signal
import subprocess
import threading
import time
from pathlib import Path

logger = logging.getLogger("vision_tools")

#: 第 6、7、8 节的命令在文档里写死了这个解释器
LEROBOT_PYTHON = os.environ.get("XVLA_LEROBOT_PYTHON", "/home/gm/anaconda3/envs/lerobot06/bin/python")

#: 风险标签。带 motion / gripper / config_write 的要页面确认；带 robot_read 的启动前做单写者检查
RISKS = {
    "camera": ("开相机", "要占头部相机"),
    "robot_read": ("读机器人", "只读机器人状态，不动"),
    "motion": ("动臂", "机械臂会运动"),
    "gripper": ("动夹爪", "夹爪会开合"),
    "config_write": ("改配置", "会改写视觉工程的配置或模板"),
    "interactive": ("交互", "要人在页面上按回车采样"),
}
CONFIRM_RISKS = ("motion", "gripper", "config_write")
ROBOT_RISKS = ("robot_read", "motion", "gripper")
INTERACTIVE_TIMEOUT_S = 3 * 3600.0

COMPONENTS = (  # 单件抓放和模板录制里的 7 种非 TAM 元件
    ("zlpfc_reactor", "ZLPFC 电抗"),
    ("capacitor_large", "大圆柱电容"),
    ("capacitor_small", "小圆柱电容"),
    ("capacitor_film", "矩形（薄膜）电容"),
    ("terminal_6p", "6P 端子"),
    ("terminal_3p", "3P 端子"),
    ("terminal_4p", "4P 端子"),
)
CAPACITORS = ("capacitor_large", "capacitor_small", "capacitor_film")
TERMINALS = ("terminal_3p", "terminal_4p", "terminal_6p")
SIDE_ONLY = TERMINALS + ("capacitor_film",)      # 这些只登记了侧躺模板
ALL_PARTS = (("tam_inductor", "TAM 电感"),) + COMPONENTS
AXES = ("silhouette", "dark_structure", "body_plane_normal", "yaw_invariant", "winding_pair", "side_base")


def _enum(name, label, choices, default=None, modes=None, help_text="", arg=None):
    return {"name": name, "label": label, "type": "enum", "arg": arg or "--" + name,
            "choices": list(choices), "default": default, "modes": modes, "help": help_text}


def _num(name, label, lo, hi, default, modes=None, integer=False, help_text="", arg=None):
    return {"name": name, "label": label, "type": "int" if integer else "float", "arg": arg or "--" + name,
            "min": lo, "max": hi, "default": default, "modes": modes, "help": help_text}


def _dir(name, label, default_template=None, help_text="", modes=None, arg=None, suggest=None):
    return {"name": name, "label": label, "type": "dir", "arg": arg or "--" + name, "default": None,
            "default_template": default_template, "modes": modes, "help": help_text, "suggest": suggest}


def _pregrasp(modes, default=128):
    return _num("pregrasp", "接近开口（0–254）", 0, 254, default, modes=modes, integer=True,
                help_text="夹爪原始目标值，不是毫米", arg="--pregrasp-position")


def _state(default="auto", choices=("auto", "upright", "side")):
    return _enum("state", "状态", choices, default,
                 help_text="auto 由程序按高度和轮廓自判；人工明确摆放时可指定")


PICK_MODES = lambda timeout=900: {  # noqa: E731 - 抓放类脚本的三种跑法
    "perception": {"label": "只拍照检查", "args": ["--perception-only"], "risks": ["camera"], "timeout_s": 300,
                   "help": "采图、识别、算抓取几何；不连接机器人"},
    "plan": {"label": "生成计划（不运动）", "args": [], "risks": ["camera", "robot_read"], "timeout_s": 300,
             "help": "采图、读当前起点、生成计划；不发运动指令"},
    "execute": {"label": "真机执行", "args": ["--execute"], "risks": ["camera", "motion", "gripper"],
                "timeout_s": timeout, "help": "使能、移动左臂、开合夹爪"},
}
OBSERVATION_POSE_NOW = [382.606, -5.558, 66.581, -162.877, 3.175, -176.807]   # 2026-12-04 登记；页面会用当前配置覆盖

CATALOG = [
    {"id": "pick_lift", "title": "抓取后抬高 60 mm", "doc": "快速启动、第 23 节",
     "intro": "识别、抓取、沿基坐标 Z 抬高 60 mm 后保持夹持；不放置、不松夹、不回拍照位。启动前夹爪应为空。",
     "tools": [
         {"id": "tam_pick_lift", "title": "TAM 电感", "script": "vision_tools/run_tam_pick_lift.py",
          "python": "yolo", "modes": PICK_MODES(), "params": [_pregrasp(("plan", "execute"))]},
         {"id": "zlpfc_pick_lift", "title": "ZLPFC 电抗", "script": "vision_tools/run_zlpfc_pick_lift.py",
          "python": "yolo", "modes": PICK_MODES(), "params": [_state()]},
     ]},
    {"id": "single", "title": "单件抓放到色板", "doc": "第 12–15、17–19、22 节",
     "intro": "一件元件从料盘抓起放到色板。端子和矩形电容只有侧躺模板；橙区只对三种电容开放。",
     "tools": [
         {"id": "component_cycle", "title": "按元件抓放", "script": "vision_tools/run_component_cycle.py",
          "python": "yolo", "modes": PICK_MODES(),
          "params": [_enum("component", "元件", [c for c, _ in COMPONENTS], "zlpfc_reactor"),
                     _state(),
                     _enum("destination", "放到", ("blue", "orange"), "blue",
                           help_text="orange 是电容专用橙区，要先登记放置姿态")],
          "check": "component_cycle"},
     ]},
    {"id": "tam_two_state", "title": "TAM 抓放到蓝板", "doc": "第 4 节",
     "intro": "YOLO 识别 TAM、几何判断竖直或侧躺并选模板，抓起后放到蓝色板。",
     "tools": [
         {"id": "tam_two_state_cycle", "title": "TAM 两状态抓放", "script": "vision_tools/run_tam_two_state_cycle.py",
          "python": "yolo", "modes": PICK_MODES(), "params": [_pregrasp(("plan", "execute"))]},
     ]},
    {"id": "batch", "title": "连续抓放三件", "doc": "第 21、22 节",
     "intro": "每件都重新拍照、读起点；色板初始要留空，夹爪空着并让开视野。放置中心至少间隔 50 mm。",
     "tools": [
         {"id": "terminals_batch", "title": "三个端子到蓝区", "script": "vision_tools/run_terminals_batch.py",
          "python": "yolo",
          "modes": {"photo": {"label": "只拍照核对", "args": [], "risks": ["camera"], "timeout_s": 300,
                              "help": "核对检出 3 个端子实例、模板能加载；不连接机器人"},
                    "execute": {"label": "真机执行", "args": ["--execute"],
                                "risks": ["camera", "motion", "gripper"], "timeout_s": 1200,
                                "help": "依次抓放 3 个端子实例"}},
          "params": [_num("spacing", "放置中心间距（30–100 mm）", 30, 100, 50, arg="--placement-spacing-mm"),
                     {"name": "strict", "label": "严格模式：必须各有一只 3P/4P/6P，并按下面的顺序",
                      "type": "flag", "arg": "--strict-types", "default": False, "modes": ("execute",),
                      "help": "默认按 YOLO 预测类别选模板，允许重复类别"},
                     {"name": "order", "label": "抓放顺序", "type": "tokens", "arg": "--order",
                      "choices": TERMINALS, "count": 3, "default": list(TERMINALS), "modes": ("execute",),
                      "when": {"strict": True}, "help": "只在严格模式下有效"}],
          "check": "terminals_batch"},
         {"id": "capacitors_batch", "title": "三个电容到橙区", "script": "vision_tools/run_capacitors_batch.py",
          "python": "yolo",
          "modes": {"photo": {"label": "只拍照识别", "args": [], "risks": ["camera"], "timeout_s": 300,
                              "help": "识别三个型号；不连接机器人"},
                    "execute": {"label": "真机执行", "args": ["--execute"],
                                "risks": ["camera", "motion", "gripper"], "timeout_s": 1200,
                                "help": "大圆柱 → 小圆柱 → 矩形电容"}},
          "params": [_num("spacing", "放置中心间距（30–100 mm）", 30, 100, 50, arg="--placement-spacing-mm")]},
     ]},
    {"id": "recognize", "title": "只拍照识别", "doc": "第 3、24 节",
     "intro": "只开相机和 YOLO，不连接机器人。识别结果图会直接显示在页面下方的结果区。",
     "tools": [
         {"id": "yolo_capture", "title": "识别料盘里的 8 类元件", "script": "vision_tools/test_components_yolo.py",
          "python": "yolo", "modes": {"run": {"label": "采图识别", "args": ["--capture"], "risks": ["camera"],
                                               "timeout_s": 300, "help": "头部相机新采一组 RGB-D"}},
          "params": []},
         {"id": "yolo_full_frame", "title": "全画面观察（含色板）", "script": "vision_tools/test_components_yolo.py",
          "python": "yolo",
          "modes": {"run": {"label": "采图识别",
                            "args": ["--capture", "--full-frame", "--imgsz", "1280",
                                     "--weights", "training_runs/components_yolo26s_seg_color_v4/weights/best.pt",
                                     "--capture-config", "configs/head_rgbd_static_cycle_capture.json"],
                            "risks": ["camera"], "timeout_s": 300, "help": "整幅画面，含已放到色板上的元件；只用于观察"}},
          "params": []},
         {"id": "yolo_saved", "title": "识别已保存的 RGB-D", "script": "vision_tools/test_components_yolo.py",
          "python": "yolo",
          "modes": {"run": {"label": "离线识别", "args": [], "risks": [], "timeout_s": 300,
                            "dir_rules": {"capture_dir": "present"},
                            "help": "不开相机，识别某一轮结果目录里的 capture"}},
          "params": [_dir("capture_dir", "采集目录", None, arg="--capture-dir", suggest="capture",
                          help_text="某一轮结果目录里的 capture；下拉里是最近采过的几组，默认最新的一组。不开相机")]},
     ]},
    {"id": "gripper", "title": "左夹爪", "doc": "第 2 节",
     "intro": "只控制左臂夹爪，不启动机械臂运动会话。数值是 0–255 的原始目标值，不是毫米，也不是开口百分比。",
     "tools": [
         {"id": "left_gripper", "title": "左夹爪开合", "script": "vision_tools/set_left_gripper.py",
          "python": "yolo",
          "modes": {"read": {"label": "读取状态", "args": ["--read"], "risks": ["robot_read"], "timeout_s": 60,
                             "help": "只读夹爪反馈"},
                    "position": {"label": "设到指定开口", "args": [], "risks": ["robot_read", "gripper"],
                                 "timeout_s": 60, "help": "0 全开，255 全闭"}},
          "params": [_num("position", "目标值（0 全开 – 255 全闭）", 0, 255, 128, modes=("position",),
                           integer=True, arg="--position")]},
     ]},
    {"id": "heights", "title": "抓取 Z · 放置 Z · 拍照位 · 橙区放置", "doc": "常用、第 20、22 节",
     "intro": "这些工具只改配置或只读机器人反馈，不使能、不移动。改完重新运行抓放命令即可生效，旧计划不能重放。",
     "tools": [
         {"id": "grasp_z", "kind": "grasp_z", "title": "各元件的固定抓取 Z", "doc": "常用、第 20 节",
          "intro": "set_component_grasp_z.py：按元件 × 模板状态查看和修改。写入前自动备份，超出运动范围及余量时拒绝。"},
         {"id": "place_z", "title": "端子的固定放置 Z", "script": "vision_tools/set_component_place_z.py",
          "python": "yolo",
          "modes": {"view": {"label": "查看", "args": [], "risks": [], "timeout_s": 60,
                             "help": "三个端子的放置 Z 及记录一致性"},
                    "set": {"label": "写入", "args": [], "risks": ["config_write"], "timeout_s": 60,
                            "help": "生成设置记录、保存旧配置并同步校验值"}},
          "params": [_enum("component", "改哪些", ("terminals",) + TERMINALS, "terminals", modes=("set",),
                           help_text="terminals = 3P、4P、6P 一起改"),
                     _num("z", "放置 Z（毫米）", -100, 250, -13.0, modes=("set",),
                          help_text="基坐标下法兰的绝对高度，不是增减量")],
          "check": "z_tool"},
         {"id": "observation_pose", "title": "固定拍照位", "script": "vision_tools/set_terminals_observation_pose.py",
          "python": "yolo",
          "modes": {"view": {"label": "查看", "args": [], "risks": [], "timeout_s": 60, "help": "当前拍照位及记录一致性"},
                    "from_current": {"label": "用左臂当前位姿登记", "args": ["--from-current"],
                                     "risks": ["robot_read", "config_write"], "timeout_s": 60,
                                     "help": "先用示教器停到无遮挡的拍照位并停稳；只读反馈，不移动"},
                    "pose": {"label": "按数值设置", "args": [], "risks": ["config_write"], "timeout_s": 60,
                             "help": "工具不会把机器人移到这个点"}},
          "params": [{"name": "pose", "label": "拍照位", "type": "vec6", "arg": "--pose",
                      "fields": (("x", "X (mm)"), ("y", "Y (mm)"), ("z", "Z (mm)"),
                                 ("rz", "RZ (°)"), ("ry", "RY (°)"), ("rx", "RX (°)")),
                      "default": OBSERVATION_POSE_NOW, "modes": ("pose",),
                      "help": "顺序是 X Y Z RZ RY RX，不是 RX/RY/RZ"}]},
         {"id": "capacitors_placement", "title": "电容橙区放置姿态 / 高度",
          "script": "vision_tools/set_capacitors_placement.py", "python": "yolo",
          "modes": {"view": {"label": "查看", "args": [], "risks": [], "timeout_s": 60, "help": "电容专用配置"},
                    "from_current": {"label": "登记当前朝向", "args": ["--from-current"],
                                     "risks": ["robot_read", "config_write"], "timeout_s": 60,
                                     "help": "先用示教器调好放置朝向并停稳；只登记 RZ/RY/RX，不登记高度"},
                    "height_from_current": {"label": "登记当前 Z 为放置高度", "args": ["--height-from-current"],
                                            "risks": ["robot_read", "config_write"], "timeout_s": 60,
                                            "help": "在实际放置深度停稳后读当前法兰 Z，三个电容共用"},
                    "set_z": {"label": "按数值设置放置高度", "args": [], "risks": ["config_write"], "timeout_s": 60,
                              "help": "三个电容共用"}},
          "params": [_num("z", "放置 Z（毫米）", -100, 250, -13.0, modes=("set_z",),
                          help_text="基坐标下法兰的绝对高度，不是增减量")]},
     ]},
    {"id": "calibration", "title": "手眼标定 · 螺丝尖端 TCP 标定", "doc": "第 6、7 节",
     "intro": "采集是交互式的：程序只采图、读法兰反馈，姿态由人用示教器调整。在页面下方输入 START、按回车采样，输 q 暂停。",
     "tools": [
         {"id": "handeye", "title": "头部相机—左臂手眼标定", "script": "vision_tools/calibrate_head_camera.py",
          "python": "lerobot06",
          "modes": {"plan": {"label": "只看计划", "args": [], "risks": [], "timeout_s": 60, "help": "不访问设备"},
                    "collect": {"label": "新建采样会话", "args": ["--collect"],
                                "risks": ["camera", "robot_read", "interactive"],
                                "timeout_s": INTERACTIVE_TIMEOUT_S, "dir_rules": {"output": "missing"},
                                "help": "输入大写 START 开始；默认 12 组拟合 + 4 组验证，每组采 3 帧；完成后自动计算"},
                    "resume": {"label": "继续已有会话", "args": ["--collect", "--resume"],
                               "risks": ["camera", "robot_read", "interactive"], "timeout_s": INTERACTIVE_TIMEOUT_S,
                               "dir_rules": {"output": "present"}, "help": "固定关系完全没变时接着采"},
                    "solve": {"label": "只重新计算", "args": ["--solve-only"], "risks": [], "timeout_s": 600,
                              "dir_rules": {"output": "present"}, "help": "不访问设备"}},
          "params": [_enum("config", "标定板配置",
                           ("configs/head_aruco100_handeye_20261204.json",
                            "configs/head_checkerboard_handeye_20261117.json"),
                           "configs/head_aruco100_handeye_20261204.json", arg="--config",
                           help_text="当前新板是 100 mm ArUco；棋盘格是旧板"),
                     _dir("output", "会话目录（calibration_runs/ 下）", "calibration_runs/head_{stamp}",
                          help_text="新建时目录必须不存在；重复标定换一个新名字",
                          modes=("collect", "resume", "solve"))],
          "dir_roots": ("calibration_runs",)},
         {"id": "point_tcp", "title": "螺丝尖端临时 TCP 位置标定", "script": "vision_tools/calibrate_point_tcp.py",
          "python": "lerobot06",
          "modes": {"collect": {"label": "新建采样会话", "args": ["--collect"], "risks": ["robot_read", "interactive"],
                                "timeout_s": INTERACTIVE_TIMEOUT_S, "dir_rules": {"output": "missing"},
                                "help": "同一根螺丝反复轻触同一点；默认 6 组拟合 + 2 组验证"},
                    "resume": {"label": "继续已有会话", "args": ["--collect", "--resume"],
                               "risks": ["robot_read", "interactive"], "timeout_s": INTERACTIVE_TIMEOUT_S,
                               "dir_rules": {"output": "present"}, "help": "固定关系未变时接着采"},
                    "solve": {"label": "只重新计算", "args": ["--solve-only"], "risks": [], "timeout_s": 600,
                              "dir_rules": {"output": "present"}, "help": "不访问设备"}},
          "params": [_dir("output", "会话目录（calibration_runs/ 下）", "calibration_runs/tcp_screw_{stamp}")],
          "fixed": ["--config", "configs/tcp_pivot_screw_tip_20261117.json"],
          "dir_roots": ("calibration_runs",)},
     ]},
    {"id": "camera", "title": "相机采集与排查", "doc": "第 8 节",
     "intro": "头部相机 CP065630013W：彩色 1280×720 MJPG、深度 1280×800 Y16，两路 30 帧/秒。出现 uvc_open failed 先查占用程序。",
     "tools": [
         {"id": "camera_profiles", "title": "列出相机支持的视频流", "script": "camera_tools/capture_orbbec_rgbd.py",
          "python": "lerobot06",
          "modes": {"run": {"label": "查看", "args": ["--list-profiles"], "risks": [], "timeout_s": 60,
                            "help": "不开流、不动臂"}},
          "params": [], "fixed": ["--config", "configs/head_rgbd_capture_plan_20261112_01.json"]},
         {"id": "camera_capture", "title": "只采一组 RGB-D", "script": "camera_tools/capture_orbbec_rgbd.py",
          "python": "lerobot06",
          "modes": {"run": {"label": "采图", "args": ["--capture"], "risks": ["camera"], "timeout_s": 120,
                            "help": "不识别、不动臂"}},
          "params": [], "fixed": ["--config", "configs/head_rgbd_capture_plan_20261112_01.json"]},
         {"id": "lsusb", "title": "查看 USB 连接速度", "script": None, "python": None,
          "modes": {"run": {"label": "查看", "args": [], "risks": [], "timeout_s": 30,
                            "help": "相机应以 USB 3 速率连接"}},
          "params": [], "fixed": ["lsusb", "-t"]},
     ]},
    {"id": "templates", "title": "重新录制抓取模板", "doc": "第 11 节、全部元件模板录制指令",
     "intro": "顺序：放好零件 → 采集参考图 → 用示教器把夹爪对到抓取位并停稳 → 登记抓取位。采图和登记间隔不超过 30 分钟。",
     "tools": [
         {"id": "template_status", "title": "查看模板准备进度",
          "script": "vision_tools/prepare_component_grasps.py", "python": "yolo",
          "modes": {"run": {"label": "查看", "args": ["status"], "risks": [], "timeout_s": 120,
                            "help": "不访问相机或机器人"}},
          "params": []},
         {"id": "template_observe", "title": "采集参考图（统一入口）",
          "script": "vision_tools/record_grasp_template.py", "python": "yolo",
          "modes": {"run": {"label": "采图", "args": ["observe"], "risks": ["camera"], "timeout_s": 300,
                            "dir_rules": {"output": "missing"},
                            "help": "新采 RGB-D 并识别型号；不读机器人。看 target_detail_4x.png 确认掩膜完整"}},
          "params": [_enum("component", "元件", [c for c, _ in ALL_PARTS], "terminal_3p"),
                     _state("side", ("upright", "side")),
                     _dir("output", "输出目录（必须不存在）",
                          "vision_reports/{component}_{state}_manual_{stamp}",
                          help_text="登记时要用同一个目录")],
          "check": "template"},
         {"id": "template_register", "title": "登记抓取位（统一入口）",
          "script": "vision_tools/record_grasp_template.py", "python": "yolo",
          "modes": {"run": {"label": "登记", "args": ["register", "--confirm-grasp-pose-and-scene-unchanged"],
                            "risks": ["robot_read", "config_write"], "timeout_s": 180,
                            "dir_rules": {"observation": "present"},
                            "help": "只读两次法兰并检查停稳；把本次示教 Z 设为固定抓取 Z，更新注册表"}},
          "params": [_dir("observation", "参考图目录（采集参考图时填的那个）", None,
                          help_text="vision_reports/ 下，采集后 30 分钟内"),
                     _pregrasp((), 128),
                     _num("z_min", "本元件模板的软件 Z 下限", -60, 30, -16.0, arg="--z-min",
                          help_text="示教 Z 需不低于此值加 3 mm 余量")],
          "check": "template"},
         {"id": "template_observe_legacy", "title": "采集参考图（旧入口）",
          "script": "vision_tools/prepare_component_grasps.py", "python": "yolo",
          "modes": {"run": {"label": "采图", "args": ["observe"], "risks": ["camera"], "timeout_s": 300,
                            "dir_rules": {"output": "missing"},
                            "help": "新采 RGB-D 并识别；登记时要选方向线索"}},
          "params": [_enum("component", "元件", [c for c, _ in COMPONENTS], "zlpfc_reactor"),
                     _state("upright"),
                     _dir("output", "输出目录（必须不存在）",
                          "vision_reports/{component}_{state}_teaching_{stamp}")],
          "check": "template"},
         {"id": "template_register_legacy", "title": "登记抓取位（旧入口，要选方向线索）",
          "script": "vision_tools/prepare_component_grasps.py", "python": "yolo",
          "modes": {"run": {"label": "登记", "args": ["register", "--confirm-grasp-pose-and-scene-unchanged"],
                            "risks": ["robot_read", "config_write"], "timeout_s": 180,
                            "dir_rules": {"observation": "present"},
                            "help": "只读两次法兰并检查停稳；按所选方向线索登记抓取位"}},
          "params": [_dir("observation", "参考图目录", None),
                     _enum("axis", "方向线索", AXES, "silhouette", arg="--axis"),
                     _pregrasp((), 128)],
          "check": "template"},
     ]},
    {"id": "state_refs", "title": "补采薄膜电容状态参考（历史方案）", "doc": "第 16 节",
     "intro": "矩形电容现在统一用低 Z 侧躺模板，抓放不再用这批参考，入口只作备用。每摆好一张按回车拍照，Ctrl-C 结束。",
     "tools": [
         {"id": "film_state_references", "title": "薄膜电容状态参考",
          "script": "vision_tools/component_state_references.py", "python": "yolo",
          "modes": {"run": {"label": "开始补采", "args": [], "risks": ["camera", "interactive"],
                            "timeout_s": INTERACTIVE_TIMEOUT_S, "help": "只采相机，不连接机器人"}},
          "params": [_state("upright"),
                     _num("count", "张数", 1, 30, 5, integer=True, arg="--count")],
          "fixed": ["--component", "capacitor_film"]},
     ]},
]

#: 《常用指令.md》代码块里出现过的全部脚本：文档加了新脚本时，下面的测试会提醒把清单补上
SCRIPTS_IN_DOC = (
    "vision_tools/run_tam_pick_lift.py", "vision_tools/run_zlpfc_pick_lift.py",
    "vision_tools/set_component_grasp_z.py", "vision_tools/set_left_gripper.py",
    "vision_tools/test_components_yolo.py", "vision_tools/run_tam_two_state_cycle.py",
    "vision_tools/calibrate_head_camera.py", "vision_tools/calibrate_point_tcp.py",
    "camera_tools/capture_orbbec_rgbd.py", "vision_tools/prepare_component_grasps.py",
    "vision_tools/run_component_cycle.py", "vision_tools/component_state_references.py",
    "vision_tools/set_component_place_z.py", "vision_tools/set_terminals_observation_pose.py",
    "vision_tools/run_terminals_batch.py", "vision_tools/set_capacitors_placement.py",
    "vision_tools/run_capacitors_batch.py", "vision_tools/record_grasp_template.py",
)


def iter_tools(catalog=CATALOG):
    for family in catalog:
        for tool in family["tools"]:
            yield family, tool


def find_tool(tool_id, catalog=CATALOG):
    for family, tool in iter_tools(catalog):
        if tool["id"] == tool_id:
            return family, tool
    raise ValueError(f"清单里没有这个工具：{tool_id}")


# ---------------------------------------------------------------- 参数校验与拼参数

_REL_DIR = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-./]{0,199}")


def check_relative_dir(value) -> str:
    """目录参数一律写成相对视觉工程的路径：字母数字下划线短横线和 /，不能有 ..。"""
    if not isinstance(value, str) or not _REL_DIR.fullmatch(value) or ".." in value.split("/"):
        raise ValueError("目录要写成相对视觉工程的路径，只能含字母、数字、下划线、短横线和 /，不能有 ..")
    return value.rstrip("/")


def _incomplete_tail(data: bytes) -> int:
    """字节串结尾不完整的 UTF-8 字符占几个字节（0～3）：按 limit 切日志时不把汉字切成两半。"""
    for back in range(1, min(4, len(data)) + 1):
        byte = data[len(data) - back]
        if byte < 0x80:
            return 0
        if byte >= 0xC0:
            need = 2 if byte < 0xE0 else 3 if byte < 0xF0 else 4
            return back if need > back else 0
    return 0


def _fmt_number(value) -> str:
    """整数原样；小数最多 6 位小数、去掉末尾的 0——和页面命令预览的写法一致，预览里是什么数就执行什么数。"""
    if isinstance(value, int):
        return str(int(value))
    text = f"{float(value):.6f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def _check_number(param, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{param['label']} 必须是数字")
    if param["type"] == "int" and not isinstance(value, int):
        raise ValueError(f"{param['label']} 必须是整数")
    if not param["min"] <= value <= param["max"]:
        raise ValueError(f"{param['label']} 要在 {param['min']}～{param['max']} 之间")
    return _fmt_number(value)


def build_argv(tool: dict, mode: str, params: dict) -> tuple[list[str], list[str], float]:
    """按清单把页面填的参数拼成参数列表；返回 (脚本之后的参数, 风险标签, 超时秒数)。不查目录是否存在。"""
    spec = tool["modes"][mode]
    if not isinstance(params, dict):
        raise ValueError("params 必须是对象")
    args = list(spec["args"])
    for param in tool.get("params") or []:
        if param.get("modes") and mode not in param["modes"]:
            continue
        if param.get("when") and any(params.get(k) != v for k, v in param["when"].items()):
            continue
        name, kind, arg = param["name"], param["type"], param["arg"]
        value = params.get(name, param.get("default"))
        if kind == "flag":
            if not isinstance(value, bool):
                raise ValueError(f"{param['label']} 要是 true 或 false")
            if value:
                args.append(arg)
            continue
        if value is None:
            raise ValueError(f"缺少参数：{param['label']}")
        if kind == "enum":
            if value not in param["choices"]:
                raise ValueError(f"{param['label']} 只能是：" + "、".join(map(str, param["choices"])))
            value = str(value)
        elif kind in ("int", "float"):
            value = _check_number(param, value)
        elif kind == "dir":
            value = check_relative_dir(value)
        elif kind == "vec6":
            if not isinstance(value, (list, tuple)) or len(value) != len(param["fields"]):
                raise ValueError(f"{param['label']} 要按顺序填 {len(param['fields'])} 个数")
            value = [_check_number({"label": label, "type": "float", "min": -5000, "max": 5000}, v)
                     for (_, label), v in zip(param["fields"], value)]
        elif kind == "tokens":
            if (not isinstance(value, (list, tuple)) or len(value) != param["count"]
                    or any(v not in param["choices"] for v in value) or len(set(value)) != len(value)):
                raise ValueError(f"{param['label']} 要是 {param['count']} 个不同的：" + "、".join(param["choices"]))
            value = [str(v) for v in value]
        else:
            raise ValueError(f"未知的参数类型：{kind}")
        args.append(arg)
        args.extend(value if isinstance(value, list) else [value])
    return args, list(spec["risks"]), float(spec["timeout_s"])


def _check_component_cycle(tool, mode, params):
    if params.get("component") in SIDE_ONLY and params.get("state") == "upright":
        raise ValueError("端子和矩形电容只登记了侧躺模板，状态请选 auto 或 side")
    if params.get("destination", "blue") == "orange" and params.get("component") not in CAPACITORS:
        raise ValueError("橙区只对三种电容开放")


def _check_z_tool(tool, mode, params):
    if mode in ("set", "set_z") and "z" not in params:
        raise ValueError("写入放置 Z 需要填 z")


def _check_terminals_batch(tool, mode, params):
    if mode == "execute" and params.get("strict"):
        order = params.get("order")
        if not isinstance(order, list) or sorted(order) != sorted(TERMINALS):
            raise ValueError("严格模式下 3P、4P、6P 必须各出现一次")


def _check_template(tool, mode, params):
    if params.get("component") in SIDE_ONLY and params.get("state") == "upright":
        raise ValueError("端子和矩形电容只录侧躺，状态请选 side")


TOOL_CHECKS = {
    "component_cycle": _check_component_cycle,
    "z_tool": _check_z_tool,
    "terminals_batch": _check_terminals_batch,
    "template": _check_template,
}


def resolve_python(vision_root: Path, kind: str | None) -> Path:
    if kind == "yolo":
        return Path(vision_root) / ".venv-yolo/bin/python"
    if kind == "lerobot06":
        return Path(LEROBOT_PYTHON)
    raise ValueError(f"未知的解释器：{kind}")


def command_line(tool: dict, mode: str, params: dict, vision_root: Path) -> list[str]:
    """完整命令行（和文档里手敲的一致），页面显示和日志留档用。"""
    args, _risks, _timeout = build_argv(tool, mode, params)
    fixed = list(tool.get("fixed") or [])
    if tool.get("script") is None:
        return [*fixed, *args]
    return [str(resolve_python(vision_root, tool.get("python"))), tool["script"], *fixed, *args]


def needs_confirm(risks) -> bool:
    return any(r in CONFIRM_RISKS for r in risks)


def touches_robot(risks) -> bool:
    return any(r in ROBOT_RISKS for r in risks)


def moves_hardware(risks) -> bool:
    return any(r in ("motion", "gripper") for r in risks)


# ---------------------------------------------------------------- 运行器

def _default_alive(pid: int, pid_start=None) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(") ", 1)[1].split(" ", 1)[0] != "Z"
    except (OSError, IndexError):
        return True


def _pid_start(pid: int):
    try:
        return int(Path(f"/proc/{pid}/stat").read_text().split(") ", 1)[1].split()[19])
    except (OSError, IndexError, ValueError):
        return None


class ToolRunner:
    """一次只跑一个工具；状态落盘，后端重启后还能接着看日志和停止。"""

    STOP_STEPS = ((signal.SIGINT, 20.0), (signal.SIGTERM, 10.0), (signal.SIGKILL, 5.0))
    FILE_ROOTS = ("vision_reports", "calibration_runs", "camera_reports", "configs")
    DIR_ROOTS = ("vision_reports", "calibration_runs", "camera_reports")      # 目录参数可以放的位置（只采 RGB-D 的输出在 camera_reports）
    CAPTURE_SUBPATHS = ("observation/recognition/capture", "initial_observation/recognition/capture", "capture")
    IMAGE_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
    TEXT_EXT = (".json", ".jsonl", ".txt", ".md", ".log", ".csv")
    MAX_IMAGE_BYTES = 32 << 20
    MAX_TEXT_BYTES = 4 << 20

    def __init__(self, *, vision_root, mission_dir: Path, popen=subprocess.Popen, alive=_default_alive,
                 allow_motion=lambda: True, mission_running=lambda: None, guards=()):
        self._vision_root = vision_root        # Path 或返回 Path 的函数（视觉工程路径取自任务配置）
        self.mission_dir = Path(mission_dir)
        self.state_path = self.mission_dir / ".web_tool.json"
        self.lock_path = self.mission_dir / ".mission2.lock"
        self.log_dir = self.mission_dir / "logs"
        self._popen = popen
        self._alive = staticmethod(alive)
        self._allow_motion = allow_motion
        self._mission_running = mission_running
        self._guards = guards                # 同事训练检查、单写者检查的可调用对象（或它们的元组）；不通过时抛异常
        self._lock = threading.RLock()
        self._proc = None
        self._parsed = (None, -1, [])

    def vision_root(self) -> Path:
        value = self._vision_root() if callable(self._vision_root) else self._vision_root
        if not isinstance(value, Path):
            raise ValueError(f"视觉工程路径配置不对：{value!r}")
        return value.resolve()

    # -- 清单与当前值 ---------------------------------------------------------

    def catalog(self) -> dict:
        return {"families": CATALOG,
                "risks": {k: {"label": v[0], "help": v[1]} for k, v in RISKS.items()},
                "confirm_risks": list(CONFIRM_RISKS), "components": [{"id": c, "name": n} for c, n in ALL_PARTS]}

    def current(self) -> dict:
        """直接读几份配置文件给页面做总览；读不到的项单独报错，不影响其它。"""
        root = self.vision_root()

        def read(rel):
            data = json.loads((root / rel).read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("不是 JSON 对象")
            return data

        def safe(action):
            try:
                return {"ok": True, "value": action()}
            except Exception as exc:  # noqa: BLE001 - 单项读不到不影响其余
                return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

        def motion():
            cfg = read("configs/program2_tam_side_trial_20261119_08.json")
            return {k: cfg.get(k) for k in (
                "handeye_file", "workspace_limits", "fixed_place_z_base_mm_by_component",
                "fixed_place_orientation_rz_ry_rx_deg", "free_space_motion", "descent_speed_mm_s",
                "contact_approach_distance_mm", "contact_approach_speed_mm_s", "rotation_speed_deg_s",
                "grasp_position_compensation_base_xyz_mm")}

        def orange():
            cfg = read("configs/capacitors_orange_placement.json")
            return {k: cfg.get(k) for k in ("fixed_place_orientation_rz_ry_rx_deg",
                                            "fixed_place_z_base_mm_by_component")}

        return {
            "vision_root": str(root),
            "motion": safe(motion),
            "observation_pose": safe(lambda: read("configs/terminals_observation_pose.json")
                                     .get("pose_xyz_rz_ry_rx_mm_deg")),
            "orange": safe(orange),
            "checked_at": time.time(),
        }

    def reports(self, limit: int = 40) -> dict:
        """最近的结果目录，给「选一个已有目录」的下拉用。"""
        limit = max(1, min(int(limit), 200))
        items = []
        for name in ("vision_reports", "calibration_runs"):
            base = self.vision_root() / name
            if not base.is_dir():
                continue
            for path in base.iterdir():
                try:
                    if path.is_dir() and not path.name.startswith("."):
                        items.append({"root": name, "name": path.name, "rel": f"{name}/{path.name}",
                                      "mtime": path.stat().st_mtime})
                except OSError:
                    continue
        items.sort(key=lambda row: row["mtime"], reverse=True)
        return {"items": items[:limit],
                "captures": self._captures([row for row in items[:100] if row["root"] == "vision_reports"], limit)}

    def _captures(self, rows: list, limit: int) -> list:
        """最近采过图的 capture 目录（带 capture_report.json 的才算），给「离线识别」选输入用。"""
        found = []
        for row in rows:
            for sub in self.CAPTURE_SUBPATHS:
                path = self.vision_root() / row["rel"] / sub
                try:
                    if (path / "capture_report.json").is_file():
                        found.append({"rel": f"{row['rel']}/{sub}", "mtime": path.stat().st_mtime})
                        break
                except OSError:
                    continue
        base = self.vision_root() / "camera_reports"
        if base.is_dir():
            for path in base.iterdir():
                try:
                    if path.is_dir() and (path / "capture_report.json").is_file():
                        found.append({"rel": f"camera_reports/{path.name}", "mtime": path.stat().st_mtime})
                except OSError:
                    continue
        found.sort(key=lambda row: row["mtime"], reverse=True)
        return found[:limit]

    # -- 状态 -----------------------------------------------------------------

    def _state(self):
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return data if isinstance(data, dict) else None

    def _save(self, state: dict) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_name(self.state_path.name + ".tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.state_path)

    def running(self):
        """在跑的工具；进程已经不在但还没标结束的（后端重启过），顺手标上。"""
        st = self._state()
        if not st or st.get("ended"):
            return None
        if self._alive(int(st["pid"]), st.get("pid_start")):
            return st
        with self._lock:
            current = self._state()
            if current and not current.get("ended"):
                current.update(ended=time.time(), exit_code=current.get("exit_code"))
                self._save(current)
        return None

    def _wait_gone(self, pid: int, pid_start, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not self._alive(pid, pid_start):
                return True
            time.sleep(0.2)
        return not self._alive(pid, pid_start)

    # -- 启动 -----------------------------------------------------------------

    def _assert_free(self, risks: list[str]) -> None:
        if moves_hardware(risks) and not self._allow_motion():
            raise PermissionError("后端以 --no-motion 启动，只读，不能动臂或动夹爪")
        if self.running():
            raise RuntimeError("已有一个调试工具在运行，等它结束或先停止")
        mission = self._mission_running()
        if mission:
            raise RuntimeError(f"mission2 正在运行（pid {mission.get('pid')}），不能启动调试工具")
        if touches_robot(risks):
            for guard in (self._guards() if callable(self._guards) else self._guards):
                guard()

    def _check_dirs(self, tool: dict, mode: str, params: dict, root: Path) -> list[str]:
        """目录参数：位置只能在指定根目录下；新建会话的目录必须不存在，继续/计算用的必须存在。"""
        checked = []
        for param in tool.get("params") or []:
            rule = tool["modes"][mode].get("dir_rules", {}).get(param["name"])
            applies = not param.get("modes") or mode in param["modes"]
            if param["type"] != "dir" or rule is None or not applies:
                continue
            value = check_relative_dir(params.get(param["name"]))
            roots = tool.get("dir_roots") or [name for name in self.DIR_ROOTS if value.startswith(name + "/")]
            if not roots:
                raise ValueError(f"{param['label']} 要放在 " + "、".join(self.DIR_ROOTS) + " 下")
            exists = (root / value).is_dir()
            if rule == "missing" and exists:
                raise ValueError(f"目录已经存在：{value}（新建会话要换一个名字）")
            if rule == "present" and not exists:
                raise FileNotFoundError(f"目录不存在：{value}")
            checked.append(value)
        return checked

    def run(self, body: dict) -> dict:
        tool_id, mode = body.get("tool"), body.get("mode")
        if not isinstance(tool_id, str) or not isinstance(mode, str):
            raise ValueError("需要 tool（工具 id）和 mode（跑法）")
        family, tool = find_tool(tool_id)
        if tool.get("kind") == "grasp_z":
            raise ValueError("抓取 Z 走任务后端原有的 /api/grasp-z 接口")
        if mode not in tool["modes"]:
            raise ValueError(f"{tool['title']} 没有这种跑法：{mode}")
        params = body.get("params") or {}
        args, risks, timeout = build_argv(tool, mode, params)
        if needs_confirm(risks) and body.get("confirm") is not True:
            raise ValueError("这一步会" + "、".join(RISKS[r][0] for r in risks if r in CONFIRM_RISKS)
                             + "，需要 confirm:true")
        TOOL_CHECKS.get(tool.get("check"), lambda *_: None)(tool, mode, params)
        root = self.vision_root()
        self._check_dirs(tool, mode, params, root)
        if tool.get("script") is not None:
            interpreter = resolve_python(root, tool.get("python"))
            if not os.access(interpreter, os.X_OK):
                raise FileNotFoundError(f"解释器不可执行：{interpreter}")
            if not (root / tool["script"]).is_file():
                raise FileNotFoundError(f"视觉工程里找不到：{tool['script']}")
        full = command_line(tool, mode, params, root)
        spec = tool["modes"][mode]
        title = f"{tool['title']} · {spec['label']}"
        interactive = "interactive" in risks
        with self._lock:
            self._assert_free(risks)
            self.mission_dir.mkdir(parents=True, exist_ok=True)
            self.log_dir.mkdir(parents=True, exist_ok=True)
            now = time.time()
            log_path = self.log_dir / (f"tool_{time.strftime('%Y%m%d_%H%M%S', time.localtime(now))}"
                                       f"_{int(now % 1 * 1e6):06d}.log")
            # 运动锁交给子进程持有（pass_fds）：后端万一被杀，锁也要等工具结束才放
            with self.lock_path.open("a") as lock:
                try:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise RuntimeError("mission2 或别的调试工具正占着运动锁，拒绝启动") from None
                with log_path.open("a", encoding="utf-8") as log:
                    log.write(f"===== {time.strftime('%F %T')} {tool_id} / {mode} =====\n$ {' '.join(full)}\n")
                    log.flush()
                    proc = self._popen(full, cwd=root, stdin=subprocess.PIPE if interactive else subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT, text=True,
                                       start_new_session=True, pass_fds=(lock.fileno(),),
                                       env=dict(os.environ, PYTHONUNBUFFERED="1"))
            self._proc = proc
            state = {"pid": proc.pid, "pid_start": _pid_start(proc.pid), "started": time.time(),
                     "tool": tool_id, "mode": mode, "title": title, "family": family["title"],
                     "risks": risks, "interactive": interactive, "timeout_s": timeout,
                     "argv": full, "log_path": str(log_path), "params": params}
            self._save(state)
            self._parsed = (None, -1, [])
            threading.Thread(target=self._monitor, args=(proc, state, timeout), daemon=True,
                             name=f"tool-{tool_id}").start()
            logger.info("调试工具已启动 pid=%s %s", proc.pid, title)
            return {"pid": proc.pid, "started": state["started"], "title": title, "argv": full,
                    "risks": risks, "log_path": str(log_path), "interactive": interactive}

    def _monitor(self, proc, state: dict, timeout: float) -> None:
        """等工具退出并落盘；超过清单里的超时就按停止的节奏结束它。"""
        pid, timed_out = state["pid"], False
        try:
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out, code = True, None
            self._escalate(pid, state.get("pid_start"))
            try:
                code = proc.wait(timeout=10)
            except Exception:  # noqa: BLE001 - 已经发过 SIGKILL，等不到就按未知处理
                code = None
        except Exception as exc:  # noqa: BLE001
            logger.exception("等待调试工具退出失败")
            code = None
        stdin = getattr(proc, "stdin", None)
        if hasattr(stdin, "close"):
            with contextlib.suppress(Exception):  # noqa: BLE001 - 收尾出任何错都不能挡住下面的「标结束」
                stdin.close()
        with self._lock:
            current = self._state()
            if current and current.get("pid") == pid:
                current.update(ended=time.time(), exit_code=code, timed_out=timed_out)
                self._save(current)
            if self._proc is proc:
                self._proc = None

    # -- 停止、输入、状态 -------------------------------------------------------

    def _escalate(self, pid: int, pid_start) -> list[str]:
        """SIGINT → SIGTERM → SIGKILL，逐级发到整个进程组（和任务停止同一套节奏）。"""
        actions = []
        for sig, wait in self.STOP_STEPS:
            if not self._alive(pid, pid_start):
                break
            try:
                os.killpg(pid, sig)
            except ProcessLookupError:
                break
            except PermissionError:
                logger.warning("没有权限给进程组 %s 发信号", pid)
                break
            actions.append(signal.Signals(sig).name)
            if self._wait_gone(pid, pid_start, wait):
                break
        return actions

    def stop(self, body: dict) -> dict:
        if body.get("confirm") is not True:
            raise ValueError("停止需要 confirm:true")
        with self._lock:
            st = self._state()
            if not st or st.get("ended") or not self._alive(int(st["pid"]), st.get("pid_start")):
                raise RuntimeError("没有在运行的调试工具")
            st["stop_requested"] = True
            self._save(st)
            pid, pid_start = int(st["pid"]), st.get("pid_start")
        # 逐级升级最长要 35 秒，超过 ps 代理的 8 秒超时：放到后台做，这里立刻返回
        threading.Thread(target=self._escalate, args=(pid, pid_start), daemon=True, name="tool-stop").start()
        return {"stopping": True, "pid": pid}

    def send_input(self, body: dict) -> dict:
        text = body.get("text", "")
        if not isinstance(text, str) or len(text) > 200 or "\n" in text or "\r" in text:
            raise ValueError("text 必须是不带换行的一短行")
        with self._lock:
            proc, st = self._proc, self._state()
            if not st or st.get("ended") or not self._alive(int(st["pid"]), st.get("pid_start")):
                raise RuntimeError("当前没有在运行的交互式工具")
            if proc is None or getattr(proc, "stdin", None) is None:
                raise RuntimeError("后端重启过，接不上这个进程的输入；请停止后重新运行")
            try:
                proc.stdin.write(text + "\n")
                proc.stdin.flush()
            except OSError as exc:
                raise RuntimeError("进程的输入已经关闭，它可能正要退出") from exc
        return {"sent": text}

    def log(self, offset: int = 0, limit: int = 64000) -> dict:
        st = self._state()
        path = Path(st["log_path"]) if st and st.get("log_path") else None
        if path is None or not path.exists():
            return {"text": "", "size": 0, "next": 0}
        size = path.stat().st_size
        limit = max(4, int(limit))          # 至少装得下一个汉字
        start = max(0, size - limit) if offset <= 0 else offset
        with path.open("rb") as handle:
            handle.seek(start)
            data = handle.read(limit)
        if start > 0:
            # 从中间开始读（只取日志尾部）：开头是被切开的汉字的后半截就丢掉
            cut = 0
            while cut < len(data) and cut < 3 and 0x80 <= data[cut] < 0xC0:
                cut += 1
            start, data = start + cut, data[cut:]
        data = data[:len(data) - _incomplete_tail(data)]      # 结尾不完整的汉字留给下一段
        return {"text": data.decode("utf-8", errors="replace"), "size": size, "next": start + len(data)}

    def _result_dirs(self, st: dict) -> list[dict]:
        """这一轮的结果目录：页面填的目录参数在前，日志里出现的、确实存在的目录在后。"""
        root = self.vision_root()
        found, seen = [], set()

        def add(path):
            try:
                resolved = Path(path).resolve()
                rel = resolved.relative_to(root)
            except (OSError, ValueError):
                return
            key = str(resolved)
            if key in seen or not resolved.is_dir() or not rel.parts:
                return
            if rel.parts[0] not in self.FILE_ROOTS:
                return
            seen.add(key)
            found.append({"path": key, "rel": str(rel)})

        for value in (st.get("params") or {}).values():
            if isinstance(value, str):
                add(root / value)
        for item in self._dirs_in_log(st):
            add(item["path"])
        return found[:10]

    def _dirs_in_log(self, st: dict) -> list[dict]:
        """程序打印的「结果目录：…」这类路径；日志没变长就不重新解析。"""
        path = Path(st["log_path"]) if st.get("log_path") else None
        if path is None or not path.exists():
            return []
        try:
            size = path.stat().st_size
            with path.open("rb") as handle:
                handle.seek(max(0, size - 400_000))
                text = handle.read().decode("utf-8", errors="replace")
        except OSError:
            return []
        cached_pid, cached_size, cached = self._parsed
        if cached_pid == st.get("pid") and cached_size == size:
            return cached
        root = self.vision_root().resolve()
        pattern = re.compile(re.escape(str(root)) + r"/(?:" + "|".join(self.FILE_ROOTS) + r")/[^\s'\"，。；）)]*")
        items = []
        for match in pattern.finditer(text):
            try:
                resolved = Path(match.group(0).rstrip("/.:：")).resolve()
                rel = resolved.relative_to(root)
            except (OSError, ValueError):
                continue
            if resolved.is_dir() and rel.parts:
                items.append({"path": str(resolved), "rel": str(rel)})
        self._parsed = (st.get("pid"), size, items)
        return items

    def status(self, offset: int = 0, limit: int = 64000) -> dict:
        st = self._state()
        if not st:
            return {"running": False, "outcome": None, "tool": None,
                    "log": {"text": "", "size": 0, "next": 0}, "result_dirs": []}
        run = self.running()
        exit_code = st.get("exit_code")
        outcome = None
        if not run:
            if st.get("stop_requested") or exit_code in (130, -int(signal.SIGINT)):
                outcome = "stopped"
            elif st.get("timed_out"):
                outcome = "timeout"
            elif exit_code is None:
                outcome = "unknown"
            elif exit_code == 0:
                outcome = "ok"
            else:
                outcome = "failed"
        return {"running": bool(run), "outcome": outcome,
                "tool": {k: st.get(k) for k in ("tool", "mode", "title", "family", "risks", "interactive",
                                                "argv", "log_path", "pid", "started", "ended", "exit_code")},
                "elapsed_s": round(time.time() - float(st["started"]), 1) if run else None,
                "log": self.log(offset, limit),
                "result_dirs": self._result_dirs(st)}

    def health(self) -> dict:
        run = self.running()
        return {"running": bool(run), "tool": run.get("tool") if run else None,
                "title": run.get("title") if run else None}

    # -- 结果文件（只读，限 FILE_ROOTS）---------------------------------------------

    def _resolve(self, path) -> Path:
        """绝对路径或相对视觉工程的路径都行，解析后必须落在结果目录（FILE_ROOTS）之下。"""
        if not isinstance(path, str) or not path or len(path) > 400 or "\x00" in path:
            raise ValueError("路径无效")
        root = self.vision_root().resolve()
        target = Path(path)
        target = (target if target.is_absolute() else root / target).resolve()
        for name in self.FILE_ROOTS:
            base = root / name
            if target == base or base in target.parents:
                return target
        raise PermissionError("只能看 " + "、".join(self.FILE_ROOTS) + " 下的文件")

    def list_dir(self, path: str, limit: int = 500) -> dict:
        target = self._resolve(path or "vision_reports")
        if not target.is_dir():
            raise FileNotFoundError(f"不是目录：{path}")
        entries = []
        for item in target.iterdir():
            try:
                entries.append({"name": item.name, "path": str(item), "dir": item.is_dir(),
                                "size": None if item.is_dir() else item.lstat().st_size,
                                "mtime": item.lstat().st_mtime})
            except OSError:
                continue
        entries.sort(key=lambda row: (not row["dir"], -row["mtime"]))
        return {"path": str(target), "rel": str(target.relative_to(self.vision_root().resolve())),
                "entries": entries[:max(1, min(int(limit), 2000))]}

    def images(self, path: str, limit: int = 80) -> dict:
        """某个目录下（最多三层）的全部图片，新的在前；页面据此排结果图。"""
        base = self._resolve(path)
        if not base.is_dir():
            raise FileNotFoundError(f"不是目录：{path}")
        found = []
        stack = [(base, 0)]
        while stack and len(found) < 400:
            folder, depth = stack.pop()
            try:
                children = list(folder.iterdir())
            except OSError:
                continue
            for item in children:
                try:
                    if item.is_dir():
                        if depth < 2 and not item.name.startswith("."):
                            stack.append((item, depth + 1))
                    elif item.suffix.lower() in self.IMAGE_EXT and not item.is_symlink():
                        found.append((item.lstat().st_mtime, item))
                except OSError:
                    continue
        found.sort(key=lambda row: -row[0])
        items = [{"path": str(item.resolve()), "name": item.name, "rel": str(item.resolve().relative_to(
            self.vision_root().resolve())), "size": item.lstat().st_size} for _mtime, item in found]
        return {"path": str(base), "images": items[:max(1, min(int(limit), 200))]}

    def image(self, path: str):
        target = self._resolve(path)
        if not target.is_file() or target.suffix.lower() not in self.IMAGE_EXT or target.stat().st_size > self.MAX_IMAGE_BYTES:
            raise FileNotFoundError("不是可显示的图片文件")
        kind = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                ".webp": "image/webp", ".bmp": "image/bmp"}[target.suffix.lower()]
        return target.read_bytes(), kind

    def text(self, path: str, max_bytes: int = 262144):
        """结果目录里的 json / md / 日志。小的整份读；超过上限的只读末尾（运动事件这类长文件看最后一段最有用）。"""
        target = self._resolve(path)
        if not target.is_file() or target.suffix.lower() not in self.TEXT_EXT:
            raise FileNotFoundError("只能看 json / jsonl / txt / md / log / csv 文本文件")
        size = target.stat().st_size
        max_bytes = max(1024, min(int(max_bytes), self.MAX_TEXT_BYTES))
        with target.open("rb") as handle:
            if size > max_bytes:
                handle.seek(size - max_bytes)
            data = handle.read(max_bytes)
        return data.decode("utf-8", errors="replace"), {"size": size, "truncated": size > len(data)}
