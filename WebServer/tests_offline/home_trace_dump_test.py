#!/usr/bin/env python3
"""单独测 teleop_bridge 的 _dump_home_trace：把一条回位记录写进临时 Log 目录，再读回来核对。
不碰真机、不占端口。"""
import importlib.util
import json
import shutil
import sys
import time
import types
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/Users/meelab/peterpanWorkspace/Xvla/WebServer/teleop_bridge.py")
TREE = Path("/tmp/xvla_scratch/dumptest")
shutil.rmtree(TREE, ignore_errors=True)
(TREE / "WebServer").mkdir(parents=True)
(TREE / "Log").mkdir()
shutil.copy(SRC, TREE / "WebServer" / "teleop_bridge.py")

spec = importlib.util.spec_from_file_location("teleop_bridge_dump", TREE / "WebServer" / "teleop_bridge.py")
tb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tb)
fake = types.SimpleNamespace(cfg=types.SimpleNamespace(arm="left"), _home_result={"seconds": 12.3})
goal = [636.445, -312.07, 789.95, -163.086, 2.662, -178.555]
home = {"t0_wall": time.time(), "target": goal, "rebases": 2, "fixes": 1,
        "ticks": [[0.0, 610.4, -539.9, 805.0, 28.08, 1.33, 178.54, 610.4, -539.9, 805.0, 28.08, 1.33, 178.54, 0, 0, 0],
                  [0.1, 610.4, -539.9, 805.0, 28.08, 1.33, 178.54, 610.4, -539.9, 805.0, 28.08, 1.33, 190.0, 0, 0, 0]]}

ok = True


def check(cond, msg):
    global ok
    ok = ok and bool(cond)
    print(("  ok   " if cond else "  FAIL ") + msg)


print("[Log 目录存在：写一行]")
tb.Teleop._dump_home_trace(fake, home, True, "")
path = TREE / "Log" / "teleop_home.jsonl"
lines = path.read_text(encoding="utf-8").splitlines()
check(len(lines) == 1, f"文件里有 {len(lines)} 行")
rec = json.loads(lines[0])
check(rec["ok"] is True and rec["rebases"] == 2 and rec["fixes"] == 1 and rec["seconds"] == 12.3
      and rec["goal"] == goal and rec["arm"] == "left", "结果字段齐全")
check(len(rec["ticks"]) == 2 and len(rec["ticks"][0]) == 16, f"逐拍记录 {len(rec['ticks'])} 条，每条 {len(rec['ticks'][0])} 个数")
check(rec["ticks"][1][12] == 190.0, f"逐拍记录原样写入（不改数；±180° 回绕是 _tick_home 记录时做的，见 homing_speed_offline.py）")
check(rec["ticks"][0][1] == 610.4, f"平移不被 ±180° 回绕弄坏（x = {rec['ticks'][0][1]}）")
check(rec["params"]["HOME_LEAD_MM"] == tb.HOME_LEAD_MM and rec["params"]["HOME_LEAD_DEG"] == tb.HOME_LEAD_DEG
      and len(rec["params"]) == len(tb.HOME_TRACE_PARAMS), "当时的速度参数也记下了")

print("[第二次回位追加成第二行；失败的原因也记]")
tb.Teleop._dump_home_trace(fake, dict(home, ticks=[]), False, "回位超时")
lines = path.read_text(encoding="utf-8").splitlines()
check(len(lines) == 2 and json.loads(lines[1])["error"] == "回位超时" and json.loads(lines[1])["ok"] is False,
      f"{len(lines)} 行，第二行 ok={json.loads(lines[1])['ok']} error={json.loads(lines[1])['error']}")

print("[超过 20MB 就换新文件]")
with open(path, "a") as f:
    f.write(" " * 20_000_001)
tb.Teleop._dump_home_trace(fake, home, True, "")
check((TREE / "Log" / "teleop_home.1.jsonl").exists() and path.stat().st_size < 5000,
      f"旧文件改名为 teleop_home.1.jsonl，新文件 {path.stat().st_size} 字节")

print("[Log 目录不存在：不写、不报错]")
shutil.rmtree(TREE / "Log")
tb.Teleop._dump_home_trace(fake, home, True, "")
check(not (TREE / "Log").exists(), "没有自己建目录")

print("[goal 里有坏值（写不进 JSON）：不往外抛异常]")
bad = dict(home)
bad["target"] = float("nan")
try:
    tb.Teleop._dump_home_trace(fake, bad, True, "")
    check(True, "没抛异常")
except Exception as exc:  # noqa: BLE001
    check(False, f"抛了 {exc!r}")

print("\n全部通过" if ok else "\n存在失败项")
sys.exit(0 if ok else 1)
