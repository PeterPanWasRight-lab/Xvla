#!/usr/bin/env python3
"""teleop_bridge 的第二个实例：给「别人在用左臂、这里测右臂」这种场景用，不动线上的那一个（8012）。

和线上的区别只有四点：
- 用 --code-dir 里那份 teleop_bridge.py（可以是要测的新版本）；
- 不打开 3D 鼠标（设备归线上那个 teleop；这里杆量一律当松手）；
- 配置读写 --cfg 指的文件，不碰 /home/gm/hs_data/.teleop_config.json；
- 只监听 127.0.0.1，用完就停掉。
回位的逐拍记录写到 <code-dir>/../Log/teleop_home.jsonl。

它照样经 robot_bridge（--bridge）下命令：会占运动锁、起 Teach 会话。所以只能在确认没人用线上的
teleop 接管、对方同意的时候用。用法（gm-OMEN 上）：

    python teleop_side_instance.py --code-dir /tmp/xvla_right/WebServer --cfg /tmp/xvla_right/teleop_cfg.json --port 8013

要拿旧的回位参数做对照（同一台臂、同一条路）：加 --set 临时改常量，只对这个实例生效，例如
    --set HOME_LEAD_MM=14,HOME_LEAD_DEG=2.5,HOME_SPEED_MM_S=40,HOME_SPEED_DEG_S=10
（就是提速前的参数；逐拍记录的 params 里记的是实际生效的值）

然后验证脚本的 --teleop 指到 http://127.0.0.1:8013。停掉：kill 它的 pid。
"""
from __future__ import annotations

import argparse
import sys
from http.server import ThreadingHTTPServer
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--code-dir", required=True, help="放 teleop_bridge.py 的目录")
    parser.add_argument("--cfg", required=True, help="这个实例自己的配置文件（不存在就按默认值）")
    parser.add_argument("--port", type=int, default=8013)
    parser.add_argument("--bridge", default="http://127.0.0.1:8010", help="robot_bridge 基址（默认是真的那个）")
    parser.add_argument("--set", default="", help="临时改回位参数，只对这个实例生效：名字=数值，逗号分开；"
                                                 "名字只能是 HOME_SPEED_MM_S / HOME_SPEED_DEG_S / HOME_LEAD_MM / HOME_LEAD_DEG")
    args = parser.parse_args()

    sys.path.insert(0, args.code_dir)
    import teleop_bridge as tb  # noqa: E402  先把代码目录放进搜索路径再导入

    tb.Teleop._open_device = lambda self: None       # 不碰 3D 鼠标：读数线程直接结束，杆量按松手处理
    for item in filter(None, (x.strip() for x in args.set.split(","))):
        name, _, value = item.partition("=")
        allowed = [k for k in tb.HOME_TRACE_PARAMS if k.startswith("HOME_SPEED_") or k.startswith("HOME_LEAD_")]
        try:
            if name not in allowed or float(value) <= 0:
                raise ValueError
            setattr(tb, name, float(value))
        except ValueError:
            sys.exit(f"--set 只接受 {allowed} 的正数，收到 {item!r}")

    class SideTeleop(tb.Teleop):
        def _load_cfg(self) -> None:
            self.cfg_path = Path(args.cfg)
            super()._load_cfg()

    tb.Handler.teleop = SideTeleop(args.bridge)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), tb.Handler)
    print(f"teleop 第二实例：监听 127.0.0.1:{args.port} → bridge {args.bridge}；代码 {args.code_dir}；"
          f"配置 {args.cfg}；不打开 3D 鼠标", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
