#!/bin/bash
# 右臂真机测试：跑待测的 teleop_bridge.py（回位提速第七版），不碰线上的 teleop（8012）。【在 gm-OMEN 上执行】
# 只动右臂。左臂也有人在用时加 SHARED=1（安全线不看左臂、越线不 estop 全部轴组，见 teleop_goto_verify.py 的 --shared）；
# 左臂空着就用普通模式：左臂一动测试就中止，右臂出问题就 estop 所有轴组。
#
#   bash right_arm_shared_real.sh prepare          建好目录就行（prepare 由 Mac 那边拷文件时做）；这里只核对文件，不碰机器人
#   bash right_arm_shared_real.sh status           只读：桥 / 线上 teleop / 左臂位姿 / 第二实例
#   bash right_arm_shared_real.sh side             起 teleop 第二实例（127.0.0.1:8013；不开 3D 鼠标；配置写自己的文件）
#   bash right_arm_shared_real.sh precheck         只读检查（bridge / 锁 / 报警 / 工具残差 / 右臂静止）
#   bash right_arm_shared_real.sh run 30 12        动臂：升 30mm、绕竖直轴转 12°、转回、回到起点。【人在急停旁、用户明确同意之后】
#   bash right_arm_shared_real.sh report [几条]    读逐拍记录（每次回位的用时、速度、领先量、估出的跟踪系数）
#   bash right_arm_shared_real.sh stop             停第二实例（只停它自己，不动线上的 8012）
#
# 文件都在这个脚本所在的目录（从 Mac 拷过来的）：
#   WebServer/teleop_bridge.py        要测的版本（回位提速第七版）
#   WebServer/teleop_goto_verify.py   验证脚本（带 --shared / --collector-offline 的版本）
#   teleop_side_instance.py           teleop 第二实例
#   home_trace_report.py              读逐拍记录
set -euo pipefail
R="$(cd "$(dirname "$0")" && pwd)"
P=$HOME/anaconda3/envs/lerobot06/bin/python
PORT=8013
COMMON=(--url http://127.0.0.1:8010 --teleop http://127.0.0.1:$PORT --collector http://127.0.0.1:8011
        --arm right --collector-offline)
[ -n "${SHARED:-}" ] && COMMON+=(--shared)
side_pids() { pgrep -f "python .*teleop_side_instance\.py --code-dir $R/WebServer" || true; }

case "${1:-}" in
  check)
    md5sum "$R/WebServer/teleop_bridge.py" "$R/WebServer/teleop_goto_verify.py" "$R/teleop_side_instance.py"
    [ -d "$R/Log" ] || { echo "缺 $R/Log（逐拍记录写在这里）"; exit 1; }
    echo "文件齐了；线上服务没动。"
    ;;
  status)
    curl -s -m 4 http://127.0.0.1:8010/api/health | $P -c "
import json,sys
h=json.load(sys.stdin); t=h.get('teach') or {}; l=h.get('lock') or {}
print('bridge connected=%s allow_motion=%s enabled=%s' % (h.get('connected'), h.get('allow_motion'), h.get('enabled')))
print('运动锁：%s   Teach 会话：%s   上次失败：%s' % ('被 %s 持有' % l.get('holder') if l.get('locked') else '空闲', t.get('arm') or '无', t.get('last_error') or '无'))"
    curl -s -m 4 http://127.0.0.1:8010/api/state | $P -c "
import json,sys
s=json.load(sys.stdin)
print('sysState', s.get('sys_state'), 'errors', s.get('errors'))
for a in ('left','right'):
    x=s['arms'][a]; print(a, [round(v,2) for v in x['pose'][:6]], 'errors', x.get('errors'), '残差', x.get('tcp_calib_residual_mm'), '标定年龄', x.get('tcp_calib_age_s'))"
    echo "线上 teleop 8012：$(curl -s -m 4 http://127.0.0.1:8012/api/status | $P -c "import json,sys; s=json.load(sys.stdin); print('state=%s arm=%s error=%s' % (s.get('state'), s.get('arm'), s.get('error') or '无'))")"
    if [ -n "$(side_pids)" ]; then
      echo "第二实例 8013：pid $(side_pids | tr '\n' ' ')  $(curl -s -m 3 http://127.0.0.1:$PORT/api/status | $P -c "import json,sys; s=json.load(sys.stdin); print('state=%s arm=%s homing=%s device=%s' % (s.get('state'), s.get('arm'), s.get('homing'), s.get('device')))")"
    else
      echo "第二实例 8013：没在运行"
    fi
    ;;
  side)
    if [ -n "$(side_pids)" ]; then echo "第二实例已经在运行（pid $(side_pids | tr '\n' ' ')），不重复起"; exit 0; fi
    cd "$R"
    extra=(); [ -n "${SIDE_SET:-}" ] && extra=(--set "$SIDE_SET")     # 对照用：SIDE_SET='HOME_LEAD_MM=14,...' bash ... side
    setsid -f "$P" "$R/teleop_side_instance.py" --code-dir "$R/WebServer" --cfg "$R/teleop_cfg.json" --port $PORT \
        "${extra[@]}" > "$R/side.log" 2>&1 < /dev/null
    for _ in 1 2 3 4 5 6 7 8 9 10; do sleep 0.3; curl -s -m 1 -o /dev/null http://127.0.0.1:$PORT/api/health && break; done
    cat "$R/side.log"
    echo "第二实例 pid：$(side_pids | tr '\n' ' ')（只监听 127.0.0.1）"
    ss -ltn | grep ":$PORT " || true
    ;;
  precheck)
    cd "$R" && "$P" "$R/WebServer/teleop_goto_verify.py" "${COMMON[@]}" --step precheck
    ;;
  run)
    up="${2:?升多少 mm}"; drz="${3:-0}"
    [ -n "$(side_pids)" ] || { echo "第二实例没在运行：先 side"; exit 1; }
    echo "模式：$([ -n "${SHARED:-}" ] && echo 共用 || echo 普通)（$([ -n "${SHARED:-}" ] && echo '不看左臂，越线只停右臂' || echo '左臂一动就中止；右臂出问题 estop 所有轴组')）  $(date "+%F %T")"
    cd "$R" && "$P" "$R/WebServer/teleop_goto_verify.py" "${COMMON[@]}" --step run --up "$up" --drz "$drz" \
        --log "$R/run_$(date +%H%M%S).log"
    ;;
  report)
    "$P" "$R/home_trace_report.py" "$R/Log/teleop_home.jsonl" "${2:-4}"
    ;;
  stop)
    pids="$(side_pids)"
    if [ -z "$pids" ]; then echo "第二实例没在运行"; exit 0; fi
    for p in $pids; do echo "停 $p：$(tr '\0' ' ' < /proc/$p/cmdline | cut -c1-160)"; kill "$p"; done
    sleep 1
    [ -z "$(side_pids)" ] && echo "第二实例已停；线上的 8012 没动"
    ;;
  *)
    sed -n '2,12p' "$0"; exit 1;;
esac
