#!/bin/bash
# 在 gm-OMEN 上保持一条到 ps 的反向隧道：断开后等几秒重连。不碰任何桥、采集器、机械臂。
#
#   tunnel_keepalive.sh 18013 8013          # ps 的 127.0.0.1:18013 → gm-OMEN 的 127.0.0.1:8013
#   nohup setsid tunnel_keepalive.sh 18013 8013 >> ~/hs_bridge/Log/tunnel18013.log 2>&1 &
#
# 2026-11-30 15:03 三条隧道同时因 "Timeout, server not responding" 退出后没有再起来，
# 8931 页面的机器人 / 采集 / 遥操作接口全部 502；用循环包一层，网络抖动后能自己恢复。
# gm-OMEN 重启后仍然要手动再起（没有开机自启，见 HANDOFF）。

set -u
remote_port="${1:?用法: tunnel_keepalive.sh <ps 端口> <本机端口>}"
local_port="${2:?用法: tunnel_keepalive.sh <ps 端口> <本机端口>}"
peer="gm@172.16.107.56"
retry_s="${TUNNEL_RETRY_S:-5}"

while true; do
    ssh -N -o BatchMode=yes -o ExitOnForwardFailure=yes -o ConnectTimeout=10 \
        -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
        -R "${remote_port}:127.0.0.1:${local_port}" "$peer"
    code=$?
    echo "$(date '+%F %T') 隧道 ${remote_port}->${local_port} 的 ssh 退出，退出码 ${code}；${retry_s} 秒后重连"
    sleep "$retry_s"
done
