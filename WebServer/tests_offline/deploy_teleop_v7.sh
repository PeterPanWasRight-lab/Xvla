#!/bin/bash
# 把回位提速的 teleop_bridge.py（第七版）部署到 gm-OMEN：换 teleop_bridge.py 和验证脚本 teleop_goto_verify.py，
# 只重启 teleop（:8012）。不碰 robot_bridge、采集器、ps 上的两个页面服务（页面文件 collect.html 直接换，不用重启）。
# 必须等用户明确同意重启 teleop、并且 teleop 不在接管中才能跑。在 Mac 上执行：bash deploy_teleop_v7.sh
#
# 两个踩过的坑（2026-11-26 部署时）：
#  - 输出别接 `| cut`（或别的可能中途退出的程序）：中文在非 UTF-8 的 locale 下 cut 会报 Illegal byte sequence，
#    管道一断脚本就被带停在第 4 步开头（文件已换、进程没停）。中断之后接着跑没做完的步骤，见下面每一步的命令。
#  - 备份只在第一次运行时做（已经存在就不覆盖）：中断后重跑不会把换好的新文件当成「旧版」备份掉。
#  - 停进程只认 /api/health 报的 pid。别用 `pgrep -f "python teleop_bridge.py --port 8012"`：
#    它会连自己这条 ssh 命令的 shell 一起匹配上（命令行里带着这串字），kill 会把自己的会话也杀掉。
set -euo pipefail

SRC=/Users/meelab/peterpanWorkspace/Xvla/WebServer/teleop_bridge.py
EXPECT=3d3fa65baf216db8e2468f41449bcf92      # 离线测试通过、2026-11-26 12:00 真机通过的那一版
SRC2=/Users/meelab/peterpanWorkspace/Xvla/WebServer/teleop_goto_verify.py
EXPECT2=6abee70d329c7739d30f84f0e9155fd8     # 带 --shared / --collector-offline 的验证脚本
PAGE=/Users/meelab/peterpanWorkspace/Xvla/WebServer/static/collect.html
PAGE_OLD=2ac333527fffc330817386ffababdc68    # ps 上现在那一版（部署前先核对，别人改过就停）
H=gm@172.16.102.56
PS=gm@172.16.107.56
BK='hs_bridge/backup_20261126_before_teleop_v7/WebServer'
SSH=/usr/bin/ssh

got=$(/sbin/md5 -q "$SRC")
if [ "$got" != "$EXPECT" ]; then echo "本地文件（$got）和测试过的版本（$EXPECT）不一致，停止"; exit 1; fi
got2=$(/sbin/md5 -q "$SRC2")
if [ "$got2" != "$EXPECT2" ]; then echo "本地验证脚本（$got2）和测试过的版本（$EXPECT2）不一致，停止"; exit 1; fi

echo "== 1/7 只读检查：teleop 不在接管中；同事没有在跑训练"
read -r pid state extra < <($SSH -o ConnectTimeout=8 "$H" 'curl -s -m 4 http://127.0.0.1:8012/api/health | python3 -c "import sys,json; d=json.load(sys.stdin); print(d.get(\"pid\"), d.get(\"state\"), d.get(\"device\"))"')
echo "teleop pid=$pid state=$state device=$extra"
if [ "$state" = "active" ]; then echo "teleop 正在接管中（$state），不重启。"; exit 2; fi
col=$($SSH -o ConnectTimeout=8 "$H" 'ps -eo pid,etime,cmd | grep "[l]erobot.rl" | wc -l')
echo "同事的 lerobot.rl 进程数：$col"

echo "== 2/7 备份线上版本（已经有备份就不覆盖）"
$SSH -o ConnectTimeout=8 "$H" "mkdir -p ~/$BK && for f in teleop_bridge.py teleop_goto_verify.py; do [ -e ~/$BK/\$f ] || cp -p ~/hs_bridge/WebServer/\$f ~/$BK/\$f; done && md5sum ~/$BK/teleop_bridge.py ~/$BK/teleop_goto_verify.py"
page_old=$($SSH -o ConnectTimeout=8 "$PS" 'md5sum /home/gm/data/Xvla/WebServer/static/collect.html | cut -c1-32')
if [ "$page_old" != "$PAGE_OLD" ]; then echo "ps 上的页面（$page_old）不是部署前已知的那一版（$PAGE_OLD）：有人改过，停止。"; exit 1; fi

echo "== 3/7 换文件（进程还没动）"
/usr/bin/scp -q "$SRC" "$H:hs_bridge/WebServer/teleop_bridge.py"
/usr/bin/scp -q "$SRC2" "$H:hs_bridge/WebServer/teleop_goto_verify.py"
$SSH -o ConnectTimeout=8 "$H" 'md5sum ~/hs_bridge/WebServer/teleop_bridge.py ~/hs_bridge/WebServer/teleop_goto_verify.py'

echo "== 4/7 停旧进程 $pid（单独一条 ssh）"
if [ "$pid" != "" ]; then $SSH -o ConnectTimeout=8 "$H" "kill $pid"; fi
for i in $(seq 1 20); do
  if ! $SSH -o ConnectTimeout=8 "$H" 'curl -s -m 2 http://127.0.0.1:8012/api/health >/dev/null 2>&1'; then echo "8012 已经不响应（旧进程退出了）"; break; fi
  /bin/sleep 0.5
done

echo "== 5/7 按原命令起新进程（单独一条 ssh）"
$SSH -o ConnectTimeout=8 "$H" 'setsid -f bash -c "cd ~/hs_bridge/WebServer && exec ~/anaconda3/envs/lerobot06/bin/python teleop_bridge.py --port 8012 >> ~/hs_bridge/Log/teleop.log 2>&1 < /dev/null" > /dev/null 2>&1 < /dev/null'
/bin/sleep 3

echo "== 6/7 核对"
$SSH -o ConnectTimeout=8 "$H" 'curl -s -m 4 http://127.0.0.1:8012/api/health; echo; curl -s -m 4 http://127.0.0.1:8012/api/status | python3 -c "import sys,json; d=json.load(sys.stdin); print(\"state\", d[\"state\"], \"| 增益\", d[\"gain_mm\"], d[\"gain_deg\"], \"| 轴对调\", d.get(\"swap_xy\"), \"| 上次错误\", repr(d[\"error\"]))"; ps -eo pid,lstart,cmd | grep "[t]eleop_bridge.py --port 8012"'
echo "== 7/7 页面提示文字（ps 上的 collect.html，静态文件，不用重启服务）"
$SSH -o ConnectTimeout=8 "$PS" 'mkdir -p /home/gm/data/Xvla/backup_20261126_before_teleop_v7 && cp -p /home/gm/data/Xvla/WebServer/static/collect.html /home/gm/data/Xvla/backup_20261126_before_teleop_v7/ && md5sum /home/gm/data/Xvla/backup_20261126_before_teleop_v7/collect.html | cut -c1-32'
/usr/bin/scp -q "$PAGE" "$PS:/home/gm/data/Xvla/WebServer/static/collect.html"
$SSH -o ConnectTimeout=8 "$PS" 'md5sum /home/gm/data/Xvla/WebServer/static/collect.html | cut -c1-32; ps -eo pid,etime,cmd | grep "[s]erver.py" | cut -c1-90'
echo "本地页面 md5：$(/sbin/md5 -q "$PAGE")"
echo "完成。旧版在 ~/$BK/（两个文件）和 ps 的 /home/gm/data/Xvla/backup_20261126_before_teleop_v7/；"
echo "回滚：把旧文件拷回原处，再按第 4、5 步重启 teleop。"
