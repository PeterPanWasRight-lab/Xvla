#!/bin/bash
# 把离线套件和待测的 teleop_bridge.py 放到 gm-OMEN 的 /tmp/xvla_offline_v7/，在那一帧一帧地跑指定的套件
# （低优先级、脱离 ssh）。只用本机回环的假桥 / 假控制器 / 假鼠标，不碰真机、不碰真实服务。
# 用法：run_on_gmomen.sh [套件 ...]   套件名：dump homing verify teach_fixed speed time_new time_old right（默认全部）
# right = 「别人在用左臂、这里测右臂」的演练：真的验证脚本 + teleop 第二实例 + 两臂假桥（见 right_arm_shared_offline.py）
# 结果在 gm-OMEN 的 /tmp/xvla_offline_v7/out/<套件>.txt，跑完出现 out/ALLDONE。
set -euo pipefail
SUITES=("$@")
[ ${#SUITES[@]} -eq 0 ] && SUITES=(dump homing verify teach_fixed speed time_new time_old right)
cd "$(dirname "$0")"   # 脚本和待测文件所在的目录：在仓库里或 /tmp/xvla_scratch 里都能跑
H=gm@172.16.102.56
RUNNER=/tmp/xvla_scratch/gmomen_runner.sh

/usr/bin/scp -q homing_offline.py goto_verify_offline.py teleop_teach_fixed.py homing_speed_offline.py homing_time_cmp.py home_trace_dump_test.py $H:/tmp/xvla_offline_v7/
/usr/bin/ssh -o ConnectTimeout=8 $H 'mkdir -p /tmp/xvla_offline_v7/WebServer /tmp/xvla_offline_v7/tests_offline'
/usr/bin/scp -q /Users/meelab/peterpanWorkspace/Xvla/WebServer/teleop_bridge.py /Users/meelab/peterpanWorkspace/Xvla/WebServer/teleop_goto_verify.py /Users/meelab/peterpanWorkspace/Xvla/WebServer/teleop_home_verify.py $H:/tmp/xvla_offline_v7/WebServer/
/usr/bin/scp -q right_arm_shared_offline.py teleop_side_instance.py fake_latency_controller.py home_trace_report.py $H:/tmp/xvla_offline_v7/tests_offline/
/usr/bin/ssh -o ConnectTimeout=8 $H 'cd /tmp/xvla_offline_v7 && sed -i "s#/Users/meelab/peterpanWorkspace/Xvla#/tmp/xvla_offline_v7#g; s#/tmp/xvla_scratch#/tmp/xvla_offline_v7/scratch#g" homing_offline.py goto_verify_offline.py teleop_teach_fixed.py homing_speed_offline.py homing_time_cmp.py && mkdir -p scratch/v7out scratch/dumptest/Log out && rm -f out/status.txt out/ALLDONE && md5sum WebServer/teleop_bridge.py | cut -c1-32'

{
  echo '#!/bin/bash'
  echo 'cd /tmp/xvla_offline_v7'
  echo 'P=$HOME/anaconda3/envs/lerobot06/bin/python'
  for s in "${SUITES[@]}"; do
    case "$s" in
      dump)        echo 'nice -n 5 $P home_trace_dump_test.py /tmp/xvla_offline_v7/WebServer/teleop_bridge.py > out/dump.txt 2>&1; echo dump=$? >> out/status.txt';;
      homing)      echo 'nice -n 5 $P homing_offline.py > out/homing.txt 2>&1; echo homing=$? >> out/status.txt';;
      verify)      echo 'nice -n 5 $P goto_verify_offline.py > out/verify.txt 2>&1; echo verify=$? >> out/status.txt';;
      teach_fixed) echo 'nice -n 5 $P teleop_teach_fixed.py > out/teach_fixed.txt 2>&1; echo teach_fixed=$? >> out/status.txt';;
      speed)       echo 'nice -n 5 $P homing_speed_offline.py > out/speed.txt 2>&1; echo speed=$? >> out/status.txt';;
      time_new)    echo 'nice -n 5 $P homing_time_cmp.py > out/time_new.txt 2>&1; echo time_new=$? >> out/status.txt';;
      time_old)    echo 'TELEOP_MODULE=/tmp/xvla_offline_v7/teleop_bridge.v6.py nice -n 5 $P homing_time_cmp.py > out/time_old.txt 2>&1; echo time_old=$? >> out/status.txt';;
      right)       echo 'nice -n 5 $P tests_offline/right_arm_shared_offline.py --web /tmp/xvla_offline_v7/WebServer --work /tmp/xvla_offline_v7/scratch > out/right.txt 2>&1; echo right=$? >> out/status.txt';;
      *) echo "不认识的套件：$s" >&2; exit 1;;
    esac
  done
  echo 'echo ALLDONE > out/ALLDONE'
} > "$RUNNER"
/bin/bash -n "$RUNNER"
/usr/bin/scp -q "$RUNNER" $H:/tmp/xvla_offline_v7/runner.sh
/usr/bin/ssh -o ConnectTimeout=8 $H 'setsid -f bash /tmp/xvla_offline_v7/runner.sh > /dev/null 2>&1 < /dev/null; sleep 1; cat /tmp/xvla_offline_v7/runner.sh | cut -c1-150'
date "+%H:%M:%S 已启动：${SUITES[*]}"
