# tests_offline：不碰真机的离线测试

全部只走本机回环地址，用假的 robot_bridge / 假控制器 / 假 3D 鼠标。在 Mac 上直接 `python <文件>`；
Mac 负载高时结果不可信，放到 gm-OMEN 上跑：`bash run_on_gmomen.sh [套件名…]`（结果在 gm-OMEN 的 `/tmp/xvla_offline_v7/out/`）。

| 文件 | 测什么 |
|---|---|
| `homing_offline.py` | 流式回位：到位、补步、分段、取消、故障 |
| `homing_speed_offline.py` | 回位提速专项：领先量上限、推进速度、段尾等待 |
| `homing_time_cmp.py` | 新旧参数回位用时对比（`TELEOP_MODULE` 指向别的 teleop_bridge.py 可跑旧代码） |
| `goto_verify_offline.py` | `teleop_goto_verify.py` 本身：只读检查、各段回位、安全线、拒绝条件（63 项） |
| `teleop_teach_fixed.py` | Teach 流通道的手动遥操作（推杆、松手即停、取消回位后的滑行） |
| `home_trace_dump_test.py` | 逐拍记录 `Log/teleop_home.jsonl` 的写法和轮换 |
| `home_trace_report.py` | **工具**：读逐拍记录，打印每次回位的用时、速度、领先量、估出的跟踪系数 |
| `right_arm_shared_offline.py` | 「别人在用左臂、这里测右臂」的演练（46 项，见下） |
| `fake_latency_controller.py` | 假控制器（带反应延迟），给上面的测试复用 |
| `bridge_ready_offline.py` / `cell_calib_reconnect_offline.py` / `test_teach_offline.py` | 桥的就绪判定、标定断线重连、Teach 通道（更早的） |
| `mission_bridge_offline.py` | 任务后端 `mission_bridge.py`（60 项）：拒绝启动的各条件、停止的信号顺序、点位保存与标定回落、Z 写入只经现有工具、运行中锁配置；12-01 晚加了点位方案增删查（另存为 / 删除 / 切换）、带到位后动作和轨迹设置的保存与校验、"忽略右手"开关、起始位路径（保存 / 缺失检查 / 自动填充）、阶段清单与编排器一致、启动命令带 `--config`。夹具的临时配置自己清空点位并显式写 `calibrated`，不依赖所在机器上的 `mission2/waypoints.json`。最后 8 项是 ps 的 server.py 代理（gm-OMEN 上没有 server.py，会报 ImportError，只跑前 50 项） |

## 别人在用左臂时只测右臂

- `teleop_side_instance.py`：teleop 的第二个实例。跑 `--code-dir` 里那份 teleop_bridge.py（可以是要测的新版本），
  不打开 3D 鼠标，配置读写 `--cfg` 指的文件，只监听 127.0.0.1。它照样经真的 robot_bridge 起 Teach 会话、占运动锁。
- `teleop_goto_verify.py --arm right --shared --collector-offline --teleop http://127.0.0.1:<第二实例端口>`：
  `--shared` = 安全线不看另一条臂，越线时只停本臂（teach_stop → 本臂 stop，不发针对所有轴组的 estop）。
- `right_arm_shared_real.sh`：真机上的步骤脚本（在 gm-OMEN 上执行）：`status` / `side` / `precheck` / `run <升mm> <转°>` / `report` / `stop`。
  动臂的 `run` 必须等用户明确同意、并且有人在急停旁。
- `right_arm_shared_offline.py`：把上面这条链路（真的验证脚本 + 真的第二实例 + 两臂假桥）在离线走一遍。

## 带安全线地回到任意位姿（比如左臂长距离回位）

- `../teleop_home_verify.py`（和 `teleop_goto_verify.py` 放在一起）：走页面「回到初始位姿」同一条路（`/api/home`，临时会话、回完自动退出），
  外面用验证脚本的安全线盯着；目标是任意位姿（`--target-from-config` 取采集配置里的初始位姿，或 `--target x,y,z,rz,ry,rx`），到位后臂停在那里。
  安全线只管「臂有没有走出起点到目标的直线附近」，路上有没有东西要现场的人看。
  用法：`python teleop_home_verify.py --arm left --step precheck --target-from-config --collector-offline`，然后 `--step run`。
- `right_arm_shared_offline.py` 的最后几个场景测的就是它（112mm + 68° 分 3 段、途中跑偏、配置是另一条臂的）。
