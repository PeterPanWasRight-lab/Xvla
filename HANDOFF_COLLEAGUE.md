# Xvla 双臂真机程序 · 同事交接与快速上手

这份给**第一次接手的人**看：程序在哪里、怎么打开、怎么跑一遍、出问题先查什么。
`HANDOFF.md` 是逐次改动和排障记录，不需要先通读。

## 1. 这套程序做什么

双臂 HS 真机：头部相机识别料盘里的元件，左臂抓取；端子放到蓝板、电容放到橙板；TAM 电感和 ZLPFC 电抗抬起后做左右手交接，再由右臂放到绿区。

**视觉程序 `/home/gm/Project/vision` 是现成黑盒**：按文档原命令调用，不要随手改它。我们这套仓库负责网页、任务编排、点位和夹爪/灵巧手动作。

## 2. 程序在哪里

| 位置 | 内容 |
|---|---|
| Mac 仓库 `/Users/meelab/peterpanWorkspace/Xvla` | 主源码副本；`mission2/` 是任务，`WebServer/` 是网页和后端 |
| gm-OMEN `~/hs_bridge/` | 真机运行副本：`mission2/` 任务代码，`WebServer/mission_bridge.py` 任务后端 |
| ps `/home/gm/data/Xvla/WebServer/static/` | 网页静态文件 |
| ps `/home/gm/data/Xvla_src` | 干净的代码副本（2026-12-07 建，只有源码/文档/测试和 git 历史，不带数据集和 runs） |
| 视觉工程 `/home/gm/Project/vision` | 识别、抓取、标定程序；只按它自己的文档调用 |
| 视觉指令文档 | `/home/gm/Project/vision/vision_tools/常用指令.md` |
| 控制器 | `192.168.1.10:25000`（HRCS 命令口） |

主要源码文件：

| 文件 | 作用 |
|---|---|
| `mission2/run_mission2.py` | 任务进程入口，支持 dry-run / 真跑 |
| `mission2/orchestrator.py` | 阶段顺序、点位动作、跳过规则 |
| `mission2/controller.py` | 两臂运动、夹爪和右手动作、停止与检查 |
| `mission2/vision_runner.py` | 调用视觉子进程、只拍照预检、异常处理 |
| `mission2/waypoints.json` | **线上 default 方案**的点位和手部参数 |
| `WebServer/mission_bridge.py` | 网页后端，8013；读配置、启动/停止任务、视觉工具接口 |
| `WebServer/vision_tools.py` | 视觉调试工具的**白名单**，不是任意命令执行器 |
| `WebServer/static/missions.html` | 任务控制页 |
| `WebServer/static/vision-tools.html` | 视觉调试页 |

## 3. 页面入口

用 **ps 的 8934 端口**：

- 任务控制：<http://172.16.107.56:8934/missions.html>
- 视觉调试：<http://172.16.107.56:8934/vision-tools.html>

链路是：浏览器 → ps:8934 → 反向隧道 18013 → gm-OMEN 任务后端 8013。

**改页面后浏览器要硬刷新（Cmd+Shift+R）**，否则可能看到旧页面。

## 4. 十分钟上手：先不动臂

### 4.1 看任务页

1. 打开任务控制页，确认后端在线、mission2 空闲。
2. 看预检：状态桥、同事训练进程、视觉入口、点位完整且已标定、没有任务或调试工具在跑。
3. 点「演练 / dry-run」：只打印将要执行的阶段和命令，**不连接控制器、不跑视觉、不动臂**。

### 4.2 看视觉调试页

左侧是每个工具的卡片，右侧是日志和结果图。

- **只拍照检查 / 采图识别**：只开相机，不连机器人。
- **生成计划（不运动）**：拍照、读当前位姿、生成计划，不发运动指令。
- **真机执行**：会动臂/夹爪，先弹确认框。
- 抓取 Z、放置 Z、拍照位等写入操作会改线上配置，确认框里要看清改哪个、从多少改到多少。

建议第一次先点「识别料盘里的 8 类元件」，看结果图；再对目标元件点「只拍照检查」。

## 5. 真机全流程怎么跑

### 5.1 开始前必须满足

- 现场有人，急停可及，工作区没有人和不该有的工具。
- 料盘按任务要求摆好：**3 只端子、3 只电容、TAM、ZLPFC**；蓝板/橙板/绿区放好。
- 左夹爪空着并让开镜头；右手链路正常。
- 示教器没有未处理的报警；没有同事在用机器人或占相机。
- 方案在页面上已标记为已标定；改动点位后要重新标定。

### 5.2 启动

任务控制页选 `default`，先 dry-run，再点「一键启动」，读确认框，倒计时结束后才开始。

当前（2026-12-07）配置快照：

| 项 | 当前值 |
|---|---|
| 跳过段 | `skip_vision=[]`，四段都跑 |
| 未识别处理 | `skip_missing=true`，没检出或规划类停止才跳过 |
| 点位运动 | `nfs_j`（J 指令），`speed_pct=50` |
| 右手 | 参与，不忽略 |
| 闭合手势 | `[80,150,100,100,100,100]` |
| 闭合速度 / 力 | 50% / 30% |
| 张开手势 | `[255,255,255,255,255,255]` |
| 交接动作 | 右手闭合 → 松左爪 → 左臂撤退 → 绿区放开 |

**流程顺序**：端子 → 蓝板；电容 → 橙板；TAM 抓取/抬高 → 左臂交接 → 右臂接收 → 右手闭合 → 松左爪 → 左臂撤退 → 绿区放开 → 右臂撤退；ZLPFC 同样一遍。

### 5.3 停止和异常后

页面「停止」和 Ctrl-C 的语义是：停左臂、结束视觉子进程，**不自动下使能、不自动松夹爪**。
中途停机后先由现场人员判断两臂、两只手和物体的位置，取出手里的东西；不要不看现场就直接重启。

## 6. 出问题先查什么

| 现象 | 先做什么 |
|---|---|
| 页面 502 / 后端不可达 | 查 ps 的 18013 隧道和 gm-OMEN 的 8013；不要先动机器人 |
| 相机打不开 / `uvc_open failed` | 先查谁占着相机；采集器或别的视觉程序不要同时开 |
| 没检出物料 | 看结果图：灯、料盘位置、遮挡、臂/夹爪挡镜头 |
| 识别到了但不抓 | 看日志里的几何/方向/范围检查，不要只调识别阈值 |
| 右手没动 | 指令会丢；任务已做快速重发。看 `position` 是否真的变了，不能只看指令返回值 |
| 右手张开但程序说没张开 | `position` 才是张开判据；`grasped` 有过误报 |
| `sysState=-1` | 控制器进入异常态。看示教器报警（掉使能/碰撞/超力等），先处理现场原因，再启动 |
| 点位没标定 | 页面保存会回到未标定是正常保险；确认后由现场人员点「标记为已标定」 |
| 交接中途停机 | 先处理两臂和物体状态，不要直接重启 |

## 7. 服务和启动命令

### 7.1 先做只读检查

```bash
# ps：页面和隧道入口
ssh gm@172.16.107.56 'ss -ltn | grep -E ":(8931|8932|8934|18013) "'
# gm-OMEN：任务后端、进程、控制器
ssh gm@172.16.102.56 'curl -s -m 4 http://127.0.0.1:8013/api/health; echo; ps -eo args | grep -E "[m]ission_bridge.py|[l]erobot[.]rl|[h]s_teleop|[v]ision_tools/"'
```

### 7.2 本流程真正需要的后端

- ps 的 8934（页面 + 代理）
- gm-OMEN 的 8013（任务后端）
- 18013 反向隧道

**遥操作 8012、采集器 8011 不需要。** 采集器会占相机，不要在跑这些视觉任务时启动它。

若 gm-OMEN 重启过，先按 `HANDOFF.md` 第 3 节检查并恢复；下面这两条只涉及网页后端和隧道，不动臂：

```bash
# gm-OMEN 任务后端 8013
ssh gm@172.16.102.56 "setsid -f bash -c 'cd ~/hs_bridge/WebServer && exec ~/anaconda3/envs/lerobot06/bin/python mission_bridge.py --port 8013 >> ~/hs_bridge/Log/mission_bridge.log 2>&1 < /dev/null'"
# 8013 对应的反向隧道（断了自动重连）
ssh gm@172.16.102.56 "setsid -f bash -c 'exec ~/hs_bridge/WebServer/tunnel_keepalive.sh 18013 8013 >> ~/hs_bridge/Log/tunnel18013.log 2>&1 < /dev/null'"
```

ps 的 8934 若没在跑，才启动：

```bash
ssh gm@172.16.107.56 "setsid -f bash -c 'cd /home/gm/data/Xvla && XVLA_MISSIONS=http://127.0.0.1:18013 exec .venv/bin/python WebServer/server.py --root /home/gm/data/Xvla --port 8934 >> /home/gm/data/Xvla/runs/.webserver_8934.log 2>&1 < /dev/null'"
```

**ps 的 8931、8932 不要停。** 需要机器人实时状态或 3D 视图时才涉及 8010 状态桥，按 HANDOFF 的只读方式处理，并先确认没有别人使用机器人。

## 8. 改程序和验证的规矩

1. 改真机代码前先说明改哪些文件、会不会碰现有可用路径；部署前取得负责人同意。
2. 视觉工程黑盒只按原命令调用；不要替它改参数或代码。
3. 写入配置前留备份；不要用线上配置做「应该被拒绝」的写入测试。
4. 先跑离线测试，再考虑真机：

```bash
python -m unittest mission2.tests.test_mission2 mission2.tests.test_stop_real
python WebServer/tests_offline/mission_bridge_offline.py
python WebServer/tests_offline/vision_tools_offline.py
```

5. 网页改动后 hard refresh；后端改动同步到 gm-OMEN 的 `~/hs_bridge/WebServer/`。
6. 任务后端 8013 只在空闲时重启；robot_bridge / collector / teleop 的重启要单独取得同意。

## 9. 进一步读什么

- `mission2/README.md`：点位格式、动作、运动方式、视觉调用和测试细节。
- `WebServer/README.md` 第六、七节：任务后端和视觉调试页接口。
- `HANDOFF.md`：历史故障、真机验证经过和备份位置。
- `vision_tools/常用指令.md`（视觉工程内）：每条视觉命令的原始用法。
