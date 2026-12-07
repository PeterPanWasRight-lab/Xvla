# WebServer · Xvla 控制台

microVLA（10.5M pi0.5 缩微复刻）的本地控制台：**看数据** + **训模型** + **看真机**。
零额外依赖（只用 `http.server` + `pyarrow` + `numpy` + `pillow`，都在项目 `.venv` 里）。

```
/            主入口（hub）：项目概览、系统状态、最近运行、真机在线情况
/datasets    数据集浏览器：自动识别 + 按 episode 播放
/train       训练控制台：选数据集、调参、预检、启停、看曲线与日志
/robot       HS 双臂真机状态：3 相机 + 关节/位姿/力矩 + 夹爪与灵巧手（含控制面板）
```

`/robot` 是**薄壳**：页面本身跑在训练服务器上，真实数据由 `robot_bridge.py`
在真机控制机（gm-OMEN）上采集，经 HTTP 反向代理转发。详见第四节。

## 启动

```bash
cd /home/gm/data/Xvla
.venv/bin/python WebServer/server.py --port 8931
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--root DIR` | 项目根 | 数据集扫描根目录，可重复传 |
| `--port` | 8931 | 端口 |
| `--host` | 0.0.0.0 | 监听地址 |
| `--list` | — | 只打印识别到的数据集后退出 |

任务页的代理地址用 `XVLA_MISSIONS` 改（默认 `http://127.0.0.1:18013`）。线上有两个实例：8931 是 11-24 起没重启的旧进程（没有 `/api/mission/*`），8934 是 12-01 新起的、带任务代理；`/missions.html` 从 8931 打开会自动跳到 8934。

---

## 一、数据集浏览器 `/datasets`

- 自动扫描 LeRobot v3 数据集（判据 `meta/info.json` + `data/**/*.parquet`），跳过 `.venv`/`.git`/缓存目录
- 自动识别结果缓存 20 s，`?refresh=1` 强制重扫；索引按「文件 size+mtime 散列」缓存在 `WebServer/.cache/`
- 双相机同步播放、逐帧步进、0.25–2× 变速、拖拽 scrub
- 逐帧展示**全部标量字段**：`timestamp`、`frame_index`、`index`（全局帧号）、`episode_index`、`task_index`、任务描述，以及 `observation.state[]` / `action[]` 每一维；数据集里若有额外列，原样透传到「其他字段」
- 「跳到第 x 个 episode」（从 1 起）、按编号/任务描述筛选
- 「曲线」页画整集 state / action 各维并标播放头；「数据模式」页列数据集声明字段与统计

## 二、训练控制台 `/train`

### 视觉塔复用（`--init-vision`，2026-11-20 加）

蒸馏阶段只训 `vision.*`，训完 `train.py` 会另存一份 `runs/<run>/vision_distilled.pt`（7.6 MB，只有视觉塔）
+ 同名 `.json` 摘要（`image_size / steps / width / horizon / created`）。新开 run 勾上「复用已蒸馏的视觉塔」
就下发 `--init-vision auto --distill-steps 0`，`auto` 会挑 `runs/*/` 里 **同 image_size 最新**的那份。

- 兼容性硬校验：`vision.position` 这类形状不符会直接抛错（96 的塔喂给 128 会明确报「与当前视觉塔不兼容」）
- 只加载 `vision.*`，动作专家/主干仍随机初始化；EMA 也以加载后的权重为起点
- 同一次 run 断点续训（`--resume`）本来就自动跳过蒸馏阶段，跟这个开关无关
- 换数据集不会报错——但视觉塔是在**旧分布**上对齐 SigLIP 的，换域时建议老老实实重蒸（3000 步在这卡上约 3 分钟）

### 不改 train.py

控制台**不修改仓库代码**：只按 `train.py` 的 CLI 拼 argv、用 `subprocess` 拉进程、把 stdout 落盘，再解析它自己打印的 JSON 进度行（每 50 步一条，含 `loss / steps_per_s / eta_minutes / peak_vram_mb`；每 250 步一条 `val_loss`）。因此曲线有两个来源：新 run 读 `console.log`，历史 run 读 TensorBoard 事件文件（`tbparse.py` 是最小 TFRecord+protobuf 解析器，不依赖 tensorboard 包）。

### 参数与默认值

| 组 | 参数 | 推荐默认 | 依据 |
|---|---|---|---|
| 数据 | `image_size` | **128** | README：128 px 那版才到 270/300 |
| | `horizon` | 16 | 一次预测 16 步，执行前 5 步再重规划 |
| 两阶段 | `distill_steps` | **3000** | README：1k→3k 蒸馏是涨点关键之一 |
| | `distill_batch_size` | 16 | 仓库默认，未变 |
| | `steps` | **10000** | README：8k→10k |
| | `batch_size` | **64** | README：32→64 |
| 优化器 | `lr` | **3e-4** | 仓库默认，README 未提到改过 |
| | `optimizer` | adamw | 另有 muon（块内矩阵用 Muon，其余 AdamW） |
| | `ema` | **0.999** | README：好成绩那版加了 EMA |
| | `color_jitter` | **开** | README：好成绩那版加了颜色抖动 |
| 运行时 | `compile` | 开 | `torch.compile(model.forward)`，首次多几十秒 |
| | `save_every` | 0 | 0 = 只存 `latest.pt`（每 250 步自动覆盖） |
| | `device` | 占用最小的卡 | 同账号可能有人在跑别的任务 |

三套预设一键套用：**仓库默认**（96/1k/8k/32/无 EMA）、**README 最好成绩**（上表推荐值）、**快速冒烟**（96/0 蒸馏/200 步/bs16/不编译）。

### 训练哪些数据集（2026-11-20 起：不再只认 LIBERO）

原版 `train.py` 里把 LIBERO-Spatial 写死了：任务文本来自 `libero` 包、相机固定两路内嵌 `image` 列、
`state_dim=8 / action_dim=7`。现在这些全部改成按 `meta/info.json` 自描述读：

| 项 | 来源 | 说明 |
|---|---|---|
| 相机 | `features["observation.images.*"]` 的 `dtype` | `image` 走原来的内嵌字节解码；`video` 用 `ffmpeg -ss <from_timestamp> -frames:v <length>` 切 mp4。同一数据集不支持混用 |
| 状态/动作维度 | `observation.state`、`action` 的 `shape[0]` | HS 真机是 13 / 5（delta_x, delta_y, delta_z, delta_rz, gripper） |
| 任务文本 | `meta/tasks.parquet` | HS 只有一句 `pick and place object`；LIBERO 仍用 benchmark 的 10 句，顺序不变 |
| episode 表 | `meta/episodes/**` | video 数据集额外读 `videos/<cam>/chunk_index|file_index|from_timestamp` |

配套的三处修正：

1. `Batches` / `open_arrays` 的数组形状由缓存 manifest 自己声明（`num_cameras / state_dim / action_dim`），
   LIBERO 老缓存（version 2）没有这些键，回落 2 / 8 / 7，**2.9 GB 的旧缓存不用重建**
2. `fit_norm` 对「近乎常数维」兜底：真机夹爪 24788 帧里 99.5% 都是 1，`q01/q99` 重合 → `scale` 退化成 1e-6
   → 归一化爆到 1e6（实测 val_loss 7.8e8）。现在这类维改用实际极差做尺度；连续维逐位不变，LIBERO 不受影响
3. 视觉塔对单相机不再要求 `(B,3,H,W)`：`(B,1,3,H,W)` 也能走，2 相机路径的 token 序列与旧版完全一致（旧 ckpt 可续）

> 通用数据集的缓存 `identity` 记 version 3（多带 `cameras / state_dim / action_dim / videos`），
> 数据集或尺寸一变就报 `Cache configuration/source changed`，不会拿旧缓存凑合训。

### 写死、改不了的参数（页面上如实列出）

`weight_decay=0.01`、`grad_clip=1.0`、`warmup=100 步`、LR 调度 `min(step/100,1)×(0.1+0.45(1+cos(π·step/total)))`、`val_every=250`、`ckpt_every=250`、蒸馏阶段 `lr=1e-3`、始终开启的 random-shift 增广。这些在 `train.py` 里是常量，控制台不假装能调。

### 预检（点开始前先跑）

命中 error 就不让启动，逐项给原因：

1. **缓存**：按 manifest 里声明的 `image_size` **且** 建缓存的那个数据源找（目录名不可靠——本地 96 px 那份就叫 `runs/libero_cache`）；要存在且 `complete`。找不到时这一行会带一个「构建缓存」按钮（见下一节）
2. **数据源**：目录存在
4. **SigLIP 教师**：`~/.cache/huggingface/hub/models--google--siglip-base-patch16-224` 本地存在（服务器无外网，`local_files_only=True` 加载）；`distill_steps=0` 时跳过
5. **输出目录**：已有 `latest.pt` 又没勾续训 → error；勾了续训但没有 checkpoint → error
6. **磁盘**：低于 8 GB 给 warn（单 run 约 0.15 GB，但盘快满会波及别人）
7. **GPU**：所选卡已用 > 2000 MiB 给 warn（同账号 `gm` 下常有人在跑别的实验）

命中 warn 仍可启动（例如显存被别人占了一部分）。

### 构建缓存（换数据源/换尺寸时）

`train.py` 训练读的是 `runs/*cache*/` 里的定长二进制，缓存必须由同一个数据源建出来。预检发现缺缓存时，
红色的缓存行里会出现「构建缓存」按钮，点了就跑：

```
train.py --preprocess --source <数据源> --cache runs/cache_<源名>_<尺寸> --image-size <尺寸>
```

- 进度条按 `{"cached_file": ...}` 逐行推进（每个源 parquet 提交一次），页面每 1.2 s 拉一次 `/api/train/cache`
- 中途被停/失败不要紧：`--preprocess` 是断点续建，同一个按钮再点一次接着来
- 日志落在 `runs/.cache_build.log`，状态在 `runs/.cache_build.json`（刷新页面也会接着显示进度）
- HS 真机数据集（24788 帧 / 单相机）96 px 约 **26 s / 0.64 GB**，128 px 约 **35 s / 1.1 GB**

### 启停

- 启动：`subprocess.Popen(..., start_new_session=True)`，pid 与参数写进 `runs/<name>/console.json`，日志追加到 `runs/<name>/console.log`
- 停止：对**进程组**先 `SIGTERM`，12 秒不退再 `SIGKILL`；僵尸进程用 `/proc/<pid>/stat` 兜底识别
- 同一时刻只允许一个训练（`active` 非空时再启会 409）

## 三、HS 真机状态 `/robot`

### 为什么分两台机器

真机控制器 `192.168.1.10` 只在 gm-OMEN 的有线网段可达。训练服务器 `ps` 上能跟 25000 握手，但应用层直接 `recv → b''`（被拦）。所以：

```
浏览器 ──> ps:8931 (WebServer)  ──XVLA_ROBOT_BRIDGE──> 127.0.0.1:18010
                                                        │ SSH 反向隧道
                                                        ▼
                                              gm-OMEN:8010 (robot_bridge.py)
                                                        │ TCP 25000 / UDP 26000 / USB 相机
                                                        ▼
                                                    HS 双臂控制器
```

### 部署（三跳，缺一不通）

**① gm-OMEN 上起状态桥**（`pyorbbecsdk` 只在 lerobot06 环境里有）：

```bash
# 只读模式（默认，所有运动指令 403）
~/anaconda3/envs/lerobot06/bin/python /home/gm/hs_bridge/WebServer/robot_bridge.py \
    --port 8010 --fast-period-ms 10 --vision-period-ms 100

# 相机被别的进程占用时先只读机械臂
    --no-cameras
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--port` | 8010 | 监听口 |
| `--ip` | 192.168.1.10 | 控制器地址 |
| `--fast-period-ms` | 10 | 关节/位姿/力矩/夹爪采样周期 |
| `--vision-period-ms` | 100 | 相机帧周期 |
| `--no-cameras` | — | 不打开相机（场上有录制进程时用） |
| `--allow-motion` | 默认**开** | 运动开关；要回到只读用 `--no-motion` |

**② gm-OMEN 建反向隧道**（跨网段只有 SSH）：

```bash
ssh -N -R 18010:127.0.0.1:8010 gm@172.16.107.56
```

**③ ps 上起 WebServer**：

```bash
cd /home/gm/data/Xvla
.venv/bin/python WebServer/server.py --port 8931        # 默认代理 127.0.0.1:18010
# 改地址：XVLA_ROBOT_BRIDGE=http://127.0.0.1:18010 XVLA_ROBOT_BRIDGE_TIMEOUT=4.0
```

### 页面内容

- 顶部徽标：控制器链路 / `sysState` / 采样 Hz / 单周期耗时 / 运动闸门状态（只读 · 已启用）
- 三路相机格（head / wrist_left / wrist_right），`?since=<seq>` 轮询，未更新返回 204 不重绘；**三路并行拉**（串行会变成 step+3×RTT）；右上角显示 `大小 · 帧龄`（帧龄用 `/api/state` 的 `server_ts` 现场标定时钟偏差后算出，跨机时钟差 ~2 s 不能直接相减）
- 双臂卡片：9 个关节角（J5 是**直线轴 mm**，不是度）、6 维笛卡尔位姿 `[X,Y,Z,Rz,Ry,Rx]`（mm+度，ZYX）、6 维末端力矩（Fx..Tz）
- 末端卡片：闭合度圆环 + 行程/目标/`grasped`/`ocstatus`/目标力/目标速度/电流/电压/温度 + 标志位（链路异常 / 卡阻 / 已夹持 / 运动中）
- 控制面板：采样周期调整、使能/下使能/停止、笛卡尔 6 输入、关节 6 输入、末端通道选择 + 闭合度滑块（0=全开 255=全闭）

**卡阻判据**（避免误报）：只有「`status==4` 且未到位（`|position-OutCommand|>5`）且 closing 且 400 ms 内位置变化 ≤1 raw」才算 `stalled`。乐博 LMG-90 到位后仍报 `moving`，靠 `arrived` 兜住。

### 数字孪生（URDF 实时联动）

相机格下面是 `HSR-ER-DR705_full` 的 URDF 三维窗口，**只吃角度、不碰控制器**：

| 项 | 做法 |
|---|---|
| 模型 | `/twin/robot/model.urdf`（`package://` 已改写为相对路径）+ `meshes/*.STL`、`lebai_gripper/*.dae`、`linkerhand/*.glb` |
| 渲染 | `static/twin/urdf_twin.js`——自研 URDF 解析（link/joint 树 + `origin` 的 `Rz·Ry·Rx`）+ three.js `r169`，**没用 urdf-loader**，避免 `package://` 那套配额规则 |
| 驱动 | `window.__hsState`（`robot.html` 每 200 ms 写入）→ `Jn_L / Jn_R` = 度；渲染层做 `1-exp(-14t)` 插值，不吃帧 |
| 末端 | ch2 乐博夹爪 → `gripper_l_*`；ch1 LinkerHand → `rh_*`；按 `0 = 全开 / 255 = 全闭` 折成指关节角 |
| 未映射 | `waist`、`H1`、`H2` 控制器没给（`gp=0` 那 3 个数含义未确认），固定 0 |
| 首次加载 | 28 MB 网格（GLB 14 M + DAE 6 M + STL 6 M）；静态文件给了 `max-age=604800`，第二次进页面走缓存 |

静态文件服务补了两件事：按后缀给长缓存、按 mtime 做 304 协商（改完前端刷新即可，不用清缓存）。

> `J5` 读数 ±450 不是直线轴：拿当前姿态做 URDF-FK，法兰位置 X/Z 与控制器 `dBaseFbPos` 差 0.7 / 12.8 mm、
> 姿态差 **0.000°**——只有「7 个关节全是转动副、J5 是越过一圈的角度（452.99° ≡ 92.99°）」才可能吻合。
> 早期注释写的「gp=2 的 J5 是直线轴 mm」不成立。
> 另外左右臂各自反馈系的 Y 原点不同（ΔY = ∓509 mm），也只能当**报告系差异**看，不影响关节角。

点击右上角「正视 / 侧视 / 复位视角」切机位，「跟随中」可以冻结画面（对比历史姿态用）。

### 实测延迟（2026-11-20，vision_period=50 ms / 相机 30 fps）

| 环节 | 实测 |
|---|---|
| 相机 → 桥缓冲 | 30 fps 采图，vision 线程 50 ms 取一次 → 缓冲年龄 0–50 ms |
| 桥 → ps（SSH 反代） | 取帧 p50 **6.8** / max 8.1 ms；命令 p50 **8.1** / max 11.8 ms（抖动 ≤4 ms） |
| 控制器单条命令 | ~0.8 ms（快循环 8 条 6.12 ms） |
| ps → 浏览器（WiFi） | 中位 ~13 ms，**尾巴 100–150 ms**（网卡休眠唤醒），这是抖动主因 |
| **画面端到端帧龄** | p50 **42–45** / p95 **120–130** / max **155** ms；刷新 **8.9 Hz**（并行化前 4.8 Hz、最坏 440 ms 一帧） |
| **命令端到端** | p50 **21** / p95 **116** / max **146** ms，sd 28 ms |

结论：看画面/看状态够用；闭环遥操作不够——瓶颈是浏览器那一跳的 WiFi 抖动，不是桥或控制器。
要真做遥操作，控制循环放 gm-OMEN 本地，网页只做监视。

### 位姿有两个坐标系，别混用

控制器同时提供两个位姿源，**它们不是同一个点**（实测同姿态下差 237 / 747 mm，Y 相同）：

| 源 | 命令 | 含义 | 单条耗时 |
|---|---|---|---|
| `getLocData(gp)` | 命令查询 | **命令系（含工具/工件设置）**，`rob.mot.moveToPoint` 只认这个 | **22.4 ms** |
| `dBaseFbPos` | 反馈成员 | 法兰系 | 0.8 ms |

`getLocData` 太慢，进不了 100 Hz 快循环（实测把它塞进去后采样从 99.7 Hz 掉到 19.8 Hz）。
所以 `cell.py` 的做法是：**快循环只读法兰，再用一个低频标定的常值变换换算**。

$$\mathbf{T}_{\text{loc}} = \mathbf{B}\,\mathbf{T}_{\text{flange}}$$

实测三组不同姿态（原姿态 / Ry+2° / Rx+2°）拟合：右乘模型 $\mathbf{T}_{\text{loc}}=\mathbf{T}_{\text{flange}}\mathbf{M}$ 的平移在姿态间漂 **18–20 mm**，而左乘模型 $\mathbf{B}$ 稳定在 **0.000 mm**——所以两个源差的是**基座系的一个常值变换**，不是纯工具偏置。
运动中的端到端校验：2 mm / 2° 往返，页面位姿与直连 `getLocData` 偏差 **≤ 0.001 mm**。

> 若哪天用了不同的工具/工件号，页面顶部的「法兰」小字与 6 维位姿会出现系统性偏差——
> 这时的判据是快照里的 `tcp_calib_residual_mm`（正常 0.00x，工具变了会跳到 >1）。

### 运动（2026-11-20 起默认开启）

状态桥现在**默认允许运动**，但每一条指令仍要带 `"confirm": true`，并且有四道保护：

| 保护 | 实现 |
|---|---|
| 独立 socket + 锁串行 | 运动与 100 Hz 采样完全隔离；控制器不接受并发/排队，并发下发会丢指令 |
| 返回值校验 | `moveToPoint`/`setEn`/`stopMove` 必须返回 0，`gripper.*` 必须返回 1，否则报错 |
| 步长硬限 | 笛卡尔单步 ≤ **5 mm / 2°**，关节单步 ≤ 2（度）；超限 400，指令不下发 |
| 使能跟踪 | 首次按 `sysState==0` 推断，未使能拒绝运动并提示先「上使能」 |

现场有人跑采集时用 `--no-motion` 起，`/api/cmd` 全部 403。

`op` 取值：`enable` / `disable` / `stop` / `estop`（双臂）/ `cartesian` / `joint` / `gripper`。
`gripper` 的 `action` 是 `open` / `close` / `move`（`position` 0~255）/ `force` / `speed`。

**两个现场注意**：`moveToPoint` 是**异步排队**的，速度约 0.6 mm/s，上一条没走完发下一条会被丢掉，别连点；
`disable` 会让机械臂**重力下垂**（实测 Z 掉 15 mm），非必要不要点。关节模式（`bisJoint`）已于 2026-11-20 真机验证：J1 ±1° 往返残差 0.000°。

## 四、推理控制台 `/infer`

开环评估：加载 checkpoint，在训练缓存上取窗口（图像 + 状态 + 指令），流匹配采样出动作块，与真值比 L2 误差。

- **checkpoint 自动扫描**：`runs/*/*.pt`（`latest.pt` / `step_*.pt`；`vision_distilled.pt` 是视觉塔单文件，不列为可推理项）。步数与 val_loss 从文件名 / TB 曲线惰性推导，列表页不读权重。
- **推理配置**：数据缓存（建议用训练同款）、设备、episode 数（优先验证集）、每集窗口数、流匹配步数、batch、EMA 开关（默认开，用训练保存的指数滑动平均权重）。
- **产物**：`runs/infer_results/<run>__<ckpt>__<时间戳>/`，含 `summary.json`（逐集 / 逐步 / 逐维 L2）、`overview.png`（平均误差随预测步数曲线 + p90 带）、最差 6 个窗口的预测 vs 真值对比图；页面「历史结果」下拉可回看历次。
- **进程模型**：与训练台一致——`inference.py` 管 `runs/.infer.json` 状态文件 + `runs/.infer.log` 日志，worker 是独立子进程，网页轮询 JSON 进度行，可中途停止。

## 五、数据采集 `/collect`

**采集链路与控制链路分离**：`collector.py` 是独立后端进程（跑在 gm-OMEN :8011，自己开 HsCell 只读连控制器 + 相机），落盘 LeRobot v3；运动指令**不经过它**——页面点动/就位仍走状态桥 `robot_bridge.py` 的 `/api/cmd`（5 mm/2° 限幅 + confirm）。ps 经 `ssh -N -R 18011:127.0.0.1:8011` 反代，由 `server.py` 代理 `/api/collector/*`。

**采集配置**（页面可改、持久化在 `<root>/.collector_config.json`）：
- 数据集名 + 保存根目录（gm-OMEN 默认 `/home/gm/hs_data`）、语言指令（task，同文本自动共用 task_index）
- 视觉采样周期（= 落盘 fps，默认 50 ms = 20 fps 对齐 HS 数据集约定；libero 是 10 fps）与标量周期（喂采样线程）可分别设置
- action 格式：`hs5`（x,y,z,rz + gripper，5 维，对齐 hs_robot_dqcfql merged）或 `libero7`（位姿 6 维 + gripper，7 维）
- 附加通道：六维力（`observation.force_left[6]`）、夹爪开合（`observation.gripper_left[1]`）
- **图像裁剪/缩放**：每路相机 `crop x,y,w,h | resize w,h`，保存形态预处理；训练端 resize 到 96/128 由 train.py preprocess 自动做
- **初始位姿**：每集开始前把机械臂走到固定起点——「记当前位置」存参数，「走到初始位姿」由页面分批步进（控制链路），收敛判据 0.4 mm / 0.3°

**字段约定**（对齐 libero_src / HS 数据集，train.py 无需改动直接可训）：`observation.state[13]` = 左臂 7 关节 + 6 笛卡尔位姿；相机存 h264 mp4（`videos/observation.images.<cam>/`），标量存 parquet，帧数严格一致。

**Episode 生命周期**：开始 → （暂停/恢复）* → 停止并落盘；落盘 = 关 ffmpeg + 写 parquet + 更新 meta（info.json / tasks / episodes 索引 / fps 映射），然后 **scp 增量同步到 ps** `datasets_real/`（`--sync-to`，可关）——采完即可在数据集浏览器查看、训练页建缓存开训（preprocess 要求每任务 ≥2 集）。

启动（gm-OMEN；与状态桥并行，相机实测 MJPG 模式可双进程共享）：

```
cd ~/hs_bridge/WebServer && nohup ~/anaconda3/envs/lerobot06/bin/python collector.py --port 8011 --root /home/gm/hs_data >> ../Log/collector.log 2>&1 &
ssh -N -R 18011:127.0.0.1:8011 -o ServerAliveInterval=20 -o ExitOnForwardFailure=yes gm@172.16.107.56
```

## 六、任务控制 `/missions.html`（2026-12-01 加）

三个 mission 的配置和控制。Mission 1 / 3 还没有代码，只有说明；Mission 2 是 `mission2/`（端子/电容分拣 + TAM/ZLPFC 双臂交接）。

```
浏览器 → ps:8934（server.py 第二个实例）→ 127.0.0.1:18013 → 隧道 → gm-OMEN mission_bridge.py:8013（仅回环）
                                                                        ├─ 启动 / 停止 mission2 子进程（run_mission2.py --config <方案文件>）
                                                                        ├─ 读写 ~/hs_bridge/mission2/waypoints.json（默认方案）和 sets/<名字>.json（其它方案）
                                                                        ├─ 调视觉工程的 set_component_grasp_z（抓取 Z 高度）
                                                                        └─ 只读当前关节角（record_waypoint.read_waypoint）
```

8931、8932、robot_bridge、collector、teleop 都不受影响。后端自己**不**给控制器发运动指令：运动只由 mission2 子进程写，启动前复用 mission2 的同一套预检（8010 只读且无锁无 Teach、没有同事的 RL 进程、视觉入口齐全、点位完整且已标定）。

后端启动（gm-OMEN）：

```bash
cd ~/hs_bridge/WebServer && nohup setsid ~/anaconda3/envs/lerobot06/bin/python mission_bridge.py --port 8013 >> ../Log/mission_bridge.log 2>&1 < /dev/null &
```

`--root` 默认是 `~/hs_bridge`（里面要有 `mission2/` 和 `HSrealRobot/`）；`--no-motion` 让 `/api/start` 返回 403，只留配置和演练。隧道用 `WebServer/tunnel_keepalive.sh 18013 8013`（断了自动重连）。

| 接口（ps 上加前缀 `/api/mission`） | 方法 | 说明 |
|---|---|---|
| `/api/health` | GET | 后端 pid、是否允许启动、mission2 是否在跑 |
| `/api/missions` | GET | 三个 mission 的清单（mission1/3 `not_implemented`，mission2 `ready`） |
| `/api/status` | GET | 运行状态、当前阶段、进度、已用时间、退出码、结果（completed/stopped/failed）、阶段清单 `stages`、按配置算出的全部阶段名 `expected`、当前方案 `set` |
| `/api/preflight?set=` | GET | 逐项预检结果 + 将要执行的命令（命令里带 `--config <方案文件>`） |
| `/api/start` | POST | `{mission:"mission2", confirm:true, countdown_s:5, set?}`；子进程 `start_new_session` 脱离，立即返回 pid；mission1/3 → 400，预检不过 → 409，方案不存在 → 400 |
| `/api/dry-run` | POST | `{set?}`：同步跑 `--dry-run`，返回输出和退出码；不需要标定 |
| `/api/stop` | POST | `{confirm:true}`：SIGINT → 等 20 s → SIGTERM → 10 s → SIGKILL，再按 `logs/.current_vision.json` 兜底结束视觉子进程组；返回实际发了哪些信号 |
| `/api/log?offset=&limit=` | GET | 当前运行的日志尾部（`logs/web_<时间>.log`），格式同 `/api/train/log` |
| `/api/waypoints?set=` | GET | 当前方案的规范化配置（每个点都是 `{joints, after, speed_pct}` 对象）、`calibrated`、`missing`、`expected`、`set`；`set` 不存在 → 400 |
| `/api/waypoints` | POST | `{set?, objects?, motion?}`，保存到指定方案（默认 `default`）。`objects` 只需带改动的路径：`{objects:{tam:{left_handoff_path:[step,…]}}}`，`step` 两种写法都认：旧写法 `[J1..J7]`，或 `{"joints":[J1..J7],"after":["right_hand_close","left_gripper_open"],"speed_pct":40}`（`after` 到位后依次执行的动作，最多 3 个；`speed_pct` 可省略）。`motion` 只接受 `move_mode`（`moveToPoint`/`nfs_j`）和 `speed_pct`（10–100）；`hands` 只接受 `ignore_right_hand`（true/false，默认关：右手动作不执行、不查右手、松左爪不要求右手确认，**物体会掉落**，调试用）。原子写入，旧版留在 `mission2/backups/waypoints_*.json`（默认方案）或 `backups/set_<名字>_*.json`；**任何实际改动（点位、动作、速度、模式）都把该方案的 `calibrated` 置回 false**，运行中 409。保存 TAM 的路径时，如果 ZLPFC 的同名路径还是空的，就自动填入相同的点（连动作），返回里的 `auto_filled` 列出填了哪些；ZLPFC 已有点的路径不会被自动覆盖 |
| `/api/waypoints/sets` | GET | `{items:[{name, file, exists, calibrated, complete, error_count}], default:"default"}` |
| `/api/waypoints/sets` | POST | `{action:"create", name, source?}`：把 `source`（后端默认 `default`；页面传的是当前方案）整份复制成新方案，`calibrated` 置 false；名字不合法、叫 `default`、已存在 → 400。`{action:"delete", name, confirm:true}`：文件移到 `backups/sets_removed_<时间>/`；`default` 不能删、缺 confirm → 400。两种操作在 mission2 运行中 → 409 |
| `/api/waypoints/calibrate` | POST | `{set?, calibrated:true, confirm:true}`；路径不完整时拒绝；从不自动置 true |
| `/api/pose?arm=left\|right&set=` | GET | 只读当前 7 轴角和 TCP（连一次控制器，不发指令） |
| `/api/grasp-z` | GET/POST | 读：各元件 × 模板状态的抓取 Z 和允许范围；写：`{component, state, z, confirm:true}` 经 `mission2/grasp_z_tool.py` 调视觉工程现有的 `set_z`，越界时原样返回它的拒绝原因；写前把注册表、模板、TAM 两个配置备份到 `mission2/backups/grasp_z_*/` |

抓取 Z 是**基坐标系下法兰的绝对 Z（mm）**，改的是视觉工程模板，下次抓取生效，不需要机器人在线。TAM 的值在 `configs/tam_yolo_two_state_cycle.json` / `tam_yolo_auto_cycle.json`，其余元件在模板文件 + `configs/components_grasp_registry.json`。允许范围由当前工作空间余量算出（12-01 线上是 13~197 mm，很宽），所以页面的确认框是主要的把关。

停止语义：和命令行 Ctrl-C 一样——停左臂、结束视觉子进程、不下使能、不松夹爪。停止后先由现场人员判断物体和两臂状态。运行中页面把 Z 输入、点位表、保存、标定全部禁用。

点位编辑器里的"覆盖"按钮是手动的 TAM → ZLPFC：编辑 TAM 时叫"把这条路径复制给 ZLPFC（覆盖）"，编辑 ZLPFC 时叫"用 TAM 的这条路径覆盖"，都是用**已保存的** TAM 路径盖 ZLPFC 的同名路径（连每个点的到位后动作），先弹确认框；编辑器有未保存的改动时按钮禁用。

**点位方案**（12-01 晚加）：左栏最上面的下拉选方案。`default` 就是 `mission2/waypoints.json`；其它方案是 `mission2/sets/<名字>.json`（名字：字母、数字、下划线、短横线，最长 32），每套方案各有自己的点位、动作、轨迹设置和 `calibrated`。"另存为"把当前方案整份复制成新方案（回到未标定）；"删除"要把文件移到 `backups/sets_removed_<时间>/`，默认方案不能删。编辑、演练、一键启动都针对选中的方案，启动确认框里写方案名；页面记住上次选的方案（浏览器 localStorage）。切换方案时如果编辑器有未保存的改动，会先问。

**起始位路径**（12-02 加）：`left_start_path`，任务一开始左臂先走到这里再跑端子识别（头部相机要从上方看料盘，臂停在镜头前会把它挡住）。路径下拉最前面的"左臂到起始位（让开料盘）"，TAM 和 ZLPFC 下都有（ZLPFC 那份是自动填的副本，不执行）；缺这个点和缺别的路径一样禁止启动。

**到位后的动作**（12-01 晚加）：点表中某一行，表下出现"第 N 点到位后依次执行"的三个槽位，每个槽位选一种动作：`right_hand_close`（右灵巧手闭合）、`right_hand_open`、`left_gripper_close`（左夹爪闭合，**必须确认夹到东西才算成功**，空夹会超时报错停机）、`left_gripper_open`。行号旁的黄点表示这个点带动作。一条保险：左夹爪正夹着东西而右灵巧手没夹到时，`left_gripper_open` 会被拒绝并停机（保留"确认右手夹住才松左爪"的意图）。旧写法的点（纯数组）按原来的行为补默认动作：`right_receive_path` 最后一个点后 = 右手闭合、左爪打开；`right_green_path` 最后一个点后 = 右手打开；其它点没有动作。所以**线上的 `waypoints.json` 一个字没改，跑起来和原来完全一样**（12-01 dry-run 核对过：28 个阶段一一对应）。阶段名相应变成 `obj.act.<路径>[i].<k>`（原来是 `obj.right_hand_close` 这种写死的名字）。

**轨迹设置**（12-01 晚加）：左栏"轨迹设置"卡里选运动方式。

- `moveToPoint`：`rob.mot.moveToPoint`，**指令里没有速度参数**，页面上的速度滑条是灰的。**关节模式在这台控制器上不执行**（12-02/12-03 两次真机实测，指令返回 0 但臂不动，见 mission2/README「运动方式与速度」）；页面还留着这个选项，标注待改。笛卡尔模式有人用过，和这里的关节点位无关。
- `nfs_j`（12-03 真机验证通过，线上 `default` 已切到它）：技能序列的 J 指令 `J {gp,[j1..j7,0,0]} VEL=n%`（手册《技能序列用户说明书5》：VEL 1–100%，"J 没有到位判断，只能轮询"）。每条臂一个技能任务（`mission2_left` / `mission2_right`），一段轨迹走完 `nfsDeinit`；到位判断靠关节轮询。实测：`VEL=20%` / `50%` 带百分号的写法控制器认，左臂 J1 转 2° 到位误差 ≤0.0002°，VEL 50% 峰值 2.37°/s（短行程；这么慢推测是示教器全局倍率很低，没核实）。右臂任务、长行程、整条轨迹还没在真机上跑过。再验证用 `mission2/verify_j_move.py`（见 mission2/README）。

速度是整套方案一个值（配置格式里每个点可以单独写 `speed_pct`，界面这次没做）。`start_timeout_s` / `move_timeout_s` 这两个超时**保存接口不收**（`motion` 只接受 `move_mode` / `speed_pct`），要改只能改方案文件；线上 `default` 12-03 起是 10 s / 180 s。

**未识别的物品跳过**（12-03 加）：顶层键 `skip_missing`（布尔，保存接口不收，只能改方案文件）。打开后 mission2 每段视觉前先只拍照检查，没检出的阶段在状态里是 `skipped`（带 `reason`），进度多了 `skipped` 计数；页面用虚线圈显示、徽标「跳过未识别」。详见 mission2/README。

**交接顺序改了**（12-03 下午，用户定）：左臂到交接点 → 右臂到接收点 → 左夹爪打开 → 左臂撤退 → 右灵巧手闭合 → 右臂去绿区。旧写法点位的默认动作跟着变了，阶段表里动作步骤的名字也变（`obj.act.right_receive_path[i].0` 现在是左夹爪打开，`obj.act.left_retreat_path[i].0` 是右手闭合）；页面要硬刷新。

**任务一开始先张开右手**（12-03 下午加）：阶段表第一步是 `start.open_right_hand`（页面显示「任务开始 · 右灵巧手张开…」），倒计时结束后先做它，左臂再去起始位。右手之前从没在交接前被张开过，15:55 那次带着收拢的姿态到了接收点，合在了左夹爪上。页面要硬刷新才能看到新的阶段清单。

**按配置直接跳过某段视觉**（12-03 下午加）：顶层键 `skip_vision`（数组，可选 `terminals` / `capacitors` / `tam` / `zlpfc`，只能改方案文件）。列表里的段不检查也不跑，状态里是 `skipped`；演练输出里列出被跳过的段。真跑时视觉程序因规划类问题自己停了（没检出、数量不够、抓取几何不过），`skip_missing` 打开的话同样记成跳过。详见 mission2/README。

**忽略右手（调试）**（12-01 晚加）："轨迹设置"卡里的勾选框，对应 `hands.ignore_right_hand`。右手 CAN 链路不通时用：右手的两个动作跳过（日志里记 `skipped`），每个物体开始前不查右手，松左爪不再要求右手确认夹住——**物体会在交接点掉落**。打开后徽标显示「忽略右手」，启动确认框里也有警告。

**启动时自动上使能**（12-01 晚加）：mission2 启动预检会给没使能的臂上使能（照视觉程序 `Remote.open()`：有报警先 `reset()` 等 `sysState` 回 0，再 `setEn`，读回确认），不需要现场先上使能；日志记 `enable_at_start`。 12-03 起两臂都使能着也会先清报警（`sysState≠0` 就 `reset()` 等 `sysState` 回 0），否则第一步运动会被"控制器有报警"拒绝。

**3D 视图**（12-01 加）：运行卡下面的面板用 `twin/urdf_twin.js` 加载 URDF 孪生（和 robot.html 同一套资源，34 个网格约 28 MB，第一次开要几秒，之后走浏览器缓存）。它只 `GET /api/robot/state`（空闲 2 Hz，mission 运行中 5 Hz），不发任何指令。三种状态：**实时**（跟随关节角，默认）；**预览**（编辑器里点了某一行，对应那条臂摆到该点的关节角，点"跟随实时"回来）；**演练动画**（点"演练"后按 TAM → ZLPFC 的顺序把各条路径放一遍，每段按关节匀速约 45°/s，走完停 0.8 s；带动作的点停 0.8 s + 每个动作 0.6 s，并在标签里写出动作名；放完自动回实时）。"动画速度"下拉 ×0.5 / ×1 / ×2 只影响这段演示动画，**和真机速度无关**。轨迹线：TAM 实线、ZLPFC 虚线；两套点位重合时 TAM 是实心点、ZLPFC 是半透明外圈；正在编辑的路径和真跑时当前阶段的路径用琥珀色加亮。轨迹位置是按 URDF 正运动学算的末端位置，关节空间线性插值，只是示意，不是控制器的实际插补。

主页"任务控制"卡片每 8 s 读 `/api/mission/missions`；在 8931（旧进程）上显示"打开时转到 8934"。

离线测试：`python WebServer/tests_offline/mission_bridge_offline.py`（假 Popen、假 Z 工具、临时目录，不连硬件）。

## 七、视觉调试 `/vision-tools.html`（2026-12-04 加）

把视觉工程 `vision_tools/常用指令.md` 里的命令搬到了页面上，比赛现场不用开终端：`http://172.16.107.56:8934/vision-tools.html`（任务控制页页头有「视觉调试 →」；8934 的 server.py 按文件名直接取，不用重启）。**它不新增任何能力**——每条命令和文档里的逐字一样，只是多了参数表单、确认框、实时日志和结果图。视觉工程本身一行没改。

```
浏览器 → ps:8934（/api/mission/tools/*）→ 18013 → gm-OMEN mission_bridge.py:8013
                                                     └─ vision_tools.py：清单（白名单）→ 校验参数 → 拼成参数表 → Popen（不经 shell）
                                                          子进程 cwd=/home/gm/Project/vision，解释器、脚本、参数同文档
```

**清单**：11 组 25 个工具——抓取后抬高 60 mm（TAM / ZLPFC）、按元件抓放、TAM 两状态抓放、三个端子到蓝区 / 三个电容到橙区、只拍照识别（采图 / 全画面 / 离线识别已存的 RGB-D）、左夹爪读状态 / 设开口、各元件的固定抓取 Z、端子放置 Z、固定拍照位、电容橙区放置姿态 / 高度、手眼标定、螺丝尖端 TCP 标定、相机视频流 / 只采一组 RGB-D / `lsusb -t`、模板准备进度 / 采集参考图 / 登记抓取位（新旧两个入口）、薄膜电容状态参考。每个工具有一到几种**跑法**（只拍照检查 / 生成计划（不运动）/ 真机执行 / 查看 / 写入…），卡片上的命令预览随跑法和参数变，可以一键复制。左上角能按名称或说明筛选；顶部「当前配置」只读地列出线上生效的手眼文件、软件范围、速度、放置 Z、拍照位和橙区放置。

**风险和确认**：每种跑法标了风险——开相机 / 读机器人 / 动臂 / 动夹爪 / 改配置 / 交互。**动臂、动夹爪、改配置三种先弹确认框**，框里写命令和注意事项；动臂的确认框默认有 3 秒倒计时（0–10 秒可改，记在浏览器里），倒计时中确认键变成「取消启动」，Esc 也能取消。参数越界时运行键不响应，出错的那一栏标红并说明范围。

**保险**（都在后端，绕过页面直接调接口也一样）：

- **清单是白名单**：工具、跑法、参数只在 `vision_tools.py` 的 `CATALOG` 里；数字查范围，枚举查取值，目录只能放在 `vision_reports/` 或 `calibration_runs/` 下（新建会话的目录必须不存在，继续/计算用的必须存在）；命令以参数表交给 `Popen`，没有 shell。
- 后端以 `--no-motion` 启动时，动臂、动夹爪的指令一律 403。
- 读机器人、动臂、动夹爪的工具启动前做 mission2 的两项检查：没有同事的 RL 训练进程，8010 是只读桥且无 Teach 会话。
- **和 mission2 互斥**：两边共用 `mission2/.mission2.lock`（子进程也持有这把锁：后端被杀，锁也要等工具结束才放）。mission2 在跑时工具不能启动；工具在跑时 mission2 的预检多一项「没有视觉调试工具在运行」，`/api/start` 也拒绝。同一时间只能跑一个工具。
- 停止和 mission2 同一节奏：SIGINT → 20 s → SIGTERM → 10 s → SIGKILL，发给整个进程组；接口立即返回，升级在后台做（超过 ps 代理的 8 秒超时）。后端重启过的话，按进程是否还在活着把没标结束的工具补标成结束。
- 结果文件的只读接口只认 `vision_reports/`、`calibration_runs/`、`camera_reports/`、`configs/` 四个目录（12-05 加了 `camera_reports`：只采 RGB-D 的工具写在那里）；目录参数可以放在前三个之下。
- **参数里的数字最多 6 位小数**（12-05 修：原来按 6 位有效数字格式化，几百毫米的坐标会被吃掉小数，页面预览和实际执行的数不一样）；现在页面预览里的命令就是实际执行的命令。

**运行**：子进程 `start_new_session`、`PYTHONUNBUFFERED=1`；交互式工具（手眼标定采样、TCP 标定采样、薄膜电容参考）接一根 stdin 管道，输出台多出一行输入框（回车发送）和「回车 / START / q」三个快捷键。日志在 `mission2/logs/tool_<日期>_<时分秒>_<微秒>.log`（12-05 起带微秒，同一秒里先后启动不会写进同一个文件），状态在 `mission2/.web_tool.json`；每种跑法有自己的超时（交互式 3 小时），超时按停止的节奏结束。运行中每 1 秒、空闲每 4 秒轮询一次；页面右下角显示日志文件名。结束后「这一轮的结果」列出日志里「结果目录：」或 JSON 行 `"output"` 指到的目录（加上目录参数）里的图片缩略图（点开看大图）和 json / md / txt / csv 文件（展开看内容，JSON 排版显示）——没跑完的那一轮也会显示它拍到的图。程序失败时页面顶部出一条提示：最后一句日志 + 照着做的下一步（控制器 2 秒没应答、没找到料盘、没检出、相机没打开、连不上控制器……按日志里的关键字匹配）。

**抓取 Z** 不走工具，用的是原来的 `/api/grasp-z`：页面上是一张表，每行改数值后点「保存」，弹的确认框里写明改哪个、从多少改到多少。12-05 起表里**现值不在允许范围内的行会标出来**（琥珀色）：这种状态下的抓取会被程序自己的范围检查拦下，保存也会拒绝原值写回。

**文档加了新命令怎么办**：在 `vision_tools.py` 的 `CATALOG` 对应组里加一项（`id`、`title`、`doc`、`script`、`modes`、`params`），`SCRIPTS_IN_DOC` 同步，并在 `tests_offline/vision_tools_offline.py` 的 `test_command_lines_match_the_document` 里加一行期望的命令——那条测试就是用来保证页面命令和文档逐字一致的。改完同步 gm-OMEN 的 `~/hs_bridge/WebServer/`，8013 空闲时按端口 pid 重启；页面不用动。

| 接口（ps 上加前缀 `/api/mission`） | 方法 | 说明 |
|---|---|---|
| `/api/tools/catalog` | GET | 分组 → 工具 → 跑法 / 参数（类型、范围、默认值、说明）、每种风险的标签和解释、哪些风险要确认（`confirm_risks`）、元件清单 |
| `/api/tools/current` | GET | 当前生效的三份配置：公共运动配置、拍照位、电容橙区放置（各项带 `ok` / `error`） |
| `/api/tools/reports?limit=` | GET | `vision_reports/`、`calibration_runs/` 下最近的目录，给下拉框当候选 |
| `/api/tools/run` | POST | `{tool, mode, params, confirm?}`：返回 pid、完整命令、日志路径。参数不合法 400，缺 `confirm:true` 400，目录不存在 404，只读模式 403，mission2 或别的工具在跑 409 |
| `/api/tools/status?offset=&limit=` | GET | `running`、`outcome`（ok / failed / stopped / timeout / unknown）、退出码、日志增量（`next` 作下次的 offset）、结果目录、是否交互式 |
| `/api/tools/stop` | POST | `{confirm:true}` |
| `/api/tools/input` | POST | `{text}`：给交互式工具发一行（≤200 字符，不带换行） |
| `/api/tools/list` `/images` `/image` `/text` | GET | 只读结果文件：目录清单、图片清单、图片字节、文本（超长只给末尾） |

`/api/tools/reports` 除了最近的目录（`items`），还返回 `captures`：最近真的采过图的 capture 目录（带 `capture_report.json` 的），页面上「识别已保存的 RGB-D」的下拉只列这些，默认选最新的一组。

`/api/health` 多了 `tool_running` 和 `tool`。离线测试：`python WebServer/tests_offline/vision_tools_offline.py`（假 Popen、假的视觉工程目录，28 项，不开相机不连机器人）。

页面本身另有一套无头浏览器检查（可选，需要本机的 Google Chrome 和 Node ≥ 22）：先起假环境 `python WebServer/tests_offline/page_check/harness.py 18944`（真的任务后端 Handler + 假的视觉工程 + 假的子进程，外面套一个模拟 ps 代理的入口），再开一个终端跑 `node WebServer/tests_offline/page_check/drive.mjs http://127.0.0.1:18944`——按现场会走的顺序把页面点一遍（跑法切换、参数越界、确认和倒计时、交互式输入和停止、mission2 在跑 / 只读模式、断线恢复、失败提示、capture 默认值、三种屏宽），53 项检查，截图和报告在系统临时目录的 `xvla_page_shots/`。同样不碰硬件。

**2026-12-05 凌晨的真机实测**（除了动臂的跑法，全部从这个页面的接口真跑过一遍；机械臂一次没动）：不碰硬件的 7 个、要开相机的 11 个、读机器人 / 动夹爪的 5 个、交互式标定 6 个、写配置的 4 个都正常启动并结束；写配置的 4 个只写了和现值相同的数，测完把文件恢复成测试前的字节。当时灯是关着的，所有「识别」都停在「未定位到深蓝料盘」——识别成功这条路要在灯亮时自己再点一次「只拍照识别」确认。

**没做的**：无鉴权（同整套控制台，仅限内网）；后端不检查相机是不是被别的进程占着——同事的采集服务开着、或别的视觉程序在跑时，不要点开相机的指令（视觉程序自己会报错退出，但可能把对方的相机流挤掉）；交互式工具只支持"发一行"，靠方向键或单字符菜单的程序不适合放上来；手机宽度上目录在上、输出台在下，点了运行会自动滚到输出台，是用手机应急的水平，正式用还是用电脑。

## HTTP 接口

| 路由 | 方法 | 说明 |
|---|---|---|
| `/api/datasets` | GET | 识别到的数据集清单（`?refresh=1` 强制重扫） |
| `/api/episodes?ds=` | GET | episode 列表 |
| `/api/episode?ds=&ep=` | GET | 单集全部帧的标量数据 + `segments` |
| `/api/images?ds=&ep=&start=&count=` | GET | 图像分块，JPEG base64（`count` ≤ 64） |
| `/api/train/cache` | GET | 缓存构建任务状态（running/进度/complete/error） |
| `/api/train/cache/build` | POST | 起 `--preprocess`，参数同预检（source/image_size/seed） |
| `/api/train/cache/stop` | POST | 停构建（不删半成品，可续建） |
| `/api/system` | GET | GPU 占用、磁盘、教师模型、缓存清单 |
| `/api/train/meta` | GET | 默认值、三套预设、写死参数 |
| `/api/train/runs` | GET | 历史 run + 当前活动进程 |
| `/api/train/status` | GET | 活动进程快照（阶段/步数/loss/ETA/显存）+ 系统状态 |
| `/api/train/curves?run=` | GET | loss / val loss / 步速 / 显存 / 成功率序列 |
| `/api/train/log?run=&offset=` | GET | 日志增量（offset 传上次的 `next`） |
| `/api/train/preflight` | POST | 预检，返回逐项结论 + 将要执行的命令 |
| `/api/train/start` | POST | 启动训练（body 即表单参数） |
| `/api/train/stop` | POST | 停止（`{"run": name}` 可选） |
| `/api/robot/*` | GET/POST | **反向代理**到 `XVLA_ROBOT_BRIDGE`（默认 `http://127.0.0.1:18010`），原样透传状态码、`Content-Type`、`X-Frame-Seq` |
| `/api/mission/*` | GET/POST | **反向代理**到任务后端 `XVLA_MISSIONS`（默认 `http://127.0.0.1:18013` → gm-OMEN `:8013`），前缀换成 `/api/`；`start/stop/dry-run/grasp-z/pose` 超时放宽到 90 s。只有 8934 实例有。视觉调试工具的 `/api/mission/tools/*` 也在这里（第七节） |

状态桥自身的接口（`robot_bridge.py`，挂在 8010/18010）：

| 路由 | 方法 | 说明 |
|---|---|---|
| `/api/health` | GET | 链路、`sysState`、实际 Hz、周期耗时、相机状态、运动闸门 |
| `/api/state` | GET | 双臂 + 末端完整快照（与页面同结构） |
| `/api/frame/<cam>?since=<seq>` | GET | JPEG 原字节；`seq` 未变返回 **204** |
| `/api/cameras` | GET | 只枚举相机，不开流 |
| `/api/config` | POST | `{"fast_period_ms":..,"vision_period_ms":..}`（快 2–1000，视觉 20–5000） |
| `/api/cmd` | POST | 运动指令；需 `confirm:true`；只读模式（`--no-motion`）下 403 |

## 已知边界

- **无鉴权**，`0.0.0.0` 绑定，仅限实验室内网使用。运动现在默认开启，内网任何人都能 POST `/api/cmd`——需要收紧时用 `--no-motion` 或加一层共享 token。
- 服务器**无外网**：LIBERO 的新尺寸缓存仍要带 `--stream` 走 HF（要隧道），控制台只会跑**本地源**的 `--preprocess`；本地源（`datasets_real/*`、`libero_src`）点按钮即可。
- 磁盘长期紧张（`/home/gm/data` 多次到 98%），删 run 请用 `runs/<name>` 精确路径。
- `libero_src` 是子集：`info.json` 声明 1693 集，本地实际 433 集（`episode_index` 1260–1692）。
- **视频型相机首次打开一集约 0.8 s**（整段 mp4 解一次，之后走内存缓存）；`ffmpeg` 需在 PATH 里，没有就报错到页面。

## 兼容的两种数据形态

v3.0 的 `info.json` 里相机字段有两种 `dtype`，两条路都要能走：

| `dtype` | 存法 | 取帧方式 | 例子 |
|---|---|---|---|
| `image` | 每帧一张图存在 parquet 里 | 直接读字节转 JPEG | `libero_src` |
| `video` | 整段 episode 编码进 `videos/{key}/chunk-*/file-*.mp4`（h264） | ffmpeg 按 `from_timestamp` 切 + 拆 MJPEG 流 | HS 真机合并数据 |

`video` 型的定位信息不在 `info.json`，而在 `meta/episodes/**/parquet` 的
`videos/{key}/{chunk_index,file_index,from_timestamp,to_timestamp}`，建索引时一并读进来。

对齐校验（`hs_robot_..._48episodes`，ep0 尾 / ep1 头）：页面第 428/429 帧 = 视频第 428/429 帧，
ep1 第 0..3 帧 = 视频第 430..433 帧，**逐帧 md5 一致**，没有 ±1 帧漂移。

> `tasks.parquet` 的列名也不统一：pandas 写出来是 `__index_level_0__`，合并脚本写出来是 `task`。
> 读取时按"除 `task_index` 外的第一列"取值，不写死列名。
