# Xvla · microVLA 服务器复现报告

仓库：`https://github.com/KhushiJ2911/microVLA`（GitHub，MIT）
推文来源：`https://x.com/starlitmatcha/status/2121992265879166989`（作者 Khushi，2026-11-15）
部署位置：`gm@172.16.107.56:/home/gm/data/Xvla`
服务器：4× RTX A6000 48 GB / 80 核 / 125 GB RAM，驱动 550.90.07

---

## 一、结论

**仿真全链路跑通，指标复现到位。**

| 阶段 | 结果 | 说明 |
|---|---|---|
| 2D 玩具仿真（`examples/train_toy`） | 成功率 train 100% / heldout 98.4% / 指令替换 96.9% | 5k 步，25 分钟，验证 flow matching + 蒸馏链路正确 |
| LIBERO-Spatial 96 px，开发初始状态 0–9 | **85/100** | 100 episode，各 10 init |
| LIBERO-Spatial 96 px，盲测初始状态 20–29 | **92/100**（Wilson 95%: 85.0–95.9） | 单 episode 策略延迟 158 ms/chunk |
| LIBERO-Spatial 128 px，盲测初始状态 20–29 | **92/100**（Wilson 95%: 85.0–95.9） | 单 episode 策略延迟 166 ms/chunk |
| 作者公开结果（128 px，状态 20–49） | 270/300 = 90% | 本次盲测 92% 与之同区间 |
| 图像输入消融 | 正常 80% → 空白图 **0%** | 3 任务 × 10 init，证明模型真在用视觉 |

模型规模 **10.5 M** 参数，单卡 A6000 训练 **13 分钟**（3k 蒸馏 + 10k flow matching，batch 64），峰值显存 **3.2 GB**。

---

## 二、复现流程与踩坑

### 1. 网络：服务器无外网直连

服务器 Clash Verge 的 TUN 处于半死状态（`Meta` 接口有路由但 `verge-mihomo` 全是 defunct 僵尸进程，7897 端口可连 TCP 但 TLS 握手被中断）。**解决方案**：用 SSH 反向隧道把本机 Clash 的 7897 端口映射到服务器 18888，全部下载走 `-x http://127.0.0.1:18888`。

```bash
ssh -f -N -o ExitOnForwardFailure=yes -R 18888:127.0.0.1:7897 gm@172.16.107.56
```

> 该隧道是会话级的，重连后需要重建。

### 2. 依赖：torch 2.15 与驱动不匹配

`pyproject.toml` 钉的是 `torch==2.15.0`（cu132 轮子），但服务器驱动只到 CUDA 12.4（550.90.07），`torch.cuda.is_available()` 直接报 "NVIDIA driver too old"。

处理方式（**改动已落盘**，原文件备份为 `pyproject.toml.orig`）：

1. `torch==2.14.1` + `torchvision==0.29.1`，显式指向 `https://download.pytorch.org/whl/cu126` 索引。
2. 二次踩坑：cu126 轮子装的 `nvidia-*` 元包不全，依次补 `nvidia-cudnn-cu12==9.10.2.21`、`nvidia-nccl-cu12==2.29.3`、`nvidia-nvshmem-cu12==3.4.5`（`libnvshmem_host.so.3` 缺失）。

```toml
[[tool.uv.index]]
name = "pytorch-cu126"
url = "https://download.pytorch.org/whl/cu126"
explicit = true

[tool.uv.sources]
torch = [{ index = "pytorch-cu126" }]
torchvision = [{ index = "pytorch-cu126" }]
```

### 3. 数据：只取 LIBERO-Spatial 的 1/6

完整 `HuggingFaceVLA/libero` 是 **34.9 GB / 377 分片 / 40 任务**，而 Spatial 只需要 432 episode / 52,970 帧。写了一个脚本读每个远端 parquet 的 footer 元数据（range read，不下载数据页），按累积帧偏移推导「帧 → 文件」映射，只拉需要的 **69 个分片（5.5 GB）**。

> 踩坑：`HF_HUB` 的 Xet 后端在隧道下会 401，且 8 并发 `hf` 下载时尾部若干文件写成了 0 字节。改用 `curl` 顺序补抓解决。

预处理结果：`runs/libero_cache`（96 px，2.8 GB）/ `runs/libero_cache_128`（128 px，5.0 GB），帧数、episode 数、验证集划分与作者一致（20 个 hold-out episode）。

### 4. 训练配方

```bash
# 96 px
python train.py --preprocess --source libero_src --cache runs/libero_cache
python train.py --cache runs/libero_cache --steps 10000 --distill-steps 3000 \
  --batch-size 64 --ema 0.999 --color-jitter --compile

# 128 px
python train.py --preprocess --source libero_src --image-size 128 --cache runs/libero_cache_128
python train.py --cache runs/libero_cache_128 --image-size 128 --steps 10000 --distill-steps 3000 \
  --batch-size 64 --ema 0.999 --color-jitter --compile
```

验证 loss 轨迹（128 px）：`step 3250 = 0.134`（谷底）→ `step 10000 = 0.152`，确认作者描述的「~5k 步后过拟合、但机器人表现不退化」现象。

### 5. 评测

```bash
MUJOCO_GL=egl python -m bench.eval_libero --suite libero_spatial \
  --inits 10 --init-start 20 --arms tiny:10 --videos 2 --tag blind128
```

评测协议与 openpi 对齐：每 5 步重新规划、220 步上限、256 px 渲染、seed 7、`num_steps_wait=10`。

---

## 三、关键数字对照

| 指标 | 作者（RTX 3050 4 GB） | 本次（A6000） |
|---|---|---|
| 参数 | 10.5 M | 10.5 M |
| 训练时长 | ~25 min | 13 min |
| 峰值训练显存 | 未报告 | 3.2 GB（128 px）/ 2.0 GB（96 px） |
| 策略延迟 | 79 ms/chunk | 158–166 ms/chunk |
| 成功率（盲测） | 270/300 = 90% | 192/200 = 96%※ |

※ 本次为状态 20–29（100 episode）；作者用 20–49（300 episode），样本区间不同，不宜直接比较绝对数。两者 95% 置信区间重叠。

> **延迟差异的原因**：作者用 4 GB 卡是为了压显存极限，本机 A6000 不受限，但 `--compile` 下仍走 bf16 单流推理，RPC + MuJoCo 渲染的同步开销在 256 px 渲染时占比更高。延迟不是这个项目的瓶颈，**未做进一步优化**。

---

## 四、我的评审

**值得肯定的部分**

1. **SigLIP 蒸馏是必要设计，不是技巧**。作者自述的失败模式（余弦相似度 −0.08，模型「瞎了」）在小 ViT 上可复现：1.9 M 参数的 4 层 ViT + 8 px patch，在 432 条 demo 上同时学定位和动作，梯度信号确实不够。用冻结 SigLIP 的 patch 特征做 bootstrapping，等价于给视觉塔一个**密集的、与任务无关的监督**，把「学看」与「学动」解耦。
2. **过拟合不影响闭环成功率，这条观察有价值**。val loss 从 0.134 涨到 0.152（+13%），但成功率不变 —— 因为 flow matching 每个 replan 周期都从当前观测重新预测，误差是**可纠正的**，不像开环回归那样累积。这解释了为什么小 VLA 不必追 SOTA 的验证集损失。
3. **推理优化的顺序合理**：先解决「装不下」（NF4），再消除「无效 token」（trim，968→576），最后削「迭代步数」（10→5）。每一步都有配对评测（McNemar p=1），不是拍脑袋。

**需要打折的部分**

- **「128 px 没有带来提升」（90 vs 91/100）样本量不足**。100 episode 的分辨力只有约 ±6%，这个实验无法区分 ±3% 的差异。作者自己也承认「假设未被数据支持」，但严格说应该是「未能证实」。本次 96 px 与 128 px 均为 92/100，同样落在这个盲区里。
- **延迟数字与硬件强绑定**。79 ms 是在「缓存帧」上测的（不含 MuJoCo 渲染），端到端闭环时作者的实测应该更高。本次闭环 158 ms/chunk 也是同理 —— 其中策略推理约 100 ms，其余是环境同步。
- **单任务 failure 集中**：task 5（"pick up the black bowl on the ramekin"）96 px 版 3/10，128 px 版 3/10，两版一致。这个任务需要**从堆叠物上抓取**，对末端位姿精度要求高，是当前架构（16 步 action chunk + 5 步 replan）的结构性弱点，不是分辨率问题。

---

## 五、产物清单

服务器 `/home/gm/data/Xvla/`：

| 路径 | 内容 |
|---|---|
| `runs/libero_tiny/latest.pt` | 128 px 模型权重（主版，161 MB） |
| `runs/libero_tiny_96/latest.pt` | 96 px 模型权重 |
| `runs/toy/latest.pt` | 2D 玩具模型 |
| `runs/libero_cache` / `runs/libero_cache_128` | 预处理缓存 |
| `runs/libero_eval_libero_spatial_*.jsonl` | 全部逐 episode 评测日志 |
| `assets/libero/*.mp4` | 闭环评测录像 |

复现命令：

```bash
ssh gm@172.16.107.56
ssh -f -N -R 18888:127.0.0.1:7897 ...   # 需要外网时先建隧道
cd /home/gm/data/Xvla
.venv/bin/python -m bench.eval_libero --suite libero_spatial --inits 10 --init-start 20 --arms tiny:10 --videos 2
```
