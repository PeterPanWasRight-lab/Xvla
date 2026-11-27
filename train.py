"""Disk-bounded preprocessing, SigLIP distillation and MicroVLA training.

默认/基准数据集是 LIBERO-Spatial；其它 LeRobot v3 数据集（真机、自带 video 列）按
``meta/info.json`` 自描述读取相机/维度/任务，同一个 train.py 不需要改代码就能训。
"""
import argparse
from collections import deque
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
import hashlib
import io
import json
import math
import mmap
import os
from pathlib import Path
import resource
import shutil
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
from torch import Tensor, nn
import torch.nn.functional as F


def make_logger(args, settings, model_config, logdir):
    """Keep scalar logging identical across backends; persist W&B identity beside checkpoints."""
    if args.logger == "tensorboard":
        from torch.utils.tensorboard import SummaryWriter
        return SummaryWriter(str(logdir), flush_secs=10)
    if args.logger == "none":
        return SimpleNamespace(add_scalar=lambda tag, value, step: None, close=lambda: None)
    import wandb
    runs = Path(args.runs)
    runs.mkdir(parents=True, exist_ok=True)
    path = runs / "wandb_run_id"
    run_id = path.read_text().strip() if args.resume and path.exists() else None
    run = wandb.init(project=args.wandb_project, name=args.wandb_run_name,
                     config={**settings, "model_config": asdict(model_config)}, dir=str(runs),
                     id=run_id, resume="allow" if args.resume else None)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(run.id)
    tmp.replace(path)
    return SimpleNamespace(add_scalar=lambda tag, value, step: run.log({tag: value}, step=step),
                           close=run.finish)


@dataclass
class Config:
    image_size: int = 64
    num_cameras: int = 1
    vocab_size: int = 32
    horizon: int = 10
    action_dim: int = 3
    state_dim: int = 3
    width: int = 256
    depth: int = 6
    heads: int = 4
    head_dim: int = 64
    mlp: int = 1024
    expert_width: int = 128
    expert_mlp: int = 512
    vit_width: int = 192
    vit_depth: int = 4
    vit_heads: int = 3


class RMSNorm(nn.Module):
    def __init__(self, width: int, adaptive: bool = False):
        super().__init__()
        self.modulation = nn.Linear(width, 3 * width) if adaptive else None
        if adaptive:
            nn.init.zeros_(self.modulation.weight)
            nn.init.zeros_(self.modulation.bias)
        else:
            self.scale = nn.Parameter(torch.zeros(width))

    def forward(self, x: Tensor, cond: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
        y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
        if self.modulation is None:
            return (y * (1 + self.scale)).to(x.dtype), None
        scale, shift, gate = self.modulation(cond)[:, None].chunk(3, -1)
        return (y * (1 + scale) + shift).to(x.dtype), gate


class GeGLU(nn.Module):
    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.up = nn.Linear(width, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        gate, value = self.up(x).chunk(2, -1)
        return self.down(F.gelu(gate, approximate="tanh") * value)


class Vision(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.patch = nn.Conv2d(3, c.vit_width, 8, stride=8)
        self.position = nn.Parameter(torch.randn(1, (c.image_size // 8) ** 2, c.vit_width) * 0.02)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(c.vit_width, c.vit_heads, 4 * c.vit_width,
                                       dropout=0, activation="gelu", batch_first=True,
                                       norm_first=True) for _ in range(c.vit_depth)
        ])
        self.norm = nn.LayerNorm(c.vit_width)
        self.project = nn.Linear(c.vit_width, c.width)

    def forward(self, images: Tensor) -> Tensor:
        x = images.float().div(127.5).sub(1).contiguous(memory_format=torch.channels_last)
        x = self.patch(x).flatten(2).transpose(1, 2) + self.position
        for block in self.blocks:
            x = block(x)
        return self.project(self.norm(x))


def attention_mask(prefix_valid: Tensor, horizon: int) -> Tensor:
    """True means allowed; action tokens form one bidirectional suffix block."""
    b, p = prefix_valid.shape
    valid = F.pad(prefix_valid, (0, horizon), value=True)
    group = torch.arange(p + horizon, device=valid.device) >= p
    allowed = group[:, None] >= group[None, :]
    return (allowed[None] & valid[:, None, :])[:, None]  # mask keys only: an all-False query row gives NaN


def rope(x: Tensor, positions: Tensor) -> Tensor:
    freq = 10000 ** (-torch.arange(0, x.shape[-1], 2, device=x.device).float() / x.shape[-1])
    angle = positions[:, None, :, None].float() * freq
    left, right = x.float().chunk(2, -1)
    return torch.cat((left * angle.cos() - right * angle.sin(),
                      right * angle.cos() + left * angle.sin()), -1).to(x.dtype)


class Expert(nn.Module):
    def __init__(self, width: int, hidden: int, c: Config, adaptive: bool):
        super().__init__()
        self.heads, self.head_dim = c.heads, c.head_dim
        self.attn_norm = RMSNorm(width, adaptive)
        self.ffn_norm = RMSNorm(width, adaptive)
        self.qkv = nn.Linear(width, (c.heads + 2) * c.head_dim, bias=False)
        self.out = nn.Linear(c.heads * c.head_dim, width, bias=False)
        self.ffn = GeGLU(width, hidden)

    def prepare(self, x: Tensor, pos: Tensor, cond: Tensor | None) -> tuple:
        normed, gate = self.attn_norm(x, cond)
        q, k, v = self.qkv(normed).split([self.heads * self.head_dim, self.head_dim, self.head_dim], -1)
        q = q.unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)
        k, v = k[:, None], v[:, None]
        return rope(q, pos), rope(k, pos), v, gate

    def finish(self, x: Tensor, attended: Tensor, gate: Tensor | None, cond: Tensor | None) -> Tensor:
        update = self.out(attended.transpose(1, 2).flatten(2))
        x = x + (update if gate is None else gate * update)
        normed, gate = self.ffn_norm(x, cond)
        update = self.ffn(normed)
        return x + (update if gate is None else gate * update)


class JointBlock(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.prefix = Expert(c.width, c.mlp, c, False)
        self.action = Expert(c.expert_width, c.expert_mlp, c, True)

    def forward(self, p: Tensor | None, a: Tensor | None, mask: Tensor,
                ppos: Tensor, apos: Tensor, cond: Tensor | None, cache: tuple | None = None) -> tuple:
        parts = []
        if p is not None:
            parts.append(self.prefix.prepare(p, ppos, None))
        if a is not None:
            parts.append(self.action.prepare(a, apos, cond))
        q, k, v = (torch.cat([part[i] for part in parts], dim=2) for i in range(3))
        if cache is not None:
            k, v = torch.cat((cache[0], k), 2), torch.cat((cache[1], v), 2)
        attended = F.scaled_dot_product_attention(q, k.expand(-1, q.shape[1], -1, -1),
                                                  v.expand(-1, q.shape[1], -1, -1), attn_mask=mask)
        offset = 0
        if p is not None:
            offset = p.shape[1]
            p = self.prefix.finish(p, attended[:, :, :offset], parts[0][3], None)
        if a is not None:
            a = self.action.finish(a, attended[:, :, offset:], parts[-1][3], cond)
        return p, a, (k, v)


class MicroVLA(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.vision = Vision(config)
        self.camera_embedding = nn.Parameter(torch.randn(config.num_cameras, 1, config.width) * 0.02) if config.num_cameras > 1 else None
        self.tokens = nn.Embedding(config.vocab_size + 256 * config.state_dim, config.width)
        nn.init.normal_(self.tokens.weight, std=0.02)
        self.layers = nn.ModuleList([JointBlock(config) for _ in range(config.depth)])
        w = config.expert_width
        self.time_mlp = nn.Sequential(nn.Linear(w, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU())
        self.action_in = nn.Linear(config.action_dim, w)
        self.final_norm = RMSNorm(w, True)
        self.action_out = nn.Linear(w, config.action_dim)

    def embed_prefix(self, images: Tensor, state: Tensor, instr: Tensor) -> tuple[Tensor, Tensor]:
        c = self.config
        bins = ((state.clamp(-1, 1) + 1) * 128).long().clamp(max=255)
        ids = bins + c.vocab_size + 256 * torch.arange(c.state_dim, device=state.device)
        words = torch.cat((instr, ids), 1)
        if images.dim() == 4:  # 老接口 (B, 3, H, W)
            visual = self.vision(images)
        else:
            visual = self.vision(images.flatten(0, 1)).unflatten(0, (images.shape[0], images.shape[1]))
            if self.camera_embedding is not None:
                visual = visual + self.camera_embedding
            visual = visual.flatten(1, 2)
        p = torch.cat((visual, self.tokens(words) * math.sqrt(c.width)), 1)
        valid = torch.cat((torch.ones_like(visual[:, :, 0], dtype=torch.bool), instr != 0,
                           torch.ones_like(ids, dtype=torch.bool)), 1)
        return p, valid

    def time_condition(self, t: Tensor) -> Tensor:
        fraction = torch.linspace(0, 1, self.config.expert_width // 2, device=t.device)
        angle = t[:, None] * (2 * math.pi / (0.004 * 1000 ** fraction))
        return self.time_mlp(torch.cat((angle.sin(), angle.cos()), -1))

    def forward(self, images: Tensor, state: Tensor, instr: Tensor, noisy: Tensor, t: Tensor) -> Tensor:
        p, valid = self.embed_prefix(images, state, instr)
        a, cond = self.action_in(noisy), self.time_condition(t)
        pos = F.pad(valid, (0, noisy.shape[1]), value=True).long().cumsum(1) - 1
        mask = attention_mask(valid, noisy.shape[1])
        for layer in self.layers:
            p, a, _ = layer(p, a, mask, pos[:, :p.shape[1]], pos[:, p.shape[1]:], cond)
        return self.action_out(self.final_norm(a, cond)[0])

    def prefix_cache(self, images: Tensor, state: Tensor, instr: Tensor) -> tuple:
        p, valid = self.embed_prefix(images, state, instr)
        pos, cache = valid.long().cumsum(1) - 1, []
        mask = attention_mask(valid, 0)
        for layer in self.layers:
            p, _, kv = layer(p, None, mask, pos, pos[:, :0], None)
            cache.append(kv)
        return cache, valid

    def cached_velocity(self, noisy: Tensor, t: Tensor, cache: list, valid: Tensor) -> Tensor:
        a, cond = self.action_in(noisy), self.time_condition(t)
        pos = valid.sum(1)[:, None] + torch.arange(noisy.shape[1], device=noisy.device)
        mask = F.pad(valid, (0, noisy.shape[1]), value=True)[:, None, None, :]
        for layer, kv in zip(self.layers, cache):
            _, a, _ = layer(None, a, mask, pos[:, :0], pos, cond, kv)
        return self.action_out(self.final_norm(a, cond)[0])

    @torch.no_grad()
    def sample(self, images: Tensor, state: Tensor, instr: Tensor, num_steps: int = 10,
               noise: Tensor | None = None, cached: bool = True) -> Tensor:
        x = torch.randn(state.shape[0], self.config.horizon, self.config.action_dim,
                        device=state.device) if noise is None else noise.clone()
        if cached:
            cache, valid = self.prefix_cache(images, state, instr)
        for step in range(num_steps):
            t = torch.full((x.shape[0],), 1 - step / num_steps, device=x.device)
            v = self.cached_velocity(x, t, cache, valid) if cached else self(images, state, instr, x, t)
            x = x - v / num_steps
        return x

    def loss(self, images: Tensor, state: Tensor, instr: Tensor, actions: Tensor,
             noise: Tensor | None = None, t: Tensor | None = None) -> Tensor:
        noise = torch.randn_like(actions) if noise is None else noise
        # Inverse CDF of Beta(1.5, 1) avoids a CPU distribution sampler.
        t = torch.rand(actions.shape[0], device=actions.device).pow(2 / 3) * 0.999 + 0.001 if t is None else t
        noisy = t[:, None, None] * noise + (1 - t[:, None, None]) * actions
        return F.mse_loss(self(images, state, instr, noisy, t).float(), noise - actions)


def parameter_counts(model: MicroVLA) -> dict[str, int]:
    counts = {"vision": sum(p.numel() for p in model.vision.parameters()),
              "backbone": sum(p.numel() for layer in model.layers for p in layer.prefix.parameters()),
              "action_expert": sum(p.numel() for layer in model.layers for p in layer.action.parameters())}
    counts["embeddings_and_heads"] = sum(p.numel() for p in model.parameters()) - sum(counts.values())
    return {**counts, "total": sum(counts.values())}


def autocast(device: torch.device) -> torch.autocast | nullcontext:
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()


REVISION = "86958911c0f959db2bbbdb107eb3e17c5f9c798e"
REPO = "HuggingFaceVLA/libero"
DATASET = Path.home() / f".cache/huggingface/hub/datasets--HuggingFaceVLA--libero/snapshots/{REVISION}"
CAMERAS = ("observation.images.image", "observation.images.image2")  # LIBERO-Spatial 的两路内嵌图像列


def words(text):
    return text.lower().split()


def tokenizer(texts):
    return {"vocab": ["<pad>", "<unk>", *sorted({w for t in texts for w in words(t)})],
            "length": max(map(lambda t: len(words(t)), texts))}


def tokenize(texts, tok, *, truncate=False):
    """Keep training length checks; inference may clip to the saved context length."""
    lookup = {w: i for i, w in enumerate(tok["vocab"])}
    # Reuse the checkpoint's reserved embedding; legacy vocabularies without <unk>
    # use padding (ID 0, masked by MicroVLA), without adding/resizing embeddings.
    unk = lookup.get("<unk>", 0)
    out = np.zeros((len(texts), tok["length"]), dtype=np.int64)
    for i, text in enumerate(texts):
        ids = [lookup.get(w, unk) for w in words(text)]
        if len(ids) > tok["length"]:
            if not truncate:
                raise ValueError("Instruction exceeds saved tokenizer length")
            ids = ids[:tok["length"]]
        out[i, :len(ids)] = ids
    return out


def spatial_tasks():
    from libero.libero import benchmark
    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    return [suite.get_task(i).language for i in range(suite.n_tasks)]


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def decode_image(value, size):
    # Dataset frames have already undergone LeRobot's 180 degree rotation. Do not flip again.
    if value["bytes"] is None:
        raise ValueError("Expected embedded image bytes")
    with Image.open(io.BytesIO(value["bytes"])) as im:
        return np.asarray(im.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)).transpose(2, 0, 1)


def array_specs(n, size, cameras=2, state_dim=8, action_dim=7):
    return {"images": (np.uint8, (n, cameras, 3, size, size)), "state": (np.float32, (n, state_dim)),
            "actions": (np.float32, (n, action_dim)), "episode": (np.int64, (n,)),
            "task": (np.int64, (n,)), "frame": (np.int64, (n,))}


def cache_dims(manifest):
    """缓存自己声明相机数/状态维/动作维；LIBERO 的老缓存（version 2）没有这些键，回落 2 / 8 / 7。"""
    identity = manifest.get("identity") or {}
    cameras = manifest.get("num_cameras") or len(identity.get("cameras") or []) or 2
    return (int(cameras),
            int(manifest.get("state_dim") or identity.get("state_dim") or 8),
            int(manifest.get("action_dim") or identity.get("action_dim") or 7))


def cache_specs(manifest):
    return array_specs(manifest["frames"], manifest["image_size"], *cache_dims(manifest))


def open_arrays(cache, manifest, mode="r"):
    return {k: np.memmap(Path(cache) / f"{k}.bin", mode=mode, dtype=dtype, shape=shape)
            for k, (dtype, shape) in cache_specs(manifest).items()}


def release_pages(array):
    # Random memmap access otherwise grows RSS toward the full 2.93 GB cache.
    if hasattr(array._mmap, "madvise"):
        array._mmap.madvise(mmap.MADV_DONTNEED)


def wrap180(x):
    """角度按圆周差折回 [−180, 180)。numpy / torch 都适用。"""
    return (x + 180.0) % 360.0 - 180.0


# 归一化方案的文字标记，写进缓存 manifest。方案一变，refresh_norm 会把旧缓存里的 norm 就地重算。
NORM_SCHEME = "train-episode q01/q99; wrap-around angles re-referenced; scale floored at 1e-3 of the widest dim"
NORM_FLOOR_FRAC = 1e-3   # scale 下限 = 最宽一维 scale 的多少倍；0 = 关闭
WRAP_BAND_DEG, WRAP_MIN_FRAC, WRAP_MIN_FRAMES = 45.0, 0.99, 3   # 判定「贴着 ±180° 翻转的角度维」


def fit_norm(x, floor_frac=NORM_FLOOR_FRAC):
    """按训练集帧算每一维的 center / scale，顺带处理两类「宽度不正常」的维度。

    1. 贴着 ±180° 来回翻转的角度（真机左臂 rx 初始位 ≈ −178°，一过翻转点就成了 +178°）：数值上跨了
       359°，物理上只差几度，q01–q99 半宽被撑到 179°，模型在这一维上就没有精度可言。把这种维换成
       「相对训练集圆均值的偏差角」，宽度回到真实的几度到几十度。判定要同时满足：全部取值在 ±180 以内、
       99% 以上的帧离 ±180° 点不到 45°、翻转点两侧各有至少 3 帧（没跨过翻转点的维宽度本来就正常，不用管）。
       圆均值记在 wrap_ref 里（不是这种维就记 0），normalize / unnormalize 按它换算。
    2. 几乎不动的维（右臂全程静止，位姿只在末位上跳）：q01–q99 半宽只有 0.006 mm，归一化后这点噪声
       被放大到和真实运动一样大。scale 低于最宽一维的 floor_frac 倍，就抬到这个下限。用相对值而不是
       固定的 1 mm，是因为每步增量类的数据集整维只有零点几毫米宽，固定下限会把它整个压扁。
    没落进这两类的维，center / scale 和以前逐位相同。
    """
    x = np.asarray(x)
    ref = np.zeros(x.shape[1])
    for k in range(x.shape[1]):
        col = x[:, k].astype(np.float64)
        near = np.abs(wrap180(col - 180.0)) <= WRAP_BAND_DEG
        if ((np.abs(col) <= 180.0).all() and near.mean() >= WRAP_MIN_FRAC
                and (col[near] > 0).sum() >= WRAP_MIN_FRAMES and (col[near] < 0).sum() >= WRAP_MIN_FRAMES):
            ang = np.radians(col[near])
            ref[k] = wrap180(np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())))
    y = x.copy()
    flagged = np.flatnonzero(ref)
    if len(flagged):
        y[:, flagged] = wrap180(x[:, flagged] - ref[flagged])
    low, high = np.quantile(y, [.01, .99], axis=0).astype(np.float32)
    scale = (high - low) / 2
    # 近乎常数的维度（真机夹爪十几帧里才动一次：24788 帧有 99.5% 都是 1）会让 q01/q99 重合，
    # scale→1e-6，归一化后直接爆到 1e6，训练立刻 inf。这种维度改用实际极差兜底（常数维给 1e-2）。
    # 连续维不走这条分支，LIBERO 老缓存的归一化数值保持逐位不变。
    degenerate = scale < 1e-3
    if np.any(degenerate):
        span = np.maximum((y.max(0) - y.min(0)) / 2, 1e-2)
        scale = np.where(degenerate, span, scale)
    if floor_frac > 0 and scale.max() > 0:
        scale = np.maximum(scale, np.float32(scale.max() * floor_frac))
    return {"center": ((high + low) / 2).tolist(), "scale": scale.astype(np.float32).tolist(),
            "wrap_ref": [float(v) for v in ref]}


def _rebase(x, stats, inverse=False):
    """把贴着 ±180° 的角度维换到以 wrap_ref 为零点（inverse=True 是换回去）。没有这种维就原样返回，
    所以旧权重（norm 里没有 wrap_ref）走的是和以前完全相同的路径。"""
    ref = stats.get("wrap_ref") or []
    if not any(ref) or x.shape[-1] != len(ref):
        return x
    ref_t = torch.tensor(ref, dtype=torch.float32, device=x.device)
    y = x.float() + ref_t if inverse else x.float() - ref_t
    return torch.where(ref_t != 0, wrap180(y).to(x.dtype), x)


def normalize(x, stats):
    x = _rebase(x, stats)
    return (x - x.new_tensor(stats["center"])) / x.new_tensor(stats["scale"])


def unnormalize(x, stats):
    return _rebase(x * x.new_tensor(stats["scale"]) + x.new_tensor(stats["center"]), stats, inverse=True)


def refresh_norm(cache, manifest, arrays):
    """已有缓存的 norm 是按旧方案算的：通用数据集（identity.version ≥ 3）就地重算并改写 manifest。
    缓存里的原始数据不动，只改 norm、方案标记和指纹。LIBERO 老缓存（version 2）保持原样。"""
    if manifest["identity"].get("version", 2) < 3 or manifest.get("normalization") == NORM_SCHEME:
        return manifest
    train = ~np.isin(arrays["episode"], manifest["val_episodes"])
    stats = {key: fit_norm(arrays[array][train]) for key, array in (("state", "state"), ("action", "actions"))}
    manifest.update(norm=stats, normalization=NORM_SCHEME)
    manifest["fingerprint"] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    atomic_json(Path(cache) / "manifest.json", manifest)
    print(json.dumps(dict(refreshed_norm={
        key: dict(wrap_dims=[int(k) for k, v in enumerate(s["wrap_ref"]) if v], scale=[round(v, 5) for v in s["scale"]])
        for key, s in stats.items()}), ensure_ascii=False), flush=True)
    return manifest


class StreamingSource:
    """Range-read scalar columns; keep at most one full parquet on disk."""
    def __init__(self, cache):
        from huggingface_hub import HfFileSystem
        self.fs = HfFileSystem()
        self.root = f"datasets/{REPO}@{REVISION}/"
        self.scratch = Path(cache) / ".stream-source"
        # Includes partial downloads left by a killed process. Never use the shared HF cache.
        if self.scratch.exists():
            shutil.rmtree(self.scratch)

    def glob(self, pattern):
        return sorted(p.removeprefix(self.root) for p in self.fs.glob(self.root + pattern))

    @contextmanager
    def open(self, file, download=False):
        if not download:
            # No fsspec read-ahead or Arrow pre-buffering of image columns.
            with self.fs.open(self.root + file, "rb", cache_type="none", block_size=64 * 1024) as f:
                yield f
            return
        from huggingface_hub import constants, hf_hub_download
        # Use HTTP streaming: Xet can add persistent chunk caches and large buffers.
        previous_xet = constants.HF_HUB_DISABLE_XET
        constants.HF_HUB_DISABLE_XET = True
        try:
            path = hf_hub_download(REPO, file, repo_type="dataset", revision=REVISION,
                                   local_dir=self.scratch)
            with Path(path).open("rb") as f:
                yield f
        finally:
            constants.HF_HUB_DISABLE_XET = previous_xet
            if self.scratch.exists():
                shutil.rmtree(self.scratch)


def read_video_segment(path, start, count, size, hw):
    """用 ffmpeg 精确切出 [start, start+count/fps) 的帧，返回 (count, 3, size, size) uint8。

    `-ss` 放在 `-i` 前面走 accurate seek（ffmpeg 4.x 默认会解码关键帧再丢帧），所以拿到的是
    从 start 开始的连续 count 帧；帧数不够直接报错，不静默截断。
    """
    import subprocess
    h, w = hw
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{max(0.0, float(start)):.6f}",
           "-i", str(path), "-frames:v", str(int(count)), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    need = int(count) * h * w * 3
    # communicate() 并发排空 stdout/stderr：先读满 stdout 再读 stderr 的老写法，
    # 一旦 ffmpeg 输出超过 need 或退出迟缓就 pipe 死锁（实测 122 帧小文件也能卡 5 分钟）。
    buf, err_raw = proc.communicate(timeout=300)
    err = (err_raw or b"").decode("utf-8", "replace").strip()
    if len(buf) != need:
        raise ValueError(f"视频帧数不足：{path} @ {start:.3f}s 期望 {count} 帧 {h}x{w}，"
                         f"实际 {len(buf) // max(1, h * w * 3)} 帧 {err[:300]}")
    frames = np.frombuffer(buf, np.uint8).reshape(int(count), h, w, 3)
    out = np.empty((int(count), 3, size, size), np.uint8)
    for i, frame in enumerate(frames):
        out[i] = np.asarray(Image.fromarray(frame).resize((size, size), Image.Resampling.BILINEAR)).transpose(2, 0, 1)
    return out


def decode_episode_videos(episode, source, image_size, video_shape, video_cameras):
    """按 meta/episodes 的 chunk/file/from_timestamp 取整段 episode 的每路相机帧。"""
    out = {}
    for key in video_cameras:
        chunk = int(episode.get(f"videos/{key}/chunk_index") or 0)
        index = int(episode.get(f"videos/{key}/file_index") or 0)
        rel = f"videos/{key}/chunk-{chunk:03d}/file-{index:03d}.mp4"
        out[key] = read_video_segment(Path(source) / rel, episode.get(f"videos/{key}/from_timestamp") or 0.0,
                                      episode["length"], image_size, video_shape[key])
    return out


def preprocess(source=DATASET, cache="runs/libero_cache", image_size=96, task_texts=None, seed=0, stream=False):
    """Build/resume the disk cache. Commit progress per source parquet; interrupted files replay safely.

    LIBERO-Spatial 走原来的路径（2 路内嵌 image 列、8 维状态、7 维动作、任务文本来自 benchmark）。
    其它 LeRobot v3 数据集按 ``meta/info.json`` 自描述：相机列可以只声明 ``video``，状态/动作维度、
    任务文本、episode 表都从数据集读，所以同一个 train.py 也能吃真机数据。
    """
    import pyarrow.parquet as pq
    source, cache = Path(source), Path(cache)
    remote = StreamingSource(cache) if stream else None

    def paths(pattern):
        return remote.glob(pattern) if remote else sorted(p.relative_to(source).as_posix() for p in source.glob(pattern))

    def batches(file, columns=None, download=False):
        handle = remote.open(file, download) if remote else (source / file).open("rb")
        with handle as f, pq.ParquetFile(f, pre_buffer=False) as parquet:
            yield from parquet.iter_batches(batch_size=32, columns=columns, use_threads=False)

    def metadata(file, columns=None):
        handle = remote.open(file) if remote else (source / file).open("rb")
        with handle as f:
            return pq.read_table(f, columns=columns, use_threads=False, pre_buffer=False).to_pylist()

    # ---- 数据集自描述：相机、维度、任务 ----
    if remote is not None:
        with remote.open("meta/info.json") as f:
            info = json.loads(f.read().decode("utf-8"))
    else:
        info = json.loads((source / "meta/info.json").read_text())
    features = info.get("features") or {}
    cameras = [(k, (v or {}).get("dtype")) for k, v in features.items() if k.startswith("observation.images.")]
    if not cameras:
        raise ValueError("数据集里没有 observation.images.* 相机列")
    image_cameras = [k for k, kind in cameras if kind == "image"]
    video_cameras = [k for k, kind in cameras if kind == "video"]
    if image_cameras and video_cameras:
        raise ValueError("暂不支持同一数据集里混用 image 与 video 相机")
    if video_cameras and remote is not None:
        raise ValueError("--stream 只支持内嵌 image 列；video 数据集请先完整下载到本地")
    camera_keys = [k for k, _ in cameras]
    libero = all(k in CAMERAS for k in image_cameras) and set(image_cameras) == set(CAMERAS)
    state_dim = int(features["observation.state"]["shape"][0])
    action_dim = int(features["action"]["shape"][0])
    def _hw(key: str) -> tuple[int, int]:
        dims = [int(x) for x in features[key]["shape"]]
        # 两种声明都见过：libero/自采 = [h,w,c]；hs_robot_dqcfql 官方合并 = [c,h,w]
        return (dims[0], dims[1]) if (len(dims) == 3 and dims[-1] == 3) else (dims[-2], dims[-1])
    video_shape = {k: _hw(k) for k in video_cameras}

    videos = {}
    for file in (paths("videos/**/*.mp4") if video_cameras else []):
        videos[file] = ({"bytes": remote.fs.size(remote.root + file)} if remote else
                        {"bytes": (source / file).stat().st_size,
                         "mtime_ns": (source / file).stat().st_mtime_ns})

    tasks = {}
    for r in metadata("meta/tasks.parquet"):
        text = r.get("task", r.get("__index_level_0__"))
        tasks[int(r["task_index"])] = text
    if task_texts is not None:
        texts = list(task_texts)
    elif libero:
        texts = spatial_tasks()
    else:
        # 真机数据集的任务是数据集自带的（往往只有一句），按 task_index 排序保证可复现
        texts = [t for _, t in sorted(tasks.items())]
    selected = {i: texts.index(t) for i, t in tasks.items() if t in texts}
    if not selected:
        raise ValueError(f"数据集里没有可训练任务（数据集任务：{sorted(set(tasks.values()))[:3]}）")
    if libero and set(tasks[i] for i in selected) != set(texts):
        raise ValueError("Dataset is missing Spatial task languages")

    episode_columns = ["episode_index", "tasks", "length"]
    if video_cameras:
        # video 数据集要靠这几列定位 mp4 里的时间区间
        episode_columns = None
    episodes = []
    for file in paths("meta/episodes/**/*.parquet"):
        for r in metadata(file, episode_columns):
            if len(r["tasks"]) != 1 or r["tasks"][0] not in texts:
                continue
            row = {"episode_index": r["episode_index"], "tasks": r["tasks"], "length": r["length"]}
            for key in video_cameras:
                for field in ("chunk_index", "file_index", "from_timestamp", "to_timestamp"):
                    column = f"videos/{key}/{field}"
                    if column in r:
                        row[column] = r[column]
            episodes.append(row)
    episodes.sort(key=lambda r: r["episode_index"])
    if not episodes or len({r["episode_index"] for r in episodes}) != len(episodes):
        raise ValueError("Missing or duplicate episodes")
    offset, by_id = 0, {}
    for r in episodes:
        r["offset"] = offset
        by_id[r["episode_index"]] = r
        offset += r["length"]
    if image_size < 8 or image_size % 8:
        raise ValueError("image_size must be a positive multiple of 8")
    def validate_counts(counts, stage, expected=None):
        expected = {i: ep["length"] for i, ep in by_id.items()} if expected is None else expected
        bad = []
        for i, length in expected.items():
            count = counts.get(i, 0)
            if count != length:
                status = "missing" if count == 0 else "short" if count < length else "excess"
                bad.append(f"{i}: {count}/{length} ({status})")
        if bad:
            raise ValueError(f"Episode frame count mismatch {stage} (episode: found/expected): " + "; ".join(bad))

    # Episode metadata has unreliable data/file_index values. Discover source files
    # using scalar column projection only; unrelated suites need no image reads.
    files, counts = {}, {}
    for file in paths("data/**/*.parquet"):
        found = {}
        for batch in batches(file, ["episode_index", "task_index"]):
            for r in batch.to_pylist():
                i = r["episode_index"]
                if i not in by_id:
                    continue
                if tasks.get(r["task_index"]) != by_id[i]["tasks"][0]:
                    raise ValueError(f"Task mismatch for episode {i} in {file}")
                found[i] = found.get(i, 0) + 1
                counts[i] = counts.get(i, 0) + 1
        if found:
            files[file] = found
    validate_counts(counts, "before decoding")
    # LIBERO 老缓存保持 version 2 的 identity 内容不变，已建好的 2.7 GB 缓存不必重建；
    # 通用数据集用 version 3，把相机/维度也写进 identity，配置一变就不会误用旧缓存。
    identity = dict(version=2 if libero else 3, source=remote.root if remote else str(source.resolve()),
                    image_size=image_size, frames=offset, tasks=texts, episodes=episodes, seed=seed,
                    files={p: {"bytes": remote.fs.size(remote.root + p)} if remote else
                           {"bytes": (source / p).stat().st_size, "mtime_ns": (source / p).stat().st_mtime_ns} for p in files})
    if not libero:
        identity.update(cameras=camera_keys, state_dim=state_dim, action_dim=action_dim, videos=videos)
    specs = array_specs(offset, image_size, len(camera_keys), state_dim, action_dim)
    num_cameras = len(camera_keys)
    needed = sum(np.dtype(d).itemsize * math.prod(s) for d, s in specs.values())
    path = cache / "manifest.json"
    manifest = None
    if path.exists():
        manifest = json.loads(path.read_text())
        if manifest["identity"] != identity:
            raise ValueError("Cache configuration/source changed; choose another --cache")
        for name, (dtype, shape) in specs.items():
            if (cache / f"{name}.bin").stat().st_size != np.dtype(dtype).itemsize * math.prod(shape):
                raise ValueError(f"Incomplete cache allocation: {name}")
        if manifest.get("complete"):
            return refresh_norm(cache, manifest, open_arrays(cache, manifest))
    # Account for physical blocks already allocated by an interrupted build, not
    # sparse file lengths. A resume must not require room for a second cache.
    allocated = sum((cache / f"{k}.bin").stat().st_blocks * 512 for k in specs) if manifest else 0
    required = max(0, needed - allocated) + 2**30
    parent = cache
    while not parent.exists():
        parent = parent.parent
    free = shutil.disk_usage(parent).free
    if free < required:
        raise ValueError(f"Insufficient free disk for cache: need {required:,} bytes "
                         f"(cache {needed:,}, already allocated {allocated:,}, plus 1 GiB); have {free:,}")
    cache.mkdir(parents=True, exist_ok=True)
    if manifest is None:
        for name, (dtype, shape) in specs.items():
            with (cache / f"{name}.bin").open("wb") as f:
                f.truncate(np.dtype(dtype).itemsize * math.prod(shape))
        manifest = dict(identity=identity, frames=offset, image_size=image_size, completed_files=[], complete=False,
                        num_cameras=num_cameras, state_dim=state_dim, action_dim=action_dim,
                        tasks=texts, cameras=camera_keys)
        atomic_json(path, manifest)
    arrays = open_arrays(cache, manifest, "r+")
    seen, decoded = np.zeros(offset, dtype=bool), {}

    def put(r, frames=None):
        """把一帧写进缓存数组，返回 episode_index（计数由调用方做）。"""
        ep = by_id[r["episode_index"]]
        frame = r["frame_index"]
        if not 0 <= frame < ep["length"] or r["task_index"] not in selected or tasks[r["task_index"]] != ep["tasks"][0]:
            raise ValueError(f"Invalid frame/task for episode {r['episode_index']} in {file}")
        index = ep["offset"] + frame
        if seen[index]:
            raise ValueError(f"Duplicate frame {frame} for episode {r['episode_index']} in {file}")
        if image_cameras:
            images = np.stack([decode_image(r[c], image_size) for c in image_cameras])
        else:
            images = np.stack([frames[c][frame] for c in video_cameras])
        arrays["images"][index], arrays["state"][index], arrays["actions"][index] = images, r["observation.state"], r["action"]
        arrays["episode"][index], arrays["task"][index], arrays["frame"][index] = r["episode_index"], selected[r["task_index"]], frame
        seen[index] = True
        decoded[r["episode_index"]] = decoded.get(r["episode_index"], 0) + 1
        return r["episode_index"]

    for file in files:
        completed = file in manifest["completed_files"]
        counts_touched = {}
        if completed:
            # Reconstruct seen frames for committed files without decoding them again.
            for batch in batches(file, ["episode_index", "frame_index"]):
                for r in batch.to_pylist():
                    ep = by_id.get(r["episode_index"])
                    if ep is None:
                        continue
                    index = ep["offset"] + r["frame_index"]
                    if seen[index]:
                        raise ValueError(f"Duplicate frame {r['frame_index']} for episode {r['episode_index']} in {file}")
                    seen[index] = True
                    decoded[r["episode_index"]] = decoded.get(r["episode_index"], 0) + 1
                    counts_touched[r["episode_index"]] = counts_touched.get(r["episode_index"], 0) + 1
            validate_counts(counts_touched, f"after decoding {file}", files[file])
            continue
        columns = ["episode_index", "frame_index", "task_index", "observation.state", "action", *image_cameras]
        if image_cameras:
            # 逐批解码：图像列很占内存，不能整文件缓存
            for batch in batches(file, columns, download=True):
                for r in batch.to_pylist():
                    episode_index = put(r)
                    counts_touched[episode_index] = counts_touched.get(episode_index, 0) + 1
                # Bound resident image pages even when a source file is large.
                arrays["images"].flush()
                release_pages(arrays["images"])
        else:
            # 先把标量列读进来按 episode 分组，再一段段解 mp4（一集一释放，峰值只有一集）
            rows = []
            for batch in batches(file, columns, download=True):
                rows.extend(batch.to_pylist())
            grouped = {}
            for r in rows:
                if r["episode_index"] in by_id:
                    grouped.setdefault(r["episode_index"], []).append(r)
            del rows
            for episode_index, items in grouped.items():
                frames = decode_episode_videos(by_id[episode_index], source, image_size, video_shape, video_cameras)
                for r in items:
                    put(r, frames)
                    counts_touched[episode_index] = counts_touched.get(episode_index, 0) + 1
                del frames
                arrays["images"].flush()
                release_pages(arrays["images"])
        validate_counts(counts_touched, f"after decoding {file}", files[file])
        for a in arrays.values():
            a.flush()
            release_pages(a)
        manifest["completed_files"].append(file)
        atomic_json(path, manifest)
        print(json.dumps(dict(cached_file=file, completed=len(manifest["completed_files"]), total=len(files))), flush=True)
    validate_counts(decoded, "after decoding")
    # Deterministic, task-stratified episode split; no action chunk ever crosses an episode.
    rng, val_episodes = np.random.default_rng(seed), []
    for text in texts:
        ids = [r["episode_index"] for r in episodes if r["tasks"] == [text]]
        if not ids:
            continue
        if len(ids) < 2:
            raise ValueError("Need >=2 episodes per task for held-out validation")
        val_episodes.extend(rng.permutation(ids)[:max(1, round(.05 * len(ids)))].tolist())
    train = ~np.isin(arrays["episode"], val_episodes)
    stats = {key: fit_norm(arrays[array][train], 0.0 if libero else NORM_FLOOR_FRAC)
             for key, array in (("state", "state"), ("action", "actions"))}
    if not all(np.isfinite(arrays[k]).all() for k in ("state", "actions")):
        raise ValueError("Nonfinite state/action data")
    manifest.update(complete=True, val_episodes=val_episodes, norm=stats, tokenizer=tokenizer(texts),
                    num_cameras=num_cameras, state_dim=state_dim, action_dim=action_dim,
                    cache_bytes=needed, normalization=NORM_SCHEME,
                    orientation="LeRobot canonical; no additional flip")
    manifest["fingerprint"] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    atomic_json(path, manifest)
    return manifest


class Batches:
    """Vectorized NumPy gathers, pinned transfers, no worker copies or decoded-image queue."""
    def __init__(self, cache, horizon, seed=0):
        self.meta = json.loads((Path(cache) / "manifest.json").read_text())
        if not self.meta["complete"]:
            raise ValueError("Run --preprocess first")
        self.arrays = open_arrays(cache, self.meta)
        self.meta = refresh_norm(cache, self.meta, self.arrays)
        self.horizon, self.rng = horizon, np.random.default_rng(seed)
        val = np.isin(self.arrays["episode"], self.meta["val_episodes"])
        self.indices = {"train": np.flatnonzero(~val), "val": np.flatnonzero(val)}
        self.ends = np.empty(self.meta["frames"], dtype=np.int64)
        for ep in self.meta["identity"]["episodes"]:
            self.ends[ep["offset"]:ep["offset"] + ep["length"]] = ep["offset"] + ep["length"] - 1
        self.instructions = tokenize(self.meta["identity"]["tasks"], self.meta["tokenizer"])

    def batch(self, size, device, split="train", rng=None):
        rng = self.rng if rng is None else rng
        idx = rng.choice(self.indices[split], size)
        future = np.minimum(idx[:, None] + np.arange(self.horizon), self.ends[idx, None])
        a = self.arrays
        values = [a["images"][idx], a["state"][idx], self.instructions[a["task"][idx]], a["actions"][future]]
        release_pages(a["images"])
        tensors = []
        for value in values:
            t = torch.from_numpy(np.ascontiguousarray(value))
            if device.type == "cuda":
                t = t.pin_memory()
            tensors.append(t.to(device, non_blocking=True))
        images, state, instr, actions = tensors
        return images, normalize(state, self.meta["norm"]["state"]), instr, normalize(actions, self.meta["norm"]["action"])


def augment(images, pad=4):
    b, cameras, channels, h, w = images.shape
    x = F.pad(images.flatten(0, 1).float(), (pad,) * 4, mode="replicate")
    shifts = torch.randint(2 * pad + 1, (b * cameras, 2), device=images.device)
    y = shifts[:, 0, None, None] + torch.arange(h, device=x.device)[None, :, None]
    z = shifts[:, 1, None, None] + torch.arange(w, device=x.device)[None, None, :]
    return x.permute(0, 2, 3, 1)[torch.arange(len(x), device=x.device)[:, None, None], y, z].permute(0, 3, 1, 2).to(torch.uint8).reshape_as(images)


def color_jitter(images, strength=.1):
    # Share small brightness/contrast changes across a sample's cameras.
    x = images.float()
    shape = (len(x), 1, 1, 1, 1)
    brightness, contrast = [torch.empty(shape, device=x.device).uniform_(1 - strength, 1 + strength)
                            for _ in range(2)]
    mean = x.mean(dim=(-3, -2, -1), keepdim=True)
    return ((x - mean) * contrast + mean).mul_(brightness).round_().clamp_(0, 255).to(images.dtype)


@torch.no_grad()
def update_ema(ema, model, decay):
    for name, param in model.named_parameters():
        if param.requires_grad:
            ema[name].lerp_(param.detach(), 1 - decay)


def resolve_vision_source(runs: Path, spec: str, image_size: int) -> Path:
    """把 --init-vision 的取值解析成一个真实文件。"""
    if spec != "auto":
        path = Path(spec)
        if not path.exists():
            raise FileNotFoundError(f"--init-vision 指向的文件不存在：{path}")
        return path
    best = None
    for cand in runs.parent.glob("*/vision_distilled.pt"):
        sidecar = cand.with_suffix(".json")
        if sidecar.exists():
            size = int(json.loads(sidecar.read_text()).get("image_size") or -1)
        else:
            size = int(torch.load(cand, map_location="cpu", weights_only=True)
                       .get("config", {}).get("image_size") or -1)
        if size == image_size and (best is None or cand.stat().st_mtime > best.stat().st_mtime):
            best = cand
    if best is None:
        raise FileNotFoundError(
            f"{runs.parent} 下找不到 image_size={image_size} 的 vision_distilled.pt；"
            "先跑一次带蒸馏的训练（会顺带导出这个文件）")
    return best


def save_checkpoint(path, model, opt, phase, step, meta, settings, rng, head=None, ema=None, muon=None):
    state = dict(config=asdict(model.config), model=model.state_dict(), opt=opt.state_dict(), phase=phase,
                 step=step, norm=meta["norm"], tokenizer=meta["tokenizer"], cache_fingerprint=meta["fingerprint"],
                 settings=settings, numpy_rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state() if next(model.parameters()).is_cuda else None,
                 head=head.state_dict() if head is not None else None)
    if ema is not None:
        state["ema"] = ema
    if muon is not None:
        state["muon"] = muon.state_dict()
    tmp = Path(path).with_suffix(".tmp")
    with tmp.open("wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def restore_checkpoint(ckpt, model, opt, rng, head=None, ema=None, muon=None):
    model.load_state_dict(ckpt["model"])
    opt.load_state_dict(ckpt["opt"])
    if muon is not None:
        muon.load_state_dict(ckpt["muon"])
    rng.bit_generator.state = ckpt["numpy_rng"]
    torch.set_rng_state(ckpt["torch_rng"])
    if ckpt["cuda_rng"] is not None:
        torch.cuda.set_rng_state(ckpt["cuda_rng"])
    if head is not None:
        head.load_state_dict(ckpt["head"])
    if ema is not None:
        for name, value in ckpt["ema"].items():
            ema[name].copy_(value)
    return ckpt["step"] + 1


class IdentityProcessor:
    def __call__(self, x):
        return x

    def reset(self):
        pass


class TinyPolicy(nn.Module):
    """LeRobot rollout adapter: canonical RGB/state in, raw relative 7-D commands out."""
    def __init__(self, ckpt, device="cuda", ablation=None):
        super().__init__()
        if ablation not in (None, "blind", "no-wrist", "wrong-text", "no-state"):
            raise ValueError(f"Unknown tiny input ablation: {ablation}")
        self.ablation = ablation
        if ablation == "wrong-text":
            texts = spatial_tasks()  # Benchmark order, independent of --tasks selection.
            self.wrong_text = dict(zip(texts, texts[1:] + texts[:1]))
        self.model = MicroVLA(Config(**ckpt["config"])).to(device).eval()
        if self.model.config.num_cameras != len(CAMERAS):
            raise ValueError(f"该 checkpoint 是 {self.model.config.num_cameras} 路相机，"
                             "LIBERO rollout 适配器只支持 2 路；真机数据请走自己的部署脚本")
        self.model.load_state_dict({**ckpt["model"], **(ckpt.get("ema") or {})})
        self.norm, self.tok = ckpt["norm"], ckpt["tokenizer"]
        self.config = SimpleNamespace(chunk_size=self.model.config.horizon, max_action_dim=7,
                                      n_action_steps=self.model.config.horizon,
                                      use_visual_memory=False, use_proprioceptive_memory=False)
        self.reset()

    def reset(self):
        self.queue = deque()

    def instruction_tokenization(self, text):
        """Describe the policy's instruction, counting OOVs before truncation."""
        if self.ablation == "wrong-text":
            text = self.wrong_text[text]
        tokens = words(text)
        return dict(oov_fraction=sum(w not in self.tok["vocab"] for w in tokens) / max(1, len(tokens)),
                    truncated=len(tokens) > self.tok["length"])

    def prepare(self, batch):
        device = next(self.parameters()).device
        images = []
        for key in CAMERAS:
            value = batch[key]
            x = torch.as_tensor(value.copy() if isinstance(value, np.ndarray) else value)
            if x.shape[-1] == 3:
                x = x.permute(0, 3, 1, 2)
            if x.dtype != torch.uint8:  # LeRobot canonical preparation scales RGB into [0,1].
                x = x.float().mul(255).round().clamp(0, 255).to(torch.uint8)
            # PIL bilinear, identical to cache preprocessing (two small images per chunk).
            images.append(torch.stack([torch.from_numpy(np.array(Image.fromarray(im.permute(1, 2, 0).cpu().numpy()).resize(
                (self.model.config.image_size,) * 2, Image.Resampling.BILINEAR))).permute(2, 0, 1) for im in x]))
        value = batch["observation.state"]
        state = torch.as_tensor(value.copy() if isinstance(value, np.ndarray) else value, device=device, dtype=torch.float32)
        texts = [self.wrong_text[t] for t in batch["task"]] if self.ablation == "wrong-text" else batch["task"]
        instr = torch.from_numpy(tokenize(texts, self.tok, truncate=True)).to(device)
        images, state = torch.stack(images, 1).to(device), normalize(state, self.norm["state"])
        if self.ablation == "blind":
            images.zero_()
        elif self.ablation == "no-wrist":
            images[:, 1].zero_()  # CAMERAS[1] is observation.images.image2.
        elif self.ablation == "no-state":
            state.zero_()  # Saved training normalization center, not raw zero state.
        return images, state, instr

    @torch.no_grad()
    def predict_action_chunk(self, batch, *, noise, num_steps):
        # episode() prepares these before starting its synchronized model-only latency timer.
        obs = batch["tiny_inputs"] if "tiny_inputs" in batch else self.prepare(batch)
        actions = self.model.sample(*obs, num_steps=num_steps, noise=noise)
        return actions

    def postprocess(self, actions):
        return unnormalize(actions.float(), self.norm["action"]).clamp(-1, 1)

    @torch.no_grad()
    def select_action(self, batch):
        if not self.queue:
            batch = {**batch, "tiny_inputs": self.prepare(batch)}
            actions = self.postprocess(self.predict_action_chunk(batch))
            self.queue.extend(actions[:, :self.config.n_action_steps].transpose(0, 1))
        return self.queue.popleft()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preprocess", action="store_true", help="only build/resume the disk cache")
    parser.add_argument("--stream", action="store_true", help="preprocess pinned HF dataset one parquet at a time")
    parser.add_argument("--source", type=Path, default=DATASET, help="local source (without --stream)")
    parser.add_argument("--cache", type=Path, help="default: runs/libero_cache; streaming: runs/libero_cache_<image-size>")
    parser.add_argument("--runs", type=Path, default=Path("runs/libero_tiny"))
    parser.add_argument("--image-size", type=int, default=96)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--distill-steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--distill-batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--optimizer", choices=("adamw", "muon"), default="adamw")
    parser.add_argument("--ema", type=float, help="EMA decay in [0, 1); disabled by default")
    parser.add_argument("--save-every", type=int, default=0, help="numbered action-training snapshots; 0 disables")
    parser.add_argument("--color-jitter", action="store_true", help="small per-sample brightness/contrast augmentation")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--init-vision", metavar="PATH",
                        help="复用已蒸馏的视觉塔：vision_distilled.pt / 任一含 vision.* 的 ckpt，"
                             "或 auto（在 --runs 的兄弟目录里找同 image_size 的那份）。"
                             "配 --distill-steps 0 就等于跳过蒸馏。默认不启用。")
    parser.add_argument("--logger", choices=("tensorboard", "wandb", "none"), default="tensorboard")
    parser.add_argument("--wandb-project", default="microvla")
    parser.add_argument("--wandb-run-name")
    args = parser.parse_args()
    if args.stream and not args.preprocess:
        parser.error("--stream requires --preprocess")
    if args.cache is None:
        args.cache = Path(f"runs/libero_cache_{args.image_size}" if args.stream else "runs/libero_cache")
    if min(args.batch_size, args.distill_batch_size, args.horizon, args.lr) <= 0 or min(args.steps, args.distill_steps) < 0:
        parser.error("batch sizes, horizon and lr must be positive; steps must be nonnegative")
    if args.ema is not None and not 0 <= args.ema < 1:
        parser.error("--ema must be in [0, 1)")
    if args.save_every < 0:
        parser.error("--save-every must be nonnegative")
    if args.preprocess:
        meta = preprocess(args.source, args.cache, args.image_size, seed=args.seed, stream=args.stream)
        print(json.dumps({k: meta[k] for k in ("frames", "cache_bytes", "image_size", "val_episodes")}))
        return
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        # 不带显卡参数的 torch.cuda 调用（显存统计、empty_cache、随机数状态的存取）都作用在“当前设备”上，
        # 而当前设备默认是 0 号卡，传 --device cuda:N 并不会改它。
        torch.cuda.set_device(device)
    data = Batches(args.cache, args.horizon, args.seed)
    num_cameras, state_dim, action_dim = cache_dims(data.meta)
    c = Config(image_size=data.meta["image_size"], num_cameras=num_cameras, vocab_size=len(data.meta["tokenizer"]["vocab"]),
               horizon=args.horizon, state_dim=state_dim, action_dim=action_dim)
    print(json.dumps(dict(cache=dict(frames=data.meta["frames"], image_size=data.meta["image_size"],
                                     cameras=num_cameras, state_dim=state_dim, action_dim=action_dim,
                                     tasks=list(data.meta["identity"]["tasks"]))), ensure_ascii=False), flush=True)
    settings = {k: getattr(args, k) for k in ("steps", "distill_steps", "batch_size", "distill_batch_size", "lr", "seed", "ema", "color_jitter", "optimizer")}
    path = args.runs / "latest.pt"
    ckpt = torch.load(path, map_location="cpu", weights_only=True) if args.resume and path.exists() else None
    if args.resume and ckpt is None:
        raise FileNotFoundError(f"No checkpoint to resume: {path}")
    if path.exists() and not args.resume:
        raise ValueError("Checkpoint exists; use --resume or another --runs")
    if ckpt and (ckpt["config"] != asdict(c) or {"ema": None, "color_jitter": False, "optimizer": "adamw", **ckpt["settings"]} != settings or ckpt["cache_fingerprint"] != data.meta["fingerprint"]):
        raise ValueError("Resume configuration/cache differs from checkpoint")
    args.runs.mkdir(parents=True, exist_ok=True)
    model = MicroVLA(c).to(device)
    if args.init_vision:
        src = resolve_vision_source(args.runs, args.init_vision, c.image_size)
        blob = torch.load(src, map_location="cpu", weights_only=True)
        vision = blob.get("vision") or {k: v for k, v in blob.get("model", {}).items()
                                        if k.startswith("vision.")}
        want = {k: tuple(v.shape) for k, v in model.state_dict().items() if k.startswith("vision.")}
        if not vision:
            raise ValueError(f"{src} 里没有 vision.* 权重")
        missing = [k for k in want if k not in vision]
        shape_bad = [k for k, v in vision.items() if k in want and tuple(v.shape) != want[k]]
        if missing or shape_bad:
            raise ValueError(f"{src} 与当前视觉塔不兼容（image_size={c.image_size}）："
                             f"缺 {missing[:3]} / 形状不符 {shape_bad[:3]}")
        model.load_state_dict(vision, strict=False)
        print(json.dumps(dict(init_vision=str(src), tensors=len(vision),
                              image_size=c.image_size, distill_steps=args.distill_steps)), flush=True)
    # Only block-internal matrices: attention, MLPs and adaptive norm modulation.
    # Embeddings and boundary projections (including vision.project) stay AdamW.
    muon_params = [p for name, p in model.named_parameters() if args.optimizer == "muon"
                   and p.requires_grad and p.ndim == 2 and name.startswith(("layers.", "vision.blocks."))]
    muon_ids = {id(p) for p in muon_params}
    adamw_params = [p for p in model.parameters() if id(p) not in muon_ids]
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()} if args.ema is not None else None
    print(json.dumps(dict(parameters=parameter_counts(model), cache_bytes=data.meta["cache_bytes"],
                          optimizer_parameters=dict(adamw=sum(p.numel() for p in adamw_params),
                                                    muon=sum(p.numel() for p in muon_params)),
                          estimated_hours=(args.steps / 1.2 + args.distill_steps / 1.0) / 3600,
                          estimate="unmeasured 3050 heuristic; measured ETA follows after 50 steps")), flush=True)
    writer = make_logger(args, settings, c, args.runs / "tb")
    try:
        for phase, total in (("distill", args.distill_steps), ("train", args.steps)):
            if not total or (ckpt and ckpt["phase"] == "train" and phase == "distill"):
                continue
            teacher = head = None
            if phase == "distill":
                from transformers import SiglipVisionModel
                teacher = SiglipVisionModel.from_pretrained("google/siglip-base-patch16-224", local_files_only=True,
                    torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32).to(device).eval().requires_grad_(False)
                head = nn.Linear(c.width, teacher.config.hidden_size).to(device)
                params = [*model.vision.parameters(), *head.parameters()]
            else:
                params = list(model.parameters())
            opt = torch.optim.AdamW(adamw_params if phase == "train" else params,
                                    lr=args.lr if phase == "train" else 1e-3, weight_decay=.01)
            muon = torch.optim.Muon(muon_params, lr=args.lr, momentum=.95, nesterov=True, ns_steps=5,
                                    weight_decay=.01, adjust_lr_fn="match_rms_adamw") if phase == "train" and args.optimizer == "muon" else None
            optimizers = (opt,) if muon is None else (opt, muon)
            first = 1
            if ckpt and ckpt["phase"] == phase:
                first = restore_checkpoint(ckpt, model, opt, data.rng, head, ema, muon)
                ckpt = None
            if phase == "train" and args.compile:
                from torch._inductor import config as inductor_config
                inductor_config.compile_threads = 1
                model.forward = torch.compile(model.forward)
            start = time.perf_counter()
            for step in range(first, total + 1):
                model.train()
                size = args.batch_size if phase == "train" else args.distill_batch_size
                images, state, instr, actions = data.batch(size, device)
                images = augment(images)
                if args.color_jitter:
                    images = color_jitter(images)
                if phase == "distill":
                    # One random camera per frame; all cameras share the ViT.
                    images = images[torch.arange(size, device=device), torch.randint(c.num_cameras, (size,), device=device)]
                    with torch.no_grad(), autocast(device):
                        x = F.interpolate(images.float().div(127.5).sub(1), size=c.image_size * 2, mode="bilinear", align_corners=False)
                        target = teacher(pixel_values=x.to(next(teacher.parameters()).dtype), interpolate_pos_encoding=True).last_hidden_state.float()
                        target = F.layer_norm(target, target.shape[-1:])
                for optimizer in optimizers:
                    optimizer.zero_grad(set_to_none=True)
                with autocast(device):
                    if phase == "train":
                        loss = model.loss(images, state, instr, actions)
                    else:
                        pred = head(model.vision(images)).float()
                        loss = (1 - F.cosine_similarity(pred, target, dim=-1)).mean() + F.mse_loss(pred, target)
                loss.backward()
                nn.utils.clip_grad_norm_(params, 1.)
                lr = (args.lr if phase == "train" else 1e-3) * min(step / 100, 1) * (.1 + .9 * .5 * (1 + math.cos(math.pi * step / total)))
                for optimizer in optimizers:
                    for group in optimizer.param_groups:
                        group["lr"] = lr
                    optimizer.step()
                if ema is not None:
                    update_ema(ema, model, args.ema)
                if step % 50 == 0 or step == total:
                    value = loss.item()
                    writer.add_scalar(f"{phase}/loss", value, step)
                    rate = (step - first + 1) / (time.perf_counter() - start)
                    print(json.dumps(dict(phase=phase, step=step, loss=value, steps_per_s=rate, eta_minutes=(total-step)/rate/60,
                        peak_ram_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                        peak_vram_mb=torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None)), flush=True)
                snapshot = phase == "train" and args.save_every > 0 and step % args.save_every == 0
                if step % 250 == 0 or step == total or snapshot:
                    if phase == "train" and (step % 250 == 0 or step == total):
                        model.eval()
                        with torch.no_grad(), autocast(device), torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                            torch.manual_seed(12345)
                            rng = np.random.default_rng(12345)
                            val = sum(model.loss(*data.batch(args.batch_size, device, "val", rng)).item() for _ in range(4)) / 4
                        writer.add_scalar("val/loss", val, step)
                        print(json.dumps(dict(step=step, val_loss=val)), flush=True)
                    if snapshot:
                        save_checkpoint(args.runs / f"step_{step}.pt", model, opt, phase, step, data.meta, settings, data.rng, head, ema, muon)
                    save_checkpoint(path, model, opt, phase, step, data.meta, settings, data.rng, head, ema, muon)
            if phase == "distill" and total:
                export = args.runs / "vision_distilled.pt"
                torch.save(dict(vision={k: v for k, v in model.state_dict().items()
                                        if k.startswith("vision.")},
                                config=asdict(model.config), image_size=c.image_size,
                                cache_fingerprint=data.meta["fingerprint"], steps=total), export)
                export.with_suffix(".json").write_text(json.dumps(
                    dict(image_size=int(c.image_size), steps=int(total), width=int(c.width),
                         horizon=int(c.horizon), cache_fingerprint=data.meta["fingerprint"],
                         created=time.strftime("%Y-%m-%d %H:%M:%S")), ensure_ascii=False))
                print(json.dumps(dict(vision_distilled=str(export), steps=total)), flush=True)
            del teacher, head, opt, muon, optimizers, params
            if device.type == "cuda":
                torch.cuda.empty_cache()
    finally:
        writer.close()


if __name__ == "__main__":
    main()
