#!/usr/bin/env python3
"""离线测试用的假控制器（带反应延迟），从 homing_offline.py 里原样拿出来给别的测试复用。
模型按 2026-11-25 真机逐拍记录建：执行目标的增量、延迟 latency 秒才动、到位时可能差一点停住、
停稳后的增量分两段走。直接实例化 LatencyController(pose)，每个仿真步调 step(dt)，set_target(t) 给目标。"""
import random
import threading
import time


def wrap180(d):
    return (d + 180.0) % 360.0 - 180.0


wrap = wrap180


# ------------------------------------------------------------------ 假控制器
class LatencyController:
    """控制器执行目标的增量；目标每次变化后要 latency 秒臂才开始响应。臂朝「延迟后的目标」走
    （速度 = K×偏差，封顶 VMAX）。跟着目标走到头时，可能停在离目标 BAND 以内（差 0–1.5mm，概率 p_stop）。
    停下之后再来增量：
      - 刚停不到 0.3s 就来——只执行这个增量（旧差额被「忘掉」；2026-11-25 10:05 记录）
      - 已经停稳（≥0.3s）才来——分两段：先回到上一个目标、停 0.6s、再走到新目标（11:36 记录）
      - 停稳后的小增量（≤ SMALL）且上一次是停在目标上的：完整执行"""
    K, VMAX, VMAX_DEG = 9.0, 80.0, 45.0        # 真机记录：领先 8mm 时约 65mm/s、2.3mm 时约 21mm/s
    BAND, SMALL, SLOW = 1.5, 3.0, 25.0

    def __init__(self, pose, latency=0.25, p_stop=0.5, seed=0, pause=0.6, k=9.0):
        self.lock = threading.RLock()
        self.pose = list(pose)
        self.latency, self.p_stop, self.rng = latency, p_stop, random.Random(seed)
        self.k = k                           # 跟踪系数 (mm/s)/mm：取小一点臂就跟不上推进，到位时会差一点停住
        self.pause = pause                     # 分两段走时，中间停多久（真机 11:36 那次约 0.8s）
        now = time.monotonic()
        self.hist = [(now, list(pose))]             # (时刻, 当时目标的快照)
        self.latched = [True] * 6        # 停着（在目标上，或差 BAND 以内），等下一个增量
        self.latch_t = [now] * 6
        self.small = [False] * 6         # 当前这个增量按「小步长完整执行」处理
        self.will_latch = [False] * 6
        self.in_band = [True] * 6
        self.abs2 = [False] * 6          # 分两段走：先回上一个目标、停一下、再去新目标
        self.stage = [2] * 6
        self.pause_until = [0.0] * 6
        self.old_ref = [pose[i] for i in range(6)]      # 分两段走时先回到的「上一个目标」
        self.frozen = False                     # 注入故障：臂不动
        self.hold = False                       # teach_stop / estop 之后保持不动
        self.last_ref = None
        self.offset = [0.0] * 6          # 停住时没走完的差额：之后被「忘掉」，臂只执行新的增量
        self.ref_t = [now] * 6                 # 延迟后的目标上次是什么时候变的

    def set_target(self, target):
        with self.lock:
            self.hist.append((time.monotonic(), list(target)))

    def _delta(self, i, a, b):
        return (a - b) if i < 3 else wrap180(a - b)

    def step(self, dt):
        with self.lock:
            if self.frozen or self.hold:
                return
            now = time.monotonic()
            ref = self.hist[0][1]
            for t, v in self.hist:
                if t <= now - self.latency:
                    ref = v
                else:
                    break
            while len(self.hist) > 2 and self.hist[1][0] <= now - self.latency - 0.5:
                self.hist.pop(0)
            if self.last_ref is None:
                self.last_ref = list(ref)
            for i in range(6):
                e = self._delta(i, ref[i], self.pose[i] + self.offset[i]) if i < 3 else wrap180(ref[i] - self.pose[i] - self.offset[i])
                d_ref = self._delta(i, ref[i], self.last_ref[i])
                if abs(d_ref) > 1e-9:                     # 新增量到了
                    self.ref_t[i] = now
                    if self.latched[i] and not self.small[i]:
                        if now - self.latch_t[i] >= 0.3:
                            self.abs2[i], self.stage[i], self.old_ref[i] = True, 1, self.last_ref[i]
                            self.offset[i] = 0.0
                        elif abs(e) <= self.SMALL:
                            self.small[i] = True
                    self.latched[i] = False
                vmax = (self.VMAX if i < 3 else self.VMAX_DEG) * (0.4 if self.small[i] else 1.0)
                speed = self.k * abs(e)
                v = 0.0 if self.latched[i] else max(-vmax, min(vmax, speed if e >= 0 else -speed))
                if self.abs2[i] and not self.latched[i]:
                    e1 = self._delta(i, self.old_ref[i], self.pose[i])
                    if self.stage[i] == 1:
                        if abs(e1) < 0.03:
                            self.stage[i], self.pause_until[i] = 2, now + self.pause
                            v = 0.0
                        else:
                            v = max(-vmax, min(vmax, self.k * e1))
                    elif now < self.pause_until[i]:
                        v = 0.0
                self.pose[i] = (self.pose[i] + v * dt) if i < 3 else wrap(self.pose[i] + v * dt)
                if self.small[i]:
                    if abs(e) < 0.03:
                        self.small[i], self.latched[i], self.latch_t[i] = False, True, now
                        self.offset[i] = self._delta(i, ref[i], self.pose[i])
                    continue
                inside = abs(e) <= self.BAND
                if inside and not self.in_band[i]:        # 刚进带：这一次到不到位，现在抽签
                    self.will_latch[i] = self.rng.random() < self.p_stop
                self.in_band[i] = inside
                # 只有目标已经静止一会儿（臂是真的「到位了」）才可能停住；目标还在移动时臂连续跟着走
                if inside and self.will_latch[i] and abs(v) < self.SLOW and now - self.ref_t[i] >= 0.3:
                    self.latched[i], self.latch_t[i] = True, now
                    self.abs2[i] = False
                if self.abs2[i]:
                    e_now = self._delta(i, ref[i], self.pose[i])
                    if abs(e_now) < 0.03 and self.stage[i] == 2 and now >= self.pause_until[i]:
                        self.latched[i], self.latch_t[i], self.abs2[i] = True, now, False
                        self.offset[i] = e_now
                if not self.abs2[i] and abs(e) < 0.03:
                    self.latched[i], self.latch_t[i] = True, now
                if self.latched[i] and not self.small[i]:
                    self.offset[i] = self._delta(i, ref[i], self.pose[i])
            self.last_ref = list(ref)
