#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""事件计时基元：GPU event、event_isolated 口径、每轮前 flush L2。

口径（与题面一致）：
  - 每轮：flush L2 → 单次调用 → GPU event 包围
  - 前 warmup 轮丢弃
  - median 与 min 都记录（min 更接近真实可达；median 含调度抖动）
  - **不用 wall clock**：所有时间都来自 torch.cuda.Event.elapsed_time

为什么要 event_isolated 而不是 back_to_back：
  本段是 µs 级小算子，back_to_back 会把 launch 排队重叠算进单个调用的耗时，
  且各实现的排队行为不同（偏差无全局修正因子）。题面也点名了这个口径。

L2 flush 的做法：写一块 32MB 的 buffer（设备 L2 = 8MB，4× 覆盖）。
**不用 torch.empty 免费拿**：必须真的写，否则 flush 不生效。
"""
import torch

L2_FLUSH_BYTES = 32 * 1024 * 1024


class EventTimer:
    """一个调用点的 GPU event 计时器（单事件对，隔离口径）。"""

    def __init__(self, flush_bytes=L2_FLUSH_BYTES, device="cuda"):
        self.dev = torch.device(device)
        self._flush = None
        if flush_bytes:
            # 元素数按 int8 算，等价于 flush_bytes 个字节
            self._flush = torch.empty(int(flush_bytes), dtype=torch.int8,
                                      device=self.dev)
        self._start = torch.cuda.Event(enable_timing=True)
        self._end = torch.cuda.Event(enable_timing=True)

    def _do_flush(self):
        if self._flush is not None:
            self._flush.zero_()          # 真写，不是空 kernel

    def time_once(self, fn):
        """返回单次调用的毫秒数。

        flush 与调用之间**不 synchronize**：flush 必须在同一队列里先完成，
        但这靠队列顺序保证（同一 stream 上顺序执行）。synchronize 放在
        event 对之后，保证 elapsed_time 可读。
        """
        self._do_flush()
        self._start.record()
        fn()
        self._end.record()
        torch.cuda.synchronize()
        return self._start.elapsed_time(self._end)

    def measure(self, fn, warmup=10, iters=50):
        """返回 {median_ms, min_ms, mean_ms, p90_ms, samples, iters, warmup}。"""
        for _ in range(warmup):
            self._do_flush()
            fn()
        torch.cuda.synchronize()
        samples = [self.time_once(fn) for _ in range(iters)]
        s = sorted(samples)
        n = len(s)
        med = s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])
        return {
            "median_ms": med,
            "min_ms": s[0],
            "mean_ms": sum(s) / n,
            "p90_ms": s[min(n - 1, int(0.9 * n))],
            "samples_ms": samples,
            "iters": iters,
            "warmup": warmup,
            "l2_flush_bytes": L2_FLUSH_BYTES if self._flush is not None else 0,
        }


def time_launch_floor(warmup=10, iters=50):
    """量「单次 kernel launch 的固定代价」——本报告的基准尺。

    两次独立测：
      A. 空 launch：一个只写 1 个元素的极小 torch kernel（fill_）
      B. 两次连续空 launch（成对）⇒ 斜率 = 单次 launch 的增量代价
    用 fill_ 而不是自定义 kernel：它不引入 JIT/编译，且是同一个 stream。
    """
    dev = torch.device("cuda")
    tiny = torch.zeros(1, device=dev, dtype=torch.float32)
    buf = torch.zeros(1, device=dev, dtype=torch.float32)

    t = EventTimer()
    a = t.measure(lambda: tiny.fill_(0.0), warmup=warmup, iters=iters)
    b = t.measure(lambda: (tiny.fill_(0.0), buf.fill_(0.0)), warmup=warmup, iters=iters)
    # 空 kernel 本身的搬运量 < 8 字节，形状上等于 launch 代价
    a["n_launch"] = 1
    b["n_launch"] = 2
    return a, b