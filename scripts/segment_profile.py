#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把一个实现的 GPU 时间**按 kernel 拆段**，并量出段与段之间空了多少。

## 为什么要有它

三臂实测（2026-12-01，moe-layer-l1）暴露了一件事：我们的优化方法停在「段内」。
卡里的瓶颈分析是「gate 占 29%，把它融掉能拿 1.3-1.6x」，这是对的，但天花板就到这。
赢的那一臂（裸 CC）拿的是 2.3x，来源是**换段**：组 GEMM 从 20 TF 到 100 TF、
6 次发射收成一张 graph、align 整段删掉。

roofline 回答「哪一段占比最大」，回答不了「这一段该不该存在」。
中间缺的那个数，就是这张表：**每段多久 + 段间空了多久 + 固定开销占比**。

有了它，判断顺序就变成：

    固定开销占比 > 25%  ⇒ 先 fusion / 合并发射 / graph，不要先调 tile
    单段占比 > 30%      ⇒ 再看这段是算力受限还是派发受限
    都不显著            ⇒ 才轮到微调

## 怎么做到「不改实现」

不要求实现暴露 stage 钩子——那会改变被测量的代码。这里直接用 torch profiler
拿 GPU timeline，按 kernel 名聚合：

    busy  = Σ kernel 时长
    span  = 最后一个 kernel 结束 − 第一个 kernel 开始
    gap   = span − busy            ← 发射/派发/同步留下的空档

## 用法

    python3 -I scripts/segment_profile.py --task moe-layer-l1 \
        --impl /workspace/toolkit-opbench/tasks/moe-layer-l1/baselines/lightop_moe.py:moe_layer_lightop

    python3 -I scripts/segment_profile.py --task moe-layer-l1 --impl impl.py:moe_layer \
        --uuid pub-4096 --iters 20 --json

输入按 `tasks/<task>/definition.json` + `workload.jsonl` 构造，和评测器同源；
条目必须是 *(file.py:entry)*，入口接收 definition 里按顺序排的输入张量。
"""
import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

TASKS = Path("/workspace/toolkit-opbench/tasks")


def _load_mod(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _workload(task, uuid=None):
    """workload.jsonl 里的一行 = 一档形状。默认取第一档。"""
    path = TASKS / task / "workload.jsonl"
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    if not rows:
        raise SystemExit("workload.jsonl 是空的：%s" % path)
    if uuid is None:
        return rows[0]
    for r in rows:
        if r.get("uuid") == uuid:
            return r
    raise SystemExit("workload 里没有 uuid=%r（可选 %s）"
                     % (uuid, [r.get("uuid") for r in rows]))


def build_inputs(task, uuid=None, device="cuda"):
    """按定义构造输入。和 harness.launch.enforce_accuracy 同一套规则——
    两处口径必须一致，否则「profiler 里跑得动、评测里跑不动」会互相打脸。"""
    import torch

    defn = json.loads((TASKS / task / "definition.json").read_text(encoding="utf-8"))
    wl = _workload(task, uuid)
    shape_of = {}
    for axis, spec in (defn.get("axes") or {}).items():
        if spec.get("type") == "const":
            shape_of[axis] = int(spec["value"])
        elif axis in (wl.get("axes") or {}):
            shape_of[axis] = int(wl["axes"][axis])
        else:
            raise SystemExit("轴 %s 是变量但 workload 没给值" % axis)

    torch.manual_seed(0)
    args = []
    for _nm, spec in (defn.get("inputs") or {}).items():
        dims = [shape_of[a] for a in spec["shape"]]
        dt = getattr(torch, str(spec["dtype"]))
        t = torch.randn(*dims, device=device)
        if dt in (torch.bfloat16, torch.float16):
            t = t * 0.1
        args.append(t.to(dt))
    return args, wl


def collect(iters=10, warmup=5, fn=None, args=None):
    """跑一轮 profiler，返回 (busy_us, span_us, rows)。

    rows: [(kernel 名, 次数, 总时长 us, 均值 us)]，按时长降序。
    """
    import torch

    for _ in range(warmup):
        fn(*args)
    torch.cuda.synchronize()

    with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            fn(*args)
        torch.cuda.synchronize()

    cuda_type = torch.autograd.DeviceType.CUDA
    spans = []
    for ev in prof.events():
        if ev.device_type != cuda_type:
            continue
        rng = getattr(ev, "time_range", None)
        if rng is None:
            continue
        spans.append((float(rng.start), float(rng.end), ev.name))

    if not spans:
        return 0.0, 0.0, []

    busy = sum(e - s for s, e, _ in spans)
    span = max(e for _, e, _ in spans) - min(s for s, _, _ in spans)

    agg = {}
    for s, e, name in spans:
        k = name
        d = e - s
        cur = agg.setdefault(k, [0, 0.0])
        cur[0] += 1
        cur[1] += d
    # 统一摊到「每次迭代」：busy/span 已经除过 iters，这里不除会让占比 >100%
    rows = sorted(((k, max(int(round(n / iters)), 1), tot / iters,
                    tot / max(n, 1))
                   for k, (n, tot) in agg.items()), key=lambda r: -r[2])
    return busy / iters, span / iters, rows


def verdict(busy_us, span_us, rows):
    """把数字翻译成「下一步先动哪里」。阈值是经验值，写死在这里是为了可复现，
    不是为了精确——它只用来排序，不用来宣称收益。"""
    out = []
    if span_us <= 0:
        return out
    gap = max(span_us - busy_us, 0.0)
    gap_pct = gap / span_us * 100
    out.append("固定开销（段间空档）%.1f us，占 %.1f%%" % (gap, gap_pct))
    if gap_pct >= 25:
        out.append("⇒ 先做 fusion / 合并发射 / CUDA graph，不要先调 tile")
    elif gap_pct >= 10:
        out.append("⇒ 段间空档偏大，收发射有空间，但不是第一优先")
    else:
        out.append("⇒ 发射已经很密，收益要靠段内或换段")

    if rows:
        name, n, tot, avg = rows[0]
        pct = tot / max(busy_us, 1e-9) * 100
        out.append("最大段 %s：%.1f us（占 busy %.0f%%，%d 次，均值 %.2f us）"
                   % (name[:48], tot, pct, n, avg))
        if name.startswith("Memcpy DtoD") and pct > 40:
            out.append("⚠ 最大段是 DtoD 拷贝：实现在跑 CUDA graph replay，"
                       "profiler 下 graph 内部不可拆 —— 这一档的分段不可信，"
                       "先量它的 eager / 未捕获变体")
        if avg < 5 and n >= 8:
            out.append("⇒ 该段单次极短但次数多，多半是派发受限：先融合，别优化算法")
    tiny = [r for r in rows if r[3] < 5 and r[1] >= 8]
    if tiny:
        out.append("另有 %d 个「单次 <5us 且发射 ≥8 次」的段，同一类问题："
                   "张量太小，时间花在派发上" % len(tiny))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="按 kernel 拆段 + 量段间空档（只读）")
    ap.add_argument("--task", required=True)
    ap.add_argument("--impl", required=True, help="file.py:entry")
    ap.add_argument("--uuid", default=None, help="workload 里的一档；默认第一档")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--flops", type=float, default=None,
                    help="一次调用的总 FLOPs；给了就算实际达成 TF")
    ap.add_argument("--ceiling", default=None,
                    help="同形状 dense 上限，格式 MxNxK（如 4096x1024x1024）")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    if ":" not in a.impl:
        raise SystemExit("--impl 必须是 file.py:entry")
    rel, entry = a.impl.rsplit(":", 1)
    path = rel if os.path.isabs(rel) else os.path.abspath(rel)
    if not os.path.isfile(path):
        raise SystemExit("找不到实现文件：%s" % path)

    mod = _load_mod(path, "_seg_impl")
    fn = getattr(mod, entry.strip(), None)
    if not callable(fn):
        raise SystemExit("入口 %r 不可调用" % entry)

    args, wl = build_inputs(a.task, a.uuid)
    busy, span, rows = collect(a.iters, a.warmup, fn, args)
    lines = verdict(busy, span, rows)

    # 分母必须写清楚：型号峰值 ≠ 这道题的形状能达到的上限。
    # 2026-12-02 实测：MoE 层用 306.9 TF 峰值算只有 23%，用同形状 dense（73.3 TF）算
    # 已经 97% —— 同一份实现，两个分母差 4 倍。所以这里把上限当场测出来。
    util = None
    if a.flops and busy > 0:
        tf = a.flops / (busy * 1e-6) / 1e12
        util = {"achieved_tf": round(tf, 1)}
        if a.ceiling:
            try:
                M, N, K = [int(x) for x in str(a.ceiling).lower().split("x")]
                import torch
                x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
                y = torch.randn(K, N, device="cuda", dtype=torch.bfloat16)
                for _ in range(5):
                    x @ y
                torch.cuda.synchronize()
                ev = [(torch.cuda.Event(True), torch.cuda.Event(True)) for _ in range(15)]
                for s0, s1 in ev:
                    s0.record(); x @ y; s1.record()
                torch.cuda.synchronize()
                ms = sorted(s0.elapsed_time(s1) for s0, s1 in ev)[7]
                dense_tf = 2 * M * N * K / (ms * 1e9)
                util["ceiling_shape"] = "%dx%dx%d" % (M, N, K)
                util["ceiling_tf"] = round(dense_tf, 1)
                util["pct_of_ceiling"] = round(tf / dense_tf * 100, 1)
            except Exception as e:                       # noqa: BLE001
                util["ceiling_error"] = "%s: %s" % (type(e).__name__, e)
    if util:
        lines.append("达成 %.1f TF%s" % (
            util["achieved_tf"],
            (" = 同形状 dense %.1f TF 的 %.1f%%" % (util["ceiling_tf"],
                                                   util["pct_of_ceiling"]))
            if "ceiling_tf" in util else ""))

    if a.json:
        print(json.dumps({
            "task": a.task, "uuid": wl.get("uuid"), "impl": a.impl,
            "iters": a.iters, "busy_us": round(busy, 2), "span_us": round(span, 2),
            "gap_us": round(max(span - busy, 0.0), 2),
            "kernels": [{"name": n, "count": c, "total_us": round(t, 2),
                         "avg_us": round(v, 3)} for n, c, t, v in rows],
            "verdict": lines,
            "utilization": util,
        }, ensure_ascii=False, indent=1))
        return 0

    print("task=%s uuid=%s impl=%s iters=%d" % (a.task, wl.get("uuid"), a.impl, a.iters))
    print("busy=%.1f us  span=%.1f us  gap=%.1f us (%.1f%%)"
          % (busy, span, max(span - busy, 0.0),
             (max(span - busy, 0.0) / span * 100) if span else 0.0))
    print("（绝对时长被 tracing 放大，跨实现比倍数、比占比，别拿它当交付数字）")
    print()
    print("%-56s %5s %10s %8s %7s" % ("kernel", "n", "total_us", "avg_us", "%busy"))
    for name, n, tot, avg in rows[:a.top]:
        print("%-56s %5d %10.1f %8.2f %6.1f%%"
              % (name[:56], n, tot, avg, tot / max(busy, 1e-9) * 100))
    if len(rows) > a.top:
        rest = sum(r[2] for r in rows[a.top:])
        print("%-56s %5s %10.1f %8s %6.1f%%"
              % ("(其余 %d 段)" % (len(rows) - a.top), "", rest, "",
                 rest / max(busy, 1e-9) * 100))
    print()
    for line in lines:
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
