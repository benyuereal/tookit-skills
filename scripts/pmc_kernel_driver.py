#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""pmc_kernel_driver —— 给 PMC 采集用的**真实 kernel 驱动**（不是 mock、不是空跑）。

## 为什么单独有这一个文件

PMC 证据要能回答两个问题，缺一不可：

1. **真的调了工具**（命令 / 返回码 / 工具自己的日志签名）—— 由 `scripts/pmc_tools.py` 保证；
2. **采的是哪个 kernel、哪份源码** —— 由本文件 + `profiled_source_sha256` 保证。

如果驱动是「临时写个 matmul」，采回来的指标和卡上 `roofline.json` 的 `measured_us`
对不上，也就证明不了「采的就是模型里那个 kernel」。所以这里**从卡里加载真实实现**：

  · `<卡>/baselines/impl.py` —— 卡自己的 Triton 实现（gemm1_swiglu / gemm2 / combine）；
  · 形状从 `<卡>/roofline_inputs.json`（或 `--m` 显式）取，默认对齐 `pub-2048`。

## 用法

    # 默认：采 op-moe-layer-l1 卡 pub-2048 形状的真实 Triton MoE 层
    python3 -I scripts/pmc_kernel_driver.py --card Plugins/ops/skills/op-moe-layer-l1

    # 指定 M / 迭代次数（PMC 采集有开销，默认只跑 8 次，够出稳态行）
    python3 -I scripts/pmc_kernel_driver.py --card <卡> --m 4096 --iters 8

    # 机器可读（给证据文件引用）
    python3 -I scripts/pmc_kernel_driver.py --card <卡> --json

## 纪律

* **GPU 必须有**：没有卡直接 `SystemExit(3)` 并说明，不假装跑过。
* **不编造指标**：只跑 kernel 并打印真实耗时，指标一律交给 `scripts/pmc.py` 解析。
* 卡里没有 `baselines/impl.py` 时**明确报错**（`SystemExit(2)`），
  不退回「随便写个 matmul」—— 那会让「采的是这个 kernel」变成假话。
"""
import argparse
import importlib.util
import json
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _resolve_card(card):
    path = card
    if not os.path.isabs(path):
        path = os.path.join(os.getcwd(), path)
    if not os.path.isdir(path):
        raise SystemExit(2, "卡目录不存在：%s" % card)
    return os.path.abspath(path)


def _shape_from_card(card_dir, m_override):
    """形状来源：优先 roofline_inputs.json 的 shapes（第一个），M 可被 --m 覆盖。"""
    shape = {"M": 2048}
    cfg_path = os.path.join(card_dir, "roofline_inputs.json")
    if os.path.isfile(cfg_path):
        try:
            with open(cfg_path, encoding="utf-8") as f:
                cfg = json.load(f)
        except ValueError:
            cfg = {}
        shapes = cfg.get("shapes") or {}
        for _name, node in shapes.items():
            if isinstance(node, dict) and node.get("M"):
                shape["M"] = int(node["M"])
                shape["_shape_name"] = _name
                break
    if m_override:
        shape["M"] = int(m_override)
    return shape


def run(card, m=None, iters=8, warmup=3, seed=0, device=None):
    """跑一次真实 kernel，返回 dict（形状/耗时/设备），不含任何 PMC 指标。"""
    card_dir = _resolve_card(card)
    impl_path = os.path.join(card_dir, "baselines", "impl.py")
    if not os.path.isfile(impl_path):
        raise SystemExit(
            2, "卡 %s 没有 baselines/impl.py —— 没有可采的真实 kernel。"
               "本驱动拒绝退回「临时 matmul」，否则『采的是这个 kernel』就是假话。"
               % os.path.basename(card_dir))
    import torch
    if not torch.cuda.is_available():
        raise SystemExit(3, "本机 torch.cuda.is_available()=False —— 没有 GPU，采不了 PMC")

    dev = "cuda" if device is None else "cuda:%s" % device
    shape = _shape_from_card(card_dir, m)
    M = shape["M"]

    impl = _load_module(impl_path, "pmc_driver_card_impl")
    if not hasattr(impl, "moe_layer"):
        raise SystemExit(2, "卡 impl.py 没有 moe_layer() 入口")
    E = int(getattr(impl, "E"))
    H = int(getattr(impl, "H"))
    I = int(getattr(impl, "I"))

    torch.manual_seed(int(seed))
    bf16 = torch.bfloat16
    x = torch.randn(M, H, device=dev, dtype=bf16)
    gw = torch.randn(E, H, device=dev, dtype=bf16)
    w1 = torch.randn(E, I, H, device=dev, dtype=bf16)
    w3 = torch.randn(E, I, H, device=dev, dtype=bf16)
    w2 = torch.randn(E, H, I, device=dev, dtype=bf16)

    t0 = time.time()
    y = impl.moe_layer(x, gw, w1, w3, w2)          # 首次含 Triton JIT / 图捕获
    torch.cuda.synchronize()
    first_s = time.time() - t0
    for _ in range(int(warmup)):
        y = impl.moe_layer(x, gw, w1, w3, w2)
    torch.cuda.synchronize()

    # 计时只用于日志对账；PMC 指标不在这里算（权威解析器是 scripts/pmc.py）。
    starts = [torch.cuda.Event(True) for _ in range(int(iters))]
    ends = [torch.cuda.Event(True) for _ in range(int(iters))]
    for i in range(int(iters)):
        starts[i].record()
        y = impl.moe_layer(x, gw, w1, w3, w2)
        ends[i].record()
    torch.cuda.synchronize()
    times_ms = [starts[i].elapsed_time(ends[i]) for i in range(int(iters))]

    props = torch.cuda.get_device_properties(0 if device is None else int(device))
    return {
        "card": os.path.basename(card_dir),
        "impl_path": impl_path,
        "shape": {"M": M, "H": H, "I": I, "E": E, "TOPK": int(getattr(impl, "TOPK", 2))},
        "device": dev,
        "device_name": props.name,
        "multi_processor_count": int(props.multi_processor_count),
        "first_call_s": round(first_s, 2),
        "iters": int(iters),
        "event_median_us": round(sorted(times_ms)[len(times_ms) // 2] * 1000.0, 2),
        "event_min_us": round(min(times_ms) * 1000.0, 2),
        "out_shape": list(y.shape),
        "note": "event 计时只用于日志对账；PMC 墙钟 ≠ bench 耗时，指标由 scripts/pmc.py 解析",
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="PMC 采集用的真实 kernel 驱动（卡内 impl.py）")
    ap.add_argument("--card", required=True, help="卡目录（要含 baselines/impl.py）")
    ap.add_argument("--m", type=int, default=None, help="覆盖 M（默认取 roofline_inputs.json）")
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None, help="cuda 设备号（与 HIP_VISIBLE_DEVICES 配合）")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    res = run(a.card, m=a.m, iters=a.iters, warmup=a.warmup, seed=a.seed,
              device=a.device)
    if a.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print("kernel_driver card=%(card)s shape=%(shape)s device=%(device_name)s "
              "median_us=%(event_median_us)s min_us=%(event_min_us)s" % res)
        print("kernel_driver out=%(out_shape)s first_call_s=%(first_call_s)s" % res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
