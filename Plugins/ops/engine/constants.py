#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""constants —— 硬件/分母常量的**唯一 Python 入口**（P1-D，2026-12-06）。

## 为什么要这个模块（P0-E 审计风险 2）

`CU_COUNT=64` 曾散在 12 个文件里各写一遍；`BW_PEAK/PEAK_BW_GBS`
1680 / 1730 / 1965 / 1692 混用；`VGPR_PER_CU` 196608 / 262144 并存。
同一个物理量多份字面量 ⇒ 改一处漏一处 ⇒ 分母变 ⇒ 达成率/判停方向翻转
（`achieved_tf` 三次跳变 89.67→102.49→54.73 的同源病灶之一）。

## 单源在哪（本模块不发明数值）

import 时从仓库里的权威文件读；读不到才用本文件内的 `_FALLBACK`
（同一处，仍然只有一份字面量）。`tests/test_constants_single_source.py`
断言「YAML/校准文件 ↔ 本模块」一致，防的是**静默漂移**。

| 取值 | 权威源 | 校准依据 |
|---|---|---|
| `CU_COUNT=64` | `skills/op-roofline/constants.yaml::compute.cu_count` | torch props / hbird README / dmesg 三方一致（见该节点 source） |
| `WAVE_SIZE=64` | 同上 `compute.wave_size` | AMD GCN 系谱 |
| `VGPR_PER_CU=65536` | 同上 `compute.vgpr_per_cu` | 64 KB VGPR 文件 / CU |
| `LDS_BUDGET=65536` | 同上 `compute.lds_per_cu`（64 KB） | 与 `op-hip-compile/inspect_so.py` 同口径 |
| `VGPR_BUDGET=196608` | 校准证据 `skills/op-hip-compile/inspect_so.py::VGPR_BUDGET` | 768-VGPR 模式 = 4 SIMD × 64 lane × 768；hbird-gemm 172 VGPR×512 thr 实测 2 CTA/CU **只有 196608 复现**；65536 是非 768 模式，别混档 |
| `BW_PEAK_BY_MODE` 四档 | `op-atlas/bw-ladder.yaml::layers.2_*` | 2026-11-26 实测；`constants.yaml::memory.stream_read_peak` 的 note 同口径 |

**已作废值（只在这里留历史记录，任何计算不许再引用）**：

* `1965`：2026-11-23 纯读标定读数（三次 1988/1946/1965 取最高）。
  2026-11-26 起改 1870（同口径保守值）。拿最高读数当分母会系统性低估达成率。
* `262144`：`elementwise.py` 把 CU 数乘进寄存器堆的错误推导（64 CU × …），
  **不是** VGPR 预算。正确预算一是 196608（768 模式）、二是 65536（非 768 模式）。

## 消费纪律

```python
from constants import CU_COUNT, VGPR_BUDGET, LDS_BUDGET, WAVE_CAP_PER_CU
from constants import bw_peak_gbs
bw_peak_gbs("rw_2to1")     # 1730.0（GEMM：2 读 1 写）
bw_peak_gbs("rw_1to1")     # 1680.0（elementwise / norm：读写各半）
bw_mode_for_rw(2, 1)       # "rw_2to1"（按实际读写字节数选档）
```

**读写比不同必须换档**，不许拿纯读档当所有算子的分母（见 bw-ladder.yaml 的
`2_read_only.note`：1965 的教训）。本模块是 `engine/` + `scripts/` 的单源；
`skills/op-roofline/models/*.py` 里的模型内常量是历史遗留（P1-D 未迁，
清单见 `updates/handoff/P1-D-NOTES.md`），新代码不许再加一份。
"""
from __future__ import annotations

import re
from pathlib import Path

__all__ = [
    "CU_COUNT", "WAVE_SIZE", "WAVE_CAP_PER_CU",
    "VGPR_PER_CU", "VGPR_PER_THREAD_CAP", "VGPR_PER_THREAD_768",
    "VGPR_BUDGET", "VGPR_BUDGET_NON_768", "LDS_BUDGET", "LDS_PER_CU",
    "BW_PEAK_BY_MODE", "BW_PEAK_LEGACY", "BW_MODES",
    "SOURCE_OF", "available", "missing_sources", "source_of",
    "bw_mode_for_rw", "bw_peak_gbs", "bw_peak_for_rw", "snapshot",
]

#: `Plugins/ops`（本文件 = `Plugins/ops/engine/constants.py`）。
#: 真臂里是 `<attempt>/skill/Plugins/ops`，相对定位无需知道仓库根。
_OPS = Path(__file__).resolve().parents[1]
ROOFLINE_CONSTANTS = _OPS / "skills" / "op-roofline" / "constants.yaml"
BW_LADDER = _OPS / "op-atlas" / "bw-ladder.yaml"
INSPECT_SO = _OPS / "skills" / "op-hip-compile" / "inspect_so.py"

#: `bw-ladder.yaml` 的层 key（2_*）↔ 对外 mode 名。
_LAYER_OF_MODE = {
    "read_only": "2_read_only",
    "write_only": "2_write_only",
    "rw_1to1": "2_rw_1to1",
    "rw_2to1": "2_rw_2to1",
}
BW_MODES = tuple(_LAYER_OF_MODE)

#: 消费方写法归一（含历史名字与 ladder 原 key）。
_MODE_ALIASES = {
    "read": "read_only", "r_only": "read_only", "r": "read_only",
    "read-only": "read_only", "readonly": "read_only",
    "stream_read": "read_only", "2_read_only": "read_only",
    "write": "write_only", "w_only": "write_only", "w": "write_only",
    "write-only": "write_only", "writeonly": "write_only",
    "2_write_only": "write_only",
    "1to1": "rw_1to1", "1:1": "rw_1to1", "rw1to1": "rw_1to1",
    "rw_1_to_1": "rw_1to1", "2_rw_1to1": "rw_1to1",
    "2to1": "rw_2to1", "2:1": "rw_2to1", "rw2to1": "rw_2to1",
    "rw_2_to_1": "rw_2to1", "2_rw_2to1": "rw_2to1",
}

#: YAML/校准文件都读不到时的兜底（值与权威源由测试逐个断言一致）。
#: 这不是「第二个来源」：它和 `CU_COUNT` 等属性都在**同一个文件**里，
#: 且只在权威源不可读时启用（`available()` 会标 False）。
_FALLBACK = {
    "cu_count": 64,
    "wave_size": 64,
    "wave_cap_per_cu": 40,
    "vgpr_per_cu": 65536,
    "vgpr_per_thread_cap": 256,
    "vgpr_per_thread_768": 768,
    "vgpr_budget": 196608,
    "vgpr_budget_non_768": 65536,
    "lds_per_cu_bytes": 65536,
    "bw_peak_by_mode": {
        "read_only": 1870.0,
        "write_only": 1692.0,
        "rw_1to1": 1680.0,
        "rw_2to1": 1730.0,
    },
}

#: 已作废/错误的是非值 → 只作历史记录，供报告引用，**不参与任何计算**。
BW_PEAK_LEGACY = {
    "read_only_1965": 1965.0,      # 2026-11-23 最高读数，2026-11-26 起作废
    "nominal_1100": 1100.0,        # 产品标称，永不当分母
}

SOURCE_OF: dict = {}


def _read_yaml(path: Path):
    """读 YAML；PyYAML 不在/文件坏 → None（调用方走兜底，不抛）。"""
    try:
        import yaml
    except ImportError:                                       # pragma: no cover
        return None
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None


def _scalar(node, key, default=None):
    """`node[key]`；若它是 `{value: ...}`（constants.yaml 的写法）取 `value`。"""
    if not isinstance(node, dict):
        return default
    v = node.get(key, default)
    if isinstance(v, dict):
        v = v.get("value", default)
    return v


def _num(v):
    """有限正数 → float；bool/字符串/NaN/0 → None（不猜）。"""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    x = float(v)
    if x != x or x <= 0:
        return None
    return x


def _read_inspect_vgpr_budget():
    """从校准工具 `inspect_so.py` 读 `VGPR_BUDGET`（同源断言的对端）。"""
    try:
        text = INSPECT_SO.read_text(encoding="utf-8")
    except OSError:
        return None
    m = re.search(r"(?m)^VGPR_BUDGET\s*=\s*(\d+)", text)
    return _num(int(m.group(1))) if m else None


def _load():
    """装配全部常量。返回 `(values, sources)`；缺项走 `_FALLBACK`。"""
    vals = dict(_FALLBACK)
    src = {}
    c = _read_yaml(ROOFLINE_CONSTANTS) or {}
    compute = c.get("compute") if isinstance(c, dict) else {}
    # constants.yaml 的 machine 常数（带 status/source/verified_on 的节点）。
    for key, attr in (("cu_count", "cu_count"),
                      ("wave_size", "wave_size"),
                      ("vgpr_per_cu", "vgpr_per_cu"),
                      ("vgpr_per_thread_cap", "vgpr_per_thread_cap")):
        v = _num(_scalar(compute, key))
        if v is not None:
            vals[attr] = int(v) if float(v).is_integer() else v
            src[attr] = ("yaml:skills/op-roofline/constants.yaml"
                         "::compute.%s" % key)
    lds_kb = _num(_scalar(compute, "lds_per_cu"))
    if lds_kb is not None:
        vals["lds_per_cu_bytes"] = int(lds_kb * 1024)
        src["lds_per_cu_bytes"] = ("yaml:skills/op-roofline/constants.yaml"
                                   "::compute.lds_per_cu（KB→B）")
    # 768-VGPR 模式的寄存器堆：从校准工具读（inspect_so.py 是 196608 的唯一
    # 校准来源；脚本侧结果 schema / 效率工具都消费这里）。
    vgpr = _read_inspect_vgpr_budget()
    if vgpr is not None:
        vals["vgpr_budget"] = int(vgpr)
        src["vgpr_budget"] = ("calibrated:skills/op-hip-compile/inspect_so.py"
                              "::VGPR_BUDGET（768-VGPR 模式 = 4 SIMD×64 lane×768）")
    # 零 / 非法值不许静默沿用：标记成缺失，让上方 fallback 生效并报 missing。
    # 四档带宽（读写比不同必须换档）。
    ladder = _read_yaml(BW_LADDER) or {}
    layers = ladder.get("layers") if isinstance(ladder, dict) else {}
    bw = dict(_FALLBACK["bw_peak_by_mode"])
    for mode, layer in _LAYER_OF_MODE.items():
        node = layers.get(layer) if isinstance(layers, dict) else None
        v = _num(node.get("achievable")) if isinstance(node, dict) else None
        if v is None:
            continue
        bw[mode] = float(v)
        src["bw_peak_by_mode.%s" % mode] = (
            "yaml:op-atlas/bw-ladder.yaml::layers.%s.achievable" % layer)
    vals["bw_peak_by_mode"] = bw
    return vals, src


_VALUES, SOURCE_OF = _load()

CU_COUNT = _VALUES["cu_count"]
WAVE_SIZE = _VALUES["wave_size"]
WAVE_CAP_PER_CU = _VALUES["wave_cap_per_cu"]
VGPR_PER_CU = _VALUES["vgpr_per_cu"]
VGPR_PER_THREAD_CAP = _VALUES["vgpr_per_thread_cap"]
VGPR_PER_THREAD_768 = _VALUES["vgpr_per_thread_768"]
VGPR_BUDGET = _VALUES["vgpr_budget"]
VGPR_BUDGET_NON_768 = _VALUES["vgpr_budget_non_768"]
LDS_PER_CU = _VALUES["lds_per_cu_bytes"]
LDS_BUDGET = LDS_PER_CU
BW_PEAK_BY_MODE = dict(_VALUES["bw_peak_by_mode"])


def available() -> bool:
    """两个权威源都读到了吗？（False = 走的兜底，报告里应注明）"""
    ok = (SOURCE_OF.get("cu_count") is not None
          and SOURCE_OF.get("vgpr_budget") is not None
          and all(("bw_peak_by_mode.%s" % m) in SOURCE_OF for m in BW_MODES))
    return bool(ok)


def missing_sources() -> list:
    """读不到的权威源（人话清单；空 = 全齐）。"""
    out = []
    if "cu_count" not in SOURCE_OF:
        out.append("skills/op-roofline/constants.yaml::compute.cu_count")
    if "vgpr_budget" not in SOURCE_OF:
        out.append("skills/op-hip-compile/inspect_so.py::VGPR_BUDGET")
    for m in BW_MODES:
        if ("bw_peak_by_mode.%s" % m) not in SOURCE_OF:
            out.append("op-atlas/bw-ladder.yaml::layers.%s.achievable"
                       % _LAYER_OF_MODE[m])
    return out


def source_of(name: str) -> str:
    """某个常量的来源（`yaml:...` / `calibrated:...`；未知 → ""）。"""
    return str(SOURCE_OF.get(name) or "")


def _norm_mode(mode) -> str:
    key = str(mode or "").strip().lower().replace(" ", "")
    key = _MODE_ALIASES.get(key, key)
    if key not in BW_PEAK_BY_MODE:
        raise KeyError(
            "未知读写档 %r；只允许 %s（读写比不同必须换档，"
            "不许拿纯读档当所有算子的分母）" % (mode, list(BW_MODES)))
    return key


def bw_mode_for_rw(read_bytes, write_bytes) -> str:
    """按**实际读写字节比**选 bw-ladder 档位 → mode 名。

    判据（对应 `op-atlas/bw-ladder.yaml` 的四次标定）：
      · 只读 / 只写 → `read_only` / `write_only`
      · 读写 ≈1:1（0.8~1.25，elementwise / norm 类）→ `rw_1to1`
      · 读写 ≈2:1（1.5~3，GEMM 类）→ `rw_2to1`
      · 更偏读（≥3）→ 纯读档；更偏写（≤0.5）→ 纯写档
    比值落在档间时取**最近档**（报告里应同时写出实际比值，别只报档名）。
    """
    r = _num(read_bytes)
    w = _num(write_bytes)
    if r is None and w is None:
        raise ValueError("read_bytes / write_bytes 都不是正数，选不出带宽档")
    if w is None:
        return "read_only"
    if r is None:
        return "write_only"
    ratio = r / w
    if ratio >= 3.0:
        return "read_only"
    if ratio <= 0.5:
        return "write_only"
    if ratio < 1.5:
        return "rw_1to1"
    if ratio < 3.0:
        return "rw_2to1"
    return "read_only"                                        # pragma: no cover


def bw_peak_gbs(mode) -> float:
    """读写档 → achievable 带宽（GB/s）。**必须显式给档**（不设默认档）。"""
    return float(BW_PEAK_BY_MODE[_norm_mode(mode)])


def bw_peak_for_rw(read_bytes, write_bytes) -> float:
    """按实际读写字节比取 achievable 带宽（GB/s）。"""
    return bw_peak_gbs(bw_mode_for_rw(read_bytes, write_bytes))


def snapshot() -> dict:
    """全部常数 + 来源（报告/巡检用；只读，不改全局）。"""
    return {
        "cu_count": CU_COUNT,
        "wave_size": WAVE_SIZE,
        "wave_cap_per_cu": WAVE_CAP_PER_CU,
        "vgpr_per_cu": VGPR_PER_CU,
        "vgpr_per_thread_768": VGPR_PER_THREAD_768,
        "vgpr_budget": VGPR_BUDGET,
        "vgpr_budget_non_768": VGPR_BUDGET_NON_768,
        "lds_budget": LDS_BUDGET,
        "bw_peak_by_mode": dict(BW_PEAK_BY_MODE),
        "sources": dict(SOURCE_OF),
        "available": available(),
        "missing": missing_sources(),
    }
