#!/usr/bin/env python3
"""
persist —— 把一次 attempt 的产物写回仓库级卡片目录（P0 写回通道）。

## 为什么需要它（state-audit 2026-12-02 实测结论）

| 产物 | 源（attempt 内） | 目标（仓库卡内） |
|---|---|---|
| 账本 | `<skill>/.artifacts/*/<卡>_*/runs/loop/*.jsonl` **和** `<卡>/runs/loop/*.jsonl` | `<卡>/runs/loop/*.jsonl`（按文件合并去重）|
| receipts | `<卡>/runs/receipts/*.json` | `<卡>/runs/receipts/`（按文件名去重）|
| knowledge | `<卡>/knowledge/best_known.json` | `<卡>/knowledge/best_known.json`（只在 attempt 更新时写）|
| base | `.artifacts/.../runs/loop/base.json` | `<卡>/baselines/base.json` + `<卡>/baselines/baseline_history.jsonl`（append 去重）|
| overlay | `<卡>/runs/advance/overlay.yaml` | `<卡>/runs/advance/overlay.yaml`（整体替换，保留 updated_at 最晚那份）|
| variant（B4）| attempt 里的冠军实现源码（`scripts/` / `baselines/` / `_common.py::_load_<tag>` 指向的文件）| `<卡>/baselines/<tag>.py` + `<卡>/variants/<tag>.json` + `<卡>/_common.py`（**只追加**注册）|
| brief | 由卡内数据**重新派生**（不来自 attempt）| `<卡>/knowledge/brief.md` 的 auto 区（人工区一字不动；见 `scripts/brief.py`）|
| 卡资产 | `<卡>/contract.yaml`（e2e 门等契约改动）+ `<卡>/*_adapter.py`（opcheck adapter）| 同路径写回（`detail.card_assets`；**不进 `written` 六类**，写回协议不变）|

## 四条硬要求

## B4：冠军变体源码持久化（2026-12-03 真臂实测）

`base.json` 晋升的冠军 tag（如 `impl-b`）如果**不在卡内 `_common.py::VARIANTS`**，
下一轮 agent 跑 `ablate --champion impl-b` 直接失败、只能从 impl-a 重写——上一臂
0.1755 ms 的成果丢失。所以**晋升成功时**额外做三件事（找不到源码只 skipped）：

## 卡资产：contract.yaml 与 *_adapter.py（2026-12-06，attempt-66）

补的 step 是 `engine/persist/assets.py::_step_card_assets`：白名单只认
`contract.yaml` 与卡根 `*_adapter.py`（写前 YAML/compile 校验、仓库更新时
拒绝覆盖、写后读回比对字节；dry-run 只算不写）。它**不改变**原有六类
`written` 协议，结果在 `detail.card_assets` 与 `skipped` 里可查。

## brief：每轮写回后刷新简报的 auto 区（2026-12-03）

本步骤只做一件事：把**仓库卡里**的 brief.md 用卡里**已有的**数据重新派生一遍
（`scripts/brief.py::update_card`，等价于 `brief.py --update`）。三条硬约束：

1. **不新建**：卡里没有 brief.md 就 skipped（它是人立的资产，不是自动生成的产物）；
2. **只动 auto 区**：渲染前后对人工区取 sha256，不一致就拒绝写入并记 warning；
3. **失败不进 errors**：简报不是证据，写不进去不该把整轮判 invalid
   （B4 冠军源码是证据，所以那里失败进 errors；这里不同）。但**必须可见** ——
   写进 `warnings` 与 `detail["brief"]`，不许静默。

## 只读约定
"""


from __future__ import annotations

import importlib.util as _ilu
import sys as _sys
from pathlib import Path as _Path

#: 实现分包目录（P3.4：12 个 write step 已按边界拆到 `engine/persist/`；2026-12-06 补 assets.py 卡资产写回）
_PKG_DIR = _Path(__file__).resolve().parent / "persist"


def _load_package():
    """
    按路径加载 `engine/persist/` 包（三种加载方式下都能用，口径同 loop._engine）。
    """
    key = "_ops_engine_persist"
    if key in _sys.modules:
        return _sys.modules[key]
    spec = _ilu.spec_from_file_location(
        key, str(_PKG_DIR / "__init__.py"),
        submodule_search_locations=[str(_PKG_DIR)])
    mod = _ilu.module_from_spec(spec)
    _sys.modules[key] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        _sys.modules.pop(key, None)
        raise
    return mod


_impl = _load_package()
__all__ = list(_impl.__all__)

# 兼容：把实现包的全部符号（含 `_step_*` 等内部函数）平铺回本命名空间 ——
# 旧测试/调用方按 `spec_from_file_location` 装载本文件后仍可 `_step_xxx(...)`。
for _k, _v in vars(_impl).items():
    if not _k.startswith("__"):
        globals().setdefault(_k, _v)
del _k, _v
