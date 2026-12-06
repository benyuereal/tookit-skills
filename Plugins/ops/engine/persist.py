#!/usr/bin/env python3
"""persist —— 把一次 attempt 的产物写回仓库级卡片目录（P0 写回通道）。

## 为什么需要它（state-audit 2026-12-02 实测结论）

attempt 是**一次性沙箱**：staging 时 `copytree` 排除 `runs/` 与 `.artifacts/`，
attempt 内引擎写下的一切（账本 / base / 收据 / 知识 / overlay）在 attempt
结束后**收不回来**（读得到、写不回 = 半有状态）。本模块是唯一的写回点：
attempt 收尾时把下面各类产物合并回**仓库级卡目录**（共享源）。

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

`<skill>` 指 attempt 内的 staged skill 根（`<attempt>/skill/`，兼容直接把
skill 根当 attempt 传入）。`<卡>` 指 `Plugins/ops/skills/<card_name>`。

## 四条硬要求

1. **幂等**：重复执行不产生重复记录。账本去重键 =
   `ts + tag + impl_sha256`（`impl_sha256` 取记录 `code.impl_sha256`；
   没有该字段时用 `ts + tag + cand_ms` 兜底）。receipts 以文件名为键；
   base 历史以 `ts + base + ms` 为键；knowledge / overlay 只在严格更新时写。
2. **失败必须显式**：任何一步写失败 → `ok=False` 且 `errors` 非空
   （`errors` 是 `[{"what": 步骤, "reason": 原因}]`），**不许静默跳过**。
   调用方据此把本轮交付判 invalid。
3. **写回后立刻读回验证**：`verify_readback()` 重新从仓库卡读账本 / base /
   overlay 等，证据落盘成 `<卡>/runs/persist/readback_<attempt>.json`。
4. **防泄漏**：只读上面列出的文件模式 + **明确目录顶层**的候选实现源码
   （不 copytree、不递归遍历、不回写 `.artifacts/` 里其它运行态、`__pycache__`、
   `*.pyc`）。

## B4：冠军变体源码持久化（2026-12-03 真臂实测）

`base.json` 晋升的冠军 tag（如 `impl-b`）如果**不在卡内 `_common.py::VARIANTS`**，
下一轮 agent 跑 `ablate --champion impl-b` 直接失败、只能从 impl-a 重写——上一臂
0.1755 ms 的成果丢失。所以**晋升成功时**额外做三件事（找不到源码只 skipped）：

1. 复制冠军实现源码 → `<卡>/baselines/<tag>.py`（内容按原字节保真、原子写）
2. 写注册文件 → `<卡>/variants/<tag>.json`
   （`tag/impl_path/entry/sha256/ms/source/ts`）
3. 在 `<卡>/_common.py` 里注册：`VARIANTS` 追一条 + `get_runner` 追一个分支 +
   追加 `_load_<tag>()`（照 `_load_impl_a` 的 `spec_from_file_location` 写法）

`_common.py` 是引擎之外唯一被写的**源码**文件，约束比数据文件更硬：**先备份**
（`_common.py.bak-persist-<ts>`）、**幂等**（已注册就跳过）、**只追加**（不删不改
已有行）、**`py_compile` 校验**（先内存 compile，落盘后临时副本 py_compile）、
找不到锚点则 skipped 且**不动原文件**。找不到冠军源码只是 `skipped` 不是 error。

## 卡资产：contract.yaml 与 *_adapter.py（2026-12-06，attempt-66）

`12 个 write step` 没有任何一类覆盖「卡根契约 / adapter」，attempt-66 的
agent 给 `contract.yaml` 加了 `e2e:` 门、新增 `e2e_adapter.py`，persist 报
`ok=true` 但 `written` 全 0 —— 资产静默沉没，`run --e2e` 下一轮无法转正。

补的 step 是 `engine/persist/assets.py::_step_card_assets`：白名单只认
`contract.yaml` 与卡根 `*_adapter.py`（写前 YAML/compile 校验、仓库更新时
拒绝覆盖、写后读回比对字节；dry-run 只算不写）。它**不改变**原有六类
`written` 协议，结果在 `detail.card_assets` 与 `skipped` 里可查。

## brief：每轮写回后刷新简报的 auto 区（2026-12-03）

`knowledge/brief.md` 是一张卡的**沉淀**（人工区 + 三个机器维护的 auto 区），
不是本轮证据：不进 loop-evidence 门、不参与 claim/D4 轮次统计。它的作用是让
agent 先读约 60 行再动手，而不是通读 1400 行（wave3 实测 67% 预算花在读文件）。

本步骤只做一件事：把**仓库卡里**的 brief.md 用卡里**已有的**数据重新派生一遍
（`scripts/brief.py::update_card`，等价于 `brief.py --update`）。三条硬约束：

1. **不新建**：卡里没有 brief.md 就 skipped（它是人立的资产，不是自动生成的产物）；
2. **只动 auto 区**：渲染前后对人工区取 sha256，不一致就拒绝写入并记 warning；
3. **失败不进 errors**：简报不是证据，写不进去不该把整轮判 invalid
   （B4 冠军源码是证据，所以那里失败进 errors；这里不同）。但**必须可见** ——
   写进 `warnings` 与 `detail["brief"]`，不许静默。

## 只读约定

本模块**不修改**任何已有引擎文件（loop.py / guard.py / receipts.py …），
只是引擎之外的一个独立写回实现；`persist_attempt()` 只写目标卡的 6 类产物
+ 一份读回证据，其它路径一律不碰。唯一的源码写入是 B4：晋升时向**卡内**
`_common.py` **只追加**变体注册（备份 + 幂等 + py_compile 校验，见上）。
"""


from __future__ import annotations

import importlib.util as _ilu
import sys as _sys
from pathlib import Path as _Path

#: 实现分包目录（P3.4：12 个 write step 已按边界拆到 `engine/persist/`；2026-12-06 补 assets.py 卡资产写回）
_PKG_DIR = _Path(__file__).resolve().parent / "persist"


def _load_package():
    """按路径加载 `engine/persist/` 包（三种加载方式下都能用，口径同 loop._engine）。

    persist.py 会被三种方式加载：① `import engine.persist`（此时 Python 找到的是
    `engine/persist/` 包目录，走不到本文件）；② 测试用
    `spec_from_file_location("_persist_mod", ".../persist.py")` 按路径装载 ——
    合成模块名、无包上下文；③ 直接 exec/runpy 本文件。后两种下相对导入必然
    失败，所以这里给包一个稳定合成名并**先挂 sys.modules 再 exec**（同 loop._engine：
    模块之间互相加载，不先挂会把同一个文件执行两遍、模块级缓存分裂成两份）。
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
