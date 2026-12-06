#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""卡资产写回 step：`contract.yaml` 与 `*_adapter.py`（agent 本轮对卡契约/适配器的增量）。

—— persist 分包之后的 P0 补丁（门面 `engine/persist.py`）。

## 断点（attempt-66，2026-12-06 实测）

attempt-66 的 agent 在 attempt 副本里做出了两类**真实的卡资产增量**：

  · `<卡>/contract.yaml` 增加 `e2e:` 质量门（冠军 PENDING_E2E 转正要用；
    `engine/card.py::e2e_cmd` 读的就是 `contract.yaml::e2e`）
  · `<卡>/e2e_adapter.py` 新增 opcheck adapter shim（`--adapter e2e_adapter`）

但 persist 的 12 个 write step 没有一类覆盖它们（ledger / receipts / knowledge /
base / overlay / 候选 / 冠军源码 / brief / sediment 都不含卡根契约与 adapter），
attempt 一结束就随沙箱沉没：`persist` 报 `ok=true`、`written` 全 0，而 agent 的
真实增量静默丢失。后果是 `run --e2e` 下一轮又找不到 e2e 命令，冠军永远停在
`ACCEPTED_NUMERICS_PENDING_E2E`，无法转正。

## 与 P3.4 拆包无关（同一夹具 A/B 已核实）

拆包前 `persist.py`（`9111938~1`，2888 行）与拆包后分别实跑同一份
「contract 加 e2e + 新增 e2e_adapter.py」夹具：报告与写回文件树完全相同
（都没有这两类产物）。75 个顶层函数拆包前后一个不少 —— 这是**写回白名单缺
一类资产**，不是拆包丢了 step。

## 白名单（只认卡根，不递归）

| 文件 | 为什么回写 |
|---|---|
| `contract.yaml` | 卡契约本体：e2e 门 / 容差 / gates 的载体，`card.py::e2e_cmd` 直接读 |
| `*_adapter.py` | opcheck adapter（`e2e_adapter.py` / `acc_adapter.py`）；`--adapter` 按模块名 import，必须在卡根 |

其它 `.py` / `.yaml` / 脚本**不回写**：实现源码走冠军/B4 通道（带 sha + 注册 +
读回），bench 脚本与临时探针不属于卡资产，避免把 agent 的临时文件写进仓库卡。

## 铁律

1. **只写本轮新增/改动**：仓库没有 → 新增；内容一致 → no-op；仓库那份更新
   （mtime 更晚）→ 跳过并记 skipped，不许用旧内容盖新内容。
2. **写前校验**（和消费方同口径；坏文件宁可显式失败也不写进卡）：
   · `contract.yaml` 能 `yaml.safe_load` 成 dict 且有 `op` 字段（opcheck.load_card 同口径）
   · `*_adapter.py` 通过 `compile()`（写进去下次 opcheck 会 import 它）
3. **写后立刻读回比对字节**，不一致 → `PersistError`（证据链不能断）。
4. 覆盖判据用「仓库 mtime **严格更晚** 才拒绝」，不用严格新于：内容已经不同、
   mtime 又相同（同一毫秒落盘；overlay 上实测存在）时，按 attempt 是改动方处理
   —— 本 step 的存在理由就是「宁可写回也别静默沉没」；只有仓库那份确实更晚，
   才判定那是 staging 之后的人工修改、跳过。
4. `dry_run` 只算不落盘。
5. 写回结果记在 `detail.card_assets`（**不进 `written` 六类**，保持原有写回协议）。
"""
from __future__ import annotations

from pathlib import Path

from .io import PersistError, _read_bytes, _write_bytes

#: 固定名字的卡资产（相对卡根）
CARD_ASSET_FILES = ("contract.yaml",)
#: 卡根下的 adapter 模块（opcheck `--adapter <name>` → `<card>/<name>.py`）
CARD_ASSET_GLOBS = ("*_adapter.py",)


def _validate_contract(text: str, rel: str) -> None:
    """`contract.yaml` 结构校验：与 `scripts/opcheck.py::load_card` 同口径。

    只校验「能不能被消费方解析」，不 import 卡内代码（persist 不跑卡）。
    """
    try:
        import yaml
    except ImportError as e:                          # pragma: no cover
        raise PersistError("无法校验 %s：PyYAML 不可用（%s）" % (rel, e))
    try:
        doc = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise PersistError("%s 不是合法 YAML，拒绝写回：%s" % (rel, e))
    if not isinstance(doc, dict) or not doc.get("op"):
        raise PersistError(
            "%s 缺 op 字段（opcheck.load_card 会直接 AdapterError），拒绝写回" % rel)


def _validate_python(text: str, rel: str) -> None:
    """adapter 语法校验：能 `compile()`；失败就是写进去也 import 不了。"""
    try:
        compile(text, rel, "exec")
    except SyntaxError as e:
        raise PersistError("%s 语法不通过（第 %s 行：%s），拒绝写回"
                           % (rel, e.lineno, e.msg))


def _asset_relpaths(src_card: Path) -> list:
    """卡根下要写回的资产相对路径（固定名 + `*_adapter.py`，不递归）。"""
    out = []
    for name in CARD_ASSET_FILES:
        if (src_card / name).is_file():
            out.append(Path(name))
    for pattern in CARD_ASSET_GLOBS:
        for p in sorted(src_card.glob(pattern)):
            if p.is_file() and Path(p.name) not in out:
                out.append(Path(p.name))
    return out


def _step_card_assets(ctx: dict) -> dict:
    """把 attempt 卡根下本轮新增/改动的契约与 adapter 写回仓库卡。

    返回 `{"status", "wrote": [相对路径...], "skipped": [...], "count": n}`。
    """
    src_card = Path(ctx["attempt_card"])
    tgt_card = Path(ctx["card_dir"])
    dry = bool(ctx.get("dry_run"))
    wrote, skipped = [], []

    # ── ① 收集 + 分类：内容一致直接 no-op（不校验旧内容，避免历史坏文件卡死）
    pending = []                                  # [(rel, bytes, text)]
    for rel in _asset_relpaths(src_card):
        src = src_card / rel
        tgt = tgt_card / rel
        s_bytes = _read_bytes(src, "attempt 卡资产")
        try:
            s_text = s_bytes.decode("utf-8")
        except UnicodeDecodeError as e:
            raise PersistError("attempt 卡资产 %s 不是 UTF-8：%s" % (rel, e))
        if tgt.is_file():
            if _read_bytes(tgt, "仓库卡资产") == s_bytes:
                continue                          # 一致，无需写
            # 仓库严格更晚才拒绝覆盖（相同 mtime + 内容不同 = 同一毫秒的改动，
            # 见模块头铁律 4；staging 副本内容一致的情况上面已经 no-op）
            if src.stat().st_mtime < tgt.stat().st_mtime:
                skipped.append({
                    "what": str(rel),
                    "reason": "attempt 版本不晚于仓库（仓库那份更新，拒绝覆盖）"})
                continue
        pending.append((rel, s_bytes, s_text))

    # ── ② 两阶段：先全部校验，再统一落盘（校验失败不留半套文件）
    for rel, _s_bytes, s_text in pending:
        if rel.name == "contract.yaml":
            _validate_contract(s_text, str(rel))
        elif rel.suffix == ".py":
            _validate_python(s_text, str(rel))

    # ── ③ 写 + 立刻读回比对
    for rel, s_bytes, _s_text in pending:
        tgt = tgt_card / rel
        if not dry:
            _write_bytes(tgt, s_bytes)
            if _read_bytes(tgt, "写回后读回") != s_bytes:
                raise PersistError("卡资产写回后读回不一致：%s" % rel)
        wrote.append(str(rel))

    for it in skipped:
        ctx["skipped"].append({"what": "card_assets",
                               "reason": "%s：%s" % (it["what"], it["reason"])})
    if not wrote:
        status = "no-op"
    else:
        status = "would-write" if dry else "written"
    return {"status": status, "wrote": wrote, "skipped": skipped,
            "count": len(wrote)}
