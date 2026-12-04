# RESULT · DISPATCH-14（ledger 路径映射 + 端到端冒烟）

## §1 改了什么

`ledger.py` 新增 `_real_card_dir()`，在 `append_round()` 入口把
workspace 副本卡路径映射回**主仓**同名卡：

```python
if "/.artifacts/" in sp:
    root = Path(sp.split("/.artifacts/")[0])
    real = root / "Plugins/ops/skills" / p.name
    if real.is_dir(): return real
```

**踩坑（第一版无效）**：原实现用 `Path(__file__).resolve().parents[3]` 当仓库根 ——
但在 workspace 副本里 `__file__` 也指向副本，算出来的"仓库根"还是副本，
于是照旧写副本。改用路径里的 `/.artifacts/` 前缀判断才成立。

## §2 验收（逐字）

V1（真跑 1 轮，workspace 卡）：

```bash
$ cd <ws> && iterate.py -C <ws>/Plugins/ops/skills/op-moe-gating-curated iterate \
      --max-rounds 1 --agent-cmd true --tag skillhub-baseline --timeout 120
[round 1] NEUTRAL cand=0.0349ms base=0.0350ms claim=PASS
$ grep 轮 <repo>/Plugins/ops/skills/op-moe-gating-curated/ledger.md
### 轮 1（NEUTRAL）
- 判定：**stalled**（NEUTRAL）
- 候选：`skillhub-baseline`
$ ls <ws>/.../op-moe-gating-curated/ledger.md   → 不存在（正确）
```

V3 回归：`test_ledger_rounds.py` 5 passed（含新增映射用例）。

V2（D4）：**仍是 4，如实说明原因** —— `scorecard.ledger_rounds()` 只统计
`op-atlas` 里 `status=measured` 的卡；`op-moe-gating-curated` 尚未进 atlas，
所以即使 ledger 已有 5 轮也不计入。**不是 ledger 没写**（已逐字看到 5 轮）。

## §3 smoke_e2e.py（六步）

```bash
$ python3 -I scripts/smoke_e2e.py --card Plugins/ops/skills/op-moe-gating-curated \
    --tag skillhub-baseline --workspace .artifacts/driver/ledger_fix_1326/workspace --fake
✓ 1 候选可派  —— triton-block-e
✓ 2 引擎出数（cand_ms）  —— 0.03984000161290169
✓ 4 证据齐全（evidence_kind）  —— vendor_library
✓ 3 账本落地（**主仓** ledger）  —— rounds=5 words=5
✓ 5 claim 通过  —— PASS
✓ 6 计分器可见（该卡 ≥1 轮）  —— D4=4
6/6 通过
```

中间修的两个断点（都是脚本自身/记录字段问题）：
1. 记录目录不在 workspace（`engine_records_dir` 落在 repo `.artifacts/local/`），
   第一版按 `ws/.artifacts` 找永远空 → 改为从 stdout 的 `records=` 取；
2. `loop.py` 按**变体名**记 tag，claim 用 candidate id 永远 `NO_RECORD`
   → claim 改用 `rec["variant"]`；同时 iterate 记录补透传 `evidence_kind`
   （此前只有 run 记录有，冒烟第 4 步读不到）。

## 未做到的

- D4 未 +1（curated 卡不在 atlas measured 集）；
- smoke 第 6 步目前只断言「该卡 ledger ≥1 轮」，D4 增量待卡进 atlas 后再断言。
