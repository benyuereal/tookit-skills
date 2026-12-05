# toolkit_skills —— 算子优化引擎

## 第一件事：做算子优化，从这里进

**唯一入口：`Plugins/ops/skills/auto-iteration`**（子工具速查、六步建卡、`dcu-orchestrator` 的区别见 `docs/operations/HOW-TO-USE.md` §八）。

---

## 三条硬规矩（跳过就等于绕过门禁）

1. **实验只经 `Plugins/ops/engine/loop.py run`**，不直接调 `bench/ab.py`——那六道门会被全绕过。
2. **任何「快了多少」必须同批 base 测量 + `measure_mode=event_isolated`**——孤立单跑的数字会混进机器漂移。
3. **新卡登记用 `scripts/card_sync.py`**，别手工补 5 个位置。

> 三条的「为什么」与实测（六道门清单、24%→1.7%、5 个位置）见 `docs/operations/HOW-TO-USE.md` §八。

---

## 怎么判断有没有做出东西

三条同时成立才算：

| 指标 | 在哪看 | 合格线 |
|---|---|---|
| 显著性 | `<卡>/runs/loop/*.jsonl` 的 `decision` | `ACCEPTED_*` 且 `significant=true` |
| 口径 | 同条记录的 `measure_mode` | `event_isolated` 或 `end_to_end` |
| 精度 | 同条记录的 `acc_ok` | `true` |
| 相对基线 | 卡片 `last_verdict.comparison.ratio` | `< 0.95` |

**「快了但精度没验」不许声称**（`ACCEPTED_NO_NUMERICS`）。
**只有 `back_to_back` 口径也不算**（偏差逐实现变化，无全局修正因子）。

---

## 目录导航

本文件 + `Plugins/ops/skills/auto-iteration/SKILL.md` 起步；完整用法 `docs/operations/HOW-TO-USE.md`，架构边界 `docs/architecture/ENGINE.md`，技术债 D1–D24 `docs/judgment/DEBT.md`，历史决策 `updates/engineering-iteration/roadmap-history/`，交给评测方 `docs/operations/OPBENCH-USAGE.md`，其他 DCU 域 `AGENTS.md`。

---

## 开发这个仓库时

```bash
python3 -m pytest Plugins/ops -q                    # 全量（约 3 分钟）
python3 -I Plugins/ops/op-atlas/validate.py --atlas Plugins/ops/op-atlas   # 卡片校验
python3 -I scripts/card_sync.py --check             # 5 个登记位置一致性
```

**改 schema 前先跑** `python3 -I scripts/check_schema_fields.py <文件> --field <新字段名>`（同一个错犯过三次，见 `docs/operations/HOW-TO-USE.md` §八）。
