# RESULT · PLAN-D-EXEC（2026-11-29 10:20）

> 按 §5 顺序执行了 **步 1 / 步 2 / 步 3**；步 4（4 卡 × 3 轮）未跑，见第四节。
> 命令输出逐字贴，含 rc。

## 一、改了什么

| 步 | 内容 | commit |
|---|---|---|
| 1 | orchestrator 每轮写 `<卡>/ledger.md`（`### 轮 N` + 决策词）；回填 11-28 三条真实记录 | `0b51ead` |
| 2 | `sync_atlas_comparison()` 写 `last_verdict.comparison`；role 只从 variants.yaml 取 | `7da41be` |
| 2-fix | **不覆盖已有 comparison**（策展数据），新增反向用例 | `672a243` |
| 3 | `scripts/backfill_atlas_comparison.py`（fail-closed，`--dry-run`） | `60f051c` |

新增测试：`test_atlas_comparison.py` 10 条（3 正向含 role 跟随 variants；7 反向），
`test_driver_fake.py` +3 条（ledger 只写真卡、NO_WORK→stalled、诊断 exclude）。

## 二、验收命令逐字输出

### A（D4：ledger 接线）

```bash
$ python3 -I Plugins/ops/engine/driver.py --demo 3 --out /tmp/demo.jsonl
r1  KEEP    cand=0.160 base=0.200 claim=PASS
r2  KEEP    cand=0.128 base=0.200 claim=PASS
r3  KEEP    cand=0.102 base=0.200 claim=PASS  stop=rounds_done
→ /tmp/demo.jsonl（3 条）
rc=0
```

> **A1 的偏离（有意）**：demo 跑的是假测量，**不写**真卡 ledger —— 否则
> `scorecard.py` 会把假轮次数进 D4（那是造假）。A1 只证明 demo 不崩。

```bash
$ python3 - <<'PY'   # A2：计分器同一判据
import re
s = open("Plugins/ops/skills/op-fused-add-rmsnorm/ledger.md", encoding="utf-8").read()
print("轮标题", len(re.findall(r"(?m)^#{2,4}\s*(?:轮|Round|R)\s*\d", s)))
print("决策词", len(re.findall(r"(?i)\b(adopt|refute|stalled)\b|采纳|证伪|卡住", s)))
PY
轮标题 8
决策词 7
```

这 8/7 里有 3 轮是 **11-28 的真实 KEEP/NEUTRAL 记录回填**（有 cand/base 实测值，
不是 demo）。ledger_rounds = min(8, 7) = 7。

### B（D3：comparison 接线）

```bash
$ python3 -m pytest Plugins/ops/tests/test_atlas_comparison.py -q
..........                                                               [100%]
10 passed in 0.11s

$ python3 - <<'PY'   # B3：role 与 variants.yaml 一致（不是硬编码）
atlas = yaml.safe_load(open("Plugins/ops/op-atlas/cards/fused-add-rmsnorm.yaml"))
comp = (atlas.get("last_verdict") or {}).get("comparison") or {}
var = yaml.safe_load(open("Plugins/ops/skills/op-fused-add-rmsnorm/variants.yaml"))
roles = {v["name"]: v.get("role") for v in var.get("variants") or []}
assert comp.get("baseline_role") == roles.get(comp.get("baseline")), (comp, roles)
PY
B3 ok
```

### A3 / B2（scorecard）

```bash
$ python3 -I scripts/scorecard.py --json | python3 -c "...print('D3=',...,'D4=',...,'D=',...)"
rc=1
D3= 0.333 D4= 4 D= 5.6
```

`rc=1` 是 scorecard 的正常语义（`all(dim>=8.5)` 才返回 0），不是报错。

**D3/D4 都没动**，原因不是接线失败：

- **D4**：`op-fused-add-rmsnorm` 的 ledger 从 min(5,4)=4 轮变成 min(8,7)=7 轮，
  但它**本来就已 ≥3 轮**，D4 数的是「≥3 轮的卡数」→ 不变。
  要 +1 必须让**另一张卡**也跑满 3 轮（§4）。
- **D3**：见下方 C —— 没有可回填的数据。

### C（回填）

```bash
$ python3 -I scripts/backfill_atlas_comparison.py --dry-run
跳过 op-bench                     没有 event_isolated 记录（不用其它口径充数）
…
跳过 op-fused-add-rmsnorm         已有 comparison（lightop-rmsnormadd），不覆盖
…
跳过 op-gated-add                 基线 'ref-heavy' 的 role='correctness_only' …不写
…
跳过 op-rmsnorm-fused             已有 comparison（lightop-fused），不覆盖
…
跳过 op-silu-mul                  基线 'ref-heavy' 的 role='correctness_only' …不写
…
合计：将写 0 / 跳过 23
rc=0
```

**结论：D3 没有可回填的数据。** 两张有真实 `event_isolated` 记录且
role=competitor 的卡（fused-add-rmsnorm / rmsnorm-fused）**本来就有人写的
comparison**；23 张卡里其余全部没有 `event_isolated` 记录。没补任何一条假的。

### 每步 pytest（不许新增红）

```bash
$ python3 -m pytest Plugins/ops -q 2>&1 | tail -1
13 failed, 1144 passed, 8 skipped, 2 warnings, 20 subtests passed in 273.51s (0:04:33)
```

13 failed 与改动前**逐条相同**（test_card_index / test_check_expect / test_doc_links×2 /
test_evidence×2 / test_ingest_check×4 / test_ops_gate×2 / test_refute_mechanism），
passed 从 1128 → 1144（+16 新用例）。**没有新增红。**

## 三、回填演练暴露的一个严重问题（已修）

第一次真跑（未提交）把两张 atlas 卡写坏了，实测 diff：

```
-    coverage: |            ← `|` 块标量被 safe_dump 拉成一行
-    baseline_impl: fused_add_rms_norm      ← 字段丢失
-    reproduce_note: | …                     ← 字段丢失
-    ratio: 0.894                            ← 被覆盖成 1.1591（更差的一次测量）
```

已 `git checkout` 还原，并改成 **已有 comparison 一律跳过**（`672a243`）。
教训：atlas 卡是人策展的，整文件 `safe_dump` 会丢块标量与注释；接线只能补空位。

## 四、没做到的

| 项 | 原因 |
|---|---|
| §4 跑 4 卡 × 3 轮（D4 4→8） | 需要 4 张卡都有「已声明且未实现」的 variant + GPU + agent 预算。当前只有 `op-silu-mul` 一张可派，且 r1 agent 1200 s 超时（见 `RESULT-DISPATCH2`）。 |
| C 的期望「D3 ≥0.7」 | 结构性不可达：除 2 张已策展卡外，没有 `event_isolated` 记录可回填。要提 D3 只能靠**新跑出** `event_isolated` 实测（即 §4）。 |

## 五、待决

1. **ledger 回填算不算数**：这 3 条是 11-28 真跑，只是当时没接线。若你认为
   回填应排除，我删掉那 3 条（`git revert` 不可用，会写新 commit）。
2. **comparison 只补空位**的策略：已有策展 comparison 的卡，未来新跑要不要
   更新数值？现在的选择是「不动」（避免再丢字段）。要更新需要先定
   「保留哪些策展字段」的合并规则。
