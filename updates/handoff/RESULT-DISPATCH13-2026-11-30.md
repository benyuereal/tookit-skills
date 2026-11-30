# RESULT · DISPATCH-13（2026-11-30 12:20 起）

按 §4 顺序执行：§2 → §1 → §3，三件修完才起 3 轮（正在跑）。

## §2 tolerance.json（claim 现在 PASS）

**改法 B 已落地**：`loop.py::load_tolerance_json` 找不到 tolerance 时先自动跑一次
`judge.py generate`（与 `backends.ensure_judge` 同一条命令），仍失败才回落。

验收（逐字）：

```bash
$ loop.py -C Plugins/ops/skills/op-moe-gating-curated run triton-fused --bench-std /tmp/cur13.json
triton-fused 0  -15.6  ACCEPTED_NUMERICS_PENDING_E2E …（acc 0.00 ULP）
triton-fused 0   -7.5  ACCEPTED_NUMERICS_PENDING_E2E …（acc 0.00 ULP）
基线晋升：下一轮以 triton-fused 为参照 … claim PASS

$ loop.py -C Plugins/ops/skills/op-moe-gating-curated claim --tag triton-fused --json
{"tag": "triton-fused", "found": true, "verdict": "PASS", "exit_code": 0,
 "checks": [caliber ✓, reproducible ✓, impl ✓, env ✓, evidence ✓], "reasons": []}
```

**V3 的 claim verdict = PASS**（五项全过，evidence 项读到的证据种类是 `vendor_library`）。

## §1 iterate 写 ledger（V1–V4）

```bash
$ grep -c "append_round" Plugins/ops/engine/iterate.py      → 2
$ grep -c "from ledger import" Plugins/ops/engine/iterate.py → 1
$ python3 -m pytest Plugins/ops/tests/test_ledger_rounds.py -q → 4 passed
```

改法按 §1「改 `_append_record` 本身」：加 `card_dir` 参数，**四个分支**
（agent rc≠0 / 无实现 / 无记录 / 正常）全部经同一出口写 `<卡>/ledger.md`。

V2/V3（真跑 1 轮后的 ledger 内容与 D4 值）在 3 轮跑完后补。

## §3 三条可派候选

```bash
$ next_candidate ×4
可派: ['triton-block-e', 'triton-vec4', 'triton-fused-idx']   （第 4 次 None）
```

`implemented_variants(card)` 里没有这三个名字 ⇒ 可派；三条按 priority 依次轮换。

## §4 三 轮真跑（进行中）

命令（workspace `.artifacts/driver/d13_1130_1215/workspace`，GPU 3，2400s/轮）：

```bash
iterate.py -C Plugins/ops/skills/op-moe-gating-curated iterate --max-rounds 3 \
  --agent-cmd "su - opb_c -c 'AGENT_WS=… bash /tmp/agent_claude.sh'" --timeout 2400
```

跑完后补：每轮 candidate / verdict / claim / ledger 是否落 / D4 值。

## 未做的 / 已知问题

- `test_iterate_fixes::test_agent_timeout_still_measures_landed_work` 在 **HEAD 上就红**
  （与我这三处改动无关；已用 `git stash` 交叉验证），未修。
- 三臂 moe 重跑（用修正后的卡）同时在跑（A/0、C/1、D/2），与本轮互不影响。
