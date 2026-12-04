# RESULT · DISPATCH-17（按最小可信实验重测）

## 〇、先撤回

**撤回 18:55 巡检结论**「A 8.64 / C 8.96 / D 8.88，差 0.9–3.7%，噪声内」。
那份 C 的数为 invalid：`bench_std` 里同一 `uuid` 出现两条（8.96 与 24.16）、
`detail.note` 写死 event_isolated 与字段自相矛盾、`iters` 记 5。
**根因已修**（见下），旧数全部作废。

## 一、修掉的三处伪影（都出自 `write_bench_std`）

1. 多档 ab 的 `runs[]` 各带 shape/params，引擎只读顶层 `shape` ⇒ 两档都落成
   第一档 uuid；改为按 run 取，并加**uuid 唯一性硬校验**（撞车按 params 反查，
   仍撞车则不写文件）。
2. `note` 写死 "event_isolated 口径" ⇒ 改为跟随 `detail.measure_mode`。
3. `iters` 取 `ab.rounds`(5) ⇒ 优先读 `caliber.iters`；卡的 ab.py 在
   event_batched 分支记录真实迭代数。

## 二、重测（标准入口，独占卡，3 次独立）

命令（3 次同参数，`OPS_NO_PROMOTE=1` 防止自动晋升改变分母）：

```bash
OPS_GPU=4 loop.py -C Plugins/ops/skills/op-moe-gating-curated run triton-fused \
  --rounds 10 --repeat 3 --bench-std <官方路径>
```

| run | decode-128 | Δ | prefill-8192 | Δ |
|---|---|---|---|---|
| 1 | 33.04 µs | -8.83% | 33.68 µs | -5.61% |
| 2 | 44.64 µs | -9.27% | 43.20 µs | -5.10% |
| 3 | 46.24 µs | -8.83% | 44.40 µs | -2.29% |
| **中位** | **44.64 µs** | **-8.83%** | **43.20 µs** | **-5.10%** |

**全部 `sig=False`（没过 3×MAD 噪声门）**，合计判定 **INCONCLUSIVE**。

`bench_std` 自检（run1 落盘）：uuid = `pub-decode-128` / `pub-prefill-8192`
（唯一）、`measure_mode=event_batched`、`iters=50`、note 与口径一致。

## 三、最终判定（按 DISPATCH-17 §3 五条）

- 同口径 ✅、iters 相同且 ≥50 ✅、独立重复 3 次 ✅、独占卡 ✅；
- **第 4 条不满足**：`|Δ| ≤ 3×max(MAD)` 从未达成。

⇒ **结论：测不出显著差异**。不能写「打平」（也没证明相等），更**不能写「我们赢」**。

## 四、必须如实说的两个问题

1. **绝对 µs 与 opbench harness 差 4–5 倍**：本引擎 33–47 µs，opbench 对同一
   SkillHub 实现报 8.6–8.9 µs。同协议（event_batched）仍差这么多，说明还有未查明
   的测量膨胀（嫌疑：每调用 Python 包装 + 32MB flush 与 event 的交互）。
   **因此本引擎的数字不能直接与 A/D 的 8.6–8.9 µs 横向排名。**
2. 三次之间 33→46 µs 漂移（+40%），MAD 很大 ⇒ 噪声门必然不过。要出 PPT 数，
   先要压住这个漂移（独占卡 + 固定时钟已做，仍然漂）。

## 五、下一步（需要决策）

- 引擎测量膨胀与漂移的根因排查（引擎侧，可在本 cron 继续）；
- curated 进 atlas / 候选 class 修正（skills，需授权）。

## 六、全量测试：21 failed（基线 12）——9 条由「新卡未登记」引起

`python3 -m pytest Plugins/ops -q` → **21 failed / 1222 passed**。逐条比对基线后，
新增的 9 条全部指向同一件事：**`op-moe-gating-curated` 这张卡被采纳进仓库，
但没走 `scripts/card_sync.py` 的 5 处登记**。

| 新增红 | 根因 |
|---|---|
| `test_doc_links::TestRegistry` ×2（卡片未注册 / INDEX 未列出） | registry.json / INDEX.md 未登记新卡 |
| `test_baseline_policy` / `test_baseline_ref` / `test_depth_rules` | 新卡缺 baseline 校验字段 / D 规则检查 |
| `test_evidence` ×2（warning / restore） | 新卡缺证据链元数据 |
| `skills/op-moe-topk-gating/tests/test_adapter` | 废弃卡里加了 `skillhub-gating` 变体，旧测试断言"无后端时抛错"不再成立 |
| `test_iterate_fixes::timeout` | **HEAD 上就红**（已用 git stash 交叉验证，与本次无关） |

**为什么没修**：`card_sync.py` 会写 `skills/**`、`op-atlas/**`、`registry.json`
（本 cron 明令不动 skills；且登记会让 D4 4→5，属计分变更）。**需要业主一句话授权**：
跑 `python3 -I scripts/card_sync.py --card moe-gating-curated` 即可同时消掉这些红
并把 curated 计入 D4；否则只能回退 curated 卡的采纳。
