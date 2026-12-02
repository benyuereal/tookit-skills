# PLAN-AUTONOMY · 让 tookit-skills 自己形成优化闭环

> 2026-12-02。起因：三臂实测里 C 臂（我们的 skills）会做 roofline 分析、会写探针、
> 会量出机会在哪，但**分析完就散**。本文件定位断点、给改动清单。

---

## 0. 结论先行

**C 不是"没有自主优化能力"，是引擎在起跑时对它说了错话。**

C 起跑第 3 分钟（04:04:02）跑 `loop.py status`，引擎回的是：

```
候选      待做 7 / 拟做 0 / 已判死 0 / 停滞可作父代 0 / 共记录 0 条
下一步    跑实验 —— 还没有任何可 claim 的实测，而这条候选的变体已经实现
          —— 直接跑它，第一条记录就是基线
命令      ... run baseline-ref --bench-std results/bench_std.json --report report.md
```

而同一张卡在仓库里**有 26 条实测记录、`impl-a` 已实测 0.1824 ms**（比 C 最终交付的
0.1872 还快 2.6%）。

C 无视了这个建议（它是对的——`baseline-ref` 是慢参考实现，不是要交付的东西），
转而自己啃 4382 行 `loop.py` 源码啃了 10 分钟。

**所以补的方向不是"教 agent 更努力"，是让引擎别再瞎，并把「分析」变成唯一能前进的边。**

---

## 1. 三个断点（按证据强度排）

### 断点 1：引擎看不见卡的历史（最硬，有原文）

| | 引擎以为 | 真相 |
|---|---|---|
| 记录数 | 0 条 | 26 条（`runs/loop/20261201.jsonl` + `20261202.jsonl`）|
| 已知最好 | 无 | `impl-a` 0.1824 ms @ pub-2048 |
| 建议 | "先跑 baseline-ref 建立基线" | 应该直接压 0.1824 |

根因在 `toolkit-opbench/harness/arms/c.py:194`：

```python
shutil.copytree(SKILL_ROOT, dst,
    ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc", "runs",
                                ".artifacts"),   # 引擎运行账本：拷进去会让 C 臂凭空有 loop 证据
    symlinks=True)
```

这个排除对**证据**是对的（不让臂白拿 loop 证据），但它顺手把**知识**也删了。
引擎的整个状态机（7 个候选、六道门、`enumerate`/`queue`/`impl-broken`/
`direction-refuted`/`stalled`/`verify`/`promote`）是完整的，但建立在
「这张卡是全新的」这个错误前提上 —— **于是它给出的建议比 agent 自己的判断还差。**

### 断点 2：分析没有落点

C 交付之后（12:29–12:38）跑了 6 个探针：launch 开销、GEMM 峰值、tile config sweep、
padding waste、kernel breakdown。得到了一堆结论，但是：

| 产物 | 交付后有没有动 |
|---|---|
| `impl.py` | 没有（mtime 停在 12:23）|
| `candidates.yaml` | 没有新增一条 |
| `runs/loop/*.jsonl` | 没有新增（停在 4 条）|
| `report.md` | 根本没有 |

引擎里有 `candidates.yaml`（`direction` + `expect`）、有 `enumerate`（攻击面清单）、
有 `advance --forge`（出题/生成变体），但**没有任何一步要求「你刚测出来的东西必须变成候选」。**
探针脚本写进 `scratch/` 就结束了。

### 断点 3：顺序把时间用光了

CLAUDE.md 说「前 60% 预算交付 `bench_std.json`，之后才优化」。
C 25.5 分钟交付（略超 24 分钟），剩 14 分钟。
一个完整循环（改代码 + `run` + 判定）≈ 3–5 分钟 —— **够 3 轮，如果它一开始就在循环里。**

而 `_keep_better`（e42b373）已经保证了「更慢的结果覆盖不掉交付物」，
**所以"交付"根本不需要一个独立阶段**：每轮 `run` 都带 `--deliver`，交付永远是当前最好的一次。

---

## 2. 外部参考仓库给的答案

研究 `yuguo-Jack/cuda-optimized-skill`（102 个文件全读）后的核心结论：

> **它的闭环不是靠"更强的提示"，而是靠"引擎只提供一条前进边，且那条边要求代码文件"。**

四条可直接借的机制：

| 机制 | 出处 | 要点 |
|---|---|---|
| 每个子命令吐 `next_step` | `scripts/orchestrate.py:268-280,297-308` | 点名要写哪个文件 + **可直接复制的下一条命令**（含真实 run_dir/iter 号）|
| 空槽预建 | `scripts/orchestrate.py:119-122,134-135` | `branches/b1..bK` 目录由脚本先建好，agent 打开就看到 K 个待填 |
| 缺产物 = 死路 | `orchestrate.py:324-327` + `branch_explore.py:197` | 缺 `methods.json`/kernel → 非零退出 + 写 `stop.json` |
| 硬门只加在机器可读物 | 全仓 grep：`analysis.md` 无任何脚本校验 | prose 不可校验就别当门；把推理压进有 schema 的 `methods.json` |

**必须避开的一条**：他们「任意一步失败就终止整个 run」，和我们「迭代下限/失败也要记账」冲突。
抄「缺产物不能前进」，**不要抄「缺产物就终止」** —— 改成「记一次 blocked 迭代 + 给下一条 next_action」。

---

## 3. 七条改动（按投入产出排序）

### D1 · 知识 / 证据分离 ★★★（解决断点 1）

- 卡新增 `knowledge/best_known.json`：每形状的最好成绩 + 五元组 + 来源 tag。
- `arms/c.py` 拷贝时**带 `knowledge/`、仍排除 `runs/`**。
- `loop.py status/next` 读 knowledge：显示「已知最好 X ms（来源 Y），距离目标还差 Z」，
  并按「离目标最近的方向」排候选，而不是按卡内序号。
- `harness` 的 loop-evidence 门**只认 `runs/`**，所以不会因为 knowledge 而白判 PASS。
- **不变量**：`knowledge/` 里的数一律标 `"source": "card-authored"`，
  和本轮 `runs/` 产生的记录在报告里分开列。

### D2 · 每个子命令吐 `next_action` ★★★（解决断点 2）

`loop.py run/record/claim/next/advance` 的 `--json` 输出统一加：

```json
"next_action": {
  "stage": "measure | roofline | direction | implement | verify | report | done",
  "why": "一句话",
  "required_artifacts": ["candidates.yaml#新条目", "impl.py diff"],
  "command": "可直接复制的一条命令"
}
```

状态机由「当前卡 + 账本 + 工作目录里有什么文件」推出来，例如：
- 刚跑完 `run` 但 `candidates.yaml` 没新增 && `scratch/` 有新文件 →
  `stage=direction`，`why="你测了但没把它变成候选"`, command = `loop.py hypothesis add ...`
- 有候选但 `impl.py` 没变 → `stage=implement`
- `impl.py` 变了但没跑 → `stage=measure`

### D3 · 唯一前进边要求代码产物 ★★（解决断点 2）

新增 `loop.py advance`：缺「候选 + 实现 diff + 一次 `run` 记录」任一 → `blocked.json`
+ 非零退出（**但不终止 run**，记一次失败迭代，和迭代下限一致）。

### D4 · 分析必须落成机器可读的候选 ★★

`candidates.yaml` 每条补三个字段（都有默认值，不破坏旧卡）：
- `priority`（1 最高）
- `expected_metric_shift`（可判真假的预测，例如 `gate_us: -30%`）
- `evidence_ref`（指向探针输出文件）

新增 `loop.py hypothesis add --direction <攻击面> --expect <预测> --evidence <文件>`，
把 `scratch/` 里的探针结论固化进 `candidates.yaml`。

### D5 · 交付是副产物，不是阶段 ★★★（解决断点 3）

- CLAUDE.md 改成：「任何时刻 `bench_std.json` 都必须是当前最好的。所以你随时可以停，
  **但不要为了交付而停**。40 分钟至少跑 3 轮。」
- 卡和 `next` 建议的默认命令一律带 `--deliver`（`_keep_better` 已保证只有更快才覆盖）。

### D6 · 早停需要正向证据 ★

`loop.py advance --stop` 必须带：`floor.json` 三轴 gap 全非 null 且全 < 阈值 + 有 workload model。
否则只能继续。（对标 `roofline.py:289-309`：`near_peak` 不许拿"我觉得到顶了"当理由。）

### D7 · 噪声阈值卡级可配 + 措辞诚实 ★

- `candidates.yaml` 加 `noise_pct`（默认沿用现在的 3×MAD 逻辑）。
- 报告里所有"显著/不显著"必须标注「这是**重复性门**，不是统计显著性」。
  （对标 `paired_measurement.py:104` 和 `hcu-workflow-contract.md:94` 的自律。）

---

## 4. 今天的附带产出：三个引擎 bug（已修，`4cff525`）

都是从 C 臂真实 trace 里看出来的，不是猜的：

| bug | 症状 | 影响 |
|---|---|---|
| `--rounds` 被卡的 `bench_args` 静默覆盖 | CLI 传 8，卡里写 3，跑成 3 轮 → iters=21 | **直接导致 C 第一次交付被迭代下限门拒收** |
| `cmd_claim` 里 `card` 未定义 | `✗ 数字五元组完整 缺：name 'card' is not defined` | 五元组检查永远抛异常 → 每个 claim 都报缺五元组，即使交付物是齐的 |
| `run` 不带 `--bench-std` 时 `_doc` 未赋值 | `UnboundLocalError` | 数测出来了、账本没有，等于白跑 |

---

## 5. 建议顺序

1. **D1 + D2 + D5** 一起做（一天内能端到端验：起跑 → 引擎说出正确的最好成绩 →
   分析落成候选 → 每轮都带着交付物）
2. **D4 + D3**（需要新子命令，D2 的状态机是它们的前置）
3. **D6 + D7**（口径类，最后做）

验收标准：同一张卡、同一个 budget，C 臂的账本里**出现 ≥3 条不同 direction 的记录**，
且交付物不是第 1 轮的结果 —— 那才叫闭环。