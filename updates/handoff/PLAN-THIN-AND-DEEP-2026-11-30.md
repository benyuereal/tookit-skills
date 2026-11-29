# 方案 · 让引擎「轻薄」又「深」· 2026-11-30

> 业主裁定：**薄和深不是二选一，薄是深在固定预算下的唯一实现方式。**
> 本文件是给 work 会话的执行规格。每一条都带可机器检查的验收。

---

## §0 诊断：为什么现在"又重又深不了"

### 0.1 三臂给的硬数据（2026-11-29，moe-gating 这题）

| 臂 | tool_use | Read | 只读类 Bash | loop.py 调用 | 耗时 | 结果 |
|---|---|---|---|---|---|---|
| **D（SkillHub）** | **377** | **5** | **71** | **0** | 4518s | **0.0093**，report 240 行 |
| A（裸CC） | 820 | 12 | 201 | 0 | 4983s | 0.0222 |
| **C（我们）** | **1059** | **55** | **307** | **59** | **5400s 超时** | 0.0443，**无 report** |

**C 的动作里只有 ~13% 是"写"（Write 97 + Edit 41），其余 87% 在"读 / 查 / 走流程"。**

### 0.2 根因：三个"重"

| 重在哪 | 量化 |
|---|---|
| **知识层重** | 19 张卡 SKILL.md 共 **2452 行** + 6 篇 references；agent 一进就通读（C 读了 55 次） |
| **流程重** | 一次正式测量要过**六道门** + 记账 + `claim` 五项；C 调了 **59 次** `loop.py` |
| **输出重** | 命令输出是人类中文表格，agent 要解析 |

### 0.3 后果：深不了

固定 90 分钟预算下：

```
每轮 ~1059 动作 → 只够 1 轮 + 探索 → 深不了
每轮 ~300 动作 → 能跑 3–4 轮 → 才谈得上"迭代"
```

**而我们的 `iterate` 至今最多跑过 3 轮、1 张卡、1 次 KEEP。**

---

## §1 铁律：薄什么、绝不薄什么

| 该薄的（流程税） | 绝对不能薄的（纪律） |
|---|---|
| 59 次 `loop.py` 调用的附带开销 | **CUDA event 计时**（不用 wall clock） |
| 通读 19 张卡 + 引擎文档 | **L2 flush + warmup** |
| 六道门每道都打印、都读一遍 | **`claim` 五项**（数字可信） |
| 每轮都写完整 report | **账本可复现**（记录里有 command/impl/env） |

**D 臂就是范例**：它用 **30 行脚本**承载了完整测量纪律
（`bench_lib.py` docstring：event-only / L2 flush / median+min）。
**薄的是流程，不是纪律。**

---

## §2 薄：三层减负

### L1（最关键）`loop.py probe` —— 一条命令出数，不走门禁

**现在的路**：改 `candidates.yaml` → 改 `_common.py` → `loop.py run`（六道门）→ 读输出 → 判 → 记账 → `claim`。
**要的路**：

```bash
python3 -I Plugins/ops/engine/loop.py -C <卡> probe \
    --variants a,b,c --shape s0 --json
```

**语义（与 `run` 的区别，必须写进 docstring）**：

| | `run`（正式测量） | `probe`（探索） |
|---|---|---|
| 进账本 | ✅ | **❌ 不进**（或进独立 `runs/probe/`） |
| 走六道门 | ✅ | **❌ 不走** |
| 可 claim | ✅ | **❌ 永不**（输出里带 `"claimable": false`） |
| 用途 | 要下结论/进报告 | **探索、选型、试参数** |
| 单次耗时 | 数十秒 + 流程 | **一次 bench，秒级** |

**输出契约**：

```json
{
  "card": "op-fused-add-rmsnorm",
  "shape": "prefill-8k",
  "measure_mode": "event_isolated",
  "claimable": false,
  "note": "probe 数字只用于探索；要下结论请用 run + claim",
  "variants": [
    {"name": "fa-rms-mr2", "ms": 0.1603, "mad": 0.0012, "iters": 33},
    {"name": "fa-rms-mr8", "ms": 0.1443, "mad": 0.0009, "iters": 33}
  ],
  "floor_us": 116.4
}
```

**验收**：

```bash
python3 -I Plugins/ops/engine/loop.py -C <卡> probe --variants <a>,<b> --shape <s> --json | \
  python3 -c "import json,sys;d=json.load(sys.stdin);assert d['claimable'] is False;print(len(d['variants']))"
# 期望：rc=0，且不产生新的 runs/loop/*.jsonl
```

---

### L2 卡内 `INDEX.md` —— 按需索引，禁止通读

每张卡加一份 **≤ 20 行** 的 `INDEX.md`：

```markdown
# op-fused-add-rmsnorm · 索引（agent 只读这一页）

## 只需要看这 3 个文件
- `_common.py` —— 变体注册 + get_runner
- `bench/ab.py` —— 测量适配器
- `shapes.yaml` —— 形状档位

## 3 条判据
- 口径：`event_isolated`；L2 flush 32 MiB；warmup 10
- 地板：116.4 µs（来源 `floor.py`，三层口径见 floor 卡）
- 验收：`claim` 五项全过

## 不要读
`ledger.md` / `runs/` / 其它卡 / `references/` —— 引擎会处理，读了浪费时间。
```

**生成方式**：`scripts/gen_card_index.py`（从卡的 candidates/shapes/contract 自动生成 + 手写补充），
**并在 `op-bootstrap` 里给新卡也生成一份**。

**验收**：

```bash
ls Plugins/ops/skills/*/INDEX.md | wc -l          # ≥ 卡数
python3 -I scripts/gen_card_index.py --check      # 全部在同步状态，rc=0
# 效果：agent 的 Read 动作数应从 55 → ≤10（下次三臂实测）
```

---

### L3 输出默认机器可读

- **所有命令默认 `--json`**，人读走 `--human`（或 `--md`）
- `next` / `status` / `claim` / `probe` 优先
- 理由：agent 不该花动作解析中文表格；人也随时可以 `--human`

**验收**：

```bash
for c in next status claim; do
  python3 -I Plugins/ops/engine/loop.py -C <卡> $c --json | python3 -m json.tool > /dev/null && echo "$c ok"
done
```

---

## §3 深：三条

### D1 `iterate` 默认 8 轮（不是必填、不是 3）

```python
it.add_argument("--max-rounds", type=int, default=8, metavar="N", ...)
```

**为什么**：目标是"连续 8 轮无人工介入"。默认值就是目标值，别让人每次记。
**同时**：`--max-rounds 0` = 跑到 plateau 为止（由噪声底/NO_WORK 停）。

**验收**：

```bash
grep -n 'default=8' Plugins/ops/engine/iterate.py | head -2
```

---

### D2 每轮的 prompt 只装"一件事"（任务拆小）

**现在**：prompt 说"实现候选 X" —— 可能包含编译、注册、验证、写文档，太大。
**要的**：

```markdown
# 本轮唯一任务（做完就停）

把一个变体名注册进 `<卡>/_common.py` 并让它可跑：

- 变体名：`fa-rms-mr16`
- 做法：复制 `kernels/fa-rms-reg-mr.hip` → `fa-rms-mr16.hip`，`-DBLOCK_ROWS=16` 编译，
  在 `HIP_VARIANTS` 加一行
- **不要测性能、不要写 report、不要改别的变体**

做完在最后一行输出：`DONE: <一句话>`
```

**实现**：新增 `engine/task_split.py`

```python
def next_task(card, round_no, records) -> dict:
    """把"下一个候选"拆成一件可 20 分钟做完的事。

    返回 {"kind": "implement"|"register"|"ablate"|"tune",
          "prompt_block": "<只装这一件事的 markdown>",
          "success_check": callable}
    """
```

**验收**：

```bash
python3 -I Plugins/ops/engine/task_split.py --card <卡> --json | python3 -c "
import json,sys;d=json.load(sys.stdin);assert d['kind'] and d['prompt_block'];print(d['kind'])"
# 且 prompt_block ≤ 25 行
```

---

### D3 `--task-kind ablate`：把 `ablate.py` 接进循环

```bash
orchestrator.py --real --card-rel <卡> --tag <冠军> --task-kind ablate --demo 2
```

**做什么**：
1. prompt 让 agent **逐项删掉冠军的一个方法**，各生成一个变体（`<champion>-no-<method>`）
2. 引擎用 `probe`（L1）快速测每个消融变体
3. 调 `scripts/ablate.py --card <卡> --spec <自动生成的 spec>` 算归因
4. 把 `attribution` 写进 `IterationRecord`

**为什么这是"深"**：三臂已经证明 **这道题考归因**，D 臂用 25 个探针做了，我们一个现成工具都没用。

**验收**：

```bash
# 一次真跑（fake backend 即可先验）
python3 -I Plugins/ops/engine/orchestrator.py --demo 2 --task-kind ablate --out /tmp/ab.jsonl
python3 -c "
import json;rs=[json.loads(l) for l in open('/tmp/ab.jsonl')]
print('attribution 记录:', sum(1 for r in rs if r.get('attribution')))"
# 期望 ≥1
```

---

## §4 验收：一张表，全部可机器检查

| # | 指标 | 现状 | 目标 | 怎么测 |
|---|---|---|---|---|
| **T1** | 每轮 agent 动作数 | ~1059（三臂 C 臂） | **≤300** | 会话 jsonl 里 `tool_use` 计数 |
| **T2** | 90 分钟内能跑几轮 | 1 | **≥4** | `iterate` 日志 |
| **T3** | `probe` 单次耗时 | 不存在 | **≤30s** | `time loop.py probe` |
| **T4** | 卡 INDEX 覆盖率 | 0/19 | **19/19** | `ls */INDEX.md \| wc -l` |
| **T5** | 命令默认 JSON | 6/15 有 `--json` | **核心 8 个全有** | `--json` 逐条跑通 |
| **T6** | D4（≥3 轮 ledger 卡数） | 4 | **≥6** | `scorecard.py --json` |
| **T7** | 闭环四查 | 2/4 | **4/4** | `check_closed_loop.py` |

---

## §5 终极验证：**多轮迭代三臂测试**（唯一能证明"我们比 SkillHub 好"的实验）

**为什么必须做**：三臂测的是"单轮自由任务"—— 那**恰好是 SkillHub 的长处、我们机制没发挥的地方**。
我们的价值在"第 2 轮比第 1 轮好"，这件事一次都没测过。

### 5.1 设计

```
同一道题（建议 moe-gating-l1，它有明确的地板故事）
三臂 A / C / D 各跑 3 代（generation）：

  gen1: 从题面开始          → 结果 g1
  gen2: 把 g1 的最好实现放到起点，prompt 说"继续优化"  → g2
  gen3: 同样从 g2 最好起点开始 → g3

比：① g3 相对 g1 的提升幅度
    ② 每代消耗的动作数 / 时间
    ③ 交付物是否带引擎证据（generated_by）
```

**关键控制**：三臂的 gen2/gen3 prompt 完全一样（只说"继续优化"，不教方法）——
**只有自带闭环机制的那一臂能真正利用上一代结果。**

### 5.2 判据

| 指标 | 含义 | 期望 |
|---|---|---|
| **代际提升率** `g3/g1` | 迭代能力 | **C 臂应显著更高**（因为只有它有闭环） |
| **每代动作数** | 薄 | C 臂应逐代下降（熟练了） |
| **KEEP 率** | 判定可用性 | C 臂每代应有 KEEP/REJECT 的明确判定 |

### 5.3 如果 C 臂代际提升不比 D 高

**那就说明"自主迭代"这个卖点不成立**，必须承认，并回头查：
- 是 `iterate` 太重跑不满轮次？
- 还是"继续优化"这个任务对当前 agent 模型太难？

---

## §6 排期（建议）

| 步 | 内容 | 工作量 | 谁 |
|---|---|---|---|
| **1** | L1 `probe` + L2 `INDEX.md` 生成器 | 半天 | work |
| **2** | D2 任务拆小 + D1 默认 8 轮 | 半天 | work |
| **3** | D3 `--task-kind ablate` | 半天 | work |
| **4** | L3 核心命令 `--json` | 2 小时 | work |
| **5** | **多轮迭代三臂测试**（§5） | 一晚 | work 跑 + lead 验收 |

**先做 1、2 —— 它们直接决定"能不能跑满 8 轮"。**

---

## §7 明确不做

- ❌ **不砍测量纪律**（event 计时 / L2 flush / claim 五项 一律保留）
- ❌ **不让 `probe` 的数字进报告**（它 `claimable: false`，只用于探索）
- ❌ **不为了"薄"删掉账本**（可复现是底线）
- ❌ **不在 `iterate` 里塞进更多门禁**（现在是太重，不是太松）
- ❌ **不重构 `loop.py`**（业主已定调）

---

## §8 一句话

> **薄 = 把一次测量的固定成本从 1059 个动作压到 300 —— 这样 90 分钟才装得下 4 轮而不是 1 轮。**
> **深 = 每轮只做一件事、轮次默认 8、消融/归因接进循环。**
> **而"我们比 SkillHub 好吗"这个问题，只有 §5 的多轮三臂测试能回答 —— 因为那是唯一一个
> 我们有机制、它没有的维度。**
