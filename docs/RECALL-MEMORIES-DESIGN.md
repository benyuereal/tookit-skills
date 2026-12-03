# Agent Memory 检索工具设计（recall_memories）

> **业主需求**（原话）：
> 「把 48 个 agent memory 接进 BRIEF 做一个工具多好，可以被查到」
> 「每次进行 loop 循环引擎的时候需要把**最近的相关的** agent memory 查到，这样才好做决策、指导踩了哪些坑」
> 「包括上下文结构化的信息也需要带上。不过以上信息**都不需要太大，防止信息过载**」
> 「48 个 agent memory 可能对当前算子优化有用的、被搜到的**就只有那么几个**」

---

## 0. 核心设计原则

| 原则 | 含义 |
|---|---|
| **按需检索，不塞全量** | 48 个 memory → 每次只取 **top 3–5 条**相关 |
| **相关性优先** | 按「当前卡/当前瓶颈/当前候选」的关键词匹配，不是按时间 |
| **总量硬上限** | 注入 prompt 的 memory 部分 **≤15 行 / ≤800 字节** |
| **每条 ≤2 行** | 一行结论 + 一行来源 |
| **标注可信度** | agent 自述 ≠ 实测验证，必须标 `[agent-memory,未验证]` |
| **可查可复核** | 每条带 `文件:行号`，能追到原文 |

---

## 1. 数据源

### 位置
```
~/.claude/projects/*<card-slug>*/memory/*.md     # 该卡相关的
~/.claude/projects/*/memory/*.md                 # 全局（跨卡）
```

**实测现状**：48 个 memory 文件，分布在 48 个项目目录下（每个 attempt 一个）。

### 结构（**已确认可用**）
```yaml
---
name: <kebab-case-id>
description: "<一句话结论，含关键数字>"
metadata:
  node_type: memory
  type: project
  originSessionId: <uuid>
  modified: 2026-11-29T17:11:52.061Z
---

<正文：实测条件、数字、结论>
```

### 索引
`memory/MEMORY.md` 是人工索引：
```markdown
- [MoE gating is launch-bound](moe-gating-...md) — M=1→8192 is flat at ~22 µs
```

---

## 2. 检索算法

### 输入
```python
query = {
    "card": "op-moe-layer-l1",
    "binding": "occupancy",                    # from roofline.json
    "bound": "mixed",
    "keywords": ["vgpr", "lds", "occupancy"],  # from pmc_crosscheck / 候选
    "action_class": "reduce-bytes",            # from candidates.yaml
    "recent_failed": ["compute.launch_config_wave64", ...],  # from strategy_memory
}
```

### 打分（**简单可解释，不用 embedding**）

```python
def score(memory, query) -> float:
    s = 0.0
    text = (memory.description + " " + memory.body).lower()

    # ① 关键词命中（权重最高）
    for kw in query["keywords"]:
        if kw.lower() in text:
            s += 3.0
        if kw.lower() in memory.description.lower():   # description 命中加倍
            s += 2.0

    # ② binding 命中
    if query["binding"] and query["binding"] in text:
        s += 4.0

    # ③ 卡名命中（同一张卡的经验最相关）
    if query["card"] in text:
        s += 5.0

    # ④ 同族卡（op-moe-* 互相相关）
    family = query["card"].rsplit("-", 1)[0]
    if family in text:
        s += 2.0

    # ⑤ 时间衰减（30 天内不衰减，之后线性降）
    days = (now - memory.modified).days
    if days > 30:
        s *= max(0.3, 1.0 - (days - 30) / 90)

    # ⑥ 已失败方案负相关（避免重复推荐已死的坑）
    for f in query["recent_failed"]:
        if f in text:
            s += 1.0     # 不是排除，是提示「这条更相关」
    return s
```

### 选 top-N
- **默认 N=4**（业主说"就那么几个"）
- 阈值：`score >= 5.0` 才入选（**宁少勿多**）
- 同分按 `modified` 降序

---

## 3. 输出格式（**硬上限 15 行**）

### 注入 prompt 的形态
```markdown
## 相关经验（agent 自述，未验证 —— 只作线索，别当结论）

- **[launch-bound]** 同一 tiny kernel 同口径实测，三次跑出 21/31/39 µs → **floor 比值只能同批比**（`memory/launch-bound-floor-reads-differ-across-runs.md`）
- **[launch-bound]** MoE top-k gating M=1→8192 全程 ~22 µs → **瓶颈是固定 dispatch，不是算力**（`memory/moe-gating-is-launch-bound-not-compute-bound.md`）
- **[launch]** Triton `kernel[grid]()` 53 µs vs 预绑定 19 µs → **按 shape 缓存 launcher，别按 data_ptr**（`memory/triton-prebound-launcher-34us.md`）

（共 3 条；来源 `~/.claude/projects/*/memory/`）
```

**每条固定 1 行**（超长截断），总共 ≤15 行。

### `--json` 形态（给工具链用）
```json
{
  "ok": true,
  "n_matched": 3,
  "n_total": 48,
  "memories": [
    {"name": "...", "description": "...", "score": 12.5,
     "modified": "...", "path": "...", "verified": false}
  ]
}
```

---

## 4. 接线（三处，按优先级）

### ① `scripts/recall_memories.py`（新，核心工具）
```bash
python3 -I scripts/recall_memories.py --card <卡> [--binding X] [--keywords a,b,c] \
    [--top 4] [--max-bytes 800] [--json]
```

### ② `brief.py` 加一个 `memories` 段（**auto 区，机器维护**）
```markdown
<!-- auto:begin memories -->
## 相关经验（agent 自述，未验证）
- ...（top 3，每条 1 行）
<!-- auto:end memories -->
```
**BRIEF 从 73 行 → 最多 80 行**（硬上限不变，超出就减其他段）。

### ③ 状态机的 `ANALYZING` 节点注入
```python
def _node_analyzing(ctx):
    prompt = render_prompt(...)
    prompt += "\n\n" + recall_memories.inject(ctx.card, ctx.binding, ctx.keywords)
    ctx.plan_md = ctx.backend.run_agent(prompt)
```

**为什么放 ANALYZING 而不是 PROFILING**：
- `PROFILING` 是硬计算，LLM 不参与，注入 memory 没用
- `ANALYZING` 是 LLM 定方向的地方 —— **正是「该不该踩这个坑」的决策点**

---

## 5. 为什么这是对的（业主三条需求的对应）

| 业主需求 | 实现 |
|---|---|
| 「做一个工具，可以被查到」| `recall_memories.py` CLI + `--json` |
| 「每次 loop 时查**最近相关的**」| 按 card/binding/keywords 打分，不按时间全取 |
| 「指导踩了哪些坑」| memory 主体就是「踩坑结论」，如「launch-bound 数字跨 run 不可比」|
| 「上下文结构化信息也带上」| 状态机的 `state.json` 注入 prompt（第几步/上轮结果/失败方案）|
| 「不需要太大，防信息过载」| **硬上限 15 行 / 800 字节 / top 4** |
| 「只有那么几个有用」| 阈值 `score >= 5.0`，宁少勿多 |

---

## 6. 与现有 `recall.py` 的关系

| | `recall.py`（已有）| `recall_memories.py`（新）|
|---|---|---|
| 读什么 | `memory/ledger.jsonl`（105 行）| `~/.claude/projects/*/memory/*.md`（48 个）|
| 索引方式 | 按 `(bound, signal)` / `card` 过滤 | 按**关键词打分** |
| 用途 | 跨卡检索历史实验 | **注入 prompt 给当前任务参考** |
| 谁调 | 没人（死代码）| 状态机 ANALYZING / brief.py |

**不合并**：两者数据源和用途不同。但新工具可以复用 `recall.py` 的 `citation_of` 格式。

---

## 7. 风险与对策

| 风险 | 对策 |
|---|---|
| **memory 内容可能有错**（agent 自述，未验证）| 每条标 `[agent-memory,未验证]`；注入时加免责声明 |
| **memory 过时**（代码变了）| 时间衰减 + 标注 `modified` 日期 |
| **检索不准**（关键词匹配弱）| 先做简单版，用真卡验证 top 4 是否相关；不准再考虑 embedding |
| **信息过载** | 硬上限 15 行 / 800 字节，超了截断 |
| **跨卡污染**（其他算子经验）| 卡名命中加权最高；非同族卡降权 |

---

## 8. 验收（**必须用真卡验相关性**）

1. **对 `op-moe-layer-l1`**：`--top 4` → 输出应包含 `launch-bound` / `vgpr` / `lds` 相关条目
2. **对 `op-gemm-bf16`**（不同算子）：输出应**不同于**上面（证明按卡检索）
3. **人工阅读**：top 4 里 ≥3 条与当前瓶颈（occupancy/vgpr）相关
4. **字节上限**：`--max-bytes 800` → 输出 ≤800 字节
5. **`--json` 可解析**
6. **注入 BRIEF 后**：BRIEF 仍 ≤80 行

---

## 9. 不做的事

| 不做 | 为什么 |
|---|---|
| ❌ embedding / 向量库 | 48 条规模用关键词够了，加向量是过度设计 |
| ❌ 全量塞进 BRIEF | 业主明确说"只有那么几个" |
| ❌ 自动验证 memory 内容 | 那是另一个问题（memory 是线索不是结论）|
| ❌ 改 memory 文件 | 那是 agent 的资产，只读 |

---

**版本**：v1 / 2026-12-03 17:00
**下一步**：开 agent 实现 §4 的三处接线
