# ARCHITECTURE-COORDINATOR · 主干、协调者、上下游契约

> 2026-12-02。回答业主三个问题：
> ① 主干是不是 roofline → 选方向 → 优化 → 闭环？
> ② 要不要一个 coordinator 判定任务类型（AB / 消融 / ISA / 报告）？
> ③ coordinator 交给脚本，还是交给 Claude 判断？

---

## 0. 三个回答

| 问题 | 回答 |
|---|---|
| ① 主干理解对不对 | **完全对**。主干是 `roofline 分析 → 选方向 → 优化 → 测量 → 判定 → 归因 → 闭环`，在**引擎里** |
| ② 要不要 coordinator | **要**。但**不是新建文件**——它就是 `nextstep.py` 的扩展（现在只判 7 类，要扩到 12 类）|
| ③ 交给脚本还是 Claude | **必须交给脚本。这条有硬证据，见 §2** |

---

## 1. 主干：你说的是对的，而且它已经存在

```
┌─────────────────── 主干（引擎内，agent 不能绕过）───────────────────┐
│                                                                      │
│  ① 分析         ② 选方向        ③ 优化          ④ 测量        ⑤ 闭环 │
│  derive.py  →  candidates  →  实现变体   →  loop.py run  →  判定    │
│  roofline.json   direction     impl/variant   runs/loop      ↓      │
│       ↑                                                      │      │
│       └────────── 还有空间 → 回到 ①/② ──────────────────────┘      │
│                                                                      │
└──────────────────────────────────────────────────────────────────────┘
                              │
                    agent 只在 ③ 是主体（写实现）
                    ①②④⑤ 都是引擎给判据/给命令/做判定
```

**主干已经是这样了。** 缺的不是主干，是**在每个岔路口告诉 agent 走哪条**——那就是 coordinator。

---

## 2. coordinator 必须是脚本，不能交给 Claude

### 硬证据（引擎自己的代码里就写着）

`scripts/coordinate.py` 的 docstring，2026-11-28 写的：

> 「我们一直假设『把 loop.py 写进 CLAUDE.md + 加一条 hook，agent 就会用』。
> 实测相反：C 臂收到的是『本插件强制』+ 五条硬规则，它照做的是——
> #2 Build GPU-event benchmark with L2 flush
> #3 Run measurement and write bench_std.json ← **自己出数**
> #4 Run loop.py on the card ← **引擎在最后，打卡**
> 也就是说 **agent 自己当了协调者**：它建任务清单、自己排序、把引擎排到第四位。」
>
> 「结论：**协调者必须在 agent 外面。**」

### 今天的证据（4 天后，同一件事）

C 臂 12-02 会话：跑 `status` → 看到「待做 7 / 共记录 0」→ 自己写 bench → 自己出数 → 引擎没跑过一次。
opt 子 agent：手写 7 个脚本、跑十几组实验、**引擎参与度 0**。

### 为什么不能交给 Claude

| 交给 Claude 会怎样 | 交给脚本会怎样 |
|---|---|
| 它自己排序，把引擎排后面 | 顺序是代码定死的 |
| 它判断"这一步不需要"，跳过 | 前提门不满足就进不去 |
| 换个模型/换一天行为会变 | 可复现 |
| 事后无法审计它为什么这么选 | `{action, why, cmd}` 全落盘 |

**→ 把 coordinator 交给 Claude，等于把今天踩的坑制度化。**

---

## 3. coordinator 的设计：artifact 驱动的状态机

### 核心思想（这就是你说的"上下游关联"）

> **每个 task_type 声明三件事：消费哪个产物 / 跑什么命令 / 产出哪个产物。**
>
> 判定规则只有两条：
> 1. **上游产物不存在 → 该 task 不可达**（不能跳步）
> 2. **下游产物已存在且有效 → 该 task 已完成**（不重复做）

**这样"每个脚本要有上下游关联"就变成可机检的了**——不是文档约定，是代码断言。

### 完整 task_type 表（12 类）

| # | task_type | 上游产物（消费）| 命令 | 下游产物（产出）|
|---|---|---|---|---|
| 1 | `card` | `task.md` + `reference.py` | `op_bootstrap.py` | 卡骨架（6 件套）|
| 2 | `analyze` | 卡 + `shapes.yaml` | `derive.py` | **`roofline.json`**（binding/layer/ceiling）|
| 3 | `direction` | `roofline.json` | `check_means` + 写 `candidates.yaml` | `candidates.yaml` 里一条 direction |
| 4 | `implement` | `candidates.yaml` 里 `forge: manual` 的候选 | `variant_forge`（Triton）/ agent 手写（HIP）| **`impl.py`** / variant |
| 5 | `ab_test` | `impl.py` + variant 已注册 | **`loop.py run`** | **`runs/loop/*.jsonl`** |
| 6 | `ablate` | 有冠军记录（ACCEPTED）| `loop.py ablate` | `attribution`（哪个改动真有效）|
| 7 | `isa` | 声称了 low-level 优化 | `isa_probe.py` | ISA 证据（优化真进指令了吗）|
| 8 | `paired` | 冠军与上代差异在噪声内 | `loop.py paired` | 四轮确认记录 |
| 9 | `claim` | `runs/loop` 记录 | `loop.py claim` | PASS / FAIL（五项）|
| 10 | `promote` | claim PASS 且更快 | `loop.py promote` | `base.json` + `baseline_history` |
| 11 | `deliver` | 冠军已定 | `loop.py run --bench-std --report` | **`bench_std.json` + `report.md`** |
| 12 | `sediment` | 有冠军 | `distill_knowledge.py` | **`knowledge/best_known.json`** |
| — | `stop` | 贴地板 / 无候选 / 预算尽 | — | — |

### 判定顺序（不可乱）

```
stop 检查 ──► card 检查 ──► analyze 检查 ──► （下面按产物缺失顺序走）
  ① 缺 roofline.json        → analyze
  ② roofline 有但 layer=measured/unknown → 回去补分析（禁止往下走）
  ③ 缺 direction           → direction
  ④ 有 direction 但缺 impl  → implement
  ⑤ 有 impl 但缺 run 记录   → ab_test
  ⑥ 有冠军但缺归因          → ablate / isa
  ⑦ 冠军差异在噪声内        → paired
  ⑧ 有记录但 claim 没过     → claim
  ⑨ claim 过但没晋升        → promote
  ⑩ 有冠军但缺交付物        → deliver
  ⑪ 有交付物但缺 knowledge  → sediment
  ⑫ 都齐了                  → 回到 ①（看看还有没有空间）
```

**关键**：`stop` 和 `analyze` 是两个硬闸门——
- `stop` 在最前面（省时间）
- `analyze` 在中间（`layer=unknown` 时**禁止往下走**，这是 hygon「roofline null 是未知、预算不是结论」那条）

---

## 4. 现状 vs 目标

### 现在 `nextstep.py` 能判 7 类

```
report / run / implement / explore / baseline / stop / fix
```

映射到 12 类表：

| 已有 action | 对应 task_type | 缺什么 |
|---|---|---|
| `run` | ab_test ✅ | — |
| `implement` | implement ✅ | — |
| `explore` | direction（部分）| 它只在队列空时触发，不读 roofline |
| `baseline` | ab_test（首轮）| — |
| `report` | deliver（部分）| 只催 report.md，不管 bench_std |
| `stop` | stop ✅ | — |
| `fix` | （异常分支）| — |
| — | **`card`** | ❌ 缺 |
| — | **`analyze`** | ❌ 缺（最上游的一环！）|
| — | **`ablate`** | ❌ 缺 |
| — | **`isa`** | ❌ 缺 |
| — | **`paired`** | ❌ 缺 |
| — | **`claim`** | ❌ 缺 |
| — | **`promote`** | ❌ 缺 |
| — | **`sediment`** | ❌ 缺 |

**→ 缺 8 类，其中 `analyze` 是主干第一环，目前完全没进 nextstep。**

### 为什么现在会"乱"

因为 `nextstep.py` 只判 7 类，剩下的 5 类（ablate/isa/paired/claim/promote/sediment）
**没有协调者，只能靠 agent 自己想起来**。而 agent 想不起来——所以：
- opt 跑了实验但没做 ablate（不知道有）
- opt 拿到了 −4.52% 但没 claim/promote（账本里 0 条）
- C 臂根本没进 analyze 这一环（自己啃源码）

---

## 5. 建议的落地（三步，每步可验）

### 第 1 步：`nextstep.py` 扩成 12 类判定器（核心，1 天）

不改文件位置、不改名字。把 `plan_next()` 的判定顺序换成上面 §3 的 12 步。
每类返回：

```python
{
  "task_type": "ablate",
  "why": "冠军 e6 已定，但还没有归因：不知道 gate BK256 和去 clone 各占多少",
  "cmd": "python3 -I .../loop.py -C <卡> ablate --champion e6",
  "upstream": ["runs/loop/20261202.jsonl"],
  "downstream": ["attribution.json"],
  "blocked_by": [],
}
```

**验收**：对 moe 卡跑 `next`，应输出 `task_type=analyze`（因为缺 roofline.json）或
`ablate`（如果已跑到那一步），**不再是笼统的 `run`**。

### 第 2 步：上下游断言进 `run`（半天）

`loop.py run` 前置检查：该 task 的 `upstream` 产物必须存在。
例：`ab_test` 的 upstream 是 `impl.py` + variant 已注册 → 不满足就拒绝，并打印该走哪一步。

**验收**：故意删掉 `impl.py` 跑 `run` → 报"upstream 缺失：先 implement"，不是报别的。

### 第 3 步：`loop.py do` 一条命令（可选，1 天）

```bash
loop.py -C <卡> do            # 判定 + 执行一步
loop.py -C <卡> do --dry-run  # 只看判定不执行
```

内部就是 `plan_next()` → 拿 cmd → subprocess 执行。
**这就是"彻底收口"**：agent 只需要记 `loop.py do`，连 `run`/`claim`/`ablate` 都不用记。

---

## 6. 回答你的两个理解

### 「主干在引擎里，roofline→选方向→优化→闭环」——**对，而且已经是这样**

### 「每个文件脚本都需要有上下游关联」——**对，而且这是本轮最该补的**

现在的问题不是"没有上下游"，是**上下游只存在于人的脑子里和零散文档里**，
没有一处代码断言它。

**`nextstep.py` 扩成 12 类 + 每类声明 upstream/downstream，就把这个关联变成机器可检的。**

---

## 7. 一句话

> **主干你是对的。coordinator 要，但它不是新文件——是 `nextstep.py` 从 7 类扩到 12 类，
> 并给每类声明「消费什么产物 / 产出什么产物」。**
>
> **coordinator 绝不能交给 Claude**：引擎自己的代码里就写着
> 「协调者必须在 agent 外面」，而今天 C 臂和 opt 又用行为证明了一遍。
