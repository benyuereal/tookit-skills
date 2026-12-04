# PLAN-CONSOLIDATE · 入口收口方案

> 2026-12-02。回答业主：「怎么把入口收口？你的建议是收口吗？」
>
> **是，建议收口。但要精确两件事**：
> ① 收口 ≠ 删代码（业主明确：删除还需谨慎）；
> ② 收口要分**对 agent** 和**对代码**两个层面，混在一起会做错。

---

## 0. 先给结论

| 收口对象 | 现状 | 目标 | 手段 |
|---|---|---|---|
| **对 agent**（它要记几个命令）| 6 个编排器 + 70 个脚本，只被告知 2 个 | **1 个前门命令** | 前门输出 5 段，指向其余 |
| **对代码**（引擎内部谁说了算）| 6 个编排器，**5 个无人调用** | **1 主 + 5 标注状态** | 不删，标 `standalone` / `legacy` |

**不做的**：不删任何文件、不做大爆炸重构。

---

## 1. 现状数据（这条最关键）

逐个 grep 调用关系后：

| 编排器 | 行数 | 被谁调用 | CI 里跑吗 | 判定 |
|---|---|---|---|---|
| **`scripts/advance.py`** | 879 | `coordinate.py`、`check_means.py` | ✅ **CI=1** | **事实上的主编排** |
| `scripts/coordinate.py` | 462 | **无人** | ❌ 0 | 顶层 CLI，没人调 |
| `scripts/self_evolve.py` | 564 | **无人** | ❌ 0 | 顶层 CLI，没人调 |
| `engine/iterate.py` | 903 | **无人** | — | 无人调 |
| `engine/orchestrator.py` | 385 | 只被 `driver.py` 调 | — | |
| `engine/driver.py` | shim | 无人 | — | 兼容层 |

**→ 约 2300 行编排代码（coordinate + self_evolve + iterate + orchestrator）** 在当前链路里没有调用者。

**这不是"设计得太多"，是"改过几轮但从没删/标过旧入口"。**

### 而且这个问题早就被记录过

`advance.py` 的 docstring 自称「多轮编排的**唯一入口**」，但：
- `coordinate.py` 也是编排器，而且它 `import advance`（说明它认为 advance 是下层）
- `self_evolve.py` 也是编排器
- **三个都自认为/被当作入口，文档里没有任何一处说清谁是主**

---

## 2. 目标形态：一个前门 + 一个执行入口

```
                     ┌─────────────────────────────────┐
  agent 第一步 ─────► │  loop.py status                 │  只读前门
                     │  ① 现在什么状态                  │  （5 段，见下）
                     │  ② 下一步做什么（单步命令）       │
                     │  ③ 想跑多轮 → advance.py         │
                     │  ④ 当前场景该用的工具 3-5 条      │
                     │  ⑤ 卡的历史（knowledge）          │
                     └──────────────┬──────────────────┘
                                    │ agent 选一条
                    ┌───────────────┴───────────────┐
                    ▼                               ▼
        ┌────────────────────┐        ┌────────────────────────┐
        │ loop.py run/claim  │        │ advance.py             │
        │ 单步执行（六道门）  │◄───────│ 多轮编排（批跑/forge） │
        └────────────────────┘ 子进程  └────────────────────────┘
```

**为什么是"一个前门"而不是"一个命令包打天下"**：
- `status` 是**只读**的，agent 一定会先跑它（成本低、不占卡）
- `advance` 是**会写、会占卡**的，不适合做第一步
- 但 **agent 需要知道的命令数从 6+70 降到 1**（`loop.py status`），其余由前门指路

**为什么不动 `advance.py`**：它已经是对的（879 行，批量 top-K + base 只测一次 + forge + gate + replan + stop）。**它只是没被指路。**

---

## 3. 四阶段（每阶段可独立验收）

### 阶段 1 · 前门（1 天，最高 ROI）

**改什么**：只改 `loop.py::cmd_status` 的输出（`wiring-f` 正在做）+ 新增 `engine/toolbox.py`。

**前门要输出的 5 段**：

```
卡片      op-moe-layer-l1
状态      本轮记录 4 条 / 可 claim 2 条 / 已知最好 0.1824 ms（pub-2048, impl-a）

下一步    跑实验 —— 有 1 条候选的变体已实现
命令      python3 -I .../loop.py -C <卡> run <tag>

多轮编排  想一次跑完整多轮（含队列空时自动 forge）：
          python3 -I scripts/advance.py --card <卡> --max-rounds 3

可用工具（当前状态：有候选待跑）
  · check_means   候选要先算清成本账再跑   python3 -I scripts/check_means.py --card <卡>
  · design_space  枚举 tile 配置并预测     python3 -I scripts/design_space.py --card <卡>

参照实现  定 binding 后按 op-optimize/references/implementations/registry.yaml 挑
```

**验收**：
1. 一个从没见过这套引擎的 agent，**只读这段输出**能回答："引擎有什么、我下一步干什么、想跑多轮怎么办"
2. 输出里每条命令复制出来能跑（至少 `--help` 不报错）
3. 总行数 ≤ 25 行（超过 agent 不读）

### 阶段 2 · 编排器身份表（半天，只写文档）

**改什么**：新建 `docs/ORCHESTRATORS.md`（或并入 `ARCHITECTURE.md`），给 6 个编排器定身份：

```yaml
advance.py:
  status: primary            # 唯一对外主入口
  exposed: true
  used_by: [coordinate.py, check_means.py, CI]
coordinate.py:
  status: standalone-cli     # 能用，但不在任何链路里
  exposed: false
  risk: "与 advance 职责重叠；若要用需先说清谁在上层"
self_evolve.py:
  status: standalone-cli
  exposed: false
  note: "封存赢家为下一代基线；与 loop.py promote 可能重叠"
iterate.py:
  status: legacy             # 903 行，无人调用
  exposed: false
orchestrator.py:
  status: internal           # 只被 driver.py 用
driver.py:
  status: shim
```

**不删任何文件**，只标注。CI 加一条检查：`status: primary` 的必须 ≤1 个。

**验收**：`docs/ORCHESTRATORS.md` 存在，且每个编排器都有 status；CI 有"主入口唯一"的断言。

### 阶段 3 · 前门收成一个脚本（1-2 天，可选）

**改什么**：把 `advance.py` 注册成 `loop.py` 的子命令：

```bash
loop.py -C <卡> advance --max-rounds 3
```

实现：`loop.py` 加一个转发（subprocess 调 `scripts/advance.py`），≤20 行。

**收益**：agent 只需记 **一个脚本名**（`loop.py`），所有子命令都在 `loop.py --help` 里。

**风险**：低（advance.py 本来就 subprocess 调 loop.py，反向转发不会成环——需要确认不递归）。

**验收**：`loop.py advance --dry-run` 与 `advance.py --dry-run` 输出一致。

### 阶段 4 · 裸题 E2E 验证（最后）

**判据**（这是收口是否真成功的唯一标准）：

> 裸题场景下，agent 的会话里**只出现 `loop.py`（和它指路的命令）**，
> **零次**手写 bench 脚本、零次"自己出数"。

对照 12-02 的 C 臂：它手写 bench、自己出数、引擎排第四位。
如果收口成功，这个行为模式应该消失。

---

## 4. 明确不做什么

| 不做 | 理由 |
|---|---|
| **删任何编排器** | 业主明确"删除还需谨慎"；且 `coordinate.py`/`self_evolve.py` 的设计思路有价值，只是没接 |
| 把 `advance.py` 重写进 `loop.py` | `loop.py` 已 4400 行，再塞 879 行会失控 |
| 大爆炸重构（一次改完所有入口） | 每个阶段都能独立验收，避免去掉一个坏入口又引入新问题 |
| 给 70 个脚本都写文档 | 只给**前门按场景暴露 3-5 条**；文档爆炸等于没文档 |

---

## 5. 一个必须说清的边界：收口解决不了什么

| 问题 | 收口能解决吗 |
|---|---|
| agent 不知道工具存在 | ✅ 能（前门列出来）|
| 引擎自己没定谁说了算 | ✅ 能（身份表）|
| agent 记不住 70 个命令 | ✅ 能（1 个前门）|
| **口径造假**（小 kernel 用 event_isolated 高估 4 倍）| ❌ **不能**，要靠口径硬规则 |
| **JIT artifact**（`@triton.jit` 在函数体内 → 217×）| ❌ 不能，要靠检测 |
| **测不准**（只有单次 3×MAD）| ❌ 不能，要 `pair_measure` 四轮 |
| **归因错**（以为 A gather 是杀手，实测 0.84%）| ❌ 不能，要靠 `ablate` + registry |

**→ 收口是"看得见"这一半，另一半是"看得对"。两半都要做。**

---

## 6. 建议执行顺序

| 顺序 | 做什么 | 谁做 | 工期 |
|---|---|---|---|
| 1 | 阶段 1 前门（`wiring-f` 在做，需扩到 5 段）| 现有 agent | 今天 |
| 2 | 阶段 2 编排器身份表 | 可派一个小 agent（纯文档）| 半天 |
| 3 | 口径硬规则 + `paired.py`（另一半）| `selfdev-c` / `gates-d` | 1-2 天 |
| 4 | 阶段 3 `loop.py advance` 子命令 | 低优先级，等前面验完 | 1-2 天 |
| 5 | 阶段 4 裸题 E2E | 最后 | 半天 |

**为什么阶段 3 排后**：前门已经能让 agent 找到 `advance.py`，
"一个脚本名"是优化，不是必需。**先验证前门够不够，再决定要不要合并。**
