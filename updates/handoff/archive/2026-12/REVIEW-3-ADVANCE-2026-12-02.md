# REVIEW-3 · 第三次校对：`advance.py` 已是我们以为要建的东西

> 2026-12-02。业主让我再仔细校对路线。结果：**我又一次在重复造轮子。**
> 这是第三次。前两次分别是 `engine/ablate.py`（已存在）和 `check_means`（已存在）。
> 共同教训：**每次我从文档/设计出发去推"该建什么"，就漏掉了代码里已经有的。**

---

## 0. 决定性发现

`scripts/advance.py`（879 行）是**多轮编排的唯一入口**，它已经实现了：

| 能力 | 实现位置 | 我们的设计以为要建 |
|---|---|---|
| **多轮循环** | `while report["rounds"] < max_rounds`（`:657`），`--max-rounds` 默认 3 | — |
| **停止条件** | `AT_FLOOR = 0.10`（`:89,:596`）「remaining < 0.10 停在计划前」+ 达到预算 | 以为要建 |
| **批量候选（K 分支）** | `:688` 「**一次把整批 top-K 交给 loop.py，不是成功一个就 break**」 | **`branches.py`** ❌ 重复 |
| **同口径** | `:693` 「loop.py 的多 tag 路径**只测一次 base**，各变体同口径可比」 | 以为要建 |
| **K 组枚举而非选一组** | `:493` 「**一次枚举 K 组，不是选一组。选一组等于让默认值替我决定胜负**」 | 以为要建 |
| **队列空自动 forge** | `forge_next()`（`:457`）+ `variant_forge.py` | — |
| **实现路线选择** | `_route_language()`（`:382`）判 HIP / Triton | — |
| **前提门** | `gate()`（`:261`）+ `_guard_no_bench()`（`:291` 拒绝绕过 bench）| — |
| **复规划** | `build_plan(card, ledger)`（`:184`）按 expected_gain 排序 | — |

### 而且它记录的教训和 hygon 一模一样

`advance.py:690`：

> 「原来每个候选单独 invoke，第一个成功就停 —— 于是 forge 一次枚举出来的 K 组
> **只测了第 1 组，sweep 白做**。实测（2026-11-24）：三组 0.1790/0.1792/0.1808 ms
> 并排才看得出「VEC>=2 之后都收敛」，只跑第 1 组会得出「64线程/VEC8 最优」的
> 错误结论（**差 <1%，在噪声内**）。」

这条和我们今天发现的「tile 全平要并排测」是同一件事。

**结论：`advance.py` 就是我们的 `orchestrate.py` + `branch_explore.py`。**
`branches.py` **不需要建**。

---

## 1. 真正的架构问题：两个入口并存，agent 只能看到一个

| 入口 | 是什么 | agent 知道吗 |
|---|---|---|
| `loop.py status` / `next` | **单次实验**视角（待做 N 条 / 共记录 M 条）| ✅ 这是它看的 |
| `advance.py` | **多轮编排**视角（plan→路由→gate→批量run→复规划→停）| ❌ **`status`/`next` 从不提它** |

证据：
- `grep advance engine/loop.py engine/nextstep.py` → **只有 2 处注释，0 处输出**
- `CLAUDE.md`（C 臂看到的）里 `advance.py` **只出现 1 次**，位置在「队列空了怎么办」那一段
- 所以 agent 只在「队列空」时才知道有它，而当时队列不空（待做 7 条）

**这解释了 C 臂的行为链**：
1. 跑 `status` → 看到「待做 7 / 共记录 0」
2. 按 CLAUDE.md 去 `run baseline-ref`（没跑）
3. **从没人告诉它「你可以用 `advance.py` 跑完整多轮」**
4. 转而自己啃 `loop.py` 源码 10 分钟

---

## 2. 最终缺口清单（这次是逐项 grep 验证过的）

### 真缺（要建/改）

| # | 缺口 | 证据 | 优先级 |
|---|---|---|---|
| 1 | **`status`/`next` 不提 `advance.py`** | grep 0 处输出 | **P0** |
| 2 | **4 轮 ABBA 配对测量** | grep 只在 `doc_cmd_check.py`/`smoke_e2e.py` 出现，非实现 | P0 |
| 3 | `layer` / `ceiling` 字段 | `derive.py` 无 layer 输出 | P0（A 路在做）|
| 4 | implementations registry | 不存在 | P1（B 路在做）|
| 5 | `isa-check` 的**符号作用域** | `isa_probe.py` 有 dccobjdump 但整文件扫 | P1 |
| 6 | 五元组缺 `compiler`/`lib_commit`/`wave_width` | `env` 只有 host/device/sclk/torch/hip | P1 |
| 7 | 三状态 `unconfirmed`/`not_improved`/`unverified_methods` | grep 0 | P2 |
| 8 | 四角色（oracle / 测速基线 / 当前best / 探索中）| grep 0 | P1 |
| 9 | `attribution: None` 语义 | `scripts/ablate.py` 对缺件直接 `SpecError` | P2 |
| 10 | 口径硬规则（小 kernel 禁 event_isolated / JIT 检测）| 无 | P0 |

### 不缺（我三次误判的）

| 我三次说缺 | 实际 |
|---|---|
| `engine/ablate.py` | ✅ 11665 B，11-28 已有 |
| `check_means` / `check_expect` / `check_diagnosis` / `design_space` | ✅ 全在 `scripts/` |
| `branches.py`（K 分支）| ✅ **`advance.py` + `loop.py` 多 tag 已实现** |
| `explore` | ✅ `scripts/explore.py` + `signals/propose` |
| `methods` schema | ✅ `load_methods` 读取 |
| `isa_probe`（dccobjdump）| ✅ 16464 B 已固化 |

**误判率：6/6。** 全部是"从设计出发推"而不是"从代码出发查"造成的。

---

## 3. 修正后的执行计划

### T-C 大幅缩减
```
❌ 不建 branches.py（advance.py 已有）
❌ 不建 selfdev.py 的 K 分支部分
✅ 只建 paired.py（4 轮 ABBA）—— 这是唯一真缺的执行模块
✅ isacheck 只补 --kernel 符号作用域（复用 isa_probe.disassemble）
✅ selfdev.py 只放 run 前置校验（cost_account / fusion_check / 四角色 / 三状态）
✅ 改 ablate.py 补 attribution=None
✅ 改 nextstep.py 第二 stop 理由
✅ 两个模板（analysis 五段式 / report 10 项）
```

### T-F（接线）优先级升到最高
不只是"暴露工具清单"，而是：

> **`status` / `next` 必须告诉 agent：单轮视图之外还有 `advance.py` 多轮编排。**
>
> 具体：
> - `status` 末尾加一行：`多轮编排  python3 -I scripts/advance.py --card <卡> --max-rounds 3`
> - `next` 在给出单步命令后，加一句「想一次跑完整多轮（含 forge）用 advance.py」
> - `advance.py` 自己也要能被 `--help` 正确发现

### T-D 保留原计划
判别层 + 口径硬规则（含 JIT 检测）+ 五元组补三项 + 两证据门（边界：C 做 `direction_refuted`，D 做口径/指纹）。

### T-E 裸题 E2E 需要一个前置修正

**现在的设计有个致命漏洞**：裸题沙箱里如果给的是完整 repo 副本，
`op-moe-layer-l1` 卡（含 `baselines/impl.py` = 答案）就在里面，agent 直接读就完了。

**必须改**：裸题必须用**一份不含 moe 卡的 repo 副本**（或改名成 agent 猜不到的名字），
否则 M1「相似度 < 70%」形同虚设。

---

## 4. 对 ROADMAP `CLOSED` 的最终解释

不是缺能力，是**三件事叠加**：

1. **两个入口并存**，agent 只看到单轮视图（`status`），不知道有多轮编排（`advance.py`）
2. **20+ 个检查器不在入口输出里**，agent 不知道它们存在 → 自己写脚本
3. **口径会骗人**（`event_isolated` 小 kernel 高估 4 倍 / JIT artifact 217 倍），
   导致 agent 得出了错误结论（C 臂的 BK32「−7%」、账本里 fused-gate「15ms」）

**前两条是"看不见"，第三条是"看错了"。**

---

## 5. 校对自己的方法教训

| 我做错的 | 正确做法 |
|---|---|
| 从 `DESIGN` 文档推"该建什么" | **先 grep 代码**：`ls engine/ scripts/` + 读每个模块 docstring |
| 相信子 agent 的摘要 | 摘要会漏（`isa_probe` 被漏了 16 KB） |
| 一次设计完再验证 | **设计前先盘点，每加一条先 grep 确认它不存在** |

**本轮已经浪费：**
- `engine/ablate.py` 差点被覆盖（及时叫停）
- `branches.py` 设计了两轮（不需要建）
- `selfdev-c` 白等了两次确认

**下一步所有设计动作前，先跑一条命令：**
```sh
ls Plugins/ops/engine/*.py scripts/*.py | xargs -n1 basename
```
