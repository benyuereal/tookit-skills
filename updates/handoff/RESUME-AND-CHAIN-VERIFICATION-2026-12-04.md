# 断点续作 + 后半段工作流 —— 实测验证（2026-12-04）

> 业主需求：「端点续传，我们不能每次都从最开始去驱动引擎，可以在已经到达的阶段下次继续」
> + 「摸测一下工作流，看是否可以断流续作、以及摸到后面的工作流」
>
> 本文记录**实测**结果，不是设计稿。每条都有可复现命令。

**目录**

- [一、断点续传：✅ 已实现并验证](#一断点续传-已实现并验证)
- [二、后半段工作流：✅ A1 路径走通](#二后半段工作流-a1-路径走通)
- [三、实测中发现的 bug（已修）](#三实测中发现的-bug已修)
- [四、待办](#四待办)

---

## 一、断点续传：✅ 已实现并验证

### 实现（3 处）

| 组件 | 位置 | 作用 |
|---|---|---|
| `BudgetSpend` dataclass | `engine/ledger.py` | 跨会话预算账（sessions / spent_s / total_budget_s）|
| `track_spend()` | `engine/ledger.py` | 读 → 累加 → 写，一次做完 |
| `--budget-s` + 90% 收尾 | `scripts/advance.py` | 按时间停（不是按轮），留余量收尾 |

### 实测

```bash
# 会话 1：花 300s
$ python3 -c "m.track_spend(card, 300.0, total_budget_s=900.0)"
预算  已用 300s / 900s（剩 600s）· 1 次会话

# 会话 2：隔天重开
$ python3 -I scripts/advance.py --card <卡> --max-rounds 1 --budget-s 60
续跑：预算  已用 300s / 900s（剩 600s）· 1 次会话     ← 知道上次花了多少

# 会话 4：预算耗尽
$ python3 -I scripts/advance.py --card <卡> --max-rounds 1 --budget-s 60
续跑：预算  已用 900s / 900s（剩 0s）· 3 次会话
stop：总预算已用尽 —— 不再推进。需要继续请业主追加预算。
status   stopped（total_budget_exhausted）
```

**dry-run 契约保持**：`--dry-run` 不写任何状态（实测 `progress.json` 未创建）。

### 存储位置

`<卡>/runs/advance/progress.json`：

```json
{
  "card": "...", "round": 3, "stage": "replanned", "history": [...],
  "budget": {"sessions": 3, "spent_s": 900.0,
             "total_budget_s": 900.0, "last_at": "2026-12-04T11:00:00"}
}
```

**与旧文件兼容**：`budget` 是新增嵌套字段，旧 progress.json 没有它 → 读成 0/None，不报错。

---

## 二、后半段工作流：✅ A1 路径走通

### 关键修复：PENDING_E2E 从死循环变成有出路

**修复前**：冠军判定 `ACCEPTED_NUMERICS_PENDING_E2E` → 直接进 `promote` → 把一个「端到端没测」的实现写成新基线。

**修复后**（实测输出）：

```bash
# 场景 1：卡没声明 e2e 命令
$ loop.py -C <卡> next
下一步：修预检问题（fix）
为什么：冠军 'impl-b' 已定，判定是 ACCEPTED_NUMERICS_PENDING_E2E，但**本卡没有
       声明端到端质量门命令** —— 没有可执行的裁决命令就没法转正
       （模型口述「端到端没问题」不算证据），而 A2 的 promote 门会一直拒它
需要你提供：
  · contract.yaml 里的 `e2e:` 一行（端到端质量门命令）

# 场景 2：卡声明了 e2e
$ loop.py -C <卡> next
下一步：交付报告（report）
照做（复制粘贴即可）：
    loop.py run impl-b --report <卡>/report.md \
        --deliver <卡>/results/bench_std.json \
        --e2e 'python3 -I scripts/opcheck.py robustness --contract ...'
```

**这是第一次真正把「后半段」走通** —— 从「PENDING_E2E 卡死」到「给出可执行的转正命令」。

### 阶段物证表（新增）

`STAGE_EVIDENCE` —— 回答「**这个阶段走到过没有**」，**不是**「能不能往下走」：

```python
STAGE_EVIDENCE = {
    "baseline": ("runs/loop/*.jsonl 有记录", ...),
    "analyze":  ("roofline.json 的 binding/layer", ...),
    "pmc":      ("PMC 实测读数", ...),
    "isa":      ("反汇编证据", ...),
    "ablate":   ("消融归因记录", ...),
    "paired":   ("配对复测记录", ...),
    "deliver":  ("交付物", ...),
}
```

真卡实测：

```
baseline  ✅ runs/loop/20261203.jsonl
analyze   ✅ roofline.json::binding
pmc       ✅ roofline.json::pmc_crosscheck
isa       ❌ —        ← 真卡从没做 ISA 证据
ablate    ❌ —        ← 全仓 runs/ablate/ 0 个文件
paired    ❌ —
deliver   ❌ —        ← bench_std 和 report 不在同一张卡
```

**业主裁定（重要）**：
> 「这些没有也不应该卡工作流，我们走到那个阶段产生就行了」

据此：**缺产物只进 `need`（提示），绝不进 `blocked_by`（阻塞）**。
`blocked_by` 只放真阻塞（上游缺失/无效）。

---

## 三、实测中发现的 bug（已修）

### 0. ★ 数据落错位置（业主指出：「流程中需要的数据要适时放到合适位置」）

**这是「后半段走不到」的真正机械原因。**

| 数据 | 谁写 | 写在哪 | 谁读 | 读哪 |
|---|---|---|---|---|
| 账本 | `loop.py run` | `.artifacts/<arm>/<卡>_<run>/runs/loop/` | `nextstep.read_records` | **卡内 `runs/loop/`** ❌ |

实测 attempt-9：

```
next 读到的：186 条   ← 卡内历史（别的臂 staging 带入的）
run 写入的：  2 条   ← .artifacts（本轮的）
```

⇒ **agent 看不到自己刚跑的结果，看到的是别人的历史。**

#### 两层根因

**① 读侧只读一处**：`nextstep.read_records()` 只 glob `<卡>/runs/loop/*.jsonl`。

**② `artifact_dir` 的仓库根锚错了**：

```python
inside = card.resolve().is_relative_to(REPO_ROOT.resolve())
if not inside:
    return card          # ← 落到「写进卡内」，与臂内引擎副本读的不是一处
```

`REPO_ROOT` 是**运行这份代码的**仓库根。跨仓库调用时（用
`/workspace/tookit-skills` 的代码跑臂树里的卡），卡不在那个 `REPO_ROOT` 下
→ 走 `return card` → 账本写进卡内，与臂内引擎副本的 `.artifacts` 分家。

#### 修法

| 位置 | 改动 |
|---|---|
| `nextstep.read_records()` | 新增 `_run_ledger_dir()`：**运行账（.artifacts）优先，卡内历史补充**；按整条记录 JSON 去重（镜像写入会在两处放同一条） |
| `loop.artifact_dir()` | 仓库根改成**按卡自己往上找**（找 `scripts/opverify.py`），找不到才回落 `REPO_ROOT` |

#### 实测（修后）

```
$ OPS_ARM=C OPS_RUN_ID=attempt-9 loop.py -C <臂内卡> status
候选      待做 7 / 拟做 0 / 已判死 0 / 停滞可作父代 0 / 共记录 2 条
                                                    ↑ 本轮真账本，不再是 186
```

### 1. `UnboundLocalError: _need` —— 我引入的

A1 分支里我用 `_need = list(...)` 当局部变量，**遮蔽了同文件的同名函数 `_need()`**（第 577 行）。
Python 因此把它当成 `plan_next` 的局部名，后续调用函数时报
`local variable '_need' referenced before assignment`。

**已修**：局部变量改名 `_need_items`。

### 2. 批量改名 `why` → `reason` 误伤数据字段

`sed 's/"why"/"reason"/g'` 把 **两类不同东西**一起改了：

| 类 | 例子 | 该不该改 |
|---|---|---|
| 引擎内部记录字段 | 账本 `{"champion":..., "why":...}`、`plan.why` | ✅ 该改 |
| **数据文件 schema** | **`surfaces.yaml` 的 `method.why`、`boundaries.why`** | ❌ **业主资产，不该改** |

**已回退两处**（`test_scenarios.py:73` / `:145`）。

**确认 `Plugins/ops/skills/**` 零改动**（`git status` 只有别人的未跟踪临时目录）。

---

## 四、待办

1. **测试回归**：批量改名造成约 40 个失败，正在逐类修
2. **S0 自检**：`docs/workflow/STAGED-ATTEMPT.md` 的 S0（120s calibration）未实现，
   且实测 120s 装不下（下界 137s、典型 160-210s）——**需业主定预算**
3. **真实臂验证**：以上都是卡副本实测，还没跑真臂

---

**版本**：v1 / 2026-12-04
