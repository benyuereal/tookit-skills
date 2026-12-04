# 工作流「数据落错位置」全清单 — 2026-12-04 夜

> 业主指令：「流程中需要的数据是要适时放到合适位置」+「解决工作流无法到达的问题，
> 需要断流续作、经过中间所有工作流状态达到最终」。
>
> 本文记录**实测发现**的每一处「生产者与消费者用了不同路径」的问题。
> 全部在真臂布局（`/workspace/claude-session/runs/arm-C/.../attempt-9`）上验证。

**目录**

- [一、总览：6 处数据落错位置](#一总览6-处数据落错位置)
- [二、逐条细节](#二逐条细节)
- [三、断点续作（已实现并实测）](#三断点续作已实现并实测)
- [四、工作流可达性（实测路径）](#四工作流可达性实测路径)
- [五、待办](#五待办)

---

## 一、总览：6 处数据落错位置

| # | 数据 | 生产者 → 位置 | 消费者 → 期望位置 | 症状 | 状态 |
|---|---|---|---|---|---|
| 1 | 账本 | `loop.py run` → `.artifacts/<arm>/<卡>_<run>/runs/loop/` | `nextstep.read_records` → **卡内 `runs/loop/`** | next 读 186 条历史，看不到本轮 2 条 | ✅ 已修 |
| 2 | `.artifacts` 根 | `loop.artifact_dir` → 锚 `REPO_ROOT` | 同上 | 跨仓库调用时写进卡内，与臂内引擎分家 | ✅ 已修 |
| 3 | 交付物 | `deliver_target` → **cwd** | harness → attempt 根 | 从仓库 cwd 调用时写进仓库根 | ✅ 已修 |
| 4 | **冠军来源** | `champion_of(recs)` → **合并后的 188 条** | 应按「本轮成果」判定 | 选中历史的 `impl-b`，而它不在队列 → deliver/promote 全被拒 | ✅ 已修 |
| 5 | 渲染字段 | 代码 `ctx["reason"]` | 模板 `{{why}}`（旧版） | 渲染出「为什么：」**空**，不报错 | ✅ 已修 |
| 6 | `refuted[].why` | YAML 数据 | 代码读 `reason` | 45 条历史记录读不到 | ✅ 已修 |

---

## 二、逐条细节

### 1 + 2 · 账本双位置

**实测证据**（attempt-9）：

```
next 读到的：186 条   ← 卡内历史（别的臂 staging 带入）
run 写入的：  2 条   ← .artifacts（本轮的）
```

**根因两层**：

```python
# ① nextstep.read_records() 只 glob 卡内
d = card / "runs" / "loop"

# ② loop.artifact_dir() 的仓库根锚错
inside = card.is_relative_to(REPO_ROOT)   # REPO_ROOT = 运行代码的仓库
if not inside:
    return card          # ← 跨仓库调用时写进卡内
```

**修法**：
- `nextstep` 新增 `_run_ledger_dir()`：运行账**优先**，卡内历史**补充**，按整条记录 JSON 去重
- `loop.artifact_dir()`：仓库根改成**按卡自己往上找**（找 `scripts/opverify.py`）

**修后实测**：
```
$ loop.py -C <臂内卡> status
共记录 2 条          ← 本轮真账本
```

### 3 · 交付物写到仓库根

**实测证据**：
```
--report /workspace/tookit-skills/report.md      ← 错：写进代码仓库
```

**根因**：`deliver_target` 只排除 `_REPO`（运行代码的仓库），
从 `tookit-skills` 的 cwd 调臂内引擎时两者不等 → 返回 cwd。

**修法**：额外排除「任何仓库根」（以 `scripts/opverify.py` / `.git` 为标志）。

**修后**：
```
--report /workspace/claude-session/.../attempt-9/report.md   ← 对
```

### 4 · ★ 冠军选错（这条最致命）

**实测证据**：

```
本轮账本（.artifacts）: impl-a INCONCLUSIVE ×2
卡内历史（staging）:    impl-b ACCEPTED_NUMERICS_PENDING_E2E 0.1755
                       ↓
champion_of(合并后 188 条) → 选中 impl-b
                       ↓
impl-b 不在 candidates.yaml 队列里
                       ↓
deliver/promote 全部「拒绝跑 impl-b：不在队列里」
                       ↓
后半段永久走不到
```

**根因**：`plan_next` 里那句注释自己写着「证据只认本轮账本」，
但 `champion_of(recs)` 传的是**合并后**的记录 —— 自相矛盾。

**修法**：新增 `run_records(card)`（只要 `.artifacts` 那部分）；
冠军池 = 有本轮记录就用本轮的，一条都没有才回落全量。

**修后实测**：
```
$ loop.py next
下一步：出题（explore）
为什么：...（**冠军链被挡住**：账本里只有 ACCEPTED_VS_TASK_BASELINE
       —— 只赢题面基线，不是当前最强；knowledge 的当前最强是 impl-a（0.1824 ms），
       账本里还没有**赢过它**的记录）
```

**这是正确且诚实的判定** —— 本轮跑的 impl-a 就是当前最强，当然赢不过自己。
工作流现在能正确说出「需要先做出真正更好的实现」，而不是拿历史的 impl-b 冒充。

### 5 · 模板与代码字段名不一致

**实测证据**：
```
下一步：补分析（analyze）
为什么：                    ← 空！
```

**根因**：代码 `ctx["reason"]`，臂内模板还是 `{{why}}` → 渲染成空串，**exit 0 无报错**。

**修法**：同步模板。**但这是症状不是病根** —— 真正的病根是「渲染出空字段不报错」，
已派 agent 做「渲染后自检：关键字段为空即报错」。

### 6 · YAML 与代码字段名不一致

**实测证据**：45 条 `refuted[].why` 记录读不到。

**修法**：全仓 YAML `why:` → `reason:`（30 个文件约 150 处）+ 代码读写侧同步。
**先验证后才改**：`grep 'get("why")' --include=*.py` 当时是 0 —— 说明代码从没读过
YAML 的 `why`，它是纯人读元数据，改名对逻辑零影响。

---

## 三、断点续作（已实现并实测）

### 实现

| 组件 | 位置 | 作用 |
|---|---|---|
| `BudgetSpend` | `engine/ledger.py` | 跨会话预算账 |
| `track_spend()` | `engine/ledger.py` | 读 → 累加 → 写 |
| `--budget-s` + 90% 收尾 | `scripts/advance.py` | 按时间停，留余量 |

### 实测

```
会话 1：预算 已用 300s / 900s（剩 600s）· 1 次会话
会话 2：续跑：预算 已用 300s / 900s（剩 600s）· 1 次会话
会话 4：stop：总预算已用尽（900s / 900s，3 次会话）—— 不再推进
```

存储：`<卡>/runs/advance/progress.json` 的 `budget` 字段（与旧文件兼容）。

---

## 四、工作流可达性（实测路径）

走通的链路：

```
analyze（derive 重算 roofline）
  ↓
ab_test（真 GPU bench，impl-a：max_abs=3.1e-2, cos=0.9999945）
  ↓
fix（缺 e2e 声明 → 明确指出需要 contract.yaml 的 e2e: 一行）
  ↓ 声明后
deliver（给出带 --e2e 的完整命令）
  ↓
[卡住点] 冠军链被挡：本轮 impl-a 打不赢当前最强 impl-a
  ↓
explore（正确的下一步：先做出真正更好的实现）
```

**这是诚实的结果** —— 工作流没有"假装走通"，而是准确指出
「需要先赢过当前最强」。

---

## 五、待办

| # | 项 | 说明 |
|---|---|---|
| 1 | 渲染空字段自检 | 已派 agent（`next_step.md` 的 `{{reason}}` 为空要报错）|
| 2 | `loop.py doctor` | 检查读写路径是否分家、模板与代码字段名是否对得上 |
| 3 | 起真 Claude 端到端 | 引擎侧已通，等真臂验证 |

---

**版本**：v1 / 2026-12-04 深夜
