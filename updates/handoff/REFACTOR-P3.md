# P3 重构记录

> **合并自 8 份原始交接**：P3-A / P3-B / P3.2 / P3.3 / P3.3b / P3.4 / P3.5 / P3-INTEGRATION
> **性质**：`loop.py` / `nextstep.py` / `persist.py` / `skills/` 的拆分与集成
> **最后更新**：2026-12-06

---

## 0. 总览：拆分前后行数

| 文件 | 拆分前 | 拆分后（门面）| 新增模块 | 关键证据 |
|---|---|---|---|---|
| `loop.py` | **7,257** | **555**（-92%）| 12 个 / 9,303 行 | 139/140 函数逐字节 IDENTICAL |
| `nextstep.py` | **5,697** | **766**（-87%）| `engine/plan/` 15 文件 / 5,532 行 | 12 类判定器落位 |
| `persist.py` | **2,888** | **124**（-96%）| `engine/persist/` 8 模块 / 3,090 行 | 75 函数体逐字节不变 |
| `skills/` | 26 目录 | 收敛到 3 知识域 | — | 425 文件 / 2,435.6 KB 盘点 |

**所有拆分都遵循「纯搬运」原则**：函数体逐字节不变，只有 import / `__file__` 深度修正。

---

## 1. P3-A · 拆分前特征测试网

### 交付

| 路径 | 内容 |
|---|---|
| `Plugins/ops/tests/test_characterization.py` | 特征测试网：**25 条输出快照 + 4 条结构/环境断言** |
| `tests/fixtures/char_snapshots/README.md` | 快照目录说明 + 待容器生成的补步骤 |
| `docs/design/P3-SPLIT-PLAN.md` | loop / nextstep / persist 拆分边界、顺序、每步 char 子集、验收标准 |

### 用途

拆分前先固定行为（快照），拆分后逐条比对，确保「行为不变」。

---

## 2. P3-B · skills 目录收敛方案

### 现状盘点（`227e397` 实测）

```
skills/ 共 26 目录 = 17 卡 + 9 支撑
425 tracked 文件 / 2,435.6 KB / 120 md / 10,500 行
```

> 任务书写的「125 md」与设计文档的「126」是旧快照：同批 commit 内 `skills/` 只删过
> 1 个 md（hbird-gemm NOTICE，P0-C 搬出）、新增 0 个；`227e397` 实测 **120**。
> 卡内 `runs/` 约 24 MB 未跟踪、不计入。

### 方案

收敛到 **3 个知识域**（比任务上限 ≤10 更严）：

- 9 个支撑 → 3 知识域
- 17 张卡 → 数据化（保留数据、删 SKILL.md）

### 关键约束（本方案最重要的技术判断）

卡目录结构不能动——被 install.sh、marketplace、package.env、skill_lint、card_sync
五处硬依赖（详见 `docs/design/P3-SKILLS-CONSOLIDATION.md`）。

---

## 3. P3.2 · nextstep 拆分

### 结果

| 项 | 数字 |
|---|---|
| `nextstep.py`（门面）| 5,697 → **766 行**（目标 ≤800 ✅）|
| 新包 `engine/plan/` | **15 文件 / 5,532 行** |
| 12 类判定器 | 落在 `plans/lifecycle.py`（stop/card/analyze/direction）、`plans/authoring.py`（fix/implement/ab_test）、`plans/champion.py`（ablate/isa/paired/claim/promote/deliver/sediment）|

### 模块行数明细

```
common 303、state 368、preflight 194、route 358、roofline 670、tasks 636、
actions 308、text 46、context 658、decisions 118、
plans/lifecycle 536、plans/authoring 785、plans/champion 535
（+ 2 个 __init__）
```

### 门面保留

只留 public API + 兼容 re-export + 4 个**必须**留在门面的函数。

---

## 4. P3.3 · loop.py 剥无副作用层

### 结果

```
loop.py：7,257 → 1,472 行（-79.7%）
退化为 CLI 门面：cmd_run（979 行，内部一字未动）+ main（301）
                + _engine（32）+ _fake_card_dir_problem（18）+ 装配（约 140）
```

### 新增 8 个模块 / 7,955 行

```
loop_output.py 421    loop_ledger.py 524    loop_gates.py 850
loop_base.py 1087     loop_impl.py 543      loop_promote.py 496
loop_views.py 1402    loop_actions.py 1160
```

### 纯搬运的可验证证据

> 原 `loop.py` 的 **140 个顶层函数**逐个按源码文本比对：**139 个逐字节 IDENTICAL**。
> 唯一变化是 `main()` 的 `--json` 状态接线（改为 `loop_output.begin_json()/json_emitted()/end_json()`，
> 行为等价）。`cmd_run`、`_engine`、`_fake_card_dir_problem` 均逐字节 IDENTICAL。

旧名字全部保留在 `loop.py` 门面（242 个原顶层名中）。

---

## 5. P3.3b · cmd_run 拆 7 阶段

### 结果

```
loop.py：1,472 → 555 行
cmd_run：979 → 61 行（只留编排，7 次阶段调用 + 判定顺序表 + _V2C 赋值）
```

### 新增 4 个模块 / 1,348 行

```
loop_run_gates.py  418（门）
loop_measure.py    297（测量 + 交付）
loop_run_eval.py   420（判定 + 记账）
loop_run_final.py  213（交付对账 / 归因 / 状态）
```

7 个阶段函数**全部 ≤250 行**（最大 `deliver` 209）。

### 三重证据

| 证据类型 | 内容 |
|---|---|
| **纯搬运** | 8 段搬出的函数体逐行与旧 `cmd_run` 对照，**7 段逐字节 IDENTICAL**；`resolve_base` 唯一差异是 `globals()["_V2C"]` 一行换成注释 |
| **门顺序** | 静态事件序对照（所有门/判定/记账/晋升/报告调用 + 所有字面量短路 `return 2/1`）**121 个事件顺序完全一致** |
| **行为** | 本地无 GPU 端到端 A/B，**10 个场景**（校准/降级/force/拒绝/deliver/report/json/无 variant/缺 bench）的 stdout + stderr + 账本记录 + `bench_std` 交付全比对 |

---

## 6. P3.4 · persist 拆包

### 结果

```
persist.py：2,888 行 → 124 行门面 + engine/persist/ 8 个模块（合计 3,090 行）
```

增量全是 import / 文档头。**75 个顶层函数一个不少、函数体逐字节不变**
（唯一改动是 4 处 `__file__` 深度修正）。

### 验证

```
本地 persist / 回读 65 项单测全绿
A/B（拆分前 vs 拆分后）：persist 报告逐字节相同、写回文件树相同
```

### 12 个 write step 落位

见原文档 §2（每个 step 的模块归属与行为）。

---

## 7. P3.5 · skills 聚合域

### 变更清单

| 文件 | 行数 | 类型 | 内容 |
|---|---|---|---|
| `skills/hip-kernel/SKILL.md` | **100**（≤120）| 新增 | 合并 `op-hip-compile` + `dcu-cuda-to-hip-port` + `dcu-cuda-hip-port`：两条铁律、aicc vs hipcc、移植固定顺序（gfx→构建→PTX triage→裁剪→hipify→对拍→e2e定位）、**mfma / async copy / LDS / device 端坑表**、验收判据、旧目录原位索引（11 处链接）|
| `skills/perf-roofline/SKILL.md` | **118**（≤120）| 新增 | 合并 `op-roofline`（预测侧）+ `op-profiling`（读数侧）：三条判据、R1–R7 规则、**binding 判定表**（compute/occupancy/grid_quantization/padding/gather/unknown）、三级证据、瓶颈→允许动作、**分母口径陷阱 5 条**、**判停语义**（at_floor 0.85 vs OP-GATE-001 ≤1.5×）、旧目录原位索引 |
| `skills/auto-iteration/SKILL.md` | 235 → **238** | 修改 | 新增「§五·三 知识索引」：contract / bench / gate / stack-design / source-patch + 两个新域，**只指路不复制正文**；压缩 14 行冗余，保持在 `test_doc_links` 的 240 行护栏内 |
| `docs/design/P3.5-REFERENCE-MAP.md` | 132 | 新增 | 旧 skill 路径引用图：**engine 23 行 / scripts 22 行 / hooks 1 行 / instrument 4 行 / prompts 0**；**代码硬引用 23 行逐条标「必须保留」**；harness 仓外 6 处（3 类永久契约）|

---

## 8. P3-INTEGRATION · 分支集成

### 结果

```
合并 6/6 分支（全部 git merge --no-ff）
冲突 0 个文件
6 个分支 tip 均校验为 HEAD 祖先
```

### 全量 pytest 数字（容器内）

| 阶段 | 结果 |
|---|---|
| clean-main 基线 | **8 failed / 1687 passed / 9 skipped / 759.29s**（收集 1704）|
| 合并后首跑 | **16 failed / 1977 passed / 9 skipped / 820.67s** |
| 处理后 | **新增红 0** |

新增 8 红全部可归因：7 char 快照 = P4-B 有意变更 → 已重生成；1 hook 装配 = 环境耦合。

### 专项测试

```
test_characterization.py：29/29 passed（25 快照 + 4 结构，140.21s）
P5 相关 6 文件：3 failed / 299 passed / 57.75s
  3 红为 P4-B × P5-B 的顺序依赖交互（全量跑不触发）
```

### 唯一被 git 自动合并的共享文件

`docs/design/GATES-LAYERING.md`（P4-B 改 2 行门表 + C3 改关联链接，两处均保留，语义未丢）。

---

## 9. 拆分方法论总结

### 三条保证「行为不变」的手段

| 手段 | 用在 | 效果 |
|---|---|---|
| **特征测试网**（25 快照 + 4 结构）| P3-A 起 | 每步拆分后逐条比对 |
| **逐字节比对** | P3.3 / P3.3b / P3.4 | 139/140、7/8、75/75 函数体 IDENTICAL |
| **静态事件序** | P3.3b | 121 个门/判定/记账事件顺序完全一致 |

### 通用拆分顺序

```
1. 先建特征测试网（固定行为）
2. 按「无副作用层」优先搬（views / output / ledger）
3. 再搬有状态层（gates / base / impl / promote）
4. 最后拆主流程（cmd_run → 7 阶段）
5. 每步都跑 char 子集 + py_compile
6. 门面保留旧名字 re-export（向后兼容）
```

### 踩过的坑

| 坑 | 教训 |
|---|---|
| `order` 表 index 错位 | 新判定插入时要在本地 `_ensure_dirty_order()`，不能改 `loop.py` 的表 |
| `__file__` 深度变化 | 拆包后 4 处 `__file__` 需修正（persist 拆包）|
| 分支 base 不一致导致假红 | 拆分支前先 rebase 到同一 base（FIX8 的教训）|
