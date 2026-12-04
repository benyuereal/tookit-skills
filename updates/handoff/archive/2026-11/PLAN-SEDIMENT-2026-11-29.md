# 方案 · 算子优化资产的沉淀流水线（sandbox → 主线）

> 业主问：怎么让算子优化的资产从沙箱沉淀到真正的主线。
> **答：机制已有一半（`runs/` 就是设计好的沉淀层），缺的是 ②→③ 那一步的自动化 + 一条纪律。**

---

## 一、问题：现在资产死在哪

三臂测试把 C 臂的知识库整仓拷进沙箱跑（`harness/arms/c.py:128`）：

```python
shutil.copytree(SKILL_ROOT, dst,
    ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc",
                                  "runs", ".artifacts"),   # ← 关键：这两个被排除
    symlinks=True)
```

跑完之后，**优化成果全在 `/tmp/opbench-run/arm-C/<task>/attempt-1/` 里**：

```
attempt-1/
├── scripts/gating_impl.py          ← 实现（真正的成果）
├── results/bench_std.json          ← 数字
├── scripts/attribution.json        ← 归因分析
└── skill/.artifacts/C/op-*/runs/loop/*.jsonl   ← 引擎账本（证据）
```

**`/tmp` 一清、机器一换，全没了。** 而 `runs/` 和 `.artifacts/` 被 copytree 排除，
意味着**跑出来的东西天然回不到主线** —— 除非有人手工搬。

---

## 二、设计：三层资产 + 四步流水线

### 2.1 三层结构（已有，明确下来）

| 层 | 位置 | 进 git | 进三臂快照 | 语义 |
|---|---|---|---|---|
| **① 沙箱** | `/tmp/opbench-run/arm-C/<task>/attempt-1/` | ❌ | ❌ | 一次性实验，**会消失** |
| **② 待认证** | `<卡>/runs/sediment/<tag>/` | ❌（`**/runs/` 已 gitignore） | ❌（copytree ignore `runs`） | 抢救下来的候选，**留在机器上待验** |
| **③ 主线资产** | `<卡>/kernels/*` + `variants.yaml` + `_common.py` | ✅ | ✅ | **认证过的实现/基线** |

**为什么 ② 一定要在 `runs/` 下**：
- 不进 git → 仓库不会被未验证产物塞满
- 不进三臂快照 → 下次 C 臂不会带着"未认证的东西"跑

**为什么 ③ 会进三臂快照不是污染**：
C 臂测的就是「这套知识层现在的能力」。沉淀进去 = 能力变强，这是设计意图。
**但必须在三臂报告里写明用的是哪个 commit**（`harness/arms/c.py:171` 已记 `git_head`）。

### 2.2 四步流水线

```
① 沙箱 attempt-1/
     ↓  step 1  ARCHIVE（抢救）
   <卡>/runs/sediment/<tag>/
     ├── impl.py            ← 实现（从 scripts/*.py 或 kernels/*.hip 提取）
     ├── bench_std.json     ← 沙箱下的原始数字（**仅作参考，不作结论**）
     ├── ledger.jsonl       ← 沙箱引擎账本
     └── SOURCE.md          ← 来源：哪次三臂 / 哪张卡 / 哪个 commit / 时间
     ↓  step 2  VERIFY（主线复跑）
   在主线环境跑 loop.py run <tag> → 新账本 + 新数字
     ↓  step 3  CERTIFY（claim 五项）
   loop.py claim --tag <tag> --json → 必须 verdict=PASS
     ↓  step 4  ADOPT（登记）
   分类决定去向（见 §4）→ 写 variants.yaml + _common.py → git commit + tag
```

---

## 三、`scripts/sediment.py` 设计（约 200 行）

```
python3 -I scripts/sediment.py <stage|verify|certify|adopt> --card <卡> --tag <名字> [选项]
```

### step 1 · `stage` —— 从沙箱抢救

```bash
python3 -I scripts/sediment.py stage \
    --from /tmp/opbench-run/arm-C/moe-gating-l1/attempt-1 \
    --card Plugins/ops/skills/op-moe-topk-gating \
    --tag sed-aiter-topk-1129 \
    --impl scripts/gating_impl.py
```

**做什么**：
1. 校验 `--from` 存在、目标卡存在、`--tag` 未占用
2. 复制 `impl` → `<卡>/runs/sediment/<tag>/impl.py`
3. 复制 `results/bench_std.json` → `.../bench_std.sandbox.json`
4. 复制 `skill/.artifacts/C/*/runs/loop/*.jsonl` → `.../ledger.sandbox.jsonl`
5. 写 `SOURCE.md`（三臂批次、commit、host、时间、原始数字）
6. **打印**：沙箱数字 vs 需要复跑验证的提示

**fail-closed**：
- `--from` 里没有 `bench_std.json` → 拒绝（那是没跑出数字的）
- 账本里没有 `event_isolated` 记录 → 拒绝（口径不可用）

### step 2 · `verify` —— 主线复跑（**核心纪律**）

```bash
python3 -I scripts/sediment.py verify --card <卡> --tag sed-aiter-topk-1129
```

**做什么**：
1. 把 `runs/sediment/<tag>/impl.py` 接入卡的 `runs/forged/`（已有机制，`_common.FORGED_DIR` 会认）
2. 在主线环境跑 `loop.py run <tag>`
3. **对比沙箱数字与主线数字**：
   - 差异 ≤ 5% → 通过（距离说明：GPU 状态一致范围内）
   - 差异 > 5% → **拒绝进入 ③**，写清"沙箱数字不可复现"

**为什么必须复跑**：
沙箱里 GPU 可能被三臂其它臂占着、时钟档位不同、口径没走 claim。
**沙箱数字只能当线索，不能当结论。**

### step 3 · `certify` —— claim 五项

```bash
python3 -I scripts/sediment.py certify --card <卡> --tag sed-aiter-topk-1129
```

**做什么**：调 `loop.py claim --tag <tag> --json`，要求：

| 项 | 要求 |
|---|---|
| 口径可 claim | `measure_mode == event_isolated` |
| 可复现 | 记录里有 `--command` |
| 实现可定位 | 记录里有 `--impl` |
| 环境已冻结 | 记录里有 `env` |
| **有精度证据** | `evidence_kind ∈ {independent_reference, vendor_library}` |

**`self-consistent-only` 直接拒**（这正是我们花了半天建立的门槛）。

### step 4 · `adopt` —— 按分类登记

```bash
python3 -I scripts/sediment.py adopt --card <卡> --tag sed-aiter-topk-1129 --role competitor
```

**分类规则（重要）**：

| 实现来源 | role | 去向 | 理由 |
|---|---|---|---|
| **调 vendor 库**（aiter / lightop / flash-mla） | `competitor` | `variants.yaml` 登记 + impl 进 `runs/forged/`（**不进 kernels/**） | 它是**竞品基线**，不是我们的实现 |
| **自己写的 kernel**（.hip / triton） | `candidate` 或 `primary` | `kernels/<tag>.hip` + `_common.py` 注册 + `variants.yaml` | 这才是我们的资产 |
| **基线的更精确测量**（只改数字不改实现） | 不新增变体 | 只更新 atlas 卡的 `floor_inputs` | 用 `sync_atlas_measurement` |

**这条规则直接针对这次三臂的发现**：
moe-gating 那题 C 臂赢 12%，靠的是 `aiter.topk_softmax` **调库** ——
**它应该沉淀成"竞品基线"（让我们以后知道这道题的天花板），不是"我们的优化成果"。**

**adopt 之后**：
1. `git commit`（含 variants.yaml + _common.py + impl）
2. `git tag sediment-<date>-<tag>` —— 三臂报告据此记录版本
3. 写一轮 `<卡>/ledger.md`（`### 轮 N` + `adopt`）→ 计入 D4

---

## 四、与现有机制的关系（不新造轮子）

| 已有机制 | 用途 | 本方案怎么用 |
|---|---|---|
| `<卡>/runs/forged/*.py` | 现场生成的变体，`_common.py` 会认 | **step 2 的接入点** |
| `variants.yaml` 的 `role` | 变体角色（competitor/candidate/…） | **step 4 的登记载体** |
| `loop.py claim --json`（今早刚做） | 五项审计 | **step 3 的判据** |
| `<卡>/ledger.md` + 决策词（今早刚做） | 供 scorecard D4 计数 | **adopt 后写一轮** |
| `sync_atlas_measurement` | 写 `floor_inputs` | 复跑后自动生效 |
| `harness/arms/c.py` 的 copytree ignore | `runs` / `.artifacts` 不进快照 | **② 层天然隔离** |

**新增只有一件**：`scripts/sediment.py`（四步的编排）。其余全是复用。

---

## 五、立即行动（沙箱随时会清，先抢救）

```bash
cd /workspace/tookit-skills

# 三题的 C 臂产物先落到 ② 层（runs/ 已被 gitignore + copytree ignore，安全）
for t in moe-gating-l1 norm-fused-add-rmsnorm-l1 mla-sparse-l1; do
  src=/tmp/opbench-run/arm-C/$t/attempt-1
  [ -d "$src" ] || continue
  case $t in
    moe-gating-l1)              card=op-moe-topk-gating ;;
    norm-fused-add-rmsnorm-l1)  card=op-fused-add-rmsnorm ;;
    mla-sparse-l1)              card=op-flash-mla ;;
  esac
  dst=Plugins/ops/skills/$card/runs/sediment/opbench-1129-$t
  mkdir -p "$dst"
  cp -a "$src/scripts" "$dst/" 2>/dev/null
  cp -a "$src/results" "$dst/" 2>/dev/null
  find "$src/skill/.artifacts" -path '*runs/loop/*.jsonl' -exec cp -a {} "$dst/" \; 2>/dev/null
  echo "✓ $card ← $t"
done

# 体积检查（应 < 5 MB；如果几十 MB 说明拷了 skill 副本，要删）
du -sh Plugins/ops/skills/*/runs/sediment/* 2>/dev/null
```

**注意**：**不要拷 `skill/` 目录整体**（30 MB 的仓库副本），只拷
`scripts/`、`results/`、`.artifacts/C/*/runs/loop/*.jsonl` 三样。

---

## 六、验收（每步都能机器检查）

### step 1 验收
```bash
# 每个 staging 目录三件齐：impl + 沙箱数字 + 账本
for d in Plugins/ops/skills/*/runs/sediment/*/; do
  echo "$d: $(ls "$d" | tr '\n' ' ')"
done
# 期望每行含 impl.py / bench_std.sandbox.json / *.jsonl / SOURCE.md
```

### step 2 验收
```bash
# 主线复跑的数字与沙箱差 ≤5%
python3 -I scripts/sediment.py verify --card <卡> --tag <tag>
# 期望：rc=0 + 打印 "沙箱 0.0196 / 主线 0.0198（差 1.0%，通过）"
```

### step 3 验收
```bash
python3 -I scripts/sediment.py certify --card <卡> --tag <tag>
# 期望：rc=0；五项全 ✓；evidence_kind ∈ {independent_reference, vendor_library}
```

### step 4 验收
```bash
python3 -I scripts/sediment.py adopt --card <卡> --tag <tag> --role competitor
git log --oneline -1                     # 有 sediment 提交
git tag --list 'sediment-*' | tail -1    # 有 tag
grep -c "$tag" Plugins/ops/skills/<卡>/variants.yaml   # ≥1
grep -c "adopt" Plugins/ops/skills/<卡>/ledger.md      # +1
```

---

## 七、明确不做

- ❌ **不把沙箱数字直接写进 atlas / 报告** —— 必须主线复跑（§3 step 2）
- ❌ **不给未过 claim 的实现开 git 通道** —— 只能留 ② 层
- ❌ **不把 vendor 调库实现当"我们的优化成果"** —— 登记为 `role: competitor`
- ❌ **不把沉淀物放进 `_archive/`** —— 它不在 copytree 的 ignore 列表里，会污染下次三臂
- ❌ 不改 `harness/arms/c.py` 的 ignore 列表（`runs` / `.artifacts` 排除是对的）

---

## 八、优先级

| 步 | 内容 | 工作量 | 为什么优先 |
|---|---|---|---|
| **0** | **抢救这次 C 臂产物** | 5 分钟 | 沙箱随时清，**先保住** |
| **1** | `scripts/sediment.py` 的 `stage` + `verify` | 半天 | 最常用 |
| **2** | `certify` + `adopt` | 半天 | 打通闭环 |
| **3** | `docs/SEDIMENT.md` | 1 小时 | 让下一个人知道怎么用 |

**先做第 0 步，今天就做；1-3 等三臂跑完、D 分任务启动后并行。**

---

## 九、一句话

> **`runs/` 早就是设计好的沉淀层（不进 git、不进三臂快照），缺的不是"位置"，是"从沙箱搬进去 + 认证"的那套动作。**
> **关键纪律：沙箱数字只能当线索，主线复跑 + claim 五项通过才算数。**
> **而且要先分清"这是我们的优化"还是"我们调了个好库" —— 前者进 kernels/，后者只配当 competitor。**
