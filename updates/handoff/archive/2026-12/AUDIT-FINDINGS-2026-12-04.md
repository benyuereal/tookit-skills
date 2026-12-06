# 审计实测发现（2026-12-04）

> 来源：一个只读审计 agent 逐条核实 `docs/judgment/DATA-CONTRACT-AUDIT.md` 时**实测发现**的问题。
> 全部有复现命令，不是推测。**它没有提交任何代码**，这份是它的分析结论。
>
> 与交接文档的关系：其中 6 条**交接文档没覆盖**，6 条**修正了审计文档的说法**。

**目录**

- [一、交接文档没覆盖的（新发现）](#一交接文档没覆盖的新发现)
- [二、修正审计文档说法的（审计写错了）](#二修正审计文档说法的审计写错了)
- [三、A3 的真实影响面（与交接文档预期不同）](#三a3-的真实影响面与交接文档预期不同)
- [四、复现命令（供接手人复核）](#四复现命令供接手人复核)
- [五、建议的修复顺序（该 agent 的建议，我认同）](#五建议的修复顺序该-agent-的建议我认同)

---

## 一、交接文档没覆盖的（新发现）

### 1. 基准历史有 3 种格式，「防偷换」门从来没生效过

同一概念「基线晋升历史」存在三处定义：

| 位置 | 写入方 | 格式 |
|---|---|---|
| `<卡>/baseline_history.yaml` | `loop._append_history` | `from/to` 嵌套 |
| `<卡>/baselines/baseline_history.jsonl` | `persist._step_base` | 扁平 `base/ms` |
| `data/ops/baseline_history.jsonl` | `loop._append_history` | 扁平（跨卡索引）|

**实测**：主卡 `<卡>/baseline_history.yaml` 有 **0 条记录**（只有模板注释），而
`<卡>/baselines/baseline_history.jsonl` 有 4 条（impl-b/c/d）。

⇒ `loop.check_baseline_integrity` **恒返回 `(True, '')`** —— **tampered_baseline 门是死代码**。

而且该 yaml 现在写着 `base: impl-a`，卡实际 `defaults.base` 是 `lightop-1000-128` ——
**如果历史真有一条记录，立刻会误判 tampered**。

**这条与 A3 改 `base.json` 时会直接相撞。**

### 2. `_ns_p0b.py` / `_nextstep_p0b.py` 是 nextstep 的遗留双胞胎

- `Plugins/ops/engine/_ns_p0b.py`（2103 行）
- `Plugins/ops/engine/_nextstep_p0b.py`（2053 行）
- 与 `nextstep.py` **有 66 个同名函数**，全仓**零 importer**
- 但已被 git 跟踪，且 `docs/CODE_MAP.md:215-216` 挂着「待补充职责说明」

**为什么要处理**：任何人做「decision 枚举收敛」都会 grep 到这两个文件
（各含一份 `startswith("ACCEPTED")` 时代码），AST 检查会被它们永久判红。

**建议**：删除，或从 nextstep 重新生成。

### 3. `ctx._best_ms` 与 `loop` 的 status 会算出不同的「最强」

- `ctx.py::_best_ms` 把 `ACCEPTED_VS_TASK_BASELINE` **算进 best**
- `loop.py` 的 status **明确排除**它

⇒ **`ctx` 的 best 与 status 屏上的「最强」可以不一致**。这是审计没发现的「同一概念两处定义」。

### 4. `distill_knowledge` 会把弱基线记录写进知识层

`distill_knowledge.py::_accepted` 直接 `startswith("ACCEPTED")` → **39 条弱基线记录里的
`cand_ms` 可以进 knowledge**（实测 32 条有五元组齐 + 可 claim 口径，今天只是 ms 恰好不够快没赢）。

若将来入选，知识层就把「只赢题目基线」写成历史最强。

### 5. `_base_health` 静默跳过 42 条 dict-shape 记录

`loop.py::_base_health(:4148)`：
```python
str(r.get("shape") or "") != str(shape)
```
42 条 dict-shape 记录的 `str(dict)` **永不等于**档名 → 这些记录被**静默跳过**，
`base_health` 的 `history_ms` 为空。

### 6. `loop.py:754 _run_shape` 里有死分支

```python
sh = run.get("shape") or run.get("shape_name") or run.get("uuid")
```
`shape_name` / `uuid` **是死分支** —— 所有 ab.py 都不发这两个键（`grep shape_names` = 0）。
删掉即可，勿新增写入。

---

## 二、修正审计文档说法的（审计写错了）

### 7. 阶段判定「两套」不是同一概念

审计说 `ctx.derive_phase` 与 `loop._stage_by_plan` 是「同一概念的两种表示」。

**实测不是**：
- `_stage_by_plan` 是 **toolbox 的三值 stage**（`has_candidate`/`has_champion`/`no_candidate`），
  从 `plan_next.action` 反查
- `ctx.derive_phase` 是 **7 值词表**（BASELINE…DELIVER）

词表不同、用途不同。

**审计的验收判据 `grep -c "_stage_by_plan" loop.py = 0` 可以轻松满足但什么也没统一**，
还会破坏工具渲染。

而且实测 `toolbox.stage_for_tool` 的映射：**14 个 action 里 13 个都映射到 `has_candidate`**
（只有 ablate→has_champion）—— 这个 "stage" 本身**信息量很低**。

**真正该修的是它没有区分 implement/ab_test/deliver**，而不是「两套实现」。

### 8. `must_beat` 比审计写的更严重

审计说「`must_beat` 无出处」。

**实测更糟**：`ctx._must_beat` 只读 `definition.json`，而**全仓没有 definition.json**
（`find . -name definition.json` = 0）。实测两卡 + gemm-bf16 的 `_must_beat()` 都返回 `{}`。

⇒ **0.288 这个门槛现在根本不参与任何判定**，只活在过去的手册文档里。

修它是**数据/文档问题**（补 definition.json 或把门槛挪进 contract.yaml），不是改 `_must_beat`。

### 9. `decision` 前缀是 16 处（审计说 11），且不能靠「共享模块」一刀切

```
engine：ctx.py:180、persist.py:636、loop.py:1765/2930/5180/5196   （6 处）
scripts：distill_knowledge.py:140、measure_mode.py:93/112、advance.py:392、
         self_evolve.py:127、brief.py:355、layered_report.py:107   （10 处）
```

**`scripts/*` 不能 import engine**（`brief.py` 注释明说会拖起 torch）。

**可行修法**（不是"禁止裸 startswith"）：
- (a) engine 内全部改 `decisions.is_accepted()`（6 处，安全）
- (b) scripts 内统一到一个轻量 `scripts/_decision_words.py` 常量 + 谓词（无 torch 依赖）
- (c) 强制手段：`scripts/acceptance_gate.py::module_M4` 已有现成 AST 检查（只查 `nextstep.py`），
  扩到 `Plugins/ops/engine/*.py + scripts/*.py` 的全文件扫描

### 10. `shape` 写侧已完成，审计的结论已过时

- 写侧 `loop.py:5213` **已是字符串**
- 读侧 `signals.py`(`58382bb`) + `brief.py`(`993669d`) 已改
- 审计说的「写入统一 `shape.uuid` + `shape.name`」**已过时**

**剩余的是上面第 5、6 条**（`_base_health` 静默跳过 + 死分支）。

### 11. roofline 是 4 种 schema（审计说 2 种）

| schema | 键数 | 卡 |
|---|---|---|
| derive | 17 键 | fused / norm-act |
| family | 8-10 键 | gemm-bf16 / fusion ×2 / mqa |
| moe | 42 键 | 唯一有 `binding` + `schema:1` |
| 其他 | 9 键 | fuse-add-rmsnorm-quant |

`selfdev.py:317` 已做 `binding or bound` 的兼容回落 → 说明**消费侧已在漂移**。

---

## 三、A3 的真实影响面（与交接文档预期不同）

### 12. A3 单独做**不会**消掉那 39 条 VS_TASK_BASELINE

39 条的成因分布：

```
provenance=task-baseline : 32   ← 主因是 knowledge 缺该 shape（pub-4096 的 ms:null）
provenance=agent-override: 5
provenance=promoted-base : 1
provenance=best-known    : 1   ← 只有这 1 条是"两个基准数打架"直接造成
```

**38/39 条 `base_known_best` 为 None** —— 即降级是因为该 shape 在 knowledge 里
**没有已知最强**，不是因为 `base.json` 的 ms 和 knowledge 的 ms 不同。32/39 集中在 nofeed 卡。

⇒ **A3 拆完字段后，必须补 knowledge 的 pub-4096 档，否则 39 条不会变。**

另一颗雷：`_resolve_run_base` 对「多档最强不是同一实现」会整轮退回 task-baseline 并降级
（`loop.py:1700` 附近）。

### 13. A2 的 ④ 门会拦住所有历史记录（已实现并验证）

实测 **293/293 条记录的 `impl` 字段全部是 `"<卡>/bench/ab.py:_measure — 变体 xxx"`**。

`can_promote`（`loop.py:4464`）原来只查 claim/五元组/比旧基线快/非弱基线，
**没有 impl 路径校验**；`_verify_impl_contract`（:3572）只用于交付物，promote 走不到。

**已修**（见 `5a7e0ac` 之后的 A2 commit）：
- 写入侧改 `_ledger_impl_text()`，反解真实实现；反解失败写 `unresolved(...)` 而非谎报
- 加 ④ 门 `_impl_locatable()`

---

## 四、复现命令（供接手人复核）

```bash
# 39 条弱基线成因分布
python3 -I -c "import json,glob,collections;recs=[json.loads(l) for f in glob.glob('Plugins/ops/skills/*/runs/loop/*.jsonl') for l in open(f) if l.strip()];vs=[r for r in recs if r.get('decision')=='ACCEPTED_VS_TASK_BASELINE'];print(len(vs),collections.Counter(r.get('base_provenance') for r in vs))"

# _read_history 恒空 → tampered 门失效
python3 -I -c "import sys,importlib.util;sys.path.insert(0,'Plugins/ops/engine');s=importlib.util.spec_from_file_location('L','Plugins/ops/engine/loop.py');m=importlib.util.module_from_spec(s);sys.modules['L']=m;s.loader.exec_module(m);from pathlib import Path;c=Path('Plugins/ops/skills/op-moe-layer-l1');print(len(m._read_history(c)), m.check_baseline_integrity(c))"

# must_beat 全空
python3 -I -c "import sys,importlib.util;sys.path.insert(0,'Plugins/ops/engine');s=importlib.util.spec_from_file_location('C','Plugins/ops/engine/ctx.py');m=importlib.util.module_from_spec(s);sys.modules['C']=m;s.loader.exec_module(m);from pathlib import Path;print(m._must_beat(Path('Plugins/ops/skills/op-moe-layer-l1')))"

# 遗漏字段覆盖：level/backend/action/reason_code = 0/293；dict-shape 记录 = 42
```

---

## 五、建议的修复顺序（该 agent 的建议，我认同）

交接文档说 A2→A1→A3→A4→B2。基于实测，建议 **A2 内部先做 ④（impl 硬门）**
—— 它 1 处改动 + 293 条证据，已完成。

A2 做完再做 **⑦（decision 枚举，纯读侧、不冲突）**；
**A3 最后做**，且必须先补 knowledge 的 `pub-4096`，否则验收判据达不到而与实现无关。

**不要做的**：
- 审计 ①（阶段判定）按字面删 `_stage_by_plan`
- 审计 ② 只改 `base.json` 字段名而不动 `persist` / `nextstep` / `test`

---

**版本**：v1 / 2026-12-04
