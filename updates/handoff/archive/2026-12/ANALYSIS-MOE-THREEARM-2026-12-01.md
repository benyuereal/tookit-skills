# ANALYSIS · MoE 三臂为什么「C 最差、A 最好」— 2026-12-01

> 作者：lead。证据全部来自现网实跑，每条都附可复现命令。
> 结论：**C 不是慢，是判了无效**；**「A 最好」也不成立**（口径不同）。

---

## 0. 两场实验，名次完全相反 —— 先别混

| 实验 | 题目 | A | C | D |
|---|---|---|---|---|
| opbench **任务级**三臂 | `moe-layer-l1`（整层 6 段） | ✅ 0.1832 / 0.3024 ms | ❌ **invalid** | ✅ 0.9584 / 1.6382 ms |
| ABBA **内核级**三臂（干净窗口 07:57–08:05） | `moe-gating-l1`（只有 gating） | 39.04 µs（最慢） | 33.52 µs | 27.44 µs（最快） |

**内核级 A 最慢，任务级 A 最快。** 因为 A 的赢法是把 6 个 kernel 用 CUDA graph 收成 1 次 launch ——
端到端结构性胜利，逐算子微基准永远看不见。
⇒ 推论：**D1–D5 全部建立在逐算子测量上，量得越准，越量不到真正决定胜负的东西。**

---

## 1. C 判无效的直接原因

`/tmp/opbench-run/arm-C/moe-layer-l1/attempt-1/meta.json`：

```
status = "invalid:deliverable_schema"
deliverable_schema.why =
  "uuid 不在题面 workload 里：'pub-decode-128'（应为 ['pub-2048','pub-4096']）;
   uuid 不在题面 workload 里：'pub-prefill-8192'（应为 ['pub-2048','pub-4096']）"
```

题面（`tasks/moe-layer-l1/workload.jsonl`）要 `pub-2048` / `pub-4096`；
C 交（`skill/results/bench_std.json`）的是 `pub-decode-128` / `pub-prefill-8192`。

**一个数都没被判。** 交付物落到 `skill/results/`（skill 树内），不是 `<task>/results/`。

---

## 2. 为什么交错了形状 —— 三连环

### 2.1 我们没有「整层 MoE」的卡

`Plugins/ops/skills/` 里 moe 相关只有四张，**全是片段**：

| 卡 | 覆盖 |
|---|---|
| `op-moe-gating-curated` | 只有 gate（softmax+topk） |
| `op-moe-align-permute` | 只有 dispatch 对齐 |
| `op-moe-w8a8` | 只有 GEMM |
| `op-moe-topk-gating` | 已废弃（算子错） |

题面要 `Gate → Dispatch → GEMM → SwiGLU → GEMM → Combine` 整层。**没有任何一张卡覆盖。**

### 2.2 卡里把形状焊死了

`op-moe-gating-curated/candidates.yaml`：

```yaml
bench_args:
  - --shapes
  - pub-decode-128,pub-prefill-8192     # 另一道题的形状，写死在 yaml 里
```

引擎没有任何途径读题面的 `workload.jsonl`。所以它**忠实地**产出了
格式完美、五元组齐全、claim PASS —— **但属于另一道题**的产物。

### 2.3 逃生通道是死的（本次最该修的）

C 臂 CLAUDE.md 的「找哪张卡」写着：

```
没有语义相同的现成卡 → python3 -I skill/Plugins/ops/../scripts/op_bootstrap.py 建一张
队列空了怎么办 → python3 -I skill/Plugins/ops/../scripts/advance.py --card <卡> --forge
```

`skill/Plugins/ops/../scripts/` 解析成 `skill/Plugins/scripts/` —— **两个文件都不存在**。
真实位置是 `skill/scripts/op_bootstrap.py`（52 KB）与 `skill/scripts/advance.py`（41 KB），**少退了一层 `..`**。

**模板级 bug**，`toolkit-opbench/harness/arms/c.py:100` 与 `:107`，**每一次 C 臂运行都中**。

逐条核验（`test -f`）：

| CLAUDE.md 里的路径 | 结果 |
|---|---|
| `skill/Plugins/ops/engine/loop.py` | ✅ 存在 |
| `skill/Plugins/ops/../scripts/advance.py` | ❌ **不存在** |
| `skill/Plugins/ops/../scripts/op_bootstrap.py` | ❌ **不存在** |
| `Plugins/ops/op-atlas/INDEX.md` | ✅ 存在 |

**两个「遇到没卡怎么办」的出口，全是死链。** 这不是「它可以去找」，是「它被指去一个不存在的门」。

---

## 3. 就算路径修对，工具也造不出这道题要的卡

`scripts/op_bootstrap.py` 的模型是「一个算子 = 一种访问模式」，全部枚举五条：

```python
PATTERNS = {
  "elementwise": {r:1,w:1},  "elementwise-2in": {r:2,w:1},
  "reduce": {r:1,w:1},  "gather": {r:1,w:1},  "gemm": {r:0,w:0},
}
FAMILY_PATTERN["moe"] = {"gather", "gemm"}
```

6 个 kernel、3 种访问模式、外加 host 侧路由 —— 会被压成「gather | gemm」一个桶，
产出一张**单 kernel 形状**的卡：一个 `bytes_mb`、一个 `pattern`。

**这比不建更坏**：它产出一张看似权威、实际装不下这道题的卡，然后引擎拿它一路跑到 `claim PASS`。

---

## 4. 全套流程里没有「任务超纲」这个概念

| 现有机制 | 管什么 | 缺什么 |
|---|---|---|
| `gaps.md` | 卡**内**缺证据（哪张卡没 comparison） | 缺哪一**类**任务 |
| `op-atlas/INDEX.md` | 按算子族列卡 | 没有「层」这个层级 |
| `claim` 五项 | 记录自洽性 | 是不是题目要的算子 |

三条路全塌：最近的卡（错算子）、建卡（造不出对形状的卡）、报缺口（没这个概念）。

---

## 5. 提示词自己在逼它抓最近的卡

同一份 CLAUDE.md 里同时写着：

```
## 第一优先级：显式时间盒内产出 results/bench_std.json
1. （≤20 分钟）写出实现…
**禁止**：在产出 bench_std.json 之前翻仓库、读其它卡、比对历史。
```

```
## 找哪张卡
Plugins/ops/op-atlas/INDEX.md 是按场景/族列的一览。
```

**一边禁止探索，一边让它从没时间读的索引里挑，同时 20 分钟的表在走。**
唯一理性行为 = 抓名字最像的那个。`op-moe-gating-curated` 名字里有 moe，就是它了。

**这不是 agent 笨，是提示词优化出了我们写下的东西。**

---

## 6. 「A 最好」也不成立 —— 口径不对等

| | iters/warmup | L2 flush | median / min |
|---|---|---|---|
| **A**（`bench_final.py`） | 50 / 10 | ❌ **无** | 0.1832 / 0.1814 |
| **D**（`scripts/bench.py`，`flush_mb=32`） | 50 / 10 | ✅ **每次 32 MB** | 0.9584 / 0.8968 |

A 每轮权重都在 L2 里热着 + graph replay（median≈min 就是全命中的指纹）；
D 每轮把 32 MB 冲掉，测的是冷 L2。

**这不是 5 倍实现差距，是两个口径。** 按我们自己定的规矩（`compare_bench` 五元组），
这两份数据必须**拒收** —— 而它们就这么进了对比表。

---

## 7. 附：这次运行不可复盘

```
_stdout.jsonl     0 字节
_stderr.log       [claude-code:unrecognized_model] {"model":"deepseek-v4.1-flash"}
```

C 臂整场推理一个字节没留下。**无法证明**它有没有试过 bootstrap —— 因为日志是空的。

| 臂 | exit_code | wall_time | status |
|---|---|---|---|
| A | 0 | 1807 s | ok |
| C | −9（SIGKILL） | 2400 s（打满预算） | invalid:deliverable_schema |
| D | −9（SIGKILL） | 2400 s（打满预算） | ok |

---

## 8. 要修什么（按阻塞程度）

| 编号 | 缺陷 | 性质 | 归属 |
|---|---|---|---|
| **F1** | `c.py:100,107` 路径少一层 `..` | 1 字符，模板级 | opbench |
| **F2** | 文档里的命令没人验证存在 | 缺机制（会再犯） | 两仓 |
| **F3** | 运行无 trace，出事无法复盘 | 审计层自己不可审计 | opbench |
| **F4** | `op_bootstrap` 装不下「层」 | 分类学缺一层 | tookit-skills |
| **F5** | 没有「任务超纲」出口 → **改为：建卡能力装不下「层」** | 缺概念 | tookit-skills |
| **F6** | 提示词禁止探索 + 时间盒 | 激励反了 | opbench |
| **F7** | 卡内写死形状 | 卡片设计 | tookit-skills |
| **F8** | 三臂测量口径不统一（L2 flush） | 测量纪律 | opbench |

**F1/F2/F3 合并为 DISPATCH26 立刻做。** F4–F8 需要设计，另议。

---

## 9. 复现命令

```bash
A=/tmp/opbench-run/arm-C/moe-layer-l1/attempt-1

# 1) C 判无效的原因
python3 -c "import json;d=json.load(open('$A/meta.json'));print(d['status']);print(d['deliverable_schema'])"

# 2) 题面要什么 uuid
cat /workspace/toolkit-opbench/tasks/moe-layer-l1/workload.jsonl

# 3) C 交了什么 uuid
python3 -c "import json;d=json.load(open('$A/skill/results/bench_std.json'));print([s['uuid'] for s in d['shapes']])"

# 4) 死链核验
grep -n 'Plugins/ops/\.\./scripts' "$A/CLAUDE.md"
ls "$A/skill/Plugins/scripts/op_bootstrap.py"    # No such file
ls "$A/skill/scripts/op_bootstrap.py"            # 存在，52 KB

# 5) 模板源头
grep -n '{plugin}/\.\./' /workspace/toolkit-opbench/harness/arms/c.py

# 6) A 没有 L2 flush，D 有
grep -nE "flush" /tmp/opbench-run/arm-A/moe-layer-l1/attempt-1/bench_final.py    # 无输出
grep -nE "flush" /tmp/opbench-run/arm-D/moe-layer-l1/attempt-1/scripts/bench.py  # flush_mb=32
```


---

## 10. 方向更正（2026-12-01 19:40，业主裁定）

上一版 §8 里我把 F5 写成「遇到没卡覆盖的任务，降级到裸 CC 交卷」——**这个提法是错的，业主已否定**。

> **正确方向：没有卡覆盖的，自己建卡。**

理由站得住：这次 A 臂证明「没卡也能赢」只是巧合（A 有 30 轮通用探索，我们有 20 分钟），
它不能成为我们不建卡的理由。降级交卷 = 承认引擎在新任务上无用，那引擎就没有存在意义。

所以 F4 与 F5 合并成一件事：**让「建卡」真的能覆盖新任务形态，而不是只覆盖单算子。**

### 10.1 卡住的是哪一环（已定位，比想象的窄）

「题目 → 正确的 bench_std.json」这条链有四环：

| 环节 | 现在能不能用 |
|---|---|
| `workload.jsonl`（uuid + axes） | ✅ 题面自带，机器可读 |
| `shapes.yaml`（uuid → params） | ❌ **op_bootstrap 只收单数 `--shape "M=8192,H=4096"`，造不出题面的 uuid** |
| `candidates.yaml` 的 `--shapes a,b` | ❌ **写死在 yaml 里** |
| `bench/ab.py --shapes` 多档 | ✅ **已经是通用的**（`ab.py:151` 逗号分隔，查 shapes.yaml） |
| `bench_std.json` 的 uuid | ✅ 自动来自 shape 名 |

**四环里三环已经是通的。** 唯一断的是 `op_bootstrap` 不会从 `workload.jsonl` 生成 `shapes.yaml`。

⇒ 这次 MoE 交错 uuid，**根因不是「建卡工具不够聪明」，是「建卡工具根本没被接上题面」**。

### 10.2 「层」的表达也没那么难

`--pattern` 是 5 值枚举（elementwise / elementwise-2in / reduce / gather / gemm），
全用在 5 个地方：`compute_bytes` / `build_semantics` / `build_baseline_ref` /
`build_atlas_variants` / `build_candidates_yaml` —— **全是 floor 与元数据，没有一处参与测量**。

测量路径 `engine/templates/ab_generic.py` 已经能测**任意入口**（经 `_common.get_runner`）。
所以加一个 `--pattern layer` 只影响 floor 怎么算，不影响能不能测。

而且层的 floor 反而更好算：**N 段 × 单次 launch 成本**。
`op-moe-gating-curated` 自己的归因写着「单次 kernel launch 实测 ~26µs」——
A 臂用 CUDA graph 把 6 次 launch 收成 1 次，赢的就是这一项。
这条 floor 能直接告诉 agent「先去做 graph 捕获，别急着调 tiling」。
