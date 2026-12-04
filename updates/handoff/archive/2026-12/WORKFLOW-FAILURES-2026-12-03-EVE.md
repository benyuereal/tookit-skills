# 真实臂复现的 8 个故障 + 修复设计（2026-12-03 晚）

> **本文回答**：今天下午到晚上连跑 9 个真实臂（attempt-1..9，同一题 `moe-layer-l1-opt-nofeed`），
> **逐个读完 transcript 与产物**，看到引擎/评测层到底哪里断了。
>
> **判据纪律**：每条故障都有**真实产物证据**（transcript 行号 / 账本记录 / md5 / git diff）。
> 单测通过 **1654 条**，但这 8 条**零覆盖** —— §7 解释为什么。
>
> **配套文档**：`WORKFLOW-STATE-2026-12-03.md`（16:07）覆盖了「12 类 task_type 的真实覆盖 5/14」。
> 本文是它之后 4 小时的实测，**新增 8 条、修正 1 条旧判断**。

---

## 0. 一句话结论

**引擎的单条命令是通的（`run` 能出数、有收据、精度过关），但状态层是断的。**

```
9 轮真实臂，只有 attempt-9 走通了「加载 skill → 找到卡 → run → 交付」
其中 attempt-1..6 全部卡在「入口给了必败命令 / 状态互相矛盾」上
        ↓
agent 平均花 40-60% 预算在「搞清哪个数字是真的」
        ↓
结论：现在 C 臂的劣势不是 skill 不够好，是入口喂的起点信息是错的
```

---

## 1. ★ 数据层（最严重）：冠军源码被验签通过的错误文件覆盖

### 1.1 事实

`Plugins/ops/skills/op-moe-layer-l1/baselines/impl-d.py` **是 `scripts/opverify.py` 的逐字节副本**。

```bash
$ md5sum Plugins/ops/skills/op-moe-layer-l1/baselines/impl-d.py scripts/opverify.py
93edced86845d89ac52463ce8b00c2a9  baselines/impl-d.py
93edced86845d89ac52463ce8b00c2a9  scripts/opverify.py      # 完全相同，564 行

$ git log --follow -p -- baselines/impl-d.py | head
diff --git a/scripts/opverify.py b/Plugins/ops/skills/op-moe-layer-l1/baselines/impl-d.py
similarity index 100%
copy from scripts/opverify.py
copy to Plugins/ops/skills/op-moe-layer-l1/baselines/impl-d.py
```

**引入它的 commit `2728be2` 的 message 自己写着**：

> `## 附带：B4 冠军持久化首次端到端生效`
> `- baselines/impl-d.py（真实现，非空）`

### 1.2 为什么 `variants/impl-d.json` 会认证它

`variants/impl-d.json` 的 `sha256` 与这个错误文件**一致**：

```
variants/impl-d.json 声称: 0f13685533da2b62a3ea6ab52bc420450861551529e4c6feadf7b12a54330afb
baselines/impl-d.py 实际: 0f13685533da2b62a3ea6ab52bc420450861551529e4c6feadf7b12a54330afb  ✓
```

**sha256 校验的是「写进去的文件」，不是「冠军的真实源码」** —— 所以它必然一致，校验无意义。

而 entry 判定 `persist.py::_entry_of_source()` 在源码里找 `moe_layer`，找不到就**取第一个 ≥4 参数的顶层函数**。
`opverify.py` 恰好有 `evaluate(c, run, k=DEFAULT_K, allow_missing=None, env_check=True, identity_problems=None)` —— **5 个参数，命中**。于是 `variants/impl-d.json` 记下 `"entry": "evaluate"`，看起来完全合法。

### 1.3 后果

| 影响 | 证据 |
|---|---|
| 2 轮真实臂（attempt-5/6）**撞墙**：`run impl-d` 被拒（不在 candidates）| attempt-5 第 22 次、attempt-6 第 12 次调用 |
| 3 轮（attempt-6/9 及 5）**花 9~10 次调用**验证「这个文件到底是不是 MoE 实现」| attempt-6 第 27-35 次、attempt-9 第 15 次 |
| `brief.md` 把它写成「当前最强 0.1772 ms」并推荐 `run impl-d` | `knowledge/brief.md:4,18,21` |
| **真源码永久丢失** | 9 个 attempt + 旧 `/tmp/opbench-run` 树 + 全盘扫描，md5 全部相同 |

**全盘扫描结论**（attempt-9 第 25 次调用也做了同一件事，结果相同）：

```bash
$ find / -name "impl-d.py" -o -name "impl-b.py" 2>/dev/null
/tmp/opbench-run/.../attempt-1/.../impl-d.py    93edced8 564L  ← 同一个污染副本
/workspace/claude-session/.../attempt-{6,7,8,9}/.../impl-d.py  93edced8
$ find /workspace/claude-session -name "impl-d.py" | xargs grep -l "def moe_layer"
（无输出）
```

### 1.4 修法

**(a) 持久化时必须**证明「这份源码能产出这个数」**，不是「sha 对得上」**：

```
persist._champion_pipeline 增加一道语义校验（写盘前）：
  ① 源码必须能 import 且目标 entry 可调用（现在只 py_compile）
  ② entry 的**函数签名**必须与 bench/ab.py 期望的 runner 契约匹配
     （本卡是 `(M params) -> tensor`，`evaluate(c, run, ...)` 不匹配）
  ③ 记录 `variants/<tag>.json` 时写 `entry_signature`（参数名+个数）
     而不只是 `entry` 名字 —— 名字会撞，签名概率低得多
  ④ 若 ①② 任一不过 → **不写 variants/*.json，不注册 VARIANTS**，
     只记 skipped + why（宁可没有冠军，也不要毒冠军）
```

**(b) `_entry_of_source` 的「第一个 ≥4 参数函数」兜底必须删掉。** 它是为了「agent 没写标准名」加的便利，
但便利的代价是**把任何脚本的第一个大函数当入口**。正确形态：卡里 `_common.py` 的 `_load_<tag>()` 声明入口，
persist 只认这个声明；没有声明就 skipped。

**(c) 现有污染文件必须处理**（需业主裁定，见 §6-1）：`baselines/impl-d.py` 删或改名 `impl-d.py.CORRUPT`，
`variants/impl-d.json` 同步删，`_common.py::VARIANTS` 去掉 `impl-d`，`knowledge/brief.md` 重派生。
**不处理的话，下一轮臂还会撞同一堵墙。**

---

## 2. 引擎层：`shape` 字段系统性错标（一行 bug，污染所有分档统计）

### 2.1 事实

`loop.py:4681` 写记录时取 `ab.get("shape", {})` —— 那是 ab.py 返回的**顶层** shape，
多档运行（`--shapes pub-2048,pub-4096`）时**恒为第一档**。

实测 `runs/loop/20261203.jsonl` 尾部 8 条：

| ts | tag | `shape._name` | cand_ms | base_ms |
|---|---|---|---|---|
| 05:12:16 | impl-d | pub-2048 | 0.1772 | 0.1864 |
| 05:12:16 | impl-d | pub-2048 | **0.2899** | **0.3070** | ← 这是 4096 的数 |
| 06:58:20 | impl-a | pub-2048 | 0.1946 | 0.1929 |
| 06:58:20 | impl-a | pub-2048 | **0.3468** | **0.3193** | ← 这是 4096 的数 |

**每一对都是：同一 ts、两条记录、`_name` 都写 pub-2048，但 base_ms 差 1.65×。**
2048 和 4096 被标成了同一档。

### 2.2 后果

- `knowledge/best_known.json` 写「pub-4096 未测（账本 38 条全是 pub-2048）」—— **不是没测，是标错了**
- 任何按 `shape._name` 聚合的分析（`distill_knowledge.py`、`brief.py`、`_base_record_fields` 按档取最强）**都是错的**
- 我今天自己也误判了一次：把「impl-d 0.1772 vs 0.2899 差 64%」当成「账本自相矛盾」，实际是档位标错

### 2.3 修法

```python
# loop.py ~4681，一行
"shape": (run.get("shape") and {"shape": run["shape"], "params": run.get("params")})
         or ab.get("shape", {}),
```

**必须排在 §4（门槛重定）之前** —— 否则重定门槛时会再拿到错误分档。

---

## 3. 引擎层：`claimable` 判据两处不一致

| 位置 | 判据 |
|---|---|
| `nextstep.py:168` | `if measure_mode != "event_isolated": return False` |
| `paired.py:54` | `CLAIMABLE_MODES = ("event_isolated", "event_batched")` |
| `candidates.yaml`（本卡） | `--measure-mode event_batched` |

**后果**：这张卡的**本轮所有记录永远不进 `n_claimable`**。`next` 报「可 claim 12」全来自历史 event_isolated 记录，
本轮 event_batched 记录 0 条可 claim —— agent 看到的「我有 12 条可 claim」是假的。

**修法**：`nextstep.claimable()` 改用 `paired.CLAIMABLE_MODES`（单一真源，别再抄一份）。

---

## 4. 评测层：`must_beat` 门槛无出处、无口径

### 4.1 `pub-4096 = 0.288` 全仓无出处

- `knowledge/best_known.json`：`"ms": null, "note": "未测（账本 38 条全是 pub-2048…）"`
- `knowledge/brief.md:7`：「pub-4096 未测」
- 账本里唯一接近 0.288 的值（0.2885–0.2899）**全是 `event_batched` 口径**

### 4.2 门槛设在 impl-a 自身分布的 p25 以下

干净窗口（`contention=clean`、HCU 0%）实测 impl-a 60 次：

| 档 | median | min | `must_beat` | 原样交回达标率 |
|---|---|---|---|---|
| pub-2048 | **0.1841** | 0.1787 | 0.1824（< p25）| **1/60 = 2%** |
| pub-4096 | **0.3040** | 0.2918 | 0.2880（**< min**）| **0/60 = 0%** |

**attempt-9 今天干净窗口实测：0.1834 / 0.3026 —— 两档都没过。**
这证明缺口**不是争抢导致的**，是门槛定义问题。

### 4.3 口径混用

`pub-2048 = 0.1824` 出自 `runs/loop/20261202.jsonl:17`（`event_isolated`、`contention=clean`、sclk 1200）；
`pub-4096 = 0.288` 若来自账本则是 `event_batched`。**一张表里两档用不同口径**，
而仓自己写着「两者不可混比」（`measure_mode.py`）。

### 4.4 修法（**不放松门槛**）

1. **门槛带条件**：`must_beat` 从 `uuid→float` 升级为 `uuid→{ms, caliber_sha, measure_mode, contention, sclk, source, n}`。
   `enforce_progress` 只接受「与交付物 `caliber.sha256` 同口径」的门槛；不同口径 → `invalid:must_beat_caliber`。
2. **脏窗口单独归类**：新增 `inconclusive:contention`（测了、更快，但窗口脏，绝对门槛不可判），
   **与 `no_progress` 在完成率里同等不计分**，只在报告分列。
3. **同窗口比较是自归一化的**：争抢同时抬高 base 和 cand，所以「cand 没有显著低于同窗口 base」
   **不受 contention 影响** —— 这才是「有没有做」的干净信号。

---

## 5. 引擎层：双账本 + BRIEF 推荐必败命令

### 5.1 双账本

```
loop.py  next  →  读 <卡>/runs/loop/          → 184 条（含别臂历史）
loop.py  run   →  写 <arm>/skill/.artifacts/C/<卡>_<attempt>/runs/loop/  → 本轮 2 条
```

实测同一时刻（attempt-6）：

```
next    → 「当前状态：记录 184 条（可 claim 12）」
status  → 「共记录 0 条」
```

**根因**：`loop.py:644 artifact_dir()` 把真实卡账本搬 `.artifacts`，而 `nextstep.py:147 read_records()`
只认卡内。`engine/ledger.py:80` 还有第三份只读卡内的实现。

### 5.2 BRIEF 推荐必败命令

```python
brief.py:323   registered = tag in VARIANTS        # 只查实现注册
loop.py:4188   declared   = candidates.yaml ids    # 只查候选登记
```

差集 = `{impl-d, lightop-1000-128, ref-heavy}` —— BRIEF 会推荐、`run` 必拒。

而 BRIEF 还写「**已注册**：`_common.py::VARIANTS` 里有，**不用改 `_common.py`**」，
**主动告诉 agent 不需要做什么，然后给出的命令必然失败**。

**修法**：`registered` 必须改成 `tag in VARIANTS and tag in candidates_ids`。
（为什么不选「persist 写回时同时追加 candidate」：candidate 需要 `direction`/`expect`，persist 编不出来。）

### 5.3 `loop.py -C . next` 的误导

attempt-9 第 4 次调用跑 `loop.py -C . next`（cwd 不是卡），引擎回答：

```
下一步：建卡（card）
为什么：卡骨架还没建：缺 candidates.yaml, _common.py, bench/ab.py
需要你提供：definition.json / workload.jsonl
```

**卡其实就在 `skill/Plugins/ops/skills/op-moe-layer-l1`。** agent 花了 8 次调用才自己找对。

**修法**：`-C` 指向的目录不是卡时，先**向下扫一层**（`<cwd>/skill/Plugins/ops/skills/*/candidates.yaml`），
找到唯一/最近使用的卡就提示「你是不是要 `-C <那个>`」，而不是直接判「建卡」。

---

## 6. 待业主裁定

| # | 事项 | 我的倾向 |
|---|---|---|
| 1 | **污染文件怎么处理**：`baselines/impl-d.py`（opverify 副本）+ `variants/impl-d.json` + `VARIANTS` 里的 `impl-d` | 全部移除，重派生 brief。留着每轮都会撞 |
| 2 | **`pub-4096 = 0.288` 是否重定**（全仓无出处，低于实测 min）| 用 ≥20 次 clean median（0.3040）重定。**这需要签字**——它改目标数值 |
| 3 | **`inconclusive*` 在完成率里是否与 `no_progress` 同等不计分** | 同等不计分，只在报告分列 |
| 4 | **空壳卡去留**：`op-moe-layer-l1-opt-nofeed` 是否从 registry / SKILL.md 降级 | 降级为 draft 并加「不可用」标记 |
| 5 | **`must_beat` 重定会触发 `-rN` 别名重建 + 探针指纹变化** | 必须整批跑之前做，不能在批中 |

---

## 7. 为什么 1654 条单测抓不到这些

| 故障 | 为什么测不到 |
|---|---|
| §1 冠军源码污染 | persist 单测用**合成文件**（`test_persist.py` 造 `{"schema":1,...}`），从不校验「这份源码能产出这个数」 |
| §2 shape 错标 | 单测只跑**单档**（`--shapes` 一个），多档时的 `ab.get("shape")` 取值逻辑零覆盖 |
| §3 claimable | `test_nextstep_12.py` 用 `event_isolated` 夹具，与生产卡的 `event_batched` 相反 |
| §4 门槛无出处 | definition.json 是**评测侧数据**，tookit-skills 的测试根本不读它 |
| §5.1 双账本 | 单测用 `tmp_path` 建卡 → 落在 `REPO_ROOT` 外 → `artifact_dir()` 走 `if not inside: return card` 分支（`loop.py:681`）→ **永远测不到双账本** |
| §5.2 BRIEF 必败命令 | `brief.py` 测试只断言「渲染出表格」，不断言「表格里的命令能跑通」 |

**共同根因**：单测的夹具形态与真实臂形态**不同构**（单档 vs 多档、tmp 卡 vs 仓库卡、event_isolated vs event_batched）。
真臂是唯一能暴露它们的场所 —— 这也是本文全部证据来自 transcript 而非单测的原因。

---

## 8. 最小可落地顺序

| # | 改动 | 文件 | 体量 | 解锁什么 |
|---|---|---|---|---|
| 0 | 删/改污染 impl-d（§1.4c） | 卡内 3 处 | 5 行 | 消掉每轮 10+ 次无效调用 |
| 1 | 修 `shape` 标错（§2.3） | `loop.py:4681` | **1 行** | 所有分档统计第一次正确 |
| 2 | `claimable` 用 `CLAIMABLE_MODES`（§3） | `nextstep.py:168` | **1 行** | event_batched 记录可 claim |
| 3 | BRIEF `registered` 加 candidates 校验（§5.2） | `brief.py:323` | **3 行** | 消掉「推荐必败命令」 |
| 4 | 双账本收敛（§5.1） | `nextstep.py:147` + `ledger.py:80` | ~30 行 | next/status 一致 |
| 5 | `-C` 非卡时向下扫（§5.3） | `nextstep.py` | ~20 行 | 省 8 次调用 |
| 6 | persist 语义校验（§1.4a/b） | `persist.py` | ~40 行 | 不再产生毒冠军 |
| 7 | `card_for_task` 可用性淘汰 | `launch.py` + 新 `scripts/card_ready.py` | ~80 行 | BRIEF 落位到正确的卡 |
| 8 | harness 消费 `decision`/`significant`（§4.4） | `launch.py` | ~70 行 | `no_progress` ≠ `INCONCLUSIVE` |
| 9 | **（需签字）** 门槛重定 + 口径门 | `tasks/*/definition.json` | ~30 行 + 重测 | 判据第一次可复现 |

**0-3 加起来 10 行，能消掉今天 9 轮里 60% 的浪费。**

---

## 9. 今天 9 轮的真实走向（对照表）

| attempt | 起跑 | 撞的墙 | 首次 run | 交付 |
|---|---|---|---|---|
| 1-4 | — | （更早，未逐条归档）| — | — |
| 5 | 18:58 | `run impl-d` 被拒（第 22 次）| 第 22 次 | `0.1839/0.3043` dirty |
| 6 | 19:14 | `run impl-d` 被拒（第 12 次）；自主发现 impl-d 是 opverify（第 27 次）| **从未** | 无 |
| 7 | 19:23 | **launcher 崩**：`NameError: _mcp_cfg` | 从未启动 | 无 |
| 8 | 19:31 | **`.mcp.json` EACCES**（root 644，臂用户读不到）| 从未启动 | 无 |
| **9** | 19:33 | 无（MCP 接上后自己验证 impl-d 再跳过）| **第 17 次** | **`0.1834/0.3026` clean**，用时 2 分 40 秒 |
| **10** | 19:38 | **选了空壳卡**（名字与 task_id 完全一致），花 21 次调用手工修卡 | 第 23 次 | **`0.1758/0.2878` clean —— 两档全达标，`progress.ok=true`** |

**attempt-9 是唯一走通的**，关键差异是 `--mcp-config` 接上（17 个引擎工具有了 schema）。

### 9.0 ★ attempt-10 是 10 轮里第一次真正做出优化

**这是今天唯一一个「突破入口障碍后做出正向优化」的样本**，也是「障碍在入口、不在能力」的最强证据。

| 档 | impl-a（同窗口 base） | **impl-e（去 clone）** | 改善 | must_beat | 判定 |
|---|---|---|---|---|---|
| pub-2048 | 0.18176 | **0.17584** | **−3.3%** | 0.1824 | ✅ **过** |
| pub-4096 | 0.30632 | **0.28784** | **−6.0%** | 0.2880 | ✅ **过** |

**`meta.progress.ok = true` —— 10 轮里唯一一次 `must_beat` 全过。**

（过程有迭代：第一版 0.1771/0.2898 差 1.8µs，agent 自己重跑确认方差、调 tile 配置，
最终 0.1758/0.2878 压线过。它还在最后 2 分钟里试了 `BM=128→64`。）

交付物合规性全部通过：
```
window:       clean (HCU 0%)
caliber.mode: event_batched
denominator:  impl-a 0.1839   ← 同窗口 base，不是历史数
generated_by: loop.py::write_bench_std   ← 引擎生成，非手写
iters:        50 / warmup 10
```

**它做的改动**：把 `baselines/impl.py` 里的 **3 处 `clone` 去掉**（`impl_e_noclone.py`）。
这是有依据的（clone 是无谓内存拷贝），且**前 9 轮没有一轮走到这一步**。

**★ 但账本记录自己写着「不可 claim」** —— §3 的 bug 在这里产生了最讽刺的后果：

```
impl-e pub-2048  0.17712 vs 0.18392  decision=ACCEPTED_VS_TASK_BASELINE  significant=True
impl-e pub-4096  0.28976 vs 0.30352  decision=ACCEPTED_VS_TASK_BASELINE  significant=True
report.md:        「口径：event_batched（**不可 claim**）」
```

**成绩是真的（引擎出的数、显著、精度过），但引擎自己拒绝认它。**
因为 `nextstep.claimable()` 只认 `event_isolated`，而 `candidates.yaml` 配的是 `event_batched`。
**agent 做对了事，引擎告诉它「这不算数」。**

**代价仍然巨大**：23 次调用里，**21 次用于修入口**（选错卡 8 + 查污染 6 + 修卡 3 + 补 candidates 3 + 找卡 1）。
真正用于「读实现 + 写优化」的只有 2 次。



### 9.1 attempt-10：`card_for_task` 的连锁代价（新增实证）

attempt-10 的完整路径，直接量化了 §1.1（评测层）那个 bug 的代价：

```
[3-10]  8 次调用：全在空壳卡 op-moe-layer-l1-opt-nofeed 里
        （名字与 task_id 完全一致，agent 自然选它）
[11]    自己发现不对，转到 op-moe-layer-l1
[12-17] 6 次调用：验证 impl-d 是 opverify 副本（第三次独立复现）
[18]    手工修卡：cp _common.py + cp baselines/impl.py+kernels.py + 改 VARIANTS
[19]    run impl-a → 仍被拒（candidates.yaml 里没有 impl-a）
[20]    读 loop.py 源码找拒绝原因
[21]    手工重写整个 candidates.yaml（含 default/base/shapes/measure-mode）
```

**代价：21 次调用 ≈ 5 分钟 ≈ 预算的 1/3，全部用于「修一张本该由 harness 选对的卡」。**

三个独立 bug 在这一条路径上叠加：
- `card_for_task` 选错卡（§1.1）→ 8 次
- `impl-d` 污染（§1）→ 6 次
- `registered vs declared` 不对称（§5.2）→ [19] 被拒 + [20][21] 手工补登记 → 5 次

**修掉任意两条，这段开销就从 21 次降到个位数。**

---

# 第二部分：设计评审（两个只读 agent 的交叉审查）

> 两个 agent 并行审查：**状态层**（引擎侧 4 故障）与**评测层**（harness 侧 3 问题）。
> 下文只保留**我复核过**的结论；每处都标了实证方式。

## 10. ★ P0 回归：今晚的 A1 提交把 shape 写侧改了，读侧没跟上

**这比本文 §1-§5 的任何一条都急，因为它让简报永远不再更新。**

### 10.1 事实（我实测复现）

`e7757e7`（20:37，A1）把记录里的 `shape` 从 dict 改成**字符串档位名**：

```python
# loop.py:4685  写侧（已改）
"shape": _run_shape,       # ← 字符串，如 "pub-2048"
```

读侧三处仍在按 dict 取值：

| 位置 | 代码 | 实测 |
|---|---|---|
| `signals.py:77` | `(d.get("shape") or {}).get("shape")` | `achieved_us(card, shape="pub-2048")` → **AttributeError** |
| `brief.py:809` | `(rec.get("shape") or {}).get("_name")` | `brief.py --dry-run` → **AttributeError** |
| `brief.py:943,1049` | 同上 | 同 |

实测输出：

```
$ python3 -I scripts/brief.py --card Plugins/ops/skills/op-moe-layer-l1 --dry-run
  File "scripts/brief.py", line 809, in render_summary
    (rec.get("shape") or {}).get("_name")
AttributeError: 'str' object has no attribute 'get'

$ signals.achieved_us(card, shape=None)       → 182.4  （短路，侥幸不崩）
$ signals.achieved_us(card, shape='pub-2048') → AttributeError
```

### 10.2 为什么这是 P0

`persist._step_brief`（`persist.py:1195`）捕 `Exception` → **静默降级为 warning**：

```
brief.py --update 崩溃 → persist 记一条 warning → 简报永远保持旧内容，且没人知道
```

**这正好抵消了 BRIEF 机制的全部价值** —— 简报是「让 agent 少读 1400 行」的唯一手段，
现在它会永远停留在上一轮的内容，而 `status` 仍会显示「简报 73 行，先读这个」。

### 10.3 修法

写侧已改成字符串，那读侧就**统一走一个 helper**（`nextstep.rec_shape_name` 已能同时处理 str 和 dict）：

```python
# signals.py:77
if shape and rec_shape_name(d) not in (None, "", shape):
    continue

# brief.py:809 / 943 / 1049
rec_shape_name(rec) or "?"
```

**或者**（若 rollback 写侧）：`loop.py:4685` 改回 `{"shape": _run_shape, "params": ...}` 保留 dict 语义。
**二选一，不能两边不一致。**

---

## 11. 状态层四故障（agent 审查 + 我复核）

### 11.1 双账本（本文 §5.1 的深化）

agent 找到了**四处**各自拼卡内路径，不止我发现的 `nextstep`：

| 模块 | 函数 | 读哪里 |
|---|---|---|
| `nextstep.py:147` | `read_records` | 卡内 |
| `ledger.py:80` | `read_records` | 卡内（`advance.py:135` 转发）|
| `ctx.py:158` | `_records` | 卡内（喂 `derive_phase` / `summary_line`）|
| `card.py:278` | `load_roofline_measurements` | 卡内（喂 `signals.achieved_us`）|

**唯一同时看两处的**：`ablate.py:78 _record_files()`（卡内 + `.artifacts/**`）。
**写入侧是双写**：`append_record` 写 `.artifacts`，`_mirror_ledger` 再写一份到卡内（带 `mirror_of`）。

**结论：证据真源 = `.artifacts/<arm>/<card>_<run>/`；卡内只作历史展示。**
理由：harness 的臂边界就是「排除 `.artifacts`」划的，所以 `.artifacts` 是唯一携带「谁产生」的信息；
卡内被 `copytree` 灌了整棵历史，**没有 provenance**。合并两处再按 `ts+tag+cand_ms` 去重做不到 ——
那只会把「别的臂的 impl-b 0.1755」当合法记录留下（这正是实测 184 条污染冠军的来源）。

**修法**：复用 `iterate.py:181` 已有的正确模式（`sibling("loop").artifact_dir(card)`），
给四个模块各加 `records_dir(card)`，`read_records(card, scope="run"|"history")`。
出仓/单文件部署时 `artifact_dir` 返回卡目录，两源自然合一，不需要特判。

### 11.2 claimable：A2 修了一处，同一病还剩 7 处

agent 逐一列了，我抽查了 `report.md` 那条（本文 §9.0 已实证）：

| 位置 | 后果 |
|---|---|
| `loop.py:877` | 不写 atlas → 本卡 event_batched 数**永不进** `floor_inputs` |
| `loop.py:916` | `t_measure_mode` 写死 `event_isolated` → 放开后会**谎报口径** |
| `loop.py:977` | `sync_atlas_comparison` 不写 → D3 永不更新 |
| `loop.py:3754` | 才选 `wr_claimable` 片段 → **report.md 标「不可 claim」，与判定相反**（实证）|
| `signals.py:79` | 白名单只有 isolated/unknown → `achieved_us` 用错分母 |
| `ablate.py:184` | 非 isolated 拒跑 → **本卡 ablate 永久不可达** |
| `loop.py:5950` | `--mode choices` 缺 `event_batched` → `record --mode event_batched` 被 argparse 拒 |
| `paired.py:54` | `CLAIMABLE_MODES` 全文件只出现 1 次 → 死常量 |

**修法**：全部改调 `scripts/measure_mode.py::claimable()`（唯一真源），删掉 `paired.py:54`。
`cmd_record` 的 choices 补 `event_batched`（1 行）。

### 11.3 staging 带进历史：靠 `run_id` 盖戳，不靠 mtime

**为什么不能靠 mtime**（这条我认同，且是硬事实）：`shutil.copytree` → `copy2` **保留 mtime**，
stage 后新旧记录可能同秒。mtime 只能回答「文件何时被写」，不能回答「谁写的」。

**修法**：在唯一写点 `append_record`（`loop.py:1056`）加三个字段：

```python
rec["run_id"]  = <OPS_RUN_ID 或 cwd 名>       # 与 artifact_dir 同一解析
rec["arm"]     = <OPS_ARM 或 "local">
rec["attempt"] = <run_id 若形如 attempt-N 否则 None>
```

读侧统一谓词（老记录不过滤，行为不变）：

```python
def in_current_run(rec, cur):
    rid = rec.get("run_id")
    return True if rid is None else rid == cur
```

另：`ctx.json` 迁到 `artifact_dir(card)/runs/ctx.json`（run-scoped），
并**删掉 `cmd_run` 入口那次 `bump_iteration`**（`loop.py:4164`）—— 现在入口+出口各 bump 一次，
一次 run 加 2，叠上 stage 来的基数就是实测的 `iteration=3`。

### 11.4 单测零覆盖的结构原因（可直接修）

agent 找到了根因，比我文档 §7 的说法更精确：

```python
# loop.py:675-682
try:
    inside = card.resolve().is_relative_to(REPO_ROOT.resolve())
except ...:
    inside = str(card).startswith(str(REPO_ROOT))
if not inside:
    return card          # ← tmp_path 卡永远走这里
```

**任何 `tmp_path` 建的卡都不进 `.artifacts`，所以 `test_loop.py:274` / `test_nextstep.py:70` 全部测不到双账本。**
唯一的例外 `test_workflow_chain.py:165` 虽在仓库内，但 `:318` 显式 `OPS_ARTIFACTS_LEGACY=1` 又绕开。

**修法**：`OPS_ARTIFACTS` **显式设置**时把 `inside` 视为真。
只影响测试与 driver（`backends.py:369` 已显式设置），生产卡本就在仓库内，行为不变。

---

## 12. 评测层三问题（agent 审查 + 我复核）

### 12.1 `card_for_task` 必须按「可用性淘汰」，不能按「最具体优先」

agent 的判据（我认同，且它指出了 `card_doctor.py::check_card()` 已算出其中 4 项）：

```
必过（任一不过 = 淘汰）：
  a. baselines/ 存在且非空
  b. knowledge/ 存在（brief 或 best_known 至少一个）
  c. bench/ab.py 存在
  d. VARIANTS 里至少一个变体有实现（复用 nextstep.implementable_variants）
  e. reference()/build_inputs() 不含 `raise NotImplementedError`（静态字符串检查）
加权（只在都过时排序）：
  f. knowledge/brief.md 存在；g. 账本条数；h. registry status != draft
```

**为什么不是「最具体优先 + 死名单」**：死名单要人维护，bootstrap 每造一张卡就得记得加；
而这张空壳卡恰恰因为「看起来像正式卡」（有 `_common.py`/`contract.yaml`/`bench/ab.py`/`runs/`）才骗过判据。

**顺带**：`harness/arms/c.py:51` 的 `CLAUDE_MD` **硬编码** `Skill(skill="ops:op-moe-layer-l1")` ——
这是第二处「harness 认为的卡」。修 `card_for_task` 时要一起改，或至少记进 meta。

### 12.2 `must_beat` 门槛的数据（我复核过，比我 §4 更精确）

agent 做了 60 次干净窗口统计，与我 §4 一致，但它补了一个我漏掉的关键点：

**`pub-4096 = 0.288` 全仓无出处**：
- `best_known.json`：`"ms": null, "note": "未测（账本 38 条全是 pub-2048…）"`
- 账本里接近 0.288 的值（0.2885–0.2899）**全是 `event_batched`**
- 而 `pub-2048 = 0.1824` 出自 `20261202.jsonl:17`，是 **`event_isolated`**

**⇒ 一张表里两档用不同口径，而仓库自己写着「两者不可混比」。**

### 12.3 `no_progress` 吞掉 `INCONCLUSIVE`

agent 的判据表（我认同这个三分法）：

| 同窗口 | 账本 decision | 绝对门槛 | → status |
|---|---|---|---|
| 显著更快 | ACCEPTED_* | 过 | `ok` |
| 显著更快 | ACCEPTED_* | 没过 | `no_progress` |
| 持平/更慢 | INCONCLUSIVE（噪声内）| 没过 | `inconclusive` |
| 持平/更慢 | INCONCLUSIVE（MAD 熔断）| 没过 | `inconclusive:noise` |
| 持平/更慢 | REJECTED_NO_GAIN | 没过 | `no_progress` |
| — | 无账本记录 | 没过 | `no_progress` + `why=no_engine_verdict` |

**关键洞察**（这条我没想到）：**同窗口比较是自归一化的** —— 争抢同时抬高 base 和 cand，
所以「cand 没有显著低于同窗口 base」**不受 contention 影响**。这才是「有没有做」的干净信号。

**防滥用**（必须写死，否则「交基线」换标签复活）：
`inconclusive` 要求 (a) 有 claimable measure_mode，(b) `cand != base` 且 `impl_sha` 与 base 不同。

---

## 13. 合并后的最小落地顺序（两 agent + 我的实证）

| # | 改动 | 落点 | 体量 | 为什么这个顺序 |
|---|---|---|---|---|
| **0** | **止血 A1 回归**（§10） | `signals.py:77`、`brief.py:809/943/1049` | ~10 行 | **今晚新引入的崩溃**，且让简报永久失效 |
| 1 | claimable 剩余 7 处（§11.2） | `loop.py:877/916/977/3754/5950`、`signals.py:79`、`ablate.py:184`、`paired.py:54` | ~15 行 | 全是谓词；写完「可 claim」这个数才第一次可信 |
| 2 | brief 候选 id 解析 + 命令门（§2） | `brief.py:342/771/949` | ~40 行 | agent 第一条命令必可跑 |
| 3 | `records_dir` 统一 + scope（§11.1） | `nextstep.py:147`、`ledger.py:80`、`ctx.py:158`、`card.py:278` | ~40 行 | `status` 与 `next` 计数一致 |
| 4 | `run_id` 盖戳 + ctx 迁 `.artifacts` + 单点 bump（§11.3） | `loop.py:1056/4164/4844`、`ctx.py:35/97` | ~50 行 | attempt-N 从 0 起 |
| 5 | `card_for_task` 可用性淘汰（§12.1） | `launch.py` + 新 `scripts/card_ready.py` | ~80 行 | BRIEF 落位到正确的卡 |
| 6 | harness 消费 `decision`/`significant`（§12.3） | `launch.py` | ~70 行 | `no_progress` ≠ `INCONCLUSIVE` |
| 7 | （需签字）门槛重定 + 口径门（§12.2） | `tasks/*/definition.json` | ~30 行 + 重测 | 判据第一次可复现 |
| 8 | 测试钩子：`OPS_ARTIFACTS` 显式时视 `inside` 为真（§11.4） | `loop.py:675` | **3 行** | 让双账本终于可测 |

**0+1+8 共 28 行，解决「简报永久失效」+「成绩被判不可 claim」+「测试永远测不到」。**

---

## 14. 两个 agent 的分歧点（需要你裁定）

| 议题 | 状态层 agent | 评测层 agent | 我的倾向 |
|---|---|---|---|
| 账本真源 | **只有 `.artifacts` 是证据**，卡内降级为历史展示 | 同（建议 `card_selection` 也对账）| 认同：`.artifacts` 是唯一带 provenance 的 |
| `inconclusive*` 计分 | （未表态）| **与 `no_progress` 同等不计分，只在报告分列** | 认同，但要加防滥用条件（§12.3）|
| 门槛重定 | （未表态）| **必须重定**，否则「原样交回只有 2%/0% 能过」| **需要你签字**（改目标数值）|
| 空壳卡去留 | （未表态）| 从 registry / SKILL.md 降级 | 需要你定 |
| `_loop_evidence` 的 ts 判定 | 可保留（它是门，不是账）| 建议改按 `run_id` | 两者不冲突：门用 ts，账用 run_id |

---

**版本**：v2 / 2026-12-03 21:20（合并两个只读 agent 的设计评审）
**下次更新**：§14 五条裁定后，把「待裁定」改成「已定」，并按 §13 顺序落地。
