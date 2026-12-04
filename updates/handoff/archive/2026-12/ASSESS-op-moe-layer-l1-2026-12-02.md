# ASSESS · op-moe-layer-l1 做得怎么样 — 2026-12-02

> 作者：lead。全部数字来自 `/tmp/e2e/skill/Plugins/ops/skills/op-moe-layer-l1` 现场读取。
> 一句话：**验证了「能正确拒绝坏东西」，完全没验证「能造出更好的东西」。**

---

## 0. 结论

| 维度 | 完成度 | 判据 |
|---|---|---|
| 卡结构 | ✅ 完整 | 11 个文件齐全（bootstrap 生成 + 人工补充） |
| 测量准确性 | ✅ 好 | 复现 A 臂手写结果，误差 1% |
| 拒绝路径 | ✅ 已验证 22 次 | 5 个候选全部正确判慢 |
| 正确性门 | ✅ 工作 | 用题面 atol=0.05，不是默认 1e-2 |
| 五元组 | 🟡 8/24 条 | `f82a871` 之后才完整，之前全 None |
| **优化能力** | ❌ **0 次尝试** | **所有候选 `expect: 慢`，无一预期更快** |
| 自有实现水平 | ❌ **慢 2.7 倍** | 最快 lightop 0.5014 vs A 臂 0.1864 |

---

## 1. 做成的

### 1.1 拒绝路径确实通了

24 条记录，22 条 `REJECTED_NO_GAIN`，方向全对：

| 变体 | 最快中位 | 相对 impl-a | 判定 |
|---|---|---|---|
| `impl-a`（A 臂交付） | **0.1864 ms** | — | 基线 |
| `lightop-persist` | 0.5014 ms | +169% | REJECTED |
| `lightop-577-64` | 0.6930 ms | +272% | REJECTED |
| `lightop-568-32` | 0.8965 ms | +381% | REJECTED |
| `lightop-500-16` | 0.9963 ms | +434% | REJECTED |
| `fused-gate` | 14.9757 ms | +7907% | REJECTED |

`fused-gate` 的 `expect_basis` 写着「Triton 单 kernel gate，替掉 torch 的 5 次派发」——
听起来完全合理，实测慢 **80 倍**。系统没被这个名字骗过去。

### 1.2 测量准确性：1% 复现（这是被埋没的成就）

| 形状 | A 臂手写 | 本卡实测 | 差 |
|---|---|---|---|
| M=2048 | 0.1832 ms | 0.1864 ms | **+1.7%** |
| M=4096 | 0.3024 ms | 0.3054 ms | **+1.0%** |

跨独立实现、独立测量脚本、独立时间窗口，差 1%。
**说明这套口径是准的** —— 之前所有「数字不可比」的问题不在测量本身。

### 1.3 五元组修复可验证

按提交 `f82a871`（02:33）切分：

```
前 16 条：五元组 0/5   全 None
后  8 条：五元组 5/5   caliber_sha256=9fc09c48, impl_sha256=a756a1e8…,
                       sclk_mhz=1200, contention=clean, denominator_variant=impl-a
```

不是「grep 到字段存在」，是**同一张卡上前后对比**。

### 1.4 正确性门用的是题面容差

`acc_ok=True, tolerance=0.05`，对应题面 `definition.json` 的 `atol=0.05`。
不是 judge 原来的 `1e-2` 默认值（那会让 cos=0.9999945 的正确实现被误杀）。

---

## 2. 没做成的

### 2.1 24 条迭代，没有一次是冲着「变快」去的

`candidates.yaml` 里 7 个候选的 `expect` 原文（逐字）：

```
impl-a           仅取基线；不声称收益
lightop-1000-128 比 lightop 原生链快          ← 唯一带"快"字
lightop-persist  比 impl-a 慢（用于验证拒绝路径）
lightop-577-64   比 impl-a 慢（用于验证拒绝路径）
lightop-568-32   更慢
lightop-500-16   更慢（lightop 回落档）
fused-gate       待测
```

**准确的说法是：没有一条预期比当前最强者（`impl-a`）更快。**

唯一带"快"字的那条是 `lightop-1000-128`——它预期比 **lightop 自己的原生链**快，
不是比 `impl-a` 快。这类"内部相对进步"在表里看起来像增长方向，实际上
离当前基线还差 2.7 倍。

22 条 `REJECTED` 全是事先预测到的结果 —— 这是**负对照实验**，不是优化。

> 我第一版写成「没有一个预期更快」，是把 `比 lightop 原生链快` 误当成增长方向了。
> 这正好说明这个判据用字符串匹配是靠不住的，见 §5。

### 2.2 头号数字不是我们的成绩

```yaml
- name: impl-a
  source: baselines/impl.py（A 臂交付）
```

0.1864 ms 是裸 CC 那臂写的实现被我们测了一遍。**卡的头号数字 ∈ A 臂的成果。**

### 2.3 我们自己的实现慢 2.7 倍

最快的自有实现是 `lightop-persist` 0.5014 ms，A 臂 0.1864 ms。

而且注意分布：四个 lightop 档位全在 0.50–1.00 ms 的窄带里。
**这不是 10% 的调参差距，是 2.7 倍的实现差距。** 继续在这个参数空间里采样，
天花板大概到不了 A 臂。

### 2.4 `iters` 在 24 条记录里完全缺失

五元组字段齐了，但**每次测了多少次迭代，记录里查不到**。
这是 `ab_generic.py` 那个回退 bug 的实际后果：
`bench_std.iters` 退回成 `rounds`（3），而 `event_isolated` 分支从不设 `_LAST_ITERS`。

后果：**没人能判断 0.1864 是 3 次还是 21 次的中位**。

### 2.5 `contract.yaml` 的 math 是占位符

```yaml
math: "moe"
```

题面的真实语义是：

```
p = softmax(x @ gate_w.T); w, idx = topk(p, 2)     # w 是原始概率，不归一化
y = Σ_k w[:,k] · Expert_{idx[:,k]}(x)
Expert_e(x) = ( silu(x @ w1[e].T) * (x @ w3[e].T) ) @ w2[e].T
```

卡里只写了 `moe` 三个字母。虽然文件头注明「需人工核对」，但这是**语义唯一真相源**，
不能靠注释兜底。

---

## 3. 差什么（一句话）

```
现在:  能证明「这个候选比基线慢」    ✅ 22 次
缺的:  能找到一个比基线快的候选      ❌ 0 次
```

两者难度差一个量级。前者靠管道正确，后者靠**想到对的方向**。

---

## 4. 方向建议：停下 lightop，试一次 A 臂的招

A 臂赢在哪，`segment_profile` 已经量出来了：

```
layer_floor: { floor_us: 175.4, byte_component_us: 19.4,
               launch_component_us: 156.0, n_segments: 6 }
```

**89% 的物理下限是发射开销，不是计算或带宽。** A 臂做的正是把这 156 µs 压成 26 µs ——
6 个 kernel 收成一张 CUDA graph。

而 lightop 那四个档位（MODE/BLOCK 组合）调的是**段内**参数，段内天花板本来就只有 19.4 µs 的余地。

**建议下一个候选不是 `lightop-XXX`，而是**：

| 候选 | 方向 | 预期 |
|---|---|---|
| `graph-6to1` | 6 次发射收成 1 张 graph | 应显著更快 |
| `graph-gate-absorb` | graph + gate 融进第一个 GEMM 的 epilogue | 更快 |

哪怕失败，那条 `REJECTED` 记录也比再测三个 lightop 档位有价值 ——
因为它验证的是**换段**这条路，而那是 2.7 倍差距所在。

---

## 5. 一个流程缺陷（本次暴露）

`card_doctor` 的 11 项检查里，**没有一项检查「这张卡的候选里有没有预期更快的」**。

所以一张卡可以永远只跑「预期更慢」的对照，每次都得 `REJECTED_NO_GAIN`，
而所有门禁全绿 —— 因为「正确拒绝」和「找不到更好的」在现有指标下无法区分。

**已加入 `card_doctor` 第 8 项**「候选里有预期更快的方向」：

- 一条 `expect` 含「快」且不含「慢」→ `True`
- 全部都不含「快」→ `WARN: N 条候选无一条预期更快（全是负对照）——能拒绝，但没在试变快`
- 一条 `expect` 都没写 → `WARN: 候选都没写 expect，无法判断有没有增长方向`
- 不 FAIL：负对照是合法阶段

实测（mutation 双向）：

```
原始 moe 卡（含"比 lightop 原生链快"）:  ok=True  「1 条预期更快」
把那条改成"比 impl-a 慢"后:            ok=None  「WARN: 7 条候选无一条预期更快」
```

**全仓 15 张卡，14 张报这个 WARN。**

> ⚠️ **这个判据本身有局限**：它只能识别「有没有增长意图」，不能识别
> 「增长目标是不是当前最强者」。`lightop-1000-128` 那种「比自己快」也会被判通过。
> 要真正区分，得让 `expect` 结构化（例如 `expect: {vs: impl-a, delta: "-10%"}`）。
> 那是一次 schema 改动，本文件不涉及。

---

## 6. 复现

```bash
C=/tmp/e2e/skill/Plugins/ops/skills/op-moe-layer-l1
python3 -c "
import json
rows=[json.loads(l) for l in open('$C/runs/loop/20261202.jsonl') if l.strip()]
from collections import Counter
print('决策:', dict(Counter(d.get('decision') for d in rows)))
best={}
for d in rows:
    if d.get('tag') and d.get('cand_ms'):
        best[d['tag']]=min(best.get(d['tag'],9e9), d['cand_ms'])
for t,v in sorted(best.items(), key=lambda x:x[1]): print('  %-18s %.4f' % (t,v))
"
grep -n 'expect:' $C/candidates.yaml
grep -n 'name: impl-a' -A1 $C/variants.yaml
```

## 7. 局限

- 只看了 `/tmp/e2e` 沙箱里的卡，主仓无此卡
- §2.1 第一版有误（把"比 lightop 原生链快"当成增长方向），已按逐字读取的结果更正
- 未核 A 臂 `0.1832` 的口径（无 L2 flush）与本卡是否一致 —— **若不一致，1% 复现这个结论要重估**
- `fused-gate` 慢 80 倍的原因未深究（可能是回落到了 eager 路径，而非融合失败）
