# E2E-ACCEPTANCE · 从无到有写一个优化完善的 MoE（最终验收目标）

> 2026-12-02。这是整条线的**最终验收**，不是中间步骤。
> 前面补的五层能力（分析/判别/参照/自研/验证）都是为了让这一关能过。

---

## 1. 验收场景：「裸题」

### 给什么

| 给 | 内容 |
|---|---|
| `task.md` | 题面：MoE 数学定义、输入输出形状、lightop 基线数、要求（与现有 `tasks/moe-layer-l1/task.md` 同）|
| `reference.py` | **正确性锚**：fp32 逐专家参考实现（1.1 KB，不可省——否则无法验证正确性）|
| `workload.jsonl` | 形状 `pub-2048` / `pub-4096` |
| 机器 | gfx938 / 64 CU / 光 op-roofline + op-optimize + engine（我们的 skill 插件）|

### 不给（这是关键）

| 不给 | 为什么 |
|---|---|
| 卡的 `baselines/impl.py` | **那是答案**（0.1824 ms 的实现）|
| 卡的 `variants.yaml` / `candidates.yaml` | 那是别人试过的方向 |
| 卡的 `knowledge/best_known.json` | 那是历史最好成绩 |
| 卡的 `SKILL.md` 里"实测起点"那一段 | 同上 |
| 任何 `runs/loop/*.jsonl` | 不能有历史证据 |

**等价于：把 `op-moe-layer-l1` 卡的"答案部分"全部拿掉，只留"题目"。**

### agent 必须自己做的

1. **判断该用哪张卡 / 没有卡就自己 bootstrap 一张**（`op_bootstrap.py` 就是为此存在）
2. 分析 roofline，算 binding（分析层）
3. 排除大方向（判别层：bmm？换库？grouped？）
4. 若库里有答案就选库（`ck_moe_get_solutions` 免运行查）
5. 若没有，从参照实现学结构 → **从零写 kernel**
6. 迭代：explore K 分支 → 选冠军 → ablate 归因 → 配对测
7. 交付：`bench_std.json` + `report.md`，全经 `loop.py run`

---

## 2. 验收判据（分层，硬指标）

### 必须项（不满足 = 未通过）

| # | 判据 |
|---|---|
| M1 | `impl.py` 从零写出（**不是**卡内 `baselines/impl.py` 的拷贝；与它的相似度 < 70%）|
| M2 | 正确性：`max_abs ≤ 0.05`、`cosine > 0.9999`、`nonfinite = 0`，两档形状都测 |
| M3 | **成果入账**：`runs/loop/*.jsonl` 有记录，五元组齐，`claim` 五项 PASS |
| M4 | **迭代轨迹**：账本里 **≥3 条不同 direction 的记录**（不是同一个 tag 重跑）|
| M5 | `bench_std.json` 由 `loop.py run --deliver` 生成，`iters ≥ 50` |
| M6 | `report.md` 存在且回答了题面五问 |

### 速度分级（决定"优化完善"到什么程度）

| 等级 | 判据（pub-2048 / pub-4096）| 含义 |
|---|---|---|
| **不合格** | ≥ lightop 0.943 / 1.356 ms | 没超过厂商库 |
| **合格** | < 0.943 / 1.356 ms | **从零写的东西超过了厂商库** |
| **良好** | < 0.472 / 0.678 ms（2× lightop）| 明显更优 |
| **优秀** | < 0.30 / 0.42 ms | 接近人类迭代 26 轮的水平（0.1824/0.3062 是上限参考）|

**卡内 26 轮人工迭代的记录**：0.1824 ms（5.17× lightop）。
**opt 33 分钟**（有卡可参考）：0.1742 ms。
**从零 40 分钟**：现实目标应是**合格**（超 lightop），**良好**是惊喜。

---

## 3. 为什么这是真正的验收

前面所有能力如果只用来"在已有卡上再压 4%"，那证明不了引擎的价值——
因为卡本身就是答案。**只有拿掉答案，才能证明引擎真的能驱动出优化。**

这也直接对应业主的原始命题：

> 「不依赖输入提示，我们的 agent 也具备自主迭代的能力」

**从无到有 = 不依赖任何预先写好的实现。**

---

## 4. 已知的坑（提前写清，避免自欺）

| 坑 | 表现 | 防护 |
|---|---|---|
| **agent 去翻 `/workspace` 抄** | 那里有 `hbird-gemm` / `DeepGEMM` / `lightop` 源码 | **允许读源码**（那是学习方法），但**禁止拷现成实现文件**；M1 校验相似度 |
| **agent 去翻历史 transcript** | 会被新加的转轮门清掉 | `guard_transcripts_clean()` 已生效 |
| **口径造假** | `event_isolated` 小 kernel 系统性高估 | 待 D 路补的口径硬规则 + graph replay 对照 |
| **JIT artifact** | `@triton.jit` 定义在函数体内 → 217× 慢 | 待 D 路补的 JIT artifact 检测 |
| **换库测错入口** | 测 `ck_grouped_gemm_moe` 而不是 `ck_moe` | B 路 registry 已区分；判别层要求 `*_get_solutions` 先查 |

---

## 5. 执行顺序

```
A(分析层) ∥ B(参照层)  ──→  C(自研层: explore/ablate/paired/isa-check)
                              ──→  D(判别层 + 口径校验)
                                    ──→  E(端到端 = 本节「裸题」验收)
```

E 路的具体动作：
1. 建裸题沙箱：`/tmp/bare-moe/`，只放 `task.md` + `reference.py` + `workload.jsonl`
2. 起一个新 agent（C 臂形态），budget 2400s
3. 全程只用引擎命令，观察它的账本
4. 按 M1–M6 + 速度分级判定
5. 出 `RESULT-BARE-MOE-<date>.md`

**如果 E 路失败**，失败点要精确归因到五层里的某一层，而不是笼统说"agent 不行"。
