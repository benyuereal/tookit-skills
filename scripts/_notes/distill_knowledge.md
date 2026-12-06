# distill_knowledge - module notes (verbatim from scripts/tools/distill_knowledge.py module docstring)

distill_knowledge —— 从卡的 `runs/loop/*.jsonl` 蒸馏 `knowledge/best_known.json`。

## 为什么要有这个脚本（2026-12-02 实测）

C 臂的工作目录里 `runs/` 被整目录排除 —— 这对**证据**是对的：loop-evidence
门要求本臂本轮自己产生记录，不能白拿卡的历史账本。但排除证据的同时把
**知识**也删了：引擎 `status` 报「共记录 0 条」、`next` 让 agent 去跑更慢的
`baseline-ref` 建基线，而同一张卡历史上已经做到 0.1824 ms。

修复办法是把知识单独落成 `knowledge/best_known.json`（随卡拷贝进臂目录），
本脚本负责把这张文件从账本里**可复现地**蒸馏出来。

## 采纳规则（宁缺毋滥）

1. `measure_mode` 必须是 `event_isolated`：`back_to_back` 的数不可 claim，
   也不该进知识（会拿一个不可比的数当历史最好）。
2. **五元组必须齐全**：caliber_sha256 / impl_sha256 / sclk_mhz / contention /
   denominator_variant 五格全有值，缺一格就跳过（与迭代下限门同一原则：
   口径不全的数不进知识，正如不进交付物）。
3. 每形状取最小 ms。候选测量有两个来源：
   * 记录自己的 `cand_ms`（该 tag）——仅当 decision ∈ ACCEPTED* / CALIBRATION_ONLY；
   * 记录里的 `base_ms` —— 那是**同一轮里 denominator_variant 的实测中位**。
     即使该轮候选被拒（REJECTED_NO_GAIN），分母的数依然有效：被拒的是候选，
     不是基线。moe 卡的 0.1824 ms 正是这样一条（20261202.jsonl#17 的 base_ms）。
4. 账本里没有的数不写。`pub-4096` 没测过就写 `ms: null` + note「未测」。

## 幂等

同一份账本 + 同一份人工校订 → 输出逐字节相同：
  * `updated` 默认取账本里最大的 ts（不是 now；要 now 用 `--stamp-now`）；
  * 人工核定的条目（ms 与 variant 与蒸馏结果一致）**原样保留** —— 例如
    iters 是卡作者按 SKILL.md 核定的 50，而旧账本记录里没有 iters 字段；
  * 人工补的 `refuted_directions`（source != "ledger"）原样保留，排在账本
    派生的条目前面。

## 用法

    python3 scripts/distill_knowledge.py --card Plugins/ops/skills/op-moe-layer-l1
    python3 scripts/distill_knowledge.py --card <卡> --dry-run   # 只打印，不写
    python3 scripts/distill_knowledge.py --card <卡> --check     # 只校验是否最新
