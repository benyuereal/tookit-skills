# innovate - module notes (verbatim from scripts/innovate.py module docstring)

innovate —— 算法级重写候选：传统优化（P0–P3）全部失效后的最后手段。

## 为什么需要它

`roofline.json` 说卡在哪个轴，`method_options.py` 从 31 个方法里挑「怎么把同一份
计算组织得更快」。但有一类情况两个工具都覆盖不到：**P0–P3 全被证据否掉之后**，
剩下的唯一杠杆是「换算法」——online softmax、IO-aware 重写、dropless MoE、
块稀疏跳过……这些改的不是 tile / stage / occupancy，是「计算本身写出什么、读写多少」。

没有这一步，agent 只能：
- 把已经判死的 tile 参数再扫一遍（本仓实测全平）；
- 或者凭印象写一个「快了但结果变了」的实现（创新算法最大的风险）。

## 它做什么

    输入：一张算子卡（skill 卡目录，或 atlas 卡 id）+ 可选 roofline / binding 覆盖
    输出：按适用性排序的算法级重写候选，每条带：
          · gate 状态（P0–P3 是否逐级有证据否掉）
          · 逐条 precondition 的三态判定（✓ 满足 / ✗ 不满足 / ? 证据不足）
          · math_equivalence（严格等价 / 容差内）与 verification
          · 本卡已实测否掉的关联方法（blocked_by 风格）

**只做排序，不做判定** —— 它不会说「换个算法一定快」，只说「按本卡证据，
这些重写的适用前提是否成立」。收益与正确性结论仍归 `loop.py run`。

## 纪律（写在输出里，不是注释）

1. **gate first**：P0–P3 没有逐级否证 ⇒ 只输出候选清单，`禁止进入实现`。
   仍会排序（帮人准备），但首屏必须打警告；`--strict-gate` 时退出码 2。
2. **等价性优先**：每条候选都带 `math_equivalence` 与 `verification`；
   没有这些字段的条目直接判 `malformed`（配置错误要显式，不许静默跳过）。
3. **unknown ≠ pass**：证据不足标 `?`，硬前提（`on_missing: reject`）的 unknown
   按「不适用」处理——这是防止「不知道就上」的关键。
4. **不跑基准**：本工具只读卡与静态配置，不启动任何 GPU 工作。

## 用法

    python3 -I scripts/innovate.py --card Plugins/ops/skills/op-moe-layer-l1
    python3 -I scripts/innovate.py --card flash-attention-fwd --binding memory
    python3 -I scripts/innovate.py --card op-moe-layer-l1 --roofline /tmp/fake.json
    python3 -I scripts/innovate.py --card op-moe-layer-l1 --gate-evidence /tmp/gate.json
    python3 -I scripts/innovate.py --card op-moe-layer-l1 --json

退出码：0 = 有候选（gate 是否通过不影响退出码，除非 --strict-gate）；
        1 = 没有候选 / 输入错误；2 = --strict-gate 且 gate 未通过。
