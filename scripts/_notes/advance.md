# advance - module notes (verbatim from scripts/advance.py module docstring)

advance —— 多轮编排的**唯一入口**（v5.1 §6.2）。

它只做一件事：把「计划 → 前提门 → 跑实验 → 判 → 记 → 重规划 → 停」串起来，
**不重实现任何判定**。

铁律（违反即为安全性倒退）
--------------------------
`loop.py run` 已有六道门：
  ① candidates 登记  ② bottleneck 归因  ③ done_when 外部裁决
  ④ 方向预算  ⑤ refuted 拒跑  ⑥ allowed_actions 天花板约束
本模块自己跑实验，这六道门全绕过。所以：

  * run 只通过子进程调 `python3 -I <engine>/loop.py -C <card> run <tag>`
  * judge 只读 loop.py 写进 `runs/loop/*.jsonl` 的 `decision`，不自己算显著性
  * 任何要执行的命令里出现 `ab.py` / `bench/` 一律拒绝（`_guard_no_bench`）

唯一验收
--------
`advance.py --card X --max-rounds 1` 跑完一轮，中间没人敲命令，
`runs/loop/*.jsonl` 多一条记录，且 advance 自己的 `progress.stage` 前进。

    每轮：plan → gate(precondition) → run(调 loop.py) → judge → record
          → replan → stop

结构：本文件只剩「编排」这一件事
--------------------------------
纯逻辑已经搬进 `Plugins/ops/engine/`：
  · `ledger.py`   —— Cand/Top、parse_gain、replan、ledger_cites、overlay、progress
  · `card.py`     —— 读卡（含 overlay 合并、candidates.yaml 两种顶层格式）
  · `floor.py`    —— 地板（at_floor 前置门用的 remaining 也来自它）
本文件保留的是**只剩这里能做的事**：一轮一轮地推进、通过子进程调 loop.py、
以及 `SURFACES_PATH` 这个模块级常量 —— 测试用 monkeypatch 把它指向临时
surfaces.yaml（`test_advance.py::surfaces_file`），把它或读它的函数搬走，
补丁会静默失效：测试仍然"通过"，但测的已经不是真实路径了。
这类耦合比"文件行数"重要得多 —— 宁可这个文件长，也不许测试变成假绿。
