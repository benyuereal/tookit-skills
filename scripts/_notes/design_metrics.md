# design_metrics - module notes (verbatim from scripts/design_metrics.py module docstring)

design_metrics —— v2 设计验收指标（attempt 级 telemetry，只读）。

用途：把「任务提示词 / 任务卡 / 门分层」这些设计改动是否真的让优化变清晰，
压成可比较的数字，而不是只看感觉。正式验收对象是 **attempt-66（v2）vs 基线
（attempt-64 或 65）**，见 `docs/design/DESIGN-METRICS.md`。

用法：
    # 单个 attempt（attempt 目录 / attempt 名 / transcript jsonl 均可）
    python3 -I scripts/design_metrics.py --attempt attempt-64
    python3 -I scripts/design_metrics.py --attempt attempt-65 --json /tmp/m65.json

    # 与基线对比（输出对比表；JSON 里是 baseline/candidate/comparison）
    python3 -I scripts/design_metrics.py --attempt attempt-66         --compare baseline attempt-64 --json /tmp/cmp.json --markdown /tmp/cmp.md

    # 只读 mount 下跑（live transcript 被 guard 归档时用）
    python3 -I scripts/design_metrics.py --attempt /tmp/opbench-archive/.../attempt-64

指标（JSON 顶层同名键）：
    engine_read_ratio     Read/Grep/Bash 文件读取命中 engine/ 的调用数 / 总工具调用数
    time_to_first_run_s   首个 loop.py run（无则首个真实代码写）耗时，秒
    tool_usage_by_task    按当前 TaskType/phase（engine 输出里的「任务类型/下一步」）
                          或按命令归类；两者都给（by_phase / by_command）
    blocked_resolution    门拒绝次数、rule 归类、显式 rule_id 覆盖率、被拒到下次 run 的轮数
    records_claimable     账本 records 数、decisions 分布、bench_std 可 claim 形状数、accuracy.ok
    archaeology_thoughts  thinking 命中 escalation/perf_targets/opt_matrix/loop_run 的次数

约束（写进实现，不靠自觉）：
  · 只读：transcript / attempt 目录一律以只读方式打开，绝不回写；
  · 不跑 GPU / 真臂，不 import engine 运行时；
  · 口径与 `scripts/analyze_transcript.py` 同风格（同样的 transcript 解析方式、
    同样的「attempt 目录 → claude projects 真 transcript」路径约定）；
  · 无数据时输出 null（不是 0、不是 NaN、不崩）：`json.dumps(..., allow_nan=False)`
    必须永远可序列化。
