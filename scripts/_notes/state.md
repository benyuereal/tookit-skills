# state - module notes (verbatim from scripts/state.py module docstring)

状态看板生成器：扫描 op-atlas 卡片的 progress.stage，输出阶段分布。

用法:
    python3 -I scripts/state.py            # 打印看板
    python3 -I scripts/state.py --write    # 写入 docs/STATE.md
    python3 -I scripts/state.py --check    # 与 docs/STATE.md 比对，不一致非 0
    python3 -I scripts/state.py --json     # 机器可读

**唯一权威定义在 Plugins/ops/op-atlas/validate.py 的 STAGES / STAGE_NEEDS /
BLOCKED_BY。** 本文件不复制阶段表，而是 importlib 加载 validate.py 后直接
引用那三个对象。看板里出现的阶段名与前置产出全部由它们派生；validate.py
增减阶段时，这里自动跟随。

分桶规则（刻意把三件事分开，避免「没做」和「做了没记」混在一起）:
  - 有 progress.stage 且合法          → 对应阶段
  - 没有 progress（或没有 stage）      → 未接入
  - progress.stage 不在 STAGES 里      → 非法
