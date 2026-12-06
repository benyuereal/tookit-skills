# check_reachability - module notes (verbatim from scripts/check_reachability.py module docstring)

覆盖率可达性检查（WB, 2026-12-04）

为什么不用「真臂碰不碰得到」当判据：
  14 类 action 里混着三种性质——
    · 主路径（analyze/implement/ab_test/claim/deliver）：每轮都该走
    · 异常路径（card/fix）：只在特定坏状态下才该走
    · 收尾路径（sediment/stop/promote）：没活干时才走
  用「每轮都出现」要求它们，等于要求每轮建卡+修 bug+收工。

本脚本构造**最小状态**，直接问 plan_next「这个状态你该返回什么」：
  HIT  = 条件满足时能走到（可达）
  MISS = 条件满足却走不到（结构 bug，必须修）

用法：
  python3 -I scripts/check_reachability.py            # 全部用例
  python3 -I scripts/check_reachability.py fix stop   # 只跑指定
