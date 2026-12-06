# skill_eval - module notes (verbatim from scripts/skill_eval.py module docstring)

skill 评测执行器：把 `<skill>/evals/evals.json` 里的用例真的跑一遍。

和 `run_evals.py` 的分工（一个管静态、一个管动态，别混）：
  - `run_evals.py`  —— 静态门：结构、id 唯一性、true/false 约定。零成本，进每次 CI。
  - 本脚本         —— 动态门：起真模型，看**这条 prompt 会不会把该 skill 拉起来**，
                       并（可选）判答得对不对。烧 token，需要 Claude Code 登录态，
                       默认不进 CI，按需手动跑。

判法（默认只判「路由」，最客观、最便宜）：
  - true  用例：本次会话第一个 `Skill` 调用必须是被评的这个 skill（除此以外都是没命中）；
  - false 用例：本次会话**不得**调用被评的 skill（形似问题应路由到别处，别抢活）。
  `--judge` 再加上一层内容判定：把回答与 `expect` 一起交给模型打分（1~5，≥4 算过）。
  `forbid` 是**零成本**的那层：路由对之后，在回答文本里找禁用说法（写「错话」本身，
  不是关键词；命中位置前有否定词则跳过）——拉起对了但把 `sshpass -p` 教出去，照样判错。

抖动：单次判分是概率事件。`--repeat N` 同一用例跑 N 次，报「k/N」——全过 PASS、
部分过 FLAKY、全败 FAIL；失败再归类成 **未拉起**（模型没加载任何 skill）/ **拉错**
（邻居抢走）/ **误拉**（false 用例被误触发），三类的修法不同（见 docs/judgment/EVALS.md §四）。

隔离：每个用例在独立临时目录里跑；`claude -p` 挂**仓内全部**插件（路由本来就发生在
全库之间，只挂被测域测不出「被邻居抢走」），并给本次会话一个空的 `CLAUDE_CONFIG_DIR`，
使 `~/.claude/skills` 里的已安装旧副本不可见——否则改工作区的 SKILL.md 对结果没有影响。
禁用 Bash/Write/Edit 等，避免评测过程真的去改东西。插件挂载的 skill 带命名空间
（`ops:op-bench`），判分前统一去掉前缀。

用法：
    python3 scripts/skill_eval.py --list                     # 列出有哪些 skill 带 evals
    python3 scripts/skill_eval.py --skill dcu-ssh            # 跑一个（4 例）
    python3 scripts/skill_eval.py --domain dcu-core          # 跑一个域
    python3 scripts/skill_eval.py --skill op-bench --judge   # 连内容一起判
    python3 scripts/skill_eval.py --domain ops --json /tmp/eval.json
退出码：0 全过；1 有失败；2 参数/环境问题（找不到 claude、没登录）。
完整工作流（用例怎么写、失败怎么修、CI 策略）见 docs/judgment/EVALS.md。
