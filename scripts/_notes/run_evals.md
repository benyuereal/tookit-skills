# run_evals - module notes (verbatim from scripts/run_evals.py module docstring)

evals 静态检查器：校验各 skill 的 evals/evals.json 结构与全库 id 唯一性。

不跑模型、不做语义评测——只做静态质量门（供 CI 与发布前自检）：
  1. 每个 evals/evals.json 可解析（容忍 UTF-8 BOM）、skill 字段与所在目录名一致；
  2. cases 非空，且 true 案例数 >= 3、false 案例数 >= 2（对齐 4.11.0 起的既有约定）；
  3. id 形如 <skill>-t1/-f1 且编号从 1 连续；true 案例必须带非空 expect（可选 forbid：
     路由对之后判回答里的禁用说法，`re:` 前缀按正则校验），false 案例不得带 expect/forbid；
  4. id 全库唯一（防止跨文件撞车导致评测报告无法定位）；
  5. description 合规（docs/judgment/STANDARDS.md：触发条件 + 不适用反例）。有 evals 的 skill
     必须合规（这些描述正是被动态评测判分的那段话）；没有 evals 的只统计不阻塞，
     `--strict-description` 可把全库都变成阻塞（用于逐步收敛）。

用法：
    python scripts/run_evals.py [--root <包根>] [--show N] [--strict-description]
PASS 退 0、FAIL 退 1。全库扫描，无需参数即可在仓库根运行。
