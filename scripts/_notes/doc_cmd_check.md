# doc_cmd_check - module notes (verbatim from scripts/doc_cmd_check.py module docstring)

文档里写的 `python3 -I <path>`，那条路径到底存不存在。

## 为什么要有它（2026-12-01 实测）

三臂 MoE 里 C 臂判 `invalid:deliverable_schema`。往下挖，根因之一是**死链**：

    C 臂 CLAUDE.md 写着：python3 -I skill/Plugins/ops/../scripts/op_bootstrap.py
    实际解析成：        skill/Plugins/scripts/op_bootstrap.py   ← 不存在
    真实位置：          skill/scripts/op_bootstrap.py            ← 52 KB，一直在那

`advance.py` 同样死链。也就是说「遇到没有现成卡怎么办」的两条出口**全断**。

这不是笔误问题：`grep` 能证明函数存在，却没人验证过**文档里那条命令能不能跑**。
和「grep 到函数存在就算完成」是同一个病。所以这里把「路径存在」变成可执行检查。

## 规则（避免误报）

- 只认 `python3 -I <path>` 这一种形式
- path 必须匹配 `^[A-Za-z0-9_./-]+$`（带 `<` `$` `*` `{` 的是占位符，跳过）
- 相对路径按**仓库根**解析（文档里的命令都是在仓库根执行的）
- 扫描范围是仓内 `*.md`，跳过 `.git` / `.artifacts` / 临时目录

## 用法

    python3 -I scripts/doc_cmd_check.py                      # 全量，列出所有 DEAD
    python3 -I scripts/doc_cmd_check.py --baseline docs/deadlink-baseline.json
    python3 -I scripts/doc_cmd_check.py --selftest           # 4 条 mutation 自检

`--baseline` 记已知死链（**按路径**记，不按行号，行漂移不算新增），
只对新增返回非零。第一次跑必然一堆 DEAD —— 全部塞进基线，
只保证「从今天起不再新增」，不要为了清零去改历史文档。
