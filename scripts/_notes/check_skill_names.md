# check_skill_names - module notes (verbatim from scripts/check_skill_names.py module docstring)

check_skill_names —— SKILL.md 的 frontmatter `name` 必须与目录名一致。

## 为什么（2026-12-02 实测）

Claude Code 会**静默丢弃** `name` 与目录名不一致的 skill：不报错、不警告，
只是不出现在 agent 的可用 skill 列表里。

实测：25 个 op-* 目录里 4 个 name 不一致 → agent 只收到 21 个。
其中 `op-moe-layer-l1`（本题的卡，name 写成 `moe-layer-l1`）**从来没被
agent 看见过** —— 这比"不调用 Skill"更根本：没有可调的那个。

## 用法

    python3 -I scripts/check_skill_names.py            # 检查全仓
    python3 -I scripts/check_skill_names.py --json     # 机器读

退出码：0 全部一致；1 有不一致（打印清单）。
