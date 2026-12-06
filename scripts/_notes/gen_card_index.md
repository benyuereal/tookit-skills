# gen_card_index - module notes (verbatim from scripts/gen_card_index.py module docstring)

gen_card_index —— 每张卡根目录的 `INDEX.md`（agent 只读这一页）。

## 为什么需要

三臂实测（`updates/handoff/PLAN-THIN-AND-DEEP-2026-11-30.md` §0.1）：C 臂读了
**55 次**，其中绝大多数是通读 2452 行 SKILL.md 与卡内杂项；固定预算下读得越多，
能迭代的轮数越少。`INDEX.md` 把「进卡先看什么」压到 ≤20 行：三个入口文件、
三条判据、明确写出不要读什么。

## 数据来源（只读文件，不执行卡代码）

- `shapes.yaml`       —— 形状档位名（顶层键）
- `candidates.yaml`   —— `defaults` 段的 `measure_mode`（兼容裸 list / 无 defaults）
- `roofline.json`     => `t_floor_us`（没有就当「未标定」）

口径取不到时写 `event_isolated`：这是**唯一可 claim** 的口径，写成别的会把
探索数字伪装成结论（见 `scripts/tools/measure_mode.py`）。

## 用法

    python3 -I scripts/gen_card_index.py --write            # 全部卡写入/更新
    python3 -I scripts/gen_card_index.py --check            # 只比对；过期/缺失 rc=2
    python3 -I scripts/gen_card_index.py --write --card Plugins/ops/skills/op-xxx
    python3 -I scripts/gen_card_index.py --check --card op-xxx

模板在 `scripts/templates/card_index.md`，用 `scripts/template_render.py::render`
渲染 —— 文本进模板，本脚本只拼动态块。

## 边角

- 目录没有 `_common.py` / `bench/ab.py` / `shapes.yaml`（方法学 skill，如
  `auto-iteration`）时，三个入口换成该目录里真实存在的入口，避免写出死链。
- 只写内容变化的文件（幂等，保留未变文件的 mtime）。
- `--check` 同时判 ≤20 行：超限也算不同步。
