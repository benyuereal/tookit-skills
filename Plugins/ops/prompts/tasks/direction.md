---
objective: 在已证伪方向与候选池约束下选下一方向，并在 candidates.yaml 登记可执行候选
steps:
- 先读 docs/design/OPTIMIZATION-PLAYBOOK.md 的证据→假设（§1）与候选写法（§3）；再读 roofline 画像与 knowledge/refuted，列出已封方向
- 用 explore/design_space/method_options 枚举攻击面与方法，排除已封方向
- 编辑 candidates.yaml：单 change_scope、expect 可证伪、带 cost
- '`loop.py -C <card> next` 复核候选会被判定器选中'
acceptance:
- candidates.yaml 至少一条 status=todo 的候选
- 候选带可证伪 expect 与单一 change_scope
prohibited:
- 对已判死方向重试
- 一次登记多个互相冲突的改动
- 不读 roofline 画像直接出候选
output_contract: candidates.yaml 的 candidates[]（id/level/direction/status=todo/expect/cost）
---

# direction —— 动作指南

> 本文件 = 该 task 的 prompt 动作片段 + instrument 文本（P5-A 占位版，P5-B 填全）。
> 契约真源：front-matter 由 `pipeline/task_registry.py` 解析为 `Instrument`；
> 正文供 agent 阅读（动作指南 / 示例 / 反模式）。
> **优化知识指针**：先读 `docs/design/OPTIMIZATION-PLAYBOOK.md` §1（证据→假设）与 §3（候选写法）。

## 动作指南

1. 读 roofline 画像与 knowledge/refuted，列出已封方向
2. 用 explore/design_space/method_options 枚举攻击面与方法，排除已封方向
3. 编辑 candidates.yaml：单 change_scope、expect 可证伪、带 cost
4. `loop.py -C <card> next` 复核候选会被判定器选中

## 示例命令

```bash
编辑 candidates.yaml 后 `python3 -I Plugins/ops/engine/loop.py -C <card> next`
```

## 反模式（不要这样做）

- 对已判死方向重试
- 一次登记多个互相冲突的改动
- 不读 roofline 画像直接出候选

## 输出契约

candidates.yaml 的 candidates[]（id/level/direction/status=todo/expect/cost）
