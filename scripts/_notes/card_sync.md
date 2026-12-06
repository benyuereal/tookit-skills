# card_sync - module notes (verbatim from scripts/card_sync.py module docstring)

card_sync —— 一张卡要登记的 5 个位置，一个入口全管。

## 解决什么问题

新建或修改一张卡，要在 **5 个地方**保持一致：

| # | 位置 | 漏了会怎样 |
|---|---|---|
| 1 | `op-atlas/cards/<卡>.yaml` | 卡本身（唯一真源） |
| 2 | `data/ops/registry.json` | `test_every_card_is_registered` 红 |
| 3 | `op-atlas/INDEX.md` | validate E19 红 |
| 4 | `ops/SKILL.md` 索引表 | `test_entry_index_lists_every_skill` 红 |
| 5 | `op-atlas/gaps.md` | `test_gaps_is_generated_and_in_sync` 红 |

**这是「同一事实多处副本」的第 7 次复现** —— 实测：2026-11-25 新建
`norm-act-swiglu` 卡，就是分 3 次才把 5 处补齐，每次都是测试报错才想起来。

## 设计原则

- **卡片是唯一真源**。registry / INDEX / SKILL.md / gaps 全部从卡派生。
- **不覆盖手工字段**。registry 里有 `best_variant` / `floor_status` /
  `open_questions` 这类需要人写的内容 —— 只补缺失的，不乱改已有的。
- **幂等**。跑两次结果一样；已经一致的位置不重写（保留文件 mtime，
  避免无意义的 diff 噪音）。
- **能只检查不修**。`--check` 只报问题，适合放进 CI。

## 用法

    python3 -I scripts/card_sync.py                 # 修全部卡（幂等）
    python3 -I scripts/card_sync.py --check         # 只检查，不写
    python3 -I scripts/card_sync.py --card <名>     # 只处理一张
    python3 -I scripts/card_sync.py --selftest
