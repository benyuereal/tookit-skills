# check_diagnosis - module notes (verbatim from scripts/tools/check_diagnosis.py module docstring)

诊断记录必须带「假设 → 判定」四字段。

## 由来

2026-11-25 的一次调试里，一天出了 4 次结论，前 3 次全被推翻：

    ① d=512 不支持         依据：代码半截图        → **被推翻**
    ② H>=64 未初始化指针    依据：读过代码          → **被推翻**
    ③ HCU[4-7] 平台问题     依据：换卡崩            → **被推翻**
    ④ cuda:N 用法问题       依据：最小复现 + 对照    → 正确

问题不在「想得不够」，在于**每次都把当时的最优假设写成了「结案」「最终结论」**，
却没写「什么实测结果能推翻它」。于是下一条相反结论来时，上一条还挂着「结案」，
没人知道哪条还算数。commit 标题本身就是证据：
`2f22f6f docs(D14): 结案 —— …`、`cf5d49a docs(D24): 最终结论 —— …`。

正确形态是「当前最优假设 + 可观测的 falsifier」：结论能带一个判据，
下一次实测就能自动判它是对是错，而不是靠人记得。

## 诊断记录落在哪（本文件的扫描范围）

   落点                                 谁写的
   ──────────────────────────────────   ───────────────────────────────
   <card>/runs/loop/**/*.jsonl          engine/loop.py::append_record()
   <card>/candidates.yaml:refuted[]     engine/loop.py::_to_refuted()
   卡片 last_verdict.next_probe         validate.py E26（measured/tuned 必填）

三处都是「一条关于某假设/结论的记录」，但它们各自的字段名不同（`why` /
`kind` / `root_cause`），没有一个统一的 machine-checkable 契约。
本文件定义这个契约，并把它变成能跑的命令。

## 一条诊断记录必须含

    hypothesis   假设是什么（一句话，非空）
    falsifier    什么实测结果能证明它错（**必须可观测**；不能是「看看」「待定」）
    evidence     支持它的实测证据（status=已证 时必填）
    status       未验 / 部分证实 / 已证 / 已被推翻  （四枚举）

task 原文把 status 注成三个值、判据又写「四个枚举」；这里取四个，
把「部分证实」单列出来 —— 有支持证据但未排除反例，和「已证」不是一回事，
混在一起正是「半截图就被当成已证」的源头。

## 用法

    python3 -I scripts/check_diagnosis.py            # 扫全仓，列出不合规
    python3 -I scripts/check_diagnosis.py --strict   # 有不合规则退出码 1
    python3 -I scripts/check_diagnosis.py --json
    python3 -I scripts/check_diagnosis.py --selftest

**本文件只报告，不改记录。** 存量记录写于本契约之前，批量补字段等于编造
falsifier。先让问题可见（契约测试用 warnings.warn 输出清单），再按卡逐个补。
