# ingest_check - module notes (verbatim from scripts/ingest_check.py module docstring)

ingest_check —— 吸纳记录的守卫。

吸纳（ingest）**不是 loop 的一部分**。loop 是「优化一个算子直到极限」的迭代；
吸纳是「把一个已经做完的外部优化，拆开吸收进我们知识体」的一次性动作。

判据只有三样（业主原话）：
  ① 性能对比结果是否属实  ② 是否有加速效果  ③ 我们能否拆解吸收

本文件守这三条**在记录层面**成立，不跑 GPU、不改卡片、不重算数字。
它校验两种格式：
  - verification.json（旧，手写散文，check_verification 原样保留 —— 不破坏历史）
  - records.jsonl（新，schema 见 Plugins/ops/ingest/schema.yaml；一行一条）

新格式比旧格式多守一条最关键的：**provenance.quote 必须能在 provenance.file 的
provenance.line 上 grep 到**。这是防编造的唯一硬判据 —— 没有它，手写的
「文档说 1.89x」和真跑出来的 1.89x 在文件里长得一模一样。

另一条：extract:human 的字段缺席**不算错**，但必须列进 human_pending。
缺了又不说，才会报错 —— 那等于把「没判」伪装成「判了」。
