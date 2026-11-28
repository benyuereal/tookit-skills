# 基线红灯分诊 · 2026-11-28 23:40

> 触发：`HEALTHCHECK-2026-11-28.md` P2-5「13 条基线红挂了很久，会让人对红脱敏」。
> 结论：**13 条全部是数据/文档漂移，没有一条是本轮重构引入的**；不 xfail
> （xfail 会让真红继续被淹没，这正是 P2-5 要防的），按下表逐条修。

## 一、先证明「不是本轮改出来的」

同一台机器、同一份测试：

| 时点 | 结果 |
|---|---|
| 23:00（lead 体检，改动前） | 13 failed / 1122 passed / 8 skipped |
| 23:40（本轮：instrument 搬迁 + judge/hook 模板化 + S2/候选状态机） | **同样那 13 条** failed / 1124 passed / 8 skipped |

失败集合逐条相同 ⇒ 没有新增红，也没有把旧红修绿后掩盖新红。

## 二、13 条逐条分诊

| # | 用例 | 根因（实测） | 修法 |
|---|---|---|---|
| 1 | `test_card_index::test_repo_paths_in_reference_section_exist` | `op-gate` / `op-profiling` / `op-roofline` 的 `references/cards.md` 指向 `Plugins/ops/skills/op-sparse-mla/*`（6 个文件）+ `op-sparse-mla/ledger.md`、`SKILL.md` | 卡已改名/合并到 `op-flash-mla`：把引用改成现存路径；或恢复 `op-sparse-mla` 卡 |
| 2 | `test_check_expect::test_real_repo_has_no_prose_pending_expect` | `op-flash-mla` 两条候选的 `expect` 是散文（如「0.4~0.6×；prefill 段 −8~10%」），且没标 `expect_confidence: low` | 二选一：改成数值区间；或显式标 `expect_confidence: low` 并写清为什么只能给区间 |
| 3 | `test_doc_links::test_card_skill_md_stays_readable` | `op-optimize/SKILL.md` = 244 行，门槛 240 | 拆 4 行到 `references/`（内容是「三种驱动方式」一类的细节） |
| 4 | `test_doc_links::test_every_path_token_resolves` | `op-gate/SKILL.md` 引 `\`.claude/settings.json\``，仓库里**根本没有这个文件**（`git ls-files .claude` 为空） | 指向真实存在的位置（`Plugins/ops/hooks/hooks.json`），或补交 `.claude/settings.json` |
| 5-6 | `test_evidence` ×2 | `op-atlas/gaps.md` 生成于 2026-11-27 09:29，与当前卡片不同步（表里写 54 张卡、12 张缺证据） | `python3 -I scripts/gen_gaps.py` 重新生成（生成物，勿手改） |
| 7 | `test_ingest_check::test_mapping_files_exist` | `ingest/schema.yaml` 的 `field_mapping` 指向 `Plugins/ops/skills/op-rmsnorm-fused/runs/loop/20261124.jsonl`，文件不存在 | 改指向现存 results/账本，或删掉该 mapping（若该记录已作废） |
| 8-10 | `test_ingest_check` ×3 | `ingest/mhc/records.jsonl` 的 16 条 `provenance.file = RESULTS.md` 不存在 | 补 `RESULTS.md` 到 `ingest/mhc/`，或把 provenance 改成现存文件（逐条核对，不要批量改） |
| 11 | `test_ops_gate::test_settings_matcher_is_narrow` | 同 #4：`.claude/settings.json` 缺失 | 同 #4 |
| 12 | `test_ops_gate::test_every_real_contract_is_valid` | `op-fusion-add-rmsnorm-quant/contract.yaml` 等缺必填字段 `gates`（共 48 条问题，输出里第一条是它） | 按 `test_ops_gate.CONTRACT` 的 schema 补 `gates`；这是**卡片数据**，需要逐卡判断 |
| 13 | `test_refute_mechanism::test_new_refutes_have_mechanism` | 新增的 refuted 记录缺 `mechanism` 字段（48 条） | 给每条 refuted 补 mechanism；或对「历史遗留」显式加时间戳豁免（测试里已有豁免机制就先看它为什么没生效） |

## 三、建议顺序（都不阻塞功能开发）

1. **#5-6**（一条命令，纯生成物）
2. **#3**（改一行文档）
3. **#2**（数据标注，2 条候选）
4. **#7-10**（ingest 数据，逐条核对）
5. **#1 / #4 / #11**（路径与配置，需要先定「settings 到底放哪」）
6. **#12 / #13**（卡片 schema 数据，量大，按卡分批）

## 四、不做什么

- **不 xfail / 不 skip**：P2-5 的诉求是「别让红失去信息量」，把红改成黄只是换个地方失去信息量。
- **不放宽门槛**（240 行、expect 必须可校准、contract 必填字段）：这些门槛此前都抓到过真问题。
