# char 快照合并规则（INT 线）

> 状态：规则 + INT-1 证据（2026-12-06）。本文件是流程约定，**不改任何快照**；
> 快照文件的唯一变更入口是 §1 的重生成命令。
> 关联：`Plugins/ops/tests/test_characterization.py`（快照守卫本身）、
> `updates/handoff/INT-1-NOTES.md`（INT-1 合并记录）、
> `updates/handoff/INT-CHAR-SNAPSHOT-DIFF.diff`（b8d2c66 的旧→新 diff 附件）。

## 0. 这个文件解决什么

`test_characterization.py` 用 25 条快照 + 4 条结构断言冻结 `loop.py` / `nextstep.py` /
`persist.py` 的**对外可观察行为**（`(rc, stdout)` 逐字节）。它是对内重构的保险丝：
快照变了只有两种可能 —— 要么是有意的行为变更，要么是真回归。**两者必须可区分**。

INT-1（`wip/integration-v2`）在合并 6 个分支后实测：

```
clean main 41ca65b 基线：8 failed / 1687 passed / 9 skipped
合并后首跑：            16 failed / 1977 passed / 9 skipped
新增 8 红 = 7 条 char 快照（P4-B 有意输出变更）+ 1 条环境耦合（hook 装配）
```

7 条 char 已重生成并单独提交（`b8d2c66`）。但「有意变更」不能靠一句口头说明
长期合法：如果直接在功能分支上重生成、或把 regen 混进功能 commit，下一次**真回归**
就可以用同一套说辞掩盖。所以定三条硬规则。

## 1. 规则一：合 main 前，在**最终 main 工作树**重生成一次

快照值取决于最终树上的实际输出（brief 行数、全局规则文案、账本条目……）。
INT-1 的 7 条快照是在 `wip/integration-v2` 中间态生成的：只要后续还有待合分支
（p4c / p5d / p5e / clean1/2/4 / c4 …）会改这些输出，**这些值就不是最终 main 的值**。
所以：

1. 先合完所有代码/文档分支（快照文件可以被带进来，但**不作数**）；
2. 在**最终 main 工作树**（不是功能分支、不是 merge 中间提交）跑一次：

   ```sh
   OPS_CHAR_REGEN=1 python3 -m pytest Plugins/ops/tests/test_characterization.py -q
   ```

3. 紧接着**不带** `OPS_CHAR_REGEN` 再跑一次，必须 `29 passed`（25 快照 + 4 结构）：
   regen 后自己跟自己比必须一致，否则说明输出不稳定（时间戳/路径漂移），
   不许把不稳定值写进快照。

注意：

- 必须在**规范环境**（GB 开发容器，`/opt/dtk` + torch/tilelang/lightop 可用）跑；
  其它环境整文件 skip，regen 无意义。
- `OPS_CHAR_ALLOW_CRASH=1` 只在明确接受「把崩溃行为也冻结」时用；默认不许用来
  绕过 `rc<0` 的保险丝。
- 重新生成后必须 `git diff Plugins/ops/tests/fixtures/char_snapshots/` 逐条 review
  （判定口径见 `test_characterization.py` 文件头「重新生成后必须 review」）。
- **不要在功能分支上 regen 并随功能 commit 一起提交**（INT-1 的 `b8d2c66` 是
  规则落地前的存量处理，不是可复制的做法）。

## 2. 规则二：commit 说明必须写明「P4-B 故意变更」，且只含快照

regen commit 必须满足：

- 标题/正文明确写出 **「P4-B 故意变更」**（purpose 硬规则 / brief +6 行），
  并列出每条快照的归因，不能只写「重生成快照」；
- commit 只含 `Plugins/ops/tests/fixtures/char_snapshots/`，**不混任何代码改动**
  —— 否则 `git revert` 代码时会把快照一起带走；
- 若某条快照的 diff 无法归因到已合入的**有意**变更（例如新 feature 的输出），
  必须回退该 feature 或单独说明为什么属有意，不许「先 regen 再找理由」。

INT-1 的 7 条归因（b8d2c66，已逐条核对、无意外 diff）：

| 快照 | 旧→新 | 归因 |
|---|---|---|
| `history_moe__status_json` | brief 172→178 行 | P4-B 给 moe 卡 `knowledge/brief.md` +6 行 |
| `op-moe-layer-l1__status_json` | brief 172→178 行 | 同上 |
| `op-moe-layer-l1__status_plain` | brief 172→178 行 + 新增规则 4 | 同上 + P4-B 全局 purpose 硬规则 |
| `op-flash-mla__status_plain` | 新增规则 4 | P4-B 全局 purpose 硬规则 |
| `op-silu-mul__status_plain` | 新增规则 4 | P4-B 全局 purpose 硬规则 |
| `history_moe__claim_tag_json` | `reasons:[purpose_exempt]`、checks 清空、带 purpose/why | P4-B claim/promote 对豁免 purpose 硬拒 |
| `persist__real_run` | brief 167→173 行 | P4-B brief +6 行 |

完整旧→新 diff 见 `updates/handoff/INT-CHAR-SNAPSHOT-DIFF.diff`
（由 `git diff 41ca65b b8d2c66 -- Plugins/ops/tests/fixtures/char_snapshots/` 生成）。

## 3. 规则三：把旧快照 diff 附到 handoff

合 main 的 PR/交接必须附一份**旧（main 当前）→ 新（最终 main regen）**的快照 diff：

```sh
# 在最终 main 工作树 regen 并提交后
git diff <main-merge-base>..<regen-commit> -- Plugins/ops/tests/fixtures/char_snapshots/ \
  > updates/handoff/INT-CHAR-SNAPSHOT-DIFF.diff
git diff --stat <main-merge-base>..<regen-commit> -- Plugins/ops/tests/fixtures/char_snapshots/
```

附件要求：

- 文件头写清 base/head commit（regen 依赖的树）；
- review 标准只有一条：**diff 里的每一处都能归因到已合入的有意变更**；
  出现无法归因的行 = 当作回归处理，不许合；
- diff 只做审计，不参与运行（`updates/handoff/` 不是测试输入）。

## 4. 本分支（`wip/fix5-order`）的处置

FIX5 只修 purpose 提示的顺序依赖，**不改任何快照**（`b8d2c66` 保持原样）。
理由：快照必须由最终 main 重生成（规则一）；本轨若再 regen 一次，只是把同一个
「中间态值」再刷一遍，反而掩盖「合 main 时还要再 regen」这一步。

FIX5 对 char 的影响：改的是 stderr 诊断通道（补登提示从「读卡层直接 print」
改为「只登记 + CLI 结束前 flush」）。char 只冻结 `(rc, stdout)`，stderr 不冻，
因此 25 条快照零变更；全量回归须与 clean main 的 8 红基线对齐（0 新红）。

## 5. 合 main 检查清单

- [ ] 所有待合分支已合入，最终 main 工作树干净（`git status` 无快照残留）
- [ ] `OPS_CHAR_REGEN=1 pytest Plugins/ops/tests/test_characterization.py -q` → 25 快照重生成
- [ ] 不带 regen 再跑 → `29 passed`
- [ ] `git diff` 逐条 review，每条都有归因（§2 表式）
- [ ] 单独 commit，说明写「P4-B 故意变更」+ 归因；只用显式路径
- [ ] `updates/handoff/INT-CHAR-SNAPSHOT-DIFF.diff` 已附（base/head 写清）
- [ ] 全量 `pytest -q --continue-on-collection-errors`：红点集合 == clean main 基线
      （INT-1 实测基线 8 条，node id 见 `updates/handoff/INT-1-NOTES.md` §4.1）

## 6. 反模式（INT-1 踩过/差点踩）

- 在功能分支 regen 后直接推进 main，并把 regen 混进功能 commit；
- 用「环境不同」解释快照 diff（先核对是不是规范容器；不是就补环境，不是放宽）；
- 为了让 char 绿而改 `test_characterization.py` 的归一化/断言（那等于拆保险丝）；
- 在非最终 main 的 merge 中间态 regen，把中间值当最终值；
- 把 `OPS_CHAR_ALLOW_CRASH=1` 当常规开关。
