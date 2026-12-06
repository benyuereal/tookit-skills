# REPLAY-FIX15 — 在新 main 上重做 faststart（首屏精简 + 缓存）

分支：`wip/replay-fix15`（base `1af2b9a`，不推 main）
原分支：`wip/fix15-faststart @109c9b3`（改的是 `engine/loop_views.py`）

## 0. 为什么是「重做」而不是「cherry-pick」

原 FIX15 的三处改动，在新 main（`1af2b9a`）上只有两处还能直接取：

| 文件 | 原分支改动 | 新 main 状态 | 处理 |
|---|---|---|---|
| `Plugins/ops/engine/persist/brief.py` | e2e 门契约段 + `_FASTSTART_MAX_LINES=60` + `_trim_to_budget` | merge-base `d41882a` 之后**未变**（`git diff d41882a 1af2b9a -- <path>` 输出为空） | 直接 `git checkout refs/tmp/fix15 -- <path>` |
| `Plugins/ops/engine/escalation.py` | tilelang `find_spec` 探针 + `candidates.yaml` `(mtime_ns,size)` 缓存 | 同上，**未变** → FIX4 的改法已在同一基线上，无冲突（checkout 后 `py_compile` + `ast.parse` 通过，2215 行） | 直接 checkout |
| `Plugins/ops/engine/loop_views.py` | `cmd_next` 首屏上限 35 / `cmd_status` 段整块删上限 60 | 文件已并入 `engine/loop.py`（`1af2b9a` 相对 merge-base 给 `loop.py` +7747 行），原 diff 的 hunk 行号全部失效 | **逐段手工移植**到 `loop.py` |

即：`brief.py` / `escalation.py` 直接取，`loop.py` 手工搬（每步 `py_compile`）。

## 1. 移植到 `engine/loop.py` 的四处

### 1.1 `_NEXT_SCREEN_MAX_LINES = 35`（`cmd_next` 之前）
可测常量 + 注释（attempt-67 归因：2 次 next 占 78.8s / 人读 47 行）。

### 1.2 `cmd_next` 人读分支：收集 → 截断
- 原来每个 `print(...)` 逐条落盘 → 改为 `_buf = []` / `_emit = _buf.append`，末尾统一 `print("\n".join(_lines))`。
- 超过 35 行：截到 34 行 + 第 35 行「…（首屏 N 行 > 上限 35：明细见 `loop.py next --json` / `loop.py status`）」；
  同时 `sys.stderr` 写一行 `[next] 首屏超上限 35 行（FIX15）…`。
- **`--json` 分支一字未动**（`_json_line(_json_dumps(plan))` 原样），JSON 不进截断路径。

### 1.3 `cmd_next` 明细三段 → 两行「硬约束 + 明细指路」
原 `强制晋升`（≤8 行）/ `传统矩阵`（≤4 行）/ `性能目标 + notes ≤6 行` → 合并为：
```
硬约束  最低可做层 P1；要求语言 hip（候选需声明 `language: hip`）；技术轴 P1；性能目标 ...
明细    `loop.py next --json`（detail.escalation/route/perf_target）；多轮编排 `advance.py ...`
```
语义没删：`escalation_report` / `traditional_plan` / `perf_targets.evaluate` 仍然被调用，
只是只取摘要字段；全量明细仍在 `next --json` 的 `detail.*` / `spec.*` 里。

### 1.4 `cmd_status` 拆成 `cmd_status`（人读，带 trim）+ `_cmd_status_impl`（原函数体）
- `cmd_status`：`--json` → **直通** `_cmd_status_impl`（不截断，JSON 契约不变）；
  非 JSON → `contextlib.redirect_stdout` 收进 `StringIO`，`_status_trim(..., 60)` 后一次 print。
- `_STATUS_SCREEN_MAX_LINES = 60`、`_STATUS_KEEP`（必保段头）、`_STATUS_DROP_ORDER`（删除顺序）、
  `_status_blocks`（非缩进行=段头）、`_status_trim`（按段整块删，先删删序靠前 + 同档最长的块；
  核心段 卡片/下一步/命令/阻塞/候选/已知最好/可跑候选/最强/最近一次/简报 永不删；末尾加一行指引）。
- 为什么按段：逐行删会留下孤立段头（实测「可跑候选（11 条）」下面一条都没有）。

### 1.5 移植时发现的一处**顺序修正**（原分支没有）
FIX11 的 v2 prompt 段（`OPS_V2=prompt` 才追加，≤100 行）在原 `cmd_next` 里是**最后一个 print**。
要把人读输出收进缓冲区再截断时，如果照原分支把它也 `_emit` 进 buffer，它会被 35 行上限截断
（实测 `test_prompt_mode_appends_v2_segment` 红：段尾出现「…首屏 62 行 > 上限 35」）。
处理：**v2 段排在首屏截断之后再 print** —— 它不算首屏，既不占 35 行预算，也不会被截断吃掉。
这条是新 main 才有的交互（原分支 fork 时 `test_next_v2_prompt.py` 还不存在）。

## 2. 测试与快照

- 新增 `Plugins/ops/tests/test_fix15_faststart.py`：原 16 条断言**语义一字未改**，只把
  `loop_views` fixture 改成加载 `engine/loop.py`（改名 `loop_engine`、模块名 `_fix15_loop`）；
  另加 1 条本轨护栏 `test_status_json_path_bypasses_trim`（`--json` 必须绕过 trim）。**17 passed**。
- `test_next_v2_prompt.py`：FIX11 的 golden 冻的是**改前** `next` 人读输出（含三段明细），
  FIX15 有意改这段 → golden 必须重新冻结。只改 `GOLDEN_PLAIN` 字面量 + docstring 说明来由，
  其余 17 条断言（含「旧输出必须是 v2 段的逐字节前缀」「`--json` 逐字节不变」）全部保留。**18 passed**。
- char 快照：`op-silu-mul__status_plain.txt` 77→62 行、`op-moe-layer-l1__status_plain.txt`
  88→62 行（`OPS_CHAR_REGEN=1` 重生成；文件头 2 行 `# rc`/`# command` 不计入首屏 → 实际 status 输出 60 行）。
  **只重生成这两张**：其余 5 条 char 失败在未改的 main 上同样失败（见 §4），不在本轨修。

## 3. 验证数字（node3 / `qwen38-yuebin-dflash2` 容器内实测）

### 3.1 首屏行数（三张真卡，`status`/`next` 非 JSON）

| 卡 | `next` 改前 | `next` 改后 | `status` 改前 | `status` 改后 |
|---|---|---|---|---|
| `op-silu-mul` | 35 | **21** | 75 | **60** |
| `op-moe-layer-l1` | — | **30** | — | **60** |
| `op-flash-mla` | — | **28** | — | **59** |

上限：next ≤30 ✅（常量 35，实测最高 30）、status ≤60 ✅。
`brief` faststart 块（moe 卡）**48 行**（含新增的 e2e 契约 3 段），≤60 ✅，且 e2e 契约在「任务类型」之前。

`status` 触到 60 行时 stderr 有一行 `[status] 首屏已压到 60 行（FIX15）：明细见 loop.py status --json。`；
`next` 未触上限，故无 stderr 提示。

### 3.2 `--json` 逐字节不变（`cmp`）

```
# status --json（silu 卡）
rc=0  3773 bytes  → cmp IDENTICAL

# next --json（silu 卡，同一目录切换 loop.py 版本对比）
base_rc=1 new_rc=1  3001 bytes  → cmp NEXT_JSON_IDENTICAL
```
做法：同一 clone 里先把 `loop.py` 换成 `1af2b9a` 版跑一次，再换回本轨版跑一次，`cmp`。
（第一次跨目录对比出现过 `v2.prompt.chars 2334 vs 2329`：那是 `v2_shadow` 把 cwd 路径长度算进
渲染结果，新 clone 路径更长；同目录复测即 IDENTICAL，与本次改动无关，baseline 树同样复现。）

### 3.3 延迟（`time.time()` 包 subprocess，各 3 次取中位；silu 卡）

| 命令 | main `1af2b9a` | 本轨 | 目标 |
|---|---|---|---|
| `next`（人读） | **18.89s** | **4.98s / 5.55s**（两轮） | ≤12s ✅ |
| `next --json` | — | **4.77s / 5.19s** | ≤12s ✅ |
| `status`（人读） | 6.57s | **6.00s / 6.50s** | ≤12s ✅ |
| `status --json` | — | **5.95s / 6.35s** | ≤12s ✅ |

`next` 18.9s → ~5s 的收益来自 `escalation.py`（已 checkout）两处：
1. `probe_language("tilelang")`：`import tilelang` 实测 **14.55s** → `find_spec` **0.000s**；
2. `_load_candidates` 的 `(st_mtime_ns, st_size)` 缓存：冷 0.0963s → 热 **0.00009s**。

### 3.4 缓存正确性（不是只测速度）

- 同文件连读两次：`same_object=True`（命中缓存，0.00009s）。
- 只 `os.utime` 改 mtime（内容/大小不变）→ 仍命中：`(mtime,size)` 是同源判据，符合设计。
- **追加一行内容**（size 变）→ `invalidated_differs_object=True`（缓存正确失效）。
- `probe_language("tilelang")` → `ok=True, why="tilelang 可解析"`，与 `import` 语义一致。

## 4. 测试结果（容器内全量）

命令：`pytest -q -m "not __never__" -p no:randomly`（`-m "not __never__"` = 全量，
含 `testpaths = Plugins/ops tests` 的 integration/char/env/gpu 层）。

| 树 | passed | failed | skipped |
|---|---|---|---|
| `1af2b9a`（pristine `main`，独立 clone `/workspace/replay15-base`） | 549 | **6** | 1 |
| `wip/replay-fix15`（本轨） | **566** | **6** | 1 |

**0 NEW**：两侧 failed 清单**逐条相同**（同为这 6 条 pre-existing）：
`test_characterization.py::test_snapshot[history_moe__next_json]`、
`[op-flash-mla__next_json]`、`[op-flash-mla__status_json]`、`[op-flash-mla__status_plain]`、
`[op-moe-layer-l1__next_json]`、`test_gates.py::test_gate_s1_scenarios`。
`passed` +17 = 本轨新增的 17 条 `test_fix15_faststart.py`。

这 6 条与本轨无关（**未修**，需 lead 决策）：
- 5 条 char：`op-flash-mla__status_plain` 是 `nextstep` 判定变了（`EVALUATING(ab_test)` →
  `GENERATING(implement)`）留下的陈旧快照；其余 4 条 `next_json`/`status_json` 同理。
- `test_gates.py::test_gate_s1_scenarios`：`stage.s1_evidence` 门要求 PMC/ISA/TRACE 归因证据，
  测试夹具只给 roofline → 门按设计拒（是**测试夹具与门语义脱节**，非本轨引起）。

char 子集（`test_characterization.py`）单独对比：main 21 passed / 5 failed；本轨 21 / 5（同一批）。

## 5. 本轨没做的事 / 风险

1. **`test_next_v2_prompt.py` 的 golden 是本轨重冻结的** —— 必做：它冻的正是 FIX15 要改的那段
   人读输出。已在 docstring 写清「REPLAY-FIX15 重冻结」来由与不可丢的明细去哪看。
   若 lead 不认可改 FIX11 的 golden，替代方案是删掉该文件的 14 条 golden 断言（但会丢
   「默认档逐字节不变」与「v2 段是旧输出后缀」这两条护栏）。
2. **`op-moe-layer-l1__status_plain.txt` 也重生成了** —— 它同样 >60 行，不重生成就是本轨引入的新红。
   两张 status_plain 快照一起进本轨 commit，需在 P3-A/task-47 的快照体系里登记「因 FIX15 首屏压缩更新」。
3. `op-flash-mla__status_plain` 现在是「本轨 + 别轨」双重过期：本轨把它压到 ≤60 会再变一次，
   但它在 main 上**已经红**，所以本轨没重生成它（否则会把别轨的行为差异冻进本轨 commit）。
   建议随修 `nextstep` 判定的人一起重生成。
4. 首屏是**硬截断**：`status` 在 silu/moe 卡正好 60（`_status_trim` 删到 59 + 1 行指引）。
   真臂上 `blocked[]` 很长时，「阻塞」段是 KEEP 不会被删；删的是 方向/轮次/口径/可用工具
   —— 这些都有 `queue` / `toolbox --all` 入口。
5. **没跑真臂**（按任务约束）。首屏收益方向与 attempt-67 归因一致，但
   「首跑 424s → ≤180s」要下一次 attempt 实测验证。

## 6. 复现命令

```sh
# node3
docker exec -i qwen38-yuebin-dflash2 sh -c '
  cd /workspace/replay15 && git checkout wip/replay-fix15

  # 行数（三张卡）
  for c in op-silu-mul op-moe-layer-l1 op-flash-mla; do
    echo "$c next=$(python3 Plugins/ops/engine/loop.py -C Plugins/ops/skills/$c next 2>/dev/null | wc -l)"
    echo "$c status=$(python3 Plugins/ops/engine/loop.py -C Plugins/ops/skills/$c status 2>/dev/null | wc -l)"
  done

  # JSON 不变（同目录切版本）
  cp Plugins/ops/engine/loop.py /tmp/loop_patched.py
  C=Plugins/ops/skills/op-silu-mul
  python3 Plugins/ops/engine/loop.py -C $C next --json > /tmp/new.json 2>/dev/null
  git show 1af2b9a:Plugins/ops/engine/loop.py > Plugins/ops/engine/loop.py
  python3 Plugins/ops/engine/loop.py -C $C next --json > /tmp/base.json 2>/dev/null
  cp /tmp/loop_patched.py Plugins/ops/engine/loop.py
  cmp /tmp/base.json /tmp/new.json && echo NEXT_JSON_IDENTICAL

  # 全量
  python3 -m pytest -q -m "not __never__" -p no:randomly
'
```
