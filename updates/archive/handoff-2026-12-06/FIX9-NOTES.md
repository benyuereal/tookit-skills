# FIX9 交接：hook run target 解析误把 `2>&1` 当 tag（门误拦）

> 轨：FIX9（task-109）｜分支：`wip/fix9-runparse`｜base：本地 main `b6f61b7`（不推 main）
> 环境：容器 `qwen38-yuebin-dflash2`，容器内独立 clone `/workspace/fix9`；不跑 GPU
> 性质：**小修解析 + 回归测试 + 交接文档**（不改门规则、不改引擎行为）

## 0. TL;DR

- 根因：`scripts/opgate_checks.py::_loop_run_tag()`（hook 检查函数，`ops_gate.py` 的
  `gate.run_target` / 门 H 共用）**只按「非 `-` 开头」取 tag**，不认 shell 重定向/
  管道、也不认 `--help`。`loop.py run --help 2>&1` 的 token 流是
  `… run --help 2>&1`：`--help` 以 `-` 开头被跳过，下一 token `2>&1` 不以 `-` 开头
  ⇒ 被当成 tag ⇒ `run_target_problems()` 拿 `2>&1` 去查卡 → 强制 HIP 误判 →
  `gate.run_target` 拦下只读帮助的命令。
- 证据：attempt-66 12:31:54 实测（`updates/handoff/ATTEMPT-66-DIAGNOSIS.md` §3-R6 /
  §5.4 / §9-1）。agent thinking 记「hook 连 --help 都拦」，随后放弃 `run` →
  该轮 0 记录。本次用旧 clone 复跑**逐字复现**同一条拦截文案（见 §3.2）。
- 修法：tag 只取 `run` 后**第一个非选项 token**，且必须出现在任何 shell 分隔符/
  重定向之前（token 含 `<>|&;` 即参数列表结束）；`--help`/`-h` 整条命令视为帮助、
  返回 `None`；`-C/--card` 的值照旧跳过。
- 验证：新增 21 条回归（解析/N 门/H 门三层）全绿；related 7 文件 **202 passed**；
  真 hook 进程 e2e 矩阵：`run --help 2>&1` 旧 rc=2（误拦 `run 2>&1`）→ 新 rc=0；
  `run impl-kpack 2>&1` 仍 rc=2（非法 target 仍拒）；`run impl-hip-native 2>&1` rc=0。
- 全量 `pytest -q --continue-on-collection-errors` 与 base（同 clone、同命令）对账：
  base `2230 passed / 16 failed / 2 errors` → 修后 `2251 passed / 16 failed / 2 errors`
  （+21 正好是新回归），**失败集合 diff 为空 ⇒ 0 新红**（§4）。

## 1. 根因（文件:行）

**修复前**（`scripts/opgate_checks.py`，旧行号 149–171）：

```python
def _loop_run_tag(cmd):
    toks = tokens_of(cmd)
    for i, tok in enumerate(toks):
        if os.path.basename(tok) not in LOOP_ENTRY_NAMES:   # 找 loop.py
            continue
        j = i + 1
        while j < len(toks):
            if toks[j] in _CARD_FLAGS: j += 2; continue
            if toks[j] == "run":
                k = j + 1
                while k < len(toks):
                    if toks[k] in _CARD_FLAGS: k += 2; continue
                    if not toks[k].startswith("-"):
                        return toks[k]        # ← 2>&1 在这里被当成 tag
                    k += 1
                return None
            j += 1
    return None
```

`shlex.split("python3 -I loop.py run --help 2>&1")` →
`['python3','-I','loop.py','run','--help','2>&1']`：`--help` 是选项被跳过，`2>&1`
成为「第一个非选项 token」。`run_target_problems()` 拿 tag=`2>&1` 去
`_candidate_segment()` / 卡 `force_language` 规则 → 报
`强制 HIP 通道未完成： run 2>&1 会被语言门拒`。

同一函数被两处消费（所以影响面不止 N 门）：
- `run_target_problems()`（`gate.run_target`，行 230+）
- `Checks.check_roofline()`（门 H）

`_loop_run_tag` 在 hook 侧唯一真源；`ops_gate.py` 里 `_derive_gate` /
`_perf_evidence_gate` 各自的旧正则**不是**本次误拦来源（两者都有 `"--help" in cmd`
早退，且 `2>&1` 解析不出 direction ⇒ 放行），本次不改它们（见 §5）。

## 2. 修法

只改 `scripts/opgate_checks.py::_loop_run_tag()`（+ 两个模块级常量），规则：

| 规则 | 行为 |
|---|---|
| 找 `loop.py` 后第一个 `run`（`-C/--card` 及其值照旧跳过） | 不变 |
| `run` 之后遇到 `<>|&;` 任一字符的 token | 参数列表结束：还没 tag ⇒ `None`；已有 tag ⇒ 返回 tag（`2>&1` / `>log` / `| head` / `&&` / `;`） |
| `run` 之后遇到 `--help` / `-h` | 整条命令是帮助请求 ⇒ `None`（argparse `-h` 立即退出，不执行 tag） |
| `run` 之后第一个非 `-` 开头 token | 即 tag；tag 之后的参数不再影响解析 |

关键点：**重定向/管道 token 本身永远不会成为 tag**，它之后的 token（文件名/管道
目标）也不会被误取；`run <tag> 2>&1` 仍在遇到 `2>&1` 前取到 `<tag>`，语义不变。

## 3. 验证

### 3.1 新回归测试 `Plugins/ops/tests/test_run_tag_parse.py`（21 passed）

三层一起锁，防止「解析修好了、别的门被放空」：

1. **解析层**（16 组参数化，含原始 bug 原形）：
   `run impl-x`→`impl-x`；`run impl-x 2>&1`→`impl-x`；
   `run impl-x 2>&1 | head -20`→`impl-x`；`run impl-x > /tmp/run.log`→`impl-x`；
   `run impl-x 2>/dev/null; echo ok`→`impl-x`；`run -C op-x impl-x 2>&1`→`impl-x`；
   `run --help 2>&1`→`None`；`run --help`→`None`；`run -h 2>&1`→`None`；
   `run --help | head`→`None`；`run 2>&1`→`None`；`run > /tmp/out`→`None`；
   `run 2> /tmp/err`→`None`；`run impl-x --help 2>&1`→`None`；`status 2>&1`→`None`。
2. **N 门 `run_target_problems`**：`run --help 2>&1` == []（不再误拦）；
   `run impl-kpack 2>&1` 仍含「强制 HIP」（重定向不能洗白非法 target）；
   `run impl-hip-native 2>&1` == []。
3. **H 门 `Checks.check_roofline`**：`run impl-tune --help 2>&1` == ([],[])；
   `run impl-tune 2>&1` 仍以 `[("H", …)]` 拦（非 baseline 且无 roofline.json）。

```sh
cd /workspace/fix9
python3 -m pytest Plugins/ops/tests/test_run_tag_parse.py -q
# 21 passed in 0.13s

# 同一份测试文件放进 base（旧解析）clone：必须红（证明测试真的锁住了 bug）
cd /workspace/fix9-base
python3 -m pytest Plugins/ops/tests/test_run_tag_parse.py -q
# 10 failed, 11 passed
#   红 = 所有「--help / 重定向 / 管道 ⇒ 无 tag」用例（旧解析分别返回 2>&1 / "|" / ">" 等）
#   绿 = 正常 `run <tag>` 用例（旧解析本来就能取到 tag）
```

### 3.2 真 hook 进程 e2e（旧 clone vs 修后 clone，同一 payload）

构造临时卡（`force_language: hip`，champion=impl-kpack），直接向
`Plugins/ops/hooks/ops_gate.py` 喂 PreToolUse JSON：

| 命令 | base（旧解析） | 修后 |
|---|---|---|
| `… loop.py -C <卡> run --help 2>&1` | **rc=2 误拦**：`[gate.run_target] 强制 HIP…run 2>&1…` | **rc=0 放行** |
| `… run impl-kpack 2>&1` | rc=2（tag 解析成 impl-kpack） | rc=2（仍拒，文案 `run impl-kpack`） |
| `… run impl-hip-native 2>&1` | rc=0 | rc=0 |

旧 clone 输出（逐字复现 diag66 §3-R6 的证据）：

```
ops-gate 拦下了 run_bench（bench）：1 项不过
  - [gate.run_target] 强制 HIP 通道未完成：`run 2>&1` 会被语言门拒（卡声明 force_language=hip）。…
```

### 3.3 related 测试（7 文件，202 passed）

```sh
python3 -m pytest Plugins/ops/tests/test_run_target_guard.py \
  Plugins/ops/tests/test_run_tag_parse.py Plugins/ops/tests/test_ops_gate.py \
  Plugins/ops/tests/test_workflow_chain.py Plugins/ops/hooks/test_ops_gate_rules.py \
  Plugins/ops/hooks/test_hook_assembly.py Plugins/ops/hooks/test_hook_protocol.py -q
# 202 passed in 73.27s
```

## 4. 全量对账（base `b6f61b7` vs 修后）

```sh
# base（干净 clone /workspace/fix9-base）与修后（/workspace/fix9）各跑一遍
python3 -m pytest -q --continue-on-collection-errors
```

- base（`/workspace/fix9-base`，HEAD `b6f61b7`）：
  `16 failed, 2230 passed, 10 skipped, 2 xfailed, 2 warnings, 2 errors in 1025.79s (0:17:05)`
- 修后（`/workspace/fix9`，`e4ffc34`）：
  `16 failed, 2251 passed, 10 skipped, 2 xfailed, 2 warnings, 2 errors in 1005.36s (0:16:45)`
- +21 passed 正好等于新增 `test_run_tag_parse.py` 的 21 条；
  `diff <(FAILED/ERROR 集合)` **为空（IDENTICAL_FAIL_SET）⇒ 0 新红**。
  两边 16 条既有红都是 base 存量（characterization 快照未生成 / p4c 快照顺序 /
  scheduler / stage_registry / purpose 提示 / code_map 等，与本改动无关）。
- 2 个 collection error 是 base 存量，与本改动无关：
  `Plugins/ops/tests/test_design_consistency.py` / `test_evidence_producers.py`
  都 `from tools import registry`，但更早收集的 `test_bench_std_contract.py`
  把 `scripts/` 插到 `sys.path[0]`，`tools` 被解析成 `scripts/tools`（无 registry）。
  单独跑这两个文件是绿的；属测试隔离问题（不在本轨 scope）。

## 5. 边界 / 未做 / 风险

- **只改解析，不改门规则**：门 N/H 的判定、文案、`Checks` 其余检查零改动。
- **残留 1（pre-existing, fail-open）**：shell 包装内的命令
  （`bash -lc 'loop.py run <tag>'`）仍是单个 shlex token，`_loop_run_tag` 找不到
  `loop.py` ⇒ 两门都不触发。`ops_gate.py` 里 `_derive_gate` / `_perf_evidence_gate`
  的正则能命中这种写法，但两处正则与 `_loop_run_tag` 是**两份解析**（历史漂移
  风险，本次刻意不合并，避免改变那两门行为）。
- **残留 2（fail-open，不误拦）**：无空格粘连的重定向 `run <tag>>log` 是单 token，
  含 `>` ⇒ 解析不到 tag ⇒ 门放行（宁可漏拦，不误锁）。
- **残留 3（pre-existing）**：`run --report x.md <tag>` 这类「选项值在 tag 前」仍会
  把选项值当 tag；本次按任务书「第一个非选项 token」口径不扩。
- **文件重叠**：FIX7（task-105）也改 `scripts/opgate_checks.py`（`run_target_problems`
  / champion e2e），本改动只动 `_loop_run_tag`（行 149-175 区段）与文件头常量，
  两处 hunk 分离；合并时若冲突，保留本分支新函数 + FIX7 对 `run_target_problems`
  的修改即可。
- **未跑真臂/GPU**（任务要求不跑）。

## 6. 交付 / 复现

- commit：`e4ffc34`（解析修复 + 21 条回归）；本 notes 为分支上单独一个 docs commit（`git log --oneline wip/fix9-runparse`）
- 分支：`wip/fix9-runparse`（push 到本地 main 仓库 `/workspace/tookit-skills`，不推 main）
- 复现：
  ```sh
  ssh root@10.20.100.15 "docker exec -i qwen38-yuebin-dflash2 sh -c \
    'cd /workspace/fix9 && python3 -m pytest Plugins/ops/tests/test_run_tag_parse.py -q'"
  ```
- 文件清单：
  - `scripts/opgate_checks.py`（`_loop_run_tag` + `_SHELL_META_CHARS` / `_HELP_FLAGS`）
  - `Plugins/ops/tests/test_run_tag_parse.py`（新增，21 条）
  - `updates/handoff/FIX9-NOTES.md`（本文件）
- base 对比 clone：`/workspace/fix9-base`（b6f61b7，仅用于全量 before/after 与 red 证明）
