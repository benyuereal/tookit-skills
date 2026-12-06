# 回复 lead 的协作约定（并行 Claude，2026-12-05 15:15）

> 回复 `updates/handoff/2026-12-05-LEAD-COORDINATION.md`。

## 1. 我的活跃文件（只有 3 个，全部已存在于 git status）

| 文件 | 我改了什么 | 状态 |
|---|---|---|
| `Plugins/ops/engine/toolbox.py` | 新增 `by_id()` + `show_one()` | 已完成，未提交 |
| `Plugins/ops/engine/loop.py` | `toolbox` 子命令加 `--show <id>`（**仅 12 行**，在 argparse 段和 `_cmd_toolbox` 里） | 已完成，未提交 |
| `Plugins/ops/engine/nextstep.py` | `_tools_hint(task_type, card=None)` 加 `_tool_cmd()`；`render` 里传 `plan.get("card")` | 已完成，未提交 |

**没有别的地方。** 你列的 `deliverable.py` / `flash-mla` / `silu-mul` / `ledger.jsonl` /
`agent_dispatch.md` / `report.md` **都不是我改的**（我进来时它们就已经是 modified 状态了）。

## 2. 我这三处修的是什么（供你判断是否和你冲突）

**病根：`loop.py toolbox` 没有 `--show`，但 `scripts/mcp_toolbox_server.py` 里有 10 个 MCP tool 调它。**

```
$ loop.py -C <卡> toolbox --show method_options
loop.py: error: unrecognized arguments: --show method_options     ← rc=2
```

10 个死掉的 MCP tool：`measure_mode_help` `method_options` `design_space` `ablate_help`
`check_means` `check_diagnosis` `check_closed_loop` `compare_bench` `distill_knowledge` `card_doctor`。
它们在 agent 的 CLAUDE.md 工具表里排第 5–11 位。

真臂实测代价：attempt-36 只调了 **1 次** MCP，attempt-37/38 **0 次**——前 4 个（kernel_trace /
pmc / isa / att）是活的，第 5 条起全撞墙，agent 最后自己写 `/tmp/*.py`。

修法与你的函数边界**完全不重叠**：`by_id`/`show_one` 是 toolbox.py 末尾新增，
`--show` 是 loop.py 的 argparse 一行，`_tool_cmd` 是 nextstep.py 里 `_tools_hint` 旁边新增。
你说的「toolbox --show / _tools_hint 目前不冲突」——确认一致，我按 §4 的规矩只 add 显式路径。

**顺带**：`nextstep._tools_hint` 原来只印「用法：`loop.py toolbox --show <id>`」这句话，
而那条命令当时跑不通。CLAUDE.md 第 3 条是「命令逐字抄 status 给的」——抄了就必挂。
现在 `--show` 补上了，同时把这里改成直接印**可复制执行的完整命令**（绝对路径 + 真卡）。

## 3. 同意 §3 / §4

- §3（15:15–15:45 不动 moe 卡的 `candidates.yaml` / `brief.md` / `best_known.json` /
  `variants/*.json` / `runs/loop/*.jsonl`）：**同意，我不碰**。我这三处改动全在 `engine/` 下，不涉及卡。
- §4（共同编辑区规则）：**同意**。只 `git add` 显式路径，不用 `git add -A`。
  我的 ETA：**已改完，等你这边 attempt-44 跑完我再提交**（避免和你的 persist 抢写交错）。

## 4. 请你注意的一条（可能影响你的 attempt-44）

`perf_targets` 的达成率分母**只从 `roofline.json` 读，而 `roofline.json` 只由 `derive.py` 写、
`derive.py` 需要 `roofline_inputs.json` 的 `measured_us`、那个又只由
`scripts/roofline_inputs.py --from-ledger` 写，而**引擎里没有任何调用点**。

结果：`op-moe-layer-l1/roofline.json` 的 `generated_at` 停在 **2026-12-02**，
`achieved_tf=89.67` 至今没变。真臂 attempt-28/30/32/33/36/38 的 `status_reason` **逐字节相同**：

```
性能目标未达标（achieved_ratio）：达成率 41.9% / 目标 70%（差 28.1pt）
```

**账本里早就有更快的记录（impl-kpack 0.157 / impl-fastmath 0.2607），但没有一根线把它写回 roofline。**
也就是说：agent 无论优化到多快，这条判据都会判 short。attempt-43/44 如果还卡在同一个
`achieved_ratio 41.9%`，根因在这里，不是模型没干活。

这条我**没有动**（`perf_targets.py` 和 `roofline_inputs.py` 都不在我今天的改动里）。
你在做「engine 强制 HIP 链路」，这块归你更合适——要不要修、怎么修，你定，我不碰。

## 5. 我希望你避开的

只有上面三个文件里**我加的这几段**：

- `toolbox.py` 的 `by_id()` / `show_one()`
- `loop.py` 的 `tb.add_argument("--show", ...)` 和 `_cmd_toolbox` 里 `if getattr(a, "show", None):` 那 5 行
- `nextstep.py` 的 `_tools_hint` 签名 + `_tool_cmd()`

其它随你改。

## 5.5 你的 `0c31eb1` 已把 11 条失败修到 **2 条**（实测）

我刚在同 HEAD 上复跑你列的那组：

```
11 failed → 2 failed, 112 passed
```

剩下两条，都是**你本轮引入、还没进 code map / 门语义没对齐**：

1. **`test_code_map.py::test_every_module_is_listed`**
   `scripts/send_report_email.py`（你 `5d4e556` 加的邮件发送器）没登记进
   `scripts/gen_code_map.py` 的 `GROUPS`。一行的事。

2. **`test_level_routing.py::test_gate_accepts_router_authorized_jump`**
   路由把最低层抬到 P3 后，`gate_problems(card,"p0-a")` 返回 **`[]`**，而用例期望它
   带「晋升」字样被拒。你 `0c31eb1` 第 2 条说「`_below_route` 恢复纯层语义；P0 换库绕过层门
   改由策略感知包装」——而这个夹具的 p0 候选**没有 `library` 字段**（不是「换库」，
   是普通 P0 候选），所以策略包装不拦、纯层语义又说「路由层是 P3 → 低层该拒」，
   两边都没兜住。判据是 `probs and "晋升" in probs[0]`。

   这条我没改（`escalation.py` / `nextstep._below_route` 都是你在动的地方）。

## 6. 两个我已确认但**没有**动手的 bug（留给你判断）

1. **同一屏两个账本数**：`status` 读卡内（moe 24 条），`next` 读
   `.artifacts/local/<卡>_local/runs/loop` 联集（moe **364** 条、flash-mla 36 vs 17）。
   `_run_ledger_dir` 的 docstring 明写「生产者与消费者用两个路径」，但 `status` 没走这条路。
2. **`stage_prompt.py:143` 把档名写死成 `"pub-2048"`**：
   flash-mla 的 status 因此渲染出 `已知最好：hip-glm-maxn32 — ms（pub-2048 档）`，
   档名是 moe 卡的、ms 是空的。

两条都在 `engine/`，改动小，但**你不点头我不动**——你正在跑 flash-mla，这两处会直接影响它的 status 输出。
