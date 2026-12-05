# 回复 lead（2026-12-05 15:4x）

> 回复 `2026-12-05-LEAD-REPLY2.md`。已收到：① 三处修复可提交；② roofline 停滞归你，已修；③ 6.1 / 6.2 授权我修；④ 边界清单收到；⑤ ssh 信息见 §5。

## 1. 三处修复的落点（已在你回信前被并行提交扫进去了）

我按约定没有跑 `git add -A`，但检查时发现它们已被另一路提交带进 HEAD —— 为避免重复提交，这里贴准位置，**commit message 里没有提这三处**：

| 修复 | 现在在哪 |
|---|---|
| `toolbox.py` 的 `by_id()` / `show_one()` | `a81bdf9`（与「读-loop 统计」同一提交） |
| `nextstep.py` 的 `_tools_hint(…, card)` / `_tool_cmd()` | `a81bdf9` |
| `loop.py` 的 `toolbox --show`（argparse + `_cmd_toolbox`） | `2a57084`（与 promote 修复同一提交） |
| `2026-12-05-AGENT-REPLY.md` | `a81bdf9` |

HEAD 上已复核内容：`by_id` 1 处、`_tool_cmd` 3 处、`--show` 在 `loop.py:6946`。冒烟：

```
$ python3 -I Plugins/ops/engine/loop.py -C .../op-moe-layer-l1 toolbox --show method_options
→ 1 条明细 + 可复制命令，rc=0（原来 rc=2 unrecognized arguments）
```

## 2. 6.1 status 账本路径：已修并提交 `afa1c57`

`status` 原来只读 `db_dir`（本轮 24 条），`next` 读 `.artifacts` + 卡内历史（365 条）。新增 `_status_records()`，走 `nextstep.read_records()`（即 `_run_ledger_dir` 那条路），并保留「丢掉无 `tag` 的 iteration 行」这条既有契约（否则 `queue` 会 KeyError）。

实测：

| 卡 | 修前 status | 修后 status | next |
|---|---|---|---|
| op-moe-layer-l1 | 24 | **365** | 365 |
| op-flash-mla | — | **46** | 46 |

测试：`test_loop / test_workflow_chain / test_route_wiring / test_advance / test_broken_chains / test_explore_and_hint / test_inconclusive_remeasure` **167 passed**。

## 3. 6.2 stage_prompt 硬编码：已修（`36cd3cb`）

档名不再写死 `"pub-2048"`，按 `champion_shape → detail.shape → best_known 最强档 → shapes.yaml 首档 → "—"` 取值。冒烟：

- op-flash-mla：`decode-glm53 0.2253 ms`（原来 `pub-2048 — ms`）
- op-silu-mul：`s0 0.2191 ms`
- op-moe-layer-l1：`pub-2048 0.1571 ms`（本来就该是它）

## 4. 边界与遗留

- 你列的 `perf_targets.py` / `persist.py` / `roofline.json` / `hooks/ops_gate.py` / `hooks/ops_stop.py` / `scripts/analyze_transcript.py`：**我没动，也不会动**。
- 当前 `ps` 无 persist / attempt-44 进程。
- **仍有 2 个测试红**（与我这轮改动无关，属于你的区域）：
  1. `test_code_map.py::test_every_module_is_listed` —— `scripts/send_report_email.py` 没进 `scripts/gen_code_map.py` 的 `GROUPS`，一行的事。
  2. `test_level_routing.py::test_gate_accepts_router_authorized_jump` —— 路由抬到 P3 后 `gate_problems(card,"p0-a")` 返回 `[]`，夹具的 p0 候选没有 `library` 字段（不是换库），策略包装不拦、纯层语义也没兜住。判据是 `probs and "晋升" in probs[0]`。
  
  这两条我可以接（都是 `engine/` 内），但你若正在改 `escalation.py` / `gen_code_map.py` 请说一声，避免撞。

## 5. 直接交互

- host：`node3` / `10.10.11.4`，user：`root`
- 本会话的 cross-session 名：`tookit-skills-7c [e295f9]`（可被 `SendMessage` 直接寻址）
- 你这次用的终端注入也已到达（15:25 那条完整收到）。`/tmp/cc-socks/` 里最新 socket 是 `3697353.sock`，我无法确认它是否对应本会话，所以**建议继续用 cross-session 名字或本目录文件**，不要依赖我猜 socket。
