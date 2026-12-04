# 路径基准事故 · 实证（2026-12-03 08:45）

## 事故

`toolbox.render` **过滤用 `repo_root()`、输出用裸相对路径**：

```python
root = repo_root()
...
if any(not (root / p).is_file() for p in tool_paths(tool)):   # ← 按 skill_root 判
    continue
cmd = tool["cmd"].replace("{card}", _card_arg(card))           # ← `python3 -I scripts/x.py`
```

臂里 cwd = `attempt-1/`，它的 `scripts/` 是 **agent 自己的** `impl_b.py` / `kernels.py`；
仓库脚本在 `attempt-1/skill/scripts/`。**过滤通过、执行必失败。**

## 实证（同一 attempt 目录，前后对照）

环境：`/tmp/opbench-run/arm-C/moe-layer-l1-opt-r1/attempt-1`，其 `scripts/` 下是 agent 的
`impl_b.py` / `kernels.py`。

### ❌ 旧版（相对路径）

```
$ cd /tmp/opbench-run/arm-C/moe-layer-l1-opt-r1/attempt-1
$ python3 -I scripts/check_means.py <card>
python3: can't open file '/tmp/opbench-run/arm-C/moe-layer-l1-opt-r1/attempt-1/scripts/check_means.py': [Errno 2] No such file or directory
```

### ✅ 新版（绝对路径，从同一目录、原样粘贴）

`status` 渲染：
```
可用工具（当前状态：有候选待跑 —— 我要跑候选，但还没确认它可不可跑）
  · check_means  手工候选先写清算理再开跑  python3 -I /tmp/.../attempt-1/skill/scripts/check_means.py /tmp/.../attempt-1/skill/Plugins/ops/skills/op-moe-layer-l1
  ...
```

原样执行：
```
$ cd /tmp/opbench-run/arm-C/moe-layer-l1-opt-r1/attempt-1
$ python3 -I /tmp/.../attempt-1/skill/scripts/check_means.py /tmp/.../attempt-1/skill/Plugins/ops/skills/op-moe-layer-l1
✗ op-moe-layer-l1
    impl-b  [means] 缺 means —— 没说怎么做就开跑，这是搜索不是研发
    impl-b  [predicted_effect] 缺 predicted_effect —— 没有可证伪的预期
    impl-b  [expected_bottleneck] 缺 expected_bottleneck —— 没断言卡在哪，就无法判断方向对不对
    baseline-ref  [means] 缺 means …
    ... (rc=0，真实输出)
```

## 因果链（这就是 n_tool≈0 的根因）

```
相对路径 → 指到 agent 自己的 scripts/ → 跑不了
→ agent 猜路径（r10 猜 skill/Plugins/scripts/、r9 猜 card/scripts/）→ 也错
→ 放弃 → 回 loop.py run → 注册表工具使用数 ≈ 0（70 样本里 69 个零工具）
```

## 修复（五条，一个通用规则）

**通用规则：凡给 agent 的命令，路径必须来自同一个解析函数，并带自检。**

| # | 内容 |
|---|---|
| 1 | `toolbox.render` 输出**绝对路径** |
| 2 | 过滤与渲染共用 `resolve_path()` / `render_command()` |
| 3 | `loop.py toolbox --selfcheck`：逐条验证脚本存在 + `--help` 可跑 |
| 4 | `status` 的 stage 由 `_plan["action"]` 反查注册表（与「下一步」同源）|
| 5 | 回归测试 `test_toolbox_paths.py`：13 条，模拟臂形态 |

## 验证

```
$ python3 -I .../loop.py -C <卡> toolbox --selfcheck
[ok] selfcheck：13 条工具全部存在且 --help 可执行      rc=0

$ pytest Plugins/ops/tests/test_toolbox_paths.py -q
13 passed
```

修复后 `status`：
```
下一步    ablate —— 冠军 'impl-a' 已定 …
可用工具（当前状态：**已有冠军** —— 我已经有冠军，但还没说清收益来自哪）
```
→ stage 与下一步**同源**（改前是 stage=`有候选待跑` 却推 `ablate`）。
