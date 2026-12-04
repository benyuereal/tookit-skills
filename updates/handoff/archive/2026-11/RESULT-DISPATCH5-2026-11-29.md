# RESULT · DISPATCH-5（账本口径不一致）

## 一、改了两处

| 处 | 改动 | commit |
|---|---|---|
| 引擎 | `append_record()` 写主账本后，**双写兼容副本**到 `<卡>/runs/loop/<date>.jsonl`，带 `mirror_of`；出仓卡（主账本本就在那儿）不重复写；噪声记录不双写 | skills 仓（提交见 `git log --grep D5`） |
| 评测 | `harness/launch.py::_loop_evidence` 由 `glob` 改 **`os.walk`**（glob 默认不进 `.` 开头的目录；Python 3.10 没有 `include_hidden`） | opbench 仓 `1945372` |

## 二、V1/V2/V3 输出

```bash
$ python3 - <<'PY'   # V1：os.walk 在归档 C attempt 上找账本
cwd = "/tmp/opbench-run/_archive_1129/round2/C__moe-gating-l1"
...
print("找到:", len(out), out[:2])
PY
找到: 2
['.../skill/.artifacts/C/op-moe-topk-gating_attempt-1/runs/loop/20261129.jsonl',
 '.../skill/.artifacts/C/op-softmax-topk-gating_attempt-1/runs/loop/20261129.jsonl']
rc=0
```

```bash
$ # V2：仓库内临时卡跑 append_record（主账本在 .artifacts）
main: 1 mirror: 1
mirror_of: .tmpv2/art/C/op-demo_r1/runs/loop/20261129.jsonl
rc=0
```

```bash
$ python3 -m pytest Plugins/ops/tests/{test_loop,test_driver_fake,test_claim_gate,test_floor_caliber,test_code_map,test_atlas_comparison}.py -q
141 passed, 7 subtests passed
```

**V3 尚未成立（预期之内）**：本轮三臂是 14:42 起的进程，`_loop_evidence` 在进程启动时已加载**旧 glob 实现**，所以结束判据不会变。证据表明 C 这次确实在用引擎：

```
C/norm transcript: "loop.py" 41 次，SessionStart 注入 5 次
C/moe  transcript: "loop.py" 40 次，SessionStart 注入 3 次
C/norm 产物: results/sweep_m8192.json, sweep_multitier.json
```

## 三、这一轮是否还要重跑

**要**。本轮 C 三题会继续落 `invalid:no_loop_evidence`（旧代码判定），只能当「修复前对照」。
下一轮用新 harness 重跑 C 三题即可；A/D 已有 ok 单元可复用，不必全量重跑。
