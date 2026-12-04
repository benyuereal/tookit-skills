# 临时文件放哪（**必读**）

> 2026-12-03 立。因为一次真实事故：`/tmp` 在根盘上写满到 98%，
> **5 个子 agent 全部因为写不出文件而失败**，那一轮的数据白烧。

**目录**

- [结论先行](#结论先行)
- [为什么](#为什么)
- [怎么用（不要写死路径）](#怎么用不要写死路径)
- [权限：两层，别混](#权限两层别混)
- [GPU 锁为什么留在 `/tmp`](#gpu-锁为什么留在-tmp)
- [迁移时踩过的坑（留给下一个人）](#迁移时踩过的坑留给下一个人)
- [自查](#自查)

## 结论先行

| 用途 | 放这里 |
|---|---|
| 跑批树（attempt / cwd / 产物） | `/workspace/claude-session/runs` |
| 归档（只加不删，整树 mv 的目标） | `/workspace/claude-session/archive` |
| 证据 | `/workspace/claude-session/evidence` |
| **agent 临时脚本** | `/workspace/claude-session/tmp/<你的臂用户>/` |
| 日志 | `/workspace/claude-session/logs` |
| GPU 锁（**唯一例外**） | `/tmp/opbench-gpu*.lock`，见下 |

**不要再用 `/tmp` 放跑批数据。** 例外只有 GPU 锁文件（0 字节，跨会话共享）。

## 为什么

| 位置 | 挂载 | 可用 | 使用率 |
|---|---|---|---|
| `/`（含 `/tmp`） | overlay 3.5T | **101G** | ⚠️ **98%** |
| `/workspace` | 独立盘 7.0T | 942G → 950G | 86% |

`/tmp` 在 **overlay 根盘**上，和系统、`/usr`、docker 层共用 101G。
7 轮真臂的跑批树（596M）+ 12G 归档堆在 `/tmp`，把根盘顶到 98%：

```
overlay  3.5T  3.4T  101G  98% /          ← 事故现场
```

根盘满的后果不是"慢"，是**静默失败**：agent 的 `Write` 返回 ENOSPC，
它写不出一行代码、也写不出报告，最后交回来一份"我没能完成"的散文。
5 个子 agent 同时这样失败，而日志里只有一行 `No space left on device`。

## 怎么用（不要写死路径）

代码里统一走 `harness/paths.py`，**不要自己拼 `/tmp/opbench-*`**：

```python
from harness.paths import RUNS_ROOT, ARCHIVE_ROOT, TMP_ROOT, LOGS_ROOT

cwd = os.path.join(RUNS_ROOT, f"arm-{arm}", task, "attempt-1")
```

根由环境变量决定，优先级：

1. `OPBENCH_ROOT` —— 显式指定（换位置不用改代码）
2. `/workspace/claude-session` —— 默认
3. `/tmp` —— **兼容回退**，会打一条 `RuntimeWarning`

单个子目录仍可覆盖，兼容既有调用：

| 变量 | 覆盖 |
|---|---|
| `OPBENCH_ISOLATED_ROOT` | 跑批树 |
| `OPB_ARCHIVE_DIR` | 归档区 |
| `OPBENCH_LOCK_DIR` | GPU 锁目录 |

**回退是保险，不是常态。** 看到这条 warning 就说明新盘没挂对：

```
RuntimeWarning: /workspace/claude-session 不可写，跑批回退到 /tmp
（根盘只剩 ~101G，随时可能写满）。修法：mkdir -p ... && chown opb_c:opb_c ...
```

## 权限：两层，别混

臂用户是**不同 uid**（`opb_a`=1000 / `opb_b` / `opb_c`=1001 / `opb_d`=1002），
所以权限要分两层：

* **共享根 `0755`**：`<ROOT>` 与 `runs/ archive/ evidence/ tmp/ logs/`
  都给 `others` 的 `x`，否则别的臂走不进自己的 `arm-X`。
  历史坑（2026-11-27 实测）：根目录被 umask 027 建成 750，
  `opb_c` 连自己的 cwd 都 `cd` 不进去，claude 的 cwd 退化成 `/home/opb_c`。
* **隔离边界在 `arm-X`，`0700`**：`_claim_for_arm()` 把整棵树
  `chown` 给该臂并设 700，别的臂进不来。**共享根 755 不削弱隔离。**
* **`tmp/<臂用户>/` 各自 `0700`**：临时区也不许跨臂可读——
  否则"上一轮实现留在 /tmp"这个漏勺会原样搬到新盘。

`harness.paths.ensure_dirs()` 每次跑批前调一次，幂等地把 umask
造成的 750 纠正回 755。

## GPU 锁为什么留在 `/tmp`

锁文件 0 字节，**不占盘**；而且它**跨会话共享**——别的会话（`claude-work`）
也在 `/tmp/opbench-gpu.lock` 上做串行化。

只把本仓的锁挪走，结果是：两边各持一把锁，**同一张卡上叠两个 bench**，
测出来的数不可比。这比省几十字节严重得多。

要迁就**整机一起迁**：所有会话的 `OPBENCH_LOCK_DIR` 指到同一处。

## 迁移时踩过的坑（留给下一个人）

1. **别的 agent 正在跑真臂时不能动跑批树。**
   本轮就有 `budget1800b` 在跑 `/tmp/opbench-run`。先等它退干净：

   ```bash
   while ps -ef | grep -q "[l]aunch.py"; do sleep 60; done
   while ps -u opb_c -o cmd --no-headers 2>/dev/null | grep -q "[/]claude -p"; do sleep 60; done
   ```

   只看 `launch.py` 不够：它可能已经退出，但 `claude -p` 子进程还在写文件。

2. **归档在迁移期间会长。** 第一遍 rsync 时是 115 条目，
   20 分钟后变成 121（另一轮跑完又归档了）。**迁移完成前要再扫一遍**，
   并核对条目数与文件数。

3. **删源之前必须校验目标完整**：顶层条目数 + 递归文件数都要对齐。
   `du -sb` 在两块盘上不可比（inode/目录块大小不同），别拿它当判据。

## 自查

```bash
# 1. 根对不对
python3 -c "import harness.paths as p; print(p.ROOT, p.RUNS_ROOT); print(p.fallback_reason())"

# 2. 还有没有硬编码
grep -rn "/tmp/opbench" --include=*.py . | grep -v ".artifacts/" | grep -v "原 /tmp"
#   期望：只剩历史注释与 /tmp/opbench-gpu.lock

# 3. 盘
df -h / /workspace
```
