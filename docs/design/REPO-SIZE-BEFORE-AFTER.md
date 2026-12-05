# 仓库体积 · 清理前后对比（P0-C 轨）

> 任务：`task-30`（P0-C 仓库卫生/体积清理）
> 环境：node3 `10.20.100.15` / 容器 `qwen38-yuebin-dflash2`，仓库 `/workspace/tookit-skills`
> 基线：清理前 HEAD `641e811`（2026-12-06 00:49 +08:00）
> 纪律：不改 engine/hooks/tools 代码；不动卡内 `runs/`（attempt-61 正在跑）；提交只 add 显式路径

## 1. 总账（`du -sh`）

| 指标 | 清理前 | 清理后 | Δ |
|---|---:|---:|---:|
| 工作区总计 | 152M | 141M | **−11M（−7.2%）** |
| 其中 `.git` | 69M | 69M | 0（历史压缩留 P1，见 §6） |
| 其中非 `.git` 内容 | 84M | 72M | **−12M** |
| 文件数（不含 `.git`） | 4926 | 4072 | **−854** |
| git 跟踪文件数 | 2296 | 2298 | +2（本轮新增 2 个文档；reference 是移动，不增不减） |

> 清理后数字为「删除动作后立即测量」（C 轨提交 `2ba397d` 时点）。并行 agent 跑 `pytest` 会立刻重新生成
> `__pycache__`（已被 `.gitignore` 覆盖、不进提交），所以工作区里出现少量新 pyc 不代表清理失效；
> 其他 P0 轨后续 commit 还会继续新增文件，因此当前 HEAD 的工作区可能略大于本快照。
> 净文件数 −854 = 删除 861 个垃圾文件 − 同期并行 agent 新增 7 个文件。

## 2. 逐项明细

| 项 | 清理前 | 动作 | 清理后 | 收益/备注 |
|---|---:|---|---:|---|
| `__pycache__` / `*.pyc`（`Plugins/` + `scripts/`） | 142 目录 / 859 文件 / **11M** | `rm -rf`（全部未跟踪） | 0 / 0 | **本次最大单项收益 11M** |
| AppleDouble `._*`（全仓） | 0 | `find -delete` 兜底 | 0 | 2026-12-04 `e00f712` 已清过 3 个；`.gitignore` 早有 `._*` |
| 卡内 `candidates.yaml.bak-persist-*` | 2 个 / 52K | `rm`（**未跟踪**，`git rm` 不适用） | 0 | 名称/时间戳历史在 `runs/loop` 与 git 中可查 |
| 卡内 `kernels/reference/`（hbird-gemm，73 文件） | 1.3M（跟踪） | **`git mv`** → `docs/reference/hbird-gemm/` | 卡内 0；共享 1.3M | 仓库字节不变；每轮真臂 skill 拷贝 −1.3M，未来每张卡不再重复 |
| `.gitignore` 规则 | 缺 `*.bak-*` | 新增（其余 3 条原已存在） | 4 条齐 | 见 §4 |

痕迹核查：`git ls-files` 确认 3 类垃圾（`.bak-*` / `._*` / `__pycache__`·`*.pyc`）**均为未跟踪**，
因此全部用 `rm`，没有一个需要 `git rm`（清理前 `git ls-files | grep -cE '\.bak-|__pycache__|\.pyc$'` = 0）。

## 3. hbird-gemm 参考去重（路径变更）

| | 路径 | 说明 |
|---|---|---|
| 旧 | `Plugins/ops/skills/op-moe-layer-l1/kernels/reference/`（目录内为 `hbird-gemm/`） | 73 文件 / 1.3M，每轮真臂随卡复制一次 |
| 新 | `docs/reference/hbird-gemm/` | 内容不变：`NOTICE.md` / `build.sh` / `build_bf16.sh` / `kernels/*.hip` / `src/*.cpp` / `third_party/tl_templates/hcu/*` |

引用同步（4 个文件）：

- 卡片 `kernels/README.md`（2 处：参考路径表 + 权限提示）
- 卡片 `kernels/QUICKSTART.md`（新增共享参考副本指向）
- `docs/reference/hbird-gemm/NOTICE.md`（位置/来源说明更新为共享副本）
- `updates/design/2026-12-06-PIPELINE-BLACKBOARD-REFACTOR.md`（Part D 迁移记录改为实际落点）

断链检查：`git grep -nE 'kernels/reference/hbird-?gemm'` → **0 匹配**（清理前 3 匹配）。
业务文件（代码 / 卡 README / QUICKSTART / NOTICE / 设计计划）里旧路径字面量已全部清零；
本记录与交接文档按历史记录提及旧目录时写成 `kernels/reference/`（hbird-gemm），不再产生可匹配的字面量。
`git grep -n "reference/hbird-gemm"` 剩余匹配全部是**新路径** `docs/reference/hbird-gemm`。

为什么移走而不复制：真臂只拷贝卡目录（`SKILL_ROOT`），卡内 1.3M 会每轮、每卡重复；
共享目录一份，真臂里用绝对路径 `/workspace/tookit-skills/docs/reference/hbird-gemm/` 读取
（`docs/` 与文件权限 755/644，`opb_c` 可读；原 `/workspace/hbird-gemm` 的 750 权限坑已由 `chmod o+rX` 修）。
第三方参考不参与编译（`perf_evidence.py` 的扫描刻意非递归），移动不影响测量物身份。

## 4. `.gitignore` 变更

新增 1 条规则（`._*`、`__pycache__/`、`*.pyc` 原本已有）：

```gitignore
*.bak-*     # persist/写回类工具的全部时间戳备份（原来只忽略 *.bak-persist-*）
```

验证（`git check-ignore -v --no-index`）：

| 模式 | 命中示例 |
|---|---|
| `*.bak-*`（新） | `Plugins/ops/skills/op-moe-layer-l1/candidates.yaml.bak-persist-2026-12-05T01_07_27` |
| `._*` | `docs/._foo` |
| `__pycache__/` | `Plugins/ops/engine/__pycache__/x.pyc` |

误伤检查：`git ls-files` 中匹配这些模式的**跟踪文件 = 0**，不会把已入库文件变成「被忽略的修改」。

## 5. 未纳入 git 的大目录（本轮不动，附原因与后续）

| 目录 | 体积 | 跟踪 | 为什么不删/不移 | 后续 |
|---|---:|---|---|---|
| `Plugins/ops/skills/op-moe-layer-l1/runs/` | **25M** | 否（`**/runs/`） | 运行态证据 + **attempt-61 正在跑**，P0 规定不许动 | P1 移到 `state/`，harness 不再拷 |
| 其它卡 `runs/`（约 15 张卡） | 2M | 否 | 同上（证据） | P1 |
| `.artifacts/` | 2.2M | 否 | 引擎/检查产物，可能有在跑的分析引用 | P1 定清理策略 |
| `.pytest_cache/` | 252K | 否 | pytest 缓存（可随时删，删了会重建） | 可随手删 |
| 根 `runs/` | 292K | 否 | 根级运行态 | P1 |
| 卡内 `kernels/gen/`、`*.so`、`baselines/base.json`、`baseline_history.jsonl` | ≈0.5M | 否 | 构建/测量运行时产物，引擎接管 | 引擎自管 |
| **合计（未跟踪运行态）** | **≈30M** | — | — | P1 目标是把它移出工作区 |

> 本轮 C 轨只做「可逆的去重 + 垃圾清理」；`runs/` 移出卡（−25M）属 P1，因为要同步改
> harness 拷贝逻辑与引擎运行态路径，不能在 attempt-61 飞行中做。

## 6. `.git` 历史（本轮不做）

- `.git` 69M 构成：loose objects `56.14 MiB`（6477 个）+ pack `9.94 MiB`（6036 objects）+ refs/logs
- 设计 §11 目标：`git gc` / 可选 `filter-repo` 压到 ≤25M
- 本轮不做的原因：① C 轨范围是工作区卫生；② 其他 agent 正在并行 commit/push，`gc` 会与写操作竞争；
  ③ 需要独立窗口验证（大文件历史删除不可逆，须先备份）
- 建议（P1 / lead）：先 `git gc --aggressive --prune=now`；确认无历史依赖后再评估 `git filter-repo`

## 7. 复现命令

```bash
cd /workspace/tookit-skills
# 总账
du -sh . ; du -sh .git ; du -sh --exclude=.git .
find . -path ./.git -prune -o -type f -print | wc -l
git ls-files | wc -l
# 垃圾项
find Plugins scripts -name __pycache__ -type d | wc -l
find Plugins scripts -name '*.pyc' -type f | wc -l
find . -path ./.git -prune -o -name '._*' -print | wc -l
# 断链
git grep -nE 'kernels/reference/hbird-?gemm' || echo "no broken link"
```

## 8. 回滚

- reference 移动：`git revert <C 轨 commit>`（纯 rename，可逆，内容不变）
- pycache / AppleDouble / `.bak-*`：运行时可再生，无需回滚
- `.gitignore`：删掉 `*.bak-*` 一行即可恢复
