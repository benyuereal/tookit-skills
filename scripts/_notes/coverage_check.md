# coverage_check - module notes (verbatim from scripts/coverage_check.py module docstring)

覆盖率守门 —— 读 `coverage json`，按阈值表检查关键模块，红则 rc≠0（T2，2026-12-06）。

## 为什么要有这个门

测试分层（默认 unit / 完整套件）与测试去重，动机都是**降低跑测试的墙钟时间**；
代价必须盯住：关键模块的覆盖不能因为「把重测试移出默认道」或「合并重复用例」
而悄悄流失。这个脚本把「流失」变成可判定的数字：

- **完整套件**（`--full`，不加 marker 过滤）对关键模块的行覆盖，
  与 main 基线相比**每模块下降 > 2pt 即红**；
- 默认 unit 套件的覆盖单独记录（可低于完整套件，只做观测，不参与验收）；
- 模块从 coverage json 里消失（没被 import / 路径改了 / 测试删没了）也**算红**
  ——「测不到」不等于「没回归」。

阈值表（`KEY_MODULES`）就是**完整套件在 main 上的实测基线 - 2.0pt**，
生成方式见 `--emit-thresholds`；2pt 的余量用来吸收测试顺序/flaky 造成的正常抖动。

## 口径（重要）

1. 测的是 **in-process 行覆盖**（`coverage run -m pytest`），
   子进程里的代码（E2E 调 `loop.py` 子进程、maker 编译等）**不计入**；
   因此覆盖数字是「进程内可测部分」的下界，不是全链路覆盖。
2. 只统计 `Plugins/ops/engine`、`Plugins/ops/pipeline`、`Plugins/ops/hooks/ops_gate.py`
   这些关键路径（跑 coverage 时用 `--source=` 限定，减少开销）。
3. **默认套件不作为验收**：T2 只要求完整套件不降；默认 unit 覆盖单独记录
   （见 `docs/operations/COVERAGE.md` 的数字表）。

## 用法

    # 1) 容器内跑完整套件 + coverage（在仓库根）
    python3 -m coverage run --source=Plugins/ops/engine,Plugins/ops/pipeline,Plugins/ops/hooks \
        -m pytest -q Plugins/ops/tests Plugins/ops/hooks tests --ignore=tests/e2e -p no:cacheprovider
    python3 -m coverage json -o /tmp/cov-full.json --pretty-print

    # 2) 守门：只看阈值表（绝对下限，= 基线 - 2pt）
    python3 -I scripts/coverage_check.py --coverage-json /tmp/cov-full.json

    # 3) 守门：与基线 json 对比（分层/去重后验收；双保险）
    python3 -I scripts/coverage_check.py --coverage-json /tmp/cov-after.json \
        --baseline /tmp/cov-full-main.json --max-drop 2

    # 4) main 基线变化后重新生成阈值表（把输出贴回 KEY_MODULES）
    python3 -I scripts/coverage_check.py --emit-thresholds /tmp/cov-full-main.json

    # 5) 机器可读 + markdown（贴文档/CI 用）
    python3 -I scripts/coverage_check.py --coverage-json /tmp/cov.json \
        --json /tmp/coverage-gate.json --markdown /tmp/coverage-gate.md

退出码：0=全绿；1=有红（低于阈值/下降超限/模块缺失）；2=输入错误（json 缺失/损坏等）。

## 谁消费它

- 人工/CI 在**合并测试分层（T0）与去重（T1）分支前**跑一次完整套件覆盖，再跑本脚本；
- 不接进默认 unit 套件（unit 套件本身跑不了完整覆盖），只在完整套件流程里用。
