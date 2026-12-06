# scaffold_p0_variant - module notes (verbatim from scripts/scaffold_p0_variant.py module docstring)

scaffold_p0_variant —— 给 P0（换库）候选生成**可直接填的实现脚手架**。

## 为什么需要它

P0 候选（换库/换后端）按设计**没有 `variant`**：换库不是改 kernel，
是换实现栈。但 `nextstep` 的 implement 分支原来只会说
「实现这个变体并登记进 VARIANTS」——agent 拿到这句话，很容易
**把换库做成又一个 Triton tile 调参**（那是 P2），把最便宜的一层浪费掉。

本脚本把「换库怎么写」变成**可执行的第一步**：
  · 在 `baselines/impl_p0_<lib>.py` 生成骨架（带库名/覆盖判据/预期/三步 TODO）
  · 打印出**两处精确的注册改动**（VARIANTS + get_runner 分支）
  · 不自动改 `_common.py`（改坏一张卡比省一步更贵）

## 用法

    python3 -I scripts/scaffold_p0_variant.py --card <卡> --candidate <候选 id>
    python3 -I scripts/scaffold_p0_variant.py --card <卡> --list     # 列出所有 P0 候选

退出码：0 = 生成/已存在；1 = 参数或数据问题；2 = 用法错误。
