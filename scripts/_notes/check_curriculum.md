# check_curriculum - module notes (verbatim from scripts/check_curriculum.py module docstring)

check_curriculum —— 校验 surfaces.yaml 与 curriculum.yaml 的一致性。

## 它守什么

`surfaces.yaml` 是平铺的 17 条攻击面，`curriculum.yaml` 把它们分成 M0..M3
四层（先定架构、后调参数）。两者的关系是**一一对应**：
每条 surface 有且只有一个层。

这个一致性**不会自动保持**：加一条新 surface 忘了分层、或者把一条
surface 挪层时改了一处漏了另一处，都不会让任何测试变红 ——
只会在 agent 真正按课程跑的时候发现「这条没层，不知道什么时候做」。

## 四条判据（每条都有反向测试）

1. surfaces.yaml 的每条 surface 在 curriculum 里**有且只有一个**层
2. curriculum 里的每条 surface 在 surfaces.yaml 里**真实存在**
3. M0 层必须声明 `gate`（验收判据）—— 没有 gate 的架构层等于没有冻结
4. 不许有空层

## 用法

    python3 -I scripts/check_curriculum.py            # 检查
    python3 -I scripts/check_curriculum.py --selftest # 自检
    python3 -I scripts/check_curriculum.py --json     # 机器可读
