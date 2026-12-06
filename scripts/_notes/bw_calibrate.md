# bw_calibrate - module notes (verbatim from scripts/bw_calibrate.py module docstring)

bw_calibrate —— 标定「访存模式 → 可达带宽」的阶梯，产出 bw-ladder.yaml。

为什么需要它
------------
`1724 GB/s` 被当分母用了很久，而它**只有断言、没有测量记录**。
2026-11-23 一天之内，分母类错误犯了五次（1100 标称 / 185 反推 / 540 无来源 /
310 单轮采样 / 1724 无标定），每次都导致结论方向反转。

根因不是算错，是**跳层**：直接断言一个「本卡地板」的数，却没经过
「硬件标称 → 通用可达 → 算子类上限 → 本卡地板」这四层。

所以这个脚本只做一件事：**把前三层标出来，让第四层可以推**。

四层阶梯
--------
  ① 硬件标称     1100 GB/s   BW1100 产品名。**只作参考，永不当分母。**
        ↓ 实测
  ② 通用可达     ~1498 GB/s  elementwise y=x+r（本脚本测）
        ↓ 按访存模式打折（实测标定，不许猜）
  ③ 算子类上限   ~1123 GB/s  行内归约 = ② × 0.75（本脚本测）
        ↓ × 语义流量 (inputs + outputs)
  ④ 本卡地板     T = 流量 / ③   ← 由 scripts/floor.py 算

四类访存模式
------------
  streaming       y=x / y=x*2 / y=x+r          已标（本机最高 1498）
  row_reduction   每行一次归约（rmsnorm/layernorm/softmax）  已标
  cross_row       跨行归约（softmax over vocab / topk）      未标定
  scatter_gather  gather / permute / paged write             未标定

**样本数 <3 的标 confidence: low。** 现在 row_reduction 只有 1 个样本
（就是我们自己那个 triton kernel），不能当定律——所以它写成 low。

用法
----
    python3 -I scripts/bw_calibrate.py                  # 标定并写 bw-ladder.yaml
    python3 -I scripts/bw_calibrate.py --dry-run        # 只打印，不写文件
    python3 -I scripts/bw_calibrate.py --check          # 只校验与仓库内 yaml 是否一致
