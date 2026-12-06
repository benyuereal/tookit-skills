# efficiency - module notes (verbatim from scripts/efficiency.py module docstring)

efficiency — MFU / MBU 利用率计算器（分母带来源，放置条件必填）。

    MFU = achieved_flops / peak_flops     # Model FLOPs Utilization
    MBU = achieved_bw    / peak_bw        # Model Bandwidth Utilization

这个文件存在的唯一理由是「分母」和「测量条件」在别处被漏掉过很多次。
所以它不是单纯的除法：三条硬规则写死在代码里，违反就返回 {"error": ...}，
不猜、不取默认值、不把 >1 的结果截成 1.0。

硬规则
------
1. 分母必须带来源三件套 `{id, value, date}`，且 caliber 必须是 achievable：
     nominal（1100 标称带宽 / 560 标称算力）是规格上限，不可复跑，不当分母；
     impl_measured（49.8 TF 那条 aiter opus）只代表一条实现，不当分母。
   缺 id / 缺值 / 缺日期 / 日期格式不合法 → 拒绝计算。

2. 放置条件缺失时拒绝计算（efficiency_from_record）。
   算 MFU/MBU 必须知道这次测量跑在什么条件下：
   grid / ctas_per_cu / vgpr / lds_per_cta。缺任何一个、或为 null（未知）、
   或 vgpr==0（错误值，不是缺省）→ 拒绝。不猜一个默认值。

3. 精度必须匹配：bf16 上限 279 TF、fp8 上限 579.7 TF 是两个数。
   用 bf16 的分母算 fp8 的达成率会得 178% —— 本模块对 MFU/MBU > 1.0
   一律报「分母错」，不当成正常值。

用法
----
    python3 -I scripts/efficiency.py --flops 260.5 --precision bf16
    python3 -I scripts/efficiency.py --bw 1108 --pattern rw_1to1
    python3 -I scripts/efficiency.py --record <file.json> --index 0
    python3 -I scripts/efficiency.py --selftest

退出码：0 = 算出结果；1 = 拒绝计算（结果里有 error）；2 = 用法/文件错误。
