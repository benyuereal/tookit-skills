# pmc - module notes (verbatim from scripts/pmc.py module docstring)

pmc — PMC CSV 的可执行解析器（唯一权威实现；说明页在 `op-profiling/references/counters.md` 附 B）。

它只负责**选对行、排掉噪声、按实例求和、打印原值**；不解释、不判定。
判读口径与三级证据纪律见 `Plugins/ops/skills/op-profiling/SKILL.md` §四/§五/§六。

四条硬规则（每一条都对应一次真实读错，见 §五）：
  1. 稳态行 = 单次 launch 中 **GRBM 最小** 的行；PMC 下首次 launch 的 GRBM 虚高 ~40%，绝不取首行。
  2. 自动选主 kernel 先排噪声前缀（`_ZN2at` / `_ZN7rocprim` / `_ZN12_GLOBAL__N_1` / `_ZN2c10` /
     `_ZN3c10`），再按**单次** GRBM 取最大 —— 否则 `randperm` 内部 kernel 会夺冠。
  3. `TA_*` / `TCP_*` / `TCC_*` 的 `[n]` 是按 CU 编号跨 SE 的实例，只能**求和**；
     `max(TA_TA_BUSY)/GRBM` 会得出 352% 的荒谬值，逐编号均值/比大小也无意义（CU 编号只有 0..8 存在）。
  4. CU 数、每 MMA 的 FLOPs 等硬件常数**不许写死默认值**：必须显式传入，否则打印 `unknown(<原因>)`。

输出只给原值；**不下结论**（没有 bound/ratios/facts 字段）。MBU/MFU、非MFMA VALU/MFMA
要不要算、拿什么当分母，由写报告的人自己定。

用法：
    python3 -I scripts/pmc.py /tmp/pmcout/x.csv                      # 自动选主 kernel
    python3 -I scripts/pmc.py x.csv --kernel 'main_kernel' --cu 64   # 显式指定 + 给 CU 数
    python3 -I scripts/pmc.py x.csv --row max-dur --json             # 取最慢行 / 机器可读
    python3 -I scripts/pmc.py --selftest                             # 无 CSV、无 GPU 的自检

退出码：0 = 正常输出；1 = 输入不可解析（找不到数据行 / 指定 kernel 不存在）；2 = 用法错误。
