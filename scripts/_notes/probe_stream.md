# probe_stream - module notes (verbatim from scripts/probe_stream.py module docstring)

probe_stream — 本机流式带宽实测（只读 / copy / 纯写三种口径分开命名）。

**输出的是「实测流式峰值」，不是型号标称值。** 本机实测只读 ≈1.7 TB/s，型号名 BW1100 标称 1.1 TB/s，
差 20 个百分点以上；拿标称当分母会把「还有 1.8×」判成「到顶」。每次输出都重复这句，防止数字被摘走。
口径（分别命名，不能混）：read_peak = reduce/sum（分母 1× 字节）；copy_peak = copy 读+写（分母 2×，
另给单边 side_value）；write_peak = fill（分母 1×）。小 buffer 跑不进 HBM 稳态，数字偏低是常态，
所以逐尺寸单独报，默认 16/64/256/1024 MiB。

用法：
    python3 -I scripts/probe_stream.py --json | --check | --selftest
    --check 与 constants.yaml 对账（偏差 >2% 报警）；--selftest 无 GPU 也能跑。
依赖标准库 + 可选 torch；没有 torch/GPU 时明确说「无法探测」，不崩、不静默给默认值。
退出码：0 正常；1 对账偏差 >2%；2 一个尺寸都没测成。
