# probe_pattern - module notes (verbatim from scripts/probe_pattern.py module docstring)

probe_pattern — 访存 run-length 扫描：拿到「这个访问模式自己的带宽上限」。

同一个 kernel 在「每行连续 256 B、行间跨 32 KB」下只能达到流式峰值的 ~60%，**那是该访问模式的
物理上限，不是实现问题**；没这个数就会一直以为「还有 40% 可优化」。纪律：任何「行内连续 X 字节」
的 kernel（tensor tile 列读取、strided gather、转置读）先跑本探针拿 pattern ceiling，再用它当
分母算达成率——用线性峰值当分母，分母就错了。

测法：固定行跨度 --stride，只改每行连续读多少字节（--runs）；每种 run 读相同总字节数
（--total-mib），GB/s 才可比；`linear` 是参照组（同 buffer 完全线性访问，同一内核测）。
输出 `run_bytes | achieved_gbs | pct_of_linear`；`--json` 机器可读。
为什么自带内核：要在「CTA 持一组行、外层按 run 推进」的顺序下测 DRAM 行激活效率；torch 单次
strided reduce 控制不了 CTA 迭代顺序，L2 会把同一行不同 run 的 16 B 读取合并，测出来就不再是
该模式的上限。故内核用 hipcc 编到缓存目录（约 2 s，复用）后 ctypes 驱动。
注意 `pct_of_linear` 的分母是 k_linear（真流式）；pattern 内核即使 run==stride 也带 tile 顺序开销，
所以 ceiling 偏保守——宁可低估上限，也不要拿一个虚高的分母说「还有空间」。

用法：python3 -I scripts/probe_pattern.py [--runs 128 256 linear] [--stride 8192]
      [--total-mib 512] [--json | --selftest]；依赖标准库 + torch + hipcc。
缺任一时**明确说无法探测**，不静默给数。退出码：0 正常；2 环境不具备或探测失败。
