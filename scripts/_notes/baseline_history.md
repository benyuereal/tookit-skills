# baseline_history - module notes (verbatim from scripts/baseline_history.py module docstring)

基线晋升历史 —— **面对新题时先查这里：同族/同形状上谁赢过。**

为什么要有它
------------
`baseline_history.yaml` 是**单卡**的审计轨迹；但新题往往不是同一张卡
（例如新的 fp8 算子），这时最值钱的信息是「同类算子里，哪个实现赢过、
赢多少、当时的证据是什么」。那需要一个**跨卡**的只读索引。

来源：`data/ops/baseline_history.jsonl`（`loop.py promote` 每次晋升追加一行）。
本脚本只读，不改历史。

用法
----
    python3 -I scripts/baseline_history.py                 # 全部（倒序）
    python3 -I scripts/baseline_history.py --family gemm   # 按族
    python3 -I scripts/baseline_history.py --card op-gemm-fp8
    python3 -I scripts/baseline_history.py --json
