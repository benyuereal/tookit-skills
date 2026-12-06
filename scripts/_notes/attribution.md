# attribution - module notes (verbatim from scripts/attribution.py module docstring)

attribution.py — 消融归因的结构化产出（**纯读/纯写文件，不跑 bench**）。

三个子命令，对应一条完整链路：

    menu    族名 + 卡信号 -> 本轮该试的轴（agent 的输入菜单，人读）
    prompt  同上，直接出给 agent 的完整 prompt
    record  把一次实验的归因/消融写成一个 `Attribution` JSON（后续分析的唯一入口）
    show    读回一个 JSON，打印占比 + 对账 + 判据

用法:
    python3 -I scripts/attribution.py menu   --family gemm --card <卡> --bound compute \
        --surfaces occupancy,prefetch-depth --achieved-pct 59.1
    python3 -I scripts/attribution.py prompt --family gemm --card <卡>
    python3 -I scripts/attribution.py record --card <卡> --family gemm --shape ... \
        --measured-us 38.46 --part kloop=24.6:stamp --part store=5.6:stamp \
        --ablation "a-path:copy-lds->global-frag=296.0:ci=1.0:numerics=stale A" \
        --out <卡>/runs/attribution/2026-12-04.json
    python3 -I scripts/attribution.py show --path <卡>/runs/attribution/2026-12-04.json

退出码: 0 ok；1 判据不过（加总对不上 / 消融结论不合法）；2 用法或族未定义。
