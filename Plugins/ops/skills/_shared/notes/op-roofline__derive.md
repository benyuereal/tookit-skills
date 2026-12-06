# op-roofline/derive.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-roofline/derive.py:2

derive.py —— 给定形状和设计，先算出地板和绑定约束，再和实测对账。

用法：
  python3 derive.py sparse-mla --s 128 --h 64 --topk 2048 --bm 32 --thr 256 --measured-ms 0.7796
  python3 derive.py sparse-mla --s 128 --h 64 --topk 2048 --bm 64 --thr 256      # 只出预测
  python3 derive.py --list

纪律：没有 --measured 也能用——它给的是**预测**，必须写下来再去实现。
有 --measured 时输出残差；残差 > 30% 先怀疑模型，不要急着换变体。

这个脚本只读 constants.yaml 里的常数，不内置任何魔数。


### Plugins/ops/skills/op-roofline/derive.py:26

fp8 峰值分母：取 fp8_peak_layers.achievable_tf；取不到就报错，不猜。

    achievable 而非 nominal：达成率回答的是「离本机最好实现多远」，
    468 与 579.7 是两回事（见 constants.yaml 的三层口径说明）。
    

### Plugins/ops/skills/op-roofline/derive.py:44

读 `<roofline>/hardware/*.json` 里最新的一张硬件卡；读不到返回 None。

    ## 为什么（2026-12-05 的真冲突）

    同一天出现过三个「bf16 峰值」：constants 的 279（1.35 GHz 实测）、
    由 fp8 560÷2 推的 280（被标成 nominal）、业主口径「300 多」。
    根因是常数**手抄且没记时钟档**。硬件卡由 `tools/hw_card.py` 从本机读出
    （CU / sclk / 峰值档 / 推导 nominal / 实测 achievable + 冲突并列），
    roofline 生成时读它当**上下文**。

    **不猜**：没有卡就返回 None，roofline 照常生成（只是没有 hardware 段）。
    

### Plugins/ops/skills/op-roofline/derive.py:74

硬件卡 → roofline 的 `hardware` 段（纯函数，可单测）。

    v1 **只记录、不参与判据**：峰值分母仍按 constants/模型口径。
    等核对完数值再决定是否切换（避免未经确认就改判定）。
    

### Plugins/ops/skills/op-roofline/derive.py:155

CU 数：从 constants.yaml 读（本仓唯一来源），读不到返回 None。

    **不写死、不猜**：`selfdev.derive_layer()` 里 `launch_ctas < cu_count`
    是 interface_split 的判据，分母错了会把层判反（本仓已有 69→64 的前车之鉴）。
    

### Plugins/ops/skills/op-roofline/derive.py:187

机器可读输出。roofline 节点的 result.json 必须由这里生成，
    不得手写 —— 手写才出现过 pmc 算 38.9 / derive 算 77.9 并存的事（D1）。

    **逐模型键名适配**（2026-12-03 P0-B）：地板字段名各模型不同，原来写死
    sparse-mla 的一套 → matmul/reduce-lastdim 一进这里就 KeyError。
    现在按 `_FLOOR_KEYS` 逐个模型挑，挑不到就写 null（**null = 未知，不是 0**），
    绝不用 0 或构造数冒充地板。
    

### Plugins/ops/skills/op-roofline/derive.py:363

读 <卡>/roofline_inputs.json，返回 (kwargs, model_name)。

    格式：
      {"model": "grouped-gemm",
       "kwargs": {...公共参数...},
       "shapes": {"pub-2048": {...覆盖 kwargs / measured_us...}}}
    shape 对应项浅合并进 kwargs。文件不存在则返回 (None, None)。
    

### Plugins/ops/skills/op-roofline/derive.py:389

按 MODEL_SPEC['fn'] 调模型并把结果写成 <卡>/roofline.json（跨任务契约）。

    两种取参方式（二选一）：
      ① --model-args JSON          —— 显式给全部 kwargs
      ② -C <卡> [--shape ...]      —— 读 <卡>/roofline_inputs.json
    输出：stdout 打 roofline.json 同款 JSON；--out / -C 时同时落盘。
    

### Plugins/ops/skills/op-roofline/derive.py:515

读 `<卡>/shapes.yaml` 里某一档的 `params`（极简 YAML 子集，不引 pyyaml）。

    2026-12-03（P0-B）：通用 CLI 路径**只拿 -C 和 --shape，从来没把形状参数
    喂给模型**。于是 `derive.py matmul -C <卡> --shape decode-m1` 缺 m/n/k
    （必填、无默认值）→ TypeError；`sparse_mla` 则退回 argparse 的 --s 128
    等**与卡无关的默认形状**（分母算的是别的形状，比失败更坏）。

    格式就是本仓 shapes.yaml 的写法：
        <档位>:
          params:
            M: 1
            K: 4096
    读不到返回空 dict（调用方按"缺参数"走 fail-closed）。
    

### Plugins/ops/skills/op-roofline/derive.py:575

这个 CLI 属性的值是不是用户**真的在命令行写了**。

    argparse 没有「是否显式给了」的公开 API，所以按 argv 原文对一遍：
    找 `--<attr>` 或 `--<attr>=`。短横线/下划线都认（--model-args 这种）。
    

### Plugins/ops/skills/op-roofline/derive.py:601

通用 CLI 路径：只把**模型自己声明吃**的参数喂给 `analyze`。

    ## 为什么必须筛（2026-12-03，P0-B）

    原来是写死的 `model.analyze(a.s, a.h, a.topk, a.d, a.bm, a.thr, a.bi,
    a.split, replicate_h=..., lds_bytes=...)` —— 那是 **sparse-mla 的签名**。
    `matmul.analyze(m, n, k, ...)` 不接受 `replicate_h`，于是
    `derive.py matmul -C <卡>` 必然 TypeError、rc=1、无产物
    （实测 op-gemm-bf16 就是这样卡死的）。

    现在按 `MODEL_SPEC['args']` 逐个取值，优先级：
      ① CLI 显式开关（--s/--h/--m/...）
      ② `<卡>/shapes.yaml` 里该档位的 params（`-C` + `--shape` 时）
      ③ 模型签名里的默认值（有默认就**不传**，让它自己用）
    三者都没有且签名要求必填 → **明确报缺哪些参数**，不静默填构造数
    （derive.py 明写：卡里没有 roofline_inputs.json 就用 --model-args）。
    

### Plugins/ops/skills/op-roofline/derive.py:683

把 `--json` 的结果落成 `<卡>/roofline.json`（给了 -C/--out 时）。

    ## 为什么（2026-12-03 P0-B）

    `derive.py <model> -C <卡> --json` 原来**只 print 不写文件**：
    rc=0、屏幕上有一整段地板数字，但 `<卡>/roofline.json` 不存在。
    于是 `nextstep.roofline_state()` 永远判 `missing_file` →
    analyze 永远不可达（实测 op-flash-mla：「只打地板不落盘」）。

    产物格式沿用 `models/grouped_gemm.py::to_roofline_json` 的契约字段
    （有该函数就用它，**不另起第二套格式**）；否则包一层 result
    （与 `_roofline_dispatch` 的 fallback 同形），并把
    `launch_ctas / resident_ctas_per_cu / waves / cu_count` 提到顶层 ——
    `selfdev.launch_geometry()` 就是从这几个键推 layer 的，
    埋在 result 里它读不到，会判 `layer=measured` 从而"分析没做完"。
    
