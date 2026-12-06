# op-roofline/templates.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/op-roofline/templates.py:3

访问模式模板：从符号形状算 FLOPs 与 Bytes。

为什么要有这个文件
------------------
`derive.py` 现在只支持 `sparse-mla` 与 `mqa-logits` **两个特例**——
每个都是一个独立模型文件、一套专用参数。要覆盖 53 张卡，得写 53 个。

而实际上大部分算子的 FLOPs/Bytes 只取决于**访问模式**。10 个模板就够：

    elementwise-unary   rope / quant / gelu            ~N        2·N·d
    elementwise-binary  silu×mul / add / combine       ~N        3·N·d
    reduce-lastdim      rmsnorm / layernorm / qk-norm  ~3N       (2~3)·N·d
    matmul              gemm-* / qkv / o_proj          2MNK      (MK+KN+MN)·d
    batched-matmul      bmm / grouped-gemm             B·2MNK    …
    attention-prefill   flash-attn / mha               4S²hd     KV 全读
    attention-decode    paged / mla-*                  4Shd      KV 全读
    gather-scatter      moe-permute / embedding        ~0        moved·d
    topk-reduce         topk-gating / sampling / mqa   ~N        N·d + k·d
    matvec              lm-head                        2NK       (N+1)·K·d

**纪律**：模板只回答「这个形态下搬多少字节、算多少次」。
它不回答「该用什么语言」、也不回答「能优化多少」——那是 plan.py 的事。

special-case 必须声明理由：模板表达不了的，用 `model_override` + `why_not_generic`。
`validate.py` 会查（缺 why_not_generic 直接 error）。

用法
----
    from templates import evaluate, by_name
    evaluate("reduce-lastdim", {"M": 8192, "H": 4096, "dtype_bytes": 2})
    # → {"flops": 0, "bytes": 268435456, "ai": 0.0, "note": "..."}

    python3 -I templates.py --selftest
    python3 -I templates.py --list

