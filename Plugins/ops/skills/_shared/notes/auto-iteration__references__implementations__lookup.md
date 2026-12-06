# auto-iteration/references/implementations/lookup.py 的知识段（从 .py 的 docstring 迁出，COMP-SKILLS）

### Plugins/ops/skills/auto-iteration/references/implementations/lookup.py:3

参照实现 registry 的**运行时查询**（不是校验器）。

`validate.py` 管「登记是否合规」；本模块管「**运行时要用某个条目的东西**」。
分开的理由：校验在 CI 跑，查询在 agent 干活时跑；两者失败语义不同。

## 现在的唯一职责：`pipeline_doc`

`registry.yaml` 的条目可以带 `pipeline_doc: docs/XXX.md`（整篇深读文档）。
调用方要"查过这份文档"时**必须走这个函数**：

    r = pipeline_doc("hbird-gemm-grouped")
    if r["status"] != "ok":
        raise SystemExit(r["reason"])     # 不许假装查过

返回：
    {"status": "ok",                  "entry": …, "path": …, "bytes": …}
    {"status": "pipeline_doc_unavailable", "entry": …, "declared": …, "reason": …}
    {"status": "entry_not_found",     "entry": …, "reason": …}

