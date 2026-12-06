# tool_probe - module notes (verbatim from scripts/tool_probe.py module docstring)

tool_probe —— 逐个真跑一遍，把工具可用性变成机器判据。

为什么不能靠印象
----------------
本仓已经五次在"工具有什么"上出错：
  - `surfaces.yaml` 写着 occupant 用 `SQ_WAVES` —— 本机 CSV 根本没这列
  - `op-profiling/SKILL.md` 的 hipprof 示例带 `--` —— 本版直接报 Invalid arg
  - `SQ_LDS_BANK_CONFLICT` 被当成冲突证据 —— 实测故意构造冲突后仍是 0
  - 文档写 `scripts/ab.py` —— 实际在 7 个 skill 的 bench/ 下，且 7 份全不同
  - R0–R4 对照表里把 `ncu` 映射成 PMC，但没验证过哪些计数器真能采

每一条都是「文档说有 / 实际没有」，而**没有任何测试会报错**。

本工具做的事
------------
对每个候选工具，跑一条**最小但真实**的探测命令，记录：
  available   命令成功且有预期输出
  degraded    命令能跑，但能力比预期弱（如只能读字节不能读助记符）
  missing     命令不存在或直接失败
  unverified  需要交互/权限/长跑，本次没验

**`unverified` 不是失败，但也不许当成可用。** 判据里只能写 available 的。

用法
----
    python3 -I scripts/tool_probe.py                # 人读
    python3 -I scripts/tool_probe.py --json
    python3 -I scripts/tool_probe.py --write        # 写 references/tool-status.md
    python3 -I scripts/tool_probe.py --selftest     # 不需要任何外部工具
