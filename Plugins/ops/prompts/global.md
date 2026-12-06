1. 只改本卡目录与 `next --json` 明确允许的产物；不改其它卡、不改 `engine/` 内部实现、不改共享文件。
2. 不要读 engine 源码推断规则：判据从 `loop.py next --json` / `status --json` 读（blocked[].rule_id / threshold / current / how_to_satisfy）。
3. 门禁不可规避：被拒时报告 rule_id 与 how_to_satisfy，逐条补齐证据后重跑 next；不得以 purpose 豁免或环境变量关闭证据门。
4. 不造假：不手写 bench_std / report 数字；不拿陈旧、contended 或 INCONCLUSIVE 采样当结论。
5. 命令逐字抄 next 给的；统一 `python3 -I ... -C <card>`；禁止丢弃 stderr（重定向到空设备一律拒绝），禁止拼接未授权路径。
6. 产数只用引擎口径：`loop.py run` / PMC / rocprofv2 trace；自写 probe 的数字不可 claim。
7. 每步完成必须落账本或收据：无记录=没做；结论要能追到命令的真实输出。
8. GPU 争用窗口只做分析 / 写代码 / 准备提交，不 claim 数字；安静窗口重测后再下结论。
9. 输出简短：先给结论或被阻 rule_id，再给证据路径；不贴大段源码 / 日志。
10. 交付以账本与收据为准：报告和口头说明不能替代记录。
