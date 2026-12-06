# hygon-upstream-sync - module notes (verbatim from scripts/hygon-upstream-sync.py module docstring)

HYGON-AI GitHub 开源上游同步工具（dcu skills 用）。

用途：刷新本地 dcu skills 引用的 HYGON-AI 开源仓库快照（仓库清单 / 版本锚点 /
inference-cookbook 模型验证矩阵），并与上次快照做 diff。供以下 skill 的
"上游新鲜度" 更新机制共用：
  - inference/dcu-model-deploy-catalog（cookbook 模型矩阵）
  - training/dcu-train-cookbook（训练域配方与框架版本）
  - inference/dcu-vllm-source、dcu-sglang-source、dcu-mooncake-source
  - operators/dcu-aiter-source、inference/dcu-training-frameworks-source
  - env/dcu-opensource-platform（K8s/监控组件版本）

用法：
  python3 hygon-upstream-sync.py --check   # 快检：仓库列表 + 关键仓库 tag（约 2-10 个 API 请求）
  python3 hygon-upstream-sync.py --full    # 全量：另抓 README（raw 通道，不占 API 配额）+ 解析 cookbook 矩阵

数据落盘：
  - 快照（小、入 git）：references/hygon-upstream/upstream-snapshot.json
  - README 原文缓存（大、不入 git）：<agent-home>/cache/hygon-upstream/<repo>.md

注意：
  - GitHub API 未认证配额 60 次/小时/IP；raw.githubusercontent.com 不占配额。
  - 本机 curl 直连可能被审批门拦截，脚本一律走 python urllib。
  - 快照只存元数据与锚点，不搬运 README 正文（避免 git 仓库膨胀与许可证问题）。
