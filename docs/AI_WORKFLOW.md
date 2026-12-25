# Cursor 与 ChatGPT 协作

## 默认流程

1. 用户直接在 Cursor Desktop（station / Remote SSH）提出目标。
2. Cursor 按用户授权自主分析、开发、调试与必要验证，直至取得阶段成果或遇到需要外部决策的问题。无需 ChatGPT 逐步下发任务。
3. 需要汇报时执行 /chatgpt-report，或直接生成中文结果摘要，用户交给 ChatGPT。
4. ChatGPT 负责科研分析、关键技术判断、跨仓库证据整合和按需代码审查；用户决定下一步。Cursor 可直接接续，不需要新 Issue。

本仓库负责训练、算法与评估；Lite3 部署仓库为 [Oballon/DreamerV3_deploy](https://github.com/Oballon/DreamerV3_deploy)。 station 为统一交互终端。正常调试与报告不依赖 GitHub 网络；代码发布沿用原生 Git，默认在 `main` 开发、提交；仅大规模、并行或需隔离调试时创建旁支。公开发布和合并由用户确认。GitHub 凭据留在 station。

## 分支管理

`main` 是唯一长期主分支。临时分支完成后，在确认其独有成果已纳入 main 或安全保留后清理；包含未合并科研成果的本地分支不视为冗余，不自动删除。正常提交无需 PR，不改变已有未提交工作，不强制推送。

## 汇报

重点包含结论、实际改动及版本、验证结果、关键证据和剩余问题。保留重要实验与故障证据，不重复无关记录。切换对话时根据当前工程、已有报告和用户目标恢复，无需固定 TASK 指令。

## 可选 GitHub 协作

Issue 可以用来记录重要问题、跨仓库关联或长期追踪，但不是任务分发的必经环节。/chatgpt-task 只用于按需读取已有 Issue。若用户希望继续使用已配置的自动回传，可在 Cursor 中按指定 Issue 更新 `logs/agent-issue-N.md`，再在 station 执行 `chatgpt-report a100`，审核后输入 `PUBLISH N`。现有工具仍要求目标仓库只有一个由所有者创建且标题以 `[Desktop Task]` 开头的开放 Issue；不满足时使用直接汇报，正常调试不受影响。

## 边界

遵守 [AGENTS.md](../AGENTS.md)，保留已建立的安全保护、共享资源权限和必要验证。只做与当前问题相关的测试，不反复进行同版本全量预检。原始实验数据、私有日志和凭据留在本地；外部发布须审核。
