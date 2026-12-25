# A100 训练工程协作流程

本仓库负责 DreamerV3 算法、训练、实验与评估；部署使用 [Oballon/DreamerV3_deploy](https://github.com/Oballon/DreamerV3_deploy)。共用 [总体工作流](https://github.com/Oballon/DreamerV3_deploy/blob/main/docs/AI_WORKFLOW.md) 和 station 回传工具，不另建 CLI Agent。

1. ChatGPT 在本仓库建立唯一开放的 `[Desktop Task]`；与部署仓库的任务并行且相互独立。
2. Cursor Desktop 在用户已打开的 A100 工程中执行 `/chatgpt-task`，读取任务、评论、已有报告及 Git 状态；在同一任务内可多轮人工交互、新对话接续。
3. 按授权分析、开发和测试；训练及 GPU 占用须用户确认。执行 `/chatgpt-report` 生成或合并更新 `logs/agent-issue-N.md`（N 为本仓库的 Issue 编号）。使用版本校验及文件锁保护报告，不直接覆盖。
4. station 执行 `chatgpt-report a100`，使用本地配置的 SSH 别名及工程路径自动获取报告，审核全文后输入 `PUBLISH N` 发布到本仓库。无须手工复制，无无人审核发布。
5. ChatGPT 读取本仓库 Issue 及相关 PR，审查并关联所需部署证据。报告发布不等于验收；用户确认后 ChatGPT 关闭任务。

GitHub 凭据留在 station；A100 通过公开 API 读取任务，网络受限时使用经用户确认的任务快照。设备地址、目录及登录信息不写入仓库。完整实验数据留在本地，不随报告提交。
