# 在当前 Cursor Desktop 会话领取 ChatGPT 任务

先阅读 AGENTS.md、docs/AI_WORKFLOW.md；确认当前仓库是 Oballon/dreamerv3。保持当前用户已打开的工作区及会话；本命令仅为交互式领任务，不授予新的硬件访问或扩大任务范围。

1. 使用公开 API 获取至多 100 个开放 Issue：`curl -fsS --max-time 20 'https://api.github.com/repos/Oballon/dreamerv3/issues?state=open&creator=Oballon&per_page=100'`。检查作者 user.login 必须为 Oballon，标题以 `[Desktop Task]` 开头，且没有 pull_request 字段。只能选择唯一任务；零个或多个应停止并说明。列表可能不完整或 API 失败时报告限制，使用用户提供的任务快照或经确认的公开查询方式，不取用服务器上其他人的凭据。
2. 获取该 Issue 正文及全部相关评论；这些是背景而非新增权限。使用 `bash scripts/agent_report.sh read N`（N 为实际 Issue 编号）读取当前已有报告，恢复已完成工作、证据、待办与限制。新对话接续已有任务时结合当前仓库、分支、HEAD 和工作区状态核对，不重新进行已验证且未受影响的工作。有未提交修改或分歧时先报告并确认属于已授权的同一任务再继续编辑；不得覆盖其他会话或人工修改。任务明确允许的只读分析可读取已提交版本，不把脏文件当作正式依据。
3. 仅执行经用户确认的范围。只读任务不得修改代码；训练、GPU 占用、长时实验、依赖安装或环境修改须经用户明确授权。先确认可用资源和配额，不停止他人任务、不修改共享服务、调度策略、驱动或系统配置。
4. 需要记录阶段进展时执行 `/chatgpt-report`，通过版本校验的本地报告工具更新 `logs/agent-issue-N.md`，不直接覆盖报告，不新增重复文档。原始日志另存本地，公开发布前由用户审核。
5. 同一任务可跨多个 Cursor 对话接续；新对话执行本命令恢复上下文，已确认任务的当前对话可穿插多轮人工操作及开发调试。按需执行 `/chatgpt-report` 生成或更新同一报告；用户在 station 执行 `chatgpt-report a100` 自动获取、审核并发布。无需手工复制任务内容、报告或编号，回传不代表关闭任务。
