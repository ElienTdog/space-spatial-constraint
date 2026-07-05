# Project Memory

这个目录是本项目的显式长期记忆。它的目的不是替代代码和实验 artifact，而是把反复讨论过、容易被新会话忘掉的项目核心固定下来。

未来新的 Codex/Claude/Agent 会话在做非平凡工作前，应先读：

1. `core_memory.md`：项目不可忘的概念、硬约束和用户偏好。
2. `iteration_timeline.md`：项目阶段性迭代脉络。
3. `session_summaries/`：每次重要梳理、决策、阶段总结的归档。

## What Belongs Here

- 项目核心概念，例如“空间切面”到底是什么意思。
- 反复纠偏过的要求，例如不能伪造模型结果、不能把普通边缘当空间结构线。
- 阶段性梳理总结，例如某次验证做到了什么、没有做到什么。
- 重要设计决策，例如为什么从全图 Hough/LSD 转向 semantic-depth VP。

## What Does Not Belong Here

- 大模型权重、虚拟环境、`.npy`、完整 test artifact。
- 临时日志或一次性命令输出。
- 没有证据支撑的成功结论。

## Update Rule

每次对项目做阶段性总结后，在 `session_summaries/` 新增一个 Markdown 文件。建议命名：

```text
YYYY-MM-DD_short-topic.md
```

每个总结应至少写清楚：

- 这次做了什么。
- 哪些是已验证事实。
- 哪些只是研究方向或未完成事项。
- 关键文件、命令或 artifact 在哪里。
- 下次新会话最容易忘记什么。
