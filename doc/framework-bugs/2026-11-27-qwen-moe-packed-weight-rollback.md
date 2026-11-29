# 合并 GDN 投影时保留旧的权重声明，回滚后 worker 无法恢复

- 日期 2026-11-27。报告人 Codex。状态未修。
- 引擎使用 `/local/models/Qwen3.6-35B-A3B-w8a8`、CANN 9.2.1 和两个独立 Ascend die。ACL Graph 使用 1、2、4、8 行。运行目录为 `/tmp/rsinfer-qwen36-native`，变更前 identity 为 `bdd2d201772b75cc`。
- 变更把 `in_proj_qkvz` 与 `in_proj_ba` 合并为 `in_proj`，并改变卷积权重的排列。`control check --source /tmp/rsinfer-qwen36-fixed-source` 成功。`apply --dry-run` 计划重载 `models.qwen38`、`core.plan` 和 `kernels.ascend`，未重载 `core.state.weights`。随后执行同一源码的 `apply --wait-empty 45`，事务 27。
- 正向执行时，权重池同时保留旧的两组投影声明和新声明。新加载器报告找不到旧声明对应的权重。回滚时，旧加载器又报告找不到新声明对应的权重。两个 worker 均返回 `escalate.restart_process`，控制面报告 `change.recovery_required`。进程仍存活，模型服务未恢复。
- 预期权重布局变更能在清空旧声明后生效，或在执行前拒绝。回滚应恢复旧声明与旧加载器的配对，使同一份检查点可以再次加载。 [热更规格](../specs/control-plane.md)
- 可用有两个声明的测试模型复现。保持权重服务及检查点配置，热改模型以一个新声明替换旧声明。检查变更的执行与回滚各看到的声明集合。
- 本轮保留原运行目录和事务回执，使用新运行目录启动含合并布局的源码。原始回执为实验目录中的 `apply-graph-pack-gdn.json`。
