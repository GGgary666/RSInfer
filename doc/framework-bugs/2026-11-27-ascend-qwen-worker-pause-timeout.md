# GDN 算子报错后，worker 无法完成热更的 Pause

- 日期 2026-11-27，状态未修。
- 引擎使用 CANN 9.2.1、TorchNPU 2.10.0.post7 和 Qwen3.6-35B-A3B W8A8。两个 Ascend die 各跑一个 eager 副本。运行目录为 `/tmp/rsinfer-qwen36-eager`，出错时提交的 identity 为 `6752e5ac61fda27b`。
- 在 prefill 调用 FLA-NPU 时，`aclnnChunkFwdOGetWorkspaceSize` 返回 161001。worker 报出 step failure，调用方收到相同错误。
- 修复 Ascend attention kernel 后对独立源码执行 `control check` 和 `control apply --dry-run`，均无诊断。随后两次 `apply --wait-empty`（事务 7、8）都在 drain 完成后中止。`ipc.timeout` 显示 worker 1 的 Pause RPC 超过 30 秒。两次均保留旧 identity，`status` 仍报告该 worker 为 RUNNING。worker 进程存活，未确认其阻塞原因。
- 按 [引擎故障恢复](../specs/control-plane.md) 的变更流程，预期排空后可以提交算子修复，恢复同一实例的请求处理。
- 本轮通过停服并以修复后的源码启动继续工作。两次事务的原始回执为本次实验目录中的 `eager-layout-apply.txt` 和 `eager-layout-retry.txt`。
