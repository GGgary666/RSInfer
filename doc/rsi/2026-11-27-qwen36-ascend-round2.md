# Qwen3.6-35B-A3B-W8A8 第二轮 Ascend 优化

上一轮最终工作区的 AISBench 输出吞吐为 839.207 和 745.5354 tok/s。本轮沿用同一模型、同一对 Ascend 910C die、同一套冻结输入和输出预算，目标分别为 1258.8105 和 1118.3031 tok/s。原验收每组 128 个请求，并发 16，每个请求输出 256 个 token。16K 组先跑一次固定暖机。 [上一轮记录](2026-11-27-qwen36-ascend.md) · [上一轮 AISBench 结果](../../.runs/qwen36-research/rsi-final-Ah20Na/summary.json)

## 设备采样与逐项筛选

起点为运行身份 `cd9f7a34d1caf413`。双步 MTP 在运行实例上热更后通过串行和并发的 24 个输出检查。两个 die 的 6 步 Ascend profiler 记录显示，满批校验每步的算子耗时约为 27–28 ms，首尾设备任务间隔约为 33–35 ms，连续步之间有约 2 ms 空隙。分组矩阵乘约 8.2–8.5 ms，BF16 矩阵乘约 6.9 ms，GDN 递归约 3.8 ms。各采样窗口的验证行平均提交约 2.77 个 token。采样结束后恢复了无探针源码，控制面和两个 worker PID 保持不变。

草稿模型只有一层注意力。所有候选位置照常计算并写入草稿 KV，注意力之后才筛出产生下一草稿 token 的位置，筛出的行再运行后半段、MoE 和 LM head。Ascend 执行路径把 H2D 元数据和 D2H 结果放入 pinned memory 队列，用事件标记结果和接受长度可读。这样调度可在设备计算期间准备下一步。

批量 8 时，248320 词表的 BF16 输出投影测得 750.27 µs。只量化草稿输出头，用 NZ 布局和逐行 scale 的 INT8 投影为 354.64 µs。目标模型的 BF16 输出头与 W8A8 checkpoint 保持原精度。草稿权重随 checkpoint 加载，重装权重时更新同一缓冲区。

临时方案将 GDN 验证状态存为 key、delta 和 decay，提交时重建接受位置的 FP32 状态。五种批量和状态尺寸中重建逐元素一致，满批 30 层的提交用时从约 0.76 ms 增至 1.00–1.07 ms。保留完整中间状态，改为在较大的值向量块中复用 Q/K。8 行、2 个验证 token 的单算子从 80.36 降到 54.80 µs，5 个验证 token 从 190.29 降到 107.76 µs，输出与中间状态逐元素一致。小批、不同 head 数和中间步长也做了对照。备用 MoE 融合接口在独立用例报设备错误，引擎随后正常生成。

以下为 32 个请求的筛选记录，每组并发 16、输出 256 token。换验证步长后的第一次 1K 测量有明显的冷路径开销。保留独立缓存 salt 的复跑数据，正式验收使用原 128 请求 AISBench。

| 配置 | 1K 输出 tok/s | 16K 输出 tok/s |
| --- | ---: | ---: |
| 上一轮工作区，单步 MTP | 906.90 | 663.83 |
| 双步 MTP，首次 | 644.04 | 716.27 |
| 双步 MTP，筛选草稿位置 | 991.61 | 722.49 |
| 双步 MTP，异步搬运和调度重叠 | 1097.10 | 742.54 |
| 三步 MTP，首次 | 708.97 | 791.77 |
| 三步 MTP，1K 预热复跑 | 1137.97 | |
| 三步 MTP，INT8 草稿输出头，1K 预热复跑 | 1198.81 | |
| 四步 MTP，INT8 草稿输出头，8192 token 预填充预算 | 1230.37 | 797.53 |
| 四步 MTP，GDN 大分块，8192 token 预填充预算 | 1284.12 | 835.19 |
| 五步 MTP，GDN 大分块，8192 token 预填充预算 | 1244.00 | 854.46 |
| 四步 MTP，GDN 大分块，16384 token 预填充预算 | 1280.78 | 785.66 |

各轮的计划、变更回执、输出检查和逐请求时间保存在 [筛选产物](../../.runs/qwen36-research/round2)。

## 集成与长上下文对照

集成版从工作区冷启动，身份为 `a7c1b11f235a8e5d`。串行和并发各 12 个提示词通过。一组固定 16K 输入在 8192 token 预算下的冷暖输出有差异。调度重叠开启和关闭时均复现。将预填充预算恢复为上一轮的 4096 后，三组 16K 输入在两种调度配置下均逐字一致，并各复用 14720 个输入 token。正式计时选择四步 MTP、4096 token 预算和调度重叠，热更后身份为 `186f238056de6d6b`。 [4096 token 预算对照](../../.runs/qwen36-research/round2/prefix-d5-4k-overlap.json)

第一轮完整重放的 1K 组达到 1201.54 tok/s，比上一轮最终版高 43.2%。16K 组在完成 120 个请求后停滞。一个 worker 记录了 `Input data was truncated` 和 `Expected object, got str`，剩余计划无法完成，该轮长组中止。Linux AArch64 的共享内存环改用 libatomic 对 head 和 tail 执行 acquire/release，确保游标可见时对应 payload 已写完。修复版通过 97 项 IPC 和调度测试，并在相隔的 CPU 核间传输 16 万条变长记录，逐条核对内容。旧版在这项独立压力测试也通过。 [故障 worker 日志](../../.runs/qwen36-research/round2/long-stall-worker0.log) · [独立压力测试](../../.runs/qwen36-research/round2/shm-after.log)

预填充策略增加每请求的分块上限，允许多个短请求在整批 8192 token 的预算内组批，同时将每条请求单步最多处理的 prompt token 限为 4096。原有默认值仍使用整批预算。修复共享内存和启用分块上限后重新冷启动。

身份 `fa3e72ca09341b86` 的完整 AISBench 短组和长组均完成 128 个请求和 32768 个输出 token。两个计时组和暖机组的输入 SHA-256 集合与上一轮最终工作区一致。短组为 1224.29 tok/s（+45.9%），长组为 999.53 tok/s（+34.1%），本轮长组全部完成。 [完整实测](../../.runs/qwen36-research/rsi-round2-atomic-if7Hoz/summary.json)

开启 HCCL 前缀复制后，调度将 14720 token 的页和递归检查点在 22–35 ms 内复制给空闲副本，64 请求长组的命中率达到 89.84%。同一实例用 Ascend 事件记录 8 行验证的设备时间。四步 MTP 约为 39.0 ms，每行平均提交 4.15–4.22 个 token。增加一步后约为 42 ms，每行提交约 4.7 个。满批验证之间的设备空闲很少。长组一行预填充约为 160–170 ms，两行约为 219–264 ms。用受限的等待步数将邻近请求合批，64 请求长组达到约 1077 tok/s。 [设备与接受长度计数](../../.runs/qwen36-research/round2/step-d5-long.log) · [预填充间隔试验](../../.runs/qwen36-research/round2/d6-cadence5-long.json)

## 缓存后缀的预填充与草稿专家

在运行实例上捕获一次真实的 1664 token 后缀预填充。设备算子合计 157.1 ms，其中分组矩阵乘 26.6 ms、全注意力 23.8 ms、GDN 三角求解 11.0 ms。融合 Q/K 归一化和 Q/K/V 重排后，1664 token 的单算子对照为 219.45 µs 和 39.84 µs。17 到 4096 token 的六种形状逐元素一致。三角求解所需的分块索引由同批各层复用，去掉每层重新计算索引时的设备到主机同步。 [预填充采样目录](../../.runs/qwen36-research/round2/prefill-trace-files.txt) · [算子复测](../../.runs/qwen36-research/round2/bench-prefill-pack-dynamic.log)

首次融合版用 token 数作编译期常量。正式短组 1139.57 tok/s，长组 969.30 tok/s，第二轮短请求和首轮长请求出现数秒的尾延迟。融合内核后来把 token 数作为运行时参数，复用同一编译产物。对齐长度的独立 SolveTri 试验在 3328 token 上耗时约为 Triton 的两倍，不等长批中观察到 NaN 或不正确的系数。单独测试的融合分组矩阵乘与激活量化也较慢。 [首次完整重放](../../.runs/qwen36-research/rsi-round2-prefill-meta-JNlNbA/summary.json) · [SolveTri 对照](../../.runs/qwen36-research/round2/bench-prefill-solve.log) · [分组矩阵乘对照](../../.runs/qwen36-research/round2/bench-prefill-fused-moe.log)

从 MTP 层的 BF16 专家权重派生逐输出通道 scale 和 NZ 布局 INT8 权重。加载和权重重装填入已声明的设备缓冲区。热更试验通过串行和并发的 24 项生成检查，及 3 个 16K prompt 的逐字冷暖对照。64 请求筛选得到 1K 1306.43 tok/s，16K 1104.40 tok/s。加 15 ms 的空闲调度合批窗口后，128 请求筛选为 1265.93 和 1106.50 tok/s。16K 组复用 89.84% 的输入 token。 [128 请求短组](../../.runs/qwen36-research/round2/d6-dynamic-coalesce-short.json) · [128 请求长组](../../.runs/qwen36-research/round2/d6-dynamic-coalesce-long.json)

工作区冷启动身份 `7b3951efd28cf02c`。五步 MTP、15 ms 空闲合批窗口和五步预填充间隔的完整 AISBench 为 1278.25 和 1114.28 tok/s，较上一轮增加 52.32% 和 49.46%。静态检查通过，800 项 CPU 测试通过。保持进程，分别测试 3、7、10 步预填充间隔。64 请求长组的吞吐分别为 1124.99、1039.47、1056.36 tok/s，三步配置的 TTFT 中位数为 502 ms。 [冷启动验收](../../.runs/qwen36-research/rsi-round2-integrated-mXBgYX/acceptance.json) · [CPU 测试](../../.runs/qwen36-research/round2/pytest-round2-final.txt) · [三步间隔热更](../../.runs/qwen36-research/round2/d6-liveinterval-3-long.json)

宽度 4 的验证卷积在每行内复用卷积窗口和滤波器。8 行、6 个候选位置的设备时间由 23.05 降为 19.30 µs，4 行同样步长由 29.86 降为 19.38 µs。包含 padding 和带 bias 的样例中，输出与保留窗口逐元素一致。三步间隔的完整复测为 1248.47 和 1113.66 tok/s，1K/16K 的 TTFT 中位数为 311.1/440.5 ms。以同一份 16K 前缀分别在两副本并发生成，3 次复制均收到完成回执，6 个响应均与各自冷跑逐字一致。 [卷积设备对照](../../.runs/qwen36-research/round2/bench-conv-window.log) · [双副本检查](../../.runs/qwen36-research/round2/prefix-peer-conv-cadence3.json) · [完整复测](../../.runs/qwen36-research/rsi-round2-conv-cadence3-fUHs53/acceptance.json)

大 GDN 状态池采用分块搬运，直接复制或清零所选 slot。动态 slot 数的实现复用编译产物。8 层、33 个 slot、每个 slot 524288 元素的用例中，单 slot 复制由 544.14 降到 49.55 µs，清零由 957.12 降到 48.04 µs。1、3、8 个 slot 的数据对照逐元素一致。8K 总预算、4K 单请求上限、五步 MTP 和三步预填充间隔的 128 请求筛选为 1320.65 和 1135.65 tok/s。 [状态池设备对照](../../.runs/qwen36-research/round2/bench-init-slots-dynamic.log) · [128 请求短组](../../.runs/qwen36-research/round2/d6-dyn-cadence3-short.json) · [128 请求长组](../../.runs/qwen36-research/round2/d6-dyn-cadence3-long.json)

动态 slot 版冷启动的首轮正式成绩为 1317.01 和 1112.92 tok/s，长组差 5.38 tok/s。进一步试验包括独立副本的提交提前量、GDN 状态转置和三角求解的分块。512 token 的三角求解分块对不等长样例保持逐元素一致，1664 token 单序列由 361.52 降到 336.38 µs，与初次合批调整一起测得 1107.68 tok/s 长组筛选吞吐。 [首轮正式成绩](../../.runs/qwen36-research/rsi-round2-dynamic-c3-InsWLF/acceptance.json) · [三角求解分块数据](../../.runs/qwen36-research/round2/bench-solve-tiles.log)

真实长组交接采样中，多个连续解码步的设备区间约 43–44 ms，kernel 活跃区间合计约 34–36 ms。部分步内有反复出现的 0.9–2.9 ms 空档，主要落在准备元数据与提交下一张图之间。再次提交 KV 页表前核对物理页 ID，页表未变化时继续使用图绑定的设备张量。发生变化时将 pinned 内存直接拷入同一设备缓冲区。投机解码的数据准备同时复用行索引和步内位置向量。128 请求筛选达到 1333.91 和 1143.31 tok/s，长组 TPOT 中位数为 11.48 ms。 [长请求交接采样](../../.runs/qwen36-research/round3/transition-long-statistics.json) · [短组筛选](../../.runs/qwen36-research/round2/d6-spec-metadata-short.json) · [长组筛选](../../.runs/qwen36-research/round2/d6-spec-metadata-long.json)

## +50% 正式验收

从工作区冷启动的运行身份为 `26607fd8f2df58d6`。正式短组、长组各完成 128 个请求和 32768 个输出 token。两个计时组和一次长组暖机的输入 SHA-256 集合均与上一轮相同。串行和并发各 12 项生成检查通过，3 组 16K 冷暖输出逐字一致。 [验收核对](../../.runs/qwen36-research/rsi-round2-reuse-X2ixDT/acceptance.json) · [启动配置和进程](../../.runs/qwen36-research/rsi-round2-reuse-X2ixDT/engine-after.json)

完成版的并发缓存对照中，6 个输出均与各自冷跑逐字一致。调度器在该检查期间记录了两次成功的副本复制。 [并发输出对照](../../.runs/qwen36-research/round2/reuse-prefix-peer.json) · [调度回执](../../.runs/qwen36-research/round2/after-reuse-peer-copy.log)

同一实现通过了 801 项 CPU 测试。 [测试日志](../../.runs/qwen36-research/round2/pytest-reuse.txt)

| 输入 | 上一轮输出 tok/s | 本轮输出 tok/s | 提升 | TTFT 中位数 / P90（ms） | TPOT 中位数 / P90（ms） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1K | 839.2070 | 1343.7112 | +60.12% | 295.6 / 455.0 | 10.0 / 12.3 |
| 16K | 745.5354 | 1134.7849 | +52.21% | 439.6 / 781.2 | 11.6 / 14.0 |

16K 前缀命中率为 89.84%。目标模型沿用原 W8A8 checkpoint 和 BF16 输出头，MTP 草稿专家和草稿输出头使用派生的 INT8 缓冲区。使用两张 910C die，各一个独立副本。以下命令用于复现同一配置。 [工具链和模型路径](2026-11-27-qwen36-ascend.md#当前容器的环境和启动命令)

```sh
source /usr/local/Ascend/cann/set_env.sh
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false OMP_PROC_BIND=false
/tmp/rsinfer-qwen36-runtime/bin/python deploy/rsinfer.py serve /local/models/Qwen3.6-35B-A3B-w8a8 \
  --device npu --npus 0,1 --max-context 32768 --max-rows 8 --max-slots 64 --token-budget 8192 \
  --set policy.max_chunk_tokens=4096 --mem-fraction 0.80 \
  --acl-graph required --graph-buckets 1 2 4 8 --graph-memory-bytes 4294967296 \
  --speculative-algorithm NEXTN --speculative-num-steps 5 --speculative-num-draft-tokens 6 \
  --overlap --qwen-moe-prefix-peer --set sched.balance_prefill=true \
  --set sched.prefill_interval=3 --set sched.prefill_occupancy_target=6 --set sched.prefill_coalesce_s=0.015 \
  --port 8000 --run /tmp/rsinfer-qwen36-round2-stable --detach
```
