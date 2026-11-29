# Qwen3.6 Ascend 双倍吞吐迭代

当前入选版本、两个负载的独立复测、部署参数和源码归档见[性能收尾报告](2026-11-27-qwen36-ascend-closeout.md)。

以两张 910C die 上通过第二轮验收的 `26607fd8f2df58d6` 为基线。继续使用同一 checkpoint 和冻结 AISBench 输入，每组 128 个请求、并发 16、每请求 256 个输出 token。16K 测量前运行同一次固定 prefix 暖机。 [冷启动配置](2026-11-27-qwen36-ascend-round2.md#50-正式验收) · [基线结果](../../.runs/qwen36-research/rsi-round2-reuse-X2ixDT/acceptance.json)

| 输入 | 基线输出 tok/s | 本轮目标 tok/s |
| --- | ---: | ---: |
| 1K | 1343.7112 | 2687.4224 |
| 16K | 1134.7849 | 2269.5698 |

## 请求交接和图之间的时间线

在第二轮集成页表复用前，捕获了长请求交接、满批解码和低并发解码。长组的常见连续解码步设备区间为 43–44 ms，kernel 活跃区间约 34–36 ms。较大的步内等待出现在草稿图和目标图的启动前。原始 trace 与按设备活跃区间合并计算的结果保留在实验目录。 [长请求交接](../../.runs/qwen36-research/round3/transition-long-statistics.json) · [满批解码](../../.runs/qwen36-research/round3/full-decode-statistics.json) · [低并发解码](../../.runs/qwen36-research/round3/small-rows-statistics.json)

在正式基线和候选的同配置满批采样中，正式基线两个 worker 的稳态步内空档中位数为 6.36 和 6.25 ms。合并位置拷贝、直接上传 GDN slot，并移除草稿逐列写入后，为 5.75 和 5.90 ms。步间空档仍约 1.0–1.1 ms。每个中位数使用该 trace 中的 5 个稳态步。 [正式基线](../../.runs/qwen36-research/round3/accepted-full-statistics.json) · [候选](../../.runs/qwen36-research/round3/host-full-statistics.json)

| 64 请求筛选 | 1K tok/s | 16K tok/s |
| --- | ---: | ---: |
| 正式基线代码冷启动 | 1313.54 | 1145.30 |
| 合并草稿图 | 1348.23 | 1123.86 |
| 合并草稿和目标验证图 | 1309.44 | 1088.84 |
| 解码元数据打包 | 1389.82 | 1171.19 |

合并草稿图的四个 bucket 保留约 7.86 GB 图内存，正式基线约 3.21 GB。解码元数据打包通过了 24 项输出检查和 3 组长前缀冷暖对照。并发变长回放完成了全部 18 个请求，输入覆盖 70 到 26225 token，完整文本哈希仍有差异。 [基线回放](../../.runs/qwen36-research/round3/compare-short.json) · [元数据候选](../../.runs/qwen36-research/round3/host1-short.json) · [变长回放](../../.runs/qwen36-research/round3/host1-ragged7.json)

两卡专家并行通过冷启动和 24 项输出检查，持续回放在第 570 步出现两卡采样 token 分歧。GDN 分段状态保存的 4 组内核对照逐元素一致，8 行、6 个验证位置的验证核由 124.11 增至 137.48 µs。该两项试验未进入工作区实现。 [GDN 内核对照](../../.runs/qwen36-research/round3/bench-gdn-checkpoints-retry.log)

| 调度和执行试验 | 1K tok/s | 16K tok/s |
| --- | ---: | ---: |
| 验证提交后提前回传 | 1359.70 | 1172.01 |
| 预填充和验证共用模型前向 | 867.87 | 622.70 |
| 共用模型前向暖机复跑 | 1219.45 | |
| 共享专家与路由专家双流 | 1389.39 | 1182.32 |
| 草稿回放期间提前更新验证图 | 1364.02 | 1175.15 |

混合前向在双副本 CPU 测试中实际进入混合路径，生成与 HF 逐 token 一致。两卡版本完成了所有请求和基础输出检查。设备隔离测试证实分组 GEMM 可与独立计算重叠，整网每层的共享专家分支收益较小。 [混合前向 CPU 对照](../../.runs/qwen36-research/round3/pytest-mixed-specific.txt) · [暖机复跑](../../.runs/qwen36-research/round3/mixed-repeat-short.json) · [双流算子对照](../../.runs/qwen36-research/round3/bench-stream-overlap.log)

正式基线一个稳态满批解码步中，分组 GEMM 约 12.08 ms，BF16 GEMM 约 5.58 ms，GDN 验证递归约 4.43 ms。按每 die 8 行、每步每行约接受 4.7 个 token、34 ms 活跃计算时间估算，两 die 的纯解码吞吐约 2212 tok/s。达到整组验收目标还需要压缩算子执行时间或提高一次验证接受的 token 数。 [设备 trace 统计](../../.runs/qwen36-research/round3/accepted-full-statistics.json)

将验证卷积与递归合成一个 kernel 时，8 行、6 个验证位置的设备时间由 155.51 增至 214.32 µs，卷积窗口、递归状态和输出逐元素一致。草稿 INT4 投影在 8 行、62080 列上的设备时间由 103.28 增至 173.15 µs，和 INT8 的 top-1 一致率为 75%。 [GDN 融合](../../.runs/qwen36-research/round3/bench-gdn-fused.log) · [草稿投影](../../.runs/qwen36-research/round3/draft-head-int4-nd.log)

## 解码元数据打包的冷启动结果

工作区身份 `c4f77b3db40fbc08` 在同一冻结 AISBench 上完成两组各 128 个请求，各生成 32768 个 token，两组输入哈希均与基线相同。 [明细](../../.runs/qwen36-research/rsi-round3-hostpack-Rsp24j/summary.json) · [验收对照](../../.runs/qwen36-research/rsi-round3-hostpack-Rsp24j/acceptance.json)

| 输入 | 输出 tok/s | 相对本轮基线 | TTFT 中位数 / P90 ms | TPOT 中位数 / P90 ms |
| --- | ---: | ---: | ---: | ---: |
| 1K | 1369.3133 | +1.91% | 289.9 / 457.5 | 9.7 / 12.2 |
| 16K | 1158.8800 | +2.12% | 454.5 / 692.4 | 11.3 / 13.9 |

正常 EOS 的变长输出检查分别用并发 1、3、7、13 各跑 18 个请求，实际输入长度为 70 到 26225 token。72 个完整输出均与预期文本一致。另通过 24 项基础输出检查、3 组长前缀冷暖逐字对照、218 项相关 CPU 测试，Pyright 报告 0 错误。 [变长输出 C13](../../.runs/qwen36-research/round3/hostpack-eos-c13.json) · [基础输出](../../.runs/qwen36-research/round3/hostpack-quality.json) · [CPU 测试](../../.runs/qwen36-research/round3/pytest-host-worktree.txt)

## 跨卡路由与 GDN 算子对照

原生 DispatchV2 和 CombineV2 在两卡非等长输入上完成 8、24、48、96、128 token 的图回放。使用 BF16 传输并在接收端量化，把进程内 HCCL 通信 buffer 从 200 MiB 提到 384 MiB 后，96 和 128 token 通过。表中的时间取 token 较多的 rank，包含路由、两次分组 GEMM、激活与合并。 [两卡日志](../../.runs/qwen36-research/round3/expert-dispatch-buffer-r0.log)

| rank 0 token 数 | 每卡完整专家 µs | 原生跨卡 µs |
| ---: | ---: | ---: |
| 8 | 198.59 | 223.25 |
| 24 | 362.41 | 318.64 |
| 48 | 512.26 | 380.58 |
| 96 | 624.72 | 416.63 |
| 128 | 644.49 | 435.24 |

整网实验用一个调度域、分片专家权重和本地 token 的原生派发，逐层 AllGather 重新合并输出。24 项基础输出检查和 3 组冷暖前缀对照通过。32 请求两组都完成，输出吞吐为 414.71 和 830.92 tok/s。增加 trace 后的回放在第 587 步出现采样分歧，调度保护终止了两个在途请求。稳态满批的两个采样步都在约 44–45 ms，AllGather、派发和规约抵消了分组 GEMM 的缩时。双副本继续作为正式基线。 [整网回放](../../.runs/qwen36-research/round3/native-ep1-run.log) · [trace 统计](../../.runs/qwen36-research/round3/native-ep-full-statistics.json)

GDN 门控在 8 到 48 heads、31 到 8192 token 的算子检查中，BF16 beta 与参考逐元素相等。32 heads、1664 token 的准备时间由 101.92 降至 19.91 µs。48 heads、367 token 使用 16-head tile 后数值通过，该形状耗时由 98.51 增至 773.06 µs。门控加状态写回的候选通过 24 项基础输出，3 组冷暖前缀中 2 组不同，留在独立实验目录。 [门控微测](../../.runs/qwen36-research/round3/bench-gdn-prefill-gates-aligned-final.log) · [冷暖前缀](../../.runs/qwen36-research/round3/prefix-gdn-prefill1.json)

大 BF16 输出投影的右矩阵预转换为 NZ 后，2048 到 248320 列的 1、3、8、24、48、96 行结果逐元素相等。48 行的中位时间由 847.69 降至 753.53 µs。GDN 的 2048 到 12352 列投影在 48 行没有提速。 [投影算子对照](../../.runs/qwen36-research/round3/bench-packed-dense.log)

## 宽验证和图内算子

9 个验证位置在两项长上下文输出检查中失败，关闭 ACL graph 后仍复现。独立 FP32 对照定位到 CANN TND 分页注意力。在 8 行、最长 28093 token、16 个查询头和 2 个 KV 头的对照中，9、10、12 和 15 个查询位置的部分行出现大幅数值偏差。非等长查询 (1, 9, 4) 也复现，第二行相对 L2 偏差为 6.01。将最大查询跨度为 9 到 16 的因果短扩展改走 BSND，逐行传入原始查询长度。跨批量、head 配置和 32 到 29034 token 的独立对照中，BSND 相对 L2 偏差约 0.0021–0.0024。 [等长对照](../../.runs/qwen36-research/round3/bench-paged-depth.log) · [非等长对照](../../.runs/qwen36-research/round3/bench-paged-ragged-wide.log)

替代布局的 9 位置整网通过 24 项输出和 3 组冷暖前缀检查，两组 C64 为 1354.11 和 1152.98 tok/s。8 位置通过同一批检查，C48 为 1397.61 和 1074.53 tok/s。本轮正式对照仍采用 6 个验证位置。 [9 位置结果](../../.runs/qwen36-research/round3/depth9b-run.log) · [8 位置结果](../../.runs/qwen36-research/round3/depth8a-run.log)

| 64 请求筛选 | 1K tok/s | 16K tok/s |
| --- | ---: | ---: |
| 残差加法融合 Gemma RMSNorm 并移除重复行选择 | 1439.80 | 1171.94 |
| 共享 RoPE 索引结果并省去完整专家路由的绝对值计算 | 1388.81 | 1161.84 |

两项候选都通过 24 项输出和 3 组冷暖前缀对照。GDN 改为间隔存完整状态时，更新、恢复与参考逐元素相等。8 行、6 位置的验证由 124.29 增至 145.69 µs，提交节省的时间不足以抵消增加的验证时间。 [残差与索引](../../.runs/qwen36-research/round3/graph-rms2-run.log) · [RoPE 与路由](../../.runs/qwen36-research/round3/rope-once1-run.log) · [GDN 状态对照](../../.runs/qwen36-research/round3/bench-gdn-packets.log)

## 组合候选的冷启动与时间线

组合版本复用各层的 RoPE 查表结果，省去完整专家路由的索引绝对值计算，移除验证与草稿图中不改变行顺序的选择，并融合 BF16 残差加法与 Gemma RMSNorm。宽词表使用预排布的 BF16 输出投影，实测满批该投影设备时间中位数由 959.10 降至 871.40 µs。组合版本通过 24 项输出检查、3 组冷暖前缀逐字对照，以及并发 1、3、7、13 下 72 条正常 EOS 的变长请求。 [组合筛选](../../.runs/qwen36-research/round3/combined1-run.log) · [变长输出](../../.runs/qwen36-research/round3/combined1-eos-c13.json)

满批 trace 的两个 worker，设备任务数中位数从 1324、1325 降至 1169、约 1147，步内空档约从 6.1、5.9 ms 降至 4.9、4.3 ms。最长空档仍在草稿打包后到目标验证图启动前，中位数分别为 2.29、1.70 ms。 [前后 trace](../../.runs/qwen36-research/round3/combined-full-statistics.json) · [空档前后算子](../../.runs/qwen36-research/round3/adjacent-graph-gaps.json)

工作区身份 2eb7edbfcbdd37b9 的冻结 AISBench 两组各完成 128 个请求，输入哈希与本轮基线相同。1K 为 1341.4897 tok/s，16K 为 1144.9348 tok/s，相对 26607fd8f2df58d6 分别为 −0.17% 和 +0.89%。16K 前缀命中率 89.84375%。这轮两组吞吐低于仅合并解码元数据的正式结果。 [组合正式结果](../../.runs/qwen36-research/rsi-round3-combined-worktree-eeN6XD/acceptance.json)

## 图内存、验证深度与原生算子

分页注意力按页取整并在设备端构造精确掩码时，目标和草稿都改用掩码会导致一组长前缀冷暖输出不同。仅用于草稿时恢复 24 项基础输出和 3 组冷暖前缀一致，4 GiB 图预算不足，在 5 GiB 预算下筛选为 1213.28 和 1070.07 tok/s。合并图复用同形状注意力工作区后通过 4 GiB 图预算和同一套输出检查，两组 C64 为 1341.24 和 1141.37 tok/s。 [草稿对照](../../.runs/qwen36-research/round3/rounded-draft2-run.log) · [共享工作区](../../.runs/qwen36-research/round3/joint-share1-run.log)

同一探针统计的两卡满批采样中，6 个位置每步每行平均接受 4.61 token，12 个位置接受 6.45 token。两种深度通过 24 项基础输出和 3 组冷暖前缀检查。6 位置 C64 为 1343.65 和 1141.80 tok/s，12 位置为 1195.89 和 1075.06 tok/s。 [6 位置](../../.runs/qwen36-research/round3/depth6stats-run.log) · [12 位置](../../.runs/qwen36-research/round3/depth12stats-run.log)

原生 GDN 在 8 行、6 位置上可写回每个候选状态，耗时 218.34 µs，现有 FP32 核为 133.15 µs，状态最大绝对偏差 0.00203。8 行、9 位置的原生输出出现大幅数值偏差。专家 gate/up、SwiGLU 与量化的厂商融合在 48 行上由 264.95 增至 288.33 µs，INT8 量化值一致率 97.58%。同形状将 SwiGLU 和量化融合为一个 Triton 核时，INT8 结果逐元素一致，反量化相对 L2 约为 1.2e-8，耗时约 49 µs，与原两核相近。 [原生 GDN](../../.runs/qwen36-research/round3/bench-gdn-native-multistep.log) · [专家融合](../../.runs/qwen36-research/round3/bench-expert-swiglu.log)

组合工作区通过 802 项 CPU 测试和 4 项 910C 分页注意力回归，Pyright 报告 0 错误。CPU 测试清除了继承的代理变量以直连本地 HTTP。 [CPU 测试](../../.runs/qwen36-research/round3/pytest-combined-all-no-proxy.txt) · [设备回归](../../.runs/qwen36-research/round3/pytest-verify-attention-worktree-preload.log)

## 交接测时与并行草稿

仅保留残差 RMSNorm 融合、图内行选择优化和宽验证修复的独立冷启动版本为 8ac497605671dd31。冻结 AISBench 的 1K 为 1345.0744 tok/s，16K 为 1140.7296 tok/s，两个输入指纹与基线一致。工作区恢复正式结果最高的解码元数据路径，保留宽验证的分页注意力修复。恢复后 Pyright 无错误，CPU 全量中 801 项通过，单项宿主注册超时在独立重跑时通过。 [冻结结果](../../.runs/qwen36-research/rsi-round3-rms-cold-VnlUQv/acceptance.json) · [独立重跑](../../.runs/qwen36-research/round3/pytest-hostpack-wide-retry.txt)

Linux 共享内存用 futex 等待生产者和消费者游标。两组独立双进程实验各有 1218 个样本，间隔 4 ms 的往返中位数分别由 939.47、755.84 降至 89.30、78.53 µs。59 项 IPC 测试、24 项输出检查和 3 组冷暖前缀检查通过。双卡冷启动的 C64 两组吞吐为 1333.47 和 1134.82 tok/s，收益主要出现在 IPC 微测。 [IPC 时延](../../.runs/qwen36-research/round3/bench-shm-handoff.log) · [冷启动筛选](../../.runs/qwen36-research/round3/futex-cold-run.log)

将贪心验收、GDN 边界索引和末 token 选择融合后，8 行、6 位置带边界跟踪的后处理由 66.52 降至 24.06 µs。1 到 29 行、2 到 12 位置的五组算子对照逐元素一致。整网 C64 为 1067.13 和 1113.15 tok/s，短组首轮存在秒级编译延迟，融合留在独立目录。容量为 768 的低秩词表在真实草稿激活上将 8 行投影由 382.27 降至 260.17 µs，和 BF16 原始词表 top-1 一致率由 99.48% 降至 89.58%。 [贪心算子](../../.runs/qwen36-research/round3/bench-verify-sample.log) · [整网筛选](../../.runs/qwen36-research/round3/greedywide2-run.log) · [真实草稿激活](../../.runs/qwen36-research/round3/bench-draft-lowrank-live.log)

独立 DFlash 草稿使用原 W8A8 目标验证。8 行、16384 上下文时，8 个位置的并行提案为 4.09 ms，更新草稿上下文为 0.30 ms。12 个位置为 5.41 和 0.34 ms。取 5 个真实续写的目标激活做逐 token 对照，提示长度 225、1015、1219、4618 和 16375，8 位置的平均接受量为 4.76–6.00 token，12 位置为 5.71–7.96 token。该组测量使用独立加载的 DFlash 草稿权重。 [提案测时](../../.runs/qwen36-research/round3/bench-dflash-block.log) · [接受量](../../.runs/qwen36-research/round3/bench-dflash-block-target.log) · [草稿权重](https://huggingface.co/z-lab/Qwen3.6-35B-A3B-DFlash)

## 并行草稿的整网结果

8 位置并行草稿把提案与目标验证放进同一张 ACL 图时，64 请求筛选为 1339.74 和 1169.06 tok/s。两张卡在 1K 满批每行每步实际接受 5.47 和 5.50 个 token。12 位置的满批接受量为 6.38 和 6.41 个 token（分别为短、长上下文），对应筛选为 1311.65 和 1133.60 tok/s。两种深度均通过 24 项输出与 3 组长前缀检查。 [8 位置筛选](../../.runs/qwen36-research/round3/dflash-engine8-run.log) · [12 位置筛选](../../.runs/qwen36-research/round3/dflash12stats-run.log)

双图按顺序回放同一批次。草稿图启动后，worker 在独立流上更新目标图各层所用的真实 KV 长度，两个草稿注意力布局共用一次流同步。每张卡各取 5 个稳态满批步，前后位置相同。 [采样统计](../../.runs/qwen36-research/round3/dflash-graph-gap-comparison.json)

| 8 位置，单位 ms | worker 0 步内空档 | worker 1 步内空档 | worker 0 步间空档 | worker 1 步间空档 |
| --- | ---: | ---: | ---: | ---: |
| 单图 | 6.24 | 4.55 | 0.28 | 0.58 |
| 双图 | 2.54 | 2.69 | 0.22 | 0.21 |

双图身份 `e79e40e317f6f21d` 在冻结 AISBench 上，1K 达到 1441.0726 tok/s（+7.25%），16K 达到 1191.7986 tok/s（+5.02%）。两组各有 128 个匹配输入，均生成 32768 个 token，16K 缓存命中率 89.84375%。1K、16K 的 TPOT 中位数分别为 8.7 和 10.7 ms。另通过串行和并发的 24 项输出检查、3 组冷暖前缀对照，以及并发 1、3、7、13 下各 18 条正常 EOS 变长请求，输入跨度 70 到 26225 token。 [冻结结果](../../.runs/qwen36-research/rsi-round3-dflash-split8-Lc6hzX/acceptance.json) · [64 请求筛选](../../.runs/qwen36-research/round3/dflash-split8-run.log) · [变长检查](../../.runs/qwen36-research/round3/dflash-split8-eos-c13.json)

工作区版本 `52cd95cd1e2e3c13` 用本地 `--qwen-dflash-model` 配置冷启动。1K 和 16K 两组实际吞吐分别为 1428.0697 和 1200.1058 tok/s，比上一阶段高 6.28% 和 5.76%。两组各匹配 128 个输入并生成 32768 个 token，TPOT 中位数为 8.9 和 10.6 ms，16K 前缀命中率为 89.84375%。冷启动通过 24 项基础输出与 3 组冷暖前缀检查。Pyright 报告 0 错误，模型、执行器和推测解码专项通过 42 项。全量 CPU 首次通过 802 项，1 项多参与者控制面用例超时，该项单独复跑通过。 [冻结 AISBench](../../.runs/qwen36-research/rsi-round3-dflash-worktree-LXmYxo/acceptance.json) · [专项测试](../../.runs/qwen36-research/round3/pytest-dflash-targeted.txt) · [全量测试](../../.runs/qwen36-research/round3/pytest-dflash-worktree-all.txt) · [单项复跑](../../.runs/qwen36-research/round3/pytest-dflash-framework-retry.txt)

## 草稿分段、整轮交接和预填充

将草稿的前两层与余下四层分开捕获后，worker 在前段回放期间更新后段注意力，在后段回放期间更新目标注意力。切分位置由草稿总层数决定。同样的 64 请求筛选达到 1447.91 和 1224.23 tok/s。身份 `487532e2da44c1e5` 的冻结 AISBench 结果如下，两组各匹配 128 个输入并生成 32768 个 token，16K 前缀命中率为 89.84375%。正常 EOS 的 72 个完整输出均匹配，覆盖并发 1、3、7、13 和 70–26225 token 的上下文。工作区增加对单段草稿接口的兼容和更新顺序回归，804 项 CPU 测试通过，Pyright 无错误。 [冻结 AISBench](../../.runs/qwen36-research/rsi-round3-draft-stages1-omu1jW/acceptance.json) · [并发 13 输出](../../.runs/qwen36-research/round3/draft-stages1-eos-c13.json) · [CPU 测试](../../.runs/qwen36-research/round3/pytest-draft-stages-worktree-all.txt)

| 输入 | 输出 tok/s | 相对上一阶段 | TTFT 中位数 ms | TPOT 中位数 ms |
| --- | ---: | ---: | ---: | ---: |
| 1K | 1472.2632 | +9.57% | 301.2 | 8.8 |
| 16K | 1200.8136 | +5.82% | 428.3 | 10.7 |

同位置 5 个稳态满批步的设备时间线显示，双图至三段图的步内空档在 worker 0 由 2.54 增至 2.80 ms，在 worker 1 由 2.69 降至 2.07 ms。两卡步间空档中位数从 0.225 和 0.210 ms 变为 0.206 和 0.175 ms。每步仍有 1294 个设备任务。最大的空档出现在两次 Gather 之间，主机在这段时间执行长度更新、事件记录与等待、固定内存申请和数据复制。 [逐步对照](../../.runs/qwen36-research/round3/draft-stages-gap-comparison.json) · [空档内主机事件](../../.runs/qwen36-research/round3/draft-stages-host-in-holes.json)

另以 48 请求单独测量整个运行的每一步。1K 两卡预填充各占 1.82 和 1.84 秒，解码占 5.93 和 6.29 秒，平均解码行数 7.16 和 6.34。16K 两卡预填充各占 2.99 和 3.08 秒，解码占 6.71 和 7.43 秒，平均解码行数 6.56 和 5.71。满 8 行解码步设备区间中位数分别约为 38.5 和 41.5 ms。1K 预填充单行的三个 profiler 采样步分别有 45.89、47.54 和 57.54 ms 的设备空档，两行和三行各有 6.50 和 7.77 ms。16K 一至四行的五个采样步空档为 6.02–8.82 ms。 [整轮分项](../../.runs/qwen36-research/round3/stages-account-summary.json) · [预填充算子与空档](../../.runs/qwen36-research/round3/prefill-phase-statistics.json)

稀疏专家列表在 24 组均匀、偏斜路由中与原路径逐元素相等。冻结 AISBench 为 1433.8251 和 1195.2640 tok/s，均低于三段图。另测 20 组专家分布的分组矩阵乘分块提示。三段图上复用跨流事件、把第一组注意力参数更新移至计算流并推迟 GDN 元数据准备后，24 项输出和 3 项前缀对照通过，64 请求筛选为 1391.62 和 1202.23 tok/s。 [专家算子](../../.runs/qwen36-research/round3/bench-expert-sparse-full.log) · [专家正式对照](../../.runs/qwen36-research/rsi-round3-sparse-experts1-ffKz0R/acceptance.json) · [分块提示](../../.runs/qwen36-research/round3/bench-expert-tiles-bounded.log) · [事件复用](../../.runs/qwen36-research/round3/stages-events1-run.log)

## 单行预填充图回放

三段图工作区的冷启动身份为 `ab8a8990b7623bde`。冻结验收为 1460.2422 和 1186.3332 tok/s，相对第二轮基线为 +8.67% 和 +4.54%。单行 GDN 预填充把卷积后的 QKV、门控和当前 slot 的状态复制到固定输入上，按 64 token 起的二倍长度桶回放，写回原 slot。尾部用零门控和零衰减对数补齐。每个长度桶保留自己的图池，全部长度桶受计划的总图内存预算约束。两卡各保留五个桶，共用 64 至 1024 token 的单行输入，每卡图内存从 4,838,129,664 增至 5,366,611,968 字节。多行及超出桶长的预填充调用原内核。 [工作区冷启动验收](../../.runs/qwen36-research/rsi-round3-stages-worktree-4ynadI/acceptance.json) · [图配置](../../.runs/qwen36-research/round3/plan-prefill-blocks1.json)

| 同一冻结 AISBench | 1K tok/s | 16K tok/s | 1K / 16K 首 token 中位数 |
| --- | ---: | ---: | --- |
| 三段图工作区冷启动 | 1460.2422 | 1186.3332 | 299.5 / 427.8 ms |
| 增加 GDN 预填充回放，身份 `9836beb4f5141e6a` | 1478.8494 | 1210.3852 | 288.8 / 443.3 ms |

两组各有 128 个输入匹配、32768 个输出 token，16K 的前缀命中率为 89.84375%。相对于第二轮基线，预填充回放的两组增益为 10.06% 和 6.66%。算子微测在 6 组形状每组更换了 5 轮输入与状态，1024 token 单行设备时间从 1641.2 降至 1067.2 µs，1664 token 单行从 1493.9 增至 1535.5 µs。另测 1 到 1024 间的 20 个长度，激活、最终状态、全部中间块与整个状态池逐元素相等。正常 EOS 下并发 1、3、7、13 的 72 个答案全部与预期一致。 [冻结验收](../../.runs/qwen36-research/rsi-round3-prefill-blocks1-x8GlP2/acceptance.json) · [六组算子微测](../../.runs/qwen36-research/round3/bench-prefill-chunk-graph.log) · [20 个变长形状](../../.runs/qwen36-research/round3/check-prefill-block-padding.log) · [并发 13 完整输出](../../.runs/qwen36-research/round3/prefill-blocks1-eos-c13.json)

把新请求合批等待限制到已有行可能在等待期限内结束时，64 请求的两组吞吐为 1445.51 和 1223.24 tok/s。试验性的 GDN 状态压缩保存归一化 key、FP32 更新向量与衰减，覆盖 7 组头数、宽度、步数，提交状态均与原实现逐元素一致。8 行 8 位置时，每层每行临时状态从 16 MiB 降至 320 KiB，验证从 184.21 增至 205.72 µs。 [调度测量](../../.runs/qwen36-research/round3/finish-aware1-run.log) · [临时状态与提交](../../.runs/qwen36-research/round3/bench-gdn-factors-fit.log)

工作区的预填充图增加了每次预填充前的依赖检查。独立 worker 直接从已分配的上下文缓冲区读取长度上限。身份 `c125e30a04586c24` 冷启动后完成冻结验收，1K 为 1476.9008 tok/s（+9.91%），16K 为 1197.8940 tok/s（+5.56%），TPOT 中位数为 8.8 和 10.4 ms。全量 804 项 CPU 测试、两项 910C 设备回归与 Pyright 均通过。 [冷启动验收](../../.runs/qwen36-research/rsi-round3-prefill-worktree-oGv4XP/acceptance.json) · [CPU 测试](../../.runs/qwen36-research/round3/pytest-prefill-blocks-worktree-fixed.txt) · [设备回归](../../.runs/qwen36-research/round3/pytest-prefill-blocks-worktree-npu.txt)

另一项实验在 6 个批量桶中按每批 64 个候选位置选择验证宽度，1、2、4、6、8、10 行依次验证 12、12、12、10、8、6 个位置。最大 10 行、32 个 GDN slot、773/774 个 KV 页的组合通过 24 项输出和 3 组前缀检查，正常 EOS 并发 3 与 10 共 36/36 个答案正确。64 请求首次筛选为 1258.66 / 1081.12 tok/s，暖机后复测为 1222.86 / 1105.62 tok/s。短组复测的 TPOT 中位数降至 7.13 ms，TTFT 升至 880.65 ms。 [批量配置与筛选](../../.runs/qwen36-research/round3/depth-budget2-run.log) · [短组复测](../../.runs/qwen36-research/round3/depth-budget2-repeat-short.json) · [长组复测](../../.runs/qwen36-research/round3/depth-budget2-repeat-long.json)

将单域每层的专家 MLP 捕获为独立回放图，共用静态输入和输出、复用临时图内存，在 128、256、512、1024 四个 token 桶上完成热加载，两卡计划内存各为 5,714,739,200 字节。64 请求筛选为 1384.68 / 1176.06 tok/s。 [整网记录](../../.runs/qwen36-research/round3/prefill-experts1-run.log)

## 单行请求交接与注意力图更新

在同一冷启动版本上热切换 GDN 预填充回放，各发 40 个互异的 1K 提示，固定并发 2、每请求生成 1 token。两卡分别在第三个单行预填充之后采七步，每种设置共 14 步。关闭和开启回放时，设备步内空档中位数分别为 52.94 和 19.02 ms，减少 64.1%。设备步跨度由 147.17 降至 116.79 ms，活跃计算由 94.33 变为 97.74 ms。两个 worker 各自的空档中位数从 55.75、50.42 降到 16.41、23.26 ms。并发 16、256 输出的端到端数据使用上节的冻结验收。 [逐步设备区间](../../.runs/qwen36-research/round3/prefill-component-gap-comparison.json)

使用已安装 CANN 的重复执行接口，把注意力层的形状和序列长度更新共用一次，逐层切换 Q、K、V 和输出地址。设备单测保留原 PyTorch 图任务组，覆盖 6 组不同行数、头数、验证宽度、全上下文和滑动窗口，每组切换三套输入地址并改变 KV 长度，输出逐元素相同。三层的一次更新在四种全上下文形状及两种其他掩码设置下，主机时间由 504–553 µs 降到 317–409 µs。 [PyTorch 捕获与 ACLNN 更新对照](../../.runs/qwen36-research/round3/bench-fia-repeat-mixed.log)

热加载后的真实层组大小为 2、3、10。冻结 AISBench 为 1463.6113 / 1211.6776 tok/s，相对第二轮基线 +8.92% / +6.78%，16K 缓存命中 89.84375%。回到原代码并在同一对卡重录满批 trace，每个 worker 各取 5 个稳态 8 行步。基线的步内空档中位数为 3.70 / 2.95 ms，共享更新为 2.60 / 2.32 ms。步间空档从 0.29 / 0.36 降至 0.23 / 0.18 ms，两个版本每步任务数均为 1294。72 条正常 EOS 输出全部匹配，另外 24 项基础输出和 3 组长前缀对照通过。 [冻结验收](../../.runs/qwen36-research/rsi-round3-fia-repeat1-QY0Z16/acceptance.json) · [两卡对照](../../.runs/qwen36-research/round3/fia-repeat-gap-comparison.json) · [并发 13 完整输出](../../.runs/qwen36-research/round3/fia-repeat1-eos-c13.json)

维持每行 8 个验证位置并增加 6 行和 7 行两个图桶，两卡各保留 7,807,696,896 字节。该配置通过输出与前缀检查，并发 16、64 请求筛选为 1430.96 / 1253.19 tok/s。 [细分行数筛选](../../.runs/qwen36-research/round3/prefill-fine-buckets1-run.log)

## 专家权重的存储方向与 GDN 验证

同一 INT8 专家权重交换最后两维后排成 NZ，在分组矩阵乘输入处用转置视图保留原逻辑形状。24 组门控和下投影的 BF16 输出逐元素相等，测试包含 64、128、256 个专家和均匀、偏斜两种路由。64 行、256 个专家的均匀路由下，gate/up 为 326.42 → 271.65 µs，down 为 164.34 → 120.50 µs。偏斜路由对应 81.79 → 79.67 µs 和 61.90 → 50.38 µs。17 行、64 个专家的均匀路由为 28.59 → 29.70 µs。 [两种存储方向逐形状比较](../../.runs/qwen36-research/round3/bench-expert-layout-epilogue-scalar.log)

GDN 试验把初始状态对整组查询和键的乘法移至矩阵单元，再逐位置计算状态增量。5 组形状覆盖 1–13 行和 3–9 个位置、填充行、强衰减、状态重定位与前缀写回。双份 FP16 分解的已提交状态最大绝对误差不超过 1.2e-7。8 行、8 位置的完整验证由 173.01 增至 589.42 µs，其中矩阵乘 76.82 µs，逐位置扫描 392.99 µs。 [逐形状误差与计时](../../.runs/qwen36-research/round3/bench-gdn-lowrank-verify.log)

冷启动转置专家权重，冻结 AISBench 为 1474.2713 / 1208.2327 tok/s。24 项输出检查、3 组长前缀、4 种并发下的 72 个正常 EOS 请求全部通过。满批 8 行的两个 worker 各取 5 步，专家 GMM 设备时间中位数从 11.89 / 12.37 ms 变为 12.84 / 11.89 ms，真实请求的路由会随生成内容变化。再改用累积专家数量后，冻结结果为 1471.2644 / 1179.3747 tok/s。 [转置布局正式结果](../../.runs/qwen36-research/rsi-round3-expert-transpose-zfva2d/acceptance.json) · [满批 GMM 对照](../../.runs/qwen36-research/round3/expert-transpose-kernel-comparison.json) · [累积数量正式结果](../../.runs/qwen36-research/rsi-round3-expert-cumulative-3T5H0B/acceptance.json)

## 按草稿置信度分配验证长度

从 5 段真实目标模型续写取 137 个位置，上下文为 225–16375 个 token。固定方案每行提议和验证 8 个位置。候选每行提议 16 个位置，然后按连续正确概率的乘积在各行前缀间分配相同的目标模型预算。随机重排同一批记录，8 行混合平均每行产出从 4.9842 升至 6.3015 个 token，已知正确前缀时的上限为 6.6138。1K 和 16K 样本分别从 5.3260 / 6.1198 升至 6.9115 / 7.7073。这里的重复分组共享上述 5 段续写，尚需服务吞吐复测。 [逐位置提议与目标对照](../../.runs/qwen36-research/round3/dflash-position-confidence.json) · [按批大小与内容分组](../../.runs/qwen36-research/round3/dflash-confidence-same-budget.json)

把 16 位置草稿接入三段 ACL Graph 后，在设备端计算各行置信度、验证宽度、压紧索引及其逆映射。目标模型的线性投影、MoE 和词表头只处理每行平均 8 个位置。第一版仍把 GDN 和目标注意力还原成 16 位置。168 组 CPU 布局覆盖 1–13 行，包含填充、概率并列和单位置预算。 [布局检查](../../.runs/qwen36-research/round3/check-confidence-packing.log)

冷启动时使用 32 个 GDN 槽位，调度器按每个活动请求 5 个槽位限流，实际每卡最多 6 行。冻结结果为 1083.7351 / 942.0423 tok/s。恢复每卡 64 个槽位，并将状态池比例从 0.80 调到 0.83 以维持相近的 KV 容量，候选可使用全部 8 行。冻结结果为 1290.4704 / 1108.6125 tok/s，TTFT 中位数从 1153.6 / 1257.1 降至 345.2 / 459.6 ms。每种配置都通过 24 项基础输出、3 组冷暖前缀以及并发 1、3、7、13 下的全部 72 条完整输出。 [32 槽位正式结果](../../.runs/qwen36-research/rsi-round3-confidence-block2-BhMJQn/acceptance.json) · [64 槽位正式结果](../../.runs/qwen36-research/rsi-round3-confidence-slots64-UwKdfA/acceptance.json)

每组另跑 48 请求并记录所有设备步和逐请求宽度。1K 两卡平均接受量为 6.16 和 6.20，先前固定 8 位置为 5.49 和 5.51。满 8 行步的设备时间从 38.51 / 38.63 增至 49.47 / 49.73 ms。16K 接受量为 6.24 和 6.17，满批时间从 41.72 / 41.27 增至 52.35 / 52.98 ms。 [变长逐步统计](../../.runs/qwen36-research/round3/confidence-padded-account-summary.json) · [固定宽度逐步统计](../../.runs/qwen36-research/round3/stages-account-summary.json)

变长 GDN 的卷积、递推、每个有效位置的状态以及选中位置和缓存边界的提交结果，在 1、3、8、13 行、3–5 抽头以及非整齐 KV 维度上与填充参考逐元素一致。直接循环在 13 行样本把递推由 68.38 降至 52.57 µs，8 行、最多 16 位置时却由 374.43 增至 394.30 µs。把 8 行划为最多 4、8、16 位置的掩码分支后同组为 456.84 µs。独立草稿归约以两遍扫描求 top-1 和归一化概率，6 个形状中的 token ID 全部精确匹配。120×248320 形状的计算从 488.59 降至 177.85 µs，该形状最大对数概率误差为 1.55e-6。 [变长状态验证](../../.runs/qwen36-research/round3/check-gdn-ragged-fit.log) · [分段掩码](../../.runs/qwen36-research/round3/check-gdn-ragged-unroll.log) · [评分归约](../../.runs/qwen36-research/round3/bench-confidence-kernels.log)

## 分组验证、预填充状态搬运和完整输出对照

按草稿置信度排序后，相同验证长度的行共同启动一次固定步数的 GDN kernel。8 行、最多 16 位置、平均 8 位置时，单层递推从 382.19 降至 258.72 µs。3 行样本由 48.67 增至 65.89 µs。四组物理算子对照中，输出、每个有效位置的保留状态和所提交的状态均逐元素相同。分组实现的冻结 1K / 16K 为 1400.8251 / 1185.3051 tok/s。24 项基础检查、3 组长前缀和 72 条变长贪心完整输出通过。另有 6 条固定种子请求，其中 2 条随机采样文本在串行和混合并发之间不同。 [算子结果](../../.runs/qwen36-research/round3/check-gdn-classes-split.log) · [冻结结果](../../.runs/qwen36-research/rsi-round3-confidence-groups-split1-g6l6UT/acceptance.json) · [固定种子对照](../../.runs/qwen36-research/round3/confidence-groups-split1-seeds.json)

预填充让 ChunkFwdH 直接使用 value-first 初值和终值。当前设备的独立 ChunkFwdO 仅接受 BNSD 输出和 key-first 中间状态，先转换中间状态再计算输出。固定输入的回放按实际槽位读取初值并写回终值，最后一个 GDN 层结束后一次保存各层的边界终值。在 31–1664 token、单行和多行不等长输入上，与原实现的输出、终值、块边界和池内容逐元素一致；四个捕获长度桶各替换三次槽位后仍然一致。冻结结果为 1495.1100 / 1196.2402 tok/s，TTFT 中位数 304.4 / 421.9 ms。 [布局支持范围](../../.runs/qwen36-research/round3/probe-prefill-layouts.log) · [数值和设备计时](../../.runs/qwen36-research/round3/check-prefill-supported.log) · [正式结果](../../.runs/qwen36-research/rsi-round3-prefill-supported1-S4S1j1/acceptance.json)

冻结集使用贪心、强制生成 256 个 token。按请求内容匹配后，工作区版本和第二轮基线的完整返回文本在 1K 有 24/128 条相同，16K 为 9/128。相同工作区源码在另一次运行中达到 1459.7888 / 1180.9600 tok/s，与其首次运行全文一致的条数为 84/128 和 8/128。另以 8 个真实提示在独立缓存盐下生成 80 个 token，当前代码串行两次均逐 token 一致，串行对混合并发有 4/8 条完整一致。在四个分叉位置捕获到不同的目标 logits，分叉前使用相同的 token 历史。 [与第二轮逐字比较](../../.runs/qwen36-research/round3/frozen-versus-accepted-contrast.json) · [同源码复测](../../.runs/qwen36-research/round3/frozen-same-source-contrast.json) · [目标 logits 对照](../../.runs/qwen36-research/round3/target-audit-comparison-current-serial.json)

第二轮已验收版本按其原始配置冷启动复测，1K / 16K 为 1340.7114 / 1143.7515 tok/s。同版本与其先前运行全文一致的条数为 60/128 和 9/128。逐 token 诊断中，8 个真实请求在两个版本各自的两次串行运行之间，以及在新旧版本的串行运行之间，完整 80-token 输出均一致；上一阶段自身串行与混合并发对照仅 2/8 全文相同。独立缓存盐下，把相同提示各放到不同卡、每卡仅一行，采集到的层输出一致。真正合为多行时，第一层 GDN 的输入投影和递推都会出现数值差异。 [上一阶段复测](../../.runs/qwen36-research/rsi-round3-baseline-repeat-xYZ4VM/acceptance.json) · [逐 token 与批次对照](../../.runs/qwen36-research/round3/target-audit-comparison-accepted-serial.json) · [分层数值](../../.runs/qwen36-research/round3/gdn-details-analysis.json)

同一套 1K、并发 2、每卡每步一行的预填充测量，每卡取 7 步。原单行图每步有 2497 个 device task，状态搬运候选为 2080 个。两卡活跃计算中位数由 97.88 / 97.73 ms 降至 92.40 / 92.40 ms，步内空档中位数由 16.4 / 23.3 ms 降至 5.0 / 9.8 ms。另一个实现把 slot 的行复制与状态矩阵的转置合为同一个 kernel，六组实际形状输出、最终状态和内部边界逐元素一致。 [原控制组](../../.runs/qwen36-research/round3/prefill-control-on-statistics.json) · [状态搬运 trace](../../.runs/qwen36-research/round3/prefill-supported-profile-statistics.json) · [融合转置验证](../../.runs/qwen36-research/round3/check-prefill-transpose.log)

请求路由保留前缀命中的优先级，在相同命中长度的候选卡中，用实测解码速率将剩余输出预算折算为预填充工作量。该调度候选冻结结果为 1475.2779 / 1214.1498 tok/s，TTFT 中位数 297.5 / 411.7 ms。并发 11 的额外回放使用 27 个请求、70–28096 输入 token 和不同输出上限，共产生 2876 个输出 token。 [冻结结果](../../.runs/qwen36-research/rsi-round3-decode-load1-b7GDoo/acceptance.json) · [变长回放](../../.runs/qwen36-research/round3/decode-load1-mixed-lengths.json)

## 预填充整图和前缀边界精度

融合转置的预填充版本在冻结 1K / 16K 上为 1482.2203 / 1245.2275 tok/s。加入负载路由、FIA 长度更新复用和单位置滑窗处理后为 1500.1579 / 1214.3288 tok/s。两组分别有 128 个匹配输入、32768 个输出 token，目标仍为 2687.4224 / 2269.5698 tok/s。组合候选通过 24 项基础输出、3 组长前缀和 72 条正常 EOS 对照。 [融合转置](../../.runs/qwen36-research/rsi-round3-prefill-transpose1-UoJ2pG/acceptance.json) · [组合候选](../../.runs/qwen36-research/rsi-round3-handoff-combined-m5JwrI/acceptance.json)

第一次整段预填充图在长前缀回放中遇到三角求解核设备错误。图持有每种布局的求解索引后，在主动替换元数据、释放临时对象和切换槽位的 12 次回放中，输出和状态池均与 eager 逐位相同。8 条真实提示各串行重复两次，全部 80-token 文本匹配。冻结整组为 1435.9555 / 1143.3915 tok/s，低于组合候选。 [设备错误](../../.runs/qwen36-research/round3/whole-prefill1-device-failure.txt) · [索引生命周期和物理回放](../../.runs/qwen36-research/round3/check-owned-solve.log) · [整图冻结结果](../../.runs/qwen36-research/rsi-round3-whole-prefill-owned-sGvLjH/acceptance.json)

用实际模型权重和第一层的实际归一化输入，Ascend 确定性级别 2 的输入投影在 1、7、32、64、513、1024、1664、2048 行上保持同一行的输出逐位一致。1024 行时为 174.96 µs。单独给 GDN 传入相同投影后，五组批量的重复行输出和终态逐位相同。在相同块边界，供应商算子返回的中间状态为 BF16，真实终态为 FP32。改用该 FP32 边界重放后半段，五组均与整段计算逐位相同。 [投影实测](../../.runs/qwen36-research/round3/projection-determinism.json) · [五组分段对照](../../.runs/qwen36-research/round3/gdn-batch-determinism.json)

工作区采用融合转置与单位置滑窗修复。冻结实测 1490.0193 / 1214.6643 tok/s，TTFT 中位数为 312.4 / 422.2 ms。六组实际 GDN 输入中，1024-token 单层设备时间由 976.00 降为 923.23 µs，374、519、162 三行共同处理时由 734.90 降为 684.36 µs。50 组状态复制覆盖非对齐尺寸、转置、步幅、别名与 BF16 到 FP32。所有输出与独立参考逐位相等。 [冻结验收](../../.runs/qwen36-research/rsi-round3-stage-final-Tf2C3E/acceptance.json) · [算子时间](../../.runs/qwen36-research/round3/check-prefill-native-layout-fast-isolated.log) · [布局覆盖](../../.runs/qwen36-research/round3/check-prefill-row-layouts-fast-isolated.log)

把已测的确定性级别 2 用于整个模型时，8 个提示在两次串行运行之间全部一致，串行与真正合批之间只有 1/8 全文相同。对于 8 条 16K 提示，把冷启动和命中 14720-token 前缀的完整 128-token 输出进行对照，确定性模式在并发 1 和 8 下各有 2/8 全文相同。工作区布局候选分别为 3/8 和 2/8。只在 GDN 实际跟踪的中间边界保存完整 FP32 终态时为 4/8 和 3/8。 [确定性模式](../../.runs/qwen36-research/round3/level2-target-contrast.log) · [工作区对照](../../.runs/qwen36-research/round3/stage-final-warm128.json) · [FP32 边界](../../.runs/qwen36-research/round3/fp32-prefix-warm128.json)

把每张卡的注意力和请求状态保留在本地，满批目标验证时跨卡分配专家。同一服务切换开关，开启后串行 12/12、并发 9/12，关闭后两者均为 12/12。48 个短请求、每请求 192 个输出时，开启为 1138.23 tok/s，关闭为 1364.33 tok/s。独立算子对照中的两卡权重视图覆盖 16 组，基础存储、整数矩阵乘和图回放结果均已核对。 [开启时输出](../../.runs/qwen36-research/round3/peer-on-rep-quality.json) · [关闭时输出](../../.runs/qwen36-research/round3/peer-off-rep-quality.json) · [权重分片验证](../../.runs/qwen36-research/round3/check-expert-slices.json)

## 整图空档、捕获开销与真实路由

在相同的单行 1K 预填充回放中，允许改变真实 KV 长度和页编号后，两个 worker 的步内空档中位数由 10.88 / 8.68 ms 降为 4.64 / 3.92 ms。活动时间由 91.70 / 90.68 ms 变为 88.60 / 87.84 ms。实际进入整图的冻结测试为 1466.7956 / 1170.1795 tok/s。再让整图共用内存池、为分页注意力复用工作区，并在布局至少重复四次后捕获，四种布局按不同顺序回放 16 次，设备输出逐位一致。每张卡分别捕获四种布局，首次捕获耗时 227.8–404.1 ms。冻结测试为 1450.5156 / 1168.9305 tok/s，24 项基础输出、3 项前缀对照、16 次真实提示串行回放及 72 条不同并发的正常 EOS 输出通过。 [原设备时间线](../../.runs/qwen36-research/round3/integrated-full-profile-statistics.json) · [动态整图时间线](../../.runs/qwen36-research/round3/dynamic-full-profile-statistics.json) · [共享工作区回放](../../.runs/qwen36-research/round3/check-pooled-attention.json) · [共享池冻结验收](../../.runs/qwen36-research/rsi-round3-pooled-prefill-8w7V6t/acceptance.json)

用目标模型第 0、18 层的真实权重及保存的输入，64 行触及 55–57 个专家。第一张卡的本地路由、两次专家矩阵乘及合并共耗时 223.39 / 230.12 µs，双卡分发与收集后为 271.06 / 270.37 µs。两张卡的这两个 64 行样本，最终加权输出与分别隔离三个被选专家后的结果均一致。其他行数仍有小量差异。相同物理卡上，单独把目标词表按输出列跨卡分配并只交换每行的最大值和编号，第一张卡 64 行贪心头由 927.17 降至 700.43 µs。该计时含通信，尚未计入整网收益。 [真实专家逐项对照](../../.runs/qwen36-research/round3/peer-real-mlp-r0.json) · [第二张卡对照](../../.runs/qwen36-research/round3/peer-real-mlp-r1.json) · [词表与密集投影](../../.runs/qwen36-research/round3/peer-dense-r0.json)

单查询、无滑窗的因果注意力在 BSND 布局上曾读到错误的 KV 位置。单查询位于历史末尾，可以访问全部有效 KV，工作区据此使用全可见掩码。强制和默认布局下共 18 项设备测试覆盖 eager、图回放及 KV 长度变化。 [物理设备回归](../../.runs/qwen36-research/round3/windowless-single-corrected.log)
