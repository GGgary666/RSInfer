# Qwen3.6-35B-A3B W8A8 · 双 910C 性能收尾

## 部署结论

保留 RSInfer 工作区的双副本、8 位置 DFlash、三段 ACL Graph 和 GDN 预填充状态融合转置。该实现覆盖非对齐状态、非连续张量、别名复制及单查询分页注意力。工作区与第一次入选运行的 348 个引擎文件逐文件 SHA-256 一致。基线 `26607fd8f2df58d6` 已通过上一阶段的 +50% 验收。本轮相对该基线的翻倍目标尚未达到。 [上一阶段基线](2026-11-27-qwen36-ascend-round2.md#50-正式验收) · [代码与权重校验清单](../../.runs/qwen36-research/closeout/source-manifest.json)

入选代码的两次运行身份为 `eac1453e53624dd4` 和 `fbee936d8579d15c`。引擎文件完全相同，启动配置中只有 HCCL 本地 rendezvous 文件路径随运行目录变化。下表以两次完整测量的算术平均计算部署收益。[首次](../../.runs/qwen36-research/rsi-round3-integrated-windowless-ha5eox/acceptance.json) · [复测](../../.runs/qwen36-research/rsi-round3-close-selected-gNFTRy/acceptance.json)

| 冻结输入 | 上阶段基线 tok/s | 首次 / 复测 tok/s | 两次均值 tok/s | 相对基线 | 翻倍目标 tok/s | 距目标 tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1K | 1343.71 | 1481.74 / 1487.44 | **1484.59** | **+10.48%** | 2687.42 | 1202.83 |
| 16K | 1134.78 | 1230.04 / 1171.48 | **1200.76** | **+5.81%** | 2269.57 | 1068.81 |

最后一次冷启动的 TTFT 中位数为 311.7 / 419.5 ms，TPOT 中位数为 8.8 / 10.3 ms，顺序均为 1K / 16K。 [本次运行原始汇总](../../.runs/qwen36-research/rsi-round3-close-selected-gNFTRy/summary.json)

## 三个候选的复测

收尾前有 28 份满足相同验收口径的完整记录。按 1K、16K 相对基线倍率的等权几何平均筛出前三个候选，在同一对卡上依次冷启动，各追加一轮。早期融合转置的首次成绩来自热更新，入选工作区版的两轮均为冷启动。入选时同时要求变长请求和通用算子回归通过。两次运行不足以区分小幅吞吐差异。 [全部 31 轮及逐项核对](../../.runs/qwen36-research/closeout/results.json)

| 方案 | 首次 1K / 16K tok/s | 复测 1K / 16K tok/s | 两轮均值的等权综合提升 | 原始数据 |
| --- | ---: | ---: | ---: | --- |
| **入选工作区版** | 1481.74 / 1230.04 | 1487.44 / 1171.48 | +8.12% | [首次](../../.runs/qwen36-research/rsi-round3-integrated-windowless-ha5eox/acceptance.json) · [复测](../../.runs/qwen36-research/rsi-round3-close-selected-gNFTRy/acceptance.json) |
| 早期融合转置 | 1482.22 / 1245.23 | 1458.43 / 1218.67 | +8.99% | [首次](../../.runs/qwen36-research/rsi-round3-prefill-transpose1-UoJ2pG/acceptance.json) · [复测](../../.runs/qwen36-research/rsi-round3-close-transpose-qnMDE3/acceptance.json) |
| 融合转置、负载路由、FIA 长度更新复用 | 1500.16 / 1214.33 | 1464.10 / 1223.03 | +8.84% | [首次](../../.runs/qwen36-research/rsi-round3-handoff-combined-m5JwrI/acceptance.json) · [复测](../../.runs/qwen36-research/rsi-round3-close-combined-C8inhx/acceptance.json) |

单项峰值为 1K **1500.16 tok/s** 和 16K **1245.23 tok/s**。[1K 峰值运行](../../.runs/qwen36-research/rsi-round3-handoff-combined-m5JwrI/acceptance.json) · [16K 峰值运行](../../.runs/qwen36-research/rsi-round3-prefill-transpose1-UoJ2pG/acceptance.json)

按两轮均值的等权吞吐排序，早期融合转置为 +8.99%，组合候选为 +8.84%，工作区版为 +8.12%。两个早期候选共用相同的状态复制 kernel，在 1 个 head、17 × 5 的普通到转置布局对照中出现了错误。入选实现对非对齐、别名和非连续存储选择正确的复制路径，同时保留 Qwen 对齐布局的快速内核。 [旧版实测错误](../../.runs/qwen36-research/round3/check-prefill-row-layouts.log) · [入选实现 50 项对照](../../.runs/qwen36-research/round3/check-prefill-row-layouts-fast-isolated.log)

## 保留的优化路径

| 位置 | 部署实现 | 实测依据 |
| --- | --- | --- |
| 请求交接 | 每个 die 运行独立副本。已有解码时按占用情况安排预填充，可经 HCCL 把公共前缀的 KV 页和 GDN 检查点复制给另一副本。按变动上传页表，复用批次元数据，用 pinned memory 和事件交接。 | 16K 每请求命中 14720 个 token，整组命中率 89.84375%。早期 14720-token 跨卡复制耗时 22–35 ms。[调度与复制测量](2026-11-27-qwen36-ascend-round2.md) |
| 草稿与图间空档 | 并行提议 7 个 token，由原 W8A8 目标模型验证 8 个位置。草稿前段、后段、目标模型依次回放，在前一段计算期间更新后一段的真实 KV 长度。 | 双图到三段图的满批对照中，两个 worker 的步间空档从 0.225 / 0.210 ms 降到 0.206 / 0.175 ms，步内空档从 2.54 / 2.69 ms 变为 2.80 / 2.07 ms。每个数取对应 trace 的 5 个稳态步中位数。[设备时间线](../../.runs/qwen36-research/round3/draft-stages-gap-comparison.json) |
| 预填充与 GDN | 单行 GDN 按 token 数选择可容纳的二次幂图桶，超过上限或多行输入走相应的预填充路径。融合选中状态行的复制与转置，所有层的行末跟踪状态在最后一个 GDN 层后一起写回。 | 同一代码热切换单行图回放，1K 单行步内空档中位数 52.94 → 19.02 ms。再优化状态搬运后，单层 1024 token 从 976.00 降至 923.23 µs，三行 374 / 519 / 162 token 从 734.90 降至 684.36 µs。[空档对照](../../.runs/qwen36-research/round3/prefill-component-gap-comparison.json) · [六组设备耗时](../../.runs/qwen36-research/round3/check-prefill-native-layout-fast-isolated.log) |
| 分页注意力与状态边界 | 9–16 位置的短扩展使用逐行长度的 BSND 布局。单查询无滑窗可访问整行有效历史，单查询滑窗用前置占位对齐末端。对非对齐、别名或非常规步幅的状态复制采用支持相应布局的实现。 | 18 项注意力设备回归覆盖默认与强制 BSND、eager 与图回放、KV 长度变化。另有 50 组状态复制对照逐位一致。[注意力回归](../../.runs/qwen36-research/round3/windowless-single-corrected.log) · [状态回归](../../.runs/qwen36-research/round3/check-prefill-row-layouts-fast-isolated.log) |

## 热点与试验取舍

- **专家矩阵乘仍占主要时间。** 一个满批解码 trace 的同一 worker 上，40 层 gate/up 和 down 分组矩阵乘每步分别累计 7.70 和 4.24 ms，密集矩阵乘 6.76 ms，30 层 GDN 验证递推 5.67 ms。真实权重和激活上的两层 64 行样本分别触及 55–57 个专家，本地执行为 223–230 µs，跨卡分发并合并为约 270 µs。启用跨卡专家的服务曾在 12 项并发输出中答错 3 项，部署采用本地专家。 [满批设备计数](../../.runs/qwen36-research/round3/kernel-pipeline-metrics.json) · [实际路由与计时](../../.runs/qwen36-research/round3/peer-real-mlp-r0.json) · [并发输出](../../.runs/qwen36-research/round3/peer-on-rep-quality.json)
- **预填充整图的收益取决于布局复用次数。** 动态整图把单行 1K 两卡步内空档从 10.88 / 8.68 ms 降至 4.64 / 3.92 ms。共享图池后，每种新布局首次捕获仍需 228–404 ms，完整冻结组为 1450.52 / 1168.93 tok/s。部署保留单行 GDN 子图。 [设备对照](../../.runs/qwen36-research/round3/dynamic-full-profile-statistics.json) · [冻结结果](../../.runs/qwen36-research/rsi-round3-pooled-prefill-8w7V6t/acceptance.json)
- **GDN 继续按已接受位置提交 FP32 状态。** 把上一步提交合入下一步验证，在 5 组尺寸、每组 5 次连续解码、换行、前缀可见及槽位复用下输出和终态逐位相同。8 行 × 8 位置时，整态接续的单层时间由 196.12 增至 227.57 µs。另一项试验让 MoE 跳过填充行，在第 0 层、8 行桶中实际 7 行时为 256.34 → 279.50 µs，实际 1 行时为 256.34 → 218.52 µs。现有图桶已为 1 行和 4 行提供专门回放。 [GDN 跨步对照](../../.runs/qwen36-research/round3/bench-deferred-verify.json) · [真实专家填充对照](../../.runs/qwen36-research/round3/bench-masked-experts.json)
- **推测宽度固定为 8。** 按置信度把 16 位置草稿压到平均 8 个目标验证位置，单独的提案回放提高了每步接受数。分组递推集成后的完整冻结测试为 1400.83 / 1185.31 tok/s。 [按内容分组的接受量](../../.runs/qwen36-research/round3/dflash-confidence-same-budget.json) · [整网结果](../../.runs/qwen36-research/rsi-round3-confidence-groups-split1-g6l6UT/acceptance.json)

## 输出验证

- **基础及变长输出。** 入选版本两轮各通过串行、并发各 12 项基础生成检查，3 条 16K 提示的冷暖 32-token 文本逐字一致。并发 1、3、7、13 各回放 18 条正常 EOS 请求，输入 70–26225 token，两轮均为 72/72 精确匹配。4 条短提示和 4 条长提示各独立串行跑两次，16/16 个 80-token 文本与参考一致。 [基础检查](../../.runs/qwen36-research/round3/close-selected-quality.json) · [32-token 前缀](../../.runs/qwen36-research/round3/close-selected-prefix.json) · [变长 EOS 与汇总](../../.runs/qwen36-research/closeout/results.json) · [80-token 串行复验](../../.runs/qwen36-research/round3/close-selected-canonical-serial.json)
- **长续写一致性仍有限。** 在 8 条真实 16K 提示上，把冷跑和命中 14720 个前缀 token 的 128-token 贪心续写逐字比较，并发 1 和 8 分别为 3/8 和 2/8 全文相同。相同入选代码两次跑完整冻结组时，强制 256-token 文本在 1K / 16K 分别有 75/128、6/128 全文相同。上阶段基线自身复跑为 60/128、9/128。吞吐测试检查每个请求的输入和输出长度。这些文本指标衡量复现性。 [128-token 冷暖全文](../../.runs/qwen36-research/round3/close-selected-warm128.json) · [同源全文核对](../../.runs/qwen36-research/closeout/results.json)
- **工程回归。** Pyright 为 0 错误。全量并行 CPU 测试 804/805 通过，一项双主机启动用例因模拟 host-b 在 20 秒内未注册而超时。该项独立复跑通过，整个对应模块串行复跑 14/14 通过。物理设备上另有 5 项 GDN 预填充回归与 18 项分页注意力回归通过。 [静态检查](../../.runs/qwen36-research/round3/pyright-integrated-windowless.log) · [全量 CPU](../../.runs/qwen36-research/round3/pytest-integrated-windowless-all.log) · [模块复跑](../../.runs/qwen36-research/round3/pytest-closeout-cluster-module.log) · [GDN 设备回归](../../.runs/qwen36-research/round3/stage-final-gdn-gpu.log) · [注意力设备回归](../../.runs/qwen36-research/round3/windowless-single-corrected.log)

## 复现

同机物理 die 2、3 映射为容器内逻辑设备 0、1，DP2 × TP1，每卡 8 行、64 个状态槽。上下文上限 32768，预填充块上限 4096，GDN 单行图上限 1024，解码图桶为 1 / 2 / 4 / 8，总图预算每卡 6 GiB。实测软件为 CANN 9.2.1、Python 3.12.16、Torch 2.10.0、TorchNPU 2.10.0.post7、Triton Ascend 3.6.0.post2、Transformers 5.14.1。收尾时，选定版本在本机 8000 端口健康运行，两个 worker 均就绪。 [最终服务状态](../../.runs/qwen36-research/closeout/engine-after.json) · [配置](../../.runs/qwen36-research/closeout/config.json) · [拓扑](../../.runs/qwen36-research/closeout/topology.json) · [引擎与部署脚本快照](../../.runs/qwen36-research/closeout/rsinfer-qwen36-source.tar.gz)

要恢复归档源代码，将压缩包解到一个空目录，在下方启动命令中使用该目录下的部署脚本，并将 `--source` 指向该目录。压缩包内的 `engine-manifest.json` 列出了 348 个文件的校验值。

在本机 RSInfer 仓库目录，空闲的 8000 端口可按以下配置冷启动。目标权重见 `MODEL`，DFlash 的两个原始文件已在实验目录按 SHA-256 校验持久化。保留 CANN 环境脚本设置的 Python 路径。 [草稿校验值与冻结输入摘要](../../.runs/qwen36-research/closeout/source-manifest.json)

```bash
source /usr/local/Ascend/cann/set_env.sh
export ASCEND_VISIBLE_DEVICES=2,3 TORCH_DEVICE_BACKEND_AUTOLOAD=0
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_PROC_BIND=false TOKENIZERS_PARALLELISM=false
RSI_PY=/tmp/rsinfer-qwen36-runtime/bin/python
MODEL=/local/models/Qwen3.6-35B-A3B-w8a8
DRAFT="$PWD/.runs/qwen36-research/closeout/dflash"
RSI_RUN=$(mktemp -d /tmp/rsinfer-qwen36-repro-XXXXXX)
"$RSI_PY" deploy/rsinfer.py serve "$MODEL" --source "$PWD" \
  --device npu --npus 0,1 --max-context 32768 --max-rows 8 --max-slots 64 \
  --token-budget 8192 --set policy.max_chunk_tokens=4096 --mem-fraction 0.80 \
  --acl-graph required --graph-buckets 1 2 4 8 --graph-memory-bytes 6442450944 \
  --speculative-algorithm NEXTN --speculative-num-steps 7 --speculative-num-draft-tokens 8 \
  --qwen-dflash-model "$DRAFT" --overlap --qwen-moe-dp-size 2 --qwen-moe-prefix-peer \
  --set sched.balance_prefill=true --set sched.prefill_interval=3 \
  --set plan.gdn_prefill_graph_tokens=1024 --set sched.prefill_occupancy_target=6 \
  --set sched.prefill_coalesce_s=0.015 --port 8000 --run "$RSI_RUN" --detach
"$RSI_PY" deploy/rsinfer.py status --run "$RSI_RUN" --json
```

1K 采用无公共前缀的 128 条提示。16K 先以同一缓存盐执行一次 1-token 暖机，再执行 128 条共享前缀的提示。每次完整复测更换缓存盐。两组并发均为 16，流式请求使用温度 0 并关闭 thinking，每条强制生成 256 个 token，各计 32768 个输出。验收程序逐条检查成功、实际输入和输出长度，并比较请求正文 SHA-256 多重集合。另用自然 EOS 请求检查输出内容。 [冻结 AISBench 驱动](../../.runs/qwen36-research/bench-frozen.sh) · [验收计算](../../.runs/qwen36-research/round3/verify-doubling.py)

```bash
bash .runs/qwen36-research/round3/measure-frozen-eos.sh "repro-$(date +%s)"
```

驱动将本次运行目录写入 `.runs/qwen36-research/round3/<标签>-aisbench.txt`。该目录中的 `summary.json` 保存延迟和吞吐，`acceptance.json` 保存逐组输入核对和翻倍阈值判定。自然 EOS 输出保存在 `round3/<标签>-eos-c*.json`。

完整过程按时间保留了成功和失败的候选、算子样本、冻结结果与设备 trace。 [原生接入](2026-11-27-qwen36-ascend.md) · [上一阶段 +50%](2026-11-27-qwen36-ascend-round2.md) · [本阶段逐轮记录](2026-11-27-qwen36-ascend-round3.md)
