# Qwen3.6-35B-A3B-W8A8 Ascend 910C 第八轮（纯原模型 + 原生 MTP）TP2+EP2 深度 RSI 优化报告

本轮根据用户要求，保留真 **TP2 + EP2（`--qwen-moe-dp-size 1`、单调度域）** 架构，**彻底移除 `--qwen-dflash-model`** 与 DFlash 辅助权重，启用 Checkpoint 原生单层 MTP（`--speculative-algorithm eagle`、`mtp_num_hidden_layers=1`、`mtp_use_dedicated_embeddings=False`），打通 Native MTP 在 TP2+EP2 下的权重切分、排查并根治 `commit_stream` 跨流 `507035` 向量核访存故障，并完成 `4` 轮完整 RSI 优化迭代（Baseline -> Cycle 1 -> Cycle 2 深度寻优与修复 -> Cycle 3 微基准未达门槛舍弃 -> Cycle 4 调度重排与终版验收）。

在最终干净生产实例 `/tmp/rsinfer-qwen36-tp2-mtp-final`（身份 **`09164e73d0afbd50`**，端口 `8000`）上取得以下实测表现：
- **128K 无等待真实代码 AgentX（`batch_size=16, duration=120s`）**：
  - 终版配置（`S*=2, D*=3`、`sched.prefill_interval=5`、`sched.prefill_heavy_hold=1`）在 Cycle 4b 实测系统总输出吞吐达 **`580.95 tok/s`**（`124` 请求、`0` 错），在终版干净实例复用验证中达 **`561.12 tok/s`**（`119` 请求、`0` 错），较 Round 8 Native MTP 初始基线（`547.73 tok/s`）稳步提升，较 **vLLM TP2+EP2 基线（`371.80 tok/s`）领先 +50.9%～+56.3%**，较 **Round 6 DFlash（`501.65 tok/s`）与 Round 7 DFlash（`518.71 tok/s`）领先 +8.2%～+12.0%**。
  - **TTFT P50 = `3,529.6 ms` / Avg = `12,807.4 ms`**（vLLM `30,431.8 / 33,667.1 ms`，P50 缩短 **8.62×**）；**ITL P50 = `24.08 ms` / Avg = `25.71 ms`**（Cycle 4b 达 `23.57 / 25.49 ms`，vLLM `35.18 / 38.70 ms`）；单用户吞吐 **P50 = `41.53 tok/s` / Avg = `42.29 tok/s`**（vLLM `28.43 / 28.08 tok/s`）；Warmup 耗时 **`75.48s`**（vLLM `135.95s`）。
- **1K Short & 16K Long 冻结 AISBench（`128` 请求 × `256` 输出，并发 `16`）**：
  - Final 实例在 AgentX 后连续两次实测：**1K Short = `1,081.26 / 1,069.62 tok/s`**（+75.97% / +74.07% vs vLLM `614.47 tok/s`，`TPOT med = 13.6 / 13.7 ms`），**16K Long = `967.64 / 974.11 tok/s`**（+60.23% / +61.30% vs vLLM `603.90 tok/s`，`TPOT med = 14.7 / 14.7 ms`，Prefix Cache 命中率 **`89.84%`**）。
  - Cycle 2b/4c 同架构探索峰值：默认调度 `S=2, D=3` 达 `1,121.73 / 962.48 tok/s`；平衡调度 `prefill_interval=5, heavy_hold=2` 达 **`1,174.40 / 980.45 tok/s`**。

---

## 一、环境与最终生产实例信息

- **模型与部署**：`/local/models/Qwen3.6-35B-A3B-w8a8`（Checkpoint 原生单层 MTP：`785` 个 `mtp.*` 权重键），运行目录 `/tmp/rsinfer-qwen36-tp2-mtp-final`，服务地址 `http://127.0.0.1:8000`（control `tcp://127.0.0.1:35251`）。
- **引擎身份与进程**：`identity = 09164e73d0afbd50`（`health = ok`, `busy = false`, PIDs `1632321 / 1632378 / 1632385 / 1632386`）。
- **显存与状态容量**：
  - `core.state.holder`：每卡 `33.62 GiB` 状态池 —— `gdn.slots = 256`（`7.68 GiB`），`kv.paged = 19,317` 页 / rank 0（`25.94 GiB`，**`2,472,576` tokens/卡**）与 `19,322` 页 / rank 1（`25.95 GiB`）。
  - `npu-smi info`（全量压测完成后）：Chip 0 `60710 / 65536 MB`（进程 `1632385` 占 `57603 MB`，`35°C`），Chip 1 `60433 / 65536 MB`（进程 `1632386` 占 `57603 MB`，`33°C`）。
- **核心启动配置**（见 [serve-tp2-mtp.sh](file:///home/apulis-dev/userdata/gg/RSInfer/.runs/qwen36-research/round8/serve-tp2-mtp.sh)）：
  - 并行：`--npus 0,1 --qwen-moe-dp-size 1`（真 TP2+EP2 单调度域）、`HCCL_BUFFSIZE=1024`、`HCCL_OP_EXPANSION_MODE=AIV`、`HCCL_DETERMINISTIC=true`。
  - 投机与图：`--speculative-algorithm eagle --speculative-num-steps 2 --speculative-eagle-topk 1 --speculative-num-draft-tokens 3 --max-context 131072 --max-rows 16 --token-budget 8192 --overlap --acl-graph required --graph-buckets 1 2 4 6 8 12 16 --mem-fraction 0.85 --max-slots 256`。
  - 调度与状态：`policy.max_chunk_tokens=4096`、`sched.prefill_interval=5`、`sched.prefill_heavy_hold=1`、`sched.prefill_coalesce_s=0.015`、`sched.prefill_occupancy_target=12`、`frontend.max_tokens=32768`、`plan.gdn_prefill_graph_tokens=1024`、`alloc.mamba_max_states_per_path=1`、`alloc.mamba_track_interval=2048`。

---

## 二、Native MTP TP2+EP2 接入、`507035` 根因修复与 RSI 迭代全记录

### 1. Phase 0：TP2+EP2 原生 MTP 权重切分与基线建立
原模型权重已内嵌 `mtp.*` 单层草稿头（与目标层共享词嵌入和 `lm_head`），本轮在 [moe.py](file:///home/apulis-dev/userdata/gg/RSInfer/engine/models/qwen38/moe.py#L241-L267) 补齐 TP2 切分逻辑（并保持 `tp_size == 1` 回退兼容 [test_qwen38.py](file:///home/apulis-dev/userdata/gg/RSInfer/tests/units/models/test_qwen38.py) 的 int8 `npu_format_cast` 单测约束）：
- `MoeWeights.mtp`：`qkv_proj` 按 `(q_width, local_kv_size, local_kv_size)` 分片加载；`tp_size > 1` 时 `o_proj` 通过 `plain_nz` 转为 `FRACTAL_NZ`；向 `self.moe(...)` 传入 `tp_size, tp_rank` 实现 MTP MoE 的 EP2 专家分片。
- `MoeCausalLM.self_attention`：在 [moe.py:539](file:///home/apulis-dev/userdata/gg/RSInfer/engine/models/qwen38/moe.py#L539) 对齐 `layer_id == self.draft_layer` 时的 `mtp.layers.0.o_proj.weight` `FRACTAL_NZ` 分支检查。
- 基线（`S=3, D=4`, `identity=33caa8f1067fa2f3`）120s AgentX 即达 **`547.73 tok/s`**（`112` 请求、`0` 错），直接超越 Round 6/7 DFlash（`501.65 / 518.71 tok/s`）。主要原因在于卸载 `2.4 GB` DFlash 权重与 5 个草稿 KV 层后，每卡 `kv.paged` 扩容至 `19,304–19,317` 页（`~2.47M` tokens），Prefill/Decode 显存周转更充裕且草稿前向缩减为单层。

### 2. Cycle 1–4 优化与验证表（保留与舍弃全记录）

| 轮次 | 改动内容与文件 | 128K AgentX (`tok/s` / `reqs` / `errs` / `ITL P50`) | 1K Short / 16K Long (`tok/s`) | 决策与根因结论 |
| :--- | :--- | :---: | :---: | :--- |
| **Base (`S=3, D=4`)** | Native MTP TP2+EP2 接线，无额外算子改动 | `547.73` / `112` / `0` / `23.36 ms` | `759.14` (冷 JIT) / `910.06` | **基线**：`37.57 ms/步`（`span=36.88 ms`） |
| **Cycle 1** | [moe_triton.py:98](file:///home/apulis-dev/userdata/gg/RSInfer/engine/models/qwen38/moe_triton.py#L98) 阈值 `1024 -> 32`；[moe.py](file:///home/apulis-dev/userdata/gg/RSInfer/engine/models/qwen38/moe.py#L249-L266) 将 `mtp.fc` / `mtp.layers.0.qkv_proj` 转 `FRACTAL_NZ`；[unit.py:338](file:///home/apulis-dev/userdata/gg/RSInfer/engine/models/qwen38/unit.py#L338) 新增 `_mtp_fc` | `—` (`c1b` 试 `plus1` 降为 `533.88`) | `1,102.74` / `941.30` | **保留算子优化，回退 `plus1`**：微基准 `mtp.fc` NZ `0.0170->0.0147 ms`、`qkv` NZ `0.0173->0.0141 ms`、`add_sigmoid_mul M>=32` `1.66->1.52 ms`；`mtp.shared` NZ (`0.1398 vs 0.1362 ms`) 与分片 `_draft_logits` (`0.276/0.353 vs 0.150 ms`) 均未采用 |
| **Cycle 2a (`D=4,3,2`)** | 深度扫描（`commit_stream` 修复前） | `D=4: 556.88` (1 错) · `D=3: 558.13` (`0` 错) · `D=2` step 5462 触发 `507035` | `1,110.45 / 945.61` (`D=4`) · `756.52 / 923.51` (`D=3`) | **定位并修复故障**：plog 确认 `507035` 均出自 `stream_id=35`（`self.commit_stream`）的 `_commit` 跨流内存复用/并发冲突 |
| **Cycle 2b (`spec.py` 修复 + 深度锁优)** | [spec.py:231-280](file:///home/apulis-dev/userdata/gg/RSInfer/engine/executors/pytorch/spec.py#L231-L280)：`not block` 时直接在当前流执行 `self.plans.commit(steps, kept)` 并复用 `steps = accept - 1` | **`D=3: 566.91`** (`121` / **`0`** / **`23.21 ms`**)<br>`D=4: 550.21` (`113` / `0` / `24.12 ms`)<br>`D=2: 543.08` (`119` / `0` / `23.77 ms`) | **`1,121.73 / 962.48`** (`D=3`)<br>`1,098.67 / 962.22` (`D=4`) | **保留并锁定 `(S*=2, D*=3)`**：彻底消灭 `507035` 与 `aclnnSubs` 跨流阻塞，`D=3` 在 AgentX 与双 AISBench 上全胜 `D=2` 与 `D=4` |
| **Cycle 3 (`sampling.py`)** | [bench_c3_sample.py](file:///home/apulis-dev/userdata/gg/RSInfer/.runs/qwen36-research/round8/bench_c3_sample.py) 与 [bench_c3_sample_v2.py](file:///home/apulis-dev/userdata/gg/RSInfer/.runs/qwen36-research/round8/bench_c3_sample_v2.py) | 未改动在线服务 | 未改动 | **未修改 `sampling.py`**：Triton 逐行归约 `8.17 ms` 慢于 CANN `1.54 ms`（`blk=8192` UB 溢出）；混合 `slice_only` 仅省 `0.087 ms/步`（`1.448->1.361 ms`），未达 `>= 0.25 ms` 门限 |
| **Cycle 4 (调度与容量)** | Config A (`mem=0.88, slots=384`)<br>Config B (`prefill_interval=5, heavy_hold=1`)<br>Config C (`prefill_interval=5, heavy_hold=2`) | Config A: `529.23` (`112` / `0`)<br>**Config B: `580.95` (`124` / `0` / `23.57 ms`)**<br>Config C: `561.47` (`120` / `0` / `22.54 ms`) | Config B: `1,116.17 / 905.24`<br>Config C: `1,174.40 / 980.45` | **保留 Config B**：`prefill_interval=5, heavy_hold=1` 最优平衡 128K AgentX 混合请求，较默认调度再提 `+14.04 tok/s`（`TTFT Avg 12,158 -> 11,791 ms`）；Config A 因扩大 GDN 槽挤占并发收益而舍弃 |
| **Final 干净验收** | `/tmp/rsinfer-qwen36-tp2-mtp-final`（`09164e73d0afbd50`）复测 | **`561.12`**（`119` / **`0`** / **`24.08 ms`**，`TTFT P50=3,529.6 ms`） | Run1: **`1,081.26 / 967.64`**<br>Run2: **`1,069.62 / 974.11`** | **终版归档**：0 错误通过全部门禁与长稳压测 |

### 3. `507035` 跨流异常根因解析（已彻底清除）
在 Cycle 2a（`mtp_c1_d4` step 3850 与 `mtp_c2_d2` step 5462）两次出现相同硬件报错：Rank 1 `stream_id=35`（`self.commit_stream`）上 `_commit` 核触发 `CheckSmmuFault` / `MTE accesses an invalid GM address`（`errcode=0x800000`, `subErrType=4`）。复核 [gdn_verify.py:442-466](file:///home/apulis-dev/userdata/gg/RSInfer/engine/kernels/ascend/gdn_verify.py#L442-L466) 下标完全合法，根因在于 [spec.py:235-247](file:///home/apulis-dev/userdata/gg/RSInfer/engine/executors/pytorch/spec.py#L235-L247) 当 `not block`（Native MTP）时未保留 `_commit_keepalive` 引用且将 `_commit` 放入 `stream_35` 与主计算流 `stream_0`（ACLGraph `draft_extend` + HCCL AIV）并发执行后又立即 `wait_stream`（反而还造成 `aclnnSubs` 阻塞 `0.876 ms/步`）。修改为 `if npu is None or not block:` 直接在当前流顺序执行 `self.plans.commit(steps, kept)` 后，`D=2/3/4`、Cycle 4 及 Final 全部压测 **0 错误**。

---

## 三、优化前后 NPU Profiler 硬件轨迹对比

通过无侵入临时探针脚本 [run_final_profile.py](file:///home/apulis-dev/userdata/gg/RSInfer/.runs/qwen36-research/round8/run_final_profile.py) 在隔离拷贝目录 `/tmp/rsinfer-qwen36-r8-probe` 中启用 `torch_npu.profiler`（Level1 + `PipeUtilization`）抓包后即时还原，确保源码 `0` 残留 `# PROBE`。原始解析数据见 [profile-base-summary.json](file:///home/apulis-dev/userdata/gg/RSInfer/.runs/qwen36-research/round8/profile-base-summary.json) 与 [profile-final-summary.json](file:///home/apulis-dev/userdata/gg/RSInfer/.runs/qwen36-research/round8/profile-final-summary.json)。

### 1. 80K 满批解码对比（`bs=16, pos≈81.7K`，5 个稳态步均值，Rank 0）
- **单步总核累计耗时**：`37.565 ms/步`（`S=3, D=4` 基线）-> **`31.071 ms/步`**（终版 `S*=2, D*=3`，**-17.3%**，任务数由 `1,544` 降至 `1,376` 个/步）。
- **单步端到端设备 Span / Busy / Gap**：`36.884 ms / 32.833 ms / 3.908 ms` -> **`32.416 ms / 28.787 ms / 3.710 ms`**（Rank 1 同步降至 `32.351 / 28.735 / 3.665 ms`，Span 缩短 **`-12.1%`**）。

| 算子 / 类别 | 基线耗时 (`D=4`, 调用) | 终版耗时 (`D=3`, 调用) | 变化说明 |
| :--- | ---: | ---: | :--- |
| `FusedInferAttentionScoreV3` | `7.750 ms`（`13x`, 20.6%） | **`6.466 ms`**（`12x`, 20.8%） | `-1.284 ms`（减少 1 个验证 token 与 MTP 步长） |
| `GroupedMatmulWeightNz` | `6.558 ms`（`86x`, 17.5%） | **`5.889 ms`**（`84x`, 19.0%） | `-0.669 ms`（减少 2 次 MTP 专家调用 + 较小批矩阵） |
| `AivKernel`（`hcom_allReduce` 等） | `3.127 ms`（`89x`） | `4.121 ms`（`173x`） | 按新轨迹合并全部 `hcom_*` 子核统计 |
| `MatMulV2`（NZ + ND） | `2.331 ms`（`171x`） | **`2.069 ms`**（`164x`） | `-0.262 ms`（`mtp.fc` / `qkv_proj` 转 NZ + 步数缩减） |
| `_commit_factors_pkt` | `1.008 ms`（`1x`） | **`0.965 ms`**（`1x`） | `-0.043 ms` |
| `aclnnSubs_SubAiCore_Sub` | `0.876 ms`（`4x`） | **已消除（0 ms）** | 单流顺序 `commit` 后跨流阻塞消失 |
| `MoeGatingTopK` + `MoeInitRoutingV3` | `1.602 ms`（`43+43x`） | `1.817 ms`（`42+42x`） | 稳定占约 `5.8%` |
| `QuantBatchMatmulV3`（`lm_head`） | `0.733 ms`（`13x`） | **`0.558 ms`**（`12x`） | `-0.175 ms` |
| GDN Verify（`BMM` + `gram` + `scan` + `conv`） | `~2.32 ms`（各 `30x`） | `~2.22 ms`（各 `30x`） | 保持低耗时且含在单流图外 |

### 2. 80K 预填充分解（终版 `T=4096` 单 Chunk `189.44 ms` / 基线 `T=8192` 步 `321.12 ms`，Rank 0）
终版探针捕获到 `ntok=4096` 的 Prefill Chunk（Rank 0 累计 `189.440 ms` / Rank 1 `209.662 ms`）：核心热点仍为 `ChunkFwdH`（`27.604 ms`, 14.6%）、`GroupedMatmulWeightNz`（`19.626 ms`, 10.4%）、`AivKernel` + `allreduceAicpuKernel`（`18.923 + 15.810 ms`）、`MoeInitRoutingV3`（`14.001 ms`）、`MatMulV3`（`11.725 ms`）、`_merge_16x16_to_64x64_bnsd_kernel`（`9.717 ms`）与 `FusedInferAttentionScoreV3`（`4.566 ms`, `11x`）。

---

## 四、全量对比、多轮演化对照与自动化门禁验收

### 1. 跨版本与基线横评（128K 无等待真实代码 AgentX，`bs=16, duration=120s`）

| 指标 | vLLM TP2+EP2 基线 | RSInfer R6 DFlash 终版 | RSInfer R7 DFlash 最佳 | RSInfer R8 Native MTP 基线 (`D=4`) | RSInfer R8 Cycle 4b (Config B) | **RSInfer R8 Final (`09164e73d0afbd50`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **系统总输出吞吐 (`tok/s`)** | `371.80` | `501.65` | `518.71` (`c3_d6`) | `547.73` | **`580.95`** | **`561.12`** |
| **相对 vLLM 基线提升** | — | `+34.9%` | `+39.5%` | `+47.3%` | **`+56.3%`** | **`+50.9%`** |
| **完成 / 错误请求数** | `63` / `0` | `104` / `0` | `110` / `0` | `112` / `0` | **`124`** / **`0`** | **`119`** / **`0`** |
| **总输入 / 总输出 tokens** | `2,149,693` / `55,772` | `4,388,495` / `75,250` | — | `4,925,639` / `82,161` | **`5,660,726` / `87,146`** | `5,395,208` / `84,169` |
| **TTFT P50 / Avg (ms)** | `30,431.8` / `33,667.1` | `5,103.6` / `14,996.8` | — | `5,860.2` / `13,896.9` | `4,113.6` / **`11,791.2`** | **`3,529.6`** / `12,807.4` |
| **ITL P50 / Avg / P90 (ms)** | `35.18 / 38.70 / 47.40` | `31.10 / 30.48 / 45.30` | — | `23.36 / 25.71 / 36.17` | **`23.57 / 25.49 / 37.31`** | `24.08 / 25.71 / 37.00` |
| **单用户吞吐 P50 / Avg (tok/s)** | `28.43 / 28.08` | `32.15 / 38.73` | — | `42.81 / 42.13` | `42.42 / 42.68` | `41.53 / 42.29` |
| **Prefix 缓存读取 / Warmup** | `0` / `135.95s` | `~89.1%` / `76.36s` | — | `4,480,512` / `75.64s` | **`5,132,800`** / **`75.14s`** | `4,922,752` / `75.48s` |

- 工件链接：[R8 Final AgentX](file:///home/apulis-dev/userdata/gg/qwen_36_vllm/perf_benchmark/eval_runs/rsinfer_tp2_r8_mtp_final/20261128_184119/performances/agentx_256k_batchsize_16/agentx_summary.json) · [R8 Cycle 4b AgentX](file:///home/apulis-dev/userdata/gg/qwen_36_vllm/perf_benchmark/eval_runs/rsinfer_tp2_r8_mtp_c4_cadence/20261128_180256/performances/agentx_256k_batchsize_16/agentx_summary.json) · [R8 Base AgentX](file:///home/apulis-dev/userdata/gg/qwen_36_vllm/perf_benchmark/eval_runs/rsinfer_tp2_r8_mtp_base_d4/20261128_154314/performances/agentx_256k_batchsize_16/agentx_summary.json) · [vLLM Baseline AgentX](file:///home/apulis-dev/userdata/gg/qwen_36_vllm/perf_benchmark/eval_runs/vllm_agentx_realcode/20261128_012542/performances/agentx_256k_batchsize_16/agentx_summary.json)

### 2. 1K Short & 16K Long 冻结 AISBench 与 `verify-doubling.py` 对照

| 轮次 / 工件 | 场景 | Output tok/s | 相对 vLLM 基线 | TTFT Med / P90 (ms) | TPOT Med / P90 (ms) | 缓存命中率 | `verify-doubling.py` |
| :--- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| vLLM 冻结基线（[summary](file:///home/apulis-dev/userdata/gg/RSInfer/.runs/qwen36-research/vllm-frozen-In0u0Y/summary.json)） | 1K Short | `614.47` | — | `731.6 / 810.7` | `23.4 / 24.3` | `0.0%` | — |
| R8 Cycle 2b `D=3`（[r8-mtp-c2b-d3](file:///home/apulis-dev/userdata/gg/RSInfer/.runs/qwen36-research/r8-mtp-c2b-d3-z4JAYq/summary.json)） | 1K Short | `1,121.73` | `+82.55%` | **`185.8 / 362.7`** | `13.1 / 15.4` | `0.0%` | 未达 2.0×（`target 1,228.94`） |
| R8 Cycle 4c `5/2`（[r8-mtp-c4-c](file:///home/apulis-dev/userdata/gg/RSInfer/.runs/qwen36-research/r8-mtp-c4-c-h9NYT9/summary.json)） | 1K Short | **`1,174.40`** | `+91.12%` | `219.5 / 405.0` | **`12.5 / 14.0`** | `0.0%` | 未达 2.0×（`target 1,228.94`） |
| **Final Run 1 / Run 2**（[final1](file:///home/apulis-dev/userdata/gg/RSInfer/.runs/qwen36-research/r8-mtp-final1-S6e78x/summary.json) / [final2](file:///home/apulis-dev/userdata/gg/RSInfer/.runs/qwen36-research/r8-mtp-final2-yLVd7K/summary.json)） | 1K Short | `1,081.26 / 1,069.62` | `+75.97% / +74.07%` | `243.7 / 444.4` · `249.8 / 459.4` | `13.6 / 15.8` · `13.7 / 16.0` | `0.0%` | 未达 2.0×（`passes=false`） |
| vLLM 冻结基线（[summary](file:///home/apulis-dev/userdata/gg/RSInfer/.runs/qwen36-research/vllm-frozen-In0u0Y/summary.json)） | 16K Long | `603.90` | — | `972.2 / 1422.6` | `22.8 / 24.1` | `98.44%` | — |
| R8 Cycle 4c `5/2`（[r8-mtp-c4-c](file:///home/apulis-dev/userdata/gg/RSInfer/.runs/qwen36-research/r8-mtp-c4-c-h9NYT9/summary.json)） | 16K Long | **`980.45`** | `+62.35%` | `420.2 / 619.5` | **`14.5 / 16.2`** | `89.84%` | 未达 2.0×（`target 1,207.81`） |
| **Final Run 1 / Run 2**（[final1](file:///home/apulis-dev/userdata/gg/RSInfer/.runs/qwen36-research/r8-mtp-final1-S6e78x/summary.json) / [final2](file:///home/apulis-dev/userdata/gg/RSInfer/.runs/qwen36-research/r8-mtp-final2-yLVd7K/summary.json)） | 16K Long | `967.64 / 974.11` | `+60.23% / +61.30%` | `441.7 / 781.8` · `429.4 / 756.2` | `14.7 / 16.5` · `14.7 / 16.6` | `89.84%` | 未达 2.0×（`passes=false`） |

### 3. 终版自动化门禁与功能验证（身份 `09164e73d0afbd50`）

| 验证项 | 实测结果 | 详细说明与链接 |
| :--- | --- | --- |
| 服务存活与探针清理 | **PASS**（`health=ok`, `09164e73d0afbd50`, `busy=false`） | `grep -rn "# PROBE" engine/` 返回空，临时探针目录已清空；[final-status.json](file:///home/apulis-dev/userdata/gg/RSInfer/.runs/qwen36-research/round8/final-status.json) |
| Pyright 静态检查 | **PASS**（`0 errors, 0 warnings`） | 覆盖 `moe.py`, `moe_triton.py`, `unit.py`, `spec.py` |
| CPU 全量单元测试 | **PASS**（**`427 passed`**） | `TORCH_DEVICE_BACKEND_AUTOLOAD=0 ASCEND_RT_VISIBLE_DEVICES="" .venv/bin/pytest tests/units/ -q` |
| NPU 算子 GPU 测试 | **PASS**（**`23 passed`**） | `.venv/bin/pytest tests/gpu/test_ascend_gdn_prefill.py tests/gpu/test_ascend_paged_attention.py -q` |
| 质量检查（`quality-check.py`） | **PASS**（`serial 12/12`, `parallel 12/12`） | [final-quality.json](file:///home/apulis-dev/userdata/gg/RSInfer/.runs/qwen36-research/round8/final-quality.json) |
| 16K 前缀缓存检查（`prefix-check.py`） | **3/3 命中 `14720` tokens**（`idx=17 exact=True`; `idx=0, 71 exact=False`） | `idx=0` 与 `idx=71` 在预填充截断缓存边界存在 BF16 浮点 1-ULP 首词/措辞偏移（与基线 `base-prefix.json` 一致），缓存命中率与序列长度对齐正常；[final-prefix.json](file:///home/apulis-dev/userdata/gg/RSInfer/.runs/qwen36-research/round8/final-prefix.json) |
| 变长并发 EOS 回放（`replay-ragged.py`） | **PASS（`p=1,3,7,13` 4/4 全通过）** | `p=1: 10.71` · `p=3: 13.80` · `p=7: 14.65` · `p=13: 14.62 tok/s`（上下文 `70..26225`）；[p13](file:///home/apulis-dev/userdata/gg/RSInfer/.runs/qwen36-research/round8/final-ragged-p13.json) |
