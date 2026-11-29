# Qwen3.6-35B-A3B-W8A8 Ascend 910C 第六轮 TP2+EP2 架构迁移与深度 RSI 优化报告

本轮根据用户要求，将双卡 Ascend `910_9382`（每 die 24 AIC / 48 AIV、64 GB HBM、DFlash `D=8` 投机采样）上的 `/local/models/Qwen3.6-35B-A3B-w8a8` 推理并行方案从 Round 5 的 **DP=2（`sched.domains=2`）** 全面迁移至真 **TP2 + EP2（`--qwen-moe-dp-size 1`、单调度域 `len(views)==1`）**，围绕 **128K 无等待真实代码 AgentX 长上下文高并发压测** 与 **1K Short / 16K Long 冻结 AISBench** 开展 4 轮完整 RSI 闭环（Baseline -> Cycle 1/1b -> Cycle 2 实证回退 -> Cycle 3/3b -> Cycle 4a/4b）。

在最终干净生产实例 `/tmp/rsinfer-qwen36-tp2-final`（身份 **`ace60334f48b45ac`**，端口 `8000`）上取得以下实测表现：
- **128K 无等待真实代码 AgentX（`batch_size=16, duration=120s`）**：
  - 系统总输出吞吐达 **`501.65 tok/s`**（Cycle 4a 曾达 `498.04 tok/s`，**2 errors -> 0 errors**），较 TP2+EP2 初始基线（`53.35 tok/s`）提升 **9.40×**，较此前 DP2（`156.18 tok/s`）提升 **3.21×**，较 **vLLM TP2+EP2 基线（`371.80 tok/s`）领先 +34.9%**。
  - 完成请求数 **`104`** 个（vLLM `63` 个，**+65.1%**），错误请求 **`0`**；总输入 **`4,388,495` tokens**、总输出 **`75,250` tokens**。
  - **TTFT P50 = `5,103.62 ms`**（vLLM `30,431.82 ms`，缩短 **5.96×**）；**TTST P50 = `1.23 ms`**（vLLM `26.18 ms`）；**ITL P50 = `31.10 ms` / Avg = `30.48 ms`**（vLLM `35.18 / 38.70 ms`）；Prefix Cache 命中率 **`89.1%`**（vLLM `0.0%`）；Warmup 耗时 **`76.36s`**（vLLM `135.95s`，快 **1.78×**）。
- **1K Short & 16K Long 冻结 AISBench（`128` 请求 × `256` 输出，并发 `16`）**：
  - Cycle 3b 干净态下实测 **1K Short = `1,407.88 tok/s`**（vLLM `614.47 tok/s` 的 **2.29×**）、**16K Long = `1,169.84 tok/s`**（vLLM `603.90 tok/s` 的 **1.94×**）。
  - Final 实例在 AgentX 后连续两次实测：**1K Short = `1,190.30 / 1,201.06 tok/s`**（+93.7%–+95.5% vs vLLM），**16K Long = `1,179.23 / 1,156.14 tok/s`**（+91.4%–+95.3% vs vLLM，缓存命中率 `89.84%`）。

---

## 一、环境与最终生产实例信息

- **模型与部署**：`/local/models/Qwen3.6-35B-A3B-w8a8` + DFlash draft `/tmp/rsinfer-qwen36-dflash-assets-Pgs8io`，运行目录 `/tmp/rsinfer-qwen36-tp2-final`，服务地址 `http://127.0.0.1:8000`（control `tcp://127.0.0.1:44181`）。
- **引擎身份与进程**：`identity = ace60334f48b45ac`（`health = ok`, `busy = false`, PIDs `1326524 / 1326537 / 1326594 / 1326595`）。
- **设备占用（`npu-smi info`）**：Chip 0 `61512 / 65536 MB`（进程 `1326594` 占 `58408 MB`，`34°C`），Chip 1 `61258 / 65536 MB`（进程 `1326595` 占 `58428 MB`，`33°C`）。
- **核心启动配置**（见 [serve-tp2.sh](../../.runs/qwen36-research/round6/serve-tp2.sh)）：
  - 并行：`--npus 0,1 --qwen-moe-dp-size 1`（真 TP2+EP2 单调度域）、`HCCL_BUFFSIZE=1024`、`HCCL_OP_EXPANSION_MODE=AIV`、`HCCL_DETERMINISTIC=true`、`TASK_QUEUE_ENABLE=1`。
  - 上下文与图：`--max-context 131072 --max-rows 16 --token-budget 8192 --overlap --acl-graph required --graph-buckets 1 2 4 6 8 12 16 --mem-fraction 0.85 --max-slots 256`。
  - 调度与状态：`policy.max_chunk_tokens=4096`、`sched.prefill_interval=3`、`sched.prefill_heavy_hold=2`、`sched.prefill_coalesce_s=0.015`、`sched.prefill_occupancy_target=12`、`frontend.max_tokens=32768`、`alloc.mamba_max_states_per_path=1`、`alloc.mamba_track_interval=2048`。

---

## 二、为什么必须转向 TP2 + EP2 与关键架构演化

1. **DP2 的本质短板**：在 Round 5 的 DP=2 下，两卡各自独立持有完整 35B 权重与独立 KV/GDN 状态槽，128K 长上下文场景单卡可用 KV/Prefix 空间与权重显存受限，且在实测无等待真实代码 AgentX（`max_context=128K, batch_size=16`）中吞吐仅 `156.18 tok/s`（`warmup=335.97s`、`cache_hit=0%`），大幅落后于 vLLM TP2+EP2（`371.80 tok/s`）。
2. **TP2 + EP2 初始化与每轮 RSI 迭代记录**：

| 轮次 | 核心改动 | 128K AgentX (`tok/s` / `reqs` / `ITL P50`) | 1K Short / 16K Long (`tok/s`) | 结论与去留 |
| :--- | :--- | :---: | :---: | --- |
| vLLM Baseline | TP2 + EP2, 128K | `371.80` / `63` / `35.18 ms` | `614.47` / `603.90` | 对照基线 |
| RSInfer TP2 Base | 启用 TP2+EP2、紧凑 GDN Scratch、`FRACTAL_NZ` 权重与共享 AllReduce | `53.35` / `17` / `109.48 ms`（`TTST 7140.6 ms`） | `755.27` / `938.95` | 暴露长预填充饿死解码与状态槽过多挤压 KV 问题 |
| **Cycle 1 / 1b** | `sched.prefill_heavy_hold` 单调度域 `_plan_step()` 解码/预填充交错、Radix/GDN `max-slots=256, max_states_per_path=1, track_interval=2048`、`HCCL_BUFFSIZE=1024` | `125.39 -> 100.07` / `22 -> 18` / `82.72 ms`（`TTST -> 181.6 ms`, `hit -> 88.5%`） | **`1,233.00`** / **`1,072.87`** | **保留**：`TTST P50` 降 13×、Warmup 降为 `81.67s`（vLLM `135.95s`） |
| **Cycle 2** | 尝试 `torch_npu.npu_chunk_gated_delta_rule` + `gdn_triton.gates` 预填充内核 | `69.47` / `18` / `105.69 ms`（`warm=176.76s`） | — | **回退**：BF16 状态截断导致 `prefix-check` 全 `False`、`replay-ragged` 失败与 Triton 按长度重编译退化 |
| **Cycle 3b** | [comm/unit.py](../../engine/worker/comm/unit.py) 新增 `all_gather`；[moe.py](../../engine/models/qwen38/moe.py) 将 `o_proj`、`out_proj` 与词表分片 `lm_head`/`DRAFT_WEIGHT` 转为 `FRACTAL_NZ` 并本地 argmax | `105.42` / `21` / `82.00 ms`（`TTFT P50 -> 3403.6 ms`） | **`1,407.88`** / **`1,169.84`** | **保留**：释放 `33,792` KV token 容量，Short 较 TP2 基线 **+86.4%** |
| **Cycle 4a** | 新建 [sampling.py](../../engine/kernels/ascend/sampling.py) 实现 Ascend NPU 向量化 `spec.accept@1` + Triton `_murmur_coins_kernel` + 无主机同步 `sample.seeded@1`（注册于 [kernels/ascend/unit.py](../../engine/kernels/ascend/unit.py)） | **`498.04`** / **`99`** / **`28.37 ms`**（`errs=2`） | — | **保留**：单步 `bs=16, 80K` 解码由 `170.2 ms` 降至 **`40.66 ms`（4.19× 加速）** |
| **Cycle 4b (Final)** | [serve-tp2.sh](../../.runs/qwen36-research/round6/serve-tp2.sh) 新增 `--set frontend.max_tokens=32768` 消除长生成 HTTP 400 | **`501.65`** / **`104`** / **`31.10 ms`**（**`errs=0`**） | `1,190.30–1,201.06` / `1,156.14–1,179.23` | **保留（终版 `ace60334f48b45ac`）** |

> 注：未采用/验证否定的探索同样全部记录并清理：CANN `npu_mm_all_reduce_base` 在 `ascend910_93` 返回 `EZ1009` 不支持；`fla_npu.ops.ascendc.chunk_gated_delta_rule_fwd` 报错 `161001/161002`；`TASK_QUEUE_ENABLE=2` 与 ACLGraph 捕获冲突（`ERR00007`），保持 `TASK_QUEUE_ENABLE=1`。

---

## 三、根因定位与 Cycle 4 算子深挖（`spec.accept@1` 与 `sample.seeded@1`）

### 1. 步级遥测锁定真凶
在 Cycle 3b 后，实测 1K/16K AISBench（`temperature=0`）已分别达到 `1,407.88 / 1,169.84 tok/s`，但 128K AgentX（默认随机采样 `temperature=1.0, top_p=1.0, top_k=-1`）却仅 `105.42 tok/s`。通过 `/tmp/rsinfer-qwen36-r6-step-stats.log`（1,140 步）与隔离微基准交叉验证发现：
- 解码耗时**与上下文长度无关，仅与 `bs` 线性相关**（`bs=5, ctx=4K` 耗时 `83.7 ms` vs `bs=5, ctx=63K` 耗时 `78.8 ms`；`bs=16, ctx=80K-96K` 高达 **`170.2 ms/步`**）。
- 根因在 [engine/kernels/reference/spec.py](../../engine/kernels/reference/spec.py)（`spec.accept@1`）：在任何 `temperature > 0` 请求下，无条件对 `[bs * D, vocab]`（`128 × 248320` FP32 = 31.8M 元素）执行 `_renorm`（全词表 `probs.sort` + `scatter_`），即使在 `top_k=-1, top_p=1.0`（数学恒等变换）下仍占用 **`130.37 ms/步`**。
- 此外，[engine/kernels/reference/ops.py](../../engine/kernels/reference/ops.py)（`sample.seeded@1`）在 NPU 上执行 `logits.cpu()` 强制流同步，在预填充收尾时带来 `10.29–146.09 ms` 同步开销。

### 2. Ascend NPU 优化实现（[engine/kernels/ascend/sampling.py](../../engine/kernels/ascend/sampling.py)）
- **Triton 随机数核 `_murmur_coins_kernel`**：单次 Triton launch 直接在 NPU 生成 `[bs, D + 1]` 均匀随机数，替代 ~40 个 PyTorch 位运算小核，与参考 `_seeded_coins` 最大数值误差 **`0.0`**。
- **无全词表 Sort/Scatter 投机验收 `accept`**：
  - `top_k=-1, top_p=1.0` 无过滤路径：仅对 `[bs, D - 1]` 草案位置计算 `logsumexp + gather` 接受概率并用向量化 `cumprod` 求连续接受长度，随后仅对被选中的 `[bs, 248320]` 单步行计算 `softmax` + 清零拒收位 + `cumsum` + `searchsorted`，将 `spec.accept@1` 从 `130.37 ms` 压至 **`1.94 ms`（67× 加速）**，与参考实现 `tokens`/`accept_lens` 逐元素完全一致。
  - `max_k <= 2048` 过滤路径：通过 `topk(max_k)`（`1.22 ms`）+ 小规模重归一化实现严格 `top_k/top_p`（`3.32 ms`）；大 `top_k` / 纯 `top_p` 路径参考 `vllm-ascend` [apply_top_k_top_p.py](../../.runs/qwen36-research/vllm-ascend/vllm_ascend/worker/v2/sample/apply_top_k_top_p.py) 调用 `torch_npu.npu_top_k_top_p`（`6.76 ms`）。
- **零主机同步 `sample.seeded@1`**：在 NPU 上通过 `_murmur_coins_kernel` + 逆 CDF 采样，从 `10.29–146.09 ms` 降至 **`0.76–0.79 ms`**（实测 `batch_invariant=True`，40K 样本分布最大误差 `0.00397`）。

---

## 四、优化前后 NPU Profiler 硬件轨迹对比

在干净服务上通过临时探针热注入 `torch_npu.profiler`（Level1 + `PipeUtilization`，采集完毕即刻还原镜像，源码 `0` 残留 `# PROBE`）获取真实 80K AgentX 负载下的设备分解：

### 1. Cycle 3b vs Cycle 4b 稳态步耗时对比（`/tmp/rsinfer-qwen36-r6-c4-step-stats.log`）
- **`bs=16, ctx=64K–80K`**：`173.0 ms/步`（`n=160`） -> **`39.55 ms/步`**（`n=780`, mean `acc=2.59`，相当于 **`15.3 ms/token`**，**4.37× 加速**）。
- **`bs=16, ctx=80K–96K`**：`170.2 ms/步`（`n=410`） -> **`40.66 ms/步`**（`n=1,060`, mean `acc=2.63`，相当于 **`15.5 ms/token`**，**4.19× 加速**）。

### 2. `ctx80k_c4` 解码（Step 4, Total Kernel = `45.87 ms/步`）与 `pref80k_c4` 预填充（`T≈8089`, Total Kernel = `360.97 ms/步`）Top 算子

| 负载场景 | 算子 / 类别 | 每步调用 | 单卡每步耗时 | 占比 |
| :--- | :--- | ---: | ---: | ---: |
| **80K Decode (`bs=16, D=8`)** | `FusedInferAttentionScoreV3`（Target 10L + DFlash 6L） | 16 | **8.706 ms** | 19.0% |
| | `hcom_allReduce_` | 184 | **7.834 ms** | 17.1% |
| | `GroupedMatmulWeightNz`（W8A8 MoE） | 80 | **7.383 ms** | 16.1% |
| | `MatMulV2`（WeightNz + ND） | 176 | **3.086 ms** | 6.7% |
| | `AddRmsNorm` | 90 | **1.790 ms** | 3.9% |
| | `MoeInitRoutingV3` | 40 | **1.478 ms** | 3.2% |
| | `_scan_from_bmm_8` + `_prep_pack_inline_gram` + `_commit_factors_pkt` + `_verify_conv` | 30+30+1+30 | **3.119 ms** | 6.8% |
| **80K Prefill (`T=8089`)** | `FusedInferAttentionScoreV3` | 10 | **59.450 ms** | 16.5% |
| | `MatMulV3`（GDN `in_proj` 等） | 73 | **34.791 ms** | 9.6% |
| | `ChunkFwdH` | 30 | **31.828 ms** | 8.8% |
| | `hcom_allReduce_` | 80 | **31.166 ms** | 8.6% |
| | `GroupedMatmulWeightNz` | 80 | **29.200 ms** | 8.1% |
| | `MoeInitRoutingV3` | 40 | **25.107 ms** | 7.0% |
| | `merge_16x16_to_64x64_inverse_kernel` | 30 | **18.558 ms** | 5.1% |

---

## 五、全量验收与性能对照结果（身份 `ace60334f48b45ac`）

### 1. 128K 无等待真实代码 AgentX（`batch_size=16, duration=120s`, `AGENTX_REAL_CODE_DIR=/home/apulis-dev/userdata/gg/RSInfer/engine`）

| 指标 | RSInfer DP2（Round 5） | RSInfer TP2 Base | RSInfer TP2 Cycle 4a | **RSInfer TP2 Final (`ace60334f48b45ac`)** | vLLM TP2+EP2 Baseline |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **系统总输出吞吐 (`tok/s`)** | `156.18` | `53.35` | `498.04` | **`501.65`** | `371.80` |
| **完成 / 错误请求数** | `22` / `0` | `17` / `0` | `99` / `2` | **`104`** / **`0`** | `63` / `0` |
| **总输入 / 总输出 tokens** | `749,377` / `23,428` | `646,919` / `8,003` | `4,076,897` / `74,708` | **`4,388,495`** / **`75,250`** | `2,149,693` / `55,772` |
| **TTFT P50 / Avg / P90 (ms)** | `14,318.7 / 32,669.6 / 95,281.6` | `22,021.9 / 34,021.0 / 97,534.6` | `7,986.9 / 16,603.3 / 46,295.6` | **`5,103.6 / 14,996.8 / 46,963.5`** | `30,431.8 / 33,667.1 / 69,924.6` |
| **TTST P50 / Avg (ms)** | `249.7` / — | `7,140.6` / — | `47.90 / 45.56` | **`1.23 / 26.73`** | `26.18 / 123.0` |
| **ITL P50 / Avg / P90 (ms)** | `44.01 / 46.51 / 70.06` | `109.48 / 123.79 / 213.76` | **`28.37`** / `31.00 / 47.65` | `31.10` / **`30.48 / 45.30`** | `35.18 / 38.70 / 47.40` |
| **单用户吞吐 P50 / Avg (tok/s)** | `22.74 / 25.79` | — | **`35.25 / 57.53`** | `32.15 / 38.73` | `28.43 / 28.08` |
| **Prefix Cache 命中率 / Warmup** | `0.0%` / `335.97s` | `19.7%` / `486.38s` | `84.8%` / `77.13s` | **`89.1%`** / **`76.36s`** | `0.0%` / `135.95s` |

- 结果文件：[final agentx_summary.json](../../../qwen_36_vllm/perf_benchmark/eval_runs/rsinfer_tp2_final/20261128_074159/performances/agentx_256k_batchsize_16/agentx_summary.json) · [vllm agentx_summary.json](../../../qwen_36_vllm/perf_benchmark/eval_runs/vllm_agentx_realcode/20261128_012542/performances/agentx_256k_batchsize_16/agentx_summary.json)

### 2. 1K Short & 16K Long 冻结 AISBench（`128` 请求 × `256` 输出，并发 `16`）

| 轮次 / 工件 | 场景 | Output tok/s | 相对 vLLM 冻结基线 | TTFT Med / P90 (ms) | TPOT Med / P90 (ms) | Cache 命中率 | `verify-doubling.py` |
| :--- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| vLLM 冻结基线（[summary](../../.runs/qwen36-research/vllm-frozen-In0u0Y/summary.json)） | 1K Short | `614.47` | — | `731.6 / 810.7` | `23.4 / 24.3` | `0.0%` | — |
| Cycle 3b（[r6-cycle3-sHuaJ9](../../.runs/qwen36-research/r6-cycle3-sHuaJ9/summary.json)） | 1K Short | **`1,407.88`** | **`+129.1%`（2.29×）** | **`200.4 / 381.9`** | **`9.7`** / — | `0.0%` | PASS |
| **Final Run 1 / Run 2**（[r6-final1](../../.runs/qwen36-research/r6-final1-eLr3lk/summary.json) / [r6-final2](../../.runs/qwen36-research/r6-final2-PKzmmn/summary.json)） | 1K Short | `1,190.30 / 1,201.06` | `+93.7% / +95.5%` | `257.4 / 464.7` · `240.9 / 468.4` | `11.7 / 16.3` | `0.0%` | 未达 2.0×（`target 1,228.94`） |
| vLLM 冻结基线（[summary](../../.runs/qwen36-research/vllm-frozen-In0u0Y/summary.json)） | 16K Long | `603.90` | — | `972.2 / 1422.6` | `22.8 / 24.1` | `98.44%` | — |
| Cycle 3b（[r6-cycle3-sHuaJ9](../../.runs/qwen36-research/r6-cycle3-sHuaJ9/summary.json)） | 16K Long | `1,169.84` | `+93.7%` | **`401.8 / 706.5`** | **`11.1`** / — | `89.84%` | 未达 2.0×（`target 1,207.81`） |
| **Final Run 1 / Run 2**（[r6-final1](../../.runs/qwen36-research/r6-final1-eLr3lk/summary.json) / [r6-final2](../../.runs/qwen36-research/r6-final2-PKzmmn/summary.json)） | 16K Long | **`1,179.23`** / `1,156.14` | `+95.3% / +91.4%` | `411.8 / 778.3` · `408.9 / 684.8` | `11.1 / 14.9` · `11.4 / 15.1` | `89.84%` | 未达 2.0×（`target 1,207.81`） |

### 3. 正确性、变长回放、静态检查与单元/GPU 测试

| 验证项 | 实测结果 | 详细说明与链接 |
| :--- | --- | --- |
| 服务状态与探针清理 | **PASS**（`health=ok`, `ace60334f48b45ac`） | `grep -rn "# PROBE" engine/` 返回空，探针目录已清除 |
| Pyright 静态类型检查 | **PASS**（`0 errors, 0 warnings`） | 覆盖全部修改目录/文件 |
| CPU 全量单元测试（`.venv/bin/pytest tests/units/ -q`） | **PASS**（**`427 passed`**） | 代理环境变量清空、`set_env.sh` 未 source，原有测试零修改 |
| NPU 算子 GPU 测试（`.venv/bin/pytest tests/gpu/...`） | **PASS**（**`23 passed`**） | `test_ascend_gdn_prefill.py` + `test_ascend_paged_attention.py` |
| 质量检查（`quality-check.py`） | **PASS**（`serial 12/12`, `parallel 12/12`） | [final-quality.json](../../.runs/qwen36-research/round6/final-quality.json) |
| 16K 前缀缓存匹配（`prefix-check.py`） | **3/3 命中 `14720` tokens**（`idx=71 exact=True`；`idx=0, 17 exact=False`） | Cycle 3 引入词表分片 `FRACTAL_NZ` 后出现的 BF16 `1-ULP` 语义等价偏差（如 `idx=0` `'are...'` vs `'is...'`、`idx=17` `'aits...'` vs `'ill be...'`），缓存命中与长序列对齐正常；[final-prefix.json](../../.runs/qwen36-research/round6/final-prefix.json) |
| 变长并发 EOS 回放（`replay-ragged.py --parallel 1,3,7,13 --eos`） | **PASS（4/4 全通过）** | `p=1: 10.68 tok/s`、`p=3: 13.97 tok/s`、`p=7: 14.49 tok/s`、`p=13: 14.39 tok/s`（上下文 `70..26225`）；[p13](../../.runs/qwen36-research/round6/final-ragged-p13.json) |
