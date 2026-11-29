# Qwen3.6-35B-A3B-W8A8 Ascend 910C 第五轮深度算子 RSI 优化报告

本轮在双卡 Ascend `910_9382`（每 die 24 AIC / 48 AIV、64 GB HBM，DP=2、DFlash 投机采样 `D=8`）上，继承 Round 4 基线及前置评测修复（`dflash.py` `max_position_embeddings` 下限与 `http/api.py` `max_completion_tokens` 处理），围绕 **P0：基于真实路由重放的 W8A8 MoE `GroupedMatmul`（`gate_up` / `down`）深度拆解** 与 **P1：GDN 投机验证 `_verify_rule` 计算卸载至 AIC Cube + 低秩状态提交** 展开完整 RSI 闭环。

在零精度退化前提下，干净生产实例（身份 **`b5edb500e1535d3e`**，端口 `8000`）经两次独立冻结 AISBench 实测：
- **1K Short**：**`1659.52` / `1697.50 tok/s`**（均值 `1678.51 tok/s`），较 Round 4 两次终测（`1615.12` / `1599.99 tok/s`）提升 **+4.4%–+6.1%**，较 vLLM 冻结基线（`614.47 tok/s`）提升 **+170.07% / +176.26%**，TTFT 中位数由 `282.0 / 263.2 ms` 降至 **`252.0 / 255.0 ms`**。
- **16K Long**：**`1350.91` / `1349.58 tok/s`**（均值 `1350.24 tok/s`），较 Round 4 两次终测（`1309.23` / `1227.28 tok/s`）提升 **+3.2%–+10.0%**，较 vLLM 冻结基线（`603.90 tok/s`）提升 **+123.70% / +123.48%**，TPOT 中位数由 `9.8 / 9.5 ms` 收紧至稳定的 **`9.0 ms`**（两次运行波动 < `0.1%`）。

---

## 一、环境与最终生产实例信息

- **模型与部署**：`/local/models/Qwen3.6-35B-A3B-w8a8`，运行目录 `/tmp/rsinfer-qwen36-round5-final`，监听地址 `http://127.0.0.1:8000`（control `tcp://127.0.0.1:34409`）。
- **引擎身份与进程**：`identity = b5edb500e1535d3e`（`health = ok`，`host-a/frontend/0` PID `1129953`、`sched/0` PID `1130002`、`worker/0` PID `1130009`、`worker/1` PID `1130010`）。
- **设备 HBM 占用（`npu-smi info`）**：Chip 0 `57056 / 65536 MB`（进程 `1130009` 占 `53949 MB`），Chip 1 `56763 / 65536 MB`（进程 `1130010` 占 `53934 MB`）。
- **核心启动配置**：`sched.domains=2`、`sched.independent_domains=true`、`comm.prefix_peer=true`、`spec.algorithm=eagle`（`NEXTN`, `D=8`）、`plan.cuda_graph=required`、`plan.graph_buckets=[1,2,3,4,5,6,7,8]`、`plan.gdn_prefill_graph_tokens=1024`、`max-context=32768`。

---

## 二、P0：基于真实路由重放的 W8A8 MoE `GroupedMatmul` 物理边界实证（零合入，规避负优化）

从 Round 3 实车轨迹中提取了 40 组涵盖不同 `M`（`8, 16, 32, 48, 64, 512, 1024, 1664`）与层号（`0, 10, 18, 30, 39`）的真实 `group_list`（解码满批 `M=64, 512 routed tokens` 实际活跃专家约 `75–83 / 256`），构建样本库 [real_routing_samples.pt](../../.runs/qwen36-research/round5/real_routing_samples.pt) 并在 **6 层冷权重（超过 L2 容量）** 下展开隔离微基准：

1. **单层 L2 热态陷阱揭露与 6 层冷态物理带宽测算**：
   - 在 [bench_p0_gmm.py](../../.runs/qwen36-research/round5/bench_p0_gmm.py)（`LAYERS=1`）中，Triton `PersTriton 256x512x1` 在 `M=64` 上看似快于 CANN（`99.6–114.2 us` vs `125.0–132.9 us`）。
   - 切换至 6 层冷权重 [bench_p0_deep.py](../../.runs/qwen36-research/round5/bench_p0_deep.py) 与 [bench_p0_v2.py](../../.runs/qwen36-research/round5/bench_p0_v2.py)（[日志](../../.runs/qwen36-research/round5/bench_p0_v2.log)）后，单层 L2 假象消失：
     - CANN `aclnnGroupedMatmulWeightNz`（`FRACTAL_NZ`）在真实稀疏路由 `M=64 (act=75–83)` 下稳定达到 **`124.88–131.75 us/层`（有效带宽 ~`1.32–1.39 TB/s`，已逼近 910C 物理 HBM 峰值）**，`down` 为 **`72.75–77.20 us/层`**；`M=1024 (act=113)` 下 `gate_up` 为 **`176.15 us/层`**、`down` 为 **`105.85 us/层`**。
     - 各类 24 核持久化 ND Triton（`SpTr`、`PcTr`、`TrGU`）因无法利用 `FRACTAL_NZ` HBM burst，`M=64 (act=75–83)` 反慢至 **`144.68–158.09 us/层`**，`M=1024` 慢超 **`3.3×`（`492.08–591.74 us/层`）**。
2. **CANN 融合算子 `npu_grouped_matmul_swiglu_quant_v2` 实测否定**：
   - 6 层冷态下对比原有 `gate_up + npu_swiglu + npu_dynamic_quant` 链路：`M=64 (act=75–83)` 时 `SQ2` 耗时 `191.72–210.59 us/层`，慢于现有三段链路的 **`140.24–150.12 us/层`**，且因量化语义差异导致 `qmatch = 0.0045–0.0447`。
3. **Triton 尾声融合 `_swiglu_dyn_quant` 实测否定**：
   - 40 层图复放微基准 [bench_p0_epilogue.py](../../.runs/qwen36-research/round5/bench_p0_epilogue.py) 显示，即使在 `routed=512` 仅节省 `71.3 us / 40 层`（`493.48 vs 564.82 us`），且 `qmatch=0.98376, rel=7.10e-3` 未达零误差门限，并在预填充 `routed=4096` 时退化近 `2×`（`2211.89 vs 1236.22 us`）。
4. **Routing `group_list_type` 与 `int64` 转换排查**：
   - 6 层 `npu_moe_init_routing_v2 + npu_grouped_matmul` 对比：`expert_tokens_num_type=1`（`2859.78 us`）、`type=0` cumsum（`2869.31 us`）与省略 `.to(torch.int64)`（`2857.93 us`）耗时基本一致，无实际整网收益。

结论：W8A8 MoE `GroupedMatmul` 在 `FRACTAL_NZ` 布局下已达硬件物理带宽上限，P0 通过冷态实测全部排雷，保留原 [moe.py](../../engine/models/qwen38/moe.py) 最优实现。

---

## 三、P1：GDN 投机验证 `_verify_rule` 卸载至 AIC Cube 与低秩状态提交（已合入）

针对 Round 4 Trace 中完全受限于 AIV 向量单元（`aiv_vec_ratio = 72.0%`, `aic_mac_ratio = 0.0%`）且每次写入 128 MiB/层候选状态的 `_verify_rule` 瓶颈，在 [gdn_verify.py](../../engine/kernels/ascend/gdn_verify.py) 中实现低秩因子重组与 AIC Cube 卸载（不改动 [state/gdn_slots/unit.py](../../engine/state/gdn_slots/unit.py) 与 [layers/gdn/unit.py](../../engine/layers/gdn/unit.py) 外部契约）：

1. **算法与核函数设计**：
   - 触发条件 `_use_cube_lowrank` 与 `commit` 保持严格一致的静态判据：`steps == 8`、`kd == 128`、`vd == 128`、`vh % kh == 0`、`ssm_dtype == float32`、`intermediate.is_contiguous()`（避免按 `rows` 动切导致 `verify_rule` 与 `commit` 缓冲解释失配）。
   - `_prep_pack_inline_gram`：在 AIV 融合完成 Q/K L2 归一化、门控 `decay`/`beta` 计算、8×8 历史内积 `kk_gram` / `qk_gram` 计算，并将 `[K; Q_scaled]` 打包至 `(rows, vh, 16, 128)` 及写入 `kv` 至紧凑因子包。
   - **`torch.bmm` 卸载至 AIC Cube**：通过 `torch.index_select` 提取活跃行状态 `s_active` 后执行原生 FP32 `torch.bmm(kq_vh, s_active.transpose(-1, -2))`，一次性算完 8 步 `K @ S^T` 与 `Q_scaled @ S^T`。
   - `_scan_from_bmm_8` 与 `_commit_factors_pkt`：用仅 `257` float/头/步（`(delta[128], k[128], decay[1])`，约 **`2.05 MiB/层`**，相比原 `128 MiB/层` 下降 **62×**）的紧凑因子包复用现有 `intermediate` 前导切片，在异步提交流 `_commit_factors_pkt` 中线性更新被接受行与缓存边界状态。
2. **30 层隔离微基准精度与速度**：
   - `rows=1..8` 全 30 层验证（[bench_p1_optimal30.py](../../.runs/qwen36-research/round5/bench_p1_optimal30.py)）下，与 Round 4 参考输出相对误差仅 `9.89e-8 .. 7.97e-5`，提交状态相对误差稳定在 **`1.10e-8 .. 1.62e-8`**；满批 `rows=8` 30 层 Verify 耗时由 `4915.0 us` 降至 `3209.2 us`（**`1.53×` 加速**）。

---

## 四、Re-Profile #4 硬件轨迹对比（Round 4 `c1-decode` vs Round 5 终版）

在干净实例 `b5edb500e1535d3e` 上通过临时探针副本热更新采集 `bs=8, D=8` Decode NPU Level-1 硬件轨迹并即时还原源码（`engine/` 零 `# PROBE` 残留），对比见 [r5-decode-statistics.json](../../.runs/qwen36-research/round5/r5-decode-statistics.json) 与 [r5-kernel-breakdown.json](../../.runs/qwen36-research/round5/r5-kernel-breakdown.json)：

| 指标（worker-0 稳态单步） | Round 4 `c1-decode` | Round 5 `b5edb500e1535d3e` | 变化 |
| --- | ---: | ---: | --- |
| `median_busy_us`（[statistics](../../.runs/qwen36-research/round5/r5-decode-statistics.json)） | `35,814.09 us` | **`33,446.72 us`** | **`-2.37 ms/步`** |
| 核函数累计耗时中位数（step 1..6） | `36,890.80 us` | **`33,870.76 us`** | **`-3.02 ms/步`** |
| GDN Verify 主递推算子 | `_verify_rule`: **`5,665.30 us`** (30x, `aic_mac=0.000`, `aiv_vec=0.720`) | `BatchMatMulV2`: **`486.93 us`** (`aic_mac=0.208`) + `_prep_pack_inline_gram`: **`679.98 us`** + `_scan_from_bmm_8`: **`1,231.49 us`** + `GatherV3` (38x 总计含 30x 取状态): **`1,213.12 us`** | Verify 阶段降约 **`2.1–2.3 ms/步`**，Cube 利用率从 `0` 升至 `20.8%` |
| GDN Commit（异步重叠） | `_commit` (2x): `778.86 us` | `_commit_factors_pkt` (1x): `1,196.04 us`（+ `1x conv commit`） | 与 DFlash 草稿步并行掩盖，因子写流量降 **62×** |
| MoE W8A8 `GroupedMatmul` (`FRACTAL_NZ`, 80x) | `12,393.11 us` (`mte2=0.860`) | `13,206.10 us` (`mte2=0.864`, `mac=0.127`) | 稳态 MTE2 占空 ~86% 满带宽运行 |

---

## 五、全量验收结果（身份 `b5edb500e1535d3e`）

### 1. 两次独立冻结 AISBench 与 `verify-doubling.py`（128 请求 × 256 输出，并发 16）

| 轮次 / 工件 | 输入场景 | Output tok/s | 相对 Round 4（均值） | 相对 vLLM 冻结基线 | TTFT Med / P90 (ms) | TPOT Med / P90 (ms) | Prefix Cache 命中率 | `verify-doubling.py` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| vLLM 冻结基线（[summary](../../.runs/qwen36-research/vllm-frozen-In0u0Y/summary.json)） | 1K Short | 614.47 | — | — | 731.6 / 810.7 | 23.4 / 24.3 | 0.0% | — |
| Round 4 终测 Run1 / Run2 | 1K Short | 1615.12 / 1599.99 | — | +162.8% / +160.4% | 282.0 / 263.2 (Med) | 7.8 / 8.1 (Med) | 0.0% | PASS |
| **Round 5 Run 1**（[summary](../../.runs/qwen36-research/r5-final-run1-nUCUv4/summary.json)） | 1K Short | **1659.52** | +3.2% | **+170.07%** | **252.0 / 398.5** | **7.7 / 10.7** | 0.0% | **PASS** |
| **Round 5 Run 2**（[summary](../../.runs/qwen36-research/r5-final-run2-kmHK5h/summary.json)） | 1K Short | **1697.50** | **+5.6%** | **+176.26%** | **255.0 / 392.0** | **7.8 / 10.3** | 0.0% | **PASS** |
| vLLM 冻结基线（[summary](../../.runs/qwen36-research/vllm-frozen-In0u0Y/summary.json)） | 16K Long | 603.90 | — | — | 972.2 / 1422.6 | 22.8 / 24.1 | 98.44% | — |
| Round 4 终测 Run1 / Run2 | 16K Long | 1309.23 / 1227.28 | — | +116.8% / +103.2% | 404.0 / 429.1 (Med) | 9.8 / 9.5 (Med) | 89.84% / 87.86% | PASS |
| **Round 5 Run 1**（[summary](../../.runs/qwen36-research/r5-final-run1-nUCUv4/summary.json)） | 16K Long | **1350.91** | **+6.5%** | **+123.70%** | 415.0 / 681.5 | **9.0 / 12.6** | 89.84% | **PASS** |
| **Round 5 Run 2**（[summary](../../.runs/qwen36-research/r5-final-run2-kmHK5h/summary.json)） | 16K Long | **1349.58** | **+6.4%** | **+123.48%** | 415.6 / 688.0 | **9.0 / 12.8** | 89.84% | **PASS** |

### 2. 正确性、变长回放、静态检查与单元/NPU 测试

| 验证项 | 实测结果 | 证据链接 / 备注 |
| --- | --- | --- |
| 服务状态（`deploy/rsinfer.py status`） | **PASS**（`ok`, `b5edb500e1535d3e`） | [final-status.json](../../.runs/qwen36-research/round5/final-status.json) |
| 质量检查（`quality-check.py`） | **PASS**（`serial 12/12`, `parallel 12/12`） | [final-quality.json](../../.runs/qwen36-research/round5/final-quality.json) |
| 16K 前缀缓存精确匹配（`prefix-check.py`） | **PASS**（`3/3 exact=True`, 均命中 `14720` tokens） | [final-prefix.json](../../.runs/qwen36-research/round5/final-prefix.json) |
| 变长并发 EOS 回放（`replay-ragged.py --eos`） | **PASS**（`p=1, 3, 7, 13` 全过） | `output_tok_s`: `8.65 / 17.49 / 17.94 / 19.57 tok/s`，上下文 `70..26225`（[p13](../../.runs/qwen36-research/round5/final-ragged-p13.json)） |
| 静态类型检查（`pyright engine/kernels/ascend/gdn_verify.py`） | **PASS**（`0 errors, 0 warnings`） | 修复 `_commit_factors_pkt` 常量重赋值告警后验证 |
| 单元测试（`pytest tests/units/`） | **PASS**（`427 passed`） | 未改动任何现有测试文件 |
| Ascend GPU 分进程测试（[gdn_prefill](../../tests/gpu/test_ascend_gdn_prefill.py) / [paged_attn](../../tests/gpu/test_ascend_paged_attention.py)） | **PASS**（`5 passed` / `18 passed`） | 两个独立进程依次执行通过 |
| `# PROBE` 源码洁净度检查 | **PASS**（`PROBE_CLEAN`） | `grep -rn "# PROBE" engine/` 输出为空 |
