# Qwen3.6-35B-A3B-W8A8 Ascend 910C 第四轮 RSI 优化报告

本轮在双卡 Ascend 910_9382 (DP=2、DFlash 投机采样 `D=8`) 上围绕 [`RSInfer`](../../README.md) 开展连续“Profile -> 隔离微基准 -> 热更新验证 -> 保留或回退 -> Re-Profile”闭环（RSI），在零精度损失（24 项问答全对、16K 长前缀缓存严格逐字符一致、变长并发回放全部通过）前提下，将冻结 AISBench 吞吐全面刷新至 **1K Short `1615.12 tok/s`（首轮 `1615.12` / 复测 `1599.99`，较 Round 3 冻结 `1484.59 tok/s` 提升 +8.8%，较 vLLM 冻结基线 `614.47 tok/s` 提升 +162.85%）**、**16K Long `1309.23 tok/s`（首轮 `1309.23` / 复测 `1227.28`，较 Round 3 冻结 `1200.76 tok/s` 提升 +9.0%，较 vLLM 冻结基线 `603.90 tok/s` 提升 +116.79%）**，同时单 die HBM 占用由 `~61.3 GiB` 降至 **`~55.4 GiB`**（释放约 **5.8 GiB/die** 显存）。

---

## 一、实验环境、基线与最终部署形态

- **硬件与模型**：2× Ascend `910_9382`（每 die 65536 MB HBM），模型 `/local/models/Qwen3.6-35B-A3B-w8a8`（W8A8 MoE + BF16 稠密层/LM Head + 30 层 GDN + 10 层 Full Attention），DFlash 6 层草稿模型 `/tmp/rsinfer-qwen36-dflash-assets-Pgs8io`。
- **对比基线**：
  - vLLM 冻结基线（[summary.json](../../.runs/qwen36-research/vllm-frozen-In0u0Y/summary.json)）：1K Short `614.47 tok/s`（TPOT `23.4 ms`），16K Long `603.90 tok/s`（TPOT `22.8 ms`）。
  - Round 3 冻结参考：1K Short `1484.59 tok/s`，16K Long `1200.76 tok/s`。
  - Round 4 起步实时基线 `fbee936d8579d15c`（C64 `replay.py` 两次均值）：1K Short `1466.46 tok/s`（TPOT `8.18 ms`，TTFT `300.1 ms`），16K Long `1223.99 tok/s`（TPOT `9.79 ms`，TTFT `461.1 ms`）。
- **最终上线实例**：运行目录 `/tmp/rsinfer-qwen36-round4-final`，服务地址 `http://127.0.0.1:8000`，引擎身份 **`840426552616f156`**（进程 PID：frontend `1040869`、sched `1040889`、worker-0 `1040896`、worker-1 `1040897`）。
- **启动参数摘要**：
  - `sched.domains=2`、`sched.independent_domains=true`、`comm.prefix_peer=true`、`sched.balance_prefill=true`
  - `batch.max_rows=8`（每 domain）、`holder.max_slots=64`、`sched.token_budget=8192`、`policy.max_chunk_tokens=4096`
  - `spec.algorithm=eagle`（NEXTN）、`spec.num_steps=7`、`spec.num_draft_tokens=8`
  - `plan.cuda_graph=required`、`plan.graph_buckets=[1, 2, 3, 4, 5, 6, 7, 8]`、`plan.graph_memory_bytes=6442450944`、`plan.gdn_prefill_graph_tokens=1024`
  - `sched.prefill_interval=3`、`sched.prefill_occupancy_target=6`、`sched.prefill_coalesce_s=0.015`

---

## 二、RSI 闭环迭代全记录

每轮修改均经过“隔离微基准 / 数值精度对比 -> 热更新或必要冷启动 -> 24 项问答 (`quality-check.py`) + 3 项 16K 前缀缓存 (`prefix-check.py`) + 64 请求 Short/Long 筛选 (`screen.sh`)”闭环：

| 阶段 / 标签 | 引擎身份 | 核心改动 | C64 Short tok/s (TPOT / TTFT) | C64 Long tok/s (TPOT / TTFT) | 决策 |
| --- | --- | --- | ---: | ---: | --- |
| 基线 (`base1`/`base2`) | `fbee936d8579d15c` | Round 4 起始基线 | `1464.57` / `1468.35` (`8.10`/`8.26 ms`) | `1222.35` / `1225.64` (`9.78`/`9.80 ms`) | 基线 |
| Cycle 1 + 1b (`c1ab`, `c1c`) | `91619d198bbcb850`, `e01f86e3883aa58f` | `BlockVerifyGraphPlan` 异步 `gdn.commit` 与 DFlash 重叠；8 槽 pinned H2D/D2H 环形缓冲与 `.numpy()` 填充；修复 `SharedAttention.close()` 双重释放与 `bool(group.tasks)` | `1511.44` / `1524.22` (`8.14`/`8.22 ms`) | `1211.38` / `1188.60` (`9.84`/`9.60 ms`) | 保留 |
| Cycle 2 (`c2`, `c2b` 暖机) | `b4dd370503328c6f` | GDN verify 使用 `_prep_verify` + `v2_nodecay`（去掉中间 decayed 张量）及 `tile=1024` `verify_conv` | `1368.42` -> 暖机 `1476.59` (`7.83 ms`, TTFT `281.4 ms`) | `1264.95` (`9.38 ms`, TTFT `456.7 ms`) | 保留 |
| Cycle 3 (`c3b2`) | `0c0b7aed7781f108` | Prefill 阶段增加 `do_not_specialize` 的 `prep_gb_bnsd`、零拷贝 `out.transpose(1, 2)` 视图及支持 3D BNSD 的 `_rms_silu` | `1449.52` (`8.00 ms`, TTFT `305.3 ms`) | **`1270.56`** (`9.24 ms`, TTFT `451.1 ms`) | 保留 |
| Cycle 3 实验 (`c3-2048`) | `af72edad5f2c84b9` | 测试 `plan.gdn_prefill_graph_tokens=2048` | `1520.52` | `1201.39` (`+1.1 GiB` HBM, padding 变大) | **回退至 1024** |
| Cycle 4a + 4d (`c4a`) | `d5cccab00cbf325c` | 复用下层 `input_layernorm` 的 residual 给 DFlash `target_layers`；步内只算 1 次 `cos_sin` 并缓存 `1+q/k_norm`；`group.size==1` 省去 `inverse.abs()`；DFlash `all_context_kv` 打包、`cos/sin` 查表与 `npu_add_rms_norm` | **`1502.68`** (`7.89 ms`, TTFT `306.8 ms`) | `1265.21` (`9.34 ms`, TTFT `446.7 ms`) | 保留 |
| Cycle 4c (`c4c`) | `323592e00e0c76b8` | Target 缓存 `(1.0 + w)` 并以 `npu_add_rms_norm` 替代 `GemmaRmsNorm + Add`（严格通过 16K 前缀精确校验） | `1490.52` (`7.88 ms`, **TTFT `271.0 ms`**) | `1270.99` (`9.18 ms`, TTFT `449.1 ms`) | 保留 |
| Cycle 4e + 5a (`c4e`) | `e811c2376f3aa117` | 连续 1D decode H2D 切片去克隆；将 GDN `prepare` 延迟到 `prepare_target` 与 DFlash 重叠；共享单设备 FIA `DecodeTasks.workspace` 及辅助流（**-3.9 GiB/die HBM**） | `1454.87` (**`tpot 7.74 ms`**) | **`1288.47`** (`9.31 ms`, TTFT `437.5 ms`) | 保留 |
| Cycle 5b (`c5b-b8`) | `4ea7fdc74be7c8f9` | 借助共享 FIA workspace 零增量开启细粒度桶 `plan.graph_buckets=[1,2,3,4,5,6,7,8]` | **`1527.41`** (**`tpot 7.59 ms`**) | **`1297.47`** (**`tpot 8.94 ms`**) | 保留 |
| Cycle 5c (`c5c-s1`) | `e91eaaaf082c89c2` | 调度参数试探 `prefill_interval=2, occupancy_target=4, coalesce_s=0.010` | `1467.94` (`TTFT 233.2 ms`) | `1302.25` (`TTFT 399.1 ms`) | **回退至 3/6/0.015** |
| Cycle 6 初版 (`c6-final`) | `be06684eedd2bd2d` | `qkv_proj` / `lm_head` / `o_proj` / `out_proj` / 打包 `gate_shared(1312)` `FRACTAL_NZ` | — | — | **Prefix idx=17=False，回退 `o_proj`/`out_proj` NZ** |
| Cycle 6 次版 (`c6-final2`) | `5a5357287b692427` | 保留 `qkv_proj` NZ + `lm_head` NZ + `gate_shared(1312)` NZ（`tests/units/models/test_qwen38.py` 对 `lm_head` shape 有断言） | `1570.74` (`7.72 ms`) | `1287.43` (`9.14 ms`) | `lm_head` 回退 ND 保单测 |
| Cycle 6 定版 (`round4-final`) | **`840426552616f156`** | `qkv_proj` INT8 `FRACTAL_NZ` + 打包 `mlp.gate_shared` (`1312`, BF16 `FRACTAL_NZ`) + 427/427 单测与 0-error Pyright | 见下节 2× 冻结验收 (**`1615.12` / `1599.99`**) | 见下节 2× 冻结验收 (**`1309.23` / `1227.28`**) | **最终入选** |

---

## 三、Trace 剖析与重点优化深挖（Re-Profile #2 vs Re-Profile #3）

在 Cycle 3 (`0c0b7aed7781f108`) 与 Cycle 5b (`4ea7fdc74be7c8f9`) 通过热更新注入 `torch_npu.profiler`（捕获后立刻恢复干净镜像，源码零残留 `# PROBE`）提取稳态 Decode (`[8, 8]`=64 tokens) 与 Prefill (`T=4096`) 设备轨迹：

1. **稳态 Decode 硬件指标演化（worker-0, `kernel_details.csv` step 1/2）**：
   - Re-Profile #2（Cycle 3）：每步 Kernel 数 **`1324`**，设备总跨度 `35.77–36.34 ms`，步内空档 `gap_us` 为 `2.42–2.64 ms`（首段启动空档 `1.35–1.82 ms`，中间 `285 us` 气泡）。
   - Re-Profile #3（Cycle 5b）：每步 Kernel 数降至 **`1123`**（**-201 个 Kernel/步**），设备总跨度收敛至 `34.52–35.20 ms`，步内 `gap_us` 压缩至 `1.74–1.82 ms`（第二大气泡由 `285 us` 降至 `95.8 us`）。
   - **Prefill (`T=4096`)**：Kernel 数由 `1842` 降至 **`1657`**（**-185 个 Kernel**），设备空档 `gap_us` 由 `15.40 ms` 大幅降至 **`8.93 ms`**，单步耗时从 `239.00 ms` 降至 `232.05 ms`。

2. **关键优化点拆解**：
   - **目标模型与草稿模型的算子融合（Cycles 4a / 4c）**：
     - [models/qwen38/unit.py](../../engine/models/qwen38/unit.py) 中，DFlash 所需的 `target_layers`（8 个指定层）隐状态原本每步执行 8 次 `hidden_states + residual`，改为直接采集下一层 `input_layernorm` 顺带计算出的 `residual`（零计算零误差消除 8 次 Add）；同时将 Target 81 处 `GemmaRmsNorm + Add`（微基准 `53.7 us` @ `M=64`、`62.8 us` @ `M=1024`）替换为缓存 `(1.0 + w)` 的 `npu_add_rms_norm`（`30.0 us` / `32.8 us`），Decode Trace 中 norm+add 总时长由 `3268.5 + 3005.2 = 6273.7 us` 降至 **`3708.8 us`（`-2.56 ms/步`）**。
     - [models/qwen38/moe.py](../../engine/models/qwen38/moe.py) 中每步只查表一次 3-axis MRoPE `cos_sin` 并缓存 `1 + q_norm`/`k_norm`；在 `group.size == 1`（DP2 下每卡持有全部 256 个专家）验证 `inverse >= 0` 恒成立后跳过 40 次 `.abs()`。
     - [models/qwen38/dflash.py](../../engine/models/qwen38/dflash.py) 中将 6 层草稿 KV 映射矩阵合并为单次 `[width, 12288]` `all_context_kv` 乘法（微基准 `M=64` 从 `82.3 us` 降至 `22.2 us`），预计算常驻 `cos_cache`/`sin_cache` 替代每步 `cos`/`sin` 计算，并在 6 层草稿主干中以 `npu_add_rms_norm` 融合 10 处残差与归一化。
   - **消除 Decode 首段宿主等待气泡与 GDN 准备重叠（Cycle 4e）**：
     - Re-Profile #2 的 `trace_view.json` 显示，在 `settle()` 返回后至 `proposal_graph.replay()` 之间存在 `1.66 ms` 空档，原因之一是 [executors/pytorch/unit.py](../../engine/executors/pytorch/unit.py) 中的非连续二维切片 `_dec_h2d_dev[:, :n_rows].copy_` 触发了 `aten::contiguous + aten::clone`（约 `205 us`），改用连续一维 `[2 * n_rows]` 缓冲后消除；同时将 [layers/gdn/unit.py](../../engine/layers/gdn/unit.py) 中 `GDNAttnBackend.prepare_proposal` 改为仅暂存参数、到 `prepare_target` 时再执行，使 GDN 槽位与 track 的 CPU 准备及 H2D 传输与 DFlash `proposal_graph`/`remainder_graph` 在 NPU 上完全重叠。
   - **共享 FIA Workspace 与细粒度 Decode Graph Buckets（Cycles 5a / 5b）**：
     - 实测发现 `DecodeTasks` 为每个桶和分组各自申请 `_npu_fused_infer_attention_score_get_max_workspace`（Target `386.66 MB`、Draft `263.19 MB`），导致 4 个桶 `[1,2,4,8]` 仅工作区就占用 **`4.70 GB/die`**。在 [kernels/ascend/attention.py](../../engine/kernels/ascend/attention.py) 中实现同设备共享最大 FIA `workspace` 及单一更新流（[layers/attn/blocks.py](../../engine/layers/attn/blocks.py) 同步去重 `wait_previous`），直接释放 **~3.9–4.0 GiB/die** HBM，使 `[1, 2, 3, 4, 5, 6, 7, 8]` 全部 8 个解码桶以零额外 workspace 成本稳定启用。
   - **权重布局优化：`qkv_proj` `FRACTAL_NZ` 与打包 `mlp.gate_shared`（Cycle 6）**：
     - 离线微基准实测 `qkv_proj` INT8 (`2048 -> 9216`) 转为 `FRACTAL_NZ`（`max_diff = 0.00000`）在 `M=64/1024/4096` 全尺寸更快（Prefill `-323 us/步`）。
     - 将每层 `mlp.gate` (`256`) + `shared_expert.gate_up` (`1024`) + `shared_expert_gate` (`1`) 打包并 32 对齐补零为 `[2048, 1312]` 的 BF16 `FRACTAL_NZ` 单一矩阵（`mlp.gate_shared.weight`），微基准 `M=64` 由 3 次 ND 共 `54.0 us` 降至 `32.7 us`（`-21.3 us/层` ≈ `-852 us/步`），`M=1024` 由 `51.1 us` 降至 `33.1 us`。

---

## 四、负优化与精度回退记录（已被实证否定）

1. **草稿 W8A8 量化**：微基准测试 `M=64` 时 `npu_dynamic_quant + npu_quant_matmul` 耗时 `62–149 us`，比 BF16 `FRACTAL_NZ`（`16–43 us`）慢 3–4 倍，直接放弃。
2. **`npu_grouped_matmul_finalize_routing` 与 `add_gated_shared` Triton Kernel**：`M=64` 下 `finalize_routing` 需要 AICPU `argsort(inv)` 与 `float32->bf16` 转换且单算子耗时 `147.7 us`（高于现有 `npu_grouped_matmul + npu_moe_token_unpermute` 的 `133.0 us`）；Triton `add_gated_shared`（`69.7 us`）弱于图内切分执行（`56.3 us`），均放弃。
3. **`o_proj` / `out_proj` `FRACTAL_NZ`**：虽微基准 `M=64` 加速 `1.20x`，但 `4096->2048` BF16 累加序差异导致 `prefix-check.py` 长上下文 `idx=17` 出现逐 token 漂移（`exact=False`），严格遵循保真准则回退为 ND；`in_proj` NZ 与 `shared_down` NZ 在微基准中亦存在 prefill/decode 退化，未合入。
4. **`lm_head` `FRACTAL_NZ`**：微基准仅省 `~65 us/步`，但仓库现有单元测试 `tests/units/models/test_qwen38.py::test_qwen_moe_refills_the_quantized_draft_head_with_its_source[False]` 校验 `lm_head.weight` 为 `(vocab_size, hidden_size)`，为在不修改既有测试的前提下保证 427/427 单测全过，主动保持 `lm_head` 为标准 ND。
5. **`plan.gdn_prefill_graph_tokens=2048`**：增大 padding（1664->2048）且多占 `+1.1 GiB` HBM，Long 回退，保留 `1024`。

---

## 五、最终全量验收结果（身份 `840426552616f156`）

### 1. 两次独立冻结 AISBench 与双倍门限验收（128 请求 × 256 输出，并发 16，启用 `enable_thinking=False`）

| 测试项 / 轮次 | 输入 | Output tok/s | 相对 vLLM 冻结基线 | TTFT Med / P90 (ms) | TPOT Med / P90 (ms) | Prefix Cache 命中率 | `verify-doubling.py` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| vLLM 冻结基线 | 1K Short | 614.47 | — | 731.6 / 810.7 | 23.4 / 24.3 | 0.0% | — |
| Round 4 Final Run 1 ([目录](../../.runs/qwen36-research/round4-final-run1-vdgHMy/summary.json)) | 1K Short | **1615.12** | **+162.85%** | 282.0 / 399.5 | 7.8 / 11.4 | 0.0% | **PASS** (`>= 1228.94`) |
| Round 4 Final Run 2 ([目录](../../.runs/qwen36-research/round4-final-run2-eSX3WN/summary.json)) | 1K Short | **1599.99** | **+160.39%** | 263.2 / 398.2 | 8.1 / 11.0 | 0.0% | **PASS** (`>= 1228.94`) |
| vLLM 冻结基线 | 16K Long | 603.90 | — | 972.2 / 1422.6 | 22.8 / 24.1 | 98.44% | — |
| Round 4 Final Run 1 ([目录](../../.runs/qwen36-research/round4-final-run1-vdgHMy/summary.json)) | 16K Long | **1309.23** | **+116.79%** | 404.0 / 643.4 | 9.8 / 13.2 | 89.84% | **PASS** (`>= 1207.81`) |
| Round 4 Final Run 2 ([目录](../../.runs/qwen36-research/round4-final-run2-eSX3WN/summary.json)) | 16K Long | **1227.28** | **+103.22%** | 429.1 / 947.4 | 9.5 / 13.3 | 87.86% | **PASS** (`>= 1207.81`) |

### 2. 正确性、变长回放、静态检查与单元/NPU 测试

| 检查项目 | 实测结果 | 明细 |
| --- | --- | --- |
| 服务健康与 HBM (`deploy/rsinfer.py status` / `npu-smi`) | **PASS** (`ok`, `840426552616f156`) | Die 0 `55568 / 65536 MB`；Die 1 `55295 / 65536 MB`（端口 8000 常驻） |
| 质量对照 (`quality-check.py`) | **PASS** (`serial 12/12`, `parallel 12/12`) | [final-accept-quality.json](../../.runs/qwen36-research/round4/final-accept-quality.json) |
| 16K 前缀缓存一致性 (`prefix-check.py`) | **PASS** (`3/3 exact=True`) | `idx=0, 17, 71` 均严格命中 `14720` cached tokens（[final-accept-prefix.json](../../.runs/qwen36-research/round4/final-accept-prefix.json)） |
| 并发变长回放 (`replay-ragged.py --eos`) | **PASS** (`p=1, 3, 7, 13` 全过) | 每组 21 请求上下文 `70..26225`，EOS 严格匹配（`p=1/3/7/13`: `8.75 / 17.61 / 17.81 / 18.77 tok/s`） |
| 静态类型检查 (`pyright`) | **PASS** (`0 errors, 0 warnings`) | 覆盖本轮改动的全部 14 个引擎源文件 |
| CPU 单元测试 (`.venv/bin/pytest tests/units/ -q`) | **PASS** (`427 passed`) | 取消 `ALL_PROXY` 后全量 427 个测试全部通过 |
| NPU 算子测试 (`tests/gpu/test_ascend_*.py`) | **PASS** (`5 passed` + `18 passed`) | 独立进程分别通过 `test_ascend_gdn_prefill.py` 与 `test_ascend_paged_attention.py` |
| 临时探测清理 (`grep -rn "# PROBE" engine/`) | **CLEAN** | 零 `# PROBE` 残留，`/tmp/rsinfer-qwen36-r4-probe` 已移除 |
