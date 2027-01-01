# bench_chinchilla_sizes — Chinchilla 6 档尺寸（0.52M → 11.37M）本机吞吐与 IsoCost 定价基准（2026-12-26）

- **Date**: 2026-12-26 12:08 PST  **Status**: done (14m38s)
- **Git**: `3d1c931` (plus `src/agents/dnn/arch_zoo.py` scaling rungs registered)
- **Env**: RTX 4080 16GB (exclusive), PyTorch `2.12.0+cu130`, `riichi_rs` (`conda env rlhf_mahjong`); `$0` local

## Purpose & Hypothesis
`exp124` Stage 2 已证实 2.0M `ConvFormer-M` 在 256M 局后进入平台；而规划 Chinchilla IsoCost 规模律预注册前，需要精确测得 `ConvFormer46` 从 `0.52M` 到 `11.37M` 全部 6 档尺寸（固定 `dh=32`）在真实端到端 PPO 流水线（Rust rollout + pack + update + `compile` + `bf16`）里的吞吐（`局/秒`）与显存峰值——因为 Rust 仿真与派发有固定每局开销，小模型未必按参数比例便宜。

## Method
- 6 档尺寸（均已注册进 `arch_zoo.py`，统一 `v3r` + 46 槽头）：
  - `convformer_xs_v3r_m46` (`96×4×3`, 0.518M)
  - `convformer_s_v3r_m46` (`128×5×4`, 1.098M)
  - `convformer_m_v3r_m46` (`160×6×5`, 2.004M)
  - `convformer_ml_v3r_m46` (`192×10×6`, 4.646M)
  - `convformer_l_v3r_m46` (`256×8×8`, 6.630M)
  - `convformer_xl_v3r_m46` (`288×11×9`, 11.368M)
- **独立子进程隔离**：每一档尺寸单独起一个 Python 子进程执行，避免 `torch.compile` inductor 缓存和显存池跨模型污染。
- **Gate 1（bf16 compile 数值校验）**：给零初始化输出头加 `0.02 * randn` 扰动后，对比 eager `fast_convformer` 与 `enable_fast_convformer(compile=True)` 在 batch `[1, 37, 128, 512, 1024, 2048]` 下的输出有限性与最大绝对误差（门槛 `max|logit_diff| < 0.1`）。
- **Gate 2（端到端 PPO 训练吞吐）**：对齐 `exp124 A` 同步配方（`games_per_iter=2048, dup_k=8, games_per_worker=1024, bf16_rollout=True, rollout_values=True, fast_trunk=True, compile=True, amp_update=True, ppo_epochs=1`）。
  - 全 6 档均测 `microbatch=2048 × grad_accum=2`（等效 batch 4096，确保 XL 11.37M 在 16 GB 上稳定不 OOM）；
  - `xs / s / m / ml / l` 额外测 `batch=4096 × grad_accum=1` 以量化 `2048×2` vs `4096×1` 的吞吐比。
  - 每配置先跑 2 个预热迭代（完成动态 shape 编译），重置显存峰值后计时 5 个稳态迭代（10,240 局），记录 `rollout_s / pack_s / update_s / iter_s / games_per_s / peak_vram_gib`。
- **IsoCost 定价折算**：用既有 Secure RTX 3090 (`$0.50/h`) 对本机 4080 的实测系数（`M` 同步 `340 / 378 ≈ 0.90×`）折算各尺寸 `$/10M 局` 及 `$5 / $15 / $40` 可达局数。

## Config
完整快照见 `config.json`。

## Success Criteria
- 全部 6 档尺寸通过 Gate 1（无 NaN、`max|logit_diff| < 0.1`）；
- 全部 6 档尺寸完成 5 个稳态端到端 PPO 迭代无 OOM，产出完整吞吐表与 Secure 3090 IsoCost 预算表。

## Progress
- [2026-12-26 12:08 PST] 初始化实验记录与配置快照，等待 `adv_gns_diag` 释放 GPU 后运行。
- [2026-12-26 12:48 PST] 全部 6 档 × 11 组隔离配置跑完，总耗时 `876.7s`（`14m38s`），11/11 通过 Gate 1（`max_logit_diff <= 0.0078`）且零 OOM。

## Results

| 架构 | 参数 | 配置 | Gate1 maxdiff | Roll / Pack / Upd (s) | 总 iter (s) | 4080 局/s | 显存 (GiB) | 折算 3090 局/s | $/10M 局 | $5 / $15 / $40 可达局数 |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---|
| `xs` (96×4×3) | 0.518M | 2048×2 | 0.0039 | 1.82 / 0.22 / 1.42 | 3.46 | 591.0 | 2.49 | 531.9 | **$2.61** | 19.1M / 57.4M / 153.2M |
| `xs` (96×4×3) | 0.518M | 4096×1 | 0.0039 | 1.78 / 0.21 / 1.27 | 3.26 | **627.9** | 3.57 | 565.1 | **$2.46** | 20.3M / 61.0M / 162.7M |
| `s` (128×5×4) | 1.098M | 2048×2 | 0.0039 | 1.97 / 0.22 / 2.02 | 4.21 | **486.7** | 3.18 | 438.0 | **$3.17** | 15.8M / 47.3M / 126.1M |
| `s` (128×5×4) | 1.098M | 4096×1 | 0.0039 | 1.97 / 0.22 / 2.19 | 4.37 | 468.6 | 4.92 | 421.8 | $3.29 | 15.2M / 45.6M / 121.5M |
| `m` (160×6×5) | 2.004M | 2048×2 | 0.0039 | 2.40 / 0.22 / 3.21 | 5.84 | **350.8** | 4.03 | 315.8 | **$4.40** | 11.4M / 34.1M / 90.9M |
| `m` (160×6×5) | 2.004M | 4096×1 | 0.0039 | 2.34 / 0.22 / 3.37 | 5.92 | 345.9 | 6.59 | 311.4 | $4.46 | 11.2M / 33.6M / 89.7M |
| `ml` (192×10×6) | 4.646M | 2048×2 | 0.0049 | 3.33 / 0.22 / 6.22 | 9.78 | **209.4** | 6.45 | 188.5 | **$7.37** | 6.8M / 20.4M / 54.3M |
| `ml` (192×10×6) | 4.646M | 4096×1 | 0.0049 | 3.27 / 0.25 / 6.40 | 9.92 | 206.4 | 11.37 | 185.8 | $7.47 | 6.7M / 20.1M / 53.5M |
| `l` (256×8×8) | 6.630M | 2048×2 | 0.0059 | 3.58 / 0.22 / 7.02 | 10.82 | **189.3** | 6.92 | 170.3 | **$8.15** | 6.1M / 18.4M / 49.1M |
| `l` (256×8×8) | 6.630M | 4096×1 | 0.0059 | 3.54 / 0.25 / 7.15 | 10.94 | 187.2 | 12.19 | 168.4 | $8.25 | 6.1M / 18.2M / 48.5M |
| `xl` (288×11×9) | 11.368M | 2048×2 | 0.0078 | 5.12 / 0.22 / 12.30 | 17.65 | **116.1** | **9.77** | 104.5 | **$13.30** | 3.8M / 11.3M / 30.1M |

## Conclusion
1. **11/11 配置通过 Gate 1**（`bf16 + compile blocks-only` 数值误差 ≤ `0.0078`，远低于 `0.1` 门槛）。
2. **意外工程红利：`microbatch=2048 × grad_accum=2` 在 `s / m / ml / l` 上反而比 `4096×1` 快 1–4%，且显存几乎减半**（`l`: `12.19G → 6.92G`; `xl`: `9.77G`）。这意味着 `exp134`（`XL 11.4M`）在 **24 GB Secure RTX 3090 上改用 `2048×2` 即可彻底消除 OOM**（即便保留流式 rollout 也留有充裕显存）。
3. **固定每局开销主导小模型成本**：`xs`（0.518M）参数是 `xl`（11.37M）的 `1/22`，但单局成本仅为 `1/5.1`（`$2.61` vs `$13.30` / 10M 局）；而且 **`l`（256×8×8, 6.63M）比 `ml`（192×10×6, 4.65M）参数多 43%，却只贵 10.6%**（`$8.15` vs `$7.37` / 10M 局），因为 8 层宽块比 10 层窄块的派发与串行开销更低。
4. **Chinchilla IsoCost 预算参考**（新增 `xs / s / l` 三档，复用已有 `m` 与 `xl` 曲线）：
   - `xs` `0→64M` ≈ `$16` + `s` `0→64M` ≈ `$20` + `l` `0→64M` ≈ `$52` → **全套 5 档（`0.52M / 1.1M / 2.0M / 6.6M / 11.4M`）齐至 64M 新增总价仅 ≈ `$88`**（若选 `ml` 则 ≈ `$83`，但 `l` 性价比明显更高）。

**Scope**: 本机 RTX 4080 16GB、`PyTorch 2.12.0+cu130`、`riichi_rs`、同步模式（`games_per_iter=2048, dup_k=8, compile=True, bf16_rollout=True, rollout_values=True, amp_update=True`）。3090 `$0.50/h` 为按 `0.90×` 经验系数折算（实际发射需在前 10 分钟实测校验）。  **Voided if**: 云机 CPU/单核频率明显低于 4080 宿主，或改用流式 rollout（预计提速 ~15–25%）。

## Artifacts
| Path | Description |
|---|---|
| `/data/LLM_Mahjong/experiments/probes/bench_chinchilla_sizes_20261226_120842/results.json` | 完整 11 组吞吐、Gate 1 与 IsoCost 折算 JSON |
| `experiments/bench_chinchilla_sizes_20261226_120842/run_bench.py` | 隔离子进程基准脚本（未入库） |
| `experiments/bench_chinchilla_sizes_20261226_120842/run.log` | 完整运行日志 |
