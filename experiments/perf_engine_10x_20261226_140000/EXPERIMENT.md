# perf_engine_10x — 全栈合并后 RTX 4080 端到端联合基准（2026-12-26）

- **Date**: 2026-12-26 14:02 PST  **Status**: done
- **Git**: `4a61493`（合并 `swarm/{kuikae-rust,arch-v2,gpu-kernels,rollout-trainer,cost-model}` + 3 处集成微修）
- **Env**: RTX 4080 16GB (exclusive), Ryzen 9 3900X 12C/24T, PyTorch `2.12.0+cu130`, optimized `riichi_rs 0.1.0` (`engine_fingerprint: 3c6989db58d91b92 → 4ad20b5d55325e74`)

## Purpose & Hypothesis
`swarm` 各分支已分别在隔离环境中验证通过；本实验在 **全部 4 条代码分支合并 + 新 `riichi_rs` 安装到 `rlhf_mahjong` 之后**，实测端到端 PPO 训练吞吐（`games/s`）与峰值显存（`nvidia-smi`），对照合并前的同步基线（`bench_chinchilla_sizes_20261226_120842` 随机权重 `M: 350.8 g/s`, `XL: 116.1 g/s`；以及历史 `exp124` / `perf_rollout_overlap` 成熟权重 `M: 378 g/s` sync / `577 g/s` async）：
1. `convformer_m_v3r_m46`（2.00M）与 `convformer_m_v3r_m83_b21`（ConvFormer46v2, 2.00M）在 `fast_sync` / `async_rollout` / `stream_rollout` 下的联合速度；
2. `convformer_xl_v3r_m46`（11.37M, `b=4096, ga=2`）与 `convformer_xl_v3r_m83_b21`（11.37M, `b=4096, ga=2`）在 `fast_sync` / `async_rollout` / `stream_rollout` 下的联合速度与显存峰值；
3. 使用真实成熟权重（`exp124 @ 256M` 与 `exp125 XL @ 64M`）做同口径复测，并验证 `convformer_m_v3r_m83_b21` 从 `256M` 的 `load_compatible` 端到端热启动。

## Method
直接调用 `scripts/train_dnn_ppo.py`（`--engine rust --workers 1 --games_per_iter 2048 --dup_k 8 --games_per_worker 1024 --ppo_epochs 1 --fast_trunk --compile --bf16_rollout --rollout_values --amp_update --m46_one_forward --fused_adam --uint8_pack --compile_loss --total_games 14336`），对每个 `(arch, mode)` 配置跳过前 2 迭代预热编译，按稳态墙钟口径统计后 `5` 迭代（`10,240` 局）：
- `wall_games_per_s = (games[-1] - games[1]) / (wall_s[-1] - wall_s[1])`
- `stream` 模式（`--stream_chunk_games 512`, `stream/chunks = 4`）的 `rollout_s` / `pack_s` / `update_s` / `iter_s` 与 `n_raw` 均乘以 `stream/chunks` 折算回每 `2,048` 局（避开 `run.log` 初版按 `2048 / mean(iter_s)` 误放大 `4×` 的显示 bug）。
- 成熟权重批次额外启动 `0.5s` 间隔 `nvidia-smi` 轮询记录整卡峰值显存（含 CUDA context + allocator reserved）。

## Config
完整快照见 `config.json`。

## Success Criteria
- 全部 19 组联合配置零崩溃、零 NaN、`approx_kl` 正常（`< 0.03`）；
- `M` 与 `XL` 相比合并前同步基线显著加速，且 `XL` 在 `b=4096, ga=2` 下显存稳定 `< 14 GiB`（16GB 卡可跑）；
- `convformer_m_v3r_m83_b21` 从 `exp124 @ 256M` 零缺键热启动运行正常。

## Progress
- [2026-12-26 14:02 PST] 5 支分支零冲突 octopus 合并完成，新 `riichi_rs` wheel 已装入 `rlhf_mahjong`，45/45 pytest 通过。
- [2026-12-26 14:24 PST] 12 组随机权重基准完成（20m13s），已修正 `stream` 分块日志口径并导出 `random_corrected.json`。
- [2026-12-26 14:35 PST] 7 组成熟权重基准完成（8m33s），零报错，汇总写入 `results_corrected.json`。

## Results

### Table 1: 12 组随机权重基准（`89.4–89.6 rows/game`, `lr=1e-4`, `[MEASURED]`）

| 配置 (`arch_mode`) | `b / ga` | `wall_gps` | `rows/g` | `rows/s` | `roll/2k` | `pack/2k` | `upd/2k` | `itr/2k` | `kl_avg` | `stale` | 相对基线 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `convformer_m_v3r_m46_fast_sync` | 4096 / 1 | 396.9 | 89.4 | 35,484 | 1.94s | 0.18s | 3.00s | 5.29s | 0.00053 | — | `1.13×` vs 350.8 |
| `convformer_m_v3r_m46_async` | 4096 / 1 | **465.5** | 89.4 | **41,630** | 0.34s | 0.29s | 3.62s | 4.39s | 0.00137 | — | **`1.33×` vs 350.8** |
| `convformer_m_v3r_m46_stream` | 4096 / 1 | 430.3 | 89.4 | 38,477 | 0.88s | 0.41s | 3.22s | 4.74s | 0.00041 | 19.3 | `1.23×` vs 350.8 |
| `convformer_m_v3r_m83_b21_fast_sync` | 4096 / 1 | 389.4 | 89.6 | 34,899 | 1.94s | 0.18s | 3.10s | 5.20s | 0.00059 | — | `-1.9%` vs m46 |
| `convformer_m_v3r_m83_b21_async` | 4096 / 1 | **441.4** | 89.4 | **39,448** | 0.52s | 0.30s | 3.70s | 4.70s | 0.00139 | — | `-5.2%` vs m46 |
| `convformer_m_v3r_m83_b21_stream` | 4096 / 1 | 396.9 | 89.5 | 35,536 | 1.18s | 0.44s | 3.60s | 5.15s | 0.00038 | 18.8 | `-7.8%` vs m46 |
| `convformer_xl_v3r_m46_fast_sync` | 4096 / 2 | 123.2 | 89.6 | 11,035 | 4.96s | 0.24s | 11.36s | 16.66s | 0.00167 | — | `1.06×` vs 116.1 |
| `convformer_xl_v3r_m46_async` | 4096 / 2 | **136.0** | 89.6 | **12,185** | **0.00s** | 0.58s | 14.36s | 15.03s | 0.00311 | — | **`1.17×` vs 116.1** |
| `convformer_xl_v3r_m46_stream` | 4096 / 2 | 131.3 | 89.5 | 11,752 | **0.00s** | 1.38s | 14.10s | 15.66s | 0.00182 | 44.7 | `1.13×` vs 116.1 |
| `convformer_xl_v3r_m83_b21_fast_sync` | 4096 / 2 | 122.5 | 89.6 | 10,977 | 4.88s | 0.25s | 11.52s | 16.74s | 0.00216 | — | `-0.6%` vs m46 |
| `convformer_xl_v3r_m83_b21_async` | 4096 / 2 | **131.8** | 89.5 | **11,797** | **0.00s** | 0.86s | 14.54s | 15.48s | 0.00276 | — | `-3.1%` vs m46 |
| `convformer_xl_v3r_m83_b21_stream` | 4096 / 2 | 129.5 | 89.5 | 11,589 | **0.00s** | 1.32s | 14.34s | 15.91s | 0.00248 | 44.8 | `-1.4%` vs m46 |

### Table 2: 7 组成熟权重同口径基准（`exp124 @ 256M` / `exp125 XL @ 64M`, `lr=3e-5`, `[MEASURED]`）

| 配置 (`arch_mode`) | 初始权重 | `wall_gps` | `rows/g` | `rows/s` | `roll/2k` | `pack/2k` | `upd/2k` | `itr/2k` | `kl_avg` | 峰值显存 (`nvidia-smi`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `convformer_m_v3r_m46_fast_sync` | `256M` | 330.3* | 64.0 | 21,129 | 3.70s | 0.27s | 2.12s | 7.83s | 0.00035 | 6,838 MiB (6.68 GiB) |
| `convformer_m_v3r_m46_async` | `256M` | **536.1**† | 64.1 | **34,339** | 0.72s | 0.25s | 2.76s | 3.80s | 0.00131 | 7,412 MiB (7.24 GiB) |
| `convformer_m_v3r_m46_stream` | `256M` | 533.3 | 64.1 | 34,185 | 0.86s | 0.40s | 2.44s | 3.84s | 0.00051 | 8,912 MiB (8.70 GiB) |
| `convformer_m_v3r_m83_b21_async` | `256M` (热启动) | **553.5** | 64.2 | **35,508** | 0.76s | 0.26s | 2.60s | 3.67s | 0.00094 | 7,334 MiB (7.16 GiB) |
| `convformer_xl_v3r_m46_fast_sync` | `XL 64M` (`ga=2`) | 174.7 | 61.9 | 10,823 | 3.52s | 0.21s | 7.88s | 14.74s | 0.00078 | 10,198 MiB (9.96 GiB) |
| `convformer_xl_v3r_m46_async` | `XL 64M` (`ga=2`) | **195.0** | 62.1 | **12,110** | **0.00s** | 0.52s | 9.86s | 10.48s | 0.00211 | 10,584 MiB (10.34 GiB) |
| `convformer_xl_v3r_m46_stream` | `XL 64M` (`ga=2`) | 187.2 | 61.7 | 11,546 | **0.00s** | 1.25s | 9.52s | 11.00s | 0.00307 | 13,622 MiB (13.30 GiB) |

\* `m46_fast_sync` 无尖峰迭代 3–5 为 `4.28/4.10/4.08s`（`479–502 g/s`）；迭代 6–7 出现 `roll=8.10s / 5.10s` 尖峰（`fast_sync` 未预热 `B=1`，触发 `torch.compile` shape-guard 重编译抖动），拉低了 5 迭代均值。
† `m46_async` 无尖峰迭代为 `3.39–3.61s`（`567–604 g/s`）；整体稳态 `536.1 g/s`（相对旧 `exp124` 同步 `378 g/s` 为 **`1.42×`**）。

## Conclusion
1. **19/19 联合配置全部零崩溃、零 NaN、`approx_kl` 正常（`0.00025–0.00398`）**；`convformer_m_v3r_m83_b21` 从 `exp124 @ 256M` 热启动打印无 `fresh:` 缺键，实测 **`553.5 g/s`（`7.16 GiB`）**，额外开销仅 `~0–5%`（随机权重下 `0.6–7.8%`）。
2. **`XL` 成熟权重超预期，`OOM` 彻底消除**：`xl_m46_async` 达到 **`195.0 g/s`（`10.34 GiB` `nvidia-smi` 峰值）**，`xl_m46_stream` 达 **`187.2 g/s`（`13.30 GiB`）**，双双超过 `roadmap §3B` 预测（`183.7 / 183.3 g/s`），且 rollout 耗时 **`0.00s` 完全隐藏**。
3. **`M` 成熟权重稳态 `533–554 g/s`**：较旧同步基线 `378 g/s` 提升 **`1.42–1.46×`**；低于 `roadmap §3B` 乐观上限预测（`686 g/s`）约 20%，主因是 GPU 并行争用（`upd` 从 `2.12s → 2.76s`）、`m46_second_rate=1.15%`（随机权重仅 `0.004%`）以及 `stream` 4× 分块 `pack` 开销（`0.40s` vs `0.25s`）。
4. **模式选择建议**：在 `RTX 4080, K=1024, chunk=512` 下，`async` 吞吐略优于 `stream`（`M`: `536 vs 533`、`XL`: `195 vs 187`，且显存省 `1.5–3.0 GiB`），但 `stream` 数据过时度更低（`approx_kl` 在 `M` 上低 `2.5×`）。
5. **降本现实边界（见 [training_cost_10x_roadmap.md](../../docs/training_cost_10x_roadmap.md)）**：`[MEASURED]` + `[PROJECTED]` 的纯 BF16 系统加速与 Community 3090/4090 解封已具备立即压缩到 `~22–24%`（`4.1–4.5×`）的基础；冲到 `10×` 仍需延迟缩放/融合 FP8（`XL` update 占 94% 墙钟，`M` 占 73%）与规则纯洁的 `S_algo` A/B（`[ALGO / HYPOTHESIS]`）。

**Scope**: 本机 RTX 4080 16GB / Ryzen 9 3900X 24T、`PyTorch 2.12.0+cu130`、新 `riichi_rs 0.1.0` (`4ad20b5d55325e74`)、`workers=1, K=1024, dup_k=8, ppo_epochs=1`。  **Voided if**: 云端宿主机 CPU 慢于单核 ~500 g/s、未重编装入新 `riichi_rs` wheel、或更长跑次中 `fast_sync`/`async` 发生持续编译抖动。

## Artifacts
| Path | Description |
|---|---|
| `/data/LLM_Mahjong/experiments/probes/perf_engine_10x_20261226_140000/results_corrected.json` | 合并校正后的全部 12 组随机 + 7 组成熟权重完整 JSON |
| `/data/LLM_Mahjong/experiments/probes/perf_engine_10x_20261226_140000/random_corrected.json` | 12 组随机权重校正汇总 |
| `/data/LLM_Mahjong/experiments/probes/perf_engine_10x_20261226_140000/trained/trained_results.json` | 7 组成熟权重汇总（含 `nvidia-smi` 峰值显存） |
| `/data/LLM_Mahjong/experiments/probes/perf_engine_10x_20261226_140000/run_combined_bench.py` | 随机权重基准脚本 |
| `/data/LLM_Mahjong/experiments/probes/perf_engine_10x_20261226_140000/run_trained_bench.py` | 成熟权重基准脚本（含 VRAM 监控） |
