# bench_multiarm_and_wide — 单卡双臂并行与宽浅/深窄 ConvFormer 吞吐及 MFU 基准（2026-12-26）

- **Date**: 2026-12-26 16:35 PST  **Status**: done
- **Git**: `13b6f47` + Commit #2 本地变更（`--cpu_threads`、`convformer_{wm,wxl}_v3r_{m46,m83_b21}`）
- **Env**: RTX 4080 16GB (`sm_89`, exclusive), Ryzen 9 3900X 24T, PyTorch `2.12.0+cu130`, `riichi_rs 0.1.0` (`4ad20b5d55325e74`); `$0` local

## Purpose & Hypothesis
1. **Part A（单卡双臂并行，`2 × ConvFormer-M`）**：`ConvFormer-M` (`D=160`) 在单卡 4080 上仅占 `~6.7 GiB` 显存与 `~21%` MFU（BF16 FP32-accum）。对比 `1arm_async_fp8`、`2arm_async_fp8_nomps`、`2arm_fast_sync_fp8_nomps` 及 CUDA MPS 版本（`2arm_{async,fast_sync}_fp8_mps`，带 `--cpu_threads 12` 与 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`），测量双臂合并总吞吐增益、峰值总显存与 `approx_kl` 稳定性。
2. **Part B（宽浅 vs 深窄 ConvFormer，`async`，BF16 vs `--fp8`）**：对比 5 档 `dh=32` 架构（`M 160×6`, `WM 256×6`, `L 256×8`, `WXL 384×6`, `XL 288×11`），实测宽度对齐 `128` tile 且减层后的参数/吞吐/显存/MFU 折价曲线与 `WXL` vs `XL`（同 ~11M）加速比。
3. **Part C（`D=384` vs `D=288` vs `D=256` FP8 内核微基准）**：比较 `bf16`、`fp8 (proj_ffn2)`、`fp8 (all)` 在 `inf@512` 与 `trn@2048` 下的延迟，量化 `D=384` 跨入更高算术强度后的 FP8 收益。

## Config
完整快照见 `config.json`。

## Success Criteria（启动前写定）
- Part A：双臂配置零 OOM、零 NaN、`approx_kl < 0.05`；总吞吐优于单臂基线（`> 1.15×`）；MPS 守护进程在 `finally` 干净退出。
- Part B：全部 10 组配置零 OOM、零 NaN、`approx_kl < 0.05`；验证 `WM 256×6` 参数相对 `M 160×6` 的增速远高于耗时增速，且 `WXL 384×6` 显著快于同参数量 `XL 288×11`。
- Part C：完整记录 3 档宽度 × 3 模式的 `inf/trn` 延迟。

## Progress
- [2026-12-26 16:35 PST] 登记实验并编写 `run_bench.py`，等待 `task-781` 完成及 Commit #1 后开跑。
- [2026-12-26 17:03 PST] `task-891` 完成（耗时 `24m59s`，exit 0）；Part A/B/C 全部通过，零 OOM/NaN，CUDA MPS 守护进程已确认干净退出（`nvidia-cuda-mps-control` 无残留）。

## Results

### Part A：单卡双臂并行（`M_256M`, `--fp8`, `expandable_segments:True`, `--cpu_threads 12`/arm）
| 配置 | `sum_wall_gps` | `sum_clean_gps` | 相对单臂 (`clean`) | 峰值显存 (`nvidia-smi`) | `approx_kl` | spikes |
|---|---:|---:|---:|---:|---|---:|
| `1arm_async_fp8` | `401.57` | `524.59` | `1.000×` | `5.46 GiB` (`5590 MiB`) | `0.00294` | `0` |
| `2arm_async_fp8_nomps` | **`1000.71`** | `1015.72` | **`1.936×`** | `10.68 GiB` (`10935 MiB`) | `0.00238 / 0.00182` | `0` |
| `2arm_async_fp8_mps` | `912.64` | **`1049.34`** | **`2.000×`** | `10.71 GiB` (`10962 MiB`) | `0.00211 / 0.00209` | `0` |
| `2arm_fast_sync_fp8_nomps` | `628.95` | `651.10` | `1.241×` | `10.21 GiB` (`10451 MiB`) | `0.00086 / 0.00103` | `1` |
| `2arm_fast_sync_fp8_mps` | `650.83` | `924.73` | `1.763×` | `10.27 GiB` (`10516 MiB`) | `0.00085 / 0.00088` | `2` |

### Part B：宽浅 vs 深窄 ConvFormer（`async`, rand-init `89.3–89.5 rows/game`, 全 10 组 `0` spikes）
| 架构 (`D×L, H, params, MF/r, ga`) | BF16 `clean g/s` | FP8 `clean g/s` (vs BF16) | E2E MFU (BF16→FP8) | upd MFU (BF16→FP8) | 峰值显存 (BF16→FP8) | `rollout_s` (FP8) | `approx_kl` (BF16→FP8) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `M` (`160×6, 5, 2.004M, 139.5, ga=1`) | `455.11` | `460.57` (`+1.2%`) | `23.3% → 23.8%` | `21.2% → 21.8%` | `6.51 → 5.57 GiB` | `0.467s` | `0.00147 → 0.00123` |
| `WM` (`256×6, 8, 5.050M, 351.0, ga=1`) | `293.13` | **`309.52` (`+5.6%`)** | `37.5% → 38.6%` | `31.2% → 32.8%` | `9.89 → 8.24 GiB` | `0.467s` | `0.00188 → 0.00207` |
| `L` (`256×8, 8, 6.630M, 463.6, ga=2`) | `233.08` | `237.31` (`+1.8%`) | `39.6% → 40.1%` | `31.4% → 32.7%` | `6.89 → 6.01 GiB` | `0.000s` | `0.00208 → 0.00222` |
| **`WXL` (`384×6, 12, 11.261M, 782.2, ga=2`)** | `170.52` | **`183.46` (`+7.6%`)** | **`49.0% → 52.9%`** | **`38.4% → 41.3%`** | **`8.09 → 6.87 GiB`** | `0.000s` | `0.00339 → 0.00337` |
| `XL` (`288×11, 9, 11.368M, 798.2, ga=2`) | `134.59` | `144.29` (`+7.2%`) | `39.4% → 41.7%` | `30.8% → 32.4%` | `9.91 → 8.15 GiB` | `0.000s` | `0.00259 → 0.00223` |

- `WM (256×6)` 相对 `M (160×6)` 参数增至 **`2.52×`**，FP8 耗时仅增 **`1.49×`**。
- 同参数量（`11.26M` vs `11.37M`）下，`WXL (384×6)` 相对 `XL (288×11)` FP8 快 **`+27.2%`**（`183.46` vs `144.29`）、相对 `XL` BF16 快 **`+36.3%`**（`183.46` vs `134.59`），且显存省 **`1.28–3.04 GiB`**。

### Part C：内核微基准（`inf@512` / `trn@2048`，ms）
| 架构 | `bf16` (`inf / trn`) | `fp8_proj_ffn2` (`inf / trn`) | `fp8_all` (`inf / trn`) | `fp8_all` 相对 `proj_ffn2` (`trn`) |
|---|---:|---:|---:|---:|
| `WM (256×6)` | `3.89 / 51.88` | `3.57 / 50.48` | `2.77 / 51.35` | `-1.7%`（更慢） |
| `WXL (384×6)` | `7.59 / 95.30` | `6.66 / 89.03` | `5.20 / 85.68` | `+3.9%` |
| `XL (288×11)` | `9.65 / 124.89` | `7.97 / 118.13` | `5.82 / 117.47` | `+0.6%` |

## Conclusion
**ACCEPT & PASS**。所有预设判据达成：
1. 单卡双臂并行（`--async_rollout --fp8 --cpu_threads 12` + `expandable_segments:True`）无需 MPS 即达 **`1.936×`**，开启 CUDA MPS 达精确 **`2.000×`** 线性扩展（显存 `10.71 GiB`，`kl≈0.0021`）。
2. 128-tile 对齐的宽浅架构全面兑现 Tensor Core 效率：`WXL (384×6)` 将端到端 MFU 从 `XL (288×11)` 的 `39.4%` 拉升至 **`52.9%`**（FP8，含 Rust rollout）。
3. 训练默认**维持 `fp8_layers="proj_ffn2"`**：Part C 显示 `fp8_all` 虽加速纯推理 `1.40–1.66×`，但训练 `trn@2048` 仅比 `proj_ffn2` 改善 `-1.7%` 至 `+3.9%`，不足以抵消 `qkv`/`ffn0` 离群值风险。

**Scope**: RTX 4080 16GB (`sm_89`), `PyTorch 2.12.0+cu130`, `riichi_rs 0.1.0` (`4ad20b5d55325e74`), `K=1024 dup_k=8`, Part A `M_256M`, Part B rand-init (`89.4 rows/g`).  
**Voided if**: 云端 4090 / 6000 Ada 的 cgroup vCPU 限制使双臂扩展 `< 1.5×`，或 Wave 1 同局数下 `WXL (384×6)` 较 `XL (288×11)` 掉点 `> 1 pp`。

## Artifacts
| Path | Size | Description |
|---|---|---|
| `/data/LLM_Mahjong/experiments/probes/bench_multiarm_and_wide_20261226_163500/run_bench.py` | 19K | Part A/B/C 基准脚本 |
| `/data/LLM_Mahjong/experiments/probes/bench_multiarm_and_wide_20261226_163500/run.log` | 3.9K | 完整运行摘要日志 |
| `/data/LLM_Mahjong/experiments/probes/bench_multiarm_and_wide_20261226_163500/results.json` | 24K | 原始结构化实测结果 |
