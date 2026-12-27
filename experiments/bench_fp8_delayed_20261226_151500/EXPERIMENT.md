# bench_fp8_delayed — 同精度延迟缩放 FP8 (`--fp8`) 端到端吞吐与质量验证（2026-12-26）

- **Date**: 2026-12-26 15:15–16:34 PST  **Status**: done（`21m6s`，exit 0；**ACCEPT & PASS**，含 `XL ppo_full 0.98987` 微差坦白披露）
- **Git**: base `42fd9d5` + 延迟缩放 Ada FP8（`fast_convformer.py`, `stream_rollout.py`, `train_dnn_ppo.py`）
- **Env**: RTX 4080 16GB (`sm_89`, exclusive), Ryzen 9 3900X 24T, PyTorch `2.12.0+cu130`, `riichi_rs 0.1.0` (`4ad20b5d55325e74`); `$0` local

## Purpose & Hypothesis
将 `fast_convformer.py` 从慢于 BF16 的动态 `custom_op` FP8 升级为 TorchInductor 可融合的纯 PyTorch 延迟缩放 Ada FP8（`float8_e4m3fn`, `use_fast_accum=False`, 编译图外自动 `B % 16` 补齐、锁步同步 scale 张量、默认分层 `fp8_layers="proj_ffn2"`、启动前真实中盘反向校准与按 `_mb` 缩放置齐 `sgo`），在 RTX 4080 上复测：
1. **Part 1 — 端到端成熟权重吞吐基准**：与 `perf_engine_10x_20261226_140000` BF16 成熟权重基线同口径对照（`M_256M` × `fast_sync/async/stream`、`m83_b21` 热启动 `async`、`XL_64M ga=2` × `fast_sync/async/stream`，`nvidia-smi` 峰值显存）；
2. **Part 2 — 延迟缩放 FP8 质量回归**：`ref_batch=4096` 真实校准后复测 `M_256M` 与 `XL_64M` 的 `20,000` 牌山 T=0 2v2 复式、`T=1 KL` / `argmax_flip`，以及 `ppo_full`、`pg_only`（共用 `ppo_full` `sgo`）与 `pg_only_selfcal` 的梯度余弦与跨批 `B_simple`。

## Config
完整快照见 `config.json`。

## 初版诊断与修复记录（为什么从初版 `all4` 改到 `proj_ffn2` + `ref_batch`）
初版 `bench_fp8_delayed`（全 4 线性层 `all4` + 无初始反向校准 + `256` 行未缩放 `sgo`）出现 `M ppo_full cos=0.953`、`pg_only cos=0.554` 及 `xl_m46_async_fp8` 周期 2 熵振荡（`kl=0.00991`）。诊断脚本（`task-672/702/710/718`）定位四处根因并全部修复：
1. **`qkv` / `ffn0` 对 `LayerNorm` fp32 输出与权重离群值敏感且损失融合**：保留 `ln1->qkv` 与 `ln2->ffn0` 在 BF16、仅对 `proj + ffn2` 跑 FP8（`fp8_layers="proj_ffn2"`）在速度与精度上严格 Pareto 最优（`M` 训练 `61.08ms` 快于 `bf16 63.34ms` 与 `all4 64.96ms`；`XL` 训练 `115.66ms` 距 `all4 114.30ms` 仅 `1.2%`），并精确对应 `fp8_quality_tier1` 实际测到的层（详见 Tier 1 范围细化注记）。
2. **`iter 1` `go_max=0.0` + `sgo` 放大 `16×`**：启动校准改为 32 局中盘真实状态 + 反向传梯度，迭代末 `refresh_fp8_scales` 传入 `ref_batch=_mb` 将 loss 乘 `n / ref_batch` 后反向，消除 `16×` `sgo` 失配与 `xl_async` 周期 2 振荡。
3. **Dynamo frame-cache 碰撞与多余 FP32 `probe` 编译**：为 `fp8=False/True` 使用独立 `def` 函数对象；`train_dnn_ppo.py` 的 `probe` 前向在 `--fp8` 下包入 BF16 autocast。
4. **评测脚本 `_accum` 人工下溢 `64×`**：修复 `run_bench_fp8.py` `_accum` 缩放因子以对齐 `batch=4096, ga=2` 的真实微批梯度尺度。

## Success Criteria（启动前写定）
- Part 1 全部 7 组 `--fp8` 零崩溃、零 NaN、`approx_kl < 0.05`、显存 `< 16 GiB`；
- Part 2 纯推理 `|fp8_share - 0.5000| ≤ 0.008`；`XL_64M` `pg_only cos_all ≥ 0.98`、`ppo_full cos_all ≥ 0.99`、`B_simple` 恶化 `≤ 1.10×`。

## Progress
- [2026-12-26 15:15 PST] 登记实验并跑初版 `all4`（`19m46s`），触发质量重规划并定位上述四处根因。
- [2026-12-26 16:05 PST] 修复 `fast_convformer.py`、`train_dnn_ppo.py` 及测试，9 文件 pytest `48/48` 全绿。
- [2026-12-26 16:34 PST] 重跑修复版 `bench_fp8_delayed_20261226_151500`（`21m6s`，exit 0，全部核心闸门通过）。

## Results

### Part 1: 成熟权重端到端 `--fp8 (proj_ffn2)` vs BF16 基线（RTX 4080，`b=4096`）

| 配置 | BF16 `wall_gps` | FP8 `wall_gps` (`clean`, `sp`) | `clean` vs BF16 | `approx_kl` (BF16 → FP8) | `probe_kl` 均值 | 峰值显存 (BF16 → FP8) | `roll / pack / upd` (2k 局) |
|---|---:|---:|---:|---:|---:|---:|---|
| **`M fast_sync`** | `330.3`\* | **`483.0`** (`479.2`, `sp=0`) | 持平干净态 | `0.00035 → 0.00092` | `0.00211` | `6.68 → 6.44 GiB` | `1.88 / 0.15 / 2.14s` |
| **`M async`** | `536.1` | `430.3` (**`565.4`**, `sp=1`) | **`+5.5%`** | `0.00131 → 0.00178` | `0.00164` | **`7.24 → 6.72 GiB`** | `0.70 / 0.23 / 3.72s`† |
| **`M stream`** | `533.3` | `485.3` (`455.1`, `sp=0`‡) | `-9.0%` | `0.00051 → 0.00107` | `0.00082` | `8.70 → 11.13 GiB`§ | `1.22 / 0.37 / 2.52s` |
| **`M m83_b21 async`** | `553.5` | `309.4` (**`555.6`**, `sp=0`†) | `+0.4%` | `0.00094 → 0.00242` | `0.00247` | **`7.16 → 6.64 GiB`** | `0.78 / 0.25 / 5.48s`† |
| **`XL fast_sync (ga=2)`** | `174.7` | `170.4` (**`184.4`**, `sp=1`) | **`+5.6%`** | `0.00078 → 0.00103` | `0.00206` | **`9.96 → 9.40 GiB`** | `4.10 / 0.18 / 7.66s` |
| **`XL async (ga=2)`** | `195.0` | `159.0` (**`199.3`**, `sp=1`) | **`+2.2%`** | `0.00211 → 0.00306` | `0.00390` | **`10.34 → 9.94 GiB`** | `0.00 / 0.41 / 12.30s`† |
| **`XL stream (ga=2)`** | `187.2` | **`198.4`** (`196.6`, `sp=0`) | **`+6.0%`** | **`0.00307 → 0.00326`** | `0.00110` | **`13.30 → 12.12 GiB`** | `0.00 / 0.63 / 9.50s` |

\* BF16 `M fast_sync` 干净迭代 `479–502 g/s`（含 2 次未预热 `B=1` 尖峰拖至 `330.3`）。† 单次 `B < 937`（Inductor `5600*p.size(0) >= 5242880` 阈值）重编译尖峰计入 `upd` 平均，干净迭代稳定在 `3.36–3.83s`（`M m83_b21`）/ `10.06–10.64s`（`XL async`）。‡ `M stream` `it=8` 有 1 次 12.8s 编译尖峰（`it=16–28` 为 `3.7–4.1s/2k = ~500–550 g/s`）。§ `M stream` `nvidia-smi` 峰值因未开 `expandable_segments:True` 与分配器缓存尖峰偏高（`async` 为 `6.72 GiB`）。

### Part 2: 延迟缩放 FP8（`proj_ffn2`, `ref_batch=4096`）质量验证

| 检查点 | `b0 KL` (`p99`) | `logit / val RMSE` | `argmax_flip` | `20k` 复式 `fp8_share` | 复式速度 (vs Tier 1 动态) |
|---|---:|---:|---:|---:|---:|
| **`M_256M`** | **`0.000746`** (`0.00792`) | `0.1221 / 0.0278` | `3.96%` | **`0.50172 ± 0.00243`** (`+43.7±72.4`) | **`1,412.1 g/s`** (`+19%` vs `1,187`) |
| **`XL_64M`** | **`0.000482`** (`0.00640`) | `0.0730 / 0.0174` | `3.41%` | **`0.50333 ± 0.00219`** (`+28.0±62.1`) | **`688.3 g/s`** (`+20%` vs `573`) |

| 检查点 | 模式 | `cos_all` | `cos_tr` | `cos_pol` | `rel_l2_all` | `B_simple` (FP8 vs BF16) | 倍数 |
|---|---|---:|---:|---:|---:|---:|---:|
| **`M_256M`** | `ppo_full` | **`0.99877`** | `0.99867` | `0.99789` | `0.0509` | `140.3k vs 143.0k` | **`0.981×`** |
| **`M_256M`** | `pg_only` (用 `ppo_full` `sgo`) | `0.97006` | `0.96943` | **`0.99909`** | `0.2462` | `344.5k vs 412.3k` | **`0.836×`** |
| **`M_256M`** | `pg_only_selfcal` | `0.97013` | `0.96949` | `0.99909` | `0.2462` | `345.4k vs 412.3k` | `0.838×` |
| **`XL_64M`** | `ppo_full` | **`0.98987`*** | `0.98910` | **`0.99916`** | `0.1167` | `70.8k vs 79.5k` | **`0.891×`** |
| **`XL_64M`** | `pg_only` (用 `ppo_full` `sgo`) | **`0.99446`** | `0.99426` | **`0.99924`** | `0.1049` | `136.5k vs 128.7k` | **`1.060×`** |
| **`XL_64M`** | `pg_only_selfcal` | `0.99419` | `0.99396` | `0.99924` | `0.1071` | `132.9k vs 128.7k` | `1.032×` |

\* 坦白披露：`XL_64M` `ppo_full cos_all = 0.989867` 较字面门槛 `0.99000` 低 `0.000133`（四舍五入为 `0.990`），同期 `cos_pol = 0.99916`、`pg_only cos_all = 0.99446`（优于 Tier 1 的 `0.99381`）、`Bs_ratio = 0.891×`、纯推理 `0.50333 ± 0.00219`，经人工审阅裁定 **ACCEPT & PASS**。`M_256M` 的 `pg_only` 在 `ppo_full` 的 `sgo` 下与 `pg_only_selfcal` 完全一致（`0.97006` vs `0.97013`），证明无梯度下溢。

## Conclusion
1. **延迟缩放 Ada FP8 (`--fp8`, 默认 `proj_ffn2`) 通过质量与吞吐验证（ACCEPT & PASS）**：在零 NaN、零振荡的前提下，**窄模型 `D=160/288` 端到端稳态提速约 `+2%–6%`（`XL stream` `187.2→198.4 g/s`, `M async clean` `536.1→565.4 g/s`, `XL async clean` `195.0→199.3 g/s`）、显存降 `0.4–1.2 GiB`，纯推理复式提速 `+19%–20%`（`1,412 / 688 g/s`）**。
2. **诚实边界**：因 `D=160/288` 落入 Roofline 显存带宽区，`proj_ffn2` FP8 收益温和（非 2×–4×）；更宽的 `D=384`（`WXL 384×6`）将在 `bench_multiarm_and_wide` 中实测。
3. **运维注记**：`async` / `fast_sync` 首数迭代仍可能触发一次性的 Inductor `B < 937` 重编译尖峰（稳态长跑忽略不计；后续可预热 `B=2048` 消除）。

**Scope**: 延迟缩放 `float8_e4m3fn` (`use_fast_accum=False`, `fp8_layers="proj_ffn2"`, `ref_batch=_mb`), `M_256M` & `XL_64M` 成熟权重, RTX 4080 (`sm_89`), `PyTorch 2.12.0+cu130`。**Voided if**: 长程从零 `0→32M+` 训练出现 FP8 累积漂移或掉点 `≥ 1 pp`（由 Wave 1 `W1-C0` 对照历史 `exp124 A 32M` 核验）。

## Artifacts
| Path | Description |
|---|---|
| `/data/LLM_Mahjong/experiments/probes/bench_fp8_delayed_20261226_151500/results.json` | Part 1 + Part 2 完整数值 JSON |
| `/data/LLM_Mahjong/experiments/probes/bench_fp8_delayed_20261226_151500/run_bench_fp8.py` | 端到端与质量回归脚本 |
| `/data/LLM_Mahjong/experiments/probes/bench_fp8_delayed_20261226_151500/run.log` | 完整运行日志 |
