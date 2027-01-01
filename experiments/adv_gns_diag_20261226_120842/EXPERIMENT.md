# adv_gns_diag — 三种优势估计 + 梯度噪声尺度（B_noise）本机诊断（2026-12-26）

- **Date**: 2026-12-26 12:08 PST  **Status**: done (22m53s)
- **Git**: `3d1c931` (plus `src/agents/dnn/arch_zoo.py` scaling rungs registered)
- **Env**: RTX 4080 16GB (exclusive), PyTorch `2.12.0+cu130`, `riichi_rs` (`conda env rlhf_mahjong`); `$0` local

## Purpose & Hypothesis
`exp124` Stage 2 已在 384M 局确认 `ConvFormer46` 2.0M 主干于 256M 后进入平台。此前 `perf_rollout_overlap` 测出共享主干上价值头梯度是策略梯度的 `12–21×`，且 `clip_grad_norm=1.0` 每步打满；而纯血线从来没有在 ConvFormer 规模上干净地检验过“完全去掉价值头（`G − 副本 LOO` + `--value_coef 0`）” vs “`GAE(γ=0.995, λ=0.95)`”。
本诊断在完全相同的自对弈 rollout 轨迹上（`M` 的 32M/112M/192M/256M 与 `XL` 的 64M）：
1. 对比 4 种优势估计：`gae_v`（现役）、`gae_v_loo`（exp133 `--loo_in_delta`）、`mc_v`（`rets_loo - vals`）、`loo_only`（纯无价值模型 `rets_loo`）的策略梯度信噪比（跨批无偏 `G2_cross`, `trSigma`, `B_simple_cross`）与两两方向余弦；
2. 测量 `b=4096, clip_grad_norm=1.0` 下价值头梯度占主干的比例，以及去掉价值损失后，单步裁剪更新方向与真实全批策略梯度方向 `G_pool(pg_plus_ent)` 的对齐度变化；
3. 测量 `M` 与 `XL` 在 `b ∈ {512..16384}` 的批内梯度范数与临界 noise scale `B_simple`。

## Method
- 每检查点用 `collect_rust`（`T=1.0`, `γ=0.995`, `shaping=False`, `dup_k=8`, `bf16_rollout=True`, `rollout_values=True`, `games_per_worker=512`, `enable_fast_convformer(compile=False)`）采集 4 个独立 batch × 2,048 局（总计 8,192 局 ≈ 520k 决策行）。
- 在调用 `apply_group_baseline(episodes, 0.995)` **之前**保存原始 `returns_raw` 并按 `parallel_rollout.py:293-297` 计算 `loo_d = loo / n`；之后在同一批 episodes 上构建 `gae_v`、`gae_v_loo`、`mc_v`、`loo_only` 并按 2,048 局批做标准化 + `[-5, 5]` 截断（对齐 `train_dnn_ppo.py`）。
- 在 `θ_old` 处分块（chunk 2,048 行，bf16 autocast，loss fp32）累计各批全量梯度 `G_i`，同时区分：
  - `pg_exact`：精确在策略 `-(logp_chosen * adv).mean()`（不受 bf16 `old_lp` 裁剪噪声干扰）
  - `pg_clip`：PPO 裁剪版 `-min(r*a, clip(r)*a).mean()`
  - `pg_plus_ent`：`pg_clip - 0.03 * ent`
  - `value_only`：`0.5 * mse(v, rets_loo)`
- 跨 4 批的 6 对 `(i<j)` 计算无偏信号 `G2_cross`、噪声 `trSigma`、`B_simple_cross`（全部参数及仅主干）。
- 另在 32 个 `b=4096` 小批上测 `|g_value_trunk| / |g_policy_trunk|` 以及经 `clip_grad_norm=1.0` 裁剪后的单步向量与 `G_pool_policy_trunk` 单位方向的内积和余弦（对比 `total` / `gae_v 无 vloss` / `loo_only 无 vloss`）。

## Config
完整快照见 `config.json`。

## Success Criteria（启动前写定）
- **支持发射 `~$14` `0→32M` 无价值模型云消融**：
  (a) `loo_only` 的 `pg_exact`/`pg_clip` 信噪比不比 `gae_v` 差超过 `1.5×`（`B_simple(loo_only) <= 1.5 * B_simple(gae_v)`）且去掉价值损失后主干裁剪步与 `G_pool(pg_plus_ent)` 的对齐显著提升；**或**
  (b) 全批策略梯度方向 `cos(G_pool(gae_v), G_pool(loo_only)) < 0.85`（说明 `V` bootstrap 实质性改变了更新方向，必须由云端因果消融裁决）。
- **暂缓无价值模型云消融**：`loo_only` 的策略信号坍塌（`B_simple > 3×` 劣于 `gae_v` 或 `gae_v` 有显著 `G2_cross > 0` 而 `loo_only` 的 `G2_cross <= 0`）。

## Progress
- [2026-12-26 12:08 PST] 初始化实验记录与配置快照，准备编写并校验 `run_adv_gns.py`。
- [2026-12-26 12:33 PST] 5 个检查点（共 `40,960` 局 / ~`2.6M` 决策行）全部完成，总耗时 `1,370.8s`（`22m53s`），无报错，全部输出 `mb0_clip = 0.00000`。

## Results

### 1. 跨批无偏 `pg_exact`（`ratio ≡ 1`）信号与 `B_simple` 对比（4 批 × 2,048 局 = 8,192 局/检查点）

| 检查点 | EV_loo | `gae_v` `B_s` (`z`) | `gae_v_loo` `B_s` (`z`) | `mc_v` `B_s` (`z`) | `loo_only` `B_s` (`z`) | `loo/gae` 倍数 | `cos_trunk(gae, loo)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `M_32M` | 0.1283 | **258k** (5.9) | 222k (5.7) | 498k (2.6) | 757k (2.2) | **2.93×** | 0.967 |
| `M_112M` | 0.1363 | **179k** (12.3) | 211k (15.5) | 260k (12.2) | 299k (8.8) | **1.67×** | 0.962 |
| `M_192M` | 0.1283 | 257k (3.8) | 235k (6.1) | 239k (7.8) | **228k** (23.1) | 0.89× | 0.955 |
| `M_256M` | 0.1276 | **615k** (3.1) | 1.20M (1.8) | 52.1M (0.0) | 13.2M (0.1) | **21.5×** | 0.903 |
| `XL_64M` | 0.1272 | **147k** (8.2) | 159k (6.6) | 205k (6.1) | 227k (5.5) | **1.54×** | 0.972 |

- `pg_clip` 与 `pg_exact` 几乎逐位一致（`mb0_clip = 0.00000`；说明 ConvFormer+`m46_native`+`bf16_rollout` 无旧 CNN `exp122` 的 bf16 裁剪噪声）。
- **`pg_ent`（含 `entropy_coef=0.03`）**：在 `M_32M`（`z=-0.1`）与 `M_192M`（`z=-0.1`）上跨批信号被熵项大幅抵消（`M_112M`: `B_s=515k`, `z=2.8`; `M_256M`: `518k`, `z=3.1`; `XL_64M`: `492k`, `z=3.9`）。
- **和局（`draw_frac = 0.028–0.034`）**：`dup_k=8` 的 LOO 基线已使所有 4 种优势在和局上 100% 非零（`|adv|` 比值：`gae_v 0.28–0.34`, `loo_only 0.27–0.30`）。

### 2. 主干价值梯度压制与 `b=4096` 裁剪步对齐度（`clip_grad_norm=1.0`，32 切片均值）

| 检查点 | `val/pg_trunk` (均值/中位) | `cos(val, pg_ent)_trunk` | `total_gae` 裁剪前范数 / `cos_own` / `prog_gae` | `novloss_gae` 裁剪前范数 / `cos_own` / `prog_gae` | `novloss_loo` `cos_own` / `prog_gae` |
|---|---:|---:|---:|---:|---:|
| `M_32M` | 22.2× / 20.1× | **+0.285** | 7.64 / +0.0894 / +0.0887 | 0.35 / +0.1387 / +0.0477 | +0.1521 / +0.0476 |
| `M_112M` | 13.7× / 10.8× | **-0.004** | 4.17 / **+0.0333** / +0.0330 | 0.31 / **+0.1335** / +0.0441 | +0.1418 / +0.0430 |
| `M_192M` | 33.7× / 21.6× | **+0.085** | 9.23 / **-0.0162** / -0.0149 | 0.26 / **+0.0653** / +0.0203 | +0.0687 / +0.0143 |
| `M_256M` | 11.1× / 10.7× | +0.187 | 2.73 / +0.1055 / +0.0940 | 0.26 / +0.1470 / +0.0464 | +0.1742 / +0.0507 |
| `XL_64M` | 16.7× / 12.5× | +0.177 | 5.15 / +0.0877 / +0.0868 | 0.29 / +0.0978 / +0.0402 | +0.1290 / +0.0421 |

## Conclusion
1. **按预注册判据，暂缓 `$14` `0→32M` 无价值模型（`loo_only`）云消融**：
   - `V(s)` 在 GAE 里**几乎不改变策略梯度方向**（`cos_trunk(gae_v, loo_only) = 0.903–0.972`，远高于 `0.85`），但实打实降低了方差：`M_32M` 上 `loo_only` 噪声是 `gae_v` 的 **2.93×**（紧贴 `3×` 暂缓线），`M_112M` 1.67×，`XL_64M` 1.54×，且在冠军平台 **`M_256M` 上 `loo_only` (`z=0.1`) 与 `mc_v` (`z=0.0`) 信号坍塌，而 `gae_v` 仍保有 `z=3.1` (`B_s=615k`)**。
   - **真正有价值的发现不在“去掉 GAE 里的 V”，而在三处**：
     - **`XL_64M` 拥有全部 5 个检查点中最低的 `B_simple`（`147k`, `z=8.2`）**，比进入平台的 `M_256M`（`615k`, `z=3.1`）信噪比高 **4.2×**，说明 `XL` 在 64M 时远未饱和——直接支持重发 `exp134`（`XL 64M → 160M` 同步续训）！
     - **中后期共享主干上的价值梯度主导 (`11–34×`) 与 `clip_grad_norm=1.0`**：在 `M_32M` 价值与策略还对齐（`cos=+0.285`），但到 `M_112M / 192M` 时 `cos` 降至 `-0.004 / +0.085`，单步裁剪更新与真实策略梯度对齐度严重恶化（`M_192M` 甚至为 `-0.0162` 负对齐）。更合理的干预是 **仅在早期共享主干，中后期大幅下调 `value_coef` 或分离主干裁剪范数**（而非从 GAE 中删去 `V`）。
     - **`entropy_coef=0.03` 对跨批信号的抵消**：`pg_exact` 全部 `z=3.1–12.3`，而加入 `0.03` 熵项后的 `pg_ent` 在 `M_32M` 与 `M_192M` 跌到 `z=-0.1`。这与 `exp102`（CNN 上退火熵 `+0.68 pp` 弱 H1）同向，提示在 ConvFormer 平台期值得测熵退火。
2. **所有检查点的 `B_simple`（`147k–615k` 行）均为现行 `b=4096` 的 `36–150×`**，单迭代 130k 行仍处于策略梯度噪声主导区（依赖 Adam 动量跨多步累积）。

**Scope**: `ConvFormer46` (`M 2.0M` @ 32/112/192/256M, `XL 11.4M` @ 64M)，纯自对弈 PPO，`T=1.0`, `dup_k=8`, `γ=0.995, λ=0.95`，本机 4080；单批次 2,048 局 × 4 批跨批估计（`z` 基于 6 对独立批次）。  **Voided if**: 更长训练/更大批次/独立种子下 `loo_only` 的学习曲线反而超过 `gae_v`，或 `value_coef` 平衡/熵退火在 ConvFormer 上实测为 H0。

## Artifacts
| Path | Description |
|---|---|
| `/data/LLM_Mahjong/experiments/probes/adv_gns_diag_20261226_120842/results.json` | 完整数值输出（跨批/批内/余弦/对齐/和局统计） |
| `experiments/adv_gns_diag_20261226_120842/run_adv_gns.py` | 诊断脚本（未入库） |
| `experiments/adv_gns_diag_20261226_120842/run.log` | 完整运行日志 |
