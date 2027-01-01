# exp137：Wave 3 — 后期大 Batch / 降噪消融续训（`exp136_B2 288M → 320M`）

- **Date**: 2026-12-30 PST  **Status**: done（2026-12-31 09:55 PST；pod `73l2urm4z7cd29` 已删 `204` 并复核 `404`，实耗 `30.71h ≈ $27.33`；本地 RTX 4080 终审完成，**3 臂全 H0，冠军不变**）
- **Git**: worktree `claude/rl-model-defense-learning-8fb5c0`（含 `--resume` 保留 CLI `--lr` 修复；通过 `git archive HEAD` 投递，**不 `git push`**）
- **Env**: **RunPod Secure Cloud ONLY**（严禁上 Community / 严禁 `L40S`）：`1× Secure RTX 4090 24GB`（`$0.89/h`，`EUR-IS-2` / `US-IL-1`）3 臂 BF16 共卡；仅 `22/tcp`，pod 上零凭据。
- **Approval**: 用户 2026-12-30 批准 Wave 3 方案
- **Budget**: 预计 **`~$28–33`**（`~32–37h`，`stopAt` `+44h`；当前余额 `$54.93`）

## Purpose & Hypothesis
两项实测诊断（`perf_rollout_overlap_20261103_194141` 与 `adv_gns_diag_20261226_120842`）显示：
1. 在 `M_256M` 平台期，无偏跨 batch 策略梯度临界 batch **`B_simple_cross = 615k` 行（≈ `9,600` 局）**，是当前 minibatch `4096` 的 **`150×`**，也是单轮 rollout（`130k` 行）的 **`4.7×`**。
2. `exp124`–`exp136` ConvFormer 纯血全系列从未测试过 `batch > 4096` 或 `games_per_iter > 2048`。

本轮从现役并列冠军 **`exp136_B2/games_288000000.pt`（`convformer_m_v3r_m83_b21`）** 出发，做 3 臂 BF16 共卡 `+32M`（`288M → 320M`）续训，检验：
- **`W3-C0`（控制臂）**：原配方（`gpi=2048, b=4096, lr=3e-5`）继续训 `32M`，确认 `B2` 本身是否仍在上升；
- **`W3-B1`（大有效 minibatch）**：`gpi=2048, b=32,768`（`microbatch=2048 × grad_accum=16`, `4 steps/iter`, 标定 `lr=1.5e-4`），检验压低单 iter 内 off-policy 漂移 + 平滑 Adam 步是否有益；
- **`W3-B2`（大 rollout + 大 minibatch）**：`gpi=8192, b=65,536`（`eff≈522k/iter`, 逼近 `B_simple_cross=615k`; `microbatch=2048 × grad_accum=32`, `8 steps/iter`, 标定 `lr=1.2e-4`），直接检验后期平台是否被 rollout/梯度噪声卡住。

## Method
### 公共续训配方（全 3 臂一致，BF16 `nomps`）
```
--engine rust --arch convformer_m_v3r_m83_b21 --clip_eps 0.2 --dup_k 8 --ppo_epochs 1
--gamma 0.995 --gae_lambda 0.95 --games_per_worker 1024 --workers 1
--target_kl 0.03 --adv_clamp 5.0 --value_coef 0.5 --entropy_coef 0.03 --entropy_schedule 0:0.03
--amp_update --tf32 1 --fast_trunk --compile --bf16_rollout --rollout_values --m46_one_forward
--fused_adam --uint8_pack --compile_loss --async_rollout --milestones 304000000,320000000 --total_games 320000000
```
每臂 `microbatch = 2048`（`grad_accum = batch / 2048`），`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`，`--cpu_threads = max(2, VCPU // 3)`。

### 3 臂差异
| 臂名 | 起点权重 | `gpi` | 有效 `batch` | `grad_accum` | `lr` | 优化器/预热（首启） | `ckpt_every` | Seed |
|---|---|---:|---:|---:|---:|---|---:|---:|
| **`W3-C0`** | `exp136_B2/games_288000000.pt` | `2048` | `4096` | `2` | `3e-5` | 继承 Adam 动量，`warmup_updates=0` | `1000` | `1370` |
| **`W3-B1`** | `exp136_B2/games_288000000.pt` | `2048` | `32768` | `16` | `1.5e-4` | `--reset_optimizer --warmup_updates 64` | `1000` | `1371` |
| **`W3-B2`** | `exp136_B2/games_288000000.pt` | `8192` | `65536` | `32` | `1.2e-4` | `--reset_optimizer --warmup_updates 64` | `250` | `1372` |

*(注：`B1`/`B2` 若因故障从 `latest.pt` 重启，去掉 `--reset_optimizer` 并置 `--warmup_updates 0`。)*

## Local RTX 4080 Calibration (`$0`, 2026-12-30)
起点 `/data/LLM_Mahjong/experiments/exp136_B2/games_288000000.pt`（base GPU `221 MiB`，`microbatch=2048`）：

| 试探配置 | iters | 峰值显存增量 | 预热后 `approx_kl`（逐 iter） | 均值 `kl` | `H` | `ev` | 结论 |
|---|---:|---:|---|---:|---:|---:|---|
| `C0` (`gpi=2048, b=4096, lr=3e-5`) | 4 | **`3.58 GiB`** | `0.00034, 0.00105, 0.00056, 0.00128` | `0.00096` *(后 3 iter)* | `0.949–0.982` | — | 控制臂 PASS |
| `B1` (`gpi=2048, b=32768, lr=8.5e-5`) | 10 | `3.60 GiB` | `0.00085, 0.00073, 0.00025, 0.00152, 0.00035` | `0.00074` | `0.952–0.999` | `~0.12` | 略低于 `0.0008` |
| **`B1` (`gpi=2048, b=32768, lr=1.5e-4`)** | 10 | **`3.61 GiB`** | `0.00055, 0.00120, 0.00070, 0.00193, 0.00146` | **`0.00117`** | `0.922–0.975` | `0.123–0.139` | **LOCKED `LR_B1=1.5e-4`** |
| **`B2` (`gpi=8192, b=65536, lr=1.2e-4`)** | 5 | **`4.45 GiB`** | `0.00135, 0.00203` | **`0.00169`** | `0.959–0.963` | `0.126` | **LOCKED `LR_B2=1.2e-4`** |

- **VRAM Gate**：`3.58 + 3.61 + 4.45 = 11.64 GiB`（`< 21.0 GiB`，24GB Secure RTX 4090 余量 `~12.9 GiB`）。
- 附带修复：`scripts/train_dnn_ppo.py` 在 `--resume` 恢复 optimizer 状态后会用 CLI `--lr` 覆盖 `param_groups[i]["lr"]` 与 `base_lr`，避免静默退回旧学习率。

## Success Criteria（发射前写定）
本机 RTX 4080（`$0`）终审：`304M`（`10k`）与 `320M`（`2×10k`）对 `bc49`（`T=0` 复式 `2v2`）；直接头对头 `20,000` 牌山单局 + `3,000` 场成对半庄对比 `W3-C0 @ 320M` 与冠军 `exp136_B2 @ 288M`：
- **H1（大 batch / 降噪有效）**：相对 `W3-C0 @ 320M`（或 `B2 @ 288M`）直接头对头单局 **`≥ +0.8 pp`** 或成对半庄 **`≥ +400 uma/座位/半庄` 且 `z ≥ 2.5`**。
- **H0**：未达上述阈值。

## Progress
- [2026-12-30 PST] 完成 `--resume` LR 覆盖修复（`3488c24`）与本机 4080 校准（`LR_B1=1.5e-4`, `LR_B2=1.2e-4`, 合计峰值显存 `11.64 GiB`）。
- [2026-12-30 02:26 PST] **正式发射（`exp137-wave3-4090`, pod `73l2urm4z7cd29`, Secure RTX 4090, `EUR-IS-2`, `$0.89/h`, `11` cgroup vCPU, `454 GiB` free RAM）**：
  - `start_288m.pt` MD5 校验通过（`2e01a467fd788dcffb5144ab29ee8bd5`）；`pod_boot.sh` 通过（`engine_fingerprint=4ad20b5d55325e74`, `BF16_GATE rc=0 max_trunk_diff=0.03202 max_dV=0.00781`, `FP8_GATE=PASS`, `BOOTSTRAP_DONE`）。
  - 3 臂 BF16 `nomps`（`cpu_threads=3/arm`, `expandable_segments:True`, pod 零凭据）已全数跑通：`100% GPU`, `12,544 / 24,564 MiB`, `344.6 W`：
    - `W3-C0`：`288,040,960`（`iter_s=4.6s`, `kl=0.0008–0.0014`, `H=0.963–0.975`, `EV=+0.125–0.135`, 已打印 `optimizer moments restored (lr overridden to 3e-05)`）
    - `W3-B1`：`288,040,960`（`iter_s=7.4s`, `kl=0.0005–0.0016`, `H=0.951–0.964`, `EV=+0.120–0.123`）
    - `W3-B2`：`288,040,960`（`iter_s=25.7s` ≈ `319 g/s`, `kl=0.0006` 预热中 `40/64`, `H=0.955–0.957`, `EV=+0.126`, `eff=524,108`）
  - 合计瞬时吞吐 **`~937 g/s`**，预计总墙钟 **`~28.5h ≈ $25.4`**（富余 `stopAt` `15.5h`，远低于 `$36` 预算警报线）。
  - TB 三件套就绪：`_tb_qlearning/exp137_{C0_b4k,B1_b32k,B2_gpi8k_b64k}_288-320M_LIVE`（TB PID `618209`, `:6006`）；`pull_loop_exp137.sh`（PID `4054462`）首个 `ok done=0/3` 心跳已落盘；`eval_loop_exp137.sh`（PID `4054463`）已在后台等待里程碑；60 分钟巡检 cron `task-4265` 已挂载。

- [2026-12-31 06:29–08:56 PST] 3 臂全部训练至 `320M`（0 错误，`W3-B2` `06:29:17`、`W3-C0` `08:50:25`、`W3-B1` `08:56:04`）；6 份权重 MD5 远端/本地/日志逐位一致，最终 rsync `rc=0`。
- [2026-12-31 08:58 PST] 核验后删除 pod `73l2urm4z7cd29`（`uptime=110572s ≈ 30.71h ≈ $27.33`），返回 `204` 并复核 `404 Not Found`；取消 `task-4265` 小时巡检。
- [2026-12-31 09:08 PST] `eval_loop_exp137.sh` `ALL_DONE`（`304M` `10k` + `320M` `2×10k` vs `bc49`）。
- [2026-12-31 09:08–09:55 PST] 本地 RTX 4080 完成 5 组 `20k` 直接头对头与 2 套 `3,000` 场成对半庄终审（`ALL DONE`）。

## Results
### 1. 对 `bc49` 基准（`T=0` 复式 `2v2`，同牌山配对）
| 权重 | `n` | `share vs bc49` | `pts/wall` | 配对 `vs 288M` | 配对 `vs C0@320M` |
|---|---:|---:|---:|---:|---:|
| `exp136_B2 @ 288M`（基线） | 20,000 | `0.5254 ± 0.0033` | `+819 ± 98` | — | — |
| `W3-C0 @ 304M` | 10,000 | `0.5252 ± 0.0046` | `+823 ± 136` | `−0.09 ± 0.54 pp` (`z=−0.17`) | — |
| `W3-B1 @ 304M` | 10,000 | `0.5260 ± 0.0046` | `+834 ± 137` | `−0.01 ± 0.56 pp` (`z=−0.02`) | `+0.08 ± 0.55 pp` (`z=+0.15`) |
| `W3-B2 @ 304M` | 10,000 | `0.5271 ± 0.0046` | `+685 ± 136` | `+0.10 ± 0.54 pp` (`z=+0.19`) | `+0.19 ± 0.53 pp` (`z=+0.36`) |
| `W3-C0 @ 320M` | 20,000 | `0.5224 ± 0.0033` | `+822 ± 97` | `−0.30 ± 0.39 pp` (`z=−0.76`) | — |
| `W3-B1 @ 320M` | 20,000 | `0.5232 ± 0.0033` | `+766 ± 97` | `−0.22 ± 0.40 pp` (`z=−0.55`) | `+0.08 ± 0.40 pp` (`z=+0.20`) |
| `W3-B2 @ 320M` | 20,000 | `0.5241 ± 0.0033` | `+735 ± 98` | `−0.13 ± 0.38 pp` (`z=−0.34`) | `+0.17 ± 0.39 pp` (`z=+0.43`) |

*(注：`320M` 逐段 `101112000 / 101132000`：`B2@288M 0.5261/0.5247`、`C0 0.5264/0.5183`、`B1 0.5254/0.5210`、`B2 0.5242/0.5240`。)*

### 2. 直接头对头单局（`2×10,000 = 20,000` 牌山，`T=0` 复式 `2v2`）
| 对阵（A vs B） | `share` | `Δ vs 50%` | `z` | `pts/wall` | H1 判据（`≥ +0.8 pp`） |
|---|---:|---:|---:|---:|---|
| `W3-B1@320M vs W3-C0@320M` | `0.4997 ± 0.0031` | `−0.03 pp` | `−0.09` | `−106 ± 95` | H0 |
| `W3-B2@320M vs W3-C0@320M` | `0.4995 ± 0.0031` | `−0.05 pp` | `−0.18` | `−94 ± 94` | H0 |
| `W3-C0@320M vs 288M` | `0.5052 ± 0.0031` | `+0.52 pp` | `+1.68` | `+126 ± 94` | H0 |
| `W3-B1@320M vs 288M` | `0.5014 ± 0.0032` | `+0.14 pp` | `+0.45` | `−14 ± 97` | H0 |
| `W3-B2@320M vs 288M` | `0.5010 ± 0.0031` | `+0.10 pp` | `+0.32` | `−39 ± 94` | H0 |

### 3. 成对半庄（`2×1,500 = 3,000` 场，`seeds=202000000,202100000`, `T=0` 复式 `2v2`）
| 对手 | 臂 | `uma/seat/hanchan` | `z` | `match-win` | 同场 `− C0` | H1 判据（`≥ +400 & z≥2.5`） |
|---|---|---:|---:|---:|---:|---|
| `exp136_B2 @ 288M` | `W3-C0 @ 320M` | `−104 ± 200` | `−0.52` | `0.5030 ± 0.0091` | — | H0 |
| `exp136_B2 @ 288M` | `W3-B1 @ 320M` | `−1 ± 201` | `−0.01` | `0.4937 ± 0.0091` | `+103 ± 275` | H0 |
| `exp136_B2 @ 288M` | `W3-B2 @ 320M` | `−80 ± 197` | `−0.41` | `0.4913 ± 0.0091` | `+24 ± 272` | H0 |
| `W3-C0 @ 320M` | `W3-B1 @ 320M` | `+140 ± 201` | `+0.70` | `0.5048 ± 0.0091` | — | H0 |
| `W3-C0 @ 320M` | `W3-B2 @ 320M` | `−34 ± 203` | `−0.17` | `0.4992 ± 0.0091` | — | H0 |

## Conclusion
- **判决：H0（三臂全部未过 H1 阈值，冠军不变）**。在 `288M → 320M`（`+32M`）后期续训中，将有效 minibatch 放大 `8×`（`W3-B1: b=32,768`）或同时将 rollout 放大 `4×`、minibatch 放大 `16×`（`W3-B2: gpi=8,192, b=65,536, eff≈524k` 逼近 `B_simple_cross=615k`），相对控制臂 `W3-C0`（`b=4,096`）和基线 `exp136_B2 @ 288M` 在单局 `vs bc49`、直接头对头 `20k` 与成对半庄 `3,000` 场三个刻度上均无显著收益（直接 H2H `B1/B2 vs C0` 分别为 `−0.03 pp` / `−0.05 pp`；半庄 `vs C0` 分别为 `+140±201` / `−34±203 uma`）。
- 尽管 `W3-B2` 确实将训练期 `vloss` 波动减半且 `EV` 略高，但单凭降低梯度噪声/放大 batch 并没有在 `+32M` 局内突破 `288M` 平台。控制臂 `C0@320M` 在直接 H2H 上对 `288M` 略正（`+0.52±0.31 pp, z=+1.68`），但半庄（`−104±200 uma`）与 `vs bc49`（`−0.30±0.39 pp`）均持平，不触发加冕。
- **`exp136_B2 @ 288M` 继续与 `bc49` 并列部署冠军**。
- **范围戳**：`convformer_m_v3r_m83_b21`（2.0M），纯自对弈 PPO，BF16 `nomps`，`288M → 320M` 热启动续训（`+32M` 局，单种子），`gpi ∈ [2048, 8192]`、`b ∈ [4096, 65536]`，`T=0` 2v2 复式 `n=20k` 单局 / `n=3k` 半庄。**失效条件**：从零全程大 batch 训练（非后期续训）、在更大主干（如 `XL/WXL`）或显著更长局数（`≥100M` 大 batch）、或更换优化器/目标函数后出现超出 `+0.8 pp` / `+400 uma (z≥2.5)` 的增益。

## Next Steps
- **无自动重跑 / 不加冕**：`exp136_B2 @ 288M` 维持为纯血冠军并继续在雀魂金之间与 `bc49` 交替实战对照。
- 后续若需突破 `288M` 平台，应转向非同配方批大小轴的杠杆（如更大主干续训、从零大 batch/不同探索机制或半庄顺位目标）。

## Artifacts
| Path | Description |
|---|---|
| `experiments/exp137_ops/` | `pod_run_exp137.sh`, `pull_loop_exp137.sh`, `eval_loop_exp137.sh` |
| `/data/LLM_Mahjong/experiments/exp137_{C0,B1,B2}/` | `304M` / `320M` / `final` 权重（各 24 MB，MD5 已核）、`tensorboard/` |
| `/data/LLM_Mahjong/experiments/exp137_pull/` | 镜像心跳、训练日志与 `DONE_ALL` |
| `/data/LLM_Mahjong/experiments/exp137_eval/autoeval.log` | 自动里程碑对 `bc49` 评测日志（`ALL_DONE`） |
| `/data/LLM_Mahjong/experiments/probes/exp137_final_verdict/` | `run_h2h.py`、`run.log`、`h2h_*.json`、`h2h_summary.json`、`hanchan_vs_288M/`、`hanchan_vs_C0/` |
