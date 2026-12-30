# exp137：Wave 3 — 后期大 Batch / 降噪消融续训（`exp136_B2 288M → 320M`）

- **Date**: 2026-12-30 PST  **Status**: preparing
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
- [2026-12-30 PST] 完成 `--resume` LR 覆盖修复与本机 4080 校准（`LR_B1=1.5e-4`, `LR_B2=1.2e-4`, 合计峰值显存 `11.64 GiB`）。准备提交并申请 Secure RTX 4090。

## Artifacts
| Path | Description |
|---|---|
| `experiments/exp137_ops/` | `pod_run_exp137.sh`, `pull_loop_exp137.sh`, `eval_loop_exp137.sh` |
| `/data/LLM_Mahjong/experiments/exp137_{C0,B1,B2}/` | `304M / 320M / final` 权重、`tensorboard/`、`milestones.md5` |
| `/data/LLM_Mahjong/experiments/exp137_pull/` | 镜像心跳、训练日志与 `DONE_ALL` |
| `/data/LLM_Mahjong/experiments/exp137_eval/autoeval.log` | 自动里程碑对 `bc49` 评测日志 |
