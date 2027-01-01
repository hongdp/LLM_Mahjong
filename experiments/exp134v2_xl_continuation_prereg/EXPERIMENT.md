# exp134v2：XL（11.4M）从 64M 续训至 192M（BF16 `async_rollout` + `grad_accum=2`）

- **Date**: 2026-12-31 PST  **Status**: launching（准备发射 Secure RTX 4090 `$0.89/h`；余额 `$227.34`）
- **Git**: worktree `claude/rl-model-defense-learning-8fb5c0`（`git archive HEAD` 投递，**不 `git push`**）
- **Env**: RunPod **Secure RTX 4090 24GB**（`$0.89/h`, `minVcpuCountPerGpu=8`, `minRamPerGpu=31`）；仅 `22/tcp`，pod 上零凭据；`stopAt` `+165h ≈ $147`
- **Approval**: 用户 2026-12-31 批准重发 `exp134`（已充值 `$200`，余额 `$227.34`）
- **Budget**: 预计 `128M` 局 ÷ `~250–265 g/s` ≈ `134–142h ≈ $119–127`（硬顶 `stopAt` `+165h ≈ $147`；若稳态 `< 150 g/s` 立即停报）

## Purpose & Hypothesis
`exp134`（2026-11-08）因 3090 24GB 流式模式下 `batch=4096` 峰值显存达 `22.9 GB` 在 `64.15M` 处 OOM；随后新引擎（`perf_engine_10x` + `--grad_accum 2`）将 `XL` 显存压至 `~10.3 GiB`，且 `adv_gns_diag` 实测 `XL_64M` 跨批信号 `B_simple=147k (z=8.2)` 是进入平台的 `M_256M (615k)` 的 `4.2×` 信噪比。同时 `exp137` Wave 3 已确认 `M (2.0M)` 上单纯放大 batch 并未突破 `288M` 平台。

本实验重发 **`XL (11.37M, convformer_xl_v3r_m46)` 从 `exp125_XL/games_64000000.pt` 续训到 `192M`**，在 `exp124_A` 已有判决点的 **`112M / 160M / 192M`** 处同牌山配对，严格单变量检验大模型在更多对局后是否交叉反超 `M (2.0M)`（**保持原 `m46` 头**，不混杂 `m83_b21` 动作头变量）：
- **H1（交叉）**：`192M` 时 `XL − M ≥ +1.0 pp`（`10,500` 及 `20,000` 牌山配对），或直接头对头单局 `≥ +0.8 pp` / 成对半庄 `≥ +400 uma & z ≥ 2.5`。
- **反向**：`192M` 时 `XL − M ≤ −1.0 pp`。
- **H0**：其余情况。

## Method
- **起点**：`/data/LLM_Mahjong/experiments/exp125_XL/games_64000000.pt`（MD5 `456ead5796e8d1ea3069dfc4e38701b9`，含优化器，`arch=convformer_xl_v3r_m46`）。
- **配置**（全量快照见 `config_XL.json`）：
  ```
  --engine rust --arch convformer_xl_v3r_m46 --clip_eps 0.2 --dup_k 8 --ppo_epochs 1
  --gamma 0.995 --gae_lambda 0.95 --games_per_iter 2048 --games_per_worker 1024 --workers 1
  --batch 4096 --grad_accum 2 --lr 3e-5 --target_kl 0.03 --adv_clamp 5.0 --value_coef 0.5
  --entropy_coef 0.03 --entropy_schedule 0:0.03
  --amp_update --tf32 1 --fast_trunk --compile --bf16_rollout --rollout_values --m46_one_forward
  --fused_adam --uint8_pack --compile_loss --async_rollout
  --warmup_updates 0 --milestones 80000000,96000000,112000000,128000000,144000000,160000000,176000000,192000000
  --total_games 192000000 --ckpt_every 1000 --seed 1351
  ```
  *(注：相对 `exp124_A_p2` 唯一工程变化为 `--async_rollout` + `--grad_accum 2` + `--fused_adam --uint8_pack --compile_loss` 新引擎加速，语义对齐；判读时注明。)*
- **里程碑与评测**：`80 / 96 / 112 / 128 / 144 / 160 / 176 / 192M` 均在本机 RTX 4080（`$0`）自动跑 `101112000 (n=10k)` 对 `bc49`（`T=0` 复式 `2v2`）；三个判决里程碑 **`112M / 160M / 192M`** 额外加跑 `101112500` 与 `101132000`，对齐 `exp124_A` 逐牌山配对。

## Local RTX 4080 Smoke Calibration (`$0`, 2026-12-31)
从 `exp125_XL/games_64000000.pt` 续跑 2 迭代（`64,000,000 → 64,004,096`），`SMOKE_RC=0`，`0.6 min`，`optimizer moments restored (lr overridden to 3e-05)`，`--fused_adam` 正常：
- `iter 31251`: `rollout_s=11.5, update_s=12.3, pack_s=1.85, kl=0.000947, H=0.948, ev=0.119, vloss=22.81`
- `iter 31252`: `rollout_s=0.0, update_s=10.1, pack_s=0.46, kl=0.002732, H=0.928, ev=0.122, vloss=20.98`（折算 4080 稳态 `~203 g/s`）

## Success Criteria（发射前写定）
- 主判据：`192M` 同牌山配对 `XL − M`（对照 `exp124_A_p2 @ 192M`，`10,500` 去重牌山与 `20,000` 两段合并）；达 **`≥ +1.0 pp`** ⇒ **H1（交叉）**；**`≤ −1.0 pp`** ⇒ **反向**；其余 ⇒ **H0**。
- 中期节点：**`112M`** 主动向用户汇报一次交叉斜率；**`160M`** 若配对 **`XL − M ≤ −2.0 pp`**，提议早停止损。
- 终点加测：若 `192M` 出现 H1 或逼近冠军，补跑对现役冠军 `exp136_B2 @ 288M`（`m83_b21`）及 `bc49` 的 `20k` 直接头对头 + `3,000` 场成对半庄。

## Progress
- [2026-12-31 17:36 PST] 完成本机 RTX 4080 2-iter 冒烟（`SMOKE_RC=0`, `update_s=10.1s`, `lr overridden to 3e-05`），预注册与 `exp134v2_ops/` 准备完成，待开 pod 发射。

## Artifacts
| Path | Description |
|---|---|
| `experiments/exp134v2_ops/` | `pod_run_exp134v2.sh`, `pull_loop_exp134v2.sh`, `eval_loop_exp134v2.sh` |
| `experiments/exp134v2_xl_continuation_prereg/config_XL.json` | 有效配置快照 |
| `/data/LLM_Mahjong/experiments/exp134v2_XL/` | 远端镜像权重、`tensorboard/`、`milestones.md5` |
| `/data/LLM_Mahjong/experiments/exp134v2_pull/` | 心跳与训练日志 |
| `/data/LLM_Mahjong/experiments/exp134v2_eval/autoeval.log` | 本机 4080 自动里程碑评测日志 |
