# exp138：纯血东风战（`tonpu`）顺位微调双臂对照（`convformer_m_v3rm_m83_b21`, `0 → 4M` 场）

- **Date**: 2026-12-31 PST  **Status**: running（pod `ld6ubggktpk215`, Secure RTX 4090 `EUR-IS-2`, `$0.89/h`, `81.27.69.179:30839`, `stopAt 2027-01-03T18:00:00Z`；共卡双臂稳态 **`~87 场/s` 合计**、`8.19/24.56 GiB` 显存，预计 **`~25–27h ≈ $22–24`**）
- **Git**: worktree `claude/rl-model-defense-learning-8fb5c0` commit `dcb5199`（`git archive HEAD` 投递，**不 `git push`**）
- **Env**: RunPod **Secure RTX 4090 24GB**（`$0.89/h`, `minVcpuCountPerGpu=8`, `minRamPerGpu=31`, `minCudaVersion=12.8`, 共卡双臂 A+B）；仅 `22/tcp`，pod 上零凭据；`stopAt 2027-01-03T18:00:00Z`
- **Approval**: 用户 2026-12-31 18:23 PST 批准发射 `exp138`
- **Budget**: 共卡双臂每臂 `4M` 场东风战（≈ `18M` 局等效），预计 `~26–34h ≈ $23–30`（硬顶 `stopAt` `+63h` ≈ `$56`；余额 `$226.66`）

## Purpose & Hypothesis
现役纯血冠军 `exp136_B2 @ 288M`（`convformer_m_v3r_m83_b21`）仅在单局点差设定下训练，雀魂金之间实战均为四人东（`tonpu` + `sudden_death` + `agari_yame` + 顺位奖惩）。

本实验以 100% 纯血 `288M`（MD5 `2e01a467fd788dcffb5144ab29ee8bd5`）为起点，经零初始化拓宽至 **`convformer_m_v3rm_m83_b21`**（+7 维格式无关对局上下文标量：`rounds_remaining/8`, `is_all_last`, `min(honba/8, 1)`, `is_tonpu`, `my_rank/3`, `gap_above/25k`, `gap_below/25k`），在 Majsoul 东风战规则（`--tonpu --sudden_death --agari_yame --hanchan_credit none`）下做纯血自博弈微调，检验能否显著提升东风战配对顺位收益，同时保住单局基本功。若成立，后续复用同一 `v3rm` 接口做东/南混训。

## Method
两臂均为 100% 纯血（无人类数据），同台 Secure RTX 4090 共卡运行：
- **Arm A (`exp138_A`)**：标准对称 `uma=[15000,5000,-5000,-15000]`，`match_reward_scale=0.00033`（对齐 `ret_std ≈ 5.1`），无 KL 锚点（`bc_kl_coef=0`），`seed=1380`。
- **Arm B (`exp138_B`)**：雀傑3 金之间 4E 精确零和 `uma=[55000,25000,-5000,-75000]`，`match_reward_scale=0.000115`（对齐 `ret_std ≈ 5.0`），纯血自博弈锚点 `--bc_anchor /workspace/start_288m.pt --bc_kl_coef 0.05`，`seed=1381`。
- 共享超参（全量快照见 `config_A.json` / `config_B.json`）：
  `--engine rust --arch convformer_m_v3rm_m83_b21 --clip_eps 0.2 --dup_k 8 --ppo_epochs 1 --gamma 0.995 --gae_lambda 0.95 --games_per_iter 512 --games_per_worker 512 --workers 1 --batch 4096 --grad_accum 2 --lr 2e-5 --target_kl 0.03 --adv_clamp 5.0 --value_coef 0.5 --entropy_coef 0.03 --entropy_schedule 0:0.03 --amp_update --tf32 1 --fast_trunk --compile --bf16_rollout --rollout_values --m46_one_forward --fused_adam --uint8_pack --compile_loss --async_rollout --tonpu --sudden_death --agari_yame --hanchan_credit none --init /workspace/start_288m.pt --value_warmup 100 --warmup_updates 1000 --milestones 1000000,2000000,3000000,4000000 --total_games 4000000 --ckpt_every 500`
  *(注：崩溃重启如存在 `latest.pt`，则改为 `--resume latest.pt --warmup_updates 0`。)*

## Local RTX 4080 Calibration (`$0`, 2026-12-31)
- `exp138_smoke_armB_cal`（8 iter = `4,096` 场，`rscale=0.000115`, `lr=2e-5`, `value_warmup=100`, `warmup_updates=1000`, `bc_kl_coef=0.02`）：
  - `ret_std = 4.96–5.11`、`vloss = 22.43–24.15`（对齐 `288M` 单局尺度）；
  - `EV = +0.066 → +0.094`；`approx_kl = 1.3e-4 → 3.22e-3`（`probe_kl ≤ 1.50e-3`）；`H = 0.96–1.05`；
  - `bc_kl = 1.4e-4 → 2.49e-2`（故正式 Arm B 将 `bc_kl_coef` 提至 `0.05`）；
  - `global_proj[:, 29:]`: `abs_max=1.613e-3, l2=3.755e-2`；稳态 `~70 场/s`（`366–399 rows/场`）。
- 单测：`tests/test_rust_encoder_parity.py`、`tests/test_rust_hanchan_parity.py`、`tests/test_tonpu_v3rm.py` **`11/11 PASSED`**，`engine_fingerprint = 4ad20b5d55325e74`，`hanchan_fingerprint = 388114571df73a0b`。

## Success Criteria（发射前写定）
- **主判据（H1）**：`3,000` 场成对东风复式（`T=0`, `sudden_death + agari_yame`）对 `288M` 净胜 **`uma/seat/tonpu ≥ +400` 且 `z ≥ +2.0`**（同步汇报对 `bc49` 的 `Gold4E_M2_PT` 与 `Gold4E_M3_PT`）。
- **防退化护栏**：单局 `20k` 对 `bc49` 相对 `288M`（`0.5254`）跌幅 **`≤ 1.0 pp`**；终点加跑 `3,000` 场标准半庄对 `bc49` 评估跨赛制迁移。
- **早停门禁（`2M` 场）**：若某臂单局跌幅 **`> 1.5 pp`** 且东风战对 `288M` 净胜 **`≤ 0`**，立即止损停该臂。

## Progress
- [2026-12-31 18:24 PST] 预注册文件与 `exp138_ops/` 脚本创建完成，准备开 Secure RTX 4090 pod。
- [2026-12-31 18:29 PST] **正式发射（`exp138-tonpu-4090`, pod `ld6ubggktpk215`, Secure RTX 4090, `EUR-IS-2`, `$0.89/h`, `81.27.69.179:30839`, `13.6` cgroup vCPU / `cpu_threads=7/arm`, `443 GiB` 可用内存, `stopAt 2027-01-03T18:00:00Z`）**：
  - `start_288m.pt` MD5 校验通过（`2e01a467fd788dcffb5144ab29ee8bd5`）；`pod_boot_exp138.sh` 通过（`riichi_rs-0.1.0-cp312` 现编、`engine_fingerprint=4ad20b5d55325e74`, `hanchan_fingerprint=388114571df73a0b`, `v3rm_tonpu_check OK`, `BF16_V3RM_TONPU_GATE rc=0 kl=0.004969 vloss=23.90 ev=0.0680 ret_std=5.12`, `BOOTSTRAP_DONE`）。
  - 稳态指标（`iter 9–10`, `5,120` 场，总显存 **`8,185 / 24,564 MiB`**, `76%` util, `112.8 W`）：
    - **Arm A (`15-5`, 无锚点)**: `iter_s=11.12–11.29s`（`~45 场/s`）, `ret_std=5.10`, `vloss=23.65`, `EV=+0.083–0.088`, `kl=0.0017–0.0020`, `H=1.015–1.053`。
    - **Arm B (`+55/+25/-5/-75`, `bc_kl_coef=0.05`)**: `iter_s=12.01–12.04s`（`~42.5 场/s`）, `ret_std=5.03`, `vloss=22.02`, `EV=+0.114`, `kl=0.0033–0.0035`, `bc_kl=0.0555`, `H=1.037–1.063`。
  - 预计总墙钟 **`~25–27h ≈ $22–24`**（合计 `~87 场/s`，远低于 `stopAt` `63h`）。
  - TB 三件套就绪：`_tb_qlearning/exp138_A_tonpu15-5_0-4M_LIVE` 与 `_tb_qlearning/exp138_B_gold4e_kl005_0-4M_LIVE`；`pull_loop_exp138.sh`（PID `2127182`）；`eval_loop_exp138.sh`（PID `2126736`，已开始 `m288` 东风战基准）；整点巡检 cron `task-5762`（`15 * * * *`, `MaxIterations: 72`）。

## Artifacts
| Path | Description |
|---|---|
| `experiments/exp138_ops/` | `pod_boot_exp138.sh`, `pod_run_exp138.sh`, `pull_loop_exp138.sh`, `eval_loop_exp138.sh` |
| `experiments/exp138_tonpu_placement_prereg/config_{A,B}.json` | 双臂有效配置快照 |
| `/data/LLM_Mahjong/experiments/exp138_{A,B}/` | 远端镜像权重、`tensorboard/`、`milestones.md5` |
| `/data/LLM_Mahjong/experiments/exp138_pull/` | 心跳与训练日志 |
| `/data/LLM_Mahjong/experiments/exp138_eval/autoeval.log` | 本机 4080 自动里程碑评测日志 |
| `/data/LLM_Mahjong/experiments/probes/exp138_{tonpu_vs_288m,tonpu_vs_bc49,hanchan_vs_bc49}/` | 成对评测产物 |
