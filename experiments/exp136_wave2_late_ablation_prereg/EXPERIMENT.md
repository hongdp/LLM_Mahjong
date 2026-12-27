# exp136：Wave 2 — 后期单变量消融续训（`exp124 A 160→192M` 与 `256→288M m83_b21`）

- **Date**: 2026-12-26 PST  **Status**: running（pod `3jf3yl1zvcc8iy`, BF16, `nomps`）
- **Git**: `8624efd`（本地 worktree `claude/rl-model-defense-learning-8fb5c0`；通过 `git archive HEAD` 投递，**不 `git push`**）
- **Env**: **RunPod Secure Cloud ONLY**（严禁上 Community！）：优先 `1× Secure RTX 4090 24GB`（`$0.89/h`，库存 `MEDIUM`）3 臂共卡；若 Wave 0 显存/速度不达标，回退 `1× Secure RTX 6000 Ada 48GB`（`$1.09/h`，库存 `LOW`）。仅 `22/tcp`，pod 上零凭据。
- **Approval**: 用户 2026-12-26 批准 Wave 0–2 预算；20:48 PST 批准选项 A（`exp136` 继续跑完，上限放宽至 `$28`）
- **Budget**: 预计 **`~$25–$26`**，硬上限 **`$28`**（含 Wave 0 Secure 校准；余额 `$144.91`）

## Purpose & Hypothesis
基于本机 `adv_gns_diag_20261226_120842` 的三项诊断信号与 `ConvFormer46v2` 热启动能力，在**同一条成熟 `exp124` 轨迹**上做干净的单变量 `32M` 续训消融：
1. **`W2-B1a`（纯熵退火，`160M → 192M`）**：`adv_gns_diag` 测得固定 `entropy_coef=0.03` 在 `192M` 把跨批 PG 信号抵消至 `z=-0.1`（`pg_exact` 为 `z=3.8–5.9`）。检验阶梯式熵退火（`0.03 → 0.005`）能否打破 `exp124 A` 的后期平台。
2. **`W2-B1b`（部分降低价值权重，`160M → 192M`）**：`adv_gns_diag` 测得 `val/pg_trunk = 11–34×` 且 `192M` 裁剪步与真实策略梯度负对齐（`-0.0162`）；既往 `exp127 B2` 完全截断（`--value_detach`）判 H0，故改为温和降权 `--value_coef 0.1`。
3. **`W2-B2`（冠军热启动 `m83_b21`，`256M → 288M`）**：从现役冠军 `exp124s2_S2/games_256000000.pt` 零跳过权重热启动至 `convformer_m_v3r_m83_b21`（仅新增 4 个 `slot_riichi_*` 头张量，已本地验证 `widened=True, skipped=[], games=256000000`），检验立直二步头与跨花色同数注意力桶在成熟策略上能否突破 `256M` 平台。

## Method
### 公共续训配方（全 3 臂一致）
```
--engine rust --batch 4096 --clip_eps 0.2 --lr 3e-5 --dup_k 8 --ppo_epochs 1
--gamma 0.995 --gae_lambda 0.95 --games_per_iter 2048 --games_per_worker 1024
--workers 1 --target_kl 0.03 --adv_clamp 5.0 --amp_update --tf32 1
--fast_trunk --compile --bf16_rollout --rollout_values --m46_one_forward
--fused_adam --uint8_pack --compile_loss --fp8 --async_rollout
```
（若 Wave 0 的 `FP8_GATE=FAIL`，回退 BF16 并在 Progress 中注明。）
每台 Secure pod 设 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`、`--cpu_threads $((VCPU / 3))`。

### 3 臂差异
| 臂名 | 起点权重（仅上传 Secure pod） | 架构 | 相对公共配方唯一差异 | 里程碑 | Seed | 对照基线 |
|---|---|---|---|---|---:|---|
| `W2-B1a` | `exp124_A_p2/games_160000000.pt` | `convformer_m_v3r_m46` | `--warmup_updates 0 --value_coef 0.5 --entropy_schedule 0:0.03,160000000:0.025,168000000:0.015,176000000:0.010,184000000:0.005`（注：`train_dnn_ppo.py` 中为阶梯函数） | `176M, 192M` | `1361` | `exp124_A_p2/games_192000000.pt` |
| `W2-B1b` | `exp124_A_p2/games_160000000.pt` | `convformer_m_v3r_m46` | `--warmup_updates 0 --value_coef 0.1 --entropy_coef 0.03 --entropy_schedule 0:0.03` | `176M, 192M` | `1362` | `exp124_A_p2/games_192000000.pt` |
| `W2-B2` | `exp124s2_S2/games_256000000.pt` | `convformer_m_v3r_m83_b21` | `--warmup_updates 500 --value_coef 0.5 --entropy_coef 0.03 --entropy_schedule 0:0.03`（`widened=True`，Adam 动量重启，4 个新 `slot_riichi_*` 头张量随机初始化） | `272M, 288M` | `1363` | `exp124s2_S2/games_256000000.pt`（冠军） |

## Wave 0 Calibration Gate（发射前必过）
- `1× Secure RTX 4090`（`minCudaVersion=12.8`），校验 `md5sum` 与本地 `games_160000000.pt` / `games_256000000.pt` 逐字节一致。
- 实测 3 臂共卡（no-MPS vs MPS）各 5 迭代：零 OOM、`approx_kl` 稳定、核验 `W2-B1a` 首行 `entropy_coef=0.025` 且 `W2-B2` 触发 `checkpoint widened into this net`。

## Success Criteria（发射前写定）
按项目规矩（检查点排序只认直接头对头，且关键节点必跑成对半庄）：
- 本机 `$0` 终审：`20,000` 牌山直接单局头对头 + 成对半庄（`scripts/hanchan_verdict.py`, `2×1,500` 场）对对应基线（`B1a/B1b → 192M`；`B2 → 256M 冠军`），同时报对 `bc49` 走势。
- **H1（突破平台）**：直接头对头单局 **`≥ +1.0 pp`** 或半庄 **`≥ +500 uma/座位/半庄` 且 `z ≥ 2.5`**。
- **H0**：未达上述阈值。

## Progress
- [2026-12-26 17:18 PST] **Wave 0 校准（Secure RTX 4090 `3jf3yl1zvcc8iy`, `81.27.69.180:43603`, `$0.89/h`, `EUR-IS-2`, 11 cgroup vCPU, `torch 2.8.0+cu128`）**：
  - 新 `riichi_rs` wheel 编译并回拉（`558K`, `engine_fingerprint=4ad20b5d55325e74`）。
  - `BF16_GATE` PASS（`maxdiff=0.03202, max_dV=0.00781`）。
  - `FP8_GATE` FAIL（初版与修复 `fast_convformer.py:778` 后 `maxdiff=0.2221 → 0.2118`，`rc=0`, 全 finite, `max_dV=0.02734`, `go_max=0.000664`）⇒ 本轮按计划切回 **BF16**。
  - `3xM_nomps`（`cpu_t=3/arm`）：**`sum_wall=1,478.0 g/s` / `sum_clean=1,474.2 g/s`**（`B1a 445.2`, `B1b 442.0`, `B2 590.8`, 峰值显存 `14.28 GiB`, `0` spikes, `B1a ent=[0.025,0.025]`, `B2 widened_msg=true`）。
  - `3xM_mps`：`1,070.8 g/s`（`19.17 GiB`），显著劣于 `nomps` ⇒ 弃用 MPS。
- [2026-12-26 17:26 PST] **发射**：3 臂 BF16 `nomps`（`--cpu_threads 3/arm`, `expandable_segments:True`, `ckpt_every=1000`, pod 上零凭据）已启动，PID `8820/8821/8822`；实测 `19,606 / 24,564 MiB`、GPU `100%`。按 `B1a/B1b ≈ 445 g/s` 估总墙钟 `~19–20 h`（预计 `~$17.80`）。工作站 `pull_loop_exp136.sh`（PID `618503`）已写首个 `ok` 心跳；TensorBoard（PID `618209`, `:6006`）已挂 `_tb_qlearning/exp136_{B1a_ent_160-192M,B1b_vc01_160-192M,B2_m83b21_256-288M}_LIVE`。配置快照已落盘 `config_{B1a,B1b,B2}.json`。
- [2026-12-26 17:45 PST] **稳态巡检告警（`19,648 MiB`, `359 W`, `2745 MHz`, GPU `100%`）**：
  - 真实稳态总吞吐 **`949.7 g/s`**（非 5 迭代校准伪高的 `1,478 g/s`）：`B1a` **`351.6 g/s`**（`roll=0.0, busy=4.38–4.67, upd=4.7–5.4, kl=0.0154–0.0162, H=0.87–0.92, ent=0.025`）；`B1b` **`359.3 g/s`**（`roll=0.0, upd=4.7–5.4`, **`approx_kl` 飙至 `0.0335–0.0408` > `target_kl=0.03`**, `H=0.99–1.05`）；`B2` **`238.8 g/s`**（`roll_busy=8.43–8.53, roll_exposed=2.3–2.4, upd=5.6–5.9, kl=0.0011–0.0012`）。
  - 修正预估：3 臂共 `96M` 局 ÷ `950 g/s` ≈ **`~28 h ≈ $25`**（仍远低于余额 `$144.91`，但超过 prereg `$16` 上限；`B1b` 高 KL 与 `B2` 慢速待 Plan Review 裁决是否调参或保留观察）。
- [2026-12-26 20:48 PST] **3.4 h 巡检 & 选项 A 批准（无 ALERT）**：
  - `B1a`：`164,249,600 / 192M`（`13.3%`, `352.6 g/s`, `rem≈21.9h`, 近 10 迭代 `kl=0.0147`, `163–164.25M` 均值 `kl=0.0098, H=0.931, ev=0.127, ent=0.025`）。
  - `B1b`：`164,055,040 / 192M`（`12.7%`, `336.5 g/s`, `rem≈23.1h`, `163–164.06M` 均值 **`kl=0.0188`（已从开头 30–60 迭代的瞬时尖峰 `0.0461` 自行回落稳住）**, `H=0.989, ev=0.136`）。`B1a/B1b` 在 `160.06–160.12M` 均出现切异步后的瞬时 KL 尖峰（`0.0409 / 0.0461`），随后按预期回落，`B1b` 稳态 KL ≈ `1.9×` `B1a` 且 `< target_kl=0.03`，维持原单变量配置不动。
  - `B2`：`258,938,880 / 288M`（`9.2%`, `243.2 g/s`, `rem≈33.2h`（待 `B1a/B1b` 结束后提速），近 10 迭代 `kl=0.0009, H=0.985, ev=0.129`）。
  - `stopAt` 已无重启顺延至 `2026-12-28T13:09:17Z`。

## Results

## Conclusion

## Artifacts
| Path | Description |
|---|---|
| `experiments/exp135_ops/wave0_calib_s.py` | Secure 3 臂共卡校准脚本 |
| `/data/LLM_Mahjong/experiments/probes/exp135_stage/` | Wave 0 日志与 `wave0_calib_s.json` |
