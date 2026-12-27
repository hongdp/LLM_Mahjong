# exp135：Wave 1 — 纯血从零效率杠杆、`ConvFormer46v2` 与 128-tile 宽浅架构（`0 → 32M`）

- **Date**: 2026-12-26 PST  **Status**: prereg（待 Wave 0 校准通过后发射）
- **Git**: `8624efd`（本地 worktree `claude/rl-model-defense-learning-8fb5c0`；通过 `git archive HEAD` 投递，**不 `git push`**）
- **Env**: RunPod **Community** RTX 4090 × 3（`$0.34/h`，仅 22/tcp，**纯从零零权重、零凭据**，过 5 项入场闸门）；每卡 2 臂并行（Pod 3 视 Wave 0 实测锁定 2 臂共卡或拆卡）
- **Approval**: 用户 2026-12-26 批准 Wave 0–2 预算（`~$24–$28`）
- **Budget**: 预计 **`$13–$16`**，硬上限 **`$22`**（含 Wave 0 Community 校准）

## Purpose & Hypothesis
在全栈优化引擎（`riichi_rs` `4ad20b5d55325e74`、`--fp8 proj_ffn2`、`--async_rollout`、单卡多臂 `2.0×` 并行）上，用最低成本的 `0 → 32M` 纯血从零对照，一次性筛选三类假设：
1. **FP8 保真与同批对照（`W1-C0`）**：`--fp8 proj_ffn2` 从零 `0 → 32M` 相对历史 BF16 `exp124 A 32M (0.481)` 无灾难性累积漂移。
2. **结构与样本效率杠杆（`W1-A1 / A2 / A3`）**：
   - `W1-A1`：`ConvFormer46v2`（`m83_b21`：独立立直舍牌二步头 + 跨花色同数相对位置桶）。
   - `W1-A2`：`--ppo_epochs 2 --target_kl 0.015`（更紧 KL 约束下复用 rollout 数据）。
   - `W1-A3`：`--dup_k 4`（每美元牌山多样性翻倍）。
3. **128-tile 对齐宽浅架构（`W1-W1 / W1-W2`）**：遵循 2026-12-26 永久宽度对齐规则（`D` 取 `128` 倍数、`dh=32`），检验 `WM (256×6, 5.05M)` 与 `WXL (384×6, 11.26M)` 相对 `M (160×6, 2.00M)` 及历史深窄 `exp125 XL (288×11, 11.37M, 32M=0.475)` 的同局数强度与墙钟成本效率。

## Method
### 公共从零配方（全 6 臂一致）
```
--engine rust --batch 4096 --clip_eps 0.2 --lr 1e-4 --warmup_updates 3000
--entropy_coef 0.03 --entropy_schedule 0:0.03 --gamma 0.995 --gae_lambda 0.95
--games_per_iter 2048 --games_per_worker 1024 --workers 1 --target_kl 0.03
--value_coef 0.5 --adv_clamp 5.0 --amp_update --tf32 1
--shaping --shaping_schedule 0:1.0,400000:0.0
--fast_trunk --compile --bf16_rollout --rollout_values --m46_one_forward
--fused_adam --uint8_pack --compile_loss --fp8 --async_rollout
--milestones 16000000,32000000 --total_games 32000000
```
（若 Wave 0 在 RunPod PyTorch `2.8.0+cu128` 上 `FP8_GATE=FAIL`，回退 BF16 并在 Progress 中注明。）
每台 pod 设 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`、`--cpu_threads $((VCPU / N_ARMS))`，MPS 开关由 Wave 0 实测决定。

### 6 臂分组与唯一差异
| Pod | 臂名 | 架构 | 相对公共配方唯一差异 | Seed | 对照基线 |
|---|---|---|---|---:|---|
| Pod 1 | `W1-C0` | `convformer_m_v3r_m46` | 无（`ga=1`, `dup_k=8`, `ep=1`） | `1350` | 历史 `exp124 A 32M`（`0.481`） |
| Pod 1 | `W1-A1` | `convformer_m_v3r_m83_b21` | 架构换 `m83_b21` | `1351` | `W1-C0` |
| Pod 2 | `W1-A2` | `convformer_m_v3r_m46` | `--ppo_epochs 2 --target_kl 0.015` | `1352` | `W1-C0` |
| Pod 2 | `W1-A3` | `convformer_m_v3r_m46` | `--dup_k 4` | `1353` | `W1-C0` |
| Pod 3* | `W1-W1` | `convformer_wm_v3r_m46` (`256×6`, `5.05M`) | 架构 `WM`（`ga=1`） | `1354` | `W1-C0` |
| Pod 3* | `W1-W2` | `convformer_wxl_v3r_m46` (`384×6`, `11.26M`) | 架构 `WXL`（`ga=1/2` 由 Wave 0 定） | `1355` | `W1-C0`、`exp125 XL 32M`（`0.475`） |

\*Pod 3 打包方案（`WM+WXL` 同卡 2 臂 vs 拆卡）及 `WXL` 的 `ga` 由 Wave 0 校准显存与吞吐决定。

## Wave 0 Calibration Gate（发射前必过）
- 1× Community RTX 4090（`minCudaVersion=12.8`, 过坏宿主黑名单、2 分钟公网 `22/tcp`、`>= 1 MB/s` 上传速率）。
- 编译并安装新 `riichi_rs` wheel，硬断言 `engine_fingerprint() == "4ad20b5d55325e74"` 与 `observe()[0].dtype == uint8`。
- `FC_DEBUG=1` 过 BF16 与 FP8  compile 闸门（`maxdiff < 0.06`, `max|dV| < 0.05`, `go_max > 0`）。
- 实测 `2×M`（no-MPS vs MPS）、`WM+WXL` 2 臂共卡、`WXL ga=1` 单臂吞吐与显存峰值，确认 `>= 60%` SKU 预期且无 OOM。

## Success Criteria（发射前写定）
评测协议：本机 `$0`，`16M` / `32M` 里程碑，标准 `10,500` 去重判决牌山（T=0 对 `bc49` + 与 `W1-C0` 同牌山配对），胜出候选补跑成对半庄（`scripts/hanchan_verdict.py`）。
- **FP8  sanity（`W1-C0`）**：`W1-C0` 在 `32M` 处与历史 `exp124 A 32M (0.481)` 差值在 **`±1.5 pp`** 内（无系统性 FP8 漂移）。
- **晋级 Wave 3 候选判据**：任一效率/架构臂 `32M` 对 `W1-C0` 配对 **`≥ +1.0 pp`**，或 **`≥ 0.0 pp` 且单位成本/墙钟 `≤ 0.7×`**。
- **128-tile 宽浅验证（`W1-W2`）**：`W1-W2 − exp125 XL 32M (0.475) ≥ +0.5 pp` 且实测吞吐显著高于深窄 `XL`（本机基准 `+27%`–`+36%`）。
- **单种子说明**：本轮均为单种子筛选，不宣称定论；胜出配方进入 Wave 3 时按论文定稿计划补多种子。

## Progress
- [2026-12-26 PST] 预注册创建，准备 Wave 0 校准脚本与 `repo.tgz`。
- [2026-12-26 17:26 PST] **Wave 0-C 选型阻塞待决**：Community RTX 4090 库存变为 `NONE`；已批的 Community RTX 5000 Ada（`cuda>=12.8`, `$0.49/h`, 32 GB）当前仅 `vcpu>=4` 有货（`vcpu>=8` 与 `>=12` 均无货）；`vcpu>=8, cuda>=12.8` 现货替代为 `RTX 3090 Ti 24GB ($0.27/h)`、`RTX 5080 16GB ($0.39/h)`、`RTX PRO 5000 Blackwell 48GB ($0.82/h)`。同时已从 `exp136-w0-s` 回拉新 `riichi_rs` wheel（`558K`, `4ad20b5d55325e74`），后续 Wave 0-C/1 pod 可直接上传免编译。FP8 `FC_DEBUG` 在 `torch 2.8.0+cu128` 仍 `maxdiff=0.2118`（待查明原因或先跑 BF16）。
- [2026-12-26 17:45 PST] **Wave 0-C 校准完成并删机（Community RTX 5000 Ada `h154o24czp73rl`, `$0.49/h`, 32 GB, 6 cgroup vCPU, `torch 2.8.0+cu128`）**：
  - `BF16_GATE` PASS（`maxdiff=0.02937, max_dV=0.00586`）；`FP8_GATE`（`a6132bc` 已补齐 `%16` pad 与 Triton 对齐）仍 FAIL（`maxdiff=0.172, max_dV=0.02051, go_max=0.000664`, `rc=0`, 全 finite）⇒ 校准以 BF16 执行。
  - `2xM_nomps` `376.6 g/s`（`12.76 GiB`）、`2xM_mps` **`471.4 g/s`**（`12.78 GiB`, `+25%`）、`3xM_mps` `441.1 g/s`（`19.15 GiB`）、`4xM_mps` `447.1 g/s`（`25.52 GiB`）⇒ 受限于 `576 GB/s` 带宽与 6 vCPU，2 臂即饱和在 `~450–471 g/s`（折合 **`$2.88/10M` 局**，反而贵于 Secure 4090 的 `950 g/s = $2.60/10M`！）。`WM+WXL` `287.8 g/s`（`17.60 GiB`），`WXL_ga1_solo` `163.2 g/s`（`14.18 GiB`）。
  - 触发 `< 500 g/s` 淘汰门禁，**已 `delete-pod` 并确认 `404`**（耗时 ~15 min ≈ `$0.12`）。最新 `COMMUNITY cuda>=12.8 vcpu>=8` 现货：`RTX 4070 Ti 12GB ($0.19/h)`、`RTX 5080 16GB ($0.39/h)`。

## Results

## Conclusion

## Artifacts
| Path | Description |
|---|---|
| `experiments/exp135_ops/` | `pod_boot.sh`、`wave0_calib_c.py`、`wave0_calib_s.py` |
| `/data/LLM_Mahjong/experiments/probes/exp135_stage/` | `repo.tgz`、云端编出的 `riichi_rs` wheel、Wave 0 日志与 `wave0_calib_*.json` |
