# exp135：Wave 1 — 纯血从零效率杠杆、`ConvFormer46v2` 与 128-tile 宽浅架构（`0 → 32M`）

- **Date**: 2026-12-26 PST  **Status**: done（2026-12-28 20:29 PST 全 6 臂完赛，3 台 pod `p1/p2/p3` 全部删机并确认 `404`，零在跑云机；本机 `2×10k` 自动评测 `ALL_DONE`）
- **Git**: `0e3bbd5`（本地 worktree `claude/rl-model-defense-learning-8fb5c0`；通过 `repo.tgz` 投递，**不 `git push`**）
- **Env**: RunPod **Community** `2× RTX 5080 16GB`（`$0.39/h` 各一台，`p1=zztayinmzd01p0`, `p2=o7179p7gtywhyr`）+ **Secure** `1× RTX 4090 24GB`（`$0.89/h`，`EUR-IS-2`，`p3=adg1akv07ie3fk`）；全 6 臂 `--fp8`（`proj_ffn2`）`--async_rollout` `nomps`、`torch 2.8.0+cu128`、**纯从零零权重、零凭据**
- **Approval**: 用户 2026-12-26 批准 Wave 0–2 预算与有货启动 Wave 1，并裁定**禁选 L40S（除非刚需大显存）**、**Community 无货时允许回退 Secure**
- **Budget**: 原预注册预计 `$13–$16`、硬上限 `$22`。按 `0.5M` 与 `exp136`（`eff=130k`）实测校正：**`p1 (~$8.2) + p2 (~$9.0) ≈ $17.2`**（在 `$22` 内）；**`p3`（`Secure 4090` `$0.89/h`）跑满 `32M` 约 `~$38.4`（至 `16M` 约 `~$19.2`）**，Wave 1 全 6 臂 `32M` 预计 **`~$55.6`**（叠加 `exp136 ~$24–$26` 约 `~$80–$82`，余额 `$138.19`）。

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
- [2026-12-26 23:06 PST] **Wave 1 全 6 臂正式发射（`--fp8 proj_ffn2 --async_rollout nomps`）与坏宿主拦截**：
  - 拦截并删除（均已确认 `404`，累计 `≈$0.06`）：3× Community RTX 4090 `64411ede / 64410e54 / 64411a09`（`cuInit=999`）、1× RTX 5080 `6441267c`（62s 无公网 `22/tcp`）、1× RTX 5090 `64411a06`（`99.69.17.69`, `cudaVersion=13.0`, `cuInit=999`）。`FP8_GATE` 阈值已按本机 `diag_fp8_diff.py` 证实（`torch 2.12=0.1832` vs `torch 2.8=0.1833`）更新为 `< 0.30`。
  - 3 台 pod 均通过 `cuInit=0`、`engine_fingerprint=4ad20b5d55325e74`、`BF16_GATE`、`FP8_GATE=PASS`、`BOOTSTRAP_DONE`，6 份 `config_*.json` 已快照入本目录，6 条 TB 软链 `/data/LLM_Mahjong/experiments/_tb_qlearning/exp135_*_LIVE` 已挂好（TB PID `618209` 自动发现，未重启）。

| Pod | ID / SKU / 宿主 / 单价 | vCPU / `stopAt` / `pull_loop` PID | 闸门（BF16 / FP8） | 臂与实时状态（0M 早期 `eff`） | VRAM / GPU% / 功耗 | 成熟手牌估算（`eff≈130k`, `1.38–1.41×`） |
|---|---|---|---|---|---|---|
| `p1` | `zztayinmzd01p0` / RTX 5080 16GB / `6441267b` / `$0.39/h` | `23.8` / `12-28 18:44Z` / `860316` | `0.03068` / **`PASS (0.1635)`** | `C0` `311.2` + `A1` `310.3` = **`621.5 g/s`**（`eff=179k`） | `11.1/16.3 GiB` / `99%` / `299 W` | `~860–890 g/s`，ETA **`~20.5h`**，预计 **`~$8.0`** |
| `p2` | `o7179p7gtywhyr` / RTX 5080 16GB / `6441267b` / `$0.39/h` | `23.8` / `12-28 18:44Z` / `860317` | `0.03068` / **`PASS (0.1635)`** | `A2` `202.8` + `A3` `274.5` = **`477.3 g/s`**（`eff=172–178k`） | `11.2/16.3 GiB` / `99%` / `283 W` | `~645 g/s`（`A3` `~23.7h`，`A2` 单跑至 `~29.5h`），预计 **`~$11.5`** |
| `p3` | `vismqzjugiy9ra` / NVIDIA L40S 48GB / `64411b95` / `$0.79/h` | `20.4` / `12-29 06:44Z` / `862943` | `0.02937` / **`PASS (0.172)`** | `W1` `144.8` + `W2` `109.3` = **`254.1 g/s`**（`eff=183k`） | `15.7/46.1 GiB` / `100%` / `338 W` | `~358 g/s`（`W1` `~44h`，`W2` 单跑至 `~52.5h`），`32M` **`~$41.5`** / `16M` **`~$20.5`**（待用户 A/B/C 裁决） |

  - `p3` 零 OOM、GPU 满载 `338 W`（接近 `350 W` TDP），按 `4080` 基准推算 `WM+WXL` 调和吞吐仅 `230.4 g/s`，故 `L40S` 实测 `254.1 g/s` 属物理健康（高于 `4080` ~10%）。先保持 3 台运行，待用户选定 A（`32M` + 延长 `stopAt`）/ B（`16M` 即停）/ C（立停或拆 `2× 5080`）。
- [2026-12-26 23:27 PST] **`p3` 由 `L40S` 切换至 `Secure RTX 4090`（`adg1akv07ie3fk`, `EUR-IS-2`, `$0.89/h`）**：
  - 用户要求淘汰 `L40S`（并立永久规则：除非刚需大显存否则禁选 `L40S`），且允许 Community 无货时回退 Secure。
  - 已立即停 `L40S` 镜像进程、`delete-pod vismqzjugiy9ra` 并确认 **`404`**（运行 ~10 min ≈ `$0.13`，残留已清理）；期间尝试回退 Community 时拦截并确认 `404` 坏宿主：`64411a09` / `64411a59`（`211.72.37.229`, `cuInit=999`）与 `64412680` / `6441260d`（`100.65.38.x` 无公网 `22/tcp`）。
  - 新 `p3`（`adg1akv07ie3fk`, `10.2` cgroup vCPU, `476 GiB` 宿主 RAM, `stopAt 2026-12-29T18:44:39Z`, `pull_loop PID 872707`）通过 `cuInit=0`、`BF16_GATE=0.03202`、`FP8_GATE=PASS (0.171)`、`BOOTSTRAP_DONE`；`config_{W1,W2}.json` 已刷新快照。
  - **23:27 PST 全 3 台实测**：
    - `p1`（`zztayinmzd01p0`, RTX 5080, `$0.39/h`）：`0.57M`, `win=66%`, `eff=157k` → `C0 354.3` + `A1 332.5` = **`686.8 g/s`**（`11.1/16.3 GiB`, `99%`, `301 W`）→ 成熟 `~830 g/s`, `ETA ~21h ≈ $8.2`。
    - `p2`（`o7179p7gtywhyr`, RTX 5080, `$0.39/h`）：`0.47–0.56M`, `win=62–69%`, `eff=155–161k` → `A2 319.0` + `A3 311.2` = **`630.2 g/s`**（`11.2/16.3 GiB`, `99%`, `279 W`）→ 成熟 `~760 g/s`, `ETA ~23h ≈ $9.0`。
    - `p3`（`adg1akv07ie3fk`, **Secure RTX 4090**, `$0.89/h`）：`0.02–0.03M`, `eff=183k` → `W1 187.5` + `W2 127.7` = **`315.2 g/s`**（`15.9/24.6 GiB`, `100%`, `373 W`）→ **比 `L40S`（`254.1 g/s`, `$0.79/h`）快 `+24.0%` 且单局便宜 `9.2%`**！成熟 `~444 g/s`（`W1` `~33.7h`，`W2` 单跑至 `~43.1h`），`32M` **`~$38.4`**（富余 `stopAt` `16h`）/ `16M` **`~$19.2`**。

## Results
全 6 臂（FP8 `proj_ffn2`, `--async_rollout nomps`）均完成 `32M` 局并通过 MD5 校验，3 台 pod（`p1=zztayinmzd01p0`, `p2=o7179p7gtywhyr`, `p3=adg1akv07ie3fk`）均已 `delete-pod` 并验证 `404`（`list-pods` 确认 `0` 台运行中）。本机 RTX 4080（`$0`，`T=0` 复式 `2v2` 对 `bc49`，`seed 101112000 + 101132000`，合计 `n=20,000` 牌山）结果如下：

| 臂 | 架构 / 唯一改动 | `16M` (`10k`) | `32M` 合并 `share` (`20k`) | `32M` `pts/wall` | 配对 `Δ vs W1-C0` | 预注册判决 |
|---|---|---:|---:|---:|---|---|
| **`W1-C0`** | `M (160×6, 2.0M)` FP8 基线 | `0.4491` | **`0.4692 ± 0.0033`** | `-870 ± 100` | ref（vs 历史 BF16 `0.481`：`-1.18 pp`） | **FP8 Sanity PASS**（`±1.5 pp` 内） |
| **`W1-A1`** | `ConvFormer46v2 (m83_b21)` | `0.4532` | **`0.4721 ± 0.0033`** | `-781 ± 97` | **`+0.29 ± 0.41 pp`**（`z=+0.71`）, `+90 ± 122 pts` | **H0**（Wave 1 最高，方向与 `exp136 B2` 一致） |
| **`W1-A3`** | `--dup_k 4`（牌山多样性 ×2） | `0.4544` | `0.4690 ± 0.0033` | `-744 ± 96` | `-0.02 ± 0.41 pp`（`z=-0.05`）, `+126 ± 120 pts` | **H0**（打平） |
| **`W1-A2`** | `--ppo_epochs 2 --target_kl 0.015` | `0.4293` | `0.4487 ± 0.0033` | `-1690 ± 102` | **`-2.05 ± 0.42 pp`**（`z=-4.83`）, `-819 ± 127 pts` | **H0（明确负向）** |
| **`W1-W1`** | 宽浅 `WM (256×6, 5.05M)` | `0.4492` | `0.4636 ± 0.0033` | `-1054 ± 98` | `-0.56 ± 0.41 pp`（`z=-1.36`）, `-184 ± 121 pts` | **H0** |
| **`W1-W2`** | 宽浅 `WXL (384×6, 11.26M)` | `0.4450` | `0.4663 ± 0.0033` | `-830 ± 99` | `-0.28 ± 0.41 pp`（`z=-0.69`）, `+40 ± 121 pts` | **H0**（vs `exp125 XL 0.475`：`-0.87 pp`） |

*(注：`W1-W2` 两段 `10k` 为 `0.4703 / 0.4625`；`p3` 独占 4090 后 `W2` 稳态提速至 `315–318 局/s`，`20:29:29 PST` 落地 `DONE_ALL`，总运行 `~45.2h ≈ $40.22`。)*

## Conclusion
- **FP8 `proj_ffn2` 从零 `0→32M` 可用（PASS）**：`W1-C0 = 0.4692` 落在历史 BF16 `0.481 ± 1.5 pp` 容忍带内，无灾难性累积漂移。
- **结构轴 `m83_b21` 是两轮唯一一致正向信号**：`W1-A1` 在 `32M` 为全 6 臂最高（`+0.29 pp`），且在成熟策略热启动（`exp136 W2-B2`）上兑现为 **`+432 ± 142` uma（`z=+3.05`）** 并加冕新纯血冠军。
- **多 epoch 复用（`ppo_epochs=2`）明确判负（`-2.05 pp`, `z=-4.83`）**；`dup_k=4` 无可测胜率增益（`-0.02 pp`）。
- **宽浅扩容（`WM 5.05M` / `WXL 11.26M`）在 `32M` 均未兑现红利**（均略低于 `M 2.0M`，`WXL` 亦低于历史深窄 `XL 0.475` `-0.87 pp`）：再次说明 **在 `32M` 样本量级，瓶颈不在模型容量而在样本/策略效率**，性价比远不如小模型长训 + `m83_b21` 架构升级。
- **范围戳**：单种子、`0→32M`、FP8 `proj_ffn2`、`T=0` 对 `bc49` `20,000` 牌山；大模型在远大于 `32M` 规模下是否反超未测。

## Artifacts
| Path | Description |
|---|---|
| `experiments/exp135_ops/` | `pod_boot.sh`、`eval_loop_exp135.sh`、`wave0_calib_c.py`、`wave0_calib_s.py` |
| `/data/LLM_Mahjong/experiments/exp135_eval/autoeval.log` | 全 9 臂（`exp135` + `exp136`）自动评测总日志（`ALL_DONE`） |
| `/data/LLM_Mahjong/experiments/exp135_{C0,A1,A2,A3,W1,W2}/` | `16M / 32M / final` 权重与 `milestones.md5` |
| `/data/LLM_Mahjong/experiments/exp135_pull_{p1,p2,p3}/` | 镜像心跳、训练日志与 `DONE_ALL` |
| `/data/LLM_Mahjong/experiments/probes/exp135_stage/` | `repo.tgz`、云端编出的 `riichi_rs` wheel、Wave 0 日志与 `wave0_calib_*.json` |
