# Project Skills & Knowledge Base

> **🤖 AI Agent Directive**: Whenever you start a new session or work on this repository, you MUST read this file first. As the project evolves, if you encounter new bugs, hardware limitations, or make architectural decisions, you are required to **continuously update and append** to this skill file so that the project's context is never lost.
>
> **当前状态快照不在本文件**：看 [README「Current status」](README.md)（中文 README.zh.md）（冠军/纪元/进行中实验）和
> [docs/roadmap_epoch3.md](docs/roadmap_epoch3.md)（队列与路线）。本文件是**追加式教训账本**（时间序）。
> 早期条目（Phase 1 LLM 时代：A100/QLoRA/文本 rollout）保留为历史，Phase 2 已转 DNN + G4 flex，机型/费用见
> docs/gcp_compute_cost_and_quota.md §8。

## 1. Architectural Philosophy
*   **Three-Phase Deployment Strategy**:
    *   `Phase 0 (Local)`: Prototyping and logic debugging on local limited hardware.
    *   `Phase 1 (GCP Compute Engine)`: High-freedom agile development on an on-demand GPU VM (Start -> Sync -> Train -> Auto-Shutdown).
    *   `Phase 2 (GCP Vertex AI)`: Serverless, containerized Custom Training Jobs for large-scale unattended runs.
*   **Modular Reward System**: All environment reward models MUST be modularized. We use a registry pattern (`src/rewards/registry.py`) and a base class (`BaseRewardModel`). Never hardcode reward logic into the main training loop.

## 2. Hardware Constraints & Workarounds (Local RTX 4080 16GB)
*   **Constraint**: Standard FP16 RLHF training for modern models (e.g., 4B+ parameters like Gemma 4) will instantly cause Out-Of-Memory (OOM) errors on a 16GB VRAM GPU due to the need for multiple model copies (Active, Reference, Reward) and optimizer states.
*   **Solution implemented**:
    *   **QLoRA (4-bit)**: Must load models using `bitsandbytes` in 4-bit `nf4` precision.
    *   **TRL Native PEFT**: Rely on `trl`'s native handling of `peft_config`. By doing this, `trl` will use the base model weights with adapters turned off for the reference model pass, saving massive amounts of VRAM (eliminating the need to load a separate reference model).
    *   **Tiny Batch Sizes**: Keep `batch_size` and `mini_batch_size` down to 1 or 2 for Phase 0 testing.

## 3. Security & Git Hygiene
*   **NEVER** commit GCP service account keys (`*key.json`, `*credentials.json`), local environment variables (`.env`), or massive model checkpoints (`*.safetensors`, `*.pt`) to Git. The `.gitignore` has been specifically tailored to prevent this.
*   **AUTO-COMMIT RULE** (updated 2026-08-01, user-approved): The AI MAY run `git commit` autonomously at logical milestones — a completed feature/fix with relevant tests passing, or an experiment record update. Commit messages must be descriptive (conventional-commit style preferred). Keep commits scoped: don't bundle unrelated changes. **`git push` and any history rewrite (rebase/reset/amend of pushed commits) still require explicit user confirmation.**

## 4. Current Setup Status (May 2026)
- **Framework Replacement**: Abandoned `trl`'s `PPOTrainer`/`GRPOTrainer` due to their inability to handle interactive multi-turn POMDPs. Implemented a custom decoupled architecture (`ReplayBuffer` -> Custom Advantage Trainer).
- **Environment Decoupling**: All Mahjong physics and LangGraph orchestration logic moved to `src/tasks/mahjong`.
- **Secrets Management**: Implemented `python-dotenv` for securely loading `HF_TOKEN` from `.env`.
- **Local Testing Constraint**: The `peft` library upcasts embeddings to fp32. For Gemma models with 256k vocabs, this allocates >10GB VRAM instantly, causing OOM on 16GB GPUs even for 2B models. Use `Qwen2.5-0.5B` for local Phase 0 verifications.

- **RL Environment Stability**: For small LLMs, strict output formatting is achieved by combining Chain-of-Thought (`<think>`) prompts with Regex action parsing. Hallucinations (e.g. discarding unowned tiles) are managed via Action Masking (Forced legal rollout) to prevent infinite loops while preserving the negative gradient.

---
### Engine v2 & Training Lessons (Aug 2026)
- **Ukeire-greedy discard policy is a trap**: ranking discards by raw ukeire type-count REGRESSES hands — looser (higher-shanten) hands accept more tile types, so the metric favours breaking joints. Always rank by (post-discard shanten, then ukeire): `TileEfficiency.evaluate_discards_ranked`. This bug silently shaped both the original SFT teacher and the step reward model.
- **Greedy decoding kills RL**: `model.generate()` defaults to `do_sample=False`; policy-gradient RL then explores nothing and can only reinforce the SFT prior. Rollout generation must sample (we use temperature 0.9, top_p 0.95).
- **LangGraph recursion_limit defaults to 25** — a real full-length mahjong round needs hundreds of node transitions; pass `config={"recursion_limit": 1000}` to `graph.invoke`.
- **Qwen3.5 on 16GB (RTX 4080)**: Qwen3.5-2B trains fine with QLoRA but (a) peft has no default LoRA target-module mapping for `qwen3_5` — pass `target_modules=[q/k/v/o/gate/up/down_proj]` explicitly; (b) the 248k vocab doubles CE logits memory — max batch_size 2 at ~900-token sequences (batch 4 OOMs). Generation is fast (~1.5s/128tok on transformers 5.8).
- **SFT CoT must be faithful**: template "think" phrases get parroted verbatim by small models (observed May 2026). Derive the think text from the SAME computation that picks the action (shanten counts, ukeire comparisons, wait tiles, yaku from the scorer).

### RLHF Experiment Execution
- **Fresh Environments:** Every time a new training run is triggered, a new timestamped experiment directory must be created (e.g. `exp_name_YYYYMMDD_HHMMSS`) to avoid overwriting previous data. The only exception is when explicitly resuming a run (using the `--resume` flag).
- **Experiment Records (Aug 2026):** All experiments MUST follow the shared `ml-experiment-tracking` skill (`~/Workspace/SKILLS/ml-experiment-tracking/SKILL.md`, linked into `~/.claude/skills/`): write `EXPERIMENT.md` (purpose / method / success criteria) BEFORE launching, append progress during the run, record results / conclusion / artifact manifest after, and keep `experiments/INDEX.md` up to date. The May 2026 baseline run left no record of its intent or outcome — that must not happen again.

---
### Status Snapshot (2026-08-02 — supersedes the May/early-Aug snapshot)
- **Naming convention (adopted 2026-08-02)**: experiments get descriptive names (`exp1_shaping_arms`, `exp2_settlement_vs_pbrs`, …); `infra revN` refers ONLY to the training-stack configuration (rev1 baseline / rev2 fast-path+4-game batching / rev3 bf16_lora+12-game batching+update batch 4). Never number experiments by infra revision — that conflation caused real confusion in the 08-02 session.
- **exp1 (shaping arms) COMPLETE**: PBRS+REINFORCE vs +PPO vs PPO+value-bundle on infra rev3, stopped at ep24-26, arena-judged. Verdict: no significant strength change vs SFT anchors in any arm (+1038/+331/−1475, all CIs cross zero) despite large style migration. Full report: `experiments/reports/report_exp1_shaping_arms_20260802.md`.
- **May-era blocking issues all resolved**: format collapse (weak adapter) fixed by 3-epoch SFT adapters; action-type whitelist enforced in `table.py` ACTION_RE; reward exploits eliminated by the v2 engine + PBRS rewards (experiments/designs/reward_energy_pbrs.md).
- **Algorithm stack**: PBRS potential rewards (telescoping-consistent, unfarmable) + optional dora value term; PPO (no critic, KL early stop) or REINFORCE; optional initial-hand covariate baseline. 47 unit tests.
- **Throughput stack**: batched parallel rollout (near-linear to 24 games), bf16 LoRA on A100 (+55% over nf4), fast-path kernels; per-game cost 525s → 100s (5.2×).
- **Next majors queued** (TASKS.md): v3 threaded-context architecture (design doc ready), critic head vs duplicate-deal decision pending variance decomposition from the current fleet's data.
- **Repo layout**: legacy `checkpoints/`/`logs/` and `src/data_loader.py`/`src/models/` stubs unchanged (archive/delete manually when convenient). → `src/data_loader.py` and the whole LLM stack were deleted 2026-11-01 (see that entry); `checkpoints/`/`logs/` stay frozen on disk, untracked.

### Ops Lessons (Aug 2026, GCP session)
> The generalizable GCP practices from this project (and the other workspace trainers) are consolidated in the shared **`gcp-trainer`** skill (`~/Workspace/SKILLS/gcp-trainer`, loaded via `~/.claude/skills`) — consult it first when launching cloud runs; new *generalizable* lessons go there, project-specific facts stay here.
- **Stopping a GPU VM forfeits its capacity** — us-west1-b A100 was gone on restart (`zonesAvailable: ''`); had to recreate in europe-west4. Weigh idle cost vs stockout risk before stopping.
- **Instance names are project-global with global DNS** — a TERMINATED VM blocks its name everywhere.
- **`pkill -f` self-match**: the pattern text appearing ANYWHERE in your own command line (even in a later pipeline segment) kills your own shell. Bracket trick `[r]un_training` only helps if the literal string appears nowhere else in the command.
- **nohup python stdout is block-buffered** — export PYTHONUNBUFFERED=1 (baked into run_training.sh) or logs look frozen mid-epoch.
- **Home-uplink rsync tax (~1Mbps)**: sync code via git push → VM `git pull` (repo is public); rsync only for data (with sha256 gate). A background task's `| tail` masks failures — check real exit signals, not pipe tails.
- **Don't sample generated files mid-write** — the value corpus sha changed between generation and shuffle finishing; verify AFTER the producing task completes.

---
### GCP Phase 1 Infra Facts & Lessons (Aug 2026)
- **Project**: `workstation-185016` (billing enabled). Results bucket: `gs://llm-mahjong-experiments` (us-central1). VM: `mahjong-a100` (a2-highgpu-1g, 1×A100 40GB) in **us-central1-b** — zone `-a` was A100-STOCKOUT on 2026-08-01; the error message lists which zones still have capacity.
- **Quotas (re-checked 2026-08-02)**: on-demand A100-40GB=**1 per region** (A2_CPUS=12, exactly one a2-highgpu-1g), preemptible A100=**16 per region**, L4=8, T4=4, A100-80GB=0, H100 metric absent (must request). `PREEMPTIBLE_CPUS=0` everywhere but **that does NOT block Spot** — with no dedicated preemptible CPU quota, Spot draws from the STANDARD pool (the earlier "Spot unusable" note was wrong). TPU v5e quota exists but bitsandbytes has no XLA backend and interactive rollouts thrash XLA recompilation — not worth the port for this workload.
- **Provisioning model: use DWS flex-start, not on-demand** — a2-highgpu-1g costs $3.674/h on-demand vs **$2.020/h flex-start (−45%)** vs $1.928/h Spot; flex-start is only ~$2.4 dearer per 26 h run than Spot but **cannot be preempted for up to 7 days**, and a 50-epoch run measures ~26 h (30 min/epoch at parallel_games=12), a 6× margin under the limit. It also draws preemptible quota, sidestepping the 1-per-region on-demand cap. Full cost/quota analysis, exact SKUs, gcloud flags and G4 (RTX PRO 6000) evaluation: **[docs/gcp_compute_cost_and_quota.md](docs/gcp_compute_cost_and_quota.md)**.
- **GPU selection for this pipeline**: wall-clock is dominated by RL rollout (batch-1 autoregressive decode), which is **memory-bandwidth-bound, not compute- or VRAM-bound**. Rank GPUs by bandwidth: L4 300GB/s < RTX 4080 717GB/s < A100 1.6TB/s. An L4 is *slower than the local 4080* and saves nothing ($43 vs $48 per full run); A100 40GB on-demand (~$3.67/h, ~13h) is the sweet spot.
- **Default VM service-account scope is `devstorage.read_only`** — GCS uploads fail silently late. Create VMs with `--scopes=storage-rw,...` (baked into `scripts/phase1_ce/start_vm.sh`).
- **DLVM `common-cu129-*` images ship NO conda** (despite older docs) — bootstrap a plain python3.10 venv; pinned deps in `scripts/phase1_ce/requirements_pinned.txt` (mirrors the local rlhf_mahjong env; torch cu130 wheels need the driver-580 image family).
- **`trainer.py --resume` only reuses the directory name** — no optimizer/epoch state restore, and no checkpoint exists until SFT fully completes. Until real mid-run resume lands, preemptible/Spot runs would corrupt the pre-registered epoch-count criteria; run on-demand.
- **Run hygiene**: `run_training.sh` traps EXIT → uploads the whole experiment dir + nohup log to GCS, then `shutdown -h now`, so the VM never idles on the meter even on crash.

---
### Rollout Performance Diagnosis (Aug 2026, controlled benchmarks)
- **Qwen3.5 without the fast-path kernels is host-launch-bound, not GPU-bound**: the hybrid linear-attention layers fall back to a torch implementation ("The fast path is not available…" warning at every startup) that fires dozens of tiny kernels per layer per token. Measured: 2B nf4+adapter decode = 18 tok/s on RTX 4080, **11 tok/s on A100** (the faster GPU LOSES because the a2 Xeon's single core is 1.85× slower than the local desktop CPU — GPU util ~18%). Decode speed is flat vs prompt length (25.4 tok/s @ 1 tok vs 24.4 @ 900 tok prompt), i.e. fixed per-token overhead, not O(T) recompute.
- **Quantization is a minor factor here**: bf16 (no nf4) only lifted A100 decode 11.1 → 14.6 tok/s (+32%).
- **Fast path needs BOTH `flash-linear-attention` AND `causal-conv1d`** (`is_fast_path_available = all(...)` in modeling_qwen3_5.py) — installing fla alone does nothing measurable. causal-conv1d must be COMPILED and torch's CUDA version must match system nvcc exactly at the major level (torch cu130 wheels + system CUDA 12.9 toolkit → build rejected; fix: `torch==2.12.1+cu129` on the DLVM cu129 image, then `CAUSAL_CONV1D_FORCE_BUILD=TRUE pip install causal-conv1d --no-build-isolation` with CUDA_HOME=/usr/local/cuda-12.9; needs `wheel ninja packaging` preinstalled).
- **Old "generation is fast (~1.5s/128tok)" note above is superseded** — with sampling + adapter + fallback path the real number is ~7s/128tok locally.
- Headroom beyond kernels: parallel-game batched rollout (GPU util has 5-8× slack), bf16 rollout weights, torch.compile/static cache. Cost math that motivated all this: at 11 tok/s an A100 run = ~50h ≈ $180.

- **DNN rollout 时间构成与 GPU 批量推理决策（2026-08-15，已定，触发条件见末尾）**：DNN 自对弈 rollout 全在 CPU（fork worker、batch-1 推理），GPU 只做更新步。实测 batch-1 CPU 延迟：cnn_m 0.64ms、vit_small 2.31ms（3.6×），但整体吞吐只差 1.6×（25.4 vs 15.8 局/s，G2 30 workers）——反推每局 ~430 次网络调用，时间构成：**cnn 网络 23%/引擎 77%；vit 网络 52%/引擎 48%**。结论：①逐次调用发 GPU 是负收益（kernel 启动+PCIe > 0.64ms）；②中心化批量推理（并行对局状态凑 batch）受 Amdahl 封顶——cnn 上限 1.3× 不值得，vit_small 实际 ~1.6-1.8×，需重构对局循环为协程/状态机（鸣牌/打断窗口是易错区），当前不做。**触发条件（用户已拍板：未来探索更大 transformer 时做）**：batch-1 延迟 ≥10ms 级的架构（网络占比 80-90%，Amdahl 上限 5-10×）或大规模对局立项。排序提醒：引擎优化（向听缓存等）对所有架构生效且吃掉 cnn 的 77%，应排在 GPU rollout 之前。

---
### Rule Fidelity: EMA RCR 2016 Audit (Aug 2026)
- **Benchmark document**: the European Mahjong Association's *Riichi — Rules for Japanese Mahjong* (2016 revision). A Chinese translation lives at `breizhmahjong.fr/wp-content/uploads/2015/11/RCR_2016_trad-chinoise.pdf` (the host 403s bare `curl` — send a browser UA). No poppler on this box; extract text with `gs -sDEVICE=txtwrite -dTextFormat=3`.
- **The EMA rules have NO red fives.** `has_aka_dora=False` and a plain 1-9×4 wall are *conformant*, not a gap — the earlier "aka dora missing" entry in `engine_known_issues.md` was wrong. What RCR 3.12 does require is **ura dora**, which really was missing.
- **The subtlest engine bug found: furiten memory must survive the tile being called.** `_claim_discard` popped the called tile out of the discarder's river, and furiten read that river — so pon-ing a tile silently un-furitened the player who discarded it. Fix: keep a permanent `furiten_river` (append-only) separate from the display `discards`. Any engine that models "the river" as one list will have this bug.
- **Kan must consume a live-wall tile** (RCR 3.7.1). Drawing the replacement from the dead wall without moving the live wall's tail into it silently grows the round by one draw per kan. Combined with no round-wide 4-kan cap (3.7.2 — the old code only capped melds *per player*, so 16 kans were reachable) this was a live reward-hack path: each kan flips another dora indicator.
- **Riichi's 1000-point stick must be escrowed, not paid** — if the declaration tile is ronned the riichi never happened (3.12). Model it as `riichi_pending`, settled by `advance_turn`/`_claim_discard` and voided by the ron path.
- **Same-turn furiten needs a snapshot, not a live query.** Compute "who could have ronned this discard" at discard time (`_ron_chance`) and apply the flags only when the interrupt window closes — querying waits after the window would either see mutated hands or block the very ron being declared.
- **Chankan forces the added kan to be a two-phase action**: `step` opens a ron-only interrupt window and mutates nothing; `resolve_pending_kan()` completes it. Every driver of the engine (orchestrator, batch_rollout, SFT generator) must handle the new `info["chankan"]` branch — a driver that treats "not discarded" as "same player continues" will spin forever on the un-mutated kan.
- **`_waits` memoization is worth 4x**: furiten checks, the missed-ron snapshot and the riichi-ankan test all hit the same hand repeatedly; each miss is 34 shanten evaluations. Random-policy throughput went 1.2 → 5.1 games/s, i.e. the added rule fidelity ended up *cheaper* than the old engine.
- **Round randomization** (`randomize_round=True`, training default) samples round wind (东/南) and dealer seat. It changes only VALUES in the 场况/自风 lines, not the template shape — so an old SFT adapter still parses, but the teacher corpus should be regenerated (`RANDOMIZE_ROUND = True` in `generate_sft_data.py`) or the model only ever sees 东1局/庄家0.
- **Cross-run comparability**: a rule change invalidates comparison with in-flight runs. exp1's three arms (started 2026-08-01) are on the pre-audit engine and must not be compared against post-audit runs.

*(End of SKILLS.md. Append new learnings below this line in the future.)*

## 运维教训（Ops Lessons）
- **`pkill -f <pat>` 自杀陷阱（2026-08-14 第三次踩）**：pattern 出现在自身 `bash -c` 命令行里 → 杀掉自己的 shell，命令以 exit 144 中断，**后续同一调用里的语句不会执行**（这次导致文档编辑丢失）。可靠做法：先 `pgrep -af` 拿到 PID 再 `kill <pid>`，或把 kill 与后续动作拆成两次调用。

- **诊断性探针必须自带正对照**（2026-08-11 exp4）：单看「隐状态解释不了回报（EV 0.02）」无法区分「工具坏了 / 表征不行 / 目标本质不可预测」。加两条对照后结论才封闭——引擎真值特征同样只有 0.021（排除表征），隐状态解码 prompt 内明写的自家点数得 0.46（排除工具）。**留出集要按对局切分**（同局共享终局结算，步级切分会泄漏标签），**超参要在训练集内 CV 选**（在测试集上挑 alpha = 偷看，会系统性高估）。
- **子集覆盖率要核对**：引擎特征探针初版只解析出 21% 的状态（14 张手牌算不了受入被静默丢弃），与 LLM 探针的全量样本不可比。修正（按最佳切牌评估）后覆盖率 100%，结论才成立。任何「过滤后比较」都要先报覆盖率。

- **监控的「VM 不见了」必须二次确认**：`gcloud describe` 偶发瞬时失败会返回空串，单次空值当关机会误报完赛（2026-08-11 exp4 竞技场误报，实际 VM 正常运行）。判定关机需连续 2 次确认，且要把「查询失败」与「资源不存在」区分开。
- **在别的脚本还在 bootstrap 时挂第二个任务，venv 可能尚不存在**：`source ~/venvs/rlhf/bin/activate` 静默失败 → 退化到系统 python → ModuleNotFoundError。并行加挂任务时用**绝对路径的解释器**（`$HOME/venvs/rlhf/bin/python`），不要依赖 activate。

- **（2026-08-10 事故）flex 机 DELETE 终止动作 + 只在结束时上传 = 任何 GCE 发起的终止都全损**：宿主机事件在 36h 死线前 18h 终止了 exp4 训练机，DELETE 动作连盘蒸发 17h 状态。「不抢占」承诺不覆盖宿主故障。修复已固化：①终止动作改 STOP（盘活下来可走退役取证流程）；②run_training.sh 内置 10 分钟增量 GCS rsync（损失上界 = 10 分钟）；③max-run-duration 给 1.8× 余量（48h）。

- **老机退役标准流程（2026-08-09 三台 8-01 on-demand 机执行）**：停机不删 = 每台 200GB 盘 ~$20/月白烧 + 名字占坑（曾致创建静默失败）+ flex 机停机即废（不可重启）。退役流程：卸引导盘 → 同区临时 e2 只读挂载（`mount -o ro,noload`，选**最大**分区——云镜像有 BIOS/EFI 小分区，取「最后一个」会挂错）→ 盘上 experiments+日志 tar 流式上传 `_salvage/` → **回读 manifest 非空才放行删除** → 删临时机/实例/盘。三台共抢救 725MB（$0.015/月）换掉 $60/月。

- **临时机（DELETE-on-termination）把每个脚本错误都放大成整机自毁**：exp2 竞技场两次「启动即死」（① `gsutil rsync` 不自动创建本地目标子目录，与 `cp -r` 不同；② `python scripts/xxx.py` 的 sys.path[0] 是脚本目录，`import src` 必须 `PYTHONPATH=仓库根`——训练用 `python -m` 从未暴露）。对策已固化：EXIT trap 先抢救日志到 GCS orphan_logs 再关机；发射脚本内置 preflight import/CUDA 检查，败在第一场比赛之前；发射后必须亲眼确认第一步实质进展（preflight OK + 首场开打），不能只看进程存在。
- **多步脚本禁止无条件成功标记**：旧竞技场脚本三场全败仍打 ARENA_ALL_DONE。成功标记必须由每步退出码聚合决定（FAILED 标志位），否则监控把失败当完赛。

- **（2026-08-15 a0 事故）重复并发发射会让 bootstrap 自我竞态**：pgrep 误判时代对同一 VM 多次发射 runner，两份 bootstrap 并发——崩掉的那份在兄弟进程 pip 装完 mahjong 之前就 `import`，报 ModuleNotFoundError 后 EXIT trap 自关机；事后验尸 venv 却是完整的（另一份装完了）。这类「事发时缺、验尸时在」的幻影缺包，先怀疑并发发射而不是网络。修复已固化：runner 起跑前**硬校验依赖闭包**（在将要执行 run 的同一解释器里 import 全家，失败打印 `which python`/pip list 后大声退出）；发射永远单次、以 GCS artifact 验证而非进程列表。参见上文 venv bootstrap 竞态条目——同族，成因不同（他挂 vs 自挂）。

- **（2026-08-16）TensorBoard + rsync 镜像 = 静默失读**：TB 的 DirectoryWatcher 假定事件文件
  **只追加**；`gsutil rsync`/`rsync` 更新文件走"临时文件+rename"= 换 inode，TB 撞上后该 run
  静默停止索引（run 列表里在、scalar 全无——正是"cloud_vit_RL 又没了"的病因，概率性复发）。
  修复：两段式镜像——rsync 落 staging 目录，再 `cp -f` 原地覆写（同 inode，对 TB 等于纯追加）。

- **（2026-08-16 exp12 确认）PPO 后期平台 = 熵奖励均衡，不是噪声也不是步长**：恒定 entropy_coef
  （0.03）在策略梯度信号萎缩的末段变成主动约束，把策略钉在人工高熵位（H~1.18）。三臂单变量消融：
  熵 0.03→0.01 臂 +1073±594（发现+独立确认合并，p≈0.0004，新冠军 E-700k）；4× 批量臂 null
  （点估计 −841，反证"优势噪声地板"假说）；lr↓ 臂 null。**训练配方**：熵系数要退火——前期 0.03
  探索，决出率饱和/pg_loss 萎缩后降至 0.01；进一步退火待测。档案：experiments/exp12_plateau_prereg。

- **（2026-08-15 决策）自对弈 `win_rate` 更名 `decisive_rate`（仅 TB 展示层）**：该指标 = 有人和牌的对局比例（1−流局率，四座同网，上限 100%），是**风格**指标不是强度指标，曾两次误导分析（人类顶级对局参照：流局率 13-16%）。强度排名只认复式牌配对竞技场。实现：trainer 写 TB 时经 `TB_TAG` 映射；train_log.json 字段名**不动**（下游报告/探针/resume 兼容）；历史已完成 run 用 `scripts/rebuild_tb_from_log.py` 重建到 `tensorboard_r/`（原目录保留），正在跑的 run 于下次自然重启时切换。

- **（2026-08-16 决策）主线=纯自对弈（AlphaZero 志向），教师先验产物只做测量仪**：exp14
  证明 BC warm-start 在 240k 局甩开从零同行 +3482±1042（项目史上最大效应）——但用户明确：
  把教师知识装进起点违背「从对局中自行探索」的初衷（那是初版 AlphaGo 路线）。规则：
  ①冠军谱系只认零教师知识的 run；②教师系模型（bc_*、exp14 系）只入 Elo 锚点池当基准/
  陪练（只测不教）；③「exp14 参照曲线 − 纯自对弈曲线」的差距收敛到 0 = 自行探索的成功
  判据；④哲学一致的加速手段是往自对弈里加搜索（AlphaZero 的真配方是 self-play+MCTS
  放大），而不是加教师。档案：experiments/dnn_exp14_bcvit_rl_20260816。

- **（2026-08-17 配方结论）优势 winsorize 保留 ±5σ；vit 谱系天花板低于 cnn**：exp16 单变量证明
  放宽到 ±10σ 显著变弱（−1064±1015）且满贯+频率不变——大番 reward-cap 担忧结案，±5 是有益
  方差控制。exp15 证明 vit 在冠军配方下 ~350k 局到顶 ~950 Elo（此后 850k 局平台），败于
  cnn 冠军 e700（−1475±1103）：**结构先验改变爬升速度、不改渐近线**。主线下一杠杆：
  exp17 GAE 归因（A0=GAE+cnn 从零 600k 得 1022 分 + 自发立直 14.9%，两项都超 e700 谱系）。

- **（2026-08-19 配方结论）1012 平台被两条正交路线分别打破**：exp17-C 证明 GAE(λ=0.95) 是
  信用分配侧的真杠杆——同协议单变量 +66 Elo（1079.7，纯自对弈新纪录）、立直率 0.117→0.243、
  700k 终点仍在爬升；exp19 证明 ConvFormer（花色内卷积 stem + rank 相对偏置 + 容量对标 +
  warmup 优化包）让注意力从 928 抬到 1065.7（慢热高顶型）。**当前冠军配方候选 =
  GAE + 熵台阶（+ ConvFormer 待 exp20 合体验证）**；与教师参照线（1117.7）缺口收窄到 38 分。
  运维教训：warmup 步数必须按「占总更新数比例」（~5-10%）设定，绝对步数在小更新量训练里会
  吃掉半程（exp19-r1 因此报废重发）。

- **（2026-08-19 北极星，用户定调）项目最终目标 = (a)**：用**纯自我对弈、零人类知识注入**的学习
  系统，在麻将上自行发现完整技能栈（防守的自发涌现为里程碑判据），**爬到人类高手水平——
  到达本身即目的（科学验证）**。(b) 反向向模型学习麻将新知、(c) 方法论迁移到其他领域，
  为未来方向，现阶段不投入。每个实验设计须回答「它把我们推向 (a) 了吗」。
  推进方式：Claude 自主迭代（预注册→发射→判定→下一步），在里程碑汇报；仅在纯度相关分岔
  或成本跃迁时请用户裁决。前置基建：Elo 池须加入人类校准外部锚点（仅用于测量，不进训练），
  否则「人类高手水平」不可判定。

- **（2026-08-21 运维教训）复用云机前必须等 TERMINATED；死 run 是静默的，要有心跳告警**：exp20 首发射
  落在上一个 run 的 EXIT-trap 关机窗口里，2 分钟后被一并关掉，首 iter 哨兵给出假阳性，两天后才被
  发现重发（VM 关着未计费，但时间全损）。规则：`instances start` 对 RUNNING 机是 no-op 成功，
  不能当「机器可用」信号；发射后除首 iter 确认外，必须挂 train_log 新鲜度心跳（>30 min 未更新即报）。
- **（2026-08-21 用户规则）每个长跑任务必须有心跳监控**：统一用 `scripts/phase2_dnn/watch_run.sh <run>`
  （train_log 新鲜度 >40 min 报 STALE、games_final 报 DONE、30 min 无日志报 MISSING）；本地长评估
  用等价的 mtime/进程心跳。会话重启后第一件事是重建全部心跳。
- **（2026-08-21 决策）人类标尺 = Mortal**（用户批准）：仅作冻结外部锚点入 Elo 池用于测量，训练永远
  不接触。M3 前须先核实 Mortal 权重的可获得性（其官方不公开分发训练权重）；若不可得，备选
  Akochan（全开源）或人类牌谱 BC 标尺。
- **（2026-08-22 性能）rollout 引擎优化 3.17×（4.65→14.76 局/s 单线程，语义零变化）**：元凶是每次打牌后
  对三家各做 34 次 shanten 的 `_waits`（占 64%）；修法=13 张先判听牌再扫描 + 候选剪枝（同花色 ±2/
  同牌，国士形全扫）+ 进程级 shanten LRU + 立直候选 14 张门控 + 荣和用 memoized waits 预门控 +
  DNN 路径关掉 LLM 文本观测 + numpy 编码器 + tile_to_34 查表。护栏：固定种子贪心轨迹 sha256
  （`scratchpad/snapshot_traj.py` 思路）必须逐字节一致 + 全套测试。引擎份额 77%→~45%，
  下一步 GPU 批推理（scale-up 前置）。档案 experiments/perf_rollout_20260822。
- **（2026-08-22 结论）三条渐近线 + 梯度竞争假说证伪**：纯自对弈现配方族的平台——cnn 无 GAE ≈1012、
  ConvFormer（含 ×GAE 合体）≈1060、vit ≈930；**冠军仍 cnn+GAE 1079.7**，GAE 与 ConvFormer 不可加。
  exp20 在 1.2M 饱和后 defense_iq 仍 ≈0 ⇒「攻击饱和后防守自发浮现」不成立；剩余解释=生态均衡
  （种群推牌近似最优），对手联赛（纯）为主手术，输入 v3（exp23）裁决输入层假说。风格≠强度再证。
- **（2026-08-22 性能）GPU 批推理服务使 20M 模型 rollout 9.5×**（`src/agents/dnn/infer_server.py`，
  `cfg["gpu_infer"]`；跨进程 RPC：共享内存槽位 + 单信号量 + 广播 Condition + CUDA graph 分桶）。
  小模型（cnn_m）仍走 CPU。坑：①spawn 服务重导入 `__main__`——任何启用入口必须 `if __name__`
  守卫；②`torch.nonzero` 对并发写的共享张量会内部断言——用 numpy 快照；③`pkill -f` 的模式若出现在
  当前 shell 命令行会自杀——清理放脚本文件；④cudnn.benchmark 在批尺寸漂移下反复自调（默认关）；
  ⑤CUDA graph 每桶占显存，本机（llama-server 占 14GB）只能 ≤64 桶；⑥批推理后瓶颈转到 CPU worker
  周转，scale-up 时该买 vCPU 不是更贵的 GPU。档案 experiments/perf_gpu_rollout_20260822。
- **（2026-08-22 用户规则）后续所有训练 run 统一用 GPU 批推理 rollout**：trainer 加 `--gpu_infer`
  （`--infer_max_batch 128 --infer_wait_ms 4`），云端 L4 设 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。
  小模型（cnn_m）本机 GPU 路径略慢于 CPU（32 vs 40 局/s），仍按规则走 GPU，首个云端 run 实测校准；
  等价性为统计级（采样在 GPU RNG），贪心轨迹 hash 不再作为跨路径护栏。
- **（2026-08-22 结论）防守嫌疑全部排除后只剩生态均衡**：exp23 证明补齐完整公开记录（v3 编码）既不提升
  强度（1062.6 vs 1079.7）也不催生防守（defense_iq 0.008）；至此感知/信用/采样/输入/攻击饱和五项
  全部排除，唯一剩余解释=当前种群里推牌近似最优。**exp22 纯谱系对手联赛为唯一主手术**；
  联赛对手池只能含零教师知识模型（bcrl14/bc_* 不得进训练对手池，只留在评分池）。
- **（2026-08-22 用户裁定）rollout 基建统一，不按模型规模自动切换**：曾提议「<5M 参数走 CPU 推理、大模型
  走 GPU 服务」以省小模型 ~10% 开销，用户否决——统一用 `--gpu_infer`（学习者）+ `--gpu_infer_opponents`
  （联赛池）让各 run 的吞吐/对局构成可比。实测归因：exp22 比 exp17-C 快 1.55×（29→45 局/s）几乎全部
  来自引擎优化；GPU 服务对 2M 小模型零贡献、对 ≥10M 模型 ~10×。
- **（2026-08-23 基建）雀魂实战桥接 = MJAI 协议 bot + 引擎影子桌**（`src/agents/dnn/mjai_bridge.py`，手册
  `tools/majsoul_bridge/README.md`）：仿 MahjongCopilot，它负责抓包/翻译/点击，我们只实现 `react(mjai_event)`。
  关键决策：影子桌**继承真实引擎类**、由事件驱动而非另写观测翻译——编码器与合法动作生成零改动，训练/实战
  观测分布天然一致；保真由「引擎自对弈→MJAI 流→影子桌」逐决策张量对比守护（400 局 7004 决策逐位一致）。
  坑：MJAI 杠后单发岭上 `tsumo`（引擎隐式摸）→ 按 tsumo 事件计活牌；抢杠要在 kakan 写入前判定；MC 不转发
  局结果（安装器补丁转发 `end_kyoku`/`end_game` 才能计顺位）；引擎无红五 → 折叠观测、出牌优先留红五。
  评估须走 ml-experiment-tracking（预注册 `experiments/exp24_majsoul_live_prereg`），发射需用户账号与浏览器。
- **（2026-08-23 exp25）出牌温度是被忽略的强度杠杆**：同一冠军 checkpoint 贪心(T=0) vs T=1 采样，复式牌 1000 副
  **+484±418（贪心胜 56%）**，与一次代际提升同量级。历史 Elo 池/竞技场全是 T=1 口径，贪心口径绝对值整体上移
  （相对排序未验证）。实战（雀魂）与对外对比用 T=0；`run_arena_dnn.py --dnn_temperature_a/_b` 支持每边独立温度。
- **（2026-08-23 人类标尺）雀魂内置 AI 牌谱评分（"maka"）可作免费的人类校准读数**：C~C+≈初级–铜、B~A≈银–金、
  A+~S-≈金–玉–王座、S~S+≈魂天（来源 NGA tid=44460732 等）。纯自对弈冠军 exp17-C 贪心实战首读 **C+（仅 1 半庄，n=1）**
  ——方向性地把 Elo 池 1079.7 放在人类入门–铜级。maka **每日调用次数有限**，要按半庄攒样本、挑代表性对局评。这是北极星 (a) 第一次对人类刻度定位；以后每个候选冠军实战后都记
  maka 档位（局数 ≥30 半庄才写结论），与 Elo 池、defense_iq 并列成为三把尺。
- **（2026-08-23 测量 bug）竞技场配对分差曾用 A−50000**：引擎单局制下流局的立直棒不返还，四家点数和 <100000，
  整笔漏点被记成 A 的损失（≈ −170~−370/副，且量纲减半）。同一模型自打 1000 副给出 −167±40 才暴露——
  **任何 A/A 对照应恒为 0，是最便宜的指标体检，以后新指标先跑 A/A**。已改为 A−B（0f83e84）；旧数字
  ≈ (新−leak)/2，正结论偏保守、小幅负结论可能是假的；Elo 池纪元 2 重校一并修正。
- **（2026-08-23 exp26）杠不是当前瓶颈**：人类杠常识（听牌暗杠必杠、禁大明杠）套在冠军上无显著收益
  （−4±316）；模型对杠的取舍已是自对弈生态下的局部最优。用户实战印象"不爱杠"来自生态（杠的期望收益被压扁），
  不是漏学。规则覆盖器 `src/agents/dnn/overrides.py` 是只测不训的诊断工具，可复用于其他"有没有学到 X"问题。

- **规则近似会悄悄削减动作空间（2026-08-23 暗杠案例）**：`_can_ankan` 对 RCR 3.12(2)"四张只能读作刻子"用了"手里有相邻牌就拒绝"的保守近似，看板回放时发现立直后摸第四张 5s（234s+555s+单骑）没有暗杠选项。改为枚举所有听牌拆分精确判定（`_tile_only_as_triplet`）。600 局冠军自对弈实测：立直中摸第四张 13 次，旧规则放行 7、新规则 13 → 每 100 局多 1 个合法动作（0.014% 决策），训练分布影响可忽略，但按纪元规则仍视为引擎变更。**流程教训**：引擎改动必须 (1) `anchors.json` 记录引擎指纹（`run_elo_league.py stamp`），`rate` 遇到不同指纹拒绝运行（`--allow_engine_mismatch` 可覆盖并打标）；(2) 正在跑的实验（含本地收尾链）必须在旧引擎下收尾——改动放分支，等实验关账后再合并并重校锚点池。
- **（2026-08-23 费用）DNN 自对弈的每美元吞吐由 vCPU 决定，不是 GPU**：g2-standard-32（$2.6/h，32 vCPU）≈ 39 局/s
  ≈ 15 局/s/$；a2-highgpu-1g A100 flex（$2.0/h）只有 12 vCPU ≈ 15 局/s ≈ 7.5 局/s/$——Phase-1 的"A100 flex 最划算"
  只对 LLM 解码成立。省钱顺序：本机 24 核 + 4080（78 局/s，免费）> spot g2（~$0.9/h，需自动复活 + `--resume`）>
  换 vCPU/GPU 比更高的机型。VM 跑完直接删除（盘费 $10/台/月）。
- **（2026-08-23 实测）云端默认机型改为 g4-standard-48 flex-start（$2.25/h，48 vCPU + RTX PRO 6000）**：
  同一 K=32 向量化 rollout 下 cnn_m_r **279 局/s**（L4 g2-32：104）、handset_xl **159.5**（L4：36）——每美元 3–5× 于
  g2 按需，且 flex 7 天内不抢占。要点：**只用 flex**（按需 $4.5/h 性价比崩）；盘必须 hyperdisk-balanced（pd-balanced 被拒）；
  `--provisioning-model=FLEX_START --instance-termination-action=DELETE --max-run-duration=12h`；us-central1-b 秒拿到容量；
  torch cu129 wheel 原生支持 Blackwell（sm_120）。L4 上 handset_xl 是 GPU 封顶（单行前向 206 µs vs 4080 95 µs）。
- **（2026-08-23 再犯）`pkill -f` 模式出现在本 shell 命令行（含 heredoc 正文）就会自杀（exit 144）**：把 kill 脚本先单独写进文件，
  再用一条不含模式字符串的命令执行。
- **（2026-08-23 用户规则）任务 launch 之后必须确认其性能符合预期，否则立刻查问题**：exp27-B（handset_xl）发射后
  GPU 100%、第一轮 3.8 min、第二轮 14 min 不出——不是"大模型就慢"，而是 rank 偏置 `bias[:, bucket]` 的高级索引反向在
  GPU 上对 20 个槽位做 1.1 亿次原子累加（30 s/minibatch）。发射清单：①前 3 轮的 局/s 与基准对照（训练口径 ≈ rollout
  基准的 40–50%）；②GPU 利用率/显存与预期量级对照；③对不上就 py-spy dump 看卡在哪一行。
- **（2026-08-23）云机取代码改为 `git clone` 公开仓库 + 固定 SHA**（`scripts/phase2_dnn/launch_g4_git.sh`）：比 scp 整目录快、
  可追溯；脚本硬门：SHA 必须已在 origin/master，否则拒绝发射（实验改动先 push 再发）。
- **（2026-08-23 坑）在云机上 `pkill run_dnn_cloud.sh` 会触发 runner 的 EXIT trap → `shutdown -h` → flex VM 直接 TERMINATED**。
  要重启某个 run：只 kill 训练器进程并先摘掉 trap，或干脆删机重建（更干净）。
- **（2026-08-23 用户规则）探索更大模型或不同架构时，不得直接下"scale / 该架构没用"的结论**：先用多个指标确认训练效率正常——熵平台高度/出现时机
  （熵奖励是否压过了策略梯度）、decisive_rate/胜率的上升斜率、approx_kl、EV、梯度范数——再仔细调 hparams（熵系数、LR、
  batch、warmup），只有在调过之后仍不及基线才算架构/规模结论（exp18 vit 输 CNN 85 Elo、exp19/20 ConvFormer 的结论同样是在未调 hparams 的冠军配方下得出的，属"该配方下"的结论）。exp27-C（6.6M CNN）在冠军配方下熵平台 1.2 且回升、
  decisive 只有 A 的一半，正是"配方卡住"而非"架构不行"的典型；exp15 vit-scale 的平台结论需重新审视。
- **（2026-08-23 exp27/28 结论）**：等配方下实例级手牌集合注意力（20M）不优于 34 轴 CNN（拆分探针 65.6 vs 65.9%，Elo 略低）；
  降熵计划抬 T=1、收窄贪心−采样差距，但贪心上限 −26（探索损失）；混合温度无增益。**冠军 = 纪元 3 `cnn_m_r`（A）**：
  从零 1.0M 局 = 旧谱系 2.1M 强度（T=0 1121.8 史上最高），且识赤宝牌——实战部署一律用 A 系。冠军配方（熵 0.03→600k:0.01）保持。
- **（2026-08-23 教训）链式后台脚本的每一步都必须"失败即中止"**：纪元 4 首跑里 `git merge --ff-only` 失败（master 领先），
  无守卫的链继续把校准跑在旧引擎上、还会盖错指纹——20 分钟白跑。规范：合并/测试/改名每步 `|| exit`，
  且发射前打印 `git rev-parse HEAD` + 引擎指纹入日志。另外 `pkill -f` 自杀问题今天又踩了两次：**kill 脚本必须先落盘、
  再用一条不含模式串的命令执行**（heredoc 正文也算在命令行里）。
- **（2026-08-23 exp31 机制结论）副露流是早期局部最优，立直流靠"熵高原"孵化**：切换风格需要整局一致放过鸣牌窗口
  （相关偏移，单步随机采不出）。冠军时间表 0.03×600k 的作用 = 让鸣牌决策保持近掷硬币，使**成整局的门清轨迹**
  留在数据里直到价值网学会它们的优势；H 在 250k 掉到 0.4 的臂（目标熵 1/2）门清轨迹提前消失 → 锁死副露流
  90%+、Elo −55。熵奖励的本质是给替代风格续命，不是逐步探索——熵计划要"高原够长+晚降"，不是"平滑低目标"。
  这是"过早锐化卡死 local minimum"的第一个实锤，卡的层级在防守之前（门清/立直）。

## 2026-08-24 教训：验证段→正式段必须换 run 名，guard 删除必须门控在收尾成功上
`--resume` 续训到正式长度时，**绝不能沿用验证段的 run 名**——旧的 `games_final.pt` 还在同一 GCS 路径，
`watch_run.sh` 只判文件存在不判局数，resume 后几分钟内就误判 DONE，触发收尾链和删机。
已实测差点删掉正在训练的 VM（[[mahjong-current-champion]] 相关线，exp36）。
**修复两处**：① 正式段永远换新 run 名（如 `_full` 后缀），不复用；② `run_guard.sh` 的 VM 删除循环
改为门控在 `close_run.sh` 确认打印 `CLOSE_DONE` 之后，不再无条件执行——即使 close 步骤被杀/崩溃，
guard 也不会继续删 VM。

## 2026-08-24 测量学：镜像自对弈里 agari_rate 是 draw_rate 的恒等式，win_turn 右删失
两条会导致误读的性质，读任何风格画像前必须记住：
1. **`agari_rate ≡ (1 − draw_rate) / 4`**（四座共享同一策略，每局至多一个赢家）。实测六个模型
   全部吻合到 ±0.002（多家和的双响是那点微小超出）。**"和牌率低"和"流局率高"是同一个事实的
   两种说法，不是两条独立证据**——报告时不要当成两个指标并列。
2. **`win_turn` 在牌山耗尽处（~17–18 巡）被右删失**：一手"本可以在第 20 巡和"的牌不会表现为
   高 win_turn，它会变成一次流局。所以**策略变慢不会推高 win_turn，只会推高 draw_rate**；
   win_turn 会在 13–15 附近饱和，看起来"还行"。它同时还是条件统计量（只统计和了的牌），
   带幸存者偏差：只和最快最容易的牌、其余全流局的策略，条件均值反而好看。
**未删失的真话指标 = `tenpai_rate` / `tenpai_turn`**（2026-08-24 新加，正是为此）。
实例：exp30 win_turn 15.3 与 exp31-6 的 14.1 只差 1.2 巡，但 tenpai_rate 39.1% vs 59.6%
差了 20 个点——后者才暴露"根本听不上牌"这个真实病征。

## 2026-08-25 教训：重发实验必须同时停掉旧守护，否则留下误报告警
守护进程（`run_guard.sh` + `watch_run.sh`）和 VM 是**分开管理**的：删掉 VM、换新 run 名重发之后，
旧守护仍在盯着那个再也不会更新的旧 run 名，45 分钟后会发一条 **STALE 心跳告警**。
它本身无害（旧 run 永远不产生 `games_final.pt`，触发不了收尾链；删一个不存在的 VM 是空操作），
但**误报会稀释真告警的可信度**——而心跳告警正是我们抓到 exp41 arm B 被 OOM 杀死的唯一途径。
**规则**：重发/放弃一个 run 时，同一步里 `pkill` 掉它的守护；收尾后用
`pgrep -af run_guard.sh` 核对存活守护与在跑 VM 一一对应。
（注意 pgrep 结果过滤时 run 名含大写字母，`[a-z0-9_]` 类的正则会漏掉。）

## 2026-08-25 推理服务器：不要等待攒批，让 GPU 周转自己决定批大小（白拿 ~10%）
`--infer_wait_ms` 默认从 4.0 改为 **0**。原理：服务器是「取走当前 pending → 前向 → 再取走」，
上一批在 GPU 上算的几毫秒里请求自然堆积，**批大小自平衡在 到达率 × 前向耗时**，不需要人为等待常数。
实测（本地 4080，18 worker）：

| 路径 | wait=4 | wait=0 |
|---|---|---|
| mortal_full（慢模型） | 3599 决策/s | **3974（+10%）** |
| cnn_m_r（现役冠军） | 143.0 games/s | **157.2（+10%）** |
| 低并发 3 worker | 325 决策/s | 320（持平） |

**为什么等待是净亏**：大批次的前向单行效率确实更高（8.6 vs 7.0 行/ms），但为凑批而等的死时间
把这点好处吃光还倒贴。**不需要最小批/最大等待保护**：低并发下本来就没有更多请求可等，
批大小两种设置都是 2.2。
**相关背景**：CUDA graph 消掉 kernel 启动开销后，前向变成纯算力受限、耗时随批大小成正比
（实测翻倍 worker → 批大 2.2 倍、前向慢 2.6 倍、吞吐反降），所以「攒大批」这条常见直觉在这里不成立。

## 2026-08-25 云上 worker 数最优 = 92（不是核数 46），但收益只有 9%
在生产硬件（G4：48 vCPU + RTX PRO 6000 Blackwell 96GB）上实测 `mortal_full_xl_m46` rollout：

| workers | games/s | 决策/s | GPU% | load |
|---|---|---|---|---|
| 46（核数） | 125.8 | 11,176 | 37% | 7.2 |
| **92（2× 核数）** | **136.1** | **12,170** | 37% | 8.4 |
| 138 | 126.0 | 11,287 | 32% | 8.0 |
| 184 | 117.5 | 10,449 | 29% | 13.3 |

**结论：新 run 用 `--workers 92`**（超订阅到核数的 2 倍；worker 大部分时间阻塞在等 GPU，不占核）。
**但更重要的是那两列利用率**：所有档位下 GPU 只有 29–37%、CPU load 只有 7–13/48，
**两边都远未饱和，且加 worker 推不上去**。所以瓶颈不是任一侧的算力，而是**往返延迟结构**
（worker 发出请求即阻塞 → 服务器串行处理 → 唤醒），加 worker 超过 ~2× 核数后
信号量/共享内存争用反而吃掉收益。

**这否定了两个直觉**：① 「worker 83% 阻塞，超订阅应有大收益」——实际只有 9%；
② 「GPU 37% 说明 CPU 是瓶颈」——加 CPU 侧并发也推不动。
真正的下一步应该是**减少往返次数或让 worker 不阻塞**（流水线/双缓冲），而不是继续调并发参数。

## 2026-08-25 事故：/dev/shm 泄漏杀死 exp41 两臂（潜伏数月，被宽观测放大 45 倍才致命）
两臂在**完全相同的 337,920 局**（165 迭代）死于
`unable to allocate shared memory (shm): No space left on device`。

**根因**：`infer_server.py` 开头的 `mp.set_sharing_strategy("file_system")`。该策略把共享张量落成
/dev/shm 文件且**设计上不随引用消失而 unlink**（它的用途正是"进程死了数据还在"）。而
`collect_parallel` **每个迭代新建一个 InferenceServer**，于是每迭代泄漏一整份 planes 缓冲区。

**算术精确吻合**：g4-standard-48 内存 180 GB → /dev/shm 默认 90 GB；46 worker 配置
= 4416 槽 × 934 平面 × 34 × 4B = **561 MB/迭代**；90 GB ÷ 561 MB = **164 迭代 = 336,479 局**，
实际死于 165 迭代 = 337,920 局。

**为什么潜伏这么久**：cnn 的 21 平面只泄漏 12.6 MB/迭代，1M 局（488 迭代）累计 6 GB，
远低于 90 GB。Mortal 的 934 平面把泄漏放大 **45 倍**才第一次撞顶。

**修复**：改用 `file_descriptor` 策略（可用 `TORCH_SHARE_STRATEGY` 覆盖）。实测泄漏归零
（6 迭代 0–1 MB），24 worker fork+conda 压力测试未复现当初改成 file_system 想修的
`SocketClient FileNotFoundError`；`ulimit -n` = 1048576，不会撞 FD 上限。
**显式 `del` 共享张量无效**——试过，仍然 94 MB/迭代，因为策略本身就不 unlink。

**教训**：① 资源泄漏的可见性与负载规模成正比，小配置下的"没问题"不是证据；
② 每迭代重建重量级对象（推理服务器 + worker 池 + 6 个 CUDA graph）除了泄漏，
还有 4.2 s/迭代的固定开销——**复用一个常驻服务器能同时解决两者**，但需要权重热更新路径
（漏更新 = 用旧策略采样却按新策略算 ratio，静默致命），未做。

## 2026-08-28 exp46 基建教训：torch.where 不隔离未选分支的梯度

KL(π‖π_BC) 写成 `where(finite, p*(logp−alogp), 0)` 时前向有限但反向 NaN——masked 槽的
(−inf)−(−inf)=nan 仍在计算图里毒化 backward，任何 lr 都会在第一步把权重打成 nan
（症状：pg=nan 且降 lr/warmup 无效，这是与"步长过大"鉴别的关键指纹）。修复=先
`where` 净化差值再与 `exp(logp)` 相乘（exp(−inf)=0 的梯度是干净的）。熵项的 `safe`
防护是同一原理的既有先例——凡与 masked log-prob 做代数，必须逐因子净化。

## 2026-08-29 exp46 发射夜的两类反复咬人的坑

- **CUDA 分配器尺寸类碎片棘轮**：症状=主进程显存每迭代 +（恰好一个 rollout 张量的大小），
  台阶式增长至 OOM；隔离复现（固定网络+随机批量）反而无罪——因为棘轮由"每迭代长度微变的
  大 cat 张量"触发。**指纹鉴别**：allocated 平稳而 reserved 阶梯涨=分配器问题非 Python 泄漏。
  解法一行：`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`（实测 1GB/迭代 → 10 分钟 delta 0）。
  注意力架构比 CNN 更易触发（激活尺寸类更多样）。
- **pkill/pgrep -f 自匹配（本夜第 4 次）**：模式哪怕加了 [x] 括号，同一命令行里其它参数
  （sed 的源路径、grep 的目标串）含有该字符串照样自杀，退出码 144。铁律：**kill 类命令必须
  独立成单条调用**，且调用里不得出现目标字符串的任何明文形态。


## 心跳监控的报警时延必须匹配故障时标（2026-08-30）
今天两次发射期静默死亡（SSH 段静默失败、日志永不出现）都是用户先于监控发现的——旧心跳只有"60 分钟无变化"一档报警，为训练中途卡死设计，对发射失败（~10 分钟内 GCS 必有日志对象，否则即死）完全失聪。规则：**心跳必须分相**——发射相带 15 分钟死线（无日志对象即刻 ALERT），训练相 30 分钟无变化报 STALL；终止标记（DRIVER DONE/failed/Traceback）即时报。另：触发标记必须取被监控日志实际会出现的行（此前"code at <sha>"指纹只存在于本地发射日志，导致心跳整场哑火）。

## 实验结果总结的存放地（2026-08-30 起）
结果类总结一律进 [experiments/FINDINGS.md](experiments/FINDINGS.md)（结果台账）与各 `experiments/*_prereg/EXPERIMENT.md`；本文件只保留教训 / 方法论 / 运维与硬件约束。

## 半庄刻度没有纪元守卫，exp53 的读数被静默作废（2026-08-30，exp56 发现）
引擎指纹只覆盖 `src/tasks/mahjong/{table,shanten,claims,wrapper,arena}.py`，而半庄的规则有**第二张皮**：
驱动侧的 `src/tasks/mahjong/hanchan.py`（连庄/本场/供托/uma/流局满贯）。exp53 终审（08-29 10:20）之后，
`hanchan.py` 被改了两次规则——e12c5c6「途中流局=连庄，庄家不得轮转」(17:41)、801d617「流局满贯」(17:47)——
指纹守卫全程沉默，于是 LEADERBOARD 里 Mortal +44±20、旗舰-纯冠军 +246、"1.8× 放大系数"这三条**都是旧规则下的数**，
却被当作现行刻度引用了一整天。**规则**：任何新增的"刻度层"必须连同它自己的规则文件一起指纹化；
exp56 已给半庄梯子加 `hanchan_fingerprint`（`HANCHAN_FILES`，写进半庄 anchors.json 并在 rate 时校验），
单局梯子的指纹保持不变以免作废现有锚池。**同类风险仍在**：`action_space.py` 也不在 ENGINE_FILES 里。

## spawn 语境：直接调 `play_pair_vector` 的脚本必须有 `__main__` guard（2026-08-30）
`InferenceServer` 用 spawn 起进程，子进程会重新 import 主模块。把 `play_pair_vector(...)` 写在模块顶层的
一次性探针脚本，子进程会重跑顶层代码 → `RuntimeError: An attempt has been made to start a new process
before the current process has finished its bootstrapping phase` → **父进程静默挂死**（我先误判成 conda run
的锅，换成 env python 直连仍挂）。教训还有一条：诊断挂起时**不要把命令 `| tail -N`**，管道尾部要等 EOF，
超时被杀时什么都看不到——直接重定向到日志文件再读。

## 榜单行不得指向别的会话 scratchpad（2026-08-30）
纪元 6 榜单里 exp46 C/C'a/H2/H3/J 五行的 ckpt 路径指向另一个会话的 `/tmp/claude-*/scratchpad/`——
会话结束即蒸发，榜单当场不可复现。exp56 已把它们拷进 `experiments/_anchors_epoch6/`（durable，gitignored）。
**规则**：进入任何在册榜单/台账的 checkpoint，必须先落到 `experiments/` 下的持久目录再记路径。

## 等价性测试要防"退化策略空转"（2026-08-30，变异测试抓到）
给"向量化生成器 ≡ batch-1 驱动"写等价测试时，第一版用了 `always actions[0]` 的确定性策略：
四家都打第一个合法动作 ⇒ 每局都是全员不听的流局 ⇒ 点数永不移动 ⇒ uma 恒为 `[15000,5000,-5000,-15000]`
**与牌山无关**。把逐局种子改错（`+ ms.n + 1`）测试照样通过——测试完全空转。
改成"按 action 列表内容哈希选择"的纯函数策略后，同一变异立刻被抓。
**规则**：等价/回归测试必须先做一次变异验证；确定性策略要保证**输出确实依赖被测的随机源**，
并在测试里断言"至少有一局点数发生了移动"这类反空转守卫。

## 计分口径的三条度量学（2026-08-30，exp56 实测，全部有 n=4000 的 z 值支撑）

同一批 4000 场半庄，四种口径并算，用 **z =（效应）/SE** 比较统计效率（同局数下 z 越大尺子越好）：

1. **复式对聚合是虚胖，不增信息**。把两个定向的 uma 加总再取符号：z 几乎不变
   （1.84 vs 逐场 1.79；45.18 vs 46.73），但 Elo 从 9.8→14.3、从 237→308。
   **它只是把胜份推离 0.5，把 Elo 数字吹大**。镜像对打的真实价值是消**席位偏置**，
   不是消方差（那份被样本数减半正好抵消）。**规则**：镜像照打（控偏置），但**记录与计分以单场为单位**；
   任何"复式对 Elo"不得与"逐场 Elo"并列同一张表。
2. **幅度口径统计上优于符号口径**（两个体制都成立）：pt 幅度 z=1.81/52.81，截尾 ±40k 后 z=1.87/53.67，
   均高于逐场符号的 1.79/46.73。换算信息量（z²）：近平手对 +9%、大差距对 +32%。
   **规则**：主榜用 pt（雀魂货币 = 顺位点 + (点数−返点)/1000），符号 Elo 作并列视图。
3. **"1&4 拆分判平局"提案被数据否决**。该拆分是点数口径与顺位口径唯一可能分歧的情形
   （1&2、1&3 拆分恒同号），占比 26-34%。但其子集上的点数判决**携带真信号**：
   bc49 vs 纯冠军在该子集胜率 **0.6012±0.0151（z=6.72）**。判平 = 扔掉三成对局的信息，
   整体 z 从 1.79 掉到 1.44。**规则**：想"降噪"前先测被丢弃子集的条件效应，别按直觉削信息。

## 采样税按强度变号，不是一个常数（2026-08-30）
把同一批 13 个模型分别在 T=1 全循环池和 T=0 全循环池标定，评分差：
现代强模型 −59 ~ −109，**老弱模型 +126 ~ +191**。采样噪声**对弱模型是净伤害、对强模型是净保护**。
所以"候选 T=0 对锚 T=1"这种混合条件评分**按强度扭曲整条刻度**，不是可以用一个常数校正的偏移。
**规则**：评分池的标定条件必须写进池文件并由 `rate` 读取（已实现），候选与锚**必须同条件**；
要测部署形态就整池按 T=0 重标，不要混。

## 榜单只信"能重拟合"的数据（2026-08-30）
v1 的对局存档只留了复式对聚合 diff，于是任何换口径的问题都得重打一遍对局——而模块自述里
写着「any fit can be redone later from primary data」。**自述不等于实现**。
v2 起对局账本一行一场、含每席 uma/顺位/局数/击飞，口径成为**拟合期的选择**而非重放。
**规则**：任何"以后可以再分析"的承诺，必须当场用一个真的重拟合脚本验证过才算数。

## 秒级吞吐基准 = 固定启动的摊销假象；worktree 里的 durable 工件不 durable（2026-08-30 exp57）
- rollout 栈每次冷起有 ~3.4s 固定开销（spawn 推理服务器 + CUDA graph + 进程池）。每点只跑
  3-5s 的曲线整条都是这笔开销的摊销曲线（v1 给「每核 7」，差分修正后同点位 23-29）。
  **规则：<30s 的吞吐点必须跑短+长两遍取边际吞吐**（差分精确消掉固定项）。
- rl-vs-bc worktree 在会话交接窗口被清理，gitignored 的评测原始数据（半庄账本/mortal 逐场
  分片）随之蒸发——commit 都在（对象库共享），但「durable 目录」只在 worktree 里就不 durable。
  幸运：T=0 数据是种子的确定函数，可逐字节再生。**规则：评测原始数据落主检出或 GCS，
  不落 worktree**；worktree 收摊前先把 gitignored 工件搬走。
- RunPod 复踩两坑：Ubuntu 24.04 pip 要 `--break-system-packages`（文档坑 3 明明写了）；
  community pod `nproc` 是宿主全部线程（112），保证核数看 `/sys/fs/cgroup/cpu.max`。

## RunPod：kill 1 不停表；完赛不叫人 = 静默烧钱（2026-08-31，exp55-D tranche-1 学费 ~$1.3）
- **`kill 1` 在 community pod 上只是容器重启**（PID 归零、进程全灭、/workspace 保留），
  **计费继续**——docs/runpod_cost_and_ops.md §2 的「kill 1 = 优雅退出并停止计费」不成立
  （至少对带重启策略的 community pod）。pod 内自停保险因此整个失效。**真正停表只有
  API stop/terminate**：自停保险必须由工作站侧监控执行（收到 DONE/STALL 后调 delete-pod），
  pod 内看门狗只配当最后防线的日志证人。
- **值守链必须闭环到「能叫醒操作者」的通道**：nohup 孤儿进程检测到 DONE 只会写日志退出，
  没人被叫醒，完赛后 pod 空转 ~5h。规则：长跑监视必须挂在会重新调起操作者的机制上
  （托管后台任务/cron），nohup 循环只能作为它的内层执行体，不能是唯一一层。

## 价值方法（DQN）在本引擎上的五条硬教训（2026-09-02，exp59 七臂 + 正式 run）
1. **"TD 收敛"不等于"学到东西"**：行为策略挂在 Q 上时，Q 一歪数据就歪，TD 在垃圾数据上照样收敛到 0.01
   （v1 贪心 0.142）。任何 Q 实验必须配**贪心对局终评 + A/A 对照**，TD 曲线只看发散不看好坏。
2. **监督先验的动作排序是最值钱也最脆弱的资产**：把 log-概率头当 Q 头回归回报，压缩尺度（±5→±0.1）时
   σ≈0.8 的样本噪声会抹掉排序；冻结 trunk 不救（排序在头里）；校准后去锚仍漂（−6.7σ/60k 局）。
   **DQfD 大间隔锚必须常驻**（它同时压住未训动作的 max 过估计），可调间隔 m，不可去掉。
3. **稀疏终局奖励下 n-step 是必需**（1-step 一次同步只传一跳）；MC→TD **切换瞬间必须同步目标网**
   （否则自举用的是热启动 logits，目标 +1.0 持续到第一次同步）；重启会一次性摄入积压，MC 期要按**更新数**计。
4. **覆盖是改进的必要条件、样本效率是充分条件**：单点偏离、在线采集、四席数据各自都没动针，
   与 (σ/Δ)² 的样本账一致；逐步 ε 会毁掉整局连贯性（0.9¹¹⁰≈0），探索要以局/单点为单位。
5. **评测口径坑**：单局模式 `play_pair_vector` 返回的 `games[].a_pts` 是 A 两席点数**总和**（恒正），
   半庄模式才是 uma 差；用返回的 `sc` 复式对胜份。**新指标先跑 A/A** 再次救场（share=1.0 的假大胜）。
   1000 对 ±0.016 判不了 >0.5（0.5115 复评 0.4901），要 n≥4000。

## TB 面板用 symlink 目录 + `--logdir`，发射即 `ln -s`，不再重启（2026-09-02）
固定 `--logdir_spec` 字串的面板三次漏挂新 run（exp59 v1.6/exp60），还曾因从进程命令行刮 spec 把
40 个历史 run 刮丢。改法：`experiments/_tb_qlearning/<run名> -> <run>/tensorboard` 的符号链接目录，
TB `--logdir` 指向它，reload 自动发现新子目录。**规则**：发射脚本/命令里紧跟一条 `ln -sfn`，
TB 本体永不重启；spec 类文件只作备份（`_cloud_mirror/TB_*_SPEC.txt`）。

## RunPod 安全分层：核心权重只上 Secure Cloud（2026-09-01，用户裁定）
Community pod 的容器隔离防的是其他租户，防不了宿主机主人（对物理机有 root，可读容器文件/
内存/显存；消费卡无 TEE）。「宿主不看数据」只是服务条款 + 审核，非密码学保证；官方也把
Community 定位为低安全档、敏感负载建议 Secure。**规则**：①凡带**冠军谱系权重**
（bc49/exp46I/v3rh 热启动等）的训练/评测 → **Secure Cloud**（3090 secure $0.50/h、32 核，
仍是 g4 flex 的 1/4.5）；②Community 只跑不带核心资产的活：infra 基准、纯血谱系从零训练、
一次性探针；③凭证永不上 pod（既有纪律），锚点从 GCS 拉用只读、限桶的短期签名 URL；
④Mortal 权重永不出工作站；⑤terminate 只是逻辑删除，不假设宿主磁盘被安全擦除。
已暴露面（存档）：2026-08-30/31 三个 community pod 上过 bc49/exp46I/bc49_v3rh_init/w_resid。
2.2σ 批间分歧结案：确定性回放逐字节一致证明 T=0 下二项 SE 严格成立，分歧=牌山运气；
「第二个锚同向偏」不是独立复现——两锚共用 seed0 同段牌山，且相似策略锚（bc49↔exp46I）
逐对结果相关 r≈+0.2~0.3。规则：多锚评分每锚用不重叠种子段；怀疑 SE 先做确定性回放闭环。

## exp60 第 2 轮（2026-09-02）：分布式训练与晋级机制的四条教训
1. **代际晋级判据必须锚在固定参照上**。"候选 vs 上一代 ≥0.5"是非传递的：在 n=2000（±0.011）噪声下每次
   都是掷硬币，10 代里过半是噪声晋级，绝对刻度（vs bc49）从 0.5075 一路滑到 0.4859 而"连续两次 <0.48 冻结"
   从未触发。规则：晋级 = 绝对刻度 ≥ 上一代绝对读数 − 1σ（且相对 ≥0.5）；冻结阈值也要相对上一代而非固定常数。
2. **演员吞吐与池子多样性反相关**（GPU 推理服务器按模型分批）：池子 2→6 模型，L40S 演员 62→34 局/s。
   联赛式凑桌时每桌对手模型数要封顶（≤2），否则"历史 ckpt 越多越慢"会随训练自动恶化。
3. **演员/学习者配比先算再开**：学习者 bf16 消耗 22–30k 样本/s，一台 13 核 GPU 演员只出 4–7k 步/s，
   有效回放比 8——学习者的钱一半在等饭。公式 N_actor ≈ 学习者消耗 /（演员产出 × 目标回放比 2）；
   演员机型按"保证核数/价格"选，不按 GPU。
4. **云 run 收摊顺序**：STOP 演员 → kill 学习者 → 最后一拉（store/pool/run/stdout）→ GCS 同步 → **API terminate**
   （pod 内 kill 1 不停表）→ 本地终评。终评在工作站跑（0 元），pod 只做训练与晋级评测。本轮 $4.3 ≤ 预算 $5。

## A/B 的控制臂必须同批重训；训练级噪声地板 ±0.5–0.9% 胜份（2026-09-03，exp62）
bc49 配方原样重跑（同 seed、同数据）对原版 bc49 的 T=0 配对头对头 = 0.5059±0.0035，增广臂 0.5090，两臂互比 0.5025。
即**训练级随机性（数据加载顺序、硬件/bf16、物化 vs 流式）在胜份上就是 ±0.5–0.9%**，与我们通常在找的效应同阶；
配对牌山只消评测噪声，消不掉这一层。规则：①拿历史 ckpt 当控制臂的 A/B 无效，控制臂要同批重训；②效应预期 <1% 时至少 2–3 个种子
或把判据定在 ≥ +2%；③exp46/59/60 里 ±0.5% 的"信号"按此地板视为噪声。
④（exp64 补充，2026-09-04）seed 67M 牌山段对 4 个"重跑/续训"模型系统性偏高 +0.5–1.8%，换到 68M 段全部回到 0.500–0.505：
"噪声地板"有一半其实是牌山段与策略相似度的相关性。**头对头终评一律跑两个不重叠牌山段（67M + 68M）合并报数，单段不下结论。**

## 训练器默认值会漂移：从零 RL 配方必须显式钉死（2026-09-06，exp68 三轮）
exp46 之后 `train_dnn_ppo.py` 的默认值改成了 ppo_epochs 4 / 无 adv_clamp / target_kl 0.02（对"人类先验 + RL"合适），
而纯血冠军 exp27A 用的是 **1 / 5.0 / 0.03 / batch 4096**。用当前默认重跑"冠军配方"，100 万局停在"见牌就碰"（对 exp27A 0.31–0.37），
旗标对齐后复现到 0.49。规则：①引用历史配方时以该 run 的 `config.json`（GCS）为准逐项对照，不信 README 摘要；
②从零 RL 发射脚本显式写全 `--ppo_epochs 1 --adv_clamp 5.0 --target_kl 0.03 --batch 4096 --games_per_iter 2048`；
③A/B 之前先跑一次复现检查臂（P vs 历史冠军 ≥0.45）再解读"是否越过冠军"。

## Community 宿主的 CUDA 驱动可能低于镜像（2026-09-05，exp68 首发）
create-pod 响应里的 `cudaVersion` 是**宿主驱动**版本；Community 拿到 12.4 宿主时 cu128 镜像的 torch 看不到 GPU，
训练器不会报错——`gpu_infer` 静默退到 CPU（日志只有一行 `_cuda_getDeviceCount` 警告），两臂空转烧钱。
规则：①建 pod 后先看响应的 `cudaVersion`，按它选镜像（12.4 → `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04`；
≥12.8 → cu128 镜像）；②发射脚本在启动训练前必须 `python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"`；
③心跳把"首迭代 GPU 显存 < 1GB"当异常。Secure 机型迄今都是 12.8+，Community 不保证。

## 远程 kill 自匹配的两次重犯（2026-09-04/05，exp64/exp67）
`ssh pod 'P=$(pgrep -f "seat_min_rate"); kill $P'` 与 `ssh pod 'pkill -9 -f "scripts/train_dnn_ppo"'` 都把**远端 sh -c 自己的命令行**
（含目标字串）匹配进去，先杀了自己 → ssh 255 退出，后续步骤全没执行、还以为执行了。规则细化：①远程也一样：
pgrep/pkill 的模式用方括号技巧 `"train_dnn_pp[o]"`（模式本身不再匹配含该字面量的命令行），或者先 `pgrep` 列出 pid、
下一条独立命令 `kill <pid...>`；②任何"kill 后接着做事"的链，kill 必须单独一条 ssh；③两台 PPO 臂共用一张 44GB 卡时
batch 4096 各占 21GB，推理服务器重启即 OOM——先算显存再并行。

## 大缓存训练：容器 cgroup 内存上限 + memmap 预读 = 5× 慢（2026-09-05，exp65）
145GB 物化缓存在 188GB 容器（`/sys/fs/cgroup/memory.max`）里放不进页缓存，np.memmap 随机行访问触发内核预读（每 2KB 行读 ~128KB），
磁盘 1GB/s、GPU 0%、5.6k 样本/s；同时 7,400 万行的 Python 元组索引让每个 DataLoader worker 多 6GB 私有 RSS。
修复后 30k 样本/s：①索引用 numpy 数组；②`mm.madvise(MADV_RANDOM)`；③删掉已完成臂的缓存释放页缓存；④worker 数按核数给满。
规则：缓存 > 容器内存 × 0.7 时先看 `vmstat` 的 bi 列，磁盘读 ≫ 样本字节数就是预读放大；发射前算一遍"缓存 + worker RSS 是否 < memory.max"。
心跳的 STALL 判据只看 done=0 的臂（已完成臂日志静默是正常的）。

## pod 归档不含 gitignore 的锚点权重；心跳的"完成"标记要能区分假完成（2026-09-04，exp64 假发射）
`git archive HEAD` 打的 repo.tar 不含 `experiments/`（整体 gitignore），pod 上 `--init experiments/_anchors_epoch6/bc49.pt`
3 秒内 FileNotFoundError，四臂全退出，驱动脚本照样打出 TRAIN_DONE，心跳把它当"✅ DONE"退出——白烧 3 分钟不算什么，
但若没人看日志会以为跑完了。规则：①发射清单里显式列出锚点/初始化权重并 scp；②驱动脚本的完成标记必须以"各臂都打出 ✅"为条件，
退出码非零时写 TRAIN_FAILED；③心跳把"启动后 5 分钟内完成"视为异常而非成功。

## AST 合法不等于结构正确（2026-09-03，exp61 事故）
用 Edit 往类体中间插入一个模块级函数，后面的方法全部缩进在该函数体内变成嵌套函数：AST 校验过、单元测试（编辑前跑的）过、
类却没有 `forward`。症状是推理服务器**静默挂 10 分钟**（worker 等一个永不返回的响应），不是报错。规则：
①对同一文件的每次 Edit 之后都重跑该文件的测试，不复用编辑前的绿灯；②往类里加方法时锚定到类的最后一个方法之后，
往模块加函数时锚定到文件末尾；③生成后加一句结构断言（`assert "forward" in Cls.__dict__`）比 ast.parse 更能抓这类错误；
④任何依赖多进程服务器的冒烟都要带超时并把 stdout 落文件，挂死时才有现场。

## 2026-09-06 RunPod 余额耗尽 = pod 静默消失
- 现象：训练中 ssh 突然拒连，`get-pod` 404 "pod not found"，账单查询看不到当前小时；随后 `create-pod` 才报 402 余额不足。
  RunPod 余额归零时直接**删除**（非 stop）运行中的 pod，工件全丢，控制台/API 不给事件。
- 规则：**每次发射前先确认余额 ≥ 预算上限 ×1.5**（`get-billing` 只给消耗，余额要看控制台或让用户确认）；运行时段长于 2h 的实验，心跳里加一条
  "pod 404 → 立即报 402 可能性"的诊断而不是当作 STALL 等 30 分钟；ckpt 拉取间隔（15 分钟）决定了余额事故的最大损失，长跑不要放宽。
- 充值是用户的财务操作，Claude 不能代做，只能报数字等确认。

## 2026-09-06 回放数据选择与小概率事件重采样的偏差边界（方法论）
- 详见 `experiments/designs/design_offpolicy_data_and_counterfactual.md`。要点：①提高**罕见状态**采样率基本无偏（只改回归权重），
  提高**罕见结果**采样率有偏（Q 是转移分布下的期望）；麻将罕见事件几乎全是后者 ⇒ **TD 误差优先回放禁用**，优先只按状态特征 + IS 修正。
  ②按"牌局水平"（生成者实测评分，非迭代序号）清洗回放安全；按结果筛（只留高分局）有偏。③按学习者**可见**起手做课程（如字牌多→国士）无偏，
  但四席镜像下只能保留被筛那一席的 episode，其余席位被隐藏条件筛过。④想放大小概率大损失的权重 → 改目标（风险敏感/半庄 uma），不偏数据。
- Q learning 不自带反事实评估（只有一步 max）；我们的独有资源是模拟器 + 训练时先知信息 → 决策级反事实 rollout（配对差）是下一实现项。
- 修正：单局点差目标下即使对手是 bc49，最优防守量也低于人类（exp46 C 系列 + exp63 证据）；换强对手不会让防守涌现，要改目标。

## 2026-09-06 Boltzmann(Q) 探索温度必须相对 Q 差尺度设定（exp71 r1 教训，$1.5）
- 现象：从零 DQN 固定温度表 1.0→0.03，日志 td/q/y 全部"正常"，但 30 万局后对同预算 P3 只有 0.06。诊断：同状态 Q 顶二差中位数 4e-4，
  T=0.03 下行为熵 = 均匀熵 ⇒ 行为数据全是随机打牌，Q 学的是乱打的价值。日志里看不出来，因为镜像自对弈的 ep_return/lg 均值恒为 0。
- 规则：①温度按**目标行为熵**自适应（`--target_entropy_frac`，每迭代在回放样本上二分求 T），不用绝对温度表；②reward_scale 让 Q 尺度 ~1，
  bf16 更新前向在 Q≈0.03 尺度上的分辩率与顶二差同阶，从零 DQN 不开 bf16；③**发射后 15 分钟内必做在轨检查**：里程碑 ckpt 对同局数基线 ckpt
  T=0 配对 n=600（`eval71_quick.py` 模式），并用 `q71_gaps.py` 核对行为熵 vs 均匀熵。价值方法线的"日志健康 ≠ 学习健康"。

## 2026-09-08 Rust 引擎 riichi_rs（PyO3）——用法与规矩
- 构建：`cd rust/riichi_rs && CONDA_PREFIX=<env> maturin develop --release`（cargo 在 ~/.cargo/bin，非 PATH）；改 Rust 后必须重装再跑 pytest。
- **契约 = 与 Python 引擎位级一致**：任何规则/编码改动必须同时改两边并通过 `tests/test_rust_*_parity.py` 全套（随机数/发牌/向听/计分/整局/编码/端到端）。
  差分测试是唯一裁判，不靠阅读；发现不一致先判定哪边是 bug（本轮两处都是 Rust 端：chi 副露红五计数、役列表未按 yaku_id 排序），Python 引擎的 quirk（里宝并入 Dora、
  副露首张牌位置的红五平面）按现状复现，不"修正"。
- 训练：`train_dnn_ppo.py --engine rust --games_per_worker 1024 --workers 1`（K=并发桌数；GPU 前向是瓶颈，K 越大批越大；本机 1,500 局/s vs Python 178）。
  仅支持镜像单局 + native 动作空间 + v1r 编码；联赛/半庄/oracle/反事实分支仍走 Python 引擎。
- 性能剖析先看每回合分解（observe/h2d/forward/d2h/step/drain），别猜；rayon 并行让 Rust 步进从 16 ms 降到 2.5 ms/回合。

## 2026-09-08 训练器每迭代 7 秒的隐藏开销：逐步 Python 循环里的 GPU 标量索引
- 现象：exp76 Rust 引擎 rollout 2.3 s + 更新 0.4 s，但每迭代墙钟 10 s；P3（Python 引擎）同样有 ~8 s 差额被 rollout 掩盖。
- 根因：`train_dnn_ppo.py` 的 GAE 是 per-step Python 循环，每步对 CUDA 张量做 `v[t]`/`r[t]`/`adv_raw[i]=` 标量索引 → 18 万步 ≈ 55 万次微内核+同步。
- 修法：按 episode 填充成 [E,T] 矩阵，沿 T 做 30 次向量化反向递推（与参考循环差 0.0），每迭代开销 7 s → 0.4 s。
- 规矩：**任何按步的 Python 循环都不得触碰 GPU 张量**；新旧实现必须做一次数值等价断言再替换。剖析时看 `main` 的 tottime（自身时间）而不只是子函数 cumtime。


## 2026-09-09 Rust 引擎观测传输：planes 以 uint8 走（v3r 提速 45%）、流水线是负优化
- **现象**：v3r（56 平面）在 pod 上比 v1r 慢 28%（rollout 1.4→2.1 s/迭代，update 不变）。分相剖析：多出的全是 observe/h2d/drain 三个**搬字节**阶段（每行 7.6 KB f32），引擎与前向没变慢。
- **修法**：所有编码平面值都在 k/20 网格上（0/1 + v3r 河序平面 (j+1)/20），VecEnv 以 `u8 = round(v*20)` 传输（`riichi_rs.PLANE_Q`），训练器/rollout 在设备上 `.float() / 20` 还原——**除法位级一致**于编码器的 f64→f32 值（`*= 1/20` 不一致，k=9/13/18 会差 1 ulp，测试 `test_plane_quantisation_exact` 守着）。回放库 `replay_store` 早就用同一 ×20 网格。
  本机纯 rollout：v1r 1419→1696 局/s（+20%），v3r 1220→1772（+45%）；端到端训练器 v3r 仅比 v1r 慢 11%。
- **负结果**：把 K 拆成两个 VecEnv 轮转、让一个的 GPU 前向与另一个的 CPU step 重叠——实测慢 20–30%：单次前向批次减半、每轮固定开销翻倍，而前向只占一轮 30%，藏不出多少；逐调用 `pin_memory()` 更慢（cudaHostAlloc 开销）。另 `net.act` 里 `bool(mask.any().all())` 是一次主机同步，rollout 已改为主机侧 numpy 检查 + `check=False`。
- **训练器分相**（本机 v3r，2048 局/迭代）：rollout 1.2 / pack 0.35（其中价值前向 0.2 是真算量，cat+h2d 0.15）/ update 0.6 / 其余 0.05。`train_log.json` 新增 `pack_s`、`iter_s`，pod 上直接读分相。
- **规则**：Rust 侧新增/修改编码后，先跑 `tests/test_rust_encoder_parity.py`（含网格断言）再跑 rollout parity；跨引擎比较吞吐要用同一迭代号（早期局短、吞吐虚高）。

## 2026-09-10 在轨评测（固定 600 牌山）不能做判决：exp79 九点"全部领先"被 20k 对终评推翻
- **现象**：exp79（v3r）在轨 1–28M 九个里程碑 vs bc49 全部领先 X32 同期，均值 +2.9 pp、"累计 z≈3.6"；20k 对双段终评只有 **+1.0 pp**，vs X32 头对头 0.503，梯子相同。
- **原因**：在轨脚本每个里程碑都用同一组 600 牌山（固定 seed）。模型对这组牌山的"运气/偏好"（模型×牌山交互）在里程碑之间**完全相关**，九个点≈一个样本；偏差幅度 ±2 pp 级，恰是我们在找的效应量。
- **规则**：在轨读数只做早停 / 崩溃 / 方向探测；任何"领先/落后 X pp"的判决只认 20k 对双段（67M+68M 种子）终评。写在轨结论时必须注明"同一牌山组，不独立"。
  若要在轨也有判决力：每个里程碑换一组新 seed（`seed0 = base + games`），代价是里程碑间不可比但对基线仍可比（基线也按同规则重评）。

## 2026-09-10 RunPod MCP 插件 schema 会在会话中途漂移
- 同一会话内 `delete-pod` 参数名从 `id` 变 `podId` 再变回 `id`；`create-pod` 对一小时前成功的 v2 `body` 请求开始返回 `400 Provide imageName`（v1 字段名），`create-template` 运行时校验要 `name`/`imageName` 扁平字段但公布 schema 仍是 v2。
- **规则**：发射脚本要能在 pod 创建失败时干等重试而不是重写实验；判决/归档流程不依赖 create-pod；创建失败时先 `list-pods` 确认没有幽灵 pod 计费，再用 `ToolSearch select:` 重载 schema 重试；连续失败就等（记录时间戳），不要花时间凿 API key 走 REST（凭据不在会话内处理）。

## 2026-09-11 半庄奖励审计：credit=none 双重计点 + 引擎 final_rewards 缺本场
- `play_hanchan_gen` 终局给 `uma_points`（=终点−25000+UMA），而每局末步已给引擎点差 ⇒ 点差算两遍，顺位项权重被稀释一半（exp70 H0 臂即此目标）。引擎 `final_rewards` 也不含驾驭层的本场支付与流局满贯修正。
- **规则**：多局奖励的不变量是"每席全部奖励之和 = 终点−25000+UMA（+余棒）"，任何信用方案（none / rank / W）都要有脚本化对局的望远镜测试守着（`tests/test_hanchan.py`）；发射前先跑这个不变量，别只看单局引擎测试。

## 2026-09-11 Rust 半庄：VecEnv 跨局续打 + MatchState 移植，与 Python 驾驭层逐局一致
- `Table::new_hanchan(seed, dealer, rw, points, kyotaku, honba)` 复刻 `HanchanTable`（默认上下文发牌后旋转席位状态）；`DealEnd` 结构化终局事实替代正则；`MatchState`（renchan/本场/供托/飞/顺位/uma）1:1 移植；VecEnv 的 Game 在局末结算并换桌续打，每局末步给驾驭层点差、终局给 UMA+余棒。
- 一致性：`tests/test_rust_hanchan_parity.py`——上下文发牌 60 组（含 >2^32 的种子）位级一致；P3 贪心 8 场完整半庄的动作/平面/奖励/回报/顺位/uma 与 `collect_parallel --hanchan_pure` 逐步一致，并验证望远镜不变量。
- 吞吐（本机 4080，W v3r，K=512）：**129 场/s ≈ 1,349 局/s**，Python 引擎 pod 上 17.4 场/s ⇒ 7×。训练器 `--engine rust --hanchan_pure` 每迭代 256 场 3.6 s。
- 限制：只支持纯血镜像半庄 + `hanchan_credit none`；塑形跨局无定义（构造即报错）；联赛池 + 半庄未做。

## 2026-09-11 社区 pod 出向带宽差时的 Rust 构建备用路径
- 现象：宿主 140.82.47.249 下载 rustup-init 停摆、pip 首轮漏装包（`No module named mahjong`），bootstrap 卡在 curl 重试。
- 备用：`apt-get install cargo rustc`（Ubuntu 24.04 = 1.75，4 min）→ 删 `Cargo.lock`（v4 需 cargo ≥1.78）重生成 → `cargo update -p rayon --precise 1.10.0 && -p rayon-core --precise 1.12.1`（1.13 需 rustc 1.80）→ 代码不得用 1.77+ 才稳定的 API（`round_ties_even` 已换成 MSRV 实现）。maturin 用 pip 装即可。
- 规则：bootstrap 脚本末尾必须 `python -c "import mahjong, riichi_rs"` 硬校验并打印 BOOTSTRAP_DONE/FAILED，不要用 `| tail -1` 吞掉 pip 错误；等待循环要区分"未完成"与"完成"，别只 `grep -q`。

## 不要 scp 覆盖正在运行的 bash 脚本（2026-09-12，exp87 BR2）
bash 是边读边执行脚本文件的。BR2 训练还在 `wait $P1` 时，我为加 BR3 臂把修改后的 `exp87_pod_train.sh` scp 到同一路径，
训练正常结束后 bash 从新文件的**旧字节偏移**继续读，执行了半行垃圾（`exp_dir: command not found`，exit 127），
其中的 `> /workspace/train_BR2.log` 重定向还把训练日志清空了，心跳据此报 TRAIN_FAILED（训练本身 exit 0、ckpt 完好，指标靠 train_log.json/TB 复原）。
规则：①运行中的脚本只能改副本（新文件名，如 `*_v2.sh`）或等其退出；②发射脚本第一行 `exec bash -c "$(cat "$0")"` 之类的自读全量也可以，但更简单的是**每个臂一个脚本文件**；③心跳的 TRAIN_FAILED 要连同 `games_final.pt` 是否存在一起看再判。

## "最佳响应学不出来"是比"胜份平"更强的判决（2026-09-12，exp87）
对冻结对手训最佳响应（frac 1.0、1 学习者席、贪心对手）时，`league_stats.jsonl` 的学习者胜份按 200 迭代分块（每块 ≈1.2M 席局，SE≈0.0005）若**全程无趋势**，就不必等 8M 局终点——这说明对手在本优化器可达范围内不可剥削，人口机制（PSRO/防守者池/同族池）无梯度，应转向优化器/正则杠杆而不是加数据或加成员。
另：学习者席 1 时每局只产 1/4 数据但吞吐反升（930 vs 640 局/s），因为更新相变轻；镜像 4 席时同 pod 只有 290–370 局/s。估成本先看学习者席数。

## Secure pod 的 nproc 是宿主核数，训练吞吐看 cgroup 配额与宿主 CPU（2026-09-12，exp88）
`nproc`/`os.cpu_count()` 报 48–64，`/sys/fs/cgroup/cpu/cpu.cfs_quota_us` 才是真配额（RTX 2000 Ada 档 5.1 CPU）。训练器已改为 `effective_cpus()`（affinity ∩ cgroup 配额）定 torch 线程并设 `RAYON_NUM_THREADS`；
但实测只 +3–6%：rayon（Rust std `available_parallelism`）本来就读 cgroup 配额，过度订阅主要是 torch 的 16 线程。本机 `taskset` 模拟（强制 RAYON=48）得到的 +58% 不代表 pod 现状——模拟要先确认 pod 上的线程数构成。
同规格 Secure pod 的 CPU 速度可差 2×（exp88 Q1 rollout 1.3 s vs Q2 2.9 s/迭代）：镜像自对弈（4 学习者席）在 6 vCPU 上只有 380–590 局/s，而 3090/32 vCPU 社区机 925。**开机后先跑 30 s rollout 基准**（scratchpad `bench_threads.py`，随机合法动作、无 GPU），慢宿主直接换。
补（同日）：三台同规格 Secure RTX 2000 Ada 的 rollout 基准 6223（带载）/ 3679（空载）/ 2108（带载）局/s——宿主差 2–3×，且抽到快宿主靠运气；
开机后先跑基准，低于 ≈5000（空载）就换机再装依赖，比事后迁移便宜。
补（2026-09-12 晚，第三次）：`P=$(pgrep -f "bin/tensorboar[d] --logdir_spec"); kill $P; ... nohup tensorboard --logdir_spec ...` 放在**同一条** bash -c 里，
方括号技巧只保护模式本身，而同一命令行里后面那段真实的重启命令文本照样匹配 ⇒ 又杀了自己（exit 144）。规则：pgrep 列 PID 与含目标字串的重启命令必须是**两次独立调用**，kill 只用字面 PID。

## RunPod 坏宿主名单补充（2026-09-13）
- 社区 4090 宿主后缀 **64411a5a**：无公网 TCP 口（只给代理 SSH，账号未注册密钥 ⇒ 不可用），两次抽中，建后立刻终止。
- Secure RTX 2000 Ada EUR-IS-1 宿主后缀 **64411d59**：`error creating container: container create: exit status 1` 无限重试，runtime 永远 null；两次抽中。
判别：create-pod 响应的 `ssh.proxy.username` 后缀就是宿主标识，落到名单里的直接 delete 再建；Secure 可用 `dataCenterIds` 换机房（EU-RO-1 之前正常）。

## 在轨偏差第三次（2026-09-14，exp91）
半庄在轨 n=200 同 seed 组四点单调上行 0.350→0.415，终评 n=1,200 新 seed 0.364——与 exp79（"九点全部领先"被终评推翻）、exp85 同类。规则不变：在轨只用于早停，任何"趋势"都不进判决；预注册延长规则也只认终评。
补（2026-09-20）：社区 RTX 3090 又两台坏宿主——后缀 **64411661**（99.69.17.69，CUDA unknown error，GPU 守卫拦下）、**64411ad4**（无公网 TCP 口）。两次试机合计 ≈$0.03。Secure EU-RO-1 的 RTX 2000 Ada 仍是可靠兜底。
另：**PR 合并后推送**（2026-09-19）——`gh pr view` 与 `git push` 写在同一条命令里，读到 MERGED 时已经推出去了（1 个提交挂在已合并分支）。规则细化：查 PR 状态必须是**独立一步**，读到 OPEN 才允许下一步 push；读到 MERGED 就停，只做本地提交并告知用户。
补（2026-09-20）：社区 3090 宿主后缀 **64411936**（32 vCPU，cuda 12.9）14 分钟拉不完镜像（`still fetching image` 循环）——慢网宿主，后续 rustup/pip 也会拖；超过 8 分钟未出 runtime 就终止。

### 2026-09-21 反事实分支探针的标准误必须按局聚类
- 接管/弃和类探针在同一局里取多个暴露决策，各分支共享同一副牌山和同一条主线结局 ⇒ 逐决策 SE 把强相关样本当独立，**低估约 2×**（exp94：+258 ± 44 实为 ± 94）。
- 规则：凡"每局多个决策"的配对探针，一律报按局聚类的 SE（比率估计：Σ_局(和−均值×个数)² 开方 / 总决策数）或只用每局首个决策；逐决策 SE 不得用于判据。
- 连带：2,000 局的接管探针分辨率只有 ≈±95 分/决策，判 ±100 量级的效应要 ≥2 万局；选变体与确认检验必须用不重叠的种子段。

- 2026-09-22 坏宿主追加：社区 3090 Ti 宿主 **64411a92**（28 vCPU）上传 ≈30 KB/s（24 MB ckpt 8 min 传不完），终止（≈$0.07）。发射脚本应在 scp 大文件前先测 1 MB 传输速率（<1 MB/s 即弃机）。另：清理进程时 pkill -f 又一次自匹配杀了自己的 shell（exit 144）——先 pgrep 列 PID，再单独 kill。
- 2026-12-26 坏宿主追加：社区 RTX 4090（`$0.34/h`）抽中 4 台坏宿主 **64411ede**、**64410e54**、**64411a09**、**64411a59**（IP `211.72.37.229`, `cuda 13.2`）——尽管 `nvidia-smi` 可见 GPU 且 `/dev/nvidia*` 存在，`cuInit(0)` 全部返回 `999`（`CUDA unknown error`）；均已立即终止并确认 `404`（合计 `≈$0.05`）。社区 RTX 5080 宿主 **6441267c**、**64412680**、**6441260d**（均 `100.65.38.x` 内网 HTTP）无公网 `22/tcp` 映射（约 1 min 后终止并确认 `404`）。社区 RTX 5090 宿主 **64411a06**（IP `99.69.17.69`，与历史坏宿主 `64411661` 同 IP，`cudaVersion: 13.0`）`cuInit(0) == 999`（已终止并确认 `404`；订 `5090` 须设 `minCudaVersion: "13.2"` 跳过）。**新硬规则**：开机后、上传 `repo.tgz` 之前，必须先跑 2 秒 `cuInit(0) == 0` 守卫（远端命令内带 `set -e`：`ctypes.CDLL('libcuda.so.1').cuInit(0)`），任一失败立刻删机并核验 `404`。
- **2026-12-26 禁选 L40S（用户规则）**：`NVIDIA L40S`（`$0.79/h` Community / `$1.09/h` Secure）又贵又慢（350W TDP 封顶，实测 `WM+WXL` 仅 `254 g/s`），**以后除非明确必须大显存（`>24/32 GB`），否则一律不考虑 `L40S`**；优先 Community `4090 / 5080 / 5090`，无货时允许回退 Secure `4090`。

### 2026-09-22 探索噪声与 PPO 更新口径
- 用与采样策略不同的策略（干净网）记录 logprob、比值从 1 起步、不做重要性加权：PPO 的 clip 只约束比值不约束 logit 尺度，噪声采到的 π≈1e-5 动作偶得正优势就被无限抬高，12M 局后 logit 跨度 8→188、策略崩坏（exp97）。任何离策略采样（参数噪声、混合温度、单点偏离）都要记录**实际行为策略**的 logprob，或显式加 KL(π_old‖π_new) 惩罚；在轨必看 approx_kl 与 logit 跨度。
- σ 自适应（Plappert）在策略变敏感时会把 σ 缩到名存实亡：把 σ 的下限和 logit 尺度一起进健康判据。

### 2026-09-26 大网在弱卡上是 GPU-bound；跨 pod 迁移 runbook
- cnn_l_v3r（4M）在 RTX 2000 Ada 上 PPO update 4.8 s + rollout 3.5 s / 2,048 局，GPU 100%（188 局/s）；`--amp_update` 把 update 减半（254）；换 RTX 4000 Ada（$0.28）到 408 局/s——$/局减半。
  发射前先在目标卡上跑 4 min bench 再定预算；GPU util 看 nvidia-smi，别只看 nproc。
- 迁移 runbook：①确认 latest.pt 刚落盘（ckpt_every 迭代）；②`pgrep` 列 PID → 单独 `kill`；③rsync 到本机镜像 → scp 到新机（md5 核对）；④`--resume` 起新进程，train_log 行保留；
  ⑤心跳/拉取循环换主机重挂；⑥把旧 `exp*.log` 里操作员 kill 留下的 `TRAIN_FAILED` 改成 STOPPED_BY_OPERATOR，否则心跳误报（09-26 踩过一次）。
- 2026-09-27 心跳脚本 bug："发射相 40 min 死线"写成了对任何 ssh 失败都生效，一次瞬时 ssh 失败在 40 min 后就误报 LAUNCH DEADLINE 退出（exp101 p2，训练无恙）。修正：死线只在首个迭代出现前生效；之后连续 4 次失败才报 UNREACHABLE。

- **（2026-10-02 运维事故，≈$34 空转）完成信号必须直接接关机，不能只接报警**：exp101 p2 于 10-01 01:06 PDT 跑完、exp102 A 于 09-29 08:38 跑完，
  两台 pod 分别空转 24.5 h（4090 $0.74/h）与 65 h（A4000 $0.25/h）到 10-02 01:35 才终止，$200 计划因此超支到 ≈$236。三个漏洞叠加：
  ①心跳脚本见 `TRAIN_DONE` 只打印 `✅ DONE` 后退出，没有调用终止 pod；②判决作业等的是 `games_<N>.pt`，而训练器把终点存成 `games_final.pt`，永远等不到；
  ③会话没有用户消息就不会醒来巡检，"等待期主动巡检"规则对跨天空档无效。**规则**：发射脚本里 `TRAIN_DONE` 之后必须紧接 pod 终止（pod 内 `runpodctl`/API，或本机心跳 exit 0 ⇒ `delete-pod`）；
  依赖终点 ckpt 的作业同时监听 `games_final.pt`；凡是预计跨过无人值守时段的 run，发射时就写好自动关机，不依赖任何会话。
- **（2026-10-02）单 ckpt 的 20k 对读数有 ≈0.5 pp 的"ckpt 噪声"，判决要看窗口均值**：同一谱系相邻 ckpt（8–16M 局）的 T=0 vs bc49 读数来回摆动
  （p2 216M 0.4529 / 232M 0.4594；exp102 A 216M 0.4655 / 224M 0.4509），幅度与 20k 对的采样 SE（0.35 pp）同量级甚至更大。
  单点差 1 pp 可能是两个 ckpt 各抽到一边。规则：判决点前后各评 ≥3 个 ckpt 取均值，臂间比较用窗口均值之差；预注册里写明窗口。
- **（2026-09-29）评测脚本漏写 `if __name__ == "__main__":` 会在 spawn 子进程里递归执行主模块**：`play_pair_vector` 用 multiprocessing spawn，
  子进程重新 import 主脚本，顶层代码再跑一次评测，表现为父进程永久等待、一个子进程成僵尸。所有探针/评测脚本一律加 main 保护，并独立跑一次 ast 校验 + 小样本冒烟。
- **（2026-10-03）自毁握手必须覆盖同一 pod 上的全部臂目录**：exp104 一台 pod 串行跑 R/Q，本机拉取循环只挂了 R，TRAIN_DONE 后握手校验 R 的 md5 即放行自毁，Q 的 ckpt 随 pod 一起消失（日志因 `*.log` 通配得以保留）。
  规则：pod 脚本把要保全的目录列表写进 `/workspace/ARTIFACT_DIRS`，拉取循环逐一镜像并校验后才发 `PULLED_OK`；一台 pod 多个臂时每臂一个拉取循环或一个循环遍历列表。
- **（2026-10-03）worktree 目录可能被外部清理，长驻循环的 cwd 会失效**：`cd` 到 worktree 的循环在目录被删后 `os.getcwd()` 抛错、python 导入失败。长驻脚本用 `git worktree add` 重建后必须按 PID 重启；更稳的做法是把代码 tar 到 scratchpad 或用主 checkout 的绝对路径。
- **（2026-10-03）宏动作（options）的 PG 探索陷阱**：新动作槽位的初始概率 ≈1% 时，若其在随机入口的平均优势为负，PPO 会在几百次迭代内把它整体压到 0，根本来不及学状态依赖的入口。要测"是否存在好的入口"，需要探索地板（ε 钉住）或限定合法状态，否则结论只是"随机入口不值"。
- **（2026-10-04，exp103 M0 终段工件丢失）拉取循环必须检查 rsync 退出码并在连续失败时报警，不得 `2>/dev/null` 吞错**：worktree 被删后循环 cwd 失效，rsync/gsutil 全部失败但循环照常打印"pulled"，
  7 小时无人察觉；pod 等握手 2 h 后自毁，236–256M ckpt 丢失。规则：①循环启动时 `cd` 到主 checkout 或 scratchpad 的绝对路径，不用 worktree；②每次 rsync 记录退出码，连续 2 次失败即在心跳日志打 🚨 并 `touch` 一个 ALERT 文件；
  ③自毁的等待时限至少覆盖两个拉取周期 + 一次完整 ckpt 传输，且 pod 在自毁前把 `games_final.pt` 的 md5 写进 exp.log（便于事后核对是否真的丢失）。
- **（2026-10-05，exp105 F v1）单向梯度截断会把噪声整流成漂移**：为防共享偏置下沉，只丢弃"往下推"的梯度分量（保留往上的），在策略梯度这种逐样本正负抵消的信号上等价于一个持续的向上力——宏毫无价值时进入率照样 0.4M 局内 0.3%→30%。
  规则：任何"挡墙/钳位"只能**对称**截断（死区）或作用在前向值上，不得按梯度符号截断；新的梯度改造上云前先跑零优势玩具（优势 ≡ 0 时分布不应移动）。另：新宏臂的读数前先确认进入**有代价**，无代价动作的使用率是漂移不是学习（exp103/105 M2）。
- **（2026-10-11，exp106）seed 方差下限与"1 条轨迹 = 1 个样本"**：同起点、同配置、只换训练 seed 的两条 16M 续训（C/C′），单 ckpt 20k 对读数相差最高 1.1 pp，4 ckpt × 2 段的窗口均值相差 0.24 ± 0.21 pp。
  规则：①任何单臂 vs 单臂的窗口差 < 0.5 pp 一律记"无差"；②"8 格 SE"把同一轨迹的 ckpt 当独立样本，低估不确定性，报告时同时给格间 SE 与 seed 方差；③判 ≥ +0.5 pp 的效应至少要 2 个对照 seed（或 2 个处理 seed）。
  另：周期性/自动评测脚本的输出目录必须在启动命令前 `mkdir -p`——nohup 打不开重定向文件会**静默**不启动（exp106 自动评测器丢了 2 小时）。
- **（2026-10-12，exp108）独立 critic / 新优势估计器的三条规则**：①独立 critic 从随机初始化起步在 0.7M 局内 EV≈0（策略价值头靠的是 224M 局的 trunk 特征）——一律从策略 trunk 热启动（`--oracle_init_from_policy`）；
  ②换优势估计器后，优势归一化与熵系数的平衡全变：自归一化的 all-action Q 优势推力是盲 GAE 的 25×（熵 100 迭代 0.27→0.20），按盲 std 缩放又归零（熵发散）——先在本机看 pg_loss/H/α 三个数再上云；
  ③critic 的"质量闸门"要测跨动作排序（与策略 argmax 一致率、前两名差距），EV 只衡量状态价值，排序差的 critic 当优势会用噪声覆盖策略已学到的偏好（228M −5 pp）。
- **（2026-10-13，exp109）排序器的尺子是反事实裁判，不是 EV 也不是与策略的一致率**：EV 只看状态价值（oracle Q 在 EV 上只多 0.9 pp，却把待张定价到 −2.7k）；"与策略 argmax 一致率"把策略当真值（更好的 critic 一致率反而更低）。`scripts/cf_judge.py` 用同牌山反事实回滚的实际回报给排序器打分（成对一致率 + 换牌实际收益），20 局/s。
  另：带 multiprocessing spawn 的脚本不能从 stdin（`python -`）跑——子进程 `run_path` 找不到主模块，父进程静默挂死；一律写成文件 + `if __name__ == "__main__":`。

## 2026-10-15 半庄 1200 墙评测：同 ckpt 跨 seed 段差 2.5 pp
- exp112：exp106 R 同一 ckpt 半庄 vs bc49（T=0，2v2 duplicate，1200 墙）seed 59300000 读 0.394±0.014、seed 59310000 读 0.369±0.014；差 2.5 pp ≈ 1.8× 单段 SE。
  原因：一墙半庄 = 8–12 局串行相关，份额按墙 0/1 记，SE 公式低估段间差。
- 规则：半庄读数一律两段（2400 墙）合并再比；配对差（同墙）比绝对份额稳得多（N−R 两段 −6.0 / −1.9，合并 −3.9±1.3）。单段跌破早停线不触发，合并才算。

## 2026-10-16 大网络（20M 级 CNN）上云前先做性能工程 + 实测选机（exp113）
- **瓶颈在 PPO 更新，不在 rollout**：384×12 在 4080 上 bf16 推理 66–90k 样本/s，训练步只有 17k；每局 ≈60 个训练样本，更新占一半以上墙钟。
- **三项零算法改动的提速**（端到端 105 → 207 局/s）：①Conv1d(k=3) 改写为通道在后的 GEMM（`--fast_trunk`，float64 逐位等价、ckpt 不变）；②`torch.compile(dynamic=True)`（rollout 每步 batch 不同，动态形状实测与静态一样快；max-autotune 在消费卡上会报 triton 资源不足，用默认模式）；③rollout 与价值前向 bf16（`--bf16_rollout`）。
- **bf16 对 PPO 的影响先量化再上**：同状态同权重下，流水线 approxKL 噪声底的主项是 BN 训练/推理模式差（1.3e-3，随机 minibatch；按局顺序切块会假性放大到 4e-2），bf16 rollout 只加 1.3e-4。
- **选机看"每美元局数"实测，不看理论 TFLOPS**：4090 Secure（$0.89）261 局/s ≈ L40S（$1.09）265、RTX 6000 Ada 180、H100 PCIe 323 但被 CPU 侧 rollout 卡住（每美元只有 4090 的 38%）。消费卡 bf16 累加半速的担心在这个负载上不成立（4090 训练步 36.5k > L40S 32k）。小网络对照臂 CPU 主导，RTX 4000 Ada（$0.28）每美元局数是 4090 的 8 倍。
- 基准方法：每台候选 pod 跑 GPU 微基准 + 6 轮真实训练迭代取第 3–6 轮中位数；赢家 pod 原地复用为正式训练机（代码和起点已就位）。
- **net2net 函数保持热启动**：新通道输入随机、输出置零；插入块末层 BN γ=β=0；真实状态 max|logit diff| 6e-5。新通道 BN running stats 起步不对，但输出权重为零所以不影响函数，首轮内收敛。
- 运维：`pkill -f <含目标串>` 又一次自匹配杀掉了自己的 shell（exit 144）——规则不变：kill 单独成调用、命令里不出现目标字符串明文（用 pgrep 的 `[x]` 技巧取 PID 再 kill）。

## 2026-10-19 RunPod Secure pod 也会被无声整体重启：长跑必须能自动续跑
- exp113 L 臂（Secure 4090）在第 3 天被容器重启：进程和外层 wrapper 全没、自毁/握手逻辑一起丢，日志无报错；`/workspace` 与已装的 Python 包都还在。
- 心跳 30 分钟 STALL 能发现，但到人工续跑已过 1.6 h。规则：①checkpoint 存 Adam 状态与控制器状态（lr 倍数）以便无损续跑；②每个长跑配本机看门狗（pod 可达 + 无训练进程 + 无结束标记 ⇒ 用 resume 版 wrapper 自动续跑）；③等待脚本只看心跳的新增行，旧 ALERT 行会让后续 waiter 立刻退出。

## 2026-10-23 ES/随机扰动搜索先做功效计算（exp117）
- 进化策略方向估计需要 N·SNR² ≳ d（N 配对样本、SNR = 单样本信号/噪声、d 扰动维度）。麻将单墙 Δ 噪声数千分、可改进量数十分，40 万墙只够 d ≈ 10²。全头 19 万维扰动注定无检出力——预注册前先算，别在结果后才发现。
- 半样本余弦是廉价的信号检验（零假设 SE = 1/√d）；但"有信号"不等于"有好方向"，必须接新鲜牌山步长扫描。
- 按方差选的子空间会错过稀有局势（受威胁远手只占少数决策）。

## 2026-11-01 仓库结构清理：删 Phase 1 LLM 遗留、评测公共逻辑下沉 src/
- **删了什么**（每项 grep 零代码引用，或引用方同批删除）：`src/core/{trainer,registry,task,ppo,value_head}.py`、`src/tasks/mahjong/task.py`、
  `src/data_loader.py`、`scripts/{run_arena,probe_value_decodability,probe_engine_feature_value,probe_teacher_agreement,audit_think_accuracy,
  analyze_defense_probe}.py`、`scripts/{phase0_local,phase1_ce,phase2_vertex}/`、`Dockerfile`（CMD 指向不存在的 `src/train_rlhf.py`）、
  `tests/{test_ppo,test_value_head}.py`、`run_arena_dnn.py` 的 LoRA adapter 分支、`requirements.txt` 里的 transformers/trl/peft/bitsandbytes 等。
  为什么：Qwen+QLoRA 路线 08-14 已退役，这些入口只服务它；留着会让 grep/依赖安装/`--help` 继续撞上 peft/langchain。
- **为什么没删干净**：`src/tasks/mahjong/arena.py` 在 `run_elo_league.ENGINE_FILES` 指纹集合里（内容 sha256，不是 git commit），**改一个字节 =
  引擎纪元错配、Elo 池全部作废**；它 import 的 LLM 批量 rollout（`batch_rollout.py` → `prompts.py`/`chat_format.py`/`core/rollout.py`）因此全部保留，
  `claims.py` 同理（import `chat_format.visible_text`）。`orchestrator.py`（LangGraph）仍是 `tests/test_engine.py` 的引擎驱动，没动。
  `rewards.py`（LLM 文本 reward registry）和 `generate_sft_data.py`（启发式教师，`bc_cnn` 原点锚的来源）有非 legacy 引用，列入待裁定。
  教训：想瘦身"被指纹冻结"的模块，只能等下一次纪元重校时一起做，并把指纹文件表写进 PR。
- **复用到哪里**：`src/agents/dnn/checkpoint.load_dnn`（原 `run_arena_dnn.load_dnn`，后者改为同签名薄包装；`mjai_bridge.load_policy`、
  `src/eval/arena._cfg`、`parallel_rollout._load_policy_ckpt` 都改走它，消掉了 `src` → `scripts` 的反向 import）；`src/eval/vec_arena.py`
  （`play_pair_vector` 本体 + 与四实体同桌共用的 `base_cfg`；`run_elo_league.play_pair_vector` 保留同名同签名包装）；`src/eval/probe_loop.play_probe_game`
  （`probe_defense`/`probe_riichi` 各自复制的自对弈循环，探针只剩统计回调和 CLI）。
- **等价验证方法**：改前改后同种子同 ckpt 跑 `play_pair_vector` 64 墙（T=0）、`probe_defense --games 8`、`probe_riichi --games 8`，JSON 逐字节比对；
  两个驱动的 `collect_parallel` 配置字典与旧内联字典 `==`；`tests/test_entry_points.py` 用 `inspect.signature` 钉住稳定入口，并断言探针循环在 T=0 下
  与 `selfplay.play_game` 复现同一局。T=1 探针因 fork 子进程继承父进程随机 torch 种子，跑两次本就不等，对拍一律 T=0。
- 常驻进程（雀魂服务、exp124 评测循环）跑在各自 worktree（`LLM_Mahjong_exp124`、`rl-model-defense-learning-*`），合并不影响它们；
  但以后改入口前先 `ls -l /proc/*/cwd` 看谁在用哪棵树。

## RunPod 成为算力选项，账户已充值（2026-08-30）
web_canvas 项目充值并实测了 RunPod 后不再使用，余额留给本项目。**判决（补查 vCPU 后）：
按保证值打不过 g4-48**——RunPod 每 GPU 只配 9（A40）～16（PRO 6000/A100）个保证核，
而本负载瓶颈是 rollout CPU；同卡每美元 44 vs g4 的 124 局/s，A40 community 每美元 +20%
但单 run 5.4× 慢。**例外是 RTX 3090 community：16 核/$0.22，
叠 3 张 = 48 核 $0.66/h——g4 同核数 29% 价，估算局/s 每 $ 3.4×**（前提：每核速率、
community 长跑可靠性、标称核数落实，~$0.25 探针即可全部验证）。burst 是普适变数
（实测 nproc=128 但非合同）。3090 探针不达标则余额只适合短平快活（评测/探针），
按秒计费占优。运维三条铁律：**用完删 pod 别停**（container disk 停机费率翻倍，
400GB≈$80/月）；SSH 走**直连**入口（`sshPublicKey` 注入的 key 只有直连认，proxy 入口
永远 Permission denied）；pod 是容器，自停靠 `kill 1` 不靠 shutdown。价格表、
create-pod 参数、全部坑见 [docs/runpod_cost_and_ops.md](docs/runpod_cost_and_ops.md)。

## 2026-10-25 行为探针结论要带训练规模（exp120 教训）
- exp21（≤2M 局）"防守只能从示范来"、exp68"从零 RL 从未学会防守"被当成纯血线的定性事实沿用了两个月；
  exp120 用同一仪器（probe_defense）对 ≈100M/384M 局的纯血模型测出 defense_iq 0.10–0.12（1M 局模型 0.00）——结论随规模翻转。
- 规矩：① 任何"模型会/不会 X"的行为结论写进 FINDINGS 时必须带训练局数；② 新里程碑 ckpt 例行复跑历史行为探针，不沿用旧判决；
  ③ 行为代理（现物率）与 oracle 结算（反事实荣和）可能不一致——exp120 中 π 的非现物选择在真实牌桌上几乎不被荣和，代理会低估防守。
- 探针工程：模型代码在别的 worktree 时用 `LLM_MAHJONG_ROOT` 环境变量指路（`scripts/probe_value_1ply.py`），别把 arch 复制过来。
- **后见之明 max 不是收益上限（exp121 Stage 0）**：对同牌山反事实取"最优替代 − 所选"，等价替代（不可能更好）也给出 2.0 千点的"增益"——
  任何"max over alternatives"门槛必须配等价替代对照（混沌地板）和配对系统差；单牌山局末值做逐决策金标准需 K≈(σ/Δ)² 次确定化，先算 K 再承诺。
- **提议"没试过的杠杆"前先 grep 三处台账（2026-10-29）**：同一会话两次把已判负方向当新方向——因子化短视界价值（已被 exp99/114/115/116/119 边界化，
  在 continue-task 分支）、对手池/league/非传递性诊断/检查点集成（已被 exp82/85/87/89/92 与 09-26"博弈论防线总结"判决：非传递性未观察到、M 不可剥削、集成 +0.3 pp）。
  用户已按错误前提批准第二项，发现后中止（$0）。台账分三个 checkout，关键判决常在综述条目而不在单 run 行里。
  规矩：提议前 `grep -i` 主 repo + runpod worktree + continue-task 分支的 FINDINGS/INDEX 并读综述条目，命中的 exp 编号与判决写进提议；grep 为空才可说"未试过"。
  **11-01 修订**：grep 命中不等于方向关闭——先读命中判决的范围戳（架构 / 信号源 / 规模），戳与提议不匹配（如 ≤2M 局的架构判决 vs 100M 目标）时，"在目标范围复测"本身就是合法提议；exp124 证明被这条规矩压住的架构轴正是突破口。
- **bf16 rollout 的 old_logprobs 对小概率动作有 ~0.1–0.2 的 log 误差（exp122，2026-10-31）**：PPO 第一个 minibatch 的 ratio 本应 ≡1，实测 π_old<0.01 的样本
  mean|r−1| 0.14、16% 已越过 ε=0.2——裁剪在更新前就随机丢弃这些样本的梯度（对称、占全部样本 ~1%）。exp113 以此配方训完无害证据，但任何
  "裁剪触发率 / ratio 统计"类读数必须先看 mb0 作数值地板，否则会把噪声读成策略漂移（本探针若无 mb0 对照会判 H1）。修法（若再训）：打包阶段按更新端精度重算 old_logp。
- **训练器探针不要用 `dev` 之类的名字做局部变量**：main() 里 `dev` 是 torch.device，探针块 `dev = (ratio-1).abs()` 遮蔽后第 2 迭代 `torch.arange(device=dev)` 崩；
  只跑 1 迭代的冒烟测不出跨迭代的遮蔽——冒烟至少 2 迭代。
- **注意力类 zoo 架构从未接过 Rust rollout（bench_throughput，2026-10-31）**：`TilesTransformer.act` 缺 `check` 参数，`--engine rust` 直接 TypeError；
  `--fast_trunk/--compile` 原本只认 CNN。ConvFormer 快速主干（批量花色卷积 + SDPA 加性偏置）数学等价、1.5×。
  吞吐剖析先分段（rollout 内 Rust/GPU/传输、打包、更新），cnn_l 三段串行、CPU 与 GPU 互不重叠是下一个 ~2× 的来源。
- **torch.compile + bf16 autocast 可以静默算错（torch 2.12/cu130，2026-10-31 定位）**：ConvFormer 整个主干一张图编译，fp32 精确，bf16 autocast 下
  误差 0.02–0.84 随批量大小跳变、训练器内少数批次出 NaN；逐算子、单 block、stem+1 block 都对，stem（bf16 conv/linear 与 fp32 嵌入拼接）+ ≥2 block 同图就错。
  修法：stem eager、只编译 block 栈，精度与 eager bf16 相同、速度不损。**规矩**：任何新 compile 路径上训练前，必须在真实训练器里逐调用对照 eager
  （`FC_DEBUG` 式挂钩）跑 ≥2 迭代（含更新），并扫 ≥40 个批量大小；随机输入的微基准测不出来（本例前三轮探针全部漏掉）。
- **Rust rollout 只认原生 374 动作空间（2026-10-31，exp124）**：`collect_rust` 对 `net.action_space` 不做任何分支，46 槽（Mortal / bc49）网络在 Rust 引擎上
  根本跑不起来——此前所有 46 槽 RL（exp41/46/96）都走 Python 引擎。新增 `m46_native.py` 从原生掩码向量化导出 46 槽（吃只需被鸣牌 = v3r 第 13 平面）。
  对拍时抓到的坑：吃的三种形状按"被鸣牌 ± 偏移"取原生键，花色边缘（如鸣 2m 时 high 形的键 −1）裁剪到 0 会**串到另一形状的槽**，必须按同花色判有效。
  **规矩**：①换动作空间 / 引擎组合前先查 rollout 路径是否真支持，不信"架构在 zoo 里就能训"；②新映射必须对拍参考实现（这里是 `MortalActionSpace`），
  用"门清向听最优"一类策略专门刷出立直 / 和牌 / 选牌，随机策略几乎碰不到；③pod 镜像的 torch 与本机不同（2.8 vs 2.12），compile 路径在 pod 上先过
  FC_DEBUG 闸门再开训（`exp124_ops/pod_boot.sh`）。
- **2026-10-31 exp124 发射后 5 分钟两臂同崩：种子不是局 ID**。46 槽 rollout 的行键用 (seed, slot, seat)，但 dup_k=8 下同一 VecEnv 槽位一轮内可能两次拿到同一种子 ⇒ 键撞车，
  改写的计数校验 raise（好在是 raise 不是静默错位）。本机冒烟 4–7 迭代撞不到，pod 上 ~20 迭代必撞。修复为"该槽已完成局数"计数器（a8fef66）。
  **规矩**：①跨步对齐的键必须用引擎/宿主自己维护的唯一局序号，不用种子（dup / 重放让种子重复）；②稀有碰撞类 bug 不能靠"冒烟跑几轮没事"，
  要写**强制触发**的测试（这里：4 槽 × 同一种子 6 次）；③pull_loop 收到 TRAIN_FAILED 会发 PULLED_OK 让 pod 自毁——要原地修就先停 pull_loop 与 pod_run 再动手。
- **2026-11-01 工作站无人值守重启吞掉整套监控**：内核自动更新（6.8.0-146→147）01:17 重启，exp124 的 pull_loop / watchdog / eval_loop / TensorBoard（全是 setsid nohup）
  一起消失，pod 照常计费训练；预注册的"8M 选臂即终止败臂"因此没执行，败臂多烧 12 h ≈ $11，发现靴子落地是 13 h 后人工巡检。
  **规矩**：①本机侧长跑监控必须抗重启——用 `systemd --user` 单元（`Restart=always` + `loginctl enable-linger`）或 `@reboot` crontab 自愈，setsid 只配短任务；
  ②凡"到 X 里程碑自动做 Y"的关键决策（选臂 / 终止 pod），不能只靠本机循环，pod 侧也要有兜底（例如 pod_run 在里程碑后自查工作站心跳文件，超时自停）；
  ③回来第一件事是 `uptime` + `ps` 对账，再看 pod。

## 2026-11-01 方法论纠错：架构轴被 2M 局的判决锁死了四个月（exp124 教训，用户点名复盘）
exp124（bc49 同结构 ConvFormer46 纯血从零）32M 局读数 0.481，比 cnn_l 同里程碑高 +5 pp、高于 cnn_l 的 192M 终点和"纯血平台 ≈0.47"；雀魂 B+/A-（n=2）。
此前 ≥100M 的纯血 run 清一色 CNN（exp27A→exp90→exp101→exp113 384M），七个杠杆（规模/目标/姿态/先验/估计器/归因/搜索）全在 CNN 上换，
"平台"其实是一个架构的平台。错在流程，不在某次实验：
- **小规模判决被当成永久判决**：HandSet/HRF/Mortal 设计（exp27/30/36/37/41，1–2M 局）判"架构上限"后再没在规模上重开；
  我们自己 08-28 写的"小数据点的架构排序不可外推、设计比较必须在目标数据量上终审"只用在了 BC 数据缩放上。
- **单架构结论被当成问题性质**：exp68/69"感知不是瓶颈"、exp113"规模 H0"都只对 CNN 成立，却被读成"方法到顶"。
- **归因混淆**：exp45/49"示范信号 ≫ 自对弈信号"比的是 ConvFormer46+人类数据 vs CNN+自对弈，两个变量同时变，功劳全记给了数据。
- **regime 隔离只用了一个方向**：08-28 同时写了"结构才是兑现变量"（BC）和"从零自对弈的架构定论不可外推到示范 regime"，却没把 BC 的强结果当 RL 的待检假设。
- **基础设施替科学做决定**：Rust rollout 只认 374 空间，46 槽网络只能走慢 10× 的 Python 引擎，"跑得快的"决定了"上规模的"；接线只花一晚。
- **流程放大器**：10-29 的"提议前 grep 三处台账"防重复失败，副作用是旧判决无范围戳就被当永久；CNN 谱系 384M 的沉没成本让它成了"纯血线"本身。
**规矩（已写入 CLAUDE.md 关键规则 + ml-experiment-tracking skill）**：
① FINDINGS/INDEX 的每条判决必须带范围戳（架构 / 信号源 / 规模 / 评测口径）和失效条件，引用判决先看戳，戳不匹配即可提"在目标范围复测"；
② 宣布"方法平台"前必须在目标规模上换过模型类（≥1 个非当前主干跑到 ≥50M）；③ zoo 里上不了快引擎的架构在台账标"无法在规模上检验"而非判负；
④ 一个 regime 的强结果自动登记为另一 regime 的待检假设；⑤ 10-29 grep 规矩修订：grep 命中 ≠ 方向关闭，命中后必须核对范围戳。
仍待检：主干 vs 动作头的贡献（Stage 2 消融）、192M 终点判决；上述流程错误与 192M 结果无关，已成立。
- **2026-11-02 Community pod 可能没有公网 TCP（只能走 ssh.runpod.io 代理）**：exp124 迁移订到的 Community 4090 runtime 只映射了 http 端口，`ssh.direct` 永远为空；
  RunPod 代理只给交互式 PTY，`ssh host cmd`、scp、rsync 一律失败 ⇒ 依赖 rsync 的 deploy/migrate 流程整个不可用。**规矩**：开机后 2 分钟内看 `runtime.ports` 有没有 `22/tcp` 公网映射，
  没有就直接 delete 再等（$0.02），不要试图改走代理；create-pod 没有"要求公网 IP"的过滤项。
- **2026-11-03 迁移两坑**：①Community 宿主可能连不上 sh.rustup.rs（curl 443 超时）⇒ bootstrap 装不了 cargo 就编不出 riichi_rs wheel；ops 现随附预编译 cp312 wheel（`exp124_ops/riichi_rs-*.whl`，pod_boot 优先用它）。
  ②migrate.sh"等下一次 latest.pt 存盘再停源机"盯错了目录（第一段 `exp124_A/` 已不更新，活动目录是 `_p2`），40 min 超时后硬停，丢 0.7M 局；已改为自动选活动目录。**规矩**：任何"等文件更新"的守候都先确认盯的是当前写入的文件。
- **2026-11-03 Community ≠ 便宜：先量吞吐再定去留**。exp124 迁到 Community 4090（$0.34/h）后吞吐 89 局/s vs Secure 432 局/s（宿主 EPYC 7B13、cgroup 27 核、单核慢；load avg 从 75 降到 15 后速度不变 ⇒ 结构性）。
  Rust 自对弈 rollout 是 CPU 密集，Community 卡价格只省 GPU 不省 CPU：余 80M 局 Community ≈$85/10 天 vs Secure ≈$46/52 h。**规矩**：迁移后首 10 分钟必读 `局/s`，低于 Secure 的 40%（本项目 ≈170 局/s）即迁回；
  `migrate.sh` 之前先在目标机跑 1 迭代 bench（`pod_boot.sh` 的 gate 已有 4096 局计时：gate 5.6 min ≈ 12 局/s 的 gate 数字只测编译不测吞吐，不要拿它当吞吐）。create-pod 可能被 auto 模式分类器拦截，迁回要用户放行。
- **2026-11-03 迁机三条补充**：①挑机器看 vCPU 不看卡型——同一时刻 Secure 4090 只有 16 vCPU 宿主而 3090 有 32 vCPU，3090 $0.50/h 跑出 309 局/s（4090/55 核 432、Community/27 核 89）；`create-pod` 用 `gpu.minVcpuCountPerGpu` 过滤，缺货就换卡型再试。
  ②RunPod 有的宿主 /workspace 禁 chown：`rsync -a` 会以 rc=23 退出（文件其实传齐），脚本里一律 `rsync -rlt`。③迁移脚本的"等下一次存盘"要带新鲜度短路：慢机上两次 latest.pt 相隔数小时，否则白等 40 min 还丢进度。
- **2026-11-03 rollout 剖析纠错：先分段再下结论**。我曾对用户说"Rust 引擎吃 CPU"，分段后发现 exp124 rollout 54% 是 GPU 前向（46 槽立直/杠第二次查询对同一观测重算整网占 15%），Rust 只占 ≈25%。
  Community 宿主慢的真因是单核慢拖累前向的 kernel 派发 + Rust step。**规矩**：吞吐问题先用计时包装（monkeypatch VecEnv 方法 + cuda 同步计时前向）分段，再提方案。
  异步重叠的关键是给 rollout 的 CUDA stream 高优先级（priority=-1）：普通优先级时后台 rollout 被更新抢 GPU 拖慢 1.8× 成关键路径（4.30 s/迭代），高优先级后 3.55 s。
- **2026-11-03 梯度噪声探针**（`--grad_noise_probe`，分支 claude/perf-rollout-overlap）：回答"batch 该多大"先测 B_simple 再花钱。exp124 的策略梯度在每迭代全部数据量上都是纯噪声（|g|∝1/√b），价值梯度在共享主干上大 12–21×、clip 每步生效。
- **2026-11-03 流式 rollout 三个坑**：①torch.compile 不是线程安全的，dynamic=True 仍对批量 0/1 特化——后台线程里遇到 1 行的批次会现场编译，曾在块尾卡死一次；所有图必须在主线程预热（`StreamActor.warmup`）。
  ②训练器 `if n_eff < batch: continue` 会静默丢弃不足一个 minibatch 的数据，小块场景下丢一半；切分要按 round(n/batch) 均分。③每个小迭代都全量重写 train_log.json 是平方级，6400 块后每迭代多 40 ms；按 2048 局聚合。
  另：流式的数据过时度由演员并发 K 和队列深度决定（稳态一局寿命 ≈ K / 每步消费局数），不是由演员速度决定；估算时别假设演员不受限速。
- **2026-11-04 解析标记行别用 `cut -d= -fN`**：exp126 完成标记 "TRAIN_DONE arm=async md5=…" 含两个等号，`cut -d= -f2` 取到 "async md5"，md5 握手失败 20 分钟，pod 差点空等 3 小时。按键名解析（`sed 's/.*md5=//'`）；改运行中的 bash 脚本要写新文件再 mv（bash 边执行边读原文件）。
- **2026-11-05 镜像循环会被 pod 端改动覆盖**：pull_loop 用 `rsync -a --inplace` 每 10 分钟镜像整个 run 目录，若 pod/宿主被入侵、旧检查点在 pod 上被改，本地镜像会被静默覆盖。最低限度：巡检比对旧里程碑 mtime（已加入 cron）；更稳的做法是里程碑文件只拉一次（`--ignore-existing`），只让 latest.pt 和日志保持更新，拉到后记 md5。**已于 11-05 在 exp124/125 pull_loop 落地**：里程碑须在 pod 上静置 ≥2 min（`find -mmin +2`）才拉，防止拉到写了一半的文件后永不更新。
- **2026-11-05 训练日志非原子写导致假报警与半截镜像**：训练器每 5 迭代 `json.dump` 整份重写 train_log.json（exp124 已 43 MB），rsync 撞上写入时报 rc=23 或拷到半截文件；连续两次撞上即触发拉取循环的"rsync failing"报警（假报警），本地镜像一度只有 15 MB 无法解析。pod 原文件完好，补拉即修复。
  修法（未来 run）：训练器先写临时文件再 rename；拉取循环对 train_log.json 单文件的 rc=23 不计入失败；读本地日志做分析前先校验能解析。

### 2026-11-06 云 run 的 config 快照只落在主 checkout 镜像目录，从未入库
- 现象：pull_loop 把 pod 上的 `experiments/<run>/config.json` 镜像到**主 checkout**（供 TB 软链），而记录提交发生在 worktree 分支；主 checkout 停在别的会话分支上无人 `git add` → exp59–exp128 共 107 个有效配置快照只在本机磁盘（白名单允许入库，`git status` 一直显示 `??`）。同时 worktree 分支 87 个记录提交从未 push（无 upstream）。
- 修法：11-06 按原路径复制进 worktree 一次性提交（62354f9）并推送分支。
- 规矩：**发射记账那一步**（prereg 进度 + INDEX 行）同时把首次拉回的 `config.json` 复制到 worktree 同路径并一起提交；收尾时 `git status --untracked-files=all | grep config` 应为空；记录分支要有 upstream，push 仍需用户确认。


### 2026-11-06 "2×10k"判决两段几乎是同一批牌山（exp101 起的 judge 种子）
- 现象：judge 两段种子 101112000 / 101112500 只差 500，而 `play_pair_vector` 的牌山 = seed0 + d（d < 10000）⇒ 两段共享 9,500 个牌山；T=0 两边确定性，逐牌山结果完全相同（exp125 XL 64M：a[500:] ≡ b[:9500]，两段均值同为 0.49265）。违反本文件早先的规矩"终评跑两个**不重叠**牌山段"。
- 影响：自 exp101 起所有"2×10k"判决实为 ≈10.5k 个不同牌山的一次读数，SE ≈ ±0.0046 而非 ±0.0033；"两段读数一致"被当成复现是错的。点估计基本不变。
- 规矩：多段评测的种子间距 ≥ 段长（例如 101112000 与 101132000）；合并前检查 `a[k:] == b[:n-k]` 一类的重叠；配对比较按去重牌山算。既有对比口径要可比时，沿用旧种子但按去重 10,500 牌山报数。

### 2026-11-06 mjai 事件流不等于结算：双响只发一个 hora，途中流局也发 hora
- `play_game_mjai` 在本家回合任何 done 都发 `hora(actor=target)`（含九种九牌等途中流局，≈1.2% 的局），多家荣和只发 `executed[0]` 一个 hora（≈1.2% 的荣和局）；引擎点数结算本身正确。
- 规矩：从事件流统计和牌 / 自摸 / 双响时，用前后点数核对（自摸需本家得点；荣和赢家 = 除放铳者外所有得点座位），或直接读 `step_ron` 的 winners；不要只数 hora 事件。Mortal 等 mjai 客户端在这两种情形下收到的也是简化流（局随即结束，不影响其决策）。

### 2026-11-13 加冕只跑了单局刻度：半庄裁决必须在关键节点自动跑（用户点名）
- 事实：exp124 @ 256M 于 11-12 加冕时只有单局复式读数（0.5230 ± 0.0033），224M / 256M / 288M 都没有半庄读数；上一次半庄测试停在 11-07 的 192M 四方桌。
- 原因：CLAUDE.md 早有"终审含半庄"，但 Stage 2 预注册的判决计划和 eval_loop 只自动化了单局 20,000 牌山判决；半庄此前都是临时跑（用户要求或论文需要）。加冕汇报里把半庄列为"未做"并留给用户决定，没有当场跑——本机 $0、每段 3–4 分钟的评测不该等人批。
- 规矩（已写入 CLAUDE.md 关键规则）：预注册判决里程碑、加冕候选 / 冠军易主、run 终点，同一轮给出单局复式和成对半庄两个刻度；预注册的成功标准里写半庄判据；长 run 的在轨监控挂里程碑自动触发。入口 `scripts/hanchan_verdict.py`（已存在的段跳过，可随里程碑落地反复调用；冒烟：16 场与 1,500 场跑的前 16 场逐场相同）。
- 通用化：协议里写了"终审要什么"不等于会被执行——凡是协议要求的评测，都要落到预注册的判决计划和自动循环里；汇报里出现"未做"且成本接近零的项，直接做完再汇报。

### 2026-11-13 检查点之间排序用直接头对头：对 bc49 的间接差不传递
- 事实：exp124 的 288M / 320M 对 bc49 的成对半庄比 256M 高 +844 ± 265 / +674 ± 268 uma（同场配对，z 3.2 / 2.5），但对 256M 的直接头对头只有 +315 ± 201 / +60 ± 205；单局刻度间接 −0.46 ± 0.41 pp、直接 +0.18 ± 0.32 pp（`h2h_champion_exp124_20261113_094928`）。
- 原因：对 bc49 的读数回答的是"谁更能赢 bc49"，含对手特异成分；多个检查点里挑读数最高的又叠加了事后挑选。
- 规矩：易主 / 检查点排序只认候选对现役冠军的直接头对头（单局 + 半庄两个刻度）；对 bc49 的读数只用于"是否过 bc49 线"和纵向走势。判决里程碑的自动循环里同时挂这一项（`exp124s2_ops/h2h_loop.sh`）。

## 2026-12-26 训练引擎全栈优化、`engine_fingerprint` 故意变更与新默认配方
- **`engine_fingerprint()` 故意变更（`3c6989db58d91b92 → 4ad20b5d55325e74`）**：Python（`src/tasks/mahjong/table.py`）与 Rust（`rust/riichi_rs/src/table.rs`）同步修复了 `kuikae` 死胡同 bug（3 副露/2 副露/赤五 `0x`/`5x` 归一化）。**云端 pod 必须重编或随包投递新版 `riichi_rs` wheel**（含 `NativeAction`、`encode_u8`、`m46_first_mask` 与 `kuikae` 修复），否则新训练器与旧 wheel 不兼容或规则指纹错位。
- **GPU 内核实测边界**：PyTorch `2.12` 已自动把 `L=35` SDPA 路由至 Cutlass `64×64` FMHA（并非慢路径 `MATH`）；自定义 Triton 融合 RelBias Attention（`convformer::relbias_attn_{fwd,bwd}`）在前+反向比 Cutlass 快 `~2.1×`。纯 GEMM `suit_conv` 消除了 cuDNN 隐式 GEMM 瓶颈并支撑单图 `torch.compile(dynamic=True)`（0 graph breaks）。
- **Ada FP8 实测边界**：裸 `torch._scaled_mm` 在 XL FFN 上快 `1.49×`（`132` vs `88.6 TFLOPS`），但当前动态 per-tensor `amax` + 双量化开销在 `D ≤ 288` 下主导耗时，反慢于 BF16 ⇒ 默认保持 `fp8=False`，直至实现延迟缩放/融合 epilogue FP8。
- **`fast_sync` 编译守卫抖动坑**：成熟权重 `M_256M` `fast_sync` 迭代 6–7 出现 `roll=8.10s / 5.10s`（清洁迭代 `1.70s`），系未预热 `B=1` 触发 `torch.compile` shape-guard 重编译；生产优先用 `--async_rollout` 或 `--stream_rollout`（均已预热），或为 sync 补齐 `B=1` 预热。
- **新推荐默认 PPO 参数**：`--engine rust --workers 1 --games_per_worker 1024 --fast_trunk --compile --bf16_rollout --rollout_values --amp_update --m46_one_forward --fused_adam --uint8_pack --compile_loss`；`XL` 必加 `--grad_accum 2`（`nvidia-smi` 峰值 `10.34 GiB`，16/20/24 GB 卡通用）；重叠模式选 `--async_rollout`（4080 实测最快且显存更低）或 `--stream_rollout --stream_chunk_games 512`（更低 `approx_kl`）。
- **`stream` 模式 `train_log.json` 解析坑**：`--stream_rollout --stream_chunk_games 512` 每行记录的是 `stream/chunks`（4 个 512 局块）的均值（`iter_s`、`n_raw`、`rollout_s` 均为单块值），直接用 `2048 / mean(iter_s)` 会把 `games/s` 虚标 `4×`！一律用稳态墙钟口径 `(games[-1] - games[1]) / (wall_s[-1] - wall_s[1])`，分相耗时与 `n_raw` 需乘 `stream/chunks` 才对应每 2,048 局。

## 2026-12-26 延迟缩放 Ada FP8（`--fp8`）五条硬教训
1. **PyTorch 2.12 `InductorError: CantSplit`**：把 `pad = (-B) % 16` 放进 `torch.compile(dynamic=True)` 图内会破坏 SymPy 整除性推导。修法：把 `%16` 补齐放到编译图外的 eager 包装 `_fp8_padded_fn`，图内恒为 `B % 16 == 0`。
2. **Dynamo float 全局变量崩溃**：在 `torch.autograd.Function.forward/backward` 里引用模块级浮点常量 `_FP8_MAX` 会触发 `AssertionError: lift_tracked_freevar_to_input`。修法：在 autograd 函数内直接写字面量 `-448.0, 448.0`。
3. **`LayerNorm` 在 bf16 autocast 下输出 `float32`**：旧版 `_lin` 只判 `x.dtype in (bf16, fp16)`，静默跳过了 `qkv` 与 `ffn[0]`（也混杂了 `fp8_quality_tier1`）；而诊断证明 `M_256M` 上 `qkv`/`ffn0` 的离群值敏感且损失融合，保留在 BF16、仅对 `proj + ffn2` 跑延迟缩放 FP8（`fp8_layers="proj_ffn2"`）在精度与速度上严格 Pareto 最优。
4. **`sgo` 必须按 `ref_batch=_mb` 缩放并做启动前真实反向校准**：无初始反向校准时 `iter 1` 的 `go_max=0.0`（`sgo` 大 ~50×）会把 `xl_async` 踹进持续的周期 2 熵振荡（`kl=0.0099`）；用 `256` 行校准却不乘 `n / ref_batch` 会让 `sgo` 恒大 `16×`。补齐后 `xl_async` `kl` 回落到 `0.0031`，`M pg_only` 与自校准逐位吻合。
5. **Dynamo frame-cache 碰撞与多余 FP32 编译**：同进程编译 BF16 与 FP8 模型时共用一个 `<lambda>` 代码对象会报 `'NoneType' object has no attribute 'stride'` 重编译；用独立 `def _trunk_fp8 / _trunk_bf16` 隔离。`train_dnn_ppo.py` 的 `probe` 前向在 `--fp8` 下须包入 BF16 autocast，避免多编译一份无用 FP32 图。另外注意窄模型（`D=160/288`）受 Roofline 显存带宽约束，`proj_ffn2` FP8 端到端仅提速 `+2%–6%`（推理 `+19%–20%`）。

## 2026-12-26 Tensor Core 128-tile 架构对齐、单卡多臂并行与 Wave 3+ 2-actor 预案
- **永久架构硬规则（用户 2026-12-26）**：未来新模型宽度 `D` 优先取 **`128` 倍数**（`128 / 256 / 384 / 512`），退而求其次 `64` 倍数（`192 / 320`），避开 `128k+32` 尾块浪费（如 `160 / 288`）；每头维度 `dh ∈ {32, 64}` 以对齐 Triton Attention `BLOCK_D`；batch/M 对齐 `16`（训练 `128`）。实测证言（`bench_multiarm_and_wide_20261226_163500`）：`WXL (384×6, 11.26M)` 比同参 `XL (288×11, 11.37M)` 快 **`+36.3%`（vs BF16）/ `+27.2%`（vs FP8）**，端到端 MFU 从 `39.4%` 跃升至 **`52.9%`**，显存反省 `1.28–3.04 GiB`。
- **单卡多臂并行配方**：`--cpu_threads $((VCPU / N_ARMS))` 均分 CPU + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` + `--async_rollout --fp8`。本机 4080 16GB 实测 `2×M_256M` 显存 `10.7 GiB`，no-MPS 即达 **`1.936×`**，开 CUDA MPS 达精确 **`2.000×`**（零减速、零 OOM）。多臂共卡本质是“不缩减 batch 的跨臂乒乓”，严格优于已证伪的单臂双缓冲 VecEnv（`-20% to -30%`）。
- **训练默认维持 `fp8_layers="proj_ffn2"`**：Part C 微基准证明 `fp8_all` 仅比 `proj_ffn2` 快 `trn@2048` `-1.7%`（`WM`）至 `+3.9%`（`WXL`），虽纯推理快 `1.40–1.66×`，但不值得承担 `qkv`/`ffn0` 离群值风险。
- **Wave 3+ 单臂长跑 `2-actor → 1-learner` 预案（备忘防忘）**：若 Wave 3 赢家是宽模型（`WM` / `WXL`）或 `--ppo_epochs 2`，实测 `rollout_s = 0.00s`（`T_update > T_rollout` 已完全遮蔽 rollout），无需改 actor（24GB 空余显存可改 `--grad_accum 1` 或并排跑论文定稿所需第 2 随机种子）。**仅当 Wave 3 赢家是 `M (160×6, ep=1)` 且确定只跑单种子时**，把 `train_dnn_ppo.py` 单槽 `_pending` 扩展为 2-actor 队列（上线前短测确认 `lag=2` 下 KL 与收敛无损），可吃回 `~20–25%` 墙钟加速。
