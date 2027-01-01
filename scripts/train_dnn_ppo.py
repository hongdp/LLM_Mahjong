"""PPO + critic arm for the conventional DNN, matched to the REINFORCE arm.

Why PPO here (decided from measurements, not defaults):
  * NOT for variance reduction. Four probes put the return's explained
    variance at 0.02-0.03 regardless of representation (LLM hidden state,
    engine ground truth, DNN encoding at random and at teacher level), so
    a critic cannot cancel much noise.
  * FOR sample efficiency. REINFORCE is only valid at the sampling policy,
    so that arm can take exactly ONE update per rollout batch (taking ~88
    collapsed entropy 2.007 -> 0.441 inside one iteration). Clipping makes
    several epochs per batch safe, and rollout — not gradient — is the
    7-hours-per-600k-games bottleneck.
  * FOR making draws informative. V's spread is ~15% of the return's, so a
    0-return draw gets an advantage of ~0.6 instead of exactly 0 (typical
    |advantage| is ~2.9). That is the principled version of "stop throwing
    draws away" — give them a baseline rather than more of them.

Everything else (engine, reward, gamma, duplicate deals, group baseline,
zero-return filter) is identical to the REINFORCE arm so the two are
directly comparable.
"""

import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.agents.dnn.net import MahjongPolicyNet                      # noqa: E402
from src.agents.dnn.rust_rollout import collect_rust, widen_planes   # noqa: E402
from src.agents.dnn.parallel_rollout import (apply_group_baseline,   # noqa: E402
                                             collect_parallel)



def effective_cpus() -> int:
    """CPUs this process may actually use: min(affinity, cgroup v2 cpu.max / v1 cfs quota)."""
    n = os.cpu_count() or 1
    try:
        n = min(n, len(os.sched_getaffinity(0)))
    except Exception:
        pass
    for quota_f, period_f in (("/sys/fs/cgroup/cpu.max", None),
                              ("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "/sys/fs/cgroup/cpu/cpu.cfs_period_us")):
        try:
            if period_f is None:
                q, per = open(quota_f).read().split()[:2]
            else:
                q, per = open(quota_f).read().strip(), open(period_f).read().strip()
            if q not in ("max", "-1"):
                n = min(n, max(1, int(float(q) / float(per) + 0.999)))
            break
        except Exception:
            continue
    return max(1, n)

def _write_json_atomic(path, obj, indent=1):
    """Write JSON atomically via temp file + os.replace so crashes never truncate logs."""
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=indent)
    os.replace(tmp, path)


def _ppo_terms_core(logits, v, acts, old_lp, adv, rets, clip_eps: float):
    """Pure fp32 PPO loss + diagnostics terms (safe to torch.compile with dynamic=True)."""
    logits = logits.float()
    v = v.float()
    logp = torch.log_softmax(logits, 1)
    chosen = logp.gather(1, acts[:, None]).squeeze(1)
    lr = chosen - old_lp
    ratio = torch.exp(lr)
    pg = -torch.min(ratio * adv, ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv).mean()
    safe = torch.where(torch.isfinite(logp), logp, torch.zeros_like(logp))
    ent = -(logp.exp() * safe).sum(1).mean()
    vl = torch.nn.functional.mse_loss(v, rets)
    kl = ((ratio - 1.0) - lr).mean()
    return pg, vl, ent, kl


def write_yaku_counts(exp_dir, games, since, cum):
    """yaku_counts.json: cumulative yaku census of the rollout games played in (since, games]."""
    from src.agents.dnn.style_stats import yaku_counts
    _write_json_atomic(f"{exp_dir}/yaku_counts.json",
                       {"games": games, "since": since, "counts": dict(sorted(yaku_counts(cum).items()))},
                       indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default=None)
    ap.add_argument("--bc_anchor", default=None,
                    help="frozen BC checkpoint; adds bc_kl_coef * KL(pi || pi_BC) "
                         "to the loss (exp46: keep the human prior while improving)")
    ap.add_argument("--bc_kl_coef", type=float, default=0.0)
    ap.add_argument("--bc_kl_mask", default=None, choices=[None, "riichi", "quiet"],
                    help="exp104 state-selective anchor: apply the BC KL only on rows where an opponent is in "
                         "riichi and the seat is not ('riichi' — the defensive states RL erodes first, FINDINGS "
                         "10-02), or only on the complementary rows ('quiet', control). The KL is averaged over "
                         "the selected rows, so bc_kl_coef keeps its meaning; everywhere else the policy is free.")
    ap.add_argument("--total_games", type=int, default=600000)
    ap.add_argument("--games_per_iter", type=int, default=2048)
    ap.add_argument("--dup_k", type=int, default=8)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--games_per_worker", type=int, default=1,
                    help="perf 2026-08-23: K games interleaved per rollout "
                         "process, one batched RPC per round (gpu_infer only)")
    ap.add_argument("--rollout_temps", default=None,
                    help="exp28: comma-separated temperatures; each seat of each "
                         "rollout game samples at one of them (behaviour logprob "
                         "is recorded, so PPO's ratio becomes pi/b). Default: "
                         "single --temperature.")
    ap.add_argument("--entropy_coef", type=float, default=0.03)
    ap.add_argument("--value_coef", type=float, default=0.5)
    ap.add_argument("--clip_eps", type=float, default=0.2)
    ap.add_argument("--ppo_epochs", type=int, default=4)
    ap.add_argument("--target_kl", type=float, default=0.02)
    ap.add_argument("--arch", default=None,
                    help="arch-zoo model name (e.g. vit_small); overrides "
                         "channels/blocks")
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--grad_accum", type=int, default=1,
                    help="microbatch gradient accumulation factor per optimizer step; splits each --batch "
                         "into microbatches (e.g. batch=4096, grad_accum=2 runs 2x2048 to halve peak VRAM)")
    ap.add_argument("--fused_adam", dest="fused_adam", action="store_true", default=True,
                    help="use fused CUDA Adam kernel (default on when CUDA; cuts ~80 kernel launches/step to 1)")
    ap.add_argument("--no_fused_adam", dest="fused_adam", action="store_false",
                    help="disable fused CUDA Adam")
    ap.add_argument("--uint8_pack", dest="uint8_pack", action="store_true", default=True,
                    help="keep uint8 Rust episode planes in uint8 on GPU during pack and widen per minibatch "
                         "(4x faster H2D, ~750MB less VRAM; passes uint8 directly if net._accepts_uint8_planes)")
    ap.add_argument("--no_uint8_pack", dest="uint8_pack", action="store_false",
                    help="eagerly widen packed planes to fp32 on GPU")
    ap.add_argument("--compile_loss", dest="compile_loss", action="store_true", default=None,
                    help="torch.compile the scalar PPO loss + log_softmax + entropy + MSE helper "
                         "(default: on when --compile is set on CUDA)")
    ap.add_argument("--no_compile_loss", dest="compile_loss", action="store_false",
                    help="disable compiled PPO loss helper even when --compile is set")
    ap.add_argument("--league", default=None,
                    help="exp22: json list of {name, path} frozen PURE-lineage "
                         "opponents; a fraction of deals seats the learner "
                         "against them (design docs/design_league_exp22.md)")
    ap.add_argument("--league_frac", type=float, default=0.5)
    ap.add_argument("--league_learner_seats", type=int, default=0,
                    help="fixed learner seat count in league games "
                         "(0 = legacy random 1-2)")
    ap.add_argument("--hanchan", action="store_true",
                    help="exp55-D: rollout full hanchan with the four-seat "
                         "table {learner T1, greedy twin T0, bc anchor T0, "
                         "sampled top T0}; per-deal credit = placement-value "
                         "increments (see --hanchan_w_path). games_per_iter "
                         "then counts MATCHES (~10 deals each).")
    ap.add_argument("--hanchan_w_path",
                    default="experiments/placement_value/w_resid.pt")
    ap.add_argument("--hanchan_pure", action="store_true",
                    help="exp70 pure line: --hanchan with FOUR learner copies (mirror self-play over a full "
                         "hanchan, no league/anchor seats); needs no --league")
    ap.add_argument("--hanchan_credit", choices=["w", "rank", "none", "wpure"], default="w",
                    help="per-deal credit in hanchan mode: w = learned placement value (exp55-D, human data), "
                         "rank = analytic rank-uma potential (pure, exp70), none = raw deal points + final uma only")
    ap.add_argument("--tonpu", action="store_true",
                    help="exp138: 4-hand East-only match mode (max_winds=1); implies --hanchan_pure unless --league is set")
    ap.add_argument("--hanchan_max_deals", type=int, default=24,
                    help="safety cap on deals per match in hanchan/tonpu mode")
    ap.add_argument("--match_uma", default=None,
                    help="comma-separated 4 int uma bonuses [1st,2nd,3rd,4th], e.g. '15000,5000,-5000,-15000'")
    ap.add_argument("--match_point_weight", type=float, default=1.0,
                    help="multiplier on (final_points - 25000) in match objective")
    ap.add_argument("--match_reward_scale", type=float, default=None,
                    help="reward scale override for match mode (None = engine REWARD_SCALE)")
    ap.add_argument("--sudden_death", action="store_true",
                    help="enable South/West sudden death when nobody >= 30k at scheduled match end")
    ap.add_argument("--agari_yame", action="store_true",
                    help="enable dealer-top stop in all-last when dealer leads with >= 30k")
    ap.add_argument("--league_opp_temp", type=float, default=None,
                    help="sampling temperature for frozen pool seats "
                         "(None = global temperature; 0 = greedy opponents)")
    ap.add_argument("--bf16_infer", action="store_true",
                    help="bf16 autocast in the rollout inference server "
                         "(2x-ish on attention archs; logits sampled in fp32)")
    ap.add_argument("--fast_trunk", action="store_true",
                    help="exp113: channels-last GEMM trunk for stem+ResBlock CNNs (float64-identical to the "
                         "cudnn path, tests/test_fast_trunk.py); checkpoints unchanged")
    ap.add_argument("--compile", action="store_true",
                    help="exp113: torch.compile the fast trunk (dynamic batch dim); implies --fast_trunk")
    ap.add_argument("--bf16_rollout", action="store_true",
                    help="exp113: bf16 autocast for Rust-rollout inference and the pre-update value pass "
                         "(log-softmax/sampling stay fp32; adds approxKL ~1e-4 vs the 1.4e-3 the BN "
                         "train/eval mismatch already contributes)")
    ap.add_argument("--grad_noise_probe", type=str, default="",
                    help="perf/batch study 2026-11-03: after the first pack, measure the gradient noise scale "
                         "(McCandlish et al. 2018 B_simple) of the update loss at theta_old, write JSON to this "
                         "path and exit without updating")
    ap.add_argument("--stream_rollout", action="store_true",
                    help="perf 2026-11-03: streaming actor-learner. A background actor (own thread, high-priority "
                         "CUDA stream) keeps K games running and refreshes its weights after EVERY optimizer step; "
                         "each trainer iteration consumes one chunk of --stream_chunk_games complete deal groups. "
                         "Rust engine + 46-slot arch only; --ckpt_every counts chunks")
    ap.add_argument("--stream_chunk_games", type=int, default=256)
    ap.add_argument("--stream_block_games", type=int, default=65536,
                    help="games per VecEnv block (shaping / schedule settings are read per block)")
    ap.add_argument("--stream_queue", type=int, default=2, help="max chunks buffered ahead of the learner")
    ap.add_argument("--async_rollout", action="store_true",
                    help="perf 2026-11-03: collect iteration it+1 in a background thread (own CUDA stream, separate "
                         "actor copy of the policy) while iteration it updates. The actor lags the learner by ONE "
                         "update (PPO ratio vs the actor's logprobs); per-iteration schedules are read one "
                         "iteration early. Rust engine + 46-slot arch only")
    ap.add_argument("--m46_one_forward", action="store_true",
                    help="perf 2026-11-03: the 46-slot riichi/kan follow-up reuses the first forward's raw logits "
                         "(ConvFormer46 masks only at the output); one trunk pass per rollout round instead of two")
    ap.add_argument("--rollout_values", action="store_true",
                    help="exp124: take V(s) from the rollout's own forward (same weights, same bf16 autocast) "
                         "instead of a second full-batch value pass in the pack stage. 46-slot Rust path only")
    ap.add_argument("--rollout_values_check", action="store_true",
                    help="exp124: with --rollout_values, ALSO run the pack value pass and log max|dV| (equivalence check)")
    ap.add_argument("--posture_beta", default=None,
                    help="exp116: 'b0,b1,b2' initial posture prior on genbutsu discards (tenpai / 1-shanten / 2+) for a "
                         "v3rg net; applied only when the resume checkpoint has no posture_beta (fresh widening)")
    ap.add_argument("--posture_freeze", action="store_true", help="exp116: keep posture_beta fixed (no gradient)")
    ap.add_argument("--posture_lr", type=float, default=1e-3,
                    help="exp116: Adam lr of the posture_beta param group (own group; the kl_lr_target multiplier and "
                         "warmup scale every group relative to its own base lr)")
    ap.add_argument("--kl_lr_target", type=float, default=0.0,
                    help="exp113: per-iteration lr controller on the CLEAN probe KL (eval-mode policy on 2048 probe "
                         "states before vs after the update; no BN train/eval floor). probe_kl > 1.5x target -> lr/1.5, "
                         "< target/1.5 -> lr*1.5, multiplier capped at 1 (never above --lr). 0 = off")
    ap.add_argument("--profile_pack", action="store_true",
                    help="exp113: cuda-synchronised sub-timings of the pack stage (concat/H2D, probe+value pass, "
                         "GAE, advantage) logged as pack_parts")
    ap.add_argument("--tf32", type=int, default=1,
                    help="TF32 matmul for the fp32 update path (default on)")
    ap.add_argument("--gpu_infer", action="store_true",
                    help="batched GPU inference server for rollouts (user rule "
                         "2026-08-22: all future runs); see infer_server.py")
    ap.add_argument("--gpu_infer_opponents", action="store_true",
                    help="host the league pool on the GPU server too (model_id "
                         "per slot); needed once opponents are >=10M nets")
    ap.add_argument("--infer_max_batch", type=int, default=128)
    ap.add_argument("--infer_wait_ms", type=float, default=0.0,
                    help="accumulation window for the inference server. 0 = "
                         "take whatever is pending and let the GPU's own "
                         "turnaround size the next batch (requests pile up "
                         "during the previous forward, so batch size "
                         "self-balances at arrival_rate x forward_time). "
                         "Measured 2026-08-25: 0 beats the old 4.0 default by "
                         "~10%% on both a slow model (mortal_full 3599->3974 "
                         "decisions/s) and a fast one (cnn_m_r 143->157 "
                         "games/s), and is neutral at low concurrency (batch "
                         "is 2.2 either way with 3 workers). Waiting buys a "
                         "bigger batch, but the forward cost scales with batch "
                         "size, so the wait is net dead time.")
    ap.add_argument("--amp_update", action="store_true",
                    help="bf16 autocast around the PPO forward pass in the "
                         "update loop (matmuls only; logprob/ratio math stays "
                         "fp32). Local bench 2026-08-24, HRF, B=512: 258.9ms->"
                         "171.3ms (1.51x) and 9.3GB->5.4GB peak activation mem "
                         "(matters most for wide attention archs at real batch)")
    ap.add_argument("--value_detach", action="store_true",
                    help="critic trains on detached trunk features (exp46-H2): "
                         "EV is luck-capped at ~0.02-0.07, so value gradients "
                         "into the shared trunk are mostly noise that "
                         "continuously remodels the policy's representation")
    ap.add_argument("--value_warmup", type=int, default=0,
                    help="first N optimizer updates of a FRESH run train the "
                         "critic only (policy/entropy losses zeroed). The "
                         "--init value head is factory-random and GAE(lambda"
                         "<1) bootstraps its noise into biased advantages "
                         "exactly when KL steps are largest (measured: iter-1 "
                         "KL 0.016 at EV 0.00). No-op on --resume chunks.")
    ap.add_argument("--warmup_updates", type=int, default=0,
                    help="linear LR warmup over N optimizer updates "
                         "(0 = off; transformers in RL want ~1000)")
    ap.add_argument("--adv_clamp", type=float, default=None,
                    help="optional normalized-advantage winsorize bound "
                         "(sigma). Default OFF (user decision 2026-08-30): "
                         "mahjong's negative fat tail IS the fold lesson — a "
                         "ron mirrors the win as one player's equal-size "
                         "loss, so censoring it removes exactly the deal-in "
                         "disasters defense must learn from. Remaining rails: "
                         "batch-mean over 4096 samples, PPO ratio clip, "
                         "target_kl early stop. Pass a value only to "
                         "reproduce historical runs (old default: 5.0).")
    ap.add_argument("--drop_zero_return", action="store_true")
    ap.add_argument("--loo_in_delta", action="store_true",
                    help="exp133: subtract the replica leave-one-out baseline share b/n from every reward inside "
                         "GAE's delta (r'_t = r_t - b/n), matching the baseline-subtracted value target; default "
                         "keeps raw r_t in delta (b enters only the value target)")
    ap.add_argument("--gae_lambda", type=float, default=None,
                    help="Use GAE(lambda) advantages instead of Monte-Carlo "
                         "G - V(s). With a bootstrapped advantage, knowledge "
                         "held by the value model becomes a PER-ACTION signal "
                         "(e.g. a call that kills the menzen package is "
                         "penalized immediately via gamma*V(s')-V(s), without "
                         "waiting for the settlement). MC advantages reduce "
                         "the critic to variance reduction only.")
    ap.add_argument("--houjuu_by_shanten", default=None,
                    help="exp95 (Rust): 'p0,p1,p2' extra deal-in penalty (normalized units, >=0) by the DISCARDER's own shanten "
                         "after the discard: tenpai / 1-shanten / >=2-shanten. Encodes 'do not deal in from a far hand' "
                         "without taxing tenpai pushes (exp94: bc49's post-riichi edge is exactly this selectivity).")
    ap.add_argument("--param_noise_kl", type=float, default=0.0,
                    help="exp97 parameter-space noise: target mean KL(clean||noisy) over rollout decisions; "
                         "a factorised rank-1 perturbation of the policy head is sampled per table and held "
                         "for the whole deal (rust engine only); sigma adapts multiplicatively to hit the "
                         "target (Plappert et al. 2017). 0 = off")
    ap.add_argument("--param_noise_sigma0", type=float, default=0.02, help="initial sigma (relative to each tensor's std)")
    ap.add_argument("--param_noise_mode", default="full", choices=["full", "head"],
                    help="full = E perturbed whole-network copies per rollout (default); head = per-table rank-1 head noise")
    ap.add_argument("--param_noise_copies", type=int, default=16)
    ap.add_argument("--param_noise_adapt", type=float, default=1.03, help="sigma step per iteration")
    ap.add_argument("--noise_diag_every", type=int, default=4, help="compute the genbutsu/residual diagnostic every N iterations")
    ap.add_argument("--dev_p", type=float, default=0.0,
                    help="exp98 greedy-continuation single deviation (rust engine): per (table, seat) at most one "
                         "multi-choice decision per deal is sampled at T=1 (probability dev_p per candidate step); "
                         "every other decision is argmax. 0 = off")
    ap.add_argument("--dev_only", action="store_true",
                    help="with --dev_p: run the PPO/entropy update on deviation steps only (greedy steps are "
                         "dropped from the batch; V and GAE still use every step)")
    ap.add_argument("--houjuu_shanten_anneal", default=None,
                    help="'g_start,g_end' (games counter): the --houjuu_by_shanten penalty is held until g_start, then "
                         "decays linearly to 0 at g_end (tests whether the behaviour persists without the prior).")
    ap.add_argument("--style_prior", default=None,
                    help="exp89 style-conditioned population (Rust, arch cnn_m_v3s): 'p_pure,d_max,a_max' — "
                         "per deal, with prob p_pure all seats play the pure objective, else each seat is pure (1/2) "
                         "or draws a deal-in penalty tau_d~U(0,d_max) and a win bonus factor tau_a~U(0,a_max); "
                         "the style is fed to the policy as 2 scalars, so one network holds the whole population")
    ap.add_argument("--houjuu_extra", type=float, default=0.0,
                    help="exp85 defender exploiter: extra reward (normalized units, e.g. -8 = -8000 pts) "
                         "added to the seat that dealt in, on top of the point delta (Rust engine only)")
    ap.add_argument("--entropy_schedule", default=None,
                    help="step schedule 'games:coef,games:coef' overriding "
                         "--entropy_coef once the games counter passes each "
                         "threshold (exp13 hand-ladder arm)")
    ap.add_argument("--entropy_auto", action="store_true",
                    help="Lagrangian auto-anneal (exp13): treat the entropy "
                         "coefficient as a dual variable on the constraint "
                         "H >= entropy_floor. alpha decays exponentially "
                         "while entropy is safely above the floor and rises "
                         "when it approaches, so the annealing CURVE is "
                         "emergent — the only hand number is the safety "
                         "floor (exp8: collapse at H=0.44; champion healthy "
                         "at 0.76).")
    ap.add_argument("--entropy_floor", type=float, default=0.5)
    ap.add_argument("--entropy_floor_schedule", default=None,
                    help="games:target pairs, linear between knots (e.g. "
                         "'0:0.5,1000000:0.25'); overrides --entropy_floor "
                         "as the dual-control target (exp31)")
    ap.add_argument("--entropy_dual_lr", type=float, default=0.1)
    ap.add_argument("--fold_init_bias", type=float, default=None,
                    help="exp103 fold option: after loading, set the ENTER_FOLD slot's head bias to this "
                         "value (default: keep the checkpoint's / the widening default -6; -4 ~ 0.5%% of "
                         "eligible rows take the option at the start)")
    ap.add_argument("--fold_floor", type=float, default=0.0,
                    help="exp105: exploration floor p(ENTER_FOLD) >= eps on legal rows (straight-through "
                         "logit floor, applied in rollout AND loss); 0 = off")
    ap.add_argument("--fold_floor_until", type=int, default=0,
                    help="exp105: absolute games counter at which the floor is released (0 = never)")
    ap.add_argument("--fold_floor_wall", type=float, default=2.0,
                    help="exp105: below floor - wall nats, downward gradients on the raw ENTER logit are dropped")
    ap.add_argument("--entropy_abort", type=float, default=None,
                    help="hard safety: if post-update entropy falls below "
                         "this, snapshot and stop (exp8: policy died at "
                         "H=0.44; guard for aggressive anneal arms)")
    ap.add_argument("--engine", choices=["python", "rust"], default="python",
                    help="rollout engine: 'rust' = riichi_rs.VecEnv (rules+encoder+batching in "
                         "Rust, policy forward in-process on --train_device; mirror single-deal "
                         "only, ignores --workers/--gpu_infer). Bit-identical episodes to the "
                         "Python engine (tests/test_rust_rollout_parity.py)")
    ap.add_argument("--shaping", action="store_true",
                    help="exp73: engine-derived PBRS on the per-step reward, "
                         "Phi = -2*shanten + 0.05*ukeire (selfplay.potential); "
                         "telescopes to -Phi(s0) so the optimum is unchanged, "
                         "but from scratch it gives the sparse settlement a "
                         "dense hand-efficiency gradient. Pure: no human data")
    ap.add_argument("--shaping_schedule", default=None,
                    help="exp74: piecewise-linear shaping scale by games, "
                         "'games:scale,...' (e.g. 0:1.0,400000:0.0). Overrides "
                         "--shaping_scale; shaping is switched off (no potential "
                         "calls) once the scale reaches 0")
    ap.add_argument("--shaping_scale", type=float, default=1.0,
                    help="multiplier on the shaping term (Phi units ~ mangan/8 "
                         "per shanten step at 1.0)")
    ap.add_argument("--cf_p", type=float, default=0.0,
                    help="exp72 decision-level counterfactual rollouts: per "
                         "eligible learner discard decision, probability of "
                         "cloning the table and playing --cf_k alternative "
                         "discards to the end of the deal (same wall, same "
                         "policy); the executed action's realised return minus "
                         "the alternatives' mean REPLACES its GAE advantage. "
                         "Single-deal mode only. 0 = off")
    ap.add_argument("--cf_k", type=int, default=2,
                    help="alternatives per sampled decision (a genbutsu safe "
                         "tile vs the riichi seat when one exists, the rest "
                         "random legal discards)")
    ap.add_argument("--cf_all", action="store_true",
                    help="sample every discard decision, not only those with "
                         "an opponent riichi on the table")
    ap.add_argument("--cf_slots", type=int, default=0,
                    help="concurrent branch-rollout slots per worker (0 = same "
                         "as --games_per_worker); decisions drawn while the "
                         "budget is full are not evaluated (logged as cf_skipped)")
    ap.add_argument("--cf_scale", type=float, default=1.0,
                    help="multiplier on the counterfactual advantage (return "
                         "units) before the global normalisation")
    ap.add_argument("--aux_waits_coef", type=float, default=0.0,
                    help="exp69: weight of the auxiliary BCE that predicts the three opponents' hidden waits "
                         "(3x34) from the public observation; needs a *_aux arch and --critic_feats oracle "
                         "(the oracle vector is used ONLY as the target; the policy/value never read it)")
    ap.add_argument("--oracle_hide_schedule", default=None,
                    help="exp68 oracle policy guiding (needs a *_ro arch): 'games:p,...' piecewise-linear "
                         "schedule of the probability that a rollout game HIDES the oracle planes "
                         "(0 = always visible, 1 = blind). E.g. '0:0.0,600000:1.0'. Play/eval are always blind.")
    ap.add_argument("--critic_feats", choices=["none", "profile", "hazard", "oracle"],
                    default="none",
                    help="Privileged CRITIC-ONLY features (exp11; the policy "
                         "never sees them). profile = 4-dim value-distance "
                         "profile concatenated into the value head (A1). "
                         "hazard = 9x5 per-family dynamics rows through a "
                         "shared completion-hazard head, V = sum P_y*value_y "
                         "+ residual, with a supervised BCE channel on "
                         "did-this-family-complete labels (A2).")
    ap.add_argument("--hazard_coef", type=float, default=0.5,
                    help="weight of the hazard head's BCE loss (A2 only)")
    ap.add_argument("--milestones", type=str, default="20000,80000,240000,600000")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train_device",
                    default="cuda" if torch.cuda.is_available() else "cpu",
                    help="Device for the UPDATE (and, with --gpu_infer, the "
                         "batched rollout inference server). Without "
                         "--gpu_infer rollout stays on CPU workers: batch-1 "
                         "forwards of a 1.4M net are launch-bound, so 16 CPU "
                         "processes beat one GPU; the 2026-08-22 server "
                         "batches across workers + CUDA graphs and wins for "
                         ">=10M nets (9.5x on 192x40).")
    ap.add_argument("--resume", default=None,
                    help="checkpoint to continue from; restores weights, "
                         "optimizer moments and the games counter when the "
                         "checkpoint carries them (older ones only have "
                         "weights — Adam moments then rebuild in a few iters)")
    ap.add_argument("--reset_optimizer", action="store_true",
                    help="exp106: on --resume keep the weights but discard the checkpoint's Adam "
                         "moments (warm restart) — what the exp103 widening did implicitly")
    ap.add_argument("--ron_term", type=float, default=0.0,
                    help="exp110: all-action control variate from the engine-exact immediate ron cost c(s,h,a) "
                         "(Rust VecEnv.ron_cost_info): adds sum_a pi(a|s)(-c(s,h,a)) - ratio_t (-c(s,h,a_t)) to the "
                         "PPO surrogate (zero expected gradient, cancels the deal-in noise of the sampled advantage). "
                         "Scaled by the batch advantage std like the GAE advantage; coefficient 1.0 = exact; 0 = off")
    ap.add_argument("--oracle_critic", choices=["none", "v", "q"], default="none",
                    help="exp108: SEPARATE critic network fed the 319-dim oracle vector (Rust engine only): "
                         "v = asymmetric V(s) replaces the policy's V in GAE; q = Q(s,a) gives the all-action "
                         "advantage Q(s,a) - sum_a' pi(a'|s) Q(s,a'). The policy never sees the oracle input")
    ap.add_argument("--oracle_blind", action="store_true",
                    help="exp108 control: same separate critic, oracle input zeroed")
    ap.add_argument("--oracle_lr", type=float, default=1e-4)
    ap.add_argument("--oracle_epochs", type=int, default=2, help="critic passes over each iteration's batch")
    ap.add_argument("--oracle_batch", type=int, default=4096)
    ap.add_argument("--oracle_warmup_iters", type=int, default=200,
                    help="iterations (of this run) during which the critic trains but advantages stay blind")
    ap.add_argument("--oracle_init_from_policy", action="store_true",
                    help="exp108: initialise the separate critic's trunk (stem/blocks/scalar_fc) from the policy "
                         "checkpoint so it starts with trained features (a from-scratch critic sat at EV~0 for "
                         "0.7M games on 2026-10-11); heads stay fresh, training stays separate")
    ap.add_argument("--oracle_adv_norm", choices=["self", "blind"], default="self",
                    help="exp108 Q mode: 'self' z-scores the Q advantage by its own std (its std is ~2%% of the "
                         "blind GAE std, so a 100-point action gap becomes a unit-scale push: H 0.27->0.20 in 100 "
                         "iterations on 2026-10-11); 'blind' divides by the blind GAE advantage std instead, so the "
                         "policy step per unit of true value equals the blind recipe and only the noise differs")
    ap.add_argument("--oracle_gate_margin", type=float, default=0.02,
                    help="advantages switch to the oracle critic only once its batch EV >= the policy's own "
                         "value-head EV minus this margin (and after --oracle_warmup_iters); re-checked every iteration")
    ap.add_argument("--oracle_channels", type=int, default=128)
    ap.add_argument("--oracle_blocks", type=int, default=4)
    ap.add_argument("--reset_optimizer_every", type=int, default=0,
                    help="exp107: discard the Adam moments every N games (counted from the run's first "
                         "iteration; 0 = off). Combine with --reset_optimizer for a reset at the start too")
    ap.add_argument("--fp8", action="store_true",
                    help="Matched-precision delayed-scaling Ada FP8 (SM 8.9+) for ConvFormer46/v2 rollout + update")
    ap.add_argument("--cpu_threads", type=int, default=0,
                    help="Cap CPU thread budget (torch + RAYON_NUM_THREADS); 0 = auto effective_cpus(). "
                         "Use when packing multiple training arms on one host/GPU.")
    ap.add_argument("--ckpt_every", type=int, default=25,
                    help="also snapshot every N iterations, so a restart "
                         "never loses more than that")
    ap.add_argument("--exp_dir", default=None)
    args = ap.parse_args()

    from src.agents.dnn.action_space import space_of_arch
    if args.grad_accum < 1:
        raise SystemExit("--grad_accum must be >= 1")
    if args.tf32:
        torch.set_float32_matmul_precision("high")
    if args.entropy_schedule and args.entropy_auto:
        raise SystemExit("--entropy_schedule and --entropy_auto are exclusive")
    ent_schedule = []
    if args.entropy_schedule:
        ent_schedule = sorted((int(g), float(c)) for g, c in
                              (p.split(":") for p in
                               args.entropy_schedule.split(",")))
    oracle_sched = []
    if args.oracle_hide_schedule:
        oracle_sched = sorted((int(g), float(c)) for g, c in
                              (p.split(":") for p in args.oracle_hide_schedule.split(",")))
        if not args.arch or not args.arch.endswith("_ro"):
            raise SystemExit("--oracle_hide_schedule needs a *_ro arch (v1ro encoder)")

    def oracle_hide_p(g):
        """piecewise-linear interpolation of the hide probability on the game counter"""
        if not oracle_sched:
            return 1.0
        if g <= oracle_sched[0][0]:
            return oracle_sched[0][1]
        for (g0, p0), (g1, p1) in zip(oracle_sched, oracle_sched[1:]):
            if g0 <= g <= g1:
                return p0 + (p1 - p0) * (g - g0) / max(1, g1 - g0)
        return oracle_sched[-1][1]

    # thread budget from the cgroup CPU quota, not os.cpu_count(): RunPod Secure
    # pods report the host's 48-64 cores while the cgroup allows 5-8, and rayon /
    # torch then oversubscribe them (measured 2026-09-12: 6-core rollout 5.2k ->
    # 8.2k deals/s once RAYON_NUM_THREADS matched the quota). RAYON_NUM_THREADS
    # must be set before riichi_rs builds its global pool (first VecEnv use).
    n_cpu = effective_cpus()
    if args.cpu_threads and args.cpu_threads > 0:
        n_cpu = min(n_cpu, int(args.cpu_threads))
        os.environ["RAYON_NUM_THREADS"] = str(n_cpu)
    torch.set_num_threads(max(2, n_cpu // 3))
    os.environ.setdefault("RAYON_NUM_THREADS", str(n_cpu))
    print(f"🧵 cpus={n_cpu} (os.cpu_count={os.cpu_count()}) torch threads={torch.get_num_threads()} "
          f"RAYON_NUM_THREADS={os.environ['RAYON_NUM_THREADS']}", flush=True)
    torch.manual_seed(args.seed); random.seed(args.seed)
    exp_dir_guard = None
    exp_dir = args.exp_dir or f"experiments/dnn_ppo_{time.strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(exp_dir, exist_ok=True)
    # Single-writer lock. Two trainers sharing an exp_dir race on
    # train_log.json, checkpoints AND event files — observed as duplicated
    # TensorBoard steps after a launch script was run twice.
    lock = os.path.join(exp_dir, "RUNNING.lock")
    if os.path.exists(lock):
        try:
            old = int(open(lock).read().split()[0])
            alive = os.path.exists(f"/proc/{old}")
        except Exception:
            old, alive = -1, False
        if alive:
            raise SystemExit(
                f"refusing to start: pid {old} already writes {exp_dir} "
                f"(remove {lock} if that process is gone)")
        print(f"   stale lock from pid {old} removed", flush=True)
    with open(lock, "w") as f:
        f.write(f"{os.getpid()} {time.strftime('%F %T')}\n")
    import atexit
    atexit.register(lambda: os.path.exists(lock) and os.remove(lock))

    json.dump(vars(args), open(f"{exp_dir}/config.json", "w"), indent=2)
    milestones = sorted(int(x) for x in args.milestones.split(","))

    dev = torch.device(args.train_device)
    use_cf = args.critic_feats != "none"
    if args.arch:
        from src.agents.dnn.arch_zoo import ZOO
        net = ZOO[args.arch][0]().to(dev)
        if args.aux_waits_coef > 0:
            if not getattr(net, "aux_waits", False) or args.critic_feats != "oracle":
                raise SystemExit("--aux_waits_coef needs a *_aux arch and --critic_feats oracle (targets)")
            print(f"🎯 aux waits head: coef {args.aux_waits_coef} (oracle vector = targets only)", flush=True)
        if use_cf:
            from src.agents.dnn.selfplay import CFEAT_DIM as _CFD
            cfd = getattr(net, "critic_feat_dim", 0)
            if cfd != _CFD[args.critic_feats] and not (args.aux_waits_coef > 0 and cfd == 0):
                raise SystemExit(f"--critic_feats {args.critic_feats} needs a zoo net with "
                                 f"critic_feat_dim={_CFD[args.critic_feats]} (e.g. *_oc); "
                                 f"{args.arch} has {cfd}")
            if cfd:
                print(f"🔭 critic_feats: {args.critic_feats} (dim {_CFD[args.critic_feats]}, value path only)", flush=True)
        print(f"🏗 arch: {args.arch}", flush=True)
    else:
        from src.agents.dnn.selfplay import CFEAT_DIM
        net = MahjongPolicyNet(
            channels=args.channels, blocks=args.blocks,
            critic_feat_dim=CFEAT_DIM["profile"] if args.critic_feats == "profile" else 0,
            hazard=args.critic_feats == "hazard").to(dev)
        if use_cf:
            print(f"🔭 critic_feats: {args.critic_feats}", flush=True)
    anchor = None
    if args.bc_anchor:
        from src.agents.dnn.arch_zoo import ZOO as _ZOO
        from src.agents.dnn.net import load_compatible
        anchor = _ZOO[args.arch][0]().to(dev)
        load_compatible(anchor, torch.load(args.bc_anchor,
                                           map_location=dev)["state_dict"])
        anchor.eval()
        for q in anchor.parameters():
            q.requires_grad_(False)
        print(f"⚓ BC anchor {args.bc_anchor} (coef {args.bc_kl_coef})", flush=True)
    if args.init:
        from src.agents.dnn.net import load_compatible
        skipped = load_compatible(net, torch.load(args.init,
                                                  map_location="cpu")["state_dict"])
        print(f"⚓ warm-start {args.init}"
              + (f" (fresh: {skipped})" if skipped else ""), flush=True)
    # exp116: posture_beta (v3rg nets) gets its own param group (or is frozen); every group keeps its base lr so the
    # warmup / kl_lr_target multipliers scale groups relative to their own base.
    pb = getattr(net, "posture_beta", None)
    if pb is not None and args.posture_freeze:
        pb.requires_grad_(False)
    main_params = [p_ for n_, p_ in net.named_parameters() if n_ != "posture_beta"]
    groups = [{"params": main_params, "lr": args.lr, "base_lr": args.lr}]
    if pb is not None and not args.posture_freeze:
        groups.append({"params": [pb], "lr": args.posture_lr, "base_lr": args.posture_lr})
    use_fused = bool(args.fused_adam and dev.type == "cuda"
                     and "fused" in torch.optim.Adam.__init__.__code__.co_varnames)
    opt = torch.optim.Adam(groups, lr=args.lr, **({"fused": True} if use_fused else {}))
    ocrit, oopt = None, None
    if args.oracle_critic != "none":
        if args.engine != "rust" or args.critic_feats != "none":
            raise SystemExit("--oracle_critic needs --engine rust and --critic_feats none")
        from src.agents.dnn.oracle_critic import SeparateCritic, q_advantage, explained_variance
        ocrit = SeparateCritic(args.oracle_critic, args.oracle_channels, args.oracle_blocks,
                               blind=args.oracle_blind).to(dev)
        oopt = torch.optim.Adam(ocrit.parameters(), lr=args.oracle_lr,
                                **({"fused": True} if use_fused else {}))
        print(f"🔮 separate oracle critic: mode={args.oracle_critic} blind={args.oracle_blind} "
              f"params={sum(q.numel() for q in ocrit.parameters())/1e6:.2f}M lr={args.oracle_lr} "
              f"epochs={args.oracle_epochs} warmup_iters={args.oracle_warmup_iters}", flush=True)
    n_upd = 0                      # optimizer updates, for --warmup_updates
    lr_mult = 1.0                  # exp113 --kl_lr_target controller state (saved in checkpoints)
    ent_alpha = args.entropy_coef      # live coefficient (schedule/auto laws)
    noise_sigma = args.param_noise_sigma0 if args.param_noise_kl > 0 else 0.0
    # yaku census (user 2026-11-07): cumulative style_stats "yk:*" / yakuman / kazoe counters over
    # every rollout game, carried in checkpoints so a resumed run keeps counting from its own state
    yaku_cum, yaku_since = {}, 0
    if args.param_noise_kl > 0 and args.engine != "rust":
        raise SystemExit("--param_noise_kl needs --engine rust")

    def save(tag, games, it=0):
        torch.save({"state_dict": {k: v.cpu() for k, v in net.state_dict().items()},
                    "channels": args.channels, "blocks": args.blocks,
                    "arch": args.arch, "critic_feats": args.critic_feats,
                    "games": games, "iter": it, "entropy_alpha": ent_alpha, "lr_mult": lr_mult,
                    "param_noise_sigma": noise_sigma,
                    "yaku_counts": dict(yaku_cum), "yaku_since": yaku_since,
                    "optimizer": opt.state_dict()}, f"{exp_dir}/{tag}.pt")
        if ocrit is not None:
            torch.save({"state_dict": {k: v.cpu() for k, v in ocrit.state_dict().items()},
                        "optimizer": oopt.state_dict(), "mode": args.oracle_critic, "blind": args.oracle_blind,
                        "channels": args.oracle_channels, "blocks": args.oracle_blocks, "games": games},
                       f"{exp_dir}/critic_{tag}.pt")

    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(os.path.join(exp_dir, "tensorboard"))
    # TB display names only. "win_rate" is the share of self-play games ANY
    # seat wins (1 - draw rate): a style metric, not strength — it has misled
    # twice. The JSON field keeps its old name for downstream compatibility.
    TB_TAG = {"win_rate": "decisive_rate"}

    start_games, start_iter, log = 0, 0, []
    if args.resume:
        blob = torch.load(args.resume, map_location=dev)
        widened = any(k in blob["state_dict"] and v.dim() > 0
                      and tuple(blob["state_dict"][k].shape) != tuple(v.shape)
                      for k, v in net.state_dict().items())
        if widened:
            # pre-red (272-action) checkpoint: policy head widened to the
            # 374-action space (net.load_compatible); Adam moments no longer
            # match the parameter shapes, so they restart.
            from src.agents.dnn.net import load_compatible
            load_compatible(net, blob["state_dict"])
            print("   checkpoint widened into this net (272->374 head / extra scalars / fold slot); "
                  "optimizer moments restart", flush=True)
        else:
            net.load_state_dict(blob["state_dict"])
        if args.reset_optimizer and not widened:
            print("   --reset_optimizer: Adam moments discarded (warm restart)", flush=True)
        elif "optimizer" in blob and not widened:
            opt.load_state_dict(blob["optimizer"])
            for i_, g_ in enumerate(opt.param_groups):
                lr_i = args.posture_lr if (i_ == 1 and pb is not None and not args.posture_freeze) else args.lr
                g_["lr"] = lr_i
                g_["base_lr"] = lr_i
            print(f"   optimizer moments restored (lr overridden to {args.lr})", flush=True)
        elif not widened:
            print("   (checkpoint has no optimizer state; Adam moments restart)",
                  flush=True)
        if args.fold_init_bias is not None:
            from src.agents.dnn.fold_option import FOLD_SLOT
            with torch.no_grad():
                net.head[-1].bias[FOLD_SLOT].fill_(float(args.fold_init_bias))
            print(f"   fold option: ENTER_FOLD bias set to {args.fold_init_bias}", flush=True)
        if ocrit is not None:
            cpath = os.path.join(os.path.dirname(args.resume), "critic_" + os.path.basename(args.resume))
            if args.oracle_init_from_policy and not os.path.exists(cpath):
                trunk = {k: v for k, v in net.state_dict().items() if k.startswith(("stem.", "blocks.", "scalar_fc."))}
                res = ocrit.load_state_dict(trunk, strict=False)
                print(f"   oracle critic trunk initialised from the policy ({len(trunk)} tensors; "
                      f"fresh: {len(res.missing_keys)} tensors)", flush=True)
            if os.path.exists(cpath):
                cb = torch.load(cpath, map_location=dev)
                ocrit.load_state_dict(cb["state_dict"]); oopt.load_state_dict(cb["optimizer"])
                print(f"   oracle critic restored from {cpath}", flush=True)
            else:
                print("   oracle critic starts fresh (no critic_*.pt next to the resume checkpoint)", flush=True)
        if pb is not None and args.posture_beta and "posture_beta" not in blob["state_dict"]:
            with torch.no_grad():
                pb.copy_(torch.tensor([float(x) for x in args.posture_beta.split(",")], device=pb.device))
            print(f"   posture prior initialised: beta = {pb.tolist()}" + (" (frozen)" if args.posture_freeze else
                  f" (learnable, lr {args.posture_lr})"), flush=True)
        elif pb is not None:
            print(f"   posture prior from checkpoint: beta = {[round(x, 3) for x in pb.tolist()]}"
                  + (" (frozen)" if args.posture_freeze else ""), flush=True)
        start_games = int(blob.get("games", 0))
        start_iter = int(blob.get("iter", 0))
        yaku_cum = dict(blob.get("yaku_counts") or {})
        yaku_since = int(blob.get("yaku_since", 0)) if "yaku_counts" in blob else start_games
        ent_alpha = float(blob.get("entropy_alpha", ent_alpha) or ent_alpha)
        if args.kl_lr_target > 0 and blob.get("lr_mult"):
            lr_mult = float(blob["lr_mult"])
            for g in opt.param_groups:
                g["lr"] = g.get("base_lr", args.lr) * lr_mult
            print(f"   kl_lr_target: lr multiplier restored {lr_mult:.3f}", flush=True)
        if args.param_noise_kl > 0 and blob.get("param_noise_sigma"):
            noise_sigma = float(blob["param_noise_sigma"])
        old_log = os.path.join(exp_dir, "train_log.json")
        if os.path.exists(old_log):
            try:
                log = [r for r in json.load(open(old_log))
                       if r.get("games", 0) <= start_games]
            except Exception:
                log = []
        print(f"⏩ resume from {args.resume}: {start_games} games, "
              f"{len(log)} log rows kept", flush=True)
        # replay history into TensorBoard — but only into a FRESH tb dir.
        # Chunked drivers resume into the same dir every chunk; replaying
        # there duplicates the whole curve per event file and TB renders a
        # sawtooth that "resets to 0 steps" at every chunk boundary.
        import glob as _glob
        prior_events = _glob.glob(os.path.join(exp_dir, "tensorboard", "events.*"))
        if len(prior_events) <= 1:          # just the writer's own new file
            for r in log:
                for k, v in r.items():
                    if k not in ("iter", "games", "wall_s") and isinstance(v, (int, float)):
                        writer.add_scalar(TB_TAG.get(k, k), float(v), int(r["games"]))
    else:
        save("games_0", 0)
    net.value_detach = bool(args.value_detach)
    _is_cf = any(c.__name__ in ("ConvFormer", "ConvFormer46", "ConvFormer46v2") for c in type(net).__mro__)
    if args.fp8:
        from src.agents.dnn.fast_convformer import _supports_fp8 as _sfp8
        if not _is_cf or not (args.fast_trunk or args.compile):
            raise SystemExit("--fp8 requires a ConvFormer arch with --fast_trunk or --compile")
        if not (args.bf16_rollout and args.amp_update and dev.type == "cuda"):
            raise SystemExit("--fp8 enforces matched FP8+FP8 precision: requires --bf16_rollout, --amp_update, and CUDA")
        if not _sfp8():
            raise SystemExit("--fp8 requires Ada SM 8.9+ GPU with torch._scaled_mm")
    if (args.fast_trunk or args.compile) and _is_cf:
        # bench 2026-10-31: math-preserving fast ConvFormer trunk (batched suit conv + SDPA + optional compile)
        from src.agents.dnn.fast_convformer import enable_fast_convformer, fp8_scale_tensors, refresh_fp8_scales
        enable_fast_convformer(net, compile=args.compile, fp8=args.fp8)
        if anchor is not None:
            enable_fast_convformer(anchor, compile=args.compile, fp8=False)
        print(f"🚀 fast ConvFormer trunk{' + torch.compile' if args.compile else ''}"
              f"{' + FP8 (delayed)' if args.fp8 else ''}", flush=True)
    elif args.fast_trunk or args.compile:
        from src.agents.dnn.net import enable_fast_trunk
        if not (hasattr(net, "stem") and hasattr(net, "blocks") and hasattr(net, "scalar_fc")):
            raise SystemExit("--fast_trunk/--compile need a stem + ResBlock CnnPolicy arch")
        enable_fast_trunk(net, compile=args.compile)
        print(f"🚀 fast trunk (channels-last GEMM){' + torch.compile (dynamic batch)' if args.compile else ''}"
              f"{'; bf16 rollout inference' if args.bf16_rollout else ''}", flush=True)
    use_compile_loss = bool(args.compile_loss if args.compile_loss is not None else (args.compile and dev.type == "cuda"))
    _clip_eps = float(args.clip_eps)
    if use_compile_loss:
        _ppo_terms_fn = torch.compile(_ppo_terms_core, dynamic=True)
        if dev.type == "cuda":
            _adim = int(getattr(net, "action_dim", 46))
            _dl = torch.randn(4, _adim, device=dev, requires_grad=True)
            _dv = torch.randn(4, device=dev, requires_grad=True)
            _da = torch.zeros(4, dtype=torch.long, device=dev)
            _do = torch.zeros(4, device=dev)
            _dw = torch.ones(4, device=dev)
            _p_, _v_, _e_, _k_ = _ppo_terms_fn(_dl, _dv, _da, _do, _dw, _dw, _clip_eps)
            (_p_ + _v_ - _e_).backward()
            del _dl, _dv, _da, _do, _dw, _p_, _v_, _e_, _k_
        print("⚡ compiled PPO loss helper (dynamic=True)", flush=True)
    else:
        _ppo_terms_fn = _ppo_terms_core
    _aspace = getattr(net, "action_space", None)
    _is_m46_family = _aspace in ("mortal46", "mortal83")
    cfg = dict(channels=args.channels, blocks=args.blocks, arch=args.arch,
               temperature=args.temperature, gamma=args.gamma,
               games_per_worker=args.games_per_worker,
               rollout_temps=([float(x) for x in args.rollout_temps.split(",")]
                              if args.rollout_temps else None),
               shaping=bool(args.shaping), shaping_scale=args.shaping_scale, seed=args.seed,
               critic_feats=args.critic_feats,
               gpu_infer=args.gpu_infer, gpu_infer_opponents=args.gpu_infer_opponents,
               infer_max_batch=args.infer_max_batch,
               infer_wait_ms=args.infer_wait_ms, infer_device=args.train_device,
               bf16_infer=args.bf16_infer, bf16_rollout=args.bf16_rollout,
               action_space=space_of_arch(args.arch),
               cf_p=args.cf_p, cf_k=args.cf_k, cf_only_exposed=not args.cf_all,
               cf_branch_slots=(args.cf_slots or None),
               rollout_values=bool(args.rollout_values), m46_one_forward=bool(args.m46_one_forward))
    actor, _apairs, _aex, _astream, _pending = None, None, None, None, None
    if args.async_rollout:
        if args.engine != "rust" or not _is_m46_family or dev.type != "cuda":
            raise SystemExit("--async_rollout needs --engine rust, a 46/83-slot arch and a CUDA device")
        if args.dev_p > 0 or args.param_noise_kl > 0:
            raise SystemExit("--async_rollout is exclusive with --dev_p / --param_noise_kl (per-iteration rollout state)")
        import concurrent.futures as _cf
        from types import SimpleNamespace as _NS
        from src.agents.dnn.arch_zoo import ZOO as _AZ
        actor = _AZ[args.arch][0]().to(dev)
        if (args.fast_trunk or args.compile) and any(
                c.__name__ in ("ConvFormer", "ConvFormer46", "ConvFormer46v2") for c in type(actor).__mro__):
            from src.agents.dnn.fast_convformer import enable_fast_convformer as _efc
            _efc(actor, compile=args.compile, fp8=args.fp8)
        actor.eval()
        _ln = dict(net.named_parameters()); _lb = dict(net.named_buffers())
        _apairs = ([(p_, _ln[n_]) for n_, p_ in actor.named_parameters()]
                   + [(b_, _lb[n_]) for n_, b_ in actor.named_buffers()]
                   + (list(zip(fp8_scale_tensors(actor), fp8_scale_tensors(net))) if args.fp8 else []))
        _aex = _cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix="rollout")
        _astream = torch.cuda.Stream(device=dev, priority=-1)   # rollout is the critical path: let its kernels jump the update queue

        def _a_work(seeds_, cfg_, ready_):
            with torch.cuda.stream(_astream):
                _astream.wait_event(ready_)
                t_ = time.time()
                ep_, res_ = collect_rust(actor, len(seeds_), cfg_, args.workers, seeds_, device=args.train_device)
                # collect_rust reports per-call diagnostics as function attributes; snapshot them in this
                # thread before the next call overwrites them
                view_ = _NS(**{k_: getattr(collect_rust, k_) for k_ in dir(collect_rust) if k_.startswith("last_")})
                apply_group_baseline(ep_, args.gamma)
                _astream.synchronize()
                return ep_, res_, view_, time.time() - t_

        def _a_submit(it_):
            with torch.no_grad():                      # actor <- learner, on the learner's stream
                for pa_, pl_ in _apairs:
                    pa_.copy_(pl_)
            ev_ = torch.cuda.Event(); ev_.record()
            nd_ = max(1, args.games_per_iter // args.dup_k)
            seeds_ = [6_000_000 + it_ * 9973 + d for d in range(nd_) for _ in range(args.dup_k)]
            return _aex.submit(_a_work, seeds_, dict(cfg), ev_)
        print("🔀 async rollout: actor lags the learner by one update (own thread + CUDA stream)", flush=True)
    _stream, _mbox, _lparams = None, None, None
    _srows, _slog_every = [], max(1, args.games_per_iter // max(1, args.stream_chunk_games))
    if args.stream_rollout:
        if args.async_rollout:
            raise SystemExit("--stream_rollout and --async_rollout are exclusive")
        if args.engine != "rust" or not _is_m46_family or dev.type != "cuda":
            raise SystemExit("--stream_rollout needs --engine rust, a 46/83-slot arch and a CUDA device")
        if args.dev_p > 0 or args.param_noise_kl > 0:
            raise SystemExit("--stream_rollout is exclusive with --dev_p / --param_noise_kl")
        from src.agents.dnn.arch_zoo import ZOO as _SZ
        from src.agents.dnn.stream_rollout import StreamActor, WeightMailbox
        _sactor = _SZ[args.arch][0]().to(dev)
        if (args.fast_trunk or args.compile) and any(
                c.__name__ in ("ConvFormer", "ConvFormer46", "ConvFormer46v2") for c in type(_sactor).__mro__):
            from src.agents.dnn.fast_convformer import enable_fast_convformer as _efc2
            _efc2(_sactor, compile=args.compile, fp8=args.fp8)
        _sactor.eval()
        _an = [n_ for n_, _ in _sactor.named_parameters()] + [n_ for n_, _ in _sactor.named_buffers()]
        _ln2 = [n_ for n_, _ in net.named_parameters()] + [n_ for n_, _ in net.named_buffers()]
        if _an != _ln2:
            raise SystemExit("--stream_rollout: actor/learner parameter lists differ")
        _lparams = list(net.parameters()) + list(net.buffers()) + (fp8_scale_tensors(net) if args.fp8 else [])
        _mbox = WeightMailbox(_lparams)
        _stream = StreamActor(_sactor, _mbox, lambda: dict(cfg), dup_k=args.dup_k, games_per_iter=args.games_per_iter,
                              first_iter=start_games // args.games_per_iter + 1,
                              k=max(1, args.games_per_worker) * max(1, args.workers),
                              chunk_games=args.stream_chunk_games, block_games=args.stream_block_games,
                              gamma=args.gamma, device=args.train_device, queue_size=args.stream_queue)
        print(f"🌊 stream rollout: chunks of {args.stream_chunk_games} games, weights refreshed every optimizer step",
              flush=True)
        import faulthandler as _fh, signal as _sig
        _fh.register(_sig.SIGUSR1, all_threads=True)    # `kill -USR1 <pid>` dumps every thread's stack
    if args.fp8:
        import riichi_rs as _rr_cal
        _ev_cal = cfg.get("encoder_variant") or getattr(net, "encoder_variant", "v3r")
        _env_cal = _rr_cal.VecEnv(list(range(1, 33)), 32, 0.995, False, 1.0, True, _ev_cal)
        _ps_c, _ss_c, _ms_c = [], [], []
        _p_fb, _s_fb, _m_fb = None, None, None
        for _step_c in range(40):
            if _env_cal.done():
                break
            _pc, _sc, _mc = _env_cal.observe()[:3]
            if _pc.shape[0] > 0:
                if _p_fb is None:
                    _p_fb, _s_fb, _m_fb = _pc.copy(), _sc.copy(), _mc.copy()
                if _step_c >= 8 and sum(len(x) for x in _ps_c) < 256:
                    _ps_c.append(_pc.copy()); _ss_c.append(_sc.copy()); _ms_c.append(_mc.copy())
                _acts_c = _mc.argmax(axis=1).tolist()
                _env_cal.step(_acts_c, [0.0] * len(_acts_c))
            else:
                _env_cal.step([], [])
        if _ps_c:
            _p_cal_np = np.concatenate(_ps_c, axis=0)[:256]
            _s_cal_np = np.concatenate(_ss_c, axis=0)[:256]
            _m_cal_np = np.concatenate(_ms_c, axis=0)[:256]
        else:
            _p_cal_np, _s_cal_np, _m_cal_np = _p_fb[:256], _s_fb[:256], _m_fb[:256]
        if _is_m46_family:
            from src.agents.dnn import m46_native as _m46_cal
            from src.agents.dnn.rust_rollout import _m46_first_mask as _fm_cal
            _called_c = _m46_cal.called_from_planes(_p_cal_np)
            _m_cal_np = _fm_cal(_m46_cal, _m_cal_np, _called_c, int(getattr(net, "action_dim", 46)))
        _P_cal = torch.from_numpy(_p_cal_np).to(dev).view(_p_cal_np.shape[0], -1, 34)
        _S_cal = torch.from_numpy(_s_cal_np).to(dev)
        _M_cal = torch.from_numpy(_m_cal_np).to(dev).bool()
        _nc = int(_P_cal.shape[0])
        _gen_cal = torch.Generator(device=dev).manual_seed(0)
        _cal_a0 = _M_cal.float().argmax(dim=1)
        _cal_adv0 = torch.randn(_nc, generator=_gen_cal, device=dev).clamp(-5.0, 5.0)
        _cal_ret0 = torch.randn(_nc, generator=_gen_cal, device=dev) * 5.0

        def _init_cal_loss(lg_, v_):
            _old0 = torch.log_softmax(lg_.detach().float(), 1).gather(1, _cal_a0[:, None]).squeeze(1)
            pg_, vl_, en_, _ = _ppo_terms_core(lg_, v_, _cal_a0, _old0, _cal_adv0, _cal_ret0, _clip_eps)
            return pg_ + args.value_coef * vl_ - ent_alpha * en_

        _f8_init = refresh_fp8_scales(net, _P_cal, _S_cal, _M_cal, loss_fn=_init_cal_loss,
                                      max_rows=256, ref_batch=args.batch)
        if _mbox is not None:
            _mbox.publish(_lparams)
        elif actor is not None:
            with torch.no_grad():
                for pa_, pl_ in zip(fp8_scale_tensors(actor), fp8_scale_tensors(net)):
                    pa_.copy_(pl_)
        print(f"🧮 FP8 initial scale calibration: {_f8_init}", flush=True)
        del _env_cal, _ps_c, _ss_c, _ms_c, _p_fb, _s_fb, _m_fb, _P_cal, _S_cal, _M_cal, _cal_a0, _cal_adv0, _cal_ret0
    if args.rollout_values and (args.engine != "rust" or not _is_m46_family):
        raise SystemExit("--rollout_values is wired for --engine rust with a 46/83-slot arch only (exp124)")
    shaping_sched = []
    if args.shaping_schedule:
        shaping_sched = sorted((int(g), float(c)) for g, c in (x.split(":") for x in args.shaping_schedule.split(",")))
        if not args.shaping:
            raise SystemExit("--shaping_schedule needs --shaping")

    def shaping_scale_at(g):
        if g <= shaping_sched[0][0]:
            return shaping_sched[0][1]
        for (g0, c0), (g1, c1) in zip(shaping_sched, shaping_sched[1:]):
            if g <= g1:
                return c0 + (g - g0) / max(g1 - g0, 1) * (c1 - c0)
        return shaping_sched[-1][1]
    if args.shaping:
        print(f"⚡ PBRS shaping on: Phi = -2*best_shanten (memoised), scale {args.shaping_scale}"
              + (f", schedule {args.shaping_schedule}" if shaping_sched else ""), flush=True)
    if args.cf_p > 0:
        if args.hanchan or args.hanchan_pure or args.tonpu:
            raise SystemExit("--cf_p is single-deal only (branch continuation has no match context)")
        print(f"🔀 counterfactual rollouts: p={args.cf_p} per {'discard' if args.cf_all else 'riichi-exposed discard'} "
              f"decision, k={args.cf_k} alternatives, scale {args.cf_scale}", flush=True)
    if args.league:
        cfg["league"] = json.load(open(args.league))
        cfg["league_frac"] = args.league_frac
        cfg["league_learner_seats"] = args.league_learner_seats
        cfg["league_opp_temp"] = args.league_opp_temp
        print(f"🏟 league: {len(cfg['league'])} frozen opponents, frac {args.league_frac}, "
              f"learner seats {args.league_learner_seats or 'rand 1-2'}, "
              f"opp T={'global' if args.league_opp_temp is None else args.league_opp_temp}",
              flush=True)
    cfg["houjuu_extra"] = float(args.houjuu_extra)
    cfg["oracle_feats"] = ocrit is not None
    cfg["ron_cost"] = args.ron_term > 0
    hbs_base, hbs_anneal = None, None
    if args.houjuu_by_shanten:
        hbs_base = [float(x) for x in args.houjuu_by_shanten.split(",")]
        if len(hbs_base) != 3 or args.engine != "rust":
            raise SystemExit("--houjuu_by_shanten needs 'p0,p1,p2' and --engine rust")
        if args.houjuu_shanten_anneal:
            hbs_anneal = tuple(int(x) for x in args.houjuu_shanten_anneal.split(","))
        cfg["houjuu_by_shanten"] = list(hbs_base)
        print(f"🛡 houjuu_by_shanten {hbs_base} (tenpai / 1-shanten / far), anneal {hbs_anneal}", flush=True)
    if args.style_prior:
        cfg["style_prior"] = tuple(float(x) for x in args.style_prior.split(","))
        if len(cfg["style_prior"]) != 3 or args.engine != "rust":
            raise SystemExit("--style_prior needs 'p_pure,d_max,a_max' and --engine rust")
        print(f"🎭 style prior p_pure={cfg['style_prior'][0]} d_max={cfg['style_prior'][1]} a_max={cfg['style_prior'][2]}", flush=True)
    if args.houjuu_extra and args.engine != "rust":
        raise SystemExit("--houjuu_extra is implemented on the Rust engine only")
    if args.houjuu_extra:
        print(f"🛡 houjuu_extra {args.houjuu_extra:+.2f} (normalized units) added to the dealt-in seat's reward", flush=True)
    if args.hanchan or args.hanchan_pure or args.tonpu:
        cfg["hanchan"] = True
        cfg["hanchan_pure"] = bool(args.hanchan_pure or (args.tonpu and not args.league))
        cfg["hanchan_credit"] = args.hanchan_credit
        cfg["hanchan_max_deals"] = int(args.hanchan_max_deals)
        cfg["max_winds"] = 1 if args.tonpu else 2
        if args.match_uma:
            _uma = [int(x.strip()) for x in args.match_uma.split(",")]
            if len(_uma) != 4:
                raise SystemExit("--match_uma must have 4 comma-separated integers")
            cfg["match_uma"] = _uma
        cfg["match_point_weight"] = float(args.match_point_weight)
        cfg["match_reward_scale"] = (float(args.match_reward_scale)
                                     if args.match_reward_scale is not None else None)
        cfg["sudden_death"] = bool(args.sudden_death)
        cfg["agari_yame"] = bool(args.agari_yame)
        if args.hanchan_credit == "wpure":
            # exp112: pure self-play W; an absent/missing path means the analytic rank-uma potential only
            cfg["hanchan_w_path"] = args.hanchan_w_path if (args.hanchan_w_path and os.path.exists(args.hanchan_w_path)
                                                            and "w_resid" not in os.path.basename(args.hanchan_w_path)) else None
            print(f"   wpure W: {cfg['hanchan_w_path'] or 'analytic rank-uma only (no MLP residual)'}", flush=True)
        else:
            cfg["hanchan_w_path"] = args.hanchan_w_path if args.hanchan_credit == "w" else None
        if not cfg["hanchan_pure"] and not args.league:
            raise SystemExit("--hanchan (four-seat table) needs --league; use --hanchan_pure for mirror self-play")
        _mode_lbl = "tonpu (East-only)" if args.tonpu else "hanchan"
        print(f"🀄 {_mode_lbl} mode: {'pure mirror (4 learner seats)' if cfg['hanchan_pure'] else 'exp55-D four-seat table'}, "
              f"max_winds={cfg['max_winds']}, max_deals={cfg['hanchan_max_deals']}, uma={cfg.get('match_uma', 'default')}, "
              f"pt_w={cfg['match_point_weight']}, rscale={cfg['match_reward_scale']}, "
              f"sd={cfg['sudden_death']}, ay={cfg['agari_yame']}, "
              f"per-deal credit = {args.hanchan_credit}; games_per_iter counts MATCHES", flush=True)
    if args.gpu_infer:
        print(f"🚀 gpu_infer: batched rollout inference on {args.train_device} "
              f"(max_batch {args.infer_max_batch}, wait {args.infer_wait_ms} ms)", flush=True)

    games, it, t0, next_ms = start_games, start_iter, time.time(), 0
    upd_total = 0
    while next_ms < len(milestones) and milestones[next_ms] <= start_games:
        next_ms += 1
    t_prev_it = None
    if args.fold_floor > 0:
        from src.agents.dnn.fold_option import apply_floor as _apply_floor
        _ffloor = lambda lg, e: _apply_floor(lg, e, args.fold_floor_wall)
        print(f"   fold floor: eps={args.fold_floor} until games={args.fold_floor_until or 'never'} "
              f"wall={args.fold_floor_wall}", flush=True)
    else:
        _ffloor = lambda lg, e: lg
    fold_floor_now = 0.0
    n_iter_run = 0
    next_opt_reset = (start_games + args.reset_optimizer_every) if args.reset_optimizer_every > 0 else None
    n_opt_resets = 0
    while games < args.total_games:
        it += 1
        n_iter_run += 1
        if next_opt_reset is not None and games >= next_opt_reset:
            opt.state.clear()                       # fresh Adam: moments and step counts restart (exp107 periodic warm restart)
            n_opt_resets += 1
            next_opt_reset += args.reset_optimizer_every
            print(f"   periodic warm restart #{n_opt_resets}: Adam moments discarded at games={games}", flush=True)
        t_it0 = time.time()
        iter_s = 0.0 if t_prev_it is None else t_it0 - t_prev_it     # full previous-iteration wall (incl. logging/ckpt)
        t_prev_it = t_it0
        for g_thr, coef in ent_schedule:      # step function on the counter
            if games >= g_thr:
                ent_alpha = coef
        if oracle_sched:
            cfg["oracle_hide_p"] = oracle_hide_p(games)
        if hbs_base is not None:
            hs = 1.0
            if hbs_anneal is not None:
                g0, g1 = hbs_anneal
                hs = 1.0 if games <= g0 else 0.0 if games >= g1 else 1.0 - (games - g0) / max(g1 - g0, 1)
            cfg["houjuu_by_shanten"] = [p * hs for p in hbs_base]
        fold_floor_now = (args.fold_floor if args.fold_floor > 0 and
                          (args.fold_floor_until <= 0 or games < args.fold_floor_until) else 0.0)
        cfg["fold_floor"] = fold_floor_now
        cfg["fold_floor_wall"] = args.fold_floor_wall
        cfg["fold_floor_ref"] = args.fold_floor if args.fold_floor > 0 else 0.01
        if shaping_sched:
            sc_now = shaping_scale_at(games)
            cfg["shaping_scale"] = sc_now
            cfg["shaping"] = sc_now > 0.0          # no potential calls once annealed to 0
        n_deals = max(1, args.games_per_iter // args.dup_k)
        base = 6_000_000 + it * 9973
        seeds = [base + d for d in range(n_deals) for _ in range(args.dup_k)]
        net.eval()
        t_roll0 = time.time()
        if args.dev_p > 0:
            cfg["dev_p"] = args.dev_p
            cfg["seed"] = args.seed + it
        if args.param_noise_kl > 0:
            cfg["param_noise_sigma"] = noise_sigma
            cfg["param_noise_mode"] = args.param_noise_mode
            cfg["param_noise_copies"] = args.param_noise_copies
            cfg["noise_diag"] = (it % max(args.noise_diag_every, 1) == 0)
        _cview, rollout_busy_s, _sstat = None, None, None
        if _stream is not None:
            if not _stream.is_alive():
                import riichi_rs as _rr
                _ev_var = cfg.get("encoder_variant") or getattr(net, "encoder_variant", "v3r")
                _e0 = _rr.VecEnv([1], 1, 0.995, False, 1.0, True, _ev_var)
                _p0, _s0 = _e0.observe()[:2]
                _stream.warmup(_p0.shape[1] // 34, _s0.shape[1])     # compile the actor's graphs here, not in its thread
                _stream.start()
            _item = _stream.get()
            episodes, results, _cview = _item["episodes"], _item["results"], _item["view"]
            rollout_busy_s = _item["busy_s"]
            _sstat = {"stale_at_start": _mbox.version - _item["ver_mean"], "ver_min_lag": _mbox.version - _item["ver_min"],
                      "window": _item["window"]}
        elif actor is not None:
            if _pending is None:                       # first iteration of this process: no lag yet
                import riichi_rs as _rr
                from src.agents.dnn.stream_rollout import warmup_actor as _wa
                _ev_var = cfg.get("encoder_variant") or getattr(net, "encoder_variant", "v3r")
                _p0, _s0 = _rr.VecEnv([1], 1, 0.995, False, 1.0, True, _ev_var).observe()[:2]
                _wa(actor, _astream, bool(args.bf16_rollout), _p0.shape[1] // 34, _s0.shape[1], dev)   # compile here, not in the worker
                _pending = _a_submit(it)
            episodes, results, _cview, rollout_busy_s = _pending.result()
            _pending = _a_submit(it + 1)               # runs while this iteration packs and updates
        elif args.engine == "rust":
            episodes, results = collect_rust(net, len(seeds), cfg, args.workers, seeds, device=args.train_device)
        else:
            episodes, results = collect_parallel(net, len(seeds), cfg, args.workers, seeds)
        if actor is None and _stream is None:
            apply_group_baseline(episodes, args.gamma)
        rollout_s = time.time() - t_roll0
        games += len(results)

        pk_t = [time.time()]; pk_parts = {}

        def pk(name):                       # --profile_pack: synchronised split of the pack stage
            if args.profile_pack:
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                pk_t.append(time.time()); pk_parts[name] = round(pk_t[-1] - pk_t[-2], 3)
        cat = lambda k: np.concatenate([e[k] for e in episodes])
        if episodes and episodes[0].get("planes_log") is not None:
            # wide observations arrive as the encoder's write log (98x smaller
            # over the pickle boundary); expand them straight onto the training
            # device with two scatters -- the dense tensor never exists on the
            # host, which is what OOM-killed the first attempt.
            from src.agents.dnn.mortal_obs import densify
            planes = densify([l for e in episodes for l in e["planes_log"]],
                             device=dev)
        else:
            # episodes ship planes as float16 (_package_game) or uint8 quantised by
            # PLANE_Q (collect_rust); with --uint8_pack keep uint8 on GPU (~4x faster
            # H2D & ~750MB less VRAM) and widen only the active minibatch slice
            _p_raw = torch.from_numpy(cat("planes"))
            if args.uint8_pack and _p_raw.dtype == torch.uint8:
                planes = _p_raw.to(dev)
            else:
                planes = widen_planes(_p_raw.to(dev))
        _net_u8 = bool(getattr(net, "_accepts_uint8_planes", False))

        def _p_slice(idx):
            sl = planes[idx]
            return sl if (sl.dtype != torch.uint8 or _net_u8) else widen_planes(sl)

        def _p_slice_fp(idx):
            sl = planes[idx]
            return widen_planes(sl) if sl.dtype == torch.uint8 else sl
        _anchor_u8 = bool(anchor is not None and getattr(anchor, "_accepts_uint8_planes", False))
        _p_anchor = _p_slice if _anchor_u8 else _p_slice_fp
        scal = torch.from_numpy(cat("scalars")).to(dev)
        mask = torch.from_numpy(cat("mask")).to(dev)
        acts = torch.from_numpy(cat("actions")).to(dev)
        rets = torch.from_numpy(cat("returns")).to(dev)
        old_lp = torch.from_numpy(cat("old_logprobs")).to(dev)
        dev_mask = None
        if args.dev_p > 0:
            dev_mask = old_lp < 500.0                          # collect_rust marks greedy steps with +1000
            old_lp = torch.where(dev_mask, old_lp, old_lp - 1000.0)
        cfe = torch.from_numpy(cat("cfeats")).to(dev) if use_cf else None
        ocf = torch.from_numpy(cat("cfeats")).to(dev).float() if ocrit is not None else None
        ron_full = None
        if args.ron_term > 0:
            from src.agents.dnn.oracle_features import ron_cost_full as _rcf
            ron_full = _rcf(torch.from_numpy(cat("ron_cost")).to(dev).float(), mask)      # [N,374] cost >= 0, return units
        if args.critic_feats == "hazard":
            # per-(game,seat) settled-fact label, broadcast over the episode
            hlab = torch.from_numpy(np.concatenate(
                [np.repeat(e["hlabels"][None], len(e["returns"]), 0)
                 for e in episodes])).to(dev)

        if args.drop_zero_return:
            lens = [len(e["returns"]) for e in episodes]
            nz = [bool(np.abs(e["returns"]).max() > 1e-6) for e in episodes]
            idx_keep = torch.nonzero(torch.from_numpy(np.repeat(nz, lens)).to(dev),
                                     as_tuple=True)[0]
        elif args.dev_only and dev_mask is not None:
            idx_keep = torch.nonzero(dev_mask, as_tuple=True)[0]
        else:
            idx_keep = torch.arange(len(acts), device=dev)
        n_eff = len(idx_keep)
        # stream chunks are small: split each into round(n_eff / batch) EQUAL minibatches (no dropped chunk, no
        # tiny remainder step at full lr); the synchronous path keeps its original slicing
        _mb = args.batch
        if _stream is not None:
            if n_eff == 0:
                continue
            _mb = -(-n_eff // max(1, int(round(n_eff / args.batch))))
        elif n_eff < args.batch:
            continue

        pk("concat_h2d")
        with torch.no_grad():
            probe = idx_keep[torch.randperm(n_eff, device=dev)[:2048]]
            with torch.autocast("cuda", torch.bfloat16, enabled=bool(args.fp8 and args.bf16_rollout and dev.type == "cuda")):
                lp0 = torch.log_softmax(_ffloor(net(_p_slice(probe), scal[probe], mask[probe]), fold_floor_now), 1)
            s0 = torch.where(torch.isfinite(lp0), lp0, torch.zeros_like(lp0))
            ent_before = float(-(lp0.exp() * s0).sum(1).mean())
            # V(s) for the whole batch under the SAMPLING policy
            vals_roll = (torch.from_numpy(cat("values")).to(dev).float()
                         if args.rollout_values else None)      # exp124: same weights, from the rollout forward
            if vals_roll is None or args.rollout_values_check:
                with torch.autocast("cuda", torch.bfloat16, enabled=args.bf16_rollout and dev.type == "cuda"):
                    vals = torch.cat([
                        net.forward_with_value(_p_slice(slice(i, i + 8192)), scal[i:i + 8192],
                                               mask[i:i + 8192],
                                               cfeats=cfe[i:i + 8192] if use_cf else None)[1].float()
                        for i in range(0, len(acts), 8192)])
            if vals_roll is not None:
                if args.rollout_values_check:
                    dv = (vals_roll - vals).abs()
                    print(f"   rollout_values check: max|dV| {float(dv.max()):.5f} mean {float(dv.mean()):.6f} "
                          f"(|V| mean {float(vals.abs().mean()):.4f}, n {len(vals)})", flush=True)
                vals = vals_roll
        o_stats = None
        if ocrit is not None:
            with torch.no_grad():
                ocrit.eval()
                o_out = torch.cat([ocrit(_p_slice_fp(slice(i, i + 8192)), scal[i:i + 8192], ocf[i:i + 8192]).float()
                                   for i in range(0, len(acts), 8192)])
                if args.oracle_critic == "v":
                    o_pred = o_out
                else:
                    pol_logits = torch.cat([net(_p_slice(slice(i, i + 8192)), scal[i:i + 8192], mask[i:i + 8192]).float()
                                            for i in range(0, len(acts), 8192)])
                    o_qadv, o_vpi = q_advantage(o_out, pol_logits, mask, acts)
                    o_pred = o_out.gather(1, acts[:, None]).squeeze(1)
                    del pol_logits
                o_stats = {"ev": explained_variance(o_pred[idx_keep], rets[idx_keep]),
                           "blind_ev": float(1 - (rets[idx_keep] - vals[idx_keep]).var() / (rets[idx_keep].var() + 1e-9))}
                # quality gate: a half-trained critic's advantages are unit-normalised noise that drives the
                # policy straight to target_kl (smoke 2026-10-12: KL 0.002 -> 0.04), so switch only once it is
                # at least as good a predictor as the policy's own value head
                oracle_active = (n_iter_run > args.oracle_warmup_iters
                                 and o_stats["ev"] >= o_stats["blind_ev"] - args.oracle_gate_margin)
                o_stats["active"] = int(oracle_active)
            if args.oracle_critic == "v" and oracle_active:
                vals = o_out                      # asymmetric baseline + bootstrap for GAE
        pk("probe_value")
        if args.gae_lambda is not None:
            # per-episode GAE over the SAME per-step V used elsewhere. Vectorized
            # (2026-09-08): the per-step Python loop cost ~7 s per 2048-deal
            # iteration on 182k GPU scalars — 3x the Rust rollout itself.
            lam, gam = args.gae_lambda, args.gamma
            lens = torch.tensor([len(e["returns"]) for e in episodes], device=dev, dtype=torch.long)
            E, T = len(episodes), int(lens.max())
            starts = torch.cumsum(lens, 0) - lens
            ar = torch.arange(T, device=dev)
            idx = starts[:, None] + ar[None, :]                       # [E, T] flat step index
            valid = ar[None, :] < lens[:, None]
            idx_c = idx.clamp(max=len(acts) - 1)
            rew_flat = torch.from_numpy(cat("rewards")).to(dev)
            R = torch.where(valid, rew_flat[idx_c], torch.zeros((), device=dev))
            if args.loo_in_delta:
                loo_d = torch.tensor([float(e.get("loo_d", 0.0)) for e in episodes], device=dev)
                R = R - loo_d[:, None] * valid
            V = torch.where(valid, vals[idx_c], torch.zeros((), device=dev))
            valid_next = torch.cat([valid[:, 1:], torch.zeros_like(valid[:, :1])], 1)
            V_next = torch.cat([V[:, 1:], torch.zeros_like(V[:, :1])], 1) * valid_next   # terminal V := 0
            delta = R + gam * V_next - V
            A = torch.zeros_like(delta)
            gae = torch.zeros(E, device=dev)
            for t in range(T - 1, -1, -1):
                gae = delta[:, t] + gam * lam * gae * valid_next[:, t]
                A[:, t] = gae
            adv_raw = torch.zeros_like(rets)
            adv_raw[idx[valid]] = A[valid]
        else:
            adv_raw = rets - vals
        pk("gae")
        cf_n, cf_sum, cf_best, cf_fold = 0, 0.0, 0, []
        if args.cf_p > 0:
            # exp72: replace the GAE advantage at counterfactually evaluated
            # decisions with the same-wall paired difference (return units)
            off = 0
            for e in episodes:
                n = len(e["returns"])
                for t, a in (e.get("cf_adv") or {}).items():
                    if t < n:
                        adv_raw[off + t] = args.cf_scale * a
                        cf_n += 1; cf_sum += a; cf_best += int(a >= 0)
                cf_fold.extend((e.get("cf_fold_gain") or {}).values())
                off += n
        if o_stats is not None and args.oracle_critic == "q":
            b_, q_ = adv_raw[idx_keep], o_qadv[idx_keep]
            o_stats["adv_std_ratio"] = float(q_.std() / (b_.std() + 1e-8))
            o_stats["adv_corr"] = float(torch.corrcoef(torch.stack([b_, q_]))[0, 1])
            if oracle_active:
                blind_std = float(adv_raw[idx_keep].std()) + 1e-8
                adv_raw = o_qadv
        adv_std_used = float(adv_raw[idx_keep].std()) + 1e-8
        adv = ((adv_raw - adv_raw[idx_keep].mean())
               / (adv_raw[idx_keep].std() + 1e-8))
        if (o_stats is not None and args.oracle_critic == "q" and oracle_active and args.oracle_adv_norm == "blind"):
            adv = (adv_raw - adv_raw[idx_keep].mean()) / blind_std
            o_stats["adv_scale_used"] = float(adv[idx_keep].std())
        if args.adv_clamp:
            adv = adv.clamp(-args.adv_clamp, args.adv_clamp)

        pk("adv")
        net.train()
        t_upd0 = time.time()
        pack_s = t_upd0 - t_roll0 - rollout_s      # batch packing + value forward + GAE (perf 2026-09-09)
        if args.grad_noise_probe:
            # gradient noise scale at theta_old (ratio == 1, clip inactive): |G_b|^2 for small minibatches b vs
            # the full-batch |G_N|^2 -> unbiased |G|^2 and tr(Sigma) (McCandlish et al. 2018, app. A), per loss part
            _np = [(n_, p_) for n_, p_ in net.named_parameters() if p_.requires_grad]
            params = [p_ for _, p_ in _np]
            # trunk = everything except the value head and the 46-slot policy head (slot_*)
            _tr = torch.cat([torch.full((p_.numel(),), not ("value" in n_ or "slot_" in n_), dtype=torch.bool)
                             for n_, p_ in _np]).to(dev)

            def _gvec(rows, part):
                acc = None
                for lo_ in range(0, len(rows), 4096):        # accumulate >4096 in chunks: the global-batch gradient
                    sel_ = rows[lo_:lo_ + 4096]
                    with torch.autocast("cuda", torch.bfloat16, enabled=args.amp_update and dev.type == "cuda"):
                        lg_, v_ = net.forward_with_value(_p_slice(sel_), scal[sel_], mask[sel_])
                    lp_ = torch.log_softmax(lg_.float(), 1)
                    ch_ = lp_.gather(1, acts[sel_][:, None]).squeeze(1)
                    r_ = torch.exp(ch_ - old_lp[sel_]); a_ = adv[sel_]
                    pg_ = -torch.min(r_ * a_, r_.clamp(1 - args.clip_eps, 1 + args.clip_eps) * a_).mean()
                    sf_ = torch.where(torch.isfinite(lp_), lp_, torch.zeros_like(lp_))
                    en_ = -(lp_.exp() * sf_).sum(1).mean()
                    vl_ = torch.nn.functional.mse_loss(v_.float(), rets[sel_])
                    l_ = {"total": pg_ + args.value_coef * vl_ - ent_alpha * en_, "policy": pg_ - ent_alpha * en_,
                          "value": args.value_coef * vl_}[part]
                    g_ = torch.autograd.grad(l_ * (len(sel_) / len(rows)), params, allow_unused=True)
                    g_ = torch.cat([(torch.zeros_like(p_) if x_ is None else x_).reshape(-1).float()
                                    for x_, p_ in zip(g_, params)])     # policy-only: value head unused
                    acc = g_ if acc is None else acc + g_
                return acc
            order_ = idx_keep[torch.randperm(n_eff, device=dev)]
            out_ = {"games": games, "iter": it, "n_rows": int(n_eff), "rows_per_game": n_eff / max(len(results), 1),
                    "clip_grad_norm": 1.0, "parts": {}}
            for part in ("total", "policy", "value"):
                GN = _gvec(order_, part); gn2 = float(GN.pow(2).sum())
                g4 = _gvec(order_[:4096], part)
                res_ = {"full_norm": gn2 ** 0.5, "full_norm_trunk": float(GN[_tr].norm()),
                        "b4096_norm_trunk": float(g4[_tr].norm()), "b4096_norm_heads": float(g4[~_tr].norm()), "by_b": {}}
                for b_ in (512, 1024, 2048, 4096, 8192, 16384):
                    k_ = min(n_eff // b_, 24)
                    sq = [float(_gvec(order_[j * b_:(j + 1) * b_], part).pow(2).sum()) for j in range(k_)]
                    gb2 = float(np.mean(sq)); N_ = float(n_eff)
                    G2 = (N_ * gn2 - b_ * gb2) / (N_ - b_)
                    S_ = (gb2 - gn2) / (1.0 / b_ - 1.0 / N_)
                    res_["by_b"][b_] = {"k": k_, "mean_norm": gb2 ** 0.5, "G2": G2, "trSigma": S_,
                                        "B_simple": S_ / G2 if G2 > 0 else float("inf")}
                out_["parts"][part] = res_
                print(f"   noise probe [{part}] |G_N| {res_['full_norm']:.4f} trunk {res_['full_norm_trunk']:.4f} | b4096 trunk "
                      f"{res_['b4096_norm_trunk']:.3f} heads {res_['b4096_norm_heads']:.3f} | " + "  ".join(
                    f"b={b_}: |g| {r_['mean_norm']:.3f} Bs {r_['B_simple']:.0f}" for b_, r_ in res_["by_b"].items()), flush=True)
            json.dump(out_, open(args.grad_noise_probe, "w"), indent=1)
            print(f"   grad noise probe written to {args.grad_noise_probe}; exiting", flush=True)
            sys.exit(0)
        stop, passes, kls, closs, vloss, hloss, bkls = False, 0, [], [], [], [], []
        ron_stats = {"exp": [], "samp": []}
        bkl_frac = []
        aloss, asep = [], []                  # exp69 aux waits BCE / positive-negative separation
        _ga = args.grad_accum
        for ep in range(args.ppo_epochs):
            order = idx_keep[torch.randperm(n_eff, device=dev)]
            ep_pg = torch.zeros((), device=dev)
            ep_vl = torch.zeros((), device=dev)
            ep_kl = torch.zeros((), device=dev)
            ep_bkl = torch.zeros((), device=dev)
            ep_bkl_frac = torch.zeros((), device=dev)
            ep_hz = torch.zeros((), device=dev)
            ep_aw = torch.zeros((), device=dev)
            ep_ron_exp = torch.zeros((), device=dev)
            ep_ron_samp = torch.zeros((), device=dev)
            n_steps = n_bkl = n_bkl_frac = n_hz = n_aw = n_ron = 0
            for lo in range(0, n_eff, _mb):
                sel = order[lo:lo + _mb]
                sel_len = len(sel)
                micros = (sel,) if (_ga <= 1 or sel_len <= 1) else tuple(u for u in torch.tensor_split(sel, _ga) if len(u) > 0)
                in_vwarm = (args.value_warmup and start_games == 0
                            and upd_total < args.value_warmup)
                opt.zero_grad(set_to_none=True)
                for u in micros:
                    w = len(u) / sel_len
                    with torch.autocast("cuda", torch.bfloat16,
                                        enabled=args.amp_update and dev.type == "cuda"):
                        logits, v = net.forward_with_value(
                            _p_slice(u), scal[u], mask[u],
                            cfeats=cfe[u] if use_cf else None)
                    # ratio/KL/loss math stays fp32 regardless of amp_update —
                    # only the forward matmuls run in bf16 (bench: numerically
                    # safe, matches the rollout inference server's pattern)
                    fast_loss = (ron_full is None and args.fold_floor <= 0.0 and not in_vwarm)
                    if fast_loss:
                        pg, vl, ent, kl_t = _ppo_terms_fn(
                            logits, v, acts[u], old_lp[u], adv[u], rets[u], _clip_eps)
                        loss = pg + args.value_coef * vl - ent_alpha * ent
                        if anchor is not None and args.bc_kl_coef > 0:
                            logp = torch.log_softmax(logits.float(), 1)
                            with torch.no_grad():
                                with torch.autocast(
                                        "cuda", torch.bfloat16,
                                        enabled=args.amp_update and dev.type == "cuda"):
                                    alogits, _ = anchor.forward_with_value(
                                        _p_anchor(u), scal[u], mask[u],
                                        cfeats=cfe[u] if use_cf else None)
                                alogp = torch.log_softmax(alogits.float(), 1)
                            fin = torch.isfinite(logp) & torch.isfinite(alogp)
                            diff = torch.where(fin, logp - alogp, torch.zeros_like(logp))
                            kl_rows = (logp.exp() * diff).sum(1)
                            if args.bc_kl_mask:
                                sc_ = scal[u]
                                vs_r = (sc_[:, 5:8].amax(1) > 0.5) & (sc_[:, 4] < 0.5)
                                rows_m = vs_r if args.bc_kl_mask == "riichi" else ~vs_r
                                bc_kl = (kl_rows * rows_m).sum() / rows_m.sum().clamp(min=1)
                                ep_bkl_frac = ep_bkl_frac + rows_m.float().mean().detach() * w
                                if u is micros[-1]:
                                    n_bkl_frac += 1
                            else:
                                bc_kl = kl_rows.mean()
                            loss = loss + args.bc_kl_coef * bc_kl
                            ep_bkl = ep_bkl + bc_kl.detach() * w
                            if u is micros[-1]:
                                n_bkl += 1
                    else:
                        logits, v = logits.float(), v.float()
                        logits = _ffloor(logits, fold_floor_now)         # exp105: same floored policy as the rollout
                        logp = torch.log_softmax(logits, 1)
                        chosen = logp.gather(1, acts[u][:, None]).squeeze(1)
                        lr_ = chosen - old_lp[u]
                        ratio = torch.exp(lr_)
                        a = adv[u]
                        unclipped = ratio * a
                        clipped = ratio.clamp(1 - args.clip_eps, 1 + args.clip_eps) * a
                        pg = -torch.min(unclipped, clipped).mean()
                        if ron_full is not None:
                            # exp110 control variate: analytic all-action immediate-ron term minus its sampled counterpart
                            cf_ = ron_full[u] / adv_std_used
                            exp_cost = (logp.exp() * cf_).sum(1)                                   # sum_a pi_theta(a|s) c(s,h,a)
                            samp_cost = ratio * cf_.gather(1, acts[u][:, None]).squeeze(1)         # ratio_t c(s,h,a_t)
                            pg = pg + args.ron_term * (exp_cost - samp_cost).mean()                # maximise -(exp - samp)
                            ep_ron_exp = ep_ron_exp + (exp_cost.mean().detach() * adv_std_used) * w
                            ep_ron_samp = ep_ron_samp + (samp_cost.detach().mean() * adv_std_used) * w
                            if u is micros[-1]:
                                n_ron += 1
                        safe = torch.where(torch.isfinite(logp), logp, torch.zeros_like(logp))
                        ent = -(logp.exp() * safe).sum(1).mean()
                        vl = torch.nn.functional.mse_loss(v, rets[u])
                        kl_t = ((ratio - 1.0) - lr_).mean()
                        loss = (args.value_coef * vl if in_vwarm else
                                pg + args.value_coef * vl - ent_alpha * ent)
                        if not in_vwarm and anchor is not None and args.bc_kl_coef > 0:
                            with torch.no_grad():
                                with torch.autocast(
                                        "cuda", torch.bfloat16,
                                        enabled=args.amp_update and dev.type == "cuda"):
                                    alogits, _ = anchor.forward_with_value(
                                        _p_anchor(u), scal[u], mask[u],
                                        cfeats=cfe[u] if use_cf else None)
                                alogp = torch.log_softmax(alogits.float(), 1)
                            # sanitize BEFORE the multiply: where() keeps the un-taken
                            # branch in the graph, so (-inf)-(-inf)=nan on masked slots
                            # poisons the BACKWARD even though the forward is finite
                            fin = torch.isfinite(logp) & torch.isfinite(alogp)
                            diff = torch.where(fin, logp - alogp, torch.zeros_like(logp))
                            kl_rows = (logp.exp() * diff).sum(1)
                            if args.bc_kl_mask:
                                # scalars[4] = own riichi flag, [5:8] = opponents' (encoder v1/v3 layouts agree)
                                sc_ = scal[u]
                                vs_r = (sc_[:, 5:8].amax(1) > 0.5) & (sc_[:, 4] < 0.5)
                                rows_m = vs_r if args.bc_kl_mask == "riichi" else ~vs_r
                                bc_kl = (kl_rows * rows_m).sum() / rows_m.sum().clamp(min=1)
                                ep_bkl_frac = ep_bkl_frac + rows_m.float().mean().detach() * w
                                if u is micros[-1]:
                                    n_bkl_frac += 1
                            else:
                                bc_kl = kl_rows.mean()
                            loss = loss + args.bc_kl_coef * bc_kl
                            ep_bkl = ep_bkl + bc_kl.detach() * w
                            if u is micros[-1]:
                                n_bkl += 1
                    if args.critic_feats == "hazard":
                        # supervised channel: completion is settled fact, so this
                        # loss is exempt from the on-policy/reuse constraints
                        hz = torch.nn.functional.binary_cross_entropy_with_logits(
                            net.hazard_head(cfe[u]), hlab[u])
                        loss = loss + args.hazard_coef * hz
                        ep_hz = ep_hz + hz.detach() * w
                        if u is micros[-1]:
                            n_hz += 1
                    if args.aux_waits_coef > 0:
                        # exp69: supervised "read the river" channel — predict the
                        # opponents' hidden waits (engine fact) from the public obs
                        tgt = cfe[u][:, 111:213]
                        # waits are sparse (a few 1s in 102 slots): without a positive
                        # weight the head collapses to all-zeros (smoke: BCE 0.01, sep 0)
                        n_pos = tgt.sum().clamp(min=1.0)
                        pw = ((tgt.numel() - n_pos) / n_pos).clamp(1.0, 50.0)
                        with torch.autocast("cuda", enabled=False):
                            alog = net.aux_waits_logits(_p_slice_fp(u), scal[u]).float()
                            aw = torch.nn.functional.binary_cross_entropy_with_logits(alog, tgt, pos_weight=pw)
                        loss = loss + args.aux_waits_coef * aw
                        ep_aw = ep_aw + aw.detach() * w
                        if u is micros[-1]:
                            n_aw += 1
                        with torch.no_grad():
                            pr = torch.sigmoid(alog)
                            pos, neg = tgt > 0.5, tgt <= 0.5
                            if bool(pos.any()) and bool(neg.any()):
                                asep.append(float(pr[pos].mean() - pr[neg].mean()))
                    (loss * w if w != 1.0 else loss).backward()
                    ep_pg = ep_pg + pg.detach() * w
                    ep_vl = ep_vl + vl.detach() * w
                    ep_kl = ep_kl + kl_t.detach() * w
                n_steps += 1
                if in_vwarm:
                    # value-only means value-HEAD-only: the head shares the
                    # trunk, and pure value gradients remodel it against the
                    # policy with nothing pushing back (measured: warmup v1
                    # gave iter-1 KL 0.0456, WORSE than no warmup)
                    for pname, prm in net.named_parameters():
                        if "value" not in pname and prm.grad is not None:
                            prm.grad = None
                upd_total += 1
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                if args.warmup_updates:
                    n_upd += 1
                    scale = min(1.0, n_upd / args.warmup_updates)
                    for g in opt.param_groups:
                        g["lr"] = g.get("base_lr", args.lr) * scale
                opt.step()
                if _mbox is not None:
                    _mbox.publish(_lparams)             # stream: the actor picks these weights up next round
            passes += 1
            # single host sync per epoch for all accumulated scalars
            _den = max(n_steps, 1)
            kl = float(ep_kl / _den); kls.append(kl)
            closs.append(float(ep_pg / _den))
            vloss.append(float(ep_vl / _den))
            if n_bkl:
                bkls.append(float(ep_bkl / n_bkl))
            if n_bkl_frac:
                bkl_frac.append(float(ep_bkl_frac / n_bkl_frac))
            if n_hz:
                hloss.append(float(ep_hz / n_hz))
            if n_aw:
                aloss.append(float(ep_aw / n_aw))
            if n_ron:
                ron_stats["exp"].append(float(ep_ron_exp / n_ron))
                ron_stats["samp"].append(float(ep_ron_samp / n_ron))
            if kl > args.target_kl:
                stop = True
            if stop:
                break

        if args.fp8 and n_eff > 0 and (_stream is None or (it % _slog_every == 0)):
            _cal_idx = order[:min(256, n_eff)]
            _cal_acts, _cal_old, _cal_adv, _cal_ret = acts[_cal_idx], old_lp[_cal_idx], adv[_cal_idx], rets[_cal_idx]

            def _cal_loss_fn(lg_, v_):
                pg_, vl_, en_, _ = _ppo_terms_core(lg_, v_, _cal_acts, _cal_old, _cal_adv, _cal_ret, _clip_eps)
                return pg_ + args.value_coef * vl_ - ent_alpha * en_

            refresh_fp8_scales(net, _p_slice(_cal_idx), scal[_cal_idx], mask[_cal_idx],
                               loss_fn=_cal_loss_fn, max_rows=256, ref_batch=_mb)
            if _mbox is not None:
                _mbox.publish(_lparams)

        if ocrit is not None:
            ocrit.train()
            o_loss_sum = torch.zeros((), device=dev); o_steps = 0
            for _ep in range(args.oracle_epochs):
                order = idx_keep[torch.randperm(n_eff, device=dev)]
                for lo in range(0, n_eff, args.oracle_batch):
                    sel = order[lo:lo + args.oracle_batch]
                    with torch.autocast("cuda", torch.bfloat16, enabled=args.amp_update and dev.type == "cuda"):
                        out = ocrit(_p_slice_fp(sel), scal[sel], ocf[sel])
                    out = out.float()
                    pred = out if args.oracle_critic == "v" else out.gather(1, acts[sel][:, None]).squeeze(1)
                    oloss = torch.nn.functional.mse_loss(pred, rets[sel])
                    oopt.zero_grad(set_to_none=True); oloss.backward()
                    torch.nn.utils.clip_grad_norm_(ocrit.parameters(), 1.0); oopt.step()
                    o_loss_sum = o_loss_sum + oloss.detach(); o_steps += 1
            ocrit.eval(); o_stats["loss"] = float(o_loss_sum / max(o_steps, 1))
        with torch.no_grad():
            net.eval()
            with torch.autocast("cuda", torch.bfloat16, enabled=bool(args.fp8 and args.bf16_rollout and dev.type == "cuda")):
                lp1 = torch.log_softmax(_ffloor(net(_p_slice(probe), scal[probe], mask[probe]), fold_floor_now), 1)
            s1 = torch.where(torch.isfinite(lp1), lp1, torch.zeros_like(lp1))
            ent_after = float(-(lp1.exp() * s1).sum(1).mean())
            fin01 = torch.isfinite(lp0) & torch.isfinite(lp1)
            probe_kl = float((lp0.exp() * torch.where(fin01, lp0 - lp1, torch.zeros_like(lp0))).sum(1).mean())
            ev = float(1 - (rets[idx_keep] - vals[idx_keep]).var()
                       / (rets[idx_keep].var() + 1e-9))
            ret_std = float(rets[idx_keep].std())
            v_mean = float(vals[idx_keep].mean())
            v_std = float(vals[idx_keep].std())
        if args.entropy_auto and args.entropy_floor_schedule:
            knots = sorted((int(g), float(v)) for g, v in
                           (p.split(":") for p in args.entropy_floor_schedule.split(",")))
            t = games
            lo = max((k for k in knots if k[0] <= t), default=knots[0])
            hi = min((k for k in knots if k[0] > t), default=None)
            if hi is None:
                args.entropy_floor = lo[1]
            else:
                w = (t - lo[0]) / max(hi[0] - lo[0], 1)
                args.entropy_floor = lo[1] + w * (hi[1] - lo[1])
        if args.entropy_auto:
            # dual ascent on the constraint H >= floor: decay while safe,
            # rise when the floor approaches; the trajectory is emergent
            import math
            ent_alpha = min(0.1, max(1e-5, ent_alpha * math.exp(
                args.entropy_dual_lr * (args.entropy_floor - ent_after)
                / max(args.entropy_floor, 1e-6))))

        # NOTE: this is the DECISIVE-GAME rate (a hand ended in ron/tsumo by
        # anyone) = 1 - draw rate. It is NOT a per-agent win rate: all four
        # seats share these weights, so a per-agent figure is roughly this
        # divided by four (measured: 77.5% decisive <-> 19.4% per seat).
        # Ceiling is 100%, not 25%. It tracks how fast the shared policy
        # completes hands, i.e. tile efficiency — competitive strength only
        # comes from the arena, where different policies actually meet.
        update_s = time.time() - t_upd0
        win = sum(1 for r in results if "荣和" in r or "自摸" in r) / max(len(results), 1)
        collector = _cview if _cview is not None else (collect_rust if args.engine == "rust" else collect_parallel)
        hz = getattr(collector, "last_hanchan", None)
        if hz:
            with open(f"{exp_dir}/hanchan_stats.jsonl", "a") as f:
                f.write(json.dumps({"iter": it, "games": games, "roles": hz})
                        + "\n")
            for role, v in hz.items():
                writer.add_scalar(f"hanchan/uma_{role}", v["mean_uma"], games)
        lg = getattr(collector, "last_league", None)
        if lg:
            # rollout ratings (exp46-C rev3): learner-vs-pool point-share per
            # opponent, one jsonl row per iteration; chunk drivers aggregate
            # these to pick the next pool (strongest = lowest learner_share)
            with open(f"{exp_dir}/league_stats.jsonl", "a") as f:
                f.write(json.dumps({"iter": it, "games": games, "vs": lg}) + "\n")
        el = time.time() - t0
        row = {"iter": it, "games": games, "wall_s": round(el, 1),
               "rollout_s": round(rollout_s, 1), "update_s": round(update_s, 1),
               **({"rollout_busy_s": round(rollout_busy_s, 2)} if rollout_busy_s is not None else {}),
               **({"stream/stale_at_start": round(_sstat["stale_at_start"], 2),
                   "stream/stale_mean": round(_sstat["stale_at_start"] + (int(np.ceil(n_eff / _mb)) - 1) / 2, 2),
                   "stream/stale_max": _sstat["ver_min_lag"] + int(np.ceil(n_eff / _mb)) - 1,
                   "stream/steps": int(np.ceil(n_eff / _mb)), "stream/window_rounds": _sstat["window"]}
                  if _sstat is not None else {}),
               "pack_s": round(pack_s, 2), "iter_s": round(iter_s, 2),
               **({"pack_parts": pk_parts, "pack_pre": round(pk_t[0] - t_roll0 - rollout_s, 3)} if args.profile_pack else {}),
               "pg_loss": float(np.mean(closs)), "value_loss": float(np.mean(vloss)),
               "entropy_before": ent_before, "entropy": ent_after, "probe_kl": probe_kl, "lr_mult": lr_mult,
               **({f"posture_beta{i}": round(float(x), 4) for i, x in enumerate(pb.tolist())} if pb is not None else {}),
               "approx_kl": kls[-1] if kls else 0.0, "ppo_passes": passes,
               "explained_var": ev, "win_rate": win,
               "oracle_hide_p": cfg.get("oracle_hide_p"),
               # value-scale context (user 2026-08-30): value_loss is MSE in
               # squared normalized-reward units — read it against ret_std;
               # v_std/ret_std is the critic's conservatism ratio
               "value/ret_std": ret_std, "value/v_mean": v_mean,
               "value/v_std": v_std,
               "bc_kl": float(np.mean(bkls)) if bkls else None,
               "bc_kl_rows_frac": float(np.mean(bkl_frac)) if bkl_frac else None,
               "entropy_coef": ent_alpha,
               "n_effective": n_eff, "n_raw": int(len(acts))}
        if args.shaping:
            row["shaping_scale"] = float(cfg.get("shaping_scale", args.shaping_scale)) if cfg.get("shaping") else 0.0
            if cfg.get("houjuu_by_shanten"):
                row["houjuu_far_penalty"] = float(cfg["houjuu_by_shanten"][2])
        if args.cf_p > 0:
            row["cf_n"] = cf_n
            row["cf_adv_mean"] = cf_sum / max(cf_n, 1)
            row["cf_exec_best_frac"] = cf_best / max(cf_n, 1)
            row["cf_fold_n"] = len(cf_fold)
            # mean (genbutsu continuation - executed continuation): the
            # direct, same-wall estimate of what folding was worth here
            row["cf_fold_gain_mean"] = float(np.mean(cf_fold)) if cf_fold else 0.0
            row["cf_skipped"] = int(getattr(collector, "last_cf_skipped", 0))
        _dv = getattr(collector, "last_dev", None)
        if args.dev_p > 0 and _dv:
            row["dev_frac"] = _dv["n_dev"] / max(_dv["n_multi"], 1)
            row["dev_steps"] = int(_dv["n_dev"])
            if dev_mask is not None and dev_mask.any():
                row["dev_adv_std"] = float(adv_raw[dev_mask].std())
        if ron_full is not None:
            ex_rows = (ron_full[idx_keep] > 0).any(1)
            row["ron/frac_rows"] = float(ex_rows.float().mean())
            row["ron/mean_cost_taken"] = float(ron_full[idx_keep].gather(1, acts[idx_keep][:, None]).mean())
            row["ron/expected_cost_pi"] = float(np.mean(ron_stats["exp"])) if ron_stats["exp"] else 0.0
            row["ron/sampled_cost"] = float(np.mean(ron_stats["samp"])) if ron_stats["samp"] else 0.0
            for k_ in ("ron/frac_rows", "ron/mean_cost_taken", "ron/expected_cost_pi", "ron/sampled_cost"):
                writer.add_scalar(k_, row[k_], games)
        if o_stats is not None:
            for k_, v_ in o_stats.items():
                row[f"oracle/{k_}"] = v_
                writer.add_scalar(f"oracle/{k_}", v_, games)
        _wp = getattr(collector, "last_wpure", None)
        if _wp:
            # exp112: pure-W credit diagnostics (points), per iteration
            row["wpure/mean_abs_credit_pts"] = float(_wp["mean_abs_credit_pts"]); row["wpure/paid"] = int(_wp["paid"]); row["wpure/rolled"] = int(_wp["rolled"])
            writer.add_scalar("wpure/mean_abs_credit_pts", row["wpure/mean_abs_credit_pts"], games)
        _m4 = getattr(collector, "last_m46", None)
        if _m4:
            # exp124 46-slot space: share of decisions that needed a second (riichi / kan select) query
            row["m46_second_rate"] = float(_m4["second_rate"])
            writer.add_scalar("m46/second_rate", row["m46_second_rate"], games)
        _fd = getattr(collector, "last_fold", None)
        if _fd:
            # exp103 fold option: how often ENTER_FOLD was legal and taken this iteration
            row["fold_enter_rate"] = float(_fd["enter_rate"])
            row["fold_enter_n"] = int(_fd["n_enter"])
            row["fold_eligible_frac"] = _fd["n_eligible"] / max(_fd["n_rows"], 1)
            if "floor" in _fd:
                # exp105: floor in force this iteration, and what the UNfloored policy does by itself
                row["fold_floor"] = float(_fd["floor"])
                row["fold_raw_above_frac"] = float(_fd["raw_above_frac"])
                row["fold_raw_p_mean"] = float(_fd["raw_p_mean"])
        _nz = getattr(collector, "last_noise", None)
        if args.param_noise_kl > 0 and _nz:
            row["noise_sigma"] = noise_sigma
            row["noise_kl"] = float(_nz["kl"]); row["noise_greedy_change"] = float(_nz["greedy_change"])
            for k in ("diag_corr", "diag_exposed_far_rate", "diag_n", "diag_between_var", "diag_within_group_var",
                      "lean_clean", "lean_noisy_mean", "lean_spread", "lean_states"):
                if k in _nz:
                    row["noise_" + k] = float(_nz[k])
            # Plappert-style adaptation: keep KL(clean || noisy) at the target
            noise_sigma = noise_sigma / args.param_noise_adapt if _nz["kl"] > args.param_noise_kl else noise_sigma * args.param_noise_adapt
            noise_sigma = float(min(max(noise_sigma, 1e-3), 30.0))
        if hloss:
            row["hazard_bce"] = float(np.mean(hloss))
        if aloss:
            row["aux_bce"] = float(np.mean(aloss))
            row["aux_sep"] = float(np.mean(asep)) if asep else 0.0
        _do_log = True
        if _stream is not None:
            # stream: one log row per games_per_iter games (numeric fields averaged over the chunks) -- logging
            # every 64-game chunk made the json rewrite quadratic (158 -> 201 ms/iter over 6400 chunks)
            _srows.append(row)
            _do_log = len(_srows) >= _slog_every
            if _do_log:
                _num = [k_ for k_, v_ in row.items() if k_ not in ("iter", "games", "wall_s")
                        and all(isinstance(r_.get(k_), (int, float)) and not isinstance(r_.get(k_), bool) for r_ in _srows)]
                row = {**row, **{k_: float(np.mean([r_[k_] for r_ in _srows])) for k_ in _num}, "stream/chunks": len(_srows)}
                _srows = []
        if _do_log:
            log.append(row)
        if args.kl_lr_target > 0:          # exp113: next iteration's lr from this iteration's clean probe KL
            if probe_kl > 1.5 * args.kl_lr_target:
                lr_mult = max(lr_mult / 1.5, 0.01)
            elif probe_kl < args.kl_lr_target / 1.5:
                lr_mult = min(lr_mult * 1.5, 1.0)
            for g in opt.param_groups:
                g["lr"] = g.get("base_lr", args.lr) * lr_mult
        if _do_log:
            for k, v in row.items():
                if k not in ("iter", "games", "wall_s") and isinstance(v, (int, float)):
                    writer.add_scalar(TB_TAG.get(k, k), float(v), games)
            from src.agents.dnn.style_stats import summarize as _style_sum
            _sty = getattr(collector, "last_style", None)
            if _sty:
                for k, v in _style_sum(_sty).items():
                    if k != "games":
                        writer.add_scalar(f"style/{k}", float(v), games)
                for k, v in _sty.items():
                    if k.startswith("yk:") or k in ("yakuman", "yakuman_units", "kazoe"):
                        yaku_cum[k] = yaku_cum.get(k, 0) + int(v)
                writer.add_scalar("yaku/yakuman_cum", yaku_cum.get("yakuman", 0), games)
                writer.add_scalar("yaku/kazoe_cum", yaku_cum.get("kazoe", 0), games)
                write_yaku_counts(exp_dir, games, yaku_since, yaku_cum)   # every logged iteration (a few KB; an
                                                                          # it-modulo gate can miss stream log phases)
            writer.add_scalar("games_per_sec",
                              (games - start_games) / max(el, 1e-9), games)
            writer.flush()
            if it % 5 == 0 or it == 1 or _stream is not None:
                print(f"[{it:4d}] games={games:7d} {el/60:6.1f}min "
                      f"{(games-start_games)/max(el,1):5.1f}局/s pg={row['pg_loss']:+.4f} "
                      f"H={ent_before:.3f}->{ent_after:.3f} win={win:.1%} "
                      f"kl={row['approx_kl']:.4f} passes={passes} EV={ev:+.3f} "
                      f"eff={n_eff}/{len(acts)}", flush=True)
                _write_json_atomic(f"{exp_dir}/train_log.json", log, indent=1)

        if args.entropy_abort is not None and ent_after < args.entropy_abort:
            save("entropy_abort", games, it)
            print(f"🛑 entropy {ent_after:.3f} < abort {args.entropy_abort}; "
                  f"snapshot saved, stopping", flush=True)
            break

        if args.ckpt_every and it % args.ckpt_every == 0:
            save("latest", games, it)

        while next_ms < len(milestones) and games >= milestones[next_ms]:
            save(f"games_{milestones[next_ms]}", games, it)
            print(f"📌 milestone {milestones[next_ms]} (actual {games})", flush=True)
            next_ms += 1

    save("games_final", games, it)
    write_yaku_counts(exp_dir, games, yaku_since, yaku_cum)
    _write_json_atomic(f"{exp_dir}/train_log.json", log, indent=1)
    if _stream is not None:
        _stream.stop(); _stream.join(timeout=30)
    if _aex is not None:
        _aex.shutdown(wait=True)                    # the speculative next rollout is discarded
    writer.close()
    print(f"✅ {games} games in {(time.time()-t0)/60:.1f} min -> {exp_dir}")


if __name__ == "__main__":
    main()
