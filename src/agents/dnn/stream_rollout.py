"""Streaming actor-learner rollout for the 46-slot Rust path (perf 2026-11-03).

A background actor thread keeps K concurrent games running on its own (high-priority) CUDA stream and
refreshes its policy weights from the learner after every optimizer step, so the data the learner
consumes is only a few optimizer steps old (synchronous PPO with one epoch over a 2048-game batch is
on average ~16 steps stale; the one-iteration-lag async mode ~48). Finished games are released only as
complete deal groups (all dup_k replicas of a seed: the leave-one-out group baseline needs them all)
and handed over in chunks of `chunk_games` through a bounded queue (backpressure bounds the lag).

Pieces:
  WeightMailbox  learner -> actor weights through two ping-pong buffers; ordering is enforced on the GPU
                 with CUDA events (no host sync): the learner's write of a buffer waits for the actor's
                 last read of it, the actor's read waits for the learner's write.
  StreamActor    the thread: VecEnv blocks over the same seed sequence as the synchronous trainer
                 (iteration j -> 6_000_000 + j*9973 + deal, dup_k replicas), the shared 46-slot round
                 (rust_rollout._m46_round), incremental episode rewrite over a pruned window of rounds,
                 per-row actor weight version (e["actor_ver"]).
"""
from __future__ import annotations

import queue
import threading
import time
from types import SimpleNamespace
from typing import Callable, List, Optional

import numpy as np
import torch

from src.agents.dnn.parallel_rollout import apply_group_baseline
from src.agents.dnn.rust_rollout import _m46_round, _rewrite_m46, _M46_SLOT_BITS
from src.agents.dnn.style_stats import add_game, new_agg


def warmup_actor(actor, stream, bf16: bool, n_planes: int, n_scalars: int, dev, sizes=(1, 2, 3, 16, 64, 1024)):
    """Build every compiled graph a background actor can need, in the MAIN thread: torch.compile is not
    thread-safe and dynamic=True still specialises batch sizes 0/1, so a 1-row round at a block tail would
    compile inside the actor thread while the learner may be compiling too (an intermittent hang, 2026-11-03)."""
    dim = int(getattr(actor, "action_dim", 46))
    accepts_u8 = bool(getattr(actor, "_accepts_uint8_planes", False))
    amp = torch.autocast("cuda", torch.bfloat16, enabled=bf16)
    with torch.cuda.stream(stream), torch.no_grad(), amp:
        for n in sizes:
            if accepts_u8:
                P = torch.randint(0, 21, (n, n_planes, 34), dtype=torch.uint8, device=dev)
            else:
                P = torch.rand(n, n_planes, 34, device=dev)
            S = torch.rand(n, n_scalars, device=dev)
            M = torch.ones(n, dim, dtype=torch.bool, device=dev)
            actor.forward_with_value(P, S, M)
            actor(P, S, M)
    stream.synchronize()


class WeightMailbox:
    def __init__(self, learner_params: List[torch.Tensor]):
        self.bufs = [[p.detach().clone() for p in learner_params] for _ in range(2)]
        self.ev_written = [torch.cuda.Event(), torch.cuda.Event()]
        self.ev_read = [torch.cuda.Event(), torch.cuda.Event()]
        self.lock = threading.Lock()
        self.version = 0          # number of publishes (= learner optimizer steps since start)
        self.latest = 0           # buffer holding `version`
        torch.cuda.current_stream().synchronize()

    def publish(self, learner_params: List[torch.Tensor]) -> int:
        """Learner thread, after opt.step(), on the learner's current stream."""
        with self.lock:
            b = 1 - self.latest
            s = torch.cuda.current_stream()
            s.wait_event(self.ev_read[b])              # the actor's last read of this buffer is done
            with torch.no_grad():
                torch._foreach_copy_(self.bufs[b], [p.detach() for p in learner_params])
            self.ev_written[b].record(s)
            self.latest = b
            self.version += 1
            return self.version

    def pull(self, actor_params: List[torch.Tensor], stream: torch.cuda.Stream, have: int) -> int:
        """Actor thread: copy the newest weights into the actor (on `stream`) if newer than `have`."""
        with self.lock:
            if self.version == have:
                return have
            b, v = self.latest, self.version
            stream.wait_event(self.ev_written[b])
            with torch.cuda.stream(stream), torch.no_grad():
                torch._foreach_copy_(actor_params, self.bufs[b])
            self.ev_read[b].record(stream)
            return v


class StreamActor(threading.Thread):
    """Produces dicts {episodes, results, view, n_games, busy_s, ver_min, ver_mean} on `out_q`."""

    def __init__(self, actor, mailbox: WeightMailbox, cfg_fn: Callable[[], dict], *, dup_k: int,
                 games_per_iter: int, first_iter: int, k: int, chunk_games: int, block_games: int,
                 gamma: float, device: str = "cuda", queue_size: int = 2):
        super().__init__(daemon=True, name="stream-actor")
        if chunk_games % dup_k:
            raise ValueError(f"chunk_games {chunk_games} must be a multiple of dup_k {dup_k}")
        if block_games % games_per_iter:
            raise ValueError(f"block_games {block_games} must be a multiple of games_per_iter {games_per_iter}")
        self.actor, self.mb, self.cfg_fn = actor, mailbox, cfg_fn
        self.dup_k, self.gpi, self.next_iter = dup_k, games_per_iter, first_iter
        self.k, self.chunk_games, self.block_games, self.gamma = k, chunk_games, block_games, gamma
        self.dev = torch.device(device)
        self.stream = torch.cuda.Stream(device=self.dev, priority=-1)
        self.out_q: "queue.Queue" = queue.Queue(maxsize=queue_size)
        self.stop_ev = threading.Event()
        from src.agents.dnn.fast_convformer import fp8_scale_tensors
        self.params = [p for p in actor.parameters()] + [b for b in actor.buffers()] + fp8_scale_tensors(actor)
        self.ver = -1

    # --- seeds: identical to the synchronous trainer's per-iteration formula ---
    def _block_seeds(self) -> List[int]:
        n_deals = max(1, self.gpi // self.dup_k)
        seeds = []
        for _ in range(self.block_games // self.gpi):
            base = 6_000_000 + self.next_iter * 9973
            seeds += [base + d for d in range(n_deals) for _ in range(self.dup_k)]
            self.next_iter += 1
        return seeds

    def _put(self, item) -> bool:
        while not self.stop_ev.is_set():
            try:
                self.out_q.put(item, timeout=0.5)
                return True
            except queue.Full:
                continue
        return False

    def warmup(self, n_planes: int, n_scalars: int):
        """Call from the MAIN thread before start() (see warmup_actor)."""
        warmup_actor(self.actor, self.stream, bool(self.cfg_fn().get("bf16_rollout")), n_planes, n_scalars, self.dev)

    def stop(self):
        self.stop_ev.set()

    def get(self):
        item = self.out_q.get()
        if isinstance(item, BaseException):
            raise RuntimeError("stream actor crashed") from item
        return item

    def run(self):
        try:
            with torch.cuda.stream(self.stream):
                while not self.stop_ev.is_set():
                    self._run_block()
        except BaseException as exc:          # surface in the learner thread
            import traceback
            traceback.print_exc()
            self._put(exc)

    def _run_block(self):
        import riichi_rs
        from src.agents.dnn import m46_native as _m46
        cfg = self.cfg_fn()
        seeds = self._block_seeds()
        k = self.k
        if k >= (1 << _M46_SLOT_BITS):
            raise SystemExit(f"stream: {k} table slots exceed the {_M46_SLOT_BITS}-bit row key")
        env = riichi_rs.VecEnv([int(s) for s in seeds], k, float(cfg.get("gamma", 0.995)),
                               bool(cfg.get("shaping", False)), float(cfg.get("shaping_scale", 1.0)),
                               True, "v3r", hanchan=False, max_deals=24,
                               houjuu_extra=float(cfg.get("houjuu_extra", 0.0) or 0.0),
                               seat_styles=None, houjuu_by_shanten=cfg.get("houjuu_by_shanten"))
        temperature = float(cfg.get("temperature", 1.0))
        q = float(riichi_rs.PLANE_Q)
        accepts_u8 = bool(getattr(self.actor, "_accepts_uint8_planes", False))
        dim = int(getattr(self.actor, "action_dim", 46))
        m46 = {"mod": _m46, "rounds": [], "values": bool(cfg.get("rollout_values")), "n_rows": 0, "n_fu": 0,
               "one_fwd": bool(cfg.get("m46_one_forward")), "gen": np.zeros(k, dtype=np.int64),
               "track_ver": True, "ver": 0, "dim": dim}
        r_base = 0                                   # global round id of m46["rounds"][0]
        slot_r0 = np.zeros(k, dtype=np.int64)        # round where each slot's current game first acted
        slot_seen = np.full(k, -1, dtype=np.int64)   # gen whose start was recorded
        pending: dict = {}                           # seed -> finished games (waiting for all replicas)
        ready: list = []                             # complete deal groups, round-ordered
        t_busy = time.time()
        amp = torch.autocast("cuda", torch.bfloat16, enabled=bool(cfg.get("bf16_rollout")))
        with torch.no_grad(), amp:
            while not env.done() and not self.stop_ev.is_set():
                self.ver = self.mb.pull(self.params, self.stream, self.ver)
                m46["ver"] = self.ver
                planes, scalars, mask, seats, gids = env.observe()
                n = planes.shape[0]
                if n > 0:
                    g = np.asarray(gids, dtype=np.int64)
                    rid = r_base + len(m46["rounds"])
                    new = slot_seen[g] != m46["gen"][g]
                    if new.any():
                        ss = g[new]
                        slot_r0[ss] = rid
                        slot_seen[ss] = m46["gen"][ss]
                    P = torch.from_numpy(planes).to(self.dev).view(n, -1, 34)
                    if not accepts_u8:
                        P = P.float().div_(q)
                    S = torch.from_numpy(scalars).to(self.dev)
                    acts, lps = _m46_round(self.actor, planes, mask, seats, gids, P, S, m46, temperature, self.dev)
                    env.step(acts.tolist(), lps.tolist())
                else:
                    env.step([], [])
                for gm in env.drain_finished():
                    s = int(gm["slot"])
                    gm["m46_gen"] = int(m46["gen"][s]); m46["gen"][s] += 1
                    gm["m46_r0"] = int(slot_r0[s])
                    grp = pending.setdefault(int(gm["seed"]), [])
                    grp.append(gm)
                    if len(grp) == self.dup_k:
                        ready.extend(pending.pop(int(gm["seed"])))
                while len(ready) >= self.chunk_games:
                    chunk, ready = ready[:self.chunk_games], ready[self.chunk_games:]
                    item = self._package(chunk, m46, r_base, time.time() - t_busy)
                    t_busy = time.time()
                    if not self._put(item):
                        return
                    # prune rounds no unreleased game can reference
                    live = [int(slot_r0[s]) for s in range(k) if slot_seen[s] == m46["gen"][s]]
                    live += [gm["m46_r0"] for grp in pending.values() for gm in grp]
                    live += [gm["m46_r0"] for gm in ready]
                    cut = (min(live) if live else r_base + len(m46["rounds"])) - r_base
                    if cut > 0:
                        del m46["rounds"][:cut]
                        r_base += cut
        # block tail (or stop): the leftover partial chunk / unfinished groups are dropped

    def _package(self, games, m46, r_base, busy_s):
        _rewrite_m46(games, m46, strict=False)
        episodes, results, agg = [], [], new_agg()
        vers = []
        for g in games:
            for e in g["episodes"]:
                e["planes_log"] = None
                vers.append(e["actor_ver"])
            episodes.extend(g["episodes"])
            results.append(g["result"])
            add_game(agg, g["result"], g.get("riichi"), g.get("n_melds"), g.get("n_discards"),
                     seats=list(range(4)), points=g.get("points"), start_points=g.get("start_points"))
        apply_group_baseline(episodes, self.gamma)
        v = np.concatenate(vers) if vers else np.zeros(0, dtype=np.int64)
        view = SimpleNamespace(last_style=agg, last_m46={"rows": m46["n_rows"], "second_steps": m46["n_fu"],
                                                          "second_rate": m46["n_fu"] / max(m46["n_rows"], 1)})
        m46["n_rows"] = 0; m46["n_fu"] = 0
        return {"episodes": episodes, "results": results, "view": view, "n_games": len(games),
                "window": len(m46["rounds"]),
                "busy_s": busy_s, "ver_min": int(v.min()) if len(v) else 0,
                "ver_mean": float(v.mean()) if len(v) else 0.0}
