"""Streaming actor (perf 2026-11-03): with frozen weights and greedy play the stream must hand over exactly
the episodes collect_rust produces for the same seeds (deterministic engine, fp32 eager -> batch
composition cannot change a logit), in complete deal groups; the weight mailbox must deliver published
learner weights to the actor."""
import copy

import numpy as np
import pytest
import torch

riichi_rs = pytest.importorskip("riichi_rs")
if not torch.cuda.is_available():
    pytest.skip("stream rollout needs CUDA (mailbox ordering uses CUDA events)", allow_module_level=True)

from src.agents.dnn.arch_zoo import ZOO
from src.agents.dnn.parallel_rollout import apply_group_baseline
from src.agents.dnn.rust_rollout import collect_rust
from src.agents.dnn.stream_rollout import StreamActor, WeightMailbox

CFG = dict(temperature=0.0, gamma=0.995, shaping=False, rollout_values=True, m46_one_forward=True,
           bf16_rollout=False, encoder_variant="v3r")


def _by_key(episodes):
    out = {}
    for e in episodes:
        out.setdefault((int(e["key"][0]), int(e["key"][1])), []).append(
            (tuple(np.asarray(e["actions"]).tolist()), np.asarray(e["old_logprobs"]), np.asarray(e["returns"]),
             np.asarray(e["values"])))
    return out


def test_stream_matches_collect_rust_greedy():
    torch.manual_seed(0)
    net = ZOO["convformer_m_v3r_m46"][0]().cuda().eval()
    actor = copy.deepcopy(net)
    mb = WeightMailbox(list(net.parameters()) + list(net.buffers()))
    dup_k, gpi, k, chunk, block = 4, 32, 16, 8, 64
    sa = StreamActor(actor, mb, lambda: dict(CFG), dup_k=dup_k, games_per_iter=gpi, first_iter=1, k=k,
                     chunk_games=chunk, block_games=block, gamma=0.995, queue_size=16)
    sa.start()
    items = [sa.get() for _ in range(block // chunk)]
    sa.stop(); sa.join(timeout=30)
    s_eps = [e for it in items for e in it["episodes"]]
    for it in items:                                   # complete deal groups only
        seeds = [int(e["key"][0]) for e in it["episodes"]]
        for sd in set(seeds):
            assert seeds.count(sd) == 4 * dup_k
    seeds = [6_000_000 + j * 9973 + d for j in (1, 2) for d in range(gpi // dup_k) for _ in range(dup_k)]
    cfg = dict(CFG, games_per_worker=k)
    c_eps, res = collect_rust(net, len(seeds), cfg, 1, seeds, device="cuda")
    apply_group_baseline(c_eps, 0.995)
    a, b = _by_key(s_eps), _by_key(c_eps)
    assert a.keys() == b.keys() and len(a) == len(seeds) // dup_k * 4
    for key in a:
        xa = sorted(a[key], key=lambda t: t[0]); xb = sorted(b[key], key=lambda t: t[0])
        assert len(xa) == len(xb) == dup_k
        for (acts1, lp1, r1, v1), (acts2, lp2, r2, v2) in zip(xa, xb):
            assert acts1 == acts2
            np.testing.assert_allclose(lp1, lp2, atol=1e-5)
            np.testing.assert_allclose(r1, r2, atol=1e-5)
            np.testing.assert_allclose(v1, v2, atol=1e-5)
    assert all(it["ver_min"] == 0 for it in items)     # version 0 = the initial pull, nothing published


def test_mailbox_delivers_published_weights():
    torch.manual_seed(1)
    net = ZOO["convformer_m_v3r_m46"][0]().cuda()
    actor = copy.deepcopy(net)
    lp = list(net.parameters()) + list(net.buffers())
    ap = list(actor.parameters()) + list(actor.buffers())
    mb = WeightMailbox(lp)
    s = torch.cuda.Stream()
    v = mb.pull(ap, s, -1)
    for step in range(3):
        with torch.no_grad():
            for p in net.parameters():
                p.add_(0.01 * (step + 1))
        mb.publish(lp)
        v = mb.pull(ap, s, v)
        s.synchronize()
        assert v == step + 1
        for x, y in zip(ap, lp):
            assert torch.equal(x, y)
    assert mb.pull(ap, s, v) == v                      # nothing new -> no copy
