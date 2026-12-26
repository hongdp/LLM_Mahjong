"""perf 2026-11-03: --m46_one_forward reuses the first forward's raw logits for the riichi/kan
follow-up query. ConvFormer46 masks only at the output, so greedy (T=0) trajectories and every
recorded logprob must match the two-forward path exactly (fp32 eager, same seeds)."""
import numpy as np
import pytest
import torch

riichi_rs = pytest.importorskip("riichi_rs")

from src.agents.dnn.arch_zoo import ZOO
from src.agents.dnn.rust_rollout import collect_rust


def _run(net, one_fwd, temperature, seeds):
    cfg = dict(temperature=temperature, gamma=0.995, games_per_worker=16, shaping=False,
               bf16_rollout=False, rollout_values=True, encoder_variant="v3r", m46_one_forward=one_fwd)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    eps, res = collect_rust(net, len(seeds), cfg, 1, seeds, device=dev)
    return sorted(eps, key=lambda e: (int(e["key"][0]), int(e["key"][1]))), res


def test_one_forward_matches_two_forward_greedy():
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = ZOO["convformer_m_v3r_m46"][0]().to(dev).eval()
    seeds = [7_100_000 + i for i in range(24)]
    a, ra = _run(net, False, 0.0, seeds)
    b, rb = _run(net, True, 0.0, seeds)
    assert len(a) == len(b) and len(ra) == len(rb)
    n_fu = 0
    for x, y in zip(a, b):
        assert tuple(x["key"]) == tuple(y["key"])
        assert np.array_equal(x["actions"], y["actions"])
        assert np.array_equal(x["mask"], y["mask"])
        np.testing.assert_allclose(x["old_logprobs"], y["old_logprobs"], atol=1e-4)
        np.testing.assert_allclose(x["values"], y["values"], atol=1e-4)
        n_fu += int((np.asarray(x["actions"]) >= 37).sum())
    assert n_fu > 0          # the follow-up path was actually exercised


def test_one_forward_rejects_other_nets():
    class NotCF46(torch.nn.Module):
        action_space = "mortal46"
        encoder_variant = "v3r"
    with pytest.raises(SystemExit):
        _run(NotCF46(), True, 1.0, [1, 2])
