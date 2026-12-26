"""exp133: the replica LOO baseline share stored by apply_group_baseline (`loo_d` = b/n) is exactly what must leave
each reward so that discounted sums of r_t - b/n reproduce the baseline-subtracted returns the value head fits."""
import numpy as np

from src.agents.dnn.parallel_rollout import apply_group_baseline


def _ep(key, rewards, gamma):
    r = np.asarray(rewards, dtype=np.float32)
    g = np.zeros_like(r)
    acc = 0.0
    for t in range(len(r) - 1, -1, -1):
        acc = r[t] + gamma * acc
        g[t] = acc
    return {"key": key, "rewards": r, "returns": g}


def test_loo_share_reproduces_baseline_returns():
    gamma = 0.995
    rng = np.random.default_rng(0)
    eps = [_ep((7, 1), rng.normal(size=rng.integers(5, 15)), gamma) for _ in range(8)]
    eps.append(_ep((8, 2), rng.normal(size=6), gamma))          # singleton group: untouched, no loo_d
    apply_group_baseline(eps, gamma)
    for e in eps[:8]:
        r = e["rewards"] - e["loo_d"]
        acc, g = 0.0, np.zeros_like(r)
        for t in range(len(r) - 1, -1, -1):
            acc = r[t] + gamma * acc
            g[t] = acc
        np.testing.assert_allclose(g, e["returns"], rtol=1e-4, atol=1e-4)
    assert "loo_d" not in eps[8]
