"""Tests for exp138: v3rm encoder parity, zero-init compatibility from v3r,
and Rust/Python tonpu (East-only) match mode + telescoping invariants."""

import os
import random

import numpy as np
import pytest
import torch

riichi_rs = pytest.importorskip("riichi_rs")

from src.agents.dnn.arch_zoo import ZOO
from src.agents.dnn.encoder import encode_state
from src.agents.dnn.net import load_compatible
from src.agents.dnn.rust_rollout import collect_rust
from src.agents.dnn.parallel_rollout import collect_parallel
from src.agents.dnn.action_space import space_of_arch
from src.tasks.mahjong.hanchan import HanchanTable
from src.tasks.mahjong.tonpu import TonpuMatchState, play_tonpu_gen

CKPT_288M = "/data/LLM_Mahjong/experiments/exp136_B2/games_288000000.pt"


def _sync_rs_table(py_t: HanchanTable, seed: int):
    rs_t = riichi_rs.Table.hanchan(
        seed, py_t.dealer, py_t.round_wind_idx, list(py_t.points), py_t.kyotaku, int(getattr(py_t, "honba", 0))
    )
    return rs_t


def test_v3rm_encoder_bit_identical():
    """Rust vs Python v3rm must be bit-identical across E1..E4, S1..S4, and overtime."""
    rng = random.Random(138)
    # Check if riichi_rs.Table exposes max_winds directly; if not, test default max_winds=2
    # directly via Table.hanchan + encode_state, and test max_winds=1 via VecEnv below.
    probe = riichi_rs.Table.hanchan(1, 0, 0, [25000] * 4, 0, 0)
    has_mw_attr = hasattr(probe, "max_winds")
    cases = [
        (0, 0, 0, 2), (3, 0, 2, 2), (0, 1, 0, 2), (3, 1, 5, 2), (1, 2, 9, 2),
    ]
    if has_mw_attr:
        cases += [(0, 0, 0, 1), (3, 0, 3, 1), (0, 1, 1, 1), (2, 1, 10, 1)]
    for idx, (dealer, rw, honba, mw) in enumerate(cases):
        seed = 8_000_000 + idx * 131
        pts = [25000 + 1000 * rng.randrange(-15, 16) for _ in range(4)]
        pts[0] += 100000 - sum(pts)
        # Force a tie case on idx % 3 == 0
        if idx % 3 == 0:
            pts = [32000, 32000, 18000, 18000]
        kyo = 1000 * rng.randrange(4)
        random.seed(seed)
        py_t = HanchanTable(dealer, rw, pts, kyo)
        py_t.honba = honba
        py_t.max_winds = mw
        rs_t = riichi_rs.Table.hanchan(seed, dealer, rw, pts, kyo, honba)
        if has_mw_attr:
            rs_t.max_winds = mw
        for pid in range(4):
            pp, ps = encode_state(py_t, pid, variant="v3rm")
            rp, rs = rs_t.encode(pid, "v3rm")
            rp = np.asarray(rp, dtype=np.float32).reshape(56, 34)
            rs = np.asarray(rs, dtype=np.float32)
            assert pp.numpy().shape == rp.shape, (idx, pid)
            assert ps.numpy().shape == rs.shape == (36,), (idx, pid)
            p_diff = float(np.abs(pp.numpy() - rp).max())
            s_diff = float(np.abs(ps.numpy() - rs).max())
            assert p_diff == 0.0, f"plane mismatch case={idx} pid={pid} max_diff={p_diff}"
            assert s_diff == 0.0, f"scalar mismatch case={idx} pid={pid} max_diff={s_diff}\npy={ps.numpy()[29:]}\nrs={rs[29:]}"
        if not has_mw_attr:
            # Verify max_winds=1 is_tonpu/is_all_last/rem math in Python matches expected values
            _, ps = encode_state(py_t, 0, variant="v3rm")
            assert ps[32] == 0.0  # is_tonpu == 0 for default max_winds=2


def test_v3rm_vecenv_max_winds_1_matches_python():
    """Verify VecEnv(hanchan=True, max_winds=1, variant='v3rm') sets the 7 extras properly at E1..E4."""
    env = riichi_rs.VecEnv(
        [101, 102, 103, 104], 4, 0.995, False, 1.0, True, "v3rm",
        hanchan=True, max_deals=16, max_winds=1,
        uma=[15000, 5000, -5000, -15000], point_weight=1.0,
        sudden_death=True, agari_yame=True, reward_scale=0.001,
    )
    planes, scalars, mask, seats, gids = env.observe()
    assert scalars.shape[1] == 36
    # At E1 (rw=0, rn=1) with max_winds=1: rem = (3 - 0)/8 = 0.375, is_al=0, honba=0, is_tonpu=1.0, tied rank=0, gaps=0
    assert np.allclose(scalars[:, 29], 3.0 / 8.0)
    assert np.allclose(scalars[:, 30], 0.0)
    assert np.allclose(scalars[:, 31], 0.0)
    assert np.allclose(scalars[:, 32], 1.0)
    assert np.allclose(scalars[:, 34:36], 0.0)
    # Cross-check against Python encode_state at E1 with max_winds=1
    for i in range(len(seats)):
        seed = 101 + int(gids[i])
        random.seed(seed * 1_000_003 + 1)
        py_t = HanchanTable(0, 0, [25000] * 4, 0)
        py_t.honba = 0
        py_t.max_winds = 1
        _, ps = encode_state(py_t, int(seats[i]), variant="v3rm")
        assert np.abs(scalars[i, 29:] - ps.numpy()[29:]).max() == 0.0


@pytest.mark.skipif(not os.path.exists(CKPT_288M), reason="288M checkpoint not present")
def test_v3rm_zero_init_compat_and_grad():
    """convformer_m_v3rm_m83_b21 loaded from 288M v3r matches v3r net (<1e-6) and gets non-zero grad on cols 29:."""
    torch.manual_seed(0)
    sd = torch.load(CKPT_288M, map_location="cpu", weights_only=False)["state_dict"]
    net_r = ZOO["convformer_m_v3r_m83_b21"][0]().eval()
    skipped_r = load_compatible(net_r, sd)
    assert not skipped_r

    net_m = ZOO["convformer_m_v3rm_m83_b21"][0]().eval()
    load_compatible(net_m, sd)
    assert net_m.global_proj.weight.shape == (160, 36)
    assert torch.all(net_m.global_proj.weight[:, 29:] == 0.0)

    B = 8
    P = torch.randn(B, 56, 34)
    S_r = torch.randn(B, 29)
    extra = torch.tensor([
        [0.375, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.5, 1.0, 1.0, 1.2, 0.0],
        [0.5, 0.0, 0.25, 0.0, 0.333, 0.4, 0.2],
        [0.0, 1.0, 1.0, 1.0, 0.667, 0.8, 1.5],
    ] * 2, dtype=torch.float32)
    S_m = torch.cat([S_r, extra], dim=1)
    M = torch.ones(B, 83, dtype=torch.bool)

    with torch.no_grad():
        lr, vr = net_r.forward_with_value(P, S_r, M)
        lm, vm = net_m.forward_with_value(P, S_m, M)
    assert float((lr - lm).abs().max()) < 1e-6
    assert float((vr - vm).abs().max()) < 1e-6

    net_m.train()
    lm, vm = net_m.forward_with_value(P, S_m, M)
    loss = lm.sum() + vm.sum()
    loss.backward()
    g_new = net_m.global_proj.weight.grad[:, 29:]
    assert g_new is not None and float(g_new.abs().max()) > 0.0


def _dummy_tonpu_cfg(uma, reward_scale, sudden_death=True, agari_yame=True):
    return dict(
        gamma=0.995, shaping=False, shaping_scale=1.0, temperature=0.0,
        games_per_worker=16, hanchan=True, hanchan_pure=True, hanchan_credit="none",
        max_winds=1, hanchan_max_deals=24, match_uma=uma,
        match_point_weight=1.0, match_reward_scale=reward_scale,
        sudden_death=sudden_death, agari_yame=agari_yame,
        encoder_variant="v3rm",
    )


@pytest.mark.parametrize("uma,rscale", [
    ([15000, 5000, -5000, -15000], 0.001),
    ([55000, 25000, -5000, -65000], 0.00025),
])
def test_rust_tonpu_telescoping_and_rules(uma, rscale):
    """Telescoping sum(rewards) == uma_points * rscale across normal, bust, sudden_death, agari_yame."""
    class FirstLegal(torch.nn.Module):
        encoder_variant = "v3rm"
        def act(self, P, S, M, temperature=0.0, check=False):
            idx = M.float().argmax(dim=1)
            lp = torch.zeros(len(idx), dtype=torch.float32, device=P.device)
            return idx, lp

    seeds = [9_100_000 + i for i in range(64)]
    cfg = _dummy_tonpu_cfg(uma, rscale, sudden_death=True, agari_yame=True)
    ep, res = collect_rust(FirstLegal(), len(seeds), cfg, 1, seeds, device="cpu")
    games = collect_rust.last_games
    assert len(games) == 64
    seen_bust = seen_normal = False
    for g in games:
        h = g["hanchan"]
        seen_bust = seen_bust or bool(h["busted"])
        seen_normal = seen_normal or (not h["busted"])
        for e in g["episodes"]:
            seat = int(e["key"][1])
            expected = h["uma_points"][seat] * rscale
            got = float(e["rewards"].sum())
            assert abs(got - expected) < 1e-4, (g["seed"], seat, got, expected)
    assert seen_normal


class _FirstLegalNet(torch.nn.Module):
    encoder_variant = "v3rm"
    action_space = "native"
    def act(self, P, S, M, temperature=0.0, check=False):
        idx = M.float().argmax(dim=1)
        return idx, torch.zeros(len(idx), dtype=torch.float32, device=P.device)
    def act_batch(self, P, S, M, temps, mids):
        idx = M.float().argmax(dim=1)
        return idx.numpy(), np.zeros(len(idx), dtype=np.float32)


def _run_py_tonpu_first_legal(seed, uma, rscale, max_deals=24, max_winds=1, sudden_death=True, agari_yame=True):
    from src.agents.dnn.action_space import NativeActionSpace
    from src.agents.dnn.selfplay import DnnStep
    space = NativeActionSpace()
    gen = play_tonpu_gen(
        seed, shaping=False, max_deals=max_deals, max_winds=max_winds,
        uma=uma, point_weight=1.0, sudden_death=sudden_death,
        agari_yame=agari_yame, reward_scale=rscale,
    )
    table, reqs = next(gen)
    while True:
        answers = []
        for pid, actions in reqs:
            mask, lookup = space.mask(actions, table=table, pid=pid)
            slot = int(np.argmax(mask))
            answers.append((DnnStep(planes=None, scalars=None, mask=mask, action_idx=slot, logprob=0.0), lookup[slot]))
        try:
            table, reqs = gen.send(answers)
        except StopIteration as stop:
            match = stop.value
            rew_sum = [float(sum(st.reward for st in match.trajectories[p])) for p in range(4)]
            return match, rew_sum


def test_tonpu_50_seed_rust_python_parity():
    """50-seed Rust vs Python tonpu.py parity using a deterministic first-legal policy."""
    uma = [55000, 25000, -5000, -65000]
    rscale = 0.00025
    seeds = [9_200_000 + i for i in range(50)]
    cfg = _dummy_tonpu_cfg(uma, rscale, sudden_death=True, agari_yame=True)
    net = _FirstLegalNet()
    ep_rs, _ = collect_rust(net, len(seeds), cfg, 1, seeds, device="cpu")
    g_rs = {int(g["seed"]): g for g in collect_rust.last_games}
    assert len(g_rs) == 50
    for s in seeds:
        rs = g_rs[s]
        py, py_rew = _run_py_tonpu_first_legal(s, uma, rscale)
        assert rs["hanchan"]["placements"] == list(py.hanchan["placements"]), (s, rs["hanchan"], py.hanchan)
        assert rs["hanchan"]["uma_points"] == list(py.hanchan["uma_points"]), (s, rs["hanchan"], py.hanchan)
        assert rs["hanchan"]["n_deals"] == py.hanchan["n_deals"], (s, rs["hanchan"], py.hanchan)
        assert rs["hanchan"]["busted"] == py.hanchan["busted"], (s, rs["hanchan"], py.hanchan)
        assert list(rs["points"]) == list(py.points), s
        for p in range(4):
            expected = py.hanchan["uma_points"][p] * rscale
            assert abs(py_rew[p] - expected) < 1e-4, (s, p, py_rew[p], expected)
    for e in ep_rs:
        s, seat = int(e["key"][0]), int(e["key"][1])
        expected = g_rs[s]["hanchan"]["uma_points"][seat] * rscale
        assert abs(float(e["rewards"].sum()) - expected) < 1e-4, (s, seat, float(e["rewards"].sum()), expected)


@pytest.mark.skipif(not os.path.exists(CKPT_288M), reason="288M checkpoint not present")
def test_mortal83_tonpu_collect_rust():
    """Verify the newly unlocked mortal83 + tonpu + _rewrite_m46 + v3rm path and telescoping."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sd = torch.load(CKPT_288M, map_location="cpu", weights_only=False)["state_dict"]
    net = ZOO["convformer_m_v3rm_m83_b21"][0]().to(dev).eval()
    load_compatible(net, sd)
    uma = [55000, 25000, -5000, -75000]
    rscale = 0.00025
    seeds = [9_300_000 + i for i in range(4)]
    cfg = _dummy_tonpu_cfg(uma, rscale, sudden_death=True, agari_yame=True)
    cfg.update(games_per_worker=4, m46_one_forward=True, rollout_values=True, bf16_rollout=(dev == "cuda"))
    ep, _ = collect_rust(net, len(seeds), cfg, 1, seeds, device=dev)
    games = collect_rust.last_games
    assert len(games) == 4
    assert len(ep) == 16
    assert collect_rust.last_m46 is not None and collect_rust.last_m46["rows"] > 0
    for g in games:
        for e in g["episodes"]:
            seat = int(e["key"][1])
            assert e["mask"].shape[1] == 83
            assert e["scalars"].shape[1] == 36
            expected = g["hanchan"]["uma_points"][seat] * rscale
            got = float(e["rewards"].sum())
            assert abs(got - expected) < 1e-4, (g["seed"], seat, got, expected)
