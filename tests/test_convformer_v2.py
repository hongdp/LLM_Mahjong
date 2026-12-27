"""Tests for ConvFormer46v2: mortal83 action space + 21-bucket cross-suit
same-rank attention bias + function-preserving warm-start from exp124 checkpoints.
"""
from collections import Counter
import os
import random

import numpy as np
import pytest
import torch

from src.agents.dnn import m46_native as mn
from src.agents.dnn import mortal_action as ma
from src.agents.dnn import selfplay
from src.agents.dnn.action_space import REGISTRY, get_space, space_of_arch
from src.agents.dnn.arch_zoo import (
    ZOO,
    ConvFormer46,
    ConvFormer46v2,
    _tile_buckets,
    _tile_buckets_21,
)
from src.agents.dnn.encoder import action_to_index, encode_state, legal_mask
from src.agents.dnn.net import load_compatible

EXP124_256M_CKPT = "/data/LLM_Mahjong/experiments/exp124s2_S2/games_256000000.pt"
SPACE46 = REGISTRY["mortal46"]
SPACE83 = REGISTRY["mortal83"]

_PREFER = {
    ma.IDX_RIICHI: 6.0,
    ma.IDX_KAN: 6.0,
    ma.IDX_PON: 3.0,
    ma.IDX_CHI_LOW: 3.0,
    ma.IDX_CHI_MID: 3.0,
    ma.IDX_CHI_HIGH: 3.0,
    ma.IDX_AGARI: 50.0,
    ma.IDX_PASS: 0.5,
}


def _pick(mask, rng):
    legal = np.nonzero(mask)[0]
    w = np.array([_PREFER.get(int(s), 1.0) for s in legal])
    return int(rng.choice(legal, p=w / w.sum()))


def _closed_pick(m1, lookup1, table, pid, rng):
    for s in (ma.IDX_AGARI, ma.IDX_RIICHI, ma.IDX_KAN):
        if m1[s]:
            return s
    disc = [s for s in np.nonzero(m1[:37])[0]]
    if not disc:
        return ma.IDX_PASS if m1[ma.IDX_PASS] else int(rng.choice(np.nonzero(m1)[0]))
    hand = list(table.hands[pid])
    best, cands = 99, []
    for s in disc:
        t = ma.TILE_RE.search(lookup1[int(s)]).group(1)
        rest = list(hand)
        for i, h in enumerate(rest):
            if h == t:
                rest.pop(i)
                break
        sh = table._shanten(rest, len(table.melds[pid]))
        if sh < best:
            best, cands = sh, [int(s)]
        elif sh == best:
            cands.append(int(s))
    return int(rng.choice(cands))


def _make_m83_checker(rng, stats, policy="random"):
    def choose(net, table, pid, actions, temperature, device, cmode="none"):
        native, _ = legal_mask(actions)
        M = native.numpy()[None]
        planes, scalars = encode_state(table, pid, variant="v3r")
        called = mn.called_from_planes(planes.numpy()[None])

        m1_ref, lk1 = SPACE83.mask(actions)
        m1_46, _ = SPACE46.mask(actions)
        m1 = mn.first_mask(M, called, action_dim=83)[0]
        assert m1.shape == (83,) and m1_ref.shape == (83,)
        assert np.array_equal(m1, m1_ref.numpy()), (actions, np.nonzero(m1)[0], np.nonzero(m1_ref.numpy())[0])
        assert not m1[46:].any(), "step-1 must mask slots 46..82 False"
        assert np.array_equal(m1[:46], m1_46.numpy()), "step-1 0..45 must match mortal46"

        s1 = _closed_pick(m1, lk1, table, pid, rng) if policy == "closed" else _pick(m1, rng)
        stats[("s1", s1)] += 1
        fu = SPACE83.follow_up(s1, actions)
        assert fu == SPACE46.follow_up(s1, actions)
        mode = mn.follow_up_mode(np.array([s1]), M)[0]
        assert mode == {None: 0, "riichi": mn.RIICHI_MODE, "kan": mn.KAN_MODE}[fu]

        s2, lk = -1, lk1
        if fu:
            m2_ref, lk = SPACE83.mask(actions, mode=fu)
            m2 = mn.second_mask(M, np.array([mode]), action_dim=83)[0]
            assert m2.shape == (83,) and m2_ref.shape == (83,)
            assert np.array_equal(m2, m2_ref.numpy()), (fu, actions)
            if fu == "riichi":
                assert not m2[:46].any(), "step-2 riichi must mask 0..45 False"
                assert m2[46:].any()
                m2_46, _ = SPACE46.mask(actions, mode=fu)
                assert np.array_equal(m2[46:], m2_46.numpy()[:37])
            else:
                assert not m2[34:].any(), "step-2 kan must only use 0..33"
            s2 = _pick(m2, rng)
            stats[("s2", fu)] += 1
            if fu == "riichi":
                stats[("s2", fu, "red" if s2 >= 80 else "plain")] += 1
            a = SPACE83.resolve(s2, lk)
        else:
            a = SPACE83.resolve(s1, lk1)

        nat = mn.to_native(np.array([s1]), np.array([s2]), M, called)[0]
        assert nat == action_to_index(a), (s1, s2, a, nat, action_to_index(a))
        stats["decisions"] += 1
        st = selfplay.DnnStep(planes=planes, scalars=scalars, mask=torch.from_numpy(m1),
                              action_idx=s1, logprob=0.0)
        return [st], a

    return choose


def _run_games(n_games, seed, policy):
    rng = np.random.default_rng(seed)
    stats = Counter()
    orig = selfplay._choose
    selfplay._choose = _make_m83_checker(rng, stats, policy)
    try:
        for g in range(n_games):
            random.seed(seed * 100003 + g)
            selfplay.play_game(None, deal_seed=seed * 100003 + g)
    finally:
        selfplay._choose = orig
    return stats


def test_mortal83_native_equivalence_30_games():
    stats_rand = _run_games(20, seed=17, policy="random")
    stats_closed = _run_games(15, seed=29, policy="closed")
    assert stats_rand["decisions"] + stats_closed["decisions"] > 1000
    for s in (ma.IDX_PON, ma.IDX_CHI_LOW, ma.IDX_CHI_MID, ma.IDX_CHI_HIGH, ma.IDX_PASS):
        assert stats_rand[("s1", s)] > 0, f"slot {s} never exercised"
    assert stats_closed[("s2", "riichi")] > 0, "step-2 riichi never exercised"
    assert stats_closed[("s1", ma.IDX_AGARI)] > 0, "agari never exercised"


def test_mortal83_static_and_to_native_validation():
    actions = [
        '<action type="discard" tile="3s" />',
        '<action type="discard" tile="0p" />',
        '<action type="discard" tile="5p" />',
        '<action type="riichi" tile="3s" />',
        '<action type="riichi" tile="0p" />',
        '<action type="riichi" tile="5p" />',
        '<action type="kan" tile="2m" />',
        '<action type="kan" tile="7z" />',
    ]
    M = legal_mask(actions)[0].numpy()[None]
    c = np.array([-1])

    m1_83 = mn.first_mask(M, c, action_dim=83)
    m1_ref, lk1 = SPACE83.mask(actions)
    assert np.array_equal(m1_83[0], m1_ref.numpy())
    assert not m1_83[0, 46:].any()

    # Step-2 riichi in 46..82 (3s=20 -> 66, 5p=13 -> 59, 0p=35 -> 81)
    rm83 = mn.riichi_mask(M, action_dim=83)
    rm_ref, lk_ri = SPACE83.mask(actions, mode="riichi")
    assert np.array_equal(rm83[0], rm_ref.numpy())
    assert set(np.nonzero(rm83[0])[0].tolist()) == {59, 66, 81}
    for s2 in (59, 66, 81):
        nat83 = mn.to_native(np.array([ma.IDX_RIICHI]), np.array([s2]), M, c)[0]
        nat46 = mn.to_native(np.array([ma.IDX_RIICHI]), np.array([s2 - 46]), M, c)[0]
        assert nat83 == nat46 == action_to_index(SPACE83.resolve(s2, lk_ri))

    # Step-2 kan stays in 0..33
    km83 = mn.kan_mask(M, action_dim=83)
    km_ref, lk_kan = SPACE83.mask(actions, mode="kan")
    assert np.array_equal(km83[0], km_ref.numpy())
    assert not km83[0, 34:].any()
    for s2 in np.nonzero(km83[0])[0]:
        assert mn.to_native(np.array([ma.IDX_KAN]), np.array([s2]), M, c)[0] == action_to_index(
            SPACE83.resolve(int(s2), lk_kan)
        )

    # Invalid slot2 values must raise RuntimeError cleanly (not IndexError)
    for bad_s2 in (-1, 37, 45, 83, 90):
        with pytest.raises(RuntimeError):
            mn.to_native(np.array([ma.IDX_RIICHI]), np.array([bad_s2]), M, c)

    # Legacy 46-slot masks remain untouched
    assert mn.first_mask(M, c).shape == (1, 46)
    assert mn.riichi_mask(M).shape == (1, 46)
    assert mn.kan_mask(M).shape == (1, 46)


def test_tile_buckets_21_structure():
    b20 = _tile_buckets()
    b21 = _tile_buckets_21()
    assert b20.shape == b21.shape == (35, 35)
    assert int(b20.max()) == 19 and int(b21.max()) == 20

    diff = b21 != b20
    assert int(diff.sum()) == 27 * 2  # each suited tile matches same rank in the other 2 suits
    assert (b20[diff] == 1).all()
    assert (b21[diff] == 20).all()

    # Spot-check 5m(4)-5p(13), 3m(2)-3s(20), honor-pair, same-suit, cross-suit diff-rank
    assert int(b21[4 + 1, 13 + 1]) == 20
    assert int(b21[2 + 1, 20 + 1]) == 20
    assert int(b21[4 + 1, 14 + 1]) == 1
    assert int(b21[4 + 1, 4 + 1]) == 11   # delta 0
    assert int(b21[27 + 1, 28 + 1]) == 2  # honor pair
    assert int(b21[0, 5]) == 0 and int(b21[5, 0]) == 0


def test_zoo_entries_and_space_dispatch():
    expected_v2 = {
        "convformer_m_v3r_m46_b21": (46, "mortal46", 21, False),
        "convformer_m_v3r_m83": (83, "mortal83", 20, True),
        "convformer_xs_v3r_m83_b21": (83, "mortal83", 21, True),
        "convformer_s_v3r_m83_b21": (83, "mortal83", 21, True),
        "convformer_m_v3r_m83_b21": (83, "mortal83", 21, True),
        "convformer_ml_v3r_m83_b21": (83, "mortal83", 21, True),
        "convformer_l_v3r_m83_b21": (83, "mortal83", 21, True),
        "convformer_xl_v3r_m83_b21": (83, "mortal83", 21, True),
    }
    for name, (dim, space, n_buckets, indep) in expected_v2.items():
        net = ZOO[name][0]()
        assert isinstance(net, ConvFormer46v2)
        assert net.action_dim == dim
        assert net.action_space == space
        assert net.n_buckets == n_buckets
        assert net.indep_riichi_head is indep
        assert net.encoder_variant == "v3r"
        assert net.blocks[0].bias.shape[1] == n_buckets
        assert space_of_arch(name) == space
        assert get_space(net).name == space
        assert get_space(space).dim == dim

    # Ensure existing mortal46 model stays untouched
    m46 = ZOO["convformer_m_v3r_m46"][0]()
    assert type(m46) is ConvFormer46
    assert m46.action_dim == 46 and m46.action_space == "mortal46"
    assert m46.blocks[0].bias.shape[1] == 20
    assert int(m46.bucket.max()) == 19
    assert not hasattr(m46, "slot_riichi_tile")


def _collect_20_deal_states(n_deals=20):
    planes_list, scalars_list, m46_list = [], [], []
    orig = selfplay._choose

    def capture(net, table, pid, actions, temperature, device, cmode="none"):
        planes, scalars = encode_state(table, pid, variant="v3r")
        m46, lk = SPACE46.mask(actions)
        if len(planes_list) < 200:
            planes_list.append(planes)
            scalars_list.append(scalars)
            m46_list.append(m46)
        legal = torch.nonzero(m46, as_tuple=False).squeeze(-1).tolist()
        s = legal[0]
        fu = SPACE46.follow_up(s, actions)
        if fu:
            m2, lk2 = SPACE46.mask(actions, mode=fu)
            s2 = torch.nonzero(m2, as_tuple=False).squeeze(-1).tolist()[0]
            a = SPACE46.resolve(s2, lk2)
        else:
            a = SPACE46.resolve(s, lk)
        st = selfplay.DnnStep(planes=planes, scalars=scalars, mask=m46, action_idx=s, logprob=0.0)
        return [st], a

    selfplay._choose = capture
    try:
        for g in range(n_deals):
            random.seed(7000 + g)
            selfplay.play_game(None, deal_seed=7000 + g)
    finally:
        selfplay._choose = orig
    return torch.stack(planes_list), torch.stack(scalars_list), torch.stack(m46_list)


def test_warm_start_from_exp124_256m_bit_identical():
    if not os.path.exists(EXP124_256M_CKPT):
        pytest.skip(f"checkpoint missing: {EXP124_256M_CKPT}")
    blob = torch.load(EXP124_256M_CKPT, map_location="cpu", weights_only=False)
    sd = blob.get("state_dict", blob)

    src_net = ZOO["convformer_m_v3r_m46"][0]().eval()
    src_skipped = load_compatible(src_net, sd)
    assert src_skipped == [], f"unexpected skipped keys on src: {src_skipped}"

    planes, scalars, mask46 = _collect_20_deal_states(20)
    mask83_s1 = torch.cat([mask46, torch.zeros(mask46.shape[0], 37, dtype=torch.bool)], dim=1)
    mask83_ri = torch.cat([torch.zeros(mask46.shape[0], 46, dtype=torch.bool), mask46[:, :37]], dim=1)
    mask46_ri = torch.cat([mask46[:, :37], torch.zeros(mask46.shape[0], 9, dtype=torch.bool)], dim=1)
    valid_ri = mask46_ri.any(dim=1)
    assert bool(valid_ri.any())

    with torch.no_grad():
        ref_logits, ref_val = src_net.forward_with_value(planes, scalars, mask46)
        ref_act = ref_logits.argmax(dim=1)
        ref_ri_logits = src_net(planes[valid_ri], scalars[valid_ri], mask46_ri[valid_ri])
        ref_ri_act = ref_ri_logits.argmax(dim=1)

    for arch in ("convformer_m_v3r_m46_b21", "convformer_m_v3r_m83", "convformer_m_v3r_m83_b21"):
        dst_net = ZOO[arch][0]().eval()
        skipped = load_compatible(dst_net, sd)
        assert skipped == [], f"unexpected skipped keys for {arch}: {skipped}"
        with torch.no_grad():
            if dst_net.action_dim == 46:
                logits, val = dst_net.forward_with_value(planes, scalars, mask46)
                assert torch.equal(logits, ref_logits), f"{arch}: logits not bit-identical"
                assert torch.equal(val, ref_val), f"{arch}: values not bit-identical"
                assert torch.equal(logits.argmax(dim=1), ref_act)
            else:
                logits, val = dst_net.forward_with_value(planes, scalars, mask83_s1)
                assert torch.equal(logits[:, :46], ref_logits), f"{arch}: step-1 logits not bit-identical"
                assert torch.equal(val, ref_val), f"{arch}: values not bit-identical"
                assert torch.equal(logits.argmax(dim=1), ref_act)
                ri_logits = dst_net(planes[valid_ri], scalars[valid_ri], mask83_ri[valid_ri])
                assert torch.equal(ri_logits[:, 46:], ref_ri_logits[:, :37]), (
                    f"{arch}: step-2 riichi logits not bit-identical"
                )
                assert torch.equal(ri_logits.argmax(dim=1) - 46, ref_ri_act)

        # Round-trip self-load must also succeed with zero skipped keys
        dst2 = ZOO[arch][0]().eval()
        assert load_compatible(dst2, dst_net.state_dict()) == []


def test_independent_riichi_head_gradient_flow():
    torch.manual_seed(0)
    net = ZOO["convformer_m_v3r_m83_b21"][0]().train()
    # Nonzero weights so gradients are cleanly observable
    for m in (net.slot_tile, net.slot_red, net.slot_riichi_tile, net.slot_riichi_red, net.slot_global):
        nn_init_scale = 0.05
        m.weight.data.normal_(0, nn_init_scale)
        m.bias.data.normal_(0, nn_init_scale)

    B = 4
    planes = torch.randn(B, net.in_planes, 34)
    scalars = torch.randn(B, 29)
    mask_ri = torch.zeros(B, 83, dtype=torch.bool)
    mask_ri[:, 46:] = True
    logits = net(planes, scalars, mask_ri)
    loss_ri = torch.log_softmax(logits, dim=1)[:, 46:].sum()
    net.zero_grad()
    loss_ri.backward()

    assert net.slot_riichi_tile.weight.grad.abs().sum().item() > 0
    assert net.slot_riichi_red.weight.grad.abs().sum().item() > 0
    assert net.slot_tile.weight.grad.abs().sum().item() == 0.0
    assert net.slot_red.weight.grad.abs().sum().item() == 0.0
    assert net.slot_global.weight.grad.abs().sum().item() == 0.0

    mask_s1 = torch.zeros(B, 83, dtype=torch.bool)
    mask_s1[:, :46] = True
    logits_s1 = net(planes, scalars, mask_s1)
    loss_s1 = torch.log_softmax(logits_s1, dim=1)[:, :46].sum()
    net.zero_grad()
    loss_s1.backward()

    assert net.slot_tile.weight.grad.abs().sum().item() > 0
    assert net.slot_red.weight.grad.abs().sum().item() > 0
    assert net.slot_global.weight.grad.abs().sum().item() > 0
    assert net.slot_riichi_tile.weight.grad.abs().sum().item() == 0.0
    assert net.slot_riichi_red.weight.grad.abs().sum().item() == 0.0


def test_fast_convformer_compat_v2():
    from src.agents.dnn.fast_convformer import enable_fast_convformer

    torch.manual_seed(42)
    net = ZOO["convformer_m_v3r_m83_b21"][0]().eval()
    for blk in net.blocks:
        blk.bias.data.normal_(0, 0.2)
    for m in (net.slot_tile, net.slot_red, net.slot_riichi_tile, net.slot_riichi_red, net.slot_global):
        m.weight.data.normal_(0, 0.05)

    planes = torch.randn(5, net.in_planes, 34)
    scalars = torch.randn(5, 29)
    mask = torch.ones(5, 83, dtype=torch.bool)
    with torch.no_grad():
        ref_l, ref_v = net.forward_with_value(planes, scalars, mask)
    enable_fast_convformer(net, compile=False)
    with torch.no_grad():
        fast_l, fast_v = net.forward_with_value(planes, scalars, mask)
    assert torch.allclose(fast_l, ref_l, atol=1e-5)
    assert torch.allclose(fast_v, ref_v, atol=1e-5)


def test_wide_shallow_arches_and_dispatch():
    from src.agents.dnn.encoder import variant_of_arch

    specs = {
        "convformer_wm_v3r_m46": (256, 6, 8, 46, "mortal46", 20),
        "convformer_wxl_v3r_m46": (384, 6, 12, 46, "mortal46", 20),
        "convformer_wm_v3r_m83_b21": (256, 6, 8, 83, "mortal83", 21),
        "convformer_wxl_v3r_m83_b21": (384, 6, 12, 83, "mortal83", 21),
    }
    for name, (d, layers, heads, dim, space, n_buckets) in specs.items():
        net = ZOO[name][0]().eval()
        assert variant_of_arch(name) == "v3r"
        assert space_of_arch(name) == space
        assert net.action_dim == dim
        assert len(net.blocks) == layers
        assert net.blocks[0].h == heads and net.blocks[0].dh == 32
        assert net.blocks[0].qkv.in_features == d
        assert net.blocks[0].bias.shape == (heads, n_buckets)
        p = torch.randn(2, net.in_planes, 34)
        s = torch.randn(2, 29)
        m = torch.ones(2, dim, dtype=torch.bool)
        with torch.no_grad():
            lg, v = net.forward_with_value(p, s, m)
        assert lg.shape == (2, dim) and v.shape == (2,)
        assert torch.isfinite(lg).all() and torch.isfinite(v).all()
