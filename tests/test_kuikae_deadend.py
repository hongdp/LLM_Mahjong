"""Kuikae swap-calling dead-end filter tests (Rule #51) and fast-path parity checks.

Verifies that neither Python (`PyMahjongTable`) nor Rust (`riichi_rs.Table` / `VecEnv`)
offers a `pon` or `chi` call whose kuikae ban (same-tile or ryanmen suji-swap, with
red-five `0x`/`5x` normalization) would leave the caller with zero legal discards.
Also verifies `riichi_rs.m46_first_mask` parity against `m46_native.first_mask` and
`VecEnv` per-seed determinism under rayon.
"""
from __future__ import annotations

import numpy as np
import pytest

riichi_rs = pytest.importorskip("riichi_rs")

from src.agents.dnn import m46_native
from src.tasks.mahjong.table import PyMahjongTable, norm_tile


def _parse_meld(tiles: list[str], mtype: str = "pon") -> dict:
    return {"type": mtype, "tiles": list(tiles), "opened": True, "from": 0, "red": 0}


def _make_pair(
    *,
    caller: int = 1,
    discarder: int = 0,
    last_discard: str = "1m",
    hand: list[str],
    n_melds: int = 3,
    red_m: int = 0,
    kan_count: int = 0,
    wall_len: int = 20,
    last_discard_red: bool = False,
):
    """Build synchronized Python + Rust tables positioned at an interrupt window."""
    import random

    random.seed(123)
    py = PyMahjongTable(randomize_round=False)
    py.text_obs = False
    py.finished = False
    py.pending_kan = None
    py.last_discard = last_discard
    py.last_discard_red = last_discard_red
    py.last_discarder = discarder
    py.turn = discarder
    py.riichi = [False, False, False, False]
    py.kan_count = kan_count
    py.wall = ["9p"] * wall_len
    py.hands[caller] = [norm_tile(t) for t in hand]
    py.red[caller] = {"m": red_m, "p": 0, "s": 0}
    dummy_melds = [
        ["1p", "1p", "1p"],
        ["2p", "2p", "2p"],
        ["3p", "3p", "3p"],
    ][:n_melds]
    py.melds[caller] = [_parse_meld(ts) for ts in dummy_melds]

    # Mirror into Rust via a synthetic determinized-free construction? PyTable
    # exposes read-only fields, so we test Rust through helper scenarios created
    # by stepping or check PyTable via Rust parity across real games below.
    return py


def _filter_by_type(actions: list[str], kind: str) -> list[str]:
    return [a for a in actions if f'type="{kind}"' in a]


def test_3meld_4tile_ryanmen_swap_deadend_blocked():
    # 2m 3m 4m 4m calling 1m with [2m, 3m]: kuikae bans {1m, 4m}; remaining [4m, 4m] all banned.
    py = _make_pair(last_discard="1m", hand=["2m", "3m", "4m", "4m"], n_melds=3)
    acts = py.get_interrupt_actions(1)
    assert _filter_by_type(acts, "chi") == []
    assert '<action type="skip" />' in acts

    # 1m 2m 3m 4m calling 1m with [2m, 3m]: kuikae bans {1m, 4m}; remaining [1m, 4m] all banned.
    py2 = _make_pair(last_discard="1m", hand=["1m", "2m", "3m", "4m"], n_melds=3)
    acts2 = py2.get_interrupt_actions(1)
    assert _filter_by_type(acts2, "chi") == []


def test_3meld_4tile_pon_same_tile_deadend_blocked():
    # 1m 1m 1m 1m calling 1m: pon leaves [1m, 1m], both banned by kuikae {1m}.
    # Open kan is still allowed because kan draws a rinshan tile (no kuikae).
    py = _make_pair(last_discard="1m", hand=["1m", "1m", "1m", "1m"], n_melds=3, kan_count=0)
    acts = py.get_interrupt_actions(1)
    assert _filter_by_type(acts, "pon") == []
    assert len(_filter_by_type(acts, "kan")) == 1

    # Red-5 normalization: 3 plain 5m + 1 red 0m (stored normalized + red["m"]=1).
    py_red = _make_pair(last_discard="5m", hand=["5m", "5m", "5m", "5m"], n_melds=3, red_m=1)
    acts_red = py_red.get_interrupt_actions(1)
    assert _filter_by_type(acts_red, "pon") == []

    # Same case when caller's hand even holds raw "0m" spelling directly.
    py_raw_red = _make_pair(last_discard="5m", hand=["5m", "5m", "5m", "0m"], n_melds=3, red_m=1)
    py_raw_red.hands[1] = ["5m", "5m", "5m", "0m"]
    acts_raw = py_raw_red.get_interrupt_actions(1)
    assert _filter_by_type(acts_raw, "pon") == []


def test_3meld_4tile_red_five_ryanmen_deadend_blocked():
    # 3m 4m 5m 0m calling 2m with [3m, 4m]: kuikae bans {2m, 5m}; remaining {5m, 0m} both normalize to 5m.
    py = _make_pair(last_discard="2m", hand=["3m", "4m", "5m", "5m"], n_melds=3, red_m=1)
    py.hands[1] = ["3m", "4m", "5m", "0m"]
    acts = py.get_interrupt_actions(1)
    assert _filter_by_type(acts, "chi") == []

    # Non-dead-end red-5: 3m 4m 5m 6m calling 2m with [3m, 4m] leaves [5m, 6m]; 6m is discardable!
    py_ok = _make_pair(last_discard="2m", hand=["3m", "4m", "5m", "6m"], n_melds=3, red_m=1)
    acts_ok = py_ok.get_interrupt_actions(1)
    assert len(_filter_by_type(acts_ok, "chi")) == 1


def test_3meld_4tile_non_deadend_allowed():
    # Kanchan: 1m 3m 4m 4m calling 2m allows BOTH [1m, 3m] (kuikae {2m}, 4m free)
    # and [3m, 4m] (kuikae {2m, 5m}, 1m and 4m free).
    py = _make_pair(last_discard="2m", hand=["1m", "3m", "4m", "4m"], n_melds=3)
    chis = _filter_by_type(py.get_interrupt_actions(1), "chi")
    assert '<action type="chi" tile="2m" with="1m 3m" />' in chis
    assert '<action type="chi" tile="2m" with="3m 4m" />' in chis

    # Ryanmen with extra unbanned tile: 2m 3m 4m 5m on 1m -> leaves [4m, 5m], 5m is legal.
    py2 = _make_pair(last_discard="1m", hand=["2m", "3m", "4m", "5m"], n_melds=3)
    assert len(_filter_by_type(py2.get_interrupt_actions(1), "chi")) == 1

    # Extra copy of a consumed tile: 2m 2m 3m 4m on 1m -> leaves [2m, 4m], 2m is legal.
    py3 = _make_pair(last_discard="1m", hand=["2m", "2m", "3m", "4m"], n_melds=3)
    assert len(_filter_by_type(py3.get_interrupt_actions(1), "chi")) == 1

    # Penchan: 8m 9m 7m 7m on 7m -> wait: kuikae is {7m}, leaving [7m, 7m] => DEAD END!
    py_pen = _make_pair(last_discard="7m", hand=["7m", "7m", "8m", "9m"], n_melds=3)
    assert _filter_by_type(py_pen.get_interrupt_actions(1), "chi") == []


def test_2meld_7tile_deadend_chi_blocked_pon_allowed():
    # 4m 4m 5m 6m 7m 7m 7m on 4m:
    # - chi with [5m, 6m] bans {4m, 7m}; remaining [4m, 4m, 7m, 7m, 7m] are ALL banned -> NOT offered.
    # - pon with [4m, 4m] bans {4m}; remaining [5m, 6m, 7m, 7m, 7m] are discardable -> OFFERED.
    py = _make_pair(
        last_discard="4m",
        hand=["4m", "4m", "5m", "6m", "7m", "7m", "7m"],
        n_melds=2,
    )
    acts = py.get_interrupt_actions(1)
    assert _filter_by_type(acts, "chi") == []
    assert _filter_by_type(acts, "pon") == ['<action type="pon" tile="4m" />']

    # Red-5 version: 0m 5m 6m 7m 8m 8m 8m calling 5m with [6m, 7m] -> NOT offered; pon IS offered.
    py_red = _make_pair(
        last_discard="5m",
        hand=["5m", "5m", "6m", "7m", "8m", "8m", "8m"],
        n_melds=2,
        red_m=1,
    )
    acts_red = py_red.get_interrupt_actions(1)
    assert _filter_by_type(acts_red, "chi") == []
    assert _filter_by_type(acts_red, "pon") == ['<action type="pon" tile="5m" />']


def test_py_rust_table_and_vecenv_no_deadend_parity():
    """Run lockstep Python vs Rust games + check no call ever leaves zero legal discards."""
    import random
    from src.tasks.mahjong.claims import _resolve_claims
    from src.tasks.mahjong.table import ACTION_RE

    n_calls = 0
    for seed in range(400):
        random.seed(seed)
        py = PyMahjongTable(randomize_round=True)
        py.text_obs = False
        rs = riichi_rs.Table(seed, True)
        rng = random.Random(seed + 77)
        for _ in range(600):
            if py.finished:
                break
            pid = py.turn
            pa = py.get_legal_actions(pid)
            ra = rs.get_legal_actions(pid)
            assert pa == ra, (seed, pid, pa, ra)
            assert pa, f"dead-end hand reached on seed={seed}, pid={pid}, hand={py.hands[pid]}, kuikae={py.kuikae}"
            a = pa[rng.randrange(len(pa))]
            _, _, done, info = py.step(pid, a)
            _, rdone, _ = rs.step(pid, a)
            assert done == rdone
            if done:
                break
            if not (info.get("discarded") or info.get("chankan")):
                continue
            cands = []
            for off in range(1, 4):
                other = (pid + off) % 4
                po = py.get_interrupt_actions(other)
                ro = rs.get_interrupt_actions(other)
                assert po == ro, (seed, other, po, ro)
                if len(po) <= 1:
                    continue
                chosen = po[rng.randrange(len(po))]
                m = ACTION_RE.search(chosen)
                if m.group(1) in ("chi", "pon"):
                    n_calls += 1
                cands.append({"player_id": other, "parsed": chosen, "type": m.group(1), "reward": 0.0})
            if not cands:
                if py.pending_kan:
                    py.resolve_pending_kan()
                    rs.resolve_pending_kan()
                else:
                    _, rd = py.advance_turn()
                    rrd = rs.advance_turn()
                    assert rd == rrd
                    if rd:
                        break
                continue
            executed, done = _resolve_claims(py, cands)
            rexec, rdone, _ = rs.resolve_claims([(c["player_id"], c["parsed"]) for c in cands])
            assert [c["player_id"] for c in executed] == rexec and done == rdone
            if done:
                break
            if not executed:
                if py.pending_kan:
                    py.resolve_pending_kan()
                    rs.resolve_pending_kan()
                else:
                    _, rd = py.advance_turn()
                    rrd = rs.advance_turn()
                    assert rd == rrd
                    if rd:
                        break
    assert n_calls > 100


def test_vecenv_determinism_and_numpy_step_api():
    """Same seeds + same deterministic policy => bit-identical finished games across runs & API forms."""
    seeds = list(range(50000, 50256))

    def run_once(use_numpy: bool):
        env = riichi_rs.VecEnv(seeds, k=64, variant="v3r")
        out = {}
        while not env.done():
            planes, scalars, mask, seats, games = env.observe()
            # deterministic policy: pick first legal slot
            acts = mask.argmax(axis=1).astype(np.int64)
            lps = np.zeros(mask.shape[0], dtype=np.float32)
            if use_numpy:
                env.step(acts, lps)
            else:
                env.step(acts.tolist(), lps.tolist())
            for g in env.drain_finished():
                out[g["seed"]] = (
                    g["result"],
                    g["points"],
                    g["n_discards"],
                    len(g["episodes"]),
                    [(e["key"], e["planes"].shape, int(e["planes"].sum()), float(e["returns"].sum())) for e in g["episodes"]],
                )
        return out

    a = run_once(use_numpy=True)
    b = run_once(use_numpy=False)
    assert a == b
    assert len(a) == len(seeds)


def test_vecenv_encode_u8_exact_parity_all_variants():
    """Every plane emitted by VecEnv (direct encode_u8) equals quantize_planes(Table.encode)."""
    for variant in ("v1r", "v3r", "v3rh", "v3rg"):
        seeds = list(range(60000, 60032))
        env = riichi_rs.VecEnv(seeds, k=16, variant=variant)
        planes, scalars, mask, seats, games = env.observe()
        slot_seeds = env.slot_seeds()
        for row in range(planes.shape[0]):
            s = slot_seeds[int(games[row])]
            t = riichi_rs.Table(int(s), True)
            rp, rsc = t.encode(int(seats[row]), variant)
            expected_u8 = np.rint(np.asarray(rp, dtype=np.float32) * riichi_rs.PLANE_Q).astype(np.uint8)
            assert np.array_equal(planes[row], expected_u8), (variant, row)
            assert np.array_equal(scalars[row], np.asarray(rsc, dtype=np.float32)), (variant, row)


def test_m46_first_mask_parity():
    """riichi_rs.m46_first_mask matches m46_native.first_mask for dim=46 and dim=83."""
    env = riichi_rs.VecEnv(list(range(70000, 70128)), k=64, variant="v3r")
    checked = 0
    while not env.done() and checked < 1000:
        planes, scalars, mask, seats, games = env.observe()
        called = m46_native.called_from_planes(planes)
        ref = m46_native.first_mask(mask, called)
        got46 = riichi_rs.m46_first_mask(mask, called)
        got83 = riichi_rs.m46_first_mask(mask, called, dim=83)
        assert np.array_equal(got46, ref)
        assert got83.shape == (mask.shape[0], 83)
        assert np.array_equal(got83[:, :46], ref)
        assert not got83[:, 46:].any()
        checked += mask.shape[0]
        acts = mask.argmax(axis=1).astype(np.int64)
        env.step(acts, np.zeros(mask.shape[0], dtype=np.float32))
        env.drain_finished()
    assert checked >= 1000
