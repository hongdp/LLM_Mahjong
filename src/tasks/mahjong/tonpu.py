"""East-only (tonpu / 東風戦) and configurable match layer over the single-deal engine (exp138).

Mirrors `rust/riichi_rs/src/hanchan.rs` (`MatchState::new_with_config`) without modifying
`src/tasks/mahjong/hanchan.py` or any engine file (fingerprints untouched).
"""

from __future__ import annotations

import math
import random
import re
from typing import List, Optional, Sequence

from src.tasks.mahjong.hanchan import (
    HanchanResult,
    TrainHanchanTable,
    UMA,
    nagashi_players,
    rank_order,
)


def _round_half_away(x: float) -> int:
    return int(math.floor(x + 0.5)) if x >= 0.0 else -int(math.floor(-x + 0.5))


class TonpuMatchState:
    """Between-deal bookkeeping mirroring Rust `hanchan::MatchState::new_with_config`."""

    def __init__(
        self,
        max_deals: int = 24,
        max_winds: int = 1,
        uma: Optional[Sequence[int]] = None,
        point_weight: float = 1.0,
        sudden_death: bool = False,
        agari_yame: bool = False,
    ):
        self.points = [25000, 25000, 25000, 25000]
        self.dealer = 0
        self.rw = 0
        self.honba = 0
        self.kyotaku = 0
        self.start_dealer = 0
        self.n = 0
        self.max_deals = int(max_deals)
        self.max_winds = max(1, int(max_winds))
        if uma is None:
            self.uma = list(UMA)
        else:
            uma_list = [int(x) for x in uma]
            if len(uma_list) != 4:
                raise ValueError("uma must have 4 ints [1st, 2nd, 3rd, 4th]")
            self.uma = uma_list
        self.point_weight = float(point_weight)
        self.sudden_death = bool(sudden_death)
        self.agari_yame = bool(agari_yame)
        self.done = False
        self.busted = False
        self.deals: List[dict] = []

    def begin_deal(self):
        self.n += 1
        return self.dealer, self.rw, self.points, self.kyotaku

    def settle(self, table) -> None:
        r = table.result_summary or ""
        dealer, honba = self.dealer, self.honba
        winners = [int(m) for m in re.findall(r"玩家(\d)\s*(?:自摸|荣和|抢杠)", r)]
        dealt_in = re.search(r"放铳:玩家(\d)", r)
        points = list(table.points)
        if winners and honba > 0:
            for w in set(winners):
                if dealt_in:
                    loser = int(dealt_in.group(1))
                    points[w] += 300 * honba
                    points[loser] -= 300 * honba
                else:
                    for p in range(4):
                        if p != w:
                            points[w] += 100 * honba
                            points[p] -= 100 * honba
        self.kyotaku = table.kyotaku if not winners else 0
        dealer_won = any(w == dealer for w in winners)
        is_draw = not winners
        is_abort = "途中流局" in r
        dealer_tenpai_at_draw = is_abort
        tenpai_seats: List[int] = []
        engine_paid_nagashi = "流局满贯" in r
        if is_draw and engine_paid_nagashi:
            sh = getattr(table, "_shanten", None)
            hands, melds = getattr(table, "hands", None), getattr(table, "melds", None)
            if callable(sh) and hands is not None and melds is not None:
                dealer_tenpai_at_draw = sh(hands[dealer], len(melds[dealer])) <= 0
        if is_draw and not is_abort and not engine_paid_nagashi:
            m = re.search(r"流局 \| 听牌: \[([^\]]*)\]", r)
            if m:
                tenpai_seats = [
                    int(x.strip().replace("玩家", ""))
                    for x in m.group(1).split(",") if x.strip()
                ]
                dealer_tenpai_at_draw = dealer in tenpai_seats
            nagashi = nagashi_players(table)
            if nagashi:
                nt = len(tenpai_seats)
                if 0 < nt < 4:
                    for p in range(4):
                        if p in tenpai_seats:
                            points[p] -= 3000 // nt
                        else:
                            points[p] += 3000 // (4 - nt)
                for w in nagashi:
                    for p in range(4):
                        if p == w:
                            continue
                        pay = 4000 if (w == dealer or p == dealer) else 2000
                        points[p] -= pay
                        points[w] += pay
        self.points = points
        self.deals.append({
            "deal": self.n, "wind": self.rw, "dealer": dealer,
            "honba": honba, "result": r, "points_after": list(points),
        })
        if min(points) < 0:
            self.busted = True
            self.done = True
            return
        all_last = (
            self.rw >= self.max_winds
            or (self.rw == self.max_winds - 1 and self.dealer == (self.start_dealer + 3) % 4)
        )
        limit_rw = self.max_winds + (1 if self.sudden_death else 0)
        if dealer_won or (is_draw and dealer_tenpai_at_draw):
            if (
                self.agari_yame
                and all_last
                and rank_order(self.points, self.start_dealer)[0] == dealer
                and self.points[dealer] >= 30000
            ):
                self.done = True
                return
            if self.sudden_death and self.rw >= self.max_winds and any(p >= 30000 for p in self.points):
                self.done = True
                return
            self.honba += 1
        else:
            self.honba = self.honba + 1 if is_draw else 0
            if self.sudden_death and self.rw >= self.max_winds and any(p >= 30000 for p in self.points):
                self.done = True
                return
            self.dealer = (self.dealer + 1) % 4
            if self.dealer == self.start_dealer:
                next_rw = self.rw + 1
                if next_rw >= self.max_winds and not (
                    self.sudden_death and next_rw < limit_rw and all(p < 30000 for p in self.points)
                ):
                    self.done = True
                    return
                self.rw = next_rw
        if self.rw >= limit_rw or self.n >= self.max_deals:
            self.done = True

    def result(self) -> HanchanResult:
        res = HanchanResult()
        res.deals = self.deals
        res.busted = self.busted
        points = list(self.points)
        if self.kyotaku > 0:
            top = rank_order(points, self.start_dealer)[0]
            points[top] += self.kyotaku
        res.final_points = points
        order = rank_order(points, self.start_dealer)
        res.placements = [0] * 4
        for rank, seat in enumerate(order):
            res.placements[seat] = rank + 1
        res.uma_points = [
            _round_half_away((points[s] - 25000) * self.point_weight) + self.uma[res.placements[s] - 1]
            for s in range(4)
        ]
        return res


def play_tonpu_gen(
    match_seed: int,
    shaping: bool = False,
    max_deals: int = 24,
    max_winds: int = 1,
    uma: Optional[Sequence[int]] = None,
    point_weight: float = 1.0,
    sudden_death: bool = False,
    agari_yame: bool = False,
    reward_scale: Optional[float] = None,
):
    """Vectorized-rollout East-only / configurable match generator mirroring Rust `VecEnv`."""
    from src.agents.dnn.selfplay import play_game_gen, DnnGame
    from src.tasks.mahjong.table import PyMahjongTable

    ms = TonpuMatchState(
        max_deals=max_deals,
        max_winds=max_winds,
        uma=uma,
        point_weight=point_weight,
        sudden_death=sudden_death,
        agari_yame=agari_yame,
    )
    rscale = PyMahjongTable.REWARD_SCALE if reward_scale is None else float(reward_scale)
    match = DnnGame()
    deal_facts = []
    while not ms.done:
        dealer, rw, points, kyotaku = ms.begin_deal()
        random.seed(match_seed * 1000003 + ms.n)
        table = TrainHanchanTable(dealer, rw, points, kyotaku)
        table.text_obs = False
        table.honba = ms.honba
        table.max_winds = ms.max_winds
        before = list(points)
        g = yield from play_game_gen(shaping=shaping, table=table)
        ms.settle(table)
        last_deal = ms.done
        for p in range(4):
            steps = g.trajectories[p]
            if not last_deal:
                for st in steps:
                    st.is_terminal = False
            if steps:
                steps[-1].reward -= (table.final_rewards[p] if table.final_rewards else 0.0)
                steps[-1].reward += (ms.points[p] - before[p]) * ms.point_weight * rscale
            match.trajectories[p].extend(steps)
        deal_facts.append({
            "result": g.result or "", "riichi": list(g.riichi or []),
            "n_melds": list(g.n_melds or []), "n_discards": g.n_discards,
            "points": list(g.points or []), "start_points": list(g.start_points or []),
        })
    res = ms.result()
    for p in range(4):
        if match.trajectories[p]:
            last = match.trajectories[p][-1]
            raw_scaled = (ms.points[p] - 25000) * ms.point_weight
            last.reward += (res.uma_points[p] - raw_scaled) * rscale
            last.is_terminal = True
    final = deal_facts[-1] if deal_facts else {}
    match.result = final.get("result", "")
    match.points = res.final_points
    match.riichi = final.get("riichi", [False] * 4)
    match.n_melds = final.get("n_melds", [0] * 4)
    match.n_discards = final.get("n_discards", 0)
    match.start_points = [25000] * 4
    match.deals = deal_facts
    match.hanchan = {
        "placements": res.placements,
        "uma_points": res.uma_points,
        "busted": res.busted,
        "n_deals": len(res.deals),
    }
    return match
