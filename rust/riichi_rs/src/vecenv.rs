//! Vectorized self-play driver: K interleaved single-deal games whose pending
//! decisions are exposed as one observation batch per round. Mirrors
//! parallel_rollout._worker_vectorized + selfplay.play_game_gen + _package_game
//! (mirror self-play: four learner seats, one temperature, native action space).
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use rayon::prelude::*;

use crate::encoder::{encode_u8, planes_of, potential, scalars_of, ACTION_DIM};
use crate::hanchan::{DealFact, MatchResult, MatchState};
use crate::table::{resolve_claims_native, NativeAction, Table, REWARD_SCALE};

const MASK_WORDS: usize = 6; // 6 * 64 = 384 >= ACTION_DIM (374)

#[derive(Clone)]
struct Cfg {
    shaping: bool,
    variant: String,
    n_planes: usize,
    n_scalars: usize,
}

/// Struct-of-arrays trajectory storage for one seat.
/// Zero per-step heap allocations and zero-copy handoff to numpy in drain_finished().
#[derive(Default)]
struct SeatTraj {
    planes: Vec<u8>,          // flat [len * n_planes * 34] (quantised by PLANE_Q)
    scalars: Vec<f32>,        // flat [len * n_scalars]
    mask_bits: Vec<[u64; MASK_WORDS]>, // bit-packed 374-bit legal mask (48 B/step)
    actions: Vec<i64>,
    logprobs: Vec<f32>,
    rewards: Vec<f64>,
    phis: Vec<f64>,
    len: usize,
}

impl SeatTraj {
    fn with_capacity(steps: usize, n_planes: usize, n_scalars: usize) -> Self {
        if steps == 0 {
            return Self::default();
        }
        Self {
            planes: Vec::with_capacity(steps * n_planes * 34),
            scalars: Vec::with_capacity(steps * n_scalars),
            mask_bits: Vec::with_capacity(steps),
            actions: Vec::with_capacity(steps),
            logprobs: Vec::with_capacity(steps),
            rewards: Vec::with_capacity(steps),
            phis: Vec::with_capacity(steps),
            len: 0,
        }
    }

    #[inline]
    fn push_pending(&mut self, table: &Table, seat: usize, cfg: &Cfg, mask_bits: [u64; MASK_WORDS]) {
        let p_len = cfg.n_planes * 34;
        let p_off = self.planes.len();
        self.planes.reserve(p_len);
        // SAFETY: encode_u8 immediately initializes every byte via planes.fill(0).
        unsafe { self.planes.set_len(p_off + p_len); }

        let s_off = self.scalars.len();
        self.scalars.reserve(cfg.n_scalars);
        // SAFETY: encode_u8 immediately initializes every float via scalars.fill(0.0).
        unsafe { self.scalars.set_len(s_off + cfg.n_scalars); }

        encode_u8(table, seat, &cfg.variant, &mut self.planes[p_off..p_off + p_len], &mut self.scalars[s_off..s_off + cfg.n_scalars]);
        let phi = if cfg.shaping { potential(table, seat) } else { 0.0 };
        self.mask_bits.push(mask_bits);
        self.actions.push(0);
        self.logprobs.push(0.0);
        self.rewards.push(0.0);
        self.phis.push(phi);
        self.len += 1;
    }

    #[inline]
    fn set_last(&mut self, action: i64, logprob: f32, reward: f64) {
        let idx = self.len - 1;
        self.actions[idx] = action;
        self.logprobs[idx] = logprob;
        self.rewards[idx] = reward;
    }

    #[inline]
    fn add_last_reward(&mut self, delta: f64) {
        if self.len > 0 {
            self.rewards[self.len - 1] += delta;
        }
    }
}

#[derive(Clone, Copy)]
struct RowRef {
    seat: u8,
    interrupt: bool,
    act_start: u16,
    act_len: u16,
}

enum Phase {
    Turn,
    Interrupt,
}

struct Game {
    table: Table,
    seed: u64,
    slot: usize, // table slot hosting this game (exp103: Python-side per-slot state)
    traj: [SeatTraj; 4],
    phase: Phase,
    guard: usize,
    // per-round decision bookkeeping (reused buffers, cleared each round)
    rows: Vec<RowRef>,
    row_actions: Vec<(u16, NativeAction)>,
    scratch_actions: Vec<NativeAction>,
    // hanchan mode (play_hanchan_gen)
    ms: Option<MatchState>,
    deal_facts: Vec<DealFact>,
    deal_start_len: [usize; 4],
    deal_ends: [Vec<(usize, usize)>; 4],
}

struct Finished {
    seed: u64,
    slot: usize,
    episodes: Vec<(usize, SeatTraj)>, // (seat, SoA trajectory)
    result: String,
    riichi: [bool; 4],
    n_melds: [usize; 4],
    n_discards: usize,
    points: [i64; 4],
    start_points: [i64; 4],
    hanchan: Option<MatchResult>,
    deals: Vec<DealFact>,
    deal_ends: [Vec<(usize, usize)>; 4],
}

#[pyclass(name = "VecEnv")]
pub struct VecEnv {
    queue: std::collections::VecDeque<u64>,
    active: Vec<Option<Game>>,
    k: usize,
    gamma: f64,
    shaping: bool,
    shaping_scale: f64,
    randomize_round: bool,
    variant: String,
    finished: Vec<Finished>,
    n_started: usize,
    hanchan: bool,
    max_deals: usize,
    max_winds: usize,
    uma: [i64; 4],
    point_weight: f64,
    sudden_death: bool,
    agari_yame: bool,
    reward_scale: f64,
    houjuu_extra: f64,
    houjuu_by_shanten: [f64; 3],
    seat_styles: std::collections::HashMap<u64, [[f64; 2]; 4]>, // exp89: per-seed (tau_d, tau_a) x 4 seats
    offsets_buf: Vec<(usize, usize)>,
}

/// Build bit-packed legal mask and deduplicated (slot, action) entries (first action wins a slot).
#[inline]
fn build_mask_native(acts: &[NativeAction], out_actions: &mut Vec<(u16, NativeAction)>) -> ([u64; MASK_WORDS], u16, u16) {
    let mut bits = [0u64; MASK_WORDS];
    let start = out_actions.len() as u16;
    for &a in acts {
        let idx = a.to_slot();
        let w = idx >> 6;
        let b = 1u64 << (idx & 63);
        if (bits[w] & b) != 0 {
            continue;
        }
        bits[w] |= b;
        out_actions.push((idx as u16, a));
    }
    let len = (out_actions.len() as u16) - start;
    (bits, start, len)
}

/// Compile-time lookup table: 1 mask byte -> 8 bool bytes (8-byte copy per word byte).
const BYTE_TO_BOOL8: [[bool; 8]; 256] = {
    let mut t = [[false; 8]; 256];
    let mut b = 0usize;
    while b < 256 {
        let mut i = 0usize;
        while i < 8 {
            t[b][i] = ((b >> i) & 1) != 0;
            i += 1;
        }
        b += 1;
    }
    t
};

/// Unpack a 374-bit mask into `dst` (len == ACTION_DIM) using 8-byte LUT copies.
#[inline]
fn unpack_mask_row(bits: &[u64; MASK_WORDS], dst: &mut [bool]) {
    debug_assert!(dst.len() == ACTION_DIM);
    for w in 0..5usize {
        let bytes = bits[w].to_le_bytes();
        let base = w * 64;
        for k in 0..8usize {
            dst[base + k * 8..base + k * 8 + 8].copy_from_slice(&BYTE_TO_BOOL8[bytes[k] as usize]);
        }
    }
    let bytes = bits[5].to_le_bytes();
    for k in 0..6usize {
        dst[320 + k * 8..320 + k * 8 + 8].copy_from_slice(&BYTE_TO_BOOL8[bytes[k] as usize]);
    }
    // remaining 6 bits: 368..374
    dst[368..374].copy_from_slice(&BYTE_TO_BOOL8[bytes[6] as usize][..6]);
}

#[inline]
fn find_action(entries: &[(u16, NativeAction)], slot_idx: i64) -> NativeAction {
    if (0..ACTION_DIM as i64).contains(&slot_idx) {
        let target = slot_idx as u16;
        for &(s, a) in entries {
            if s == target {
                return a;
            }
        }
    }
    NativeAction::Skip
}

fn deal_fact(t: &Table, n: usize) -> DealFact {
    let de = t.deal_end.clone().unwrap_or_default();
    DealFact {
        result: t.result_summary.clone(),
        riichi: t.riichi,
        n_melds: [t.melds[0].len(), t.melds[1].len(), t.melds[2].len(), t.melds[3].len()],
        n_discards: t.discard_count.iter().sum(),
        points: t.points,
        start_points: t.start_points,
        dealer: t.dealer,
        rw: t.round_wind_idx,
        honba: t.honba,
        kyotaku: t.start_kyotaku,
        n,
        houjuu: de.houjuu,
        winners: de.winners.clone(),
    }
}

/// A deal ended. Single deal: the game is over. Hanchan: pay this deal's driver
/// point delta on each seat's last step of the deal (play_hanchan_gen, credit=None),
/// advance the match and either start the next deal (returns false) or end (true).
fn deal_done(g: &mut Game, reward_scale: f64) -> bool {
    let Some(ms) = g.ms.as_mut() else { return true };
    let before = ms.points;
    ms.settle(&g.table);
    let deal_idx = g.deal_facts.len();
    for p in 0..4 {
        if g.traj[p].len > g.deal_start_len[p] {
            g.traj[p].add_last_reward((ms.points[p] - before[p]) as f64 * ms.point_weight * reward_scale);
            g.deal_ends[p].push((deal_idx, g.traj[p].len - 1));
        }
    }
    g.deal_facts.push(deal_fact(&g.table, ms.n));
    if ms.done {
        return true;
    }
    let (dealer, rw, pts, kyo) = ms.begin_deal();
    let honba = ms.honba;
    let max_winds = ms.max_winds;
    let n = ms.n as u64;
    let hx = g.table.houjuu_extra;
    let hs = g.table.houjuu_by_shanten;
    let st = g.table.seat_style;
    g.table = Table::new_hanchan(g.seed.wrapping_mul(1_000_003).wrapping_add(n), dealer, rw, pts, kyo, honba);
    g.table.max_winds = max_winds;
    g.table.houjuu_extra = hx;
    g.table.houjuu_by_shanten = hs;
    g.table.seat_style = st;
    g.phase = Phase::Turn;
    g.guard = 0;
    g.rows.clear();
    g.row_actions.clear();
    for p in 0..4 {
        g.deal_start_len[p] = g.traj[p].len;
    }
    false
}

fn finish(g: Game, reward_scale: f64) -> Finished {
    let t = &g.table;
    let mut traj = g.traj;
    let mut hanchan = None;
    let mut points = t.points;
    let mut start_points = t.start_points;
    if let Some(ms) = &g.ms {
        let res = ms.result();
        for p in 0..4 {
            if traj[p].len > 0 {
                let raw_scaled = (ms.points[p] - 25000) as f64 * ms.point_weight;
                traj[p].add_last_reward((res.uma_points[p] as f64 - raw_scaled) * reward_scale);
            }
        }
        points = res.final_points;
        start_points = [25000; 4];
        hanchan = Some(res);
    } else if let Some(fr) = t.final_rewards {
        for p in 0..4 {
            if traj[p].len > 0 {
                traj[p].add_last_reward(fr[p]);
            }
        }
    }
    let mut episodes = Vec::with_capacity(4);
    for (p, st) in traj.into_iter().enumerate() {
        if st.len > 0 {
            episodes.push((p, st));
        }
    }
    Finished {
        seed: g.seed,
        slot: g.slot,
        episodes,
        result: t.result_summary.clone(),
        riichi: t.riichi,
        n_melds: [t.melds[0].len(), t.melds[1].len(), t.melds[2].len(), t.melds[3].len()],
        n_discards: t.discard_count.iter().sum(),
        points,
        start_points,
        hanchan,
        deals: g.deal_facts,
        deal_ends: g.deal_ends,
    }
}

/// Bring a game to a state with pending decisions; returns true when it finished instead.
fn settle_to_decision(g: &mut Game, cfg: &Cfg) -> bool {
    loop {
        if g.table.finished {
            return true;
        }
        match g.phase {
            Phase::Turn => {
                if g.guard >= 600 {
                    return true;
                }
                let pid = g.table.turn;
                g.table.get_legal_actions_native(pid, &mut g.scratch_actions);
                if g.scratch_actions.is_empty() {
                    return true;
                }
                let (mask_bits, act_start, act_len) = build_mask_native(&g.scratch_actions, &mut g.row_actions);
                g.traj[pid].push_pending(&g.table, pid, cfg, mask_bits);
                g.guard += 1;
                g.rows.push(RowRef { seat: pid as u8, interrupt: false, act_start, act_len });
                return false;
            }
            Phase::Interrupt => {
                let pid = g.table.last_discarder.or_else(|| g.table.pending_kan.as_ref().map(|k| k.player)).unwrap_or(g.table.turn);
                let mut any = false;
                for off in 1..4 {
                    let other = (pid + off) % 4;
                    g.table.get_interrupt_actions_native_cached(other, &mut g.scratch_actions);
                    if g.scratch_actions.len() <= 1 {
                        continue;
                    }
                    any = true;
                    let (mask_bits, act_start, act_len) = build_mask_native(&g.scratch_actions, &mut g.row_actions);
                    g.traj[other].push_pending(&g.table, other, cfg, mask_bits);
                    g.rows.push(RowRef { seat: other as u8, interrupt: true, act_start, act_len });
                }
                if any {
                    return false;
                }
                if g.table.pending_kan.is_some() {
                    g.table.resolve_pending_kan();
                } else if g.table.advance_turn() {
                    return true;
                }
                g.phase = Phase::Turn;
            }
        }
    }
}

/// Apply this round's answers for one game; returns true when the game finished.
fn apply_round(g: &mut Game, actions: &[i64], logprobs: &[f32]) -> bool {
    if g.rows.is_empty() {
        return false;
    }
    if !g.rows[0].interrupt {
        let r = g.rows[0];
        let seat = r.seat as usize;
        let slot_idx = actions[0];
        let start = r.act_start as usize;
        let end = start + r.act_len as usize;
        let act = find_action(&g.row_actions[start..end], slot_idx);
        g.rows.clear();
        g.row_actions.clear();
        let (rewards, done, info) = g.table.step_native(seat, act);
        g.traj[seat].set_last(slot_idx, logprobs[0], rewards[seat]);
        if done {
            return true;
        }
        g.phase = if info.discarded || info.chankan.is_some() { Phase::Interrupt } else { Phase::Turn };
        false
    } else {
        let mut cands = [(0usize, NativeAction::Skip); 3];
        let n = g.rows.len();
        debug_assert!(n <= 3);
        for i in 0..n {
            let r = g.rows[i];
            let start = r.act_start as usize;
            let end = start + r.act_len as usize;
            cands[i] = (r.seat as usize, find_action(&g.row_actions[start..end], actions[i]));
        }
        let (executed, done, rews) = resolve_claims_native(&mut g.table, &cands[..n]);
        for i in 0..n {
            let seat = g.rows[i].seat as usize;
            g.traj[seat].set_last(actions[i], logprobs[i], rews[i]);
        }
        g.rows.clear();
        g.row_actions.clear();
        if done {
            return true;
        }
        if executed.is_empty() {
            if g.table.pending_kan.is_some() {
                g.table.resolve_pending_kan();
            } else if g.table.advance_turn() {
                return true;
            }
        }
        g.phase = Phase::Turn;
        false
    }
}

fn make_game(
    seed: u64,
    slot: usize,
    hanchan: bool,
    max_deals: usize,
    max_winds: usize,
    uma: [i64; 4],
    point_weight: f64,
    sudden_death: bool,
    agari_yame: bool,
    randomize_round: bool,
    houjuu_extra: f64,
    houjuu_by_shanten: [f64; 3],
    seat_style: Option<[[f64; 2]; 4]>,
    prealloc_steps: usize,
    n_planes: usize,
    n_scalars: usize,
) -> Game {
    let (mut table, ms) = if hanchan {
        let mut ms = MatchState::new_with_config(max_deals, max_winds, uma, point_weight, sudden_death, agari_yame);
        let (dealer, rw, pts, kyo) = ms.begin_deal();
        let honba = ms.honba;
        let mut t = Table::new_hanchan(seed.wrapping_mul(1_000_003).wrapping_add(ms.n as u64), dealer, rw, pts, kyo, honba);
        t.max_winds = ms.max_winds;
        (t, Some(ms))
    } else {
        (Table::new_seeded(seed, randomize_round), None)
    };
    table.houjuu_extra = houjuu_extra;
    table.houjuu_by_shanten = houjuu_by_shanten;
    if let Some(st) = seat_style {
        table.seat_style = st;
    }
    let traj = [
        SeatTraj::with_capacity(prealloc_steps, n_planes, n_scalars),
        SeatTraj::with_capacity(prealloc_steps, n_planes, n_scalars),
        SeatTraj::with_capacity(prealloc_steps, n_planes, n_scalars),
        SeatTraj::with_capacity(prealloc_steps, n_planes, n_scalars),
    ];
    Game {
        table,
        seed,
        slot,
        traj,
        phase: Phase::Turn,
        guard: 0,
        rows: Vec::with_capacity(3),
        row_actions: Vec::with_capacity(32),
        scratch_actions: Vec::with_capacity(32),
        ms,
        deal_facts: Vec::new(),
        deal_start_len: [0; 4],
        deal_ends: Default::default(),
    }
}

impl VecEnv {
    fn cfg(&self) -> Cfg {
        Cfg { shaping: self.shaping, variant: self.variant.clone(), n_planes: planes_of(&self.variant), n_scalars: scalars_of(&self.variant) }
    }

    #[inline]
    fn prealloc_steps(&self) -> usize {
        if self.k <= 4096 { 22 } else { 0 }
    }

    /// Fill empty slots from `queue` and settle ONLY the newly filled games (avoids a full
    /// rayon barrier across all K slots for the ~1% of games that finished this round).
    fn fill_and_settle(&mut self, cfg: &Cfg) {
        let pre = self.prealloc_steps();
        let mut filled = Vec::new();
        for slot in 0..self.k {
            if self.active[slot].is_none() {
                if let Some(seed) = self.queue.pop_front() {
                    let st = self.seat_styles.get(&seed).copied();
                    self.active[slot] = Some(make_game(
                        seed,
                        slot,
                        self.hanchan,
                        self.max_deals,
                        self.max_winds,
                        self.uma,
                        self.point_weight,
                        self.sudden_death,
                        self.agari_yame,
                        self.randomize_round,
                        self.houjuu_extra,
                        self.houjuu_by_shanten,
                        st,
                        pre,
                        cfg.n_planes,
                        cfg.n_scalars,
                    ));
                    self.n_started += 1;
                    filled.push(slot);
                }
            }
        }
        while !filled.is_empty() {
            let mut empty = Vec::new();
            for &slot in &filled {
                let mut fin_opt = None;
                if let Some(g) = self.active[slot].as_mut() {
                    let mut done = settle_to_decision(g, cfg);
                    while done {
                        if deal_done(g, self.reward_scale) {
                            fin_opt = self.active[slot].take().map(|gg| finish(gg, self.reward_scale));
                            break;
                        }
                        done = settle_to_decision(g, cfg);
                    }
                }
                if let Some(f) = fin_opt {
                    self.finished.push(f);
                    empty.push(slot);
                }
            }
            filled.clear();
            for slot in empty {
                if let Some(seed) = self.queue.pop_front() {
                    let st = self.seat_styles.get(&seed).copied();
                    self.active[slot] = Some(make_game(
                        seed,
                        slot,
                        self.hanchan,
                        self.max_deals,
                        self.max_winds,
                        self.uma,
                        self.point_weight,
                        self.sudden_death,
                        self.agari_yame,
                        self.randomize_round,
                        self.houjuu_extra,
                        self.houjuu_by_shanten,
                        st,
                        pre,
                        cfg.n_planes,
                        cfg.n_scalars,
                    ));
                    self.n_started += 1;
                    filled.push(slot);
                }
            }
        }
    }

    fn fill_slots(&mut self, cfg: &Cfg) {
        let pre = self.prealloc_steps();
        for slot in 0..self.k {
            if self.active[slot].is_none() {
                if let Some(seed) = self.queue.pop_front() {
                    let st = self.seat_styles.get(&seed).copied();
                    self.active[slot] = Some(make_game(
                        seed,
                        slot,
                        self.hanchan,
                        self.max_deals,
                        self.max_winds,
                        self.uma,
                        self.point_weight,
                        self.sudden_death,
                        self.agari_yame,
                        self.randomize_round,
                        self.houjuu_extra,
                        self.houjuu_by_shanten,
                        st,
                        pre,
                        cfg.n_planes,
                        cfg.n_scalars,
                    ));
                    self.n_started += 1;
                }
            }
        }
    }

    /// Settle every active game without pending rows (chunked parallel), collecting finished ones.
    fn settle_all(&mut self, cfg: &Cfg) {
        let min_len = (self.k / 16).max(32);
        let finished: Vec<Finished> = self.active.par_iter_mut().with_min_len(min_len)
            .filter_map(|slot| {
                let g = slot.as_mut()?;
                if !g.rows.is_empty() {
                    return None;
                }
                let mut done = settle_to_decision(g, cfg);
                while done {
                    if deal_done(g, self.reward_scale) {
                        let g = slot.take().unwrap();
                        return Some(finish(g, self.reward_scale));
                    }
                    done = settle_to_decision(g, cfg);
                }
                None
            })
            .collect();
        self.finished.extend(finished);
    }

    fn total_rows(&self) -> usize {
        self.active.iter().map(|g| g.as_ref().map_or(0, |g| g.rows.len())).sum()
    }
}

/// Helper to accept either a contiguous numpy array or a Python list without overhead on the numpy path.
fn extract_i64(obj: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    obj.extract::<Vec<i64>>()
}

fn extract_f32(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f32>> {
    obj.extract::<Vec<f32>>()
}

struct ObsSlice<'a> {
    game: &'a Game,
    slot: usize,
    planes: &'a mut [u8],
    scalars: &'a mut [f32],
    mask: &'a mut [bool],
    seats: &'a mut [i32],
    games: &'a mut [i32],
}

#[pymethods]
impl VecEnv {
    #[new]
    #[pyo3(signature = (seeds, k, gamma=0.995, shaping=false, shaping_scale=1.0, randomize_round=true, variant="v1r".to_string(), hanchan=false, max_deals=24, houjuu_extra=0.0, seat_styles=None, houjuu_by_shanten=None, max_winds=2, uma=None, point_weight=1.0, sudden_death=false, agari_yame=false, reward_scale=None))]
    fn new(seeds: Vec<u64>, k: usize, gamma: f64, shaping: bool, shaping_scale: f64, randomize_round: bool, variant: String, hanchan: bool, max_deals: usize, houjuu_extra: f64, seat_styles: Option<Vec<Vec<f64>>>, houjuu_by_shanten: Option<Vec<f64>>, max_winds: usize, uma: Option<Vec<i64>>, point_weight: f64, sudden_death: bool, agari_yame: bool, reward_scale: Option<f64>) -> PyResult<Self> {
        if hanchan && shaping {
            return Err(pyo3::exceptions::PyValueError::new_err("hanchan VecEnv: PBRS shaping is per-deal and not supported across a match"));
        }
        let uma_arr = match uma {
            None => crate::hanchan::UMA,
            Some(v) if v.len() == 4 => [v[0], v[1], v[2], v[3]],
            Some(_) => return Err(pyo3::exceptions::PyValueError::new_err("uma must be 4 ints [1st,2nd,3rd,4th]")),
        };
        let rscale = reward_scale.unwrap_or(REWARD_SCALE);
        let hbs = match houjuu_by_shanten {
            None => [0.0; 3],
            Some(v) if v.len() == 3 => [v[0], v[1], v[2]],
            Some(_) => return Err(pyo3::exceptions::PyValueError::new_err("houjuu_by_shanten must be [p_tenpai, p_1shanten, p_far]")),
        };
        let mut style_map = std::collections::HashMap::new();
        if let Some(st) = seat_styles {
            if st.len() != seeds.len() {
                return Err(pyo3::exceptions::PyValueError::new_err("seat_styles must align with seeds (one list of 8 floats per seed)"));
            }
            for (s, v) in seeds.iter().zip(st.iter()) {
                if v.len() != 8 {
                    return Err(pyo3::exceptions::PyValueError::new_err("each seat_styles entry must be [d0,a0,d1,a1,d2,a2,d3,a3]"));
                }
                style_map.insert(*s, [[v[0], v[1]], [v[2], v[3]], [v[4], v[5]], [v[6], v[7]]]);
            }
        }
        let mut env = VecEnv {
            queue: seeds.into_iter().collect(),
            active: (0..k).map(|_| None).collect(),
            k, gamma, shaping, shaping_scale, randomize_round, variant,
            finished: Vec::new(),
            n_started: 0,
            hanchan, max_deals,
            max_winds: max_winds.max(1),
            uma: uma_arr,
            point_weight,
            sudden_death,
            agari_yame,
            reward_scale: rscale,
            houjuu_extra,
            houjuu_by_shanten: hbs,
            seat_styles: style_map,
            offsets_buf: Vec::with_capacity(k),
        };
        let cfg = env.cfg();
        env.fill_slots(&cfg);
        env.settle_all(&cfg);
        while env.active.iter().any(|g| g.is_none()) && !env.queue.is_empty() {
            env.fill_slots(&cfg);
            env.settle_all(&cfg);
        }
        Ok(env)
    }

    /// PIMC rollouts: one game per supplied table (all active at once), each forced to
    /// take `first_actions[i]` for `seats[i]` first (a turn-phase action: discard /
    /// riichi / tsumo / kan), then played out by the caller's policy to the end of the
    /// deal. `seed` per game = its index, so drain_finished() keys match the input order.
    #[staticmethod]
    #[pyo3(signature = (tables, seats, first_actions, gamma=0.995, variant="v1r".to_string()))]
    fn from_tables(tables: Vec<PyRef<crate::pytable::PyTable>>, seats: Vec<usize>, first_actions: Vec<String>, gamma: f64, variant: String) -> PyResult<Self> {
        if tables.len() != seats.len() || tables.len() != first_actions.len() {
            return Err(pyo3::exceptions::PyValueError::new_err("tables / seats / first_actions length mismatch"));
        }
        let k = tables.len().max(1);
        let mut env = VecEnv {
            queue: std::collections::VecDeque::new(),
            active: (0..k).map(|_| None).collect(),
            k, gamma, shaping: false, shaping_scale: 1.0, randomize_round: true, variant,
            finished: Vec::new(),
            n_started: 0,
            hanchan: false, max_deals: 24,
            max_winds: 2,
            uma: crate::hanchan::UMA,
            point_weight: 1.0,
            sudden_death: false,
            agari_yame: false,
            reward_scale: REWARD_SCALE,
            houjuu_extra: 0.0,
            houjuu_by_shanten: [0.0; 3],
            seat_styles: std::collections::HashMap::new(),
            offsets_buf: Vec::with_capacity(k),
        };
        let cfg = env.cfg();
        let pre = env.prealloc_steps();
        for (i, (pt, (seat, xml))) in tables.iter().zip(seats.iter().zip(first_actions.iter())).enumerate() {
            let mut table = pt.table_clone();
            if table.finished {
                continue;
            }
            let (_rewards, done, info) = table.step(*seat, xml);
            let phase = if info.discarded || info.chankan.is_some() { Phase::Interrupt } else { Phase::Turn };
            let traj = [
                SeatTraj::with_capacity(pre, cfg.n_planes, cfg.n_scalars),
                SeatTraj::with_capacity(pre, cfg.n_planes, cfg.n_scalars),
                SeatTraj::with_capacity(pre, cfg.n_planes, cfg.n_scalars),
                SeatTraj::with_capacity(pre, cfg.n_planes, cfg.n_scalars),
            ];
            let g = Game {
                table, seed: i as u64, slot: i, traj, phase, guard: 0,
                rows: Vec::with_capacity(3), row_actions: Vec::with_capacity(32), scratch_actions: Vec::with_capacity(32),
                ms: None, deal_facts: Vec::new(), deal_start_len: [0; 4], deal_ends: Default::default(),
            };
            if done {
                env.finished.push(finish(g, env.reward_scale));
                continue;
            }
            env.active[i] = Some(g);
            env.n_started += 1;
        }
        env.settle_all(&cfg);
        Ok(env)
    }

    fn done(&self) -> bool {
        self.queue.is_empty() && self.active.iter().all(|g| g.is_none())
    }

    /// Pending decisions: (planes [B, np*34] u8 quantised by PLANE_Q, scalars [B, ns] f32, mask [B, 374] bool, seats [B], games [B]).
    fn observe<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyArray2<u8>>, Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<bool>>, Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<i32>>)> {
        let b = self.total_rows();
        let pw = planes_of(&self.variant) * 34;
        let ns = scalars_of(&self.variant);
        // SAFETY: every element is overwritten below across disjoint game slices before returning.
        let planes_arr = unsafe { PyArray2::<u8>::new_bound(py, [b, pw], false) };
        let scalars_arr = unsafe { PyArray2::<f32>::new_bound(py, [b, ns], false) };
        let mask_arr = unsafe { PyArray2::<bool>::new_bound(py, [b, ACTION_DIM], false) };
        let seats_arr = unsafe { PyArray1::<i32>::new_bound(py, [b], false) };
        let games_arr = unsafe { PyArray1::<i32>::new_bound(py, [b], false) };
        if b > 0 {
            let mut p_rem = unsafe { planes_arr.as_slice_mut()? };
            let mut s_rem = unsafe { scalars_arr.as_slice_mut()? };
            let mut m_rem = unsafe { mask_arr.as_slice_mut()? };
            let mut seat_rem = unsafe { seats_arr.as_slice_mut()? };
            let mut game_rem = unsafe { games_arr.as_slice_mut()? };
            let mut jobs: Vec<ObsSlice<'_>> = Vec::with_capacity(self.k);
            for (slot, g) in self.active.iter().enumerate() {
                let Some(g) = g else { continue };
                let n = g.rows.len();
                if n == 0 {
                    continue;
                }
                let (p, pr) = p_rem.split_at_mut(n * pw);
                let (s, sr) = s_rem.split_at_mut(n * ns);
                let (m, mr) = m_rem.split_at_mut(n * ACTION_DIM);
                let (st, str_) = seat_rem.split_at_mut(n);
                let (gm, gmr) = game_rem.split_at_mut(n);
                p_rem = pr;
                s_rem = sr;
                m_rem = mr;
                seat_rem = str_;
                game_rem = gmr;
                jobs.push(ObsSlice { game: g, slot, planes: p, scalars: s, mask: m, seats: st, games: gm });
            }
            let fill_job = |job: &mut ObsSlice<'_>| {
                for (i, r) in job.game.rows.iter().enumerate() {
                    let seat = r.seat as usize;
                    let traj = &job.game.traj[seat];
                    let idx = traj.len - 1;
                    job.planes[i * pw..(i + 1) * pw].copy_from_slice(&traj.planes[idx * pw..(idx + 1) * pw]);
                    job.scalars[i * ns..(i + 1) * ns].copy_from_slice(&traj.scalars[idx * ns..(idx + 1) * ns]);
                    unpack_mask_row(&traj.mask_bits[idx], &mut job.mask[i * ACTION_DIM..(i + 1) * ACTION_DIM]);
                    job.seats[i] = r.seat as i32;
                    job.games[i] = job.slot as i32;
                }
            };
            if b >= 512 {
                let min_len = (jobs.len() / 4).max(128);
                py.allow_threads(|| {
                    jobs.par_iter_mut().with_min_len(min_len).for_each(fill_job);
                });
            } else {
                for job in &mut jobs {
                    fill_job(job);
                }
            }
        }
        Ok((planes_arr, scalars_arr, mask_arr, seats_arr, games_arr))
    }

    /// Apply one action (slot index) + its logprob per pending row (row order = observe()), advance every game.
    /// Accepts either contiguous numpy 1D arrays (zero-copy fast path) or Python lists (backward compatible).
    fn step(&mut self, py: Python<'_>, actions: &Bound<'_, PyAny>, logprobs: &Bound<'_, PyAny>) -> PyResult<()> {
        let a_owned;
        let a_ro: Option<PyReadonlyArray1<i64>> = actions.extract().ok();
        let a_slice: &[i64] = match a_ro.as_ref().and_then(|r| r.as_slice().ok()) {
            Some(s) => s,
            None => {
                a_owned = extract_i64(actions)?;
                &a_owned
            }
        };
        let l_owned;
        let l_ro: Option<PyReadonlyArray1<f32>> = logprobs.extract().ok();
        let l_slice: &[f32] = match l_ro.as_ref().and_then(|r| r.as_slice().ok()) {
            Some(s) => s,
            None => {
                l_owned = extract_f32(logprobs)?;
                &l_owned
            }
        };
        let total = self.total_rows();
        if a_slice.len() != total {
            return Err(pyo3::exceptions::PyValueError::new_err("actions length != pending rows"));
        }
        if l_slice.len() != total {
            return Err(pyo3::exceptions::PyValueError::new_err("logprobs length != pending rows"));
        }
        self.offsets_buf.clear();
        let mut off = 0usize;
        for g in &self.active {
            let n = g.as_ref().map_or(0, |g| g.rows.len());
            self.offsets_buf.push((off, n));
            off += n;
        }
        let cfg = self.cfg();
        let min_len = (self.k / 8).max(64);
        py.allow_threads(|| {
            let finished: Vec<Finished> = self.active.par_iter_mut().zip(self.offsets_buf.par_iter())
                .with_min_len(min_len)
                .filter_map(|(slot, &(o, n))| {
                    let g = slot.as_mut()?;
                    if n == 0 {
                        return None;
                    }
                    let mut done = apply_round(g, &a_slice[o..o + n], &l_slice[o..o + n])
                        || settle_to_decision(g, &cfg);
                    while done {
                        if deal_done(g, self.reward_scale) {
                            let g = slot.take().unwrap();
                            return Some(finish(g, self.reward_scale));
                        }
                        done = settle_to_decision(g, &cfg);
                    }
                    None
                })
                .collect();
            self.finished.extend(finished);
            self.fill_and_settle(&cfg);
        });
        Ok(())
    }

    /// Finished games as _package_game-style dicts (planes shipped as u8 quantised by
    /// PLANE_Q; the trainer widens them on the device — no float16 hop).
    fn drain_finished<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty_bound(py);
        let np = planes_of(&self.variant);
        let ns = scalars_of(&self.variant);
        let finished = std::mem::take(&mut self.finished);
        // Pre-intern all dict keys once per call.
        let k_planes = intern!(py, "planes");
        let k_scalars = intern!(py, "scalars");
        let k_mask = intern!(py, "mask");
        let k_actions = intern!(py, "actions");
        let k_old_lp = intern!(py, "old_logprobs");
        let k_returns = intern!(py, "returns");
        let k_rewards = intern!(py, "rewards");
        let k_key = intern!(py, "key");
        let k_episodes = intern!(py, "episodes");
        let k_result = intern!(py, "result");
        let k_riichi = intern!(py, "riichi");
        let k_n_melds = intern!(py, "n_melds");
        let k_n_discards = intern!(py, "n_discards");
        let k_points = intern!(py, "points");
        let k_start_points = intern!(py, "start_points");
        let k_learner_seats = intern!(py, "learner_seats");
        let k_league = intern!(py, "league");
        let k_seed = intern!(py, "seed");
        let k_slot = intern!(py, "slot");
        let k_hanchan = intern!(py, "hanchan");

        let shaping = self.shaping;
        let shaping_scale = self.shaping_scale;
        let gamma = self.gamma;
        let learner_seats_base: [usize; 4] = [0, 1, 2, 3];

        for f in finished {
            let d = PyDict::new_bound(py);
            let eps = PyList::empty_bound(py);
            for (seat, mut st) in f.episodes {
                let n = st.len;
                if shaping {
                    for i in 0..n {
                        let nxt = if i + 1 < n { st.phis[i + 1] } else { 0.0 };
                        st.rewards[i] += shaping_scale * (gamma * nxt - st.phis[i]);
                    }
                }
                let mut rets = vec![0f32; n];
                let mut rews = vec![0f32; n];
                let mut r = 0.0f64;
                for i in (0..n).rev() {
                    let rw = st.rewards[i];
                    r = rw + gamma * r;
                    rets[i] = r as f32;
                    rews[i] = rw as f32;
                }
                // SAFETY: every byte in mask_arr is written by unpack_mask_row below.
                let mask_arr = unsafe { PyArray2::<bool>::new_bound(py, [n, ACTION_DIM], false) };
                {
                    let m_slice = unsafe { mask_arr.as_slice_mut()? };
                    for (i, bits) in st.mask_bits.iter().enumerate() {
                        unpack_mask_row(bits, &mut m_slice[i * ACTION_DIM..(i + 1) * ACTION_DIM]);
                    }
                }
                let e = PyDict::new_bound(py);
                e.set_item(k_planes, PyArray1::from_vec_bound(py, st.planes).reshape([n, np, 34])?)?;
                e.set_item(k_scalars, PyArray1::from_vec_bound(py, st.scalars).reshape([n, ns])?)?;
                e.set_item(k_mask, mask_arr)?;
                e.set_item(k_actions, st.actions.into_pyarray_bound(py))?;
                e.set_item(k_old_lp, st.logprobs.into_pyarray_bound(py))?;
                e.set_item(k_returns, rets.into_pyarray_bound(py))?;
                e.set_item(k_rewards, rews.into_pyarray_bound(py))?;
                e.set_item(k_key, (f.seed, seat))?;
                eps.append(e)?;
            }
            d.set_item(k_episodes, eps)?;
            d.set_item(k_result, f.result)?;
            d.set_item(k_riichi, f.riichi.to_vec())?;
            d.set_item(k_n_melds, f.n_melds.to_vec())?;
            d.set_item(k_n_discards, f.n_discards)?;
            d.set_item(k_points, f.points.to_vec())?;
            d.set_item(k_start_points, f.start_points.to_vec())?;
            d.set_item(k_learner_seats, learner_seats_base.to_vec())?;
            d.set_item(k_league, PyDict::new_bound(py))?;
            d.set_item(k_seed, f.seed)?;
            d.set_item(k_slot, f.slot)?;
            if let Some(h) = &f.hanchan {
                let hd = PyDict::new_bound(py);
                hd.set_item(intern!(py, "placements"), h.placements.to_vec())?;
                hd.set_item(intern!(py, "uma_points"), h.uma_points.to_vec())?;
                hd.set_item(intern!(py, "busted"), h.busted)?;
                hd.set_item(intern!(py, "n_deals"), h.n_deals)?;
                d.set_item(k_hanchan, hd)?;
                let roles = PyDict::new_bound(py);
                roles.set_item(intern!(py, "pure"), true)?;
                roles.set_item(intern!(py, "learner"), 0usize)?;
                d.set_item(intern!(py, "roles"), roles)?;
                let deals = PyList::empty_bound(py);
                for df in &f.deals {
                    let dd = PyDict::new_bound(py);
                    dd.set_item(k_result, &df.result)?;
                    dd.set_item(k_riichi, df.riichi.to_vec())?;
                    dd.set_item(k_n_melds, df.n_melds.to_vec())?;
                    dd.set_item(k_n_discards, df.n_discards)?;
                    dd.set_item(k_points, df.points.to_vec())?;
                    dd.set_item(k_start_points, df.start_points.to_vec())?;
                    dd.set_item(intern!(py, "dealer"), df.dealer)?;
                    dd.set_item(intern!(py, "rw"), df.rw)?;
                    dd.set_item(intern!(py, "honba"), df.honba)?;
                    dd.set_item(intern!(py, "kyotaku"), df.kyotaku)?;
                    dd.set_item(intern!(py, "n"), df.n)?;
                    dd.set_item(intern!(py, "houjuu"), df.houjuu)?;
                    dd.set_item(intern!(py, "winners"), df.winners.clone())?;
                    deals.append(dd)?;
                }
                d.set_item(intern!(py, "deals"), deals)?;
                d.set_item(intern!(py, "deal_ends"), f.deal_ends.iter().map(|v| v.clone()).collect::<Vec<_>>())?;
            } else {
                d.set_item(k_hanchan, py.None())?;
            }
            out.append(d)?;
        }
        Ok(out)
    }

    #[getter]
    fn n_pending(&self) -> usize {
        self.total_rows()
    }

    /// Deal seed per slot (-1 for an empty slot): lets the Python driver map observe()'s
    /// `games` column back to the deal seed (league seat plans are keyed by seed).
    fn slot_seeds(&self) -> Vec<i64> {
        self.active.iter().map(|g| g.as_ref().map_or(-1, |g| g.seed as i64)).collect()
    }

    /// exp99: per pending row (observe() order) the ORACLE danger label [B, 34].
    fn riichi_waits<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<bool>>> {
        let b = self.total_rows();
        let mut out = Vec::with_capacity(b * 34);
        for g in self.active.iter().flatten() {
            let t = &g.table;
            for r in g.rows.iter() {
                let seat = r.seat as usize;
                let mut lab = [false; 34];
                for o in 0..4 {
                    if o == seat || !t.riichi[o] {
                        continue;
                    }
                    for w in t.waits(o) {
                        lab[crate::tiles::norm(w) as usize] = true;
                    }
                }
                out.extend_from_slice(&lab);
            }
        }
        Ok(PyArray1::from_vec_bound(py, out).reshape([b, 34])?)
    }

    /// exp109: per pending row (observe() order) the immediate ron cost [B, 68].
    fn ron_cost_info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let b = self.total_rows();
        let mut out = vec![0f32; b * 68];
        let mut i = 0usize;
        for g in self.active.iter().flatten() {
            for r in g.rows.iter() {
                if !r.interrupt {
                    out[i * 68..(i + 1) * 68].copy_from_slice(&g.table.ron_costs(r.seat as usize));
                }
                i += 1;
            }
        }
        Ok(PyArray1::from_vec_bound(py, out).reshape([b, 68])?)
    }

    /// exp108: per pending row (observe() order) the 319-dim oracle critic vector [B, 319].
    fn oracle_info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let b = self.total_rows();
        let d = crate::oracle::ORACLE_DIM;
        let mut out = vec![0f32; b * d];
        let mut i = 0usize;
        for g in self.active.iter().flatten() {
            for r in g.rows.iter() {
                crate::oracle::oracle_vec(&g.table, r.seat as usize, &mut out[i * d..(i + 1) * d]);
                i += 1;
            }
        }
        Ok(PyArray1::from_vec_bound(py, out).reshape([b, d])?)
    }

    /// exp96: per pending row (observe() order) the genbutsu mask [B, 34] and info [B, 2].
    fn safe_info<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyArray2<bool>>, Bound<'py, PyArray2<i32>>)> {
        let b = self.total_rows();
        let mut genb = Vec::with_capacity(b * 34);
        let mut info = Vec::with_capacity(b * 2);
        for g in self.active.iter().flatten() {
            let t = &g.table;
            for r in g.rows.iter() {
                let seat = r.seat as usize;
                let mut safe = [true; 34];
                let mut n_riichi = 0i32;
                for o in 0..4 {
                    if o == seat || !t.riichi[o] {
                        continue;
                    }
                    n_riichi += 1;
                    let ridx = t.river_events[o].iter().find(|e| e.riichi).map(|e| e.idx);
                    let mut s = [false; 34];
                    for e in &t.river_events[o] {
                        s[crate::tiles::norm(e.tile) as usize] = true;
                    }
                    if let Some(ri) = ridx {
                        for p in 0..4 {
                            if p == o {
                                continue;
                            }
                            for e in t.river_events[p].iter().filter(|e| e.idx > ri) {
                                s[crate::tiles::norm(e.tile) as usize] = true;
                            }
                        }
                    }
                    for i in 0..34 {
                        safe[i] &= s[i];
                    }
                }
                if n_riichi == 0 {
                    genb.extend_from_slice(&[false; 34]);
                    info.extend_from_slice(&[0, -9]);
                } else {
                    genb.extend_from_slice(&safe);
                    info.extend_from_slice(&[n_riichi, t.shanten_of(&t.hands[seat], t.melds[seat].len())]);
                }
            }
        }
        let genb = PyArray1::from_vec_bound(py, genb).reshape([b, 34])?;
        let info = PyArray1::from_vec_bound(py, info).reshape([b, 2])?;
        Ok((genb, info))
    }
}
