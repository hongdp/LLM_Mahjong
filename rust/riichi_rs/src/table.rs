//! PyMahjongTable port. Phase P1: deal (reset) parity. Later phases add the
//! turn/interrupt machinery, settlement and scoring.
use crate::pyrandom::Mt19937;
use crate::tiles::*;

pub const REWARD_SCALE: f64 = 0.001;
pub const RANK_BONUS: [f64; 4] = [2.0, 0.5, -0.5, -2.0];
pub const ILLEGAL_PENALTY: f64 = -5.0;
pub const FORMAT_PENALTY: f64 = -10.0;
pub const MAX_MELDS: usize = 4;
pub const MAX_KANS: usize = 4;
pub const RIICHI_MIN_WALL: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeAction {
    Discard { tile: Tile, red: bool },
    Riichi { tile: Tile, red: bool },
    Chi { tile: Tile, with: [Tile; 2] },
    Pon { tile: Tile },
    Kan { tile: Tile },
    Ron,
    Tsumo,
    Skip,
    Kyuushu,
}

impl NativeAction {
    /// Matches `encoder::action_to_index(&self.to_xml())` bit-for-bit.
    #[inline]
    pub fn to_slot(self) -> usize {
        match self {
            NativeAction::Discard { tile, red } => (if red { 8 } else { 0 }) * 34 + norm(tile) as usize,
            NativeAction::Riichi { tile, red } => (if red { 9 } else { 1 }) * 34 + norm(tile) as usize,
            NativeAction::Chi { with, .. } => 2 * 34 + norm(with[0]) as usize,
            NativeAction::Pon { tile } => 3 * 34 + norm(tile) as usize,
            NativeAction::Kan { tile } => 4 * 34 + norm(tile) as usize,
            NativeAction::Ron => 5 * 34,
            NativeAction::Tsumo => 6 * 34,
            NativeAction::Skip => 7 * 34,
            NativeAction::Kyuushu => 10 * 34,
        }
    }

    pub fn to_xml(self) -> String {
        match self {
            NativeAction::Discard { tile, red } => format!("<action type=\"discard\" tile=\"{}\" />", spelled(tile, red)),
            NativeAction::Riichi { tile, red } => format!("<action type=\"riichi\" tile=\"{}\" />", spelled(tile, red)),
            NativeAction::Chi { tile, with } => format!("<action type=\"chi\" tile=\"{}\" with=\"{} {}\" />",
                                                        to_string(tile), to_string(with[0]), to_string(with[1])),
            NativeAction::Pon { tile } => format!("<action type=\"pon\" tile=\"{}\" />", to_string(tile)),
            NativeAction::Kan { tile } => format!("<action type=\"kan\" tile=\"{}\" />", to_string(tile)),
            NativeAction::Ron => "<action type=\"ron\" />".to_string(),
            NativeAction::Tsumo => "<action type=\"tsumo\" />".to_string(),
            NativeAction::Skip => "<action type=\"skip\" />".to_string(),
            NativeAction::Kyuushu => "<action type=\"kyuushu\" />".to_string(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MeldKind {
    Chi,
    Pon,
    Kan,        // daiminkan (open)
    Ankan,
    Shouminkan,
}

#[derive(Clone, Debug)]
pub struct Meld {
    pub kind: MeldKind,
    pub tiles: Vec<Tile>, // normalized, chi sorted by sort_key
    pub opened: bool,
    pub from: Option<usize>,
    pub red: u8,
}

#[derive(Clone, Debug)]
pub struct RiverEvent {
    pub tile: Tile,       // spelled: red code kept
    pub tsumogiri: bool,
    pub riichi: bool,
    pub called: bool,
    pub idx: usize,
}

#[derive(Clone)]
pub struct Table {
    pub rng: Mt19937,
    pub randomize_round: bool,
    pub dealer: usize,
    pub round_wind_idx: usize,
    pub round_number: usize,
    pub max_winds: usize,
    pub turn: usize,
    pub points: [i64; 4],
    pub start_points: [i64; 4],
    pub kyotaku: i64,
    pub start_kyotaku: i64,
    pub honba: i64,
    pub discards: [Vec<(Tile, bool)>; 4],   // (spelled tile, riichi mark)
    pub furiten_river: [Vec<Tile>; 4],      // normalized
    pub melds: [Vec<Meld>; 4],
    pub riichi: [bool; 4],
    pub riichi_pending: Option<usize>,
    pub river_events: [Vec<RiverEvent>; 4],
    pub riichi_turn: [Option<usize>; 4],
    pub ippatsu: [bool; 4],
    pub daburu: [bool; 4],
    pub temp_furiten: [bool; 4],
    pub perm_furiten: [bool; 4],
    pub rinshan: [bool; 4],
    pub discard_count: [usize; 4],
    pub any_call: bool,
    pub kan_count: usize,
    pub kuikae: Option<(usize, Vec<Tile>)>,
    pub pending_kan: Option<PendingKan>,
    pub pao: [Option<usize>; 4],
    pub pending_dora_reveal: usize,
    pub kan_players: [bool; 4],
    pub pending_abort: Option<String>,
    pub ron_chance: [bool; 4],
    pub last_discard: Option<Tile>,        // normalized
    pub last_discard_red: bool,
    pub last_discarder: Option<usize>,
    pub last_drawn: [Option<Tile>; 4],     // normalized
    pub last_drawn_red: [bool; 4],
    pub finished: bool,
    pub final_rewards: Option<[f64; 4]>,
    pub result_summary: String,
    pub deal_end: Option<DealEnd>,
    pub rank_bonus: bool,      // per-deal RANK_BONUS in final_rewards (off inside a hanchan: TrainHanchanTable)
    pub houjuu_extra: f64,     // PyMahjongTable.HOUJUU_EXTRA: extra reward to the seat that dealt in (exp85 defender exploiter)
    pub houjuu_by_shanten: [f64; 3], // exp95: extra deal-in penalty by the discarder's own shanten after the discard (0 / 1 / >=2)
    pub seat_style: [[f64; 2]; 4], // exp89 style-conditioned population: per seat (tau_d, tau_a) — deal-in penalty magnitude, win bonus factor
    pub wall: Vec<Tile>,        // spelled (red codes), pop() from the END like Python
    pub dead_wall: Vec<Tile>,   // 14 slots; [0:4] rinshan raw, [4:14] indicators normalized
    pub rinshan_idx: usize,
    pub dora_indicators: Vec<Tile>,
    pub ura_indicators: Vec<Tile>,
    pub hands: [Vec<Tile>; 4],  // normalized, sorted by sort_key
    pub red: [[u8; 3]; 4],      // per seat: m, p, s red fives held
}

/// Structured end-of-deal facts for the match driver (hanchan.rs) — the same
/// information the Python driver regex-parses out of result_summary.
#[derive(Clone, Debug, Default)]
pub struct DealEnd {
    pub winners: Vec<usize>,
    pub houjuu: Option<usize>,
    pub tenpai: Option<[bool; 4]>,   // exhaustive draw: who was tenpai
    pub abort: bool,                 // 途中流局
    pub nagashi: bool,               // 流し満貫 settled by the engine
}

#[derive(Clone, Debug)]
pub struct PendingKan {
    pub player: usize,
    pub tile: Tile,
    pub ankan: bool,
    pub red: bool,
}

/// CPython `round()` (half to even) on x/100 then *100, as in
/// `int(round(x / 100.0)) * 100`.
/// f64::round_ties_even is stable only since rustc 1.77; community pods with apt cargo
/// (1.75) need this equivalent (Python's round(): halves go to the even neighbour).
fn round_ties_even_msrv(v: f64) -> f64 {
    let f = v.floor();
    let d = v - f;
    if d < 0.5 {
        f
    } else if d > 0.5 {
        f + 1.0
    } else if (f / 2.0).floor() * 2.0 == f {
        f
    } else {
        f + 1.0
    }
}

fn round_hundred(x: f64) -> i64 {
    let v = x / 100.0;
    let r = round_ties_even_msrv(v);
    (r as i64) * 100
}

impl Table {
    /// Equivalent of `random.seed(seed); PyMahjongTable(randomize_round=...)`.
    pub fn new_seeded(seed: u64, randomize_round: bool) -> Table {
        let mut rng = Mt19937::new();
        rng.seed_u64(seed);
        let mut t = Table::blank(rng, randomize_round);
        t.reset();
        t
    }

    /// hanchan.py::HanchanTable — a deal inside a match: reset with the default
    /// context (dealer 0, same RNG consumption as `random.seed(seed)` + the
    /// Python deal), then re-impose the match context and rotate every
    /// seat-indexed piece of dealt state so `dealer` holds the 14-tile hand.
    /// RANK_BONUS is off (TrainHanchanTable): placement pressure arrives once,
    /// as uma at match end.
    pub fn new_hanchan(seed: u64, dealer: usize, round_wind_idx: usize, points: [i64; 4], kyotaku: i64, honba: i64) -> Table {
        let mut t = Table::new_seeded(seed, false);
        t.rank_bonus = false;
        t.dealer = dealer;
        t.round_wind_idx = round_wind_idx.min(2);
        t.round_number = dealer + 1;
        t.points = points;
        t.kyotaku = kyotaku;
        t.start_points = points;
        t.start_kyotaku = kyotaku;
        t.honba = honba;
        if dealer != 0 {
            let hands = std::mem::take(&mut t.hands);
            let red = t.red;
            let ld = t.last_drawn;
            let ldr = t.last_drawn_red;
            let mut new_hands: [Vec<Tile>; 4] = Default::default();
            let mut new_red = [[0u8; 3]; 4];
            for (i, h) in hands.into_iter().enumerate() {
                new_hands[(i + dealer) % 4] = h;
                new_red[(i + dealer) % 4] = red[i];
            }
            t.hands = new_hands;
            t.red = new_red;
            t.last_drawn = [None; 4];
            t.last_drawn_red = [false; 4];
            t.last_drawn[dealer] = ld[0];
            t.last_drawn_red[dealer] = ldr[0];
        }
        t.turn = dealer;
        t
    }

    /// Table whose RNG state is supplied by the caller (a shared stream).
    pub fn with_rng(rng: Mt19937, randomize_round: bool) -> Table {
        let mut t = Table::blank(rng, randomize_round);
        t.reset();
        t
    }

    fn blank(rng: Mt19937, randomize_round: bool) -> Table {
        Table {
            rng,
            randomize_round,
            dealer: 0,
            round_wind_idx: 0,
            round_number: 1,
            max_winds: 2,
            turn: 0,
            points: [25000; 4],
            start_points: [25000; 4],
            kyotaku: 0,
            start_kyotaku: 0,
            honba: 0,
            discards: Default::default(),
            furiten_river: Default::default(),
            melds: Default::default(),
            riichi: [false; 4],
            riichi_pending: None,
            river_events: Default::default(),
            riichi_turn: [None; 4],
            ippatsu: [false; 4],
            daburu: [false; 4],
            temp_furiten: [false; 4],
            perm_furiten: [false; 4],
            rinshan: [false; 4],
            discard_count: [0; 4],
            any_call: false,
            kan_count: 0,
            kuikae: None,
            pending_kan: None,
            pao: [None; 4],
            pending_dora_reveal: 0,
            kan_players: [false; 4],
            pending_abort: None,
            ron_chance: [false; 4],
            last_discard: None,
            last_discard_red: false,
            last_discarder: None,
            last_drawn: [None; 4],
            last_drawn_red: [false; 4],
            finished: false,
            final_rewards: None,
            deal_end: None,
            rank_bonus: true,
            houjuu_extra: 0.0,
            houjuu_by_shanten: [0.0; 3],
            seat_style: [[0.0; 2]; 4],
            result_summary: String::new(),
            wall: Vec::with_capacity(136),
            dead_wall: Vec::with_capacity(14),
            rinshan_idx: 0,
            dora_indicators: Vec::new(),
            ura_indicators: Vec::new(),
            hands: Default::default(),
            red: [[0; 3]; 4],
        }
    }

    /// Mirrors PyMahjongTable.reset() including its RNG consumption order.
    pub fn reset(&mut self) {
        if self.randomize_round {
            self.dealer = self.rng.randrange(4) as usize;
            let r = self.rng.random();
            self.round_wind_idx = if r < 0.45 { 0 } else if r < 0.9 { 1 } else { 2 };
        } else {
            self.dealer = 0;
            self.round_wind_idx = 0;
        }
        self.round_number = self.dealer + 1;
        self.turn = self.dealer;

        let k = self.round_wind_idx * 4 + self.dealer;
        if self.randomize_round && k > 0 {
            let spread = self.rng.uniform(0.5, 1.5) * 4500.0 * (k as f64).sqrt();
            let mut z = [0.0f64; 4];
            for zi in z.iter_mut() {
                *zi = self.rng.gauss(0.0, 1.0).clamp(-2.2, 2.2);
            }
            let zm = z.iter().sum::<f64>() / 4.0;
            let mut pts = [0i64; 4];
            for i in 0..4 {
                pts[i] = 25000 + round_hundred(spread * (z[i] - zm));
            }
            let sum: i64 = pts.iter().sum();
            let imax = argmax(&pts);
            pts[imax] += 100000 - sum;
            loop {
                let imin = argmin(&pts);
                if pts[imin] >= 0 {
                    break;
                }
                let imax = argmax(&pts);
                pts[imax] += pts[imin];
                pts[imin] = 0;
            }
            self.points = pts;
            let c = self.rng.choices_index(&[70.0, 20.0, 8.0, 2.0]);
            self.kyotaku = 1000 * c as i64;
        } else {
            self.points = [25000; 4];
            self.kyotaku = 0;
        }
        self.start_points = self.points;
        self.start_kyotaku = self.kyotaku;

        for i in 0..4 {
            self.discards[i].clear();
            self.furiten_river[i].clear();
            self.melds[i].clear();
            self.river_events[i].clear();
            self.hands[i].clear();
        }
        self.riichi = [false; 4];
        self.riichi_pending = None;
        self.riichi_turn = [None; 4];
        self.ippatsu = [false; 4];
        self.daburu = [false; 4];
        self.temp_furiten = [false; 4];
        self.perm_furiten = [false; 4];
        self.rinshan = [false; 4];
        self.discard_count = [0; 4];
        self.any_call = false;
        self.kan_count = 0;
        self.kuikae = None;
        self.pending_kan = None;
        self.pao = [None; 4];
        self.pending_dora_reveal = 0;
        self.kan_players = [false; 4];
        self.pending_abort = None;
        self.ron_chance = [false; 4];
        self.last_discard = None;
        self.last_discard_red = false;
        self.last_discarder = None;
        self.last_drawn = [None; 4];
        self.last_drawn_red = [false; 4];
        self.finished = false;
        self.final_rewards = None;
        self.result_summary.clear();

        // all_tiles = [1..9 m, 1..9 p, 1..9 s, 1..7 z] * 4, then the FIRST 5m/5p/5s
        // (index of '5m' in the flat list = position 4 / 13 / 22) become red.
        let mut wall: Vec<Tile> = Vec::with_capacity(136);
        for _ in 0..4 {
            for t in 0..34u8 {
                wall.push(t);
            }
        }
        wall[4] = RED_M;
        wall[13] = RED_P;
        wall[22] = RED_S;
        self.rng.shuffle(&mut wall);
        self.wall = wall;
        self.red = [[0; 3]; 4];
        // dead wall: 14 pops from the end; indicator slots (>= 4) normalized
        let mut dead = Vec::with_capacity(14);
        for _ in 0..14 {
            dead.push(self.wall.pop().unwrap());
        }
        for (i, t) in dead.iter_mut().enumerate() {
            if i >= 4 {
                *t = norm(*t);
            }
        }
        self.dead_wall = dead;
        self.rinshan_idx = 0;
        self.dora_indicators = vec![self.dead_wall[4]];
        self.ura_indicators = vec![self.dead_wall[9]];

        for pid in 0..4 {
            for _ in 0..13 {
                let raw = self.wall.pop().unwrap();
                self.give(pid, raw);
            }
            sort_hand(&mut self.hands[pid]);
        }
        let raw = self.wall.pop().unwrap();
        let first = self.give(self.dealer, raw);
        sort_hand(&mut self.hands[self.dealer]);
        self.last_drawn[self.dealer] = Some(first);
    }

    /// Move a wall tile into a hand; returns the normalized tile.
    pub fn give(&mut self, pid: usize, raw: Tile) -> Tile {
        if is_red(raw) {
            self.red[pid][(norm(raw) / 9) as usize] += 1;
        }
        let t = norm(raw);
        self.hands[pid].push(t);
        self.last_drawn_red[pid] = is_red(raw);
        t
    }
}

/// Inference-time search support (PIMC): resample everything `seat` cannot see
/// (the other three concealed hands, the live wall, the undrawn rinshan tiles,
/// the unrevealed dora indicators and all ura indicators) from the hidden
/// multiset, keeping every visible fact (own hand, melds, rivers, revealed
/// indicators, points, sticks, flags) identical. Seats in riichi get a hand
/// that is genuinely tenpai (built from random sets + pair minus one tile),
/// avoiding their own furiten river when a few retries allow it.
impl Table {
    pub fn determinize(&self, seat: usize, seed: u64) -> Table {
        let mut t = self.clone();
        let mut rng = Mt19937::new();
        rng.seed_u64(seed);
        // --- collect the hidden multiset (spelled: red fives restored from counts)
        let mut pool: Vec<Tile> = Vec::new();
        let mut sizes = [0usize; 4];
        for p in 0..4 {
            if p == seat {
                continue;
            }
            let mut reds = t.red[p];
            for &h in &t.hands[p] {
                let mut tile = h;
                if h == 4 || h == 13 || h == 22 {
                    let si = (h / 9) as usize;
                    if reds[si] > 0 {
                        reds[si] -= 1;
                        tile = RED_M + si as Tile;
                    }
                }
                pool.push(tile);
            }
            sizes[p] = t.hands[p].len();
        }
        let wall_len = t.wall.len();
        pool.extend(t.wall.iter().copied());
        let mut hidden_slots: Vec<usize> = Vec::new();
        for i in t.rinshan_idx..4 {
            hidden_slots.push(i);
        }
        for k in t.dora_indicators.len()..5 {
            hidden_slots.push(4 + k);
        }
        for k in 0..5 {
            hidden_slots.push(9 + k);
        }
        for &i in &hidden_slots {
            pool.push(t.dead_wall[i]);
        }
        rng.shuffle(&mut pool);
        // --- riichi seats first: carve a tenpai hand out of the pool
        for p in 0..4 {
            if p == seat || !t.riichi[p] || sizes[p] == 0 {
                continue;
            }
            let n_sets = 4 - t.melds[p].len();
            let mut best: Option<Vec<Tile>> = None;
            for _attempt in 0..30 {
                if let Some(hand) = sample_tenpai_hand(&pool, n_sets, &mut rng) {
                    // prefer a hand whose waits avoid this seat's own furiten river
                    let mut probe = hand.clone();
                    probe.sort_by_key(|&x| sort_key(norm(x)));
                    let normed: Vec<Tile> = probe.iter().map(|&x| norm(x)).collect();
                    let ws = crate::shanten::waits_of(&normed, t.melds[p].len());
                    let furiten = ws.iter().any(|w| t.furiten_river[p].contains(w));
                    if !furiten || best.is_none() {
                        best = Some(hand);
                        if !furiten {
                            break;
                        }
                    }
                }
            }
            if let Some(hand) = best {
                // remove the chosen spelled tiles from the pool, one occurrence each
                for &x in &hand {
                    if let Some(pos) = pool.iter().position(|&y| y == x) {
                        pool.swap_remove(pos);
                    }
                }
                t.hands[p].clear();
                t.red[p] = [0; 3];
                for &raw in &hand {
                    t.give(p, raw);
                }
                sort_hand(&mut t.hands[p]);
                sizes[p] = 0;   // done
                rng.shuffle(&mut pool);
            }
        }
        // indicator slots (>= 4) are stored normalized: a red five landing there
        // would vanish, so keep reds out of the tail that feeds those slots
        let n_norm = hidden_slots.iter().filter(|&&i| i >= 4).count();
        let cut = pool.len().saturating_sub(n_norm);
        for j in cut..pool.len() {
            if is_red(pool[j]) {
                if let Some(k) = (0..cut).find(|&k| !is_red(pool[k])) {
                    pool.swap(j, k);
                }
            }
        }
        // --- everyone else: uniform
        let mut idx = 0usize;
        for p in 0..4 {
            if p == seat || sizes[p] == 0 {
                continue;
            }
            t.hands[p].clear();
            t.red[p] = [0; 3];
            for _ in 0..sizes[p] {
                let raw = pool[idx];
                idx += 1;
                t.give(p, raw);
            }
            sort_hand(&mut t.hands[p]);
        }
        // --- live wall, then hidden dead-wall slots
        t.wall = pool[idx..idx + wall_len].to_vec();
        idx += wall_len;
        for &i in &hidden_slots {
            let raw = pool[idx];
            idx += 1;
            t.dead_wall[i] = if i >= 4 { norm(raw) } else { raw };
        }
        debug_assert!(idx == pool.len());
        for k in 0..t.ura_indicators.len() {
            t.ura_indicators[k] = t.dead_wall[9 + k];
        }
        for p in 0..4 {
            if p != seat {
                t.last_drawn[p] = None;
                t.last_drawn_red[p] = false;
            }
        }
        t
    }
}

/// Random complete hand (n_sets sets + a pair) drawn from `pool` counts, minus one
/// random tile => a 13-tile-equivalent tenpai hand. Returns spelled tiles.
fn sample_tenpai_hand(pool: &[Tile], n_sets: usize, rng: &mut Mt19937) -> Option<Vec<Tile>> {
    let mut avail: Vec<Tile> = pool.to_vec();
    let mut counts = [0u8; 34];
    for &x in &avail {
        counts[norm(x) as usize] += 1;
    }
    let take = |avail: &mut Vec<Tile>, counts: &mut [u8; 34], tile: Tile, out: &mut Vec<Tile>| -> bool {
        // prefer the plain tile, fall back to the red one
        let pos = avail.iter().position(|&y| y == tile)
            .or_else(|| avail.iter().position(|&y| is_red(y) && norm(y) == tile));
        match pos {
            Some(i) => {
                out.push(avail.swap_remove(i));
                counts[tile as usize] -= 1;
                true
            }
            None => false,
        }
    };
    let mut hand: Vec<Tile> = Vec::new();
    for _ in 0..n_sets {
        let mut ok = false;
        for _try in 0..40 {
            let x = rng.randrange(34) as Tile;
            if counts[x as usize] >= 3 && rng.random() < 0.35 {
                for _ in 0..3 {
                    take(&mut avail, &mut counts, x, &mut hand);
                }
                ok = true;
                break;
            }
            if x < 27 && x % 9 <= 6 && counts[x as usize] >= 1 && counts[x as usize + 1] >= 1 && counts[x as usize + 2] >= 1 {
                take(&mut avail, &mut counts, x, &mut hand);
                take(&mut avail, &mut counts, x + 1, &mut hand);
                take(&mut avail, &mut counts, x + 2, &mut hand);
                ok = true;
                break;
            }
        }
        if !ok {
            return None;
        }
    }
    let mut ok = false;
    for _try in 0..60 {
        let x = rng.randrange(34) as Tile;
        if counts[x as usize] >= 2 {
            take(&mut avail, &mut counts, x, &mut hand);
            take(&mut avail, &mut counts, x, &mut hand);
            ok = true;
            break;
        }
    }
    if !ok {
        return None;
    }
    let drop = rng.randrange(hand.len() as u64) as usize;
    hand.swap_remove(drop);
    Some(hand)
}

fn argmax(v: &[i64; 4]) -> usize {
    let mut b = 0;
    for i in 1..4 {
        if v[i] > v[b] {
            b = i;
        }
    }
    b
}

fn argmin(v: &[i64; 4]) -> usize {
    let mut b = 0;
    for i in 1..4 {
        if v[i] < v[b] {
            b = i;
        }
    }
    b
}

// ======================================================================
// Phase P3: game logic (port of PyMahjongTable turn/interrupt machinery)
// ======================================================================
use crate::score::{self, Config, ScoreMeld, ScoreResult, MeldType};
use crate::shanten;

#[derive(Clone, Debug, Default)]
pub struct StepInfo {
    pub discarded: bool,
    pub chankan: Option<Tile>,
    pub interrupt: bool,
    pub winners: Vec<usize>,
    pub abort: Option<String>,
}

#[derive(Clone, Debug)]
pub struct ParsedAction {
    pub kind: String,
    pub tile: Option<String>,
    pub with: Option<String>,
}

/// ACTION_RE: `<action type="X"( tile="Y")?( with="Z")? />` — attribute order fixed.
pub fn parse_action(xml: &str) -> Option<ParsedAction> {
    let i = xml.find("<action")?;
    let rest = &xml[i + 7..];
    let rest = rest.trim_start();
    let rest = rest.strip_prefix("type=\"")?;
    let e = rest.find('"')?;
    let kind = rest[..e].to_string();
    let mut rest = &rest[e + 1..];
    let mut tile = None;
    let mut with = None;
    let r2 = rest.trim_start();
    if let Some(r) = r2.strip_prefix("tile=\"") {
        let e = r.find('"')?;
        tile = Some(r[..e].to_string());
        rest = &r[e + 1..];
    }
    let r3 = rest.trim_start();
    if let Some(r) = r3.strip_prefix("with=\"") {
        let e = r.find('"')?;
        with = Some(r[..e].to_string());
        rest = &r[e + 1..];
    }
    let tail = rest.trim_start();
    if !tail.starts_with("/>") {
        return None;
    }
    Some(ParsedAction { kind, tile, with })
}

fn fmt_points(p: &[i64; 4]) -> String {
    format!("[{}, {}, {}, {}]", p[0], p[1], p[2], p[3])
}

fn fmt_list(v: &[usize]) -> String {
    let parts: Vec<String> = v.iter().map(|x| x.to_string()).collect();
    format!("[{}]", parts.join(", "))
}

fn is_orphan(t: Tile) -> bool {
    is_terminal_or_honor(t)
}

fn kyuushu_kinds(hand: &[Tile]) -> usize {
    let mut seen = [false; 34];
    let mut n = 0;
    for &t in hand {
        if is_orphan(t) && !seen[norm(t) as usize] {
            seen[norm(t) as usize] = true;
            n += 1;
        }
    }
    n
}

fn spelled(tile: Tile, red: bool) -> String {
    if red {
        format!("0{}", to_string(tile).chars().nth(1).unwrap())
    } else {
        to_string(tile)
    }
}

impl Table {
    // ---- bookkeeping helpers ----
    fn plain_copies(&self, pid: usize, tile: Tile) -> i32 {
        let mut n = self.hands[pid].iter().filter(|&&t| t == tile).count() as i32;
        if rank(tile) == 5 && !is_honor(tile) {
            n -= self.red[pid][suit(tile) as usize] as i32;
        }
        n
    }

    fn take_from_hand(&mut self, pid: usize, tile: Tile, n: usize, prefer_red: bool) -> u8 {
        for _ in 0..n {
            if let Some(pos) = self.hands[pid].iter().position(|&t| t == tile) {
                self.hands[pid].remove(pos);
            }
        }
        let mut used_red = 0i32;
        if rank(tile) == 5 && !is_honor(tile) {
            let s = suit(tile) as usize;
            let plain = self.hands[pid].iter().filter(|&&t| t == tile).count() as i32 + n as i32 - self.red[pid][s] as i32;
            used_red = if prefer_red { n as i32 } else { (n as i32 - plain).max(0) };
            used_red = used_red.min(self.red[pid][s] as i32);
            self.red[pid][s] -= used_red as u8;
        }
        used_red as u8
    }

    pub fn shanten_of(&self, tiles: &[Tile], num_melds: usize) -> i32 {
        shanten::shanten_hand(tiles, num_melds)
    }

    pub fn waits(&self, pid: usize) -> Vec<Tile> {
        shanten::waits_of(&self.hands[pid], self.melds[pid].len())
    }

    #[inline]
    pub fn is_wait_fast(&self, pid: usize, tile: Tile) -> bool {
        shanten::is_wait_of(&self.hands[pid], self.melds[pid].len(), tile)
    }

    fn is_furiten(&self, pid: usize) -> bool {
        if self.perm_furiten[pid] || self.temp_furiten[pid] {
            return true;
        }
        let waits = self.waits(pid);
        waits.iter().any(|w| self.furiten_river[pid].contains(w))
    }

    fn is_closed(&self, pid: usize) -> bool {
        self.melds[pid].iter().all(|m| m.kind == MeldKind::Ankan)
    }

    fn situational_config(&self, pid: usize, is_tsumo: bool, chankan: bool) -> Config {
        let virgin = !self.any_call;
        let no_discard_yet = self.discard_count[pid] == 0;
        let is_dealer = pid == self.dealer;
        let total_discards: usize = self.discard_count.iter().sum();
        let tenhou = is_tsumo && is_dealer && virgin && total_discards == 0;
        let chiihou = is_tsumo && !is_dealer && virgin && no_discard_yet;
        let rinshan = is_tsumo && self.rinshan[pid];
        let last_tile = self.wall.is_empty();
        Config {
            is_tsumo,
            is_riichi: self.riichi[pid],
            is_daburu_riichi: self.daburu[pid],
            is_ippatsu: self.ippatsu[pid],
            is_rinshan: rinshan,
            is_chankan: chankan,
            is_haitei: is_tsumo && last_tile && !rinshan,
            is_houtei: !is_tsumo && last_tile && !chankan,
            is_tenhou: tenhou,
            is_chiihou: chiihou,
            player_wind: 27 + ((pid + 4 - self.dealer) % 4) as u8,
            round_wind: 27 + self.round_wind_idx.min(3) as u8,
        }
    }

    /// PyMahjongTable._win_result
    pub fn win_result(&self, pid: usize, win_tile: Tile, is_tsumo: bool, chankan: bool) -> Option<ScoreResult> {
        self.win_result_red(pid, win_tile, is_tsumo, chankan, None)
    }

    /// `red_override`: evaluate a HYPOTHETICAL ron on `win_tile` discarded as a red five (Some(true)) or a plain
    /// tile (Some(false)) instead of reading the table's last_discard_red (exp109 ron_costs). None = actual state.
    pub fn win_result_red(&self, pid: usize, win_tile: Tile, is_tsumo: bool, chankan: bool, red_override: Option<bool>) -> Option<ScoreResult> {
        let hand = &self.hands[pid];
        let n_melds = self.melds[pid].len();
        let mut concealed: Vec<Tile>;
        if is_tsumo {
            if !hand.contains(&win_tile) {
                return None;
            }
            concealed = hand.clone();
        } else {
            if !self.is_wait_fast(pid, win_tile) {
                return None;
            }
            concealed = hand.clone();
            concealed.push(win_tile);
        }
        if self.shanten_of(&concealed, n_melds) != shanten::AGARI {
            return None;
        }
        let mut rest = concealed.clone();
        if let Some(pos) = rest.iter().position(|&t| t == win_tile) {
            rest.remove(pos);
        }
        let mut reds: [i32; 3] = [self.red[pid][0] as i32, self.red[pid][1] as i32, self.red[pid][2] as i32];
        let win_red = if let Some(r) = red_override {
            r
        } else if is_tsumo {
            self.last_drawn_red[pid] && Some(win_tile) == self.last_drawn[pid]
        } else if chankan && self.pending_kan.is_some() {
            self.pending_kan.as_ref().unwrap().red
        } else {
            self.last_discard_red
        };
        if win_red && is_tsumo {
            reds[suit(win_tile) as usize] -= 1;
        }
        // aka count as _alloc_136 would assign red ids: fives in `rest` take reds while available
        let mut aka: u32 = 0;
        for s in 0..3usize {
            let fives = rest.iter().filter(|&&t| rank(t) == 5 && suit(t) as usize == s && !is_honor(t)).count() as i32;
            aka += fives.min(reds[s].max(0)) as u32;
        }
        if win_red {
            aka += 1;
        }
        let mut counts = [0u8; 34];
        for &t in &concealed {
            counts[t as usize] += 1;
        }
        let mut smelds = Vec::with_capacity(n_melds);
        for m in &self.melds[pid] {
            for &t in &m.tiles {
                counts[t as usize] += 1;
            }
            // _alloc_136 hands the meld's red count to its fives (a chi 345 with red=1 -> the 5)
            if m.red > 0 && !is_honor(m.tiles[0]) {
                let fives = m.tiles.iter().filter(|&&t| rank(t) == 5).count();
                aka += (m.red as usize).min(fives) as u32;
            }
            let (mtype, opened) = match m.kind {
                MeldKind::Chi => (MeldType::Chi, true),
                MeldKind::Pon => (MeldType::Pon, true),
                MeldKind::Kan => (MeldType::Kan, true),
                MeldKind::Ankan => (MeldType::Kan, false),
                MeldKind::Shouminkan => (MeldType::Shouminkan, true),
            };
            smelds.push(ScoreMeld { mtype, tiles: m.tiles.clone(), opened });
        }
        let mut indicators: Vec<u8> = self.dora_indicators.iter().map(|&t| norm(t)).collect();
        if is_tsumo && self.pending_dora_reveal > 0 {
            let k = indicators.len();
            let end = (k + self.pending_dora_reveal).min(5);
            for i in k..end {
                indicators.push(norm(self.dead_wall[4 + i]));
            }
        }
        if self.riichi[pid] {
            let n = indicators.len().min(self.ura_indicators.len());
            for i in 0..n {
                indicators.push(norm(self.ura_indicators[i]));
            }
        }
        let cfg = self.situational_config(pid, is_tsumo, chankan);
        let inp = score::HandInput {
            tiles_34: counts,
            win_tile,
            melds: &smelds,
            dora_indicators: &indicators,
            ura_indicators: &[],
            aka_count: aka,
            cfg,
        };
        score::estimate(&inp)
    }

    /// exp109: immediate ron cost to `seat` for discarding each tile it holds, in REWARD units (points *
    /// REWARD_SCALE): [0:34] plain discard, [34:68] red-five discard (the discard0 slot; +1 dora for the winner).
    /// Mirrors settle_ron: sum over every opponent that could ron it now (furiten respected, pao ignored) of `main`.
    /// A privileged (hidden-state) quantity: critic / advantage use only, never shown to the policy.
    pub fn ron_costs(&self, seat: usize) -> [f32; 68] {
        let mut out = [0f32; 68];
        let opp: Vec<(usize, Vec<Tile>)> = (0..4)
            .filter(|&o| o != seat && !self.is_furiten(o))
            .map(|o| (o, self.waits(o)))
            .filter(|(_, w)| !w.is_empty())
            .collect();
        if opp.is_empty() {
            return out;
        }
        // hands are stored normalized; red fives live in self.red[seat][suit] as counts
        let mut have = [0u8; 34];
        for &h in &self.hands[seat] {
            have[norm(h) as usize] += 1;
        }
        for t in 0..34u8 {
            if have[t as usize] == 0 {
                continue;
            }
            let five = !is_honor(t) && rank(t) == 5;
            let red_n = if five { self.red[seat][suit(t) as usize] } else { 0 };
            let plain = have[t as usize] > red_n;
            for (red, slot) in [(false, t as usize), (true, 34 + t as usize)] {
                if (red && red_n == 0) || (!red && !plain) {
                    continue;
                }
                let mut cost = 0i64;
                for (o, w) in &opp {
                    if w.contains(&t) {
                        if let Some(r) = self.win_result_red(*o, t, false, false, Some(red)) {
                            cost += r.main;
                        }
                    }
                }
                out[slot] = (cost as f64 * REWARD_SCALE) as f32;
            }
        }
        out
    }

    fn can_ron(&self, pid: usize, tile: Tile, chankan: bool) -> bool {
        if !self.is_wait_fast(pid, tile) {
            return false;
        }
        if self.is_furiten(pid) {
            return false;
        }
        self.win_result(pid, tile, false, chankan).is_some()
    }

    fn kan_allowed(&self, pid: usize, new_meld: bool) -> bool {
        self.kan_count < MAX_KANS && (!new_meld || self.melds[pid].len() < MAX_MELDS) && !self.wall.is_empty()
    }

    fn can_ankan(&self, pid: usize, tile: Tile) -> bool {
        if !self.kan_allowed(pid, true) {
            return false;
        }
        let Some(drawn) = self.last_drawn[pid] else { return false };
        if self.hands[pid].iter().filter(|&&t| t == tile).count() != 4 {
            return false;
        }
        if !self.riichi[pid] {
            return true;
        }
        if drawn != tile {
            return false;
        }
        let mut before = self.hands[pid].clone();
        if let Some(pos) = before.iter().position(|&t| t == drawn) {
            before.remove(pos);
        }
        let n_melds = self.melds[pid].len();
        let mut waits_before = shanten::waits_of(&before, n_melds);
        if waits_before.is_empty() {
            return false;
        }
        for &w in &waits_before {
            let mut hw = before.clone();
            hw.push(w);
            if !shanten::tile_only_as_triplet(&hw, tile, 4 - n_melds as i32) {
                return false;
            }
        }
        let after: Vec<Tile> = self.hands[pid].iter().copied().filter(|&t| t != tile).collect();
        let mut waits_after = shanten::waits_of(&after, n_melds + 1);
        waits_before.sort();
        waits_after.sort();
        waits_before == waits_after
    }

    fn can_shouminkan(&self, pid: usize, tile: Tile) -> bool {
        if !self.kan_allowed(pid, false) {
            return false;
        }
        if self.riichi[pid] || self.last_drawn[pid].is_none() {
            return false;
        }
        if !self.hands[pid].contains(&tile) {
            return false;
        }
        self.melds[pid].iter().any(|m| m.kind == MeldKind::Pon && m.tiles[0] == tile)
    }

    fn kuikae_tiles(&self, called: Tile, used: &[Tile]) -> Vec<Tile> {
        let called_n = norm(called);
        let mut forbidden = vec![called_n];
        if used.len() == 2 {
            let u0 = norm(used[0]);
            let u1 = norm(used[1]);
            if suit(u0) == suit(u1) && !is_honor(u0) {
                let (a, b) = (rank(u0).min(rank(u1)), rank(u0).max(rank(u1)));
                let base = u0 / 9 * 9;
                if b == a + 1 {
                    for end in [a as i32 - 1, b as i32 + 1] {
                        if (1..=9).contains(&end) {
                            let t = base + (end - 1) as u8;
                            if t != called_n {
                                forbidden.push(t);
                            }
                        }
                    }
                }
            }
        }
        forbidden
    }

    #[inline]
    fn has_discard_after_pon(&self, pid: usize, called: Tile) -> bool {
        let cn = norm(called);
        self.hands[pid].iter().any(|&t| norm(t) != cn)
    }

    #[inline]
    fn has_discard_after_chi(&self, pid: usize, called: Tile, pair: [Tile; 2]) -> bool {
        let cn = norm(called);
        let u0 = norm(pair[0]);
        let u1 = norm(pair[1]);
        let mut f1 = cn;
        if suit(u0) == suit(u1) && !is_honor(u0) {
            let (a, b) = (rank(u0).min(rank(u1)), rank(u0).max(rank(u1)));
            if b == a + 1 {
                let base = u0 / 9 * 9;
                for end in [a as i32 - 1, b as i32 + 1] {
                    if (1..=9).contains(&end) {
                        let t = base + (end - 1) as u8;
                        if t != cn {
                            f1 = t;
                            break;
                        }
                    }
                }
            }
        }
        let mut r0 = 1u8;
        let mut r1 = 1u8;
        for &t in &self.hands[pid] {
            let nt = norm(t);
            if nt == u0 && r0 > 0 {
                r0 -= 1;
                continue;
            }
            if nt == u1 && r1 > 0 {
                r1 -= 1;
                continue;
            }
            if nt != cn && nt != f1 {
                return true;
            }
        }
        false
    }

    fn forbidden_discards(&self, pid: usize) -> Vec<Tile> {
        match &self.kuikae {
            Some((p, v)) if *p == pid => v.clone(),
            _ => Vec::new(),
        }
    }

    #[inline]
    fn is_banned(&self, pid: usize, t: Tile) -> bool {
        match &self.kuikae {
            Some((p, v)) if *p == pid => v.contains(&t),
            _ => false,
        }
    }

    #[inline]
    fn has_banned(&self, pid: usize) -> bool {
        matches!(&self.kuikae, Some((p, v)) if *p == pid && !v.is_empty())
    }

    fn discardable_native(&self, pid: usize, check_banned: bool, out: &mut Vec<(Tile, bool)>) {
        out.clear();
        let mut seen = [false; 34];
        for &t in &self.hands[pid] {
            let nt = norm(t);
            if !seen[nt as usize] {
                seen[nt as usize] = true;
                if check_banned && self.is_banned(pid, nt) {
                    continue;
                }
                if rank(nt) == 5 && !is_honor(nt) && self.red[pid][suit(nt) as usize] > 0 {
                    if self.plain_copies(pid, nt) > 0 {
                        out.push((nt, false));
                    }
                    out.push((nt, true));
                } else {
                    out.push((nt, false));
                }
            }
        }
        out.sort_by_key(|&(t, red)| (sort_key(t), red));
    }

    pub fn get_legal_actions_native(&self, pid: usize, out: &mut Vec<NativeAction>) {
        out.clear();
        let hand = &self.hands[pid];
        let drawn = self.last_drawn[pid];
        let n_melds = self.melds[pid].len();
        let has_ban = self.has_banned(pid);
        if self.riichi[pid] {
            if let Some(d) = drawn {
                let c_raw = shanten::counts_of(hand);
                if shanten::is_agari_counts(&shanten::padded_counts_raw(&c_raw, if hand.len() > 14 { 0 } else { n_melds.min((14 - hand.len()) / 3) }))
                    && self.win_result(pid, d, true, false).is_some()
                {
                    out.push(NativeAction::Tsumo);
                }
                if self.can_ankan(pid, d) {
                    out.push(NativeAction::Kan { tile: d });
                }
                out.push(NativeAction::Discard { tile: d, red: self.last_drawn_red[pid] });
            }
            if out.is_empty() {
                let mut uniq = Vec::with_capacity(14);
                self.discardable_native(pid, has_ban, &mut uniq);
                for (t, red) in uniq {
                    out.push(NativeAction::Discard { tile: t, red });
                }
            }
            return;
        }
        let mut c_raw = [0u8; 34];
        for &t in hand {
            c_raw[norm(t) as usize] += 1;
        }
        let mut uniq_pairs = [(0u8, false); 28];
        let mut n_uniq = 0usize;
        let mut seen = [false; 34];
        for &t in hand {
            let nt = norm(t);
            if !seen[nt as usize] {
                seen[nt as usize] = true;
                if has_ban && self.is_banned(pid, nt) {
                    continue;
                }
                if rank(nt) == 5 && !is_honor(nt) && self.red[pid][suit(nt) as usize] > 0 {
                    if c_raw[nt as usize] as i32 > self.red[pid][suit(nt) as usize] as i32 {
                        uniq_pairs[n_uniq] = (nt, false);
                        n_uniq += 1;
                    }
                    uniq_pairs[n_uniq] = (nt, true);
                    n_uniq += 1;
                } else {
                    uniq_pairs[n_uniq] = (nt, false);
                    n_uniq += 1;
                }
            }
        }
        uniq_pairs[..n_uniq].sort_by_key(|&(t, red)| (sort_key(t), red));
        for &(t, red) in &uniq_pairs[..n_uniq] {
            out.push(NativeAction::Discard { tile: t, red });
        }
        if drawn.is_some() && !self.any_call && self.discard_count[pid] == 0 && kyuushu_kinds(hand) >= 9 {
            out.push(NativeAction::Kyuushu);
        }
        let n_hand = hand.len();
        if self.is_closed(pid) && self.points[pid] >= 1000 && drawn.is_some() && self.wall.len() >= RIICHI_MIN_WALL
            && shanten::is_tenpai_or_better_raw(&c_raw, n_hand, n_melds)
        {
            for &(t, red) in &uniq_pairs[..n_uniq] {
                let mut c_rest = c_raw;
                c_rest[t as usize] -= 1;
                if shanten::shanten_raw_counts(&c_rest, n_hand - 1, n_melds) == 0 {
                    out.push(NativeAction::Riichi { tile: t, red });
                }
            }
        }
        if drawn.is_some() && self.kan_count < MAX_KANS && !self.wall.is_empty() {
            let can_new = n_melds < MAX_MELDS;
            let mut kan_tiles = [0u8; 14];
            let mut n_kan = 0usize;
            for i in 0..34u8 {
                let cnt = c_raw[i as usize];
                if cnt == 0 {
                    continue;
                }
                let ok_ankan = can_new && cnt == 4;
                let ok_shou = !self.melds[pid].is_empty()
                    && self.melds[pid].iter().any(|m| m.kind == MeldKind::Pon && m.tiles[0] == i);
                if ok_ankan || ok_shou {
                    kan_tiles[n_kan] = i;
                    n_kan += 1;
                }
            }
            if n_kan > 0 {
                kan_tiles[..n_kan].sort_by_key(|&t| sort_key(t));
                for &t in &kan_tiles[..n_kan] {
                    out.push(NativeAction::Kan { tile: t });
                }
            }
        }
        if let Some(d) = drawn {
            let nm_w = if n_hand > 14 { 0 } else { n_melds.min((14 - n_hand) / 3) };
            if shanten::is_agari_counts(&shanten::padded_counts_raw(&c_raw, nm_w))
                && self.win_result(pid, d, true, false).is_some()
            {
                out.push(NativeAction::Tsumo);
            }
        }
    }

    pub fn get_legal_actions(&self, pid: usize) -> Vec<String> {
        let mut acts = Vec::with_capacity(18);
        self.get_legal_actions_native(pid, &mut acts);
        acts.into_iter().map(|a| a.to_xml()).collect()
    }

    fn kokushi_robbers(&self, pid: usize, tile: Tile) -> Vec<usize> {
        if !is_orphan(tile) {
            return Vec::new();
        }
        let mut out = Vec::new();
        for p in 0..4 {
            if p == pid || self.is_furiten(p) {
                continue;
            }
            let hand = &self.hands[p];
            if hand.len() != 13 || !self.melds[p].is_empty() {
                continue;
            }
            if !hand.iter().all(|&t| is_orphan(t)) {
                continue;
            }
            if let Some(res) = self.win_result(p, tile, false, true) {
                if res.yaku.iter().any(|y| y.name().contains("Kokushi")) {
                    out.push(p);
                }
            }
        }
        out
    }

    fn chi_pairs(&self, pid: usize, tile: Tile) -> Vec<[Tile; 2]> {
        let v = rank(tile) as i32;
        let base = norm(tile) / 9 * 9;
        let hand = &self.hands[pid];
        let mut pairs = Vec::new();
        for (a, b) in [(v - 2, v - 1), (v - 1, v + 1), (v + 1, v + 2)] {
            if (1..=9).contains(&a) && (1..=9).contains(&b) {
                let ta = base + (a - 1) as u8;
                let tb = base + (b - 1) as u8;
                if hand.contains(&ta) && hand.contains(&tb) {
                    pairs.push([ta, tb]);
                }
            }
        }
        pairs
    }

    pub fn get_interrupt_actions_native(&self, pid: usize, out: &mut Vec<NativeAction>) {
        self.get_interrupt_actions_native_inner(pid, false, out);
    }

    pub fn get_interrupt_actions_native_cached(&self, pid: usize, out: &mut Vec<NativeAction>) {
        self.get_interrupt_actions_native_inner(pid, true, out);
    }

    fn get_interrupt_actions_native_inner(&self, pid: usize, use_ron_cache: bool, out: &mut Vec<NativeAction>) {
        out.clear();
        if let Some(pk) = &self.pending_kan {
            out.push(NativeAction::Skip);
            if pid != pk.player {
                if pk.ankan {
                    if self.kokushi_robbers(pk.player, pk.tile).contains(&pid) {
                        out.push(NativeAction::Ron);
                    }
                } else if (!use_ron_cache || self.ron_chance[pid]) && self.can_ron(pid, pk.tile, true) {
                    out.push(NativeAction::Ron);
                }
            }
            return;
        }
        let Some(tile) = self.last_discard else {
            out.push(NativeAction::Skip);
            return;
        };
        if self.finished {
            out.push(NativeAction::Skip);
            return;
        }
        out.push(NativeAction::Skip);
        if (!use_ron_cache || self.ron_chance[pid]) && self.can_ron(pid, tile, false) {
            out.push(NativeAction::Ron);
        }
        if self.riichi[pid] || self.wall.is_empty() || self.melds[pid].len() >= MAX_MELDS {
            return;
        }
        let tn = norm(tile);
        let cnt = self.hands[pid].iter().filter(|&&t| t == tile).count();
        if cnt >= 2 && self.has_discard_after_pon(pid, tn) {
            out.push(NativeAction::Pon { tile });
        }
        if cnt >= 3 && self.kan_count < MAX_KANS {
            out.push(NativeAction::Kan { tile });
        }
        if let Some(ld) = self.last_discarder {
            if (ld + 1) % 4 == pid && !is_honor(tile) {
                let v = rank(tn) as i32;
                let base = tn / 9 * 9;
                let hand = &self.hands[pid];
                for (a, b) in [(v - 2, v - 1), (v - 1, v + 1), (v + 1, v + 2)] {
                    if (1..=9).contains(&a) && (1..=9).contains(&b) {
                        let ta = base + (a - 1) as u8;
                        let tb = base + (b - 1) as u8;
                        if hand.contains(&ta) && hand.contains(&tb) && self.has_discard_after_chi(pid, tn, [ta, tb]) {
                            out.push(NativeAction::Chi { tile, with: [ta, tb] });
                        }
                    }
                }
            }
        }
    }

    pub fn get_interrupt_actions(&self, pid: usize) -> Vec<String> {
        let mut acts = Vec::with_capacity(6);
        self.get_interrupt_actions_native(pid, &mut acts);
        acts.into_iter().map(|a| a.to_xml()).collect()
    }

    // ---- turn phase ----
    fn do_discard(&mut self, pid: usize, tile: Tile, riichi_mark: bool, red: bool) {
        let tsumogiri = self.last_drawn[pid] == Some(tile) && self.last_drawn_red[pid] == red;
        let sp: Tile = if red { match suit(tile) { 0 => RED_M, 1 => RED_P, _ => RED_S } } else { tile };
        self.river_events[pid].push(RiverEvent { tile: sp, tsumogiri, riichi: riichi_mark, called: false, idx: self.discard_count[pid] });
        if riichi_mark {
            self.riichi_turn[pid] = Some(self.discard_count[pid]);
        }
        self.take_from_hand(pid, tile, 1, red);
        self.discards[pid].push((sp, riichi_mark));
        self.furiten_river[pid].push(tile);
        self.last_discard = Some(tile);
        self.last_discard_red = red;
        self.last_discarder = Some(pid);
        self.last_drawn[pid] = None;
        self.rinshan[pid] = false;
        self.ippatsu[pid] = false;
        self.discard_count[pid] += 1;
        self.kuikae = None;
        while self.pending_dora_reveal > 0 {
            self.pending_dora_reveal -= 1;
            self.reveal_kan_dora();
        }
        if !self.any_call && self.discard_count.iter().sum::<usize>() == 4 && self.discard_count.iter().all(|&c| c == 1) {
            let f0 = self.furiten_river[0][0];
            if (1..4).all(|i| self.furiten_river[i][0] == f0) && (27..=30).contains(&f0) {
                self.pending_abort = Some("四风连打".to_string());
            }
        }
        if self.kan_count >= 4 && self.kan_players.iter().filter(|&&b| b).count() >= 2 {
            self.pending_abort = Some("四杠散了".to_string());
        }
        self.ron_chance = [false; 4];
        for p in 0..4 {
            if p != pid && self.is_wait_fast(p, tile) {
                self.ron_chance[p] = true;
            }
        }
    }

    fn forced_discard(&mut self, pid: usize) {
        if self.hands[pid].is_empty() {
            return;
        }
        if self.riichi[pid] {
            if let Some(d) = self.last_drawn[pid] {
                if self.hands[pid].contains(&d) {
                    let red = self.last_drawn_red[pid];
                    self.do_discard(pid, d, false, red);
                    return;
                }
            }
        }
        let banned = self.forbidden_discards(pid);
        let pool: Vec<Tile> = self.hands[pid].iter().copied().filter(|t| !banned.contains(t)).collect();
        let pool = if pool.is_empty() { self.hands[pid].clone() } else { pool };
        let t = pool[self.rng.randbelow(pool.len() as u64) as usize];
        let red = self.plain_copies(pid, t) == 0;
        self.do_discard(pid, t, false, red);
    }

    /// Returns (rewards, done, info). Text observations are never produced.
    pub fn step(&mut self, pid: usize, action_xml: &str) -> ([f64; 4], bool, StepInfo) {
        let mut rewards = [0.0f64; 4];
        let mut info = StepInfo::default();
        let parsed = parse_action(action_xml);
        match parsed {
            None => {
                rewards[pid] = FORMAT_PENALTY;
                self.forced_discard(pid);
                info.discarded = true;
            }
            Some(a) => {
                let drawn = self.last_drawn[pid];
                let banned = self.forbidden_discards(pid);
                let raw_tile = a.tile.as_deref().and_then(parse);
                let red = raw_tile.map(is_red).unwrap_or(false);
                let tile = raw_tile.map(norm);
                let has_copy = match tile {
                    Some(t) => self.hands[pid].contains(&t) && if red {
                        self.red[pid][suit(t) as usize] > 0
                    } else {
                        self.plain_copies(pid, t) > 0
                    },
                    None => false,
                };
                let kind = a.kind.as_str();
                if kind == "discard" && has_copy && !banned.contains(&tile.unwrap())
                    && (!self.riichi[pid] || (tile == drawn && red == self.last_drawn_red[pid]))
                {
                    self.do_discard(pid, tile.unwrap(), false, red);
                    info.discarded = true;
                } else if kind == "riichi" && has_copy && !banned.contains(&tile.unwrap()) && !self.riichi[pid]
                    && self.is_closed(pid) && self.points[pid] >= 1000 && self.wall.len() >= RIICHI_MIN_WALL
                    && self.riichi_tenpai(pid, tile.unwrap())
                {
                    self.riichi[pid] = true;
                    self.riichi_pending = Some(pid);
                    self.daburu[pid] = self.discard_count[pid] == 0 && !self.any_call;
                    self.do_discard(pid, tile.unwrap(), true, red);
                    self.ippatsu[pid] = true;
                    info.discarded = true;
                } else if kind == "kyuushu" && drawn.is_some() && !self.any_call && self.discard_count[pid] == 0
                    && kyuushu_kinds(&self.hands[pid]) >= 9
                {
                    self.abort("九种九牌");
                    return (rewards, true, info);
                } else if kind == "tsumo" && drawn.is_some() && self.win_result(pid, drawn.unwrap(), true, false).is_some() {
                    let res = self.win_result(pid, drawn.unwrap(), true, false).unwrap();
                    self.settle_tsumo(pid, &res);
                    return (rewards, true, info);
                } else if kind == "kan" && tile.is_some() && self.can_ankan(pid, tile.unwrap()) {
                    let t = tile.unwrap();
                    let robbers = self.kokushi_robbers(pid, t);
                    if !robbers.is_empty() {
                        self.pending_kan = Some(PendingKan { player: pid, tile: t, ankan: true, red: false });
                        self.ron_chance = [false; 4];
                        for r in robbers {
                            self.ron_chance[r] = true;
                        }
                        info.chankan = Some(t);
                        return (rewards, false, info);
                    }
                    self.do_ankan(pid, t);
                } else if kind == "kan" && tile.is_some() && self.can_shouminkan(pid, tile.unwrap()) {
                    let t = tile.unwrap();
                    let red_k = self.plain_copies(pid, t) == 0 && self.red[pid][suit(t) as usize] > 0 && !is_honor(t);
                    self.pending_kan = Some(PendingKan { player: pid, tile: t, ankan: false, red: red_k });
                    self.ron_chance = [false; 4];
                    for p in 0..4 {
                        if p != pid && self.is_wait_fast(p, t) {
                            self.ron_chance[p] = true;
                        }
                    }
                    info.chankan = Some(t);
                    return (rewards, false, info);
                } else {
                    rewards[pid] = ILLEGAL_PENALTY;
                    self.forced_discard(pid);
                    info.discarded = true;
                }
            }
        }
        sort_hand(&mut self.hands[pid]);
        (rewards, self.finished, info)
    }

    /// Zero-allocation turn-phase step for VecEnv.
    pub fn step_native(&mut self, pid: usize, act: NativeAction) -> ([f64; 4], bool, StepInfo) {
        let mut rewards = [0.0f64; 4];
        let mut info = StepInfo::default();
        let drawn = self.last_drawn[pid];
        let banned = self.has_banned(pid);
        match act {
            NativeAction::Discard { tile, red } => {
                let t = norm(tile);
                let has_copy = self.hands[pid].contains(&t) && if red {
                    self.red[pid][suit(t) as usize] > 0
                } else {
                    self.plain_copies(pid, t) > 0
                };
                if has_copy && !(banned && self.is_banned(pid, t))
                    && (!self.riichi[pid] || (Some(t) == drawn && red == self.last_drawn_red[pid]))
                {
                    self.do_discard(pid, t, false, red);
                    info.discarded = true;
                } else {
                    rewards[pid] = ILLEGAL_PENALTY;
                    self.forced_discard(pid);
                    info.discarded = true;
                }
            }
            NativeAction::Riichi { tile, red } => {
                let t = norm(tile);
                let has_copy = self.hands[pid].contains(&t) && if red {
                    self.red[pid][suit(t) as usize] > 0
                } else {
                    self.plain_copies(pid, t) > 0
                };
                if has_copy && !(banned && self.is_banned(pid, t)) && !self.riichi[pid]
                    && self.is_closed(pid) && self.points[pid] >= 1000 && self.wall.len() >= RIICHI_MIN_WALL
                    && self.riichi_tenpai(pid, t)
                {
                    self.riichi[pid] = true;
                    self.riichi_pending = Some(pid);
                    self.daburu[pid] = self.discard_count[pid] == 0 && !self.any_call;
                    self.do_discard(pid, t, true, red);
                    self.ippatsu[pid] = true;
                    info.discarded = true;
                } else {
                    rewards[pid] = ILLEGAL_PENALTY;
                    self.forced_discard(pid);
                    info.discarded = true;
                }
            }
            NativeAction::Kyuushu => {
                if drawn.is_some() && !self.any_call && self.discard_count[pid] == 0
                    && kyuushu_kinds(&self.hands[pid]) >= 9
                {
                    self.abort("九种九牌");
                    return (rewards, true, info);
                }
                rewards[pid] = ILLEGAL_PENALTY;
                self.forced_discard(pid);
                info.discarded = true;
            }
            NativeAction::Tsumo => {
                if let Some(d) = drawn {
                    if let Some(res) = self.win_result(pid, d, true, false) {
                        self.settle_tsumo(pid, &res);
                        return (rewards, true, info);
                    }
                }
                rewards[pid] = ILLEGAL_PENALTY;
                self.forced_discard(pid);
                info.discarded = true;
            }
            NativeAction::Kan { tile } => {
                let t = norm(tile);
                if self.can_ankan(pid, t) {
                    let robbers = self.kokushi_robbers(pid, t);
                    if !robbers.is_empty() {
                        self.pending_kan = Some(PendingKan { player: pid, tile: t, ankan: true, red: false });
                        self.ron_chance = [false; 4];
                        for r in robbers {
                            self.ron_chance[r] = true;
                        }
                        info.chankan = Some(t);
                        return (rewards, false, info);
                    }
                    self.do_ankan(pid, t);
                } else if self.can_shouminkan(pid, t) {
                    let red_k = self.plain_copies(pid, t) == 0 && self.red[pid][suit(t) as usize] > 0 && !is_honor(t);
                    self.pending_kan = Some(PendingKan { player: pid, tile: t, ankan: false, red: red_k });
                    self.ron_chance = [false; 4];
                    for p in 0..4 {
                        if p != pid && self.is_wait_fast(p, t) {
                            self.ron_chance[p] = true;
                        }
                    }
                    info.chankan = Some(t);
                    return (rewards, false, info);
                } else {
                    rewards[pid] = ILLEGAL_PENALTY;
                    self.forced_discard(pid);
                    info.discarded = true;
                }
            }
            _ => {
                rewards[pid] = ILLEGAL_PENALTY;
                self.forced_discard(pid);
                info.discarded = true;
            }
        }
        sort_hand(&mut self.hands[pid]);
        (rewards, self.finished, info)
    }

    /// Zero-allocation interrupt-phase step for VecEnv.
    pub fn step_interrupt_native(&mut self, pid: usize, act: NativeAction) -> ([f64; 4], bool, StepInfo) {
        let mut rewards = [0.0f64; 4];
        let mut info = StepInfo::default();
        if matches!(act, NativeAction::Ron) {
            let (r, done, i) = self.step_ron(&[pid]);
            info.interrupt = i.interrupt;
            return (r, done, info);
        }
        if self.pending_kan.is_some() {
            if !matches!(act, NativeAction::Skip) {
                rewards[pid] = ILLEGAL_PENALTY;
            }
            return (rewards, false, info);
        }
        let Some(tile) = self.last_discard else { return (rewards, false, info) };
        if matches!(act, NativeAction::Skip) {
            return (rewards, false, info);
        }
        let mut interrupted = false;
        let can_meld = !self.riichi[pid] && self.melds[pid].len() < MAX_MELDS && !self.wall.is_empty();
        let cnt = self.hands[pid].iter().filter(|&&t| t == tile).count();
        let ld = self.last_discarder.unwrap();
        match act {
            NativeAction::Pon { .. } if can_meld && cnt >= 2 => {
                let used = self.take_from_hand(pid, tile, 2, false);
                self.melds[pid].push(Meld { kind: MeldKind::Pon, tiles: vec![tile; 3], opened: true, from: Some(ld),
                                            red: used + self.last_discard_red as u8 });
                self.record_pao(pid, tile, Some(ld));
                self.kuikae = Some((pid, self.kuikae_tiles(tile, &[])));
                self.claim_discard(pid);
                interrupted = true;
            }
            NativeAction::Kan { .. } if can_meld && cnt >= 3 && self.kan_count < MAX_KANS => {
                let used = self.take_from_hand(pid, tile, 3, false);
                self.melds[pid].push(Meld { kind: MeldKind::Kan, tiles: vec![tile; 4], opened: true, from: Some(ld),
                                            red: used + self.last_discard_red as u8 });
                self.record_pao(pid, tile, Some(ld));
                self.claim_discard(pid);
                self.after_kan(pid, false);
                interrupted = true;
            }
            NativeAction::Chi { with, .. } if can_meld && !is_honor(tile) && (ld + 1) % 4 == pid => {
                let pairs = self.chi_pairs(pid, tile);
                if !pairs.is_empty() {
                    let mut ws = [norm(with[0]), norm(with[1])];
                    ws.sort();
                    let chosen = pairs.iter().find(|p| { let mut q = [p[0], p[1]]; q.sort(); q == ws }).copied()
                        .unwrap_or(pairs[0]);
                    let mut used = 0u8;
                    for &t in &chosen {
                        used += self.take_from_hand(pid, t, 1, false);
                    }
                    let mut seq = vec![chosen[0], chosen[1], tile];
                    seq.sort_by_key(|&t| sort_key(t));
                    self.melds[pid].push(Meld { kind: MeldKind::Chi, tiles: seq, opened: true, from: Some(ld),
                                                red: used + self.last_discard_red as u8 });
                    self.kuikae = Some((pid, self.kuikae_tiles(tile, &chosen)));
                    self.claim_discard(pid);
                    interrupted = true;
                }
            }
            _ => {}
        }
        if !interrupted {
            rewards[pid] = ILLEGAL_PENALTY;
        }
        sort_hand(&mut self.hands[pid]);
        info.interrupt = interrupted;
        (rewards, false, info)
    }

    fn riichi_tenpai(&self, pid: usize, discard: Tile) -> bool {
        let mut rest = self.hands[pid].clone();
        if let Some(pos) = rest.iter().position(|&t| t == discard) {
            rest.remove(pos);
        }
        self.shanten_of(&rest, self.melds[pid].len()) == 0
    }

    fn do_ankan(&mut self, pid: usize, tile: Tile) {
        let used_red = self.take_from_hand(pid, tile, 4, false);
        self.melds[pid].push(Meld { kind: MeldKind::Ankan, tiles: vec![tile; 4], opened: false, from: None, red: used_red });
        self.after_kan(pid, true);
    }

    pub fn resolve_pending_kan(&mut self) {
        let Some(pk) = self.pending_kan.take() else { return };
        self.apply_missed_ron();
        if pk.ankan {
            self.do_ankan(pk.player, pk.tile);
            return;
        }
        let pid = pk.player;
        let tile = pk.tile;
        let Some(idx) = self.melds[pid].iter().position(|m| m.kind == MeldKind::Pon && m.tiles[0] == tile) else { return };
        if !self.hands[pid].contains(&tile) {
            return;
        }
        let used = self.take_from_hand(pid, tile, 1, false);
        let m = &mut self.melds[pid][idx];
        m.red += used;
        m.kind = MeldKind::Shouminkan;
        m.tiles = vec![tile; 4];
        self.after_kan(pid, false);
    }

    fn after_kan(&mut self, pid: usize, reveal_now: bool) {
        self.kan_count += 1;
        self.kan_players[pid] = true;
        self.any_call = true;
        self.ippatsu = [false; 4];
        if reveal_now {
            self.reveal_kan_dora();
        } else {
            self.pending_dora_reveal += 1;
        }
        self.rinshan_draw(pid);
        sort_hand(&mut self.hands[pid]);
    }

    fn reveal_kan_dora(&mut self) {
        let k = self.dora_indicators.len();
        if k < 5 {
            self.dora_indicators.push(self.dead_wall[4 + k]);
            self.ura_indicators.push(self.dead_wall[9 + k]);
        }
    }

    fn rinshan_draw(&mut self, pid: usize) {
        if self.rinshan_idx >= 4 || self.wall.is_empty() {
            return;
        }
        let raw = self.dead_wall[self.rinshan_idx];
        self.rinshan_idx += 1;
        self.wall.remove(0);
        let t = self.give(pid, raw);
        sort_hand(&mut self.hands[pid]);
        self.last_drawn[pid] = Some(t);
        self.rinshan[pid] = true;
        self.temp_furiten[pid] = false;
    }

    /// Returns `done`.
    pub fn advance_turn(&mut self) -> bool {
        self.confirm_riichi();
        self.apply_missed_ron();
        if self.finished {
            return true;
        }
        if let Some(reason) = self.pending_abort.take() {
            self.abort(&reason);
            return true;
        }
        self.turn = (self.turn + 1) % 4;
        if self.wall.is_empty() {
            self.ryuukyoku();
            return true;
        }
        let raw = self.wall.pop().unwrap();
        let t = self.give(self.turn, raw);
        let turn = self.turn;
        sort_hand(&mut self.hands[turn]);
        self.last_drawn[turn] = Some(t);
        self.rinshan[turn] = false;
        self.temp_furiten[turn] = false;
        false
    }

    fn confirm_riichi(&mut self) {
        let Some(pid) = self.riichi_pending else { return };
        self.points[pid] -= 1000;
        self.kyotaku += 1000;
        self.riichi_pending = None;
        if self.riichi.iter().all(|&r| r) {
            self.abort("四家立直");
        }
    }

    fn void_riichi(&mut self) {
        let Some(pid) = self.riichi_pending else { return };
        self.riichi[pid] = false;
        self.ippatsu[pid] = false;
        self.daburu[pid] = false;
        self.riichi_pending = None;
        if let Some(last) = self.discards[pid].last_mut() {
            if last.1 {
                last.1 = false;
            }
        }
        if let Some(ev) = self.river_events[pid].last_mut() {
            ev.riichi = false;
        }
        self.riichi_turn[pid] = None;
    }

    fn apply_missed_ron(&mut self) {
        for pid in 0..4 {
            if self.ron_chance[pid] {
                if self.riichi[pid] {
                    self.perm_furiten[pid] = true;
                } else {
                    self.temp_furiten[pid] = true;
                }
            }
        }
        self.ron_chance = [false; 4];
    }

    // ---- interrupt phase ----
    pub fn step_ron(&mut self, player_ids: &[usize]) -> ([f64; 4], bool, StepInfo) {
        let mut rewards = [0.0f64; 4];
        let mut info = StepInfo::default();
        let (tile, discarder, chankan) = if let Some(pk) = &self.pending_kan {
            (pk.tile, pk.player, true)
        } else if let Some(t) = self.last_discard {
            (t, self.last_discarder.unwrap(), false)
        } else {
            for &pid in player_ids {
                rewards[pid] = ILLEGAL_PENALTY;
            }
            return (rewards, false, info);
        };
        let robbers = match &self.pending_kan {
            Some(pk) if pk.ankan => Some(self.kokushi_robbers(discarder, tile)),
            _ => None,
        };
        let mut winners: Vec<(usize, ScoreResult)> = Vec::new();
        for &pid in player_ids {
            let mut result = if !self.is_furiten(pid) { self.win_result(pid, tile, false, chankan) } else { None };
            if let Some(r) = &robbers {
                if !r.contains(&pid) {
                    result = None;
                }
            }
            match result {
                None => rewards[pid] = ILLEGAL_PENALTY,
                Some(res) => winners.push((pid, res)),
            }
        }
        if winners.is_empty() {
            return (rewards, false, info);
        }
        self.pending_kan = None;
        info.interrupt = true;
        info.winners = winners.iter().map(|w| w.0).collect();
        if winners.len() >= 3 {
            if self.riichi_pending == Some(discarder) {
                self.void_riichi();
            }
            self.abort("三家和了");
            info.abort = Some("三家和了".to_string());
            return (rewards, true, info);
        }
        self.settle_ron(&winners, discarder, chankan);
        (rewards, true, info)
    }

    pub fn step_interrupt(&mut self, pid: usize, action_xml: &str) -> ([f64; 4], bool, StepInfo) {
        let mut rewards = [0.0f64; 4];
        let mut info = StepInfo::default();
        let Some(a) = parse_action(action_xml) else {
            rewards[pid] = FORMAT_PENALTY;
            return (rewards, false, info);
        };
        if a.kind == "ron" {
            let (r, done, i) = self.step_ron(&[pid]);
            info.interrupt = i.interrupt;
            return (r, done, info);
        }
        if self.pending_kan.is_some() {
            if a.kind != "skip" {
                rewards[pid] = ILLEGAL_PENALTY;
            }
            return (rewards, false, info);
        }
        let Some(tile) = self.last_discard else { return (rewards, false, info) };
        if a.kind == "skip" {
            return (rewards, false, info);
        }
        let mut interrupted = false;
        let can_meld = !self.riichi[pid] && self.melds[pid].len() < MAX_MELDS && !self.wall.is_empty();
        let cnt = self.hands[pid].iter().filter(|&&t| t == tile).count();
        let ld = self.last_discarder.unwrap();
        if a.kind == "pon" && can_meld && cnt >= 2 {
            let used = self.take_from_hand(pid, tile, 2, false);
            self.melds[pid].push(Meld { kind: MeldKind::Pon, tiles: vec![tile; 3], opened: true, from: Some(ld),
                                        red: used + self.last_discard_red as u8 });
            self.record_pao(pid, tile, Some(ld));
            self.kuikae = Some((pid, self.kuikae_tiles(tile, &[])));
            self.claim_discard(pid);
            interrupted = true;
        } else if a.kind == "kan" && can_meld && cnt >= 3 && self.kan_count < MAX_KANS {
            let used = self.take_from_hand(pid, tile, 3, false);
            self.melds[pid].push(Meld { kind: MeldKind::Kan, tiles: vec![tile; 4], opened: true, from: Some(ld),
                                        red: used + self.last_discard_red as u8 });
            self.record_pao(pid, tile, Some(ld));
            self.claim_discard(pid);
            self.after_kan(pid, false);
            interrupted = true;
        } else if a.kind == "chi" && can_meld && !is_honor(tile) && (ld + 1) % 4 == pid {
            let pairs = self.chi_pairs(pid, tile);
            if !pairs.is_empty() {
                let wanted: Vec<Tile> = a.with.as_deref().unwrap_or("").split_whitespace()
                    .filter_map(parse).map(norm).collect();
                let mut ws = wanted.clone();
                ws.sort();
                let chosen = pairs.iter().find(|p| { let mut q = p.to_vec(); q.sort(); q == ws }).copied()
                    .unwrap_or(pairs[0]);
                let mut used = 0u8;
                for &t in &chosen {
                    used += self.take_from_hand(pid, t, 1, false);
                }
                let mut seq = vec![chosen[0], chosen[1], tile];
                seq.sort_by_key(|&t| sort_key(t));
                self.melds[pid].push(Meld { kind: MeldKind::Chi, tiles: seq, opened: true, from: Some(ld),
                                            red: used + self.last_discard_red as u8 });
                self.kuikae = Some((pid, self.kuikae_tiles(tile, &chosen)));
                self.claim_discard(pid);
                interrupted = true;
            }
        }
        if !interrupted {
            rewards[pid] = ILLEGAL_PENALTY;
        }
        sort_hand(&mut self.hands[pid]);
        info.interrupt = interrupted;
        (rewards, false, info)
    }

    fn claim_discard(&mut self, pid: usize) {
        self.pending_abort = None;
        self.confirm_riichi();
        self.apply_missed_ron();
        let ld = self.last_discarder.unwrap();
        self.discards[ld].pop();
        if let Some(ev) = self.river_events[ld].last_mut() {
            ev.called = true;
        }
        self.turn = pid;
        self.last_discard = None;
        self.last_drawn[pid] = None;
        self.rinshan[pid] = false;
        self.any_call = true;
        self.ippatsu = [false; 4];
        self.temp_furiten[pid] = false;
    }

    fn record_pao(&mut self, pid: usize, tile: Tile, feeder: Option<usize>) {
        let Some(f) = feeder else { return };
        if f == pid {
            return;
        }
        let n = norm(tile);
        let group: &[u8] = if (31..=33).contains(&n) { &[31, 32, 33] } else if (27..=30).contains(&n) { &[27, 28, 29, 30] } else { return };
        let mut owned = Vec::new();
        for m in &self.melds[pid] {
            let t = m.tiles[0];
            if group.contains(&t) && !owned.contains(&t) {
                owned.push(t);
            }
        }
        if owned.len() == group.len() {
            self.pao[pid] = Some(f);
        }
    }

    // ---- settlement ----
    fn pao_liable(&self, winner: usize, result: &ScoreResult) -> Option<usize> {
        let liable = self.pao[winner]?;
        if result.yaku.iter().any(|y| matches!(y, score::Yaku::Daisangen | score::Yaku::Daisuushi)) {
            Some(liable)
        } else {
            None
        }
    }

    fn yaku_str(result: &ScoreResult) -> String {
        result.yaku.iter().map(|y| y.name()).collect::<Vec<_>>().join(", ")
    }

    fn settle_tsumo(&mut self, winner: usize, result: &ScoreResult) {
        let main = result.main;
        let additional = result.additional;
        let liable = self.pao_liable(winner, result);
        let total = if winner == self.dealer { main * 3 } else { main + additional * 2 };
        if let Some(l) = liable {
            self.points[l] -= total;
            self.points[winner] += total;
        } else if winner == self.dealer {
            for i in 0..4 {
                if i != winner {
                    self.points[i] -= main;
                    self.points[winner] += main;
                }
            }
        } else {
            for i in 0..4 {
                if i == winner {
                    continue;
                }
                let pay = if i == self.dealer { main } else { additional };
                self.points[i] -= pay;
                self.points[winner] += pay;
            }
        }
        self.points[winner] += self.kyotaku;
        self.kyotaku = 0;
        self.finished = true;
        self.deal_end = Some(DealEnd { winners: vec![winner], ..Default::default() });
        let pao = liable.map(|l| format!(" | 包牌:玩家{l}")).unwrap_or_default();
        self.result_summary = format!("玩家{} 自摸 | {}番{}符 | {}{} | 点数: {}", winner, result.han, result.fu,
                                      Self::yaku_str(result), pao, fmt_points(&self.points));
        self.compute_final_rewards(None);
    }

    fn settle_ron(&mut self, winners: &[(usize, ScoreResult)], discarder: usize, chankan: bool) {
        if self.riichi_pending == Some(discarder) {
            self.void_riichi();
        } else {
            self.confirm_riichi();
        }
        let mut parts = Vec::new();
        for (pid, result) in winners {
            let cost = result.main;
            let liable = self.pao_liable(*pid, result);
            match liable {
                Some(l) if l != discarder => {
                    let half = cost / 2;
                    self.points[l] -= half;
                    self.points[discarder] -= cost - half;
                }
                _ => self.points[discarder] -= cost,
            }
            self.points[*pid] += cost;
            let how = if chankan { "抢杠" } else { "荣和" };
            let pao = liable.map(|l| format!(" | 包牌:玩家{l}")).unwrap_or_default();
            parts.push(format!("玩家{} {}(放铳:玩家{}) | {}番{}符 | {}{}", pid, how, discarder, result.han, result.fu,
                               Self::yaku_str(result), pao));
        }
        self.points[winners[0].0] += self.kyotaku;
        self.kyotaku = 0;
        self.finished = true;
        self.deal_end = Some(DealEnd { winners: winners.iter().map(|(p, _)| *p).collect(), houjuu: Some(discarder), ..Default::default() });
        self.result_summary = format!("{}{} | 点数: {}", parts.join(" ; "),
                                      if winners.len() > 1 { " | 双响" } else { "" }, fmt_points(&self.points));
        self.compute_final_rewards(Some(discarder));
    }

    fn abort(&mut self, reason: &str) {
        if self.finished {
            return;
        }
        self.pending_abort = None;
        self.finished = true;
        self.deal_end = Some(DealEnd { abort: true, ..Default::default() });
        self.result_summary = format!("途中流局({}) | 点数: {}", reason, fmt_points(&self.points));
        self.compute_final_rewards(None);
    }

    fn nagashi_mangan(&self) -> Vec<usize> {
        (0..4).filter(|&i| {
            let ev = &self.river_events[i];
            !ev.is_empty() && ev.iter().all(|e| !is_red(e.tile) && is_orphan(e.tile) && !e.called)
        }).collect()
    }

    fn ryuukyoku(&mut self) {
        if self.finished {
            return;
        }
        let nagashi = self.nagashi_mangan();
        if !nagashi.is_empty() {
            for &w in &nagashi {
                for i in 0..4 {
                    if i == w {
                        continue;
                    }
                    let pay = if w == self.dealer || i == self.dealer { 4000 } else { 2000 };
                    self.points[i] -= pay;
                    self.points[w] += pay;
                }
            }
            self.finished = true;
            self.deal_end = Some(DealEnd { nagashi: true, ..Default::default() });
            self.result_summary = format!("流局满贯 | 玩家{} | 点数: {}", fmt_list(&nagashi), fmt_points(&self.points));
            self.compute_final_rewards(None);
            return;
        }
        let tenpai: Vec<bool> = (0..4).map(|i| self.shanten_of(&self.hands[i], self.melds[i].len()) <= 0).collect();
        let n = tenpai.iter().filter(|&&b| b).count() as i64;
        if n > 0 && n < 4 {
            let gain = 3000 / n;
            let loss = 3000 / (4 - n);
            for i in 0..4 {
                self.points[i] += if tenpai[i] { gain } else { -loss };
            }
        }
        self.finished = true;
        self.deal_end = Some(DealEnd { tenpai: Some([tenpai[0], tenpai[1], tenpai[2], tenpai[3]]), ..Default::default() });
        let tl: Vec<usize> = (0..4).filter(|&i| tenpai[i]).collect();
        self.result_summary = format!("流局 | 听牌: {} | 点数: {}", fmt_list(&tl), fmt_points(&self.points));
        self.compute_final_rewards(None);
    }

    fn compute_final_rewards(&mut self, houjuu: Option<usize>) {
        let mut fr = [0.0f64; 4];
        for i in 0..4 {
            fr[i] = (self.points[i] - self.start_points[i]) as f64 * REWARD_SCALE;
        }
        if let Some(h) = houjuu {
            fr[h] += self.houjuu_extra;
            fr[h] -= self.seat_style[h][0];
            if self.houjuu_by_shanten.iter().any(|&p| p != 0.0) {
                // exp95: "don't deal in from a far hand" — tenpai pushes stay unpenalised, far hands pay
                let sh = self.shanten_of(&self.hands[h], self.melds[h].len());
                let idx = if sh <= 0 { 0 } else if sh == 1 { 1 } else { 2 };
                fr[h] -= self.houjuu_by_shanten[idx];
            }
        }
        // exp89: per-seat win bonus tau_a * (own positive point delta, normalized)
        if let Some(de) = &self.deal_end {
            for &w in &de.winners {
                let d = (self.points[w] - self.start_points[w]) as f64 * REWARD_SCALE;
                if d > 0.0 {
                    fr[w] += self.seat_style[w][1] * d;
                }
            }
        }
        if !self.rank_bonus {
            self.final_rewards = Some(fr);
            return;
        }
        // placement bonus with ties sharing the average of the spanned positions
        let mut order: Vec<usize> = (0..4).collect();
        order.sort_by_key(|&i| -self.points[i]);      // stable, like Python's sorted
        let mut pos = 0;
        while pos < 4 {
            let p = self.points[order[pos]];
            let tied: Vec<usize> = order.iter().copied().filter(|&i| self.points[i] == p).collect();
            let shared: f64 = RANK_BONUS[pos..pos + tied.len()].iter().sum::<f64>() / tied.len() as f64;
            for &i in &tied {
                fr[i] += shared;
            }
            pos += tied.len();
        }
        self.final_rewards = Some(fr);
    }
}

/// claims.py::_resolve_claims — one interrupt window. `cands` = (seat, action xml)
/// in seat order from the discarder. Returns (executed seats, done, reward per cand).
pub fn resolve_claims(t: &mut Table, cands: &[(usize, String)]) -> (Vec<usize>, bool, Vec<f64>) {
    let mut rewards = vec![0.0f64; cands.len()];
    let mut kinds: Vec<Option<String>> = Vec::with_capacity(cands.len());
    for (i, (_, xml)) in cands.iter().enumerate() {
        match parse_action(xml) {
            None => {
                rewards[i] = FORMAT_PENALTY;
                kinds.push(None);
            }
            Some(a) => kinds.push(Some(a.kind)),
        }
    }
    let ron_idx: Vec<usize> = (0..cands.len()).filter(|&i| kinds[i].as_deref() == Some("ron")).collect();
    if !ron_idx.is_empty() {
        let ids: Vec<usize> = ron_idx.iter().map(|&i| cands[i].0).collect();
        let (rw, done, info) = t.step_ron(&ids);
        for &i in &ron_idx {
            rewards[i] = rw[cands[i].0];
        }
        if !info.winners.is_empty() {
            let executed: Vec<usize> = ron_idx.iter().map(|&i| cands[i].0).filter(|p| info.winners.contains(p)).collect();
            return (executed, done, rewards);
        }
    }
    let prio = |k: &str| match k { "kan" => 1, "pon" => 2, "chi" => 3, _ => 9 };
    let mut others: Vec<usize> = (0..cands.len())
        .filter(|&i| matches!(kinds[i].as_deref(), Some(k) if k != "ron" && k != "skip"))
        .collect();
    others.sort_by_key(|&i| prio(kinds[i].as_deref().unwrap()));   // stable, like Python
    let mut executed = Vec::new();
    for i in others {
        if !executed.is_empty() {
            continue;
        }
        let (rw, _done, info) = t.step_interrupt(cands[i].0, &cands[i].1);
        rewards[i] = rw[cands[i].0];
        if info.interrupt {
            executed.push(cands[i].0);
        }
    }
    (executed, false, rewards)
}

/// Zero-allocation version of `resolve_claims` for VecEnv.
pub fn resolve_claims_native(t: &mut Table, cands: &[(usize, NativeAction)]) -> (Vec<usize>, bool, [f64; 4]) {
    let mut rewards = [0.0f64; 4];
    let mut ron_ids = [0usize; 3];
    let mut ron_idx = [0usize; 3];
    let mut n_ron = 0usize;
    for (i, &(seat, act)) in cands.iter().enumerate() {
        if matches!(act, NativeAction::Ron) {
            ron_ids[n_ron] = seat;
            ron_idx[n_ron] = i;
            n_ron += 1;
        }
    }
    if n_ron > 0 {
        let (rw, done, info) = t.step_ron(&ron_ids[..n_ron]);
        for k in 0..n_ron {
            rewards[ron_idx[k]] = rw[ron_ids[k]];
        }
        if !info.winners.is_empty() {
            let executed: Vec<usize> = ron_ids[..n_ron].iter().copied().filter(|p| info.winners.contains(p)).collect();
            return (executed, done, rewards);
        }
    }
    let prio = |a: NativeAction| match a {
        NativeAction::Kan { .. } => 1u8,
        NativeAction::Pon { .. } => 2,
        NativeAction::Chi { .. } => 3,
        _ => 9,
    };
    let mut others = [0usize; 3];
    let mut n_others = 0usize;
    for (i, &(_, act)) in cands.iter().enumerate() {
        if !matches!(act, NativeAction::Ron | NativeAction::Skip) {
            others[n_others] = i;
            n_others += 1;
        }
    }
    others[..n_others].sort_by_key(|&i| prio(cands[i].1));
    let mut executed = Vec::with_capacity(1);
    for &i in &others[..n_others] {
        if !executed.is_empty() {
            continue;
        }
        let (rw, _done, info) = t.step_interrupt_native(cands[i].0, cands[i].1);
        rewards[i] = rw[cands[i].0];
        if info.interrupt {
            executed.push(cands[i].0);
        }
    }
    (executed, false, rewards)
}

#[cfg(test)]
mod kuikae_tests {
    use super::*;

    fn mk_table(caller: usize, discard: Tile, hand: &[Tile], n_melds: usize, red_m: u8) -> Table {
        let mut t = Table::new_seeded(1, false);
        t.finished = false;
        t.pending_kan = None;
        t.last_discard = Some(norm(discard));
        t.last_discard_red = is_red(discard);
        t.last_discarder = Some((caller + 3) % 4);
        t.turn = (caller + 3) % 4;
        t.riichi = [false; 4];
        t.kan_count = 0;
        t.wall = vec![9; 20];
        t.hands[caller] = hand.iter().map(|&x| norm(x)).collect();
        t.red[caller] = [red_m, 0, 0];
        t.melds[caller] = (0..n_melds)
            .map(|i| Meld {
                kind: MeldKind::Pon,
                tiles: vec![9 + i as u8; 3],
                opened: true,
                from: Some(0),
                red: 0,
            })
            .collect();
        t
    }

    #[test]
    fn rust_kuikae_deadend_3meld_and_2meld() {
        let p = |s: &str| parse(s).unwrap();
        // 3-meld 4-tile: 2m 3m 4m 4m on 1m -> chi blocked
        let t = mk_table(1, p("1m"), &[p("2m"), p("3m"), p("4m"), p("4m")], 3, 0);
        let acts = t.get_interrupt_actions(1);
        assert!(!acts.iter().any(|a| a.contains("type=\"chi\"")), "{acts:?}");

        // 3-meld 4-tile: 1m 2m 3m 4m on 1m -> chi blocked
        let t = mk_table(1, p("1m"), &[p("1m"), p("2m"), p("3m"), p("4m")], 3, 0);
        let acts = t.get_interrupt_actions(1);
        assert!(!acts.iter().any(|a| a.contains("type=\"chi\"")), "{acts:?}");

        // 3-meld 4-tile: 1m 1m 1m 1m on 1m -> pon blocked, kan allowed
        let t = mk_table(1, p("1m"), &[p("1m"), p("1m"), p("1m"), p("1m")], 3, 0);
        let acts = t.get_interrupt_actions(1);
        assert!(!acts.iter().any(|a| a.contains("type=\"pon\"")), "{acts:?}");
        assert!(acts.iter().any(|a| a.contains("type=\"kan\"")), "{acts:?}");

        // 3-meld 4-tile red-5: 3m 4m 5m 0m on 2m -> chi blocked
        let t = mk_table(1, p("2m"), &[p("3m"), p("4m"), p("5m"), p("0m")], 3, 1);
        let acts = t.get_interrupt_actions(1);
        assert!(!acts.iter().any(|a| a.contains("type=\"chi\"")), "{acts:?}");

        // 3-meld 4-tile red-5 pon: 5m 5m 5m 0m on 5m -> pon blocked
        let t = mk_table(1, p("5m"), &[p("5m"), p("5m"), p("5m"), p("0m")], 3, 1);
        let acts = t.get_interrupt_actions(1);
        assert!(!acts.iter().any(|a| a.contains("type=\"pon\"")), "{acts:?}");

        // 3-meld 4-tile non-dead-end: 2m 3m 4m 5m on 1m -> chi allowed
        let t = mk_table(1, p("1m"), &[p("2m"), p("3m"), p("4m"), p("5m")], 3, 0);
        let acts = t.get_interrupt_actions(1);
        assert!(acts.iter().any(|a| a.contains("type=\"chi\"")), "{acts:?}");

        // 2-meld 7-tile: 4m 4m 5m 6m 7m 7m 7m on 4m -> chi [5m 6m] blocked, pon allowed
        let t = mk_table(
            1,
            p("4m"),
            &[p("4m"), p("4m"), p("5m"), p("6m"), p("7m"), p("7m"), p("7m")],
            2,
            0,
        );
        let acts = t.get_interrupt_actions(1);
        assert!(!acts.iter().any(|a| a.contains("type=\"chi\"")), "{acts:?}");
        assert!(acts.iter().any(|a| a.contains("type=\"pon\"")), "{acts:?}");

        // 2-meld 7-tile red-5: 0m 5m 6m 7m 8m 8m 8m on 5m -> chi blocked, pon allowed
        let t = mk_table(
            1,
            p("5m"),
            &[p("0m"), p("5m"), p("6m"), p("7m"), p("8m"), p("8m"), p("8m")],
            2,
            1,
        );
        let acts = t.get_interrupt_actions(1);
        assert!(!acts.iter().any(|a| a.contains("type=\"chi\"")), "{acts:?}");
        assert!(acts.iter().any(|a| a.contains("type=\"pon\"")), "{acts:?}");

        // Raw RED_M directly in hands: verify has_discard_after_* normalizes 0m <-> 5m.
        let mut t_raw = mk_table(1, p("2m"), &[p("3m"), p("4m"), p("5m"), p("5m")], 3, 1);
        t_raw.hands[1][3] = RED_M;
        assert!(!t_raw.has_discard_after_chi(1, p("2m"), [p("3m"), p("4m")]));
        let mut t_raw_pon = mk_table(1, p("5m"), &[p("5m"), p("5m"), p("5m"), p("5m")], 3, 1);
        t_raw_pon.hands[1][3] = RED_M;
        assert!(!t_raw_pon.has_discard_after_pon(1, p("5m")));

        // Also check native cached vs uncached match on every case above
        let mut a1 = Vec::new();
        let mut a2 = Vec::new();
        t.get_interrupt_actions_native(1, &mut a1);
        assert_eq!(a1.iter().map(|a| a.to_xml()).collect::<Vec<_>>(), acts);
        // After marking ron_chance false (not tenpai), cached also agrees
        let mut tc = t.clone();
        tc.ron_chance = [false; 4];
        tc.get_interrupt_actions_native_cached(1, &mut a2);
        assert_eq!(a1, a2);
    }
}
