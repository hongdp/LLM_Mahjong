//! v1r observation encoder (21 x 34 planes + 20 scalars) and the native
//! 374-slot action index — bit-identical to src/agents/dnn/encoder.py.
use crate::table::Table;
use crate::tiles::*;

pub const N_PLANES: usize = 21;
pub const N_SCALARS: usize = 20;
pub const ACTION_DIM: usize = 374;
/// Plane quantisation step: every plane value the encoders emit lies on the k/20 grid
/// (binary planes and the v3r river-order plane (j+1)/20 clipped at 1), so planes travel
/// as u8 = round(v*20) and are widened on the training device with `u8.float() / 20`
/// (f32 division reproduces the f64-then-f32 encoder values bit-exactly; see
/// tests/test_rust_encoder_parity.py::test_plane_quantisation_exact).
pub const PLANE_Q: f32 = 20.0;

pub fn quantize_planes(f: &[f32], out: &mut [u8]) {
    debug_assert!(f.len() == out.len());
    for (o, &v) in out.iter_mut().zip(f.iter()) {
        *o = (v * PLANE_Q).round() as u8;
    }
}

fn type_id(kind: &str) -> Option<usize> {
    Some(match kind {
        "discard" => 0, "riichi" => 1, "chi" => 2, "pon" => 3, "kan" => 4, "ron" => 5, "tsumo" => 6,
        "skip" => 7, "discard0" => 8, "riichi0" => 9, "kyuushu" => 10, _ => return None,
    })
}

/// encoder.action_to_index
pub fn action_to_index(xml: &str) -> Option<usize> {
    let a = crate::table::parse_action(xml)?;
    let mut kind = a.kind.clone();
    if (kind == "discard" || kind == "riichi") && a.tile.as_deref().map(|t| t.starts_with('0')).unwrap_or(false) {
        kind.push('0');
    }
    let tid = type_id(&kind)?;
    let key = if kind == "chi" && a.with.is_some() {
        let first = a.with.as_deref().unwrap().split_whitespace().next()?;
        norm(parse(first)?) as usize
    } else if let Some(t) = a.tile.as_deref() {
        norm(parse(t)?) as usize
    } else {
        0
    };
    Some(tid * 34 + key)
}

/// encoder.legal_mask: mask over ACTION_DIM + slot -> action lookup (first action wins a slot).
pub fn legal_mask(actions: &[String]) -> ([bool; ACTION_DIM], Vec<(usize, usize)>) {
    let mut mask = [false; ACTION_DIM];
    let mut lookup = Vec::with_capacity(actions.len());     // (slot, action index)
    for (i, a) in actions.iter().enumerate() {
        if let Some(idx) = action_to_index(a) {
            if mask[idx] {
                continue;
            }
            mask[idx] = true;
            lookup.push((idx, i));
        }
    }
    (mask, lookup)
}

/// Fill `planes` (N_PLANES*34 row-major) and `scalars` (N_SCALARS) for `pid`.
pub fn encode_v1r(t: &Table, pid: usize, planes: &mut [f32], scalars: &mut [f32]) {
    debug_assert!(planes.len() == N_PLANES * 34 && scalars.len() == N_SCALARS);
    for v in planes.iter_mut() {
        *v = 0.0;
    }
    for v in scalars.iter_mut() {
        *v = 0.0;
    }
    let row = |p: usize| p * 34;
    // 0-3: hand count >= k+1
    let mut counts = [0u8; 34];
    for &h in &t.hands[pid] {
        counts[norm(h) as usize] += 1;
    }
    for k in 0..4 {
        for i in 0..34 {
            if counts[i] as usize >= k + 1 {
                planes[row(k) + i] = 1.0;
            }
        }
    }
    // 4-7: melds presence (own, then opponents by offset)
    for off in 0..4 {
        let p = (pid + off) % 4;
        for m in &t.melds[p] {
            for &x in &m.tiles {
                planes[row(4 + off) + norm(x) as usize] = 1.0;
            }
        }
    }
    // 8-11: rivers presence
    for off in 0..4 {
        let p = (pid + off) % 4;
        for &(x, _) in &t.discards[p] {
            planes[row(8 + off) + norm(x) as usize] = 1.0;
        }
    }
    // 12: dora tiles
    for &ind in &t.dora_indicators {
        planes[row(12) + dora_from_indicator(ind) as usize] = 1.0;
    }
    // 13: last discard
    if let Some(ld) = t.last_discard {
        planes[row(13) + norm(ld) as usize] = 1.0;
    }
    // 14: own furiten river
    for &x in &t.furiten_river[pid] {
        planes[row(14) + norm(x) as usize] = 1.0;
    }
    // 15-20: red planes
    let r = |k: usize| row(15 + k);
    planes[r(5) + 27 + t.round_wind_idx] = 1.0;
    planes[r(5) + 27 + (pid + 4 - t.dealer) % 4] = 1.0;
    for i in 31..34 {
        planes[r(5) + i] = 1.0;
    }
    for off in 0..4 {
        let p = (pid + off) % 4;
        if off == 0 {
            for s in 0..3 {
                if t.red[p][s] > 0 {
                    planes[r(0) + s * 9 + 4] = 1.0;
                }
            }
        }
        for &(x, _) in &t.discards[p] {
            if is_red(x) {
                planes[r(1 + off) + norm(x) as usize] = 1.0;
            }
        }
        for m in &t.melds[p] {
            if m.red > 0 {
                planes[r(1 + off) + norm(m.tiles[0]) as usize] = 1.0;
            }
        }
    }
    // scalars
    for off in 0..4 {
        let p = (pid + off) % 4;
        scalars[off] = ((t.points[p] - 25000) as f64 / 25000.0) as f32;
        scalars[4 + off] = if t.riichi[p] { 1.0 } else { 0.0 };
    }
    scalars[8] = (t.wall.len() as f64 / 70.0) as f32;
    scalars[9] = (t.kyotaku as f64 / 4.0) as f32;
    scalars[10] = (t.hands[pid].len() as f64 / 14.0) as f32;
    scalars[11] = (t.melds[pid].len() as f64 / 4.0) as f32;
    if t.round_wind_idx >= 2 {
        scalars[12] = 1.0;
        scalars[13] = 1.0;
    } else {
        scalars[12 + t.round_wind_idx] = 1.0;
    }
    scalars[14 + (pid + 4 - t.dealer) % 4] = 1.0;
    scalars[18] = if t.turn == pid { 1.0 } else { 0.0 };
    scalars[19] = if t.last_discarder == Some((pid + 3) % 4) { 1.0 } else { 0.0 };
}

/// selfplay.potential: -2 * best reachable shanten (memoised in the Python engine; cheap here).
pub fn potential(t: &Table, pid: usize) -> f64 {
    let tiles = &t.hands[pid];
    let nm = t.melds[pid].len();
    let sh = if tiles.len() % 3 == 2 {
        let mut best: Option<i32> = None;
        let mut seen = [false; 34];
        for &x in tiles {
            if seen[x as usize] {
                continue;
            }
            seen[x as usize] = true;
            let mut h = tiles.clone();
            let pos = h.iter().position(|&y| y == x).unwrap();
            h.remove(pos);
            let s = t.shanten_of(&h, nm);
            if best.map_or(true, |b| s < b) {
                best = Some(s);
                if s <= 0 {
                    break;
                }
            }
        }
        best.unwrap_or(8)
    } else {
        t.shanten_of(tiles, nm)
    };
    -2.0 * sh as f64
}

// ======================================================================
// v3r: the complete public record (50 planes) + 6 red planes = 56, 29 scalars
// (encoder._encode_v3 + _red_planes), bit-identical to the Python encoder.
// ======================================================================
pub const N_PLANES_V3R: usize = 56;
pub const N_SCALARS_V3: usize = 29;
/// v3s (exp89): v3r planes + 2 style scalars (tau_d / 8, tau_a) read from Table::seat_style[pid]
pub const N_SCALARS_V3S: usize = N_SCALARS_V3 + 2;
/// exp112: v3r + within-wind round number / honba / all-last flag (Python `v3rh`).
pub const N_SCALARS_V3H: usize = N_SCALARS_V3 + 3;
/// exp116: v3r + 1 genbutsu plane (tiles safe against every riichi opponent; only filled while >= 1 opponent is in
/// riichi and the seat itself is not) + 3 own-shanten one-hot scalars (tenpai / 1-shanten / 2+-shanten, same gate).
/// Python `v3rg`; the genbutsu rule is VecEnv.safe_info's (fold_option.genbutsu_34 on the Python side).
pub const N_PLANES_V3RG: usize = N_PLANES_V3R + 1;
pub const N_SCALARS_V3G: usize = N_SCALARS_V3 + 3;
/// Format-agnostic match-context variant `v3rm`: `v3r` + 7 scalars
/// [rounds_remaining/8, is_all_last, min(honba/8, 1), is_tonpu,
///  my_rank/3, gap_above/25k, gap_below/25k].
pub const N_SCALARS_V3M: usize = N_SCALARS_V3 + 7;

#[inline]
fn write_v3rm_extras(t: &Table, pid: usize, out: &mut [f32]) {
    let mw = t.max_winds as i64;
    let cur = t.round_wind_idx as i64 * 4 + (t.round_number as i64 - 1);
    let rem = ((mw * 4 - 1) - cur).max(0) as f64 / 8.0;
    let is_al = t.round_wind_idx >= t.max_winds
        || (t.max_winds > 0 && t.round_wind_idx == t.max_winds - 1 && t.round_number >= 4);
    let mut order = [0usize, 1, 2, 3];
    order.sort_by_key(|&s| (-t.points[s], s));
    let my_pos = order.iter().position(|&s| s == pid).unwrap_or(0);
    let gap_above = if my_pos == 0 {
        0.0
    } else {
        ((t.points[order[my_pos - 1]] - t.points[pid]) as f64 / 25000.0).clamp(0.0, 2.0)
    };
    let gap_below = if my_pos == 3 {
        0.0
    } else {
        ((t.points[pid] - t.points[order[my_pos + 1]]) as f64 / 25000.0).clamp(0.0, 2.0)
    };
    out[0] = rem as f32;
    out[1] = if is_al { 1.0 } else { 0.0 };
    out[2] = ((t.honba as f64 / 8.0).clamp(0.0, 1.0)) as f32;
    out[3] = if t.max_winds == 1 { 1.0 } else { 0.0 };
    out[4] = (my_pos as f64 / 3.0) as f32;
    out[5] = gap_above as f32;
    out[6] = gap_below as f32;
}

pub fn planes_of(variant: &str) -> usize {
    match variant {
        "v3r" | "v3s" | "v3rh" | "v3rm" => N_PLANES_V3R,
        "v3rg" => N_PLANES_V3RG,
        _ => N_PLANES,
    }
}

pub fn scalars_of(variant: &str) -> usize {
    match variant {
        "v3r" => N_SCALARS_V3,
        "v3s" => N_SCALARS_V3S,
        "v3rh" => N_SCALARS_V3H,
        "v3rm" => N_SCALARS_V3M,
        "v3rg" => N_SCALARS_V3G,
        _ => N_SCALARS,
    }
}

fn red_planes(t: &Table, pid: usize, planes: &mut [f32], base_plane: usize) {
    let r = |k: usize| (base_plane + k) * 34;
    planes[r(5) + 27 + t.round_wind_idx] = 1.0;
    planes[r(5) + 27 + (pid + 4 - t.dealer) % 4] = 1.0;
    for i in 31..34 {
        planes[r(5) + i] = 1.0;
    }
    for off in 0..4 {
        let p = (pid + off) % 4;
        if off == 0 {
            for s in 0..3 {
                if t.red[p][s] > 0 {
                    planes[r(0) + s * 9 + 4] = 1.0;
                }
            }
        }
        for &(x, _) in &t.discards[p] {
            if is_red(x) {
                planes[r(1 + off) + norm(x) as usize] = 1.0;
            }
        }
        for m in &t.melds[p] {
            if m.red > 0 {
                planes[r(1 + off) + norm(m.tiles[0]) as usize] = 1.0;
            }
        }
    }
}

pub fn encode_v3r(t: &Table, pid: usize, planes: &mut [f32], scalars: &mut [f32]) {
    debug_assert!(planes.len() == N_PLANES_V3R * 34 && scalars.len() == N_SCALARS_V3);
    for v in planes.iter_mut() {
        *v = 0.0;
    }
    for v in scalars.iter_mut() {
        *v = 0.0;
    }
    let row = |p: usize| p * 34;
    let mut counts = [0f32; 34];
    for &h in &t.hands[pid] {
        counts[norm(h) as usize] += 1.0;
    }
    for k in 0..4 {
        for i in 0..34 {
            if counts[i] >= (k + 1) as f32 {
                planes[row(k) + i] = 1.0;
            }
        }
    }
    let mut seen = counts;
    for off in 0..4 {
        let p = (pid + off) % 4;
        for m in &t.melds[p] {
            for &x in &m.tiles {
                planes[row(4 + off) + norm(x) as usize] = 1.0;
                seen[norm(x) as usize] += 1.0;
            }
        }
        for &(x, _) in &t.discards[p] {
            planes[row(8 + off) + norm(x) as usize] = 1.0;
        }
        for &x in &t.furiten_river[p] {
            seen[norm(x) as usize] += 1.0;
        }
    }
    for &ind in &t.dora_indicators {
        planes[row(12) + dora_from_indicator(ind) as usize] = 1.0;
        seen[norm(ind) as usize] += 1.0;
    }
    if let Some(ld) = t.last_discard {
        planes[row(13) + norm(ld) as usize] = 1.0;
    }
    for &x in &t.furiten_river[pid] {
        planes[row(14) + norm(x) as usize] = 1.0;
    }
    // 15..30: per-seat river facts
    for off in 0..4 {
        let p = (pid + off) % 4;
        let base = 15 + 4 * off;
        for (j, e) in t.river_events[p].iter().enumerate() {
            let x = norm(e.tile) as usize;
            planes[row(base) + x] = (((j + 1) as f64 / 20.0).min(1.0)) as f32;
            if e.tsumogiri {
                planes[row(base + 1) + x] = 1.0;
            }
            if e.riichi {
                planes[row(base + 2) + x] = 1.0;
            }
            if e.called {
                planes[row(base + 3) + x] = 1.0;
            }
        }
    }
    // 31..42 meld types; 43..45 opponents' melds fed by me
    for off in 0..4 {
        let p = (pid + off) % 4;
        for m in &t.melds[p] {
            let kind = match m.kind {
                crate::table::MeldKind::Chi => 0,
                crate::table::MeldKind::Pon => 1,
                _ => 2,
            };
            for &x in &m.tiles {
                planes[row(31 + 3 * off + kind) + norm(x) as usize] = 1.0;
            }
            if off > 0 && m.from == Some(pid) {
                for &x in &m.tiles {
                    planes[row(43 + off - 1) + norm(x) as usize] = 1.0;
                }
            }
        }
    }
    for k in 0..4 {
        for i in 0..34 {
            if seen[i] >= (k + 1) as f32 {
                planes[row(46 + k) + i] = 1.0;
            }
        }
    }
    red_planes(t, pid, planes, 50);
    // scalars
    for off in 0..4 {
        let p = (pid + off) % 4;
        scalars[off] = ((t.points[p] - 25000) as f64 / 25000.0) as f32;
        scalars[4 + off] = if t.riichi[p] { 1.0 } else { 0.0 };
    }
    scalars[8] = (t.wall.len() as f64 / 70.0) as f32;
    scalars[9] = (t.kyotaku as f64 / 4.0) as f32;
    scalars[10] = (t.hands[pid].len() as f64 / 14.0) as f32;
    scalars[11] = (t.melds[pid].len() as f64 / 4.0) as f32;
    if t.round_wind_idx >= 2 {
        scalars[12] = 1.0;
        scalars[13] = 1.0;
    } else {
        scalars[12 + t.round_wind_idx] = 1.0;
    }
    scalars[14 + (pid + 4 - t.dealer) % 4] = 1.0;
    scalars[18] = if t.turn == pid { 1.0 } else { 0.0 };
    scalars[19] = if t.last_discarder == Some((pid + 3) % 4) { 1.0 } else { 0.0 };
    let mut total = 0usize;
    for off in 0..4 {
        let p = (pid + off) % 4;
        scalars[20 + off] = match t.riichi_turn[p] {
            None => 0.0,
            Some(rt) => (((rt + 1) as f64 / 20.0).min(1.0)) as f32,
        };
        scalars[24 + off] = ((t.discard_count[p] as f64 / 20.0).min(1.0)) as f32;
        total += t.discard_count[p];
    }
    scalars[28] = ((total as f64 / 70.0).min(1.0)) as f32;
}

/// Tiles safe against EVERY opponent in riichi (None when none is): the riichi player's river plus tiles the other
/// seats discarded after the riichi declaration. Identical to VecEnv.safe_info.
pub fn genbutsu_vs_riichi(t: &Table, seat: usize) -> Option<[bool; 34]> {
    let mut safe = [true; 34];
    let mut n = 0;
    for o in 0..4 {
        if o == seat || !t.riichi[o] {
            continue;
        }
        n += 1;
        let ridx = t.river_events[o].iter().find(|e| e.riichi).map(|e| e.idx);
        let mut s = [false; 34];
        for e in &t.river_events[o] {
            s[norm(e.tile) as usize] = true;
        }
        if let Some(ri) = ridx {
            for p in 0..4 {
                if p == o {
                    continue;
                }
                for e in t.river_events[p].iter().filter(|e| e.idx > ri) {
                    s[norm(e.tile) as usize] = true;
                }
            }
        }
        for i in 0..34 {
            safe[i] &= s[i];
        }
    }
    if n == 0 { None } else { Some(safe) }
}

/// Dispatch on the encoder variant name ("v1r" | "v3r").
pub fn encode(t: &Table, pid: usize, variant: &str, planes: &mut [f32], scalars: &mut [f32]) {
    match variant {
        "v3r" => encode_v3r(t, pid, planes, scalars),
        "v3rh" => {
            debug_assert!(scalars.len() == N_SCALARS_V3H);
            encode_v3r(t, pid, planes, &mut scalars[..N_SCALARS_V3]);
            scalars[N_SCALARS_V3] = (t.round_number as f64 / 4.0) as f32;
            scalars[N_SCALARS_V3 + 1] = ((t.honba as f64 / 8.0).min(1.0)) as f32;
            scalars[N_SCALARS_V3 + 2] = if t.round_wind_idx >= 1 && t.round_number >= 4 { 1.0 } else { 0.0 };
        }
        "v3rm" => {
            debug_assert!(scalars.len() == N_SCALARS_V3M);
            encode_v3r(t, pid, planes, &mut scalars[..N_SCALARS_V3]);
            write_v3rm_extras(t, pid, &mut scalars[N_SCALARS_V3..N_SCALARS_V3M]);
        }
        "v3rg" => {
            debug_assert!(planes.len() == N_PLANES_V3RG * 34 && scalars.len() == N_SCALARS_V3G);
            encode_v3r(t, pid, &mut planes[..N_PLANES_V3R * 34], &mut scalars[..N_SCALARS_V3]);
            for v in planes[N_PLANES_V3R * 34..].iter_mut() { *v = 0.0; }
            for v in scalars[N_SCALARS_V3..].iter_mut() { *v = 0.0; }
            if !t.riichi[pid] {
                if let Some(g) = genbutsu_vs_riichi(t, pid) {
                    for i in 0..34 {
                        if g[i] { planes[N_PLANES_V3R * 34 + i] = 1.0; }
                    }
                    let sh = t.shanten_of(&t.hands[pid], t.melds[pid].len());
                    let b = if sh <= 0 { 0 } else if sh == 1 { 1 } else { 2 };
                    scalars[N_SCALARS_V3 + b] = 1.0;
                }
            }
        }
        "v3s" => {
            debug_assert!(scalars.len() == N_SCALARS_V3S);
            encode_v3r(t, pid, planes, &mut scalars[..N_SCALARS_V3]);
            scalars[N_SCALARS_V3] = (t.seat_style[pid][0] / 8.0) as f32;
            scalars[N_SCALARS_V3 + 1] = t.seat_style[pid][1] as f32;
        }
        _ => encode_v1r(t, pid, planes, scalars),
    }
}

// ======================================================================
// Direct-to-u8 encoders (bit-exact with quantize_planes(encode(...))):
// every binary plane emits 20u8 (1.0 * PLANE_Q) and river order emits
// (j + 1).min(20) as u8. Zero f32 plane buffer, 4x less write traffic.
// ======================================================================

const Q_ONE: u8 = 20;

#[inline]
pub fn encode_v1r_u8(t: &Table, pid: usize, planes: &mut [u8], scalars: &mut [f32]) {
    debug_assert!(planes.len() == N_PLANES * 34 && scalars.len() == N_SCALARS);
    planes.fill(0);
    scalars.fill(0.0);
    let mut counts = [0u8; 34];
    for &h in &t.hands[pid] {
        counts[norm(h) as usize] += 1;
    }
    for k in 0..4usize {
        let thr = (k + 1) as u8;
        let row = &mut planes[k * 34..(k + 1) * 34];
        for i in 0..34 {
            if counts[i] >= thr {
                row[i] = Q_ONE;
            }
        }
    }
    for off in 0..4usize {
        let p = (pid + off) % 4;
        let mrow = (4 + off) * 34;
        for m in &t.melds[p] {
            for &x in &m.tiles {
                planes[mrow + norm(x) as usize] = Q_ONE;
            }
        }
        let drow = (8 + off) * 34;
        for &(x, _) in &t.discards[p] {
            planes[drow + norm(x) as usize] = Q_ONE;
        }
    }
    for &ind in &t.dora_indicators {
        planes[12 * 34 + dora_from_indicator(ind) as usize] = Q_ONE;
    }
    if let Some(ld) = t.last_discard {
        planes[13 * 34 + norm(ld) as usize] = Q_ONE;
    }
    for &x in &t.furiten_river[pid] {
        planes[14 * 34 + norm(x) as usize] = Q_ONE;
    }
    red_planes_u8(t, pid, planes, 15);
    write_v1_scalars(t, pid, scalars);
}

#[inline]
fn red_planes_u8(t: &Table, pid: usize, planes: &mut [u8], base_plane: usize) {
    let r5 = (base_plane + 5) * 34;
    planes[r5 + 27 + t.round_wind_idx] = Q_ONE;
    planes[r5 + 27 + (pid + 4 - t.dealer) % 4] = Q_ONE;
    planes[r5 + 31] = Q_ONE;
    planes[r5 + 32] = Q_ONE;
    planes[r5 + 33] = Q_ONE;
    for off in 0..4usize {
        let p = (pid + off) % 4;
        if off == 0 {
            let r0 = base_plane * 34;
            for s in 0..3 {
                if t.red[p][s] > 0 {
                    planes[r0 + s * 9 + 4] = Q_ONE;
                }
            }
        }
        let row = (base_plane + 1 + off) * 34;
        for &(x, _) in &t.discards[p] {
            if is_red(x) {
                planes[row + norm(x) as usize] = Q_ONE;
            }
        }
        for m in &t.melds[p] {
            if m.red > 0 {
                planes[row + norm(m.tiles[0]) as usize] = Q_ONE;
            }
        }
    }
}

#[inline]
fn write_v1_scalars(t: &Table, pid: usize, scalars: &mut [f32]) {
    for off in 0..4usize {
        let p = (pid + off) % 4;
        scalars[off] = ((t.points[p] - 25000) as f64 / 25000.0) as f32;
        scalars[4 + off] = if t.riichi[p] { 1.0 } else { 0.0 };
    }
    scalars[8] = (t.wall.len() as f64 / 70.0) as f32;
    scalars[9] = (t.kyotaku as f64 / 4.0) as f32;
    scalars[10] = (t.hands[pid].len() as f64 / 14.0) as f32;
    scalars[11] = (t.melds[pid].len() as f64 / 4.0) as f32;
    if t.round_wind_idx >= 2 {
        scalars[12] = 1.0;
        scalars[13] = 1.0;
    } else {
        scalars[12 + t.round_wind_idx] = 1.0;
    }
    scalars[14 + (pid + 4 - t.dealer) % 4] = 1.0;
    scalars[18] = if t.turn == pid { 1.0 } else { 0.0 };
    scalars[19] = if t.last_discarder == Some((pid + 3) % 4) { 1.0 } else { 0.0 };
}

#[inline]
pub fn encode_v3r_u8(t: &Table, pid: usize, planes: &mut [u8], scalars: &mut [f32]) {
    debug_assert!(planes.len() == N_PLANES_V3R * 34 && scalars.len() == N_SCALARS_V3);
    planes.fill(0);
    scalars.fill(0.0);
    let mut counts = [0u8; 34];
    for &h in &t.hands[pid] {
        counts[norm(h) as usize] += 1;
    }
    // Single pass over 34 tile types writing hand count planes 0..4
    for i in 0..34 {
        let c = counts[i];
        if c >= 1 { planes[i] = Q_ONE; }
        if c >= 2 { planes[34 + i] = Q_ONE; }
        if c >= 3 { planes[68 + i] = Q_ONE; }
        if c >= 4 { planes[102 + i] = Q_ONE; }
    }
    let mut seen = counts;
    for off in 0..4usize {
        let p = (pid + off) % 4;
        let mrow = (4 + off) * 34;
        let mt_base = 31 + 3 * off;
        let fed_row = (43 + off.saturating_sub(1)) * 34;
        for m in &t.melds[p] {
            let kind = match m.kind {
                crate::table::MeldKind::Chi => 0,
                crate::table::MeldKind::Pon => 1,
                _ => 2,
            };
            let mt_row = (mt_base + kind) * 34;
            let fed_by_me = off > 0 && m.from == Some(pid);
            for &x in &m.tiles {
                let nx = norm(x) as usize;
                planes[mrow + nx] = Q_ONE;
                planes[mt_row + nx] = Q_ONE;
                if fed_by_me {
                    planes[fed_row + nx] = Q_ONE;
                }
                seen[nx] += 1;
            }
        }
        // Single pass over river_events[p] fills discards (8+off), furiten (14),
        // seen counts, and river facts (15+4*off..19+4*off).
        let drow = (8 + off) * 34;
        let rbase = (15 + 4 * off) * 34;
        for (j, e) in t.river_events[p].iter().enumerate() {
            let x = norm(e.tile) as usize;
            seen[x] += 1;
            planes[rbase + x] = (j + 1).min(20) as u8;
            if e.tsumogiri {
                planes[rbase + 34 + x] = Q_ONE;
            }
            if e.riichi {
                planes[rbase + 68 + x] = Q_ONE;
            }
            if e.called {
                planes[rbase + 102 + x] = Q_ONE;
            } else {
                planes[drow + x] = Q_ONE;
            }
            if off == 0 {
                planes[14 * 34 + x] = Q_ONE;
            }
        }
    }
    for &ind in &t.dora_indicators {
        planes[12 * 34 + dora_from_indicator(ind) as usize] = Q_ONE;
        seen[norm(ind) as usize] += 1;
    }
    if let Some(ld) = t.last_discard {
        planes[13 * 34 + norm(ld) as usize] = Q_ONE;
    }
    // Single pass over 34 tile types writing seen count planes 46..50
    for i in 0..34 {
        let s = seen[i];
        if s >= 1 { planes[46 * 34 + i] = Q_ONE; }
        if s >= 2 { planes[47 * 34 + i] = Q_ONE; }
        if s >= 3 { planes[48 * 34 + i] = Q_ONE; }
        if s >= 4 { planes[49 * 34 + i] = Q_ONE; }
    }
    red_planes_u8(t, pid, planes, 50);
    write_v1_scalars(t, pid, &mut scalars[..20]);
    let mut total = 0usize;
    for off in 0..4usize {
        let p = (pid + off) % 4;
        scalars[20 + off] = match t.riichi_turn[p] {
            None => 0.0,
            Some(rt) => (((rt + 1) as f64 / 20.0).min(1.0)) as f32,
        };
        scalars[24 + off] = ((t.discard_count[p] as f64 / 20.0).min(1.0)) as f32;
        total += t.discard_count[p];
    }
    scalars[28] = ((total as f64 / 70.0).min(1.0)) as f32;
}

/// Dispatch direct-to-u8 encoder by variant name ("v1r" | "v3r" | "v3rh" | "v3rg" | "v3s").
#[inline]
pub fn encode_u8(t: &Table, pid: usize, variant: &str, planes: &mut [u8], scalars: &mut [f32]) {
    match variant {
        "v3r" => encode_v3r_u8(t, pid, planes, scalars),
        "v3rh" => {
            debug_assert!(scalars.len() == N_SCALARS_V3H);
            encode_v3r_u8(t, pid, planes, &mut scalars[..N_SCALARS_V3]);
            scalars[N_SCALARS_V3] = (t.round_number as f64 / 4.0) as f32;
            scalars[N_SCALARS_V3 + 1] = ((t.honba as f64 / 8.0).min(1.0)) as f32;
            scalars[N_SCALARS_V3 + 2] = if t.round_wind_idx >= 1 && t.round_number >= 4 { 1.0 } else { 0.0 };
        }
        "v3rm" => {
            debug_assert!(scalars.len() == N_SCALARS_V3M);
            encode_v3r_u8(t, pid, planes, &mut scalars[..N_SCALARS_V3]);
            write_v3rm_extras(t, pid, &mut scalars[N_SCALARS_V3..N_SCALARS_V3M]);
        }
        "v3rg" => {
            debug_assert!(planes.len() == N_PLANES_V3RG * 34 && scalars.len() == N_SCALARS_V3G);
            encode_v3r_u8(t, pid, &mut planes[..N_PLANES_V3R * 34], &mut scalars[..N_SCALARS_V3]);
            planes[N_PLANES_V3R * 34..].fill(0);
            scalars[N_SCALARS_V3..].fill(0.0);
            if !t.riichi[pid] {
                if let Some(g) = genbutsu_vs_riichi(t, pid) {
                    for i in 0..34 {
                        if g[i] { planes[N_PLANES_V3R * 34 + i] = Q_ONE; }
                    }
                    let sh = t.shanten_of(&t.hands[pid], t.melds[pid].len());
                    let b = if sh <= 0 { 0 } else if sh == 1 { 1 } else { 2 };
                    scalars[N_SCALARS_V3 + b] = 1.0;
                }
            }
        }
        "v3s" => {
            debug_assert!(scalars.len() == N_SCALARS_V3S);
            encode_v3r_u8(t, pid, planes, &mut scalars[..N_SCALARS_V3]);
            scalars[N_SCALARS_V3] = (t.seat_style[pid][0] / 8.0) as f32;
            scalars[N_SCALARS_V3 + 1] = t.seat_style[pid][1] as f32;
        }
        _ => encode_v1r_u8(t, pid, planes, scalars),
    }
}
