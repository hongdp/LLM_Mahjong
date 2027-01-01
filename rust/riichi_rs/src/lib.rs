//! riichi_rs — Rust port of the LLM_Mahjong single-deal engine (PyMahjongTable),
//! the v1r observation encoder and a vectorized self-play environment.
//! Parity with the Python engine is the contract; see tests/test_rust_parity.py.
use pyo3::prelude::*;

pub mod pyrandom;
pub mod tiles;
pub mod shanten;
pub mod score;
pub mod encoder;
pub mod vecenv;
pub mod table;
pub mod hanchan;
pub mod pytable;
pub mod oracle;

fn parse_tiles(tiles: Vec<String>) -> PyResult<Vec<tiles::Tile>> {
    tiles.iter().map(|s| tiles::parse(s).ok_or_else(|| pyo3::exceptions::PyValueError::new_err(format!("bad tile {s}")))).collect()
}

/// PyMahjongTable._shanten(tiles, num_melds)
#[pyfunction]
#[pyo3(name = "shanten")]
fn py_shanten(tiles: Vec<String>, num_melds: usize) -> PyResult<i32> {
    Ok(shanten::shanten_hand(&parse_tiles(tiles)?, num_melds))
}

/// PyMahjongTable._waits_of(tiles, n_melds) as a sorted list of tile strings
#[pyfunction]
#[pyo3(name = "waits")]
fn py_waits(tiles: Vec<String>, n_melds: usize) -> PyResult<Vec<String>> {
    Ok(shanten::waits_of(&parse_tiles(tiles)?, n_melds).into_iter().map(tiles::to_string).collect())
}

#[pyfunction]
#[pyo3(name = "tile_only_as_triplet")]
fn py_tile_only_as_triplet(tiles: Vec<String>, tile: String, n_sets: i32) -> PyResult<bool> {
    let t = tiles::parse(&tile).ok_or_else(|| pyo3::exceptions::PyValueError::new_err("bad tile"))?;
    Ok(shanten::tile_only_as_triplet(&parse_tiles(tiles)?, t, n_sets))
}

/// Differential-test entry: HandCalculator.estimate_hand_value as the engine calls it.
/// melds: [(type, [tiles], opened)] with type in chi/pon/kan/ankan/shouminkan.
#[pyfunction]
#[pyo3(name = "estimate_hand")]
#[allow(clippy::too_many_arguments)]
fn py_estimate_hand(py: Python<'_>, tiles: Vec<String>, win_tile: String, melds: Vec<(String, Vec<String>, bool)>,
                    dora: Vec<String>, ura: Vec<String>, aka: u32, cfg: std::collections::HashMap<String, i64>)
                    -> PyResult<Option<PyObject>> {
    use pyo3::types::PyDict;
    let all = parse_tiles(tiles)?;
    let mut counts = [0u8; 34];
    for &t in &all { counts[tiles::norm(t) as usize] += 1; }
    let win = tiles::norm(tiles::parse(&win_tile).ok_or_else(|| pyo3::exceptions::PyValueError::new_err("bad win tile"))?);
    let mut ms = Vec::new();
    for (ty, ts, opened) in melds {
        let mtype = match ty.as_str() {
            "chi" => score::MeldType::Chi, "pon" => score::MeldType::Pon,
            "kan" | "ankan" => score::MeldType::Kan, "shouminkan" => score::MeldType::Shouminkan,
            _ => return Err(pyo3::exceptions::PyValueError::new_err("bad meld type")),
        };
        let t34: Vec<u8> = parse_tiles(ts)?.into_iter().map(tiles::norm).collect();
        ms.push(score::ScoreMeld { mtype, tiles: t34, opened });
    }
    let d: Vec<u8> = parse_tiles(dora)?.into_iter().map(tiles::norm).collect();
    let u: Vec<u8> = parse_tiles(ura)?.into_iter().map(tiles::norm).collect();
    let g = |k: &str| cfg.get(k).copied().unwrap_or(0) != 0;
    let c = score::Config {
        is_tsumo: g("is_tsumo"), is_riichi: g("is_riichi"), is_daburu_riichi: g("is_daburu_riichi"),
        is_ippatsu: g("is_ippatsu"), is_rinshan: g("is_rinshan"), is_chankan: g("is_chankan"),
        is_haitei: g("is_haitei"), is_houtei: g("is_houtei"), is_tenhou: g("is_tenhou"), is_chiihou: g("is_chiihou"),
        player_wind: cfg.get("player_wind").copied().unwrap_or(27) as u8,
        round_wind: cfg.get("round_wind").copied().unwrap_or(27) as u8,
    };
    let inp = score::HandInput { tiles_34: counts, win_tile: win, melds: &ms, dora_indicators: &d, ura_indicators: &u, aka_count: aka, cfg: c };
    match score::estimate(&inp) {
        None => Ok(None),
        Some(r) => {
            let dct = PyDict::new_bound(py);
            dct.set_item("han", r.han)?;
            dct.set_item("fu", r.fu)?;
            dct.set_item("main", r.main)?;
            dct.set_item("additional", r.additional)?;
            dct.set_item("yaku", r.yaku.iter().map(|y| y.name()).collect::<Vec<String>>())?;
            Ok(Some(dct.into()))
        }
    }
}

/// encoder.legal_mask: (mask as list[bool], {slot: action}) for parity tests
#[pyfunction]
#[pyo3(name = "legal_mask")]
fn py_legal_mask(actions: Vec<String>) -> (Vec<bool>, std::collections::HashMap<usize, String>) {
    let (mask, lookup) = encoder::legal_mask(&actions);
    let lk = lookup.into_iter().map(|(s, i)| (s, actions[i].clone())).collect();
    (mask.to_vec(), lk)
}

/// Fast additive native [B, 374] bool -> mortal46/mortal83 first-step mask [B, dim] bool.
/// Mirrors `src/agents/dnn/m46_native.py:first_mask` (when dim=83, columns 46..83 are False).
#[pyfunction]
#[pyo3(name = "m46_first_mask")]
#[pyo3(signature = (mask, called, dim=46))]
fn py_m46_first_mask<'py>(
    py: Python<'py>,
    mask: numpy::PyReadonlyArray2<'py, bool>,
    called: numpy::PyReadonlyArray1<'py, i64>,
    dim: usize,
) -> PyResult<Bound<'py, numpy::PyArray2<bool>>> {
    use numpy::{PyArray2, PyArrayMethods};
    if dim != 46 && dim != 83 {
        return Err(pyo3::exceptions::PyValueError::new_err("dim must be 46 or 83"));
    }
    let m = mask.as_array();
    let c = called.as_array();
    let n = m.nrows();
    if m.ncols() != encoder::ACTION_DIM {
        return Err(pyo3::exceptions::PyValueError::new_err("mask must have 374 columns"));
    }
    if c.len() != n {
        return Err(pyo3::exceptions::PyValueError::new_err("called length != mask rows"));
    }
    let out = PyArray2::<bool>::zeros_bound(py, [n, dim], false);
    let out_slice = unsafe { out.as_slice_mut()? };
    const T: usize = 34;
    const FIVES: [usize; 3] = [4, 13, 22];
    const DISCARD: usize = 0;
    const RIICHI: usize = 1;
    const CHI: usize = 2;
    const PON: usize = 3;
    const KAN: usize = 4;
    const RON: usize = 5;
    const TSUMO: usize = 6;
    const SKIP: usize = 7;
    const DISCARD0: usize = 8;
    const RIICHI0: usize = 9;
    const KYUUSHU: usize = 10;
    for i in 0..n {
        let row_out = &mut out_slice[i * dim..(i + 1) * dim];
        for j in 0..T {
            row_out[j] = m[[i, DISCARD * T + j]];
        }
        for k in 0..3 {
            row_out[34 + k] = m[[i, DISCARD0 * T + FIVES[k]]];
        }
        let mut any_r = false;
        let mut any_p = false;
        let mut any_k = false;
        let mut any_a = false;
        let mut any_ry = false;
        let mut any_s = false;
        for j in 0..T {
            any_r |= m[[i, RIICHI * T + j]] || m[[i, RIICHI0 * T + j]];
            any_p |= m[[i, PON * T + j]];
            any_k |= m[[i, KAN * T + j]];
            any_a |= m[[i, RON * T + j]] || m[[i, TSUMO * T + j]];
            any_ry |= m[[i, KYUUSHU * T + j]];
            any_s |= m[[i, SKIP * T + j]];
        }
        row_out[37] = any_r;
        let cv = c[i];
        if (0..27).contains(&cv) {
            let cs = cv / 9;
            for (slot, d) in [(38usize, 1i64), (39, -1), (40, -2)] {
                let k = cv + d;
                if (0..27).contains(&k) && (k / 9 == cs) {
                    row_out[slot] = m[[i, CHI * T + k as usize]];
                }
            }
        }
        row_out[41] = any_p;
        row_out[42] = any_k;
        row_out[43] = any_a;
        row_out[44] = any_ry;
        row_out[45] = any_s;
    }
    Ok(out)
}

#[pymodule]
fn riichi_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<pyrandom::PyRandom>()?;
    m.add_class::<pytable::PyTable>()?;
    m.add_class::<vecenv::VecEnv>()?;
    m.add_function(wrap_pyfunction!(py_shanten, m)?)?;
    m.add_function(wrap_pyfunction!(py_waits, m)?)?;
    m.add_function(wrap_pyfunction!(py_tile_only_as_triplet, m)?)?;
    m.add_function(wrap_pyfunction!(py_estimate_hand, m)?)?;
    m.add_function(wrap_pyfunction!(py_legal_mask, m)?)?;
    m.add_function(wrap_pyfunction!(py_m46_first_mask, m)?)?;
    m.add("__version__", "0.1.1")?;
    m.add("PLANE_Q", encoder::PLANE_Q)?;
    m.add("N_SCALARS_V3S", encoder::N_SCALARS_V3S)?;
    Ok(())
}
