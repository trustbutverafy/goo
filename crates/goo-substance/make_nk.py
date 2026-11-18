"""Writes crates/goo-substance/src/nk.rs from goo/substance/_nk_data.py, the Python library's optical constants, which
its generate_nk.py made from the refractiveindex.info database (CC0 1.0). Run from the repository's root:

    python3 crates/goo-substance/make_nk.py

Nothing is computed here: the numbers, their grid, and each entry's source are copied."""
import importlib.util, pathlib
root = pathlib.Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("nk", root / "goo/substance/_nk_data.py"); nk = importlib.util.module_from_spec(spec); spec.loader.exec_module(nk)
KEEP = ["water", "rutile_o", "rutile_e", "hematite_o", "hematite_e", "cellulose"]
out = [f"""//! WRITTEN BY `python3 crates/goo-substance/make_nk.py`. Do not edit: the numbers are copied.
//!
//! Refractive index n and extinction k on a grid of wavelengths, from the {nk.DATABASE},
//! commit {nk.COMMIT} (M. N. Polyanskiy, Sci. Data 11, 94 (2024)), {nk.LICENCE}: as goo's Python library
//! evaluated them on its grid. Each entry names the measurement it reports and the range of wavelengths where
//! that measurement holds; outside it a dispersion formula is evaluated or a table is held at its end value.
//! Where `k_measured` is false the source measured a transparent range only and k = 0 is assumed.
#![cfg_attr(rustfmt, rustfmt::skip)]
// measured numbers, some of which happen to lie near a famous constant
#![allow(clippy::approx_constant, clippy::excessive_precision)]

/// The grid: {len(nk.GRID_M)} wavelengths from {nk.GRID_M[0] * 1e9:.0f} to {nk.GRID_M[-1] * 1e9:.0f} nm, {(nk.GRID_M[1] - nk.GRID_M[0]) * 1e9:.0f} nm apart.
pub const FIRST: f64 = {nk.GRID_M[0]!r};
pub const STEP: f64 = {(10e-9)!r};
pub const POINTS: usize = {len(nk.GRID_M)};

/// One measured material (one ray of a crystal that has two).
pub struct Constants {{
    pub file: &'static str,
    pub reference: &'static str,
    pub comment: &'static str,
    pub k_measured: bool,
    /// m: where the source's own data hold.
    pub range: (f64, f64),
    pub n: [f64; POINTS],
    pub k: [f64; POINTS],
}}
"""]
for key in KEEP:
    e = nk.SOURCES[key]
    q = lambda s: '"' + str(s).replace("\\", "\\\\").replace('"', '\\"') + '"'
    out.append(f"""
pub const {key.upper()}: Constants = Constants {{
    file: {q(e['file'])},
    reference: {q(e['reference'])},
    comment: {q(e.get('comment', ''))},
    k_measured: {'true' if e['k'] != 'zero' else 'false'},
    range: ({e['range_m'][0]!r}, {e['range_m'][1]!r}),
    n: [{', '.join(repr(float(v)) for v in e['n'])}],
    k: [{', '.join(repr(float(v)) for v in e['kk'])}],
}};
""")
(root / "crates/goo-substance/src/nk.rs").write_text("".join(out))
print("wrote", root / "crates/goo-substance/src/nk.rs", "with", KEEP)
