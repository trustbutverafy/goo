//! Measures the light's arithmetic for one cell and one band: a paint's modes, a slab from them, and a product
//! of two layers, with one and with four diffuse directions, one cell at a time and in the build's best lanes.
//! Prints build-service lines (name, cells, threads, ns per cell, digest) to stdout and a table to stderr.
use goo_law::real::Pack;
use goo_light::slab::{modes, slab, Modes, Paint};
use goo_light::{star, Best, Layer, Root, Streams};
use std::hint::black_box;
use std::time::Instant;

const CELLS: usize = 4096;
const REPEATS: usize = 30;

/// Slabs of every kind: thin and thick, absorbing and not, forward and even, a beam steep and grazing.
/// For every cell: optical thickness, scattering share, the phase function's moments and the one after them,
/// and the beam's cosine.
type Cells<const L: usize> = (Vec<f64>, Vec<f64>, Vec<[f64; L]>, Vec<f64>, Vec<f64>);

fn cells<const L: usize>() -> Cells<L> {
    let u = |n: usize, k: f64| ((n as f64 + 1.0) * k).fract();
    let tau: Vec<f64> = (0..CELLS)
        .map(|n| 0.01 * 10f64.powf(4.5 * u(n, 0.618_033_988_749_895)))
        .collect();
    let omega: Vec<f64> = (0..CELLS)
        .map(|n| 1.0 - 10f64.powf(-4.0 * u(n, 0.732_050_807_568_877)))
        .collect();
    let hg: Vec<([f64; L], f64)> = (0..CELLS)
        .map(|n| goo_light::streams::henyey_greenstein::<L>(0.05 + 0.85 * u(n, 0.414_213_562_373_095)))
        .collect();
    let mu0: Vec<f64> = (0..CELLS).map(|n| 0.1 + 0.9 * u(n, 0.236_067_977_499_79)).collect();
    (
        tau,
        omega,
        hg.iter().map(|h| h.0).collect(),
        hg.iter().map(|h| h.1).collect(),
        mu0,
    )
}

/// One number of one cell, mixed so that the sum over cells does not depend on the order they are worked in.
fn mixed(cell: usize, slot: u64, x: f64) -> u64 {
    (x.to_bits() ^ (cell as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ slot.wrapping_mul(0xc2b2_ae3d_27d4_eb4f))
        .wrapping_mul(0x0000_0100_0000_01b3)
}

/// ns per cell of the best of `REPEATS` passes, and a digest of what the last pass made.
fn timed(mut pass: impl FnMut() -> u64) -> (f64, u64) {
    let (mut best, mut d) = (f64::INFINITY, 0);
    for _ in 0..REPEATS {
        let t = Instant::now();
        d = pass();
        best = best.min(t.elapsed().as_secs_f64() * 1e9 / CELLS as f64);
    }
    (best, d)
}

fn measure<V: Pack + Root, const C: usize, const L: usize>() -> [(f64, u64); 3] {
    let s = Streams::<C, L>::new();
    let (tau, omega, chi, forward, mu0) = cells::<L>();
    let paint = |at: usize| Paint::<V, L> {
        omega: V::load(&omega[at..]),
        chi: std::array::from_fn(|l| V::load(&(at..at + V::CELLS).map(|c| chi[c][l]).collect::<Vec<f64>>())),
        forward: V::load(&forward[at..]),
    };
    // the digest of the cells a group holds: group g holds cells g CELLS .. (g + 1) CELLS
    let add = |h: u64, group: usize, slot: u64, x: V| {
        let mut lanes = vec![0.0; V::CELLS];
        x.store(&mut lanes);
        lanes
            .iter()
            .enumerate()
            .fold(h, |h, (i, v)| h.wrapping_add(mixed(group * V::CELLS + i, slot, *v)))
    };
    let paints: Vec<Paint<V, L>> = (0..CELLS).step_by(V::CELLS).map(paint).collect();
    let mut made: Vec<Modes<V, C, L>> = Vec::new();
    let a = timed(|| {
        made = paints.iter().map(|p| modes(&s, black_box(p))).collect();
        made.iter().enumerate().fold(0, |h, (g, m)| {
            (0..C - 1).fold(h, |h, e| add(h, g, e as u64, m.rates()[e]))
        })
    });
    let mut layers: Vec<Layer<V, C>> = Vec::new();
    let b = timed(|| {
        layers = made
            .iter()
            .enumerate()
            .map(|(g, m)| {
                slab(
                    &s,
                    black_box(m),
                    V::load(&tau[g * V::CELLS..]),
                    V::load(&mu0[g * V::CELLS..]),
                )
            })
            .collect();
        layers.iter().enumerate().fold(0, |h, (g, l)| {
            add(
                add(add(h, g, 0, l.r[0][0]), g, 1, l.t[C - 1][C - 1]),
                g,
                2,
                l.r[0][C - 1],
            )
        })
    });
    let c = timed(|| {
        layers.iter().enumerate().fold(0, |h, (g, l)| {
            let both = star(black_box(l), black_box(l));
            add(add(h, g, 0, both.r[0][C - 1]), g, 1, both.tp[0][0])
        })
    });
    [a, b, c]
}

fn main() {
    eprintln!("light for one cell and one band; ns");
    eprintln!(
        "  {:22} {:>12} {:>12}   the same bits in both",
        "", "one cell", "best lanes"
    );
    macro_rules! at {
        ($c:literal, $l:literal) => {{
            let (one, best) = (measure::<f64, $c, $l>(), measure::<Best, $c, $l>());
            for (k, what) in ["modes", "slab", "star"].iter().enumerate() {
                eprintln!(
                    "  {:22} {:12.1} {:12.1}   {}",
                    format!("{what}, {} direction(s)", $c - 1),
                    one[k].0,
                    best[k].0,
                    one[k].1 == best[k].1
                );
                assert!(
                    one[k].1 == best[k].1,
                    "{what} with {} directions: lanes give other bits than one cell at a time",
                    $c - 1
                );
                println!(
                    "light-{what}-{}\t{CELLS}\t1\t{:.3}\t{:016x}",
                    $c - 1,
                    best[k].0,
                    best[k].1
                );
            }
        }};
    }
    at!(2, 2);
    at!(5, 8);
    at!(9, 16);
}
