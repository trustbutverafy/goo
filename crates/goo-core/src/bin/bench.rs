//! The core's benchmarks. Prints one line per measurement: name, cells, threads, ns per cell, digest.
//!
//! `probe` is not paint. It is the arithmetic loop measured in numba on this Mac on 2026-11-16 (four
//! transcendentals a cell: 21 ns a cell on one thread, 6.6 times faster on 8), so that the first number this
//! workspace produces can be set beside one already known.

use goo_core::{digest, Pool};
use std::time::Instant;

const CELLS: usize = 1024 * 768;

fn best(mut f: impl FnMut()) -> f64 {
    let mut b = f64::INFINITY;
    for _ in 0..5 {
        let t = Instant::now();
        f();
        b = b.min(t.elapsed().as_secs_f64());
    }
    b
}

fn main() {
    let a: Vec<f64> = (0..CELLS)
        .map(|i| 0.5 + ((i as f64) * 0.618_033_988_749_895).fract())
        .collect();
    let mut out = vec![0.0; CELLS];
    let all = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let mut counts = vec![1, all / 2, all];
    counts.retain(|&n| n >= 1);
    counts.dedup();
    for threads in counts {
        let pool = Pool::new(threads);
        let t = best(|| {
            pool.fill(&mut out, |r, o| {
                for (o, &x) in o.iter_mut().zip(&a[r]) {
                    *o = x.ln() + x.ln_1p() * (-x).exp() + x.sqrt();
                }
            })
        });
        println!(
            "probe\t{CELLS}\t{threads}\t{:.3}\t{:016x}",
            t / CELLS as f64 * 1e9,
            digest(&out)
        );
        let mut total = 0.0;
        let t = best(|| total = pool.sum(CELLS, |r| out[r].iter().sum::<f64>()));
        println!(
            "sum\t{CELLS}\t{threads}\t{:.3}\t{:016x}",
            t / CELLS as f64 * 1e9,
            total.to_bits()
        );
    }
}
