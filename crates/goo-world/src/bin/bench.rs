//! Measures the panel's diffusion step. Prints build-service lines (name, cells, threads, ns per cell and step,
//! digest) to stdout and a table to stderr.
use goo_core::Pool;
use goo_law::kernels as k;
use goo_world::diffuse::{step_panel, stored, Given, Liquids};
use goo_world::panel::Panel;
use std::time::Instant;

const H: f64 = 20e-6;
const DX: f64 = 0.016 / 64.0;
const STEPS: usize = 3;

/// A round drop every 96 cells: its share at a cell.
fn drop(x: usize, y: usize) -> f64 {
    let (u, v) = ((x % 96) as f64 - 48.0, (y % 96) as f64 - 48.0);
    0.3 * (-(u * u + v * v) / 200.0).exp()
}

fn measure<const P: usize, const NL: usize, const NP: usize, E, R, X>(
    name: &str,
    start: &Panel<P>,
    law: &Given<NL, NP, E, R, X>,
) where
    E: Fn(&[f64; NL], &[f64; NP]) -> f64 + Sync,
    R: Fn(&[f64; NL]) -> [f64; NL] + Sync,
    X: Fn(&[f64; NP], f64) -> [f64; NP] + Sync,
{
    let (width, height) = (start.width(), start.height());
    let all = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    for threads in [1, 8, all] {
        let pool = Pool::new(threads);
        let mut best = f64::INFINITY;
        let mut digest = 0;
        // the best of enough runs to fill a few million cell-steps: a small panel's step is over in a moment
        for _ in 0..(4_000_000 / (STEPS * width * height)).max(3) {
            let mut p = start.clone();
            let (mut energy, _) = stored(&p, law, pool);
            let t = Instant::now();
            for _ in 0..STEPS {
                energy = step_panel(&mut p, energy, 2.0, law, pool).1;
            }
            best = best.min(t.elapsed().as_secs_f64() * 1e9 / (STEPS * width * height) as f64);
            digest = p.digest() ^ energy.to_bits();
        }
        eprintln!("  {name:18} {width:5} x {height:<5} {threads:3} threads {best:8.2}");
        println!("{name}\t{}\t{threads}\t{best:.3}\t{digest:016x}", width * height);
    }
}

fn main() {
    // the unequal liquids of the tests: a's molecules three times b's, half as mobile, and the two repel
    let (kt_c, mobility, b) = ([4.2e7, 1.35e8], [5e-18, 1e-17], [[0.0, 1.46e8], [1.46e8, 0.0]]);
    let liquids = Liquids {
        kt_c,
        mobility,
        energy: |c: &[f64; 2]| k::mixing_2(c, 1.0, &kt_c, &b).0,
        rest: |c: &[f64; 2]| k::mixing_rest_2(c, 1.0, &kt_c, &b),
    };
    eprintln!("the panel's diffusion step; ns per cell and step");
    // a film of b with drops of a in it
    let film = |width, height| Panel::from_fn(width, height, DX, |x, y| [drop(x, y) * H, (1.0 - drop(x, y)) * H]);
    measure("diffuse-2-small", &film(256, 256), &liquids.alone());
    measure("diffuse-2-panel", &film(1024, 768), &liquids.alone());
    // the same with 0.3 um particles in it, in drops of their own half a period off
    let particles =
        |qp: &[f64; 1], liquid: f64| k::particles_1(qp, liquid, 1.0, &[0.2865], &[0.64], &[0.6], &[0.0], &[0.0]);
    let paste = Given {
        kt_c,
        mobility,
        kt_cp: [0.2865],
        mobility_p: [5e-12],
        energy: |l: &[f64; 2], p: &[f64; 1]| k::mixing_2(l, 1.0, &kt_c, &b).0 + particles(p, l[0] + l[1]).0,
        rest: |l: &[f64; 2]| k::mixing_rest_2(l, 1.0, &kt_c, &b),
        exchange: |p: &[f64; 1], liquid: f64| particles(p, liquid).1,
    };
    let pigmented = Panel::from_fn(1024, 768, DX, |x, y| {
        let (pigment, a) = (0.02 + drop(x + 48, y + 48), drop(x, y));
        let liquid = (1.0 - pigment) * H;
        [a * liquid, (1.0 - a) * liquid, pigment * H]
    });
    measure("diffuse-2-1-panel", &pigmented, &paste);
}
