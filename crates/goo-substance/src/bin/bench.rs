//! Measures the world's steps on the library's bench paste (water, gum arabic, rutile) at a megapixel. Prints
//! build-service lines (name, cells, threads, ns per cell and step, digest) to stdout and a table to stderr.
use goo_core::Pool;
use goo_substance::{library, Paste};
use goo_world::diffuse::{step_panel, stored};
use goo_world::exchange;
use goo_world::panel::Panel;
use std::time::Instant;

const DX: f64 = 0.25e-3;
const STEPS: usize = 3;

fn main() {
    let paste = Paste::of([library::water(), library::gum_arabic()], [library::rutile()]);
    let air = paste.air(0, 0.5, 5e-3).expect("water evaporates");
    // the paste as laid, 30 um thick in strokes 96 cells apart and 10 um between them, with a little more gum in
    // the strokes' middles so that the liquids have somewhere to go
    let (width, height) = (1024, 768);
    let start = Panel::<3>::from_fn(width, height, DX, |x, y| {
        let (u, v) = ((x % 96) as f64 - 48.0, (y % 96) as f64 - 48.0);
        let near = (-(u * u + v * v) / 400.0).exp();
        let h = 10e-6 + 20e-6 * near;
        [(0.60 - 0.04 * near) * h, (0.05 + 0.04 * near) * h, 0.35 * h]
    });
    let all = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    eprintln!("the bench paste on {width} x {height} cells; ns per cell and step");
    for threads in [1, 8, all] {
        let pool = Pool::new(threads);
        let (mut diffuse, mut dry, mut digest) = (f64::INFINITY, f64::INFINITY, 0);
        for _ in 0..3 {
            let mut p = start.clone();
            let (mut energy, _) = stored(&p, &paste, pool);
            let t = Instant::now();
            for _ in 0..STEPS {
                energy = step_panel(&mut p, energy, 2.0, &paste, pool).1;
            }
            diffuse = diffuse.min(t.elapsed().as_secs_f64() * 1e9 / (STEPS * width * height) as f64);
            let t = Instant::now();
            let mut left = 0.0;
            for _ in 0..STEPS {
                left += exchange::step_panel(
                    &mut p,
                    0,
                    &air,
                    2.0,
                    |cell: &[f64; 3], w| paste.potential(0, &[w, cell[1]], &[cell[2]]),
                    pool,
                )
                .left;
            }
            dry = dry.min(t.elapsed().as_secs_f64() * 1e9 / (STEPS * width * height) as f64);
            digest = p.digest() ^ energy.to_bits() ^ left.to_bits();
        }
        eprintln!("  {threads:3} threads   diffusion {diffuse:8.2}   exchange with the air {dry:8.2}");
        println!(
            "paste-diffuse\t{}\t{threads}\t{diffuse:.3}\t{digest:016x}",
            width * height
        );
        println!("paste-exchange\t{}\t{threads}\t{dry:.3}\t{digest:016x}", width * height);
    }
}
