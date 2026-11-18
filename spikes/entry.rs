//! Spike: AN ABSENT SUBSTANCE. Throwaway; it answers a question with numbers and decides nothing else.
//!
//! Question: if a cell that holds none of a substance is described by a share of zero, and never by a potential of
//! minus infinity, do entry by diffusion and condensation from the air come out finite, lawful and accounted, with
//! no special rule? And how does that compare with the Python world, which has an entry rule (R6), a one-molecule
//! floor (R7), a mask on one term, and no condensation onto a cell that lacks the substance?
//!
//! Part A, entry: a row of 64 cells of equal thickness, substance a at share 0.3 in the left half and exactly absent
//! from the right, ideal mixing, equal mobilities. The entropy's flux is written in shares, where it has no
//! logarithm: j = -h D (x_R - x_L) / dx. One explicit step. Energy is F = sum kT/v (q_a ln x_a + q_b ln x_b), with
//! 0 ln 0 = 0. Booked: the energy released; the work of the fluxes against the forces at the NEW state (finite:
//! every face that carried anything has the substance on both sides afterwards); and the remainder, which is the
//! Bregman divergence of a convex energy and so cannot be negative.
//! Part B, condensation: one cell of a non-volatile film holding no water, under air of activity 0.5. The exchange
//! is written in activities: rate = k (a_air - x_water). The Python's is written in potentials and is switched off
//! where the substance is absent.
//!
//! Usage: entry DT STEPS [python profile to compare with]   (the profile is written by compare/entry_python.py)
//!
//! RESULT (2026-11-16; 40 s of diffusion, at dt = 2 s and at dt = 0.25 s, the same to two digits):
//!   Share form: matter conserved to 5e-16, no amount below zero, no force that was not finite, and in every step
//!   energy released = work of the fluxes at the new state + a remainder that was never negative. No entry rule, no
//!   floor, no mask.
//!   Against the exact solution of the diffusion equation (rms over the front, as a fraction of the film):
//!     share form 0.8%, Python world 1.8 to 2.0%.
//!   In the four cells ahead of the front, amount over exact amount:
//!     share form 0.90 0.98 1.33 2.37;  Python world 1.25 2.17 5.55 21.8.
//!   Energy released, exact 2.671e-4 J: share form 2.610e-4 (2% short), Python world 3.27e-4 (23% over).
//!   The Python's error does not shrink with the step, so it is its discretisation in space (a mobility taken upwind
//!   times a difference of logarithms), which spreads a front too fast.
//!   Condensation: from exactly no water the first step is finite, the share settles at the air's activity (0.499
//!   after 100 s against 0.5), and the free energy of film and air falls in every step. The Python: none, for ever.
//! NOT SHOWN: unequal molecule sizes or mobilities, interactions (the excess part), more than two substances, how the
//!   volume constraint is weighted where a face has nothing in common on its two sides, and the step bound an explicit
//!   flux needs to keep amounts positive (the Python's implicit step has none). The exchange written in activities is
//!   a different law from the Python's, which is linear in the potential; they agree near equilibrium.
use std::env;

const W: usize = 64;
const ROWS: f64 = 4.0; // the Python scene has 4 identical rows
const DX: f64 = 0.25e-3;
const H: f64 = 20e-6;
const KT_V: f64 = 1.35e8;
const LAM: f64 = 1e-17;

fn xlnx_share(q: f64, h: f64) -> f64 {
    if q > 0.0 { q * (q / h).ln() } else { 0.0 }
}
fn energy(a: &[f64]) -> f64 {
    ROWS * DX * DX * KT_V * a.iter().map(|&qa| xlnx_share(qa, H) + xlnx_share(H - qa, H)).sum::<f64>()
}

/// erfc by Simpson's rule on exp(-t^2): plenty for a comparison.
fn erfc(x: f64) -> f64 {
    let (n, top) = (4000, x.abs().max(1e-12));
    let h = top / n as f64;
    let mut sum = 1.0 + (-top * top).exp();
    for k in 1..n {
        let t = k as f64 * h;
        sum += if k % 2 == 1 { 4.0 } else { 2.0 } * (-t * t).exp();
    }
    let erf = 2.0 / std::f64::consts::PI.sqrt() * sum * h / 3.0;
    if x >= 0.0 { 1.0 - erf } else { 1.0 + erf }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    // with no arguments: 20 steps of 2 s, compared with the Python world's profile if it has been written
    let dt: f64 = args.get(1).map_or(2.0, |a| a.parse().unwrap());
    let steps: usize = args.get(2).map_or(20, |a| a.parse().unwrap());
    let compare = args.get(3).cloned().unwrap_or_else(|| format!("out/law/entry_python_{dt}.txt"));
    let d = LAM * KT_V;
    println!("PART A  entry by diffusion: dt {dt} s x {steps}, D dt / dx^2 = {:.4}", d * dt / (DX * DX));
    let mut a: Vec<f64> = (0..W).map(|i| if i < W / 2 { 0.3 * H } else { 0.0 }).collect();
    let total0: f64 = a.iter().sum();
    let (mut released, mut worked, mut remainder, mut least) = (0.0, 0.0, 0.0, f64::INFINITY);
    let mut bad = 0;
    for _ in 0..steps {
        let f0 = energy(&a);
        // fluxes from shares at the old state: no logarithm, nothing infinite, nothing special at a zero
        let j: Vec<f64> = (0..W - 1).map(|f| -H * d * (a[f + 1] / H - a[f] / H) / DX).collect();
        let mut new = a.clone();
        for f in 0..W - 1 {
            new[f] -= dt * j[f] / DX;
            new[f + 1] += dt * j[f] / DX;
        }
        // the work of those fluxes against the forces at the new state
        let force = |c: &[f64], f: usize| {
            let m = |q: f64| KT_V * ((q / H).ln() - ((H - q) / H).ln());
            -(m(c[f + 1]) - m(c[f])) / DX
        };
        let mut work = 0.0;
        for f in 0..W - 1 {
            if j[f] != 0.0 {
                let x = force(&new, f);
                if !x.is_finite() { bad += 1; }
                work += ROWS * dt * DX * DX * j[f] * x;
            }
        }
        let rel = f0 - energy(&new);
        released += rel; worked += work; remainder += rel - work; least = f64::min(least, rel - work);
        a = new;
    }
    let total1: f64 = a.iter().sum();
    println!("  matter: total changed by {:.1e} of itself; amounts below zero: {}; forces that were not finite: {bad}", ((total1 - total0) / total0).abs(), a.iter().filter(|&&q| q < 0.0).count());
    println!("  energy released {released:.4e} J = work of the fluxes at the new state {worked:.4e} J + remainder {remainder:.4e} J (least in a step {least:.2e}: never negative)");
    println!("  a after the last step, cells 28..39 (um): {}", a[28..40].iter().map(|v| format!("{:.4}", v * 1e6)).collect::<Vec<_>>().join(" "));
    println!("  cells of the right half holding any a: {} of {}; smallest positive amount {:.2e} m", a[W / 2..].iter().filter(|&&q| q > 0.0).count(), W / 2, a.iter().copied().filter(|&q| q > 0.0).fold(f64::INFINITY, f64::min));
    // the exact solution of the diffusion equation for a step (the walls are far from the front in this time)
    let width = 2.0 * (d * dt * steps as f64).sqrt();
    let exact: Vec<f64> = (0..W).map(|i| 0.15 * H * erfc(((i as f64 + 0.5 - W as f64 / 2.0) * DX) / width)).collect();
    let err = |p: &[f64]| {
        let front = 26..40; // where the profile is neither 0.3 nor 0
        let rms = (front.clone().map(|i| (p[i] - exact[i]).powi(2)).sum::<f64>() / front.len() as f64).sqrt();
        let tail = (33..37).map(|i| p[i] / exact[i]).collect::<Vec<_>>();
        (rms / (0.3 * H), tail)
    };
    let (rms, tail) = err(&a);
    println!("  against the exact solution: rms error over the front {:.2e} of the film; ratio to exact in the four cells ahead of the front: {}", rms, tail.iter().map(|r| format!("{r:.2}")).collect::<Vec<_>>().join(" "));
    println!("  exact energy released {:.4e} J", energy(&(0..W).map(|i| if i < W / 2 { 0.3 * H } else { 0.0 }).collect::<Vec<_>>()) - energy(&exact));
    if let Ok(text) = std::fs::read_to_string(&compare) {
        let mut lines = text.lines();
        let py: Vec<f64> = lines.next().unwrap().split_whitespace().map(|x| x.parse().unwrap()).collect();
        let e: Vec<f64> = lines.next().unwrap().split_whitespace().map(|x| x.parse().unwrap()).collect();
        let worst = a.iter().zip(&py).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
        let (rms, tail) = err(&py);
        println!("  the Python world against the exact solution: rms error {:.2e} of the film; ratio to exact ahead of the front: {}", rms, tail.iter().map(|r| format!("{r:.2}")).collect::<Vec<_>>().join(" "));
        println!("  against the Python world: profiles differ by at most {:.2e} of the film ({:.4} um); it released {:.4e} J, booked {:.4e} J to diffusion and {:.4e} J as numerical", worst / (0.3 * H), worst * 1e6, e[0], e[1], e[2]);
    }

    println!("PART B  condensation onto a film holding no water, under air of activity 0.5");
    let (b, a_air, k) = (H, 0.5, 4e-6); // k: m/s per unit of activity difference
    let (mut w, mut t) = (0.0f64, 0.0);
    let mu_air = KT_V * f64::ln(a_air);
    let free = |w: f64| KT_V * (xlnx_share(w, w + b) + xlnx_share(b, w + b)) - mu_air * w; // film plus the air it draws on
    let (mut least, mut first) = (f64::INFINITY, 0.0);
    for n in 0..2000 {
        let rate = k * (a_air - w / (w + b)); // finite at w = 0: the film's activity there is simply 0
        let new = w + 0.05 * rate;
        let drop = free(w) - free(new);
        if n == 0 { first = new; }
        least = f64::min(least, drop);
        w = new; t += 0.05;
    }
    println!("  first step from exactly zero: water {:.3e} m; after {t:.0} s the share is {:.6} (the air's activity is {a_air}); the free energy of film and air fell in every step (least fall {least:.2e} J/m^2)", first, w / (w + b));
    println!("  the Python world: 0 m of water for ever (exchange acts only on substances present: DYNAMICS.md section 3, 'Dropped')");
}
