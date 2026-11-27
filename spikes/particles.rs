//! Spike: A PARTICLE IN A SOLUTION. Throwaway; it answers a question with numbers and decides nothing else.
//!
//! Question: how does a particle diffuse through a liquid that is itself a solution of two liquids? The Python
//! engine has a rule for a particle in ONE liquid (it drifts through the liquid at its own Stokes mobility and the
//! liquid carries the counter-flux). Where the liquid is a solution it keeps the older rule, every substance
//! against the mixture's mean motion, and says so as a gap (docs/DYNAMICS.md §3): the pair's conductance is then
//! the smaller of the two mobilities, the water molecule's, four orders below the particle's; and three pair rules
//! it tried each failed, because the liquids' eagerness to mix (kT/v of water, 1e8 Pa) got into the force on the
//! particle (kT/v of a 0.3 um sphere is 0.3 Pa).
//!
//! Proposal. The mixing energy of a paste is already two parts (crates/goo-law/src/paste.rs): the liquids'
//! solution, of the liquids alone, and the particles' part, which knows the liquids only by their sum L. So:
//!   - the liquids interdiffuse among themselves, within the solution, by the rule they have (shares of L);
//!   - a particle moves against the solution as a body. Its force is the fall of ONE number, the potential of
//!     exchanging particle for solution at fixed thickness, e = dF_P/dq_p - dF_P/dL, which has none of the liquids'
//!     mixing in it. Written as the liquids' fluxes are: e = kT c ln(share) + a finite rest, in activity form;
//!   - the solution it displaces crosses the face the other way with the composition of the cell it leaves.
//! With one liquid this is the Python's pair rule. Carrying solution into a cell of another composition can only
//! release the liquids' mixing energy (their energy is convex), so the step stays downhill.
//!
//! Scene: a row of 64 cells of 0.25 mm, a film 20 um thick; the two unequal liquids of goo-world's tests (a's
//! molecules three times b's, half as mobile, the pair repelling); particles 0.3 um across (kT c = 0.2865 Pa,
//! mobility d^2/18 eta = 5e-12 m^2/(Pa s), random close packing 0.64, no linear term). One explicit step, guarded
//! as goo-world's is (no cell gives more than it holds; shortened until the energy does not rise).
//!   A  one liquid, a ripple of particles 16 cells long: does it decay at the collective diffusivity
//!      D_c = mobility x share x de/dshare (Stokes-Einstein when dilute)?
//!   B  particles spread evenly, the liquids meeting at a step in composition: are the particles left alone?
//!   C  a step in the particles where the liquids' step is: do they spread as they would in liquids already mixed?
//! Each under the proposal and under the older rule (all three substances against the mean, in activity form too).
//!
//! Usage: particles
//!
//! RESULT (2026-11-17; the same digits built for the baseline and for this CPU):
//!   A  The ripple decays at 0.991 of D_c k^2 at a share of 1 % (D_c = 1.08 of Stokes-Einstein, the figure the
//!      Python measured for its one-liquid rule) and at 1.003 at a share of 20 % (D_c = 4.6 of Stokes-Einstein).
//!      Under the older rule it does not decay at all in that time (0.000): the pair moves at the water molecule's
//!      mobility.
//!   B  Under the proposal the particles do not move: 0.0e0, exactly. Under the older rule, in this spike's
//!      activity form, a cell loses or gains all of its particles (1.0 of its amount) in 800 s.
//!      The Python engine itself, same scene: with the tests' toy energy (compare/particles_python.py) a cell's
//!      particles change by 23 %; with real water, gum arabic and rutile and the real energy
//!      (compare/particles_real_python.py) the last cell of the gum side holds 0.0000 of its rutile after 800 s
//!      and the first cell of the water side 1.9677, with the flags bounds_collapsed and out_of_domain.
//!   C  Under the proposal the particles spread the same whether the liquids are meeting there or already mixed:
//!      2.561 cells' worth past the middle either way, the two profiles 3e-14 of the step apart. Under the older
//!      rule every particle ends on the far side where the liquids met (32.000 cells' worth), and almost none
//!      crosses (0.002) where they were already mixed.
//!   In every run: each substance conserved to 1e-11, none below zero, no step shortened; the stored energy never
//!   rose by more than the rounding of its sum (the least fall in a step -5e-14 J/m of a sum near 1e2).
//! READING: the older rule makes the most mobile substance pay for the volume constraint. With particles in the
//!   cell that is the particles (their mobility is 1e5 to 1e6 times a molecule's), so when two liquids of unequal
//!   mobility interdiffuse, and all the more when one of them cannot move at all (gum arabic), the particles are
//!   pushed out of the way. What should answer an osmotic imbalance between two cells is the film swelling, which
//!   is flow's business; the particles should stay with the solution they are in. The proposal does that, costs
//!   one more flux per population at a face, and needs no rule beyond those the liquids have.
//! NOT SHOWN: more than one population (they would not exchange with each other directly: each against the
//!   solution); a population near its packing limit or past its entry point (the rest of e grows without bound at
//!   packing; the mobility should fall to zero there, and that map is not in the spike: the mobility is constant);
//!   a face with no liquid on one side; two dimensions; and the claim that carrying solution into a cell of
//!   another composition is always downhill, which is argued from convexity and seen here, not proved for a
//!   liquids' energy that is not convex (liquids that unmix).
const N: usize = 64;
const DX: f64 = 0.016 / 64.0;
const H: f64 = 20e-6;
const KT_C: [f64; 2] = [4.2e7, 1.35e8];
const MOB: [f64; 2] = [5e-18, 1e-17];
const B_AB: f64 = 1.46e8;
const KT_CP: f64 = 0.2865;
const MOB_P: f64 = 5e-12;
const PHIM: f64 = 0.64;

/// A cell: liquid a, liquid b, particles (m each).
type Cell = [f64; 3];

fn xlnx(q: f64, share: f64) -> f64 {
    if q > 0.0 {
        q * share.ln()
    } else {
        0.0
    }
}
/// The particles' crowding psi and its slope.
fn psi(x: f64) -> (f64, f64) {
    let a = 2.5 - 1.0 / PHIM;
    (
        -4.0 * a * PHIM * x - 4.0 * PHIM * (1.0 + a * PHIM) * (1.0 - x / PHIM).ln(),
        -4.0 * a * PHIM + 4.0 * (1.0 + a * PHIM) / (1.0 - x / PHIM),
    )
}
/// The stored energy per area: the liquids' solution and the particles' part.
fn energy(c: &Cell) -> f64 {
    let l = c[0] + c[1];
    let h = l + c[2];
    if h <= 0.0 {
        return 0.0;
    }
    let liquids = if l > 0.0 { KT_C[0] * xlnx(c[0], c[0] / l) + KT_C[1] * xlnx(c[1], c[1] / l) + B_AB * c[0] * c[1] / l } else { 0.0 };
    let x = c[2] / h;
    liquids + KT_CP * (xlnx(c[2], x) + c[2] * psi(x).0)
}
/// The rests of the liquids' potentials within the solution (the potential less kT c ln(share of the liquids)).
fn liquid_rests(c: &Cell) -> [f64; 2] {
    let l = c[0] + c[1];
    let (ya, yb) = (c[0] / l, c[1] / l);
    [(KT_C[0] - KT_C[1]) * yb + B_AB * yb * yb, (KT_C[1] - KT_C[0]) * ya + B_AB * ya * ya]
}
/// The rest of the exchange potential of particle for solution, and the solution's own mechanical potential pi.
fn particle_rest(x: f64) -> (f64, f64) {
    let (p, dp) = psi(x);
    (KT_CP * (1.0 + p + x * dp), -KT_CP * x * (1.0 + x * dp))
}

fn bernoulli(x: f64) -> f64 {
    if x.abs() < 1e-4 {
        1.0 - 0.5 * x + x * x / 12.0
    } else if x > 700.0 {
        0.0
    } else {
        x / (x.exp() - 1.0)
    }
}
fn pair(x: f64) -> (f64, f64) {
    let b = bernoulli(x.abs());
    if x >= 0.0 {
        (b, b + x.abs())
    } else {
        (b + x.abs(), b)
    }
}
fn ln_ratio(to: f64, from: f64) -> f64 {
    (to / from).ln()
}

/// goo-world's face: every one of `P` substances against the mean of them all, in activity form. `s` shares,
/// `r` rests, `hf` the thickness they move through.
fn against_the_mean<const P: usize>(sl: &[f64; P], sr: &[f64; P], rl: &[f64; P], rr: &[f64; P], hf: f64, kt_c: &[f64; P], mob: &[f64; P]) -> [f64; P] {
    let (mut g, mut w, mut w_plain) = ([0.0; P], [0.0; P], [0.0; P]);
    for i in 0..P {
        let x = (rr[i] - rl[i]) / kt_c[i];
        let (with, against) = pair(x);
        g[i] = -hf * mob[i] * (kt_c[i] * against * sr[i] - kt_c[i] * with * sl[i]) / DX;
        w[i] = if sl[i] > 0.0 && sr[i] > 0.0 { hf * mob[i] * sl[i] * with / bernoulli(ln_ratio(sr[i], sl[i]) + x) } else { 0.0 };
        w_plain[i] = hf * mob[i] * 0.5 * (sl[i] + sr[i]);
    }
    let w = if w.iter().sum::<f64>() > 0.0 { w } else { w_plain };
    let (sum_g, sum_w): (f64, f64) = (g.iter().sum(), w.iter().sum());
    std::array::from_fn(|i| g[i] - w[i] * sum_g / sum_w)
}

#[derive(Clone, Copy, PartialEq)]
enum Rule {
    /// The proposal: liquids among themselves; a particle against the solution as a body.
    Solution,
    /// The older rule, which the Python keeps where the liquid is a solution: every substance against the mean.
    Mean,
}

fn face(l: &Cell, r: &Cell, rule: Rule) -> [f64; 3] {
    let (ll, lr) = (l[0] + l[1], r[0] + r[1]);
    let (hl, hr) = (ll + l[2], lr + r[2]);
    if ll <= 0.0 || lr <= 0.0 {
        return [0.0; 3];
    }
    let (xl, xr) = (l[2] / hl, r[2] / hr);
    let ((el, pil), (er, pir)) = (particle_rest(xl), particle_rest(xr));
    let (rl, rr) = (liquid_rests(l), liquid_rests(r));
    match rule {
        Rule::Solution => {
            let (yl, yr) = ([l[0] / ll, l[1] / ll], [r[0] / lr, r[1] / lr]);
            let liquids = against_the_mean(&yl, &yr, &rl, &rr, 0.5 * (ll + lr), &KT_C, &MOB);
            let (with, against) = pair((er - el) / KT_CP);
            let jp = -0.5 * (hl + hr) * MOB_P * KT_CP * (against * xr - with * xl) / DX;
            // the solution displaced leaves the cell the particles arrive in, with that cell's composition
            let y = if jp > 0.0 { yr } else { yl };
            [liquids[0] - jp * y[0], liquids[1] - jp * y[1], jp]
        }
        Rule::Mean => {
            // shares of everything; a liquid's whole potential is its own within the solution, plus pi, and its
            // share of everything is its share of the liquids times the liquids' share
            let s = |c: &Cell, h: f64| [c[0] / h, c[1] / h, c[2] / h];
            let rest = |r: [f64; 2], l: f64, h: f64, e: f64, pi: f64| [r[0] - KT_C[0] * (l / h).ln() + pi, r[1] - KT_C[1] * (l / h).ln() + pi, e + pi];
            against_the_mean(
                &s(l, hl),
                &s(r, hr),
                &rest(rl, ll, hl, el, pil),
                &rest(rr, lr, hr, er, pir),
                0.5 * (hl + hr),
                &[KT_C[0], KT_C[1], KT_CP],
                &[MOB[0], MOB[1], MOB_P],
            )
        }
    }
}

struct Stepped {
    fell: f64,
    shortened: bool,
}

fn step(q: &mut [Cell], dt: f64, rule: Rule) -> Stepped {
    let total = |q: &[Cell]| q.iter().map(energy).sum::<f64>() * DX;
    let mut flux: Vec<[f64; 3]> = (0..N - 1).map(|f| face(&q[f], &q[f + 1], rule)).collect();
    for at in 0..N {
        for i in 0..3 {
            let out = (if at < N - 1 { flux[at][i].max(0.0) } else { 0.0 }) + (if at > 0 { (-flux[at - 1][i]).max(0.0) } else { 0.0 });
            if out * dt / DX > q[at][i] && out > 0.0 {
                let s = q[at][i] / (out * dt / DX);
                if at < N - 1 && flux[at][i] > 0.0 {
                    flux[at][i] *= s;
                }
                if at > 0 && flux[at - 1][i] < 0.0 {
                    flux[at - 1][i] *= s;
                }
            }
        }
    }
    let before = total(q);
    let mut taken = 1.0;
    loop {
        let mut next = q.to_vec();
        for f in 0..N - 1 {
            for i in 0..3 {
                let moved = taken * dt * flux[f][i] / DX;
                next[f][i] -= moved;
                next[f + 1][i] += moved;
            }
        }
        let after = total(&next);
        // the liquids' energy is 1e9 times the particles': the sum's own rounding is allowed for
        if after <= before + 1e-13 * before.abs() || taken < 1e-9 {
            q.copy_from_slice(&next);
            return Stepped { fell: before - after, shortened: taken < 1.0 };
        }
        taken *= 0.5;
    }
}

/// A film `H` thick: particles at share `x` of everything, liquid a at share `y` of the liquids.
fn cell(x: f64, y: f64) -> Cell {
    let l = (1.0 - x) * H;
    [y * l, (1.0 - y) * l, x * H]
}

struct Run {
    q: Vec<Cell>,
    released: f64,
    least: f64,
    shortened: usize,
}

fn run(mut q: Vec<Cell>, dt: f64, steps: usize, rule: Rule) -> Run {
    let start: [f64; 3] = std::array::from_fn(|i| q.iter().map(|c| c[i]).sum());
    let (mut released, mut least, mut shortened) = (0.0, f64::INFINITY, 0);
    for _ in 0..steps {
        let s = step(&mut q, dt, rule);
        released += s.fell;
        least = least.min(s.fell);
        shortened += s.shortened as usize;
    }
    for i in 0..3 {
        let now: f64 = q.iter().map(|c| c[i]).sum();
        assert!(q.iter().all(|c| c[i].is_finite() && c[i] >= 0.0), "an amount is negative or not finite");
        assert!(start[i] == 0.0 || ((now - start[i]) / start[i]).abs() < 1e-11, "substance {i} was not conserved");
    }
    Run { q, released, least, shortened }
}

fn name(rule: Rule) -> &'static str {
    match rule {
        Rule::Solution => "against the solution",
        Rule::Mean => "against the mean    ",
    }
}

fn main() {
    println!("A  one liquid, a ripple of particles 16 cells long, 3e5 s in steps of 2,000 s");
    let k = std::f64::consts::PI * 8.0 / (N as f64 * DX);
    for share in [0.01, 0.2] {
        // the collective diffusivity the law has: mobility x share x de/dshare
        let e = |x: f64| KT_CP * x.ln() + particle_rest(x).0;
        let d = 1e-6 * share;
        let d_c = MOB_P * share * (e(share + d) - e(share - d)) / (2.0 * d);
        let ripple = |q: &[Cell]| q.iter().enumerate().map(|(i, c)| (c[2] / H - share) * (k * (i as f64 + 0.5) * DX).cos()).sum::<f64>();
        let start: Vec<Cell> = (0..N).map(|i| cell(share * (1.0 + 0.1 * (k * (i as f64 + 0.5) * DX).cos()), 0.0)).collect();
        for rule in [Rule::Solution, Rule::Mean] {
            let (dt, steps) = (2000.0, 150);
            let r = run(start.clone(), dt, steps, rule);
            let rate = -(ripple(&r.q) / ripple(&start)).ln() / (dt * steps as f64);
            println!(
                "   share {share:4}: {}  decays at {:.3} of D_c k^2 (D_c = {:.3e} m^2/s, {:.2} of Stokes-Einstein); least fall in a step {:.1e}, shortened {}",
                name(rule), rate / (d_c * k * k), d_c, d_c / (MOB_P * KT_CP), r.least, r.shortened
            );
        }
    }

    println!("B  particles spread evenly at 5 %, the liquids meeting at a step (a at 0.3 of the liquids | none), 800 s in steps of 2 s");
    let start: Vec<Cell> = (0..N).map(|i| cell(0.05, if i < N / 2 { 0.3 } else { 0.0 })).collect();
    for rule in [Rule::Solution, Rule::Mean] {
        let r = run(start.clone(), 2.0, 400, rule);
        let moved = r.q.iter().map(|c| (c[2] / (0.05 * H) - 1.0).abs()).fold(0.0, f64::max);
        let crossed: f64 = r.q[N / 2..].iter().map(|c| c[0]).sum::<f64>() / (0.3 * 0.95 * H);
        println!(
            "   {}  particles in a cell changed by {:.1e} of their amount at most; a past the middle {:.3} cells' worth; released {:.4e} J/m; least fall {:.1e}, shortened {}",
            name(rule), moved, crossed, r.released, r.least, r.shortened
        );
    }

    println!("C  a step in the particles (10 % | none) where the liquids' step is, 6e5 s in steps of 2 s");
    let stepped: Vec<Cell> = (0..N).map(|i| if i < N / 2 { cell(0.1, 0.3) } else { cell(0.0, 0.0) }).collect();
    // the same particles in liquids already mixed: a at the share it will come to
    let mean_a = stepped.iter().map(|c| c[0]).sum::<f64>() / stepped.iter().map(|c| c[0] + c[1]).sum::<f64>();
    let mixed: Vec<Cell> = (0..N).map(|i| cell(if i < N / 2 { 0.1 } else { 0.0 }, mean_a)).collect();
    let particles = |r: &Run| r.q.iter().map(|c| c[2] / H).collect::<Vec<f64>>();
    let past = |p: &[f64]| p[N / 2..].iter().sum::<f64>() / 0.1;
    let reach = (MOB_P * KT_CP * 6e5).sqrt() / DX;
    println!("   (by Stokes-Einstein a particle spreads {reach:.1} cells in that time)");
    for rule in [Rule::Solution, Rule::Mean] {
        let a = run(stepped.clone(), 2.0, 300_000, rule);
        let b = run(mixed.clone(), 2.0, 300_000, rule);
        let (pa, pb) = (particles(&a), particles(&b));
        let apart = (pa.iter().zip(&pb).map(|(x, y)| (x - y).powi(2)).sum::<f64>() / N as f64).sqrt() / 0.1;
        println!(
            "   {}  particles past the middle: {:.3} cells' worth where the liquids met, {:.3} in liquids already mixed; the two profiles {:.1e} of the step apart (rms); least fall {:.1e} and {:.1e}, shortened {} and {}",
            name(rule), past(&pa), past(&pb), apart, a.least, b.least, a.shortened, b.shortened
        );
    }
}
