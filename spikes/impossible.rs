//! Spike: AN IMPOSSIBLE STEP. Throwaway; it answers a question with numbers and decides nothing else.
//!
//! Question: the contract lets a substance break the second law on purpose. Negative friction "flows against the
//! force"; the power it yields "draws on the substance's reservoir", is booked as debt, "and when the reservoir is
//! empty the yield stops" (SPEC 4.2). The position inferred that the finite reservoir is what makes such a step
//! well-posed. Is that so? Is the step finite, conserved and booked to rounding? And is the answer one a painter
//! could rely on: the same on a finer grid?
//!
//! The scene: a film of one liquid, 20 um thick, on a panel tilted 10 degrees; one-dimensional, x up the slope.
//! Energy is gravity's only: E = sum of rho g (cos t h^2 / 2 + sin t x h) dx. Two forces act on a face: the body
//! force of the slope, and the pressure gradient that levels the film. Flux = mobility x drive, mobility
//! h^3 / (3 eta) of the cell the liquid leaves. No capillarity (it is the stiff term of a real film and needs an
//! implicit solve; under a negative viscosity it too would change sign, which is harsher than what is shown).
//!
//! Three laws:
//!   lawful     drive = body + pressure                       runs down and levels
//!   negative   drive = -(body + pressure)                    the library's eta < 0: climbs, and UN-levels
//!   active     drive = -body + pressure while the liquid's   climbs and still levels: ordinary friction plus a
//!              reservoir lasts; lawful afterwards            motor against the slope, as real active matter is built
//!
//! The reservoir (each marked CHOICE is this spike's, not the contract's):
//!   - each cell's liquid carries r J/m^3, and a flux carries its share along;
//!   - a face is charged, to the cell the liquid leaves, the work its impossible flux does against the total force;
//!   - CHOICE: the bill is the work at the middle of the step (exact for this energy); what the energy did is
//!     then split as gained = debt - dissipated, the dissipated part being the remainder, whose sign is checked;
//!   - CHOICE: a cell that cannot pay its whole charge has its impossible flux cut to the share it can pay for;
//!   - CHOICE (negative): a cell with an empty reservoir lets nothing out. It has no other way to move.
//!
//! RESULT (2026-11-17; rise of the film's centre of mass, on 256, 512 and 1024 cells):
//!   lawful             -3.32  -3.35  -3.35 mm at 400 s    the same on every grid
//!   negative, unpaid   +3.61  +0.70  +0.20 mm at 400 s    a different answer on every grid; it breaks into spikes
//!   negative, paid     +2.70  +0.70  +0.20 mm at 400 s    the same failure; the debt equals the energy gained to 1e-12
//!   active, paid       peak +1.173 +1.168 +1.167 mm at about 50 s, then down to -1.31 -1.51 -1.62 mm at 400 s
//!                      smooth, the same on every grid up to the peak and converging after it; the reservoir is
//!                      spent to 0.0%; gained = debt - dissipated, with the dissipated part positive in every step
//!   In every run matter is conserved to 1e-15, nothing is below zero beyond rounding, and nothing is not finite.
//! READING:
//!   - The position's inference was wrong as stated. A finite reservoir bounds and accounts for a negative-friction
//!     step; it does not make it well-posed. Negative viscosity reverses the levelling as well as the drift, and
//!     un-levelling is diffusion run backwards: its fastest mode is the grid's. On the coarse grid the scheme's own
//!     numerical diffusion hid this; refining exposed it.
//!   - The explicit step never blew up, with or without a reservoir (no cell can give more than it holds). So
//!     "undefined without a reservoir" was too strong too: it is defined, and means nothing.
//!   - What works is what real active matter does: friction stays positive, and a motor works against a force, paid
//!     from the reservoir. The film climbs 1.17 mm of the 3.06 its reservoir could have lifted it (friction took
//!     the rest), and when the reservoir is spent it is ordinary paint and runs back down.
//!   - So an impossible substance still needs a condition of its own: what it reverses must not be the response
//!     that smooths short lengths. The library's negative_friction (eta = -1 mPa s) fails it.
//! NOT SHOWN: capillarity, two dimensions, an implicit step, any motor but one against the slope's own force, more
//!   than one substance. The rules marked CHOICE above are this spike's.
const RHO: f64 = 1000.0;
const G: f64 = 9.80665;
const ETA: f64 = 1e-3;
const TILT: f64 = 10.0;
const H0: f64 = 20e-6;

#[derive(Clone, Copy, PartialEq)]
enum Law {
    Lawful,
    Negative { paid: bool },
    Active,
}

#[derive(Clone)]
struct Film {
    h: Vec<f64>,
    res: Vec<f64>, // reservoir energy held by each cell's liquid, J per metre of width
    dx: f64,
}

struct Step {
    next: Film,
    debt: f64,
}

impl Film {
    fn new(n: usize, length: f64, r: f64) -> Film {
        let dx = length / n as f64;
        let x = |i: usize| (i as f64 + 0.5) * dx;
        let h: Vec<f64> = (0..n).map(|i| if x(i) > 0.35 * length && x(i) < 0.55 * length { H0 } else { 0.0 }).collect();
        let res = h.iter().map(|h| r * h * dx).collect();
        Film { h, res, dx }
    }
    fn energy(&self) -> f64 {
        let (gn, gt) = (G * TILT.to_radians().cos(), G * TILT.to_radians().sin());
        (0..self.h.len()).map(|i| RHO * (0.5 * gn * self.h[i] * self.h[i] + gt * (i as f64 + 0.5) * self.dx * self.h[i]) * self.dx).sum()
    }
    /// The two forces on face f (between cells f and f + 1), per volume: the slope's, and the levelling pressure's.
    fn forces(&self, f: usize) -> (f64, f64) {
        (-RHO * G * TILT.to_radians().sin(), -RHO * G * TILT.to_radians().cos() * (self.h[f + 1] - self.h[f]) / self.dx)
    }
    fn mobility(&self, cell: usize) -> f64 {
        self.h[cell].powi(3) / (3.0 * ETA)
    }
    /// One step of `law`: the fluxes, the charges, and the film afterwards.
    fn step(&self, law: Law, dt: f64) -> Step {
        let n = self.h.len();
        let has = |i: usize| self.res[i] > 0.0;
        let donor_of = |f: usize, drive: f64| if drive > 0.0 { f } else { f + 1 };
        // the flux on each face, and the part of it that is impossible (to be paid for)
        let mut u = vec![0.0; n - 1];
        let mut impossible = vec![0.0; n - 1];
        for f in 0..n - 1 {
            let (body, pressure) = self.forces(f);
            let lawful = body + pressure;
            match law {
                Law::Lawful => u[f] = self.mobility(donor_of(f, lawful)) * lawful,
                Law::Negative { paid } => {
                    let d = donor_of(f, -lawful);
                    if !paid || has(d) {
                        u[f] = -self.mobility(d) * lawful;
                        impossible[f] = u[f]; // all of it runs against the force
                    }
                }
                Law::Active => {
                    // an ordinary liquid, plus a motor that carries liquid against the slope's force out of any
                    // cell whose liquid still has reservoir; each flux leaves from its own upwind cell
                    let motor_from = donor_of(f, -body);
                    let motor = if has(motor_from) { -2.0 * self.mobility(motor_from) * body } else { 0.0 };
                    u[f] = self.mobility(donor_of(f, lawful)) * lawful + motor;
                    impossible[f] = motor;
                }
            }
        }
        // no cell gives more than it holds
        for i in 0..n {
            let out = (if i < n - 1 { u[i].max(0.0) } else { 0.0 }) + (if i > 0 { (-u[i - 1]).max(0.0) } else { 0.0 });
            if out * dt / self.dx > self.h[i] {
                let s = self.h[i] / (out * dt / self.dx);
                if i < n - 1 && u[i] > 0.0 { u[i] *= s; impossible[i] *= s; }
                if i > 0 && u[i - 1] < 0.0 { u[i - 1] *= s; impossible[i - 1] *= s; }
            }
        }
        // What each cell can pay: the impossible work at the old state is asked of the cell the impossible flux
        // leaves, and a cell that cannot pay all of it has that flux cut to the share it can pay for.
        let paying = law == Law::Active || law == (Law::Negative { paid: true });
        let payers: Vec<usize> = (0..n - 1).map(|f| if impossible[f] > 0.0 { f } else { f + 1 }).collect();
        if paying {
            let mut asked = vec![0.0; n];
            for f in 0..n - 1 {
                let (body, pressure) = self.forces(f);
                asked[payers[f]] += (-impossible[f] * (body + pressure) * dt * self.dx).max(0.0);
            }
            for f in 0..n - 1 {
                let i = payers[f];
                if asked[i] > self.res[i] {
                    let cut = impossible[f] * (1.0 - self.res[i] / asked[i]);
                    u[f] -= cut;
                    impossible[f] -= cut;
                }
            }
            // the cut may have turned a face round: once more, no cell gives more than it holds
            for i in 0..n {
                let out = (if i < n - 1 { u[i].max(0.0) } else { 0.0 }) + (if i > 0 { (-u[i - 1]).max(0.0) } else { 0.0 });
                if out * dt / self.dx > self.h[i] && out > 0.0 {
                    let s = self.h[i] / (out * dt / self.dx);
                    if i < n - 1 && u[i] > 0.0 { u[i] *= s; impossible[i] *= s; }
                    if i > 0 && u[i - 1] < 0.0 { u[i - 1] *= s; impossible[i - 1] *= s; }
                }
            }
        }
        // The bill: the work of the impossible flux against the force at the middle of the step, which for this
        // energy (quadratic) makes the faces' work add up to the energy change exactly.
        let mut after = self.clone();
        for f in 0..n - 1 {
            after.h[f] -= u[f] * dt / self.dx;
            after.h[f + 1] += u[f] * dt / self.dx;
        }
        let mut left = self.res.clone();
        let mut debt = 0.0;
        if paying {
            for f in 0..n - 1 {
                let ((b0, p0), (b1, p1)) = (self.forces(f), after.forces(f));
                let work = (-impossible[f] * 0.5 * (b0 + p0 + b1 + p1) * dt * self.dx).max(0.0);
                let paid = work.min(left[payers[f]]); // a cell never pays more than it has
                left[payers[f]] -= paid;
                debt += paid;
            }
        }
        // move the liquid, and with it what is left of its reservoir
        let mut next = Film { h: self.h.clone(), res: left.clone(), dx: self.dx };
        for f in 0..n - 1 {
            let (d, to) = if u[f] > 0.0 { (f, f + 1) } else { (f + 1, f) };
            let amount = u[f].abs() * dt / self.dx;
            if amount > 0.0 {
                let carried = left[d] * (amount / self.h[d]).min(1.0);
                next.h[d] -= amount; next.h[to] += amount;
                next.res[d] -= carried; next.res[to] += carried;
            }
        }
        Step { next, debt }
    }
    fn altitude(&self) -> f64 {
        let total: f64 = self.h.iter().sum();
        (0..self.h.len()).map(|i| (i as f64 + 0.5) * self.dx * self.h[i]).sum::<f64>() / total * TILT.to_radians().sin()
    }
    /// How far the film is from smooth: the sum of the jumps between neighbours, in film thicknesses (a smooth
    /// hump is about 2).
    fn jumps(&self) -> f64 {
        self.h.windows(2).map(|w| (w[1] - w[0]).abs()).sum::<f64>() / H0
    }
}

struct Run {
    rise: Vec<(f64, f64)>, // (time, rise of the centre of mass in mm) at the times asked
    peak: (f64, f64),
    gained: f64,
    debt: f64,
    least_dissipated: f64,
    least_h: f64,
    finite: bool,
    left: f64,
    jumps: f64,
    matter: f64,
}

fn run(start: &Film, law: Law, dt: f64, times: &[f64]) -> Run {
    let (a0, e0, m0) = (start.altitude(), start.energy(), start.h.iter().sum::<f64>());
    let mut film = start.clone();
    let mut r = Run { rise: Vec::new(), peak: (0.0, 0.0), gained: 0.0, debt: 0.0, least_dissipated: f64::INFINITY, least_h: 0.0, finite: true, left: 0.0, jumps: 0.0, matter: 0.0 };
    let (mut when, mut at) = (0.0f64, 0);
    while at < times.len() {
        let s = film.step(law, dt);
        let gained = s.next.energy() - film.energy();
        r.least_dissipated = r.least_dissipated.min(s.debt - gained);
        r.debt += s.debt;
        film = s.next;
        when += dt;
        let rise = (film.altitude() - a0) * 1e3;
        if rise > r.peak.1 { r.peak = (when, rise); }
        r.finite &= film.h.iter().all(|x| x.is_finite()) && rise.is_finite();
        r.least_h = film.h.iter().copied().fold(r.least_h, f64::min);
        if when >= times[at] - 1e-9 { r.rise.push((times[at], rise)); at += 1; }
        if !r.finite { break; }
    }
    r.gained = film.energy() - e0;
    r.left = 100.0 * film.res.iter().sum::<f64>() / start.res.iter().sum::<f64>().max(1e-300);
    r.jumps = film.jumps();
    r.matter = ((film.h.iter().sum::<f64>() - m0) / m0).abs();
    r
}

fn main() {
    let (length, r) = (0.064, 30.0);
    let times = [20.0, 60.0, 150.0, 400.0];
    println!("a film {:.0} um thick on a {:.0} mm panel tilted {TILT} degrees. Its reservoir, {r} J/m^3, would lift it {:.2} mm if all of it went into height.", H0 * 1e6, length * 1e3, r / (RHO * G) * 1e3);
    println!("rise of the centre of mass in mm at t = {:?} s, on three grids", times);
    for (name, law) in [("lawful", Law::Lawful), ("negative, unpaid", Law::Negative { paid: false }), ("negative, paid", Law::Negative { paid: true }), ("active, paid", Law::Active)] {
        println!("  {name}");
        for (n, dt) in [(256usize, 0.1), (512, 0.05), (1024, 0.0125)] {
            let start = Film::new(n, length, r);
            let o = run(&start, law, dt, &times);
            let rises = o.rise.iter().map(|(_, x)| format!("{x:+7.3}")).collect::<Vec<_>>().join(" ");
            let ledger = if o.debt > 0.0 { format!("debt {:.3e}, gained {:+.3e}, dissipated {:.3e} (least in a step {:.1e})", o.debt, o.gained, o.debt - o.gained, o.least_dissipated) } else { format!("gained {:+.3e}", o.gained) };
            println!("    {n:5} cells: {rises} | peak {:+.3} at {:5.0} s | reservoir left {:5.1}% | jumps {:6.1} | {ledger}", o.peak.1, o.peak.0, o.left, o.jumps);
            println!("                 matter {:.0e}, thinnest {:.0e} m, finite {}", o.matter, o.least_h, o.finite);
        }
    }
}
