//! Substances move between neighbouring cells, each down its own potential, the cell's volume staying put.
//!
//! The law is Onsager's, as goo's Python engine has it: across a face the fluxes are j = L X, the forces X the falls
//! of the potentials, and L = diag(w) - w w^T / sum(w) with w_i = h mobility_i share_i, which is symmetric, never
//! negative, and moves no net volume.
//!
//! What differs is how it is written at a face. A potential is kT c ln(share) plus a rest that is finite
//! everywhere; so it is kT c ln(activity), with activity = share x exp(rest / kT c), and an absent substance has
//! activity 0. Between two cells the flux a constant force would carry is, exactly (Scharfetter and Gummel's form
//! for drift and diffusion together),
//!
//! ```text
//! w_i X_i = -h mobility_i kT c_i ( B(-x) s_R - B(x) s_L ) / dx,     x = (r_R - r_L) / kT c_i,   B(x) = x / (e^x - 1)
//! ```
//!
//! which is the fall of the activity over the logarithmic mean of the two activity coefficients. It has no
//! logarithm of a share in it and nothing infinite: a substance enters a cell that has none of it by this same
//! line. Where the rests are equal it is the fall of the share (Fick); where they differ much it carries the share
//! of the cell upwind; a substance with no entropy (c = 0) is carried by its rest alone. The Python engine takes
//! the mobility from the cell upwind, multiplies it by a difference of logarithms, solves implicitly, and needs an
//! entry rule (R6), a one-molecule floor (R7) and a mask.
//!
//! Measured against the Python world on a row of 64 cells (`tests::diffusion`), with the law itself taken from
//! this step on a grid eight times finer:
//! - two equal ideal liquids, after 40 s: this step is 0.9 % of the film from the law, the Python 1.8 to 2.0 %;
//! - unequal, interacting liquids (the Python's "open defect" scene): while the front is narrower than a cell this
//!   step carries too little across it (0.47 of the law's amount at 40 s, where the substance has spread 0.37
//!   cells; the Python, which over-carries, 1.17, and is the closer there); once the front is a cell or two wide
//!   this step is the closer (0.96 against 1.17 at 800 s; 0.7 % of the film against 2.0 %).
//!
//! So it converges on the law from below, and the Python stays 17 to 26 % over. A front narrower than a cell is
//! not resolved by either.
//!
//! (Tried first: the share on the face as the logarithmic mean of the two shares. Also finite and symmetric, and
//! within a quarter of this form's error at 40 s. This form was kept because it is exact for a constant flux and
//! because it speaks in activities, as the exchange with the air does.)
//!
//! A face's arithmetic is written once, in any of goo-law's kinds of number (`face`), with every choice made by
//! `if_positive` and none by a branch: so one cell at a time and four at a time (AVX2, where the build has it)
//! give the same bits, and the panel's step works its faces four at a time. goo's exponential is only meaningful
//! up to 700, so Bernoulli's function takes the exponential of no more than that.
//!
//! The step is explicit and guarded twice: no cell gives more of a substance than it holds (less a margin for
//! rounding, `may_give`, so that no amount is ever negative), and the step is shortened until the stored energy
//! does not rise. What the energy fell by is what the step dissipated.
//!
//! A cell with nothing in it has no shares, and nothing diffuses into it or out of it: a face with a bare side
//! carries nothing. (Liquid reaches bare ground by flowing, which is another step.)
//!
//! Two forms of the one step: `step`, a row of cells of liquids on one thread, which the comparisons with the
//! Python are made on; and `step_panel`, a panel of tiles on any number of threads, of liquids and particles.
//! Both take the liquids' fluxes from `face`, and a panel of liquids that does not vary down its height is its
//! rows, bit for bit (`tests::panel`).
//!
//! Particles (decided 2026-11-17 on spikes/particles.rs; the Python engine has no rule for a particle in a
//! solution, and its older rule sweeps pigment out of a cell where a gum wash meets water). The paste's energy is
//! the liquids' law plus the particles', which knows the liquids only by their sum L. So:
//! - the liquids interdiffuse among themselves, within the solution: their shares are of L, and so is the
//!   thickness they move through;
//! - a particle moves against the solution as a body. Its force is the fall of the potential of exchanging
//!   particle for solution at a fixed thickness, e = dF_P/dq_p - dF_P/dL = kT c ln(share of everything) + a rest,
//!   which has none of the liquids' mixing in it; its flux is written as a liquid's is, in activity form;
//! - the solution it displaces crosses the face the other way with the composition of the cell it leaves.
//!
//! With one liquid that is the Python's pair rule. Populations do not exchange with each other, only each with
//! the solution. A cell with no liquid in it neither gives nor takes.
//!
//! Mobilities are maps of the cell: a paste's viscosity changes them by orders, and takes them to nothing where
//! the liquid is a glass or the particles are packed. The panel's step asks the paste for them cell by cell;
//! across a face the two half cells are in series (`in_series`), so a cell that cannot move a substance closes
//! its faces to it. (With a constant in their place a packed wash drew the solution out of wet paint beside it as
//! fast as the step's guard allowed.) The row takes constants.
//!
//! The panel's step, measured (`tests::panel`, `bin/bench.rs`; 2026-11-17, a busy machine):
//! - a square of an ideal liquid after 40 s is 0.9 % of its share from the law (the product of two strips), its
//!   corner cell at 0.132 where the law has 0.125: the same under-carrying across a front narrower than a cell;
//! - a smooth round drop under the unequal law stays round: cells equally far from its middle along the grid and
//!   across it differ by 3e-5 of its share after 400 s;
//! - the same bits on 1, 3 and 8 threads; each liquid conserved to 1e-13; bare ground stays bare and stays the
//!   same tiles;
//! - two liquids at a megapixel: 137 ns for a cell and a step on one thread and 17 on sixteen with the faces four
//!   at a time (AVX2), where one cell at a time, with branches, two exponentials, a logarithm and seven divisions
//!   for each liquid at each face, took 250 and 31. A face now takes one exponential and three divisions for each
//!   liquid, and the shares' logarithms are taken once a cell. With one population of particles: 197 and 31.
//!   What is left is mostly not the faces: each cell's rests and mobilities, asked of the paste one cell at a
//!   time (40), and the new cells' energy, also one at a time (35). Those are owed lanes next.
//! - with particles: a ripple of particles in one liquid decays at 0.991 and 1.003 of the law's rate (shares of
//!   1 % and 20 %); particles spread evenly do not move at all where two liquids meet; and a step in the
//!   particles spreads the same, to 1e-15 of itself, whether the liquids are meeting there or already mixed.
//!
//! A tile's step reads its 64 x 64 cells and two cells of its neighbours all round and writes a new tile, so the
//! rests are worked for 13 % more cells than there are. The energy is worked once more for every new cell.

use crate::panel::{Panel, Tile, TILE};
use goo_core::Pool;
use goo_law::real::{Pack, Real};
use std::sync::Arc;

/// The kind of number the panel's faces are worked in: four cells at once where the build has AVX2, else one.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
pub type Best = goo_law::real::avx2::F4;
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
pub type Best = f64;

#[inline(always)]
fn zero<R: Real>() -> R {
    R::c(0.0)
}
#[inline(always)]
fn abs<R: Real>(x: R) -> R {
    x.if_positive(x, zero::<R>() - x)
}
#[inline(always)]
fn least<R: Real>(a: R, b: R) -> R {
    (a - b).if_positive(b, a)
}
#[inline(always)]
fn most<R: Real>(a: R, b: R) -> R {
    (a - b).if_positive(a, b)
}

/// B(a) = a / (e^a - 1) for a >= 0: 1 at 0, falling to nothing. Below 0.05 by its series (to a^6, good to 3e-17
/// there), where the quotient would lose digits; and the exponential is taken of no more than 700.
#[inline(always)]
fn bernoulli_of<R: Real>(a: R) -> R {
    let a2 = a * a;
    let series =
        R::c(1.0) - R::c(0.5) * a + a2 * (R::c(1.0 / 12.0) + a2 * (R::c(-1.0 / 720.0) + a2 * R::c(1.0 / 30240.0)));
    let quotient = a / (least(a, R::c(700.0)).exp() - R::c(1.0));
    (R::c(0.05) - a).if_positive(series, quotient)
}

/// (e^z - 1) / z for |z| < 0.02, by its series to z^6 (good to 3e-17 there).
#[inline(always)]
fn exp_less_one_over<R: Real>(z: R) -> R {
    let c = |x: f64| R::c(x);
    c(1.0)
        + z * (c(1.0 / 2.0)
            + z * (c(1.0 / 6.0)
                + z * (c(1.0 / 24.0) + z * (c(1.0 / 120.0) + z * (c(1.0 / 720.0) + z * c(1.0 / 5040.0))))))
}

/// (B(x), B(-x)) from one exponential: B(-x) = B(x) + x, added on the side where both terms are positive, so
/// nothing cancels.
#[inline(always)]
pub fn bernoulli_pair<R: Real>(x: R) -> (R, R) {
    let a = abs(x);
    let b = bernoulli_of(a);
    let other = b + a;
    (x.if_positive(b, other), x.if_positive(other, b))
}

/// B(x) = x / (e^x - 1), Bernoulli's function: 1 at 0, falling to 0 for large x, rising as -x for large -x.
pub fn bernoulli(x: f64) -> f64 {
    bernoulli_pair(x).0
}

/// The mobility across a face from the mobilities in its two cells: the two half cells are in series, so it is
/// their harmonic mean, and a cell in which a substance cannot move (a glass, a packed bed) closes its faces to
/// it.
#[inline(always)]
pub fn in_series<R: Real>(l: R, r: R) -> R {
    let both = l + r;
    both.if_positive(R::c(2.0) * l * r / both, zero())
}

/// One side of a face: a cell as its faces read it, in any kind of number (one cell, or several side by side).
/// A cell with no liquid in it is read as nothing at all: every field zero.
#[derive(Clone, Copy)]
pub struct Side<R, const NL: usize, const NP: usize> {
    /// The liquids' thickness, and everything's (m).
    pub solution: R,
    pub h: R,
    /// The liquids: their shares of the solution and the shares' logarithms (anything, where a share is nothing),
    /// the rests of their potentials, their mobilities.
    pub within: [R; NL],
    pub ln_within: [R; NL],
    pub rest: [R; NL],
    pub mobility: [R; NL],
    /// The particles: their shares of everything, the rests of their exchange potentials, their mobilities.
    pub of_all: [R; NP],
    pub exchange: [R; NP],
    pub mobility_p: [R; NP],
}

/// The fluxes across the face between two cells, from `l` to `r` (m^2/s per metre of face): the liquids' and
/// the particles'. They add to zero: no net volume crosses. Nothing crosses a face with a side that has no
/// liquid. `inv_dx` is one over the cells' side; `kt_c` and `kt_cp` are kT times each substance's number density.
#[inline(always)]
pub fn face<R: Real, const NL: usize, const NP: usize>(
    l: &Side<R, NL, NP>,
    r: &Side<R, NL, NP>,
    inv_dx: R,
    kt_c: &[f64; NL],
    kt_cp: &[f64; NP],
) -> ([R; NL], [R; NP]) {
    let wet = l.solution * r.solution;
    let hf = R::c(0.5) * (l.solution + r.solution);
    let (mut g, mut w, mut w_plain) = ([zero::<R>(); NL], [zero::<R>(); NL], [zero::<R>(); NL]);
    // several arrays side by side for each substance: an index says it plainest
    #[allow(clippy::needless_range_loop)]
    for i in 0..NL {
        let k = hf * in_series(l.mobility[i], r.mobility[i]);
        let (sl, sr) = (l.within[i], r.within[i]);
        let t = r.rest[i] - l.rest[i];
        // whether a substance has an entropy is the substance's, the same in every cell: a branch, not a choice
        if kt_c[i] > 0.0 {
            let x = t * R::c(1.0 / kt_c[i]);
            let (with, against) = bernoulli_pair(x);
            let bracket = against * sr - with * sl;
            g[i] = zero::<R>() - k * R::c(kt_c[i]) * bracket * inv_dx;
            // The conductance this flux has against its own force, the fall z of ln(activity): what the volume
            // constraint is shared out by. It is the flux's own bracket over z, which stays a number whatever
            // the two activities' ratio (a binder's molecule is large, so its kT c is small beside its
            // interactions, and that ratio can be e^4000). Where z is small the bracket is a difference of two
            // nearly equal numbers, and the same conductance is taken as sl B(x) (e^z - 1) / z by its series.
            // Nothing where either side has none of the substance.
            let z = (r.ln_within[i] - l.ln_within[i]) + x;
            let near = k * sl * with * exp_less_one_over(z);
            let far = most(k * bracket / z, zero());
            w[i] = (sl * sr).if_positive((R::c(0.02) - abs(z)).if_positive(near, far), zero());
        } else {
            // no entropy: carried by its rest alone, from the cell upwind
            let (up, down) = (most(t, zero()), most(zero::<R>() - t, zero()));
            g[i] = zero::<R>() - k * (up * sr - down * sl) * inv_dx;
            w[i] = k * t.if_positive(sr, sl);
        }
        w_plain[i] = k * R::c(0.5) * (sl + sr);
    }
    let sum = |v: &[R; NL]| v.iter().fold(zero::<R>(), |t, x| t + *x);
    // nothing in common on the two sides: the volume constraint is shared out by the plain means instead
    let shared = sum(&w);
    let w: [R; NL] = std::array::from_fn(|i| shared.if_positive(w[i], w_plain[i]));
    // and where nothing can move across at all (a cell beside the face is a glass, or packed), nothing does
    let (sum_g, sum_w) = (sum(&g), sum(&w));
    let common = sum_g / sum_w;
    let mut liquids: [R; NL] =
        std::array::from_fn(|i| wet.if_positive(sum_w.if_positive(g[i] - w[i] * common, zero()), zero()));
    let mut particles = [zero::<R>(); NP];
    let hf = R::c(0.5) * (l.h + r.h);
    #[allow(clippy::needless_range_loop)]
    for p in 0..NP {
        let (with, against) = bernoulli_pair((r.exchange[p] - l.exchange[p]) * R::c(1.0 / kt_cp[p]));
        let bracket = against * r.of_all[p] - with * l.of_all[p];
        let j = wet.if_positive(
            zero::<R>() - hf * in_series(l.mobility_p[p], r.mobility_p[p]) * R::c(kt_cp[p]) * bracket * inv_dx,
            zero(),
        );
        particles[p] = j;
        // the solution displaced leaves the cell the particles arrive in, with that cell's composition
        for i in 0..NL {
            liquids[i] = liquids[i] - j * j.if_positive(r.within[i], l.within[i]);
        }
    }
    (liquids, particles)
}

/// The most a cell holding `q` of a substance may give in a step: all of it but sixteen rounding units.
///
/// The scaled fluxes and the cell's new amount are each worked with a few roundings; without this margin a cell
/// that gave all it held could be left with an amount one rounding below nothing (seen as -8e-23 m of water,
/// which the exchange with the air then took for a bracket). With it the new amount is never negative: what is
/// kept, 16 units, is more than the roundings of the scaling (4) and of the update (2) can take.
fn may_give(q: f64) -> f64 {
    q * (1.0 - 16.0 * f64::EPSILON)
}

/// What a step did.
#[derive(Clone, Copy, Debug, Default)]
pub struct Diffused {
    /// What the stored energy fell by: J/m for a row (per metre of its width), J for a panel. Never negative for
    /// a row; for a panel never below the rounding of the panel's sum.
    pub dissipated: f64,
    /// The share of the full step that was taken (1 unless the energy would have risen).
    pub taken: f64,
}

/// One explicit step for a row of cells of `P` liquids. `q[i][n]` is the amount of liquid i in cell n (m).
///
/// `energy(q)` is a cell's stored energy per area; `rest(q)` its potentials less kT c ln(share).
pub fn step<const P: usize>(
    q: &mut [Vec<f64>; P],
    dx: f64,
    dt: f64,
    kt_c: &[f64; P],
    mobility: &[f64; P],
    energy: impl Fn(&[f64; P]) -> f64,
    rest: impl Fn(&[f64; P]) -> [f64; P],
) -> Diffused {
    let n = q[0].len();
    let cell = |q: &[Vec<f64>; P], at: usize| -> [f64; P] { std::array::from_fn(|i| q[i][at]) };
    let wet = |c: &[f64; P]| c.iter().sum::<f64>() > 0.0;
    let total = |q: &[Vec<f64>; P]| -> f64 {
        (0..n)
            .map(|at| cell(q, at))
            .filter(wet)
            .map(|c| energy(&c))
            .sum::<f64>()
            * dx
    };
    // each cell as its faces read it, once
    let sides: Vec<Side<f64, P, 0>> = (0..n)
        .map(|at| {
            let c = cell(q, at);
            let h: f64 = c.iter().sum();
            if h > 0.0 {
                Side {
                    solution: h,
                    h,
                    within: c.map(|a| a / h),
                    ln_within: c.map(|a| if a > 0.0 { goo_law::real::ln(a / h) } else { 0.0 }),
                    rest: rest(&c),
                    mobility: *mobility,
                    of_all: [],
                    exchange: [],
                    mobility_p: [],
                }
            } else {
                Side {
                    solution: 0.0,
                    h: 0.0,
                    within: [0.0; P],
                    ln_within: [0.0; P],
                    rest: [0.0; P],
                    mobility: [0.0; P],
                    of_all: [],
                    exchange: [],
                    mobility_p: [],
                }
            }
        })
        .collect();
    // the fluxes across each face
    let mut flux: Vec<[f64; P]> = (0..n - 1)
        .map(|f| face(&sides[f], &sides[f + 1], 1.0 / dx, kt_c, &[]).0)
        .collect();
    // no cell gives more of a substance than it holds
    for at in 0..n {
        for i in 0..P {
            let out = (if at < n - 1 { flux[at][i].max(0.0) } else { 0.0 })
                + (if at > 0 { (-flux[at - 1][i]).max(0.0) } else { 0.0 });
            let may = may_give(q[i][at]);
            if out * dt / dx > may && out > 0.0 {
                let s = may / (out * dt / dx);
                if at < n - 1 && flux[at][i] > 0.0 {
                    flux[at][i] *= s;
                }
                if at > 0 && flux[at - 1][i] < 0.0 {
                    flux[at - 1][i] *= s;
                }
            }
        }
    }
    // take the step, shortened until the stored energy does not rise
    let before = total(q);
    let mut taken = 1.0;
    loop {
        let mut next = q.clone();
        for f in 0..n - 1 {
            for i in 0..P {
                let moved = taken * dt * flux[f][i] / dx;
                next[i][f] -= moved;
                next[i][f + 1] += moved;
            }
        }
        let after = total(&next);
        assert!(
            after.is_finite(),
            "the row's stored energy is {after}: some amount or some law gave a number that is not one"
        );
        if after <= before || taken < 1e-9 {
            *q = next;
            return Diffused {
                dissipated: before - after,
                taken,
            };
        }
        taken *= 0.5;
    }
}

/// What the world's steps need to know of a paste of `NL` liquids and `NP` populations of particles. The
/// substances answer it (goo-substance); `Given` answers it from numbers and closures, for tests.
pub trait Paste<const NL: usize, const NP: usize>: Sync {
    /// For each liquid, kT times its number density (J/m^3); and the same for each population.
    fn kt_c(&self) -> [f64; NL];
    fn kt_cp(&self) -> [f64; NP];
    /// A cell's stored energy per area, from its liquids and its particles (J/m^2).
    fn energy(&self, liquids: &[f64; NL], particles: &[f64; NP]) -> f64;
    /// The rests of the liquids' potentials within the solution (each potential less kT c ln(share of the
    /// liquids)), from the liquids alone.
    fn rest(&self, liquids: &[f64; NL]) -> [f64; NL];
    /// The rest of each population's potential of exchange with the solution (less kT c ln(share of
    /// everything)), from the particles and the sum of the liquids.
    fn exchange(&self, particles: &[f64; NP], liquid: f64) -> [f64; NP];
    /// Each liquid's and each population's mobility in a cell of this composition, m^2/(Pa s): for a sphere
    /// d^2 / 18 eta. Zero where the substance cannot move.
    fn mobility(&self, liquids: &[f64; NL], particles: &[f64; NP]) -> ([f64; NL], [f64; NP]);
}

/// A paste given by numbers and closures, with mobilities that do not change.
pub struct Given<const NL: usize, const NP: usize, E, R, X> {
    pub kt_c: [f64; NL],
    pub mobility: [f64; NL],
    pub kt_cp: [f64; NP],
    pub mobility_p: [f64; NP],
    pub energy: E,
    pub rest: R,
    pub exchange: X,
}

impl<const NL: usize, const NP: usize, E, R, X> Paste<NL, NP> for Given<NL, NP, E, R, X>
where
    E: Fn(&[f64; NL], &[f64; NP]) -> f64 + Sync,
    R: Fn(&[f64; NL]) -> [f64; NL] + Sync,
    X: Fn(&[f64; NP], f64) -> [f64; NP] + Sync,
{
    fn kt_c(&self) -> [f64; NL] {
        self.kt_c
    }
    fn kt_cp(&self) -> [f64; NP] {
        self.kt_cp
    }
    fn energy(&self, liquids: &[f64; NL], particles: &[f64; NP]) -> f64 {
        (self.energy)(liquids, particles)
    }
    fn rest(&self, liquids: &[f64; NL]) -> [f64; NL] {
        (self.rest)(liquids)
    }
    fn exchange(&self, particles: &[f64; NP], liquid: f64) -> [f64; NP] {
        (self.exchange)(particles, liquid)
    }
    fn mobility(&self, _: &[f64; NL], _: &[f64; NP]) -> ([f64; NL], [f64; NP]) {
        (self.mobility, self.mobility_p)
    }
}

/// Liquids alone, for the row: for each, kT times its number density (J/m^3) and its mobility; a cell's stored
/// energy per area, and the rests of its potentials (the potentials less kT c ln(share)).
pub struct Liquids<const P: usize, E, R> {
    pub kt_c: [f64; P],
    pub mobility: [f64; P],
    pub energy: E,
    pub rest: R,
}

/// The same liquids as a paste with no particles in it.
type Alone<'a, const P: usize> = Given<
    P,
    0,
    Box<dyn Fn(&[f64; P], &[f64; 0]) -> f64 + Sync + 'a>,
    Box<dyn Fn(&[f64; P]) -> [f64; P] + Sync + 'a>,
    fn(&[f64; 0], f64) -> [f64; 0],
>;

impl<const P: usize, E, R> Liquids<P, E, R>
where
    E: Fn(&[f64; P]) -> f64 + Sync,
    R: Fn(&[f64; P]) -> [f64; P] + Sync,
{
    /// These liquids as a paste with no particles in it.
    pub fn alone(&self) -> Alone<'_, P> {
        Given {
            kt_c: self.kt_c,
            mobility: self.mobility,
            kt_cp: [],
            mobility_p: [],
            energy: Box::new(|liquids, _| (self.energy)(liquids)),
            rest: Box::new(|liquids| (self.rest)(liquids)),
            exchange: |_, _| [],
        }
    }
}

/// A cell's planes as its liquids and its particles: the liquids come first.
pub fn split<const P: usize, const NL: usize, const NP: usize>(c: &[f64; P]) -> ([f64; NL], [f64; NP]) {
    const { assert!(NL + NP == P, "a panel's planes are its liquids, then its particles") };
    (std::array::from_fn(|i| c[i]), std::array::from_fn(|p| c[NL + p]))
}

/// A tile and the two cells around it, side by side: what one tile's step reads.
const SIDE: usize = TILE + 4;

/// The panel's stored energy (J), and the sum of its cells' energies taken without their signs, which says how
/// finely the first can be known. Each tile's cells are added in order, then the tiles in order.
pub fn stored<const P: usize, const NL: usize, const NP: usize>(
    panel: &Panel<P>,
    law: &impl Paste<NL, NP>,
    pool: Pool,
) -> (f64, f64) {
    let per_tile = pool.map(panel.tiles().len(), |k| energy_of(&panel.tiles()[k], law));
    let area = panel.dx() * panel.dx();
    per_tile
        .iter()
        .fold((0.0, 0.0), |t, e| (t.0 + e.0 * area, t.1 + e.1 * area))
}

fn energy_of<const P: usize, const NL: usize, const NP: usize>(tile: &Tile<P>, law: &impl Paste<NL, NP>) -> (f64, f64) {
    if !tile.wet() {
        return (0.0, 0.0);
    }
    let (mut sum, mut size) = (0.0, 0.0);
    for at in 0..TILE * TILE {
        let c: [f64; P] = std::array::from_fn(|i| tile.plane(i)[at]);
        if c.iter().sum::<f64>() > 0.0 {
            let (liquids, particles) = split(&c);
            let e = law.energy(&liquids, &particles);
            sum += e;
            size += e.abs();
        }
    }
    (sum, size)
}

/// One explicit step for a panel of a paste on `pool`'s threads, whose number changes nothing in the result.
/// The panel's planes are the paste's liquids, then its populations of particles.
///
/// `before` is the panel's stored energy as `stored` gives it, or as the last step returned it. Returns what the
/// step did and the stored energy after it. The step is shortened until the energy does not rise by more than
/// the rounding of its own sum (64 ulp of the sum taken without signs).
pub fn step_panel<const P: usize, const NL: usize, const NP: usize>(
    panel: &mut Panel<P>,
    before: f64,
    dt: f64,
    law: &impl Paste<NL, NP>,
    pool: Pool,
) -> (Diffused, f64) {
    let area = panel.dx() * panel.dx();
    let mut taken = 1.0;
    loop {
        let made = pool.map(panel.tiles().len(), |k| tile_step(panel, k, taken * dt, law));
        let (after, size) = made
            .iter()
            .fold((0.0, 0.0), |t, m| (t.0 + m.1 * area, t.1 + m.2 * area));
        assert!(
            after.is_finite(),
            "the panel's stored energy is {after}: some amount or some law gave a number that is not one"
        );
        if after <= before + 64.0 * f64::EPSILON * size || taken < 1e-9 {
            panel.replace(made.into_iter().map(|m| m.0).collect());
            return (
                Diffused {
                    dissipated: before - after,
                    taken,
                },
                after,
            );
        }
        taken *= 0.5;
    }
}

/// A tile's cells and the two cells around it, as their faces read them, each quantity in a row of its own so
/// that several cells' worth can be taken at once.
struct Cells<const NL: usize, const NP: usize> {
    solution: Vec<f64>,
    h: Vec<f64>,
    within: [Vec<f64>; NL],
    ln_within: [Vec<f64>; NL],
    rest: [Vec<f64>; NL],
    mobility: [Vec<f64>; NL],
    of_all: [Vec<f64>; NP],
    exchange: [Vec<f64>; NP],
    mobility_p: [Vec<f64>; NP],
}

impl<const NL: usize, const NP: usize> Cells<NL, NP> {
    /// The cells from `at` on, as many as `V` holds, as one side of as many faces.
    #[inline(always)]
    fn side<V: Pack>(&self, at: usize) -> Side<V, NL, NP> {
        Side {
            solution: V::load(&self.solution[at..]),
            h: V::load(&self.h[at..]),
            within: std::array::from_fn(|i| V::load(&self.within[i][at..])),
            ln_within: std::array::from_fn(|i| V::load(&self.ln_within[i][at..])),
            rest: std::array::from_fn(|i| V::load(&self.rest[i][at..])),
            mobility: std::array::from_fn(|i| V::load(&self.mobility[i][at..])),
            of_all: std::array::from_fn(|p| V::load(&self.of_all[p][at..])),
            exchange: std::array::from_fn(|p| V::load(&self.exchange[p][at..])),
            mobility_p: std::array::from_fn(|p| V::load(&self.mobility_p[p][at..])),
        }
    }
}

/// What a run of faces needs that is the same for all of them.
struct Constants<'a, const NL: usize, const NP: usize> {
    inv_dx: f64,
    kt_c: &'a [f64; NL],
    kt_cp: &'a [f64; NP],
}

/// The fluxes across `count` faces in a run: the face n lies between cells `first + n` and `first + n + to`,
/// and its fluxes go to `out[..][first + n]`. Worked `V`'s cells at a time, and the few left over one at a time.
fn faces<V: Pack, const P: usize, const NL: usize, const NP: usize>(
    cells: &Cells<NL, NP>,
    first: usize,
    to: usize,
    count: usize,
    k: &Constants<NL, NP>,
    out: &mut [Vec<f64>; P],
) {
    #[inline(always)]
    fn some<V: Pack, const P: usize, const NL: usize, const NP: usize>(
        cells: &Cells<NL, NP>,
        at: usize,
        to: usize,
        k: &Constants<NL, NP>,
        out: &mut [Vec<f64>; P],
    ) {
        let (liquids, particles) = face(
            &cells.side::<V>(at),
            &cells.side::<V>(at + to),
            V::c(k.inv_dx),
            k.kt_c,
            k.kt_cp,
        );
        for (i, f) in liquids.into_iter().enumerate() {
            f.store(&mut out[i][at..]);
        }
        for (p, f) in particles.into_iter().enumerate() {
            f.store(&mut out[NL + p][at..]);
        }
    }
    let mut n = 0;
    while n + V::CELLS <= count {
        some::<V, P, NL, NP>(cells, first + n, to, k, out);
        n += V::CELLS;
    }
    while n < count {
        some::<f64, P, NL, NP>(cells, first + n, to, k, out);
        n += 1;
    }
}

/// One tile's step: the new tile, the sum of its cells' energies per area, and that sum without signs. It reads
/// the old tile and two cells of its neighbours all round, found once, and writes nothing shared.
fn tile_step<const P: usize, const NL: usize, const NP: usize>(
    panel: &Panel<P>,
    k: usize,
    dt: f64,
    law: &impl Paste<NL, NP>,
) -> (Arc<Tile<P>>, f64, f64) {
    tile_step_in::<Best, P, NL, NP>(panel, k, dt, law)
}

/// `tile_step` with its faces worked in `V`. Every `V` gives the same bits.
pub(crate) fn tile_step_in<V: Pack, const P: usize, const NL: usize, const NP: usize>(
    panel: &Panel<P>,
    k: usize,
    dt: f64,
    law: &impl Paste<NL, NP>,
) -> (Arc<Tile<P>>, f64, f64) {
    let old = &panel.tiles()[k];
    if !old.wet() {
        // nothing diffuses into bare ground
        return (old.clone(), 0.0, 0.0);
    }
    let dx = panel.dx();
    let n = SIDE * SIDE;
    let (kt_c, kt_cp) = (law.kt_c(), law.kt_cp());
    // amounts with the halo; then each cell as its faces read it, one cell at a time (the paste is asked for
    // its rests and its mobilities cell by cell)
    let q: [Vec<f64>; P] = std::array::from_fn(|i| panel.gather(k, i, 2));
    let column = || vec![0.0; n];
    let mut cells = Cells::<NL, NP> {
        solution: column(),
        h: column(),
        within: std::array::from_fn(|_| column()),
        ln_within: std::array::from_fn(|_| column()),
        rest: std::array::from_fn(|_| column()),
        mobility: std::array::from_fn(|_| column()),
        of_all: std::array::from_fn(|_| column()),
        exchange: std::array::from_fn(|_| column()),
        mobility_p: std::array::from_fn(|_| column()),
    };
    // each cell's numbers go to a dozen rows at its index
    #[allow(clippy::needless_range_loop)]
    for at in 0..n {
        let (liquids, particles): ([f64; NL], [f64; NP]) = split(&std::array::from_fn::<f64, P, _>(|i| q[i][at]));
        let solution: f64 = liquids.iter().sum();
        if solution > 0.0 {
            // a cell without liquid stays as it was made: nothing at all
            let h = particles.iter().fold(solution, |h, p| h + p);
            let (rest, exchange) = (law.rest(&liquids), law.exchange(&particles, solution));
            let (mobility, mobility_p) = law.mobility(&liquids, &particles);
            cells.solution[at] = solution;
            cells.h[at] = h;
            for i in 0..NL {
                cells.within[i][at] = liquids[i] / solution;
                cells.rest[i][at] = rest[i];
                cells.mobility[i][at] = mobility[i];
            }
            for p in 0..NP {
                cells.of_all[p][at] = particles[p] / h;
                cells.exchange[p][at] = exchange[p];
                cells.mobility_p[p][at] = mobility_p[p];
            }
        }
    }
    // the shares' logarithms, several cells at a time (where a share is nothing its logarithm is never used)
    for i in 0..NL {
        let (mut at, shares, logs) = (0, &cells.within[i], &mut cells.ln_within[i]);
        while at + V::CELLS <= n {
            V::load(&shares[at..]).ln().store(&mut logs[at..]);
            at += V::CELLS;
        }
        while at < n {
            logs[at] = goo_law::real::ln(shares[at]);
            at += 1;
        }
    }
    // the fluxes across the faces to the east and to the south of each cell that the tile's own cells and their
    // neighbours touch
    let constants = Constants {
        inv_dx: 1.0 / dx,
        kt_c: &kt_c,
        kt_cp: &kt_cp,
    };
    let mut east: [Vec<f64>; P] = std::array::from_fn(|_| column());
    let mut south: [Vec<f64>; P] = std::array::from_fn(|_| column());
    for y in 1..SIDE - 1 {
        faces::<V, P, NL, NP>(&cells, y * SIDE, 1, SIDE - 1, &constants, &mut east);
    }
    for y in 0..SIDE - 1 {
        faces::<V, P, NL, NP>(&cells, y * SIDE + 1, SIDE, SIDE - 2, &constants, &mut south);
    }
    // no cell gives more of a substance than it holds: what each cell's outward fluxes are scaled by
    let mut give: [Vec<f64>; P] = std::array::from_fn(|_| vec![1.0; n]);
    for i in 0..P {
        let (east, south) = (&east[i], &south[i]);
        for y in 1..SIDE - 1 {
            for x in 1..SIDE - 1 {
                let at = y * SIDE + x;
                let out = ((east[at].max(0.0) + (-east[at - 1]).max(0.0)) + south[at].max(0.0))
                    + (-south[at - SIDE]).max(0.0);
                let may = may_give(q[i][at]);
                if out * dt / dx > may && out > 0.0 {
                    give[i][at] = may / (out * dt / dx);
                }
            }
        }
    }
    // what crosses a face in the step: its flux, scaled by the cell it leaves
    let across = |flux: &[Vec<f64>; P], at: usize, to: usize, i: usize| -> f64 {
        let f = flux[i][at];
        let f = if f > 0.0 {
            f * give[i][at]
        } else if f < 0.0 {
            f * give[i][to]
        } else {
            f
        };
        dt * f / dx
    };
    let mut new = vec![0.0; P * TILE * TILE];
    let (mut sum, mut size, mut wet) = (0.0, 0.0, false);
    for y in 0..TILE {
        for x in 0..TILE {
            let at = (y + 2) * SIDE + x + 2;
            let c: [f64; P] = std::array::from_fn(|i| {
                let v = q[i][at] + across(&east, at - 1, at, i);
                let v = v - across(&east, at, at + 1, i);
                let v = v + across(&south, at - SIDE, at, i);
                v - across(&south, at, at + SIDE, i)
            });
            for i in 0..P {
                new[i * TILE * TILE + y * TILE + x] = c[i];
            }
            if c.iter().sum::<f64>() > 0.0 {
                wet = true;
                let (liquids, particles) = split(&c);
                let e = law.energy(&liquids, &particles);
                sum += e;
                size += e.abs();
            }
        }
    }
    (Arc::new(Tile::new(new, wet)), sum, size)
}
