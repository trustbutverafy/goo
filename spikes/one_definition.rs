//! Spike 1 of the position: ONE DEFINITION. Throwaway; it answers a question with numbers and decides nothing else.
//! SUPERSEDED 2026-11-16 by `crates/goo-law`, which carries the idea through: the law run on symbols writes its own
//! kernels, at hand-written speed. Kept as the record of the first measurement.
//!
//! Question: if a substance's stored energy is written once, generic over the number type, can the compiler make the
//! potentials (its gradient) and the curvature applied to a direction (a Hessian-vector product) from it, in lanes,
//! with the same bits as the scalar build, at a cost near a derivative written by hand?
//!
//! The energy is the liquids' part of goo's mixing free energy (Flory-Huggins with a pair interaction):
//!     f(q) = kT sum_i c_i q_i ln(q_i / h) + (1/2) q.Bq / h,   h = sum_i q_i
//! It is not the whole of goo's mixing model (no particle excess), so times here are compared with each other, and
//! only loosely with the numba kernel's 180 ns a cell for the full model.
//!
//! RESULT (2026-11-16, Intel i9-9880H, one thread, 786,432 cells, built for this CPU; rustc 1.95.0, and 1.99.1 in brackets):
//!   potentials by hand, four cells at a time            14.4 ns a cell
//!   potentials derived from the definition, four cells   35.1 (27.6): 2.4 (1.9) times the hand-written
//!   curvature x direction, nested derivation            135 (107): it does not vectorise
//!   curvature x direction, as one directional derivative of the hand-written potentials   43.2
//!   derived and hand-written potentials agree to 7.6e-15; one cell and four cells give the same bits; so do the
//!   baseline and native builds, and both compilers.
//! READING: the definition is exact and deterministic as the source of truth and as a test of any faster form. As the
//! hot path it costs about twice a hand-written gradient at three substances, and forward derivation grows with the
//! number of substances. Lanes were not the obstacle. Cheapest honest arrangement found: potentials written (or
//! generated) once, tested against the derived ones; curvature taken from the potentials by one directional derivative.
//! Not measured: more substances, a generated gradient, the particle part of goo's real mixing energy.
use std::hint::black_box;
use std::ops::{Add, Div, Mul, Sub};
use std::time::Instant;

// ------------------------------------------------------------------ the number types the one definition is compiled for
trait Real: Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self> {
    fn c(x: f64) -> Self;
    fn ln(self) -> Self;
}

/// Our own logarithm: + - * / and bit moves only, so the same bits on every machine (positive, finite, normal x).
#[inline(always)]
fn own_ln(x: f64) -> f64 {
    const LG: [f64; 7] = [6.666666666666735130e-01, 3.999999999940941908e-01, 2.857142874366239149e-01,
        2.222219843214978396e-01, 1.818357216161805012e-01, 1.531383769920937332e-01, 1.479819860511658591e-01];
    let bits = x.to_bits();
    let mut hx = (bits >> 32) as u32;
    hx = hx.wrapping_add(0x3ff0_0000 - 0x3fe6_a09e);
    let k = ((hx >> 20) as i32 - 0x3ff) as f64;
    hx = (hx & 0x000f_ffff) + 0x3fe6_a09e;
    let f = f64::from_bits(((hx as u64) << 32) | (bits & 0xffff_ffff)) - 1.0;
    let (hfsq, s) = (0.5 * f * f, f / (2.0 + f));
    let z = s * s;
    let w = z * z;
    let r = z * (LG[0] + w * (LG[2] + w * (LG[4] + w * LG[6]))) + w * (LG[1] + w * (LG[3] + w * LG[5]));
    k * 6.93147180369123816490e-01 - ((hfsq - (s * (hfsq + r) + k * 1.90821492927058770002e-10)) - f)
}

impl Real for f64 {
    #[inline(always)] fn c(x: f64) -> f64 { x }
    #[inline(always)] fn ln(self) -> f64 { own_ln(self) }
}

/// Four cells at once: plain arrays, element by element. No intrinsics; the compiler turns these into vector code.
#[derive(Copy, Clone)]
struct L4([f64; 4]);
macro_rules! lane_op { ($tr:ident, $f:ident, $op:tt) => { impl $tr for L4 { type Output = L4;
    #[inline(always)] fn $f(self, o: L4) -> L4 { L4([self.0[0] $op o.0[0], self.0[1] $op o.0[1], self.0[2] $op o.0[2], self.0[3] $op o.0[3]]) } } } }
lane_op!(Add, add, +); lane_op!(Sub, sub, -); lane_op!(Mul, mul, *); lane_op!(Div, div, /);
impl Real for L4 {
    #[inline(always)] fn c(x: f64) -> L4 { L4([x; 4]) }
    #[inline(always)] fn ln(self) -> L4 { L4([own_ln(self.0[0]), own_ln(self.0[1]), own_ln(self.0[2]), own_ln(self.0[3])]) }
}

/// A value and its derivative along one direction.
#[derive(Copy, Clone)]
struct D1<T>(T, T);
impl<T: Real> Add for D1<T> { type Output = Self; #[inline(always)] fn add(self, o: Self) -> Self { D1(self.0 + o.0, self.1 + o.1) } }
impl<T: Real> Sub for D1<T> { type Output = Self; #[inline(always)] fn sub(self, o: Self) -> Self { D1(self.0 - o.0, self.1 - o.1) } }
impl<T: Real> Mul for D1<T> { type Output = Self; #[inline(always)] fn mul(self, o: Self) -> Self { D1(self.0 * o.0, self.1 * o.0 + self.0 * o.1) } }
impl<T: Real> Div for D1<T> { type Output = Self; #[inline(always)] fn div(self, o: Self) -> Self { let v = self.0 / o.0; let r = T::c(1.0) / o.0; D1(v, (self.1 - v * o.1) * r) } }
impl<T: Real> Real for D1<T> {
    #[inline(always)] fn c(x: f64) -> Self { D1(T::c(x), T::c(0.0)) }
    #[inline(always)] fn ln(self) -> Self { let r = T::c(1.0) / self.0; D1(self.0.ln(), self.1 * r) }
}

/// A value and its derivative with respect to each of S inputs: the gradient in one pass.
#[derive(Copy, Clone)]
struct DN<T, const S: usize>(T, [T; S]);
impl<T: Real, const S: usize> Add for DN<T, S> { type Output = Self; #[inline(always)] fn add(self, o: Self) -> Self { let mut d = self.1; for i in 0..S { d[i] = d[i] + o.1[i]; } DN(self.0 + o.0, d) } }
impl<T: Real, const S: usize> Sub for DN<T, S> { type Output = Self; #[inline(always)] fn sub(self, o: Self) -> Self { let mut d = self.1; for i in 0..S { d[i] = d[i] - o.1[i]; } DN(self.0 - o.0, d) } }
impl<T: Real, const S: usize> Mul for DN<T, S> { type Output = Self; #[inline(always)] fn mul(self, o: Self) -> Self { let mut d = self.1; for i in 0..S { d[i] = self.1[i] * o.0 + self.0 * o.1[i]; } DN(self.0 * o.0, d) } }
impl<T: Real, const S: usize> Div for DN<T, S> { type Output = Self; #[inline(always)] fn div(self, o: Self) -> Self { let v = self.0 / o.0; let r = T::c(1.0) / o.0; let mut d = self.1; for i in 0..S { d[i] = (self.1[i] - v * o.1[i]) * r; } DN(v, d) } }
impl<T: Real, const S: usize> Real for DN<T, S> {
    #[inline(always)] fn c(x: f64) -> Self { DN(T::c(x), [T::c(0.0); S]) }
    #[inline(always)] fn ln(self) -> Self { let r = T::c(1.0) / self.0; let mut d = self.1; for i in 0..S { d[i] = self.1[i] * r; } DN(self.0.ln(), d) }
}

// ------------------------------------------------------------------ the one definition
const S: usize = 3;
struct Law { kt: f64, c: [f64; S], b: [[f64; S]; S] }

#[inline(always)]
fn stored<R: Real>(q: &[R; S], p: &Law) -> R {
    let mut h = q[0];
    for i in 1..S { h = h + q[i]; }
    let (mut ent, mut inter) = (R::c(0.0), R::c(0.0));
    for i in 0..S {
        ent = ent + R::c(p.c[i]) * q[i] * (q[i] / h).ln();
        let mut bq = R::c(0.0);
        for j in 0..S { bq = bq + R::c(p.b[i][j]) * q[j]; }
        inter = inter + q[i] * bq;
    }
    R::c(p.kt) * ent + R::c(0.5) * inter / h
}

/// The same potentials, derived and written by hand, as the Python does today (generic, so it too can run in lanes).
#[inline(always)]
fn potentials_by_hand<R: Real>(q: &[R; S], p: &Law) -> [R; S] {
    let h = q[0] + q[1] + q[2];
    let (mut cq, mut qbq, mut bq) = (R::c(0.0), R::c(0.0), [R::c(0.0); S]);
    for i in 0..S { cq = cq + R::c(p.c[i]) * q[i]; for j in 0..S { bq[i] = bq[i] + R::c(p.b[i][j]) * q[j]; } qbq = qbq + q[i] * bq[i]; }
    let mut mu = [R::c(0.0); S];
    for i in 0..S { mu[i] = R::c(p.kt) * (R::c(p.c[i]) * ((q[i] / h).ln() + R::c(1.0)) - cq / h) + bq[i] / h - R::c(0.5) * qbq / (h * h); }
    mu
}

// ------------------------------------------------------------------ measuring
const N: usize = 1024 * 768;
type Planes = [Vec<f64>; S];
fn planes(f: impl Fn(usize, usize) -> f64) -> Planes { std::array::from_fn(|i| (0..N).map(|n| f(i, n)).collect()) }
fn best(mut f: impl FnMut()) -> f64 { let mut b = f64::INFINITY; for _ in 0..9 { let t = Instant::now(); f(); b = b.min(t.elapsed().as_secs_f64()); } b / N as f64 * 1e9 }
fn digest(p: &Planes) -> u64 { let mut h: u64 = 0xcbf2_9ce4_8422_2325; for v in p { for x in v { for b in x.to_bits().to_le_bytes() { h ^= b as u64; h = h.wrapping_mul(0x0000_0100_0000_01b3); } } } h }
fn cell(q: &Planes, n: usize) -> [f64; S] { [q[0][n], q[1][n], q[2][n]] }
fn lanes(q: &Planes, n: usize) -> [L4; S] { std::array::from_fn(|i| L4([q[i][n], q[i][n + 1], q[i][n + 2], q[i][n + 3]])) }

fn main() {
    let law = Law { kt: 4.05e-21, c: [3.3e28, 1.0e25, 5.0e27], b: [[0.0, 4.0e7, 9.0e7], [4.0e7, 0.0, 2.0e7], [9.0e7, 2.0e7, 0.0]] };
    let frac = [0.60, 0.05, 0.35];
    let q = planes(|i, n| 30e-6 * (1.0 + 0.3 * ((n as f64) * 0.618_033_988_749_895).fract()) * frac[i] * (1.0 + 0.1 * (((n * (i + 2)) as f64) * 0.414_213_562_373_095).fract()));
    let v = planes(|i, n| 1e-9 * (0.5 - (((n + 7 * i) as f64) * 0.732_050_807_568_877).fract()));
    let (mut a, mut b, mut c) = (planes(|_, _| 0.0), planes(|_, _| 0.0), planes(|_, _| 0.0));
    let mut val = vec![0.0; N];

    // the value
    let t_val_s = best(|| { let q = black_box(&q); for n in 0..N { val[n] = stored(&cell(q, n), &law); } black_box(&val); });
    let t_val_l = best(|| { let q = black_box(&q); for n in (0..N).step_by(4) { let r: L4 = stored(&lanes(q, n), &law); val[n..n + 4].copy_from_slice(&r.0); } black_box(&val); });
    // the potentials: by hand, from the definition one cell at a time, from the definition four cells at a time
    let t_hand = best(|| { let q = black_box(&q); for n in 0..N { let m = potentials_by_hand(&cell(q, n), &law); for i in 0..S { a[i][n] = m[i]; } } black_box(&a); });
    let mut a4 = planes(|_, _| 0.0);
    let t_hand_l = best(|| { let q = black_box(&q); for n in (0..N).step_by(4) { let m = potentials_by_hand(&lanes(q, n), &law); for i in 0..S { a4[i][n..n + 4].copy_from_slice(&m[i].0); } } black_box(&a4); });
    let seed1 = |x: [f64; S]| -> [DN<f64, S>; S] { std::array::from_fn(|i| DN(x[i], std::array::from_fn(|j| if i == j { 1.0 } else { 0.0 }))) };
    let t_dual_s = best(|| { let q = black_box(&q); for n in 0..N { let r = stored(&seed1(cell(q, n)), &law); for i in 0..S { b[i][n] = r.1[i]; } } black_box(&b); });
    let seed4 = |x: [L4; S]| -> [DN<L4, S>; S] { std::array::from_fn(|i| DN(x[i], std::array::from_fn(|j| L4([if i == j { 1.0 } else { 0.0 }; 4])))) };
    let t_dual_l = best(|| { let q = black_box(&q); for n in (0..N).step_by(4) { let r = stored(&seed4(lanes(q, n)), &law); for i in 0..S { c[i][n..n + 4].copy_from_slice(&r.1[i].0); } } black_box(&c); });
    let (d_hand, d_s, d_l) = (digest(&a), digest(&b), digest(&c));
    let mut worst = 0.0f64;
    for i in 0..S { for n in 0..N { worst = worst.max(((a[i][n] - b[i][n]) / a[i][n]).abs()); } }

    // the curvature applied to a direction: second derivatives by nesting the same types
    let (mut hs, mut hl) = (planes(|_, _| 0.0), planes(|_, _| 0.0));
    let t_hvp_s = best(|| { let (q, v) = (black_box(&q), black_box(&v)); for n in 0..N {
        let x: [DN<D1<f64>, S>; S] = std::array::from_fn(|i| DN(D1(q[i][n], v[i][n]), std::array::from_fn(|j| D1(if i == j { 1.0 } else { 0.0 }, 0.0))));
        let r = stored(&x, &law); for i in 0..S { hs[i][n] = r.1[i].1; } } black_box(&hs); });
    let t_hvp_l = best(|| { let (q, v) = (black_box(&q), black_box(&v)); for n in (0..N).step_by(4) {
        let (ql, vl) = (lanes(q, n), lanes(v, n));
        let x: [DN<D1<L4>, S>; S] = std::array::from_fn(|i| DN(D1(ql[i], vl[i]), std::array::from_fn(|j| D1(L4([if i == j { 1.0 } else { 0.0 }; 4]), L4([0.0; 4])))));
        let r = stored(&x, &law); for i in 0..S { hl[i][n..n + 4].copy_from_slice(&r.1[i].1 .0); } } black_box(&hl); });
    // a cheaper route to the curvature: one directional derivative of the potentials themselves
    let mut hh = planes(|_, _| 0.0);
    let t_hvp_h = best(|| { let (q, v) = (black_box(&q), black_box(&v)); for n in (0..N).step_by(4) {
        let (ql, vl) = (lanes(q, n), lanes(v, n));
        let x: [D1<L4>; S] = std::array::from_fn(|i| D1(ql[i], vl[i]));
        let m = potentials_by_hand(&x, &law); for i in 0..S { hh[i][n..n + 4].copy_from_slice(&m[i].1 .0); } } black_box(&hh); });
    let mut hv_diff = 0.0f64;
    for i in 0..S { for n in 0..N { hv_diff = hv_diff.max(((hh[i][n] - hl[i][n]) / hl[i][n]).abs()); } }
    // check the curvature against a difference of the hand-written potentials (cell 12345)
    let n = 12345; let (q0, d): ([f64; S], [f64; S]) = (cell(&q, n), cell(&v, n));
    let e = 1e-4; let qp: [f64; S] = std::array::from_fn(|i| q0[i] + e * d[i]); let qm: [f64; S] = std::array::from_fn(|i| q0[i] - e * d[i]);
    let (mp, mm) = (potentials_by_hand(&qp, &law), potentials_by_hand(&qm, &law));
    let fd_err = (0..S).map(|i| (((mp[i] - mm[i]) / (2.0 * e) - hs[i][n]) / hs[i][n]).abs()).fold(0.0, f64::max);

    println!("one definition, {} cells, {} substances; ns per cell, best of 9", N, S);
    println!("  value            one cell at a time {:6.2} | four at a time {:6.2} ({:.1}x)", t_val_s, t_val_l, t_val_s / t_val_l);
    println!("  potentials       by hand: one cell {:6.2}, four cells {:6.2} | from the definition: one cell {:6.2}, four cells {:6.2}", t_hand, t_hand_l, t_dual_s, t_dual_l);
    println!("                   derived costs {:.2}x the hand-written, four cells at a time; by-hand bits one == four? {}", t_dual_l / t_hand_l, digest(&a) == digest(&a4));
    println!("  curvature x dir  from the definition, one cell {:6.2} | four cells {:6.2} ({:.1}x)", t_hvp_s, t_hvp_l, t_hvp_s / t_hvp_l);
    println!("  curvature x dir  as one directional derivative of the potentials, four cells {:6.2} (agrees with the nested route to {:.1e})", t_hvp_h, hv_diff);
    println!("  derived against hand-written potentials: worst relative difference {:.1e}", worst);
    println!("  derived curvature against a difference of hand-written potentials: {:.1e} relative", fd_err);
    println!("  bits: one cell at a time == four at a time? potentials {} | curvature {}", d_s == d_l, digest(&hs) == digest(&hl));
    println!("  digests: by hand {:016x} | derived {:016x} | curvature {:016x}", d_hand, d_s, digest(&hs));
}
