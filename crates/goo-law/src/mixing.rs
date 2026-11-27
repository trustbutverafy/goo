//! The law this crate proves itself on: the liquids' part of goo's mixing free energy, per area of film.
//!
//! ```text
//! f(q) = kT sum_i c_i q_i ln(q_i / h)  +  (1/2) q . B q / h,        h = sum_i q_i
//! ```
//!
//! q_i is the amount of substance i in the cell (m), c_i its molecules per volume, B the pair interaction
//! (J/m^3, symmetric). Flory-Huggins entropy plus a regular-solution interaction. It is the definition; the
//! kernels in `crate::kernels` are written from it by `crate::write`.
//!
//! The logarithm is taken by `Real::ln_share`, not as `(q_i / h).ln()`: where a substance is nearly alone its
//! share is near 1, and the plain form keeps only as many digits as the share has of distance from 1 (with a trace
//! of 1e-9 of anything else, seven of sixteen are rounding). The Python engine has that weakness. Measured in
//! `tests::the_logarithm_of_a_share_keeps_its_digits`.

use crate::real::Real;

/// The stored energy. The one definition.
#[inline(always)]
pub fn stored<R: Real, const P: usize>(q: &[R; P], kt: R, c: &[R; P], b: &[[R; P]; P]) -> R {
    let mut h = q[0];
    for &qi in &q[1..] {
        h = h + qi;
    }
    let inv = R::c(1.0) / h;
    let (mut entropy, mut pairs) = (R::c(0.0), R::c(0.0));
    for i in 0..P {
        let mut rest = R::c(0.0);
        for (j, &qj) in q.iter().enumerate() {
            if j != i {
                rest = rest + qj;
            }
        }
        entropy = entropy + c[i] * q[i] * q[i].ln_share(rest, inv);
        let mut bq = R::c(0.0);
        for j in 0..P {
            bq = bq + b[i][j] * q[j];
        }
        pairs = pairs + q[i] * bq;
    }
    kt * entropy + R::c(0.5) * pairs * inv
}

/// The potentials, derived on paper and written by hand, the way the Python engine does it. Kept as the measure
/// of what a careful person writes: a kernel written by the machine should cost no more.
#[inline(always)]
pub fn potentials_by_hand<R: Real, const P: usize>(q: &[R; P], kt: R, c: &[R; P], b: &[[R; P]; P]) -> [R; P] {
    let mut h = q[0];
    for &qi in &q[1..] {
        h = h + qi;
    }
    let (mut cq, mut qbq, mut bq) = (R::c(0.0), R::c(0.0), [R::c(0.0); P]);
    for i in 0..P {
        cq = cq + c[i] * q[i];
        for j in 0..P {
            bq[i] = bq[i] + b[i][j] * q[j];
        }
        qbq = qbq + q[i] * bq[i];
    }
    let (cq_h, qbq_hh) = (cq / h, R::c(0.5) * qbq / (h * h));
    std::array::from_fn(|i| kt * (c[i] * ((q[i] / h).ln() + R::c(1.0)) - cq_h) + bq[i] / h - qbq_hh)
}
