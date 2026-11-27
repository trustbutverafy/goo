//! The mixing free energy of a film's cell, whole: liquids and the particles in them. Per area, in J/m^2.
//!
//! Three parts, as goo's Python engine has them (its `_freeenergy.py` states the sources):
//!
//! ```text
//! (1) the liquids' solution, among the liquids alone                        crate::mixing::stored
//! (2) the particles' own entropy   kT sum_p c_p q_p ln(q_p / h)             h = everything in the cell
//! (3) their crowding in the liquid kT c_p q_p psi(x) - A_p q_p              x = q_p / (q_p + L), L = the liquids
//!       psi(x) = -4 a phim x - 4 phim (1 + a phim) ln(1 - x / phim),        a = 5/2 - 1 / phim
//!     up to the entry point x_e, where the liquid can no longer be held between the particles;
//!     past it, voids open and the term is -Pi_e L: the liquid's potential there is minus the entry pressure.
//! ```
//!
//! So the energy is two laws added: the liquids' (1), which knows nothing of the particles, and the particles'
//! (2) and (3), `particles`, which knows the liquids only by their sum. That split is what lets a particle move
//! without the liquids' mixing pushing it: the potential of exchanging particle for solution at a fixed thickness,
//! dF_P/dq_p - dF_P/dL, is the particles' law alone (the `particles_NP` kernels give its rest; goo-world's
//! diffusion reads them).
//!
//! `xe`, `a` (the linear term A_p) and `pie` (the entry pressure) belong to each population and are given.
//! Every logarithm is of a share or of one minus a fraction and is taken by the forms that keep their digits.
//! The curved form is only ever asked about fractions up to the entry point, so the side not taken is finite.

use crate::real::Real;

/// The particles' part of the stored energy, (2) and (3): `liquid` is the sum of the liquids.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn particles<R: Real, const NP: usize>(
    qp: &[R; NP],
    liquid: R,
    kt: R,
    cp: &[R; NP],
    phim: &[R; NP],
    xe: &[R; NP],
    a: &[R; NP],
    pie: &[R; NP],
) -> R {
    let mut all = liquid;
    for &q in qp {
        all = all + q;
    }
    let inv_all = R::c(1.0) / all;
    let mut f = R::c(0.0);
    for p in 0..NP {
        // (2) the population's share of everything; the rest summed directly, so that a trace keeps its digits
        let mut rest = liquid;
        for (o, &q) in qp.iter().enumerate() {
            if o != p {
                rest = rest + q;
            }
        }
        f = f + kt * cp[p] * qp[p] * qp[p].ln_share(rest, inv_all);
        // (3) crowding against the liquid
        let x = qp[p] / (qp[p] + liquid);
        let inside = xe[p] - x; // positive while the liquid still fills the gaps
        let xs = inside.if_positive(x, xe[p]);
        let aa = R::c(2.5) - R::c(1.0) / phim[p];
        let psi = R::c(0.0)
            - R::c(4.0) * aa * phim[p] * xs
            - R::c(4.0) * phim[p] * (R::c(1.0) + aa * phim[p]) * (xs / phim[p]).ln_1m();
        let curved = kt * cp[p] * qp[p] * psi - a[p] * qp[p];
        let straight = R::c(0.0) - pie[p] * liquid;
        f = f + inside.if_positive(curved, straight);
    }
    f
}

/// The stored energy. The one definition: the liquids' law and the particles'.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn stored<R: Real, const NL: usize, const NP: usize>(
    ql: &[R; NL],
    qp: &[R; NP],
    kt: R,
    cl: &[R; NL],
    b: &[[R; NL]; NL],
    cp: &[R; NP],
    phim: &[R; NP],
    xe: &[R; NP],
    a: &[R; NP],
    pie: &[R; NP],
) -> R {
    let mut liquid = ql[0];
    for &q in &ql[1..] {
        liquid = liquid + q;
    }
    crate::mixing::stored(ql, kt, cl, b) + particles(qp, liquid, kt, cp, phim, xe, a, pie)
}
