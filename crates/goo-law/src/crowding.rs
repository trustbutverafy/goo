//! A second law, to prove that a law may change form: the crowding of particles in a liquid.
//!
//! Hard spheres at volume fraction x resist being packed, without bound as x nears their packing limit `phim`
//! (the excess free energy goo's Python engine uses):
//!
//! ```text
//! psi(x) = -4 a phim x - 4 phim (1 + a phim) ln(1 - x / phim),      a = 5/2 - 1 / phim
//! ```
//!
//! Past an entry point `xe` the liquid can no longer be held between the particles: voids open, and the energy goes
//! on in a straight line with the slope it had there. So the law has two forms and a test between them.

use crate::real::Real;

fn psi<R: Real>(x: R, phim: R) -> R {
    let a = R::c(2.5) - R::c(1.0) / phim;
    R::c(0.0) - R::c(4.0) * a * phim * x - R::c(4.0) * phim * (R::c(1.0) + a * phim) * (R::c(1.0) - x / phim).ln()
}

fn slope<R: Real>(x: R, phim: R) -> R {
    let a = R::c(2.5) - R::c(1.0) / phim;
    R::c(4.0) * (R::c(1.0) + a * x) / (R::c(1.0) - x / phim)
}

/// The stored energy of crowding at fraction x. The one definition.
#[inline(always)]
pub fn stored<R: Real>(x: R, phim: R, xe: R) -> R {
    let inside = xe - x; // positive while the liquid still fills the gaps
                         // the curved form is only ever asked about fractions up to the entry point, where it is finite
    let curved = psi(inside.if_positive(x, xe), phim);
    let straight = psi(xe, phim) + slope(xe, phim) * (x - xe);
    inside.if_positive(curved, straight)
}
