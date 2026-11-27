//! A slab of paint, from its modes.
//!
//! In fluxes F (down) and G (up) over the diffuse streams, with t the optical depth,
//!
//! ```text
//! F' = -A F + B G,    G' = A G - B F
//! ```
//!
//! where A holds each stream's own loss and what is scattered between streams of the same sense, and B what is
//! scattered between streams of opposite sense. The sum s = F + G and the difference d = F - G obey s' = -X d and
//! d' = -Y s with X = A + B and Y = A - B, so s'' = X Y s: N modes, cosh and sinh of k t, with k^2 the eigenvalues
//! of X Y. With one stream k^2 = K (K + 2 S): Kubelka and Munk's slab.
//!
//! On the scale where fluxes are divided by sqrt(w mu), X and Y are symmetric and positive: P and Q here, each
//! 1 / mu on its diagonal less the scattering share times a sum over the phase function's odd moments (P) or even
//! ones (Q). With P = L L^T the eigenproblem is the symmetric one of L^T Q L = U k^2 U^T. A slab is the same from
//! both faces, so light arriving alike on both and light arriving opposite are two half problems:
//!
//! ```text
//! R + T = 2 (1 + Ce)^-1 - 1,    R - T = 2 (1 + Co)^-1 - 1,    C = H diag(f) H^T,    H = L^-T U
//! ```
//!
//! with f = k tanh(k tau / 2) for the first and k coth(k tau / 2) for the second. Both are finite at k = 0, so
//! paint that absorbs nothing is not a special case; and 1 + C is symmetric and positive, solved without
//! exchanges. The modes come from the paint's scattering alone; a thickness enters by N hyperbolic tangents.
//!
//! The beam, e^(-t / mu0) inside the slab, is scattered into the streams and nothing is scattered into it. Its
//! column is a particular solution in that exponential, one more solve in the same modes, and then the slab's own
//! R and T answer what the particular solution has at the two faces.
//!
//! The phase function is given by its moments; the forward peak that 2 N moments cannot hold is moved into the
//! unscattered light (Wiscombe's delta-M), which shortens the optical thickness and lowers the scattering share.
//!
//! Every loop has a fixed length and every choice is by `if_positive`: Jacobi's rotations are swept `SWEEPS`
//! times whatever the matrix (three or four are enough up to eight directions).

// small dense linear algebra: indices are its notation
#![allow(clippy::needless_range_loop)]

use crate::streams::legendres;
use crate::{abs, least, most, one, zero, Layer, Mat, Root, Streams};

/// How many times Jacobi's rotations go round.
pub const SWEEPS: usize = 6;

/// A paint as light meets it, at one wavelength: the share of what it takes from a beam that is scattered (the
/// rest is absorbed), the first L moments of its phase function (the first is 1, the second the mean cosine),
/// and the moment after those, which is the share of scattering taken as going straight on.
#[derive(Clone, Copy, Debug)]
pub struct Paint<R, const L: usize> {
    pub omega: R,
    pub chi: [R; L],
    pub forward: R,
}

impl<const L: usize> Paint<f64, L> {
    /// A paint scattering as Henyey and Greenstein's function of asymmetry g does.
    pub fn henyey_greenstein(omega: f64, g: f64) -> Self {
        let (chi, forward) = crate::streams::henyey_greenstein(g);
        Paint { omega, chi, forward }
    }
}

/// All of a slab that does not depend on its thickness or on the beam.
#[derive(Clone, Copy, Debug)]
pub struct Modes<R, const C: usize, const L: usize> {
    /// After delta-M: the share of the optical thickness that remains, the scattering share, the moments.
    kept: R,
    omega: R,
    chi: [R; L],
    /// P; its Cholesky factor (lower); the eigenvectors of L^T Q L and the modes' k; H = L^-T U.
    p: Mat<R, C>,
    l: Mat<R, C>,
    u: Mat<R, C>,
    k: [R; C],
    h: Mat<R, C>,
}

impl<R: Root, const C: usize, const L: usize> Modes<R, C, L> {
    /// Each mode's rate k, per unit of optical depth (after delta-M): the light in it falls as e^(-k t).
    pub fn rates(&self) -> &[R; C] {
        &self.k
    }
}

/// The lower factor of a symmetric positive n x n matrix: a = l l^T.
#[inline(always)]
fn cholesky<R: Root, const C: usize>(a: &Mat<R, C>, n: usize) -> Mat<R, C> {
    let mut l = [[zero::<R>(); C]; C];
    for j in 0..n {
        let d = (0..j).fold(a[j][j], |s, k| s - l[j][k] * l[j][k]);
        l[j][j] = d.sqrt();
        let inv = one::<R>() / l[j][j];
        for i in j + 1..n {
            l[i][j] = (0..j).fold(a[i][j], |s, k| s - l[i][k] * l[j][k]) * inv;
        }
    }
    l
}
/// l^-1 v.
#[inline(always)]
fn forward<R: Root, const C: usize>(l: &Mat<R, C>, v: &[R; C], n: usize) -> [R; C] {
    let mut y = [zero::<R>(); C];
    for i in 0..n {
        y[i] = (0..i).fold(v[i], |s, j| s - l[i][j] * y[j]) / l[i][i];
    }
    y
}
/// l^-T v.
#[inline(always)]
fn backward<R: Root, const C: usize>(l: &Mat<R, C>, v: &[R; C], n: usize) -> [R; C] {
    let mut y = [zero::<R>(); C];
    for i in (0..n).rev() {
        y[i] = (i + 1..n).fold(v[i], |s, j| s - l[j][i] * y[j]) / l[i][i];
    }
    y
}

/// The modes of a paint for these streams.
#[inline(always)]
pub fn modes<R: Root, const C: usize, const L: usize>(s: &Streams<C, L>, paint: &Paint<R, L>) -> Modes<R, C, L> {
    let n = C - 1;
    // delta-M
    let f = paint.forward;
    let kept = one::<R>() - paint.omega * f;
    let omega = (one::<R>() - f) * paint.omega / kept;
    let chi: [R; L] = std::array::from_fn(|l| (paint.chi[l] - f) / (one::<R>() - f));
    // P from the odd moments, Q from the even
    let (mut p, mut q) = ([[zero::<R>(); C]; C], [[zero::<R>(); C]; C]);
    for i in 0..n {
        for j in 0..n {
            let (mut odd, mut even) = (zero::<R>(), zero::<R>());
            for l in 0..L {
                let term = chi[l] * R::c(s.basis[l][i] * s.basis[l][j]);
                if l % 2 == 1 {
                    odd = odd + term;
                } else {
                    even = even + term;
                }
            }
            let unit = R::c(if i == j { 1.0 / s.mu[i] } else { 0.0 });
            p[i][j] = unit - omega * odd;
            q[i][j] = unit - omega * even;
        }
    }
    let l = cholesky(&p, n);
    // S = L^T Q L
    let mut sym = [[zero::<R>(); C]; C];
    for i in 0..n {
        for j in 0..n {
            let mut v = zero::<R>();
            for a in i..n {
                for b in j..n {
                    v = v + l[a][i] * q[a][b] * l[b][j];
                }
            }
            sym[i][j] = v;
        }
    }
    // its eigenvalues and vectors, by Jacobi's rotations, swept a fixed number of times
    let mut u: Mat<R, C> =
        std::array::from_fn(|i| std::array::from_fn(|j| if i == j && i < n { one() } else { zero() }));
    for _ in 0..SWEEPS {
        for a in 0..n {
            for b in a + 1..n {
                let off = sym[a][b];
                let theta = (sym[b][b] - sym[a][a]) / (R::c(2.0) * off);
                let t = theta.if_positive(one::<R>(), R::c(-1.0)) / (abs(theta) + (theta * theta + one::<R>()).sqrt());
                // nothing to turn where the two are already apart
                let t = abs(off).if_positive(t, zero());
                let c = one::<R>() / (t * t + one::<R>()).sqrt();
                let sn = t * c;
                for k in 0..n {
                    let (x, y) = (sym[k][a], sym[k][b]);
                    sym[k][a] = c * x - sn * y;
                    sym[k][b] = sn * x + c * y;
                }
                for k in 0..n {
                    let (x, y) = (sym[a][k], sym[b][k]);
                    sym[a][k] = c * x - sn * y;
                    sym[b][k] = sn * x + c * y;
                }
                for k in 0..n {
                    let (x, y) = (u[k][a], u[k][b]);
                    u[k][a] = c * x - sn * y;
                    u[k][b] = sn * x + c * y;
                }
            }
        }
    }
    let k: [R; C] = std::array::from_fn(|e| if e < n { most(sym[e][e], zero()).sqrt() } else { zero() });
    // H = L^-T U, column by column
    let mut h = [[zero::<R>(); C]; C];
    for e in 0..n {
        let column: [R; C] = std::array::from_fn(|i| u[i][e]);
        let solved = backward(&l, &column, n);
        for i in 0..n {
            h[i][e] = solved[i];
        }
    }
    Modes {
        kept,
        omega,
        chi,
        p,
        l,
        u,
        k,
        h,
    }
}

/// 2 (1 + H diag(f) H^T)^-1 - 1 on the n streams.
#[inline(always)]
fn half<R: Root, const C: usize>(h: &Mat<R, C>, f: &[R; C], n: usize) -> Mat<R, C> {
    let mut a = [[zero::<R>(); C]; C];
    for i in 0..n {
        for j in 0..n {
            let mut v = if i == j { one::<R>() } else { zero::<R>() };
            for e in 0..n {
                v = v + h[i][e] * f[e] * h[j][e];
            }
            a[i][j] = v;
        }
    }
    let l = cholesky(&a, n);
    let mut out = [[zero::<R>(); C]; C];
    for c in 0..n {
        let mut unit = [zero::<R>(); C];
        unit[c] = one();
        let column = backward(&l, &forward(&l, &unit, n), n);
        for i in 0..n {
            out[i][c] = R::c(2.0) * column[i] - unit[i];
        }
    }
    out
}

/// The slab of optical thickness `tau` (as a beam meets it, before delta-M) of a paint with these modes, with a
/// beam inside it at cosine `mu0`. A slab of no thickness is the layer that is not there.
#[inline(always)]
pub fn slab<R: Root, const C: usize, const L: usize>(
    s: &Streams<C, L>,
    m: &Modes<R, C, L>,
    tau: R,
    mu0: R,
) -> Layer<R, C> {
    let n = C - 1;
    let tau = m.kept * tau;
    // somewhere to do the arithmetic where there is no slab; the result is not taken from there
    let thick = tau.if_positive(tau, one());
    let (mut even, mut odd) = ([zero::<R>(); C], [zero::<R>(); C]);
    for e in 0..n {
        let k = m.k[e];
        let x = R::c(0.5) * k * thick;
        let x2 = x * x;
        // tanh x: by its series below 0.02, where 1 - e^(-2x) would lose digits
        let small = x * (one::<R>() + x2 * (R::c(-1.0 / 3.0) + x2 * (R::c(2.0 / 15.0) + x2 * R::c(-17.0 / 315.0))));
        let fall = (zero::<R>() - least(R::c(2.0) * x, R::c(700.0))).exp();
        let near = R::c(0.02) - x;
        let tanh = near.if_positive(small, (one::<R>() - fall) / (one::<R>() + fall));
        even[e] = k * tanh;
        // k coth x = (2 / tau) x coth x, which is 2 / tau at k = 0
        let x_coth = one::<R>() + x2 * (R::c(1.0 / 3.0) + x2 * (R::c(-1.0 / 45.0) + x2 * R::c(2.0 / 945.0)));
        odd[e] = near.if_positive(R::c(2.0) / thick * x_coth, k / tanh);
    }
    let (alike, opposite) = (half(&m.h, &even, n), half(&m.h, &odd, n));
    let (mut r, mut t) = ([[zero::<R>(); C]; C], [[zero::<R>(); C]; C]);
    for i in 0..n {
        for j in 0..n {
            let back = R::c(s.root[i] / s.root[j]);
            r[i][j] = R::c(0.5) * (alike[i][j] + opposite[i][j]) * back;
            t[i][j] = R::c(0.5) * (alike[i][j] - opposite[i][j]) * back;
        }
    }
    // the beam: what it feeds the streams going on and coming back, as their sum and difference
    let inv = one::<R>() / mu0;
    let at: [R; L] = legendres(mu0);
    let (mut sum, mut dif) = ([zero::<R>(); C], [zero::<R>(); C]);
    for i in 0..n {
        for l in 0..L {
            let term = m.chi[l] * at[l] * R::c((2 * l + 1) as f64).sqrt() * R::c(s.basis[l][i]);
            if l % 2 == 0 {
                sum[i] = sum[i] + term;
            } else {
                dif[i] = dif[i] + term;
            }
        }
        sum[i] = sum[i] * m.omega * inv;
        dif[i] = dif[i] * m.omega * inv;
    }
    let rhs: [R; C] = std::array::from_fn(|i| {
        if i < n {
            (0..n).fold(dif[i] * inv, |v, j| v + m.p[i][j] * sum[j])
        } else {
            zero()
        }
    });
    let y = forward(&m.l, &rhs, n);
    let mut z = [zero::<R>(); C];
    for e in 0..n {
        let projected = (0..n).fold(zero::<R>(), |v, i| v + m.u[i][e] * y[i]);
        // a beam whose direction falls on a mode would divide by nothing: it is taken a hair off the mode
        let apart = m.k[e] * m.k[e] - inv * inv;
        let hair = R::c(1e-12) * inv * inv;
        z[e] = projected / (abs(apart) - hair).if_positive(apart, hair);
    }
    let turned: [R; C] = std::array::from_fn(|i| {
        if i < n {
            (0..n).fold(zero::<R>(), |v, e| v + m.u[i][e] * z[e])
        } else {
            zero()
        }
    });
    let sigma: [R; C] = std::array::from_fn(|i| {
        if i < n {
            (0..=i).fold(zero::<R>(), |v, j| v + m.l[i][j] * turned[j])
        } else {
            zero()
        }
    });
    let delta = backward(
        &m.l,
        &forward(&m.l, &std::array::from_fn(|i| sigma[i] * inv + dif[i]), n),
        n,
    );
    let through = (zero::<R>() - least(tau * inv, R::c(700.0))).exp();
    let down: [R; C] = std::array::from_fn(|i| R::c(0.5 * s.root[i]) * (sigma[i] + delta[i]));
    let up: [R; C] = std::array::from_fn(|i| R::c(0.5 * s.root[i]) * (sigma[i] - delta[i]));
    for i in 0..n {
        let (mut back, mut on) = (zero::<R>(), zero::<R>());
        for j in 0..n {
            back = back + r[i][j] * down[j] + t[i][j] * through * up[j];
            on = on + t[i][j] * down[j] + r[i][j] * through * up[j];
        }
        r[i][n] = up[i] - back;
        t[i][n] = through * down[i] - on;
    }
    t[n][n] = through;
    // where there is no slab, nothing: everything passes
    for i in 0..C {
        for j in 0..C {
            r[i][j] = tau.if_positive(r[i][j], zero());
            t[i][j] = tau.if_positive(t[i][j], if i == j { one() } else { zero() });
        }
    }
    Layer::alike(r, t)
}
