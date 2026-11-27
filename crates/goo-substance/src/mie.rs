//! Light scattered by a sphere (Mie), with goo's own sine and cosine so that the bits are the same on every
//! machine.
//!
//! The sphere has complex index m relative to what surrounds it and size x = pi d n / lambda (n the index of what
//! surrounds it). Bohren and Huffman's recurrences give the coefficients a_n and b_n: the logarithmic derivative
//! D_n(m x) downward from far above the last term, the Riccati-Bessel functions upward. From them the
//! efficiencies Q_ext and Q_sca, the mean cosine g, and, by the two amplitude functions on Gauss and Legendre's
//! angles, the moments of the scattering pattern, which is what several diffuse directions need of it:
//! chi_l = the mean of P_l(cos angle) over the scattered light, so chi_0 = 1 and chi_1 = g.

// recurrences over n: indices are their notation
#![allow(clippy::needless_range_loop)]

use std::ops::{Add, Div, Mul, Sub};
use std::sync::OnceLock;

/// sin x and cos x for x from 0 to a few thousand: x less the nearest multiple of pi/2, taken off in three
/// pieces (fdlibm's constants, public domain), then fdlibm's two polynomials. Operations IEEE 754 fixes, so the
/// same bits everywhere; within a unit in the last place of the system's.
#[allow(clippy::excessive_precision)] // the published constants, digit for digit
pub fn sin_cos(x: f64) -> (f64, f64) {
    let k = (x * std::f64::consts::FRAC_2_PI + 0.5).floor();
    let r = ((x - k * 1.57079632673412561417e+00) - k * 6.07710050630396597660e-11) - k * 2.02226624879595063154e-21;
    let z = r * r;
    let sin = r + r
        * z
        * (-1.66666666666666324348e-01
            + z * (8.33333333332248946124e-03
                + z * (-1.98412698298579493134e-04
                    + z * (2.75573137070700676789e-06
                        + z * (-2.50507602534068634195e-08 + z * 1.58969099521155010221e-10)))));
    let cos = 1.0 - 0.5 * z
        + z * z
            * (4.16666666666666019037e-02
                + z * (-1.38888888888741095749e-03
                    + z * (2.48015872894767294178e-05
                        + z * (-2.75573143513906633035e-07
                            + z * (2.08757232129817482790e-09 + z * -1.13596475577881948265e-11)))));
    match (k as i64).rem_euclid(4) {
        0 => (sin, cos),
        1 => (cos, -sin),
        2 => (-sin, -cos),
        _ => (-cos, sin),
    }
}

/// A complex number.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Complex {
    pub re: f64,
    pub im: f64,
}
pub const fn complex(re: f64, im: f64) -> Complex {
    Complex { re, im }
}
impl Complex {
    pub fn norm2(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
    fn scale(self, k: f64) -> Complex {
        complex(self.re * k, self.im * k)
    }
}
impl Add for Complex {
    type Output = Complex;
    fn add(self, o: Complex) -> Complex {
        complex(self.re + o.re, self.im + o.im)
    }
}
impl Sub for Complex {
    type Output = Complex;
    fn sub(self, o: Complex) -> Complex {
        complex(self.re - o.re, self.im - o.im)
    }
}
impl Mul for Complex {
    type Output = Complex;
    fn mul(self, o: Complex) -> Complex {
        complex(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
    }
}
impl Div for Complex {
    type Output = Complex;
    fn div(self, o: Complex) -> Complex {
        let d = 1.0 / o.norm2();
        complex(
            (self.re * o.re + self.im * o.im) * d,
            (self.im * o.re - self.re * o.im) * d,
        )
    }
}

/// The roots of a polynomial given by `value` on (lo, hi), each bracketed on a grid of `cuts` and bisected to the
/// last bit: plain arithmetic, the same bits everywhere.
pub(crate) fn roots(value: impl Fn(f64) -> f64, lo: f64, hi: f64, cuts: usize) -> Vec<f64> {
    let mut found = Vec::new();
    for c in 0..cuts {
        let (mut a, mut b) = (
            lo + (hi - lo) * c as f64 / cuts as f64,
            lo + (hi - lo) * (c + 1) as f64 / cuts as f64,
        );
        if (value(a) > 0.0) == (value(b) > 0.0) {
            continue;
        }
        let rising = value(b) > 0.0;
        for _ in 0..80 {
            let mid = 0.5 * (a + b);
            if (value(mid) > 0.0) == rising {
                b = mid;
            } else {
                a = mid;
            }
        }
        found.push(0.5 * (a + b));
    }
    found
}

/// Gauss and Legendre's n points and weights on (-1, 1).
pub fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    let poly = |x: f64| -> (f64, f64) {
        let (mut p0, mut p1) = (1.0, x);
        for l in 2..=n {
            let p2 = ((2 * l - 1) as f64 * x * p1 - (l - 1) as f64 * p0) / l as f64;
            p0 = p1;
            p1 = p2;
        }
        (p1, n as f64 * (x * p1 - p0) / (x * x - 1.0))
    };
    let x = roots(|x| poly(x).0, -1.0, 1.0, 64 * n);
    assert_eq!(x.len(), n, "every point was found");
    let w = x.iter().map(|x| 2.0 / ((1.0 - x * x) * poly(*x).1.powi(2))).collect();
    (x, w)
}

/// Gauss and Legendre's points, kept once worked: every sphere of about one size asks for the same ones.
fn angles(n: usize) -> &'static (Vec<f64>, Vec<f64>) {
    type Kept = OnceLock<(Vec<f64>, Vec<f64>)>;
    static KEPT: OnceLock<Vec<Kept>> = OnceLock::new();
    let kept = KEPT.get_or_init(|| (0..4096).map(|_| OnceLock::new()).collect());
    kept.get(n)
        .expect("a sphere of a size this library has")
        .get_or_init(|| gauss_legendre(n))
}

/// What one sphere does.
#[derive(Clone, Debug)]
pub struct Scattered {
    /// The cross-sections for taking light out of a beam and for scattering it, over the sphere's shadow.
    pub q_ext: f64,
    pub q_sca: f64,
    /// The mean cosine of the scattering angle, from the coefficients' own sum.
    pub g: f64,
    /// The moments of the scattering pattern asked for, chi_0 (= 1) on.
    pub chi: Vec<f64>,
    /// What it scatters among others over what it would scatter alone (1 alone).
    pub among: f64,
}

/// The structure factor of hard spheres of one diameter d filling the share `phi` of space, at Q = q d (q the
/// change of the light's wave vector): by Percus and Yevick's closure, solved by Wertheim and by Thiele. It is
/// how much the spheres' places, which are not independent once they crowd, change what they scatter together
/// in a direction: below 1 at small Q (crowded spheres are spread more evenly than chance, and scatter less
/// forward), settling to 1 at large Q. S(0) = (1 - phi)^4 / (1 + 2 phi)^2.
pub fn structure_factor(q: f64, phi: f64) -> f64 {
    if phi <= 0.0 {
        return 1.0;
    }
    let alpha = (1.0 + 2.0 * phi).powi(2) / (1.0 - phi).powi(4);
    let beta = -6.0 * phi * (1.0 + 0.5 * phi).powi(2) / (1.0 - phi).powi(4);
    let gamma = 0.5 * phi * alpha;
    // the direct correlation function is -(alpha + beta s + gamma s^3) inside the sphere (s = r / d) and nothing
    // outside. Its transform is three integrals of a power of s against sin(Q s) / (Q s): in closed form, which
    // cancels badly at small Q, so there by Gauss and Legendre's points instead (the two agree where they meet)
    let c = if q < 2.0 {
        let (t, w) = angles(32);
        let mut c = 0.0;
        for (t, w) in t.iter().zip(w) {
            let s = 0.5 * (t + 1.0);
            let qs = q * s;
            let j0 = if qs < 1e-3 {
                1.0 - qs * qs / 6.0
            } else {
                sin_cos(qs).0 / qs
            };
            c += 0.5 * w * s * s * (alpha + s * (beta + s * s * gamma)) * j0;
        }
        c
    } else {
        let (sin, cos) = sin_cos(q);
        let (q2, q3) = (q * q, q * q * q);
        alpha * (sin - q * cos) / q3
            + beta * (2.0 * q * sin + (2.0 - q2) * cos - 2.0) / (q2 * q2)
            + gamma * ((4.0 * q3 - 24.0 * q) * sin - (q2 * q2 - 12.0 * q2 + 24.0) * cos + 24.0) / (q3 * q3)
    };
    1.0 / (1.0 + 24.0 * phi * c)
}

/// The sphere of relative index `m` and size `x`, with the first `moments` moments of its pattern.
pub fn sphere(m: Complex, x: f64, moments: usize) -> Scattered {
    sphere_among(m, x, moments, 0.0)
}

/// The sphere among others like it filling the share `phi` of space: its pattern is multiplied, direction by
/// direction, by the structure factor of hard spheres of its own diameter (the interference approximation, each
/// size taken as if all were its size). `q_sca` and `g` are then what it scatters among the others; `among` is
/// the share of its scattering alone that is left.
pub fn sphere_among(m: Complex, x: f64, moments: usize, phi: f64) -> Scattered {
    sphere_at_shares(m, x, moments, &[phi])
        .pop()
        .expect("one share, one sphere")
}

/// The sphere among others at each of several shares of space: its coefficients are worked once, and only the
/// sum over angles again for each share.
pub fn sphere_at_shares(m: Complex, x: f64, moments: usize, shares: &[f64]) -> Vec<Scattered> {
    let last = (x + 4.0 * x.cbrt() + 2.0).floor() as usize;
    let mx = m.scale(x);
    let top = last.max(mx.norm2().sqrt() as usize) + 16;
    // D_n(m x), downward
    let mut d = vec![complex(0.0, 0.0); top + 1];
    for n in (1..=top).rev() {
        let over = complex(n as f64, 0.0) / mx;
        d[n - 1] = over - complex(1.0, 0.0) / (d[n] + over);
    }
    // the Riccati-Bessel functions upward, and the coefficients
    let (sin, cos) = sin_cos(x);
    let (mut psi0, mut psi1, mut chi0, mut chi1) = (cos, sin, -sin, cos);
    let (mut a, mut b) = (vec![complex(0.0, 0.0); last + 1], vec![complex(0.0, 0.0); last + 1]);
    for n in 1..=last {
        let psi = (2 * n - 1) as f64 * psi1 / x - psi0;
        let chi = (2 * n - 1) as f64 * chi1 / x - chi0;
        let (xi, xi1) = (complex(psi, -chi), complex(psi1, -chi1));
        let ta = d[n] / m + complex(n as f64 / x, 0.0);
        let tb = m * d[n] + complex(n as f64 / x, 0.0);
        a[n] = (ta.scale(psi) - complex(psi1, 0.0)) / (ta * xi - xi1);
        b[n] = (tb.scale(psi) - complex(psi1, 0.0)) / (tb * xi - xi1);
        (psi0, psi1, chi0, chi1) = (psi1, psi, chi1, chi);
    }
    let (mut qe, mut qs, mut gq) = (0.0, 0.0, 0.0);
    for n in 1..=last {
        let f = (2 * n + 1) as f64;
        qe += f * (a[n].re + b[n].re);
        qs += f * (a[n].norm2() + b[n].norm2());
        if n > 1 {
            let (ap, bp) = (a[n - 1], b[n - 1]);
            gq += ((n - 1) * (n + 1)) as f64 / n as f64
                * ((ap.re * a[n].re + ap.im * a[n].im) + (bp.re * b[n].re + bp.im * b[n].im));
        }
        gq += f / (n * (n + 1)) as f64 * (a[n].re * b[n].re + a[n].im * b[n].im);
    }
    let (q_ext, q_sca) = (2.0 / (x * x) * qe, 2.0 / (x * x) * qs);
    let g = if qs > 0.0 { 4.0 / (x * x) * gq / q_sca } else { 0.0 };
    // the pattern's moments: the two amplitude functions on enough angles for the products to be exact; crowded,
    // the pattern also carries the structure factor's ripples, and takes more angles
    let crowded = shares.iter().any(|phi| *phi > 0.0);
    let mut chi = vec![vec![0.0; moments]; shares.len()];
    let mut alone = 0.0;
    if moments > 0 {
        let (mu, w) = angles(last + moments / 2 + 2 + if crowded { 24 } else { 0 });
        for (mu, w) in mu.iter().zip(w) {
            let (mut s1, mut s2) = (complex(0.0, 0.0), complex(0.0, 0.0));
            let (mut pi0, mut pi1) = (0.0, 1.0);
            for n in 1..=last {
                let tau = n as f64 * mu * pi1 - (n + 1) as f64 * pi0;
                let f = (2 * n + 1) as f64 / (n * (n + 1)) as f64;
                s1 = s1 + (a[n].scale(pi1) + b[n].scale(tau)).scale(f);
                s2 = s2 + (a[n].scale(tau) + b[n].scale(pi1)).scale(f);
                let next = ((2 * n + 1) as f64 * mu * pi1 - (n + 1) as f64 * pi0) / n as f64;
                (pi0, pi1) = (pi1, next);
            }
            let bare = w * (s1.norm2() + s2.norm2());
            alone += bare;
            for (phi, chi) in shares.iter().zip(chi.iter_mut()) {
                // Q = q d = 4 x sin(angle / 2)
                let bright = if *phi > 0.0 {
                    bare * structure_factor(4.0 * x * (0.5 * (1.0 - mu)).sqrt(), *phi)
                } else {
                    bare
                };
                let (mut p0, mut p1) = (1.0, *mu);
                for (l, c) in chi.iter_mut().enumerate() {
                    *c += bright * p0;
                    let p2 = ((2 * l + 3) as f64 * mu * p1 - (l + 1) as f64 * p0) / (l + 2) as f64;
                    (p0, p1) = (p1, p2);
                }
            }
        }
    }
    shares
        .iter()
        .zip(chi)
        .map(|(phi, mut chi)| {
            let whole = chi.first().copied().unwrap_or(0.0);
            let among = if whole > 0.0 && *phi > 0.0 { whole / alone } else { 1.0 };
            if whole > 0.0 {
                chi.iter_mut().for_each(|c| *c /= whole);
            }
            if *phi > 0.0 && moments > 1 {
                // what is scattered is less; what is absorbed is the sphere's own
                Scattered {
                    q_ext: (q_ext - q_sca) + among * q_sca,
                    q_sca: among * q_sca,
                    g: chi[1],
                    chi,
                    among,
                }
            } else {
                Scattered {
                    q_ext,
                    q_sca,
                    g,
                    chi,
                    among,
                }
            }
        })
        .collect()
}
