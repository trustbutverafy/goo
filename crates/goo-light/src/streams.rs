//! The diffuse directions.

// small dense linear algebra: indices are its notation
#![allow(clippy::needless_range_loop)]

use goo_law::real::{exp, ln};

/// The N = C - 1 diffuse directions of Gauss and Legendre on (0, 1), cosines of the angle from the normal, with
/// their weights; and for a paint's phase function, which is given by its first L = 2 N moments, what each
/// moment contributes between two streams. Channel N is the beam. Worked once; the same bits on every machine
/// (bisection and plain arithmetic).
#[derive(Clone, Debug)]
pub struct Streams<const C: usize, const L: usize> {
    /// The cosines, steepest last. (The beam's place holds 1.)
    pub mu: [f64; C],
    /// The weights: they add to 1. (The beam's place holds 0.)
    pub w: [f64; C],
    /// sqrt(w mu): fluxes over this are the scale on which a slab is symmetric. (The beam's place holds 1.)
    pub root: [f64; C],
    /// basis[l][i] = sqrt((2 l + 1) w_i / mu_i) P_l(mu_i).
    pub basis: [[f64; C]; L],
}

/// P_0 .. P_{L-1} at x, Legendre's polynomials.
#[inline(always)]
pub fn legendres<R: goo_law::real::Real, const L: usize>(x: R) -> [R; L] {
    let mut p = [R::c(1.0); L];
    if L > 1 {
        p[1] = x;
    }
    for l in 2..L {
        p[l] = (R::c((2 * l - 1) as f64) * x * p[l - 1] - R::c((l - 1) as f64) * p[l - 2]) * R::c(1.0 / l as f64);
    }
    p
}

impl<const C: usize, const L: usize> Default for Streams<C, L> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const C: usize, const L: usize> Streams<C, L> {
    pub fn new() -> Self {
        const {
            assert!(
                L + 2 == 2 * C && C >= 2,
                "N diffuse directions and a beam make C = N + 1 channels, and take L = 2 N moments"
            )
        };
        let n = C - 1;
        // P_n and its slope on (-1, 1)
        let value = |x: f64| -> (f64, f64) {
            let (mut p0, mut p1) = (1.0, x);
            for l in 2..=n {
                let p2 = ((2 * l - 1) as f64 * x * p1 - (l - 1) as f64 * p0) / l as f64;
                p0 = p1;
                p1 = p2;
            }
            (p1, n as f64 * (x * p1 - p0) / (x * x - 1.0))
        };
        // its n roots, each bracketed on a fine grid and bisected to the last bit
        let (mut mu, mut w) = ([1.0; C], [0.0; C]);
        let (cuts, mut found) = (64 * n, 0);
        for c in 0..cuts {
            let (mut lo, mut hi) = (
                -1.0 + 2.0 * c as f64 / cuts as f64,
                -1.0 + 2.0 * (c + 1) as f64 / cuts as f64,
            );
            if (value(lo).0 > 0.0) == (value(hi).0 > 0.0) {
                continue;
            }
            let rising = value(hi).0 > 0.0;
            for _ in 0..80 {
                let mid = 0.5 * (lo + hi);
                if (value(mid).0 > 0.0) == rising {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            let x = 0.5 * (lo + hi);
            let slope = value(x).1;
            mu[found] = 0.5 * (x + 1.0);
            w[found] = 1.0 / ((1.0 - x * x) * slope * slope);
            found += 1;
        }
        assert_eq!(found, n, "every direction was found");
        let root = std::array::from_fn(|i| if i < n { (w[i] * mu[i]).sqrt() } else { 1.0 });
        let at: [[f64; L]; C] = std::array::from_fn(|i| legendres(mu[i]));
        let basis = std::array::from_fn(|l| {
            std::array::from_fn(|i| {
                if i < n {
                    ((2 * l + 1) as f64 * w[i] / mu[i]).sqrt() * at[i][l]
                } else {
                    0.0
                }
            })
        });
        Streams { mu, w, root, basis }
    }
    /// How many diffuse directions.
    pub fn directions(&self) -> usize {
        C - 1
    }
    /// The flux in each channel of light that is equally bright from every direction and carries one unit of
    /// power: 2 w mu.
    pub fn even(&self) -> [f64; C] {
        std::array::from_fn(|i| 2.0 * self.w[i] * self.mu[i])
    }
    /// The edges, in the cosine, of the cells of directions the streams stand for: stream i is the directions
    /// from edge i to edge i + 1.
    pub fn edges(&self) -> Vec<f64> {
        let n = C - 1;
        let mut e = vec![0.0; n + 1];
        for i in 0..n {
            e[i + 1] = e[i] + self.w[i];
        }
        e[n] = 1.0;
        e
    }
}

/// g^l for l below L, and g^L: the moments of Henyey and Greenstein's phase function, by goo's own logarithm and
/// exponential (g between 0 and 1).
pub fn henyey_greenstein<const L: usize>(g: f64) -> ([f64; L], f64) {
    let power = |l: usize| {
        if l == 0 || g <= 0.0 {
            if l == 0 {
                1.0
            } else {
                0.0
            }
        } else {
            exp(l as f64 * ln(g))
        }
    };
    (std::array::from_fn(power), power(L))
}
