//! A surface and a ground.

// small dense linear algebra: indices are its notation
#![allow(clippy::needless_range_loop)]

use crate::{Layer, Streams};

/// Fresnel's reflectance of unpolarised light arriving at cosine `mu` onto a medium of relative index `m`.
pub fn fresnel(m: f64, mu: f64) -> f64 {
    let s2 = (1.0 - mu * mu) / (m * m);
    if s2 >= 1.0 {
        return 1.0;
    }
    let mt = (1.0 - s2).sqrt();
    let (rs, rp) = ((mu - m * mt) / (mu + m * mt), (m * mu - mt) / (m * mu + mt));
    0.5 * (rs * rs + rp * rp)
}

/// The share of a rough surface's facets, per solid angle, whose normals stand at cosine `cos_m` from the
/// surface's own: Beckmann's distribution for facets of root-mean-square slope `alpha`. Its integral against the
/// cosine over the hemisphere is 1.
pub fn beckmann(cos_m: f64, alpha: f64) -> f64 {
    if cos_m <= 0.0 {
        return 0.0;
    }
    let (c2, a2) = (cos_m * cos_m, alpha * alpha);
    let tan2 = (1.0 - c2) / c2;
    // beyond thirty-odd slopes there is nothing, and goo's exponential is not asked beyond its range
    if tan2 / a2 > 690.0 {
        return 0.0;
    }
    goo_law::real::exp(-tan2 / a2) / (std::f64::consts::PI * a2 * c2 * c2)
}

/// A smooth surface with index 1 above and `index` (1 or more) below, and a beam arriving from above at cosine
/// `mu_beam`. Returns the layer and the beam's cosine below.
///
/// A stream is taken as equally bright over its cell of directions, which makes its flux even in the square of
/// the cosine. Snell's law is linear in that square, s below = 1 - (1 - s above) / index^2: so the cells above
/// land on the cells below by plain overlap, and what lies beyond the critical angle below is sent back whole.
/// Every column adds to 1: a smooth surface absorbs nothing. The beam is mirrored and bent at its own angle. With
/// an index of 1 there is no surface, exactly. Worked by sampling each cell: slow.
pub fn surface<const C: usize, const L: usize>(s: &Streams<C, L>, index: f64, mu_beam: f64) -> (Layer<f64, C>, f64) {
    if index == 1.0 {
        return (Layer::nothing(), mu_beam);
    }
    let n = C - 1;
    let edge = s.edges();
    let cell_of = |sq: f64| (0..n).find(|&k| sq.sqrt() < edge[k + 1]).unwrap_or(n - 1);
    let (mut r, mut t, mut rp, mut tp) = ([[0.0; C]; C], [[0.0; C]; C], [[0.0; C]; C], [[0.0; C]; C]);
    let samples = 512;
    let share = 1.0 / samples as f64;
    for j in 0..n {
        let (lo, hi) = (edge[j] * edge[j], edge[j + 1] * edge[j + 1]);
        for q in 0..samples {
            let sq = lo + (hi - lo) * (q as f64 + 0.5) * share;
            // from above
            let f = fresnel(index, sq.sqrt());
            r[j][j] += share * f;
            t[cell_of(1.0 - (1.0 - sq) / (index * index))][j] += share * (1.0 - f);
            // from below: beyond the critical angle everything returns
            let out = 1.0 - index * index * (1.0 - sq);
            if out <= 0.0 {
                rp[j][j] += share;
            } else {
                let f = fresnel(index, out.sqrt());
                rp[j][j] += share * f;
                tp[cell_of(out)][j] += share * (1.0 - f);
            }
        }
    }
    // the beam: mirrored and bent by Fresnel's share at its own angle, from above and (at the bent angle, where the
    // share is the same) from below
    let f = fresnel(index, mu_beam);
    r[n][n] = f;
    t[n][n] = 1.0 - f;
    rp[n][n] = f;
    tp[n][n] = 1.0 - f;
    (
        Layer { r, t, rp, tp },
        (1.0 - (1.0 - mu_beam * mu_beam) / (index * index)).sqrt(),
    )
}

/// A matte ground sending back the share `rho` of all that reaches it, equally bright in every direction, and
/// keeping the rest.
pub fn matte<const C: usize, const L: usize>(s: &Streams<C, L>, rho: f64) -> Layer<f64, C> {
    let even = s.even();
    let mut r = [[0.0; C]; C];
    for row in 0..C - 1 {
        for cell in r[row].iter_mut() {
            *cell = rho * even[row];
        }
    }
    Layer {
        r,
        t: [[0.0; C]; C],
        rp: [[0.0; C]; C],
        tp: [[0.0; C]; C],
    }
}

/// Smooth surfaces for every index from 1.00 to 1.80, worked once: a surface of an index between two of the
/// table's is taken as between the two (they are 0.01 apart).
#[derive(Clone, Debug)]
pub struct Surfaces<const C: usize> {
    at: Vec<Layer<f64, C>>,
}

impl<const C: usize> Surfaces<C> {
    pub fn new<const L: usize>(s: &Streams<C, L>) -> Self {
        Surfaces {
            at: (0..=80).map(|k| surface(s, 1.0 + 0.01 * k as f64, 1.0).0).collect(),
        }
    }
    /// The surface of this index, and a beam arriving from above at cosine `mu_beam`: the layer, and the beam's
    /// cosine below. The beam's own entries are Fresnel's at its angle, exactly.
    pub fn of(&self, index: f64, mu_beam: f64) -> (Layer<f64, C>, f64) {
        let x = ((index - 1.0) / 0.01).clamp(0.0, 80.0);
        let i = (x.floor() as usize).min(79);
        let t = x - i as f64;
        let (a, b) = (&self.at[i], &self.at[i + 1]);
        let between = |p: &[[f64; C]; C], q: &[[f64; C]; C]| -> [[f64; C]; C] {
            std::array::from_fn(|r| std::array::from_fn(|c| p[r][c] + t * (q[r][c] - p[r][c])))
        };
        let mut layer = Layer {
            r: between(&a.r, &b.r),
            t: between(&a.t, &b.t),
            rp: between(&a.rp, &b.rp),
            tp: between(&a.tp, &b.tp),
        };
        let (n, f) = (C - 1, fresnel(index, mu_beam));
        layer.r[n][n] = f;
        layer.t[n][n] = 1.0 - f;
        layer.rp[n][n] = f;
        layer.tp[n][n] = 1.0 - f;
        (layer, (1.0 - (1.0 - mu_beam * mu_beam) / (index * index)).sqrt())
    }
}
